"""
experiment.py
-------------
Main simulation experiment for the PI-SOT paper.

Produces:
    Table 1 — Detection performance (ADD ± SE) for all methods × 6 fault cases
    Table 2 — Average online computation time per monitoring window
    Table 3 — Geometry dominance index R̄^(dyn), R̄^(flow) per fault case

Usage:
    python experiment.py                      # full run (R=500)
    python experiment.py --reps 50            # quick smoke-test
    python experiment.py --reps 500 --delta 1.0
"""

import argparse
import time
import json
from pathlib import Path

import numpy as np

from dgp import build_model_params, simulate_process, inject_fault
from pi_sot import DirectionBuilder, PISOT
from baselines import build_all_methods


# ============================================================
# Configuration
# ============================================================

FAULT_CASES = [
    ("mean_shift",     {"delta": None}),
    ("variance_shift", {"delta": None}),
    ("dynamic_drift",  {"delta": None, "alpha": None}),
    ("latent_shift",   {"delta": None}),
    ("graph_local",    {"delta": None, "k_fault": 2}),
    ("propagation",    {"delta": None, "tau_G": 2.0, "a_growth": 0.05, "k_start": 0}),
]

FAULT_LABELS = {
    "mean_shift":     "Case I:  Mean shift",
    "variance_shift": "Case II: Variance shift",
    "dynamic_drift":  "Case III: Dynamic drift",
    "latent_shift":   "Case IV: Latent shift",
    "graph_local":    "Case V:  Graph-local",
    "propagation":    "Case VI: Propagation",
}

# fault magnitudes: (delta for cases I/II/IV/V/VI, alpha for case III)
DEFAULT_DELTA = 1.0
DEFAULT_ALPHA = 0.2   # dynamic drift perturbation strength

# PI-SOT ablation variants names
ABLATION_NAMES = [
    "PI-SOT-Dyn",
    "PI-SOT-Flow",
    "PI-SOT (no dir-calib)",
    "PI-SOT (no grp-fusion)",
    "PI-SOT",
]


# ============================================================
# Helper: compute run-length from alarm array
# ============================================================

def _run_length(alarms: np.ndarray, tau0_idx: int, horizon: int) -> int:
    """
    First alarm index after tau0_idx.
    Returns horizon+1 if no alarm within sequence.
    """
    post = np.where(alarms[tau0_idx:])[0]
    return int(post[0]) + tau0_idx if len(post) else horizon + 1


# ============================================================
# Build PI-SOT variants
# ============================================================

def build_pisot_variants(
    X_ic: np.ndarray,
    L_G: np.ndarray,
    window_size: int,
    lag: int,
    target_arl: float,
    n_bootstrap: int,
    block_len: int,
    horizon: int,
    rng: np.random.Generator,
) -> dict:
    """
    Fit and calibrate all PI-SOT variants.
    Returns dict: name -> fitted PISOT instance
    """
    variants = {}

    base_builder = DirectionBuilder(lag=lag, max_dynamic=20,
                                    n_flow_low=3, n_flow_high=2)

    # ── helper to make a fresh PISOT with overrides ──────────────
    def make_and_fit(use_dyn=True, use_flow=True,
                     skip_dir_calib=False, skip_grp_calib=False):
        b = DirectionBuilder(lag=lag, max_dynamic=20,
                             n_flow_low=3, n_flow_high=2)
        mon = _PISOT_Variant(b, window_size,
                             use_dyn=use_dyn, use_flow=use_flow,
                             skip_dir_calib=skip_dir_calib,
                             skip_grp_calib=skip_grp_calib)
        mon.fit(X_ic, L_G)
        mon.calibrate_limit(target_arl=target_arl,
                            block_len=block_len,
                            n_bootstrap=n_bootstrap,
                            horizon=horizon,
                            rng=np.random.default_rng(int(rng.integers(1e6))))
        return mon

    variants["PI-SOT-Dyn"]          = make_and_fit(use_dyn=True,  use_flow=False)
    variants["PI-SOT-Flow"]         = make_and_fit(use_dyn=False, use_flow=True)
    variants["PI-SOT (no dir-calib)"] = make_and_fit(skip_dir_calib=True)
    variants["PI-SOT (no grp-fusion)"]= make_and_fit(skip_grp_calib=True)
    variants["PI-SOT"]              = make_and_fit()

    return variants


# ============================================================
# PISOT variant class (supports ablations)
# ============================================================

class _PISOT_Variant(PISOT):
    """
    Extends PISOT to support ablation experiments:
      - use_dyn / use_flow : toggle geometry groups
      - skip_dir_calib     : skip direction-level standardisation
      - skip_grp_calib     : skip group-level standardisation
    """
    def __init__(self, builder, window_size,
                 use_dyn=True, use_flow=True,
                 skip_dir_calib=False, skip_grp_calib=False):
        super().__init__(builder, window_size)
        self.use_dyn = use_dyn
        self.use_flow = use_flow
        self.skip_dir_calib = skip_dir_calib
        self.skip_grp_calib = skip_grp_calib

    def _compute_statistic(self, X_win_orig_std, X_win_lag_std):
        from pi_sot import directional_wasserstein_qg as directional_wasserstein_qg_fn
        eps = self.eps

        scores_list = []
        labels = []

        if self.use_dyn:
            raw_dyn = directional_wasserstein_qg_fn(
                X_win_lag_std, self.builder.Theta_dyn,
                self._Q_ref_dyn, self.K)
            if self.skip_dir_calib:
                Z_dyn = raw_dyn  # no standardisation
            else:
                Z_dyn = self._calib_dyn.standardize(raw_dyn, eps)
            scores_list.append(Z_dyn)
            labels.append("dyn")
        else:
            Z_dyn = np.zeros(1)

        if self.use_flow:
            raw_flow = directional_wasserstein_qg_fn(
                X_win_orig_std, self.builder.Theta_flow,
                self._Q_ref_flow, self.K)
            if self.skip_dir_calib:
                Z_flow = raw_flow
            else:
                Z_flow = self._calib_flow.standardize(raw_flow, eps)
            scores_list.append(Z_flow)
            labels.append("flow")
        else:
            Z_flow = np.zeros(1)

        # group aggregation
        group_avgs = [z.mean() for z in scores_list]

        if not group_avgs:
            return dict(statistic=0.0, S_bar_dyn=0.0, S_bar_flow=0.0,
                        Z_dyn=Z_dyn, Z_flow=Z_flow, dom_index=np.array([0.5, 0.5]))

        grp = np.array(group_avgs)

        if self.skip_grp_calib:
            S_bar = grp
        else:
            # apply group-level calib only for active groups
            calib_mu  = self._calib_grp.mu
            calib_std = self._calib_grp.std
            if self.use_dyn and self.use_flow:
                S_bar = (grp - calib_mu) / (calib_std + eps)
            elif self.use_dyn:
                S_bar = np.array([(grp[0] - calib_mu[0]) / (calib_std[0] + eps)])
            else:
                S_bar = np.array([(grp[0] - calib_mu[1]) / (calib_std[1] + eps)])

        stat = float(S_bar.max())

        # fill dyn/flow scores for reporting
        if self.use_dyn and self.use_flow:
            S_bar_dyn, S_bar_flow = float(S_bar[0]), float(S_bar[1])
        elif self.use_dyn:
            S_bar_dyn, S_bar_flow = float(S_bar[0]), 0.0
        else:
            S_bar_dyn, S_bar_flow = 0.0, float(S_bar[0])

        denom = abs(S_bar_dyn) + abs(S_bar_flow) + eps
        dom = np.array([abs(S_bar_dyn) / denom, abs(S_bar_flow) / denom])

        return dict(statistic=stat, S_bar_dyn=S_bar_dyn, S_bar_flow=S_bar_flow,
                    Z_dyn=Z_dyn, Z_flow=Z_flow, dom_index=dom)


# ============================================================
# Single replication
# ============================================================

def run_one_rep(
    rep_seed: int,
    params: dict,
    fault_case: str,
    fault_kwargs: dict,
    delta: float,
    tau0: int,
    horizon: int,
    all_monitors: dict,   # name -> fitted+calibrated monitor
) -> dict:
    """
    Run one Monte Carlo replication for a given fault case.

    Returns dict: method_name -> dict(delay, alarmed, dom_dyn, dom_flow)
    """
    rng = np.random.default_rng(rep_seed)

    # simulate Phase-II sequence
    N_ph2 = tau0 + horizon
    X_ph2 = simulate_process(params, N=N_ph2, rng=rng)

    # inject fault
    kw = {k: v for k, v in fault_kwargs.items() if v is not None}
    kw["delta"] = delta
    X_oc = inject_fault(X_ph2, fault_case, params,
                        tau0=tau0, rng=rng, **kw)

    results = {}
    for name, monitor in all_monitors.items():
        res = monitor.evaluate_sequence(X_oc)
        alarms = res["alarms"]

        # first alarm after warmup (monitor starts at index m-1)
        # tau0 in alarm-index space = tau0 - (m-1)
        m = monitor.m
        tau0_alarm_idx = max(0, tau0 - m + 1)
        rl = _run_length(alarms, tau0_alarm_idx, horizon)
        delay = max(0, rl - tau0_alarm_idx)

        # geometry dominance (PI-SOT variants only)
        dom_dyn = dom_flow = 0.5
        if "dom_indices" in res and res["dom_indices"] is not None:
            post = res["dom_indices"][tau0_alarm_idx:]
            if len(post):
                dom_dyn  = float(post[:, 0].mean())
                dom_flow = float(post[:, 1].mean())

        results[name] = dict(
            delay=delay,
            alarmed=(rl <= horizon),
            dom_dyn=dom_dyn,
            dom_flow=dom_flow,
        )

    return results


# ============================================================
# Fit + calibrate all monitors (once per experiment)
# ============================================================

def setup_monitors(
    X_ic: np.ndarray,
    L_G: np.ndarray,
    params: dict,
    window_size: int,
    lag: int,
    target_arl: float,
    n_bootstrap: int,
    block_len: int,
    horizon: int,
    rng: np.random.Generator,
    verbose: bool = True,
) -> dict:
    """Fit and calibrate every monitor. Returns name -> monitor dict."""

    all_monitors = {}

    # ── baselines ────────────────────────────────────────────
    baselines = build_all_methods(
        window_size=window_size, lag=lag,
        n_directions_sot=9, var_threshold=0.85)

    for name, m in baselines.items():
        if verbose:
            print(f"  Fitting {name}...", end=" ", flush=True)
        t0 = time.time()
        m.fit(X_ic)
        m.calibrate_limit(target_arl=target_arl,
                          block_len=block_len,
                          n_bootstrap=n_bootstrap,
                          horizon=horizon,
                          rng=np.random.default_rng(
                              int(rng.integers(1e6))))
        if verbose:
            print(f"h={m.control_limit:.3f}  ({time.time()-t0:.1f}s)")
        all_monitors[name] = m

    # ── PI-SOT variants ───────────────────────────────────────
    if verbose:
        print("  Fitting PI-SOT variants...")
    t0 = time.time()
    pisot_variants = build_pisot_variants(
        X_ic, L_G, window_size, lag,
        target_arl, n_bootstrap, block_len, horizon, rng)
    if verbose:
        print(f"  PI-SOT variants done ({time.time()-t0:.1f}s)")

    all_monitors.update(pisot_variants)
    return all_monitors


# ============================================================
# Speed benchmark (Table 2)
# ============================================================

def benchmark_speed(
    all_monitors: dict,
    params: dict,
    n_windows: int = 200,
    rng: np.random.Generator = None,
) -> dict:
    """Measure mean online ms per window for each method."""
    if rng is None:
        rng = np.random.default_rng(99)

    m_size = next(iter(all_monitors.values())).m
    lag = 2
    X_bench = simulate_process(params, N=n_windows + m_size + lag, rng=rng)

    timings = {}
    for name, monitor in all_monitors.items():
        t0 = time.time()
        res = monitor.evaluate_sequence(X_bench)
        elapsed = time.time() - t0
        n = len(res["statistics"])
        timings[name] = elapsed / max(n, 1) * 1000   # ms/window
    return timings


# ============================================================
# Main experiment loop
# ============================================================

def run_experiment(
    n_reps: int = 500,
    delta: float = DEFAULT_DELTA,
    alpha: float = DEFAULT_ALPHA,
    n_ic: int = 2000,
    window_size: int = 50,
    lag: int = 2,
    tau0: int = 200,
    horizon: int = 400,
    target_arl: float = 200.0,
    n_bootstrap: int = 500,
    model_seed: int = 42,
    verbose: bool = True,
    save_path: str = "results.json",
) -> dict:

    block_len = 2 * window_size

    # ── build model ──────────────────────────────────────────
    rng_model = np.random.default_rng(model_seed)
    params = build_model_params(rng=rng_model)
    L_G = params["L_G"]

    if verbose:
        print("=" * 60)
        print(f"PI-SOT Simulation Study  (R={n_reps}, δ={delta})")
        print("=" * 60)

    # ── Phase-I data ─────────────────────────────────────────
    rng_data = np.random.default_rng(model_seed + 1)
    X_ic = simulate_process(params, N=n_ic, rng=rng_data)
    if verbose:
        print(f"\nPhase-I data: {X_ic.shape}")

    # ── setup monitors ────────────────────────────────────────
    if verbose:
        print("\n[Phase-I] Fitting & calibrating monitors...")
    rng_cal = np.random.default_rng(model_seed + 2)
    all_monitors = setup_monitors(
        X_ic, L_G, params,
        window_size, lag, target_arl,
        n_bootstrap, block_len, horizon, rng_cal, verbose)

    method_names = list(all_monitors.keys())

    # ── speed benchmark ───────────────────────────────────────
    if verbose:
        print("\n[Speed] Benchmarking online computation...")
    timings = benchmark_speed(
        all_monitors, params,
        n_windows=300, rng=np.random.default_rng(model_seed + 3))

    # ── in-control ARL check (20 reps — enough for a rough check) ─
    ic_check_reps = min(20, n_reps)
    if verbose:
        print(f"\n[IC check] Estimating empirical ARL₀ ({ic_check_reps} reps)...")
    ic_rls = {name: [] for name in method_names}
    for rep in range(ic_check_reps):
        rng_rep = np.random.default_rng(10000 + rep)
        X_r = simulate_process(params, N=tau0 + horizon, rng=rng_rep)
        for name, monitor in all_monitors.items():
            res = monitor.evaluate_sequence(X_r)
            idx = np.where(res["alarms"])[0]
            ic_rls[name].append(int(idx[0]) if len(idx) else horizon + 1)

    arl0_empirical = {n: float(np.mean(v)) for n, v in ic_rls.items()}
    if verbose:
        for n, v in arl0_empirical.items():
            print(f"  {n:<28} ARL₀={v:.1f}")

    # ── main Monte Carlo loop ─────────────────────────────────
    results = {fc: {name: {"delays": [], "alarmed": [],
                            "dom_dyn": [], "dom_flow": []}
                    for name in method_names}
               for fc, _ in FAULT_CASES}

    total_runs = len(FAULT_CASES) * n_reps
    done = 0

    for fc, base_kw in FAULT_CASES:
        if verbose:
            print(f"\n[Fault] {FAULT_LABELS[fc]}")

        # set delta / alpha
        kw = dict(base_kw)
        kw["delta"] = delta
        if fc == "dynamic_drift":
            kw["alpha"] = alpha

        for rep in range(n_reps):
            rep_seed = 20000 + done
            rep_results = run_one_rep(
                rep_seed, params, fc, kw,
                delta=delta, tau0=tau0, horizon=horizon,
                all_monitors=all_monitors)

            for name, r in rep_results.items():
                results[fc][name]["delays"].append(r["delay"])
                results[fc][name]["alarmed"].append(r["alarmed"])
                results[fc][name]["dom_dyn"].append(r["dom_dyn"])
                results[fc][name]["dom_flow"].append(r["dom_flow"])

            done += 1
            if verbose and (rep + 1) % 100 == 0:
                print(f"  rep {rep+1}/{n_reps}")

    # ── summarise ─────────────────────────────────────────────
    summary = _summarise(results, timings, arl0_empirical, method_names)

    # ── print tables ─────────────────────────────────────────
    if verbose:
        _print_tables(summary, method_names)

    # ── save ──────────────────────────────────────────────────
    _save(summary, save_path)

    # ── save CSV tables ──────────────────────────────────────
    from pathlib import Path as _Path
    csv_dir = str(_Path(save_path).parent / "tables")
    _save_csv(summary, csv_dir)
    if verbose:
        print(f"\nResults saved to {save_path}")
        print(f"CSV tables  saved to {csv_dir}/")

    return summary


# ============================================================
# Summarise raw results into table-ready dicts
# ============================================================

def _summarise(results, timings, arl0_empirical, method_names):
    fault_cases = [fc for fc, _ in FAULT_CASES]
    summary = {
        "method_names": method_names,
        "fault_cases":  fault_cases,
        "timings":      timings,
        "arl0":         arl0_empirical,
        "table1": {},   # ADD ± SE per method × fault
        "table2": {},   # ms/window per method
        "table3": {},   # dominance per fault (PI-SOT only)
    }

    for fc in fault_cases:
        summary["table1"][fc] = {}
        for name in method_names:
            d = results[fc][name]
            delays = np.array(d["delays"])
            add = float(delays.mean())
            se  = float(delays.std(ddof=1) / np.sqrt(len(delays)))
            mdr = float(1 - np.mean(d["alarmed"]))
            summary["table1"][fc][name] = dict(add=add, se=se, mdr=mdr)

    for name in method_names:
        summary["table2"][name] = timings.get(name, float("nan"))

    # dominance: only for PI-SOT
    for fc in fault_cases:
        d = results[fc].get("PI-SOT", {})
        if d:
            summary["table3"][fc] = dict(
                dom_dyn  = float(np.mean(d["dom_dyn"])),
                dom_flow = float(np.mean(d["dom_flow"])),
            )

    return summary


# ============================================================
# Print Table 1, 2, 3
# ============================================================

def _print_tables(summary, method_names):
    fault_cases = summary["fault_cases"]
    fc_short = ["CaseI", "CaseII", "CaseIII", "CaseIV", "CaseV", "CaseVI"]

    # ── Table 1: ADD ─────────────────────────────────────────
    print("\n" + "=" * 72)
    print("TABLE 1 — Average Detection Delay (ADD ± SE)")
    print("=" * 72)

    # header
    hdr = f"{'Method':<28}" + "".join(f"{s:>11}" for s in fc_short)
    print(hdr)
    print("-" * 72)

    for name in method_names:
        row = f"{name:<28}"
        for fc in fault_cases:
            entry = summary["table1"][fc].get(name, {})
            add = entry.get("add", float("nan"))
            se  = entry.get("se",  float("nan"))
            row += f"{add:>7.1f}±{se:<3.1f}"
        print(row)

    # ── Table 2: Speed ───────────────────────────────────────
    print("\n" + "=" * 44)
    print("TABLE 2 — Online Computation Time (ms/window)")
    print("=" * 44)
    for name in method_names:
        t = summary["table2"].get(name, float("nan"))
        print(f"  {name:<28} {t:>7.3f} ms")

    # ── Table 3: Dominance ───────────────────────────────────
    print("\n" + "=" * 44)
    print("TABLE 3 — PI-SOT Geometry Dominance Index")
    print("=" * 44)
    print(f"  {'Fault case':<22} {'R̄_dyn':>8} {'R̄_flow':>8}")
    print("-" * 44)
    for fc in fault_cases:
        entry = summary["table3"].get(fc, {})
        d = entry.get("dom_dyn",  float("nan"))
        f = entry.get("dom_flow", float("nan"))
        print(f"  {FAULT_LABELS[fc]:<22} {d:>8.3f} {f:>8.3f}")


# ============================================================
# Save / load
# ============================================================

def _save(summary, path: str):
    """Save summary dict to JSON (convert numpy types for serialisation)."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    def _convert(obj):
        if isinstance(obj, (np.integer,)):   return int(obj)
        if isinstance(obj, (np.floating,)):  return float(obj)
        if isinstance(obj, np.ndarray):      return obj.tolist()
        raise TypeError(f"Not serializable: {type(obj)}")

    with open(path, "w") as f:
        json.dump(summary, f, indent=2, default=_convert)



def _save_csv(summary: dict, csv_dir: str):
    """
    Save Table 1, 2, 3 as separate CSV files into csv_dir/.

    Files produced:
        table1_add.csv   — ADD ± SE for every method × fault case
        table2_speed.csv — ms/window per method
        table3_dominance.csv — geometry dominance index per fault
    """
    import csv
    from pathlib import Path

    Path(csv_dir).mkdir(parents=True, exist_ok=True)

    fault_cases  = summary["fault_cases"]
    method_names = summary["method_names"]
    fc_short = {
        "mean_shift":     "Case I",
        "variance_shift": "Case II",
        "dynamic_drift":  "Case III",
        "latent_shift":   "Case IV",
        "graph_local":    "Case V",
        "propagation":    "Case VI",
    }

    # ── Table 1: ADD ─────────────────────────────────────────
    with open(Path(csv_dir) / "table1_add.csv", "w", newline="") as f:
        writer = csv.writer(f)
        # header row
        writer.writerow(["Method"] +
                        [fc_short[fc] + "_ADD" for fc in fault_cases] +
                        [fc_short[fc] + "_SE"  for fc in fault_cases] +
                        [fc_short[fc] + "_MDR" for fc in fault_cases])
        for name in method_names:
            adds = [summary["table1"][fc].get(name, {}).get("add", float("nan"))
                    for fc in fault_cases]
            ses  = [summary["table1"][fc].get(name, {}).get("se",  float("nan"))
                    for fc in fault_cases]
            mdrs = [summary["table1"][fc].get(name, {}).get("mdr", float("nan"))
                    for fc in fault_cases]
            writer.writerow([name] +
                            [f"{v:.4f}" for v in adds] +
                            [f"{v:.4f}" for v in ses]  +
                            [f"{v:.4f}" for v in mdrs])

    # ── Table 2: Speed ───────────────────────────────────────
    with open(Path(csv_dir) / "table2_speed.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "ms_per_window"])
        for name in method_names:
            t = summary["table2"].get(name, float("nan"))
            writer.writerow([name, f"{t:.6f}"])

    # ── Table 3: Dominance ───────────────────────────────────
    with open(Path(csv_dir) / "table3_dominance.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["fault_case", "R_dyn", "R_flow"])
        for fc in fault_cases:
            entry = summary["table3"].get(fc, {})
            d = entry.get("dom_dyn",  float("nan"))
            fl = entry.get("dom_flow", float("nan"))
            writer.writerow([fc_short[fc], f"{d:.4f}", f"{fl:.4f}"])

def load_results(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ============================================================
# CLI entry point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PI-SOT simulation experiment")
    parser.add_argument("--reps",      type=int,   default=500)
    parser.add_argument("--delta",     type=float, default=1.0)
    parser.add_argument("--alpha",     type=float, default=0.2)
    parser.add_argument("--n_ic",      type=int,   default=2000)
    parser.add_argument("--window",    type=int,   default=50)
    parser.add_argument("--tau0",      type=int,   default=200)
    parser.add_argument("--horizon",   type=int,   default=400)
    parser.add_argument("--arl0",      type=float, default=200.0)
    parser.add_argument("--bootstrap", type=int,   default=500)
    parser.add_argument("--seed",      type=int,   default=42)
    parser.add_argument("--out",       type=str,   default="results/results.json")
    args = parser.parse_args()

    run_experiment(
        n_reps       = args.reps,
        delta        = args.delta,
        alpha        = args.alpha,
        n_ic         = args.n_ic,
        window_size  = args.window,
        tau0         = args.tau0,
        horizon      = args.horizon,
        target_arl   = args.arl0,
        n_bootstrap  = args.bootstrap,
        model_seed   = args.seed,
        verbose      = True,
        save_path    = args.out,
    )
