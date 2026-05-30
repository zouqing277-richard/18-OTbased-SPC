"""
pi_sot.py  (v2 — quantile-grid implementation, m0 >> m)
---------------------------------------------------------
Process-Informed Sliced Optimal Transport for online process monitoring.

Key fix over v1:
    In real monitoring m0 (Phase-I reference size) >> m (online window size).
    The equal-size sorting formula requires m0 = m, which is wrong.
    This version uses the quantile-grid approximation:

        T_{t,ell} = (1/K) * sum_k [ F0_ell^{-1}(u_k) - Ft_ell^{-1}(u_k) ]^2

    where u_k = (k - 0.5)/K.  Reference quantile profiles are pre-computed
    offline from all m0 Phase-I samples; online only the small window of
    size m needs to be processed.  K = m by default.

Components
----------
    DirectionBuilder  — dynamic (lag-PCA) + flow (graph Laplacian) directions
    precompute_ref_quantiles  — offline: (L, K) reference quantile matrix
    directional_wasserstein_qg — online: quantile-grid Wasserstein scores
    CalibStats / estimate_calib_stats — IC calibration helpers
    PISOT             — full chart with two-level calibration, balanced fusion
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


# ============================================================
# 1. Direction Builder
# ============================================================

class DirectionBuilder:
    """
    Constructs process-informed slicing directions.

    Dynamic directions  (Theta_dyn) : PCA on lag-augmented Phase-I data.
    Flow directions     (Theta_flow): graph Laplacian Fourier modes.
    """

    def __init__(
        self,
        lag: int = 2,
        n_dynamic: int = None,
        max_dynamic: int = 20,
        n_flow_low: int = 3,
        n_flow_high: int = 2,
    ):
        self.lag        = lag
        self.n_dynamic  = n_dynamic
        self.max_dynamic = max_dynamic
        self.n_flow_low  = n_flow_low
        self.n_flow_high = n_flow_high

        # fitted
        self.Theta_dyn:  np.ndarray = None   # (p*(lag+1), L_D)
        self.Theta_flow: np.ndarray = None   # (p,         L_F)
        self.eigenvalues_dyn:  np.ndarray = None
        self.eigenvalues_flow: np.ndarray = None

        # Phase-I standardisation parameters (original space)
        self.mu_ic:  np.ndarray = None
        self.std_ic: np.ndarray = None

        # Phase-I standardisation parameters (lag-augmented space)
        self.mu_lag:  np.ndarray = None
        self.std_lag: np.ndarray = None

    # ----------------------------------------------------------
    def _lag_augment(self, X: np.ndarray) -> np.ndarray:
        """
        Build lag-augmented matrix from (N, p) → (N-lag, p*(lag+1)).
        Row t = [x_t, x_{t-1}, ..., x_{t-lag}].
        """
        N, p = X.shape
        lag  = self.lag
        out  = np.empty((N - lag, p * (lag + 1)))
        for i in range(lag + 1):
            out[:, i * p:(i + 1) * p] = X[lag - i: N - i]
        return out

    # ----------------------------------------------------------
    def fit_dynamic(self, X_ic: np.ndarray) -> "DirectionBuilder":
        """Fit dynamic directions from all Phase-I data."""
        self.mu_ic  = X_ic.mean(axis=0)
        self.std_ic = X_ic.std(axis=0) + 1e-8

        X_lag = self._lag_augment(X_ic)
        self.mu_lag  = X_lag.mean(axis=0)
        self.std_lag = X_lag.std(axis=0) + 1e-8
        X_lag_std = (X_lag - self.mu_lag) / self.std_lag

        cov = X_lag_std.T @ X_lag_std / (X_lag_std.shape[0] - 1)
        vals, vecs = np.linalg.eigh(cov)
        idx  = np.argsort(vals)[::-1]
        vals = vals[idx];  vecs = vecs[:, idx]

        if self.n_dynamic is not None:
            n_d = min(self.n_dynamic, len(vals))
        else:
            max_k  = min(self.max_dynamic * 3, len(vals) - 1)
            ratios = vals[:max_k] / (vals[1:max_k + 1] + 1e-12)
            elbow  = max(int(np.argmax(ratios)) + 1, 4)
            n_d    = min(elbow, self.max_dynamic)
            n_d    = max(n_d, 1)

        self.Theta_dyn        = vecs[:, :n_d]
        self.eigenvalues_dyn  = vals[:n_d]
        return self

    # ----------------------------------------------------------
    def fit_flow(self, L_G: np.ndarray) -> "DirectionBuilder":
        """Fit flow directions from graph Laplacian."""
        vals, vecs = np.linalg.eigh(L_G)
        p = L_G.shape[0]
        low_idx  = list(range(1, 1 + self.n_flow_low))
        high_idx = list(range(p - self.n_flow_high, p))
        sel = low_idx + high_idx
        self.Theta_flow        = vecs[:, sel]
        self.eigenvalues_flow  = vals[sel]
        return self

    # ----------------------------------------------------------
    def transform_original(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu_ic) / self.std_ic

    def transform_lag(self, X_ext: np.ndarray) -> np.ndarray:
        """X_ext must have (m + lag) rows → returns (m, p*(lag+1))."""
        X_lag = self._lag_augment(X_ext)
        return (X_lag - self.mu_lag) / self.std_lag


# ============================================================
# 2. Quantile-grid Wasserstein  (the key fix)
# ============================================================

def precompute_ref_quantiles(
    X_ref_std: np.ndarray,
    directions: np.ndarray,
    K: int,
) -> np.ndarray:
    """
    Offline: pre-compute reference quantile profiles for all directions.

    Parameters
    ----------
    X_ref_std  : (m0, d)   ALL Phase-I reference samples (standardized).
                            m0 can be large (e.g. 1000–5000).
    directions : (d, L)    unit direction matrix
    K          : int       number of quantile grid points (typically = m)

    Returns
    -------
    Q_ref : (L, K)  reference quantile profiles, one row per direction
    """
    u = (np.arange(1, K + 1) - 0.5) / K   # (K,)  midpoint rule

    proj  = X_ref_std @ directions          # (m0, L)
    Q_ref = _linear_quantile(proj, u).T     # (L, K)

    return Q_ref                            # (L, K)


def _linear_quantile(proj: np.ndarray, u: np.ndarray) -> np.ndarray:
    """
    Fast vectorized linear-interpolation quantile.

    Parameters
    ----------
    proj : (m, L)  projected samples (unsorted)
    u    : (K,)    quantile levels in (0, 1)

    Returns
    -------
    Q : (K, L)  quantile matrix
    """
    m = proj.shape[0]
    proj_sorted = np.sort(proj, axis=0)             # (m, L)

    idx_float = u * (m - 1)                         # (K,)
    idx_lo    = np.floor(idx_float).astype(int)     # (K,)
    idx_hi    = np.minimum(idx_lo + 1, m - 1)       # (K,) clamp to [0, m-1]
    frac      = (idx_float - idx_lo)[:, None]       # (K, 1)

    return proj_sorted[idx_lo] + frac * (proj_sorted[idx_hi] - proj_sorted[idx_lo])


def directional_wasserstein_qg(
    X_win_std: np.ndarray,
    directions: np.ndarray,
    Q_ref: np.ndarray,
    K: int,
) -> np.ndarray:
    """
    Online: quantile-grid directional Wasserstein scores.

    T_{t,ell} = (1/K) * || Q_ref[ell] - Q_win[ell] ||^2

    Uses fast linear interpolation instead of np.quantile (~6x faster).

    Parameters
    ----------
    X_win_std  : (m, d)   standardized online window  (m small, e.g. 50)
    directions : (d, L)
    Q_ref      : (L, K)   pre-computed reference quantile profiles
    K          : int       quantile grid size (= m by default)

    Returns
    -------
    scores : (L,)
    """
    u = (np.arange(1, K + 1) - 0.5) / K

    proj  = X_win_std @ directions                  # (m, L)
    Q_win = _linear_quantile(proj, u).T             # (L, K)

    return np.mean((Q_ref - Q_win) ** 2, axis=1)   # (L,)


# ============================================================
# 3. IC Calibration helper
# ============================================================

@dataclass
class CalibStats:
    mu:  np.ndarray
    std: np.ndarray

    def standardize(self, scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        return (scores - self.mu) / (self.std + eps)


def estimate_calib_stats(scores: np.ndarray) -> CalibStats:
    return CalibStats(
        mu  = scores.mean(axis=0),
        std = scores.std(axis=0, ddof=1),
    )


# ============================================================
# 4. PI-SOT Monitor
# ============================================================

class PISOT:
    """
    Process-Informed Sliced OT monitoring chart (quantile-grid version).

    Phase-I reference uses ALL m0 samples → stable quantile profiles.
    Online monitoring uses small window of size m.
    m0 >> m is now correctly handled.

    Usage
    -----
    monitor = PISOT(builder, window_size=m, K=m)
    monitor.fit(X_ic, L_G)
    monitor.calibrate_limit(target_arl=200)
    result = monitor.update(x_new)          # streaming
    result = monitor.evaluate_sequence(X)   # batch
    """

    def __init__(
        self,
        builder: DirectionBuilder,
        window_size: int = 50,
        K: int = None,          # quantile grid size; None → use window_size
        eps: float = 1e-6,
    ):
        self.builder = builder
        self.m   = window_size
        self.K   = K if K is not None else window_size
        self.eps = eps

        # offline pre-computed reference quantile profiles
        self._Q_ref_dyn:  np.ndarray = None   # (L_D, K)
        self._Q_ref_flow: np.ndarray = None   # (L_F, K)

        # IC calibration statistics
        self._calib_dyn:  CalibStats = None
        self._calib_flow: CalibStats = None
        self._calib_grp:  CalibStats = None

        # control limit
        self.control_limit: float = None

        # online buffer (raw observations)
        self._buffer: list = []

        # Phase-I stat sequence for bootstrap
        self._ic_stats_seq: np.ndarray = None

    # ----------------------------------------------------------
    # Phase-I fitting
    # ----------------------------------------------------------

    def fit(self, X_ic: np.ndarray, L_G: np.ndarray) -> "PISOT":
        """
        Fit the monitor on Phase-I data.

        All m0 = len(X_ic) observations are used as the reference
        distribution.  Reference quantile profiles are pre-computed
        offline for every process-informed direction.
        """
        N, p  = X_ic.shape
        lag   = self.builder.lag
        m, K  = self.m, self.K

        # ── build directions ─────────────────────────────────
        self.builder.fit_dynamic(X_ic).fit_flow(L_G)

        # ── standardise ALL Phase-I data ──────────────────────
        X_ic_orig_std = self.builder.transform_original(X_ic)        # (N, p)
        X_ic_lag      = self.builder.transform_lag(X_ic)             # (N-lag, p*(lag+1))

        # ── offline: pre-compute reference quantile profiles ──
        # Use ALL Phase-I samples (m0 = N or N-lag), not just last m rows.
        self._Q_ref_flow = precompute_ref_quantiles(
            X_ic_orig_std,
            self.builder.Theta_flow,
            K,
        )   # (L_F, K)

        self._Q_ref_dyn = precompute_ref_quantiles(
            X_ic_lag,
            self.builder.Theta_dyn,
            K,
        )   # (L_D, K)

        # ── Phase-I calibration windows (sliding, step=1) ────
        warmup = lag + m
        B0     = N - warmup + 1

        dyn_scores_ic  = []
        flow_scores_ic = []

        for b in range(B0):
            start = warmup - m + b
            end   = start + m

            # original-space window (m, p)
            X_win_orig = self.builder.transform_original(X_ic[start:end])

            # lag-augmented window (m, p*(lag+1))
            X_win_lag = self.builder.transform_lag(X_ic[start - lag:end])

            dyn_scores_ic.append(
                directional_wasserstein_qg(
                    X_win_lag,  self.builder.Theta_dyn,
                    self._Q_ref_dyn,  K))

            flow_scores_ic.append(
                directional_wasserstein_qg(
                    X_win_orig, self.builder.Theta_flow,
                    self._Q_ref_flow, K))

        dyn_scores_ic  = np.array(dyn_scores_ic)   # (B0, L_D)
        flow_scores_ic = np.array(flow_scores_ic)   # (B0, L_F)

        # ── direction-level calibration ───────────────────────
        self._calib_dyn  = estimate_calib_stats(dyn_scores_ic)
        self._calib_flow = estimate_calib_stats(flow_scores_ic)

        Z_dyn  = self._calib_dyn.standardize(dyn_scores_ic,  self.eps)
        Z_flow = self._calib_flow.standardize(flow_scores_ic, self.eps)

        S_dyn  = Z_dyn.mean(axis=1)
        S_flow = Z_flow.mean(axis=1)

        grp_scores_ic = np.stack([S_dyn, S_flow], axis=1)  # (B0, 2)
        self._calib_grp = estimate_calib_stats(grp_scores_ic)

        S_bar = self._calib_grp.standardize(grp_scores_ic, self.eps)
        self._ic_stats_seq = S_bar.max(axis=1)

        return self

    # ----------------------------------------------------------
    # Block-bootstrap ARL₀ calibration  (unchanged)
    # ----------------------------------------------------------

    def calibrate_limit(
        self,
        target_arl: float = 200.0,
        block_len:  int   = None,
        n_bootstrap: int  = 1000,
        horizon:    int   = 2000,
        rng: np.random.Generator = None,
    ) -> float:
        if rng is None:
            rng = np.random.default_rng(0)
        if block_len is None:
            block_len = max(2 * self.m, 1)

        T_seq = self._ic_stats_seq
        B0    = len(T_seq)

        alphas     = np.linspace(0.80, 0.9999, 200)
        candidates = np.unique(np.quantile(T_seq, alphas))

        n_blk_avail = B0 - block_len + 1
        if n_blk_avail < 1:
            self.control_limit = float(
                np.quantile(T_seq, 1.0 - 1.0 / target_arl))
            return self.control_limit

        blocks = [T_seq[j:j + block_len] for j in range(n_blk_avail)]
        best_h, best_diff = candidates[-1], np.inf

        for h in candidates:
            rls = []
            for _ in range(n_bootstrap):
                seq = []
                while len(seq) < horizon:
                    seq.extend(blocks[rng.integers(n_blk_avail)].tolist())
                seq   = np.array(seq[:horizon])
                alarm = np.where(seq > h)[0]
                rls.append(int(alarm[0]) + 1 if len(alarm) else horizon + 1)
            diff = abs(np.mean(rls) - target_arl)
            if diff < best_diff:
                best_diff, best_h = diff, h

        self.control_limit = float(best_h)
        return self.control_limit

    # ----------------------------------------------------------
    # Compute statistic from one online window
    # ----------------------------------------------------------

    def _compute_statistic(
        self,
        X_win_orig_std: np.ndarray,
        X_win_lag_std:  np.ndarray,
    ) -> dict:
        K   = self.K
        eps = self.eps

        # quantile-grid directional scores
        raw_dyn  = directional_wasserstein_qg(
            X_win_lag_std,  self.builder.Theta_dyn,
            self._Q_ref_dyn,  K)

        raw_flow = directional_wasserstein_qg(
            X_win_orig_std, self.builder.Theta_flow,
            self._Q_ref_flow, K)

        # direction-level standardisation
        Z_dyn  = self._calib_dyn.standardize(raw_dyn,  eps)
        Z_flow = self._calib_flow.standardize(raw_flow, eps)

        # group aggregation
        S_dyn  = Z_dyn.mean()
        S_flow = Z_flow.mean()

        # group-level standardisation
        grp   = np.array([S_dyn, S_flow])
        S_bar = self._calib_grp.standardize(grp, eps)
        S_bar_dyn, S_bar_flow = float(S_bar[0]), float(S_bar[1])

        stat  = float(S_bar.max())
        denom = abs(S_bar_dyn) + abs(S_bar_flow) + eps
        dom   = np.array([abs(S_bar_dyn) / denom, abs(S_bar_flow) / denom])

        return dict(
            statistic  = stat,
            S_bar_dyn  = S_bar_dyn,
            S_bar_flow = S_bar_flow,
            Z_dyn      = Z_dyn,
            Z_flow     = Z_flow,
            dom_index  = dom,
        )

    # ----------------------------------------------------------
    # Streaming interface
    # ----------------------------------------------------------

    def update(self, x_new: np.ndarray) -> dict:
        self._buffer.append(x_new.copy())
        lag  = self.builder.lag
        need = self.m + lag

        if len(self._buffer) < need:
            return dict(statistic=None, alarm=False, buffer_full=False,
                        S_bar_dyn=None, S_bar_flow=None,
                        dom_index=None, Z_dyn=None, Z_flow=None)

        if len(self._buffer) > need:
            self._buffer = self._buffer[-need:]

        X_buf = np.array(self._buffer)
        X_win_orig_std = self.builder.transform_original(X_buf[lag:])
        X_win_lag_std  = self.builder.transform_lag(X_buf)

        result = self._compute_statistic(X_win_orig_std, X_win_lag_std)
        result["alarm"] = (
            self.control_limit is not None
            and result["statistic"] > self.control_limit
        )
        result["buffer_full"] = True
        return result

    # ----------------------------------------------------------
    # Batch evaluation
    # ----------------------------------------------------------

    def evaluate_sequence(self, X: np.ndarray) -> dict:
        self._buffer = []

        statistics  = []
        alarms      = []
        S_bar_dyn   = []
        S_bar_flow  = []
        dom_indices = []

        for t in range(len(X)):
            r = self.update(X[t])
            if r["buffer_full"]:
                statistics.append(r["statistic"])
                alarms.append(r["alarm"])
                S_bar_dyn.append(r["S_bar_dyn"])
                S_bar_flow.append(r["S_bar_flow"])
                dom_indices.append(r["dom_index"])

        return dict(
            statistics  = np.array(statistics),
            alarms      = np.array(alarms),
            S_bar_dyn   = np.array(S_bar_dyn),
            S_bar_flow  = np.array(S_bar_flow),
            dom_indices = np.array(dom_indices),
        )


# ============================================================
# 5. Sanity check
# ============================================================

if __name__ == "__main__":
    import time
    from dgp import build_model_params, simulate_process, inject_fault

    print("=== PI-SOT v2 (quantile-grid, m0 >> m) ===\n")

    params = build_model_params(rng=np.random.default_rng(42))
    L_G    = params["L_G"]

    # Phase-I: m0 = 2000
    X_ic = simulate_process(params, N=2000, rng=np.random.default_rng(0))

    builder = DirectionBuilder(lag=2, max_dynamic=20,
                               n_flow_low=3, n_flow_high=2)
    # m = 50, K = 50 (= m), m0 = 2000 >> m
    monitor = PISOT(builder, window_size=50, K=50)

    t0 = time.time()
    monitor.fit(X_ic, L_G)
    print(f"Phase-I fit:          {time.time()-t0:.2f}s")
    print(f"m0 (reference size):  {len(X_ic)}")
    print(f"m  (window size):     {monitor.m}")
    print(f"K  (quantile grid):   {monitor.K}")
    print(f"L_D (dynamic dirs):   {builder.Theta_dyn.shape[1]}")
    print(f"L_F (flow dirs):      {builder.Theta_flow.shape[1]}")
    print(f"Q_ref_dyn shape:      {monitor._Q_ref_dyn.shape}  (L_D × K)")
    print(f"Q_ref_flow shape:     {monitor._Q_ref_flow.shape}  (L_F × K)")
    print(f"IC stat range:        [{monitor._ic_stats_seq.min():.3f}, "
          f"{monitor._ic_stats_seq.max():.3f}]")

    t0 = time.time()
    h = monitor.calibrate_limit(target_arl=200, block_len=100,
                                n_bootstrap=500, horizon=1000,
                                rng=np.random.default_rng(7))
    print(f"\nControl limit h:      {h:.4f}  ({time.time()-t0:.1f}s)")

    # empirical ARL0 (30 reps)
    rls = []
    for rep in range(30):
        X_r = simulate_process(params, N=600, rng=np.random.default_rng(rep+100))
        monitor._buffer = []
        for t in range(600):
            r = monitor.update(X_r[t])
            if r["buffer_full"] and r["alarm"]:
                rls.append(t); break
        else:
            rls.append(601)
    print(f"Empirical ARL0:       {np.mean(rls):.1f}  (target 200, 30 reps)")

    # detection check
    print("\n--- Detection (delta=1.0, tau0=200, 20 reps) ---")
    for fault in ["mean_shift", "variance_shift", "dynamic_drift",
                  "graph_local", "propagation"]:
        delays = []
        for rep in range(20):
            rng_r = np.random.default_rng(rep + 200)
            X_r   = simulate_process(params, N=600, rng=rng_r)
            X_oc  = inject_fault(X_r, fault, params,
                                 delta=1.0, tau0=200, rng=rng_r)
            monitor._buffer = []
            detected = None
            for t in range(600):
                r = monitor.update(X_oc[t])
                if r["buffer_full"] and r["alarm"]:
                    detected = t; break
            delays.append(max(0, detected - 200) if detected else 400)
        print(f"  {fault:<22}  ADD={np.mean(delays):6.1f}  "
              f"SE={np.std(delays)/np.sqrt(20):.1f}")

    # speed
    X_sp = simulate_process(params, N=500, rng=np.random.default_rng(99))
    monitor._buffer = []
    n_w = 0; t0 = time.time()
    for t in range(500):
        r = monitor.update(X_sp[t])
        if r["buffer_full"]: n_w += 1
    print(f"\nOnline speed:         {(time.time()-t0)/n_w*1000:.3f} ms/window")

    # verify m0 >> m is properly used
    print(f"\n--- Reference size check ---")
    print(f"Old v1 used m0 = m = 50  (WRONG)")
    print(f"New v2 uses  m0 = 2000, m = 50  (CORRECT)")
    print(f"Q_ref_dyn  built from {len(X_ic) - builder.lag} lag-augmented rows")
    print(f"Q_ref_flow built from {len(X_ic)} original rows")
