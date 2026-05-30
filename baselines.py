"""
baselines.py
------------
All competing monitoring methods for the PI-SOT simulation study.

Every method exposes a unified interface:
    method.fit(X_ic)                  — Phase-I fitting + IC calibration
    method.calibrate_limit(target_arl, ...)  — block-bootstrap ARL₀ control
    method.evaluate_sequence(X)       — return per-time statistics & alarms

Methods implemented
-------------------
Classical MSPM:
    HotellingT2     — Mahalanobis-distance chart
    PCAT2           — PCA score T² chart
    PCAQ            — PCA reconstruction SPE / Q chart
    DPCA            — Dynamic PCA (lag-augmented) T² + Q chart

Distributional baselines:
    MMDChart        — Maximum Mean Discrepancy (RBF kernel, median heuristic)
    EnergyChart     — Energy distance
    RandomSOT       — Sliced OT with random unit-sphere directions
    FullOT          — Full 2-Wasserstein via POT (Earth Mover's Distance)
    SinkhornOT      — Entropic-regularized OT via Sinkhorn iterations (POT)
"""

import numpy as np
import warnings
from abc import ABC, abstractmethod
from sklearn.decomposition import PCA
import ot  # Python Optimal Transport


# ============================================================
# Base class
# ============================================================

class BaseMonitor(ABC):
    """Abstract base class for all monitoring methods."""

    def __init__(self, window_size: int = 50):
        self.m = window_size
        self.control_limit: float = None
        self._ic_stats_seq: np.ndarray = None  # Phase-I statistic sequence

    # ----------------------------------------------------------
    # Must implement
    # ----------------------------------------------------------

    @abstractmethod
    def fit(self, X_ic: np.ndarray) -> "BaseMonitor":
        """Phase-I fitting. Returns self."""

    @abstractmethod
    def _statistic(
        self,
        X_ref: np.ndarray,
        X_win: np.ndarray,
    ) -> float:
        """Compute monitoring statistic for one window pair."""

    # ----------------------------------------------------------
    # Shared: IC calibration sequence
    # ----------------------------------------------------------

    def _build_ic_seq(self, X_ic: np.ndarray) -> np.ndarray:
        """
        Slide a window over Phase-I data and compute statistic at each step.
        Uses last-m block as reference window (same as PI-SOT convention).
        """
        N = len(X_ic)
        ref_start = N - self.m
        X_ref = X_ic[ref_start:]

        stats = []
        for start in range(N - 2 * self.m + 1):
            end = start + self.m
            T = self._statistic(X_ref, X_ic[start:end])
            stats.append(T)
        return np.array(stats)

    # ----------------------------------------------------------
    # Shared: block-bootstrap ARL₀ calibration
    # ----------------------------------------------------------

    def calibrate_limit(
        self,
        target_arl: float = 200.0,
        block_len: int = None,
        n_bootstrap: int = 1000,
        horizon: int = 2000,
        rng: np.random.Generator = None,
    ) -> float:
        if rng is None:
            rng = np.random.default_rng(0)
        if block_len is None:
            block_len = max(2 * self.m, 1)

        T_seq = self._ic_stats_seq
        B0 = len(T_seq)

        alphas = np.linspace(0.80, 0.9999, 200)
        candidates = np.unique(np.quantile(T_seq, alphas))

        n_blocks_avail = B0 - block_len + 1
        if n_blocks_avail < 1:
            self.control_limit = float(
                np.quantile(T_seq, 1.0 - 1.0 / target_arl))
            return self.control_limit

        blocks = [T_seq[j:j + block_len] for j in range(n_blocks_avail)]

        best_h, best_diff = candidates[-1], np.inf
        for h in candidates:
            rls = []
            for _ in range(n_bootstrap):
                seq = []
                while len(seq) < horizon:
                    seq.extend(
                        blocks[rng.integers(n_blocks_avail)].tolist())
                seq = np.array(seq[:horizon])
                alarm = np.where(seq > h)[0]
                rls.append(int(alarm[0]) + 1 if len(alarm) else horizon + 1)
            diff = abs(np.mean(rls) - target_arl)
            if diff < best_diff:
                best_diff, best_h = diff, h

        self.control_limit = float(best_h)
        return self.control_limit

    # ----------------------------------------------------------
    # Shared: evaluate a Phase-II sequence
    # ----------------------------------------------------------

    def evaluate_sequence(self, X: np.ndarray) -> dict:
        """
        Slide window over X and return per-step statistics and alarms.
        X_ref is the same reference window used during fit().
        """
        N = len(X)
        statistics, alarms = [], []

        for start in range(N - self.m + 1):
            T = self._statistic(self._X_ref, X[start:start + self.m])
            statistics.append(T)
            alarms.append(
                self.control_limit is not None and T > self.control_limit)

        return dict(
            statistics=np.array(statistics),
            alarms=np.array(alarms),
        )


# ============================================================
# Helper: standardise with Phase-I mean/std
# ============================================================

def _standardize(X: np.ndarray, mu: np.ndarray, sig: np.ndarray) -> np.ndarray:
    return (X - mu) / (sig + 1e-8)


# ============================================================
# Classical MSPM methods
# ============================================================

class HotellingT2(BaseMonitor):
    """
    Classical Hotelling T² chart.
    T²(x) = (x - µ₀)ᵀ Σ₀⁻¹ (x - µ₀)
    Window statistic = mean T² over the window.
    """

    def fit(self, X_ic: np.ndarray) -> "HotellingT2":
        self._mu = X_ic.mean(axis=0)
        cov = np.cov(X_ic.T)
        # regularize for numerical stability
        cov += np.eye(cov.shape[0]) * 1e-6 * np.trace(cov) / cov.shape[0]
        self._Sigma_inv = np.linalg.inv(cov)

        N = len(X_ic)
        self._X_ref = X_ic[N - self.m:]
        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    def _statistic(self, X_ref, X_win):
        diff = X_win - self._mu          # (m, p)
        t2 = np.einsum('ni,ij,nj->n', diff, self._Sigma_inv, diff)
        return float(t2.mean())


class PCAT2(BaseMonitor):
    """
    PCA-T² chart: Hotelling T² in the principal subspace.
    """

    def __init__(self, window_size: int = 50, var_threshold: float = 0.85):
        super().__init__(window_size)
        self.var_threshold = var_threshold

    def fit(self, X_ic: np.ndarray) -> "PCAT2":
        self._mu = X_ic.mean(axis=0)
        self._sig = X_ic.std(axis=0) + 1e-8
        X_std = _standardize(X_ic, self._mu, self._sig)

        pca = PCA()
        pca.fit(X_std)
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        n_comp = int(np.searchsorted(cum_var, self.var_threshold)) + 1
        n_comp = max(n_comp, 1)

        self._pca = PCA(n_components=n_comp)
        self._pca.fit(X_std)
        # eigenvalues of kept components
        self._lambdas = self._pca.explained_variance_  # (n_comp,)

        N = len(X_ic)
        self._X_ref = X_ic[N - self.m:]
        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    def _statistic(self, X_ref, X_win):
        X_std = _standardize(X_win, self._mu, self._sig)
        scores = self._pca.transform(X_std)            # (m, n_comp)
        # T² = sum_k (score_k² / lambda_k), averaged over window
        t2 = np.sum(scores ** 2 / self._lambdas, axis=1)
        return float(t2.mean())


class PCAQ(BaseMonitor):
    """
    PCA-Q (SPE) chart: squared prediction error in the residual subspace.
    Q(x) = ||x_std - x̂_std||²
    """

    def __init__(self, window_size: int = 50, var_threshold: float = 0.85):
        super().__init__(window_size)
        self.var_threshold = var_threshold

    def fit(self, X_ic: np.ndarray) -> "PCAQ":
        self._mu = X_ic.mean(axis=0)
        self._sig = X_ic.std(axis=0) + 1e-8
        X_std = _standardize(X_ic, self._mu, self._sig)

        pca = PCA()
        pca.fit(X_std)
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        n_comp = int(np.searchsorted(cum_var, self.var_threshold)) + 1
        n_comp = max(n_comp, 1)

        self._pca = PCA(n_components=n_comp)
        self._pca.fit(X_std)

        N = len(X_ic)
        self._X_ref = X_ic[N - self.m:]
        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    def _statistic(self, X_ref, X_win):
        X_std = _standardize(X_win, self._mu, self._sig)
        X_rec = self._pca.inverse_transform(self._pca.transform(X_std))
        spe = np.sum((X_std - X_rec) ** 2, axis=1)
        return float(spe.mean())


class DPCA(BaseMonitor):
    """
    Dynamic PCA chart: PCA on lag-augmented observations.
    Combines T² and Q statistics via max of standardized scores.
    """

    def __init__(
        self,
        window_size: int = 50,
        lag: int = 2,
        var_threshold: float = 0.85,
    ):
        super().__init__(window_size)
        self.lag = lag
        self.var_threshold = var_threshold

    def _lag_augment(self, X: np.ndarray) -> np.ndarray:
        N, p = X.shape
        lag = self.lag
        rows = N - lag
        X_lag = np.empty((rows, p * (lag + 1)))
        for i in range(lag + 1):
            X_lag[:, i * p:(i + 1) * p] = X[lag - i:N - i]
        return X_lag

    def fit(self, X_ic: np.ndarray) -> "DPCA":
        X_lag = self._lag_augment(X_ic)
        self._mu_lag = X_lag.mean(axis=0)
        self._sig_lag = X_lag.std(axis=0) + 1e-8
        X_std = _standardize(X_lag, self._mu_lag, self._sig_lag)

        pca = PCA()
        pca.fit(X_std)
        cum_var = np.cumsum(pca.explained_variance_ratio_)
        n_comp = int(np.searchsorted(cum_var, self.var_threshold)) + 1
        n_comp = max(n_comp, 1)

        self._pca = PCA(n_components=n_comp)
        self._pca.fit(X_std)
        self._lambdas = self._pca.explained_variance_

        N = len(X_ic)
        self._X_ref = X_ic[N - self.m:]
        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    def _window_to_lag(self, X_win: np.ndarray) -> np.ndarray:
        """X_win must contain (m + lag) rows; returns (m, p*(lag+1))."""
        return self._lag_augment(X_win)

    def _statistic_from_lag(self, X_lag_std: np.ndarray) -> float:
        scores = self._pca.transform(X_lag_std)
        t2 = np.sum(scores ** 2 / self._lambdas, axis=1).mean()
        X_rec = self._pca.inverse_transform(scores)
        q  = np.sum((X_lag_std - X_rec) ** 2, axis=1).mean()
        return float(max(t2, q))

    def _statistic(self, X_ref, X_win):
        # X_win here is just the (m,p) window; we need to handle lag internally
        # Fall back to non-lag version if buffer not available
        X_std = _standardize(X_win, self._mu_lag[:X_win.shape[1]],
                              self._sig_lag[:X_win.shape[1]])
        return float(np.sum(X_std ** 2, axis=1).mean())

    # Override evaluate_sequence to handle lag properly
    def evaluate_sequence(self, X: np.ndarray) -> dict:
        N = len(X)
        lag = self.lag
        statistics, alarms = [], []

        for start in range(lag, N - self.m + 1):
            X_ext = X[start - lag:start + self.m]       # (m+lag, p)
            X_lag = self._lag_augment(X_ext)             # (m, p*(lag+1))
            X_std = _standardize(X_lag, self._mu_lag, self._sig_lag)
            T = self._statistic_from_lag(X_std)
            statistics.append(T)
            alarms.append(
                self.control_limit is not None and T > self.control_limit)

        return dict(statistics=np.array(statistics), alarms=np.array(alarms))

    def _build_ic_seq(self, X_ic: np.ndarray) -> np.ndarray:
        N = len(X_ic)
        lag = self.lag
        stats = []
        for start in range(lag, N - self.m + 1):
            X_ext = X_ic[start - lag:start + self.m]
            X_lag = self._lag_augment(X_ext)
            X_std = _standardize(X_lag, self._mu_lag, self._sig_lag)
            stats.append(self._statistic_from_lag(X_std))
        return np.array(stats)


# ============================================================
# Distributional baselines
# ============================================================

class MMDChart(BaseMonitor):
    """
    MMD-based monitoring chart using RBF kernel with median-heuristic bandwidth.
    MMD²(P, Q) = E[k(x,x')] - 2E[k(x,y)] + E[k(y,y')]
    """

    def fit(self, X_ic: np.ndarray) -> "MMDChart":
        N = len(X_ic)
        self._X_ref = X_ic[N - self.m:]
        # bandwidth: median heuristic on Phase-I data
        subsample = X_ic[::max(1, N // 500)]  # at most 500 points
        dists = np.sum(
            (subsample[:, None, :] - subsample[None, :, :]) ** 2, axis=-1)
        self._bw = float(np.median(dists[dists > 0])) * 0.5 + 1e-8
        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    def _rbf(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Compute RBF kernel matrix K(X, Y)."""
        diff = X[:, None, :] - Y[None, :, :]          # (n, m, p)
        sq = np.sum(diff ** 2, axis=-1)                 # (n, m)
        return np.exp(-sq / self._bw)

    def _statistic(self, X_ref, X_win):
        m = len(X_ref)
        Kxx = self._rbf(X_ref, X_ref)
        Kyy = self._rbf(X_win, X_win)
        Kxy = self._rbf(X_ref, X_win)
        # unbiased estimator (zero diagonal)
        np.fill_diagonal(Kxx, 0.0)
        np.fill_diagonal(Kyy, 0.0)
        mmd2 = (Kxx.sum() / (m * (m - 1))
                + Kyy.sum() / (m * (m - 1))
                - 2 * Kxy.mean())
        return float(mmd2)


class EnergyChart(BaseMonitor):
    """
    Energy distance monitoring chart.
    E(P,Q) = 2·E[||x-y||] - E[||x-x'||] - E[||y-y'||]
    """

    def fit(self, X_ic: np.ndarray) -> "EnergyChart":
        N = len(X_ic)
        self._X_ref = X_ic[N - self.m:]
        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    @staticmethod
    def _mean_pairwise_dist(X: np.ndarray, Y: np.ndarray) -> float:
        diff = X[:, None, :] - Y[None, :, :]
        return float(np.sqrt(np.sum(diff ** 2, axis=-1)).mean())

    def _statistic(self, X_ref, X_win):
        e_xy = self._mean_pairwise_dist(X_ref, X_win)
        e_xx = self._mean_pairwise_dist(X_ref, X_ref)
        e_yy = self._mean_pairwise_dist(X_win, X_win)
        return float(2 * e_xy - e_xx - e_yy)


class RandomSOT(BaseMonitor):
    """
    Random Sliced OT chart: same number of directions as PI-SOT but
    drawn uniformly from the unit sphere.
    """

    def __init__(
        self,
        window_size: int = 50,
        n_directions: int = 9,     # matches L_D + L_F of PI-SOT default
        seed: int = 0,
    ):
        super().__init__(window_size)
        self.n_directions = n_directions
        self.seed = seed

    def fit(self, X_ic: np.ndarray) -> "RandomSOT":
        N, p = X_ic.shape
        rng = np.random.default_rng(self.seed)
        raw = rng.standard_normal((p, self.n_directions))
        self._directions = raw / np.linalg.norm(raw, axis=0, keepdims=True)

        self._mu = X_ic.mean(axis=0)
        self._sig = X_ic.std(axis=0) + 1e-8
        self._X_ref = _standardize(X_ic[N - self.m:], self._mu, self._sig)

        self._ic_stats_seq = self._build_ic_seq(X_ic)
        return self

    def _statistic(self, X_ref, X_win):
        # X_ref may be raw or already std depending on caller
        # always re-standardize here for consistency
        X_ref_std = _standardize(X_ref, self._mu, self._sig) \
            if X_ref.mean() > 1.0 else X_ref
        X_win_std = _standardize(X_win, self._mu, self._sig)

        proj_ref = X_ref_std @ self._directions    # (m, L)
        proj_win = X_win_std @ self._directions

        L = self._directions.shape[1]
        m = len(proj_ref)
        total = 0.0
        for ell in range(L):
            z0 = np.sort(proj_ref[:, ell])
            z1 = np.sort(proj_win[:, ell])
            total += np.sum((z0 - z1) ** 2) / m
        return float(total / L)

    def _build_ic_seq(self, X_ic: np.ndarray, stride: int = 10) -> np.ndarray:
        N = len(X_ic)
        stats = []
        X_ref_std = _standardize(X_ic[N - self.m:], self._mu, self._sig)
        for start in range(0, N - 2 * self.m + 1, stride):
            end = start + self.m
            T = self._statistic(X_ref_std, X_ic[start:end])
            stats.append(T)
        return np.array(stats)

    def evaluate_sequence(self, X: np.ndarray) -> dict:
        N = len(X)
        statistics, alarms = [], []
        for start in range(N - self.m + 1):
            T = self._statistic(self._X_ref, X[start:start + self.m])
            statistics.append(T)
            alarms.append(
                self.control_limit is not None and T > self.control_limit)
        return dict(statistics=np.array(statistics), alarms=np.array(alarms))


class FullOT(BaseMonitor):
    """
    Full 2-Wasserstein OT chart using the POT library (exact LP).
    Ground cost: squared Euclidean distance.
    Warning: O(m³) per window — slow for large m.
    """

    def fit(self, X_ic: np.ndarray, ic_stride: int = 10) -> "FullOT":
        N = len(X_ic)
        self._mu = X_ic.mean(axis=0)
        self._sig = X_ic.std(axis=0) + 1e-8
        self._X_ref = _standardize(X_ic[N - self.m:], self._mu, self._sig)
        self._ic_stats_seq = self._build_ic_seq(X_ic, stride=ic_stride)
        return self

    def _statistic(self, X_ref, X_win):
        X_ref_std = _standardize(X_ref, self._mu, self._sig) \
            if X_ref.mean() > 0.5 else X_ref
        X_win_std = _standardize(X_win, self._mu, self._sig)

        m = len(X_ref_std)
        a = np.ones(m) / m
        b = np.ones(m) / m
        M = ot.dist(X_ref_std, X_win_std, metric='sqeuclidean')
        return float(ot.emd2(a, b, M))

    def _build_ic_seq(self, X_ic: np.ndarray, stride: int = 10) -> np.ndarray:
        N = len(X_ic)
        stats = []
        X_ref_std = _standardize(X_ic[N - self.m:], self._mu, self._sig)
        for start in range(0, N - 2 * self.m + 1, stride):
            end = start + self.m
            T = self._statistic(X_ref_std, X_ic[start:end])
            stats.append(T)
        return np.array(stats)

    def evaluate_sequence(self, X: np.ndarray) -> dict:
        N = len(X)
        statistics, alarms = [], []
        for start in range(N - self.m + 1):
            T = self._statistic(self._X_ref, X[start:start + self.m])
            statistics.append(T)
            alarms.append(
                self.control_limit is not None and T > self.control_limit)
        return dict(statistics=np.array(statistics), alarms=np.array(alarms))


class SinkhornOT(BaseMonitor):
    """
    Entropic-regularized OT (Sinkhorn) chart via POT.
    Faster than exact OT; trades accuracy for speed via regularization ε.
    """

    def __init__(
        self,
        window_size: int = 50,
        reg: float = 0.1,
        max_iter: int = 1000,
    ):
        super().__init__(window_size)
        self.reg = reg
        self.max_iter = max_iter

    def fit(self, X_ic: np.ndarray, ic_stride: int = 10) -> "SinkhornOT":
        N = len(X_ic)
        self._mu = X_ic.mean(axis=0)
        self._sig = X_ic.std(axis=0) + 1e-8
        self._X_ref = _standardize(X_ic[N - self.m:], self._mu, self._sig)
        self._ic_stats_seq = self._build_ic_seq(X_ic, stride=ic_stride)
        return self

    def _statistic(self, X_ref, X_win):
        X_ref_std = _standardize(X_ref, self._mu, self._sig) \
            if X_ref.mean() > 0.5 else X_ref
        X_win_std = _standardize(X_win, self._mu, self._sig)

        m = len(X_ref_std)
        a = np.ones(m) / m
        b = np.ones(m) / m
        M = ot.dist(X_ref_std, X_win_std, metric='sqeuclidean')
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ot.sinkhorn2(a, b, M, reg=self.reg,
                                  numItermax=self.max_iter)
        val = result[0] if hasattr(result, '__len__') else result
        return float(val)

    def _build_ic_seq(self, X_ic: np.ndarray, stride: int = 10) -> np.ndarray:
        N = len(X_ic)
        stats = []
        X_ref_std = _standardize(X_ic[N - self.m:], self._mu, self._sig)
        for start in range(0, N - 2 * self.m + 1, stride):
            end = start + self.m
            T = self._statistic(X_ref_std, X_ic[start:end])
            stats.append(T)
        return np.array(stats)

    def evaluate_sequence(self, X: np.ndarray) -> dict:
        N = len(X)
        statistics, alarms = [], []
        for start in range(N - self.m + 1):
            T = self._statistic(self._X_ref, X[start:start + self.m])
            statistics.append(T)
            alarms.append(
                self.control_limit is not None and T > self.control_limit)
        return dict(statistics=np.array(statistics), alarms=np.array(alarms))


# ============================================================
# Registry: all methods with default hyper-parameters
# ============================================================

def build_all_methods(
    window_size: int = 50,
    lag: int = 2,
    n_directions_sot: int = 9,
    var_threshold: float = 0.85,
) -> dict:
    """
    Return an ordered dict of all baseline monitors.
    Keys match the paper's Table 1 row names.
    """
    return {
        "Hotelling T2": HotellingT2(window_size),
        "PCA-T2":       PCAT2(window_size, var_threshold),
        "PCA-Q":        PCAQ(window_size, var_threshold),
        "DPCA":         DPCA(window_size, lag, var_threshold),
        "MMD":          MMDChart(window_size),
        "Energy":       EnergyChart(window_size),
        "Random SOT":   RandomSOT(window_size, n_directions_sot),
        "Full OT":      FullOT(window_size),
        "Sinkhorn OT":  SinkhornOT(window_size),
    }


# ============================================================
# Sanity check
# ============================================================

if __name__ == "__main__":
    import time
    from dgp import build_model_params, simulate_process, inject_fault

    print("=== Baselines Sanity Check ===\n")

    rng_m = np.random.default_rng(42)
    rng_d = np.random.default_rng(0)
    params = build_model_params(rng=rng_m)

    N_IC = 2000
    X_ic  = simulate_process(params, N=N_IC, rng=rng_d)
    X_ph2 = simulate_process(params, N=600,  rng=np.random.default_rng(1))

    methods = build_all_methods(window_size=50, lag=2)

    print(f"{'Method':<14} {'Fit(s)':>7} {'Cal(s)':>7} "
          f"{'ms/win':>8} {'IC ARL₀':>9} {'ADD_mean':>10}")
    print("-" * 62)

    for name, method in methods.items():
        # ----- fit -----
        t0 = time.time()
        method.fit(X_ic)
        t_fit = time.time() - t0

        # ----- calibrate (few bootstrap for speed) -----
        t0 = time.time()
        method.calibrate_limit(
            target_arl=200, n_bootstrap=200,
            horizon=1000, rng=np.random.default_rng(7))
        t_cal = time.time() - t0

        # ----- online speed -----
        t0 = time.time()
        res_ic = method.evaluate_sequence(X_ph2)
        t_eval = (time.time() - t0) / len(res_ic["statistics"]) * 1000

        # ----- empirical ARL₀ (10 reps) -----
        rls = []
        for rep in range(10):
            X_r = simulate_process(params, N=600,
                                   rng=np.random.default_rng(rep + 50))
            r = method.evaluate_sequence(X_r)
            idx = np.where(r["alarms"])[0]
            rls.append(int(idx[0]) if len(idx) else 601)
        arl0_emp = np.mean(rls)

        # ----- detection delay on mean shift -----
        delays = []
        for rep in range(10):
            rng_r = np.random.default_rng(rep + 100)
            X_r  = simulate_process(params, N=600, rng=rng_r)
            X_oc = inject_fault(X_r, "mean_shift", params,
                                delta=1.0, tau0=200, rng=rng_r)
            r = method.evaluate_sequence(X_oc)
            idx = np.where(r["alarms"])[0]
            detected = int(idx[0]) if len(idx) else 600
            delays.append(max(0, detected - 200 + method.m - 1))
        add = np.mean(delays)

        print(f"{name:<14} {t_fit:>7.2f} {t_cal:>7.1f} "
              f"{t_eval:>8.3f} {arl0_emp:>9.1f} {add:>10.1f}")
