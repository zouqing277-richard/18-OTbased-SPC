"""
dgp.py
------
Data Generating Process (DGP) for the PI-SOT simulation study.

Model:
    z_t = A z_{t-1} + eta_t,   eta_t ~ N(0, Q)
    x_t = C z_t + eps_t,       eps_t ~ N(0, sigma^2 * R_G)

Graph structure: block-chain graph with K units, each containing
p // K variables. Within-unit edges = 1.0, between adjacent units = a_between.
"""

import numpy as np
from scipy.linalg import block_diag


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_block_chain_graph(p: int, K: int, a_between: float = 0.3) -> np.ndarray:
    """
    Build the weighted adjacency matrix for a block-chain graph.

    Parameters
    ----------
    p          : total number of observed variables
    K          : number of process units
    a_between  : edge weight between adjacent units

    Returns
    -------
    A_G : (p, p) weighted adjacency matrix (symmetric, zero diagonal)
    """
    assert p % K == 0, "p must be divisible by K"
    unit_size = p // K
    A_G = np.zeros((p, p))

    for k in range(K):
        s = k * unit_size
        e = s + unit_size
        # within-unit: fully connected with weight 1
        A_G[s:e, s:e] = 1.0
        np.fill_diagonal(A_G[s:e, s:e], 0.0)  # no self-loops

        # between adjacent units
        if k < K - 1:
            s2 = (k + 1) * unit_size
            e2 = s2 + unit_size
            A_G[s:e, s2:e2] = a_between
            A_G[s2:e2, s:e] = a_between

    return A_G


def build_laplacian(A_G: np.ndarray) -> np.ndarray:
    """Compute unnormalized graph Laplacian L = D - A."""
    D = np.diag(A_G.sum(axis=1))
    return D - A_G


def build_graph_covariance(L_G: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """
    R_G = (I + rho * L_G)^{-1}
    Ensures variables close on the graph have stronger noise correlation.
    """
    p = L_G.shape[0]
    return np.linalg.inv(np.eye(p) + rho * L_G)


# ---------------------------------------------------------------------------
# Model parameter construction
# ---------------------------------------------------------------------------

def build_model_params(
    p: int = 40,
    q: int = 4,
    K: int = 5,
    a_between: float = 0.3,
    rho_G: float = 0.5,
    sigma2: float = 1.0,
    target_spectral_radius: float = 0.8,
    rng: np.random.Generator = None,
) -> dict:
    """
    Build and return all model parameters.

    Returns a dict with keys:
        A, Q, C, sigma2, R_G, L_G, A_G, p, q, K
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # --- latent transition matrix A (stable) ---
    A_raw = rng.standard_normal((q, q)) * 0.5
    sr = np.max(np.abs(np.linalg.eigvals(A_raw)))
    A = A_raw / (sr + 1e-8) * target_spectral_radius

    # --- latent noise covariance Q ---
    Q_sqrt = rng.standard_normal((q, q)) * 0.3
    Q = Q_sqrt @ Q_sqrt.T + np.eye(q) * 0.1
    Q = Q / np.trace(Q)  # normalize

    # --- loading matrix C (random, thin) ---
    C_raw = rng.standard_normal((p, q))
    # orthonormalize columns for cleaner structure
    C, _ = np.linalg.qr(C_raw)
    C = C[:, :q]

    # --- graph structure ---
    A_G = build_block_chain_graph(p, K, a_between)
    L_G = build_laplacian(A_G)
    R_G = build_graph_covariance(L_G, rho_G)

    return dict(A=A, Q=Q, C=C, sigma2=sigma2,
                R_G=R_G, L_G=L_G, A_G=A_G,
                p=p, q=q, K=K)


# ---------------------------------------------------------------------------
# Data simulation
# ---------------------------------------------------------------------------

def simulate_process(
    params: dict,
    N: int,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    Simulate N in-control observations.

    Returns
    -------
    X : (N, p) array of observations
    """
    if rng is None:
        rng = np.random.default_rng(0)

    A, Q, C = params["A"], params["Q"], params["C"]
    sigma2, R_G = params["sigma2"], params["R_G"]
    p, q = params["p"], params["q"]

    # Cholesky factors for efficient sampling
    L_Q = np.linalg.cholesky(Q + np.eye(q) * 1e-10)
    L_R = np.linalg.cholesky(sigma2 * R_G + np.eye(p) * 1e-10)

    X = np.zeros((N, p))
    z = np.zeros(q)

    for t in range(N):
        eta = L_Q @ rng.standard_normal(q)
        z = A @ z + eta
        eps = L_R @ rng.standard_normal(p)
        X[t] = C @ z + eps

    return X


# ---------------------------------------------------------------------------
# Fault injection
# ---------------------------------------------------------------------------

def inject_fault(
    X_ic: np.ndarray,
    fault_case: str,
    params: dict,
    delta: float,
    tau0: int,
    rng: np.random.Generator = None,
    **kwargs,
) -> np.ndarray:
    """
    Inject a fault into an in-control sequence starting at tau0.

    Parameters
    ----------
    X_ic      : (N, p) in-control observations (Phase-II length)
    fault_case: one of 'mean_shift', 'variance_shift', 'dynamic_drift',
                'latent_shift', 'graph_local', 'propagation'
    params    : model parameter dict
    delta     : fault magnitude
    tau0      : fault onset index (0-based)
    kwargs    : extra parameters per fault type

    Returns
    -------
    X_oc : (N, p) array with fault injected after tau0
    """
    if rng is None:
        rng = np.random.default_rng(1)

    X_oc = X_ic.copy()
    N, p = X_ic.shape
    K = params["K"]
    unit_size = p // K

    if fault_case == "mean_shift":
        # Case I: x_t^OC = x_t + delta * 1_p
        X_oc[tau0:] += delta

    elif fault_case == "variance_shift":
        # Case II: replace obs noise with scaled version
        # Re-simulate the fault period with larger variance
        A, Q, C = params["A"], params["Q"], params["C"]
        R_G = params["R_G"]
        sigma2_oc = (1 + delta) * params["sigma2"]
        L_R_oc = np.linalg.cholesky(sigma2_oc * R_G + np.eye(p) * 1e-10)
        L_Q = np.linalg.cholesky(Q + np.eye(params["q"]) * 1e-10)

        # re-simulate latent from last IC state
        z = np.zeros(params["q"])
        for t in range(tau0, N):
            eta = L_Q @ rng.standard_normal(params["q"])
            z = A @ z + eta
            eps = L_R_oc @ rng.standard_normal(p)
            X_oc[t] = C @ z + eps

    elif fault_case == "dynamic_drift":
        # Case III: z_t^OC = (A + dA) z_{t-1} + eta
        alpha = kwargs.get("alpha", delta)
        A_oc = params["A"] + rng.standard_normal(params["A"].shape) * alpha
        # ensure stability
        sr = np.max(np.abs(np.linalg.eigvals(A_oc)))
        if sr >= 1.0:
            A_oc = A_oc / (sr + 1e-8) * 0.95

        Q, C, R_G = params["Q"], params["C"], params["R_G"]
        sigma2 = params["sigma2"]
        L_Q = np.linalg.cholesky(Q + np.eye(params["q"]) * 1e-10)
        L_R = np.linalg.cholesky(sigma2 * R_G + np.eye(p) * 1e-10)
        z = np.zeros(params["q"])
        for t in range(tau0, N):
            eta = L_Q @ rng.standard_normal(params["q"])
            z = A_oc @ z + eta
            eps = L_R @ rng.standard_normal(p)
            X_oc[t] = C @ z + eps

    elif fault_case == "latent_shift":
        # Case IV: z_t^OC = z_t + delta * e_1
        # Add delta * C[:,0] to observations (approximate effect)
        shift = delta * params["C"][:, 0]
        X_oc[tau0:] += shift

    elif fault_case == "graph_local":
        # Case V: shift variables in unit k_fault
        k_fault = kwargs.get("k_fault", 2)  # default: 3rd unit (0-indexed)
        s = k_fault * unit_size
        e = s + unit_size
        X_oc[tau0:, s:e] += delta

    elif fault_case == "propagation":
        # Case VI: fault starts at U_0, decays with graph distance
        k_start = kwargs.get("k_start", 0)
        tau_G = kwargs.get("tau_G", 2.0)
        a_growth = kwargs.get("a_growth", 0.05)

        # graph distance: for block-chain, dist(unit i, unit j) = |i - j|
        # variable j is in unit (j // unit_size)
        unit_of_var = np.arange(p) // unit_size
        graph_dist = np.abs(unit_of_var - k_start).astype(float)
        spatial_decay = np.exp(-graph_dist / tau_G)  # (p,)

        for t in range(tau0, N):
            delta_t = delta * (1 - np.exp(-a_growth * (t - tau0)))
            X_oc[t] += delta_t * spatial_decay

    else:
        raise ValueError(f"Unknown fault_case: {fault_case}")

    return X_oc


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    params = build_model_params(rng=rng)

    print("=== DGP Sanity Check ===")
    print(f"A spectral radius : {np.max(np.abs(np.linalg.eigvals(params['A']))):.4f}")
    print(f"R_G shape         : {params['R_G'].shape}")
    print(f"R_G eigenvalues   : min={np.linalg.eigvalsh(params['R_G']).min():.4f}, "
          f"max={np.linalg.eigvalsh(params['R_G']).max():.4f}")

    X_ic = simulate_process(params, N=2000, rng=rng)
    print(f"\nPhase-I data shape: {X_ic.shape}")
    print(f"Mean (should ≈ 0) : {X_ic.mean():.4f}")
    print(f"Std  (should ≈ 1) : {X_ic.std():.4f}")

    # test each fault
    X_phase2 = simulate_process(params, N=600, rng=rng)
    for fc in ["mean_shift", "variance_shift", "dynamic_drift",
               "latent_shift", "graph_local", "propagation"]:
        X_oc = inject_fault(X_phase2, fc, params, delta=1.0, tau0=200, rng=rng)
        diff = np.abs(X_oc[200:] - X_phase2[200:]).mean()
        print(f"  {fc:<20} post-fault mean |diff|: {diff:.4f}")
