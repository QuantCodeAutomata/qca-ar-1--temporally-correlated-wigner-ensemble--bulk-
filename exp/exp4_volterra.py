"""
Experiment 4: Degenerate rho=1 limit - Volterra operator collapse and singular-value cascade.

Reproduces the rho=1 degeneration of the AR(1) ensemble into the symmetrized noiseless
Volterra-type model and tests the predicted inverse-index eigenvalue cascade:
lambda_k(S) ~ sqrt(N) / (pi * (k - 1/2))

Direct construction: delta_k ~ N(0,1), eta_k = sum_{l<=k} delta_l, M_ij = eta_{min(i,j)},
S = M / sqrt(N).
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scipy.linalg
import scipy.sparse.linalg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.utils import ols_slope, empirical_density


def generate_volterra_matrix_direct(
    N: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate the degenerate rho=1 Volterra matrix via direct cumsum construction.

    M_ij = eta_{min(i,j)} where eta_k = sum_{l=1}^k delta_l, delta_l ~ N(0,1).
    Returns S = M / sqrt(N).

    Parameters
    ----------
    N : int
        Matrix size.
    rng : np.random.Generator
        Random number generator.

    Returns
    -------
    np.ndarray of shape (N, N)
    """
    delta = rng.standard_normal(N)
    eta = np.cumsum(delta)  # eta[k] = delta[0] + ... + delta[k]
    # M_ij = eta[min(i,j)]  (0-indexed)
    idx = np.arange(N)
    min_idx = np.minimum(idx[:, None], idx[None, :])
    M = eta[min_idx]
    return M / np.sqrt(N)


def generate_volterra_matrix_factored(
    N: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate the degenerate rho=1 Volterra matrix via factored L diag(delta) L^T.

    L is the unit lower-triangular all-ones matrix (L_{ij} = 1 if i >= j).
    M = L @ diag(delta) @ L^T.

    Parameters
    ----------
    N : int
    rng : np.random.Generator

    Returns
    -------
    np.ndarray of shape (N, N)
    """
    delta = rng.standard_normal(N)
    # L @ x for any x: cumulative sum from top (reversed cumsum)
    # L_{ij} = 1[i >= j], so (L @ v)_i = sum_{j=0}^{i} v_j
    L = np.tril(np.ones((N, N)))
    M = L @ np.diag(delta) @ L.T
    return M / np.sqrt(N)


def validate_equivalence(N: int = 50, seed: int = 7) -> float:
    """
    Validate that direct and factored constructions give identical matrices.

    Returns max absolute difference.
    """
    rng1 = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed)
    S1 = generate_volterra_matrix_direct(N, rng1)
    S2 = generate_volterra_matrix_factored(N, rng2)
    return float(np.max(np.abs(S1 - S2)))


def volterra_cascade_prediction(k_array: np.ndarray, N: float) -> np.ndarray:
    """
    Predicted eigenvalue cascade: lambda_k^{pred} = sqrt(N) / (pi * (k - 1/2)).

    k is 1-indexed: k=1 is the largest eigenvalue.

    Parameters
    ----------
    k_array : np.ndarray
        Integer eigenvalue indices starting at 1.
    N : float
        Matrix size.

    Returns
    -------
    np.ndarray
        Predicted eigenvalues.
    """
    return np.sqrt(N) / (np.pi * (k_array - 0.5))


def structured_matvec(delta: np.ndarray, x: np.ndarray) -> np.ndarray:
    """
    Matrix-free matvec for M = L @ diag(delta) @ L^T, returns (M/sqrt(N)) @ x.

    (L @ v)_i = cumsum(v)[i]
    (L^T @ x)_j = sum_{i >= j} x_i = reversed cumsum
    y = L @ (delta * (L^T @ x)) / sqrt(N)

    Parameters
    ----------
    delta : np.ndarray of shape (N,)
        Increment vector.
    x : np.ndarray of shape (N,)
        Input vector.

    Returns
    -------
    np.ndarray of shape (N,)
    """
    N = len(delta)
    # L^T @ x: (L^T)_{j,i} = 1[j <= i], so (L^T @ x)_j = sum_{i=j}^{N-1} x_i
    LTx = np.cumsum(x[::-1])[::-1]
    # diag(delta) @ (L^T @ x)
    d_LTx = delta * LTx
    # L @ d_LTx: cumsum
    M_x = np.cumsum(d_LTx)
    return M_x / np.sqrt(N)


def compute_top_eigenvalues_volterra(
    N: int,
    delta: np.ndarray,
    K: int = 15,
) -> np.ndarray:
    """
    Compute top-K eigenvalues of the Volterra matrix S = M/sqrt(N) using sparse eigsh.

    Parameters
    ----------
    N : int
    delta : np.ndarray of shape (N,)
    K : int

    Returns
    -------
    np.ndarray of shape (K,), descending order.
    """
    def matvec(x: np.ndarray) -> np.ndarray:
        return structured_matvec(delta, x)

    op = scipy.sparse.linalg.LinearOperator((N, N), matvec=matvec, dtype=np.float64)
    vals, _ = scipy.sparse.linalg.eigsh(op, k=K, which="LA", tol=1e-10, maxiter=10 * N)
    return np.sort(vals)[::-1]


def run_exp4(
    N_list: list = None,
    n_realizations: int = 40,
    K: int = 15,
    k_fit_start: int = 3,
    sigma: float = 1.0,
    seed_base: int = 200,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 4: Volterra degenerate matrix cascade.

    Parameters
    ----------
    N_list : list of int
    n_realizations : int
    K : int
        Number of top eigenvalues to track.
    k_fit_start : int
        Start index (1-indexed) for log-log slope regression.
    sigma : float
    seed_base : int
    results_dir : str

    Returns
    -------
    dict with results.
    """
    if N_list is None:
        N_list = [500, 2000, 8000]

    os.makedirs(results_dir, exist_ok=True)

    # Validate equivalence
    max_diff = validate_equivalence(N=50, seed=7)
    print(f"[Validation] Direct vs factored construction max diff: {max_diff:.2e}")
    assert max_diff < 1e-10, "Direct and factored constructions must be identical!"

    print("=== Exp 4: Volterra Degenerate Matrix (rho=1) ===")

    all_avg_evals = {}  # N -> array of shape (K,)

    for N in N_list:
        print(f"\n  N = {N}")
        rng = np.random.default_rng(seed_base + N)
        evals_all = np.zeros((n_realizations, K))
        for k_real in range(n_realizations):
            delta = rng.standard_normal(N)
            if N <= 500:
                # Use dense solver for small N
                S = generate_volterra_matrix_direct(N, np.random.default_rng(seed_base + N + k_real * 997))
                rng_tmp = np.random.default_rng(seed_base + N + k_real * 997)
                delta_r = rng_tmp.standard_normal(N)
                eta = np.cumsum(delta_r)
                idx_m = np.arange(N)
                min_idx = np.minimum(idx_m[:, None], idx_m[None, :])
                M = eta[min_idx] / np.sqrt(N)
                evals_full = scipy.linalg.eigh(M, eigvals_only=True)
                evals_all[k_real] = evals_full[-K:][::-1]
            else:
                # Use matrix-free eigsh
                rng_tmp = np.random.default_rng(seed_base + N + k_real * 997)
                delta_r = rng_tmp.standard_normal(N)
                evals_all[k_real] = compute_top_eigenvalues_volterra(N, delta_r, K)

        avg_evals = np.mean(evals_all, axis=0)
        all_avg_evals[N] = avg_evals

        k_arr = np.arange(1, K + 1)
        pred = volterra_cascade_prediction(k_arr, N)
        print(f"  k:    {k_arr[:8]}")
        print(f"  avg:  {avg_evals[:8].round(3)}")
        print(f"  pred: {pred[:8].round(3)}")

        # Scaled coefficients c_k = lambda_k * (k - 0.5) / sqrt(N)
        c_k = avg_evals * (k_arr - 0.5) / np.sqrt(N)
        print(f"  c_k:  {c_k[:8].round(4)}  (target 1/pi = {1/np.pi:.4f})")

    # Log-log regression over k = k_fit_start..K
    print("\n--- Log-log slopes ---")
    slope_table = []
    for N in N_list:
        avg_evals = all_avg_evals[N]
        k_arr = np.arange(1, K + 1)
        k_fit = k_arr[k_fit_start - 1:]  # k >= k_fit_start
        ev_fit = avg_evals[k_fit_start - 1:]
        slope, intercept = ols_slope(np.log(k_fit), np.log(ev_fit))
        slope_table.append({"N": N, "log_log_slope": slope, "expected": -1.0})
        print(f"  N={N}: slope = {slope:.4f}  (expected ~ -1.0)")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Panel 1: Cascade comparison for all N
    k_arr = np.arange(1, K + 1)
    for N in N_list:
        avg_evals = all_avg_evals[N]
        axes[0].plot(k_arr, avg_evals / np.sqrt(N), "o-", label=f"N={N} avg / sqrt(N)")
    axes[0].plot(k_arr, 1.0 / (np.pi * (k_arr - 0.5)), "k--", lw=2, label="1/(pi*(k-1/2))")
    axes[0].set_xlabel("k (eigenvalue index)")
    axes[0].set_ylabel("lambda_k / sqrt(N)")
    axes[0].set_title("Volterra Cascade: scaled top eigenvalues")
    axes[0].legend(fontsize=8)

    # Panel 2: log-log plot
    for N in N_list:
        avg_evals = all_avg_evals[N]
        axes[1].loglog(k_arr, avg_evals, "o-", label=f"N={N}")
    # Reference slope -1
    axes[1].loglog(k_arr, k_arr[0] * all_avg_evals[N_list[0]][0] / k_arr.astype(float), "k--",
                   lw=1, label="slope -1 ref")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("lambda_k (log)")
    axes[1].set_title("Log-log: lambda_k vs k")
    axes[1].legend(fontsize=8)

    # Panel 3: c_k = lambda_k * (k-0.5) / sqrt(N)
    for N in N_list:
        avg_evals = all_avg_evals[N]
        c_k = avg_evals * (k_arr - 0.5) / np.sqrt(N)
        axes[2].plot(k_arr, c_k, "o-", label=f"N={N}")
    axes[2].axhline(1.0 / np.pi, color="k", ls="--", lw=1.5, label=f"1/pi={1/np.pi:.4f}")
    axes[2].set_xlabel("k"); axes[2].set_ylabel("c_k = lambda_k*(k-0.5)/sqrt(N)")
    axes[2].set_title("Scaled cascade coefficient c_k")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp4_volterra_cascade.png"), dpi=120)
    plt.close()

    print(f"\nSaved exp4 plots to {results_dir}/")

    return {
        "slope_table": slope_table,
        "avg_eigenvalues": {N: all_avg_evals[N].tolist() for N in N_list},
        "construction_validation_max_diff": max_diff,
    }


if __name__ == "__main__":
    metrics = run_exp4()
    print("Done.")
