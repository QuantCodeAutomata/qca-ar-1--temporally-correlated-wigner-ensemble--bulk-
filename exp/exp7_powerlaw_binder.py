"""
Experiment 7: Power-law ensemble - Binder-ratio edge crossover and direct self-consistent
edge tracking across gamma=1.

Two independent analyses:
Part A: Monte Carlo Binder-ratio R(N,gamma) = E[lambda_max(2N)] / E[lambda_max(N)]
Part B: Direct self-consistent edge tracking of tau_0(gamma)

AR(1) cross-validation: verify edge-tracking algorithm recovers tau_0(rho=0.5) ~ 2.4650.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.powerlaw_matrix import (
    generate_powerlaw_matrix,
    powerlaw_spectral_symbol,
    powerlaw_spectral_symbol_exact,
)
from src.self_consistent import (
    solve_sc_density,
    solve_sc_eq_ar1,
    ar1_exact_edge,
    semicircle_density,
    ar1_spectral_symbol,
)
from src.utils import compute_eigenvalues


# Paper-reported edge values for reference
PAPER_TAU0 = {
    1.50: 2.473,
    1.30: None,
    1.20: None,
    1.10: 3.553,
    1.05: None,
    1.02: None,
    1.01: 4.07,
    0.99: 4.20,
    0.95: None,
    0.90: None,
    0.85: None,
    0.80: None,
    0.75: None,
    0.70: 7.50,
}


def detect_edge_eta_ratio(
    f_vals: np.ndarray,
    d_theta: float,
    x_grid: np.ndarray,
    eta1: float = 0.01,
    eta2: float = 0.02,
    inside_ratio_threshold: float = 0.70,
    max_iter: int = 4000,
    tol: float = 1e-11,
    alpha: float = 0.4,
) -> float:
    """
    Estimate the right spectral edge using the eta-ratio operational criterion.

    Inside the support, Im m(x+i*eta) converges to a nonzero limit as eta → 0,
    so rho(eta1) / rho(eta2) ≈ 1.  Outside the support, Im m ∝ eta, so
    rho(eta1) / rho(eta2) ≈ eta1/eta2.

    The edge is located at the rightmost x satisfying

        rho(eta1, x) / rho(eta2, x) > inside_ratio_threshold

    where the default threshold of 0.70 bisects [eta1/eta2, 1] = [0.5, 1].

    Parameters
    ----------
    f_vals : np.ndarray
        Spectral symbol on the theta quadrature grid.
    d_theta : float
        Quadrature step (2*pi / n_theta).
    x_grid : np.ndarray
        Ordered real-axis evaluation points.
    eta1, eta2 : float
        Two imaginary regulators with eta1 < eta2.  Default: 0.01 and 0.02.
    inside_ratio_threshold : float
        Ratio above which a point is classified as inside the support.
    max_iter : int
        Max fixed-point iterations per x value.
    tol : float
        Convergence tolerance.
    alpha : float
        Damping.

    Returns
    -------
    float
        Estimated right edge tau_0.  Returns nan if no inside-support point found.
    """
    from src.self_consistent import solve_sc_at_z

    inside_mask = np.zeros(len(x_grid), dtype=bool)
    m_prev1 = None
    m_prev2 = None
    for idx, x in enumerate(x_grid):
        z1 = complex(x, eta1)
        z2 = complex(x, eta2)
        # Use previous m as warm start for continuation
        init1 = m_prev1 if m_prev1 is not None else -1.0 / z1
        init2 = m_prev2 if m_prev2 is not None else -1.0 / z2
        m1, _ = solve_sc_at_z(z1, f_vals, d_theta, m_init=init1,
                               max_iter=max_iter, tol=tol, alpha=alpha)
        m2, _ = solve_sc_at_z(z2, f_vals, d_theta, m_init=init2,
                               max_iter=max_iter, tol=tol, alpha=alpha)
        m_prev1 = m1
        m_prev2 = m2
        rho1 = np.imag(m1) / np.pi
        rho2 = np.imag(m2) / np.pi
        ratio = rho1 / rho2 if rho2 > 1e-14 else 0.0
        inside_mask[idx] = ratio > inside_ratio_threshold

    if not np.any(inside_mask):
        return float("nan")
    last_inside = int(np.where(inside_mask)[0][-1])
    # Return the x value just past the last inside-support point
    next_idx = min(last_inside + 1, len(x_grid) - 1)
    return float(x_grid[next_idx])


def detect_edge_from_density(
    x_grid: np.ndarray,
    density: np.ndarray,
    eta: float,
    threshold: float = 1e-3,
) -> float:
    """
    Estimate right spectral edge as the rightmost x where density > threshold.

    Note: this simple threshold can underestimate the edge near the spectral
    boundary where the density is small but non-zero.  Prefer
    ``detect_edge_eta_ratio`` when accuracy matters.

    Parameters
    ----------
    x_grid : np.ndarray
    density : np.ndarray
    eta : float
        Imaginary regulator used (for documentation).
    threshold : float
        Density threshold below which we consider we are outside the support.

    Returns
    -------
    float
        Estimated right edge tau_0.
    """
    above = density > threshold
    if not np.any(above):
        return float("nan")
    last_idx = np.where(above)[0][-1]
    return float(x_grid[min(last_idx + 1, len(x_grid) - 1)])


def solve_and_detect_edge_powerlaw(
    gamma: float,
    eta1: float = 0.01,
    eta2: float = 0.02,
    n_theta: int = 4000,
    T_max: int = 50000,
    x_max: float = 20.0,
    n_x: int = 400,
) -> float:
    """
    Solve the self-consistent equation and detect the right edge for power-law model.

    For gamma > 1 the spectral symbol is computed exactly via Hurwitz-zeta
    aliasing (no truncation error).  For gamma <= 1 the truncated Fourier sum
    is used and instability / non-convergence is expected.

    Edge detection uses the eta-ratio operational criterion:
    inside the support Im m is eta-independent; outside it scales as eta.

    Parameters
    ----------
    gamma : float
        Power-law decay exponent.
    eta1, eta2 : float
        Two regulators (eta1 < eta2) for the ratio test.
    n_theta : int
        Quadrature points for theta integration.
    T_max : int
        Fourier truncation (only used when gamma <= 1).
    x_max : float
        Upper bound of x search range.
    n_x : int
        Grid resolution.

    Returns
    -------
    float
        Estimated tau_0(gamma). Returns nan on failure or instability.
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    d_theta = theta[1] - theta[0]

    if gamma > 1.0:
        # Exact symbol — no truncation error
        f_vals = powerlaw_spectral_symbol_exact(gamma, theta)
    else:
        f_vals = powerlaw_spectral_symbol(gamma, theta, T_max=T_max)

    x_grid = np.linspace(0.0, x_max, n_x)
    try:
        tau0 = detect_edge_eta_ratio(
            f_vals, d_theta, x_grid, eta1=eta1, eta2=eta2,
            inside_ratio_threshold=0.70,
        )
    except Exception:
        return float("nan")
    return tau0


def validate_ar1_edge_detection() -> dict:
    """
    Cross-validate edge detection on AR(1) model at rho=0.5.

    Uses the eta-ratio criterion (which has no threshold ambiguity).
    Expected: tau_0(0.5) ~ 2.4650.
    """
    rho = 0.5
    n_theta = 4000
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    d_theta = theta[1] - theta[0]
    f_vals = ar1_spectral_symbol(rho, theta)

    x_grid = np.linspace(0.0, 5.0, 400)
    tau0_detected = detect_edge_eta_ratio(
        f_vals, d_theta, x_grid, eta1=0.01, eta2=0.02,
        inside_ratio_threshold=0.70,
    )
    tau0_exact = ar1_exact_edge(rho)

    return {
        "rho": rho,
        "tau0_exact": tau0_exact,
        "tau0_detected": tau0_detected,
        "error": abs(tau0_detected - tau0_exact),
    }


def run_binder_ratio_analysis(
    gamma_grid: list = None,
    N_pairs: list = None,
    n_real_small: int = 100,
    n_real_large: int = 20,
    sigma: float = 1.0,
    seed_base: int = 400,
) -> dict:
    """
    Part A: Monte Carlo Binder-ratio R(N,gamma) = E[lambda_max(2N)] / E[lambda_max(N)].

    Parameters
    ----------
    gamma_grid : list of float
    N_pairs : list of int
        Base sizes N; we compute both N and 2N.
    n_real_small : int
        Realizations for smaller N.
    n_real_large : int
        Realizations for larger N.
    sigma : float
    seed_base : int

    Returns
    -------
    dict with Binder ratios.
    """
    if gamma_grid is None:
        gamma_grid = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
    if N_pairs is None:
        N_pairs = [256, 512]

    binder_results = {}
    for N in N_pairs:
        binder_results[N] = {}
        for gamma in gamma_grid:
            means = {}
            for Nval in [N, 2 * N]:
                n_real = n_real_small if Nval <= 512 else n_real_large
                rng = np.random.default_rng(seed_base + int(gamma * 1000) + Nval)
                lmax_list = []
                for _ in range(n_real):
                    S = generate_powerlaw_matrix(Nval, gamma, sigma, rng=rng)
                    evals = compute_eigenvalues(S)
                    lmax_list.append(evals[-1])
                means[Nval] = float(np.mean(lmax_list))
                print(f"  gamma={gamma:.2f}, N={Nval}: E[lambda_max]={means[Nval]:.4f}")

            ratio = means[2 * N] / means[N] if means[N] != 0 else float("nan")
            binder_results[N][gamma] = {"E_lmax_N": means[N], "E_lmax_2N": means[2 * N], "ratio": ratio}
            print(f"  -> R(N={N},gamma={gamma:.2f}) = {ratio:.4f}")

    return binder_results


def run_exp7(
    gamma_list_binder: list = None,
    N_list_binder: list = None,
    gamma_list_edge: list = None,
    sigma: float = 1.0,
    seed_base: int = 400,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 7: Binder-ratio analysis + self-consistent edge tracking.

    Parameters
    ----------
    gamma_list_binder : list of float
    N_list_binder : list of int
    gamma_list_edge : list of float
    sigma : float
    seed_base : int
    results_dir : str

    Returns
    -------
    dict with results.
    """
    if gamma_list_binder is None:
        gamma_list_binder = [0.6, 0.8, 1.0, 1.2, 1.5, 2.0]
    if N_list_binder is None:
        N_list_binder = [256, 512]  # feasible sizes
    if gamma_list_edge is None:
        gamma_list_edge = [1.50, 1.30, 1.20, 1.10, 1.05, 1.02, 1.01, 0.99, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70]

    os.makedirs(results_dir, exist_ok=True)

    print("=== Exp 7: Power-law Binder Ratio + Self-consistent Edge ===")

    # Validation: AR(1) edge detection
    print("\n--- AR(1) edge detection validation ---")
    val = validate_ar1_edge_detection()
    print(f"  rho=0.5: exact={val['tau0_exact']:.4f}, detected={val['tau0_detected']:.4f}, "
          f"error={val['error']:.4f}")

    # Part A: Binder-ratio (limited to feasible N)
    print("\n--- Part A: Binder Ratio ---")
    binder_results = run_binder_ratio_analysis(
        gamma_grid=gamma_list_binder,
        N_pairs=N_list_binder,
        sigma=sigma,
        seed_base=seed_base,
    )

    # Part B: Direct self-consistent edge tracking
    print("\n--- Part B: Direct edge tracking ---")
    print("    (gamma > 1: exact Hurwitz-zeta symbol; gamma <= 1: truncated, instability expected)")
    edge_results = {}
    for gamma in gamma_list_edge:
        print(f"  gamma = {gamma:.2f}...")
        t0 = time.time()
        # For gamma >> 1 the edge is near 2; for gamma near 1 it grows large.
        # Use a wide x_max and fine grid for accuracy.
        x_max_g = 30.0 if gamma < 1.1 else 15.0
        tau0 = solve_and_detect_edge_powerlaw(
            gamma,
            eta1=0.008, eta2=0.016,
            n_theta=3000,
            T_max=20000,          # only used for gamma <= 1
            x_max=x_max_g,
            n_x=400,
        )
        ref = PAPER_TAU0.get(gamma, None)
        print(f"    tau0 = {tau0:.3f}  (paper ref: {ref})  ({time.time()-t0:.1f}s)")
        edge_results[gamma] = {
            "tau0_direct": tau0,
            "paper_ref": ref,
        }

    # Summary table
    edge_table = pd.DataFrame([
        {"gamma": g, "tau0_direct": edge_results[g]["tau0_direct"],
         "paper_ref": edge_results[g]["paper_ref"]}
        for g in gamma_list_edge
    ])
    print("\n--- Edge Summary ---")
    print(edge_table.to_string(index=False))
    edge_table.to_csv(os.path.join(results_dir, "exp7_edge_table.csv"), index=False)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: Binder ratio vs gamma
    for N in N_list_binder:
        gammas = sorted(binder_results[N].keys())
        ratios = [binder_results[N][g]["ratio"] for g in gammas]
        axes[0].plot(gammas, ratios, "o-", label=f"N={N}")
    axes[0].axvline(1.0, color="r", ls="--", lw=1, label="gamma=1")
    axes[0].set_xlabel("gamma")
    axes[0].set_ylabel("R(N,gamma) = E[lmax(2N)] / E[lmax(N)]")
    axes[0].set_title("Binder ratio (smooth crossover expected)")
    axes[0].legend()

    # Panel 2: Direct tau_0 vs gamma
    valid_gammas = [g for g in gamma_list_edge if not np.isnan(edge_results[g]["tau0_direct"])]
    valid_tau0 = [edge_results[g]["tau0_direct"] for g in valid_gammas]
    axes[1].plot(valid_gammas, valid_tau0, "o-", label="Direct SC edge")
    # Paper reference points
    ref_gammas = [g for g in gamma_list_edge if PAPER_TAU0.get(g) is not None]
    ref_tau0 = [PAPER_TAU0[g] for g in ref_gammas]
    if ref_gammas:
        axes[1].scatter(ref_gammas, ref_tau0, marker="*", s=150, color="r", zorder=5, label="Paper ref")
    axes[1].axvline(1.0, color="gray", ls="--", lw=1)
    axes[1].set_xlabel("gamma")
    axes[1].set_ylabel("tau_0(gamma)")
    axes[1].set_title("Self-consistent edge tau_0(gamma) (smooth through gamma=1)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp7_binder_edge.png"), dpi=120)
    plt.close()

    return {
        "ar1_validation": val,
        "binder_ratios": binder_results,
        "edge_tracking": edge_results,
    }


if __name__ == "__main__":
    metrics = run_exp7()
    print("Done.")
