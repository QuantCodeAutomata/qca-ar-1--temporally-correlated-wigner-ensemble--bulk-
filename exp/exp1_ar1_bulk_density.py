"""
Experiment 1: AR(1) temporally correlated Wigner ensemble.
Bulk density deformation and scalar self-consistent law.

Methodology:
1. Generate symmetric Gaussian AR(1) matrices (N=800, 25 realizations).
2. Compute empirical spectral density.
3. Solve scalar self-consistent equation for m(z).
4. Compare with semicircle law.
5. Plot empirical histogram, theory, and semicircle + residuals.
"""

import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ar1_matrix import generate_ar1_matrix
from src.self_consistent import (
    solve_sc_eq_ar1,
    semicircle_density,
    ar1_spectral_symbol,
)
from src.utils import empirical_density, compute_eigenvalues


def run_exp1(
    N: int = 800,
    sigma: float = 1.0,
    rho_list: list = None,
    n_realizations: int = 25,
    eta: float = 0.02,
    n_theta: int = 4000,
    n_bins: int = 80,
    seed_base: int = 0,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 1: AR(1) bulk density vs semicircle vs self-consistent theory.

    Parameters
    ----------
    N : int
        Matrix size.
    sigma : float
        Variance scale.
    rho_list : list of float
        AR(1) correlation values to test.
    n_realizations : int
        Number of independent matrix realizations per rho.
    eta : float
        Imaginary regulator for self-consistent equation.
    n_theta : int
        Quadrature points for theta integral.
    n_bins : int
        Histogram bins.
    seed_base : int
        Base random seed.
    results_dir : str
        Directory to save plots and metrics.

    Returns
    -------
    dict
        Metrics: for each rho, residuals vs theory and vs semicircle.
    """
    if rho_list is None:
        rho_list = [0.0, 0.5, 0.8]
    os.makedirs(results_dir, exist_ok=True)

    metrics = {}

    for rho in rho_list:
        print(f"\n--- rho = {rho} ---")
        t0 = time.time()

        # Step 1: Generate matrices and collect eigenvalues
        rng = np.random.default_rng(seed_base + int(rho * 1000))
        all_evals = []
        for k in range(n_realizations):
            S = generate_ar1_matrix(N, rho, sigma, rng=rng)
            evals = compute_eigenvalues(S)
            all_evals.append(evals)
        all_evals = np.concatenate(all_evals)
        print(f"  Eigenvalues computed ({n_realizations} realizations, {time.time()-t0:.1f}s)")

        # Step 2: Empirical histogram
        centers, hist = empirical_density(all_evals, n_bins=n_bins, density=True)

        # Step 3: Semicircle benchmark
        x_theory = np.linspace(-4.0, 4.0, 800)
        sc = semicircle_density(x_theory, sigma=sigma)

        # Step 4: Self-consistent theory
        # Extend x range to cover the deformed support
        x_support = np.linspace(np.min(all_evals) - 0.3, np.max(all_evals) + 0.3, 800)
        m_vals, sc_density = solve_sc_eq_ar1(
            rho, x_support, eta, n_theta=n_theta, alpha=0.5
        )
        print(f"  Self-consistent eq solved ({time.time()-t0:.1f}s)")

        # Step 5: Residuals (interpolate theory to histogram centers)
        sc_at_centers = semicircle_density(centers, sigma=sigma)
        # Interpolate self-consistent density to histogram centers
        sc_theory_at_centers = np.interp(centers, x_support, sc_density)

        res_vs_theory = hist - sc_theory_at_centers
        res_vs_sc = hist - sc_at_centers

        mae_theory = float(np.mean(np.abs(res_vs_theory)))
        mae_sc = float(np.mean(np.abs(res_vs_sc)))
        print(f"  MAE vs self-consistent: {mae_theory:.4f}")
        print(f"  MAE vs semicircle:      {mae_sc:.4f}")

        metrics[f"rho_{rho}"] = {
            "mae_vs_theory": mae_theory,
            "mae_vs_semicircle": mae_sc,
            "empirical_support_min": float(np.min(all_evals)),
            "empirical_support_max": float(np.max(all_evals)),
        }

        # Step 6: Plots
        fig, axes = plt.subplots(2, 1, figsize=(9, 8))
        ax = axes[0]
        ax.bar(centers, hist, width=(centers[1] - centers[0]) * 0.9,
               alpha=0.55, color="steelblue", label="Empirical ESD")
        ax.plot(x_theory, sc, "r-", lw=2, label="Semicircle law")
        ax.plot(x_support, sc_density, "k-", lw=2, label="Self-consistent theory")
        ax.set_xlabel("x")
        ax.set_ylabel("Density")
        ax.set_title(f"AR(1) Wigner bulk density  (rho={rho}, N={N}, {n_realizations} realizations)")
        ax.legend()
        ax.set_xlim([x_support[0], x_support[-1]])
        ax.set_ylim(bottom=0)

        ax2 = axes[1]
        ax2.plot(centers, res_vs_theory, "k-", lw=1.5, label="Empirical - SC theory")
        ax2.plot(centers, res_vs_sc, "r--", lw=1.5, label="Empirical - Semicircle")
        ax2.axhline(0, color="gray", lw=0.8)
        ax2.set_xlabel("x")
        ax2.set_ylabel("Residual")
        ax2.set_title(f"Residuals (rho={rho})")
        ax2.legend()
        ax2.set_xlim([centers[0], centers[-1]])

        plt.tight_layout()
        fname = os.path.join(results_dir, f"exp1_bulk_density_rho{rho:.1f}.png")
        plt.savefig(fname, dpi=120)
        plt.close()
        print(f"  Saved {fname}")

    # Validate rho=0 covariance structure
    print("\n--- Validating AR(1) covariance structure (rho=0) ---")
    from src.ar1_matrix import validate_ar1_covariance
    cov_check = validate_ar1_covariance(N=20, rho=0.3, sigma=1.0, n_realizations=3000, seed=99)
    print(f"  Max within-row covariance error: {cov_check['max_within_row_error']:.5f}")
    print(f"  Max cross-row covariance error:  {cov_check['max_cross_row_error']:.5f}")
    metrics["covariance_validation"] = cov_check

    # Optional boundedness check near edge
    print("\n--- Boundedness check near edge ---")
    for rho_edge in [0.0, 0.3, 0.5]:
        for eta_small in [0.02, 0.01, 0.005, 0.003]:
            x_edge = np.array([2.5 if rho_edge == 0.0 else (1 + rho_edge) / (1 - rho_edge) * 1.2])
            m_vals_e, _ = solve_sc_eq_ar1(rho_edge, x_edge, eta_small, n_theta=2000, alpha=0.5)
            print(f"  rho={rho_edge}, eta={eta_small:.3f}: |m| = {abs(m_vals_e[0]):.4f}")

    return metrics


if __name__ == "__main__":
    metrics = run_exp1()
    print("\nFinal metrics:", metrics)
