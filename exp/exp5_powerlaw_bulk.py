"""
Experiment 5: Power-law temporally correlated Wigner ensemble.
Bulk density and non-semicircular deformation.

Tests gamma=0.7 and gamma=0.3 with N=800 and 25 realizations.
Solves the scalar self-consistent equation and compares against semicircle law.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.powerlaw_matrix import generate_powerlaw_matrix, powerlaw_spectral_symbol
from src.self_consistent import solve_sc_eq_powerlaw, semicircle_density
from src.utils import compute_eigenvalues, empirical_density


def run_exp5(
    N: int = 800,
    sigma: float = 1.0,
    gamma_list: list = None,
    eta_per_gamma: dict = None,
    n_realizations: int = 25,
    n_theta: int = 4000,
    T_max: int = 50000,
    n_bins: int = 80,
    seed_base: int = 300,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 5: Power-law bulk density vs semicircle vs self-consistent theory.

    Parameters
    ----------
    N : int
        Matrix size.
    sigma : float
        Variance scale.
    gamma_list : list of float
        Power-law exponents to test.
    eta_per_gamma : dict
        Imaginary regulator eta for each gamma (as in paper).
    n_realizations : int
        Number of realizations per gamma.
    n_theta : int
        Quadrature points for theta.
    T_max : int
        Truncation for Fourier series of f_gamma.
    n_bins : int
        Histogram bins.
    seed_base : int
        Random seed base.
    results_dir : str

    Returns
    -------
    dict with metrics.
    """
    if gamma_list is None:
        gamma_list = [0.7, 0.3]
    if eta_per_gamma is None:
        # Paper: eta=0.03 for gamma=0.7, eta=0.05 for gamma=0.3
        eta_per_gamma = {0.7: 0.03, 0.3: 0.05}

    os.makedirs(results_dir, exist_ok=True)
    metrics = {}

    for gamma in gamma_list:
        print(f"\n--- gamma = {gamma} ---")
        eta = eta_per_gamma.get(gamma, 0.03)
        t0 = time.time()

        # Step 1: Generate matrices and collect eigenvalues
        rng = np.random.default_rng(seed_base + int(gamma * 1000))
        all_evals = []
        for k in range(n_realizations):
            S = generate_powerlaw_matrix(N, gamma, sigma, rng=rng)
            evals = compute_eigenvalues(S)
            all_evals.append(evals)
            if (k + 1) % 5 == 0:
                print(f"  Realization {k+1}/{n_realizations} ({time.time()-t0:.1f}s)")
        all_evals = np.concatenate(all_evals)

        # Step 2: Empirical histogram
        centers, hist = empirical_density(all_evals, n_bins=n_bins, density=True)

        # Step 3: Semicircle reference
        x_sc = np.linspace(-4.0, 4.0, 600)
        sc = semicircle_density(x_sc, sigma=sigma)

        # Step 4: Self-consistent theory
        x_support = np.linspace(np.min(all_evals) - 0.5, np.max(all_evals) + 0.5, 800)
        print(f"  Solving self-consistent equation (eta={eta})...")
        m_vals, sc_dens = solve_sc_eq_powerlaw(
            gamma, x_support, eta, n_theta=n_theta, T_max=T_max, alpha=0.5
        )
        print(f"  Done ({time.time()-t0:.1f}s)")

        # Step 5: Residuals
        sc_at_centers = semicircle_density(centers, sigma=sigma)
        sc_theory_at_centers = np.interp(centers, x_support, sc_dens)
        res_vs_theory = hist - sc_theory_at_centers
        res_vs_sc = hist - sc_at_centers
        mae_theory = float(np.mean(np.abs(res_vs_theory)))
        mae_sc = float(np.mean(np.abs(res_vs_sc)))
        print(f"  MAE vs self-consistent: {mae_theory:.4f}")
        print(f"  MAE vs semicircle:      {mae_sc:.4f}")

        metrics[f"gamma_{gamma}"] = {
            "mae_vs_theory": mae_theory,
            "mae_vs_semicircle": mae_sc,
            "empirical_support_min": float(np.min(all_evals)),
            "empirical_support_max": float(np.max(all_evals)),
            "eta": eta,
        }

        # Step 6: Plot
        fig, axes = plt.subplots(2, 1, figsize=(9, 8))
        ax = axes[0]
        bin_width = (centers[1] - centers[0]) if len(centers) > 1 else 0.1
        ax.bar(centers, hist, width=bin_width * 0.9, alpha=0.55,
               color="steelblue", label="Empirical ESD")
        ax.plot(x_sc, sc, "r-", lw=2, label="Semicircle law")
        ax.plot(x_support, sc_dens, "k-", lw=2, label="Self-consistent theory")
        ax.set_xlabel("x")
        ax.set_ylabel("Density")
        ax.set_title(f"Power-law Wigner bulk density  (gamma={gamma}, N={N}, {n_realizations} real.)")
        ax.legend()
        ax.set_xlim([x_support[0], x_support[-1]])
        ax.set_ylim(bottom=0)

        ax2 = axes[1]
        ax2.plot(centers, res_vs_theory, "k-", lw=1.5, label="Empirical - SC theory")
        ax2.plot(centers, res_vs_sc, "r--", lw=1.5, label="Empirical - Semicircle")
        ax2.axhline(0, color="gray", lw=0.8)
        ax2.set_xlabel("x")
        ax2.set_ylabel("Residual")
        ax2.set_title(f"Residuals (gamma={gamma})")
        ax2.legend()
        ax2.set_xlim([centers[0], centers[-1]])

        plt.tight_layout()
        fname = os.path.join(results_dir, f"exp5_bulk_density_gamma{gamma:.1f}.png")
        plt.savefig(fname, dpi=120)
        plt.close()
        print(f"  Saved {fname}")

    return metrics


if __name__ == "__main__":
    metrics = run_exp5()
    print("\nFinal metrics:", metrics)
