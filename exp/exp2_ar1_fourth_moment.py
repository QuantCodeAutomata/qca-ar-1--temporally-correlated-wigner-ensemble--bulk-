"""
Experiment 2: AR(1) ensemble - exact fourth moment and correlation-induced bulk deformation.

Validates: mu_4(rho) = 2*sigma^4 + (4/3)*sigma^4*rho^2/(1-rho^2)
Shows: mu_4 exceeds 2 for rho != 0, diverges as rho -> 1^-.
Uses Monte Carlo estimates of (1/N) Tr(S^4) vs exact formula.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ar1_matrix import generate_ar1_matrix
from src.utils import compute_eigenvalues


def theoretical_mu4_ar1(rho: float, sigma: float = 1.0) -> float:
    """
    Exact asymptotic fourth moment of the AR(1) Wigner ensemble.

    mu_4(rho) = 2*sigma^4 + (4/3)*sigma^4 * rho^2 / (1 - rho^2)

    Reduces to 2 at rho=0 (semicircle value).

    Parameters
    ----------
    rho : float
        AR(1) correlation.
    sigma : float
        Variance scale.

    Returns
    -------
    float
        Asymptotic fourth moment.
    """
    return 2.0 * sigma ** 4 + (4.0 / 3.0) * sigma ** 4 * rho ** 2 / (1.0 - rho ** 2)


def empirical_fourth_moment(
    S: np.ndarray,
    use_eigenvalues: bool = True,
) -> float:
    """
    Compute normalized empirical fourth moment (1/N) * Tr(S^4).

    Parameters
    ----------
    S : np.ndarray of shape (N, N)
    use_eigenvalues : bool
        If True, compute from eigenvalues: (1/N)*sum(lambda_i^4).
        Otherwise, use direct matrix product Tr(S@S@S@S).

    Returns
    -------
    float
    """
    N = S.shape[0]
    if use_eigenvalues:
        evals = compute_eigenvalues(S)
        return float(np.sum(evals ** 4) / N)
    else:
        S2 = S @ S
        return float(np.trace(S2 @ S2) / N)


def run_exp2(
    rho_main: list = None,
    rho_divergence: list = None,
    N_list: list = None,
    n_realizations: int = 300,
    sigma: float = 1.0,
    seed_base: int = 42,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 2: AR(1) fourth moment analysis.

    Parameters
    ----------
    rho_main : list of float
        Main rho grid for comparison.
    rho_divergence : list of float
        Near-unit-root rho values for divergence analysis.
    N_list : list of int
        Matrix sizes.
    n_realizations : int
        Realizations per parameter pair.
    sigma : float
        Variance scale.
    seed_base : int
        Random seed base.
    results_dir : str
        Output directory.

    Returns
    -------
    dict
        Metrics per rho.
    """
    if rho_main is None:
        rho_main = [0.0, 0.3, 0.5, 0.7]
    if rho_divergence is None:
        rho_divergence = [0.8, 0.9, 0.95, 0.98]
    if N_list is None:
        N_list = [256, 512, 1024]

    os.makedirs(results_dir, exist_ok=True)

    all_rho = rho_main + rho_divergence
    results_table = []

    # Monte Carlo estimates for main rho values across N
    print("=== Exp 2: AR(1) Fourth Moment ===")
    mc_results = {}  # {rho: {N: mean_mu4}}

    for rho in all_rho:
        mc_results[rho] = {}
        theory_val = theoretical_mu4_ar1(rho, sigma)
        for N in N_list:
            rng = np.random.default_rng(seed_base + int(rho * 1000) + N)
            mu4_samples = []
            for _ in range(n_realizations):
                S = generate_ar1_matrix(N, rho, sigma, rng=rng)
                mu4 = empirical_fourth_moment(S)
                mu4_samples.append(mu4)
            mc_mean = float(np.mean(mu4_samples))
            mc_std = float(np.std(mu4_samples))
            mc_results[rho][N] = mc_mean
            print(f"  rho={rho:.2f}, N={N}: MC mu4={mc_mean:.4f}, theory={theory_val:.4f}, "
                  f"std={mc_std:.4f}")

        # Use largest N for table
        N_best = max(N_list)
        results_table.append({
            "rho": rho,
            "theory_mu4": theory_val,
            "mc_mu4_N{}".format(N_best): mc_results[rho][N_best],
            "excess_over_sc": theory_val - 2.0,
        })

    # Near-rho=1 divergence analysis
    print("\n--- Near-critical divergence: mu_4 - 2 ~ (2/3)/(1-rho) ---")
    rho_crit = [0.8, 0.9, 0.95, 0.98, 0.99]
    excess_theory = [(2.0 / 3.0) / (1.0 - r) for r in rho_crit]
    excess_exact = [theoretical_mu4_ar1(r) - 2.0 for r in rho_crit]
    print("  rho   | exact_excess | asymptotic_approx")
    for r, ex, ap in zip(rho_crit, excess_exact, excess_theory):
        print(f"  {r:.2f}  |   {ex:.4f}      |  {ap:.4f}")

    # Plot 1: mu_4(rho) vs rho
    rho_dense = np.linspace(0.0, 0.95, 200)
    mu4_dense = [theoretical_mu4_ar1(r) for r in rho_dense]
    excess_dense = [v - 2.0 for v in mu4_dense]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(rho_dense, mu4_dense, "k-", lw=2, label="Theory mu_4(rho)")
    axes[0].axhline(2.0, color="r", ls="--", lw=1.5, label="Semicircle value (2)")
    for N in N_list:
        rho_mc = rho_main + [r for r in rho_divergence if r <= 0.95]
        mc_vals = [mc_results[r][N] for r in rho_mc]
        axes[0].scatter(rho_mc, mc_vals, s=40, label=f"MC N={N}", zorder=5)
    axes[0].set_xlabel("rho")
    axes[0].set_ylabel("mu_4")
    axes[0].set_title("AR(1) Fourth Moment mu_4(rho)")
    axes[0].legend(fontsize=8)
    axes[0].set_xlim([-0.05, 1.0])

    axes[1].plot(rho_dense, excess_dense, "k-", lw=2, label="mu_4 - 2 (theory)")
    rho_approx = np.linspace(0.5, 0.97, 100)
    axes[1].plot(rho_approx, [(2.0 / 3.0) / (1.0 - r) for r in rho_approx],
                 "b--", lw=1.5, label="(2/3)/(1-rho) approx")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("rho")
    axes[1].set_ylabel("mu_4 - 2 (log scale)")
    axes[1].set_title("Excess Fourth Moment over Semicircle")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp2_fourth_moment.png"), dpi=120)
    plt.close()

    # Plot 2: Finite-N convergence
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    for rho in rho_main:
        theory_val = theoretical_mu4_ar1(rho)
        mc_vals = [mc_results[rho][N] for N in N_list]
        ax2.plot(N_list, mc_vals, "o-", label=f"rho={rho} MC")
        ax2.axhline(theory_val, ls="--", lw=0.8, alpha=0.6)
    ax2.set_xlabel("N")
    ax2.set_ylabel("Empirical mu_4")
    ax2.set_title("Finite-N convergence of fourth moment to asymptotic formula")
    ax2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp2_finite_N_convergence.png"), dpi=120)
    plt.close()

    # Build summary dict
    metrics = {
        "table": results_table,
        "near_critical": {
            str(r): {"exact_excess": ex, "asymptotic_approx": ap}
            for r, ex, ap in zip(rho_crit, excess_exact, excess_theory)
        },
    }

    # Validate rho=0 => mu_4=2
    assert abs(theoretical_mu4_ar1(0.0) - 2.0) < 1e-10, "rho=0 must give mu_4=2"
    print("\n[Validation] rho=0: mu_4 =", theoretical_mu4_ar1(0.0), "  (should be 2.0) ✓")

    return metrics


if __name__ == "__main__":
    metrics = run_exp2()
    print("\nDone. Results saved to results/")
