"""
Experiment 3: AR(1) ensemble - self-consistent edge, largest-eigenvalue scaling,
and Tracy-Widom consistency diagnostics.

Computes exact AR(1) right edge tau_0(rho), empirical lambda_max statistics,
fluctuation exponent beta, skewness, and excess kurtosis.
TW1 references: skewness = 0.294, excess kurtosis = 0.165, beta = 2/3.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import scipy.linalg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ar1_matrix import generate_ar1_matrix
from src.self_consistent import ar1_exact_edge
from src.utils import skewness, excess_kurtosis, ols_slope, compute_eigenvalues


# TW1 reference statistics
TW1_SKEWNESS = 0.294
TW1_EXCESS_KURTOSIS = 0.165
TW1_BETA = 2.0 / 3.0


def run_exp3(
    rho_list: list = None,
    N_list: list = None,
    n_realizations_large: int = 300,
    n_realizations_small: int = 500,
    sigma: float = 1.0,
    seed_base: int = 100,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 3: AR(1) edge scaling and TW diagnostics.

    Parameters
    ----------
    rho_list : list of float
    N_list : list of int
    n_realizations_large : int
        Realizations for large N.
    n_realizations_small : int
        Realizations for small N.
    sigma : float
    seed_base : int
    results_dir : str

    Returns
    -------
    dict with summary table.
    """
    if rho_list is None:
        rho_list = [0.0, 0.3, 0.5, 0.7]
    if N_list is None:
        N_list = [256, 384, 512, 768, 1024]

    os.makedirs(results_dir, exist_ok=True)

    print("=== Exp 3: AR(1) Edge and TW Diagnostics ===")

    # Step 1: Exact edge values
    print("\n--- Exact self-consistent edges ---")
    tau0 = {}
    expected_edges = {0.0: 2.000, 0.3: 2.167, 0.5: 2.465, 0.7: 3.047}
    for rho in rho_list:
        tau0[rho] = ar1_exact_edge(rho)
        ref = expected_edges.get(rho, None)
        ref_str = f"  (ref ~{ref:.3f})" if ref else ""
        print(f"  rho={rho}: tau_0 = {tau0[rho]:.4f}{ref_str}")

    # Step 2: Monte Carlo lambda_max statistics
    all_results = {}

    for rho in rho_list:
        all_results[rho] = {}
        for N in N_list:
            n_real = n_realizations_small if N <= 512 else n_realizations_large
            rng = np.random.default_rng(seed_base + int(rho * 1000) + N)
            lmax_samples = []
            for _ in range(n_real):
                S = generate_ar1_matrix(N, rho, sigma, rng=rng)
                # Only need largest eigenvalue
                evals = compute_eigenvalues(S)
                lmax_samples.append(evals[-1])
            lmax = np.array(lmax_samples)
            all_results[rho][N] = {
                "mean": float(np.mean(lmax)),
                "std": float(np.std(lmax, ddof=1)),
                "skew": skewness(lmax),
                "kurt": excess_kurtosis(lmax),
                "n_real": n_real,
            }
            print(f"  rho={rho}, N={N}: mean={np.mean(lmax):.4f}, "
                  f"std={np.std(lmax):.4f}, skew={skewness(lmax):.3f}, "
                  f"kurt={excess_kurtosis(lmax):.3f}")

    # Step 3: Fit beta from log(std) ~ -beta * log(N)
    print("\n--- Fluctuation exponent beta ---")
    beta_fits = {}
    for rho in rho_list:
        log_N = np.log(N_list)
        log_std = np.array([np.log(all_results[rho][N]["std"]) for N in N_list])
        slope, intercept = ols_slope(log_N, log_std)
        beta_fits[rho] = -slope
        print(f"  rho={rho}: beta = {-slope:.3f}  (TW1 prediction: {TW1_BETA:.3f})")

    # Step 4: Summary table
    paper_empirical_edges = {0.0: 1.99, 0.3: 2.13, 0.5: 2.36, 0.7: 2.89}
    paper_beta = {0.0: 0.72, 0.3: 0.67, 0.5: 0.70, 0.7: 0.59}

    N_report = max([N for N in N_list if N <= 1024])
    table_rows = []
    for rho in rho_list:
        res = all_results[rho][N_report]
        row = {
            "rho": rho,
            "exact_tau0": tau0[rho],
            "empirical_edge_mean": res["mean"],
            "paper_empirical_edge": paper_empirical_edges.get(rho, None),
            "beta_fitted": beta_fits[rho],
            "beta_TW1": TW1_BETA,
            "paper_beta": paper_beta.get(rho, None),
            f"skewness_N{N_report}": res["skew"],
            "TW1_skewness": TW1_SKEWNESS,
            f"exc_kurtosis_N{N_report}": res["kurt"],
            "TW1_exc_kurtosis": TW1_EXCESS_KURTOSIS,
        }
        table_rows.append(row)

    df = pd.DataFrame(table_rows)
    print("\n--- Summary Table ---")
    print(df.to_string(index=False))
    df.to_csv(os.path.join(results_dir, "exp3_edge_table.csv"), index=False)

    # Step 5: Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot: std(lambda_max) vs N
    ax = axes[0]
    for rho in rho_list:
        stds = [all_results[rho][N]["std"] for N in N_list]
        ax.loglog(N_list, stds, "o-", label=f"rho={rho}, beta={beta_fits[rho]:.2f}")
    # Reference TW slope
    N_arr = np.array(N_list, dtype=float)
    ax.loglog(N_arr, N_arr ** (-TW1_BETA) * 0.5, "k--", lw=1, label="N^{-2/3} ref")
    ax.set_xlabel("N")
    ax.set_ylabel("std(lambda_max)")
    ax.set_title("Fluctuation scaling of lambda_max")
    ax.legend(fontsize=8)

    # Plot: mean lambda_max vs exact edge
    ax2 = axes[1]
    for rho in rho_list:
        means = [all_results[rho][N]["mean"] for N in N_list]
        ax2.semilogx(N_list, means, "o-", label=f"rho={rho}")
        ax2.axhline(tau0[rho], ls="--", lw=0.8)
    ax2.set_xlabel("N")
    ax2.set_ylabel("E[lambda_max]")
    ax2.set_title("Empirical edge vs exact tau_0 (dashed)")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp3_edge_scaling.png"), dpi=120)
    plt.close()

    # Skewness/kurtosis comparison plot
    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5))
    N_sk = [N for N in N_list if N >= 512]
    for rho in rho_list:
        skews = [all_results[rho][N]["skew"] for N in N_sk]
        kurts = [all_results[rho][N]["kurt"] for N in N_sk]
        axes2[0].semilogx(N_sk, skews, "o-", label=f"rho={rho}")
        axes2[1].semilogx(N_sk, kurts, "o-", label=f"rho={rho}")

    axes2[0].axhline(TW1_SKEWNESS, color="k", ls="--", label=f"TW1={TW1_SKEWNESS}")
    axes2[0].set_xlabel("N"); axes2[0].set_ylabel("Skewness")
    axes2[0].set_title("Skewness of lambda_max"); axes2[0].legend(fontsize=8)

    axes2[1].axhline(TW1_EXCESS_KURTOSIS, color="k", ls="--", label=f"TW1={TW1_EXCESS_KURTOSIS}")
    axes2[1].set_xlabel("N"); axes2[1].set_ylabel("Excess kurtosis")
    axes2[1].set_title("Excess kurtosis of lambda_max"); axes2[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp3_skewness_kurtosis.png"), dpi=120)
    plt.close()

    print(f"\nSaved plots to {results_dir}/")

    return {
        "exact_edges": {str(rho): tau0[rho] for rho in rho_list},
        "beta_fits": {str(rho): beta_fits[rho] for rho in rho_list},
        "table": table_rows,
    }


if __name__ == "__main__":
    metrics = run_exp3()
    print("Done.")
