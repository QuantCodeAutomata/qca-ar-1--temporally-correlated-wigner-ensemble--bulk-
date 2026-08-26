"""
Experiment 8: Power-law ensemble - non-Frechet edge diagnostics via
eigenvector delocalization (IPR) and level repulsion (gap ratio).

Tests the paper's claim that the power-law edge is NOT Frechet-like:
- N*IPR should be O(1) ~ 3 (delocalized)
- Mean gap ratio <r> ~ 0.531 (GOE) not ~ 0.386 (Poisson/Frechet)

Reference targets:
- N*IPR: 2.18-2.25 (gamma=0.3), 2.31-2.41 (gamma=0.7), 2.66-3.29 (gamma=1.5)
- <r>: 0.51-0.54 (all gammas)
- GOE gap ratio: 0.531, Poisson: 0.386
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

from src.powerlaw_matrix import generate_powerlaw_matrix
from src.utils import compute_ipr, oganesyan_huse_ratio, compute_top_eigenpairs


# Reference gap-ratio values
GOE_MEAN_GAP_RATIO = 0.531
POISSON_MEAN_GAP_RATIO = 0.386


def run_exp8(
    gamma_list: list = None,
    N_list_ipr: list = None,
    N_list_gap: list = None,
    n_real_ipr: int = 200,
    n_real_gap: int = 150,
    K_top: int = 25,
    gap_window: int = 20,
    sigma: float = 1.0,
    seed_base: int = 500,
    results_dir: str = "results",
) -> dict:
    """
    Run experiment 8: IPR delocalization and level repulsion tests.

    Parameters
    ----------
    gamma_list : list of float
        Power-law exponents.
    N_list_ipr : list of int
        Matrix sizes for IPR study.
    N_list_gap : list of int
        Matrix sizes for gap-ratio study.
    n_real_ipr : int
        Realizations for IPR.
    n_real_gap : int
        Realizations for gap-ratio.
    K_top : int
        Number of top eigenvalues/vectors to compute.
    gap_window : int
        How many leading gap ratios to use.
    sigma : float
    seed_base : int
    results_dir : str

    Returns
    -------
    dict with IPR table, gap-ratio table, and metrics.
    """
    if gamma_list is None:
        gamma_list = [0.3, 0.7, 1.5]
    if N_list_ipr is None:
        N_list_ipr = [64, 128, 256, 512]
    if N_list_gap is None:
        N_list_gap = [256, 512]

    os.makedirs(results_dir, exist_ok=True)

    print("=== Exp 8: IPR and Gap-Ratio Diagnostics ===")

    # ------------------------------------------------------------------ #
    # Part 1: IPR Study
    # ------------------------------------------------------------------ #
    print("\n--- Part 1: Inverse Participation Ratio (IPR) ---")
    ipr_table = []

    for gamma in gamma_list:
        for N in N_list_ipr:
            rng = np.random.default_rng(seed_base + int(gamma * 1000) + N)
            ipr_list = []
            for _ in range(n_real_ipr):
                S = generate_powerlaw_matrix(N, gamma, sigma, rng=rng)
                # Top eigenpair
                evals, evecs = compute_top_eigenpairs(S, k=1)
                v = evecs[:, 0]
                ipr_val = compute_ipr(v)
                ipr_list.append(ipr_val)

            avg_ipr = float(np.mean(ipr_list))
            avg_N_ipr = avg_ipr * N
            std_ipr = float(np.std(ipr_list))

            ipr_table.append({
                "gamma": gamma, "N": N,
                "mean_IPR": round(avg_ipr, 6),
                "N*mean_IPR": round(avg_N_ipr, 4),
                "std_IPR": round(std_ipr, 6),
                "n_realizations": n_real_ipr,
            })
            print(f"  gamma={gamma}, N={N:4d}: IPR={avg_ipr:.5f}, "
                  f"N*IPR={avg_N_ipr:.3f}  (GOE delocalized ~ 3)")

    df_ipr = pd.DataFrame(ipr_table)
    df_ipr.to_csv(os.path.join(results_dir, "exp8_ipr_table.csv"), index=False)

    # ------------------------------------------------------------------ #
    # Part 2: Gap Ratio Study
    # ------------------------------------------------------------------ #
    print("\n--- Part 2: Oganesyan-Huse Gap Ratio ---")
    gap_table = []

    for gamma in gamma_list:
        for N in N_list_gap:
            rng = np.random.default_rng(seed_base + int(gamma * 1000) + N + 10000)
            r_samples = []
            for _ in range(n_real_gap):
                S = generate_powerlaw_matrix(N, gamma, sigma, rng=rng)
                evals, _ = compute_top_eigenpairs(S, k=K_top)
                # evals are sorted descending
                ratios = oganesyan_huse_ratio(evals)
                # Use leading gap_window ratios
                r_use = ratios[:min(gap_window, len(ratios))]
                r_samples.extend(r_use.tolist())

            mean_r = float(np.mean(r_samples))
            std_r = float(np.std(r_samples))

            gap_table.append({
                "gamma": gamma, "N": N,
                "mean_r": round(mean_r, 4),
                "std_r": round(std_r, 4),
                "GOE_ref": GOE_MEAN_GAP_RATIO,
                "Poisson_ref": POISSON_MEAN_GAP_RATIO,
                "n_realizations": n_real_gap,
            })
            print(f"  gamma={gamma}, N={N}: <r>={mean_r:.4f}  "
                  f"(GOE={GOE_MEAN_GAP_RATIO}, Poisson={POISSON_MEAN_GAP_RATIO})")

    df_gap = pd.DataFrame(gap_table)
    df_gap.to_csv(os.path.join(results_dir, "exp8_gap_table.csv"), index=False)

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel 1: N*IPR vs N for each gamma
    ax = axes[0]
    for gamma in gamma_list:
        rows = [r for r in ipr_table if r["gamma"] == gamma]
        Ns = [r["N"] for r in rows]
        N_ipr = [r["N*mean_IPR"] for r in rows]
        ax.semilogx(Ns, N_ipr, "o-", label=f"gamma={gamma}")
    ax.axhline(3.0, color="k", ls="--", lw=1, label="GOE delocalized ~ 3")
    ax.set_xlabel("N")
    ax.set_ylabel("N * mean IPR")
    ax.set_title("Eigenvector delocalization: N*IPR vs N")
    ax.legend(fontsize=9)

    # Panel 2: Mean gap ratio bar plot by gamma and N
    ax2 = axes[1]
    n_gamma = len(gamma_list)
    n_N = len(N_list_gap)
    x_pos = np.arange(n_gamma)
    width = 0.3
    for j, N in enumerate(N_list_gap):
        mean_rs = []
        for gamma in gamma_list:
            rows = [r for r in gap_table if r["gamma"] == gamma and r["N"] == N]
            mean_rs.append(rows[0]["mean_r"] if rows else float("nan"))
        ax2.bar(x_pos + j * width, mean_rs, width=width, label=f"N={N}", alpha=0.8)
    ax2.axhline(GOE_MEAN_GAP_RATIO, color="g", ls="--", lw=1.5, label=f"GOE={GOE_MEAN_GAP_RATIO}")
    ax2.axhline(POISSON_MEAN_GAP_RATIO, color="r", ls="--", lw=1.5, label=f"Poisson={POISSON_MEAN_GAP_RATIO}")
    ax2.set_xticks(x_pos + width * (n_N - 1) / 2)
    ax2.set_xticklabels([f"gamma={g}" for g in gamma_list])
    ax2.set_ylabel("<r>")
    ax2.set_title("Gap ratio: GOE-like level repulsion")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "exp8_ipr_gap_ratio.png"), dpi=120)
    plt.close()

    print(f"\nSaved exp8 plots to {results_dir}/")

    # Summary metrics
    metrics = {
        "ipr_table": ipr_table,
        "gap_table": gap_table,
        "goe_mean_gap_ref": GOE_MEAN_GAP_RATIO,
        "poisson_mean_gap_ref": POISSON_MEAN_GAP_RATIO,
    }
    return metrics


if __name__ == "__main__":
    metrics = run_exp8()
    print("Done.")
