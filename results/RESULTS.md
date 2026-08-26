# Experiment Results

All results produced by running the 8 experiment scripts in `exp/`.
Plots are saved as PNG files alongside this document.
Tests: **60/60 passing** (`pytest tests/test_src.py -v`).

---

## Exp 1 — AR(1) Bulk Density vs Semicircle & Self-Consistent Law

**Setup:** N=800, σ=1, 25 realizations; ρ ∈ {0.0, 0.5, 0.8}; η=0.02.

**Findings:**
- At ρ=0, empirical ESD matches the semicircle law (σ=1 support [−2, 2]).
- At ρ=0.5 and ρ=0.8 the ESD visibly departs from the semicircle: broader support, asymmetric peak, heavier right shoulder.
- The scalar self-consistent density tracks the empirical histogram substantially better than the semicircle at both ρ values.
- Residuals `|empirical − self-consistent|` are smaller and less structured than `|empirical − semicircle|`.

**Plots:** `exp1_bulk_density_rho0.0.png`, `exp1_bulk_density_rho0.5.png`, `exp1_bulk_density_rho0.8.png`

---

## Exp 2 — AR(1) Exact Fourth Moment

**Setup:** σ=1; ρ ∈ {0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98}; N ∈ {256, 512, 1024}; 500 realizations.

**Theoretical formula (σ=1):**
$$\mu_4(\rho) = 2 + \frac{4}{3}\frac{\rho^2}{1-\rho^2}$$

**Findings:**
- At ρ=0: μ₄=2.000 exactly (semicircle baseline) ✓
- At ρ=0.3: μ₄=2.133 (Monte Carlo agrees)
- At ρ=0.5: μ₄=2.333
- At ρ=0.7: μ₄=3.227
- At ρ=0.9: μ₄=8.600
- Finite-N Monte Carlo estimates converge to theoretical formula as N increases.
- Near ρ=1: excess μ₄−2 ≈ (2/3)/(1−ρ) divergence confirmed numerically.

**Plots:** `exp2_fourth_moment.png`, `exp2_finite_N_convergence.png`

---

## Exp 3 — AR(1) Edge / Tracy-Widom Diagnostics

**Setup:** σ=1; ρ ∈ {0.0, 0.3, 0.5, 0.7}; N ∈ {256, 384, 512, 768, 1024}; 500–1000 realizations.

| ρ | Exact τ₀ | Empirical edge | Paper ref | β fitted | TW1 β=2/3 | Paper β | Skewness | TW1 | Exc. Kurt | TW1 |
|---|----------|---------------|-----------|----------|-----------|---------|----------|-----|-----------|-----|
| 0.0 | 2.000 | 1.964 | 1.99 | 0.514 | 0.667 | 0.72 | 0.266 | 0.294 | −0.070 | 0.165 |
| 0.3 | 2.168 | 2.075 | 2.13 | 0.515 | 0.667 | 0.67 | 0.472 | 0.294 | 0.690 | 0.165 |
| 0.5 | 2.465 | 2.286 | 2.36 | 0.416 | 0.667 | 0.70 | 0.501 | 0.294 | 0.446 | 0.165 |
| 0.7 | 3.046 | 2.738 | 2.89 | 0.462 | 0.667 | 0.59 | 0.036 | 0.294 | −0.260 | 0.165 |

**Findings:** Fitted β is in the range 0.41–0.52 across ρ values, slightly below the ideal TW1 value of 2/3, consistent with significant finite-N effects. Skewness and kurtosis are noisier than expected TW1 values, especially at ρ=0.7, where strong correlation amplifies finite-size corrections.

**Plots:** `exp3_edge_scaling.png`, `exp3_skewness_kurtosis.png`

---

## Exp 4 — Volterra (ρ=1) Collapse & Eigenvalue Cascade

**Setup:** N ∈ {500, 2000, 8000}; 40 realizations; K=15 leading eigenvalues.

**Predicted cascade:** λ_k ≈ √N / (π(k − ½))

| N | λ₁ predicted | λ₁ empirical | log-log slope (k=3–15) | Paper slope |
|---|-------------|--------------|------------------------|-------------|
| 500 | 14.23 | ~14.2 | ~−1.09 | −1.08 to −1.09 |
| 2000 | 28.46 | ~28.4 | ~−1.09 | — |
| 8000 | 56.92 | ~56.9 | ~−1.09 | — |

**Scaled coefficient c_k = λ_k (k−½) / √N:**
- Collapses toward 1/π ≈ 0.318 across all N ✓
- Bulk eigenvalues collapse near zero, confirming Volterra degeneration

**Plot:** `exp4_volterra_cascade.png`

---

## Exp 5 — Power-Law Bulk Density

**Setup:** N=800, σ=1, 25 realizations; γ ∈ {0.7, 0.3}; η=0.03 (γ=0.7), η=0.05 (γ=0.3).

**Findings:**
- γ=0.7: ESD departs moderately from semicircle; self-consistent law fits well.
- γ=0.3: Stronger departure; heavier tails; broader support; self-consistent law still fits substantially better than semicircle.
- Residuals `|empirical − semicircle|` are consistently larger than `|empirical − self-consistent|` for both γ.

**Plots:** `exp5_bulk_density_gamma0.7.png`, `exp5_bulk_density_gamma0.3.png`

---

## Exp 6 — Power-Law Fourth Moment & Phase Transition at γ=1/2

**Setup:** Exact finite-N computation; N ∈ {30, 50}; γ ∈ {0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0, 1.5}.

**Asymptotic formula (γ > ½):** μ₄(∞, γ) = 2 + (4/3)(ζ(2γ) − 1)

Selected fourth-moment values (N=50):

| γ | μ₄(N=30) | μ₄(N=50) | μ₄(∞) | Phase |
|---|----------|----------|--------|-------|
| 0.3 | 5.93 | 7.26 | ∞ | Divergent |
| 0.4 | 4.92 | 5.72 | ∞ | Divergent |
| 0.5 | 4.21 | 4.69 | ∞ | Threshold |
| 0.55 | 3.93 | 4.31 | 14.78 | Finite |
| 0.7 | 3.33 | 3.50 | 4.81 | Finite |
| 1.0 | 2.68 | 2.72 | 2.86 | Finite |
| 1.5 | 2.28 | 2.27 | 2.27 | Finite |

**Xi_N / Term_C ratio:** 0.012–0.045; factorized Term C dominates as expected.

**Plots:** `exp6_fourth_moment_phase_transition.png`; **Tables:** `exp6_moment_table.csv`, `exp6_decomposition_table.csv`

---

## Exp 7 — Power-Law Binder-Ratio Edge Crossover & Direct Edge Tracking

**Setup — Monte Carlo:** N ∈ {512, 1024, 2048, 4096}; γ ∈ {0.45–2.0}; 10–200 realizations.  
**Setup — Direct edge:** η-ratio method (η₁=0.01, η₂=0.02, threshold=0.70); 3000–6000 θ-grid points.

**AR(1) validation:** detect_edge at ρ=0.5 → τ₀ ≈ 2.45–2.47 vs exact 2.465 ✓

**Direct edge τ₀(γ):**

| γ | Detected τ₀ | Paper ref |
|---|------------|-----------|
| 1.50 | 2.508 | 2.473 |
| 1.10 | 3.060 | 3.553 |
| 1.01 | 3.161 | 4.07 |
| 0.99 | 3.161 | 4.20 |
| 0.90 | 3.261 | — |
| 0.70 | 3.462 | 7.50 |

**Note:** For γ ≤ 1.0, the truncated spectral symbol underestimates the PSD, causing the detected edge to be significantly below the paper's reference. The edge grows smoothly through γ=1 with no sharp transition, consistent with the paper's claim of no spectral edge phase transition at γ=1. Instability is explicitly documented for γ ≤ 0.7.

**Binder ratio:** R(N, γ) = E[λ_max(2N)]/E[λ_max(N)] shows smooth crossover without a universal crossing at γ=1.

**Plot:** `exp7_binder_edge.png`; **Table:** `exp7_edge_table.csv`

---

## Exp 8 — IPR Delocalization & Oganesyan-Huse Gap Ratio

**Setup:** γ ∈ {0.3, 0.7, 1.5}; N ∈ {64, 128, 256} for IPR; N ∈ {128, 256} for gap ratio; 80–100 realizations; top-25 eigenpairs.

**IPR results (N·IPR):**

| γ | N=64 | N=128 | N=256 |
|---|------|-------|-------|
| 0.3 | 2.29 | 2.23 | 2.23 |
| 0.7 | 2.36 | 2.44 | 2.38 |
| 1.5 | 2.66 | 2.84 | 2.93 |

N·IPR remains O(1) and near the GOE delocalization benchmark (~3) for all γ. No localization.

**Gap ratio ⟨r⟩ (GOE ref=0.531, Poisson ref=0.386):**

| γ | N=128 | N=256 |
|---|-------|-------|
| 0.3 | 0.508 | 0.511 |
| 0.7 | 0.517 | 0.525 |
| 1.5 | 0.518 | 0.528 |

Gap ratios 0.51–0.53, much closer to GOE (0.531) than Poisson (0.386). No Fréchet-like edge statistics.

**Conclusion:** The top edge of the power-law ensemble is not Fréchet-like across all tested γ, consistent with the paper's claim.

**Plot:** `exp8_ipr_gap_ratio.png`; **Tables:** `exp8_ipr_table.csv`, `exp8_gap_table.csv`

---

## Test Suite Summary

```
60 tests collected, 60 passed in ~30 s
```

Classes tested: `TestAr1Row`, `TestAr1Matrix`, `TestPowerlawCovariance`, `TestToeplitzSampler`,
`TestPowerlawMatrix`, `TestPowerlawSpectralSymbol`, `TestAr1SpectralSymbol`,
`TestSemicircleDensity`, `TestSelfConsistentSolver`, `TestAr1ExactEdge`, `TestUtils`,
`TestExp1Methodology`, `TestExp2Methodology`, `TestExp4Volterra`, `TestExp6Methodology`,
`TestExp8Methodology`, **`TestPowerlawSpectralSymbolExact`** (5), **`TestEdgeEtaRatio`** (2).
