# AGENTS.md — Repository Knowledge

## Purpose
Numerical study of AR(1) and power-law temporally correlated Wigner-type random matrix ensembles:
spectral bulk density, fourth moments, Tracy-Widom edge diagnostics, Volterra collapse, and power-law
phase transitions. All computations are purely synthetic (no market data).

## Architecture

### src/ (import as `from src.XXX import ...`)
- **ar1_matrix.py**: `generate_ar1_row(N, i, rho, rng)`, `generate_ar1_matrix(N, rho, sigma, rng)`,
  `validate_ar1_covariance(N, rho, sigma, n_trials, rng)`, `ar1_spectral_symbol(rho, theta)`
- **powerlaw_matrix.py**: `powerlaw_covariance(t, gamma)`, `sample_toeplitz_gaussian(L, d, rng)`,
  `generate_powerlaw_matrix(N, gamma, sigma, rng)`, `powerlaw_spectral_symbol(gamma, theta, T_max, tol)`,
  `powerlaw_spectral_symbol_exact(gamma, theta)` ← uses Hurwitz-ζ; only valid for **gamma > 1**
- **self_consistent.py**: `solve_sc_at_z(z, f_vals, d_theta, m0, max_iter, tol, alpha)`,
  `solve_sc_density(x_grid, eta, f_vals, n_theta, max_iter, tol, alpha)`,
  `solve_sc_eq_ar1(rho, x_grid, eta, n_theta, max_iter, tol)`,
  `solve_sc_eq_powerlaw(gamma, x_grid, eta, n_theta, T_max, max_iter, tol)` ← routes gamma>1 to exact symbol,
  `ar1_exact_edge(rho, sigma)` ← algebraic edge for AR(1)
- **utils.py**: `compute_eigenvalues(S)`, `top_eigs_and_vectors(S, k)`, `empirical_density(evals, bins)`,
  `semicircle_density(x, sigma)`, `ols_slope(x, y)`, `sample_skewness(data)`, `sample_excess_kurtosis(data)`,
  `compute_ipr(v)`, `oganesyan_huse_ratio(evals_desc)`

### exp/ (8 experiment scripts, each has `run_expN()` and `if __name__ == "__main__": run_expN()`)
| File | Experiment |
|------|-----------|
| exp1_ar1_bulk_density.py | AR(1) bulk density: histogram vs. semicircle vs. self-consistent |
| exp2_ar1_fourth_moment.py | Fourth moment μ₄(ρ) formula & Monte Carlo |
| exp3_ar1_edge_tw.py | Tracy-Widom edge: β scaling, skewness, kurtosis |
| exp4_volterra.py | ρ=1 Volterra collapse, λ_k ∝ √N cascade |
| exp5_powerlaw_bulk.py | Power-law bulk density γ=0.3 and γ=0.7 |
| exp6_powerlaw_fourth_moment.py | Exact finite-N fourth moment; γ=1/2 phase transition |
| exp7_powerlaw_binder.py | Binder-ratio crossover + direct eta-ratio edge tracking |
| exp8_powerlaw_ipr_gap.py | IPR delocalization + Oganesyan-Huse gap ratio |

### tests/test_src.py — 60 pytest tests
Organized in classes:
- `TestAr1Row`, `TestAr1Matrix`, `TestAr1CovarMatrix` — matrix generation & covariance
- `TestPowerlawCovariance`, `TestToeplitzSampler`, `TestPowerlawMatrix` — power-law generation
- `TestPowerlawSpectralSymbol`, `TestAr1SpectralSymbol`, `TestSemicircleDensity`
- `TestSelfConsistentSolver`, `TestAr1ExactEdge`
- `TestUtils` — eigen, density, statistics, IPR, gap ratio
- `TestExp1Methodology`, `TestExp2Methodology`, `TestExp4Volterra`, `TestExp6Methodology`, `TestExp8Methodology`
- **`TestPowerlawSpectralSymbolExact`** — 5 tests for `powerlaw_spectral_symbol_exact`:
  raises for γ≤1, f(0)=2ζ(γ)−1, non-negative, agrees with truncated for large γ, exceeds truncated for γ=1.1
- **`TestEdgeEtaRatio`** — 2 tests: AR(1) ρ=0.5 edge recovery (τ₀≈2.465), inside/outside ratio properties

## Critical Implementation Details

### Gamma routing in spectral symbol
```python
# powerlaw_matrix.py: powerlaw_spectral_symbol() auto-routes:
if gamma > 1:
    return powerlaw_spectral_symbol_exact(gamma, theta)   # Hurwitz-ζ; exact
else:
    # truncated sum with T_max; instability expected for small gamma
```
`powerlaw_spectral_symbol_exact` raises `ValueError` for `gamma <= 1`.

### Edge detection: eta-ratio method (exp7)
```python
# exp7_powerlaw_binder.py: detect_edge_eta_ratio(...)
# Criterion: ratio = Im_m(x+i*eta1)/Im_m(x+i*eta2)
#   > inside_ratio_threshold (0.70) → inside support
#   ≤ threshold → outside support
# Edge = last x where ratio > threshold
# eta1=0.01, eta2=0.02
```
AR(1) validation cross-check: `validate_ar1_edge_detection()` should return `error < 0.12`
(detected τ₀(ρ=0.5) ≈ exact τ₀ ≈ 2.4650).

### Power-law self-consistent solver
`solve_sc_eq_powerlaw(gamma, x_grid, eta, ...)` in `self_consistent.py` line 235:
- gamma > 1: calls `powerlaw_spectral_symbol_exact` (Hurwitz-ζ)
- gamma ≤ 1: calls `powerlaw_spectral_symbol` with T_max truncation

### Volterra (ρ=1) matrix
Direct construction: `M_ij = η_{min(i,j)}` where `η_k = η_{k-1} + δ_k`, then `S = M/√N`.
Equivalently: `M = L @ diag(δ) @ L.T` with unit lower-triangular L.

## Known Limitations / Instability Regions
- `powerlaw_spectral_symbol` with truncated sum becomes inaccurate for `gamma < 1`; use mpmath if needed
- Edge detection via eta-ratio is approximate; may drift for `gamma ≤ 0.7` (reported as instability)
- `ar1_exact_edge` uses `brentq` on `(sigma_1, 2*sigma_1)`; verify bracket for extreme ρ values
- For very large N in exp7 (N=16384), `eigsh` with dense LinearOperator may be slow

## Running
```bash
# All experiments (saves to results/)
python run_all_experiments.py

# Tests (60 tests, ~30 s)
pytest tests/test_src.py -v
```

## Dependencies
numpy, scipy, matplotlib, pandas (all pre-installed; no market data libraries used)
