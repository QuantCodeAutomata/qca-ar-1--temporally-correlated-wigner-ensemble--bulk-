# AR(1) Temporally Correlated Wigner Ensemble

A numerical study of symmetric random matrix ensembles with row-wise temporal (AR(1) or power-law) correlation, reproducing spectral properties described in the literature on correlated Wigner-type matrices.

## Project Structure

```
.
├── src/                        # Core modules
│   ├── ar1_matrix.py           # AR(1) row-independent symmetric matrix generation
│   ├── powerlaw_matrix.py      # Power-law Toeplitz row covariance generation
│   ├── self_consistent.py      # Scalar self-consistent equation solvers & edge finders
│   └── utils.py                # Eigensolvers, spectral statistics, IPR, gap ratio
│
├── exp/                        # Experiment scripts
│   ├── exp1_ar1_bulk_density.py       # Bulk ESD vs semicircle & self-consistent law
│   ├── exp2_ar1_fourth_moment.py      # Exact fourth-moment formula validation
│   ├── exp3_ar1_edge_tw.py            # Tracy-Widom edge universality diagnostics
│   ├── exp4_volterra.py               # rho=1 Volterra collapse, cascade λ_k ~ √N
│   ├── exp5_powerlaw_bulk.py          # Power-law bulk density vs self-consistent law
│   ├── exp6_powerlaw_fourth_moment.py # Phase transition at γ=1/2 in fourth moment
│   ├── exp7_powerlaw_binder.py        # Binder-ratio edge crossover & direct edge tracking
│   └── exp8_powerlaw_ipr_gap.py       # IPR delocalization & Oganesyan-Huse gap ratio
│
├── tests/
│   └── test_src.py             # 60 pytest tests covering all src modules & experiments
│
├── results/                    # Plots and tables produced by experiments
│   └── RESULTS.md              # Summary of all experiment outcomes
│
├── run_all_experiments.py      # Entry point: runs all 8 experiments sequentially
└── README.md
```

## Key Methods

| Module | Highlights |
|--------|-----------|
| `ar1_matrix.py` | Exact AR(1) Gaussian recursion; validated covariance structure |
| `powerlaw_matrix.py` | Circulant-embedding Toeplitz sampler; Hurwitz-ζ exact spectral symbol for γ > 1 |
| `self_consistent.py` | Fixed-point iteration with x-continuation; η-ratio edge detection; exact AR(1) algebraic edge |
| `utils.py` | `compute_eigenvalues`, `compute_ipr`, `oganesyan_huse_ratio`, OLS slope |

## Installation

```bash
pip install numpy scipy matplotlib pandas
```

All experiments use only the standard scientific Python stack (numpy, scipy, matplotlib).

## Running Experiments

```bash
# Run all 8 experiments (saves plots and tables to results/)
python run_all_experiments.py

# Run individual experiments
python exp/exp1_ar1_bulk_density.py
python exp/exp7_powerlaw_binder.py

# Run tests (60 tests, ~30 s)
pytest tests/test_src.py -v
```

## Experiment Summary

| # | Title | Key Finding |
|---|-------|-------------|
| 1 | AR(1) bulk density | Empirical ESD tracks self-consistent law; deviates from semicircle for ρ ≠ 0 |
| 2 | AR(1) fourth moment | μ₄(ρ) = 2 + (4/3)ρ²/(1−ρ²); exceeds semicircle value; diverges as ρ → 1⁻ |
| 3 | AR(1) edge / Tracy-Widom | β ≈ 2/3 scaling; skewness and kurtosis near TW1 for ρ ≤ 0.5 |
| 4 | Volterra (ρ=1) collapse | λ_k ∝ √N/(π(k−½)); log-log slope ≈ −1; bulk collapses to zero |
| 5 | Power-law bulk density | Self-consistent law fits ESD for γ = 0.3 and 0.7; semicircle fails |
| 6 | Power-law fourth moment | Phase transition at γ = 1/2; finite limit above, divergence below |
| 7 | Binder-ratio edge crossover | Smooth crossover through γ = 1; no sharp edge phase transition |
| 8 | IPR & gap ratio | N·IPR = O(1); ⟨r⟩ ≈ 0.52–0.54 (GOE), not Fréchet-like |

See `results/RESULTS.md` for detailed metrics.
