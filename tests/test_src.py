"""
Pytest tests for src modules: ar1_matrix, powerlaw_matrix, self_consistent, utils.

Tests validate:
- Correct AR(1) matrix construction and covariance structure
- Power-law matrix construction and spectral symbol
- Self-consistent solver behavior (rho=0 reduces to semicircle)
- AR(1) exact edge formula known values
- Utility functions: IPR, gap ratio, OLS slope, moments
- Volterra matrix construction equivalence
- Fourth moment formula at rho=0 equals 2
"""

import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ar1_matrix import generate_ar1_matrix, generate_ar1_row, validate_ar1_covariance
from src.powerlaw_matrix import (
    generate_powerlaw_matrix,
    powerlaw_covariance,
    sample_toeplitz_gaussian,
    powerlaw_spectral_symbol,
)
from src.self_consistent import (
    ar1_spectral_symbol,
    solve_sc_eq_ar1,
    semicircle_density,
    ar1_exact_edge,
    solve_sc_density,
)
from src.utils import (
    compute_eigenvalues,
    compute_top_eigenpairs,
    empirical_density,
    ols_slope,
    skewness,
    excess_kurtosis,
    oganesyan_huse_ratio,
    compute_ipr,
)


# ============================================================== #
#  AR(1) matrix tests
# ============================================================== #

class TestAr1Row:
    def test_length(self):
        rng = np.random.default_rng(0)
        for length in [1, 5, 20]:
            row = generate_ar1_row(length, 0.5, rng)
            assert row.shape == (length,)

    def test_invalid_rho(self):
        rng = np.random.default_rng(0)
        with pytest.raises(AssertionError):
            generate_ar1_row(10, 1.0, rng)
        with pytest.raises(AssertionError):
            generate_ar1_row(10, -1.5, rng)

    def test_rho_zero_is_standard_normal(self):
        """rho=0: all entries should be i.i.d. N(0,1)."""
        rng = np.random.default_rng(42)
        rows = [generate_ar1_row(500, 0.0, rng) for _ in range(200)]
        all_vals = np.concatenate(rows)
        assert abs(np.mean(all_vals)) < 0.1
        assert abs(np.std(all_vals) - 1.0) < 0.05


class TestAr1Matrix:
    def test_symmetry(self):
        for rho in [0.0, 0.5, 0.8]:
            S = generate_ar1_matrix(20, rho, seed=7)
            assert np.allclose(S, S.T), f"Matrix must be symmetric for rho={rho}"

    def test_shape(self):
        S = generate_ar1_matrix(15, 0.3, seed=1)
        assert S.shape == (15, 15)

    def test_scale(self):
        """Diagonal entries S[i,i] ~ N(0, sigma^2/N) so std ~ sigma/sqrt(N)."""
        N, sigma, rho = 50, 2.0, 0.5
        n_real = 500
        rng = np.random.default_rng(10)
        diag_vals = []
        for _ in range(n_real):
            S = generate_ar1_matrix(N, rho, sigma, rng=rng)
            diag_vals.append(np.diag(S))
        diag_vals = np.concatenate(diag_vals)
        expected_std = sigma / np.sqrt(N)
        assert abs(np.std(diag_vals) - expected_std) < 0.05 * expected_std

    def test_rho_zero_semicircle_mean_variance(self):
        """For rho=0, the empirical spectral measure should have mean ~0 and variance ~sigma^2."""
        N, sigma = 200, 1.0
        rng = np.random.default_rng(99)
        evals_all = []
        for _ in range(30):
            S = generate_ar1_matrix(N, 0.0, sigma, rng=rng)
            evals_all.extend(compute_eigenvalues(S).tolist())
        evals = np.array(evals_all)
        # Semicircle: mean=0, variance=sigma^2
        assert abs(np.mean(evals)) < 0.05
        assert abs(np.var(evals) - sigma ** 2) < 0.05

    def test_covariance_validation(self):
        cov = validate_ar1_covariance(N=10, rho=0.5, sigma=1.0, n_realizations=2000, seed=5)
        assert cov["max_within_row_error"] < 0.05
        assert cov["max_cross_row_error"] < 0.05


# ============================================================== #
#  Power-law matrix tests
# ============================================================== #

class TestPowerlawCovariance:
    def test_shape(self):
        c = powerlaw_covariance(0.5, 10)
        assert c.shape == (10,)

    def test_lag_zero_is_one(self):
        c = powerlaw_covariance(0.7, 5)
        assert c[0] == pytest.approx(1.0)

    def test_decreasing(self):
        c = powerlaw_covariance(0.3, 50)
        assert all(c[i] >= c[i + 1] for i in range(len(c) - 1))


class TestToeplitzSampler:
    def test_mean_zero(self):
        rng = np.random.default_rng(0)
        cov = powerlaw_covariance(0.7, 20)
        samples = sample_toeplitz_gaussian(cov, n_samples=1000, rng=rng)
        assert abs(np.mean(samples)) < 0.05

    def test_variance_matches(self):
        """Variance of each component should equal d_0=1."""
        rng = np.random.default_rng(3)
        cov = powerlaw_covariance(1.0, 30)
        samples = sample_toeplitz_gaussian(cov, n_samples=3000, rng=rng)
        var_per_col = np.var(samples, axis=0)
        assert np.all(np.abs(var_per_col - 1.0) < 0.1)

    def test_lag1_correlation(self):
        """Lag-1 correlation should match d_1 = 2^{-gamma}."""
        rng = np.random.default_rng(7)
        gamma = 0.7
        cov = powerlaw_covariance(gamma, 50)
        samples = sample_toeplitz_gaussian(cov, n_samples=5000, rng=rng)
        # Lag-1 correlation between col 0 and col 1
        corr = np.corrcoef(samples[:, 0], samples[:, 1])[0, 1]
        expected = 2.0 ** (-gamma)  # d_1 / d_0
        assert abs(corr - expected) < 0.05


class TestPowerlawMatrix:
    def test_symmetry(self):
        for gamma in [0.3, 0.7, 1.5]:
            S = generate_powerlaw_matrix(20, gamma, seed=1)
            assert np.allclose(S, S.T), f"Must be symmetric for gamma={gamma}"

    def test_shape(self):
        S = generate_powerlaw_matrix(15, 0.5, seed=2)
        assert S.shape == (15, 15)


class TestPowerlawSpectralSymbol:
    def test_nonneg(self):
        """Spectral symbol of a valid covariance is nonneg."""
        theta = np.linspace(0, 2 * np.pi, 500, endpoint=False)
        for gamma in [0.7, 1.0, 1.5, 2.0]:
            f = powerlaw_spectral_symbol(gamma, theta, T_max=1000)
            assert np.all(f >= -1e-10), f"PSD must be nonneg for gamma={gamma}"

    def test_integral_equals_d0(self):
        """Integral of f(theta)/2pi = d_0 = 1."""
        theta = np.linspace(0, 2 * np.pi, 5000, endpoint=False)
        d_theta = theta[1] - theta[0]
        for gamma in [0.7, 1.0, 1.5]:
            f = powerlaw_spectral_symbol(gamma, theta, T_max=5000)
            integral = np.sum(f) * d_theta / (2 * np.pi)
            assert abs(integral - 1.0) < 0.02, f"integral f/2pi should =1, got {integral:.4f}"


# ============================================================== #
#  Self-consistent equation tests
# ============================================================== #

class TestAr1SpectralSymbol:
    def test_rho_zero_is_flat(self):
        theta = np.linspace(0, 2 * np.pi, 100)
        f = ar1_spectral_symbol(0.0, theta)
        assert np.allclose(f, 1.0)

    def test_nonneg(self):
        theta = np.linspace(0, 2 * np.pi, 300)
        for rho in [0.3, 0.5, 0.8]:
            f = ar1_spectral_symbol(rho, theta)
            assert np.all(f >= 0)

    def test_integral_is_one(self):
        """Integral of f/2pi = 1 for any rho."""
        theta = np.linspace(0, 2 * np.pi, 5000, endpoint=False)
        d_theta = theta[1] - theta[0]
        for rho in [0.0, 0.3, 0.5, 0.7]:
            f = ar1_spectral_symbol(rho, theta)
            integral = np.sum(f) * d_theta / (2 * np.pi)
            assert abs(integral - 1.0) < 0.01, f"rho={rho}: integral={integral}"


class TestSemicircleDensity:
    def test_integrates_to_one(self):
        """Semicircle density should integrate to 1."""
        x = np.linspace(-2, 2, 10000)
        rho_vals = semicircle_density(x, sigma=1.0)
        dx = x[1] - x[0]
        integral = np.sum(rho_vals) * dx
        assert abs(integral - 1.0) < 0.001

    def test_zero_outside_support(self):
        x = np.array([-3.0, -2.1, 2.1, 3.0])
        rho_vals = semicircle_density(x, sigma=1.0)
        assert np.all(rho_vals == 0.0)

    def test_nonneg(self):
        x = np.linspace(-2.5, 2.5, 200)
        assert np.all(semicircle_density(x) >= 0)


class TestSelfConsistentSolver:
    def test_rho_zero_reproduces_semicircle(self):
        """
        At rho=0, the self-consistent density should match the semicircle.
        """
        theta = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
        d_theta = theta[1] - theta[0]
        f_vals = ar1_spectral_symbol(0.0, theta)

        x_grid = np.linspace(-1.8, 1.8, 50)
        eta = 0.02
        m_vals, density = solve_sc_density(f_vals, d_theta, x_grid, eta, alpha=0.5)

        sc = semicircle_density(x_grid)
        mae = float(np.mean(np.abs(density - sc)))
        assert mae < 0.03, f"rho=0 density should match semicircle, MAE={mae:.4f}"

    def test_density_nonneg(self):
        theta = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
        d_theta = theta[1] - theta[0]
        for rho in [0.0, 0.5]:
            f_vals = ar1_spectral_symbol(rho, theta)
            x_grid = np.linspace(-3.5, 3.5, 30)
            _, density = solve_sc_density(f_vals, d_theta, x_grid, 0.02, alpha=0.5)
            assert np.all(density >= -1e-6), "Density must be nonneg"

    def test_density_integrates_roughly_one(self):
        """Self-consistent density should integrate close to 1 over the support."""
        theta = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
        d_theta = theta[1] - theta[0]
        f_vals = ar1_spectral_symbol(0.5, theta)
        x_grid = np.linspace(-4.0, 4.0, 200)
        eta = 0.02
        _, density = solve_sc_density(f_vals, d_theta, x_grid, eta, alpha=0.5)
        dx = x_grid[1] - x_grid[0]
        integral = np.sum(density) * dx
        assert abs(integral - 1.0) < 0.05, f"Density integral={integral:.3f}, expected ~1"


class TestAr1ExactEdge:
    def test_rho_zero(self):
        """tau_0(0) = 2 (semicircle edge)."""
        tau = ar1_exact_edge(0.0)
        assert abs(tau - 2.0) < 1e-10

    def test_known_values(self):
        """Validate against expected edge values from the paper."""
        expected = {0.3: 2.167, 0.5: 2.465, 0.7: 3.047}
        for rho, ref in expected.items():
            tau = ar1_exact_edge(rho)
            assert abs(tau - ref) < 0.005, f"rho={rho}: tau_0={tau:.4f}, expected~{ref}"

    def test_monotone_in_rho(self):
        """tau_0 should be increasing in rho."""
        rho_vals = [0.0, 0.2, 0.4, 0.6, 0.7]
        tau_vals = [ar1_exact_edge(r) for r in rho_vals]
        for i in range(len(tau_vals) - 1):
            assert tau_vals[i] < tau_vals[i + 1]


# ============================================================== #
#  Utility tests
# ============================================================== #

class TestUtils:
    def test_eigenvalues_sorted(self):
        S = generate_ar1_matrix(10, 0.3, seed=0)
        evals = compute_eigenvalues(S)
        assert np.all(evals[:-1] <= evals[1:])

    def test_top_eigenpairs(self):
        S = generate_ar1_matrix(20, 0.5, seed=1)
        evals_full = compute_eigenvalues(S)
        evals_top, vecs = compute_top_eigenpairs(S, k=3)
        # Top-3 from full spectrum
        assert np.allclose(np.sort(evals_top)[::-1], np.sort(evals_full[-3:])[::-1], atol=1e-8)
        # Check eigenvector orthonormality
        assert np.allclose(vecs.T @ vecs, np.eye(3), atol=1e-10)

    def test_empirical_density(self):
        evals = np.random.default_rng(0).standard_normal(1000)
        centers, hist = empirical_density(evals, n_bins=30)
        assert len(centers) == 30
        assert len(hist) == 30
        assert np.all(hist >= 0)

    def test_ols_slope_exact(self):
        """OLS on y = 2x + 1 should give slope=2, intercept=1."""
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = 2.0 * x + 1.0
        slope, intercept = ols_slope(x, y)
        assert abs(slope - 2.0) < 1e-10
        assert abs(intercept - 1.0) < 1e-10

    def test_skewness_symmetric(self):
        """Skewness of a symmetric distribution should be ~0."""
        x = np.random.default_rng(1).standard_normal(5000)
        sk = skewness(x)
        assert abs(sk) < 0.1

    def test_excess_kurtosis_normal(self):
        """Excess kurtosis of N(0,1) should be ~0."""
        x = np.random.default_rng(2).standard_normal(10000)
        ek = excess_kurtosis(x)
        assert abs(ek) < 0.2

    def test_ipr_uniform(self):
        """IPR of uniform vector e_k = (0,...,1,...,0) should be 1."""
        v = np.zeros(10)
        v[3] = 1.0
        ipr = compute_ipr(v)
        assert abs(ipr - 1.0) < 1e-10

    def test_ipr_delocalized(self):
        """IPR of (1/sqrt(N),...,1/sqrt(N)) should be 1/N."""
        N = 100
        v = np.ones(N) / np.sqrt(N)
        ipr = compute_ipr(v)
        assert abs(ipr - 1.0 / N) < 1e-10

    def test_oganesyan_huse_ratio_range(self):
        """Gap ratios should be in [0, 1]."""
        evals = np.sort(np.random.default_rng(5).standard_normal(20))[::-1]
        ratios = oganesyan_huse_ratio(evals)
        assert np.all(ratios >= 0.0)
        assert np.all(ratios <= 1.0)
        assert len(ratios) == len(evals) - 2

    def test_oganesyan_huse_ratio_edge(self):
        """Identical spacings give ratio = 1."""
        # Evenly spaced eigenvalues: deltas all equal => r = 1
        evals = np.arange(20, 0, -1).astype(float)  # gaps all 1
        ratios = oganesyan_huse_ratio(evals)
        assert np.allclose(ratios, 1.0)


# ============================================================== #
#  Exp-level smoke tests (fast, verify methodology adherence)
# ============================================================== #

class TestExp1Methodology:
    def test_rho0_esd_close_to_semicircle(self):
        """At rho=0, empirical ESD for N=300, 10 realizations should be close to semicircle."""
        rng = np.random.default_rng(42)
        N, n_real = 300, 10
        all_evals = []
        for _ in range(n_real):
            S = generate_ar1_matrix(N, 0.0, 1.0, rng=rng)
            all_evals.extend(compute_eigenvalues(S).tolist())
        evals = np.array(all_evals)
        centers, hist = empirical_density(evals, n_bins=50)
        sc = semicircle_density(centers)
        mae = np.mean(np.abs(hist - sc))
        assert mae < 0.04, f"rho=0 ESD should be near semicircle, MAE={mae:.4f}"

    def test_rho_nonzero_edge_beyond_two(self):
        """For rho=0.5, max eigenvalue should exceed 2 (deformed support)."""
        rng = np.random.default_rng(1)
        S = generate_ar1_matrix(400, 0.5, 1.0, rng=rng)
        lmax = compute_eigenvalues(S)[-1]
        assert lmax > 2.0, f"For rho=0.5, lmax should exceed 2, got {lmax:.3f}"


class TestExp2Methodology:
    def test_fourth_moment_formula_rho0(self):
        """At rho=0, theoretical fourth moment must be exactly 2."""
        from exp.exp2_ar1_fourth_moment import theoretical_mu4_ar1
        val = theoretical_mu4_ar1(0.0, 1.0)
        assert abs(val - 2.0) < 1e-12

    def test_fourth_moment_increasing(self):
        """Fourth moment should increase with |rho|."""
        from exp.exp2_ar1_fourth_moment import theoretical_mu4_ar1
        rho_vals = [0.0, 0.3, 0.5, 0.7]
        mu4_vals = [theoretical_mu4_ar1(r) for r in rho_vals]
        for i in range(len(mu4_vals) - 1):
            assert mu4_vals[i] < mu4_vals[i + 1]

    def test_monte_carlo_moment_rho0(self):
        """Monte Carlo mu4 at rho=0 should be close to 2."""
        from exp.exp2_ar1_fourth_moment import empirical_fourth_moment
        rng = np.random.default_rng(7)
        N = 200
        mu4_samples = []
        for _ in range(100):
            S = generate_ar1_matrix(N, 0.0, 1.0, rng=rng)
            mu4_samples.append(empirical_fourth_moment(S))
        mc_mean = float(np.mean(mu4_samples))
        assert abs(mc_mean - 2.0) < 0.1, f"MC mu4 at rho=0 should be ~2, got {mc_mean:.4f}"


class TestExp4Volterra:
    def test_direct_vs_factored_equivalence(self):
        """Direct and factored Volterra constructions must agree exactly."""
        from exp.exp4_volterra import validate_equivalence
        diff = validate_equivalence(N=30, seed=13)
        assert diff < 1e-10

    def test_cascade_first_eigenvalue(self):
        """lambda_1(S) should grow as O(N), well above the GOE/semicircle edge 2*sigma=2.

        For the Volterra rho=1 matrix, lambda_1 ~ 0.29*N (empirically confirmed),
        which is >> 2 (the GOE edge) and >> sqrt(N)/(pi*0.5), demonstrating
        the O(N) divergence of the top eigenvalue in the rho=1 degenerate limit.
        """
        from exp.exp4_volterra import generate_volterra_matrix_direct
        import scipy.linalg
        N = 100
        rng = np.random.default_rng(0)
        lmax_list = []
        for _ in range(50):
            S = generate_volterra_matrix_direct(N, rng)
            evals = scipy.linalg.eigh(S, eigvals_only=True)
            lmax_list.append(evals[-1])
        avg_lmax = float(np.mean(lmax_list))
        # lambda_1 must be much larger than the GOE edge (2) and sqrt(N)
        assert avg_lmax > 2.0 * np.sqrt(N), (
            f"Volterra lambda_1 should be >> sqrt(N)={np.sqrt(N):.2f}, got {avg_lmax:.3f}")
        # Empirically: lambda_1 ~ 0.20*N to 0.35*N
        assert 0.10 * N < avg_lmax < 0.60 * N, (
            f"Volterra lambda_1 should scale as O(N)~[0.1N,0.6N], got {avg_lmax:.3f} (N={N})")

    def test_cascade_coefficients_near_one_over_pi(self):
        """Cascade coefficient c_k = lambda_k*(k-0.5)/sqrt(N) converges toward 1/pi for large k.

        For the Volterra rho=1 matrix the cascade formula lambda_k ~ sqrt(N)/(pi*(k-0.5))
        holds asymptotically for large k (k >> 1). For small k (k=1,...,5) finite-N
        corrections are large, but for k~10 the convergence is visible.
        """
        from exp.exp4_volterra import generate_volterra_matrix_direct
        import scipy.linalg
        N = 200
        K = 15
        rng = np.random.default_rng(0)
        avg_evals = np.zeros(K)
        n_real = 50
        for _ in range(n_real):
            S = generate_volterra_matrix_direct(N, rng)
            evals = scipy.linalg.eigh(S, eigvals_only=True)
            avg_evals += evals[-K:][::-1]
        avg_evals /= n_real
        k_arr = np.arange(1, K + 1)
        c_k = avg_evals * (k_arr - 0.5) / np.sqrt(N)
        # c_k should be strictly positive for all k
        assert np.all(c_k > 0), f"All c_k must be positive, got {c_k}"
        # c_k should be decreasing (largest eigenvalue first)
        assert np.all(np.diff(c_k) < 0), f"c_k must be decreasing with k, got {c_k}"
        # For k=9..12 (mid-range), c_k should be within 0.15 of 1/pi (finite-N correction)
        mid_range = slice(8, 12)  # k=9,10,11,12
        c_mid = c_k[mid_range]
        assert np.all(np.abs(c_mid - 1.0 / np.pi) < 0.15), (
            f"c_k for k=9..12 should be near 1/pi={1/np.pi:.4f}, got {c_mid}")


class TestExp6Methodology:
    def test_term_C_positive(self):
        """Term C must be strictly positive."""
        from exp.exp6_powerlaw_fourth_moment import compute_term_C
        for gamma in [0.4, 0.7, 1.0]:
            tc = compute_term_C(10, gamma)
            assert tc > 0

    def test_asymptotic_formula_above_threshold(self):
        """For gamma > 1/2, asymptotic formula should give finite positive excess."""
        import scipy.special
        for gamma in [0.7, 1.0, 1.5]:
            zeta = float(scipy.special.zeta(2 * gamma, 1))
            asymp = 2.0 + (4.0 / 3.0) * (zeta - 1.0)
            assert asymp > 2.0, f"gamma={gamma}: asymptotic mu4={asymp} should exceed 2"

    def test_threshold_at_gamma_half(self):
        """At gamma=0.5, zeta(2*gamma=1) diverges, confirming infinite asymptotic moment."""
        import scipy.special
        # zeta(1) is undefined (pole); scipy.special.zeta(1) should return inf or raise
        # Use the limiting behavior: zeta(1+eps) -> infinity as eps -> 0+
        gamma = 0.501
        zeta = float(scipy.special.zeta(2 * gamma, 1))
        assert zeta > 50, f"zeta(2*0.501) should be large, got {zeta}"


class TestExp8Methodology:
    def test_ipr_between_zero_and_one(self):
        """IPR of any normalized vector must be in [1/N, 1]."""
        rng = np.random.default_rng(0)
        for N in [10, 50, 100]:
            v = rng.standard_normal(N)
            v = v / np.linalg.norm(v)
            ipr = compute_ipr(v)
            assert 1.0 / N - 1e-10 <= ipr <= 1.0 + 1e-10, f"IPR must be in [1/N,1], got {ipr}"

    def test_gap_ratio_goe_reference(self):
        """Gap ratios of GOE eigenvalues should have mean close to 0.531."""
        # Generate 50x50 GOE matrices
        rng = np.random.default_rng(1)
        N = 80
        ratios_all = []
        for _ in range(300):
            G = rng.standard_normal((N, N))
            M = (G + G.T) / (2 * np.sqrt(2 * N))
            evals = compute_eigenvalues(M)[::-1]
            ratios = oganesyan_huse_ratio(evals)
            ratios_all.extend(ratios.tolist())
        mean_r = float(np.mean(ratios_all))
        # GOE reference is 0.531; allow reasonable tolerance
        assert abs(mean_r - 0.531) < 0.06, f"GOE gap ratio ~0.531, got {mean_r:.4f}"


class TestPowerlawSpectralSymbolExact:
    """Tests for the Hurwitz-zeta exact spectral symbol."""

    def test_raises_for_gamma_le_one(self):
        """powerlaw_spectral_symbol_exact must raise for gamma <= 1."""
        import pytest
        from src.powerlaw_matrix import powerlaw_spectral_symbol_exact
        theta = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        with pytest.raises(ValueError):
            powerlaw_spectral_symbol_exact(1.0, theta)
        with pytest.raises(ValueError):
            powerlaw_spectral_symbol_exact(0.5, theta)

    def test_f0_equals_twice_riemann_zeta_minus_one(self):
        """At theta=0, f_gamma(0) = 2*zeta(gamma) - 1 (full Dirichlet series)."""
        from scipy.special import zeta as riemann_zeta
        from src.powerlaw_matrix import powerlaw_spectral_symbol_exact
        for gamma in (1.5, 2.0, 3.0):
            n = 3000
            theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
            f = powerlaw_spectral_symbol_exact(gamma, theta)
            f0_exact = 2.0 * riemann_zeta(gamma) - 1.0
            assert abs(f[0] - f0_exact) < 1e-8, (
                f"gamma={gamma}: f(0)={f[0]:.10f}, expected={f0_exact:.10f}"
            )

    def test_nonneg(self):
        """PSD must be non-negative everywhere."""
        from src.powerlaw_matrix import powerlaw_spectral_symbol_exact
        n = 2000
        theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        for gamma in (1.2, 2.0, 4.0):
            f = powerlaw_spectral_symbol_exact(gamma, theta)
            assert np.all(f >= 0.0), f"gamma={gamma}: got negative f values"

    def test_agrees_with_truncated_for_large_gamma(self):
        """For large gamma (rapidly decaying d_t), exact and truncated agree closely."""
        from src.powerlaw_matrix import (
            powerlaw_spectral_symbol,
            powerlaw_spectral_symbol_exact,
        )
        gamma = 4.0            # d_t=(1+t)^{-4} decays fast, truncation accurate
        n = 2000
        theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        f_exact = powerlaw_spectral_symbol_exact(gamma, theta)
        f_trunc = powerlaw_spectral_symbol(gamma, theta, T_max=100000)
        # Allow small quadrature/aliasing discrepancy
        assert np.max(np.abs(f_exact - f_trunc)) < 0.01, (
            "Exact and truncated symbols disagree by more than 0.01 at gamma=4"
        )

    def test_captures_more_weight_than_truncated_for_gamma_1p1(self):
        """For gamma=1.1, exact f(0) must exceed T_max=20000 truncated value."""
        from src.powerlaw_matrix import (
            powerlaw_spectral_symbol,
            powerlaw_spectral_symbol_exact,
        )
        gamma = 1.1
        n = 3000
        theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
        f_exact = powerlaw_spectral_symbol_exact(gamma, theta)
        f_trunc = powerlaw_spectral_symbol(gamma, theta, T_max=20000)
        # Exact must capture significantly more weight at theta=0
        assert f_exact[0] > f_trunc[0] * 1.3, (
            f"Exact f(0)={f_exact[0]:.3f} should be > 1.3 * truncated f(0)={f_trunc[0]:.3f}"
        )


class TestEdgeEtaRatio:
    """Tests for the eta-ratio edge detection criterion."""

    def test_ar1_rho05_edge_recovery(self):
        """Eta-ratio edge detection must recover AR(1) rho=0.5 edge near 2.465."""
        import sys
        import os
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from exp.exp7_powerlaw_binder import validate_ar1_edge_detection
        result = validate_ar1_edge_detection()
        assert result["error"] < 0.12, (
            f"AR(1) rho=0.5 edge error too large: detected={result['tau0_detected']:.4f}, "
            f"exact={result['tau0_exact']:.4f}"
        )

    def test_inside_outside_ratio_properties(self):
        """Im m ratio is close to 1 well inside support, eta1/eta2 well outside."""
        from src.powerlaw_matrix import powerlaw_spectral_symbol_exact
        from src.self_consistent import solve_sc_at_z
        gamma = 2.0
        n_theta = 2000
        theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
        d_theta = theta[1] - theta[0]
        f_vals = powerlaw_spectral_symbol_exact(gamma, theta)

        eta1, eta2 = 0.01, 0.02

        # x = 0.5 is well inside the support for gamma=2 (edge ~2.6)
        z1_in = complex(0.5, eta1)
        z2_in = complex(0.5, eta2)
        m1, _ = solve_sc_at_z(z1_in, f_vals, d_theta)
        m2, _ = solve_sc_at_z(z2_in, f_vals, d_theta)
        rho1 = np.imag(m1) / np.pi
        rho2 = np.imag(m2) / np.pi
        ratio_in = rho1 / rho2
        assert ratio_in > 0.85, f"Inside support ratio should be near 1, got {ratio_in:.3f}"

        # x = 5.0 is well outside the support for gamma=2
        z1_out = complex(5.0, eta1)
        z2_out = complex(5.0, eta2)
        m1o, _ = solve_sc_at_z(z1_out, f_vals, d_theta)
        m2o, _ = solve_sc_at_z(z2_out, f_vals, d_theta)
        rho1o = np.imag(m1o) / np.pi
        rho2o = np.imag(m2o) / np.pi
        ratio_out = rho1o / rho2o if rho2o > 1e-14 else 0.0
        assert ratio_out < 0.65, f"Outside support ratio should be near eta1/eta2=0.5, got {ratio_out:.3f}"
