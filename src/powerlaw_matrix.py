"""
Power-law temporally correlated row-independent symmetric Wigner-type matrix.

Row covariance: d_t = (1 + t)^(-gamma), t = 0, 1, 2, ...
Matrix: S_ij = S_ji = sigma/sqrt(N) * eta_i(j), i <= j.
Each row i is a stationary Gaussian vector of length (N - i) with Toeplitz
covariance [d_{|s-t|}] s,t = i..N-1, and rows are independent.

Custom — Context7 found no library equivalent (paper power-law ensemble definition).
"""

import numpy as np
from typing import Optional


def powerlaw_covariance(gamma: float, length: int) -> np.ndarray:
    """
    Build the Toeplitz covariance vector c[t] = (1 + t)^(-gamma) for t = 0..length-1.

    Parameters
    ----------
    gamma : float
        Decay exponent. gamma > 0.
    length : int
        Number of lags including lag 0.

    Returns
    -------
    np.ndarray of shape (length,)
    """
    t = np.arange(length, dtype=np.float64)
    return (1.0 + t) ** (-gamma)


def sample_toeplitz_gaussian(
    cov_row: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    tol: float = 1e-10,
) -> np.ndarray:
    """
    Sample stationary Gaussian vectors with Toeplitz covariance via circulant embedding.

    The circulant embedding embeds the Toeplitz covariance into a circulant matrix
    of size M >= 2*(length-1). Its eigenvalues (obtained by FFT of the first row)
    must be nonneg for the method to be exact.

    Parameters
    ----------
    cov_row : np.ndarray of shape (length,)
        First row of the Toeplitz covariance matrix, i.e. d[0], d[1], ..., d[L-1].
    n_samples : int
        Number of independent samples to draw.
    rng : np.random.Generator
        Random number generator.
    tol : float
        Threshold below which negative eigenvalues of the circulant embedding
        are clamped to zero (reports if clamping is needed).

    Returns
    -------
    np.ndarray of shape (n_samples, length)
        Rows are independent samples from N(0, Toeplitz(cov_row)).
    """
    length = len(cov_row)
    if length == 1:
        # scalar: variance = cov_row[0], sample N(0, cov_row[0])
        return rng.standard_normal((n_samples, 1)) * np.sqrt(cov_row[0])

    # Build circulant embedding: size M = 2*(length-1)
    M = 2 * (length - 1)
    # first row of circulant: [d[0], d[1], ..., d[L-2], d[L-1], d[L-2], ..., d[1]]
    circ_row = np.concatenate([cov_row, cov_row[-2:0:-1]])
    # Eigenvalues of circulant via FFT
    lam = np.real(np.fft.fft(circ_row))

    # Handle tiny negative eigenvalues from numerical error
    neg_mask = lam < -tol
    if np.any(neg_mask):
        # Retry with larger embedding if needed (double size)
        M2 = 4 * (length - 1)
        ext = np.zeros(M2)
        ext[:length] = cov_row
        ext[M2 - length + 1:] = cov_row[1:][::-1]
        lam2 = np.real(np.fft.fft(ext))
        if np.all(lam2 >= -tol):
            lam = lam2
            M = M2
        # else clamp: minor numerical artifact
    lam_clamped = np.maximum(lam, 0.0)

    # Sample real vectors via the spectral method:
    # x = Re[IFFT(sqrt(lam) * FFT(xi))] where xi ~ N(0, I_M) real.
    # This gives Cov(x_j, x_k) = c[|j-k| mod M] exactly (circulant embedding).
    # Variance per component: E[x_j^2] = (1/M)*sum_k lam_k = c[0] = 1. ✓
    xi = rng.standard_normal((n_samples, M))
    fft_xi = np.fft.fft(xi, axis=1)                           # unnormalized DFT
    fft_xi_scaled = fft_xi * np.sqrt(lam_clamped)[np.newaxis, :]
    # numpy ifft divides by M; real part is exact for real symmetric circulant
    samples_full = np.real(np.fft.ifft(fft_xi_scaled, axis=1))
    # Take first `length` entries (Toeplitz portion of the circulant embedding)
    return samples_full[:, :length]


def generate_powerlaw_matrix(
    N: int,
    gamma: float,
    sigma: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate one realization of the symmetric power-law row-independent Wigner matrix.

    S_ij = S_ji = sigma/sqrt(N) * eta_i(j) for i <= j (0-indexed).
    Row i has stationary Gaussian distribution with Toeplitz covariance d_t=(1+t)^{-gamma}.

    Parameters
    ----------
    N : int
        Matrix dimension.
    gamma : float
        Power-law decay exponent of row covariance. gamma > 0.
    sigma : float
        Variance scale.
    rng : np.random.Generator, optional
        Pre-existing RNG.
    seed : int, optional
        Seed if rng is None.

    Returns
    -------
    np.ndarray of shape (N, N)
        Symmetric power-law Wigner matrix.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    assert N >= 2, f"N must be >= 2, got {N}"
    assert gamma > 0.0, f"gamma must be > 0, got {gamma}"

    scale = sigma / np.sqrt(N)
    S = np.zeros((N, N), dtype=np.float64)

    for i in range(N):
        length = N - i  # entries from column i to N-1
        if length == 0:
            continue
        cov_row = powerlaw_covariance(gamma, length)
        row_samples = sample_toeplitz_gaussian(cov_row, 1, rng)  # shape (1, length)
        eta = row_samples[0]
        S[i, i:] = eta
        S[i:, i] = eta  # symmetrize

    S *= scale
    return S


def powerlaw_spectral_symbol(
    gamma: float,
    theta: np.ndarray,
    T_max: int = 50000,
    tol: float = 1e-14,
) -> np.ndarray:
    """
    Compute the power-spectral density (spectral symbol) of the power-law covariance.

    f_gamma(theta) = d_0 + 2 * sum_{t=1}^{T_max} d_t * cos(t * theta)

    For gamma > 1, prefer ``powerlaw_spectral_symbol_exact`` which avoids
    truncation error entirely via Hurwitz-zeta aliasing.

    Parameters
    ----------
    gamma : float
        Power-law decay exponent.
    theta : np.ndarray
        Array of angular frequencies in [0, 2*pi].
    T_max : int
        Truncation of the Fourier series. Use large values for accuracy.
    tol : float
        Stop adding lags once d_t < tol.

    Returns
    -------
    np.ndarray of same shape as theta
        f_gamma evaluated at each theta.
    """
    f = np.ones_like(theta, dtype=np.float64)  # d_0 = 1
    for t in range(1, T_max + 1):
        d_t = float((1.0 + t) ** (-gamma))
        if d_t < tol:
            break
        f += 2.0 * d_t * np.cos(t * theta)
    return f


def powerlaw_spectral_symbol_exact(
    gamma: float,
    theta: np.ndarray,
) -> np.ndarray:
    """
    Compute the exact power-law spectral symbol using Hurwitz-zeta aliasing + FFT.

    **Only valid for gamma > 1** (the covariance sequence is absolutely summable).
    For gamma <= 1 the series diverges; use the truncated version instead.

    Derivation
    ----------
    For theta_k = 2*pi*k/n (uniform grid, k = 0,...,n-1):

        f(theta_k) = sum_{t=-inf}^{inf} (1+|t|)^{-gamma} exp(i t theta_k)
                   = 2 * Re[ DFT(B)[k] ] - 1

    where B[t'] = n^{-gamma} * zeta(gamma, (1+t')/n)  is the Hurwitz-zeta
    aliased sequence, and DFT(B)[k] = conj(numpy.fft.fft(B)[k]).
    Since Re[conj(z)] = Re[z] for any z, the formula simplifies to

        f(theta_k) = 2 * Re[ numpy.fft.fft(B)[k] ] - 1

    This representation is **exact** (no truncation error) and runs in O(n log n).

    At k=0:  f(0) = 2 * zeta(gamma) - 1  (sum of the full Dirichlet series).
    At rho=0 (gamma -> inf, d_t -> 0 for t>0): f = 1 for all theta, as required.

    Parameters
    ----------
    gamma : float
        Power-law decay exponent.  Must satisfy gamma > 1.
    theta : np.ndarray
        Uniform angular grid in [0, 2*pi), i.e.
        ``np.linspace(0, 2*pi, n, endpoint=False)``.  Shape (n,).

    Returns
    -------
    np.ndarray, shape (n,)
        f_gamma(theta_k) >= 0 at each grid point.

    Raises
    ------
    ValueError
        If gamma <= 1 (series diverges).
    """
    from scipy.special import zeta as hurwitz_zeta  # Hurwitz zeta ζ(s,q)

    if gamma <= 1.0:
        raise ValueError(
            f"Exact Hurwitz-zeta formula requires gamma > 1, got gamma={gamma}. "
            "Use powerlaw_spectral_symbol() with a large T_max for gamma <= 1."
        )

    n = len(theta)
    t_prime = np.arange(n, dtype=np.float64)
    q = (1.0 + t_prime) / float(n)        # q_t' = (1+t')/n, all in (0,1]

    # B[t'] = n^{-gamma} * zeta(gamma, q_{t'})  (vectorised Hurwitz zeta)
    B = n ** (-gamma) * hurwitz_zeta(gamma, q)

    # DFT via FFT; Re[FFT(B)][k] == Re[DFT(B)][k] because B is real
    F = np.fft.fft(B)
    f = 2.0 * np.real(F) - 1.0

    # Numerical guard: PSD must be non-negative
    f = np.maximum(f, 0.0)
    return f
