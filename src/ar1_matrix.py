"""
AR(1) row-independent symmetric Wigner-type matrix generation.

Reference: Paper on temporally correlated Wigner ensembles.
Model: S_ij = S_ji = sigma/sqrt(N) * eta_i(j) for i <= j,
where for row i, eta_i(i) ~ N(0,1) and
eta_i(j) = rho * eta_i(j-1) + sqrt(1-rho^2) * epsilon_i(j) for j > i,
with epsilon_i(j) i.i.d. standard normal, and rows independent.

Custom — Context7 found no library equivalent (paper AR(1) ensemble definition).
"""

import numpy as np
from typing import Optional


def generate_ar1_row(
    length: int,
    rho: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate a single AR(1) row process of given length.

    Parameters
    ----------
    length : int
        Number of entries in the row (= N - i + 1 for row i).
    rho : float
        AR(1) correlation parameter in (-1, 1).
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    np.ndarray of shape (length,)
        Stationary AR(1) Gaussian process values.
    """
    assert -1.0 < rho < 1.0, f"rho must be in (-1,1), got {rho}"
    assert length >= 1, f"length must be >= 1, got {length}"

    noise_scale = np.sqrt(1.0 - rho ** 2)
    eta = np.empty(length)
    eta[0] = rng.standard_normal()
    for t in range(1, length):
        eta[t] = rho * eta[t - 1] + noise_scale * rng.standard_normal()
    return eta


def generate_ar1_matrix(
    N: int,
    rho: float,
    sigma: float = 1.0,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate one realization of the symmetric row-independent AR(1) Wigner matrix.

    S_ij = S_ji = sigma/sqrt(N) * eta_i(j) for i <= j (0-indexed).
    Each row i independently follows a Gaussian AR(1) process starting from
    entry i. Rows are independent across i.

    Parameters
    ----------
    N : int
        Matrix dimension.
    rho : float
        AR(1) temporal correlation parameter, |rho| < 1.
    sigma : float
        Variance scale (default 1.0).
    rng : np.random.Generator, optional
        Pre-existing RNG (takes priority over seed).
    seed : int, optional
        Integer seed for reproducibility if rng is None.

    Returns
    -------
    np.ndarray of shape (N, N), dtype float64
        Symmetric AR(1) Wigner matrix.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    assert N >= 2, f"N must be >= 2, got {N}"
    assert -1.0 < rho < 1.0, f"rho must be in (-1,1), got {rho}"

    scale = sigma / np.sqrt(N)
    S = np.zeros((N, N), dtype=np.float64)

    for i in range(N):
        length = N - i  # entries at columns i, i+1, ..., N-1
        eta = generate_ar1_row(length, rho, rng)
        S[i, i:] = eta
        S[i:, i] = eta  # symmetrize

    S *= scale
    return S


def validate_ar1_covariance(
    N: int,
    rho: float,
    sigma: float = 1.0,
    n_realizations: int = 5000,
    seed: int = 42,
) -> dict:
    """
    Numerically validate the AR(1) covariance structure.

    Checks:
    - Zero cross-row covariance.
    - Within-row lag correlation: Cov(S_{i,i+s}, S_{i,i+t}) = (sigma^2/N) * rho^|t-s|.
    - The covariance formula: Cov(S_ab, S_cd) = (sigma^2/N)*1[min(a,b)==min(c,d)]*rho^|max-min|.

    Parameters
    ----------
    N : int
        Small matrix size for pilot run (e.g. 20).
    rho : float
        AR(1) correlation parameter.
    sigma : float
        Variance scale.
    n_realizations : int
        Number of realizations for Monte Carlo estimation.
    seed : int
        RNG seed.

    Returns
    -------
    dict with keys:
        'max_within_row_error': max absolute deviation between empirical and theoretical
            within-row covariances.
        'max_cross_row_error': max absolute cross-row covariance (should be near 0).
        'n_realizations': number of realizations used.
    """
    rng = np.random.default_rng(seed)
    # Collect upper-triangle entries
    upper_entries = np.zeros((n_realizations, N, N))
    for k in range(n_realizations):
        S = generate_ar1_matrix(N, rho, sigma, rng=rng)
        upper_entries[k] = S

    # Empirical covariance of entries
    flat = upper_entries.reshape(n_realizations, N * N)
    emp_cov = np.cov(flat, rowvar=False)  # shape (N^2, N^2)

    # Check within-row pairs: row i, cols i and i+t
    max_within_err = 0.0
    for i in range(min(N, 5)):
        for t in range(min(N - i, 5)):
            idx_a = i * N + (i + t)   # S[i, i+t]
            for s in range(min(N - i, 5)):
                idx_b = i * N + (i + s)  # S[i, i+s]
                theory = (sigma ** 2 / N) * rho ** abs(t - s)
                err = abs(emp_cov[idx_a, idx_b] - theory)
                max_within_err = max(max_within_err, err)

    # Check cross-row covariance (rows 0 and 1, columns beyond diagonal)
    max_cross_err = 0.0
    if N >= 4:
        idx_a = 0 * N + 2   # S[0, 2]
        idx_b = 1 * N + 3   # S[1, 3]
        max_cross_err = abs(emp_cov[idx_a, idx_b])

    return {
        "max_within_row_error": float(max_within_err),
        "max_cross_row_error": float(max_cross_err),
        "n_realizations": n_realizations,
    }
