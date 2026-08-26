"""
Shared utilities for random matrix experiments.
"""

import numpy as np
from typing import Optional, Tuple
import scipy.linalg


def compute_eigenvalues(S: np.ndarray) -> np.ndarray:
    """
    Compute all eigenvalues of a symmetric matrix using LAPACK dsyevd.

    Parameters
    ----------
    S : np.ndarray of shape (N, N)
        Symmetric matrix.

    Returns
    -------
    np.ndarray of shape (N,)
        Eigenvalues in ascending order.
    """
    return scipy.linalg.eigh(S, eigvals_only=True)


def compute_top_eigenpairs(
    S: np.ndarray,
    k: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute top-k eigenvalue-eigenvector pairs of a symmetric matrix.

    Parameters
    ----------
    S : np.ndarray of shape (N, N)
        Symmetric matrix.
    k : int
        Number of top eigenpairs.

    Returns
    -------
    eigenvalues : np.ndarray of shape (k,), descending order
    eigenvectors : np.ndarray of shape (N, k), columns are eigenvectors
    """
    N = S.shape[0]
    vals, vecs = scipy.linalg.eigh(S, eigvals_only=False, subset_by_index=[N - k, N - 1])
    # eigh returns ascending; reverse for descending
    return vals[::-1], vecs[:, ::-1]


def empirical_density(
    eigenvalues: np.ndarray,
    n_bins: int = 100,
    density: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute empirical spectral density histogram.

    Parameters
    ----------
    eigenvalues : np.ndarray
        All eigenvalues (possibly from multiple realizations).
    n_bins : int
        Number of histogram bins.
    density : bool
        If True, return probability density (area=1).

    Returns
    -------
    bin_centers : np.ndarray of shape (n_bins,)
    hist_vals : np.ndarray of shape (n_bins,)
    """
    hist, edges = np.histogram(eigenvalues, bins=n_bins, density=density)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist


def ols_slope(log_x: np.ndarray, log_y: np.ndarray) -> Tuple[float, float]:
    """
    Ordinary least squares fit of log_y = slope * log_x + intercept.

    Parameters
    ----------
    log_x : np.ndarray
    log_y : np.ndarray

    Returns
    -------
    slope : float
    intercept : float
    """
    A = np.column_stack([log_x, np.ones(len(log_x))])
    result = np.linalg.lstsq(A, log_y, rcond=None)
    slope, intercept = result[0]
    return float(slope), float(intercept)


def skewness(x: np.ndarray) -> float:
    """Sample skewness (unbiased Fisher skewness)."""
    n = len(x)
    if n < 3:
        return float("nan")
    mu = np.mean(x)
    sigma = np.std(x, ddof=1)
    if sigma == 0:
        return float("nan")
    return float(np.mean(((x - mu) / sigma) ** 3))


def excess_kurtosis(x: np.ndarray) -> float:
    """Sample excess kurtosis (Fisher definition, E[z^4]-3)."""
    n = len(x)
    if n < 4:
        return float("nan")
    mu = np.mean(x)
    sigma = np.std(x, ddof=1)
    if sigma == 0:
        return float("nan")
    return float(np.mean(((x - mu) / sigma) ** 4) - 3.0)


def oganesyan_huse_ratio(eigenvalues_sorted_desc: np.ndarray) -> np.ndarray:
    """
    Compute Oganesyan-Huse gap ratios r_n for consecutive level spacings.

    r_n = min(delta_n, delta_{n+1}) / max(delta_n, delta_{n+1})
    delta_n = lambda_n - lambda_{n+1}  (gaps between sorted descending eigenvalues)

    Parameters
    ----------
    eigenvalues_sorted_desc : np.ndarray
        Eigenvalues in descending order.

    Returns
    -------
    np.ndarray of shape (len-2,)
        Gap ratios r_n for n=0..len-3.
    """
    lam = eigenvalues_sorted_desc
    deltas = lam[:-1] - lam[1:]  # positive gaps
    r = np.minimum(deltas[:-1], deltas[1:]) / np.maximum(deltas[:-1], deltas[1:])
    return r


def compute_ipr(v: np.ndarray) -> float:
    """
    Compute inverse participation ratio (IPR) of a vector.

    IPR = sum_i v_i^4   (assumes v is normalized, sum v_i^2 = 1).

    Parameters
    ----------
    v : np.ndarray
        Normalized eigenvector.

    Returns
    -------
    float
        IPR value. For a Haar-random vector: IPR ~ 3/N.
    """
    v_norm = v / np.linalg.norm(v)
    return float(np.sum(v_norm ** 4))
