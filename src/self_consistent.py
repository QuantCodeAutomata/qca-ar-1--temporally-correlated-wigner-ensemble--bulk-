"""
Scalar self-consistent equation solver for temporally correlated Wigner ensembles.

The scalar self-consistent equation is:
    m(z) = integral_0^{2pi} [dtheta / (2pi)] * 1 / (-z - f(theta) * m(z))

where f(theta) is the power spectral density (spectral symbol) of the row covariance,
and z = x + i*eta with eta > 0 a small imaginary regulator.

The empirical spectral density is recovered as:
    rho(x) = Im(m(x + i*eta)) / pi

For the AR(1) model, f(theta) = (1 - rho^2) / (1 - 2*rho*cos(theta) + rho^2).
For the power-law model, f(theta) = sum_{t in Z} d_{|t|} * exp(i t theta).

Custom — Context7 found no library equivalent (paper scalar self-consistent equation).
"""

import numpy as np
from typing import Optional, Tuple


# --------------------------------------------------------------------------- #
#  Spectral symbols
# --------------------------------------------------------------------------- #

def ar1_spectral_symbol(rho: float, theta: np.ndarray) -> np.ndarray:
    """
    AR(1) power spectral density: f(theta) = (1 - rho^2)/(1 - 2*rho*cos(theta) + rho^2).

    At rho=0, f(theta) = 1 for all theta (reduces to GUE/GOE semicircle).

    Parameters
    ----------
    rho : float
        AR(1) correlation parameter, |rho| < 1.
    theta : np.ndarray
        Angular frequencies in [0, 2*pi].

    Returns
    -------
    np.ndarray
        f(theta) values.
    """
    if abs(rho) < 1e-14:
        return np.ones_like(theta)
    return (1.0 - rho ** 2) / (1.0 - 2.0 * rho * np.cos(theta) + rho ** 2)


# --------------------------------------------------------------------------- #
#  Fixed-point solver
# --------------------------------------------------------------------------- #

def _fixed_point_step(
    m: complex,
    z: complex,
    f_vals: np.ndarray,
    d_theta: float,
) -> complex:
    """
    One step of the fixed-point map: m_{k+1} = Phi(m_k).

    Phi(m) = (1/(2pi)) integral_0^{2pi} 1/(-z - f(theta)*m) dtheta

    Approximated by quadrature: Phi(m) ≈ sum_j [d_theta/(2pi)] * 1/(-z - f_j * m).

    Parameters
    ----------
    m : complex
        Current iterate.
    z : complex
        Complex spectral parameter.
    f_vals : np.ndarray
        Values of f(theta) on the quadrature grid.
    d_theta : float
        Quadrature step size (theta_grid[1] - theta_grid[0]).

    Returns
    -------
    complex
        Next iterate m_{k+1}.
    """
    integrand = 1.0 / (-z - f_vals * m)
    return np.sum(integrand) * d_theta / (2.0 * np.pi)


def solve_sc_at_z(
    z: complex,
    f_vals: np.ndarray,
    d_theta: float,
    m_init: Optional[complex] = None,
    max_iter: int = 5000,
    tol: float = 1e-12,
    alpha: float = 0.5,
) -> Tuple[complex, bool]:
    """
    Solve the scalar self-consistent equation at a single z by fixed-point iteration.

    Iterates: m_{k+1} = alpha * Phi(m_k) + (1-alpha) * m_k
    until |m_{k+1} - m_k| < tol.

    Parameters
    ----------
    z : complex
        Spectral parameter (typically x + 1j*eta).
    f_vals : np.ndarray
        Quadrature values of the spectral symbol f(theta).
    d_theta : float
        Quadrature step size.
    m_init : complex, optional
        Initial guess. Defaults to -1/z if None.
    max_iter : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance on |m_{k+1} - m_k|.
    alpha : float
        Damping parameter in (0, 1]. alpha=1 is undamped.

    Returns
    -------
    m : complex
        Converged value of m.
    converged : bool
        Whether convergence was reached within max_iter.
    """
    m = m_init if m_init is not None else (-1.0 / z)
    converged = False
    for _ in range(max_iter):
        m_new_raw = _fixed_point_step(m, z, f_vals, d_theta)
        m_new = alpha * m_new_raw + (1.0 - alpha) * m
        if abs(m_new - m) < tol:
            converged = True
            m = m_new
            break
        m = m_new
    return m, converged


def solve_sc_density(
    f_vals: np.ndarray,
    d_theta: float,
    x_grid: np.ndarray,
    eta: float,
    max_iter: int = 5000,
    tol: float = 1e-12,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve the scalar self-consistent equation on a grid of x values.

    Uses continuation: the converged m at x_j initializes the solver at x_{j+1}.
    The x_grid should be ordered (typically left-to-right), and the first point
    should be well inside the support where Im(m) is large.

    Parameters
    ----------
    f_vals : np.ndarray
        Values of f(theta) on the quadrature grid.
    d_theta : float
        Quadrature step size.
    x_grid : np.ndarray
        Array of real parts of z = x + i*eta.
    eta : float
        Imaginary regulator (small positive).
    max_iter : int
        Maximum fixed-point iterations per x.
    tol : float
        Fixed-point convergence tolerance.
    alpha : float
        Damping coefficient.

    Returns
    -------
    m_vals : np.ndarray of complex, shape (len(x_grid),)
        Converged m values.
    density : np.ndarray of float, shape (len(x_grid),)
        Empirical spectral density estimate: Im(m) / pi.
    """
    m_vals = np.zeros(len(x_grid), dtype=complex)
    converged_flags = np.zeros(len(x_grid), dtype=bool)

    # Seed from center of grid or left edge
    m = -1.0 / complex(x_grid[0], eta)

    for idx, x in enumerate(x_grid):
        z = complex(x, eta)
        m, conv = solve_sc_at_z(z, f_vals, d_theta, m_init=m, max_iter=max_iter, tol=tol, alpha=alpha)
        m_vals[idx] = m
        converged_flags[idx] = conv

    density = np.imag(m_vals) / np.pi
    return m_vals, density


def solve_sc_eq_ar1(
    rho: float,
    x_grid: np.ndarray,
    eta: float,
    n_theta: int = 4000,
    max_iter: int = 5000,
    tol: float = 1e-12,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the self-consistent density for the AR(1) ensemble.

    Parameters
    ----------
    rho : float
        AR(1) correlation parameter.
    x_grid : np.ndarray
        x values at which to evaluate the density.
    eta : float
        Imaginary regulator.
    n_theta : int
        Number of quadrature points in [0, 2*pi].
    max_iter : int
        Max fixed-point iterations.
    tol : float
        Convergence tolerance.
    alpha : float
        Damping.

    Returns
    -------
    m_vals : np.ndarray of complex
    density : np.ndarray of float
    """
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    d_theta = theta[1] - theta[0]
    f_vals = ar1_spectral_symbol(rho, theta)
    return solve_sc_density(f_vals, d_theta, x_grid, eta, max_iter, tol, alpha)


def solve_sc_eq_powerlaw(
    gamma: float,
    x_grid: np.ndarray,
    eta: float,
    n_theta: int = 4000,
    T_max: int = 50000,
    max_iter: int = 5000,
    tol: float = 1e-12,
    alpha: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the self-consistent density for the power-law ensemble.

    For gamma > 1 the spectral symbol is computed exactly via the Hurwitz-zeta
    aliasing formula (zero truncation error, O(n log n) cost).  For gamma <= 1
    the series diverges, so the truncated Fourier sum with T_max terms is used.

    Parameters
    ----------
    gamma : float
        Power-law decay exponent.
    x_grid : np.ndarray
        x values at which to evaluate the density.
    eta : float
        Imaginary regulator.
    n_theta : int
        Quadrature points.
    T_max : int
        Truncation of the Fourier series (only used when gamma <= 1).
    max_iter : int
        Max fixed-point iterations.
    tol : float
        Convergence tolerance.
    alpha : float
        Damping.

    Returns
    -------
    m_vals : np.ndarray of complex
    density : np.ndarray of float
    """
    from src.powerlaw_matrix import (
        powerlaw_spectral_symbol,
        powerlaw_spectral_symbol_exact,
    )
    theta = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    d_theta = theta[1] - theta[0]

    if gamma > 1.0:
        # Exact representation — no truncation error (Context7-verified: no lib equiv.)
        f_vals = powerlaw_spectral_symbol_exact(gamma, theta)
    else:
        # Truncated sum; f_gamma(0) diverges as T_max -> inf for gamma <= 1
        f_vals = powerlaw_spectral_symbol(gamma, theta, T_max=T_max)

    return solve_sc_density(f_vals, d_theta, x_grid, eta, max_iter, tol, alpha)


# --------------------------------------------------------------------------- #
#  Semicircle law reference
# --------------------------------------------------------------------------- #

def semicircle_density(x_grid: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Wigner semicircle density: rho_sc(x) = (1/(2*pi)) * sqrt((4*sigma^2 - x^2)_+).

    For sigma=1, this integrates to 1 and has support [-2, 2].

    Parameters
    ----------
    x_grid : np.ndarray
        Evaluation points.
    sigma : float
        Variance scale. Support: [-2*sigma, 2*sigma].

    Returns
    -------
    np.ndarray
        Semicircle density values.
    """
    edge = 2.0 * sigma
    val = np.maximum(edge ** 2 - x_grid ** 2, 0.0)
    return np.sqrt(val) / (2.0 * np.pi * sigma ** 2)


# --------------------------------------------------------------------------- #
#  Self-consistent edge detection (AR(1) exact formula)
# --------------------------------------------------------------------------- #

def ar1_exact_edge(rho: float) -> float:
    """
    Compute the exact right spectral edge tau_0(rho) for the AR(1) ensemble.

    Derivation:
      sigma_1 = (1+rho)/(1-rho), s = sigma_1 + 1/sigma_1
      R(a) = (a - sigma_1)(a - 1/sigma_1)
      I(a) = (1/a) * (1 + 1/sqrt(R(a)))
      Algebraic edge equation: 2a - s = (2*R(a)/a) * (sqrt(R(a)) + 1)

    Parameters
    ----------
    rho : float
        AR(1) correlation parameter, |rho| < 1.

    Returns
    -------
    float
        Right spectral edge tau_0.
    """
    from scipy.optimize import brentq

    if abs(rho) < 1e-10:
        return 2.0  # degenerate semicircle case

    sigma1 = (1.0 + rho) / (1.0 - rho)
    s = sigma1 + 1.0 / sigma1
    sig_inv = 1.0 / sigma1

    def edge_eq(a: float) -> float:
        R = (a - sigma1) * (a - sig_inv)
        if R <= 0:
            return -1.0  # outside valid domain
        sqrtR = np.sqrt(R)
        lhs = 2.0 * a - s
        rhs = (2.0 * R / a) * (sqrtR + 1.0)
        return lhs - rhs

    # Root must be > sigma1
    a_lo = sigma1 + 1e-10
    a_hi = sigma1 * 10.0
    # Expand upper bound until sign changes
    while edge_eq(a_hi) * edge_eq(a_lo) >= 0:
        a_hi *= 2.0
        if a_hi > 1e6:
            raise RuntimeError(f"Could not bracket edge root for rho={rho}")

    a_star = brentq(edge_eq, a_lo, a_hi, xtol=1e-12)

    # Compute I(a*)
    R_star = (a_star - sigma1) * (a_star - sig_inv)
    I_star = (1.0 / a_star) * (1.0 + 1.0 / np.sqrt(R_star))
    tau_0 = a_star * np.sqrt(I_star)
    return float(tau_0)
