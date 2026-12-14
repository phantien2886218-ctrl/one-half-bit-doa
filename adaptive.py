"""Block Fisher update of the 1.5-bit threshold.

The comparator threshold for a block has to be chosen before that block is
sampled.  The normalized threshold is read from the fraction of zeros, and
the next threshold maximizes the Gaussian Fisher information of the
off-diagonal real and imaginary correlations.
"""

from __future__ import annotations

import numpy as np

from quantizer import (
    dg_drho,
    estimate_normalized_threshold,
    quantize_complex,
    recover_closed_form,
    tables,
)


def fisher_utility(rhos: np.ndarray, u: float) -> float:
    """Sum of (dg/drho)^2 / Var(Q_i Q_j) over a set of real correlations."""
    values = np.asarray(rhos, dtype=float).ravel()
    values = values[np.isfinite(values)]
    values = values[np.abs(values) <= 0.95]
    if values.size == 0:
        return 0.0
    slope = dg_drho(values, u)
    var = tables().variance(values, u)
    return float(np.sum((slope**2) / var))


def optimal_normalized_threshold(
    rhos: np.ndarray,
    u_grid: np.ndarray | None = None,
) -> float:
    if u_grid is None:
        u_grid = np.linspace(0.0, 1.5, 76)
    scores = [fisher_utility(rhos, float(u)) for u in u_grid]
    return float(u_grid[int(np.argmax(scores))])


def correlation_components(normalized_cov: np.ndarray) -> np.ndarray:
    """Real and imaginary parts of the strict upper triangle."""
    rows, cols = np.triu_indices(normalized_cov.shape[0], k=1)
    block = normalized_cov[rows, cols]
    return np.concatenate([np.real(block), np.imag(block)])


def update_threshold(
    alpha: float,
    u_hat: float,
    u_star: float,
    mu: float = 0.5,
    alpha_bounds: tuple[float, float] = (1e-3, 5.0),
) -> float:
    """Multiplicative step alpha <- alpha * (u_star / u_hat)^mu, with a cap."""
    u_hat = max(float(u_hat), 1e-3)
    u_star = max(float(u_star), 0.0)
    if u_star == 0.0:
        factor = 0.5
    else:
        factor = (u_star / u_hat) ** mu
    factor = float(np.clip(factor, 0.5, 2.0))
    updated = alpha * factor
    return float(np.clip(updated, alpha_bounds[0], alpha_bounds[1]))


def adaptive_covariance(
    snapshots: np.ndarray,
    alpha0: float = 0.05,
    mu: float = 0.5,
    block_size: int = 50,
) -> dict:
    """Quantize in blocks and average the recovered normalized covariances.

    ``snapshots`` is the analog waveform.  Only its quantized version enters
    the estimator.  The threshold used on a block is the one chosen from
    previous blocks.
    """
    n_snapshots = snapshots.shape[1]
    if block_size > n_snapshots:
        block_size = n_snapshots
    alpha = float(alpha0)
    recovered_sum = np.zeros((snapshots.shape[0], snapshots.shape[0]), dtype=complex)
    alpha_trace = []
    u_hat_trace = []
    u_star_trace = []
    n_blocks = 0
    for start in range(0, n_snapshots, block_size):
        block = snapshots[:, start : start + block_size]
        quantized = quantize_complex(block, alpha)
        u_hat = estimate_normalized_threshold(quantized)
        ry = quantized @ quantized.conj().T / quantized.shape[1]
        ry = 0.5 * (ry + ry.conj().T)
        recovered = recover_closed_form(ry, u_hat)
        recovered_sum += recovered
        rhos = correlation_components(recovered)
        u_star = optimal_normalized_threshold(rhos)
        alpha_trace.append(alpha)
        u_hat_trace.append(u_hat)
        u_star_trace.append(u_star)
        alpha = update_threshold(alpha, u_hat, u_star, mu=mu)
        n_blocks += 1
    return {
        "covariance": recovered_sum / n_blocks,
        "alpha": np.asarray(alpha_trace),
        "u_hat": np.asarray(u_hat_trace),
        "u_star": np.asarray(u_star_trace),
    }


def fixed_closed_form_covariance(snapshots: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    quantized = quantize_complex(snapshots, alpha)
    u_hat = estimate_normalized_threshold(quantized)
    ry = quantized @ quantized.conj().T / quantized.shape[1]
    ry = 0.5 * (ry + ry.conj().T)
    return recover_closed_form(ry, u_hat), u_hat


def paper_covariance(snapshots: np.ndarray, alpha: float) -> np.ndarray:
    from quantizer import recover_paper

    quantized = quantize_complex(snapshots, alpha)
    ry = quantized @ quantized.conj().T / quantized.shape[1]
    ry = 0.5 * (ry + ry.conj().T)
    return recover_paper(ry, alpha)


def one_bit_covariance(snapshots: np.ndarray) -> np.ndarray:
    from quantizer import recover_one_bit

    quantized = quantize_complex(snapshots, 0.0)
    ry = quantized @ quantized.conj().T / quantized.shape[1]
    ry = 0.5 * (ry + ry.conj().T)
    return recover_one_bit(ry)


def unquantized_covariance(snapshots: np.ndarray) -> np.ndarray:
    ry = snapshots @ snapshots.conj().T / snapshots.shape[1]
    return 0.5 * (ry + ry.conj().T)
