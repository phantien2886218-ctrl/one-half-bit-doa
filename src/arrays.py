"""Nested and coprime arrays, difference-coarray MUSIC."""

from __future__ import annotations

import math

import numpy as np

PAPER_N_SOURCES = 12


def source_angles(n_sources: int = PAPER_N_SOURCES) -> np.ndarray:
    """Uniform angles in [-60, 60] degrees, matching Section IV of the paper."""
    return -60.0 + np.arange(n_sources) * (120.0 / (n_sources - 1))


def nested_positions(n1: int = 5, n2: int = 5) -> np.ndarray:
    """Nested array with N1 + N2 sensors.

    Inner ULA at 1..N1 and outer ULA at (N1+1), 2(N1+1), ..., N2(N1+1),
    in units of a half wavelength.
    """
    inner = np.arange(1, n1 + 1)
    outer = (n1 + 1) * np.arange(1, n2 + 1)
    return np.concatenate([inner, outer]).astype(int)


def coprime_positions(m1: int = 3, m2: int = 5) -> np.ndarray:
    """Extended coprime array with 2*M1 + M2 - 1 sensors.

    Positions {0, M2, ..., (2*M1-1)*M2} union {0, M1, ..., (M2-1)*M1}.
    For M1=3, M2=5 this is 10 sensors.
    """
    first = m2 * np.arange(0, 2 * m1)
    second = m1 * np.arange(0, m2)
    return np.array(sorted(set(first.tolist()) | set(second.tolist())), dtype=int)


def steering(positions: np.ndarray, angles_deg: np.ndarray) -> np.ndarray:
    pos = np.asarray(positions, dtype=float)[:, None]
    ang = np.deg2rad(np.asarray(angles_deg, dtype=float))[None, :]
    return np.exp(-1j * np.pi * pos * np.sin(ang))


def sensor_power(n_sources: int, snr_db: float) -> tuple[float, float, float]:
    """Per-source power, noise variance, and complex sensor power.

    Noise variance is 1.  SNR is the per-source power in dB.
    """
    source_power = 10.0 ** (snr_db / 10.0)
    noise_power = 1.0
    total = n_sources * source_power + noise_power
    return source_power, noise_power, total


def theoretical_covariance_general(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float = 1.0,
) -> np.ndarray:
    """Exact covariance A diag(p) A^H + noise_power * I for arbitrary source powers."""
    n_sources = len(angles_deg)
    powers = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)
    mat = steering(positions, angles_deg)
    cov = (mat * powers[None, :]) @ mat.conj().T + float(noise_power) * np.eye(len(positions))
    return 0.5 * (cov + cov.conj().T)


def theoretical_correlation(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    snr_db: float,
) -> np.ndarray:
    """Normalized covariance R / E[|x_i|^2] for equal-power uncorrelated sources."""
    source_power, noise_power, total = sensor_power(len(angles_deg), snr_db)
    mat = steering(positions, angles_deg)
    cov = (source_power * (mat @ mat.conj().T)) + noise_power * np.eye(len(positions))
    return cov / total


def _draw_unit_sources(
    n_sources: int,
    n_snapshots: int,
    rng: np.random.Generator,
    modulation: str,
) -> np.ndarray:
    mod = modulation.lower()
    if mod == "gaussian":
        return math.sqrt(0.5) * (
            rng.standard_normal((n_sources, n_snapshots))
            + 1j * rng.standard_normal((n_sources, n_snapshots))
        )
    if mod == "qpsk":
        re = rng.choice((-1.0, 1.0), size=(n_sources, n_snapshots))
        im = rng.choice((-1.0, 1.0), size=(n_sources, n_snapshots))
        return math.sqrt(0.5) * (re + 1j * im)
    if mod == "16qam":
        levels = (-3.0, -1.0, 1.0, 3.0)
        re = rng.choice(levels, size=(n_sources, n_snapshots))
        im = rng.choice(levels, size=(n_sources, n_snapshots))
        return (re + 1j * im) / math.sqrt(10.0)
    raise ValueError(f"Unsupported modulation: {modulation}")


def simulate_snapshots(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    rng: np.random.Generator,
    source_powers: np.ndarray | None = None,
    modulation: str = "gaussian",
) -> np.ndarray:
    """Complex array snapshots, shape (M, P), with optional unequal powers & modulation."""
    mat = steering(positions, angles_deg)
    n_sources = len(angles_deg)
    if source_powers is None:
        p_vec = np.full(n_sources, 10.0 ** (snr_db / 10.0), dtype=float)
    else:
        p_vec = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)

    unit_sources = _draw_unit_sources(n_sources, n_snapshots, rng, modulation)
    sources = np.sqrt(p_vec)[:, None] * unit_sources
    noise = math.sqrt(0.5) * (
        rng.standard_normal((len(positions), n_snapshots))
        + 1j * rng.standard_normal((len(positions), n_snapshots))
    )
    return mat @ sources + noise


def _contiguous_span(lags: set[int]) -> int:
    length = 0
    while (length + 1) in lags and -(length + 1) in lags:
        length += 1
    return length


class CoarrayMUSIC:
    """Spatially smoothed difference-coarray MUSIC on the hole-free central ULA."""

    def __init__(
        self,
        positions: np.ndarray,
        n_sources: int,
        grid_deg: np.ndarray | None = None,
    ) -> None:
        self.positions = np.asarray(positions, dtype=int)
        self.n_sources = n_sources
        self.grid_deg = (
            np.linspace(-90.0, 90.0, 1801)
            if grid_deg is None
            else np.asarray(grid_deg, dtype=float)
        )
        pairs: dict[int, list[tuple[int, int]]] = {}
        for i, pi in enumerate(self.positions):
            for j, pj in enumerate(self.positions):
                pairs.setdefault(int(pi - pj), []).append((i, j))
        self.half_length = _contiguous_span(set(pairs))
        sub_len = self.half_length + 1
        if sub_len <= n_sources:
            raise ValueError(
                f"contiguous coarray length {2 * self.half_length + 1} "
                f"cannot separate {n_sources} sources"
            )
        self.lag_pairs = [
            pairs[lag] for lag in range(-self.half_length, self.half_length + 1)
        ]
        n_phys = len(self.positions)
        lag_mat = np.zeros((2 * self.half_length + 1, n_phys * n_phys), dtype=float)
        for lag_index, lag_list in enumerate(self.lag_pairs):
            weight = 1.0 / len(lag_list)
            for i, j in lag_list:
                lag_mat[lag_index, i * n_phys + j] = weight
        self._lag_matrix = lag_mat
        self._hankel_idx = np.arange(sub_len)[:, None] + np.arange(sub_len)[None, :]
        virtual_index = np.arange(sub_len, dtype=float)
        ang = np.deg2rad(self.grid_deg)
        self.manifold = np.exp(
            -1j * np.pi * virtual_index[:, None] * np.sin(ang)[None, :]
        )

    def smoothed_covariance(self, cov: np.ndarray) -> np.ndarray:
        coarray = self._lag_matrix @ np.asarray(cov, dtype=complex).reshape(-1)
        hankel = coarray[self._hankel_idx]
        smoothed = (hankel @ hankel.conj().T) / (self.half_length + 1)
        return 0.5 * (smoothed + smoothed.conj().T)

    def spectrum(self, cov: np.ndarray) -> np.ndarray:
        smoothed = self.smoothed_covariance(cov)
        _, eigvecs = np.linalg.eigh(smoothed)
        noise = eigvecs[:, : smoothed.shape[0] - self.n_sources]
        proj = noise.conj().T @ self.manifold
        denom = np.sum(np.abs(proj) ** 2, axis=0)
        return 1.0 / np.maximum(denom, 1e-15)

    def estimate(self, cov: np.ndarray) -> np.ndarray:
        spec = self.spectrum(cov)
        return select_music_peaks(spec, self.grid_deg, self.n_sources, parabolic=False)


def select_music_peaks(
    spectrum: np.ndarray,
    grid_deg: np.ndarray,
    n_sources: int,
    parabolic: bool = False,
) -> np.ndarray:
    """Pick n_sources spectral peaks, preserving all local maxima when fewer exist."""
    spec = np.asarray(spectrum, dtype=float)
    grid = np.asarray(grid_deg, dtype=float)
    peaks = np.zeros(spec.shape, dtype=bool)
    peaks[1:-1] = (spec[1:-1] > spec[:-2]) & (spec[1:-1] >= spec[2:])
    idx = np.flatnonzero(peaks)
    peak_set = set(idx.tolist())
    if idx.size >= n_sources:
        chosen = idx[np.argsort(spec[idx])[-n_sources:]]
    else:
        remaining = n_sources - idx.size
        mask = np.ones(spec.size, dtype=bool)
        mask[idx] = False
        non_peaks = np.flatnonzero(mask)
        fill = non_peaks[np.argsort(spec[non_peaks])[-remaining:]] if remaining > 0 else np.array([], dtype=int)
        chosen = np.concatenate([idx, fill]) if idx.size > 0 else fill

    if not parabolic:
        return np.sort(grid[chosen])

    step = float(grid[1] - grid[0])
    estimates = []
    for i in chosen:
        if int(i) in peak_set:
            left, mid, right = float(spec[i - 1]), float(spec[i]), float(spec[i + 1])
            denom = left - 2.0 * mid + right
            if denom < -1e-18:
                delta = float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))
            else:
                delta = 0.0
        else:
            delta = 0.0
        estimates.append(float(grid[i] + delta * step))
    return np.sort(np.asarray(estimates, dtype=float))


def rmse(estimates: np.ndarray, truths: np.ndarray) -> float:
    """RMSE in degrees after sorting both angle sets."""
    est = np.sort(np.asarray(estimates, dtype=float))
    truth = np.sort(np.asarray(truths, dtype=float))
    return float(np.sqrt(np.mean((est - truth) ** 2)))


def uniform_angles(n_sources: int) -> np.ndarray:
    """Uniform source grid with endpoints included in [-60, 60] degrees."""
    if n_sources == 1:
        return np.array([0.0])
    return -60.0 + np.arange(n_sources) * (120.0 / (n_sources - 1))


def component_std(n_sources: int, snr_db: float) -> float:
    """Standard deviation of one real or imaginary sensor component."""
    total_power = sensor_power(n_sources, snr_db)[2]
    return float(math.sqrt(total_power / 2.0))


def component_threshold(n_sources: int, snr_db: float, kappa: float) -> float:
    """Physical comparator voltage Lambda = kappa * sigma."""
    return float(kappa) * component_std(n_sources, snr_db)


def sample_covariance(snapshots: np.ndarray) -> np.ndarray:
    """Hermitian sample covariance (1/P) X X^H."""
    cov = snapshots @ snapshots.conj().T / snapshots.shape[1]
    return 0.5 * (cov + cov.conj().T)


class ULAMusic:
    """Spectral MUSIC on a half-wavelength uniform linear array."""

    def __init__(self, n_sensors: int, n_sources: int, step_deg: float = 0.1) -> None:
        self.n_sensors = n_sensors
        self.n_sources = n_sources
        self.grid = np.linspace(-90.0, 90.0, int(round(180.0 / step_deg)) + 1)
        position = np.arange(n_sensors, dtype=float)[:, None]
        angle = np.deg2rad(self.grid)[None, :]
        self.manifold = np.exp(-1j * np.pi * position * np.sin(angle))

    def estimate(self, cov: np.ndarray) -> np.ndarray:
        cov = 0.5 * (cov + cov.conj().T)
        _, vectors = np.linalg.eigh(cov)
        noise = vectors[:, : self.n_sensors - self.n_sources]
        projected = noise.conj().T @ self.manifold
        spectrum = 1.0 / np.maximum(np.sum(np.abs(projected) ** 2, axis=0), 1e-15)
        return select_music_peaks(spectrum, self.grid, self.n_sources, parabolic=True)


def summarize(errors: list[float]) -> dict[str, float]:
    """Summarize Monte Carlo DOA errors (RMSE, median, >5 deg failure rate)."""
    values = np.asarray(errors, dtype=float)
    return {
        "rmse_deg": float(np.sqrt(np.mean(values**2))),
        "median_deg": float(np.median(values)),
        "failure_rate_gt5": float(np.mean(values > 5.0)),
        "n_trials": int(values.size),
    }
