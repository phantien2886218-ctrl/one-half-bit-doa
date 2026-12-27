"""Nested and coprime arrays, difference-coarray MUSIC."""

from __future__ import annotations

import itertools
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
    source_corr: np.ndarray | None = None,
) -> np.ndarray:
    """Complex array snapshots, shape (M, P), with optional unequal powers, correlation & modulation."""
    mat = steering(positions, angles_deg)
    n_sources = len(angles_deg)
    if source_powers is None:
        p_vec = np.full(n_sources, 10.0 ** (snr_db / 10.0), dtype=float)
    else:
        p_vec = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)

    unit_sources = _draw_unit_sources(n_sources, n_snapshots, rng, modulation)
    if source_corr is not None:
        corr_mat = np.asarray(source_corr, dtype=complex)
        corr_mat = 0.5 * (corr_mat + corr_mat.conj().T)
        eigvals, eigvecs = np.linalg.eigh(corr_mat)
        sqrt_corr = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]
        unit_sources = sqrt_corr @ unit_sources
    sources = np.sqrt(p_vec)[:, None] * unit_sources
    noise = math.sqrt(0.5) * (
        rng.standard_normal((len(positions), n_snapshots))
        + 1j * rng.standard_normal((len(positions), n_snapshots))
    )
    return mat @ sources + noise


def simulate_ces_snapshots(
    positions: np.ndarray,
    angles_deg: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    rng: np.random.Generator,
    nu: float = float("inf"),
    source_powers: np.ndarray | None = None,
) -> np.ndarray:
    """Complex multivariate t-distribution CES snapshots x = z / sqrt(tau), tau ~ chi2(nu)/nu."""
    n_sources = len(angles_deg)
    if source_powers is None:
        p_vec = np.full(n_sources, 10.0 ** (snr_db / 10.0), dtype=float)
    else:
        p_vec = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)
    cov_x = theoretical_covariance_general(positions, angles_deg, p_vec, noise_power=1.0)
    eigvals, eigvecs = np.linalg.eigh(cov_x)
    sqrt_cov = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]
    z_white = math.sqrt(0.5) * (
        rng.standard_normal((len(positions), n_snapshots))
        + 1j * rng.standard_normal((len(positions), n_snapshots))
    )
    gauss_x = sqrt_cov @ z_white
    if math.isinf(float(nu)):
        return gauss_x
    nu_val = float(nu)
    if nu_val <= 0.0:
        raise ValueError("nu must be positive")
    tau = rng.chisquare(nu_val, size=n_snapshots) / nu_val
    return gauss_x / np.sqrt(tau)[None, :]


def fbss_covariance(cov: np.ndarray, sub_len: int) -> np.ndarray:
    """Forward-Backward Spatial Smoothing (FBSS) on an M x M ULA covariance matrix."""
    cov = np.asarray(cov, dtype=complex)
    cov = 0.5 * (cov + cov.conj().T)
    m = cov.shape[0]
    if sub_len <= 0 or sub_len > m:
        raise ValueError(f"sub_len={sub_len} invalid for M={m}")
    r_fb = 0.5 * (cov + cov[::-1, ::-1].conj())
    n_sub = m - sub_len + 1
    out = np.zeros((sub_len, sub_len), dtype=complex)
    for s in range(n_sub):
        out += r_fb[s : s + sub_len, s : s + sub_len]
    out /= float(n_sub)
    return 0.5 * (out + out.conj().T)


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

    def spectrum(self, cov: np.ndarray, n_sources: int | None = None) -> np.ndarray:
        k = self.n_sources if n_sources is None else int(n_sources)
        smoothed = self.smoothed_covariance(cov)
        _, eigvecs = np.linalg.eigh(smoothed)
        noise = eigvecs[:, : smoothed.shape[0] - k]
        proj = noise.conj().T @ self.manifold
        denom = np.sum(np.abs(proj) ** 2, axis=0)
        return 1.0 / np.maximum(denom, 1e-15)

    def estimate(self, cov: np.ndarray, parabolic: bool = True, n_sources: int | None = None) -> np.ndarray:
        k = self.n_sources if n_sources is None else int(n_sources)
        spec = self.spectrum(cov, n_sources=k)
        return select_music_peaks(spec, self.grid_deg, k, parabolic=parabolic)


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
        self._fbss_manifolds: dict[int, np.ndarray] = {}

    def estimate(self, cov: np.ndarray, n_sources: int | None = None) -> np.ndarray:
        k = self.n_sources if n_sources is None else int(n_sources)
        cov = 0.5 * (cov + cov.conj().T)
        _, vectors = np.linalg.eigh(cov)
        noise = vectors[:, : self.n_sensors - k]
        projected = noise.conj().T @ self.manifold
        spectrum = 1.0 / np.maximum(np.sum(np.abs(projected) ** 2, axis=0), 1e-15)
        return select_music_peaks(spectrum, self.grid, k, parabolic=True)

    def estimate_fbss(self, cov: np.ndarray, sub_len: int, n_sources: int | None = None) -> np.ndarray:
        k = self.n_sources if n_sources is None else int(n_sources)
        r_fb = fbss_covariance(cov, sub_len)
        if sub_len not in self._fbss_manifolds:
            pos = np.arange(sub_len, dtype=float)[:, None]
            ang = np.deg2rad(self.grid)[None, :]
            self._fbss_manifolds[sub_len] = np.exp(-1j * np.pi * pos * np.sin(ang))
        man = self._fbss_manifolds[sub_len]
        _, vectors = np.linalg.eigh(r_fb)
        noise = vectors[:, : sub_len - k]
        projected = noise.conj().T @ man
        spectrum = 1.0 / np.maximum(np.sum(np.abs(projected) ** 2, axis=0), 1e-15)
        return select_music_peaks(spectrum, self.grid, k, parabolic=True)


def matched_doa_metrics(
    estimates: np.ndarray,
    truths: np.ndarray,
    min_sep_deg: float,
) -> dict[str, float]:
    """Optimal 1-to-1 ordered matching metrics for source-count mismatch K_hat != K."""
    est = np.sort(np.asarray(estimates, dtype=float))
    tru = np.sort(np.asarray(truths, dtype=float))
    k_est, k_tru = est.size, tru.size
    small, large = (est, tru) if k_est <= k_tru else (tru, est)
    m, n = small.size, large.size

    inf = 1e30
    dp = np.full((m + 1, n + 1), inf, dtype=float)
    dp[0, :] = 0.0
    take = np.zeros((m + 1, n + 1), dtype=bool)
    for i in range(1, m + 1):
        for j in range(i, n + 1):
            skip_cost = dp[i, j - 1]
            take_cost = dp[i - 1, j - 1] + (small[i - 1] - large[j - 1]) ** 2
            if take_cost <= skip_cost:
                dp[i, j] = take_cost
                take[i, j] = True
            else:
                dp[i, j] = skip_cost

    matched_large = set()
    i, j = m, n
    while i > 0 and j > 0:
        if take[i, j]:
            matched_large.add(j - 1)
            i -= 1
            j -= 1
        else:
            j -= 1

    matched_rmse_deg = float(math.sqrt(dp[m, n] / max(m, 1)))
    spurious_far = 0.0
    extra_min_dist_deg = 0.0
    if k_est > k_tru:
        extra_dists = [
            float(np.min(np.abs(est[idx] - tru)))
            for idx in range(k_est)
            if idx not in matched_large
        ]
        if extra_dists:
            extra_min_dist_deg = float(max(extra_dists))
            spurious_far = float(any(d > 0.5 * min_sep_deg for d in extra_dists))

    return {
        "matched_rmse_deg": matched_rmse_deg,
        "n_missed": float(max(k_tru - k_est, 0)),
        "spurious_far": spurious_far,
        "extra_min_dist_deg": extra_min_dist_deg,
    }


def summarize(errors: list[float]) -> dict[str, float]:
    """Summarize Monte Carlo DOA errors (RMSE, median, >5 deg failure rate)."""
    values = np.asarray(errors, dtype=float)
    return {
        "rmse_deg": float(np.sqrt(np.mean(values**2))),
        "median_deg": float(np.median(values)),
        "failure_rate_gt5": float(np.mean(values > 5.0)),
        "n_trials": int(values.size),
    }


# ---------------------------------------------------------------------------
# 2D Uniform Rectangular Array (URA), Unitary ESPRIT & Coarse-to-Fine MUSIC
# ---------------------------------------------------------------------------


def angles_to_uv(
    az_deg: np.ndarray | float,
    el_deg: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert azimuth phi and elevation theta (from +z, deg) to direction cosines (u, v)."""
    az = np.deg2rad(np.asarray(az_deg, dtype=float))
    el = np.deg2rad(np.asarray(el_deg, dtype=float))
    s_el = np.sin(el)
    return s_el * np.cos(az), s_el * np.sin(az)


def uv_to_angles(
    u: np.ndarray | float,
    v: np.ndarray | float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert direction cosines (u, v) to (azimuth_deg, elevation_deg)."""
    u_arr = np.asarray(u, dtype=float)
    v_arr = np.asarray(v, dtype=float)
    r = np.clip(np.hypot(u_arr, v_arr), 0.0, 1.0)
    el_deg = np.rad2deg(np.arcsin(r))
    az_deg = np.rad2deg(np.arctan2(v_arr, u_arr))
    return az_deg, el_deg


def ura_positions(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray]:
    """Row-major (x, y) half-wavelength grid coordinates for an nx x ny URA."""
    x_pos = np.repeat(np.arange(int(nx), dtype=float), int(ny))
    y_pos = np.tile(np.arange(int(ny), dtype=float), int(nx))
    return x_pos, y_pos


def ura_steering(
    nx: int,
    ny: int,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
) -> np.ndarray:
    """2D URA steering matrix a(u, v) = a_x(u) kron a_y(v), shape (nx*ny, K)."""
    x_pos, y_pos = ura_positions(nx, ny)
    u, v = angles_to_uv(az_deg, el_deg)
    u = np.atleast_1d(u)
    v = np.atleast_1d(v)
    phase = x_pos[:, None] * u[None, :] + y_pos[:, None] * v[None, :]
    return np.exp(-1j * math.pi * phase)


def theoretical_ura_covariance(
    nx: int,
    ny: int,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    source_powers: np.ndarray | float,
    noise_power: float = 1.0,
) -> np.ndarray:
    """Exact 2D URA covariance A diag(p) A^H + noise_power * I."""
    n_sources = np.asarray(az_deg, dtype=float).size
    powers = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)
    mat = ura_steering(nx, ny, az_deg, el_deg)
    cov = (mat * powers[None, :]) @ mat.conj().T + float(noise_power) * np.eye(int(nx) * int(ny))
    return 0.5 * (cov + cov.conj().T)


def simulate_ura_snapshots(
    nx: int,
    ny: int,
    az_deg: np.ndarray,
    el_deg: np.ndarray,
    snr_db: float,
    n_snapshots: int,
    rng: np.random.Generator,
    source_powers: np.ndarray | None = None,
    modulation: str = "gaussian",
) -> np.ndarray:
    """Complex 2D URA snapshots of shape (nx*ny, n_snapshots)."""
    mat = ura_steering(nx, ny, az_deg, el_deg)
    n_sources = np.asarray(az_deg, dtype=float).size
    if source_powers is None:
        p_vec = np.full(n_sources, 10.0 ** (snr_db / 10.0), dtype=float)
    else:
        p_vec = np.broadcast_to(np.asarray(source_powers, dtype=float), (n_sources,)).astype(float)
    unit_sources = _draw_unit_sources(n_sources, n_snapshots, rng, modulation)
    sources = np.sqrt(p_vec)[:, None] * unit_sources
    noise = math.sqrt(0.5) * (
        rng.standard_normal((int(nx) * int(ny), n_snapshots))
        + 1j * rng.standard_normal((int(nx) * int(ny), n_snapshots))
    )
    return mat @ sources + noise


def _wrap_deg(diff: np.ndarray) -> np.ndarray:
    return (diff + 180.0) % 360.0 - 180.0


def matched_2d_doa_errors(
    est_az_deg: np.ndarray,
    est_el_deg: np.ndarray,
    true_az_deg: np.ndarray,
    true_el_deg: np.ndarray,
) -> dict[str, float]:
    """Exact optimal 1-to-1 permutation matching for 2D (azimuth, elevation) errors."""
    e_az = np.asarray(est_az_deg, dtype=float).ravel()
    e_el = np.asarray(est_el_deg, dtype=float).ravel()
    t_az = np.asarray(true_az_deg, dtype=float).ravel()
    t_el = np.asarray(true_el_deg, dtype=float).ravel()
    k = t_az.size
    if e_az.size != k or e_el.size != k or t_el.size != k:
        raise ValueError("2D DOA estimate and truth arrays must share length K")

    best_cost = math.inf
    best_perm = tuple(range(k))
    for perm in itertools.permutations(range(k)):
        idx = list(perm)
        d_az = _wrap_deg(e_az[idx] - t_az)
        d_el = e_el[idx] - t_el
        cost = float(np.sum(d_az * d_az + d_el * d_el))
        if cost < best_cost:
            best_cost = cost
            best_perm = perm

    idx = list(best_perm)
    d_az = _wrap_deg(e_az[idx] - t_az)
    d_el = e_el[idx] - t_el
    az_rmse = float(np.sqrt(np.mean(d_az * d_az)))
    el_rmse = float(np.sqrt(np.mean(d_el * d_el)))
    joint_rmse = float(math.sqrt(0.5 * (az_rmse * az_rmse + el_rmse * el_rmse)))
    eu, ev = angles_to_uv(e_az[idx], e_el[idx])
    tu, tv = angles_to_uv(t_az, t_el)
    uv_rmse = float(np.sqrt(np.mean((eu - tu) ** 2 + (ev - tv) ** 2) * 0.5))
    return {
        "az_rmse_deg": az_rmse,
        "el_rmse_deg": el_rmse,
        "joint_rmse_deg": joint_rmse,
        "uv_rmse": uv_rmse,
    }


def _unitary_q_matrix(n: int) -> np.ndarray:
    """Centro-Hermitian unitary matrix Q_n satisfying Pi_n Q_n* = Q_n."""
    n = int(n)
    k = n // 2
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    eye_k = np.eye(k, dtype=complex)
    pi_k = eye_k[::-1].copy()
    if n % 2 == 0:
        top = np.hstack([eye_k, 1j * eye_k])
        bot = np.hstack([pi_k, -1j * pi_k])
        return inv_sqrt2 * np.vstack([top, bot])
    z_col = np.zeros((k, 1), dtype=complex)
    z_row = np.zeros((1, k), dtype=complex)
    top = np.hstack([eye_k, z_col, 1j * eye_k])
    mid = np.hstack([z_row, np.array([[math.sqrt(2.0) + 0j]]), z_row])
    bot = np.hstack([pi_k, z_col, -1j * pi_k])
    return inv_sqrt2 * np.vstack([top, mid, bot])


class URAUnitaryESPRIT:
    """Closed-form auto-paired 2D Unitary ESPRIT (zero scipy) for half-wavelength URA."""

    def __init__(self, nx: int, ny: int, n_sources: int) -> None:
        self.nx = int(nx)
        self.ny = int(ny)
        self.n_sources = int(n_sources)
        q_x = _unitary_q_matrix(self.nx)
        q_y = _unitary_q_matrix(self.ny)
        self.q_2d = np.kron(q_x, q_y)

        def _shift_pair(n: int, q_n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            q_m1 = _unitary_q_matrix(n - 1)
            j2 = np.hstack([np.zeros((n - 1, 1)), np.eye(n - 1)])
            prod = q_m1.conj().T @ j2 @ q_n
            return 2.0 * np.real(prod), 2.0 * np.imag(prod)

        k1_x, k2_x = _shift_pair(self.nx, q_x)
        k1_y, k2_y = _shift_pair(self.ny, q_y)
        eye_x = np.eye(self.nx, dtype=float)
        eye_y = np.eye(self.ny, dtype=float)
        self.kx1 = np.kron(k1_x, eye_y)
        self.kx2 = np.kron(k2_x, eye_y)
        self.ky1 = np.kron(eye_x, k1_y)
        self.ky2 = np.kron(eye_x, k2_y)

    def estimate_uv(
        self,
        cov: np.ndarray,
        n_sources: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        k = self.n_sources if n_sources is None else int(n_sources)
        cov_h = 0.5 * (np.asarray(cov, dtype=complex) + np.asarray(cov, dtype=complex).conj().T)
        r_real = np.real(self.q_2d.conj().T @ cov_h @ self.q_2d)
        r_real = 0.5 * (r_real + r_real.T)
        _, eigvecs = np.linalg.eigh(r_real)
        e_s = eigvecs[:, -k:]

        psi_x, *_ = np.linalg.lstsq(self.kx1 @ e_s, self.kx2 @ e_s, rcond=None)
        psi_y, *_ = np.linalg.lstsq(self.ky1 @ e_s, self.ky2 @ e_s, rcond=None)
        lam = np.linalg.eigvals(psi_x + 1j * psi_y)
        # Steering uses exp(-j pi m u) => spatial freq mu = -pi u
        u_hat = -(2.0 / math.pi) * np.arctan(np.real(lam))
        v_hat = -(2.0 / math.pi) * np.arctan(np.imag(lam))
        return u_hat, v_hat

    def estimate(
        self,
        cov: np.ndarray,
        n_sources: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        u_hat, v_hat = self.estimate_uv(cov, n_sources=n_sources)
        return uv_to_angles(u_hat, v_hat)


class URAMusic2D:
    """Coarse-to-fine 2D MUSIC in direction cosines (u, v) for half-wavelength URA."""

    def __init__(
        self,
        nx: int,
        ny: int,
        n_sources: int,
        coarse_grid_n: int = 81,
        fine_half_span: float = 0.03,
        fine_n: int = 21,
        min_sep_uv: float = 0.15,
    ) -> None:
        self.nx = int(nx)
        self.ny = int(ny)
        self.n_sources = int(n_sources)
        self.coarse_grid_n = int(coarse_grid_n)
        self.fine_half_span = float(fine_half_span)
        self.fine_n = int(fine_n)
        self.min_sep_uv = float(min_sep_uv)
        self.x_pos, self.y_pos = ura_positions(self.nx, self.ny)
        self.u_axis = np.linspace(-0.99, 0.99, self.coarse_grid_n)
        self.v_axis = np.linspace(-0.99, 0.99, self.coarse_grid_n)
        uu, vv = np.meshgrid(self.u_axis, self.v_axis, indexing="ij")
        self._vis_mask = (uu * uu + vv * vv) <= (0.995**2)
        self._u_vis = uu[self._vis_mask]
        self._v_vis = vv[self._vis_mask]
        phase = self.x_pos[:, None] * self._u_vis[None, :] + self.y_pos[:, None] * self._v_vis[None, :]
        self._coarse_man = np.exp(-1j * math.pi * phase)

    def _eval_points(self, noise_sub: np.ndarray, u_pts: np.ndarray, v_pts: np.ndarray) -> np.ndarray:
        phase = self.x_pos[:, None] * u_pts[None, :] + self.y_pos[:, None] * v_pts[None, :]
        man = np.exp(-1j * math.pi * phase)
        proj = noise_sub.conj().T @ man
        return 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-15)

    def spectrum_uv(
        self,
        cov: np.ndarray,
        n_grid: int | None = None,
        n_sources: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = self.n_sources if n_sources is None else int(n_sources)
        cov_h = 0.5 * (np.asarray(cov, dtype=complex) + np.asarray(cov, dtype=complex).conj().T)
        _, eigvecs = np.linalg.eigh(cov_h)
        noise = eigvecs[:, : cov_h.shape[0] - k]
        if n_grid is None or int(n_grid) == self.coarse_grid_n:
            proj = noise.conj().T @ self._coarse_man
            vals = 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-15)
            spec = np.zeros((self.coarse_grid_n, self.coarse_grid_n), dtype=float)
            spec[self._vis_mask] = vals
            return self.u_axis.copy(), self.v_axis.copy(), spec
        gn = int(n_grid)
        u_ax = np.linspace(-0.99, 0.99, gn)
        v_ax = np.linspace(-0.99, 0.99, gn)
        uu, vv = np.meshgrid(u_ax, v_ax, indexing="ij")
        mask = (uu * uu + vv * vv) <= (0.995**2)
        vals = self._eval_points(noise, uu[mask], vv[mask])
        spec = np.zeros((gn, gn), dtype=float)
        spec[mask] = vals
        return u_ax, v_ax, spec

    def estimate_uv(
        self,
        cov: np.ndarray,
        n_sources: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        k = self.n_sources if n_sources is None else int(n_sources)
        cov_h = 0.5 * (np.asarray(cov, dtype=complex) + np.asarray(cov, dtype=complex).conj().T)
        _, eigvecs = np.linalg.eigh(cov_h)
        noise = eigvecs[:, : cov_h.shape[0] - k]

        proj = noise.conj().T @ self._coarse_man
        vals = 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-15)
        spec = np.zeros((self.coarse_grid_n, self.coarse_grid_n), dtype=float)
        spec[self._vis_mask] = vals

        # 8-neighbor 2D local maxima inside visible disk
        c = spec[1:-1, 1:-1]
        is_peak = np.ones_like(c, dtype=bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                is_peak &= c >= spec[1 + di : self.coarse_grid_n - 1 + di, 1 + dj : self.coarse_grid_n - 1 + dj]
        is_peak &= self._vis_mask[1:-1, 1:-1] & (c > 0.0)
        pi, pj = np.nonzero(is_peak)
        pi += 1
        pj += 1
        order = np.argsort(spec[pi, pj])[::-1]

        chosen: list[tuple[float, float]] = []
        for idx in order:
            uc, vc = float(self.u_axis[pi[idx]]), float(self.v_axis[pj[idx]])
            if all(math.hypot(uc - u0, vc - v0) >= self.min_sep_uv for u0, v0 in chosen):
                chosen.append((uc, vc))
                if len(chosen) == k:
                    break

        if len(chosen) < k:
            vis_order = np.argsort(vals)[::-1]
            for idx in vis_order:
                uc, vc = float(self._u_vis[idx]), float(self._v_vis[idx])
                if all(math.hypot(uc - u0, vc - v0) >= self.min_sep_uv for u0, v0 in chosen):
                    chosen.append((uc, vc))
                    if len(chosen) == k:
                        break
            while len(chosen) < k:
                idx = int(vis_order[len(chosen)])
                chosen.append((float(self._u_vis[idx]), float(self._v_vis[idx])))

        # Local fine grid + separable 1D parabolic interpolation on smooth null spectrum
        u_est = np.empty(k, dtype=float)
        v_est = np.empty(k, dtype=float)
        span = self.fine_half_span
        for m, (u0, v0) in enumerate(chosen):
            uf = np.linspace(max(-0.99, u0 - span), min(0.99, u0 + span), self.fine_n)
            vf = np.linspace(max(-0.99, v0 - span), min(0.99, v0 + span), self.fine_n)
            uuf, vvf = np.meshgrid(uf, vf, indexing="ij")
            phase = self.x_pos[:, None] * uuf.ravel()[None, :] + self.y_pos[:, None] * vvf.ravel()[None, :]
            man = np.exp(-1j * math.pi * phase)
            proj = noise.conj().T @ man
            null_vals = np.sum(np.abs(proj) ** 2, axis=0).reshape(self.fine_n, self.fine_n)
            null_vals[uuf * uuf + vvf * vvf > 0.999] = np.inf
            bi, bj = np.unravel_index(int(np.argmin(null_vals)), null_vals.shape)

            du = 0.0
            if 0 < bi < self.fine_n - 1 and math.isfinite(null_vals[bi - 1, bj]) and math.isfinite(null_vals[bi + 1, bj]):
                l_v, m_v, r_v = float(null_vals[bi - 1, bj]), float(null_vals[bi, bj]), float(null_vals[bi + 1, bj])
                denom = l_v - 2.0 * m_v + r_v
                if denom > 1e-18:
                    du = float(np.clip(0.5 * (l_v - r_v) / denom, -0.5, 0.5)) * float(uf[1] - uf[0])
            dv = 0.0
            if 0 < bj < self.fine_n - 1 and math.isfinite(null_vals[bi, bj - 1]) and math.isfinite(null_vals[bi, bj + 1]):
                l_v, m_v, r_v = float(null_vals[bi, bj - 1]), float(null_vals[bi, bj]), float(null_vals[bi, bj + 1])
                denom = l_v - 2.0 * m_v + r_v
                if denom > 1e-18:
                    dv = float(np.clip(0.5 * (l_v - r_v) / denom, -0.5, 0.5)) * float(vf[1] - vf[0])

            uu_r, vv_r = float(uf[bi] + du), float(vf[bj] + dv)
            norm_r = math.hypot(uu_r, vv_r)
            if norm_r > 0.999:
                uu_r *= 0.999 / norm_r
                vv_r *= 0.999 / norm_r
            u_est[m] = uu_r
            v_est[m] = vv_r
        return u_est, v_est

    def estimate(
        self,
        cov: np.ndarray,
        n_sources: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        u_hat, v_hat = self.estimate_uv(cov, n_sources=n_sources)
        return uv_to_angles(u_hat, v_hat)
