"""Non-MUSIC coarray sparse solvers (IAA & SPICE) and causal tracking helpers."""

from __future__ import annotations

import math

import numpy as np

from src.arrays import CoarrayMUSIC, select_music_peaks
from src.quantizer import project_psd

TARGET_KAPPA = 0.4
SNR_SCHEDULE = (-10.0, -10.0, 0.0, 0.0, 10.0, 10.0)


def next_voltage(alpha: float, kappa_hat: float, target: float = TARGET_KAPPA) -> float:
    """One causal blockwise comparator update clipped to [0.2, 5.0] step factor."""
    factor = target / max(float(kappa_hat), 1e-3)
    factor = float(np.clip(factor, 0.2, 5.0))
    return float(np.clip(alpha * factor, 1e-4, 80.0))


class CoarraySparseSolvers:
    """Pure-NumPy covariance-domain Coarray IAA and SPICE on virtual ULA."""

    def __init__(
        self,
        music: CoarrayMUSIC,
        grid_step_deg: float = 0.5,
    ) -> None:
        self.music = music
        self.half = music.half_length
        self.sub_len = self.half + 1
        self.grid = np.linspace(-90.0, 90.0, int(round(180.0 / grid_step_deg)) + 1)
        idx = np.arange(self.sub_len, dtype=float)[:, None]
        ang = np.deg2rad(self.grid)[None, :]
        self.manifold = np.exp(-1j * math.pi * idx * np.sin(ang))
        pos_u = np.arange(self.sub_len)[:, None]
        pos_v = np.arange(self.sub_len)[None, :]
        self.toeplitz_idx = self.half + (pos_u - pos_v)
        self.eye = np.eye(self.sub_len, dtype=complex)

    def virtual_toeplitz(self, cov: np.ndarray, min_eig: float = 1e-4) -> np.ndarray:
        coarray = self.music._lag_matrix @ np.asarray(cov, dtype=complex).reshape(-1)
        toep = coarray[self.toeplitz_idx]
        return project_psd(toep, min_eig=min_eig)

    def iaa_spectrum(self, cov: np.ndarray, n_iter: int = 10) -> np.ndarray:
        r_v = self.virtual_toeplitz(cov, min_eig=1e-4)
        a_mat = self.manifold
        proj_r = r_v @ a_mat
        p_vec = np.maximum(
            np.real(np.sum(np.conj(a_mat) * proj_r, axis=0)) / (self.sub_len**2),
            1e-8,
        )

        for _ in range(n_iter):
            r_mod = (a_mat * p_vec[None, :]) @ a_mat.conj().T + 1e-5 * self.eye
            r_mod = 0.5 * (r_mod + r_mod.conj().T)
            z_mat = np.linalg.inv(r_mod) @ a_mat
            denom = np.maximum(np.real(np.sum(np.conj(a_mat) * z_mat, axis=0)), 1e-12)
            num = np.maximum(np.real(np.sum(np.conj(z_mat) * (r_v @ z_mat), axis=0)), 0.0)
            p_vec = np.maximum(num / (denom * denom), 1e-12)
        return p_vec

    def spice_spectrum(self, cov: np.ndarray, n_iter: int = 20) -> np.ndarray:
        coarray = self.music._lag_matrix @ np.asarray(cov, dtype=complex).reshape(-1)
        toep = coarray[self.toeplitz_idx]
        diag_mean = max(float(np.real(np.trace(toep))) / self.sub_len, 1e-12)
        r_v = project_psd(toep, min_eig=max(1e-4, 0.05 * diag_mean))
        r_v_inv = np.linalg.inv(r_v)
        a_mat = self.manifold
        w_grid = np.maximum(np.real(np.sum(np.conj(a_mat) * (r_v_inv @ a_mat), axis=0)), 1e-12)
        w_noise = max(float(np.real(np.trace(r_v_inv))), 1e-12)

        proj_r = r_v @ a_mat
        p_vec = np.maximum(
            np.real(np.sum(np.conj(a_mat) * proj_r, axis=0)) / (self.sub_len**2),
            1e-6,
        )
        sigma_n = max(diag_mean / 10.0, 1e-6)

        for _ in range(n_iter):
            r_mod = (a_mat * p_vec[None, :]) @ a_mat.conj().T + sigma_n * self.eye
            r_mod = 0.5 * (r_mod + r_mod.conj().T)
            r_inv = np.linalg.inv(r_mod)
            z_mat = r_inv @ a_mat
            num_grid = np.maximum(np.real(np.sum(np.conj(z_mat) * (r_v @ z_mat), axis=0)), 0.0)
            num_noise = max(float(np.real(np.trace(r_inv @ r_v @ r_inv))), 0.0)
            p_vec = np.maximum(p_vec * np.sqrt(num_grid / w_grid), 1e-12)
            sigma_n = max(sigma_n * math.sqrt(num_noise / w_noise), 1e-12)
        return p_vec

    def estimate_iaa(self, cov: np.ndarray) -> np.ndarray:
        spec = self.iaa_spectrum(cov)
        return select_music_peaks(spec, self.grid, self.music.n_sources, parabolic=True)

    def estimate_spice(self, cov: np.ndarray) -> np.ndarray:
        spec = self.spice_spectrum(cov)
        return select_music_peaks(spec, self.grid, self.music.n_sources, parabolic=True)
