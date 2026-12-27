"""Non-MUSIC coarray sparse solvers (IAA & SPICE) and causal tracking helpers."""

from __future__ import annotations

import math

import numpy as np

from src.arrays import CoarrayMUSIC, select_music_peaks
from src.quantizer import norm_sf, project_psd

TARGET_KAPPA = 0.4
SNR_SCHEDULE = (-10.0, -10.0, 0.0, 0.0, 10.0, 10.0)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def target_dead_zone_prob(kappa: float = TARGET_KAPPA) -> float:
    """Theoretical dead-zone occupancy p0* = 1 - 2 Q(kappa) for real/imag Gaussian rails."""
    return float(1.0 - 2.0 * norm_sf(float(kappa)))


def next_voltage(alpha: float, kappa_hat: float, target: float = TARGET_KAPPA) -> float:
    """One causal blockwise comparator update clipped to [0.2, 5.0] step factor."""
    factor = target / max(float(kappa_hat), 1e-3)
    factor = float(np.clip(factor, 0.2, 5.0))
    return float(np.clip(alpha * factor, 1e-4, 80.0))


class OnlineRobbinsMonroController:
    """Strictly causal multiplicative Robbins-Monro adaptive comparator controller.

    Updates the scalar comparator voltage from quantized dead-zone occupancy only:

        Lambda_{t+1} = Lambda_t * exp(eta_t * (p0* - p0_hat_t)),

    where p0* = 1 - 2 Q(target_kappa). Past snapshots are never re-quantized.
    """

    def __init__(
        self,
        init_voltage: float,
        target_kappa: float = TARGET_KAPPA,
        step_size: float = 0.25,
        mini_batch: int = 1,
        step_decay: float = 0.0,
        decay_power: float = 0.6,
        max_log_step: float = 0.5,
        min_voltage: float = 1e-4,
        max_voltage: float = 1e3,
    ) -> None:
        if int(mini_batch) < 1:
            raise ValueError("mini_batch must be >= 1")
        if float(min_voltage) <= 0.0 or float(max_voltage) <= float(min_voltage):
            raise ValueError("invalid voltage bounds")
        self.min_voltage = float(min_voltage)
        self.max_voltage = float(max_voltage)
        self.voltage = float(np.clip(float(init_voltage), self.min_voltage, self.max_voltage))
        self.target_kappa = float(target_kappa)
        self.target_p0 = target_dead_zone_prob(self.target_kappa)
        self.step_size = float(step_size)
        self.mini_batch = int(mini_batch)
        self.step_decay = float(step_decay)
        self.decay_power = float(decay_power)
        self.max_log_step = float(max_log_step)
        self.step_count = 0

    def current_step_size(self) -> float:
        return self.step_size / ((1.0 + self.step_decay * self.step_count) ** self.decay_power)

    def update_from_quantized(self, y_batch: np.ndarray) -> float:
        """Update voltage strictly from quantized output zeros in y_batch."""
        y_arr = np.asarray(y_batch, dtype=complex)
        if y_arr.size == 0:
            return self.voltage
        real_zero = np.count_nonzero(np.abs(np.real(y_arr)) <= 1e-12)
        imag_zero = np.count_nonzero(np.abs(np.imag(y_arr)) <= 1e-12)
        p0_hat = (real_zero + imag_zero) / (2.0 * y_arr.size)
        eta = self.current_step_size()
        delta = float(np.clip(eta * (self.target_p0 - p0_hat), -self.max_log_step, self.max_log_step))
        self.voltage = float(np.clip(self.voltage * math.exp(delta), self.min_voltage, self.max_voltage))
        self.step_count += 1
        return self.voltage

    def quantize_stream(self, snapshots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal stream quantization returning (y_out, voltage_traj)."""
        x_arr = np.asarray(snapshots, dtype=complex)
        if x_arr.ndim != 2:
            raise ValueError("snapshots must have shape (n_sensors, n_snapshots)")
        m_sensors, n_snap = x_arr.shape
        y_out = np.empty((m_sensors, n_snap), dtype=complex)
        voltages = np.empty(n_snap, dtype=float)
        xr_all = np.real(x_arr)
        xi_all = np.imag(x_arr)
        mb = self.mini_batch
        for t0 in range(0, n_snap, mb):
            t1 = min(t0 + mb, n_snap)
            v = self.voltage
            voltages[t0:t1] = v
            xr = xr_all[:, t0:t1]
            xi = xi_all[:, t0:t1]
            yr = (xr > v).astype(float) - (xr < -v).astype(float)
            yi = (xi > v).astype(float) - (xi < -v).astype(float)
            y_chunk = (yr + 1j * yi) * _INV_SQRT2
            y_out[:, t0:t1] = y_chunk
            self.update_from_quantized(y_chunk)
        return y_out, voltages


class PerSensorAdaptiveController:
    """Strictly causal per-sensor adaptive comparator controller.

    Each sensor q maintains an independent threshold Lambda_{q,t} updated solely
    from its own quantized zero-output indicators to track heterogeneous RF drift.
    """

    def __init__(
        self,
        init_voltages: float | np.ndarray,
        n_sensors: int | None = None,
        target_kappa: float = TARGET_KAPPA,
        step_size: float = 0.12,
        mini_batch: int = 1,
        step_decay: float = 0.0,
        decay_power: float = 0.6,
        max_log_step: float = 0.5,
        min_voltage: float = 1e-4,
        max_voltage: float = 1e3,
    ) -> None:
        if int(mini_batch) < 1:
            raise ValueError("mini_batch must be >= 1")
        if float(min_voltage) <= 0.0 or float(max_voltage) <= float(min_voltage):
            raise ValueError("invalid voltage bounds")
        self.min_voltage = float(min_voltage)
        self.max_voltage = float(max_voltage)
        arr = np.asarray(init_voltages, dtype=float)
        if arr.ndim == 0:
            if n_sensors is None:
                raise ValueError("n_sensors must be provided when init_voltages is scalar")
            self.voltages = np.full(
                int(n_sensors),
                float(np.clip(float(arr), self.min_voltage, self.max_voltage)),
                dtype=float,
            )
        elif arr.ndim == 1:
            if n_sensors is not None and arr.size != int(n_sensors):
                raise ValueError(f"init_voltages length {arr.size} != n_sensors {n_sensors}")
            self.voltages = np.clip(arr.copy(), self.min_voltage, self.max_voltage)
        else:
            raise ValueError("init_voltages must be a scalar or 1D array")
        self.n_sensors = int(self.voltages.size)
        self.target_kappa = float(target_kappa)
        self.target_p0 = target_dead_zone_prob(self.target_kappa)
        self.step_size = float(step_size)
        self.mini_batch = int(mini_batch)
        self.step_decay = float(step_decay)
        self.decay_power = float(decay_power)
        self.max_log_step = float(max_log_step)
        self.step_count = 0

    def current_step_size(self) -> float:
        return self.step_size / ((1.0 + self.step_decay * self.step_count) ** self.decay_power)

    def update_from_quantized(self, y_batch: np.ndarray) -> np.ndarray:
        """Update per-sensor voltages strictly from each sensor's zero indicators."""
        y_arr = np.asarray(y_batch, dtype=complex)
        if y_arr.ndim == 1:
            y_arr = y_arr[:, None]
        if y_arr.ndim != 2 or y_arr.shape[0] != self.n_sensors:
            raise ValueError(f"expected y_batch with shape ({self.n_sensors}, B), got {y_arr.shape}")
        if y_arr.shape[1] == 0:
            return self.voltages.copy()
        real_zero = np.count_nonzero(np.abs(np.real(y_arr)) <= 1e-12, axis=1)
        imag_zero = np.count_nonzero(np.abs(np.imag(y_arr)) <= 1e-12, axis=1)
        p0_hat = (real_zero + imag_zero) / (2.0 * y_arr.shape[1])
        eta = self.current_step_size()
        delta = np.clip(eta * (self.target_p0 - p0_hat), -self.max_log_step, self.max_log_step)
        self.voltages = np.clip(
            self.voltages * np.exp(delta),
            self.min_voltage,
            self.max_voltage,
        )
        self.step_count += 1
        return self.voltages.copy()

    def quantize_stream(self, snapshots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Strictly causal per-sensor stream quantization returning (y_out, voltage_traj)."""
        x_arr = np.asarray(snapshots, dtype=complex)
        if x_arr.ndim != 2 or x_arr.shape[0] != self.n_sensors:
            raise ValueError(f"expected snapshots shape ({self.n_sensors}, T), got {x_arr.shape}")
        n_snap = x_arr.shape[1]
        y_out = np.empty((self.n_sensors, n_snap), dtype=complex)
        voltage_traj = np.empty((self.n_sensors, n_snap), dtype=float)
        xr_all = np.real(x_arr)
        xi_all = np.imag(x_arr)
        mb = self.mini_batch
        for t0 in range(0, n_snap, mb):
            t1 = min(t0 + mb, n_snap)
            v = self.voltages[:, None]
            voltage_traj[:, t0:t1] = v
            xr = xr_all[:, t0:t1]
            xi = xi_all[:, t0:t1]
            yr = (xr > v).astype(float) - (xr < -v).astype(float)
            yi = (xi > v).astype(float) - (xi < -v).astype(float)
            y_chunk = (yr + 1j * yi) * _INV_SQRT2
            y_out[:, t0:t1] = y_chunk
            self.update_from_quantized(y_chunk)
        return y_out, voltage_traj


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


class CoarrayToeplitzSolvers:
    """Pure-NumPy Toeplitz + PSD covariance-fitting solvers (Dykstra, ADMM-Toep, ADMM-SPA)."""

    def __init__(
        self,
        positions: np.ndarray,
        n_sources: int,
        grid_deg: np.ndarray | None = None,
    ) -> None:
        self.positions = np.asarray(positions, dtype=int)
        self.pos0 = self.positions - int(np.min(self.positions))
        self.n_phys = len(self.pos0)
        self.n_sources = int(n_sources)
        self.m_d = int(np.max(self.pos0)) + 1
        self.grid_deg = (
            np.linspace(-90.0, 90.0, 1801)
            if grid_deg is None
            else np.asarray(grid_deg, dtype=float)
        )

        # Contiguous virtual subarray helper for Dykstra projection baseline
        self.music = CoarrayMUSIC(self.positions, self.n_sources, grid_deg=self.grid_deg)
        self.sub_len = self.music.half_length + 1
        pos_s = np.arange(self.sub_len)[:, None]
        self._contig_toep_idx = self.music.half_length + (pos_s - pos_s.T)
        self._contig_eye = np.eye(self.sub_len, dtype=complex)

        # Full-aperture Hermitian Toeplitz lag mappings: l = 0 .. M_D - 1
        diff = np.arange(self.m_d)[:, None] - np.arange(self.m_d)[None, :]
        self._abs_diff = np.abs(diff)
        self._upper_mask = diff < 0
        self._diag_counts = np.array([self.m_d - lag for lag in range(self.m_d)], dtype=float)

        # Physical covariance pairs grouped by non-negative lag l = pos0[i] - pos0[j] >= 0
        self._lag_sum_mat = np.zeros((self.m_d, self.n_phys * self.n_phys), dtype=float)
        self._w_lag = np.zeros(self.m_d, dtype=float)
        for i in range(self.n_phys):
            for j in range(self.n_phys):
                lag = int(self.pos0[i] - self.pos0[j])
                if lag >= 0:
                    self._lag_sum_mat[lag, i * self.n_phys + j] = 1.0
                    self._w_lag[lag] += 1.0

        # Real-parameterized Toeplitz basis (2 * M_D - 1 parameters) restricted to Gamma * B * Gamma^H
        self._n_params = 2 * self.m_d - 1
        phys_diff = self.pos0[:, None] - self.pos0[None, :]
        self._phys_basis = np.zeros((self._n_params, self.n_phys, self.n_phys), dtype=complex)
        self._toep_norm_diag = np.zeros(self._n_params, dtype=float)
        self._toep_norm_diag[0] = float(self.m_d)
        self._phys_basis[0] = (phys_diff == 0).astype(complex)
        for lag in range(1, self.m_d):
            self._toep_norm_diag[2 * lag - 1] = 2.0 * float(self.m_d - lag)
            self._toep_norm_diag[2 * lag] = 2.0 * float(self.m_d - lag)
            mask_pos = phys_diff == lag
            mask_neg = phys_diff == -lag
            re_mat = np.zeros((self.n_phys, self.n_phys), dtype=complex)
            re_mat[mask_pos] = 1.0
            re_mat[mask_neg] = 1.0
            im_mat = np.zeros((self.n_phys, self.n_phys), dtype=complex)
            im_mat[mask_pos] = 1j
            im_mat[mask_neg] = -1j
            self._phys_basis[2 * lag - 1] = re_mat
            self._phys_basis[2 * lag] = im_mat
        self._phys_basis_flat = self._phys_basis.reshape(self._n_params, -1)

        # Vectorized full-aperture and contiguous-coarray MUSIC manifolds
        virt_full = np.arange(self.m_d, dtype=float)[:, None]
        ang = np.deg2rad(self.grid_deg)[None, :]
        self._full_manifold = np.exp(-1j * math.pi * virt_full * np.sin(ang))

        virt_sub = np.arange(self.sub_len, dtype=float)[:, None]
        self._contig_manifold = np.exp(-1j * math.pi * virt_sub * np.sin(ang))

    def _u_to_toeplitz(self, u: np.ndarray) -> np.ndarray:
        mat = u[self._abs_diff]
        mat[self._upper_mask] = np.conj(mat[self._upper_mask])
        mat[np.diag_indices(self.m_d)] = np.real(np.diag(mat))
        return 0.5 * (mat + mat.conj().T)

    def _toeplitz_average(self, mat: np.ndarray) -> np.ndarray:
        mat_h = 0.5 * (mat + mat.conj().T)
        strict_lower = ~self._upper_mask
        lags_lo = self._abs_diff[strict_lower]
        vals_lo = mat_h[strict_lower]
        u = (
            np.bincount(lags_lo, weights=np.real(vals_lo), minlength=self.m_d)
            + 1j * np.bincount(lags_lo, weights=np.imag(vals_lo), minlength=self.m_d)
        ) / self._diag_counts
        u[0] = float(np.real(u[0]))
        return u

    def _params_to_u(self, params: np.ndarray) -> np.ndarray:
        u = np.zeros(self.m_d, dtype=complex)
        u[0] = float(params[0])
        u[1:] = params[1::2] + 1j * params[2::2]
        return u

    def _u_to_params(self, u: np.ndarray) -> np.ndarray:
        params = np.zeros(self._n_params, dtype=float)
        params[0] = float(np.real(u[0]))
        params[1::2] = np.real(u[1:])
        params[2::2] = np.imag(u[1:])
        return params

    def dykstra_toeplitz_psd(
        self,
        cov: np.ndarray,
        n_iter: int = 20,
        min_eig: float = 1e-6,
    ) -> np.ndarray:
        """Dykstra alternating projection onto PSD Hermitian Toeplitz on hole-free coarray."""
        coarray = self.music._lag_matrix @ np.asarray(cov, dtype=complex).reshape(-1)
        x_mat = coarray[self._contig_toep_idx]
        x_mat = 0.5 * (x_mat + x_mat.conj().T)
        sub = self.sub_len
        diff = np.arange(sub)[:, None] - np.arange(sub)[None, :]
        abs_diff = np.abs(diff)
        upper = diff < 0
        strict_lower = ~upper
        lags_lo = abs_diff[strict_lower]
        diag_counts = np.array([sub - l for l in range(sub)], dtype=float)

        p_inc = np.zeros((sub, sub), dtype=complex)
        q_inc = np.zeros((sub, sub), dtype=complex)
        for _ in range(n_iter):
            y_in = x_mat + p_inc
            y_mat = project_psd(y_in, min_eig=min_eig)
            p_inc = y_in - y_mat

            x_in = y_mat + q_inc
            x_h = 0.5 * (x_in + x_in.conj().T)
            vals_lo = x_h[strict_lower]
            u = (
                np.bincount(lags_lo, weights=np.real(vals_lo), minlength=sub)
                + 1j * np.bincount(lags_lo, weights=np.imag(vals_lo), minlength=sub)
            ) / diag_counts
            u[0] = float(np.real(u[0]))
            x_next = u[abs_diff]
            x_next[upper] = np.conj(x_next[upper])
            x_next = 0.5 * (x_next + x_next.conj().T)
            q_inc = x_in - x_next
            x_mat = x_next
        return project_psd(x_mat, min_eig=min_eig)

    def admm_toeplitz_psd(
        self,
        cov: np.ndarray,
        rho: float = 0.2,
        max_iter: int = 60,
        tol: float = 1e-4,
        min_eig: float = 1e-6,
    ) -> np.ndarray:
        """ADMM for unweighted Frobenius Toeplitz completion + PSD projection on M_D."""
        cov_h = 0.5 * (np.asarray(cov, dtype=complex) + np.asarray(cov, dtype=complex).conj().T)
        c_sum = self._lag_sum_mat @ cov_h.reshape(-1)
        c_sum[0] = float(np.real(c_sum[0]))

        z_mat = np.zeros((self.m_d, self.m_d), dtype=complex)
        for lag in range(self.m_d):
            if self._w_lag[lag] > 0:
                val = c_sum[lag] / self._w_lag[lag]
                if lag == 0:
                    np.fill_diagonal(z_mat, float(np.real(val)))
                else:
                    idx = np.arange(self.m_d - lag)
                    z_mat[idx + lag, idx] = val
                    z_mat[idx, idx + lag] = np.conj(val)
        z_mat = project_psd(z_mat, min_eig=min_eig)
        u_dual = np.zeros_like(z_mat)

        denom = self._w_lag + rho * self._diag_counts
        for _ in range(max_iter):
            u_bar = self._toeplitz_average(z_mat - u_dual)
            u_next = (c_sum + rho * self._diag_counts * u_bar) / denom
            u_next[0] = float(np.real(u_next[0]))
            t_mat = self._u_to_toeplitz(u_next)

            z_prev = z_mat
            z_mat = project_psd(t_mat + u_dual, min_eig=min_eig)
            r_prim = t_mat - z_mat
            u_dual = u_dual + r_prim

            if float(np.linalg.norm(r_prim)) <= tol and rho * float(np.linalg.norm(z_mat - z_prev)) <= tol:
                break
        return z_mat

    def admm_spa(
        self,
        cov: np.ndarray,
        rho: float = 1.0,
        max_iter: int = 60,
        tol: float = 1e-4,
        min_eig: float = 1e-6,
    ) -> np.ndarray:
        """Weighted ADMM covariance fitting approximating SPA on full virtual ULA M_D."""
        cov_h = 0.5 * (np.asarray(cov, dtype=complex) + np.asarray(cov, dtype=complex).conj().T)
        diag_mean = max(float(np.real(np.trace(cov_h))) / self.n_phys, 1e-8)
        r_reg = project_psd(cov_h, min_eig=max(1e-4, 0.02 * diag_mean))
        w_inv = np.linalg.inv(r_reg)
        w_scale = max(float(np.real(np.trace(w_inv))) / self.n_phys, 1e-12)
        w_norm = 0.5 * (w_inv + w_inv.conj().T) / w_scale

        # Precompute weighted Gram matrix H_W + rho * D_toep and RHS b_W once per covariance
        we = w_norm @ self._phys_basis
        we_flat = we.reshape(self._n_params, -1)
        we_t_flat = np.swapaxes(we, 1, 2).reshape(self._n_params, -1)
        h_mat = np.real(we_flat @ we_t_flat.T)
        h_mat = 0.5 * (h_mat + h_mat.T)
        h_mat[np.diag_indices(self._n_params)] += rho * self._toep_norm_diag
        l_chol = np.linalg.cholesky(h_mat + 1e-12 * np.eye(self._n_params))

        wr_t_flat = (w_norm @ cov_h).T.reshape(-1)
        b_vec = np.real(we_flat @ wr_t_flat)

        # Warm start from Hermitian lag averages
        z_mat = self.admm_toeplitz_psd(cov_h, rho=rho, max_iter=15, tol=1e-3, min_eig=min_eig)
        u_dual = np.zeros_like(z_mat)
        for _ in range(max_iter):
            u_bar = self._toeplitz_average(z_mat - u_dual)
            p_bar = self._u_to_params(u_bar)
            rhs = b_vec + rho * self._toep_norm_diag * p_bar
            y_tmp = np.linalg.solve(l_chol, rhs)
            p_next = np.linalg.solve(l_chol.T, y_tmp)
            t_mat = self._u_to_toeplitz(self._params_to_u(p_next))

            z_prev = z_mat
            z_mat = project_psd(t_mat + u_dual, min_eig=min_eig)
            r_prim = t_mat - z_mat
            u_dual = u_dual + r_prim

            if float(np.linalg.norm(r_prim)) <= tol and rho * float(np.linalg.norm(z_mat - z_prev)) <= tol:
                break
        return z_mat

    def estimate_music(self, cov_virtual: np.ndarray, n_sources: int | None = None) -> np.ndarray:
        """Subspace MUSIC on a fitted virtual Hermitian PSD covariance matrix (sub_len or M_D)."""
        k = self.n_sources if n_sources is None else int(n_sources)
        dim = cov_virtual.shape[0]
        if dim == self.m_d:
            man = self._full_manifold
        elif dim == self.sub_len:
            man = self._contig_manifold
        else:
            raise ValueError(f"Unexpected virtual covariance size {dim}")
        cov_h = 0.5 * (cov_virtual + cov_virtual.conj().T)
        _, eigvecs = np.linalg.eigh(cov_h)
        noise = eigvecs[:, : dim - k]
        proj = noise.conj().T @ man
        spec = 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-15)
        return select_music_peaks(spec, self.grid_deg, k, parabolic=True)
