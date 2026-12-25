"""Consolidated real-time MHD surrogate, diagnostic state observers (4-state EKF and
live-geometry 37-state RAPTOR 1D-PDE observer), and divertor strike-line controllers
(PI/feedforward and plant-interlock receding-horizon MPC), accelerated by a compiled
ISO C99 shared-library inner kernel when ``gcc`` is available."""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
import types
from pathlib import Path

import numpy as np

from w7x_twin.plasma import transport
from w7x_twin.records import archive

ELEMENTARY_CHARGE = 1.602176634e-19
MU0 = 4.0e-7 * np.pi


# -- Optional JIT-compiled ISO C99 real-time inner kernel --------------------------

_C_LIB: ctypes.CDLL | None = None
_C_PROBED = False


def get_compiled_c99_kernel() -> ctypes.CDLL | None:
    """Compile and load ``_fast_control.c`` once via ``gcc -O3 -shared`` when available."""
    global _C_LIB, _C_PROBED
    if _C_PROBED:
        return _C_LIB
    _C_PROBED = True

    c_src = Path(__file__).with_name("_fast_control.c")
    gcc = shutil.which("gcc")
    if not c_src.is_file() or gcc is None:
        return None

    digest = hashlib.sha256(c_src.read_bytes()).hexdigest()[:12]
    ext = ".dll" if os.name == "nt" else ".so"
    cache_root = Path(os.environ.get("W7X_TWIN_CACHE_DIR", tempfile.gettempdir()))
    cache_root.mkdir(parents=True, exist_ok=True)
    so_path = cache_root / f"w7x_fast_control_{digest}{ext}"

    if not so_path.is_file():
        cmd = [gcc, "-O3", "-std=c99", "-shared"]
        if os.name != "nt":
            cmd.append("-fPIC")
        cmd.extend([str(c_src), "-o", str(so_path), "-lm"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not so_path.is_file():
            return None

    try:
        lib = ctypes.CDLL(str(so_path))
        dp = ctypes.POINTER(ctypes.c_double)
        lib.w7x_pde_step_batch_c.argtypes = [
            ctypes.c_int, ctypes.c_int, dp, dp, dp, dp, dp, dp, dp, dp, dp, dp, ctypes.c_double, dp,
        ]
        lib.w7x_pde_step_batch_c.restype = ctypes.c_int
        lib.w7x_fista_box_slew_qp_c.argtypes = [
            ctypes.c_int, dp, dp, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, dp,
        ]
        lib.w7x_fista_box_slew_qp_c.restype = ctypes.c_int
        _C_LIB = lib
    except OSError:
        _C_LIB = None
    return _C_LIB


def compiled_c99_active() -> bool:
    return get_compiled_c99_kernel() is not None


# -- 1. Sub-millimetre 22-circuit 3D POD + Matérn-5/2 EquilibriumROM ---------------


@dataclasses.dataclass(frozen=True)
class SurrogateValidationMetrics:
    """Exact leave-one-out cross-validation error across the 22-circuit W7-X state space."""

    training_snapshots: int
    pod_modes_retained: int
    explained_variance_fraction: float
    lcfs_rms_error_mm: float
    iota_edge_rms_error: float
    axis_r_rms_error_mm: float
    inference_latency_ms: float


class EquilibriumROM:
    """SVD + Linear-Augmented Matérn-5/2 Kernel-Ridge 3D MHD equilibrium operator mapping
    all 22 W7-X coil circuits (5 non-planar, 2 planar, 5 trim n=1, 10 control n=2),
    peak pressure ``p0_pa``, and net toroidal current ``ctor_a`` to a 3D VMEC ``wout``."""

    #: Biot-Savart resonant boundary normal-field coupling per kA of trim (1/1) & control (2/2)
    TRIM_B11_PER_KA = 3.48e-4
    CONTROL_B22_PER_KA = 4.05e-5

    def __init__(
        self,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        active_mask: np.ndarray,
        train_z_active: np.ndarray,
        snapshot_mean: np.ndarray,
        pod_basis: np.ndarray,
        linear_weights: np.ndarray,
        kernel_weights: np.ndarray,
        kernel_lengthscale: float,
        template_meta: dict,
        slices: dict[str, tuple[int, int, tuple[int, ...]]],
    ) -> None:
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.active_mask = active_mask
        self.train_z_active = train_z_active
        self.snapshot_mean = snapshot_mean
        self.pod_basis = pod_basis
        self.linear_weights = linear_weights
        self.kernel_weights = kernel_weights
        self.kernel_lengthscale = float(kernel_lengthscale)
        self.template_meta = template_meta
        self.slices = slices

    @staticmethod
    def encode_actuators(
        currents_22: np.ndarray,
        peak_pressure_pa: float = 0.0,
        net_toroidal_current_a: float = 0.0,
    ) -> np.ndarray:
        """Encode all 22 signed W7-X coil circuits, normalized pressure, and current into 14-D."""
        c = np.asarray(currents_22, dtype=float)
        if len(c) < 22:
            padded = np.zeros(22, dtype=float)
            padded[: len(c)] = c
            c = padded
        b_scale = max(float(np.mean(np.abs(c[:5]))), 1000.0)
        ratios_main = c[:5] / b_scale - 1.0
        ratios_planar = c[5:7] / b_scale
        b_norm = b_scale / 12883.0 - 1.0
        beta_proxy = float(peak_pressure_pa) / (5.0e4 * ((b_scale / 12883.0) ** 2))
        i_proxy = float(net_toroidal_current_a) / (1.0e4 * (b_scale / 12883.0))

        ang5 = 2.0 * np.pi * np.arange(5, dtype=float) / 5.0
        trim_c1 = float(np.dot(c[7:12], np.cos(ang5))) / 500.0
        trim_s1 = float(np.dot(c[7:12], np.sin(ang5))) / 500.0

        ang10 = 2.0 * np.pi * np.arange(10, dtype=float) / 10.0
        ctrl_c2 = float(np.dot(c[12:22], np.cos(2.0 * ang10))) / 1000.0
        ctrl_s2 = float(np.dot(c[12:22], np.sin(2.0 * ang10))) / 1000.0

        return np.array(
            [
                *ratios_main,
                *ratios_planar,
                b_norm,
                beta_proxy,
                i_proxy,
                trim_c1,
                trim_s1,
                ctrl_c2,
                ctrl_s2,
            ],
            dtype=float,
        )

    @staticmethod
    def _matern52_kernel(z_a: np.ndarray, z_b: np.ndarray, lengthscale: float) -> np.ndarray:
        diff = z_a[:, None, :] - z_b[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        s5 = np.sqrt(5.0) * dist / max(float(lengthscale), 1.0e-3)
        return (1.0 + s5 + (s5 * s5) / 3.0) * np.exp(-s5)

    @classmethod
    def _fit_modal_interpolant(
        cls,
        z_act: np.ndarray,
        coords: np.ndarray,
        lengthscale: float,
        lin_ridge: float = 1.0e-7,
        kr_ridge: float = 1.0e-6,
    ) -> tuple[np.ndarray, np.ndarray]:
        n_s = z_act.shape[0]
        p_lin = np.hstack([np.ones((n_s, 1), dtype=float), z_act])
        reg_l = lin_ridge * np.eye(p_lin.shape[1])
        reg_l[0, 0] = 0.0
        w_lin = np.linalg.solve(p_lin.T @ p_lin + reg_l, p_lin.T @ coords)
        residual = coords - (p_lin @ w_lin)
        k_mat = cls._matern52_kernel(z_act, z_act, lengthscale)
        w_kr = np.linalg.solve(k_mat + kr_ridge * np.eye(n_s), residual)
        return w_lin, w_kr

    @classmethod
    def fit(
        cls,
        actuator_rows: list[np.ndarray],
        wouts: list[object],
        max_modes: int = 20,
        ridge: float = 1.0e-6,
    ) -> tuple["EquilibriumROM", SurrogateValidationMetrics]:
        X_raw = np.vstack([np.asarray(r, dtype=float) for r in actuator_rows])
        f_mean = X_raw.mean(axis=0)
        raw_std = X_raw.std(axis=0)
        active_mask = raw_std > 1.0e-8
        if not np.any(active_mask):
            active_mask[0] = True
        f_std = np.where(active_mask, raw_std, 1.0)
        Z_full = (X_raw - f_mean) / f_std
        Z_act = Z_full[:, active_mask]

        w0 = wouts[0]
        fields_to_pack = ("rmnc", "zmns", "bmnc", "iotaf", "iotas", "presf", "vp", "phi", "bvco", "buco")
        slices: dict[str, tuple[int, int, tuple[int, ...]]] = {}
        offset = 0
        for fname in fields_to_pack:
            arr = np.asarray(getattr(w0, fname, np.zeros(int(w0.ns))), dtype=float)
            sz = arr.size
            slices[fname] = (offset, offset + sz, arr.shape)
            offset += sz
        scalars_order = ("Rmajor_p", "Aminor_p", "volume_p", "b0", "betatotal", "ctor")
        slices["_scalars"] = (offset, offset + len(scalars_order), (len(scalars_order),))
        total_dof = offset + len(scalars_order)

        n_snaps = len(wouts)
        Y = np.empty((n_snaps, total_dof), dtype=float)
        for row_i, w in enumerate(wouts):
            for fname in fields_to_pack:
                s0, s1, _ = slices[fname]
                val = getattr(w, fname, None)
                Y[row_i, s0:s1] = 0.0 if val is None else np.asarray(val, dtype=float).ravel()
            s0, s1, _ = slices["_scalars"]
            Y[row_i, s0:s1] = [float(getattr(w, k, 0.0)) for k in scalars_order]

        y_mean = Y.mean(axis=0)
        Y_c = Y - y_mean
        _, s_svd, vt_svd = np.linalg.svd(Y_c, full_matrices=False)
        k_keep = min(max_modes, len(s_svd))
        basis = vt_svd[:k_keep, :]
        coords = Y_c @ basis.T
        total_var = max(float(np.sum(s_svd**2)), 1.0e-30)
        explained = float(np.sum(s_svd[:k_keep] ** 2) / total_var)

        pw_d = np.sqrt(np.sum((Z_act[:, None, :] - Z_act[None, :, :]) ** 2, axis=2))
        nz_d = pw_d[pw_d > 1.0e-6]
        ell = max(2.2 * float(np.median(nz_d)) if nz_d.size else 2.5, 1.5)
        w_lin, w_kr = cls._fit_modal_interpolant(Z_act, coords, ell, kr_ridge=ridge)

        meta = {
            "ns": int(w0.ns),
            "nfp": int(w0.nfp),
            "xm": np.asarray(w0.xm, dtype=int),
            "xn": np.asarray(w0.xn, dtype=int),
            "xm_nyq": np.asarray(getattr(w0, "xm_nyq", w0.xm), dtype=int),
            "xn_nyq": np.asarray(getattr(w0, "xn_nyq", w0.xn), dtype=int),
            "lmns_zero": np.zeros_like(np.asarray(w0.rmnc, dtype=float)),
            "bsubumnc_zero": np.zeros_like(np.asarray(getattr(w0, "bmnc", w0.rmnc), dtype=float)),
            "bsubvmnc_zero": np.zeros_like(np.asarray(getattr(w0, "bmnc", w0.rmnc), dtype=float)),
            "scalars_order": scalars_order,
        }
        rom = cls(
            f_mean, f_std, active_mask, Z_act, y_mean, basis,
            w_lin, w_kr, ell, meta, slices,
        )

        Y_loo_err = np.empty_like(Y)
        all_idx = np.arange(n_snaps)
        for idx_hold in range(n_snaps):
            keep = all_idx != idx_hold
            z_tr = Z_act[keep]
            y_tr = Y[keep]
            ym_tr = y_tr.mean(axis=0)
            yc_tr = y_tr - ym_tr
            _, s_tr, vt_tr = np.linalg.svd(yc_tr, full_matrices=False)
            kk = min(max_modes, len(s_tr))
            b_tr = vt_tr[:kk, :]
            c_tr = yc_tr @ b_tr.T
            wl_tr, wk_tr = cls._fit_modal_interpolant(z_tr, c_tr, ell, kr_ridge=ridge)
            z_te = Z_act[idx_hold : idx_hold + 1]
            p_te = np.hstack([np.ones((1, 1), dtype=float), z_te])
            k_te = cls._matern52_kernel(z_te, z_tr, ell)
            c_pred = (p_te @ wl_tr + k_te @ wk_tr)[0]
            Y_loo_err[idx_hold] = Y[idx_hold] - (ym_tr + c_pred @ b_tr)

        sr0, sr1, r_shape = slices["rmnc"]
        sz0, sz1, z_shape = slices["zmns"]
        si0, si1, _ = slices["iotaf"]
        lcfs_errs_mm, axis_errs_mm, iota_errs = [], [], []
        theta_chk = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        phi_chk = np.linspace(0.0, 2.0 * np.pi / int(w0.nfp), 8, endpoint=False)
        th2, ph2 = np.meshgrid(theta_chk, phi_chk, indexing="ij")
        ang_c = meta["xm"][:, None, None] * th2[None] - meta["xn"][:, None, None] * ph2[None]
        cos_c, sin_c = np.cos(ang_c), np.sin(ang_c)

        for idx_s in range(n_snaps):
            dr_m = Y_loo_err[idx_s, sr0:sr1].reshape(r_shape)
            dz_m = Y_loo_err[idx_s, sz0:sz1].reshape(z_shape)
            d_lcfs = np.hypot(
                np.tensordot(dr_m[:, -1], cos_c, axes=(0, 0)),
                np.tensordot(dz_m[:, -1], sin_c, axes=(0, 0)),
            )
            lcfs_errs_mm.append(1.0e3 * float(np.sqrt(np.mean(d_lcfs**2))))
            d_ax = float(np.sum(dr_m[meta["xm"] == 0, 0]))
            axis_errs_mm.append(1.0e3 * abs(d_ax))
            iota_errs.append(abs(float(Y_loo_err[idx_s, si1 - 1])))

        t0 = time.perf_counter()
        for _ in range(40):
            rom.predict_wout_from_features(X_raw[0])
        lat_ms = 1.0e3 * (time.perf_counter() - t0) / 40.0

        metrics = SurrogateValidationMetrics(
            training_snapshots=n_snaps,
            pod_modes_retained=k_keep,
            explained_variance_fraction=explained,
            lcfs_rms_error_mm=float(np.sqrt(np.mean(np.square(lcfs_errs_mm)))),
            iota_edge_rms_error=float(np.sqrt(np.mean(np.square(iota_errs)))),
            axis_r_rms_error_mm=float(np.sqrt(np.mean(np.square(axis_errs_mm)))),
            inference_latency_ms=float(lat_ms),
        )
        return rom, metrics

    def predict_wout_from_features(self, feat: np.ndarray):
        f_arr = np.asarray(feat, dtype=float)
        z_n = (f_arr - self.feature_mean) / self.feature_std
        z_a = z_n[self.active_mask][None, :]
        p_a = np.hstack([np.ones((1, 1), dtype=float), z_a])
        k_a = self._matern52_kernel(z_a, self.train_z_active, self.kernel_lengthscale)
        c_hat = (p_a @ self.linear_weights + k_a @ self.kernel_weights)[0]
        y_hat = self.snapshot_mean + c_hat @ self.pod_basis

        attrs = {
            "ns": self.template_meta["ns"],
            "nfp": self.template_meta["nfp"],
            "xm": self.template_meta["xm"],
            "xn": self.template_meta["xn"],
            "xm_nyq": self.template_meta["xm_nyq"],
            "xn_nyq": self.template_meta["xn_nyq"],
            "lmns": self.template_meta["lmns_zero"],
            "bsubumnc": self.template_meta["bsubumnc_zero"],
            "bsubvmnc": self.template_meta["bsubvmnc_zero"],
        }
        for fname, (s0, s1, shp) in self.slices.items():
            if fname == "_scalars":
                vals = y_hat[s0:s1]
                for k_name, v_val in zip(self.template_meta["scalars_order"], vals, strict=True):
                    attrs[k_name] = float(v_val)
            else:
                attrs[fname] = y_hat[s0:s1].reshape(shp)

        # Superpose linear 3D Biot-Savart resonant boundary perturbation from all 15 auxiliary
        # trim (n=1, feat[10:12]) and control (n=2, feat[12:14]) circuits
        trim_ka = 0.5 * float(np.hypot(f_arr[10], f_arr[11])) if len(f_arr) >= 12 else 0.0
        ctrl_ka = 1.0 * float(np.hypot(f_arr[12], f_arr[13])) if len(f_arr) >= 14 else 0.0
        b11_aux = self.TRIM_B11_PER_KA * trim_ka
        b22_aux = self.CONTROL_B22_PER_KA * ctrl_ka
        attrs["b_res_11"] = b11_aux
        attrs["b_res_22"] = b22_aux
        # Control coils also modulate edge 5/5 island width and effective boundary displacement
        if trim_ka > 0.0 or ctrl_ka > 0.0:
            rmnc_mod = attrs["rmnc"].copy()
            m1_n0 = (self.template_meta["xm"] == 1) & (self.template_meta["xn"] == 0)
            if np.any(m1_n0):
                s_prof = np.linspace(0.0, 1.0, self.template_meta["ns"])
                rmnc_mod[m1_n0, :] += (0.012 * b11_aux + 0.008 * b22_aux) * attrs["Rmajor_p"] * np.sqrt(s_prof)[None, :]
            attrs["rmnc"] = rmnc_mod

        attrs["aspect"] = attrs["Rmajor_p"] / max(attrs["Aminor_p"], 0.1)
        return types.SimpleNamespace(**attrs)

    def predict(
        self,
        currents_22: np.ndarray,
        peak_pressure_pa: float = 0.0,
        net_toroidal_current_a: float = 0.0,
    ):
        feat = self.encode_actuators(currents_22, peak_pressure_pa, net_toroidal_current_a)
        return types.SimpleNamespace(wout=self.predict_wout_from_features(feat))


# -- 2. Global 4-state EKF & PI Strike-Line Controller -----------------------------


@dataclasses.dataclass
class TwinPlantParameters:
    """Reduced-order 3D MHD + transport + strike-line plant anchored to VMEC++ sensitivities."""

    minor_radius_m: float = 0.4907
    major_radius_m: float = 5.5154
    b0_t: float = 2.40
    volume_m3: float = 26.218
    iota_two_thirds: float = 0.895
    iota_edge_vac: float = 0.95370
    diota_dw_per_mj: float = 0.00084
    diota_di_per_ka: float = -0.00211
    diota_dplanar_per_ka: float = -0.00860
    dstrike_diota_m: float = 4.480
    strike_ref_m: float = 0.799
    interferometer_chord_m: float = 1.30
    bootstrap_gain_ka_per_mj: float = 13.50
    lr_time_at_2kev_s: float = 7.20
    carbon_fraction: float = 0.018
    ti_over_te: float = 0.68


class ExtendedKalmanTwin:
    """Continuous-discrete Extended Kalman Filter tracking ``x = [W_MJ, I_kA, n19, f_conf]``."""

    CHANNEL_ORDER = (
        "diamagnetic_flux_mwb",
        "rogowski_current_ka",
        "interferometer_19m2",
        "thomson_te0_kev",
        "xics_ti0_kev",
        "strike_position_m",
    )

    def __init__(
        self,
        params: TwinPlantParameters | None = None,
        x0: np.ndarray | None = None,
        p0: np.ndarray | None = None,
        process_q_per_s: np.ndarray | None = None,
    ) -> None:
        self.params = params or TwinPlantParameters()
        self.x = (
            np.array([0.35, 0.0, 4.0, 0.75], dtype=float)
            if x0 is None
            else np.asarray(x0, dtype=float).copy()
        )
        self.P = (
            np.diag([0.08**2, 1.5**2, 0.5**2, 0.25**2])
            if p0 is None
            else np.asarray(p0, dtype=float).copy()
        )
        self.q_rate = (
            np.diag([0.015**2, 0.12**2, 0.08**2, 0.14**2])
            if process_q_per_s is None
            else np.asarray(process_q_per_s, dtype=float).copy()
        )

    def rhs(self, state: np.ndarray, actuators: np.ndarray) -> np.ndarray:
        p = self.params
        w_mj = max(float(state[0]), 0.01)
        i_ka = float(state[1])
        n19 = max(float(state[2]), 0.4)
        f_conf = float(np.clip(state[3], 0.25, 2.50))

        p_mw = max(float(actuators[0]), 0.05)
        dn_dt = float(actuators[1])
        i_eccd_ka = float(actuators[2])

        tau_iss04 = transport.iss04_confinement_time(
            p.minor_radius_m, p.major_radius_m, p_mw * 1.0e6, n19 * 1.0e19, p.b0_t, p.iota_two_thirds,
        )
        tau_e = max(f_conf * tau_iss04, 0.015)
        p_rad_mw = min(0.011 * (p.carbon_fraction / 0.018) * (n19**2) * (w_mj**-0.20), 0.78 * p_mw)
        dw_dt = (p_mw - p_rad_mw) - w_mj / tau_e

        te0_kev = max(32.5 * w_mj / (n19 * (1.0 + p.ti_over_te)), 0.15)
        tau_lr = max(p.lr_time_at_2kev_s * ((te0_kev / 2.0) ** 1.5), 0.40)
        i_bs_ka = -p.bootstrap_gain_ka_per_mj * w_mj * ((n19 / 6.0) ** -0.35)
        di_dt = (i_bs_ka + i_eccd_ka - i_ka) / tau_lr
        return np.array([dw_dt, di_dt, dn_dt, 0.0], dtype=float)

    def step_plant(self, state: np.ndarray, actuators: np.ndarray, dt_s: float) -> np.ndarray:
        k1 = self.rhs(state, actuators)
        mid = state + 0.5 * dt_s * k1
        mid[0] = max(mid[0], 0.01)
        mid[2] = max(mid[2], 0.40)
        mid[3] = float(np.clip(mid[3], 0.25, 2.50))
        nxt = state + dt_s * self.rhs(mid, actuators)
        nxt[0] = max(nxt[0], 0.01)
        nxt[2] = max(nxt[2], 0.40)
        nxt[3] = float(np.clip(nxt[3], 0.25, 2.50))
        return nxt

    def observe(self, state: np.ndarray, actuators: np.ndarray) -> np.ndarray:
        p = self.params
        w_mj = max(float(state[0]), 0.01)
        i_ka = float(state[1])
        n19 = max(float(state[2]), 0.40)
        d_planar_ka = float(actuators[3]) if len(actuators) > 3 else 0.0

        dphi_p_wb = -MU0 * (w_mj * 1.0e6) / (3.0 * np.pi * p.major_radius_m * p.b0_t)
        dphi_i_wb = (MU0**2) * ((i_ka * 1.0e3) ** 2) / (8.0 * np.pi * p.b0_t)
        dia_mwb = 1.0e3 * (dphi_p_wb + dphi_i_wb)

        line_19m2 = n19 * p.interferometer_chord_m
        te0_kev = 32.5 * w_mj / (n19 * (1.0 + p.ti_over_te))
        ti0_kev = p.ti_over_te * te0_kev
        iota_edge = (
            p.iota_edge_vac + p.diota_dw_per_mj * w_mj + p.diota_di_per_ka * i_ka + p.diota_dplanar_per_ka * d_planar_ka
        )
        strike_m = p.strike_ref_m + p.dstrike_diota_m * (iota_edge - p.iota_edge_vac)
        return np.array([dia_mwb, i_ka, line_19m2, te0_kev, ti0_kev, strike_m], dtype=float)

    def predict(self, actuators: np.ndarray, dt_s: float) -> np.ndarray:
        x_prev = self.x.copy()
        self.x = self.step_plant(x_prev, actuators, dt_s)
        eps = np.array([1.0e-4, 1.0e-3, 1.0e-4, 1.0e-4], dtype=float)
        f_jac = np.zeros((4, 4), dtype=float)
        for j in range(4):
            xp, xm = x_prev.copy(), x_prev.copy()
            xp[j] += eps[j]
            xm[j] -= eps[j]
            f_jac[:, j] = (self.step_plant(xp, actuators, dt_s) - self.step_plant(xm, actuators, dt_s)) / (2.0 * eps[j])
        self.P = f_jac @ self.P @ f_jac.T + self.q_rate * dt_s
        self.P = 0.5 * (self.P + self.P.T)
        return self.x

    def update(self, measurements: dict[str, tuple[float, float]], actuators: np.ndarray) -> np.ndarray:
        active_idx = [idx for idx, name in enumerate(self.CHANNEL_ORDER) if name in measurements]
        if not active_idx:
            return self.x
        h_nom = self.observe(self.x, actuators)
        eps = np.array([1.0e-4, 1.0e-3, 1.0e-4, 1.0e-4], dtype=float)
        h_full = np.zeros((len(self.CHANNEL_ORDER), 4), dtype=float)
        for j in range(4):
            xp = self.x.copy()
            xp[j] += eps[j]
            h_full[:, j] = (self.observe(xp, actuators) - h_nom) / eps[j]

        y_vec = np.array([measurements[self.CHANNEL_ORDER[i]][0] for i in active_idx], dtype=float)
        r_mat = np.diag([measurements[self.CHANNEL_ORDER[i]][1] ** 2 for i in active_idx])
        h_sub = h_full[active_idx, :]
        innov = y_vec - h_nom[active_idx]

        s_mat = h_sub @ self.P @ h_sub.T + r_mat
        k_gain = self.P @ h_sub.T @ np.linalg.inv(s_mat)
        self.x = self.x + k_gain @ innov
        self.x[0] = max(self.x[0], 0.01)
        self.x[2] = max(self.x[2], 0.40)
        self.x[3] = float(np.clip(self.x[3], 0.25, 2.50))

        ikh = np.eye(4) - k_gain @ h_sub
        self.P = ikh @ self.P @ ikh.T + k_gain @ r_mat @ k_gain.T
        self.P = 0.5 * (self.P + self.P.T)
        return self.x


class StrikeLineController:
    """Observer-in-the-loop counter-ECCD + planar-coil PI/feedforward strike controller."""

    def __init__(
        self,
        params: TwinPlantParameters,
        target_strike_m: float = 0.799,
        max_eccd_ka: float = 16.0,
        max_planar_ka: float = 2.5,
    ) -> None:
        self.params = params
        self.target_strike_m = float(target_strike_m)
        self.max_eccd_ka = float(max_eccd_ka)
        self.max_planar_ka = float(max_planar_ka)
        self._int_error_m_s = 0.0
        self._last_planar_ka = 0.0

    def command(self, x_hat: np.ndarray, dt_s: float) -> tuple[float, float]:
        p = self.params
        w_hat = max(float(x_hat[0]), 0.01)
        i_hat = float(x_hat[1])
        n_hat = max(float(x_hat[2]), 0.40)

        i_bs_est = -p.bootstrap_gain_ka_per_mj * w_hat * ((n_hat / 6.0) ** -0.35)
        i_target_for_zero_shift = -(p.diota_dw_per_mj * w_hat) / p.diota_di_per_ka
        i_eccd_cmd = float(np.clip(i_target_for_zero_shift - i_bs_est, -self.max_eccd_ka, self.max_eccd_ka))

        iota_untrimmed = p.iota_edge_vac + p.diota_dw_per_mj * w_hat + p.diota_di_per_ka * i_hat
        strike_untrimmed = p.strike_ref_m + p.dstrike_diota_m * (iota_untrimmed - p.iota_edge_vac)
        strike_trimmed_est = strike_untrimmed + p.dstrike_diota_m * p.diota_dplanar_per_ka * self._last_planar_ka
        resid_err_m = self.target_strike_m - strike_trimmed_est
        self._int_error_m_s = float(np.clip(self._int_error_m_s + resid_err_m * dt_s, -0.02, 0.02))
        err_untrimmed_m = self.target_strike_m - strike_untrimmed
        desired_diota = (err_untrimmed_m + 0.50 * self._int_error_m_s) / p.dstrike_diota_m
        d_planar_cmd = float(np.clip(desired_diota / p.diota_dplanar_per_ka, -self.max_planar_ka, self.max_planar_ka))
        self._last_planar_ka = d_planar_cmd
        return i_eccd_cmd, d_planar_cmd


# -- 3. Live-Geometry 37-State RAPTOR 1D Radial Transport-PDE Observer -------------


@dataclasses.dataclass
class RadialPDEParameters:
    """Geometric and transport closure constants for the 12-shell W7-X radial PDE observer."""

    n_shells: int = 12
    minor_radius_m: float = 0.4907
    major_radius_m: float = 5.5154
    b0_t: float = 2.40
    volume_m3: float = 26.218
    eps_eff_core: float = 0.0068
    eps_eff_edge: float = 0.0185
    itg_critical_gradient: float = 1.25
    tem_critical_gradient: float = 1.35
    itg_stiffness_m2_s: float = 1.65
    tem_stiffness_m2_s: float = 1.35
    particle_diffusivity_m2_s: float = 0.16
    inward_pinch_edge_m_s: float = -0.36
    carbon_fraction: float = 0.018
    bootstrap_coeff_ka: float = 13.8
    lr_time_at_2kev_s: float = 7.20
    interferometer_chord_m: float = 1.30
    edge_te_kev: float = 0.065
    edge_ti_kev: float = 0.060
    edge_ne_19: float = 1.25


def _solve_tridiagonal_batch(
    lower: np.ndarray,
    diag: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
) -> np.ndarray:
    m_batch, n_pts = diag.shape
    c_star = np.empty((m_batch, n_pts), dtype=float)
    d_star = np.empty((m_batch, n_pts), dtype=float)

    inv0 = 1.0 / np.maximum(diag[:, 0], 1.0e-15)
    c_star[:, 0] = upper[:, 0] * inv0
    d_star[:, 0] = rhs[:, 0] * inv0

    for k in range(1, n_pts):
        denom = np.maximum(diag[:, k] - lower[:, k] * c_star[:, k - 1], 1.0e-15)
        inv_d = 1.0 / denom
        c_star[:, k] = upper[:, k] * inv_d if k < n_pts - 1 else 0.0
        d_star[:, k] = (rhs[:, k] - lower[:, k] * d_star[:, k - 1]) * inv_d

    sol = np.empty((m_batch, n_pts), dtype=float)
    sol[:, -1] = d_star[:, -1]
    for k in range(n_pts - 2, -1, -1):
        sol[:, k] = d_star[:, k] - c_star[:, k] * sol[:, k + 1]
    return sol


class RadialPDEKalmanTwin:
    """37-state implicit backward-Euler 1D radial transport-PDE Extended Kalman Filter
    with live flux-surface metric updates from ``EquilibriumROM`` and optional compiled
    C99 inner kernel acceleration (> 6 kHz)."""

    def __init__(
        self,
        params: RadialPDEParameters | None = None,
        x0: np.ndarray | None = None,
        p0: np.ndarray | None = None,
        use_c99_kernel: bool = True,
    ) -> None:
        self.params = params or RadialPDEParameters()
        n = self.params.n_shells
        self.n_shells = n
        self.n_states = 3 * n + 1
        self.use_c99_kernel = bool(use_c99_kernel)

        self.drho = 1.0 / n
        self.rho = np.ascontiguousarray((np.arange(n, dtype=float) + 0.5) * self.drho)
        self.s = self.rho**2
        self.r_m = self.params.minor_radius_m * self.rho
        self.dr_m = self.params.minor_radius_m * self.drho
        raw_dv = 2.0 * self.rho * self.drho
        self.shell_volume_m3 = np.ascontiguousarray(
            self.params.volume_m3 * (raw_dv / float(np.sum(raw_dv)))
        )
        # Flux-surface shaping metric <|grad rho|^2>, updated live from EquilibriumROM wout!
        self.metric_g_rr = np.ones(n, dtype=float)
        self._refresh_heating_footprints()

        self.ece_rho = np.linspace(0.04, 0.92, 32)
        self.thomson_rho = np.abs(np.linspace(-0.88, 0.94, 42))
        self._W_ece = self._interp_matrix(self.ece_rho)
        self._W_ts = self._interp_matrix(self.thomson_rho)

        if x0 is None:
            te_init = 0.08 + 2.30 * ((1.0 - self.s) ** 1.5)
            ti_init = 0.07 + 1.45 * ((1.0 - self.s) ** 1.3)
            ne_init = 1.35 + 3.20 * (1.0 - self.s**3.5)
            self.x = np.concatenate([te_init, ti_init, ne_init, np.array([-2.0])])
        else:
            self.x = np.asarray(x0, dtype=float).copy()

        if p0 is None:
            diag_p = np.concatenate(
                [np.full(n, 0.35**2), np.full(n, 0.30**2), np.full(n, 0.75**2), np.array([1.8**2])]
            )
            self.P = np.diag(diag_p)
        else:
            self.P = np.asarray(p0, dtype=float).copy()

        dist = np.abs(self.rho[:, None] - self.rho[None, :])
        corr = np.exp(-dist / 0.18)
        self.q_rate = np.zeros((self.n_states, self.n_states), dtype=float)
        self.q_rate[0:n, 0:n] = (0.09**2) * corr
        self.q_rate[n : 2 * n, n : 2 * n] = (0.08**2) * corr
        self.q_rate[2 * n : 3 * n, 2 * n : 3 * n] = (0.18**2) * corr
        self.q_rate[3 * n, 3 * n] = 0.16**2

    def _refresh_heating_footprints(self) -> None:
        g_ecrh = np.exp(-((self.rho / 0.22) ** 2))
        self._w_ecrh_per_m3 = np.ascontiguousarray(g_ecrh / float(np.sum(g_ecrh * self.shell_volume_m3)))
        g_nbi = np.exp(-((self.rho / 0.56) ** 2))
        self._w_nbi_per_m3 = np.ascontiguousarray(g_nbi / float(np.sum(g_nbi * self.shell_volume_m3)))
        g_gas = np.exp(-(((1.0 - self.rho) / 0.16) ** 2))
        self._shape_gas = np.ascontiguousarray(g_gas / float(np.mean(g_gas)))
        g_pel = np.exp(-((self.rho / 0.44) ** 2))
        self._shape_pellet = np.ascontiguousarray(g_pel / float(np.mean(g_pel)))

    def update_geometry_from_wout(self, wout) -> None:
        """Update shell differential volumes ``dV/drho`` and shaping metric ``<|grad rho|^2>``
        live from a 3D VMEC / ``EquilibriumROM`` ``wout`` object."""
        ns_w = int(getattr(wout, "ns", 0))
        if ns_w < 3:
            return
        self.params.minor_radius_m = float(getattr(wout, "Aminor_p", self.params.minor_radius_m))
        self.params.major_radius_m = float(getattr(wout, "Rmajor_p", self.params.major_radius_m))
        self.params.b0_t = max(abs(float(getattr(wout, "b0", self.params.b0_t))), 0.5)
        self.params.volume_m3 = float(getattr(wout, "volume_p", self.params.volume_m3))
        self.r_m = self.params.minor_radius_m * self.rho
        self.dr_m = self.params.minor_radius_m * self.drho

        vp = np.abs(np.asarray(getattr(wout, "vp", np.ones(ns_w)), dtype=float))
        s_w = np.linspace(0.0, 1.0, len(vp))
        vp_shells = np.maximum(np.interp(self.s, s_w[1:], vp[1:]), 1.0e-4)
        dv_raw = vp_shells * (2.0 * self.rho * self.drho)
        self.shell_volume_m3 = np.ascontiguousarray(
            self.params.volume_m3 * (dv_raw / max(float(np.sum(dv_raw)), 1.0e-12))
        )

        # Estimate flux-surface shaping enhancement <|grad rho|^2> from m >= 1 Fourier elongation/shaping
        rmnc = np.asarray(getattr(wout, "rmnc", None), dtype=float)
        zmns = np.asarray(getattr(wout, "zmns", None), dtype=float)
        xm = np.asarray(getattr(wout, "xm", []), dtype=int)
        if rmnc.ndim == 2 and len(xm) == rmnc.shape[0]:
            m1 = xm == 1
            m_high = xm >= 2
            if np.any(m1):
                a_r = np.sqrt(np.sum(rmnc[m1, :] ** 2, axis=0))
                a_z = np.sqrt(np.sum(zmns[m1, :] ** 2, axis=0))
                kappa = np.maximum(a_z, 1.0e-3) / np.maximum(a_r, 1.0e-3)
                sh_base = 0.5 * (kappa + 1.0 / np.maximum(kappa, 0.2))
                if np.any(m_high):
                    sh_high = np.sum((xm[m_high, None] ** 2) * (rmnc[m_high, :] ** 2 + zmns[m_high, :] ** 2), axis=0) / (
                        max(self.params.minor_radius_m, 0.1) ** 2
                    )
                    sh_base = sh_base + 0.35 * sh_high
                self.metric_g_rr = np.ascontiguousarray(
                    np.clip(np.interp(self.s, np.linspace(0.0, 1.0, ns_w)[1:], sh_base[1:]), 0.85, 2.40)
                )
        self._refresh_heating_footprints()

    def _interp_matrix(self, target_rho: np.ndarray) -> np.ndarray:
        m = len(target_rho)
        n = self.n_shells
        w = np.zeros((m, n), dtype=float)
        for i, rv in enumerate(target_rho):
            rc = float(np.clip(rv, self.rho[0], self.rho[-1]))
            idx = int(np.clip(np.searchsorted(self.rho, rc), 1, n - 1))
            r0, r1 = self.rho[idx - 1], self.rho[idx]
            alpha = (rc - r0) / max(r1 - r0, 1.0e-12)
            w[i, idx - 1] = 1.0 - alpha
            w[i, idx] = alpha
        return w

    def _diffusivities_batch(
        self, te_kev: np.ndarray, ti_kev: np.ndarray, ne_19: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        dr = self.dr_m
        dte_dr = np.gradient(te_kev, dr, axis=1)
        dti_dr = np.gradient(ti_kev, dr, axis=1)
        dne_dr = np.gradient(ne_19, dr, axis=1)

        a_lte = np.clip(-p.minor_radius_m * dte_dr / np.maximum(te_kev, 0.04), 0.0, 14.0)
        a_lti = np.clip(-p.minor_radius_m * dti_dr / np.maximum(ti_kev, 0.04), 0.0, 14.0)
        a_ln = np.clip(-p.minor_radius_m * dne_dr / np.maximum(ne_19, 0.30), -2.0, 12.0)

        eps_eff = p.eps_eff_core + (p.eps_eff_edge - p.eps_eff_core) * (self.s[None, :])
        er_supp = 1.0 / (1.0 + 0.75 * np.maximum(a_ln, 0.0) + 0.30 * a_lti)
        chi_neo_e = 0.022 * ((eps_eff / 0.01) ** 1.5) * (np.maximum(te_kev, 0.05) ** 1.5) / np.maximum(ne_19 / 5.0, 0.25)
        chi_neo_i = 0.068 * ((eps_eff / 0.01) ** 1.5) * (np.maximum(ti_kev, 0.05) ** 1.5) * er_supp / np.maximum(ne_19 / 5.0, 0.25)

        itg_crit_eff = p.itg_critical_gradient + 0.85 * np.maximum(a_ln, 0.0)
        itg_suppression = 1.0 / (1.0 + 1.40 * (np.maximum(a_ln - 0.45, 0.0) ** 2))
        gb_i = (np.maximum(ti_kev, 0.05) / 1.5) ** 1.5
        gb_e = (np.maximum(te_kev, 0.05) / 2.0) ** 1.5

        chi_turb_i = p.itg_stiffness_m2_s * gb_i * np.maximum(a_lti - itg_crit_eff, 0.0) * itg_suppression
        chi_turb_e = p.tem_stiffness_m2_s * gb_e * (
            np.maximum(a_lte - p.tem_critical_gradient, 0.0) + 0.12 * np.maximum(a_ln - 1.6, 0.0)
        )

        grr = self.metric_g_rr[None, :]
        chi_e = np.clip((chi_neo_e + chi_turb_e) * grr, 0.018, 10.0)
        chi_i = np.clip((chi_neo_i + chi_turb_i) * grr, 0.018, 10.0)
        d_part = p.particle_diffusivity_m2_s * (0.45 + 0.55 * (self.rho[None, :] ** 2)) * grr * np.ones_like(te_kev)
        v_pinch = p.inward_pinch_edge_m_s * self.rho[None, :] * (1.0 + 0.25 * np.maximum(a_lte - 1.0, 0.0))
        return chi_e, chi_i, d_part, v_pinch

    def step_plant_batch(self, states: np.ndarray, actuators: np.ndarray, dt_s: float) -> np.ndarray:
        x_in = np.ascontiguousarray(np.atleast_2d(np.asarray(states, dtype=float)), dtype=np.float64)
        m_b = x_in.shape[0]
        p = self.params
        n = self.n_shells

        c_lib = get_compiled_c99_kernel() if self.use_c99_kernel else None
        if c_lib is not None:
            act_arr = np.zeros(5, dtype=np.float64)
            act_src = np.asarray(actuators, dtype=float)
            act_arr[: min(len(act_src), 5)] = act_src[: min(len(act_src), 5)]
            p_vec = np.array(
                [
                    p.minor_radius_m, p.major_radius_m, p.eps_eff_core, p.eps_eff_edge,
                    p.itg_critical_gradient, p.tem_critical_gradient,
                    p.itg_stiffness_m2_s, p.tem_stiffness_m2_s,
                    p.particle_diffusivity_m2_s, p.inward_pinch_edge_m_s,
                    p.carbon_fraction, p.bootstrap_coeff_ka, p.lr_time_at_2kev_s,
                    p.edge_te_kev, p.edge_ti_kev, p.edge_ne_19, self.dr_m,
                ],
                dtype=np.float64,
            )
            x_out = np.empty_like(x_in)
            dp = ctypes.POINTER(ctypes.c_double)
            rc = c_lib.w7x_pde_step_batch_c(
                int(m_b), int(n),
                x_in.ctypes.data_as(dp),
                p_vec.ctypes.data_as(dp),
                self.rho.ctypes.data_as(dp),
                self.shell_volume_m3.ctypes.data_as(dp),
                self._w_ecrh_per_m3.ctypes.data_as(dp),
                self._w_nbi_per_m3.ctypes.data_as(dp),
                self._shape_gas.ctypes.data_as(dp),
                self._shape_pellet.ctypes.data_as(dp),
                self.metric_g_rr.ctypes.data_as(dp),
                act_arr.ctypes.data_as(dp),
                float(dt_s),
                x_out.ctypes.data_as(dp),
            )
            if rc == 0:
                return x_out

        # Fallback pure-NumPy vectorized Thomas tridiagonal implementation
        te = np.maximum(x_in[:, 0:n], 0.03)
        ti = np.maximum(x_in[:, n : 2 * n], 0.03)
        ne = np.maximum(x_in[:, 2 * n : 3 * n], 0.25)
        itor = x_in[:, 3 * n].copy()

        p_ecrh_mw = max(float(actuators[0]), 0.0)
        p_nbi_mw = max(float(actuators[1]), 0.0)
        s_gas = max(float(actuators[2]), 0.0)
        s_pel = max(float(actuators[3]), 0.0)
        i_eccd_ka = float(actuators[4]) if len(actuators) > 4 else 0.0

        chi_e, chi_i, d_n, v_n = self._diffusivities_batch(te, ti, ne)

        r_c = self.r_m[None, :]
        dr = self.dr_m
        dr2 = dr * dr
        r_ph = 0.5 * (self.r_m[:-1] + self.r_m[1:])[None, :]

        d_ph = 0.5 * (d_n[:, :-1] + d_n[:, 1:])
        v_ph = 0.5 * (v_n[:, :-1] + v_n[:, 1:])
        low_n = np.zeros((m_b, n), dtype=float)
        upp_n = np.zeros((m_b, n), dtype=float)
        dia_n = np.ones((m_b, n), dtype=float)

        c_diff_p = dt_s * (r_ph / r_c[:, :-1]) * (d_ph / dr2)
        c_diff_m = dt_s * (r_ph / r_c[:, 1:]) * (d_ph / dr2)
        c_adv_p = dt_s * (r_ph / r_c[:, :-1]) * (0.5 * v_ph / dr)
        c_adv_m = dt_s * (r_ph / r_c[:, 1:]) * (0.5 * v_ph / dr)

        upp_n[:, :-1] -= c_diff_p - c_adv_p
        dia_n[:, :-1] += c_diff_p + c_adv_p
        low_n[:, 1:] -= c_diff_m + c_adv_m
        dia_n[:, 1:] += c_diff_m - c_adv_m

        r_edge = p.minor_radius_m
        c_edge_n = dt_s * (r_edge / r_c[:, -1]) * (d_n[:, -1] / (0.5 * dr2))
        dia_n[:, -1] += c_edge_n
        src_n = s_gas * self._shape_gas[None, :] + s_pel * self._shape_pellet[None, :]
        rhs_n = ne + dt_s * src_n
        rhs_n[:, -1] += c_edge_n * p.edge_ne_19
        ne_new = np.clip(_solve_tridiagonal_batch(low_n, dia_n, upp_n, rhs_n), 0.25, 35.0)

        mw_to_kev19 = 1.0e6 / (ELEMENTARY_CHARGE * 1.0e22)
        q_ecrh = p_ecrh_mw * self._w_ecrh_per_m3[None, :] * mw_to_kev19
        q_nbi_tot = (0.58 * p_nbi_mw) * self._w_nbi_per_m3[None, :] * mw_to_kev19
        q_nbi_e = 0.25 * q_nbi_tot
        q_nbi_i = 0.75 * q_nbi_tot

        nu_eq = 15.7 * ne_new / (np.maximum(te, 0.08) ** 1.5)
        rad_cool = (
            0.00045
            * (p.carbon_fraction / 0.018)
            * (ne_new**2)
            * (0.20 * np.sqrt(te) + 6.0 * np.exp(-((np.log(np.maximum(te, 0.02) / 0.07)) ** 2) / 1.1))
        )
        rad_cool = np.minimum(rad_cool, 0.78 * np.maximum(q_ecrh + q_nbi_e, 0.05))

        def _diffuse_temp(t_old: np.ndarray, chi: np.ndarray, q_src: np.ndarray, t_edge: float) -> np.ndarray:
            cap = 1.5 * ne_new
            k_cond = ne_new * chi
            k_ph = 0.5 * (k_cond[:, :-1] + k_cond[:, 1:])
            low_t = np.zeros((m_b, n), dtype=float)
            upp_t = np.zeros((m_b, n), dtype=float)
            dia_t = cap.copy()
            g_p = dt_s * (r_ph / r_c[:, :-1]) * (k_ph / dr2)
            g_m = dt_s * (r_ph / r_c[:, 1:]) * (k_ph / dr2)
            upp_t[:, :-1] -= g_p
            dia_t[:, :-1] += g_p
            low_t[:, 1:] -= g_m
            dia_t[:, 1:] += g_m
            g_edge = dt_s * (r_edge / r_c[:, -1]) * (k_cond[:, -1] / (0.5 * dr2))
            dia_t[:, -1] += g_edge
            rhs_t = cap * t_old + dt_s * q_src
            rhs_t[:, -1] += g_edge * t_edge
            return np.clip(_solve_tridiagonal_batch(low_t, dia_t, upp_t, rhs_t), 0.03, 18.0)

        te_star = _diffuse_temp(te, chi_e, q_ecrh + q_nbi_e - rad_cool, p.edge_te_kev)
        ti_star = _diffuse_temp(ti, chi_i, q_nbi_i, p.edge_ti_kev)

        decay = np.exp(-2.0 * nu_eq * dt_s)
        t_mean = 0.5 * (te_star + ti_star)
        t_diff = 0.5 * (te_star - ti_star) * decay
        te_new = np.clip(t_mean + t_diff, 0.03, 18.0)
        ti_new = np.clip(t_mean - t_diff, 0.03, 18.0)

        p_tot_kev19 = ne_new * (te_new + 0.92 * ti_new)
        dp_dr = np.gradient(p_tot_kev19, dr, axis=1)
        nu_star_e = 0.012 * ne_new * p.major_radius_m / (np.maximum(te_new, 0.08) ** 2)
        f_coll = 1.0 / (1.0 + np.sqrt(np.maximum(nu_star_e, 1.0e-4)))
        j_drive = -dp_dr * f_coll * np.sqrt(self.rho[None, :])
        w_mj = 1.5 * np.sum(p_tot_kev19 * self.shell_volume_m3[None, :], axis=1) * (ELEMENTARY_CHARGE * 1.0e22) * 1.0e-6
        shape_factor = np.clip(np.mean(j_drive, axis=1) / 18.0, 0.35, 2.20)
        i_bs_ka = -p.bootstrap_coeff_ka * w_mj * shape_factor
        te_core_avg = np.mean(te_new[:, :6], axis=1)
        tau_lr = np.maximum(p.lr_time_at_2kev_s * ((te_core_avg / 1.8) ** 1.5), 0.35)
        alpha_lr = np.exp(-dt_s / tau_lr)
        itor_new = itor * alpha_lr + (i_bs_ka + i_eccd_ka) * (1.0 - alpha_lr)
        return np.hstack([te_new, ti_new, ne_new, itor_new[:, None]])

    def step_plant(self, state: np.ndarray, actuators: np.ndarray, dt_s: float) -> np.ndarray:
        return self.step_plant_batch(state[None, :], actuators, dt_s)[0]

    def stored_energy_mj(self, state: np.ndarray | None = None) -> float:
        x_use = self.x if state is None else np.asarray(state, dtype=float)
        n = self.n_shells
        te, ti, ne = x_use[0:n], x_use[n : 2 * n], x_use[2 * n : 3 * n]
        w_j = 1.5 * float(np.sum(ne * (te + 0.92 * ti) * self.shell_volume_m3)) * (ELEMENTARY_CHARGE * 1.0e22)
        return 1.0e-6 * w_j

    def observe(self, state: np.ndarray | None = None) -> dict[str, np.ndarray | float]:
        x_use = self.x if state is None else np.asarray(state, dtype=float)
        p = self.params
        n = self.n_shells
        te, ti, ne = x_use[0:n], x_use[n : 2 * n], x_use[2 * n : 3 * n]
        itor_ka = float(x_use[3 * n])

        w_mj = self.stored_energy_mj(x_use)
        dphi_p_wb = -MU0 * (w_mj * 1.0e6) / (3.0 * np.pi * p.major_radius_m * p.b0_t)
        dphi_i_wb = (MU0**2) * ((itor_ka * 1.0e3) ** 2) / (8.0 * np.pi * p.b0_t)
        dia_mwb = 1.0e3 * (dphi_p_wb + dphi_i_wb)
        line_19m2 = float(np.mean(ne)) * p.interferometer_chord_m

        return {
            "ece_te_kev": self._W_ece @ te,
            "thomson_te_kev": self._W_ts @ te,
            "thomson_ne_19": self._W_ts @ ne,
            "xics_ti_kev": ti.copy(),
            "interferometer_19m2": line_19m2,
            "diamagnetic_flux_mwb": float(dia_mwb),
            "rogowski_current_ka": itor_ka,
        }

    def predict(self, actuators: np.ndarray, dt_s: float) -> np.ndarray:
        nx = self.n_states
        x_prev = self.x.copy()
        eps = np.empty(nx, dtype=float)
        eps[0 : 2 * self.n_shells] = 1.0e-3
        eps[2 * self.n_shells : 3 * self.n_shells] = 2.0e-3
        eps[-1] = 5.0e-3

        batch = np.repeat(x_prev[None, :], nx + 1, axis=0)
        batch[1:, np.arange(nx)] += eps

        propagated = self.step_plant_batch(batch, actuators, dt_s)
        self.x = propagated[0]
        f_jac = ((propagated[1:] - propagated[0][None, :]) / eps[:, None]).T
        self.P = f_jac @ self.P @ f_jac.T + self.q_rate * dt_s
        self.P = 0.5 * (self.P + self.P.T)
        return self.x

    def update(
        self,
        ece_te_kev: tuple[np.ndarray, float] | None = None,
        thomson_te_kev: tuple[np.ndarray, float] | None = None,
        thomson_ne_19: tuple[np.ndarray, float] | None = None,
        xics_ti_kev: tuple[np.ndarray, float] | None = None,
        interferometer_19m2: tuple[float, float] | None = None,
        diamagnetic_flux_mwb: tuple[float, float] | None = None,
        rogowski_current_ka: tuple[float, float] | None = None,
    ) -> np.ndarray:
        n = self.n_shells
        nx = self.n_states
        p = self.params
        pred = self.observe(self.x)
        h_rows, innov_parts, r_vars = [], [], []

        if ece_te_kev is not None:
            y_ece, sig = ece_te_kev
            h_ece = np.zeros((32, nx), dtype=float)
            h_ece[:, 0:n] = self._W_ece
            h_rows.append(h_ece)
            innov_parts.append(np.asarray(y_ece, dtype=float) - np.asarray(pred["ece_te_kev"]))
            r_vars.append(np.full(32, float(sig) ** 2))

        if thomson_te_kev is not None:
            y_ts_t, sig = thomson_te_kev
            h_ts_t = np.zeros((42, nx), dtype=float)
            h_ts_t[:, 0:n] = self._W_ts
            h_rows.append(h_ts_t)
            innov_parts.append(np.asarray(y_ts_t, dtype=float) - np.asarray(pred["thomson_te_kev"]))
            r_vars.append(np.full(42, float(sig) ** 2))

        if thomson_ne_19 is not None:
            y_ts_n, sig = thomson_ne_19
            h_ts_n = np.zeros((42, nx), dtype=float)
            h_ts_n[:, 2 * n : 3 * n] = self._W_ts
            h_rows.append(h_ts_n)
            innov_parts.append(np.asarray(y_ts_n, dtype=float) - np.asarray(pred["thomson_ne_19"]))
            r_vars.append(np.full(42, float(sig) ** 2))

        if xics_ti_kev is not None:
            y_xics, sig = xics_ti_kev
            h_xics = np.zeros((n, nx), dtype=float)
            h_xics[:, n : 2 * n] = np.eye(n)
            h_rows.append(h_xics)
            innov_parts.append(np.asarray(y_xics, dtype=float) - np.asarray(pred["xics_ti_kev"]))
            r_vars.append(np.full(n, float(sig) ** 2))

        if interferometer_19m2 is not None:
            y_int, sig = interferometer_19m2
            h_int = np.zeros((1, nx), dtype=float)
            h_int[0, 2 * n : 3 * n] = p.interferometer_chord_m / n
            h_rows.append(h_int)
            innov_parts.append(np.array([float(y_int) - float(pred["interferometer_19m2"])]))
            r_vars.append(np.array([float(sig) ** 2]))

        if diamagnetic_flux_mwb is not None:
            y_dia, sig = diamagnetic_flux_mwb
            h_dia = np.zeros((1, nx), dtype=float)
            te, ti, ne = self.x[0:n], self.x[n : 2 * n], self.x[2 * n : 3 * n]
            itor_ka = float(self.x[3 * n])
            c_dia = -1.0e3 * MU0 * 1.5 * (ELEMENTARY_CHARGE * 1.0e22) / (3.0 * np.pi * p.major_radius_m * p.b0_t)
            h_dia[0, 0:n] = c_dia * ne * self.shell_volume_m3
            h_dia[0, n : 2 * n] = c_dia * 0.92 * ne * self.shell_volume_m3
            h_dia[0, 2 * n : 3 * n] = c_dia * (te + 0.92 * ti) * self.shell_volume_m3
            h_dia[0, 3 * n] = 1.0e3 * 2.0 * (MU0**2) * (itor_ka * 1.0e6) / (8.0 * np.pi * p.b0_t)
            h_rows.append(h_dia)
            innov_parts.append(np.array([float(y_dia) - float(pred["diamagnetic_flux_mwb"])]))
            r_vars.append(np.array([float(sig) ** 2]))

        if rogowski_current_ka is not None:
            y_rog, sig = rogowski_current_ka
            h_rog = np.zeros((1, nx), dtype=float)
            h_rog[0, 3 * n] = 1.0
            h_rows.append(h_rog)
            innov_parts.append(np.array([float(y_rog) - float(pred["rogowski_current_ka"])]))
            r_vars.append(np.array([float(sig) ** 2]))

        if not h_rows:
            return self.x

        H = np.vstack(h_rows)
        innov = np.concatenate(innov_parts)
        r_diag = np.concatenate(r_vars)

        hr_inv = H.T / r_diag[None, :]
        p_inv = np.linalg.inv(self.P + 1.0e-10 * np.eye(nx))
        p_post = np.linalg.inv(p_inv + hr_inv @ H)
        k_gain = p_post @ hr_inv

        self.x = self.x + k_gain @ innov
        self.x[0 : 2 * n] = np.clip(self.x[0 : 2 * n], 0.03, 18.0)
        self.x[2 * n : 3 * n] = np.clip(self.x[2 * n : 3 * n], 0.25, 35.0)

        ikh = np.eye(nx) - k_gain @ H
        self.P = ikh @ self.P @ ikh.T + (k_gain * r_diag[None, :]) @ k_gain.T
        self.P = 0.5 * (self.P + self.P.T)
        return self.x


# -- 4. Receding-Horizon Plant-Interlock ConstrainedStrikeMPC ----------------------


@dataclasses.dataclass(frozen=True)
class MPCCommand:
    """One receding-horizon plant-interlocked control command and hardware safety telemetry."""

    eccd_current_ka: float
    planar_trim_ka: float
    planar_slew_a_s: float
    planar_bus_voltage_v: float
    nbti_quench_fraction: float
    stray_radiation_kw: float
    interlock_mask: int
    predicted_horizon_rms_mm: float


def nbti_cicc_critical_current_a(
    conductor_field_t: float,
    helium_temperature_k: float = 3.40,
) -> float:
    """Bottura (IEEE Trans. Appl. Supercond. 10, 1054, 2000) NbTi cable-in-conduit
    superconducting critical current I_crit(B, T) for W7-X main/planar coil conductors."""
    b = float(np.clip(conductor_field_t, 0.2, 10.4))
    t_op = float(np.clip(helium_temperature_k, 1.8, 9.0))
    bc2_0 = 14.5
    tc_0 = 9.20
    bc2_t = bc2_0 * (1.0 - (t_op / tc_0) ** 1.7)
    if b >= bc2_t:
        return 1.0
    tc_b = tc_0 * ((1.0 - b / bc2_0) ** 0.59)
    if t_op >= tc_b:
        return 1.0
    b_norm = b / bc2_t
    t_norm = t_op / tc_0
    pin = (b_norm**-0.43) * ((1.0 - b_norm) ** 1.05) * ((1.0 - t_norm**1.7) ** 1.92)
    return float(1.36e5 * pin)


class ConstrainedStrikeMPC:
    """Receding-horizon (N_p = 8) quadratic-program Model Predictive Strike-Line Controller
    enforcing W7-X superconducting NbTi ramp-rate, busbar voltage, quench margin, and
    140 GHz gyrotron X2 cutoff / sniffer stray-radiation hardware interlocks."""

    def __init__(
        self,
        horizon_steps: int = 8,
        target_strike_m: float = 0.799,
        dstrike_diota_m: float = 4.480,
        max_eccd_ka: float = 16.0,
        max_planar_ka: float = 4.5,
        max_planar_slew_a_s: float = 220.0,
        max_bus_voltage_v: float = 45.0,
        planar_inductance_h: float = 0.18,
        quench_fraction_limit: float = 0.85,
        x2_cutoff_interlock_m3: float = 1.14e20,
        sniffer_stray_limit_kw: float = 50.0,
        use_c99_kernel: bool = True,
    ) -> None:
        self.horizon_steps = int(horizon_steps)
        self.target_strike_m = float(target_strike_m)
        self.dstrike_diota_m = float(dstrike_diota_m)
        self.max_eccd_ka = float(max_eccd_ka)
        self.max_planar_ka = float(max_planar_ka)
        self.max_planar_slew_a_s = float(max_planar_slew_a_s)
        self.max_bus_voltage_v = float(max_bus_voltage_v)
        self.planar_inductance_h = float(planar_inductance_h)
        self.quench_fraction_limit = float(quench_fraction_limit)
        self.x2_cutoff_interlock_m3 = float(x2_cutoff_interlock_m3)
        self.sniffer_stray_limit_kw = float(sniffer_stray_limit_kw)
        self.use_c99_kernel = bool(use_c99_kernel)

        self.prev_planar_ka = 0.0
        self.prev_eccd_ka = 0.0
        self._integral_iota_err = 0.0

    def step(
        self,
        rom: EquilibriumROM,
        base_currents_22: np.ndarray,
        w_hat_mj: float,
        i_tor_hat_ka: float,
        ne_axis_m3: float,
        te_axis_ev: float,
        ecrh_power_mw: float,
        iota_target: float,
        dt_s: float,
        measured_strike_m: float | None = None,
        diota_di_per_ka: float = -0.00211,
        bootstrap_gain_ka_per_mj: float = 13.5,
        lr_time_s: float = 7.2,
        helium_temp_k: float = 3.40,
    ) -> MPCCommand:
        n_p = self.horizon_steps
        interlocks = archive.INTERLOCK_OK

        n_cut = 1.216e20
        if ne_axis_m3 >= n_cut:
            tau_x2 = 0.0
        else:
            tau_x2 = 9.2 * (ne_axis_m3 / 6.0e19) * (max(te_axis_ev, 50.0) / 2500.0) * np.sqrt(1.0 - ne_axis_m3 / n_cut)
        stray_kw = float(max(ecrh_power_mw, 0.0) * 1.0e3 * np.exp(-min(tau_x2, 30.0)))

        eccd_cap_ka = self.max_eccd_ka
        if ne_axis_m3 >= self.x2_cutoff_interlock_m3:
            interlocks |= archive.INTERLOCK_X2_CUTOFF
            eccd_cap_ka = 0.35 * self.max_eccd_ka
        if stray_kw > self.sniffer_stray_limit_kw:
            interlocks |= archive.INTERLOCK_SNIFFER_STRAY_RAD
            eccd_cap_ka = 0.0

        i_npc_mean = float(np.mean(np.abs(base_currents_22[:5])))
        b_peak_t = 6.15 * (i_npc_mean / 12883.0) + 0.22 * (abs(base_currents_22[5] + self.prev_planar_ka * 1e3) / 5000.0)
        i_crit_a = nbti_cicc_critical_current_a(b_peak_t, helium_temp_k)
        max_safe_total_a = self.quench_fraction_limit * i_crit_a
        planar_cap_ka = min(
            self.max_planar_ka,
            max((max_safe_total_a - abs(float(base_currents_22[5]))) * 1.0e-3, 0.2),
        )

        v_slew_limit_a_s = self.max_bus_voltage_v / max(self.planar_inductance_h, 1.0e-3)
        eff_slew_a_s = min(self.max_planar_slew_a_s, v_slew_limit_a_s)
        max_step_ka = eff_slew_a_s * dt_s * 1.0e-3

        p0_pa = max(w_hat_mj, 0.01) * 5.2e4
        i_hat_a = i_tor_hat_ka * 1.0e3
        iota_0 = float(rom.predict(base_currents_22, p0_pa, i_hat_a).wout.iotaf[-1])
        c_probe = base_currents_22.copy()
        c_probe[5] += 1000.0
        c_probe[6] += 1000.0
        diota_dpl = float(rom.predict(c_probe, p0_pa, i_hat_a).wout.iotaf[-1]) - iota_0
        if abs(diota_dpl) < 1.0e-5:
            diota_dpl = -0.0086

        if measured_strike_m is not None:
            resid_iota = (self.target_strike_m - float(measured_strike_m)) / self.dstrike_diota_m
            self._integral_iota_err = float(np.clip(self._integral_iota_err + resid_iota * dt_s, -0.015, 0.015))

        alpha_lr = float(np.exp(-dt_s / max(lr_time_s, 0.4)))
        n19 = max(ne_axis_m3 * 0.72e-19, 0.5)
        i_bs_ka = -bootstrap_gain_ka_per_mj * max(w_hat_mj, 0.01) * ((n19 / 6.0) ** -0.35)

        G_ec = np.zeros((n_p, n_p), dtype=float)
        i_free_vec = np.empty(n_p, dtype=float)
        curr_f = i_tor_hat_ka
        for k in range(n_p):
            curr_f = alpha_lr * curr_f + (1.0 - alpha_lr) * i_bs_ka
            i_free_vec[k] = curr_f
            for j in range(k + 1):
                G_ec[k, j] = (alpha_lr ** (k - j)) * (1.0 - alpha_lr)

        err_base = (iota_0 - iota_target - 0.40 * self._integral_iota_err) + diota_di_per_ka * (i_free_vec - i_tor_hat_ka)
        A = np.hstack([self.dstrike_diota_m * diota_dpl * np.eye(n_p), self.dstrike_diota_m * diota_di_per_ka * G_ec])
        b_err = self.dstrike_diota_m * err_base

        D = np.eye(n_p)
        for k in range(1, n_p):
            D[k, k - 1] = -1.0
        d0_pl = np.zeros(n_p)
        d0_pl[0] = self.prev_planar_ka
        d0_ec = np.zeros(n_p)
        d0_ec[0] = self.prev_eccd_ka

        w_strike = 1.0e4
        w_dpl = 6.0
        w_dec = 0.08
        w_zero_i = 0.015

        H_qp = np.ascontiguousarray(
            w_strike * (A.T @ A)
            + np.block(
                [
                    [w_dpl * (D.T @ D) + 1.0e-3 * np.eye(n_p), np.zeros((n_p, n_p))],
                    [np.zeros((n_p, n_p)), w_dec * (D.T @ D) + w_zero_i * (G_ec.T @ G_ec) + 1.0e-4 * np.eye(n_p)],
                ]
            ),
            dtype=np.float64,
        )
        g_qp = np.ascontiguousarray(
            w_strike * (A.T @ b_err)
            - np.concatenate([w_dpl * (D.T @ d0_pl), w_dec * (D.T @ d0_ec) - w_zero_i * (G_ec.T @ i_free_vec)]),
            dtype=np.float64,
        )

        u_vec = np.ascontiguousarray(-np.linalg.solve(H_qp, g_qp), dtype=np.float64)
        lip = float(np.linalg.norm(H_qp, ord=2)) + 1.0e-6

        c_lib = get_compiled_c99_kernel() if self.use_c99_kernel else None
        solved_c = False
        if c_lib is not None:
            dp = ctypes.POINTER(ctypes.c_double)
            rc = c_lib.w7x_fista_box_slew_qp_c(
                int(n_p),
                H_qp.ctypes.data_as(dp),
                g_qp.ctypes.data_as(dp),
                lip,
                float(self.prev_planar_ka),
                float(planar_cap_ka),
                float(max_step_ka),
                float(eccd_cap_ka),
                18,
                u_vec.ctypes.data_as(dp),
            )
            solved_c = rc == 0

        if not solved_c:
            def _project_constraints(v: np.ndarray) -> np.ndarray:
                vp = v.copy()
                prev = self.prev_planar_ka
                for k in range(n_p):
                    lo = max(-planar_cap_ka, prev - max_step_ka)
                    hi = min(planar_cap_ka, prev + max_step_ka)
                    vp[k] = float(np.clip(vp[k], lo, hi))
                    prev = vp[k]
                vp[n_p:] = np.clip(vp[n_p:], -eccd_cap_ka, eccd_cap_ka)
                return vp

            u_vec = _project_constraints(u_vec)
            y_acc = u_vec.copy()
            t_nes = 1.0
            for _ in range(18):
                grad = H_qp @ y_acc + g_qp
                u_next = _project_constraints(y_acc - grad / lip)
                t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_nes * t_nes))
                y_acc = u_next + ((t_nes - 1.0) / t_next) * (u_next - u_vec)
                u_vec = u_next
                t_nes = t_next

        u_pl_0 = float(u_vec[0])
        u_ec_0 = float(u_vec[n_p])

        slew_actual_a_s = (u_pl_0 - self.prev_planar_ka) * 1.0e3 / max(dt_s, 1.0e-4)
        if abs(slew_actual_a_s) >= 0.995 * self.max_planar_slew_a_s:
            interlocks |= archive.INTERLOCK_COIL_SLEW_LIMIT
        v_bus = self.planar_inductance_h * slew_actual_a_s + 1.2e-7 * (float(base_currents_22[5]) + u_pl_0 * 1.0e3)
        if abs(v_bus) >= 0.995 * self.max_bus_voltage_v:
            interlocks |= archive.INTERLOCK_COIL_VOLTAGE_LIMIT

        i_npc_max = float(np.max(np.abs(base_currents_22[:5])))
        quench_frac = max(i_npc_max, abs(float(base_currents_22[5]) + u_pl_0 * 1.0e3)) / max(i_crit_a, 1.0)
        if quench_frac >= self.quench_fraction_limit:
            interlocks |= archive.INTERLOCK_QUENCH_MARGIN

        pred_err_m = A @ u_vec + b_err
        rms_mm = 1.0e3 * float(np.sqrt(np.mean(pred_err_m**2)))

        self.prev_planar_ka = u_pl_0
        self.prev_eccd_ka = u_ec_0
        return MPCCommand(
            eccd_current_ka=u_ec_0,
            planar_trim_ka=u_pl_0,
            planar_slew_a_s=float(slew_actual_a_s),
            planar_bus_voltage_v=float(v_bus),
            nbti_quench_fraction=float(quench_frac),
            stray_radiation_kw=stray_kw,
            interlock_mask=int(interlocks),
            predicted_horizon_rms_mm=rms_mm,
        )


# -- 6. Two-Rate Asynchronous Real-Time GPU/CPU MHD Supervisor ---------------------


@dataclasses.dataclass(frozen=True)
class SupervisorTelemetry:
    """Per-tick telemetry from the two-rate inner C99 observer/MPC + async VMEC++ loop."""

    fast_step_index: int
    fast_tick_latency_us: float
    mpc_command: MPCCommand
    stored_energy_hat_mj: float
    toroidal_current_hat_ka: float
    async_vmec_completed_count: int
    async_vmec_inflight: bool
    iota_bias_correction: float
    latest_vmec_solve_ms: float


class AsyncRealtimeTwinSupervisor:
    """Two-rate real-time coordinator pairing the sub-millisecond C99 inner loop
    (``RadialPDEKalmanTwin`` + ``EquilibriumROM`` + ``ConstrainedStrikeMPC``) with a
    non-blocking background free-boundary VMEC++ worker (GPU PRs #561/#1119/#1120/#1121
    or CPU hot-restarted ``Twin.solve(..., restart_from=last_eq)``).

    The fast inner tick never blocks on equilibrium convergence: whenever the background
    solver completes a single-stage ``ns = 51`` free-boundary solve, the next fast tick
    atomically ingests its 3D ``wout`` geometry (``V'(rho)``, ``<|grad rho|^2>``) into
    ``RadialPDEKalmanTwin`` and updates the exact ``iota_VMEC - iota_ROM`` drift offset
    used by ``ConstrainedStrikeMPC``.
    """

    def __init__(
        self,
        rom: EquilibriumROM,
        pde_observer: RadialPDEKalmanTwin,
        mpc: ConstrainedStrikeMPC,
        equilibrium_solver,
        *,
        iota_target: float,
        diota_di_per_ka: float,
        bootstrap_gain_ka_per_mj: float,
        supervisory_min_interval_s: float = 0.12,
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor
        import threading

        self.rom = rom
        self.pde_observer = pde_observer
        self.mpc = mpc
        self._solver = equilibrium_solver
        self.iota_target = float(iota_target)
        self.diota_di_per_ka = float(diota_di_per_ka)
        self.bootstrap_gain_ka_per_mj = float(bootstrap_gain_ka_per_mj)
        self.supervisory_min_interval_s = float(supervisory_min_interval_s)

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="w7x-vmec-rt")
        self._lock = threading.Lock()
        self._inflight_future = None
        self._pending_anchor: tuple[object, np.ndarray, float, float, float] | None = None
        self.latest_equilibrium: object | None = None
        self.iota_bias_correction: float = 0.0
        self.latest_vmec_solve_ms: float = 0.0
        self.completed_vmec_solves: int = 0
        self._step_index: int = 0
        self._elapsed_since_submit_s: float = supervisory_min_interval_s

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> AsyncRealtimeTwinSupervisor:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _run_background_equilibrium(
        self,
        currents_22: np.ndarray,
        p0_pa: float,
        i_tor_a: float,
        restart_eq: object | None,
    ) -> None:
        t0 = time.perf_counter()
        eq_out = self._solver(currents_22.copy(), float(p0_pa), float(i_tor_a), restart_eq)
        elapsed_ms = 1.0e3 * (time.perf_counter() - t0)
        with self._lock:
            self._pending_anchor = (eq_out, currents_22.copy(), float(p0_pa), float(i_tor_a), elapsed_ms)

    def step_fast(
        self,
        dt_s: float,
        base_currents_22: np.ndarray,
        pde_actuators: np.ndarray,
        measurements: dict[str, tuple[np.ndarray | float, float]],
        *,
        measured_strike_m: float | None = None,
    ) -> SupervisorTelemetry:
        """Execute one non-blocking fast CODAC inner tick (observer predict/update + MPC
        QP + lock-free ingestion/dispatch of asynchronous free-boundary VMEC++ anchors)."""
        t_tick0 = time.perf_counter()
        self._step_index += 1
        self._elapsed_since_submit_s += float(dt_s)
        c22 = np.zeros(22, dtype=float)
        c_in = np.asarray(base_currents_22, dtype=float).ravel()
        c22[: min(len(c_in), 22)] = c_in[: min(len(c_in), 22)]

        # 1. Non-blocking check for completed background VMEC++ equilibrium
        anchor = None
        with self._lock:
            if self._pending_anchor is not None:
                anchor = self._pending_anchor
                self._pending_anchor = None
        if anchor is not None:
            eq_out, c_solved, p0_solved, itor_solved, solve_ms = anchor
            wout_exact = eq_out.wout if hasattr(eq_out, "wout") else eq_out
            self.latest_equilibrium = eq_out
            self.latest_vmec_solve_ms = float(solve_ms)
            self.completed_vmec_solves += 1
            self.pde_observer.update_geometry_from_wout(wout_exact)
            iota_exact = float(np.asarray(wout_exact.iotaf)[-1])
            iota_rom = float(self.rom.predict(c_solved, p0_solved, itor_solved).wout.iotaf[-1])
            self.iota_bias_correction = float(np.clip(iota_exact - iota_rom, -0.04, 0.04))

        # 2. Fast C99-accelerated 37-state 1D-PDE Kalman observer step
        self.pde_observer.predict(pde_actuators, dt_s)
        if measurements:
            self.pde_observer.update(**measurements)

        n_sh = self.pde_observer.n_shells
        w_hat_mj = self.pde_observer.stored_energy_mj()
        itor_hat_ka = float(self.pde_observer.x[3 * n_sh])
        te0_ev = float(self.pde_observer.x[0]) * 1.0e3
        ne0_m3 = float(self.pde_observer.x[2 * n_sh]) * 1.0e19
        p_ecrh_mw = float(pde_actuators[0])

        # 3. Fast C99 FISTA-QP receding-horizon MPC with VMEC-anchored iota bias correction
        mpc_cmd = self.mpc.step(
            self.rom,
            c22,
            w_hat_mj=w_hat_mj,
            i_tor_hat_ka=itor_hat_ka,
            ne_axis_m3=ne0_m3,
            te_axis_ev=te0_ev,
            ecrh_power_mw=p_ecrh_mw,
            iota_target=self.iota_target - self.iota_bias_correction,
            dt_s=dt_s,
            measured_strike_m=measured_strike_m,
            diota_di_per_ka=self.diota_di_per_ka,
            bootstrap_gain_ka_per_mj=self.bootstrap_gain_ka_per_mj,
        )

        # 4. Schedule next asynchronous hot-restarted VMEC++ supervisory solve if worker idle
        inflight = self._inflight_future is not None and not self._inflight_future.done()
        if not inflight and self._elapsed_since_submit_s >= self.supervisory_min_interval_s:
            c_cmd = c22.copy()
            c_cmd[5] += mpc_cmd.planar_trim_ka * 1.0e3
            c_cmd[6] += mpc_cmd.planar_trim_ka * 1.0e3
            p0_est_pa = max(w_hat_mj, 0.02) * 5.2e4
            itor_est_a = itor_hat_ka * 1.0e3
            self._elapsed_since_submit_s = 0.0
            self._inflight_future = self._executor.submit(
                self._run_background_equilibrium,
                c_cmd,
                p0_est_pa,
                itor_est_a,
                self.latest_equilibrium,
            )
            inflight = True

        tick_us = 1.0e6 * (time.perf_counter() - t_tick0)
        return SupervisorTelemetry(
            fast_step_index=self._step_index,
            fast_tick_latency_us=float(tick_us),
            mpc_command=mpc_cmd,
            stored_energy_hat_mj=float(w_hat_mj),
            toroidal_current_hat_ka=float(itor_hat_ka),
            async_vmec_completed_count=self.completed_vmec_solves,
            async_vmec_inflight=bool(inflight),
            iota_bias_correction=self.iota_bias_correction,
            latest_vmec_solve_ms=self.latest_vmec_solve_ms,
        )
