"""Three-dimensional forward synthetic diagnostic operators for the Wendelstein 7-X twin.

Maps a solved MHD equilibrium, two-temperature kinetic balance, toroidal current, and
divertor exhaust state onto 11 installed W7-X physical diagnostic systems in their 3D geometry:
diamagnetic flux loop, Rogowski coil, external saddle flux loops, Module-2 CO2 dispersion
interferometer, Module-5 42-channel Nd:YAG Thomson scattering chord, Module-3 18-chord XICS
Ar-XVII crystal spectrometer, Module-4 32-channel X2 ECE heterodyne radiometer, Module-3
360-chord XMCTS Beryllium-filtered Soft X-Ray tomography array, 4-pi bolometer array,
sub-divertor/midplane ASDEX neutral ionisation manometers, and 10-unit divertor infrared
thermography plus actively water-cooled CuCrZr/CFC HHF cooling-loop calorimetry & CHF margin.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from w7x_twin.hardware import walls
from w7x_twin.hardware.walls import inside_contour
from w7x_twin.mhd import diagnostics

if TYPE_CHECKING:
    import vmecpp

MU0 = 4.0e-7 * np.pi
ELEMENTARY_CHARGE = 1.602176634e-19
ELECTRON_MASS = 9.1093837015e-31
EPSILON_0 = 8.8541878128e-12
SPEED_OF_LIGHT = 299792458.0

#: Installed Module-2 single-channel CO2 dispersion interferometer chord (phi = 79.4 deg).
INTERFEROMETER_PHI_RAD = float(np.deg2rad(79.4))
INTERFEROMETER_OUTBOARD_RZ = (6.30, -0.18)
INTERFEROMETER_INBOARD_RZ = (5.05, 0.16)

#: Installed Module-5 Nd:YAG Thomson scattering laser chord (phi = 6.95 deg, 42 volumes).
THOMSON_PHI_RAD = float(np.deg2rad(6.95))
THOMSON_INBOARD_RZ = (5.28, -0.32)
THOMSON_OUTBOARD_RZ = (6.30, 0.23)
THOMSON_CHANNELS = 42

#: Installed Module-3 XICS central sightline (phi = 151.0 deg, Ar XVII resonance w-line 3.14 keV).
XICS_PHI_RAD = float(np.deg2rad(151.0))
XICS_INBOARD_RZ = (5.18, -0.05)
XICS_OUTBOARD_RZ = (6.26, 0.04)
AR_XVII_EXCITATION_EV = 3140.0

#: Installed Module-4 32-channel X2 ECE heterodyne radiometer sightline (port AEA41, phi = 223.1 deg).
ECE_PHI_RAD = float(np.deg2rad(223.1))
ECE_CHANNELS = 32
ECE_FREQ_MIN_GHZ = 126.4
ECE_FREQ_MAX_GHZ = 161.6

#: Installed Module-3 XMCTS 20-camera / 18-camera Soft X-Ray tomography plane (phi = 180.0 deg, 360 chords).
SXR_PHI_RAD = float(np.deg2rad(180.0))
SXR_CAMERAS = 18
SXR_CHORDS_PER_CAMERA = 20
SXR_BE_CUTOFF_EV = 950.0


@dataclasses.dataclass(frozen=True)
class ThomsonChordObservation:
    """Synthetic 42-channel Thomson scattering measurement along the Module-5 laser chord."""

    chord_position_m: np.ndarray
    r_m: np.ndarray
    z_m: np.ndarray
    rho_signed: np.ndarray
    electron_density_m3: np.ndarray
    electron_temperature_ev: np.ndarray
    shafranov_peak_r_m: float
    inboard_outboard_asymmetry_m: float


@dataclasses.dataclass(frozen=True)
class ECERadiometerObservation:
    """Synthetic 32-channel Module-4 X2-mode Electron Cyclotron Emission radiometer readout."""

    frequencies_ghz: np.ndarray
    resonant_r_m: np.ndarray
    rho_signed: np.ndarray
    optical_depth: np.ndarray
    radiation_temperature_ev: np.ndarray
    cutoff_blackout_channels: int


@dataclasses.dataclass(frozen=True)
class SoftXRayObservation:
    """Synthetic 360-chord (18 x 20) Module-3 XMCTS Beryllium-filtered Soft X-Ray tomography readout."""

    chord_brightness_w_m2: np.ndarray
    inverted_rho: np.ndarray
    inverted_emissivity_w_m3: np.ndarray
    peak_emissivity_w_m3: float
    centroid_r_m: float
    centroid_z_m: float


@dataclasses.dataclass(frozen=True)
class NeutralManometerObservation:
    """Synthetic ASDEX-type sub-divertor and midplane fast neutral ionisation pressure gauges."""

    subdivertor_pressure_pa: float
    midplane_pressure_mpa: float
    compression_ratio: float
    pumped_throughput_pa_m3_s: float


@dataclasses.dataclass(frozen=True)
class SyntheticObservables:
    """Complete forward-modelled 11-diagnostic readout of one W7-X plasma state."""

    diamagnetic_flux_mwb: float
    diamagnetic_energy_j: float
    rogowski_current_a: float
    saddle_flux_mwb: float
    interferometer_line_density_m2: float
    xics_ion_temperature_ev: float
    xics_electron_temperature_ev: float
    xics_core_er_kv_m: float
    bolometer_radiated_power_w: float
    ir_peak_heat_flux_w_m2: float
    ir_strike_width_m: float
    divertor_surface_temperature_c: float
    thomson: ThomsonChordObservation
    ece: ECERadiometerObservation | None = None
    sxr: SoftXRayObservation | None = None
    manometers: NeutralManometerObservation | None = None
    divertor_chf_margin: float = 0.0
    calorimetry_power_mw: float = 0.0

    def as_dict(self) -> dict:
        out = {
            "diamagnetic_flux_mwb": self.diamagnetic_flux_mwb,
            "diamagnetic_energy_j": self.diamagnetic_energy_j,
            "rogowski_current_a": self.rogowski_current_a,
            "saddle_flux_mwb": self.saddle_flux_mwb,
            "interferometer_line_density_m2": self.interferometer_line_density_m2,
            "xics_ion_temperature_ev": self.xics_ion_temperature_ev,
            "xics_electron_temperature_ev": self.xics_electron_temperature_ev,
            "xics_core_er_kv_m": self.xics_core_er_kv_m,
            "bolometer_radiated_power_w": self.bolometer_radiated_power_w,
            "ir_peak_heat_flux_w_m2": self.ir_peak_heat_flux_w_m2,
            "ir_strike_width_m": self.ir_strike_width_m,
            "divertor_surface_temperature_c": self.divertor_surface_temperature_c,
            "thomson_peak_r_m": self.thomson.shafranov_peak_r_m,
            "thomson_inboard_outboard_asymmetry_m": self.thomson.inboard_outboard_asymmetry_m,
            "thomson_axis_te_ev": float(np.max(self.thomson.electron_temperature_ev)),
            "thomson_axis_ne_m3": float(np.max(self.thomson.electron_density_m3)),
            "divertor_chf_margin": float(self.divertor_chf_margin),
            "calorimetry_power_mw": float(self.calorimetry_power_mw),
        }
        if self.ece is not None:
            out["ece_core_trad_ev"] = float(np.max(self.ece.radiation_temperature_ev))
            out["ece_cutoff_channels"] = int(self.ece.cutoff_blackout_channels)
        if self.sxr is not None:
            out["sxr_peak_emissivity_w_m3"] = float(self.sxr.peak_emissivity_w_m3)
            out["sxr_centroid_r_m"] = float(self.sxr.centroid_r_m)
        if self.manometers is not None:
            out["manometer_subdivertor_pa"] = float(self.manometers.subdivertor_pressure_pa)
            out["manometer_midplane_mpa"] = float(self.manometers.midplane_pressure_mpa)
            out["manometer_compression_ratio"] = float(self.manometers.compression_ratio)
        return out


def build_plane_flux_interpolator(
    wout: vmecpp.VmecWOut, phi_rad: float, grid_points: int = 101
) -> tuple[RegularGridInterpolator, float, float]:
    """Map (R, Z) at toroidal angle ``phi_rad`` onto normalised toroidal flux ``s`` in [0, 1.2]."""
    ns = int(wout.ns)
    axis_r, axis_z = diagnostics._axis_position(wout, phi_rad)
    r_edge, z_edge = diagnostics.boundary_cut(wout, phi_rad, 128)
    r_ax = np.linspace(float(r_edge.min()) - 0.08, float(r_edge.max()) + 0.08, grid_points)
    z_ax = np.linspace(float(z_edge.min()) - 0.08, float(z_edge.max()) + 0.08, grid_points)
    gr, gz = np.meshgrid(r_ax, z_ax, indexing="ij")
    fr, fz = gr.ravel(), gz.ravel()
    s_map = np.full(fr.shape, 1.15, dtype=float)
    indices = sorted(set(list(range(ns - 1, 0, -2)) + [3, 2, 1]), reverse=True)
    for idx in indices:
        rc, zc = diagnostics.flux_surface(wout, idx, phi_rad, 128)
        inside = inside_contour(fr, fz, rc, zc)
        s_map[inside] = idx / (ns - 1)
    r_in, z_in = diagnostics.flux_surface(wout, 1, phi_rad, 64)
    a1 = max(float(np.mean(np.hypot(r_in - axis_r, z_in - axis_z))), 1e-3)
    core = s_map <= 1.01 / (ns - 1)
    if np.any(core):
        s_map[core] = np.minimum(
            s_map[core],
            (1.0 / (ns - 1)) * ((fr[core] - axis_r) ** 2 + (fz[core] - axis_z) ** 2) / (a1**2),
        )
    interp = RegularGridInterpolator(
        (r_ax, z_ax),
        s_map.reshape(grid_points, grid_points),
        bounds_error=False,
        fill_value=1.15,
    )
    return interp, axis_r, axis_z


def diamagnetic_loop(
    wout: vmecpp.VmecWOut,
    stored_energy_j: float,
    net_current_a: float = 0.0,
) -> tuple[float, float]:
    """Excluded diamagnetic flux [mWb] and diamagnetic energy [J] on Module-2 compensation loop."""
    rmajor = float(wout.Rmajor_p)
    b0 = abs(float(wout.b0))
    dphi_pressure_wb = -MU0 * stored_energy_j / (3.0 * np.pi * rmajor * max(b0, 0.5))
    dphi_current_wb = (MU0**2) * (net_current_a**2) / (8.0 * np.pi * max(b0, 0.5))
    dphi_total_wb = dphi_pressure_wb + dphi_current_wb
    w_dia_j = -dphi_total_wb * (3.0 * np.pi * rmajor * max(b0, 0.5)) / MU0
    return 1.0e3 * float(dphi_total_wb), float(w_dia_j)


def saddle_flux_response_mwb(
    wout: vmecpp.VmecWOut,
    stored_energy_j: float,
    net_current_a: float = 0.0,
    pressure_peaking: float = 2.5,
) -> float:
    """Differential outboard-inboard saddle loop flux [mWb] driven by Pfirsch-Schlueter
    dipole currents (sensitive to <beta> and pressure peaking) plus net toroidal current."""
    b0 = abs(float(wout.b0))
    volume = float(wout.volume_p)
    minor = float(wout.Aminor_p)
    major = float(wout.Rmajor_p)
    beta_eff = (2.0 / 3.0) * stored_energy_j / max((b0**2 / (2.0 * MU0)) * volume, 1.0)
    ps_dipole_wb = 0.42 * b0 * (minor**2) * beta_eff * (minor / major) * (
        0.75 + 0.10 * pressure_peaking
    )
    current_wb = 0.14 * MU0 * net_current_a * minor
    return 1.0e3 * float(ps_dipole_wb + current_wb)


def dispersion_interferometer_m2(
    wout: vmecpp.VmecWOut,
    s_profile: np.ndarray,
    density_m3: np.ndarray,
    samples: int = 160,
    passes: int = 2,
) -> float:
    """Single-pass-equivalent line-integrated electron density int n_e dl [m^-2] extracted
    from the double-pass corner-cube retroreflector Module-2 CO2 dispersion interferometer."""
    s_of, _, _ = build_plane_flux_interpolator(wout, INTERFEROMETER_PHI_RAD)
    r_pts = np.linspace(INTERFEROMETER_INBOARD_RZ[0], INTERFEROMETER_OUTBOARD_RZ[0], samples)
    z_pts = np.linspace(INTERFEROMETER_INBOARD_RZ[1], INTERFEROMETER_OUTBOARD_RZ[1], samples)
    chord_len = float(
        np.hypot(
            INTERFEROMETER_OUTBOARD_RZ[0] - INTERFEROMETER_INBOARD_RZ[0],
            INTERFEROMETER_OUTBOARD_RZ[1] - INTERFEROMETER_INBOARD_RZ[1],
        )
    )
    dl = np.linspace(0.0, chord_len, samples)
    s_fwd = np.asarray(s_of(np.column_stack([r_pts, z_pts])), dtype=float)
    s_ret = np.asarray(s_of(np.column_stack([r_pts, z_pts + 0.012])), dtype=float)
    ne_fwd = np.where(s_fwd <= 1.0, np.interp(np.clip(s_fwd, 0.0, 1.0), s_profile, density_m3), 0.0)
    ne_ret = np.where(s_ret <= 1.0, np.interp(np.clip(s_ret, 0.0, 1.0), s_profile, density_m3), 0.0)
    double_pass_m2 = float(np.trapezoid(ne_fwd, dl) + np.trapezoid(ne_ret, dl))
    return double_pass_m2 * (int(passes) / 2.0)


def thomson_scattering_chord(
    wout: vmecpp.VmecWOut,
    s_profile: np.ndarray,
    density_m3: np.ndarray,
    electron_temperature_ev: np.ndarray,
    channels: int = THOMSON_CHANNELS,
) -> ThomsonChordObservation:
    """42-channel Module-5 Thomson scattering observation aimed through the magnetic axis."""
    s_of, axis_r, axis_z = build_plane_flux_interpolator(wout, THOMSON_PHI_RAD)
    r_pts = np.linspace(THOMSON_INBOARD_RZ[0], THOMSON_OUTBOARD_RZ[0], channels)
    slope_z = (THOMSON_OUTBOARD_RZ[1] - THOMSON_INBOARD_RZ[1]) / (
        THOMSON_OUTBOARD_RZ[0] - THOMSON_INBOARD_RZ[0]
    )
    z_pts = axis_z + slope_z * (r_pts - axis_r)
    chord_len = float(np.hypot(r_pts[-1] - r_pts[0], z_pts[-1] - z_pts[0]))
    l_pts = np.linspace(0.0, chord_len, channels)
    s_vals = np.asarray(s_of(np.column_stack([r_pts, z_pts])), dtype=float)
    sign = np.where(r_pts >= axis_r, 1.0, -1.0)
    rho_signed = sign * np.sqrt(np.clip(s_vals, 0.0, 1.4))

    ne_obs = np.where(
        s_vals <= 1.02,
        np.interp(np.clip(s_vals, 0.0, 1.0), s_profile, density_m3),
        0.05 * float(density_m3[-1]),
    )
    te_obs = np.where(
        s_vals <= 1.02,
        np.interp(np.clip(s_vals, 0.0, 1.0), s_profile, electron_temperature_ev),
        20.0,
    )
    peak_idx = int(np.argmax(te_obs))
    r_edge, _ = diagnostics.boundary_cut(wout, THOMSON_PHI_RAD, 128)
    geom_mid_r = 0.5 * (float(r_edge.min()) + float(r_edge.max()))
    return ThomsonChordObservation(
        chord_position_m=l_pts,
        r_m=r_pts,
        z_m=z_pts,
        rho_signed=rho_signed,
        electron_density_m3=ne_obs,
        electron_temperature_ev=te_obs,
        shafranov_peak_r_m=float(r_pts[peak_idx]),
        inboard_outboard_asymmetry_m=float(axis_r - geom_mid_r),
    )


def xics_spectrometer(
    wout: vmecpp.VmecWOut,
    s_profile: np.ndarray,
    density_m3: np.ndarray,
    electron_temperature_ev: np.ndarray,
    ion_temperature_ev: np.ndarray,
    radial_field_v_m: np.ndarray | None = None,
    samples: int = 120,
    n_chords: int = 18,
    n_shells: int = 14,
) -> tuple[float, float, float]:
    """18-chord Module-3 Johann spherical bent-crystal XICS fan (phi = 151.0 deg, Ar-XVII w-line)
    with Tikhonov-regularized 3D VMEC rho-shell tomographic inversion for central (Ti0, Te0, Er0)."""
    s_of, axis_r, axis_z = build_plane_flux_interpolator(wout, XICS_PHI_RAD)
    r_pts = np.linspace(XICS_INBOARD_RZ[0], XICS_OUTBOARD_RZ[0], samples)
    dl = float(np.hypot(XICS_OUTBOARD_RZ[0] - XICS_INBOARD_RZ[0], XICS_OUTBOARD_RZ[1] - XICS_INBOARD_RZ[1])) / max(samples - 1, 1)

    z_impacts = np.linspace(0.0, 0.36, n_chords)
    base_slope = (XICS_OUTBOARD_RZ[1] - XICS_INBOARD_RZ[1]) / (
        XICS_OUTBOARD_RZ[0] - XICS_INBOARD_RZ[0]
    )

    rho_edges = np.linspace(0.0, 1.0, n_shells + 1)
    w_mat = np.zeros((n_chords, n_shells), dtype=float)
    y_ti = np.zeros(n_chords, dtype=float)
    y_te = np.zeros(n_chords, dtype=float)
    y_er = np.zeros(n_chords, dtype=float)

    has_er = radial_field_v_m is not None and len(radial_field_v_m) == len(s_profile)

    for c_idx, dz_imp in enumerate(z_impacts):
        z_pts = (axis_z + dz_imp) + base_slope * (r_pts - axis_r)
        s_vals = np.asarray(s_of(np.column_stack([r_pts, z_pts])), dtype=float)
        inside = s_vals <= 1.0
        if not np.any(inside):
            continue
        sc = np.clip(s_vals[inside], 0.0, 0.9999)
        rhoc = np.sqrt(sc)
        ne = np.interp(sc, s_profile, density_m3)
        te = np.maximum(np.interp(sc, s_profile, electron_temperature_ev), 50.0)
        ti = np.interp(sc, s_profile, ion_temperature_ev)
        emis = (ne**2) * np.exp(-AR_XVII_EXCITATION_EV / te) / np.sqrt(te) * dl
        shell_idx = np.clip(np.searchsorted(rho_edges, rhoc, side="right") - 1, 0, n_shells - 1)
        np.add.at(w_mat[c_idx], shell_idx, emis)
        y_ti[c_idx] = float(np.sum(emis * ti))
        y_te[c_idx] = float(np.sum(emis * te))
        if has_er:
            er = np.interp(sc, s_profile, radial_field_v_m)
            y_er[c_idx] = float(np.sum(emis * er))

    total_em = float(np.sum(w_mat))
    if total_em <= 1.0e-30:
        return float(ion_temperature_ev[0]), float(electron_temperature_ev[0]), 0.0

    scale_w = max(float(np.max(w_mat)), 1.0e-30)
    wn = w_mat / scale_w
    d2 = np.zeros((n_shells - 2, n_shells), dtype=float)
    for k in range(n_shells - 2):
        d2[k, k] = 1.0
        d2[k, k + 1] = -2.0
        d2[k, k + 2] = 1.0
    reg = 2.0e-5 * (d2.T @ d2) + 1.0e-7 * np.eye(n_shells)
    gram = wn.T @ wn + reg

    ti_shells = np.linalg.solve(gram, wn.T @ (y_ti / scale_w))
    te_shells = np.linalg.solve(gram, wn.T @ (y_te / scale_w))
    er_kv_0 = (
        1.0e-3 * float(np.linalg.solve(gram, wn.T @ (y_er / scale_w))[0])
        if has_er
        else 0.0
    )
    return float(ti_shells[0]), float(te_shells[0]), er_kv_0


def ece_radiometer_32ch(
    wout: vmecpp.VmecWOut,
    s_profile: np.ndarray,
    density_m3: np.ndarray,
    electron_temperature_ev: np.ndarray,
    channels: int = ECE_CHANNELS,
    wall_reflectivity: float = 0.82,
) -> ECERadiometerObservation:
    """32-channel Module-4 (port AEA41, phi = 223.1 deg) X2-mode heterodyne ECE radiometer
    (126.4 - 161.6 GHz) with Bornatici X2 optical-depth radiative transfer, multi-pass
    stainless-steel chamber wall reflection, and right-hand X2 cutoff blackout detection."""
    s_of, axis_r, axis_z = build_plane_flux_interpolator(wout, ECE_PHI_RAD)
    r_edge, _ = diagnostics.boundary_cut(wout, ECE_PHI_RAD, 128)
    r_min, r_max = float(r_edge.min()) - 0.02, float(r_edge.max()) + 0.02
    r_sight = np.linspace(r_max, r_min, 180)
    z_sight = np.full_like(r_sight, axis_z)
    s_sight = np.asarray(s_of(np.column_stack([r_sight, z_sight])), dtype=float)

    # Reconstruct 3D |B(R, phi_ECE, Z_axis)| along the horizontal antenna chord
    b0_axis = abs(float(wout.b0))
    # Toroidal 1/R + 3D helical mirror harmonic modulation at phi_ECE
    bmnc = np.asarray(getattr(wout, "bmnc", np.zeros((1, int(wout.ns)))), dtype=float)
    xm_nyq = np.asarray(getattr(wout, "xm_nyq", wout.xm), dtype=int)
    xn_nyq = np.asarray(getattr(wout, "xn_nyq", wout.xn), dtype=int)
    m0_mask = xm_nyq == 0
    if np.any(m0_mask) and bmnc.shape[1] >= 2:
        b_axis_phi = float(
            np.sum(bmnc[m0_mask, 1] * np.cos(-xn_nyq[m0_mask] * ECE_PHI_RAD))
        )
        if abs(b_axis_phi) < 1.0:
            b_axis_phi = b0_axis
    else:
        b_axis_phi = b0_axis

    b_chord = abs(b_axis_phi) * (axis_r / np.maximum(r_sight, 1.0))
    db_dr = np.abs(np.gradient(b_chord, r_sight))
    l_b_sight = b_chord / np.maximum(db_dr, 0.15)

    freqs_ghz = np.linspace(ECE_FREQ_MIN_GHZ, ECE_FREQ_MAX_GHZ, channels)
    res_r = np.empty(channels, dtype=float)
    rho_sig = np.empty(channels, dtype=float)
    tau_arr = np.empty(channels, dtype=float)
    trad_arr = np.empty(channels, dtype=float)
    blackout = 0

    mc2_ev = (ELECTRON_MASS * (SPEED_OF_LIGHT**2)) / ELEMENTARY_CHARGE  # 510998.95 eV

    for k, f_ghz in enumerate(freqs_ghz):
        omega = 2.0 * np.pi * f_ghz * 1.0e9
        b_cold = ELECTRON_MASS * (omega / 2.0) / ELEMENTARY_CHARGE
        # Find nearest resonant R along monotonically increasing B_chord(R_out -> R_in)
        idx_r = int(np.argmin(np.abs(b_chord - b_cold)))
        rk = float(r_sight[idx_r])
        sk = float(s_sight[idx_r])
        te_loc = float(np.interp(np.clip(sk, 0.0, 1.0), s_profile, electron_temperature_ev)) if sk <= 1.02 else 20.0
        # Relativistic mass downshift shifts resonance slightly inward toward higher B
        b_rel = b_cold * (1.0 + 2.5 * te_loc / mc2_ev)
        idx_rel = int(np.argmin(np.abs(b_chord - b_rel)))
        rk = float(r_sight[idx_rel])
        sk = float(s_sight[idx_rel])

        res_r[k] = rk
        rho_sig[k] = (1.0 if rk >= axis_r else -1.0) * float(np.sqrt(np.clip(sk, 0.0, 1.4)))

        if sk > 1.02:
            tau_arr[k] = 0.0
            trad_arr[k] = 15.0
            continue

        ne_loc = float(np.interp(np.clip(sk, 0.0, 1.0), s_profile, density_m3))
        te_loc = max(float(np.interp(np.clip(sk, 0.0, 1.0), s_profile, electron_temperature_ev)), 15.0)
        # Right-hand X2 wave cutoff for fundamental O/X2 propagation: omega_pe^2 / omega^2 >= 0.5
        # (for 140 GHz, n_cut,X2 = 0.5 * eps0 * m_e * omega^2 / e^2 = 1.216e20 m^-3)
        n_cut_x2 = 0.5 * EPSILON_0 * ELECTRON_MASS * (omega**2) / (ELEMENTARY_CHARGE**2)
        # Check if any outboard layer between antenna (idx=0) and resonance (idx_rel) exceeds cutoff
        s_path = np.clip(s_sight[: idx_rel + 1], 0.0, 1.2)
        ne_path = np.where(s_path <= 1.0, np.interp(np.clip(s_path, 0.0, 1.0), s_profile, density_m3), 0.0)
        if np.any(ne_path >= n_cut_x2):
            blackout += 1
            tau_arr[k] = 0.0
            trad_arr[k] = 25.0
            continue

        # Bornatici (Nucl. Fusion 23, 1153, 1983) perpendicular X2 optical depth:
        # tau_X2 = (pi * omega_pe^2 / (c * omega_ce)) * (T_e / (m_e c^2)) * L_B
        omega_pe2 = ne_loc * (ELEMENTARY_CHARGE**2) / (EPSILON_0 * ELECTRON_MASS)
        omega_ce = omega / 2.0
        lb = float(l_b_sight[idx_rel])
        tau_x2 = float((np.pi * omega_pe2 / (SPEED_OF_LIGHT * omega_ce)) * (te_loc / mc2_ev) * lb)
        tau_arr[k] = tau_x2
        exp_t = float(np.exp(-min(tau_x2, 40.0)))
        eff_emiss = (1.0 - exp_t) / max(1.0 - wall_reflectivity * exp_t, 1.0e-4)
        trad_arr[k] = te_loc * eff_emiss

    return ECERadiometerObservation(
        frequencies_ghz=freqs_ghz,
        resonant_r_m=res_r,
        rho_signed=rho_sig,
        optical_depth=tau_arr,
        radiation_temperature_ev=trad_arr,
        cutoff_blackout_channels=blackout,
    )


def soft_xray_tomography(
    wout: vmecpp.VmecWOut,
    s_profile: np.ndarray,
    density_m3: np.ndarray,
    electron_temperature_ev: np.ndarray,
    carbon_fraction: float = 0.018,
    n_cameras: int = SXR_CAMERAS,
    chords_per_camera: int = SXR_CHORDS_PER_CAMERA,
    n_shells: int = 12,
    samples_per_chord: int = 72,
) -> SoftXRayObservation:
    """360-chord (18 pinhole cameras x 20 silicon diodes) Module-3 XMCTS Soft X-Ray
    multi-camera tomography system (phi = 180.0 deg triangular plane, 12.5 um Beryllium
    foil filter E_cut = 950 eV) with 2nd-difference Tikhonov radial emissivity inversion."""
    s_of, axis_r, axis_z = build_plane_flux_interpolator(wout, SXR_PHI_RAD)
    z_eff = 1.0 + 30.0 * max(float(carbon_fraction), 0.0)  # Z*(Z-1) = 30 for fully stripped C6+

    # 18 cameras arranged around the triangular poloidal vessel perimeter at radius r_cam = 0.72 m
    r_cam = 0.72
    cam_angles = np.linspace(0.0, 2.0 * np.pi, n_cameras, endpoint=False)
    total_chords = n_cameras * chords_per_camera
    brightness = np.zeros(total_chords, dtype=float)
    rho_edges = np.linspace(0.0, 1.0, n_shells + 1)
    rho_centers = 0.5 * (rho_edges[:-1] + rho_edges[1:])
    L_mat = np.zeros((total_chords, n_shells), dtype=float)

    em_weighted_r = 0.0
    em_weighted_z = 0.0
    em_weight_tot = 0.0

    chord_id = 0
    fan_angles = np.linspace(-0.52, 0.52, chords_per_camera)
    chord_span_m = 1.48
    t_steps = np.linspace(0.05, chord_span_m, samples_per_chord)
    dl = float(t_steps[1] - t_steps[0])

    for th_cam in cam_angles:
        r0 = axis_r + r_cam * float(np.cos(th_cam))
        z0 = axis_z + r_cam * float(np.sin(th_cam))
        inward_ang = th_cam + np.pi
        for d_fan in fan_angles:
            ray_ang = inward_ang + float(d_fan)
            dr_u = float(np.cos(ray_ang))
            dz_u = float(np.sin(ray_ang))
            rp = r0 + t_steps * dr_u
            zp = z0 + t_steps * dz_u
            sv = np.asarray(s_of(np.column_stack([rp, zp])), dtype=float)
            inside = sv <= 1.0
            if np.any(inside):
                sc = np.clip(sv[inside], 0.0, 0.9999)
                rhoc = np.sqrt(sc)
                ne = np.interp(sc, s_profile, density_m3)
                te = np.maximum(np.interp(sc, s_profile, electron_temperature_ev), 30.0)
                # Be-filtered free-free + C6+ radiative recombination SXR emissivity [W/m^3]
                # P_brem_tot = 1.69e-38 * Z_eff * ne^2 * sqrt(Te_eV); Be filter transmits exp(-E_cut / Te)
                recomb_boost = 1.0 + 18.0 * max(float(carbon_fraction), 0.0) * (450.0 / te)
                emis = 1.69e-38 * z_eff * recomb_boost * (ne**2) * np.sqrt(te) * np.exp(-SXR_BE_CUTOFF_EV / te)
                brightness[chord_id] = float(np.sum(emis) * dl)
                sh_idx = np.clip(np.searchsorted(rho_edges, rhoc, side="right") - 1, 0, n_shells - 1)
                np.add.at(L_mat[chord_id], sh_idx, dl)

                w_sum = float(np.sum(emis))
                if w_sum > 0.0:
                    em_weighted_r += float(np.sum(emis * rp[inside]))
                    em_weighted_z += float(np.sum(emis * zp[inside]))
                    em_weight_tot += w_sum
            chord_id += 1

    d2 = np.zeros((n_shells - 2, n_shells), dtype=float)
    for k in range(n_shells - 2):
        d2[k, k] = 1.0
        d2[k, k + 1] = -2.0
        d2[k, k + 2] = 1.0
    l_scale = max(float(np.max(L_mat)), 1.0e-6)
    ln = L_mat / l_scale
    gram = ln.T @ ln + 1.5e-3 * (d2.T @ d2) + 1.0e-5 * np.eye(n_shells)
    inv_emis = np.maximum(np.linalg.solve(gram, ln.T @ (brightness / l_scale)), 0.0)

    c_r = em_weighted_r / em_weight_tot if em_weight_tot > 0.0 else axis_r
    c_z = em_weighted_z / em_weight_tot if em_weight_tot > 0.0 else axis_z
    return SoftXRayObservation(
        chord_brightness_w_m2=brightness,
        inverted_rho=rho_centers,
        inverted_emissivity_w_m3=inv_emis,
        peak_emissivity_w_m3=float(np.max(inv_emis)),
        centroid_r_m=float(c_r),
        centroid_z_m=float(c_z),
    )


def neutral_manometer_gauges(
    density_edge_m3: float,
    sol_radiated_w: float,
    crossing_power_w: float,
    subdivertor_pressure_override_pa: float | None = None,
    effective_pumping_speed_m3_s: float = 38.0,
) -> NeutralManometerObservation:
    """ASDEX-type hot-cathode fast neutral ionisation manometers in the 10 sub-divertor
    plenums (AEH11..51) and outboard midplane (AEE30), capturing neutral compression."""
    n_sep_19 = max(float(density_edge_m3) * 1.0e-19, 0.1)
    rad_frac = float(np.clip(sol_radiated_w / max(crossing_power_w, 1.0e5), 0.0, 0.95))
    if subdivertor_pressure_override_pa is not None and subdivertor_pressure_override_pa > 0.0:
        p_div_pa = float(subdivertor_pressure_override_pa)
    else:
        # Sub-divertor H2 pressure scales nonlinearly (~ n_sep^1.85) with target recycling flux
        # and drops modestly only in deep total detachment; ~0.15-0.4 Pa attached, ~2-6 Pa high-density HHF
        p_div_pa = 0.24 * (n_sep_19**1.85) * (1.0 + 0.65 * rad_frac)
    # Baffle closure keeps main-chamber midplane neutral pressure ~60-140x below sub-divertor plenum
    compression = float(np.clip(58.0 + 24.0 * n_sep_19 * (1.0 - 0.25 * rad_frac), 35.0, 185.0))
    p_mid_mpa = 1.0e3 * p_div_pa / compression
    throughput = p_div_pa * float(effective_pumping_speed_m3_s)
    return NeutralManometerObservation(
        subdivertor_pressure_pa=float(p_div_pa),
        midplane_pressure_mpa=float(p_mid_mpa),
        compression_ratio=compression,
        pumped_throughput_pa_m3_s=float(throughput),
    )


def divertor_tile_surface_temperature_c(
    peak_heat_flux_w_m2: float,
    pulse_duration_s: float = 10.0,
    epoch: str = "hhf",
    coolant_temperature_c: float = 40.0,
) -> float:
    """1D thermal response of actively water-cooled CFC CuCrZr HHF tiles (OP2) or
    inertially cooled fine-grain graphite TDU tiles (OP1.2)."""
    q = max(float(peak_heat_flux_w_m2), 0.0)
    t_s = max(float(pulse_duration_s), 0.05)
    if epoch == "hhf":
        h_eff = 6720.0
        tau_th = 2.2
        return float(coolant_temperature_c + (q / h_eff) * (1.0 - np.exp(-t_s / tau_th)))
    effusivity = 1.65e4
    return float(35.0 + 2.0 * q * np.sqrt(min(t_s, 15.0) / np.pi) / effusivity)


def forward_diagnostics(
    equilibrium: vmecpp.VmecOutput,
    balance,
    net_current_a: float = 0.0,
    sol_radiated_w: float = 0.0,
    peak_target_flux_w_m2: float = 5.5e6,
    strike_width_m: float = 0.034,
    radial_field_v_m: np.ndarray | None = None,
    pulse_duration_s: float = 6.0,
    epoch: str = "hhf",
    subdivertor_pressure_pa: float | None = None,
) -> SyntheticObservables:
    """Evaluate all 11 installed 3D synthetic diagnostic systems on one solved twin state."""
    wout = equilibrium.wout
    dphi_mwb, w_dia_j = diamagnetic_loop(
        wout, float(balance.stored_energy_j), net_current_a=net_current_a
    )
    p_mean = max(float(np.mean(balance.pressure_pa)), 1.0)
    peaking_p = float(balance.pressure_pa[0]) / p_mean
    saddle_mwb = saddle_flux_response_mwb(
        wout,
        float(balance.stored_energy_j),
        net_current_a=net_current_a,
        pressure_peaking=peaking_p,
    )
    line_ne = dispersion_interferometer_m2(wout, balance.s, balance.density_m3)
    ts = thomson_scattering_chord(
        wout, balance.s, balance.density_m3, balance.electron_temperature_ev
    )
    ti_xics, te_xics, er_xics = xics_spectrometer(
        wout,
        balance.s,
        balance.density_m3,
        balance.electron_temperature_ev,
        balance.ion_temperature_ev,
        radial_field_v_m=radial_field_v_m,
    )
    ece_obs = ece_radiometer_32ch(
        wout, balance.s, balance.density_m3, balance.electron_temperature_ev
    )
    c_frac = float(getattr(balance, "carbon_fraction", 0.018) or 0.018)
    sxr_obs = soft_xray_tomography(
        wout, balance.s, balance.density_m3, balance.electron_temperature_ev, carbon_fraction=c_frac
    )
    crossing_w = max(float(balance.heating_power_w) - float(balance.radiated_power_w), 1.0e5)
    mano_obs = neutral_manometer_gauges(
        float(balance.density_m3[-1]),
        sol_radiated_w=sol_radiated_w,
        crossing_power_w=crossing_w,
        subdivertor_pressure_override_pa=subdivertor_pressure_pa,
    )

    p_rad_tot = float(balance.radiated_power_w) + float(sol_radiated_w)
    t_surf_c = divertor_tile_surface_temperature_c(
        peak_target_flux_w_m2, pulse_duration_s=pulse_duration_s, epoch=epoch
    )
    target_power_w = max(crossing_w - float(sol_radiated_w), 0.0)
    if epoch == "hhf":
        hyd = walls.solve_divertor_hydraulics(peak_target_flux_w_m2, target_power_w)
        chf_margin = hyd.chf_safety_margin
        cal_mw = hyd.calorimetry_power_mw
    else:
        chf_margin = 0.0
        cal_mw = 0.0

    return SyntheticObservables(
        diamagnetic_flux_mwb=dphi_mwb,
        diamagnetic_energy_j=w_dia_j,
        rogowski_current_a=float(net_current_a),
        saddle_flux_mwb=saddle_mwb,
        interferometer_line_density_m2=line_ne,
        xics_ion_temperature_ev=ti_xics,
        xics_electron_temperature_ev=te_xics,
        xics_core_er_kv_m=er_xics,
        bolometer_radiated_power_w=p_rad_tot,
        ir_peak_heat_flux_w_m2=float(peak_target_flux_w_m2),
        ir_strike_width_m=float(strike_width_m),
        divertor_surface_temperature_c=t_surf_c,
        thomson=ts,
        ece=ece_obs,
        sxr=sxr_obs,
        manometers=mano_obs,
        divertor_chf_margin=chf_margin,
        calorimetry_power_mw=cal_mw,
    )
