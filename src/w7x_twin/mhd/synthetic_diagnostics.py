"""Three-dimensional forward synthetic diagnostic operators for the Wendelstein 7-X twin.

Maps a solved MHD equilibrium, two-temperature kinetic balance, toroidal current, and
divertor exhaust state onto physical diagnostic observables in their installed 3D geometry:
diamagnetic flux loop, Rogowski coil, external saddle flux loops, Module-2 dispersion
interferometer chord, Module-5 42-channel Nd:YAG Thomson scattering laser chord, Module-3
XICS Ar-XVII crystal spectrometer sightline, 4-pi bolometer array, and 10-unit divertor
infrared thermography plus water-cooled CFC / uncooled TDU tile thermal response.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from w7x_twin.hardware.walls import inside_contour
from w7x_twin.mhd import diagnostics

if TYPE_CHECKING:
    import vmecpp

MU0 = 4.0e-7 * np.pi
ELEMENTARY_CHARGE = 1.602176634e-19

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
class SyntheticObservables:
    """Complete forward-modelled multi-diagnostic readout of one W7-X plasma state."""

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

    def as_dict(self) -> dict:
        return {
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
        }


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
    # Stride surfaces by 2 for speed (~24 contours, < 15 ms per plane) and refine innermost core
    indices = sorted(set(list(range(ns - 1, 0, -2)) + [3, 2, 1]), reverse=True)
    for idx in indices:
        rc, zc = diagnostics.flux_surface(wout, idx, phi_rad, 128)
        inside = inside_contour(fr, fz, rc, zc)
        s_map[inside] = idx / (ns - 1)
    # Smooth quadratic near magnetic axis inside innermost contour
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
    # Diamagnetic flux exclusion dPhi = -mu0 W_thermal / (3 pi R0 B0) + paramagnetic mu0^2 I^2 / (8 pi B0)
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
    # Reduced Pfirsch-Schlueter dipole coupling of W7-X (<j_PS^2>/<j_perp^2> ~ 0.65)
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
    """Double-pass corner-cube retroreflector line-integrated electron density int n_e dl [m^-2]
    along the Module-2 CO2 dispersion interferometer chord (Brunner et al., JINST 13, P09002)."""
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
    s_chord = np.asarray(s_of(np.column_stack([r_pts, z_pts])), dtype=float)
    ne_chord = np.where(
        s_chord <= 1.0,
        np.interp(np.clip(s_chord, 0.0, 1.0), s_profile, density_m3),
        0.0,
    )
    return float(passes * np.trapezoid(ne_chord, dl))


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
) -> tuple[float, float, float]:
    """Line-integrated Ar-XVII w-line emissivity-weighted (Ti [eV], Te [eV], Er_core [kV/m])."""
    s_of, axis_r, axis_z = build_plane_flux_interpolator(wout, XICS_PHI_RAD)
    r_pts = np.linspace(XICS_INBOARD_RZ[0], XICS_OUTBOARD_RZ[0], samples)
    slope_z = (XICS_OUTBOARD_RZ[1] - XICS_INBOARD_RZ[1]) / (
        XICS_OUTBOARD_RZ[0] - XICS_INBOARD_RZ[0]
    )
    z_pts = axis_z + slope_z * (r_pts - axis_r)
    s_vals = np.asarray(s_of(np.column_stack([r_pts, z_pts])), dtype=float)
    inside = s_vals <= 1.0
    if not np.any(inside):
        return float(ion_temperature_ev[0]), float(electron_temperature_ev[0]), 0.0
    sc = np.clip(s_vals[inside], 0.0, 1.0)
    ne = np.interp(sc, s_profile, density_m3)
    te = np.maximum(np.interp(sc, s_profile, electron_temperature_ev), 50.0)
    ti = np.interp(sc, s_profile, ion_temperature_ev)
    # Helium-like Ar XVII excitation emissivity weight ~ n_e^2 * T_e^(-1/2) * exp(-E_exc / T_e)
    emissivity = (ne**2) * np.exp(-AR_XVII_EXCITATION_EV / te) / np.sqrt(te)
    w_sum = max(float(np.sum(emissivity)), 1e-30)
    ti_line = float(np.sum(emissivity * ti) / w_sum)
    te_line = float(np.sum(emissivity * te) / w_sum)
    if radial_field_v_m is not None and len(radial_field_v_m) == len(s_profile):
        er = np.interp(sc, s_profile, radial_field_v_m)
        er_line_kv = 1.0e-3 * float(np.sum(emissivity * er) / w_sum)
    else:
        er_line_kv = 0.0
    return ti_line, te_line, er_line_kv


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
        # Actively cooled CFC monoblock / flat-tile: armor thickness L_eff ~ 7.5 mm,
        # effective CFC+CuCrZr+water conductance h_eff ~ 6.75e3 W/(m^2 K), thermal time ~ 2.2 s.
        # At 4.1 MW/m^2 steady state (OP2.1 480 s 3 MW pulse), T_surf = 40 + 4.1e6 / 6720 = 650 C.
        h_eff = 6720.0
        tau_th = 2.2
        return float(coolant_temperature_c + (q / h_eff) * (1.0 - np.exp(-t_s / tau_th)))
    # Inertially cooled OP1.2 TDU graphite tile: semi-infinite 2 * q * sqrt(t / (pi rho c_p k))
    effusivity = 1.65e4  # sqrt(rho * c_p * k) for fine-grain graphite [J / (m^2 K s^0.5)]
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
) -> SyntheticObservables:
    """Evaluate all installed 3D synthetic diagnostic channels on one solved twin state."""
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
    p_rad_tot = float(balance.radiated_power_w) + float(sol_radiated_w)
    t_surf_c = divertor_tile_surface_temperature_c(
        peak_target_flux_w_m2, pulse_duration_s=pulse_duration_s, epoch=epoch
    )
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
    )
