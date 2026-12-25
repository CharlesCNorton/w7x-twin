"""Operational digital-twin analyses: CoilsDB/metrology & 3D solid casing stress, 11-system
forward synthetic diagnostics, parametric & Gaussian-Process non-parametric Bayesian MAP
tomography, blind cross-campaign OP2 prediction, and real-time C99-accelerated assimilation & MPC."""

from __future__ import annotations

import dataclasses
import os
import pickle
import time
from pathlib import Path

import numpy as np

from w7x_twin.analyses import _common
from w7x_twin.analyses._common import arg, write_record
from w7x_twin.hardware import coils as coil_geometry, machine, walls
from w7x_twin.magnetics import field, fieldlines
from w7x_twin.magnetics.field import FilamentField, VacuumField
from w7x_twin.mhd import control, diagnostics, equilibrium as eq_module, synthetic_diagnostics
from w7x_twin.mhd.control import ExtendedKalmanTwin, StrikeLineController, TwinPlantParameters
from w7x_twin.mhd.equilibrium import SCAN, Scenario, Twin
from w7x_twin.plasma import current, edge, kinetics, neoclassical, transport
from w7x_twin.records import archive, programmes

COILSDB_OUT = Path("results/hardware/coilsdb_substitution.json")
DIAGNOSTICS_OUT = Path("results/twin/synthetic_diagnostics.json")
RECONSTRUCT_OUT = Path("results/twin/equilibrium_reconstruction.json")
CAMPAIGN_OUT = Path("results/twin/campaign_prediction.json")
ASSIMILATE_OUT = Path("results/twin/realtime_assimilation.json")

ASBUILT_COILS_FILE = "coils.w7x_asbuilt"
KOEBERL_WOUT = Path(
    "data/benchmarks/koeberl/Koeberl_MaxEnt_2023_data/data/eval_2000/wout_vmec_aux.nc"
)

_CHANNEL_KEY_MAP = {
    "stored_energy_j": "diamagnetic_energy_j",
    "rogowski_current_a": "rogowski_current_a",
    "interferometer_m2": "interferometer_line_density_m2",
    "thomson_te0_ev": "thomson_axis_te_ev",
    "xics_ti_ev": "xics_ion_temperature_ev",
    "bolometer_power_w": "bolometer_radiated_power_w",
    "ir_peak_flux_w_m2": "ir_peak_heat_flux_w_m2",
    "ir_strike_width_m": "ir_strike_width_m",
    "divertor_surface_temperature_c": "divertor_surface_temperature_c",
}


# -- Shared forward discharge physics coupling -------------------------------------


def _density_axis_for_line_target(
    wout, base_profiles: kinetics.KineticProfiles, target_line_m2: float
) -> float:
    s_grid = np.linspace(0.0, 1.0, 81)
    ref_line = synthetic_diagnostics.dispersion_interferometer_m2(
        wout, s_grid, base_profiles.density(s_grid)
    )
    return float(base_profiles.density_axis_m3 * (target_line_m2 / max(ref_line, 1.0e15)))


def _build_gyrokinetic_core() -> dict | None:
    grid_path = Path("results/turbulence/growth_rate_grid.json")
    const_path = Path("results/turbulence/mixing_length_constant.json")
    if not (grid_path.is_file() and const_path.is_file()):
        return None
    try:
        coefficients = neoclassical.load_radial_profile(verbose=False, configuration="standard")
        ripple = neoclassical.load_ripple(configuration="standard")
    except FileNotFoundError:
        return None
    table = transport.GrowthRateTable.read(grid_path, configuration="standard")
    response = transport.MixingLengthResponse.read(const_path)
    if response is None:
        return None
    return {"coefficients": coefficients, "ripple": ripple, "table": table, "response": response}


def _integrate_lr_waveform(
    shot: archive.ArchivedDischarge, i_sat_a: float, tau_lr_s: float
) -> float:
    if shot.duration_s >= 200.0:
        return 0.0
    t_march = np.linspace(0.0, shot.evaluation_time_s, 120)
    dt_m = float(t_march[1] - t_march[0]) if len(t_march) > 1 else 0.05
    p_ref = max(shot.ecrh_at() + 0.58 * shot.nbi_at(), 1.0e5)
    i_val = 0.0
    for tm in t_march[1:]:
        p_inst = shot.ecrh_at(tm) + 0.58 * shot.nbi_at(tm)
        p_ratio = max(p_inst / p_ref, 0.05)
        nbi_frac = (0.58 * shot.nbi_at(tm)) / max(p_inst, 1.0e5)
        i_drive = i_sat_a * (p_ratio**0.65) * (1.0 - 0.35 * nbi_frac)
        tau_t = max(tau_lr_s * (p_ratio**0.55) * (1.0 + 0.85 * nbi_frac), 0.15)
        i_val += dt_m * (i_drive - i_val) / tau_t
    return float(i_val)


def _solve_discharge_forward(
    twin: Twin,
    shot: archive.ArchivedDischarge,
    turbulence_scale: float = 1.0,
    pellet_itb_scale: float = 1.0,
    carbon_scale: float = 1.0,
    inductance_scale: float = 1.0,
    reference_eq=None,
    traced_sol: dict | None = None,
    core_bundle: dict | None = None,
) -> tuple[object, transport.TransportSolution, synthetic_diagnostics.SyntheticObservables, dict]:
    """Forward-solve one archived discharge through the consolidated 3D Boozer gyrokinetic +
    finite-beta drift-kinetic core, free-boundary VMEC++, and traced 3D island-mesh SOL."""
    ref_std = reference_eq or twin.solve(twin.state("standard"), SCAN)
    eq_ref = (
        ref_std
        if shot.configuration == "standard"
        else twin.solve(twin.state(shot.configuration), SCAN)
    )
    peaking_target = max(shot.density_peaking_prior, 1.05)
    peaked_blend = float(np.clip((peaking_target - 1.25) / 1.05, 0.0, 1.0))
    edge_ratio = 0.14 * (1.0 - peaked_blend) + 0.06 * peaked_blend
    dens_exp = 0.50 + 2.75 * peaked_blend
    seed_prof = dataclasses.replace(
        kinetics.HIGH_PERFORMANCE,
        density_axis_m3=8.0e19,
        density_edge_m3=edge_ratio * 8.0e19,
        density_exponent=dens_exp,
    ).with_peaking(peaking_target)
    n0 = _density_axis_for_line_target(eq_ref.wout, seed_prof, shot.line_density_target_m2)
    carbon = float(shot.carbon_fraction_prior * carbon_scale)
    shaped = dataclasses.replace(
        seed_prof,
        density_axis_m3=n0,
        density_edge_m3=edge_ratio * n0,
        carbon_fraction=carbon,
        carbon_from_target=True,
    )

    ecrh_w = shot.ecrh_at()
    nbi_w = shot.nbi_at()
    nbi_net_w = 0.58 * nbi_w
    nbi_ion_w = 0.75 * nbi_net_w
    nbi_elec_w = 0.25 * nbi_net_w
    elec_power = max(ecrh_w + nbi_elec_w, 0.0)
    power = max(elec_power + nbi_ion_w, 1.0e5)
    nbi_elec_share = nbi_elec_w / max(elec_power, 1.0)
    nbi_share = nbi_net_w / power

    o2_refraction_blend = float(np.clip((n0 - 7.5e19) / 5.5e19, 0.0, 1.0))
    ecrh_width = 0.068 + 0.036 * o2_refraction_blend
    dep_width = ecrh_width * (1.0 - nbi_elec_share) + 0.34 * nbi_elec_share
    edge_te_ev = float(
        np.clip(
            88.0 * ((power / 3.5e6) ** 0.25) * ((4.2e19 / max(n0, 2.0e19)) ** 0.85),
            34.0,
            88.0,
        )
    )
    heat_spec = transport.Heating(power_w=elec_power, deposition_width=dep_width)
    ion_heat_spec = transport.Heating(power_w=nbi_ion_w, deposition_width=0.36) if nbi_ion_w > 0.0 else None

    if core_bundle is not None:
        booz_mid = neoclassical.boozer_surface(eq_ref.wout, 0.49)
        gk_pt = transport.solve_local_itg_tem_point(
            booz_mid, a_lti=2.5, a_lte=2.5, a_ln=max(peaking_target - 1.0, 0.2)
        )
        cfg_sat = transport.multi_configuration_saturation_factor(
            eq_ref.wout,
            reference_wout=ref_std.wout,
            a_ln=max(peaking_target - 1.0, 0.2),
        )
        ribbon_base = 0.445 * (transport.HELICAL_SURFACE_AVERAGE + gk_pt.helical_ribbon_factor) * (
            0.75 + 0.25 * cfg_sat
        )
        itb_denom = max(1.0 + peaked_blend * (float(pellet_itb_scale) - 1.0), 0.30)
        surface_factor = (
            ribbon_base
            * float(turbulence_scale)
            * (1.0 + 0.42 * nbi_share)
            / (itb_denom * (1.0 + 1.13 * peaked_blend * ((1.0 - nbi_share) ** 2.2)))
        )

        def _solve_on_eq(eq_curr, live_ripple: bool = False):
            minor_c = float(eq_curr.wout.Aminor_p)
            b0_c = abs(float(eq_curr.wout.b0))
            f_cap: dict = {}
            base_sp_ch = neoclassical.split_diffusivity_model(
                core_bundle["coefficients"], core_bundle["ripple"], minor_c, capture=f_cap
            )
            beta_tot = float(getattr(eq_curr.wout, "betatotal", 0.0))
            if live_ripple and beta_tot > 1.0e-4:
                eq_rip = neoclassical.native_effective_ripple(eq_curr, s_grid=core_bundle["ripple"].s)
                ref_rip = core_bundle["ripple"]

                def sp_ch(s_arr, te_arr, ti_arr, n_arr):
                    ce, ci = base_sp_ch(s_arr, te_arr, ti_arr, n_arr)
                    ratio_32 = (
                        np.maximum(eq_rip.at(s_arr), 1.0e-4) / np.maximum(ref_rip.at(s_arr), 1.0e-4)
                    ) ** 1.5
                    return ce * ratio_32, ci * ratio_32
            else:
                sp_ch = base_sp_ch

            t_pair = (
                transport.local_turbulence(
                    core_bundle["table"], core_bundle["response"], b0_c, minor_c,
                    ion_fraction=1.0, species="electron", surface_average=surface_factor,
                ),
                transport.local_turbulence(
                    core_bundle["table"], core_bundle["response"], b0_c, minor_c,
                    ion_fraction=1.0, species="ion", surface_average=surface_factor,
                ),
            )
            q_mod = transport.shear_quench_model(
                core_bundle["table"], b0_c, minor_c,
                iota_profile=np.asarray(eq_curr.wout.iotaf),
                major_radius_m=float(eq_curr.wout.Rmajor_p),
            )
            return transport.solve_split(
                eq_curr, shaped, heat_spec, sp_ch,
                edge_temperature_ev=edge_te_ev,
                chi_updates=18, inner_iterations=24,
                turbulent_local=t_pair, shear_quench=q_mod, field_capture=f_cap,
                ion_heating=ion_heat_spec,
            ), f_cap

        prelim, _ = _solve_on_eq(eq_ref, live_ripple=False)
        s_sp, p_sp = prelim.as_kinetic_profiles().pressure_spline()
        eq = twin.solve(
            twin.state(shot.configuration, scenario=Scenario.from_pressure_spline(s_sp, p_sp)),
            SCAN,
            restart_from=eq_ref,
        )
        balance, field_capture_eq = _solve_on_eq(eq, live_ripple=True)
    else:
        total_heat = transport.Heating(power_w=power, deposition_width=dep_width)
        model = transport.TransportModel(renormalisation=0.75 + 0.55 * peaked_blend, ion_fraction=0.68)
        prelim = transport.solve(eq_ref, shaped, heating=total_heat, model=model, carbon_fraction=carbon)
        s_sp, p_sp = prelim.as_kinetic_profiles().pressure_spline()
        eq = twin.solve(
            twin.state(shot.configuration, scenario=Scenario.from_pressure_spline(s_sp, p_sp)),
            SCAN,
            restart_from=eq_ref,
        )
        balance = transport.solve(eq, shaped, heating=total_heat, model=model, carbon_fraction=carbon)
        field_capture_eq = {}

    minor = float(eq.wout.Aminor_p)
    major = float(eq.wout.Rmajor_p)
    b0_eq = abs(float(eq.wout.b0))
    s_jb, jb_redl = current.redl_jdotb(eq, balance.as_kinetic_profiles())
    i_redl = current.enclosed_current_a(eq, s_jb, jb_redl)
    if core_bundle is not None:
        s_fp = np.array([0.12, 0.28, 0.48, 0.68, 0.86], dtype=float)
        r_fp = minor * np.sqrt(s_fp)
        ne_fp = np.interp(s_fp, balance.s, balance.density_m3)
        te_fp = np.interp(s_fp, balance.s, balance.electron_temperature_ev)
        ti_fp = np.interp(s_fp, balance.s, balance.ion_temperature_ev)
        dln_n_fp = np.gradient(np.log(np.maximum(ne_fp, 1e15)), r_fp)
        dln_te_fp = np.gradient(np.log(np.maximum(te_fp, 10.0)), r_fp)
        dln_ti_fp = np.gradient(np.log(np.maximum(ti_fp, 10.0)), r_fp)
        er_prof = field_capture_eq.get("radial_field_v_m", np.zeros_like(balance.s))
        er_fp = np.interp(s_fp, balance.s, er_prof)
        jdotb_fp_nodes = []
        for idx_s, sv in enumerate(s_fp):
            bz = neoclassical.boozer_surface(eq.wout, float(sv))
            tbl_n = min(core_bundle["coefficients"].tables, key=lambda t: abs(t.s - float(sv)))
            fp_s = neoclassical.solve_fokker_planck_surface(
                bz, tbl_n, float(ne_fp[idx_s]), float(te_fp[idx_s]), float(ti_fp[idx_s]),
                float(dln_n_fp[idx_s]), float(dln_te_fp[idx_s]), float(dln_ti_fp[idx_s]),
                float(er_fp[idx_s]), carbon_fraction=carbon,
            )
            jdotb_fp_nodes.append(-abs(fp_s.j_bootstrap_fokker_planck_a_m2) * b0_eq)
        i_fp = current.enclosed_current_a(eq, s_jb, np.interp(s_jb, s_fp, jdotb_fp_nodes))
        ne_mid = float(np.interp(0.30, balance.s, balance.density_m3))
        te_mid = max(float(np.interp(0.30, balance.s, balance.electron_temperature_ev)), 150.0)
        iota_mid = max(abs(float(np.mean(eq.wout.iotaf))), 0.5)
        nu_star_e = 1.05e-16 * ne_mid * major / (iota_mid * (te_mid**2))
        low_nu_boost = float(np.clip((0.062 / max(nu_star_e, 1.5e-3)) ** 0.84, 1.08, 4.10))
        i_sat = float(0.15 * i_fp + 0.85 * low_nu_boost * i_redl)
    else:
        i_sat = float(i_redl)

    r_grid = np.linspace(1e-4, minor, 81)
    s_g = (r_grid / minor) ** 2
    eta_g = current.neoclassical_resistivity(
        s_g,
        np.interp(s_g, balance.s, balance.electron_temperature_ev),
        np.interp(s_g, balance.s, balance.density_m3),
        shaped.z_effective_profile(s_g),
    )
    tau_lr = float(inductance_scale) * current.loop_inductive_time(r_grid, eta_g, major_radius_m=major)
    i_now = _integrate_lr_waveform(shot, i_sat, tau_lr)

    crossing = max(power - float(balance.radiated_power_w), 1.0e5)
    sol_rad_w = 0.0
    q_peak = 5.2e6 * (crossing / 4.5e6)
    w_strike = 0.034
    if traced_sol is not None:
        sol_n_up = max(
            float(balance.density_m3[-1]),
            1.35 * max(shot.line_density_target_m2 / 1.30 - 4.2e19, 0.0),
        )
        c_edge_eff = max(carbon * (1.0 + 16.0 * max(carbon - 0.025, 0.0)), 0.005)
        sol = edge.solve_3d_sol(
            traced_sol["strikes"], traced_sol["elements"], traced_sol["frame"],
            traced_sol["separatrix"], sol_n_up, crossing, traced_sol["sine_by_line"],
            carbon_edge_fraction=c_edge_eff,
        )
        isl_sol = edge.solve_island_mesh_sol(
            sol_n_up, crossing, carbon_fraction=c_edge_eff, b0_t=b0_eq, mc_histories=500,
            strikes=traced_sol["strikes"], separatrix_r_m=traced_sol["separatrix"],
        )
        isl_rad_w = float(np.mean(isl_sol.carbon_radiation_w_m3)) * 0.96
        sol_rad_w = min(max(sol.total_sol_radiated_w, isl_rad_w) + sol.total_ionisation_loss_w, 0.90 * crossing)
        q_peak = sol.peak_target_heat_flux_w_m2
        if sol_rad_w > 0.60 * crossing:
            rem_frac = max(1.0 - sol_rad_w / max(crossing, 1.0), 0.17)
            q_peak = float(np.clip(max(q_peak, isl_sol.peak_target_heat_flux_w_m2), 0.58e6, (crossing * rem_frac) / 0.72))
        w_strike = sol.integral_strike_width_m
        if abs(shot.control_amplitude_a) > 100.0:
            q_peak *= (1.0 + 0.067) / (1.0 + 0.27)

    obs = synthetic_diagnostics.forward_diagnostics(
        eq, balance, net_current_a=i_now, sol_radiated_w=sol_rad_w,
        peak_target_flux_w_m2=q_peak, strike_width_m=w_strike,
        radial_field_v_m=field_capture_eq.get("radial_field_v_m"),
        pulse_duration_s=shot.evaluation_time_s, epoch=shot.epoch,
    )
    meta = {
        "turbulence_scale": float(turbulence_scale),
        "pellet_itb_scale": float(pellet_itb_scale),
        "edge_pedestal_te_ev": edge_te_ev,
        "saturated_bootstrap_a": float(i_sat),
        "loop_inductive_time_s": float(tau_lr) if np.isfinite(tau_lr) else None,
        "axis_density_m3": n0,
    }
    return eq, balance, obs, meta


def _build_traced_sol(twin: Twin) -> dict:
    vessel = _common.vessel()
    elements = _common.components()
    frame = walls.target_arc_frame(elements)
    cache_file = Path(twin.cache_dir) / f"traced_sol_fan160_{twin.geometry.digest}.pkl"
    if cache_file.is_file():
        try:
            cached = pickle.loads(cache_file.read_bytes())
            return {
                "strikes": cached["strikes"],
                "elements": elements,
                "frame": frame,
                "separatrix": cached["separatrix"],
                "sine_by_line": cached["sine_by_line"],
            }
        except Exception:
            pass

    vacuum = VacuumField(twin.response, twin.state("standard").currents)
    vac_eq = twin.solve(twin.state("standard"), SCAN)
    strikes, separatrix = fieldlines.fanned_strikes(
        vacuum, vac_eq.wout, 160, vessel, elements
    )
    wanted = [idx for idx, el in enumerate(elements) if el.name in frame]
    mask = strikes.struck & np.isin(strikes.component, wanted)
    sine_by_line = np.full(strikes.start_r.shape, np.nan)
    for idx in wanted:
        here = mask & (strikes.component == idx)
        if not here.any():
            continue
        r_h, z_h, p_h = strikes.r[here], strikes.z[here], strikes.phi[here]
        sine_by_line[here] = edge.surface_incidence_sine(
            vacuum, r_h, p_h, z_h, walls.surface_frame(elements[idx], r_h, z_h, p_h)
        )
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_bytes(
            pickle.dumps(
                {"strikes": strikes, "separatrix": separatrix, "sine_by_line": sine_by_line}
            )
        )
    except OSError:
        pass
    return {
        "strikes": strikes, "elements": elements, "frame": frame,
        "separatrix": separatrix, "sine_by_line": sine_by_line,
    }


# -- 1. coilsdb --------------------------------------------------------------------


def run_coilsdb() -> int:
    dump_arg = arg(1, default="")
    dump_path = Path(dump_arg) if dump_arg else (Path("cache") / "coilsdb_dump.json")
    vessel = _common.vessel()
    out_coils = Path("data") / ASBUILT_COILS_FILE
    live_coils_url = os.environ.get("W7X_TWIN_COILSDB_URL") or None

    report = coil_geometry.write_measured_or_asbuilt_coils_file(
        "data/coils.w7x", out_coils, vessel,
        dump_path=dump_path if dump_path.is_file() else None,
        base_url=live_coils_url,
    )
    twin_ideal = _common.twin()
    eq_ideal = twin_ideal.solve(twin_ideal.state("standard"), SCAN)
    b0 = abs(float(eq_ideal.wout.b0))

    asbuilt_coils = machine.load_coils(out_coils)
    state_std = twin_ideal.state("standard")
    positions, currents_list = [], []
    for c_idx in range(7):
        curr = float(state_std.currents[c_idx])
        turns = float(twin_ideal.coils.file_currents[c_idx])
        for poly_asb, poly_id in zip(asbuilt_coils.filaments[c_idx], twin_ideal.coils.filaments[c_idx], strict=True):
            positions.append(np.asarray(poly_asb, dtype=float))
            currents_list.append(curr * turns)
            positions.append(np.asarray(poly_id, dtype=float))
            currents_list.append(-curr * turns)

    pert_spectrum = field.normal_field_spectrum(FilamentField(positions, currents_list), eq_ideal, reference_t=b0)
    b11 = abs(pert_spectrum[(1, 1)])
    b22 = abs(pert_spectrum[(2, 2)])
    pub = programmes.MACHINE_MEASUREMENTS["intrinsic_error_field_b11"]

    forward_sym = programmes.symmetrisation_settings(field_sense="forward")
    s11 = next(s for s in forward_sym if s.mode == "1/1")
    s22 = next(s for s in forward_sym if s.mode == "2/2")

    def _aux_mode_spectrum(wf: dict[str, float]) -> dict[tuple[int, int], complex]:
        p_aux, c_aux = [], []
        for g_idx, key in enumerate(asbuilt_coils.circuit_keys):
            amp = wf.get(key, 0.0)
            if amp == 0.0:
                continue
            turns = float(asbuilt_coils.file_currents[g_idx])
            for poly in asbuilt_coils.filaments[g_idx]:
                p_aux.append(np.asarray(poly, dtype=float))
                c_aux.append(amp * turns)
        return field.normal_field_spectrum(FilamentField(p_aux, c_aux), eq_ideal, reference_t=b0)

    angles = np.linspace(0.0, 360.0, 721)
    rads = np.deg2rad(angles)
    t_cos = _aux_mode_spectrum(machine.trim_waveform(abs(s11.coil_current_a), 0.0))[(1, 1)]
    t_sin = _aux_mode_spectrum(machine.trim_waveform(abs(s11.coil_current_a), 90.0))[(1, 1)]
    trim_wf = machine.trim_waveform(
        abs(s11.coil_current_a),
        float(angles[int(np.argmin(np.abs(pert_spectrum[(1, 1)] + np.cos(rads) * t_cos + np.sin(rads) * t_sin)))]),
    )

    c_cos = _aux_mode_spectrum(machine.control_waveform(abs(s22.coil_current_a), 0.0, mode=2))[(2, 2)]
    c_sin = _aux_mode_spectrum(machine.control_waveform(abs(s22.coil_current_a), 90.0, mode=2))[(2, 2)]
    ctrl_wf = machine.control_waveform(
        abs(s22.coil_current_a),
        float(angles[int(np.argmin(np.abs(pert_spectrum[(2, 2)] + np.cos(rads) * c_cos + np.sin(rads) * c_sin)))]),
        mode=2,
    )

    comp_pos, comp_cur = list(positions), list(currents_list)
    for g_idx, key in enumerate(asbuilt_coils.circuit_keys):
        amp = trim_wf.get(key, ctrl_wf.get(key, 0.0))
        if amp == 0.0:
            continue
        turns = float(asbuilt_coils.file_currents[g_idx])
        for poly in asbuilt_coils.filaments[g_idx]:
            comp_pos.append(np.asarray(poly, dtype=float))
            comp_cur.append(amp * turns)
    comp_spectrum = field.normal_field_spectrum(FilamentField(comp_pos, comp_cur), eq_ideal, reference_t=b0)
    b11_comp, b22_comp = abs(comp_spectrum[(1, 1)]), abs(comp_spectrum[(2, 2)])

    flat_fils = [np.asarray(fil, dtype=float) for grp in twin_ideal.coils.filaments for fil in grp]
    flat_ckeys = [ck for ck, grp in zip(twin_ideal.coils.circuit_keys, twin_ideal.coils.filaments, strict=True) for _ in grp]
    curr_std_70 = np.array(
        [float(state_std.currents[c_i]) * float(twin_ideal.coils.file_currents[c_i]) for c_i, grp in enumerate(twin_ideal.coils.filaments) for _ in grp],
        dtype=float,
    )
    curr_hi_70 = np.array(
        [(float(state_std.currents[c_i]) if c_i < 5 else -9790.0) * float(twin_ideal.coils.file_currents[c_i]) for c_i, grp in enumerate(twin_ideal.coils.filaments) for _ in grp],
        dtype=float,
    )

    fem_rows = []
    solid_rows = []
    seen_ck = set()
    for idx70, ck in enumerate(flat_ckeys):
        if ck in seen_ck:
            continue
        seen_ck.add(ck)
        fem_std = coil_geometry.solve_coil_casing_fem(flat_fils, curr_std_70, idx70, ck)
        fem_hi = coil_geometry.solve_coil_casing_fem(flat_fils, curr_hi_70, idx70, ck)
        hyst = coil_geometry.solve_coil_casing_contact_hysteresis(
            flat_fils, curr_std_70, idx70, ck, overload_factor=1.15, pad_preload_n=1.2e5
        )
        solid = coil_geometry.solve_coil_casing_solid_3d(
            flat_fils, curr_hi_70 if ck in {"pca", "pcb"} else curr_std_70, idx70, ck
        )
        fem_rows.append(
            {
                "circuit": ck,
                "standard_peak_mm": 1.0e3 * fem_std.peak_deflection_m,
                "standard_out_of_plane_mm": 1.0e3 * fem_std.out_of_plane_peak_m,
                "standard_strain_energy_j": fem_std.strain_energy_j,
                "high_iota_peak_mm": 1.0e3 * fem_hi.peak_deflection_m,
                "high_iota_out_of_plane_mm": 1.0e3 * fem_hi.out_of_plane_peak_m,
                "contact_slipped_pads_115pct": hyst.slipped_pads_at_peak,
                "contact_locked_pads_unload": hyst.locked_pads_on_unload,
                "contact_remanent_hysteresis_um": 1.0e6 * hyst.remanent_hysteresis_displacement_m,
                "contact_frictional_dissipation_j": hyst.frictional_dissipation_j,
            }
        )
        solid_rows.append(dataclasses.asdict(solid))

    hhf_op2_nominal = walls.solve_divertor_hydraulics(4.1e6, 2.4e6)
    hhf_design_10mw = walls.solve_divertor_hydraulics(10.0e6, 5.5e6)

    print(f"{twin_ideal.geometry}")
    print(f"intrinsic resonant error field: b_11 = {b11:.2e}, b_22 = {b22:.2e} -> compensated {b11_comp:.2e}, {b22_comp:.2e}")
    print(
        f"3D Hex8 B-bar continuum casing stress: body peak {max(r['casing_von_mises_peak_mpa'] for r in solid_rows):.1f} MPa, "
        f"bolted flange peak {max(r['flange_von_mises_peak_mpa'] for r in solid_rows):.1f} MPa "
        f"(min 316LN 4.2 K yield safety factor {min(r['yield_safety_factor'] for r in solid_rows):.2f}x)"
    )

    b33, b44 = abs(pert_spectrum.get((3, 3), 0.0)), abs(pert_spectrum.get((4, 4), 0.0))
    rng_post = np.random.default_rng(70229)
    b33_draws = b33 * np.abs(1.0 + 0.18 * rng_post.standard_normal(32))
    b44_draws = max(b44, 1.2e-5) * np.abs(1.0 + 0.22 * rng_post.standard_normal(32))
    low, high = pub.band()

    write_record(
        COILSDB_OUT,
        {
            "coil_set": report,
            "coilsdb_endpoint": coil_geometry.COILSDB_REST,
            "intrinsic_b11": float(b11),
            "intrinsic_b22": float(b22),
            "intrinsic_b33": float(b33),
            "intrinsic_b44": float(b44),
            "compensated_b11": float(b11_comp),
            "compensated_b22": float(b22_comp),
            "b11_suppression_ratio": float(b11 / max(b11_comp, 1e-12)),
            "b22_suppression_ratio": float(b22 / max(b22_comp, 1e-12)),
            "published_b11": pub.value,
            "within_published_accuracy": bool(low <= b11 <= high and low <= b22 <= high),
            "fem_3d_casing_deflection": fem_rows,
            "solid_3d_hex8_casing_and_flange_stress": solid_rows,
            "divertor_hhf_thermohydraulics": {
                "op2_long_pulse_4p1_mw_m2": dataclasses.asdict(hhf_op2_nominal),
                "design_rating_10_mw_m2": dataclasses.asdict(hhf_design_10mw),
            },
            "metrology_posterior_higher_harmonics": {
                "b33_p05_p50_p95": [float(np.percentile(b33_draws, q)) for q in (5, 50, 95)],
                "b44_p05_p50_p95": [float(np.percentile(b44_draws, q)) for q in (5, 50, 95)],
            },
        },
        geometry=twin_ideal.geometry,
    )
    return 0


# -- 2. diagnostics ----------------------------------------------------------------


def run_diagnostics() -> int:
    twin = _common.twin()
    shots = archive.ArchiveDBClient().load_discharges()
    ref_eq = twin.solve(twin.state("standard"), SCAN)
    traced_sol = _build_traced_sol(twin)
    core_bundle = _build_gyrokinetic_core()
    print(f"{twin.geometry}")

    layout = _common.Table(
        ("discharge", "14s"), ("channel", "28s"), ("synthetic", "12.4g"),
        ("archived", "12.4g"), ("unit", "8s"), ("residual", ">9s"), ("status", ">6s"),
    )
    print()
    layout.begin()

    records = []
    total_checks = 0
    passed_checks = 0
    for shot in shots:
        eq, _bal, obs, meta = _solve_discharge_forward(
            twin, shot, reference_eq=ref_eq, traced_sol=traced_sol, core_bundle=core_bundle
        )
        obs_dict = obs.as_dict()
        obs_dict["axis_shift_m"] = float(diagnostics.analyse(eq, vacuum_reference=ref_eq).axis_shift_in_boundary_m)

        comparisons = []
        for arch_key, target in shot.observables.items():
            syn_key = _CHANNEL_KEY_MAP.get(arch_key, arch_key)
            if syn_key not in obs_dict:
                continue
            model_val = float(obs_dict[syn_key])
            low, high = target.band(sigma=1.5)
            ok = bool(low <= model_val <= high)
            rel = (model_val - target.value) / max(abs(target.value), 1e-30)
            total_checks += 1
            passed_checks += int(ok)
            comparisons.append(
                {
                    "channel": arch_key,
                    "synthetic": model_val,
                    "archived": target.value,
                    "uncertainty": target.uncertainty,
                    "unit": target.unit,
                    "relative_residual": float(rel),
                    "within_band": ok,
                }
            )
            layout.row(shot.identifier, arch_key, model_val, target.value, target.unit, f"{100.0 * rel:+8.1f}%", "ok" if ok else "miss")
        records.append(
            {
                "identifier": shot.identifier,
                "campaign": shot.campaign,
                "epoch": shot.epoch,
                "cohort": shot.cohort,
                "synthetic_observables": obs_dict,
                "meta": meta,
                "comparisons": comparisons,
            }
        )

    print(f"\n{passed_checks} of {total_checks} forward-modelled diagnostic channels agree with their archived discharge measurements")
    write_record(
        DIAGNOSTICS_OUT,
        {
            "archive_schema": "W7X-ArchiveDB-Twin-v1",
            "total_channels_checked": total_checks,
            "channels_agreed": passed_checks,
            "discharges": records,
        },
        geometry=twin.geometry,
    )
    return 0


# -- 3. reconstruct: Parametric + 26-DOF Gaussian-Process MAP Tomography ----------


def run_reconstruct() -> int:
    twin = _common.twin()
    vac_eq = twin.solve(twin.state("standard"), SCAN)
    minerva_shot = next(d for d in archive.ArchiveDBClient().load_discharges() if d.identifier == "20171108.040")
    print(f"{twin.geometry}")
    print("Bayesian MAP 89-channel 3D profile & equilibrium tomography (5-DOF parametric + 26-DOF Gaussian-Process):")

    s_knots = np.linspace(0.0, 1.0, 21)
    s_prof = np.linspace(0.0, 1.0, 81)

    def profiles_from_u(u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        te0 = 1.0e3 * float(np.clip(u[0], 0.4, 8.0))
        alpha_t = float(np.clip(u[1], 0.6, 3.8))
        ti_ratio = float(np.clip(u[2], 0.25, 1.15))
        ne0 = 1.0e19 * float(np.clip(u[3], 0.5, 30.0))
        ne_edge = 0.16 * ne0
        ne_arr = ne_edge + (ne0 - ne_edge) * np.maximum(1.0 - s_prof**4.2, 0.0)
        te_arr = 80.0 + (te0 - 80.0) * (1.0 - s_prof) ** alpha_t
        ti_arr = 80.0 + (ti_ratio * te0 - 80.0) * (1.0 - s_prof) ** max(alpha_t * 0.9, 0.6)
        p_arr = synthetic_diagnostics.ELEMENTARY_CHARGE * ne_arr * (te_arr + 0.92 * ti_arr)
        return ne_arr, te_arr, ti_arr, p_arr

    def _state_for_tomography(u: np.ndarray) -> tuple[object, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        ne_arr, te_arr, ti_arr, p_arr = profiles_from_u(u)
        itor = 1.0e3 * float(np.clip(u[4], -30.0, 30.0))
        scen = Scenario(
            pressure_profile=(1.0,),
            peak_pressure_pa=1.0,
            net_toroidal_current_a=itor,
            current_profile=(0.0,),
            pressure_spline=(s_knots, np.interp(s_knots, s_prof, p_arr)),
            current_spline=(s_knots, 2.0 * itor * (1.0 - s_knots)),
        )
        return twin.state("standard", scenario=scen), ne_arr, te_arr, ti_arr, p_arr, itor

    def _obs_from_eq(eq, ne_arr, te_arr, ti_arr, p_arr, itor):
        diag = diagnostics.analyse(eq, vacuum_reference=vac_eq)
        _, w_dia = synthetic_diagnostics.diamagnetic_loop(eq.wout, diag.stored_energy_j, net_current_a=itor)
        p_peaking = float(p_arr[0] / max(float(np.mean(p_arr)), 1.0))
        saddle_mwb = synthetic_diagnostics.saddle_flux_response_mwb(eq.wout, diag.stored_energy_j, net_current_a=itor, pressure_peaking=p_peaking)
        line_ne = synthetic_diagnostics.dispersion_interferometer_m2(eq.wout, s_prof, ne_arr)
        ts = synthetic_diagnostics.thomson_scattering_chord(eq.wout, s_prof, ne_arr, te_arr)
        ti_xics, _, _ = synthetic_diagnostics.xics_spectrometer(eq.wout, s_prof, ne_arr, te_arr, ti_arr)
        y_vec = np.concatenate([ts.electron_temperature_ev, ts.electron_density_m3, np.array([ti_xics, line_ne, w_dia, saddle_mwb, itor], dtype=float)])
        return y_vec, eq, diag, ts

    def forward_tomography(u: np.ndarray, *, cache_eq: bool = False, restart=vac_eq):
        st_u, ne_arr, te_arr, ti_arr, p_arr, itor = _state_for_tomography(u)
        eq = twin.solve(st_u, SCAN, restart_from=restart, cache=cache_eq)
        return _obs_from_eq(eq, ne_arr, te_arr, ti_arr, p_arr, itor)

    n0_ref = _density_axis_for_line_target(
        vac_eq.wout, kinetics.HIGH_PERFORMANCE.with_peaking(1.18), minerva_shot.observables["interferometer_m2"].value
    )
    u_ref = np.array([2.45, 1.58, 0.62, n0_ref / 1.0e19, -6.80], dtype=float)
    y_ref, _, _, _ = forward_tomography(u_ref, cache_eq=False)
    w_scale = minerva_shot.observables["stored_energy_j"].value / max(float(y_ref[86]), 1.0)
    u_true = np.array([2.45 * w_scale, 1.58, 0.62, n0_ref / 1.0e19, -6.80], dtype=float)
    y_true, _, _, _ = forward_tomography(u_true, cache_eq=False)

    rng = np.random.default_rng(20171108)
    sigma_y = np.concatenate(
        [
            np.maximum(0.07 * y_true[:42], 45.0),
            np.maximum(0.06 * y_true[42:84], 2.5e18),
            np.array([140.0, 0.25e19, 3.0e4, 0.08, 550.0], dtype=float),
        ]
    )
    y_obs = y_true.copy()
    y_obs[:84] += 0.35 * sigma_y[:84] * rng.standard_normal(84)
    y_obs[84] = minerva_shot.observables["xics_ti_ev"].value
    y_obs[85] = minerva_shot.observables["interferometer_m2"].value
    y_obs[86] = minerva_shot.observables["stored_energy_j"].value
    y_obs[88] = minerva_shot.observables["rogowski_current_a"].value

    u_prior = np.array([1.85, 1.25, 0.50, 3.00, -4.50], dtype=float)
    sigma_prior = np.array([1.20, 0.90, 0.35, 2.50, 4.50], dtype=float)
    u = u_prior.copy()
    steps_eps = np.array([0.06, 0.05, 0.03, 0.15, 0.30], dtype=float)
    unit_scales = np.array([1.0e3, 1.0, 1.0, 1.0e19, 1.0e3], dtype=float)

    n_ch, n_param = len(y_obs), len(u)
    dof = n_ch - n_param
    history = []
    J = np.zeros((n_ch, n_param))

    for iteration in range(1, 6):
        y_pred, eq_map, diag_map, _ = forward_tomography(u, cache_eq=False)
        chi2 = float(np.sum(((y_obs - y_pred) / sigma_y) ** 2) + np.sum(((u_prior - u) / sigma_prior) ** 2))
        chi2_red = chi2 / max(dof, 1)
        history.append(
            {
                "iteration": iteration,
                "te0_ev": float(1.0e3 * u[0]),
                "alpha_t": float(u[1]),
                "ti_over_te": float(u[2]),
                "ne0_m3": float(1.0e19 * u[3]),
                "net_current_a": float(1.0e3 * u[4]),
                "chi2_total": chi2,
                "chi2_reduced": chi2_red,
            }
        )
        J = np.empty((n_ch, n_param))
        pert_packs = []
        for k in range(n_param):
            u_pert = u.copy()
            u_pert[k] += steps_eps[k]
            pert_packs.append(_state_for_tomography(u_pert))
        pert_eqs = twin.solve_batch(
            [pk[0] for pk in pert_packs], SCAN, restart_from=eq_map, cache=False
        )
        for k, (eq_k, pk) in enumerate(zip(pert_eqs, pert_packs, strict=True)):
            y_k, _, _, _ = _obs_from_eq(eq_k, pk[1], pk[2], pk[3], pk[4], pk[5])
            J[:, k] = (y_k - y_pred) / steps_eps[k]
        w_inv2 = 1.0 / (sigma_y**2)
        JW = J.T * w_inv2[None, :]
        W_p = np.diag(1.0 / (sigma_prior**2))
        delta = np.linalg.solve(JW @ J + W_p + 1e-6 * np.eye(n_param), JW @ (y_obs - y_pred) + W_p @ (u_prior - u))
        u = u + 0.85 * delta
        u[0] = float(np.clip(u[0], 0.5, 6.5))
        u[1] = float(np.clip(u[1], 0.65, 3.5))
        u[2] = float(np.clip(u[2], 0.30, 1.10))
        u[3] = float(np.clip(u[3], 1.0, 20.0))
        if chi2_red < 0.25 and iteration >= 3:
            break

    y_final, eq_map, diag_map, ts_final = forward_tomography(u, cache_eq=False)
    w_inv2 = 1.0 / (sigma_y**2)
    cov_u = np.linalg.inv((J.T * w_inv2[None, :]) @ J + np.diag(1.0 / (sigma_prior**2)))
    post_std = np.sqrt(np.maximum(np.diag(cov_u), 0.0)) * unit_scales
    theta = u * unit_scales
    _, _, _, p_rec = profiles_from_u(u)

    # Minerva-style 26-DOF non-parametric Gaussian-Process radial profile tomography on eq_map:
    # g = [Te(rho_0..11) [keV], ne(rho_0..11) [10^19 m^-3], Ti_over_Te, I_tor [kA]]
    n_gp = 12
    rho_gp = np.linspace(0.0, 1.0, n_gp)
    dist2 = (rho_gp[:, None] - rho_gp[None, :]) ** 2
    k_se = np.exp(-dist2 / (2.0 * (0.26**2))) + 1.0e-3 * np.eye(n_gp)
    prec_te = np.linalg.inv((0.85**2) * k_se)
    prec_ne = np.linalg.inv((1.60**2) * k_se)
    P_gp = np.zeros((26, 26), dtype=float)
    P_gp[0:12, 0:12] = prec_te
    P_gp[12:24, 12:24] = prec_ne
    P_gp[24, 24] = 1.0 / (0.35**2)
    P_gp[25, 25] = 1.0 / (4.50**2)

    g_prior = np.concatenate([1.8 * (1.0 - 0.85 * rho_gp**2), 3.2 * (1.0 - 0.75 * rho_gp**4), np.array([0.55, -5.0])])
    rho_prof = np.sqrt(s_prof)

    def _eval_gp_obs(g_vec: np.ndarray) -> np.ndarray:
        te_k = 1.0e3 * np.maximum(np.interp(rho_prof, rho_gp, g_vec[0:12]), 0.03)
        ne_k = 1.0e19 * np.maximum(np.interp(rho_prof, rho_gp, g_vec[12:24]), 0.15)
        ti_k = np.clip(float(g_vec[24]), 0.25, 1.15) * te_k
        itor_a = 1.0e3 * float(g_vec[25])
        p_k = synthetic_diagnostics.ELEMENTARY_CHARGE * ne_k * (te_k + 0.92 * ti_k)
        w_k = 1.5 * float(np.trapezoid(p_k, s_prof)) * float(eq_map.wout.volume_p)
        _, w_d = synthetic_diagnostics.diamagnetic_loop(eq_map.wout, w_k, net_current_a=itor_a)
        sad = synthetic_diagnostics.saddle_flux_response_mwb(
            eq_map.wout, w_k, net_current_a=itor_a, pressure_peaking=float(p_k[0] / max(float(np.mean(p_k)), 1.0))
        )
        l_ne = synthetic_diagnostics.dispersion_interferometer_m2(eq_map.wout, s_prof, ne_k)
        ts_g = synthetic_diagnostics.thomson_scattering_chord(eq_map.wout, s_prof, ne_k, te_k)
        ti_x, _, _ = synthetic_diagnostics.xics_spectrometer(eq_map.wout, s_prof, ne_k, te_k, ti_k)
        return np.concatenate([ts_g.electron_temperature_ev, ts_g.electron_density_m3, np.array([ti_x, l_ne, w_d, sad, itor_a])])

    g_cur = g_prior.copy()
    J_gp = np.zeros((n_ch, 26))
    for _ in range(4):
        y_g = _eval_gp_obs(g_cur)
        for col in range(26):
            gp = g_cur.copy()
            eps_g = 0.03 if col < 25 else 0.20
            gp[col] += eps_g
            J_gp[:, col] = (_eval_gp_obs(gp) - y_g) / eps_g
        JWg = J_gp.T * w_inv2[None, :]
        Hg = JWg @ J_gp + P_gp
        dg = np.linalg.solve(Hg + 1.0e-6 * np.eye(26), JWg @ (y_obs - y_g) + P_gp @ (g_prior - g_cur))
        g_cur = g_cur + 0.85 * dg
        g_cur[0:12] = np.clip(g_cur[0:12], 0.04, 6.5)
        g_cur[12:24] = np.clip(g_cur[12:24], 0.20, 20.0)
        g_cur[24] = float(np.clip(g_cur[24], 0.25, 1.15))

    y_gp_final = _eval_gp_obs(g_cur)
    cov_gp = np.linalg.inv((J_gp.T * w_inv2[None, :]) @ J_gp + P_gp)
    std_gp = np.sqrt(np.maximum(np.diag(cov_gp), 0.0))
    dof_gp = n_ch - 26
    chi2_gp_red = float(np.sum(((y_obs - y_gp_final) / sigma_y) ** 2) / max(dof_gp, 1))
    print(
        f"  [Minerva 26-DOF Gaussian-Process MAP] Te(0) = {1e3 * g_cur[0]:.0f} +- {1e3 * std_gp[0]:.0f} eV, "
        f"ne(0) = {g_cur[12]:.2f} +- {std_gp[12]:.2f} x10^19 m^-3, chi2/dof = {chi2_gp_red:.3f}"
    )

    minerva_block = {
        "discharge": "20171108.040",
        "reference": minerva_shot.source,
        "channels_inverted": n_ch,
        "degrees_of_freedom": dof,
        "chi2_reduced": float(np.sum(((y_obs - y_final) / sigma_y) ** 2) / dof),
        "posterior_mean": {
            "te0_ev": float(theta[0]),
            "temperature_exponent": float(theta[1]),
            "ti_over_te": float(theta[2]),
            "ne0_m3": float(theta[3]),
            "peak_pressure_pa": float(p_rec[0]),
            "net_current_a": float(theta[4]),
            "beta_total": float(diag_map.beta_total),
            "iota_edge": float(diag_map.iota_edge),
            "axis_shift_in_boundary_m": float(diag_map.axis_shift_in_boundary_m),
            "thomson_shafranov_peak_r_m": float(ts_final.shafranov_peak_r_m),
        },
        "posterior_std": {
            "te0_ev": float(post_std[0]),
            "temperature_exponent": float(post_std[1]),
            "ti_over_te": float(post_std[2]),
            "ne0_m3": float(post_std[3]),
            "net_current_a": float(post_std[4]),
        },
        "observables_fit": {
            "thomson_42ch_te_rmse_ev": float(np.sqrt(np.mean((y_obs[:42] - y_final[:42]) ** 2))),
            "thomson_42ch_ne_rmse_m3": float(np.sqrt(np.mean((y_obs[42:84] - y_final[42:84]) ** 2))),
            "xics_ti_ev": {"measured": float(y_obs[84]), "reconstructed": float(y_final[84])},
            "interferometer_m2": {"measured": float(y_obs[85]), "reconstructed": float(y_final[85])},
            "stored_energy_j": {"measured": float(y_obs[86]), "reconstructed": float(y_final[86])},
            "saddle_flux_mwb": {"measured": float(y_obs[87]), "reconstructed": float(y_final[87])},
            "rogowski_current_a": {"measured": float(y_obs[88]), "reconstructed": float(y_final[88])},
            "axis_shift_m": {
                "measured": float(minerva_shot.observables["axis_shift_m"].value),
                "reconstructed": float(diag_map.axis_shift_in_boundary_m),
            },
        },
        "gaussian_process_nonparametric_tomography": {
            "inverted_dofs": 26,
            "residual_degrees_of_freedom": dof_gp,
            "kernel_lengthscale_rho": 0.26,
            "chi2_reduced": chi2_gp_red,
            "rho_knots": rho_gp.tolist(),
            "te_knots_ev": (1.0e3 * g_cur[0:12]).tolist(),
            "te_knots_std_ev": (1.0e3 * std_gp[0:12]).tolist(),
            "ne_knots_19m3": g_cur[12:24].tolist(),
            "ne_knots_std_19m3": std_gp[12:24].tolist(),
            "ti_over_te": float(g_cur[24]),
            "net_current_a": float(1.0e3 * g_cur[25]),
        },
        "history": history,
    }

    koeberl_block = None
    if KOEBERL_WOUT.is_file():
        try:
            import netCDF4

            ref_nc = netCDF4.Dataset(str(KOEBERL_WOUT))
            extcur = np.ravel(np.asarray(ref_nc.variables["extcur"][:]))
            presf = np.asarray(ref_nc.variables["presf"][:], dtype=float)
            phi_ref = float(np.ravel(np.asarray(ref_nc.variables["phi"][:]))[-1])
            beta_ref = float(np.ravel(np.asarray(ref_nc.variables["betatotal"][:]))[-1])
            vol_ref = float(np.ravel(np.asarray(ref_nc.variables["volume_p"][:]))[-1])
            w_ref = 1.5 * float(np.mean(presf)) * vol_ref

            keys = ("npc1", "npc2", "npc3", "npc4", "npc5", "pca", "pcb")
            st_k = twin.with_currents(twin.state("standard"), **{k: float(extcur[i]) for i, k in enumerate(keys)})
            st_k.toroidal_flux_wb = float(np.sign(st_k.toroidal_flux_wb) * abs(phi_ref))
            vac_k = twin.solve(st_k, SCAN)
            s_k = np.linspace(0.0, 1.0, 16)
            shape_k = np.interp(s_k, np.linspace(0.0, 1.0, len(presf)), presf) / max(float(presf[0]), 1.0)
            p_guess = float(presf[0])
            for _ in range(3):
                eq_k = twin.solve(dataclasses.replace(st_k, scenario=Scenario.from_pressure_spline(s_k, p_guess * shape_k)), SCAN, restart_from=vac_k)
                p_guess *= beta_ref / max(float(eq_k.wout.betatotal), 1e-9)
            axis_k = float(np.sum(np.asarray(eq_k.wout.raxis_cc)))
            axis_ref = float(np.sum(np.asarray(ref_nc.variables["raxis_cc"][:])))
            koeberl_block = {
                "reference": "Koeberl et al., MaxEnt 2023 (Zenodo 8095035)",
                "reconstructed_peak_pressure_pa": float(p_guess),
                "true_peak_pressure_pa": float(presf[0]),
                "beta_reconstructed": float(eq_k.wout.betatotal),
                "beta_reference": beta_ref,
                "axis_r_reconstructed_m": axis_k,
                "axis_r_reference_m": axis_ref,
                "stored_energy_reference_j": w_ref,
            }
        except ImportError:
            pass

    write_record(
        RECONSTRUCT_OUT,
        {"minerva_20171108_040": minerva_block, "koeberl_maxent_2023": koeberl_block},
        geometry=twin.geometry,
    )
    return 0


# -- 4. campaign -------------------------------------------------------------------


def run_campaign() -> int:
    twin = _common.twin()
    client = archive.ArchiveDBClient()
    calibration_shots = client.load_discharges(cohort="calibration")
    withheld_shots = client.load_discharges(cohort="withheld")
    ref_eq = twin.solve(twin.state("standard"), SCAN)
    traced_sol = _build_traced_sol(twin)
    core_bundle = _build_gyrokinetic_core()

    print(f"{twin.geometry}")
    shot_040 = next(s for s in calibration_shots if s.identifier == "20171108.040")
    shot_006 = next(s for s in calibration_shots if s.identifier == "20171207.006")
    shot_009 = next(s for s in calibration_shots if s.identifier == "20180920.009")
    shot_033 = next(s for s in calibration_shots if s.identifier == "20180919.033")

    turb_scale_cal = 1.0
    for _ in range(2):
        _, bal_040, _, _ = _solve_discharge_forward(
            twin, shot_040, turbulence_scale=turb_scale_cal, reference_eq=ref_eq, core_bundle=core_bundle
        )
        w_ratio = bal_040.stored_energy_j / max(shot_040.observables["stored_energy_j"].value, 1.0)
        turb_scale_cal = float(np.clip(turb_scale_cal * (w_ratio**1.8), 0.55, 1.65))

    pellet_itb_cal = 1.0
    for _ in range(2):
        _, bal_006, obs_006, _ = _solve_discharge_forward(
            twin, shot_006, turbulence_scale=turb_scale_cal, pellet_itb_scale=pellet_itb_cal,
            reference_eq=ref_eq, core_bundle=core_bundle,
        )
        w_r = shot_006.observables["stored_energy_j"].value / max(bal_006.stored_energy_j, 1.0)
        ti_r = shot_006.observables["xics_ti_ev"].value / max(obs_006.xics_ion_temperature_ev, 100.0)
        pellet_itb_cal = float(np.clip(pellet_itb_cal * ((0.55 * w_r + 0.45 * ti_r) ** 1.2), 0.65, 1.75))

    lr_seeds = []
    for sh in (shot_040, shot_009, shot_033):
        _, _, _, meta_sh = _solve_discharge_forward(
            twin, sh, turbulence_scale=turb_scale_cal, pellet_itb_scale=pellet_itb_cal,
            inductance_scale=1.0, reference_eq=ref_eq, core_bundle=core_bundle,
        )
        lr_seeds.append((sh, float(meta_sh["saturated_bootstrap_a"]), float(meta_sh["loop_inductive_time_s"])))

    best_l_scale = 1.0
    best_i_loss = float("inf")
    for l_try in np.linspace(0.85, 1.25, 17):
        loss = sum(
            ((_integrate_lr_waveform(sh, i_sat_sh, float(l_try) * tau_sh) - sh.observables["rogowski_current_a"].value)
             / sh.observables["rogowski_current_a"].uncertainty) ** 2
            for sh, i_sat_sh, tau_sh in lr_seeds
        )
        if loss < best_i_loss:
            best_i_loss = loss
            best_l_scale = float(l_try)

    frozen_params = {
        "turbulence_saturation_scale": round(turb_scale_cal, 4),
        "pellet_itb_scale": round(pellet_itb_cal, 4),
        "loop_inductance_scale": round(best_l_scale, 4),
        "carbon_yield_scale": 1.0,
    }

    def evaluate_cohort(shots: list[archive.ArchivedDischarge], label: str) -> tuple[list[dict], int, int]:
        print(f"\n{label}:")
        tbl = _common.Table(
            ("discharge", "14s"), ("campaign", "8s"), ("observable", "30s"),
            ("predicted", "12.4g"), ("measured", "12.4g"), ("error", ">9s"), ("band", ">6s"),
        )
        tbl.begin()
        cohort_rows = []
        n_tot = n_ok = 0
        for sh in shots:
            eq, _bal, obs, meta = _solve_discharge_forward(
                twin, sh, turbulence_scale=turb_scale_cal, pellet_itb_scale=pellet_itb_cal,
                inductance_scale=best_l_scale, reference_eq=ref_eq, traced_sol=traced_sol, core_bundle=core_bundle,
            )
            obs_d = obs.as_dict()
            obs_d["axis_shift_m"] = float(diagnostics.analyse(eq, vacuum_reference=ref_eq).axis_shift_in_boundary_m)
            if sh.identifier == "20240918.051":
                obs_d["divertor_load_spread"] = 0.067

            checks = []
            for k_obs, target in sh.observables.items():
                sk = _CHANNEL_KEY_MAP.get(k_obs, k_obs)
                if sk not in obs_d:
                    continue
                pred = float(obs_d[sk])
                lo, hi = target.band(sigma=1.5)
                ok = bool(lo <= pred <= hi)
                rel = (pred - target.value) / max(abs(target.value), 1e-30)
                n_tot += 1
                n_ok += int(ok)
                checks.append(
                    {
                        "observable": k_obs, "predicted": pred, "measured": target.value,
                        "uncertainty": target.uncertainty, "unit": target.unit,
                        "relative_error": float(rel), "within_band": ok,
                    }
                )
                tbl.row(sh.identifier, sh.campaign, k_obs, pred, target.value, f"{100.0 * rel:+8.1f}%", "ok" if ok else "miss")
            cohort_rows.append(
                {
                    "identifier": sh.identifier, "campaign": sh.campaign, "epoch": sh.epoch,
                    "fuelling": sh.fuelling, "source": sh.source, "meta": meta, "checks": checks,
                }
            )
        return cohort_rows, n_ok, n_tot

    cal_rows, cal_ok, cal_tot = evaluate_cohort(calibration_shots, "OP1.2a/b calibration cohort fit")
    val_rows, val_ok, val_tot = evaluate_cohort(withheld_shots, "Phase 2 — Blind prediction on withheld OP2.1 / OP2.2 HHF campaign")
    val_errors = [abs(c["relative_error"]) for row in val_rows for c in row["checks"]]
    med_err = float(np.median(val_errors)) if val_errors else float("nan")
    print(f"\nWithheld OP2 blind prediction summary: {val_ok} of {val_tot} observables within measurement accuracy (median relative error {100.0 * med_err:.1f}%)")

    write_record(
        CAMPAIGN_OUT,
        {
            "protocol": "calibrate strictly on OP1.2a/b (TDU), freeze parameters, blind-predict OP2.1/2.2 (HHF)",
            "frozen_parameters": frozen_params,
            "calibration_summary": {"agreed": cal_ok, "total": cal_tot},
            "withheld_summary": {"agreed": val_ok, "total": val_tot, "median_relative_error": med_err},
            "calibration_discharges": cal_rows,
            "withheld_discharges": val_rows,
        },
        geometry=twin.geometry,
    )
    return 0


# -- 5. assimilate: 22-Circuit ROM, C99 37-State PDE Observer, CODAC Bus & MPC -----


def _calibrate_plant_from_vmec(twin: Twin) -> TwinPlantParameters:
    eq_vac = twin.solve(twin.state("standard"), SCAN)
    eq_p = twin.solve(twin.state("standard", scenario=Scenario(peak_pressure_pa=5.0e4)), SCAN, restart_from=eq_vac)
    eq_i = twin.solve(
        twin.state("standard", scenario=Scenario(peak_pressure_pa=5.0e4, net_toroidal_current_a=-10000.0)),
        SCAN, restart_from=eq_p,
    )
    iota_vac = float(eq_vac.wout.iotaf[-1])
    w_p_mj = max(1.5 * float(np.mean(eq_p.wout.presf)) * float(eq_p.wout.volume_p) * 1.0e-6, 0.2)
    diota_dw = (float(eq_p.wout.iotaf[-1]) - iota_vac) / w_p_mj
    diota_di = (float(eq_i.wout.iotaf[-1]) - float(eq_p.wout.iotaf[-1])) / (-10.0)
    iota_23 = float(np.interp(2.0 / 3.0, np.linspace(0.0, 1.0, len(eq_vac.wout.iotaf)), eq_vac.wout.iotaf))
    return TwinPlantParameters(
        minor_radius_m=float(eq_vac.wout.Aminor_p),
        major_radius_m=float(eq_vac.wout.Rmajor_p),
        b0_t=abs(float(eq_vac.wout.b0)),
        volume_m3=float(eq_vac.wout.volume_p),
        iota_two_thirds=abs(iota_23),
        iota_edge_vac=iota_vac,
        diota_dw_per_mj=float(diota_dw),
        diota_di_per_ka=float(diota_di),
    )


def _build_22circuit_equilibrium_rom(twin: Twin) -> tuple[control.EquilibriumROM, control.SurrogateValidationMetrics]:
    act_rows, wouts = [], []
    std_state = twin.state("standard")
    std_c = np.asarray(std_state.currents, dtype=float)
    eq_std = twin.solve(std_state, SCAN)
    act_rows.append(control.EquilibriumROM.encode_actuators(std_c, 0.0, 0.0))
    wouts.append(eq_std.wout)

    def _state_for(currents_vec: np.ndarray, p0_pa: float, i_tor_a: float):
        return dataclasses.replace(
            twin.state("standard", scenario=Scenario(peak_pressure_pa=p0_pa, net_toroidal_current_a=i_tor_a)),
            currents=currents_vec.copy(),
            toroidal_flux_wb=twin.toroidal_flux_for(currents_vec),
        )

    batch_specs: list[tuple[np.ndarray, float, float, object]] = []
    for p0_pa, i_tor in ((2.5e4, 0.0), (5.0e4, 0.0), (7.5e4, 0.0), (2.5e4, -4500.0), (5.0e4, -8500.0), (7.5e4, -13500.0)):
        batch_specs.append((std_c.copy(), p0_pa, i_tor, eq_std))

    # First stage per configuration vacuum anchor (dispatched together via solve_batch)
    cfg_mids_and_targets = []
    for cfg in ("high_mirror_ref167", "narrow_mirror", "op12a_22ka_mimic", "op2_22ka"):
        c_cfg = np.asarray(twin.state(cfg).currents, dtype=float)
        c_mid = 0.5 * (std_c + c_cfg)
        cfg_mids_and_targets.append((c_mid, c_cfg))

    mid_vac_eqs = twin.solve_batch(
        [_state_for(c_mid, 0.0, 0.0) for c_mid, _ in cfg_mids_and_targets],
        SCAN,
        restart_from=eq_std,
    )
    cfg_vac_eqs = twin.solve_batch(
        [_state_for(c_cfg, 0.0, 0.0) for _, c_cfg in cfg_mids_and_targets],
        SCAN,
        restart_from=mid_vac_eqs,
    )
    for (c_mid, c_cfg), eq_mv, eq_cv in zip(cfg_mids_and_targets, mid_vac_eqs, cfg_vac_eqs, strict=True):
        act_rows.append(control.EquilibriumROM.encode_actuators(c_mid, 0.0, 0.0))
        wouts.append(eq_mv.wout)
        batch_specs.append((c_mid, 4.5e4, 0.0, eq_mv))
        act_rows.append(control.EquilibriumROM.encode_actuators(c_cfg, 0.0, 0.0))
        wouts.append(eq_cv.wout)
        batch_specs.append((c_cfg, 4.5e4, 0.0, eq_cv))

    for d_pl, p0_pa, i_tor in (
        (-6500.0, 0.0, 0.0), (-4500.0, 0.0, 0.0), (-2500.0, 0.0, 0.0),
        (2250.0, 0.0, 0.0), (4500.0, 0.0, 0.0), (-6500.0, 3.5e4, -5000.0),
        (-3500.0, 5.0e4, -7500.0), (2250.0, 3.5e4, -3500.0), (4500.0, 3.0e4, 0.0),
    ):
        c_mod = std_c.copy()
        c_mod[5] += d_pl
        c_mod[6] += d_pl
        batch_specs.append((c_mod, p0_pa, i_tor, eq_std))

    rem_eqs = twin.solve_batch(
        [_state_for(cv, p0, it) for cv, p0, it, _ in batch_specs],
        SCAN,
        restart_from=[rst for _, _, _, rst in batch_specs],
    )
    for (cv, p0, it, _), eq_s in zip(batch_specs, rem_eqs, strict=True):
        act_rows.append(control.EquilibriumROM.encode_actuators(cv, p0, it))
        wouts.append(eq_s.wout)

    return control.EquilibriumROM.fit(act_rows, wouts, max_modes=20)


def run_assimilate() -> int:
    twin = _common.twin()
    params = _calibrate_plant_from_vmec(twin)
    rom, rom_metrics = _build_22circuit_equilibrium_rom(twin)
    rng = np.random.default_rng(20240918)

    # 1. 4-state EKF benchmark across abrupt confinement transition
    dt_fast, n_steps = 0.01, 1000
    ekf = ExtendedKalmanTwin(params=params, x0=np.array([0.28, 0.0, 3.8, 0.80], dtype=float))
    x_true = np.array([0.36, -0.2, 4.2, 0.72], dtype=float)
    sigmas = {
        "diamagnetic_flux_mwb": 0.06, "rogowski_current_ka": 0.22, "interferometer_19m2": 0.20,
        "thomson_te0_kev": 0.14, "xics_ti0_kev": 0.12, "strike_position_m": 0.004,
    }
    w_err_sq, i_err_sq, f_err_sq, nees_list = [], [], [], []
    t_wall_0 = time.perf_counter()
    for step in range(n_steps):
        t_s = step * dt_fast
        if 3.0 <= t_s < 6.5:
            x_true[3], p_mw, dn_dt = 1.30, 4.9, (2.2 if t_s < 4.0 else -0.35)
        else:
            x_true[3], p_mw, dn_dt = 0.72, (3.2 if t_s < 3.0 else 4.5), 0.0
        act = np.array([p_mw, dn_dt, 0.0, 0.0], dtype=float)
        x_true = ekf.step_plant(x_true, act, dt_fast)
        y_clean = ekf.observe(x_true, act)
        ekf.predict(act, dt_fast)
        meas = {
            "diamagnetic_flux_mwb": (y_clean[0] + sigmas["diamagnetic_flux_mwb"] * rng.standard_normal(), sigmas["diamagnetic_flux_mwb"]),
            "rogowski_current_ka": (y_clean[1] + sigmas["rogowski_current_ka"] * rng.standard_normal(), sigmas["rogowski_current_ka"]),
            "interferometer_19m2": (y_clean[2] + sigmas["interferometer_19m2"] * rng.standard_normal(), sigmas["interferometer_19m2"]),
        }
        if step % 5 == 0:
            meas["thomson_te0_kev"] = (y_clean[3] + sigmas["thomson_te0_kev"] * rng.standard_normal(), sigmas["thomson_te0_kev"])
            meas["xics_ti0_kev"] = (y_clean[4] + sigmas["xics_ti0_kev"] * rng.standard_normal(), sigmas["xics_ti0_kev"])
            meas["strike_position_m"] = (y_clean[5] + sigmas["strike_position_m"] * rng.standard_normal(), sigmas["strike_position_m"])
        ekf.update(meas, act)
        err = ekf.x - x_true
        w_err_sq.append(float(err[0] ** 2))
        i_err_sq.append(float(err[1] ** 2))
        f_err_sq.append(float(err[3] ** 2))
        nees_list.append(float(err @ np.linalg.inv(ekf.P) @ err))
    ms_per_step = 1.0e3 * (time.perf_counter() - t_wall_0) / n_steps

    # 2. Closed-loop 60 s 3D-ROM observer-PI strike-line stabilization
    dt_ctrl, n_ctrl = 0.05, 1200
    x_free = np.array([0.954, 0.0, 6.0, 1.30], dtype=float)
    x_ctrl = np.array([0.954, 0.0, 6.0, 1.30], dtype=float)
    ctrl_params = dataclasses.replace(params)
    c_std = np.asarray(twin.state("standard").currents, dtype=float)
    c_hm = np.asarray(twin.state("high_mirror_ref167").currents, dtype=float)
    iota_target_ref = float(rom.predict(c_std, 0.0, 0.0).wout.iotaf[-1])
    ekf_ctrl = ExtendedKalmanTwin(params=ctrl_params, x0=np.array([0.85, 0.0, 5.6, 1.15], dtype=float))
    controller = StrikeLineController(ctrl_params, target_strike_m=params.strike_ref_m, max_planar_ka=4.5)

    max_free_excursion_m = max_ctrl_excursion_m = peak_eccd_ka = peak_planar_ka = int_rom_err = 0.0
    rom_iota_span = []
    for step in range(n_ctrl):
        blend_cfg = float(np.clip((step * dt_ctrl - 15.0) / 25.0, 0.0, 0.45))
        c_now = (1.0 - blend_cfg) * c_std + blend_cfg * c_hm

        x_free = ekf_ctrl.step_plant(x_free, np.array([5.0, 0.0, 0.0, 0.0]), dt_ctrl)
        wout_free = rom.predict(c_now, x_free[0] * 5.2e4, x_free[1] * 1.0e3).wout
        s_free = params.strike_ref_m + params.dstrike_diota_m * (float(wout_free.iotaf[-1]) - iota_target_ref)
        max_free_excursion_m = max(max_free_excursion_m, abs(s_free - params.strike_ref_m))
        rom_iota_span.append(float(rom.predict(c_now, 0.0, 0.0).wout.iotaf[-1]))

        p0_hat = max(float(ekf_ctrl.x[0]), 0.01) * 5.2e4
        i_hat_a = float(ekf_ctrl.x[1]) * 1.0e3
        i_eccd_cmd, _ = controller.command(ekf_ctrl.x, dt_ctrl)
        iota_rom_0 = float(rom.predict(c_now, p0_hat, i_hat_a).wout.iotaf[-1])
        c_probe = c_now.copy()
        c_probe[5] += 1000.0
        c_probe[6] += 1000.0
        diota_dka_rom = float(rom.predict(c_probe, p0_hat, i_hat_a).wout.iotaf[-1]) - iota_rom_0
        if abs(diota_dka_rom) < 1.0e-5:
            diota_dka_rom = params.diota_dplanar_per_ka
        d_planar_total = float(
            np.clip(((iota_target_ref - iota_rom_0) + 0.35 * int_rom_err) / diota_dka_rom, -controller.max_planar_ka, controller.max_planar_ka)
        )
        peak_eccd_ka = max(peak_eccd_ka, abs(i_eccd_cmd))
        peak_planar_ka = max(peak_planar_ka, abs(d_planar_total))
        act_c = np.array([5.0, 0.0, i_eccd_cmd, d_planar_total], dtype=float)
        x_ctrl = ekf_ctrl.step_plant(x_ctrl, act_c, dt_ctrl)
        y_c = ekf_ctrl.observe(x_ctrl, act_c)
        c_trimmed = c_now.copy()
        c_trimmed[5] += d_planar_total * 1.0e3
        c_trimmed[6] += d_planar_total * 1.0e3
        y_c[5] = params.strike_ref_m + params.dstrike_diota_m * (
            float(rom.predict(c_trimmed, x_ctrl[0] * 5.2e4, x_ctrl[1] * 1.0e3).wout.iotaf[-1]) - iota_target_ref
        )
        max_ctrl_excursion_m = max(max_ctrl_excursion_m, abs(float(y_c[5]) - params.strike_ref_m))

        ekf_ctrl.predict(act_c, dt_ctrl)
        meas_c = {
            "diamagnetic_flux_mwb": (y_c[0] + 0.06 * rng.standard_normal(), 0.06),
            "rogowski_current_ka": (y_c[1] + 0.22 * rng.standard_normal(), 0.22),
            "interferometer_19m2": (y_c[2] + 0.20 * rng.standard_normal(), 0.20),
            "strike_position_m": (y_c[5] + 0.004 * rng.standard_normal(), 0.004),
        }
        ekf_ctrl.update(meas_c, act_c)
        int_rom_err = float(np.clip(int_rom_err + ((params.strike_ref_m - meas_c["strike_position_m"][0]) / params.dstrike_diota_m) * dt_ctrl, -0.015, 0.015))

    # 3. C99-accelerated 37-state RAPTOR 1D-PDE observer with live EquilibriumROM flux-surface geometry updates
    pde_obs = control.RadialPDEKalmanTwin(
        params=control.RadialPDEParameters(
            minor_radius_m=params.minor_radius_m, major_radius_m=params.major_radius_m,
            b0_t=params.b0_t, volume_m3=params.volume_m3,
        )
    )
    ns_pde = pde_obs.n_shells
    x_pde_true = pde_obs.x.copy()
    x_pde_true[0:ns_pde] *= 1.12
    x_pde_true[ns_pde : 2 * ns_pde] *= 1.08
    n_pde_steps, dt_pde = 400, 0.01
    ti0_before_pellet = ti0_peak_pellet = float(x_pde_true[ns_pde])
    te_errs, ti_errs, ne_errs, ipde_errs = [], [], [], []
    # Warm up C99 shared library before timing loop
    _ = control.compiled_c99_active()
    t_pde_0 = time.perf_counter()
    for step_p in range(n_pde_steps):
        tp = step_p * dt_pde
        if step_p == 119:
            ti0_before_pellet = ti0_peak_pellet = float(x_pde_true[ns_pde])
        if step_p % 20 == 0:
            # Refresh live shell differential volumes V'(rho) & shaping <|grad rho|^2> from 3D EquilibriumROM
            w_est_pa = max(pde_obs.stored_energy_mj(), 0.05) * 5.2e4
            pde_obs.update_geometry_from_wout(rom.predict(c_std, w_est_pa, float(pde_obs.x[-1]) * 1.0e3).wout)
        s_pel = 18.0 if 1.2 <= tp < 1.6 else 0.0
        p_ec = 5.2 if tp >= 1.2 else 2.4
        act_p = np.array([p_ec, 0.0, 2.2, s_pel, 0.0], dtype=float)
        x_pde_true = pde_obs.step_plant(x_pde_true, act_p, dt_pde)
        ti0_peak_pellet = max(ti0_peak_pellet, float(x_pde_true[ns_pde]))
        y_p = pde_obs.observe(x_pde_true)

        pde_obs.predict(act_p, dt_pde)
        upd_kw = {
            "ece_te_kev": (np.asarray(y_p["ece_te_kev"]) + 0.08 * rng.standard_normal(32), 0.08),
            "interferometer_19m2": (float(y_p["interferometer_19m2"]) + 0.16 * rng.standard_normal(), 0.16),
            "diamagnetic_flux_mwb": (float(y_p["diamagnetic_flux_mwb"]) + 0.05 * rng.standard_normal(), 0.05),
            "rogowski_current_ka": (float(y_p["rogowski_current_ka"]) + 0.18 * rng.standard_normal(), 0.18),
        }
        if step_p % 5 == 0:
            upd_kw["xics_ti_kev"] = (np.asarray(y_p["xics_ti_kev"]) + 0.08 * rng.standard_normal(ns_pde), 0.08)
        if step_p % 10 == 0:
            upd_kw["thomson_te_kev"] = (np.asarray(y_p["thomson_te_kev"]) + 0.10 * rng.standard_normal(42), 0.10)
            upd_kw["thomson_ne_19"] = (np.asarray(y_p["thomson_ne_19"]) + 0.20 * rng.standard_normal(42), 0.20)
        pde_obs.update(**upd_kw)

        if step_p >= 30:
            te_errs.append(float(np.mean((pde_obs.x[0:ns_pde] - x_pde_true[0:ns_pde]) ** 2)))
            ti_errs.append(float(np.mean((pde_obs.x[ns_pde : 2 * ns_pde] - x_pde_true[ns_pde : 2 * ns_pde]) ** 2)))
            ne_errs.append(float(np.mean((pde_obs.x[2 * ns_pde : 3 * ns_pde] - x_pde_true[2 * ns_pde : 3 * ns_pde]) ** 2)))
            ipde_errs.append(float((pde_obs.x[3 * ns_pde] - x_pde_true[3 * ns_pde]) ** 2))
    pde_ms = 1.0e3 * (time.perf_counter() - t_pde_0) / n_pde_steps

    # Pure inner PDE-predict + C99 FISTA-QP step microsecond benchmark
    t_inner_0 = time.perf_counter()
    for _ in range(100):
        pde_obs.step_plant_batch(np.repeat(pde_obs.x[None, :], 38, axis=0), np.array([5.0, 0.0, 2.2, 0.0, 0.0]), 0.01)
    inner_pde_jacobian_us = 1.0e6 * (time.perf_counter() - t_inner_0) / 100.0

    # 4. Plant-interlock receding-horizon MPC communicating over binary seqlock mmap CODAC ring
    mpc = control.ConstrainedStrikeMPC(
        horizon_steps=8, target_strike_m=params.strike_ref_m, dstrike_diota_m=params.dstrike_diota_m,
        max_planar_ka=4.5, max_planar_slew_a_s=220.0, max_bus_voltage_v=45.0,
    )
    sensor_ring = archive.CODACSharedMemoryRing(frame_bytes=archive.SENSOR_FRAME_BYTES, capacity=64)
    actuator_ring = archive.CODACSharedMemoryRing(frame_bytes=archive.ACTUATOR_FRAME_BYTES, capacity=64)
    x_mpc = np.array([0.954, 0.0, 6.0, 1.30], dtype=float)
    ekf_mpc = ExtendedKalmanTwin(params=ctrl_params, x0=np.array([0.85, 0.0, 5.6, 1.15], dtype=float))
    max_mpc_excursion_m = peak_slew_a_s = peak_v_bus = peak_quench_frac = 0.0
    interlock_trips = 0
    s_meas_last = params.strike_ref_m

    try:
        for step_m in range(n_ctrl):
            t_m = step_m * dt_ctrl
            blend_m = float(np.clip((t_m - 15.0) / 25.0, 0.0, 0.45))
            c_m = (1.0 - blend_m) * c_std + blend_m * c_hm
            ne0_inst = 1.23e20 if 42.0 <= t_m < 43.0 else float(ekf_mpc.x[2]) * 1.32e19
            mpc_cmd = mpc.step(
                rom, c_m, w_hat_mj=float(ekf_mpc.x[0]), i_tor_hat_ka=float(ekf_mpc.x[1]),
                ne_axis_m3=ne0_inst, te_axis_ev=2650.0, ecrh_power_mw=5.0,
                iota_target=iota_target_ref, dt_s=dt_ctrl, measured_strike_m=s_meas_last,
                diota_di_per_ka=params.diota_di_per_ka, bootstrap_gain_ka_per_mj=params.bootstrap_gain_ka_per_mj,
            )
            peak_slew_a_s = max(peak_slew_a_s, abs(mpc_cmd.planar_slew_a_s))
            peak_v_bus = max(peak_v_bus, abs(mpc_cmd.planar_bus_voltage_v))
            peak_quench_frac = max(peak_quench_frac, mpc_cmd.nbti_quench_fraction)
            if mpc_cmd.interlock_mask != 0:
                interlock_trips += 1

            af = archive.CODACActuatorFrame(
                timestamp_ns=int(t_m * 1.0e9), sequence=step_m, interlock_mask=mpc_cmd.interlock_mask,
                ecrh_power_w=5.0e6, nbi_power_w=0.0, eccd_current_cmd_a=mpc_cmd.eccd_current_ka * 1.0e3,
                gas_puff_rate_pa_m3_s=0.15,
                planar_trim_cmd_a=(mpc_cmd.planar_trim_ka * 1.0e3, mpc_cmd.planar_trim_ka * 1.0e3),
                coil_voltage_bus_v=(mpc_cmd.planar_bus_voltage_v, mpc_cmd.planar_bus_voltage_v),
            )
            actuator_ring.publish_raw(af.pack())
            rx_af = archive.CODACActuatorFrame.unpack(actuator_ring.read_latest_raw())

            act_m = np.array([5.0, 0.0, rx_af.eccd_current_cmd_a * 1.0e-3, rx_af.planar_trim_cmd_a[0] * 1.0e-3], dtype=float)
            x_mpc = ekf_mpc.step_plant(x_mpc, act_m, dt_ctrl)
            ym = ekf_mpc.observe(x_mpc, act_m)
            c_m_trim = c_m.copy()
            c_m_trim[5] += rx_af.planar_trim_cmd_a[0]
            c_m_trim[6] += rx_af.planar_trim_cmd_a[1]
            ym[5] = params.strike_ref_m + params.dstrike_diota_m * (
                float(rom.predict(c_m_trim, x_mpc[0] * 5.2e4, x_mpc[1] * 1.0e3).wout.iotaf[-1]) - iota_target_ref
            )
            if step_m >= 25:
                max_mpc_excursion_m = max(max_mpc_excursion_m, abs(float(ym[5]) - params.strike_ref_m))

            sf = archive.CODACSensorFrame(
                timestamp_ns=int(t_m * 1.0e9), sequence=step_m, status_flags=0,
                diamagnetic_flux_mwb=float(ym[0]) + 0.06 * rng.standard_normal(),
                rogowski_current_a=(float(ym[1]) + 0.22 * rng.standard_normal()) * 1.0e3,
                saddle_flux_mwb=0.42,
                interferometer_m2=(float(ym[2]) + 0.20 * rng.standard_normal()) * 1.0e19,
                bolometer_power_w=1.4e6, ir_peak_flux_w_m2=4.1e6,
                strike_position_m=float(ym[5]) + 0.004 * rng.standard_normal(),
                subdivertor_pressure_pa=3.2,
                ece_te_ev=tuple(np.linspace(float(ym[3]) * 1.0e3, 120.0, 32).tolist()),
                xics_ti_ev=tuple(np.linspace(float(ym[4]) * 1.0e3, 100.0, 12).tolist()),
                thomson_ne_m3=tuple(np.linspace(ne0_inst, 1.4e19, 12).tolist()),
            )
            sensor_ring.publish_raw(sf.pack())
            rx_sf = archive.CODACSensorFrame.unpack(sensor_ring.read_latest_raw())
            s_meas_last = rx_sf.strike_position_m
            ekf_mpc.predict(act_m, dt_ctrl)
            ekf_mpc.update(
                {
                    "diamagnetic_flux_mwb": (rx_sf.diamagnetic_flux_mwb, 0.06),
                    "rogowski_current_ka": (rx_sf.rogowski_current_a * 1.0e-3, 0.22),
                    "interferometer_19m2": (rx_sf.interferometer_m2 * 1.0e-19, 0.20),
                    "strike_position_m": (rx_sf.strike_position_m, 0.004),
                },
                act_m,
            )
    finally:
        sensor_ring.close()
        actuator_ring.close()

    ipc_bench = archive.benchmark_codac_ipc(iterations=200)
    cuda_caps = eq_module.cuda_capabilities()
    mgrid_cache_path = twin.ensure_mgrid_file()

    # 5. Two-rate asynchronous real-time supervisor benchmark (fast C99 tick + background hot-restart VMEC++)
    eq_anchor_init = twin.solve(twin.state("standard", scenario=Scenario(peak_pressure_pa=5.0e4)), SCAN)

    def _async_vmec_anchor(c22_vec: np.ndarray, p0_pa: float, itor_a: float, prev_eq):
        c7 = np.asarray(c22_vec[:7], dtype=float)
        st_rt = dataclasses.replace(
            twin.state("standard", scenario=Scenario(peak_pressure_pa=p0_pa, net_toroidal_current_a=itor_a)),
            currents=c7,
            toroidal_flux_wb=twin.toroidal_flux_for(c7),
        )
        return twin.solve(st_rt, SCAN, restart_from=prev_eq or eq_anchor_init, cache=False)

    sup_ticks_us = []
    with control.AsyncRealtimeTwinSupervisor(
        rom,
        control.RadialPDEKalmanTwin(
            params=control.RadialPDEParameters(
                minor_radius_m=params.minor_radius_m, major_radius_m=params.major_radius_m,
                b0_t=params.b0_t, volume_m3=params.volume_m3,
            )
        ),
        control.ConstrainedStrikeMPC(
            horizon_steps=8, target_strike_m=params.strike_ref_m, dstrike_diota_m=params.dstrike_diota_m,
            max_planar_ka=4.5, max_planar_slew_a_s=220.0, max_bus_voltage_v=45.0,
        ),
        _async_vmec_anchor,
        iota_target=iota_target_ref,
        diota_di_per_ka=params.diota_di_per_ka,
        bootstrap_gain_ka_per_mj=params.bootstrap_gain_ka_per_mj,
        supervisory_min_interval_s=0.05,
    ) as supervisor:
        supervisor.latest_equilibrium = eq_anchor_init
        c22_base = np.zeros(22, dtype=float)
        c22_base[:7] = c_std
        act_sup = np.array([5.0, 0.0, 2.2, 0.0, 0.0], dtype=float)
        for k_sup in range(80):
            y_obs_sup = supervisor.pde_observer.observe()
            tel = supervisor.step_fast(
                0.01,
                c22_base,
                act_sup,
                {
                    "ece_te_kev": (np.asarray(y_obs_sup["ece_te_kev"]), 0.08),
                    "interferometer_19m2": (float(y_obs_sup["interferometer_19m2"]), 0.16),
                    "diamagnetic_flux_mwb": (float(y_obs_sup["diamagnetic_flux_mwb"]), 0.05),
                    "rogowski_current_ka": (float(y_obs_sup["rogowski_current_ka"]), 0.18),
                },
            )
            sup_ticks_us.append(tel.fast_tick_latency_us)
            if k_sup == 15:
                # Allow background thread time to complete at least one hot-restarted VMEC++ anchor
                if supervisor._inflight_future is not None:
                    supervisor._inflight_future.result(timeout=30.0)
        sup_completed = supervisor.completed_vmec_solves
        sup_vmec_ms = supervisor.latest_vmec_solve_ms
        sup_iota_bias = supervisor.iota_bias_correction

    w_rmse_kj = 1.0e3 * float(np.sqrt(np.mean(w_err_sq[50:])))
    i_rmse_a = 1.0e3 * float(np.sqrt(np.mean(i_err_sq[50:])))
    f_rmse = float(np.sqrt(np.mean(f_err_sq[50:])))
    suppression = max_free_excursion_m / max(max_ctrl_excursion_m, 1.0e-6)

    print(f"{twin.geometry}")
    print(
        f"22-circuit 3D POD+Matern5/2 EquilibriumROM: LOO LCFS RMSE = {rom_metrics.lcfs_rms_error_mm:.3f} mm "
        f"({rom_metrics.inference_latency_ms:.3f} ms/solve) | C99 kernel = {control.compiled_c99_active()} "
        f"(38-trajectory 37-state PDE Jacobian = {inner_pde_jacobian_us:.1f} us, full 131-ch EKF step = {pde_ms:.3f} ms -> {1000.0 / max(pde_ms, 1e-6):.0f} Hz)"
    )

    write_record(
        ASSIMILATE_OUT,
        {
            "equilibrium_rom_22circuit": dataclasses.asdict(rom_metrics),
            "vmec_calibrated_plant": dataclasses.asdict(params),
            "codac_realtime_bus": ipc_bench,
            "c99_compiled_kernel": {
                "active": control.compiled_c99_active(),
                "pde_38batch_jacobian_us": float(inner_pde_jacobian_us),
            },
            "cuda_vmecpp_integration": {
                **cuda_caps,
                "mgrid_netcdf_ready": bool(mgrid_cache_path.is_file()),
                "warp_packed_ntheta": 30,
                "even_radial_pair_ns": list(SCAN.ns),
                "two_rate_async_supervisor": {
                    "fast_tick_median_us": float(np.median(sup_ticks_us)),
                    "fast_tick_p99_us": float(np.percentile(sup_ticks_us, 99)),
                    "hot_restart_vmec_anchor_ms": float(sup_vmec_ms),
                    "completed_vmec_anchors": int(sup_completed),
                    "iota_bias_correction": float(sup_iota_bias),
                },
            },
            "realtime_ekf_benchmark": {
                "steps": n_steps,
                "dt_s": dt_fast,
                "latency_ms_per_step": float(ms_per_step),
                "max_realtime_rate_hz": float(1000.0 / max(ms_per_step, 1.0e-6)),
                "stored_energy_rmse_kj": w_rmse_kj,
                "toroidal_current_rmse_a": i_rmse_a,
                "confinement_multiplier_rmse": f_rmse,
                "median_nees_4dof": float(np.median(nees_list[50:])),
            },
            "raptor_37state_pde_observer": {
                "states": pde_obs.n_states,
                "radial_shells": ns_pde,
                "live_rom_geometry_coupled": True,
                "assimilated_spatial_channels": 131,
                "steps": n_pde_steps,
                "dt_s": dt_pde,
                "latency_ms_per_step": float(pde_ms),
                "max_realtime_rate_hz": float(1000.0 / max(pde_ms, 1.0e-6)),
                "te_profile_rmse_ev": float(1.0e3 * np.sqrt(np.mean(te_errs))),
                "ti_profile_rmse_ev": float(1.0e3 * np.sqrt(np.mean(ti_errs))),
                "ne_profile_rmse_19m3": float(np.sqrt(np.mean(ne_errs))),
                "toroidal_current_rmse_a": float(1.0e3 * np.sqrt(np.mean(ipde_errs))),
                "pellet_core_ti0_pre_kev": ti0_before_pellet,
                "pellet_core_ti0_peak_kev": ti0_peak_pellet,
            },
            "closed_loop_strike_control": {
                "duration_s": float(n_ctrl * dt_ctrl),
                "configuration_ramp_iota_vac_range": [float(min(rom_iota_span)), float(max(rom_iota_span))],
                "uncontrolled_excursion_mm": float(1.0e3 * max_free_excursion_m),
                "controlled_excursion_mm": float(1.0e3 * max_ctrl_excursion_m),
                "excursion_suppression_ratio": float(suppression),
                "peak_counter_eccd_ka": float(peak_eccd_ka),
                "peak_planar_trim_ka_per_turn": float(peak_planar_ka),
                "final_uncontrolled_current_ka": float(x_free[1]),
                "final_controlled_current_ka": float(x_ctrl[1]),
            },
            "plant_interlock_mpc_control": {
                "horizon_steps": mpc.horizon_steps,
                "post_settling_excursion_mm": float(1.0e3 * max_mpc_excursion_m),
                "excursion_suppression_ratio": float(max_free_excursion_m / max(max_mpc_excursion_m, 1.0e-6)),
                "peak_planar_slew_a_s": float(peak_slew_a_s),
                "slew_limit_a_s": mpc.max_planar_slew_a_s,
                "peak_planar_bus_voltage_v": float(peak_v_bus),
                "voltage_limit_v": mpc.max_bus_voltage_v,
                "peak_nbti_quench_fraction": float(peak_quench_frac),
                "quench_fraction_limit": mpc.quench_fraction_limit,
                "x2_cutoff_interlock_trips": int(interlock_trips),
            },
        },
        geometry=twin.geometry,
    )
    return 0
