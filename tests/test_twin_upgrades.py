"""Verification of native neoclassical solvers, monotone 2T transport, coupled L/R current
diffusion, 3D multi-tube SOL, Hamiltonian X2/O2 rays, synthetic diagnostics, and ArchiveDB/CoilsDB."""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest

from w7x_twin.hardware import coils as coil_geometry, walls
from w7x_twin.magnetics import fieldlines
from w7x_twin.mhd import synthetic_diagnostics
from w7x_twin.plasma import current, edge, kinetics, neoclassical, transport
from w7x_twin.records import archive

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_stellarator_wout(ns: int = 17, nfp: int = 5):
    """Analytic 3-mode helical+toroidal VMEC-like wout object requiring no external solver."""
    s_full = np.linspace(0.0, 1.0, ns)
    rho = np.sqrt(s_full)
    s_half = (np.arange(1, ns) - 0.5) / (ns - 1)
    rho_h = np.sqrt(s_half)

    # Modes: (0, 0), (1, 0), (0, 5), (1, 5)
    xm = np.array([0, 1, 0, 1], dtype=int)
    xn = np.array([0, 0, nfp, nfp], dtype=int)
    rmnc = np.zeros((4, ns))
    zmns = np.zeros((4, ns))
    rmnc[0, :] = 5.515
    rmnc[1, :] = 0.49 * rho
    rmnc[3, :] = 0.03 * rho
    zmns[1, :] = 0.49 * rho
    zmns[3, :] = -0.03 * rho

    bmnc = np.zeros((4, ns))
    bmnc[0, 1:] = 2.40
    bmnc[1, 1:] = -0.21 * rho_h
    bmnc[2, 1:] = 0.10 * (0.6 + 0.4 * s_half)
    bmnc[3, 1:] = -0.14 * rho_h

    iotaf = 0.855 + 0.098 * s_full
    iotas = np.zeros(ns)
    iotas[1:] = 0.855 + 0.098 * s_half
    bvco = np.zeros(ns)
    bvco[1:] = 13.8
    buco = np.zeros(ns)
    bsubumnc = np.zeros((4, ns))
    bsubvmnc = np.zeros((4, ns))
    bsubvmnc[0, 1:] = 13.8
    lmns = np.zeros((4, ns))
    phi = -2.20 * s_full
    vp = np.ones(ns) * (26.4 / (4.0 * np.pi**2))
    vp[0] = 0.0

    return types.SimpleNamespace(
        ns=ns,
        nfp=nfp,
        Rmajor_p=5.515,
        Aminor_p=0.49,
        volume_p=26.4,
        b0=2.40,
        iotaf=iotaf,
        iotas=iotas,
        bvco=bvco,
        buco=buco,
        xm=xm,
        xn=xn,
        xm_nyq=xm,
        xn_nyq=xn,
        rmnc=rmnc,
        zmns=zmns,
        lmns=lmns,
        bmnc=bmnc,
        bsubumnc=bsubumnc,
        bsubvmnc=bsubvmnc,
        phi=phi,
        vp=vp,
    )


def test_native_drift_kinetic_solver_is_positive_and_onsager_consistent():
    wout = _synthetic_stellarator_wout()
    out = types.SimpleNamespace(wout=wout)
    table = neoclassical.native_monoenergetic_coefficients(
        out,
        surface=0.25,
        collisionalities=(1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2),
        radial_fields=(0.0, 3.0e-4, 1.0e-3),
        mpol_zero=5,
        ntor_zero=5,
        mpol_er=4,
        ntor_er=4,
        n_xi_max=60,
    )
    assert np.all(table.d11 > 0.0)
    assert np.all(table.d33 > 0.0)
    assert np.all(table.d33 <= 1.01 * table.d33_spitzer)
    # Radial electric field suppresses the 1/nu D_11 plateau monotonically
    low_nu = np.isclose(table.collisionality, 1.0e-5)
    d11_er = table.d11[low_nu]
    er_vals = table.radial_field[low_nu]
    order = np.argsort(er_vals)
    assert d11_er[order][-1] < 0.6 * d11_er[order][0]

    rip = neoclassical.native_effective_ripple(out, s_grid=(0.10, 0.25, 0.65))
    assert len(rip.s) == 3
    assert np.all((rip.eps_eff > 1e-4) & (rip.eps_eff < 0.2))


def test_neoclassical_record_round_trip_and_tracked_standard_table(tmp_path):
    wout = _synthetic_stellarator_wout()
    out = types.SimpleNamespace(wout=wout)
    prof = neoclassical.native_monoenergetic_profile(
        out,
        surfaces=(0.15, 0.55),
        collisionalities=(1.0e-4, 1.0e-2),
        radial_fields=(0.0, 1.0e-3),
        mpol_zero=4,
        ntor_zero=4,
        mpol_er=3,
        ntor_er=3,
    )
    rip = neoclassical.native_effective_ripple(out, s_grid=(0.15, 0.55))
    rec_path = tmp_path / "neo.json"
    rec_path.write_text(
        json.dumps(
            {
                "effective_ripple": neoclassical.ripple_as_dict(rip),
                "monoenergetic": neoclassical.profile_as_dict(prof),
            }
        ),
        encoding="utf-8",
    )
    loaded_prof = neoclassical.load_radial_profile(verbose=False, path=rec_path)
    loaded_rip = neoclassical.load_ripple(path=rec_path)
    assert np.allclose(loaded_prof.surfaces, prof.surfaces)
    assert np.allclose(loaded_rip.eps_eff, rip.eps_eff)

    if neoclassical.STANDARD_RECORD.is_file():
        std_p = neoclassical.load_radial_profile(verbose=False)
        assert len(std_p) == 12


def test_solve_split_eliminates_one_over_nu_picard_limit_cycle():
    """Under a T^(7/2) neoclassical law and zero turbulence, undiscounted Picard oscillates
    between 350 keV and 100 eV; the monotone temperature-coupled shell solver converges."""
    wout = _synthetic_stellarator_wout(ns=25)
    out = types.SimpleNamespace(wout=wout)

    def steep_one_over_nu(s, te, ti, n):
        chi_e = 0.12 * (np.maximum(te, 50.0) / 2000.0) ** 3.5
        chi_i = 0.25 * (np.maximum(ti, 50.0) / 1500.0) ** 3.5
        return chi_e, chi_i

    zero_turb = lambda s, a_lt, a_ln, t_ev, n_val: 0.0
    sol = transport.solve_split(
        out,
        kinetics.HIGH_PERFORMANCE,
        transport.Heating(power_w=5.0e6),
        steep_one_over_nu,
        turbulent_local=zero_turb,
        chi_updates=30,
    )
    assert 1200.0 < float(sol.electron_temperature_ev[0]) < 8000.0
    assert sol.chi_neoclassical_m2_s is not None
    expected_chi0, _ = steep_one_over_nu(
        sol.s[:1],
        sol.electron_temperature_ev[:1],
        sol.ion_temperature_ev[:1],
        sol.density_m3[:1],
    )
    assert float(sol.chi_neoclassical_m2_s[0]) == pytest.approx(
        float(expected_chi0[0]), rel=2e-2
    )


def test_box_ladder_scales_lower_resolution_anchors_monotonically(tmp_path):
    pts = [
        # 4-rung ladder at a/L_T = 4.5 (x = 3.0): 400 -> 200 -> 100 -> 60
        {"torflux": 0.25, "gradient": 4.5, "density_gradient": 1.0, "mixing_length_sum": 3.0,
         "saturated_ion_heat_flux_gyrobohm": 400.0, "box": [24, 16], "seconds": 100.0,
         "nonlinear_saturation_state": "saturated"},
        {"torflux": 0.25, "gradient": 4.5, "density_gradient": 1.0, "mixing_length_sum": 3.0,
         "saturated_ion_heat_flux_gyrobohm": 200.0, "box": [48, 32], "seconds": 100.0,
         "nonlinear_saturation_state": "saturated"},
        {"torflux": 0.25, "gradient": 4.5, "density_gradient": 1.0, "mixing_length_sum": 3.0,
         "saturated_ion_heat_flux_gyrobohm": 100.0, "box": [72, 48], "seconds": 100.0,
         "nonlinear_saturation_state": "saturated"},
        {"torflux": 0.25, "gradient": 4.5, "density_gradient": 1.0, "mixing_length_sum": 3.0,
         "saturated_ion_heat_flux_gyrobohm": 60.0, "box": [96, 64], "seconds": 100.0,
         "nonlinear_saturation_state": "saturated"},
        # Mid-gradient anchor at 24x16 only (Q_raw = 200 > 60 without ladder scaling!)
        {"torflux": 0.25, "gradient": 3.0, "density_gradient": 1.0, "mixing_length_sum": 2.0,
         "saturated_ion_heat_flux_gyrobohm": 200.0, "box": [24, 16], "seconds": 100.0,
         "nonlinear_saturation_state": "saturated"},
        # Pellet density-gradient burst at 24x16 must not corrupt the fprim=1 curve
        {"torflux": 0.25, "gradient": 3.0, "density_gradient": 4.0, "mixing_length_sum": 1.5,
         "saturated_ion_heat_flux_gyrobohm": 999.0, "box": [24, 16], "seconds": 100.0,
         "nonlinear_saturation_state": "saturated"},
    ]
    rec = tmp_path / "mlc.json"
    rec.write_text(json.dumps({"points": pts}), encoding="utf-8")
    resp = transport.MixingLengthResponse.read(rec)
    q_mid = resp(0.25, 2.0)
    q_top = resp(0.25, 3.0)
    assert 0.0 < q_mid < q_top <= 60.0
    assert resp(0.25, 2.0, density_gradient=4.0) < q_mid


def test_external_loop_inductance_governs_free_boundary_current_rise():
    radius = np.linspace(1e-4, 0.49, 61)
    eta = np.full_like(radius, 3.5e-8)
    j_bs = 4.0e4 * (1.0 - (radius / 0.49) ** 2)
    tau_int = current.resistive_time(radius, eta)
    tau_loop = current.loop_inductive_time(radius, eta, major_radius_m=5.515)
    assert tau_loop > 5.0 * tau_int

    times = np.linspace(0.0, 8.0 * tau_loop, 320)
    fixed_v = current.evolve(radius, eta, j_bs, times)
    free_loop = current.evolve(radius, eta, j_bs, times, major_radius_m=5.515)
    # At t = 2 * tau_int, fixed-voltage is nearly saturated while free-loop is still rising
    t_early = 2.0 * tau_int
    i_fixed = float(np.interp(t_early, times, fixed_v.enclosed_current_a))
    i_free = float(np.interp(t_early, times, free_loop.enclosed_current_a))
    assert i_free < 0.5 * i_fixed
    # Both reach the exact same asymptotic bootstrap current
    assert free_loop.enclosed_current_a[-1] == pytest.approx(
        fixed_v.enclosed_current_a[-1], rel=2e-2
    )


def test_hamiltonian_o2_ray_propagates_above_x2_cutoff():
    assert transport.o_mode_cutoff_density_m3() == pytest.approx(
        2.0 * transport.cutoff_density_m3(), rel=1e-6
    )

    def b_field(pt):
        # Resonant 2.5007 T reached at x = 5.95 m when launched inward from x = 6.50 m
        r = max(float(pt[0]), 4.0)
        return np.array([0.0, 2.505 * 5.95 / r, 0.0])

    # Density 1.6e20 m^-3 sits above X2 cutoff (1.22e20) and below O2 cutoff (2.43e20)
    dense = lambda pt: 1.6e20
    hot = lambda pt: 3200.0
    launch = np.array([6.50, 0.0, 0.0])
    aim = np.array([-1.0, 0.22, 0.0])

    ray_x2 = transport.trace_cyclotron_ray(
        b_field, dense, launch, aim, mode=-1, temperature_at=hot
    )
    ray_o2 = transport.trace_cyclotron_ray(
        b_field, dense, launch, aim, mode=1, temperature_at=hot
    )
    assert not ray_x2.crossed
    assert ray_o2.crossed
    assert 0.25 < ray_o2.absorbed_fraction <= 1.0


def test_3d_sol_detaches_and_lifts_radiation_front_at_high_density():
    pfc_dir = ROOT / "data" / "pfc"
    if not pfc_dir.is_dir():
        pytest.skip("PFC component contours not fetched")
    elements = walls.load_components(pfc_dir)
    frame = walls.target_arc_frame(elements)
    target_idx = next(i for i, el in enumerate(elements) if el.name in frame)
    el = elements[target_idx]

    n_lines = 120
    rng = np.random.default_rng(7)
    cut_ids = rng.integers(0, len(el.phi), size=n_lines)
    pt_ids = rng.integers(2, el.r.shape[1] - 2, size=n_lines)
    strikes = fieldlines.Strikes(
        struck=np.ones(n_lines, dtype=bool),
        r=el.r[cut_ids, pt_ids],
        z=el.z[cut_ids, pt_ids],
        phi=el.phi[cut_ids],
        connection_length_m=np.linspace(60.0, 220.0, n_lines),
        start_r=6.20 + np.linspace(0.0, 0.07, n_lines),
        component=np.full(n_lines, target_idx, dtype=int),
        component_names=tuple(c.name for c in elements),
    )
    sines = np.full(n_lines, 0.045)

    low_n = edge.solve_3d_sol(
        strikes, elements, frame, 6.20, 1.0e19, 4.5e6, sines, carbon_edge_fraction=0.02
    )
    high_n = edge.solve_3d_sol(
        strikes, elements, frame, 6.20, 8.0e19, 4.5e6, sines, carbon_edge_fraction=0.025
    )
    assert high_n.peak_target_heat_flux_w_m2 < 0.35 * low_n.peak_target_heat_flux_w_m2
    assert high_n.detached_tube_fraction > low_n.detached_tube_fraction


def test_synthetic_diagnostics_and_archive_cohorts(tmp_path):
    wout = _synthetic_stellarator_wout(ns=25)
    eq = types.SimpleNamespace(wout=wout)
    bal = transport.solve(eq, kinetics.HIGH_PERFORMANCE, transport.Heating(power_w=5.0e6))
    obs = synthetic_diagnostics.forward_diagnostics(
        eq, bal, net_current_a=-6500.0, sol_radiated_w=0.6e6,
        peak_target_flux_w_m2=4.1e6, pulse_duration_s=480.0, epoch="hhf",
    )
    assert obs.diamagnetic_energy_j == pytest.approx(bal.stored_energy_j, rel=2e-2)
    assert obs.diamagnetic_flux_mwb < 0.0
    assert obs.interferometer_line_density_m2 > 2.0e19
    assert 550.0 < obs.divertor_surface_temperature_c < 750.0
    assert len(obs.thomson.electron_temperature_ev) == synthetic_diagnostics.THOMSON_CHANNELS

    client = archive.ArchiveDBClient()
    cal = client.load_discharges(cohort="calibration")
    val = client.load_discharges(cohort="withheld")
    assert len(cal) >= 4 and len(val) >= 4
    assert {d.epoch for d in cal} == {"tdu"}
    assert {d.epoch for d in val} == {"hhf"}

    vessel_part = ROOT / "data" / "vessel.part"
    coils_base = ROOT / "data" / "coils.w7x"
    if vessel_part.is_file() and coils_base.is_file():
        ves = walls.load_vessel(vessel_part)
        out_f = tmp_path / "coils.w7x_asbuilt"
        rep = coil_geometry.write_measured_or_asbuilt_coils_file(
            coils_base, out_f, ves
        )
        assert rep["main_coils"] == 70
        assert out_f.is_file()


def test_3d_shaping_metrics_and_coupled_global_modes():
    from w7x_twin.mhd import diagnostics

    wout = _synthetic_stellarator_wout(ns=25)
    shaping = diagnostics.surface_shaping_metrics(wout)
    assert len(shaping["grad_r2"]) == 25
    assert np.all(np.isfinite(shaping["grad_r2"]))
    assert np.all(shaping["grad_r2"] >= 0.5)

    s = np.linspace(0.0, 1.0, 25)
    p_zero = np.zeros_like(s)
    iota = 0.80 + 0.12 * s
    well = np.full_like(s, 0.02)
    coupled = diagnostics.global_modes(
        s, p_zero, iota, well, 0.49, 5.515, 2.5,
        shaping_grad_r2=shaping["grad_r2"],
        poloidal_coupling=np.full_like(s, 0.18),
    )
    assert coupled
    # Without pressure drive, the 3D sideband-coupled field-line bending operator stays positive
    assert all(m.eigenvalue > 0.0 and not m.unstable for m in coupled)
    assert any(m.sideband_fraction > 0.0 for m in coupled)

    j_cur = 1.5e5 * (1.0 - s) ** 2
    tear_1d = diagnostics.tearing_index(s, j_cur, iota, m=6, n=5, minor_radius_m=0.49)
    tear_3d = diagnostics.tearing_index(
        s, j_cur, iota, m=6, n=5, minor_radius_m=0.49,
        shaping_grad_r2=np.full_like(s, 1.6),
        ggj_d_r=np.full_like(s, 0.15),
    )
    assert np.isfinite(tear_1d.delta_prime_per_m)
    assert np.isfinite(tear_3d.delta_prime_per_m)
    assert tear_3d.shaping_metric_factor == pytest.approx(1.6)
    assert tear_3d.ggj_critical_delta_prime_per_m > 0.0


def test_live_coilsdb_and_archivedb_http_wire_protocols(tmp_path):
    """Verify live HTTP wire-protocol ingestion for both IPP CoilsDBRest and ArchiveDB."""
    import http.server
    import threading
    import urllib.parse
    from w7x_twin.hardware import machine

    coils_base = ROOT / "data" / "coils.w7x"
    vessel_part = ROOT / "data" / "vessel.part"
    if not (coils_base.is_file() and vessel_part.is_file()):
        pytest.skip("base coils/vessel data not present")

    ref_coils = machine.load_coils(coils_base)
    ves = walls.load_vessel(vessel_part)
    flat_main = [np.asarray(fil, dtype=float) for grp in ref_coils.filaments for fil in grp]
    trim_g = coil_geometry.trim_coils()
    ctrl_g = coil_geometry.control_coils(ves)

    coil_payloads: dict[int, dict] = {}
    for cid, poly in zip(coil_geometry.MAIN_COIL_IDS, flat_main, strict=True):
        coil_payloads[cid] = {
            "polylineFilament": {
                "vertices": {
                    "x1": poly[:, 0].tolist(),
                    "x2": poly[:, 1].tolist(),
                    "x3": poly[:, 2].tolist(),
                }
            }
        }
    for cid, grp in zip(coil_geometry.TRIM_COIL_IDS, trim_g, strict=True):
        poly = np.asarray(grp.filaments[0], dtype=float)
        coil_payloads[cid] = {
            "polylineFilament": {
                "vertices": {
                    "x1": poly[:, 0].tolist(),
                    "x2": poly[:, 1].tolist(),
                    "x3": poly[:, 2].tolist(),
                }
            }
        }
    for cid, grp in zip(coil_geometry.CONTROL_COIL_IDS, ctrl_g, strict=True):
        poly = np.asarray(grp.filaments[0], dtype=float)
        coil_payloads[cid] = {
            "polylineFilament": {
                "vertices": {
                    "x1": poly[:, 0].tolist(),
                    "x2": poly[:, 1].tolist(),
                    "x3": poly[:, 2].tolist(),
                }
            }
        }

    t0_ns = 1_700_000_000_000_000_000
    dims_ns = [t0_ns, t0_ns + 5_000_000_000, t0_ns + 10_000_000_000]
    stream_values = {
        archive.CODAC_STREAMS["ecrh_power_w"]: [0.0, 2.65e6, 2.65e6],
        archive.CODAC_STREAMS["nbi_power_w"]: [0.0, 0.0, 0.0],
        archive.CODAC_STREAMS["stored_energy_j"]: [0.0, 3.52e5, 3.55e5],
        archive.CODAC_STREAMS["interferometer_m2"]: [1.0e19, 3.84e19, 3.86e19],
        archive.CODAC_STREAMS["rogowski_current_a"]: [0.0, -5200.0, -6790.0],
        archive.CODAC_STREAMS["thomson_te0_ev"]: [500.0, 2460.0, 2475.0],
    }

    class _IPPWireHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: ANN001
            return

        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path.startswith("/CoilsDBRest/coil/") and path.endswith("/data"):
                cid = int(path.split("/")[3])
                if cid in coil_payloads:
                    body = json.dumps(coil_payloads[cid]).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
            if path == "/ArchiveDB/codac/W7X/programs.json":
                qs = urllib.parse.parse_qs(parsed.query)
                pid = qs.get("id", ["20171108.040"])[0]
                body = json.dumps(
                    {
                        "programs": [
                            {
                                "id": pid,
                                "from": t0_ns,
                                "upto": t0_ns + 10_000_000_000,
                                "evaluation_time_s": 9.0,
                                "campaign": "OP1.2a",
                                "epoch": "tdu",
                            }
                        ]
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            prefix = "/ArchiveDB/codac/W7X/"
            suffix = "/_signal.json"
            if path.startswith(prefix) and path.endswith(suffix):
                stream = path[len(prefix) : -len(suffix)]
                if stream in stream_values:
                    body = json.dumps(
                        {"dimensions": dims_ns, "values": stream_values[stream]}
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return
            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _IPPWireHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        coils_url = f"http://127.0.0.1:{port}/CoilsDBRest"
        archive_url = f"http://127.0.0.1:{port}/ArchiveDB/codac/W7X"

        out_coils = tmp_path / "coils.w7x_live"
        rep = coil_geometry.write_measured_or_asbuilt_coils_file(
            coils_base, out_coils, ves, base_url=coils_url
        )
        assert rep["source"] == "coilsdb_rest"
        assert rep["main_coils"] == 70
        assert out_coils.is_file()

        client = archive.ArchiveDBClient(base_url=archive_url)
        live_shot = client.fetch_discharge_live("20171108.040")
        assert live_shot.ecrh_at(9.0) == pytest.approx(2.65e6)
        assert live_shot.observables["stored_energy_j"].value == pytest.approx(3.544e5, rel=1e-3)
        assert live_shot.observables["thomson_te0_ev"].value == pytest.approx(2472.0, rel=1e-3)
    finally:
        server.shutdown()
        server.server_close()


def test_extended_kalman_twin_and_closed_loop_strike_controller():
    from w7x_twin.analyses import twin_ops

    params = twin_ops.TwinPlantParameters()
    ekf = twin_ops.ExtendedKalmanTwin(
        params=params,
        x0=np.array([0.30, 0.0, 4.0, 0.72], dtype=float),
    )
    x_true = np.array([0.42, -0.5, 4.5, 1.28], dtype=float)
    act = np.array([4.8, 0.0, 0.0, 0.0], dtype=float)
    rng = np.random.default_rng(42)
    for step in range(250):
        x_true = ekf.step_plant(x_true, act, 0.01)
        y = ekf.observe(x_true, act)
        ekf.predict(act, 0.01)
        meas = {
            "diamagnetic_flux_mwb": (y[0] + 0.04 * rng.standard_normal(), 0.04),
            "rogowski_current_ka": (y[1] + 0.15 * rng.standard_normal(), 0.15),
            "interferometer_19m2": (y[2] + 0.15 * rng.standard_normal(), 0.15),
        }
        if step % 5 == 0:
            meas["thomson_te0_kev"] = (y[3] + 0.10 * rng.standard_normal(), 0.10)
            meas["strike_position_m"] = (y[5] + 0.003 * rng.standard_normal(), 0.003)
        ekf.update(meas, act)

    eigvals = np.linalg.eigvalsh(ekf.P)
    assert np.all(eigvals > 0.0)
    assert abs(ekf.x[3] - 1.28) < 0.15
    assert abs(ekf.x[0] - x_true[0]) < 0.06

    # Closed-loop StrikeLineController suppresses strike-line migration > 20x
    ctrl = twin_ops.StrikeLineController(params, target_strike_m=params.strike_ref_m)
    xf = np.array([0.95, 0.0, 6.0, 1.30], dtype=float)
    xc = np.array([0.95, 0.0, 6.0, 1.30], dtype=float)
    ekf_c = twin_ops.ExtendedKalmanTwin(params=params, x0=xc.copy())
    max_free, max_ctrl = 0.0, 0.0
    for _ in range(400):
        af = np.array([5.0, 0.0, 0.0, 0.0], dtype=float)
        xf = ekf_c.step_plant(xf, af, 0.05)
        max_free = max(max_free, abs(float(ekf_c.observe(xf, af)[5]) - params.strike_ref_m))

        ie, dp = ctrl.command(ekf_c.x, 0.05)
        ac = np.array([5.0, 0.0, ie, dp], dtype=float)
        xc = ekf_c.step_plant(xc, ac, 0.05)
        yc = ekf_c.observe(xc, ac)
        max_ctrl = max(max_ctrl, abs(float(yc[5]) - params.strike_ref_m))
        ekf_c.predict(ac, 0.05)
        ekf_c.update(
            {
                "diamagnetic_flux_mwb": (yc[0], 0.05),
                "rogowski_current_ka": (yc[1], 0.20),
                "interferometer_19m2": (yc[2], 0.20),
                "strike_position_m": (yc[5], 0.004),
            },
            ac,
        )
    assert max_free > 0.08
    assert max_ctrl < 0.005
    assert max_free / max_ctrl > 20.0


def test_3d_timoshenko_coil_casing_fem_under_standard_and_high_iota_loads():
    from w7x_twin.hardware import machine

    coils_path = ROOT / "data" / "coils.w7x"
    if not coils_path.is_file():
        pytest.skip("coils.w7x not present")
    coils = machine.load_coils(coils_path)
    flat_fils = [np.asarray(fil, dtype=float) for grp in coils.filaments for fil in grp]
    curr_std = np.array(
        [12883.0 * float(coils.file_currents[c_i]) if c_i < 5 else 0.0
         for c_i, grp in enumerate(coils.filaments) for _ in grp],
        dtype=float,
    )
    curr_hi = np.array(
        [(12883.0 if c_i < 5 else -9790.0) * float(coils.file_currents[c_i])
         for c_i, grp in enumerate(coils.filaments) for _ in grp],
        dtype=float,
    )
    fem_std = coil_geometry.solve_coil_casing_fem(flat_fils, curr_std, 0, "npc1")
    fem_hi = coil_geometry.solve_coil_casing_fem(flat_fils, curr_hi, 0, "npc1")
    assert 5.0e-5 < fem_std.peak_deflection_m < 3.0e-3
    assert fem_std.strain_energy_j > 10.0
    assert fem_hi.out_of_plane_peak_m > 0.0
    assert np.allclose(fem_std.displaced[0], fem_std.displaced[-1])


def test_3d_fieldline_ballooning_and_pfirsch_schlueter_island_response():
    from w7x_twin.mhd import diagnostics as ballooning

    wout_vac = _synthetic_stellarator_wout(ns=25)
    wout_vac.presf = np.zeros(25, dtype=float)
    b_vac = ballooning.solve_3d_ballooning_surface(wout_vac, 0.50)
    assert b_vac.eigenvalue_norm <= 0.0
    assert not b_vac.unstable

    cas3d_vac = ballooning.solve_3d_global_mhd_eigenmodes(wout_vac, n_family=1)
    assert cas3d_vac.omega_sq_alfven > 0.0
    assert not cas3d_vac.unstable

    wout_hp = _synthetic_stellarator_wout(ns=25)
    wout_hp.presf = 1.8e5 * ((1.0 - np.linspace(0.0, 1.0, 25)) ** 2)
    b_hp = ballooning.solve_3d_ballooning_surface(wout_hp, 0.50)
    assert b_hp.eigenvalue_norm > b_vac.eigenvalue_norm

    isl = ballooning.self_consistent_island_width(
        wout_hp, m=5, n=5, superposition_width_m=0.060, bootstrap_j_a_m2=2.0e4
    )
    assert 0.01 < isl.self_consistent_width_m < 0.20
    assert np.isfinite(isl.pfirsch_schlueter_amplification)


def test_speed_coupled_fokker_planck_4d_sfincs_and_phi1_impurity_transport():
    wout = _synthetic_stellarator_wout(ns=17)
    out = types.SimpleNamespace(wout=wout)
    booz = neoclassical.boozer_surface(wout, 0.25)
    tbl = neoclassical.native_monoenergetic_coefficients(
        out, surface=0.25,
        collisionalities=(1.0e-5, 1.0e-4, 1.0e-3, 1.0e-2),
        radial_fields=(0.0, 3.0e-4, 1.0e-3),
        mpol_zero=4, ntor_zero=4, mpol_er=3, ntor_er=3, n_xi_max=40,
    )
    fp = neoclassical.solve_fokker_planck_surface(
        booz, tbl, density_m3=5.0e19, te_ev=2200.0, ti_ev=1400.0,
        dln_n=-1.2, dln_te=-4.5, dln_ti=-3.2, radial_field_v_m=0.0,
        carbon_fraction=0.018,
    )
    assert fp.superbanana_gradb_field_equiv_v_m > 10.0
    assert fp.phi1_rms_v > 0.0
    assert 0.0 < fp.e_phi1_over_te < 0.5
    assert np.isfinite(fp.j_bootstrap_fokker_planck_a_m2)
    assert np.isfinite(fp.carbon_flux_total_m2_s)

    dk4d = neoclassical.solve_4d_drift_kinetic_surface(
        booz, density_m3=5.0e19, temperature_ev=1800.0,
        dln_n=-1.4, dln_t=-3.5, radial_field_v_m=-12.0e3, species="ion",
    )
    assert dk4d.matrix_dimension > 200
    assert dk4d.effective_chi_4d_m2_s > 0.0
    assert np.isfinite(dk4d.j_parallel_4d_a_m2)


def test_multi_alpha_gyrokinetic_fluxtube_pinch_and_ray_eccd():
    wout = _synthetic_stellarator_wout(ns=17)
    booz_core = neoclassical.boozer_surface(wout, 0.25)
    flat_pt = transport.solve_local_itg_tem_point(
        booz_core, a_lti=2.8, a_lte=2.8, a_ln=0.2, te_over_ti=1.4
    )
    peaked_pt = transport.solve_local_itg_tem_point(
        booz_core, a_lti=2.8, a_lte=2.8, a_ln=3.2, te_over_ti=1.4
    )
    assert peaked_pt.qi_gyrobohm < flat_pt.qi_gyrobohm
    assert flat_pt.pinch_over_diffusivity_per_m < 0.0
    assert 0.2 <= flat_pt.helical_ribbon_factor <= 1.05
    assert 0.35 <= transport.multi_configuration_saturation_factor(wout) <= 2.80

    def b_field(pt):
        r = max(float(pt[0]), 4.0)
        return np.array([0.0, 2.505 * 5.95 / r, 0.0])

    ray = transport.trace_cyclotron_ray(
        b_field, lambda pt: 5.0e19, np.array([6.50, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]),
        mode=-1, temperature_at=lambda pt: 2800.0,
    )
    cd_co = transport.integrate_ray_eccd(
        ray, lambda pt: 0.05, wout, lambda pt: 5.0e19, lambda pt: 2800.0,
        power_w=2.0e6, launch_n_parallel=0.20,
    )
    cd_cnt = transport.integrate_ray_eccd(
        ray, lambda pt: 0.05, wout, lambda pt: 5.0e19, lambda pt: 2800.0,
        power_w=2.0e6, launch_n_parallel=-0.20,
    )
    assert cd_co.driven_current_a > 1000.0
    assert cd_cnt.driven_current_a == pytest.approx(-cd_co.driven_current_a, rel=1e-6)


def test_3d_island_mesh_sol_exb_field_reversal_and_h2_mar_mc_neutrals():
    sol_att = edge.solve_island_mesh_sol(1.2e19, 4.5e6, field_sense=1, mc_histories=800)
    sol_det = edge.solve_island_mesh_sol(8.0e19, 4.5e6, field_sense=1, mc_histories=800)
    sol_rev = edge.solve_island_mesh_sol(1.2e19, 4.5e6, field_sense=-1, mc_histories=800)
    assert sol_det.peak_target_heat_flux_w_m2 < 0.45 * sol_att.peak_target_heat_flux_w_m2
    assert sol_det.detached_fraction > sol_att.detached_fraction
    assert (sol_att.upper_to_lower_power_ratio - 1.0) * (sol_rev.upper_to_lower_power_ratio - 1.0) < 0.0
    assert 0.01 < sol_det.neutrals.baffle_pumped_fraction < 0.65
    assert sol_det.neutrals.molecular_dissociated_fraction >= 0.0
    assert sol_det.neutrals.mar_recombined_fraction > 0.0
    assert sol_det.neutrals.subdivertor_pressure_pa > 0.0


def test_22circuit_pod_equilibrium_rom_submillisecond_and_auxiliary_response():
    from w7x_twin.mhd import control

    rng = np.random.default_rng(123)
    acts, wouts = [], []
    for _ in range(14):
        c = np.zeros(22, dtype=float)
        c[:5] = 12883.0 * (1.0 + 0.05 * rng.standard_normal(5))
        c[5:7] = 3500.0 * rng.standard_normal(2)
        p0 = float(rng.uniform(0.0, 7.0e4))
        itor = float(rng.uniform(-1.2e4, 4.0e3))
        w = _synthetic_stellarator_wout(ns=17)
        d_iota = -0.0085 * (0.5 * (c[5] + c[6]) / 1000.0) - 0.0021 * (itor / 1000.0)
        w.iotaf = w.iotaf + d_iota
        w.rmnc = w.rmnc.copy()
        w.rmnc[0, :] += 0.028 * (p0 / 5.0e4) * (1.0 - np.linspace(0.0, 1.0, 17))
        w.presf = p0 * ((1.0 - np.linspace(0.0, 1.0, 17)) ** 2)
        w.betatotal = 0.01 * (p0 / 5.0e4)
        w.ctor = itor
        acts.append(control.EquilibriumROM.encode_actuators(c, p0, itor))
        wouts.append(w)

    rom, metrics = control.EquilibriumROM.fit(acts, wouts, max_modes=8)
    assert metrics.lcfs_rms_error_mm < 1.0
    assert metrics.iota_edge_rms_error < 1.0e-3
    assert metrics.inference_latency_ms < 5.0
    c_aux = np.array([12883.0] * 5 + [-4000.0, -4000.0] + [120.0, -60.0, -100.0, -60.0, 100.0] + [400.0, -400.0] * 5)
    pred = rom.predict(c_aux, 4.0e4, -8000.0)
    assert pred.wout.iotaf[-1] > 0.97
    assert pred.wout.b_res_11 > 0.0 and pred.wout.b_res_22 > 0.0


def test_hhf_divertor_swirl_tube_thermohydraulics_and_chf_interlock():
    nom = walls.solve_divertor_hydraulics(
        peak_heat_flux_w_m2=4.1e6, total_divertor_power_w=2.4e6
    )
    assert nom.calorimetry_power_mw == pytest.approx(2.4, rel=1.0e-4)
    assert 120.0 < nom.cfc_surface_peak_c < 900.0
    assert nom.cucrzr_interface_peak_c < 450.0
    assert nom.chf_safety_margin > 3.0
    assert nom.pressure_drop_mpa > 0.05
    assert not nom.interlock_tripped

    overload = walls.solve_divertor_hydraulics(
        peak_heat_flux_w_m2=24.0e6, total_divertor_power_w=9.5e6
    )
    assert overload.boiling_regime == "subcooled_nucleate_boiling"
    assert overload.wall_superheat_c > 0.0
    assert overload.interlock_tripped


def test_coil_casing_3d_solid_hex8_stress_contact_hysteresis_and_er_diffusion():
    from w7x_twin.hardware import machine

    r_m = np.linspace(0.04, 0.49, 16)
    e_loc = np.where(r_m < 0.18, 0.0, -36.0e3 * np.exp(-(((r_m - 0.30) / 0.12) ** 2)))
    e_diff = neoclassical.diffuse_ambipolar_field_profile(r_m, e_loc, smoothing_length_m=0.14)
    assert e_diff[0] < -8.0e3
    assert float(np.min(e_diff)) >= float(np.min(e_loc)) - 1.0

    coils_path = ROOT / "data" / "coils.w7x"
    if not coils_path.is_file():
        pytest.skip("coils.w7x not present")
    coils = machine.load_coils(coils_path)
    flat_fils = [np.asarray(fil, dtype=float) for grp in coils.filaments for fil in grp]
    curr_std = np.array(
        [12883.0 * float(coils.file_currents[c_i]) if c_i < 5 else 0.0
         for c_i, grp in enumerate(coils.filaments) for _ in grp],
        dtype=float,
    )
    hyst_low_preload = coil_geometry.solve_coil_casing_contact_hysteresis(
        flat_fils, curr_std, 0, "npc1", overload_factor=1.20, pad_preload_n=4.0e4
    )
    hyst_high_preload = coil_geometry.solve_coil_casing_contact_hysteresis(
        flat_fils, curr_std, 0, "npc1", overload_factor=1.20, pad_preload_n=5.0e6
    )
    assert hyst_low_preload.total_pads >= 4
    assert hyst_low_preload.slipped_pads_at_peak >= hyst_high_preload.slipped_pads_at_peak
    assert hyst_low_preload.frictional_dissipation_j >= hyst_high_preload.frictional_dissipation_j >= 0.0

    solid = coil_geometry.solve_coil_casing_solid_3d(flat_fils, curr_std, 0, "npc1", n_arc=16)
    assert solid.hex8_elements == 128
    assert 5.0 < max(solid.casing_von_mises_peak_mpa, solid.flange_von_mises_peak_mpa) < 750.0
    assert solid.yield_safety_factor > 1.0


def test_codac_binary_udp_mmap_ring_and_discharge_time_traces(tmp_path):
    shots = archive.ArchiveDBClient().load_discharges()
    tr = shots[0].synthesize_time_traces(samples=61)
    assert len(tr["time_s"]) == 61 and float(np.max(tr["stored_energy_j"])) > 1.0e5

    sf = archive.CODACSensorFrame(
        timestamp_ns=123456789,
        sequence=7,
        status_flags=0,
        diamagnetic_flux_mwb=-9.8,
        rogowski_current_a=-6400.0,
        saddle_flux_mwb=0.41,
        interferometer_m2=7.5e19,
        bolometer_power_w=1.5e6,
        ir_peak_flux_w_m2=4.2e6,
        strike_position_m=0.801,
        subdivertor_pressure_pa=3.8,
        ece_te_ev=tuple(np.linspace(3100.0, 110.0, 32).tolist()),
        xics_ti_ev=tuple(np.linspace(2300.0, 100.0, 12).tolist()),
        thomson_ne_m3=tuple(np.linspace(8.2e19, 1.4e19, 12).tolist()),
    )
    raw = bytearray(sf.pack())
    assert len(raw) == archive.SENSOR_FRAME_BYTES
    assert archive.CODACSensorFrame.unpack(raw) == sf
    raw[32] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        archive.CODACSensorFrame.unpack(raw)

    ring_file = tmp_path / "codac_ipc.ring"
    writer = archive.CODACSharedMemoryRing(backing_path=ring_file, create=True)
    reader = archive.CODACSharedMemoryRing(backing_path=ring_file, create=False)
    try:
        writer.publish_raw(sf.pack())
        got = reader.read_latest_raw()
        assert got is not None
        assert archive.CODACSensorFrame.unpack(got).rogowski_current_a == pytest.approx(-6400.0)
    finally:
        reader.close()
        writer.close()

    bench = archive.benchmark_codac_ipc(iterations=40)
    assert bench["sequence_gaps"] == 0
    assert bench["mmap_median_us"] < 500.0
    assert bench["udp_roundtrip_median_us"] < 5000.0


def test_11_system_3d_synthetic_diagnostics_ece_sxr_and_manometers():
    wout = _synthetic_stellarator_wout(ns=25)
    eq = types.SimpleNamespace(wout=wout)
    bal = transport.solve(eq, kinetics.HIGH_PERFORMANCE, transport.Heating(power_w=5.0e6))
    obs = synthetic_diagnostics.forward_diagnostics(
        eq, bal, net_current_a=-6500.0, sol_radiated_w=0.9e6,
        peak_target_flux_w_m2=4.1e6, pulse_duration_s=120.0, epoch="hhf",
    )
    assert obs.ece is not None and len(obs.ece.frequencies_ghz) == 32
    assert float(np.max(obs.ece.radiation_temperature_ev)) > 1500.0
    assert obs.ece.cutoff_blackout_channels == 0
    assert obs.sxr is not None and len(obs.sxr.chord_brightness_w_m2) == 360
    assert obs.sxr.peak_emissivity_w_m3 > 10.0
    assert 5.2 < obs.sxr.centroid_r_m < 5.9
    assert obs.manometers is not None and 35.0 <= obs.manometers.compression_ratio <= 185.0
    assert obs.divertor_chf_margin > 2.0
    assert obs.calorimetry_power_mw > 1.0

    dense_ne = np.full_like(bal.s, 1.55e20)
    ece_cut = synthetic_diagnostics.ece_radiometer_32ch(
        wout, bal.s, dense_ne, bal.electron_temperature_ev
    )
    assert ece_cut.cutoff_blackout_channels > 10


def test_37state_raptor_radial_pde_kalman_observer_live_geometry_and_pellet():
    from w7x_twin.mhd import control

    obs_kf = control.RadialPDEKalmanTwin()
    obs_kf.update_geometry_from_wout(_synthetic_stellarator_wout(ns=25))
    assert obs_kf.n_states == 37
    n = obs_kf.n_shells

    # If C99 kernel is active (Linux/WSL), verify bit-close equivalence with pure-NumPy step
    if control.compiled_c99_active():
        obs_py = control.RadialPDEKalmanTwin(use_c99_kernel=False)
        obs_py.update_geometry_from_wout(_synthetic_stellarator_wout(ns=25))
        s_c = obs_kf.step_plant(obs_kf.x, np.array([4.5, 0.0, 2.0, 8.0, 0.0]), 0.01)
        s_p = obs_py.step_plant(obs_py.x, np.array([4.5, 0.0, 2.0, 8.0, 0.0]), 0.01)
        assert np.allclose(s_c, s_p, rtol=2.0e-2, atol=2.0e-2)

    x_true = obs_kf.x.copy()
    x_true[0:n] *= 1.15
    x_true[n : 2 * n] *= 1.10
    rng = np.random.default_rng(20171207)

    ti0_pre = float(x_true[n])
    for step in range(110):
        if step == 24:
            ti0_pre = float(x_true[n])
        s_pel = 18.0 if 25 <= step < 55 else 0.0
        p_ecrh = 2.4 if step < 25 else 5.2
        act = np.array([p_ecrh, 0.0, 2.2, s_pel, 0.0], dtype=float)
        x_true = obs_kf.step_plant(x_true, act, 0.01)
        y_true = obs_kf.observe(x_true)

        obs_kf.predict(act, 0.01)
        kw = {
            "ece_te_kev": (np.asarray(y_true["ece_te_kev"]) + 0.08 * rng.standard_normal(32), 0.08),
            "interferometer_19m2": (float(y_true["interferometer_19m2"]) + 0.15 * rng.standard_normal(), 0.15),
            "diamagnetic_flux_mwb": (float(y_true["diamagnetic_flux_mwb"]) + 0.05 * rng.standard_normal(), 0.05),
            "rogowski_current_ka": (float(y_true["rogowski_current_ka"]) + 0.15 * rng.standard_normal(), 0.15),
        }
        if step % 5 == 0:
            kw["xics_ti_kev"] = (np.asarray(y_true["xics_ti_kev"]) + 0.08 * rng.standard_normal(n), 0.08)
        if step % 10 == 0:
            kw["thomson_te_kev"] = (np.asarray(y_true["thomson_te_kev"]) + 0.10 * rng.standard_normal(42), 0.10)
            kw["thomson_ne_19"] = (np.asarray(y_true["thomson_ne_19"]) + 0.20 * rng.standard_normal(42), 0.20)
        obs_kf.update(**kw)

    assert float(x_true[n]) > ti0_pre + 0.35
    assert np.all(np.linalg.eigvalsh(obs_kf.P) > 0.0)
    assert float(np.sqrt(np.mean((obs_kf.x[0:n] - x_true[0:n]) ** 2))) < 0.12
    assert float(np.sqrt(np.mean((obs_kf.x[n : 2 * n] - x_true[n : 2 * n]) ** 2))) < 0.12
    assert float(np.sqrt(np.mean((obs_kf.x[2 * n : 3 * n] - x_true[2 * n : 3 * n]) ** 2))) < 0.25


def test_constrained_strike_mpc_plant_interlocks_and_nbti_quench_margin():
    from w7x_twin.mhd import control

    ic_low_b = control.nbti_cicc_critical_current_a(5.0, 3.4)
    ic_high_b = control.nbti_cicc_critical_current_a(7.0, 3.4)
    assert ic_low_b > ic_high_b > 1.0e4

    rng = np.random.default_rng(99)
    acts, wouts = [], []
    for _ in range(14):
        c = np.array([12883.0] * 5 + [0.0] * 17, dtype=float)
        c[5:7] = rng.uniform(-4500.0, 4500.0)
        p0 = float(rng.uniform(0.0, 6.0e4))
        itor = float(rng.uniform(-1.0e4, 2.0e3))
        w = _synthetic_stellarator_wout(ns=17)
        w.iotaf = w.iotaf - 0.0086 * (c[5] / 1000.0) - 0.0021 * (itor / 1000.0)
        acts.append(control.EquilibriumROM.encode_actuators(c, p0, itor))
        wouts.append(w)
    rom, _ = control.EquilibriumROM.fit(acts, wouts, max_modes=6)

    mpc = control.ConstrainedStrikeMPC(
        max_planar_slew_a_s=180.0, max_bus_voltage_v=30.0, planar_inductance_h=0.20
    )
    base_c = np.array([12883.0] * 5 + [0.0] * 17, dtype=float)
    cmd = mpc.step(
        rom, base_c, w_hat_mj=0.85, i_tor_hat_ka=-8.0, ne_axis_m3=6.5e19,
        te_axis_ev=2600.0, ecrh_power_mw=5.0, iota_target=0.953, dt_s=0.05,
    )
    assert abs(cmd.planar_slew_a_s) <= 150.0 + 1.0e-6
    assert abs(cmd.planar_bus_voltage_v) <= 30.0 + 1.0e-3
    assert cmd.nbti_quench_fraction < 0.85

    cmd_cut = mpc.step(
        rom, base_c, w_hat_mj=0.95, i_tor_hat_ka=-5.0, ne_axis_m3=1.25e20,
        te_axis_ev=2200.0, ecrh_power_mw=5.0, iota_target=0.953, dt_s=0.05,
    )
    assert cmd_cut.interlock_mask & archive.INTERLOCK_X2_CUTOFF
    assert cmd_cut.interlock_mask & archive.INTERLOCK_SNIFFER_STRAY_RAD
    assert cmd_cut.eccd_current_ka == 0.0


def test_cad_constrained_pnp_multiview_triangulation_and_photogrammetric_bake():
    from w7x_twin.hardware import cad

    # 10 synthetic 3D W7-X port/tile CAD fiducials around Module-1 bean/intermediate sector
    rng = np.random.default_rng(77)
    fid_3d = np.column_stack(
        [
            rng.uniform(5.2, 6.3, 12),
            rng.uniform(-0.8, 0.8, 12),
            rng.uniform(-0.6, 0.6, 12),
        ]
    )
    K = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=float)

    # Two overlapping camera viewpoints inside the torus hall / port alcove
    def _look_at_pose(cam_xyz: np.ndarray, tgt_xyz: np.ndarray) -> cad.CameraPose:
        fwd = tgt_xyz - cam_xyz
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.vstack([right, down, fwd])
        t = -(R @ cam_xyz)
        return cad.CameraPose(R, t, K, 0.0)

    true_p1 = _look_at_pose(np.array([8.5, -1.4, 0.4]), np.array([5.7, 0.0, 0.0]))
    true_p2 = _look_at_pose(np.array([8.3, 1.5, -0.3]), np.array([5.7, 0.0, 0.0]))

    uv1, _ = cad.project_points_3d(fid_3d, true_p1)
    uv2, _ = cad.project_points_3d(fid_3d, true_p2)

    est_p1 = cad.solve_pnp_dlt_gauss_newton(fid_3d, uv1, K)
    est_p2 = cad.solve_pnp_dlt_gauss_newton(fid_3d, uv2, K)
    assert est_p1.reprojection_rmse_px < 1.0e-3
    assert est_p2.reprojection_rmse_px < 1.0e-3
    assert np.allclose(est_p1.camera_center_world_m, np.array([8.5, -1.4, 0.4]), atol=1.0e-4)

    # Multi-view triangulation of non-CAD hall equipment tracks
    hall_pts_true = np.array([[6.8, -0.2, 0.25], [7.1, 0.35, -0.15], [6.5, 0.1, 0.05]])
    t1, _ = cad.project_points_3d(hall_pts_true, est_p1)
    t2, _ = cad.project_points_3d(hall_pts_true, est_p2)
    tri_pts, tri_rmse = cad.triangulate_multiview_tracks([est_p1, est_p2], np.stack([t1, t2], axis=0))
    assert np.all(tri_rmse < 1.0e-2)
    assert np.max(np.linalg.norm(tri_pts - hall_pts_true, axis=1)) < 1.0e-4

    # Projective multi-view texture + Shape-from-Shading normal-relief bake
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, 720), np.linspace(0.0, 1.0, 1280), indexing="ij")
    tile_img = np.stack(
        [
            0.35 + 0.20 * np.sin(40.0 * xx) * np.cos(40.0 * yy),
            0.38 + 0.18 * np.sin(40.0 * xx),
            0.42 * np.ones_like(xx),
        ],
        axis=-1,
    )
    normals = np.tile(np.array([[1.0, 0.0, 0.0]]), (len(fid_3d), 1))
    baked = cad.projective_photogrammetric_bake(fid_3d, normals, [(est_p1, tile_img), (est_p2, tile_img)])
    assert np.all(baked.coverage_mask)
    assert baked.mean_views_per_vertex >= 1.5
    assert np.allclose(np.linalg.norm(baked.tangent_normals, axis=1), 1.0, atol=1.0e-6)


def test_mgrid_netcdf_export_and_cuda_run_batch_bridge(tmp_path, monkeypatch):
    import sys
    import types
    from scipy.io import netcdf_file
    from w7x_twin.magnetics import field
    from w7x_twin.mhd import equilibrium as eq_mod

    params = types.SimpleNamespace(
        number_of_field_periods=5,
        number_of_r_grid_points=5,
        number_of_z_grid_points=4,
        number_of_phi_grid_points=3,
        r_grid_minimum=4.5,
        r_grid_maximum=6.5,
        z_grid_minimum=-1.1,
        z_grid_maximum=1.1,
    )
    rng = np.random.default_rng(1119)
    n_pts = 3 * 4 * 5
    fake_table = types.SimpleNamespace(
        parameters=params,
        b_r=rng.normal(size=(2, n_pts)),
        b_p=rng.normal(size=(2, n_pts)),
        b_z=rng.normal(size=(2, n_pts)),
    )
    nc_path = field.write_mgrid_netcdf(fake_table, tmp_path / "mgrid_test.nc", circuit_keys=("npc1", "pca"))
    assert nc_path.read_bytes()[:4] == b"CDF\x01"
    with netcdf_file(str(nc_path), "r", mmap=False) as ds:
        assert int(ds.variables["nfp"][()]) == 5
        assert int(ds.variables["ir"][()]) == 5
        assert int(ds.variables["jz"][()]) == 4
        assert int(ds.variables["kp"][()]) == 3
        assert int(ds.variables["nextcur"][()]) == 2
        assert bytes(ds.variables["mgrid_mode"][:]).startswith(b"R")
        assert np.allclose(ds.variables["br_001"][:], fake_table.b_r[0].reshape(3, 4, 5))
        assert np.allclose(ds.variables["bz_002"][:], fake_table.b_z[1].reshape(3, 4, 5))

    # Verify seed_input_from_wout and Twin.solve_batch CUDA run_batch dispatch with ntheta=30
    w_ref = _synthetic_stellarator_wout(ns=17)
    dummy_input = types.SimpleNamespace(
        mpol=7, ntor=6, nfp=5, ntheta=0, nzeta=36,
        rbc=np.zeros((7, 13)), zbs=np.zeros((7, 13)),
        rbs=None, zbc=None,
        raxis_c=np.zeros(7), zaxis_s=np.zeros(7),
        raxis_s=None, zaxis_c=None,
        extcur=np.zeros(2), phiedge=1.74, lfreeb=True, free_boundary_method="nestor",
        gamma=0.0, pmass_type="power_series", am=np.array([1.0, -1.0]), pres_scale=0.0,
        am_aux_s=np.zeros(1), am_aux_f=np.zeros(1),
        ncurr=1, curtor=0.0, pcurr_type="power_series", ac=np.array([1.0]),
        ac_aux_s=np.zeros(1), ac_aux_f=np.zeros(1),
        ns_array=np.array([25, 51], dtype=np.int32),
        ftol_array=np.array([1e-8, 1e-11]),
        niter_array=np.array([8000, 8000], dtype=np.int32),
        mgrid_file="NONE",
    )
    seeded = eq_mod.seed_input_from_wout(dummy_input, w_ref)
    assert seeded.raxis_c[0] == pytest.approx(float(w_ref.rmnc[0, 0]))
    assert np.any(np.abs(seeded.rbc) > 0.1)
    assert np.any(np.abs(seeded.zbs) > 0.1)

    recorded_batches = []

    def _fake_run_batch(inputs, *, distinct=True, verbose=False):
        recorded_batches.append((inputs, distinct))
        return [types.SimpleNamespace(wout=w_ref, input=inp) for inp in inputs]

    fake_vmecpp = types.SimpleNamespace(
        has_cuda=lambda: True,
        run_batch=_fake_run_batch,
        FreeBoundaryMethod=types.SimpleNamespace(NESTOR="nestor"),
        run=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CPU run() should not be called")),
    )
    monkeypatch.setitem(sys.modules, "vmecpp", fake_vmecpp)
    assert eq_mod.cuda_capabilities()["cuda_batch"] is True

    # Build lightweight Twin shell without touching disk coils
    shell = object.__new__(eq_mod.Twin)
    shell.cache_dir = tmp_path
    shell.verbose = False
    shell._template = dummy_input
    shell.response = fake_table
    shell.coils = types.SimpleNamespace(num_circuits=2, circuit_keys=("npc1", "pca"))
    shell._field_digest = "deadbeefcafe"
    shell._memory_cache = {}

    st1 = eq_mod.MachineState(currents=np.array([12883.0, -2500.0]), toroidal_flux_wb=1.74, scenario=eq_mod.Scenario(peak_pressure_pa=2.0e4))
    st2 = eq_mod.MachineState(currents=np.array([12883.0, -2500.0]), toroidal_flux_wb=1.74, scenario=eq_mod.Scenario(peak_pressure_pa=5.0e4, net_toroidal_current_a=-6000.0))
    outs = shell.solve_batch([st1, st2], eq_mod.SCAN, restart_from=types.SimpleNamespace(wout=w_ref), cache=True)
    assert len(outs) == 2
    assert len(recorded_batches) == 1
    b_inputs, b_distinct = recorded_batches[0]
    assert b_distinct is True
    assert len(b_inputs) == 2
    for bi in b_inputs:
        # PR #1120 warp-packed poloidal kernel activation (ntheta=30 -> nThetaReduced=16)
        assert bi.ntheta == 30
        # Single final stage (ns=51 -> ns_force_local=50 even pair kernel) from warm restart
        assert list(bi.ns_array) == [51]
        assert Path(bi.mgrid_file).is_file()


def test_two_rate_async_realtime_twin_supervisor_nonblocking():
    import time
    from w7x_twin.mhd import control

    rng = np.random.default_rng(1121)
    acts, wouts = [], []
    for _ in range(10):
        c = np.zeros(22, dtype=float)
        c[:5] = 12883.0
        c[5:7] = rng.uniform(-3000.0, 3000.0, size=2)
        p0 = float(rng.uniform(0.0, 6.0e4))
        itor = float(rng.uniform(-9000.0, 1000.0))
        w = _synthetic_stellarator_wout(ns=17)
        w.iotaf = w.iotaf - 0.008 * (0.5 * (c[5] + c[6]) / 1000.0)
        acts.append(control.EquilibriumROM.encode_actuators(c, p0, itor))
        wouts.append(w)
    rom, _ = control.EquilibriumROM.fit(acts, wouts, max_modes=6)
    pde = control.RadialPDEKalmanTwin()
    mpc = control.ConstrainedStrikeMPC(horizon_steps=6, target_strike_m=0.799, dstrike_diota_m=4.48)

    def _simulated_gpu_vmec_worker(c22, p0_pa, itor_a, prev_eq):
        # Simulate an asynchronous 60 ms GPU hot-restarted VMEC++ solve returning shifted iota
        time.sleep(0.060)
        w_exact = rom.predict(c22, p0_pa, itor_a).wout
        w_exact.iotaf = np.asarray(w_exact.iotaf, dtype=float) + 0.0035
        return w_exact

    c_base = np.zeros(22, dtype=float)
    c_base[:5] = 12883.0
    act_pde = np.array([5.0, 0.0, 2.2, 0.0, 0.0])
    latencies_us = []

    with control.AsyncRealtimeTwinSupervisor(
        rom, pde, mpc, _simulated_gpu_vmec_worker,
        iota_target=float(rom.predict(c_base, 0.0, 0.0).wout.iotaf[-1]),
        diota_di_per_ka=-0.0021, bootstrap_gain_ka_per_mj=12.8,
        supervisory_min_interval_s=0.02,
    ) as sup:
        for step_i in range(25):
            y = pde.observe()
            tel = sup.step_fast(
                0.01, c_base, act_pde,
                {
                    "ece_te_kev": (np.asarray(y["ece_te_kev"]), 0.08),
                    "interferometer_19m2": (float(y["interferometer_19m2"]), 0.16),
                    "diamagnetic_flux_mwb": (float(y["diamagnetic_flux_mwb"]), 0.05),
                    "rogowski_current_ka": (float(y["rogowski_current_ka"]), 0.18),
                },
            )
            latencies_us.append(tel.fast_tick_latency_us)
            if step_i == 5:
                time.sleep(0.08)  # let background thread finish while fast ticks stay non-blocking

        assert sup.completed_vmec_solves >= 1
        assert sup.iota_bias_correction == pytest.approx(0.0035, abs=1.0e-4)
        # Fast tick never waited for the 60,000 us background equilibrium worker
        assert float(np.median(latencies_us)) < 20000.0
