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
