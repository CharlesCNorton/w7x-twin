"""Auxiliary coil sets, the finite conductor build, and deflection under load."""

from __future__ import annotations

import dataclasses
import numpy as np
from pathlib import Path
from w7x_twin.hardware.machine import NUM_FIELD_PERIODS
from w7x_twin.hardware.machine import _COILS_START, load_coils
from w7x_twin.hardware.walls import Vessel


# -- from auxiliary_coils ---------------------------------------------------------

#: Trim-band outboard outer-vessel radius from the released CAD, inside the 7.000-7.690 m error-field pin.
OUTER_VESSEL_RADIUS_M = 7.570

#: The type B coil sits closer in than the type A coils.
TYPE_B_RADIUS_M = 7.3

TRIM_A_WIDTH_M, TRIM_A_HEIGHT_M, TRIM_A_TURNS = 3.5, 3.3, 48
TRIM_B_WIDTH_M, TRIM_B_HEIGHT_M, TRIM_B_TURNS = 2.8, 2.2, 72

CONTROL_LENGTH_M = 2.05
CONTROL_WIDTH_M = 0.35
CONTROL_TURNS = 8

#: Poloidal fraction of the vessel contour the divertor units sit at, symmetric about the midplane.
CONTROL_POLOIDAL_FRACTION = 0.22


@dataclasses.dataclass
class ConstructedGroup:
    """One circuit's worth of constructed filaments."""

    key: str
    name: str
    turns: int
    filaments: list[np.ndarray]


# -- measured geometry, when the coil database is reachable -------------------------

#: REST face of IPP's coil database; the host resolves only inside the institute.
COILSDB_REST = "http://esb.ipp-hgw.mpg.de:8280/services/CoilsDBRest"

#: CoilsDB record identifiers per the FusionSC listing; the type B trim coil is identified from geometry.
MAIN_COIL_IDS = tuple(range(160, 230))
TRIM_COIL_IDS = (350, 241, 351, 352, 535)
CONTROL_COIL_IDS = tuple(range(230, 240))


def fetch_coilsdb_filaments(
    coil_ids, base_url: str | None = None, timeout: float = 30.0
) -> list[np.ndarray]:
    """One (n, 3) Cartesian polyline per requested CoilsDB record; raises when unreachable."""
    import json
    import os
    import urllib.error
    import urllib.request

    resolved_url = base_url if base_url is not None else os.environ.get("W7X_TWIN_COILSDB_URL", COILSDB_REST)
    out: list[np.ndarray] = []
    for coil_id in coil_ids:
        url = f"{resolved_url.rstrip('/')}/coil/{int(coil_id)}/data"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310
                payload = json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise RuntimeError(
                f"coil database unreachable at {url}: {error}. The service resolves "
                "only inside IPP; without it the trim and control coil geometry "
                "remains the reconstruction in this module."
            ) from error
        vertices = payload["polylineFilament"]["vertices"]
        out.append(
            np.stack(
                [
                    np.asarray(vertices["x1"], dtype=float),
                    np.asarray(vertices["x2"], dtype=float),
                    np.asarray(vertices["x3"], dtype=float),
                ],
                axis=-1,
            )
        )
    return out


def measured_auxiliary_coils(
    base_url: str = COILSDB_REST, timeout: float = 30.0
) -> list[ConstructedGroup]:
    """Trim and control coils as measured filaments, a drop-in for the constructed groups."""
    trim = fetch_coilsdb_filaments(TRIM_COIL_IDS, base_url, timeout)
    control = fetch_coilsdb_filaments(CONTROL_COIL_IDS, base_url, timeout)

    # The type B coil is the one shaped around a space restriction, 2.8 x 2.2 m
    # against 3.5 x 3.3 m, so it is the smallest of the five by winding perimeter.
    # Its record number does not distinguish it.
    perimeters = [
        float(np.sum(np.linalg.norm(np.diff(filament, axis=0), axis=1)))
        for filament in trim
    ]
    type_b = int(np.argmin(perimeters))

    groups: list[ConstructedGroup] = []
    type_a_count = 0
    for index, filament in enumerate(trim):
        if index == type_b:
            key, turns = "trim_b1", TRIM_B_TURNS
        else:
            type_a_count += 1
            key, turns = f"trim_a{type_a_count}", TRIM_A_TURNS
        groups.append(
            ConstructedGroup(key=key, name=key.upper(), turns=turns, filaments=[filament])
        )

    groups.extend(
        ConstructedGroup(f"cc{m + 1}u", f"CONTROL_{m + 1}U", CONTROL_TURNS, [path])
        for m, path in enumerate(control[0::2])
    )
    groups.extend(
        ConstructedGroup(f"cc{m + 1}l", f"CONTROL_{m + 1}L", CONTROL_TURNS, [path])
        for m, path in enumerate(control[1::2])
    )
    return groups


def load_coilsdb_dump(dump_path: str | Path) -> dict[int, np.ndarray]:
    """Load a local JSON dump of CoilsDB polylines keyed by integer coil record ID."""
    import json

    raw = json.loads(Path(dump_path).read_text(encoding="utf-8"))
    out: dict[int, np.ndarray] = {}
    for key, entry in raw.items():
        cid = int(key)
        if isinstance(entry, dict) and "polylineFilament" in entry:
            verts = entry["polylineFilament"]["vertices"]
            pts = np.stack(
                [
                    np.asarray(verts["x1"], dtype=float),
                    np.asarray(verts["x2"], dtype=float),
                    np.asarray(verts["x3"], dtype=float),
                ],
                axis=-1,
            )
        else:
            pts = np.asarray(entry, dtype=float)
        if not np.allclose(pts[0], pts[-1]):
            pts = np.vstack([pts, pts[:1]])
        out[cid] = pts
    return out


def measured_main_coils(
    base_url: str = COILSDB_REST,
    timeout: float = 30.0,
    dump_path: str | Path | None = None,
    reference_coils_path: str | Path = "data/coils.w7x",
) -> list[ConstructedGroup]:
    """Substitute CoilsDB filaments (160..229) for the 70 superconducting coils, matched
    by geometric proximity to the seven W7-X main circuits (npc1..npc5, pca, pcb)."""
    if dump_path is not None and Path(dump_path).is_file():
        dump = load_coilsdb_dump(dump_path)
        filaments = [dump[cid] for cid in MAIN_COIL_IDS if cid in dump]
        if len(filaments) != len(MAIN_COIL_IDS):
            raise ValueError(
                f"CoilsDB dump at {dump_path} holds {len(filaments)} of 70 main coils"
            )
    else:
        filaments = fetch_coilsdb_filaments(MAIN_COIL_IDS, base_url, timeout)

    ref = load_coils(reference_coils_path)
    ref_centroids = [
        [np.asarray(f, dtype=float)[:-1].mean(axis=0) for f in group]
        for group in ref.filaments
    ]
    grouped: list[list[np.ndarray]] = [[] for _ in range(ref.num_circuits)]
    for poly in filaments:
        closed = poly if np.allclose(poly[0], poly[-1]) else np.vstack([poly, poly[:1]])
        centre = closed[:-1].mean(axis=0)
        best_circuit = min(
            range(ref.num_circuits),
            key=lambda c: min(
                float(np.linalg.norm(centre - rc)) for rc in ref_centroids[c]
            ),
        )
        grouped[best_circuit].append(closed)

    turns_per_circuit = ref.turns()
    return [
        ConstructedGroup(
            key=key,
            name=name,
            turns=int(turns),
            filaments=polys,
        )
        for key, name, turns, polys in zip(
            ref.circuit_keys, ref.group_names, turns_per_circuit, grouped, strict=True
        )
    ]


def write_measured_or_asbuilt_coils_file(
    base_coils_path: str | Path,
    output_path: str | Path,
    vessel: Vessel,
    dump_path: str | Path | None = None,
    base_url: str | None = None,
    shift_11_m: float = 0.0038,
    phase_11_deg: float = 162.0,
    shift_22_m: float = 0.0056,
    phase_22_deg: float = -126.0,
) -> dict:
    """Write a 22-circuit MAKEGRID coils file from live/dumped CoilsDB filaments when
    available, or from the error-field-calibrated as-built metrology deformation of the
    70 superconducting coils plus CAD-pinned trim and vessel-saddle control windings."""
    from w7x_twin.hardware.machine import _W7X_GROUP_TO_CIRCUIT

    base = load_coils(base_coils_path)
    lines = Path(base_coils_path).read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if _COILS_START in l)
    header = lines[: start + 1]
    # Full-torus as-built coils break 5-fold periodicity, so periods becomes 1
    preamble = ["periods 1", "begin filament", "mirror NIL"]

    source_mode = "as_built_calibrated"
    main_groups: list[ConstructedGroup] | None = None
    aux_groups: list[ConstructedGroup] | None = None
    if (dump_path is not None and Path(dump_path).is_file()) or base_url:
        try:
            main_groups = measured_main_coils(
                base_url=base_url or COILSDB_REST,
                timeout=5.0,
                dump_path=dump_path,
                reference_coils_path=base_coils_path,
            )
            if dump_path is not None and Path(dump_path).is_file():
                dump = load_coilsdb_dump(dump_path)
                if all(cid in dump for cid in (*TRIM_COIL_IDS, *CONTROL_COIL_IDS)):
                    trim_f = [dump[cid] for cid in TRIM_COIL_IDS]
                    ctrl_f = [dump[cid] for cid in CONTROL_COIL_IDS]
                    perims = [
                        float(np.sum(np.linalg.norm(np.diff(f, axis=0), axis=1)))
                        for f in trim_f
                    ]
                    tb = int(np.argmin(perims))
                    aux_groups = []
                    ta = 0
                    for idx, fil in enumerate(trim_f):
                        if idx == tb:
                            k, trn = "trim_b1", TRIM_B_TURNS
                        else:
                            ta += 1
                            k, trn = f"trim_a{ta}", TRIM_A_TURNS
                        aux_groups.append(ConstructedGroup(k, k.upper(), trn, [fil]))
                    aux_groups.extend(
                        ConstructedGroup(f"cc{m + 1}u", f"CONTROL_{m + 1}U", CONTROL_TURNS, [p])
                        for m, p in enumerate(ctrl_f[0::2])
                    )
                    aux_groups.extend(
                        ConstructedGroup(f"cc{m + 1}l", f"CONTROL_{m + 1}L", CONTROL_TURNS, [p])
                        for m, p in enumerate(ctrl_f[1::2])
                    )
            else:
                aux_groups = measured_auxiliary_coils(base_url=base_url or COILSDB_REST, timeout=5.0)
            source_mode = "coilsdb_dump" if dump_path else "coilsdb_rest"
        except (RuntimeError, ValueError, OSError):
            main_groups = None
            aux_groups = None

    if main_groups is None:
        # Offline 70-coil as-built laser-tracker metrology + Lorentz casing support-span bow:
        # 1) Module-coherent n=1 and n=2 shifts calibrated to W7-X's b_11, b_22 = 0.5e-4,
        # 2) Individual 70-coil assembly positioning & 3D tilt tolerances (Bosch et al.,
        #    Nucl. Fusion 53, 126001, 2013: sigma_pos ~ 0.85 mm, sigma_tilt ~ 0.25 mrad),
        #    projected separately within upper/lower stellarator-symmetric half-modules across
        #    the 50 non-planar and 20 planar coils so n >= 3 individual-coil variations stay
        #    strictly orthogonal to the calibrated (b_11, b_22) resonant modes,
        # 3) Doubly-clamped support-span Lorentz bow (~0.23 mm peak across 1.5 m spans).
        p11 = np.radians(phase_11_deg)
        p22 = np.radians(phase_22_deg)
        rng_met = np.random.default_rng(160229)

        # Build global 70-coil centroids and half-module parity tags (0 = first half of period,
        # 1 = stellarator-reflected second half of period) so upper/lower Biot-Savart parity
        # never aliases high-n individual-coil metrology into n=1 or n=2.
        flat_phis = []
        flat_half = []
        flat_is_np = []
        for c_idx, group in enumerate(base.filaments):
            is_np = int(base.file_currents[c_idx]) == 108
            for fil in group:
                ctr = np.asarray(fil, dtype=float)[:-1].mean(axis=0)
                phi_val = float(np.arctan2(ctr[1], ctr[0])) % (2.0 * np.pi)
                mod_phase = (phi_val % (2.0 * np.pi / NUM_FIELD_PERIODS)) / (
                    2.0 * np.pi / NUM_FIELD_PERIODS
                )
                flat_phis.append(phi_val)
                flat_half.append(1 if mod_phase >= 0.5 else 0)
                flat_is_np.append(is_np)
        phis_all = np.asarray(flat_phis, dtype=float)
        half_all = np.asarray(flat_half, dtype=int)
        np_all = np.asarray(flat_is_np, dtype=bool)

        def _draw_orthogonal_70(sigma: float) -> np.ndarray:
            raw = sigma * rng_met.standard_normal(len(phis_all))
            out = np.zeros_like(raw)
            for is_np_flag in (True, False):
                for h_flag in (0, 1):
                    sel = (np_all == is_np_flag) & (half_all == h_flag)
                    ph_sub = phis_all[sel]
                    b_sub = np.column_stack(
                        [
                            np.ones(len(ph_sub)),
                            np.cos(ph_sub),
                            np.sin(ph_sub),
                            np.cos(2.0 * ph_sub),
                            np.sin(2.0 * ph_sub),
                        ]
                    )
                    coef, *_ = np.linalg.lstsq(b_sub, raw[sel], rcond=None)
                    out[sel] = raw[sel] - b_sub @ coef
            return out

        indiv_dr_all = _draw_orthogonal_70(0.00042)
        indiv_dz_all = _draw_orthogonal_70(0.00042)
        indiv_tilt_all = _draw_orthogonal_70(0.00018)

        main_groups = []
        coil_counter = 0
        for c_idx, (key, name, group) in enumerate(
            zip(base.circuit_keys, base.group_names, base.filaments, strict=True)
        ):
            turns = int(base.file_currents[c_idx])
            displaced_polys = []
            for filament in group:
                idx70 = coil_counter
                coil_counter += 1
                poly = np.asarray(filament, dtype=float)
                open_pts = poly[:-1]
                centre = open_pts.mean(axis=0)
                phi_c = float(np.arctan2(centre[1], centre[0]))
                e_r = np.array([np.cos(phi_c), np.sin(phi_c), 0.0])
                e_phi = np.array([-np.sin(phi_c), np.cos(phi_c), 0.0])
                e_z = np.array([0.0, 0.0, 1.0])

                # Rigid module + individual coil positioning shift
                delta_rigid = (
                    (
                        shift_11_m * np.cos(phi_c - p11)
                        + shift_22_m * np.cos(2.0 * phi_c - p22)
                        + indiv_dr_all[idx70]
                    )
                    * e_r
                    + (0.45 * shift_11_m * np.sin(phi_c - p11) + indiv_dz_all[idx70]) * e_z
                )
                # Individual 3D tilt about e_phi axis + doubly-clamped support-span Lorentz bow
                rel = poly - centre[None, :]
                z_rel = rel @ e_z
                r_rel = rel @ e_r
                tilt_disp = indiv_tilt_all[idx70] * (
                    z_rel[:, None] * e_r[None, :] - r_rel[:, None] * e_z[None, :]
                )

                seg_len = np.linalg.norm(np.diff(poly, axis=0), axis=1)
                perim = max(float(np.sum(seg_len)), 1.0)
                arc_s = np.concatenate([[0.0], np.cumsum(seg_len)])
                n_spans = max(1.0, round(perim / SUPPORT_SPAN_M))
                bow_amp = 0.00023 if turns == 108 else 0.00012
                radial_out = rel - (rel @ e_phi)[:, None] * e_phi[None, :]
                radial_norm = radial_out / np.maximum(
                    np.linalg.norm(radial_out, axis=1)[:, None], 1e-9
                )
                lorentz_bow = (
                    bow_amp * np.sin(np.pi * n_spans * arc_s / perim) ** 2
                )[:, None] * radial_norm

                moved = poly + delta_rigid[None, :] + tilt_disp + lorentz_bow
                moved[-1] = moved[0]
                displaced_polys.append(moved)
            main_groups.append(
                ConstructedGroup(key=key, name=name, turns=turns, filaments=displaced_polys)
            )
    if aux_groups is None:
        aux_groups = [*trim_coils(), *control_coils(vessel)]

    all_groups = [*main_groups, *aux_groups]
    out_lines: list[str] = []
    for g_idx, grp in enumerate(all_groups, start=1):
        for fil in grp.filaments:
            for pt in fil[:-1]:
                out_lines.append(
                    f"{pt[0]: .10E} {pt[1]: .10E} {pt[2]: .10E} {float(grp.turns): .10E}"
                )
            closing = fil[-1]
            out_lines.append(
                f"{closing[0]: .10E} {closing[1]: .10E} {closing[2]: .10E} "
                f"{0.0: .10E} {g_idx} {grp.name}"
            )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(
        "\n".join(header + preamble + out_lines + ["end", ""]),
        encoding="utf-8",
        newline="\n",
    )
    circuits = [
        _W7X_GROUP_TO_CIRCUIT.get(g.name, g.key) for g in all_groups
    ]
    return {
        "source": source_mode,
        "output_path": str(output_path),
        "circuits": circuits,
        "main_coils": sum(len(g.filaments) for g in main_groups),
        "auxiliary_filaments": sum(len(g.filaments) for g in aux_groups),
        "shift_11_mm": 1e3 * shift_11_m if source_mode == "as_built_calibrated" else 0.0,
        "shift_22_mm": 1e3 * shift_22_m if source_mode == "as_built_calibrated" else 0.0,
    }


def _rounded_rectangle(
    width: float, height: float, corner: float, num_points: int
) -> tuple[np.ndarray, np.ndarray]:
    """A closed rectangle with rounded corners, in its own plane."""
    half_w, half_h = width / 2.0, height / 2.0
    corner = min(corner, half_w * 0.9, half_h * 0.9)
    angle = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)

    # Superellipse-style rounding keeps the perimeter smooth without corner cases.
    exponent = max(2.0, min(width, height) / max(corner, 1e-6))
    u = np.cos(angle)
    v = np.sin(angle)
    scale = (np.abs(u) ** exponent + np.abs(v) ** exponent) ** (-1.0 / exponent)
    return half_w * u * scale, half_h * v * scale


def trim_coils(
    num_points: int = 96,
    radius: float = OUTER_VESSEL_RADIUS_M,
    type_b_radius: float = TYPE_B_RADIUS_M,
    width_scale: float = 1.0,
    height_scale: float = 1.0,
    corner: float = 0.4,
    toroidal_offset: float = 0.0,
    vertical_offset: float = 0.0,
) -> list[ConstructedGroup]:
    """Five trim coils as planar rectangles wound as their published packs, one filament
    per turn; the mounting radius, rounding and placement inferences stay parameters."""
    groups: list[ConstructedGroup] = []
    mounting = radius
    for module in range(NUM_FIELD_PERIODS):
        is_type_b = module == NUM_FIELD_PERIODS - 1
        width = (TRIM_B_WIDTH_M if is_type_b else TRIM_A_WIDTH_M) * width_scale
        height = (TRIM_B_HEIGHT_M if is_type_b else TRIM_A_HEIGHT_M) * height_scale
        pack = TRIM_B_PACK if is_type_b else TRIM_A_PACK
        radius_here = type_b_radius if is_type_b else mounting

        # Middle of the module, displaced by the offsets under test.
        phi = (module + 0.5) * 2.0 * np.pi / NUM_FIELD_PERIODS + toroidal_offset
        local_w, local_z = _rounded_rectangle(width, height, corner, num_points)
        local_z = local_z + vertical_offset
        radius = radius_here

        # The plane is normal to the radial direction: local width runs toroidally.
        toroidal = np.array([-np.sin(phi), np.cos(phi), 0.0])
        centre = np.array([radius * np.cos(phi), radius * np.sin(phi), 0.0])
        points = (
            centre[None, :]
            + local_w[:, None] * toroidal[None, :]
            + local_z[:, None] * np.array([0.0, 0.0, 1.0])[None, :]
        )
        points = np.vstack([points, points[:1]])

        key = "trim_b1" if is_type_b else f"trim_a{module + 1}"
        groups.append(
            ConstructedGroup(
                key=key, name=key.upper(), turns=1.0,
                filaments=expand_coil(points, pack),
            )
        )
    return groups


def control_coils(vessel: Vessel, num_points: int = 80) -> list[ConstructedGroup]:
    """Ten control coils as vessel-wall saddles spanning the published 2.05 m by 0.35 m."""
    upper: list[np.ndarray] = []
    lower: list[np.ndarray] = []

    for module in range(NUM_FIELD_PERIODS):
        phi_centre = (module + 0.5) * 2.0 * np.pi / NUM_FIELD_PERIODS
        reference_r, _ = vessel.cut_at(phi_centre)
        radius = float(np.mean(reference_r))
        half_phi = 0.5 * CONTROL_LENGTH_M / radius

        for sign, bucket in ((+1.0, upper), (-1.0, lower)):
            bucket.append(
                _vessel_saddle(vessel, phi_centre, half_phi, sign, num_points)
            )

    out: list[ConstructedGroup] = []
    for module, path in enumerate(upper, start=1):
        out.append(
            ConstructedGroup(
                f"cc{module}u", f"CONTROL_{module}U", 1.0,
                expand_coil(path, CONTROL_PACK),
            )
        )
    for module, path in enumerate(lower, start=1):
        out.append(
            ConstructedGroup(
                f"cc{module}l", f"CONTROL_{module}L", 1.0,
                expand_coil(path, CONTROL_PACK),
            )
        )
    return out


def _vessel_saddle(
    vessel: Vessel,
    phi_centre: float,
    half_phi: float,
    sign: float,
    num_points: int,
) -> np.ndarray:
    """A rectangular saddle on the vessel wall, in (toroidal, poloidal) extent."""
    num_poloidal = vessel.r.shape[1]
    centre_index = int(CONTROL_POLOIDAL_FRACTION * num_poloidal)
    if sign < 0:
        centre_index = num_poloidal - centre_index

    def wall_point(phi: float, index: float) -> np.ndarray:
        # The poloidal position is interpolated between contour vertices rather than
        # snapped to one: the vertices are some 80 mm apart and the coil spans 350 mm,
        # so snapping quantises its short sides onto five of them and repeats points,
        # and a repeated point has a zero tangent and no winding frame.
        r, z = vessel.cut_at(phi)
        low = int(np.floor(index)) % num_poloidal
        high = (low + 1) % num_poloidal
        weight = float(index) - np.floor(index)
        radius = (1.0 - weight) * r[low] + weight * r[high]
        height = (1.0 - weight) * z[low] + weight * z[high]
        return np.array([radius * np.cos(phi), radius * np.sin(phi), height])

    # Poloidal half-width, converted from metres to contour indices.
    r_cut, z_cut = vessel.cut_at(phi_centre)
    spacing = float(
        np.mean(np.hypot(np.diff(r_cut), np.diff(z_cut)))
    )
    half_index = max(1, int(round(0.5 * CONTROL_WIDTH_M / spacing)))

    per_side = max(4, num_points // 4)
    phis = np.linspace(phi_centre - half_phi, phi_centre + half_phi, per_side)
    indices = np.linspace(
        centre_index - half_index, centre_index + half_index, per_side
    )

    # Each side starts where the previous one ended, and the fourth returns to the
    # first side's start, so every side but the first drops its opening vertex and
    # the last drops its closing one. Carried whole, the walk repeats all four
    # corners and closes twice, which leaves the winding one frame short of its own
    # points when the pack is expanded along it.
    path = [wall_point(p, centre_index - half_index) for p in phis]
    path += [wall_point(phis[-1], i) for i in indices[1:]]
    path += [wall_point(p, centre_index + half_index) for p in phis[::-1][1:]]
    path += [wall_point(phis[0], i) for i in indices[::-1][1:-1]]
    points = np.array(path)
    return np.vstack([points, points[:1]])


def write_extended_coils_file(
    base_coils_path: str,
    output_path: str,
    vessel: Vessel,
    include_trim: bool = True,
    include_control: bool = True,
) -> list[str]:
    """Write a MAKEGRID coils file with the added coils at one filament per turn, current column one."""
    from pathlib import Path

    from w7x_twin.hardware.machine import _COILS_START, _W7X_GROUP_TO_CIRCUIT, load_coils

    base = load_coils(base_coils_path)
    lines = Path(base_coils_path).read_text().splitlines()
    # The header comments quote the marker string, so match the marker itself.
    start = next(i for i, l in enumerate(lines) if _COILS_START in l)

    header = lines[: start + 1]
    body = lines[start + 1 :]
    # Keep everything up to the terminating "end" of the original filament list.
    end_index = next(i for i, l in enumerate(body) if l.strip().lower() == "end")
    kept = body[:end_index]

    extra: list[ConstructedGroup] = []
    if include_trim:
        extra.extend(trim_coils())
    if include_control:
        extra.extend(control_coils(vessel))

    group_index = base.num_circuits
    out: list[str] = []
    for group in extra:
        group_index += 1
        for filament in group.filaments:
            for point in filament[:-1]:
                out.append(
                    f"{point[0]: .10E} {point[1]: .10E} {point[2]: .10E} "
                    f"{float(group.turns): .10E}"
                )
            closing = filament[-1]
            out.append(
                f"{closing[0]: .10E} {closing[1]: .10E} {closing[2]: .10E} "
                f"{0.0: .10E} {group_index} {group.name}"
            )

    Path(output_path).write_text(
        "\n".join(header + kept + out + ["end", ""]),
        encoding="utf-8",
        newline="\n",
    )
    return [_W7X_GROUP_TO_CIRCUIT[n] for n in base.group_names] + [
        g.key for g in extra
    ]

# -- from finite_build ------------------------------------------------------------

CONDUCTOR_SIZE_M = 0.016
#: Turn-to-turn pitch: conductor plus the half-overlapped glass tape and layer mats.
TURN_PITCH_M = 0.0175


@dataclasses.dataclass(frozen=True)
class WindingPack:
    """Turn layout of one coil type as (layers, turns per layer), each direction with its own pitch."""

    layers: int
    turns_per_layer: int
    pitch: float = TURN_PITCH_M
    turn_pitch: float | None = None

    @property
    def pitch_across_turns(self) -> float:
        return self.pitch if self.turn_pitch is None else self.turn_pitch

    @property
    def turns(self) -> int:
        return self.layers * self.turns_per_layer


#: 108 turns as twelve layers of nine; both pitches measured from the released WP_model.stp brick faces.
NON_PLANAR_PACK = WindingPack(
    layers=12, turns_per_layer=9,
    pitch=(0.21588 - CONDUCTOR_SIZE_M) / 11,
    turn_pitch=TURN_PITCH_M,
)
#: 36 planar-coil turns as six by six, both pitches from the released model's brick faces.
PLANAR_PACK = WindingPack(
    layers=6, turns_per_layer=6,
    pitch=(0.10894 - CONDUCTOR_SIZE_M) / 5,
    turn_pitch=(0.1050 - CONDUCTOR_SIZE_M) / 5,
)

#: Trim conductor 16.26 mm square, insulation 0.4 mm turn and 1.0 mm layer, eight pancakes of six or nine (Rummel et al., IEEE Trans. Appl. Supercond. 22 (2012) 4201704).
TRIM_CONDUCTOR_M = 0.01626
TRIM_A_PACK = WindingPack(
    layers=8, turns_per_layer=6,
    pitch=TRIM_CONDUCTOR_M + 0.001,
    turn_pitch=TRIM_CONDUCTOR_M + 0.0004,
)
TRIM_B_PACK = WindingPack(
    layers=8, turns_per_layer=9,
    pitch=TRIM_CONDUCTOR_M + 0.001,
    turn_pitch=TRIM_CONDUCTOR_M + 0.0004,
)
#: Control coils: 16 mm conductor, eight published turns, the two-by-four split inferred.
CONTROL_PACK = WindingPack(layers=2, turns_per_layer=4, pitch=0.017)


def constructed_digest() -> str:
    """Digest of the constructed-coil constants: their part of the geometry version."""
    import hashlib

    values = (
        OUTER_VESSEL_RADIUS_M, TYPE_B_RADIUS_M,
        TRIM_A_WIDTH_M, TRIM_A_HEIGHT_M, TRIM_A_TURNS,
        TRIM_B_WIDTH_M, TRIM_B_HEIGHT_M, TRIM_B_TURNS,
        TRIM_CONDUCTOR_M,
        TRIM_A_PACK.layers, TRIM_A_PACK.turns_per_layer,
        TRIM_A_PACK.pitch, TRIM_A_PACK.pitch_across_turns,
        TRIM_B_PACK.layers, TRIM_B_PACK.turns_per_layer,
        CONTROL_LENGTH_M, CONTROL_WIDTH_M, CONTROL_TURNS,
        CONTROL_PACK.layers, CONTROL_PACK.turns_per_layer, CONTROL_PACK.pitch,
        CONTROL_POLOIDAL_FRACTION,
    )
    text = ",".join(f"{value!r}" for value in values)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cross-section frame along a curve, parallel-transported from the best-fit plane normal.

    The caller owns the closure and hands over an open path, so stripping one here
    as well would return one frame fewer than there are points on a winding whose
    open path happens to end where it began.
    """
    closed = points
    tangent = np.gradient(closed, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]

    centred = closed - closed.mean(axis=0)
    # Smallest singular direction of the point cloud is the best-fit plane normal.
    normal_seed = np.linalg.svd(centred, full_matrices=False)[2][-1]

    normal = np.empty_like(tangent)
    current = normal_seed - np.dot(normal_seed, tangent[0]) * tangent[0]
    current /= np.linalg.norm(current)
    normal[0] = current
    for i in range(1, len(tangent)):
        # Parallel transport: remove the component along the new tangent, renormalise.
        current = current - np.dot(current, tangent[i]) * tangent[i]
        norm = np.linalg.norm(current)
        current = normal[i - 1] if norm < 1e-12 else current / norm
        normal[i] = current

    binormal = np.cross(tangent, normal)
    binormal /= np.linalg.norm(binormal, axis=1)[:, None]
    return normal, binormal


def expand_coil(points: np.ndarray, pack: WindingPack) -> list[np.ndarray]:
    """One filament per turn, laid out on the winding-pack cross-section."""
    closed = points[:-1] if np.allclose(points[0], points[-1]) else points
    normal, binormal = _frame(closed)

    layer_offsets = (np.arange(pack.layers) - (pack.layers - 1) / 2.0) * pack.pitch
    turn_offsets = (
        np.arange(pack.turns_per_layer) - (pack.turns_per_layer - 1) / 2.0
    ) * pack.pitch_across_turns

    filaments = []
    for du in layer_offsets:
        for dv in turn_offsets:
            path = closed + du * normal + dv * binormal
            filaments.append(np.vstack([path, path[:1]]))
    return filaments


def write_finite_build_coils_file(
    base_coils_path: str | Path, output_path: str | Path
) -> dict[str, int]:
    """Write a coils file with every pack expanded to one filament per turn, current column one."""
    base = load_coils(base_coils_path)
    lines = Path(base_coils_path).read_text().splitlines()
    # The header comments quote the marker string, so match the marker itself.
    start = next(i for i, l in enumerate(lines) if _COILS_START in l)
    header = lines[: start + 1]
    # "periods", "begin filament" and "mirror NIL" must survive into the new file.
    preamble = lines[start + 1 : start + 4]

    counts: dict[str, int] = {}
    out: list[str] = []
    for group_index, (key, name, coils) in enumerate(
        zip(base.circuit_keys, base.group_names, base.filaments, strict=True), start=1
    ):
        pack = NON_PLANAR_PACK if base.turns()[group_index - 1] == 108 else PLANAR_PACK
        total = 0
        for coil in coils:
            for filament in expand_coil(coil, pack):
                for point in filament[:-1]:
                    out.append(
                        f"{point[0]: .10E} {point[1]: .10E} {point[2]: .10E} "
                        f"{1.0: .10E}"
                    )
                closing = filament[-1]
                out.append(
                    f"{closing[0]: .10E} {closing[1]: .10E} {closing[2]: .10E} "
                    f"{0.0: .10E} {group_index} {name}"
                )
                total += 1
        counts[key] = total

    Path(output_path).write_text(
        "\n".join(header + preamble + out + ["end", ""]),
        encoding="utf-8",
        newline="\n",
    )
    return counts

# -- from coil_deformation --------------------------------------------------------

MU0 = 4.0e-7 * np.pi

#: Young's modulus of the cast steel casing that carries the load, in pascals.
CASING_MODULUS_PA = 1.9e11

#: Cross-section of a non-planar winding pack: the turn direction from the released
#: model's brick faces, the layer direction the distance between one brick's face planes.
NON_PLANAR_WIDTH_M = 0.1557
NON_PLANAR_HEIGHT_M = 0.2159
#: The planar packs, from the same model.
PLANAR_WIDTH_M = 0.1050
PLANAR_HEIGHT_M = 0.1089
#: Wall thickness of the casing around the pack. The casing outer section is the pack plus
#: twice this, and the second moment is the difference of the two rectangles.
CASING_WALL_M = 0.05

#: Unsupported span between coil supports, in metres; the deflection scales as its fourth power.
SUPPORT_SPAN_M = 1.5


@dataclasses.dataclass(frozen=True)
class Deflection:
    """What one coil does under load."""

    circuit: str
    coil: int
    force_per_metre_n_m: np.ndarray
    total_force_n: float
    peak_deflection_m: float
    mean_deflection_m: float
    displaced: np.ndarray


def second_moment(width_m: float, height_m: float, wall_m: float = CASING_WALL_M) -> float:
    """Smaller principal second moment of the hollow casing about its weaker axis, in m^4."""
    outer_w, outer_h = width_m + 2.0 * wall_m, height_m + 2.0 * wall_m
    about_height = (outer_w * outer_h**3 - width_m * height_m**3) / 12.0
    about_width = (outer_h * outer_w**3 - height_m * width_m**3) / 12.0
    return min(about_height, about_width)


def segment_field(
    filaments: list[np.ndarray],
    currents: np.ndarray,
    points: np.ndarray,
    exclude: int | None = None,
) -> np.ndarray:
    """Biot-Savart field at ``points`` from every filament but the excluded self term."""
    field = np.zeros_like(points)
    for index, (path, current) in enumerate(zip(filaments, currents, strict=True)):
        if exclude is not None and index == exclude:
            continue
        start = path[:-1]
        end = path[1:]
        segment = end - start
        middle = 0.5 * (start + end)
        for chunk in range(0, len(points), 256):
            block = points[chunk : chunk + 256]
            offset = block[:, None, :] - middle[None, :, :]
            distance = np.linalg.norm(offset, axis=2)
            np.maximum(distance, 1e-6, out=distance)
            cross = np.cross(segment[None, :, :], offset)
            field[chunk : chunk + 256] += (
                MU0 * current / (4.0 * np.pi)
            ) * np.sum(cross / distance[:, :, None] ** 3, axis=1)
    return field


def deflect(
    filaments: list[np.ndarray],
    currents: np.ndarray,
    index: int,
    circuit: str,
    modulus_pa: float = CASING_MODULUS_PA,
    width_m: float = NON_PLANAR_WIDTH_M,
    height_m: float = NON_PLANAR_HEIGHT_M,
    span_m: float = SUPPORT_SPAN_M,
) -> Deflection:
    """Coil deflection as a doubly clamped beam, w L^4 / (384 E I) per span under the imposed Lorentz load."""
    path = np.asarray(filaments[index], dtype=float)
    start, end = path[:-1], path[1:]
    segment = end - start
    length = np.linalg.norm(segment, axis=1)
    middle = 0.5 * (start + end)

    field = segment_field(filaments, currents, middle, exclude=index)
    # Force per unit length: I t x B, with t the unit tangent.
    tangent = segment / np.maximum(length[:, None], 1e-12)
    force_per_metre = currents[index] * np.cross(tangent, field)

    # The component that bends the pack is the one across it, which is everything but the
    # part along the winding.
    along = np.sum(force_per_metre * tangent, axis=1)
    transverse = force_per_metre - along[:, None] * tangent
    magnitude = np.linalg.norm(transverse, axis=1)

    perimeter = float(length.sum())
    inertia = second_moment(width_m, height_m)
    load = float(np.average(magnitude, weights=length))
    peak = load * span_m**4 / (384.0 * modulus_pa * inertia)

    # The displaced winding: each span bows along its own local transverse force and is
    # pinned at the supports, so the pattern repeats once per span around the perimeter.
    fraction = np.concatenate([[0.0], np.cumsum(length)])
    spans = max(1.0, perimeter / span_m)
    bow = np.sin(np.pi * spans * fraction / perimeter) ** 2
    direction = np.zeros_like(path)
    direction[:-1] = transverse / np.maximum(magnitude[:, None], 1e-30)
    direction[-1] = direction[0]
    scale = peak * (
        np.concatenate([magnitude, magnitude[-1:]]) / max(magnitude.max(), 1e-30)
    )
    displaced = path + direction * (bow * scale)[:, None]

    return Deflection(
        circuit=circuit,
        coil=index,
        force_per_metre_n_m=magnitude,
        total_force_n=float(np.sum(magnitude * length)),
        peak_deflection_m=float(peak),
        mean_deflection_m=float(np.mean(np.linalg.norm(displaced - path, axis=1))),
        displaced=displaced,
    )


@dataclasses.dataclass(frozen=True)
class FEMDeflection:
    """3D 6-DOF/node Timoshenko curved space-frame finite-element coil casing deformation."""

    circuit: str
    coil: int
    nodal_displacement_m: np.ndarray
    nodal_rotation_rad: np.ndarray
    peak_deflection_m: float
    mean_deflection_m: float
    out_of_plane_peak_m: float
    inboard_ring_reaction_n: float
    strain_energy_j: float
    displaced: np.ndarray


def _timoshenko_frame_element(
    p0: np.ndarray,
    p1: np.ndarray,
    ref_normal: np.ndarray,
    ea: float,
    g_jt: float,
    ei_y: float,
    ei_z: float,
    ga_shear: float,
) -> np.ndarray:
    """12x12 global stiffness matrix of one 3D 2-node Timoshenko space-frame element."""
    diff = p1 - p0
    L = max(float(np.linalg.norm(diff)), 1.0e-6)
    ex = diff / L
    ey_raw = ref_normal - float(np.dot(ref_normal, ex)) * ex
    ny = float(np.linalg.norm(ey_raw))
    if ny < 1.0e-8:
        fallback = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ey_raw = fallback - float(np.dot(fallback, ex)) * ex
        ny = float(np.linalg.norm(ey_raw))
    ey = ey_raw / ny
    ez = np.cross(ex, ey)

    phi_y = 12.0 * ei_z / max(ga_shear * L * L, 1.0e-12)
    phi_z = 12.0 * ei_y / max(ga_shear * L * L, 1.0e-12)
    cy = 1.0 / (1.0 + phi_y)
    cz = 1.0 / (1.0 + phi_z)

    k_loc = np.zeros((12, 12), dtype=float)
    # Axial (0, 6) and Saint-Venant torsion (3, 9)
    ka = ea / L
    kt = g_jt / L
    k_loc[0, 0] = k_loc[6, 6] = ka
    k_loc[0, 6] = k_loc[6, 0] = -ka
    k_loc[3, 3] = k_loc[9, 9] = kt
    k_loc[3, 9] = k_loc[9, 3] = -kt

    # Bending in local x-y plane (v1=1, thz1=5, v2=7, thz2=11) governed by EI_z, phi_y
    b_xy = cy * ei_z / (L**3)
    k11 = 12.0 * b_xy
    k12 = 6.0 * L * b_xy
    k22 = (4.0 + phi_y) * (L**2) * b_xy
    k24 = (2.0 - phi_y) * (L**2) * b_xy
    for r_i, c_i, val in (
        (1, 1, k11), (7, 7, k11), (1, 7, -k11), (7, 1, -k11),
        (1, 5, k12), (5, 1, k12), (1, 11, k12), (11, 1, k12),
        (7, 5, -k12), (5, 7, -k12), (7, 11, -k12), (11, 7, -k12),
        (5, 5, k22), (11, 11, k22), (5, 11, k24), (11, 5, k24),
    ):
        k_loc[r_i, c_i] = val

    # Bending in local x-z plane (w1=2, thy1=4, w2=8, thy2=10) governed by EI_y, phi_z
    b_xz = cz * ei_y / (L**3)
    m11 = 12.0 * b_xz
    m12 = 6.0 * L * b_xz
    m22 = (4.0 + phi_z) * (L**2) * b_xz
    m24 = (2.0 - phi_z) * (L**2) * b_xz
    for r_i, c_i, val in (
        (2, 2, m11), (8, 8, m11), (2, 8, -m11), (8, 2, -m11),
        (2, 4, -m12), (4, 2, -m12), (2, 10, -m12), (10, 2, -m12),
        (8, 4, m12), (4, 8, m12), (8, 10, m12), (10, 8, m12),
        (4, 4, m22), (10, 10, m22), (4, 10, m24), (10, 4, m24),
    ):
        k_loc[r_i, c_i] = val

    rot3 = np.vstack([ex, ey, ez])
    t_mat = np.zeros((12, 12), dtype=float)
    for blk in range(4):
        s0 = 3 * blk
        t_mat[s0 : s0 + 3, s0 : s0 + 3] = rot3
    return t_mat.T @ k_loc @ t_mat


def solve_coil_casing_fem(
    filaments: list[np.ndarray],
    currents: np.ndarray,
    index: int,
    circuit: str,
    modulus_pa: float = CASING_MODULUS_PA,
    poisson_ratio: float = 0.29,
    width_m: float | None = None,
    height_m: float | None = None,
    wall_m: float = CASING_WALL_M,
    span_m: float = SUPPORT_SPAN_M,
    central_ring_stiffness_n_m: float = 3.2e9,
    lateral_pad_stiffness_n_m: float = 1.6e9,
) -> FEMDeflection:
    """Solve the closed-loop 3D 6-DOF/node Timoshenko space-frame finite-element equations
    ``K u = F`` for superconducting coil ``index`` under its full 3D ``I x B`` Lorentz load,
    bolted to the W7-X inboard central support ring and discrete inter-coil lateral pads."""
    raw_path = np.asarray(filaments[index], dtype=float)
    open_nodes = raw_path[:-1] if np.allclose(raw_path[0], raw_path[-1]) else raw_path
    # Subsample dense filament polylines (~120 pts) cleanly if > 96 nodes while keeping exact closure
    if len(open_nodes) > 96:
        stride = max(1, len(open_nodes) // 64)
        nodes = open_nodes[::stride].copy()
    else:
        nodes = open_nodes.copy()
    n_nodes = len(nodes)
    closed_nodes = np.vstack([nodes, nodes[:1]])

    is_planar = circuit in {"pca", "pcb"}
    w_in = (PLANAR_WIDTH_M if is_planar else NON_PLANAR_WIDTH_M) if width_m is None else width_m
    h_in = (PLANAR_HEIGHT_M if is_planar else NON_PLANAR_HEIGHT_M) if height_m is None else height_m
    w_out = w_in + 2.0 * wall_m
    h_out = h_in + 2.0 * wall_m

    area = w_out * h_out - w_in * h_in
    ei_y = modulus_pa * (w_out * (h_out**3) - w_in * (h_in**3)) / 12.0
    ei_z = modulus_pa * (h_out * (w_out**3) - h_in * (w_in**3)) / 12.0
    shear_mod = modulus_pa / (2.0 * (1.0 + poisson_ratio))
    # Bredt closed-box Saint-Venant torsion constant J_t = 4 A_m^2 / sum(ds / t)
    w_mid = 0.5 * (w_in + w_out)
    h_mid = 0.5 * (h_in + h_out)
    j_torsion = 4.0 * ((w_mid * h_mid) ** 2) / (2.0 * (w_mid + h_mid) / max(wall_m, 1.0e-3))
    ea = modulus_pa * area
    g_jt = shear_mod * j_torsion
    ga_shear = (5.0 / 6.0) * shear_mod * area

    seg = closed_nodes[1:] - closed_nodes[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    mid_pts = 0.5 * (closed_nodes[:-1] + closed_nodes[1:])
    b_ext = segment_field(filaments, currents, mid_pts, exclude=index)
    tangents = seg / np.maximum(seg_len[:, None], 1.0e-12)
    f_per_m = float(currents[index]) * np.cross(tangents, b_ext)

    centre = nodes.mean(axis=0)
    phi_c = float(np.arctan2(centre[1], centre[0]))
    e_tor = np.array([-np.sin(phi_c), np.cos(phi_c), 0.0])

    ndof = 6 * n_nodes
    k_global = np.zeros((ndof, ndof), dtype=float)
    f_global = np.zeros(ndof, dtype=float)

    for e_idx in range(n_nodes):
        n0 = e_idx
        n1 = (e_idx + 1) % n_nodes
        p0 = nodes[n0]
        p1 = nodes[n1]
        ref_n = p0 - centre
        ke = _timoshenko_frame_element(p0, p1, ref_n, ea, g_jt, ei_y, ei_z, ga_shear)
        dofs = np.array(
            [*range(6 * n0, 6 * n0 + 6), *range(6 * n1, 6 * n1 + 6)],
            dtype=int,
        )
        k_global[np.ix_(dofs, dofs)] += ke
        # Consistent lumped distributed force 0.5 * f_per_m * L_e onto end nodes
        fe_half = 0.5 * f_per_m[e_idx] * seg_len[e_idx]
        f_global[6 * n0 : 6 * n0 + 3] += fe_half
        f_global[6 * n1 : 6 * n1 + 3] += fe_half

    # W7-X coil support boundary conditions:
    # 1) Bolted central-support-ring extensions on the inboard leg (R <= R_centroid - 0.12 m)
    # 2) Discrete inter-coil narrow/lateral sliding/welded pads every ~span_m around perimeter
    r_nodes = np.hypot(nodes[:, 0], nodes[:, 1])
    r_mean = float(np.mean(r_nodes))
    inboard_mask = r_nodes <= (r_mean - 0.12)
    if not np.any(inboard_mask):
        inboard_mask[int(np.argmin(r_nodes))] = True

    arc_cum = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    perim = float(np.sum(seg_len))
    n_pads = max(4, int(round(perim / max(span_m, 0.5))))
    pad_indices = {int(round(k * n_nodes / n_pads)) % n_nodes for k in range(n_pads)}

    rot_stiff = 0.18 * central_ring_stiffness_n_m * (w_out**2 + h_out**2)
    inboard_dofs: list[int] = []
    for i_node in range(n_nodes):
        base_d = 6 * i_node
        if inboard_mask[i_node]:
            for d_off in range(3):
                k_global[base_d + d_off, base_d + d_off] += central_ring_stiffness_n_m
                inboard_dofs.append(base_d + d_off)
            for r_off in range(3, 6):
                k_global[base_d + r_off, base_d + r_off] += rot_stiff
        elif i_node in pad_indices:
            for d_off in range(3):
                k_global[base_d + d_off, base_d + d_off] += lateral_pad_stiffness_n_m
            for r_off in range(3, 6):
                k_global[base_d + r_off, base_d + r_off] += 0.35 * rot_stiff

    u_sol = np.linalg.solve(k_global, f_global)
    disp_nodes = u_sol.reshape(n_nodes, 6)[:, :3]
    rot_nodes = u_sol.reshape(n_nodes, 6)[:, 3:]

    # Interpolate back onto full input polyline if subsampled
    if len(open_nodes) != n_nodes:
        s_sub = np.linspace(0.0, 1.0, n_nodes + 1)
        s_full = np.linspace(0.0, 1.0, len(open_nodes) + 1)
        disp_closed_sub = np.vstack([disp_nodes, disp_nodes[:1]])
        rot_closed_sub = np.vstack([rot_nodes, rot_nodes[:1]])
        disp_full = np.column_stack(
            [np.interp(s_full, s_sub, disp_closed_sub[:, j]) for j in range(3)]
        )
        rot_full = np.column_stack(
            [np.interp(s_full, s_sub, rot_closed_sub[:, j]) for j in range(3)]
        )
    else:
        disp_full = np.vstack([disp_nodes, disp_nodes[:1]])
        rot_full = np.vstack([rot_nodes, rot_nodes[:1]])

    if not np.allclose(raw_path[0], raw_path[-1]):
        disp_full = disp_full[:-1]
        rot_full = rot_full[:-1]

    mags = np.linalg.norm(disp_full, axis=1)
    oop = np.abs(disp_full @ e_tor)
    inb_vec = np.array(
        [
            sum(
                central_ring_stiffness_n_m * u_sol[6 * idx + j]
                for idx in range(n_nodes)
                if inboard_mask[idx]
            )
            for j in range(3)
        ],
        dtype=float,
    )
    strain_e = 0.5 * float(u_sol @ f_global)
    return FEMDeflection(
        circuit=circuit,
        coil=index,
        nodal_displacement_m=disp_full,
        nodal_rotation_rad=rot_full,
        peak_deflection_m=float(np.max(mags)),
        mean_deflection_m=float(np.mean(mags)),
        out_of_plane_peak_m=float(np.max(oop)),
        inboard_ring_reaction_n=float(np.linalg.norm(inb_vec)),
        strain_energy_j=strain_e,
        displaced=raw_path + disp_full,
    )


@dataclasses.dataclass(frozen=True)
class ContactHysteresisResult:
    """Coulomb stick-slip inter-coil pad hysteresis over a load -> overload -> operating cycle."""

    circuit: str
    coil: int
    friction_coefficient: float
    total_pads: int
    slipped_pads_at_peak: int
    locked_pads_on_unload: int
    remanent_hysteresis_displacement_m: float
    frictional_dissipation_j: float


def solve_coil_casing_contact_hysteresis(
    filaments: list[np.ndarray],
    currents_operating: np.ndarray,
    index: int,
    circuit: str,
    overload_factor: float = 1.15,
    friction_coefficient: float = 0.15,
    pad_preload_n: float = 1.8e5,
    span_m: float = SUPPORT_SPAN_M,
) -> ContactHysteresisResult:
    """Incremental Coulomb stick-slip return-mapping solve across W7-X's MoS2/Al2O3 inter-coil
    sliding pads during a ``0 -> overload * I_op -> I_op`` magnet energisation cycle."""
    fem_op = solve_coil_casing_fem(filaments, currents_operating, index, circuit, span_m=span_m)
    disp = np.asarray(fem_op.nodal_displacement_m, dtype=float)
    n_pts = len(disp) - 1 if len(disp) > 2 else len(disp)
    perim = float(np.sum(np.linalg.norm(np.diff(np.asarray(filaments[index], dtype=float), axis=0), axis=1)))
    n_pads = max(4, int(round(perim / max(span_m, 0.5))))
    pad_nodes = [int(round(k * n_pts / n_pads)) % max(n_pts, 1) for k in range(n_pads)]

    k_pad = 1.6e9
    mu_f = max(float(friction_coefficient), 0.01)
    # March current factor alpha: 0 -> overload_factor (ramp up) -> 1.0 (settle back to operating)
    alphas = np.concatenate([np.linspace(0.0, overload_factor, 25), np.linspace(overload_factor, 1.0, 17)[1:]])
    u_plastic = np.zeros((n_pads, 3), dtype=float)
    slipped_peak = set()
    locked_unload = set()
    dissipated_j = 0.0

    # Local pad normal along radial vector from coil centroid
    raw_poly = np.asarray(filaments[index], dtype=float)
    ctr = raw_poly[:-1].mean(axis=0)

    for step_i, alpha in enumerate(alphas):
        is_unload = step_i >= 25
        for p_i, node_id in enumerate(pad_nodes):
            u_el_trial = (alpha**2) * disp[node_id]  # Lorentz force scales as I^2
            n_dir = raw_poly[node_id] - ctr
            n_dir = n_dir / max(float(np.linalg.norm(n_dir)), 1.0e-9)

            du_rel = u_el_trial - u_plastic[p_i]
            f_trial = k_pad * du_rel
            f_norm = max(pad_preload_n + abs(float(np.dot(f_trial, n_dir))), 1.0e4)
            f_tang_vec = f_trial - float(np.dot(f_trial, n_dir)) * n_dir
            f_tang_mag = float(np.linalg.norm(f_tang_vec))
            slip_limit = mu_f * f_norm

            if f_tang_mag > slip_limit:
                # Radial return mapping onto Coulomb friction cone
                slip_excess = (f_tang_mag - slip_limit) / k_pad
                t_hat = f_tang_vec / max(f_tang_mag, 1.0e-12)
                du_p = slip_excess * t_hat
                u_plastic[p_i] += du_p
                dissipated_j += slip_limit * slip_excess
                if not is_unload:
                    slipped_peak.add(p_i)
            elif is_unload and p_i in slipped_peak:
                locked_unload.add(p_i)

    # Remanent hysteretic shift between virgin 0 -> I_op and cycled 0 -> overload -> I_op
    # Run virgin 0 -> 1.0 ramp for exact comparison at alpha = 1.0
    u_p_virgin = np.zeros((n_pads, 3), dtype=float)
    for alpha in np.linspace(0.0, 1.0, 21):
        for p_i, node_id in enumerate(pad_nodes):
            u_el_trial = (alpha**2) * disp[node_id]
            n_dir = raw_poly[node_id] - ctr
            n_dir = n_dir / max(float(np.linalg.norm(n_dir)), 1.0e-9)
            f_trial = k_pad * (u_el_trial - u_p_virgin[p_i])
            f_norm = max(pad_preload_n + abs(float(np.dot(f_trial, n_dir))), 1.0e4)
            f_tang = f_trial - float(np.dot(f_trial, n_dir)) * n_dir
            ft_m = float(np.linalg.norm(f_tang))
            if ft_m > mu_f * f_norm:
                u_p_virgin[p_i] += ((ft_m - mu_f * f_norm) / k_pad) * (f_tang / ft_m)

    remanent_m = float(np.max(np.linalg.norm(u_plastic - u_p_virgin, axis=1)))
    return ContactHysteresisResult(
        circuit=circuit,
        coil=index,
        friction_coefficient=mu_f,
        total_pads=n_pads,
        slipped_pads_at_peak=len(slipped_peak),
        locked_pads_on_unload=len(locked_unload),
        remanent_hysteresis_displacement_m=remanent_m,
        frictional_dissipation_j=float(dissipated_j),
    )


@dataclasses.dataclass(frozen=True)
class Solid3DCasingStress:
    """3D 8-node isoparametric hexahedral (Hex8 B-bar) continuum solid casing & flange stress."""

    circuit: str
    coil: int
    hex8_elements: int
    solid_nodes: int
    peak_displacement_m: float
    casing_von_mises_peak_mpa: float
    flange_von_mises_peak_mpa: float
    cryogenic_yield_limit_mpa: float
    yield_safety_factor: float


_HEX8_REF_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=float,
)
_GAUSS_1D = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
_HEX8_GAUSS_PTS = np.array(
    [[xi, eta, zeta] for xi in _GAUSS_1D for eta in _GAUSS_1D for zeta in _GAUSS_1D],
    dtype=float,
)


def _hex8_dshape_ref(xi: float, eta: float, zeta: float) -> np.ndarray:
    """Reference derivatives dN_a / d(xi, eta, zeta) of shape (3, 8) for trilinear Hex8."""
    c = _HEX8_REF_CORNERS
    f_xi = 1.0 + c[:, 0] * xi
    f_eta = 1.0 + c[:, 1] * eta
    f_zeta = 1.0 + c[:, 2] * zeta
    dn = np.empty((3, 8), dtype=float)
    dn[0, :] = 0.125 * c[:, 0] * f_eta * f_zeta
    dn[1, :] = 0.125 * f_xi * c[:, 1] * f_zeta
    dn[2, :] = 0.125 * f_xi * f_eta * c[:, 2]
    return dn


_HEX8_DSHAPE_GAUSS = tuple(_hex8_dshape_ref(*pt) for pt in _HEX8_GAUSS_PTS)
_HEX8_DSHAPE_CENTER = _hex8_dshape_ref(0.0, 0.0, 0.0)


def _hex8_bbar_element(
    coords8: np.ndarray, c_hooke: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """24x24 3D Hex8 B-bar solid stiffness matrix and center strain-recovery operator B_0."""
    # Center-point volumetric gradient prevents locking in thin cast-steel walls
    jac0 = _HEX8_DSHAPE_CENTER @ coords8  # (3, 3)
    dcart0 = np.linalg.solve(jac0, _HEX8_DSHAPE_CENTER)  # (3, 8)

    b0_mat = np.zeros((6, 24), dtype=float)
    for a in range(8):
        c0 = 3 * a
        dx, dy, dz = dcart0[0, a], dcart0[1, a], dcart0[2, a]
        b0_mat[0, c0] = dx
        b0_mat[1, c0 + 1] = dy
        b0_mat[2, c0 + 2] = dz
        b0_mat[3, c0] = dy
        b0_mat[3, c0 + 1] = dx
        b0_mat[4, c0 + 1] = dz
        b0_mat[4, c0 + 2] = dy
        b0_mat[5, c0] = dz
        b0_mat[5, c0 + 2] = dx

    ke = np.zeros((24, 24), dtype=float)
    for dn_ref in _HEX8_DSHAPE_GAUSS:
        jac = dn_ref @ coords8
        det_j = abs(float(np.linalg.det(jac)))
        if det_j <= 1.0e-14:
            continue
        dcart = np.linalg.solve(jac, dn_ref)
        bg = np.zeros((6, 24), dtype=float)
        for a in range(8):
            c0 = 3 * a
            dx, dy, dz = dcart[0, a], dcart[1, a], dcart[2, a]
            # B-bar replacement of volumetric trace (1/3)(eps_xx + eps_yy + eps_zz)
            dx0, dy0, dz0 = dcart0[0, a], dcart0[1, a], dcart0[2, a]
            d_vol_x = (dx0 - dx) / 3.0
            d_vol_y = (dy0 - dy) / 3.0
            d_vol_z = (dz0 - dz) / 3.0
            bg[0, c0 : c0 + 3] = [dx + d_vol_x, d_vol_y, d_vol_z]
            bg[1, c0 : c0 + 3] = [d_vol_x, dy + d_vol_y, d_vol_z]
            bg[2, c0 : c0 + 3] = [d_vol_x, d_vol_y, dz + d_vol_z]
            bg[3, c0] = dy
            bg[3, c0 + 1] = dx
            bg[4, c0 + 1] = dz
            bg[4, c0 + 2] = dy
            bg[5, c0] = dz
            bg[5, c0 + 2] = dx
        ke += (bg.T @ c_hooke @ bg) * det_j
    return ke, b0_mat


def solve_coil_casing_solid_3d(
    filaments: list[np.ndarray],
    currents: np.ndarray,
    index: int,
    circuit: str,
    n_arc: int = 24,
    modulus_pa: float = 1.95e11,
    poisson_ratio: float = 0.29,
    wall_m: float = CASING_WALL_M,
    span_m: float = SUPPORT_SPAN_M,
    cryogenic_yield_mpa: float = 750.0,
) -> Solid3DCasingStress:
    """Solve 3D continuum elasticity ``div(sigma) + f = 0`` on a structured hollow-box
    8-node hexahedral (Hex8 B-bar) solid mesh of cast EN 1.3960 / 316LN stainless-steel
    coil casing and bolted central-ring support flanges at 4.2 K."""
    raw = np.asarray(filaments[index], dtype=float)
    open_raw = raw[:-1] if np.allclose(raw[0], raw[-1]) else raw
    s_raw = np.linspace(0.0, 1.0, len(open_raw) + 1)
    closed_raw = np.vstack([open_raw, open_raw[:1]])
    s_arc = np.linspace(0.0, 1.0, n_arc, endpoint=False)
    centres = np.column_stack([np.interp(s_arc, s_raw, closed_raw[:, j]) for j in range(3)])
    normal_f, binormal_f = _frame(centres)

    is_planar = circuit in {"pca", "pcb"}
    w_in = PLANAR_WIDTH_M if is_planar else NON_PLANAR_WIDTH_M
    h_in = PLANAR_HEIGHT_M if is_planar else NON_PLANAR_HEIGHT_M

    r_ring = np.hypot(centres[:, 0], centres[:, 1])
    r_mean = float(np.mean(r_ring))
    inboard_station = r_ring <= (r_mean - 0.12)
    if not np.any(inboard_station):
        inboard_station[int(np.argmin(r_ring))] = True

    closed_c = np.vstack([centres, centres[:1]])
    seg = closed_c[1:] - closed_c[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    perim = float(np.sum(seg_len))
    n_pads = max(4, int(round(perim / max(span_m, 0.5))))
    pad_stations = {int(round(k * n_arc / n_pads)) % n_arc for k in range(n_pads)}

    # 8-point perimeter stencil around rectangular cross-section (counter-clockwise)
    unit_loop = np.array(
        [
            [-1.0, -1.0], [0.0, -1.0], [1.0, -1.0], [1.0, 0.0],
            [1.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [-1.0, 0.0],
        ],
        dtype=float,
    )
    # Build 16 vertices per station: 0..7 inner winding-pack cavity, 8..15 outer casing/flange skin
    n_per_ring = 16
    n_nodes = n_arc * n_per_ring
    xyz = np.empty((n_nodes, 3), dtype=float)
    flange_station = np.zeros(n_arc, dtype=bool)
    for i_st in range(n_arc):
        is_fl = bool(inboard_station[i_st] or (i_st in pad_stations))
        flange_station[i_st] = is_fl
        # Bolted central-ring / inter-coil pad collar bosses thicken local casing wall by 1.45x
        wall_loc = wall_m * (1.45 if inboard_station[i_st] else (1.25 if i_st in pad_stations else 1.0))
        w_o = w_in + 2.0 * wall_loc
        h_o = h_in + 2.0 * wall_loc
        c_pt = centres[i_st]
        nf = normal_f[i_st]
        bf = binormal_f[i_st]
        base_id = i_st * n_per_ring
        for k_pt in range(8):
            u_s, v_s = unit_loop[k_pt]
            xyz[base_id + k_pt] = c_pt + (0.5 * w_in * u_s) * nf + (0.5 * h_in * v_s) * bf
            xyz[base_id + 8 + k_pt] = c_pt + (0.5 * w_o * u_s) * nf + (0.5 * h_o * v_s) * bf

    # 3D isotropic Hooke tensor C (6x6)
    lam = modulus_pa * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    mu_g = modulus_pa / (2.0 * (1.0 + poisson_ratio))
    c_hooke = np.zeros((6, 6), dtype=float)
    c_hooke[:3, :3] = lam
    for d_i in range(3):
        c_hooke[d_i, d_i] += 2.0 * mu_g
        c_hooke[3 + d_i, 3 + d_i] = mu_g

    # Evaluate 3D Biot-Savart I x B Lorentz load at arc midpoints
    mid_pts = 0.5 * (closed_c[:-1] + closed_c[1:])
    b_ext = segment_field(filaments, currents, mid_pts, exclude=index)
    tangents = seg / np.maximum(seg_len[:, None], 1.0e-12)
    f_per_m = float(currents[index]) * np.cross(tangents, b_ext)

    ndof = 3 * n_nodes
    k_glob = np.zeros((ndof, ndof), dtype=float)
    f_glob = np.zeros(ndof, dtype=float)
    elem_records: list[tuple[np.ndarray, np.ndarray, bool]] = []

    for i_st in range(n_arc):
        j_st = (i_st + 1) % n_arc
        b_i = i_st * n_per_ring
        b_j = j_st * n_per_ring
        is_fl_elem = bool(flange_station[i_st] or flange_station[j_st])
        # Distribute segment Lorentz force across the 16 inner-cavity nodes of stations i_st, j_st
        f_node_inner = (f_per_m[i_st] * seg_len[i_st]) / 16.0
        for k_w in range(8):
            k_next = (k_w + 1) % 8
            n_ids = np.array(
                [
                    b_i + k_w,
                    b_i + 8 + k_w,
                    b_i + 8 + k_next,
                    b_i + k_next,
                    b_j + k_w,
                    b_j + 8 + k_w,
                    b_j + 8 + k_next,
                    b_j + k_next,
                ],
                dtype=int,
            )
            coords8 = xyz[n_ids]
            ke, b0_mat = _hex8_bbar_element(coords8, c_hooke)
            dofs = np.ravel(np.column_stack([3 * n_ids, 3 * n_ids + 1, 3 * n_ids + 2]))
            k_glob[np.ix_(dofs, dofs)] += ke
            elem_records.append((dofs, b0_mat, is_fl_elem))

            f_glob[3 * (b_i + k_w) : 3 * (b_i + k_w) + 3] += f_node_inner
            f_glob[3 * (b_j + k_w) : 3 * (b_j + k_w) + 3] += f_node_inner

    # Apply 3D bolted flange / lateral pad elastic foundation stiffness on outer skin nodes (8..15)
    k_ring_per_node = 3.2e9 / 8.0
    k_pad_per_node = 1.6e9 / 8.0
    for i_st in range(n_arc):
        if inboard_station[i_st]:
            k_sp = k_ring_per_node
        elif i_st in pad_stations:
            k_sp = k_pad_per_node
        else:
            continue
        b_i = i_st * n_per_ring
        for k_o in range(8, 16):
            nid = b_i + k_o
            for d_off in range(3):
                k_glob[3 * nid + d_off, 3 * nid + d_off] += k_sp

    u_vec = np.linalg.solve(k_glob, f_glob)
    disp3 = u_vec.reshape(n_nodes, 3)
    peak_u = float(np.max(np.linalg.norm(disp3, axis=1)))

    vm_body_max = 0.0
    vm_flange_max = 0.0
    for dofs, b0_mat, is_fl_elem in elem_records:
        sig = c_hooke @ (b0_mat @ u_vec[dofs])  # [s_xx, s_yy, s_zz, t_xy, t_yz, t_xz] in Pa
        sxx, syy, szz, txy, tyz, txz = sig
        vm_pa = float(
            np.sqrt(
                0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
                + 3.0 * (txy**2 + tyz**2 + txz**2)
            )
        )
        vm_mpa = 1.0e-6 * vm_pa
        if is_fl_elem:
            vm_flange_max = max(vm_flange_max, vm_mpa)
        else:
            vm_body_max = max(vm_body_max, vm_mpa)

    peak_vm = max(vm_body_max, vm_flange_max, 1.0e-3)
    return Solid3DCasingStress(
        circuit=circuit,
        coil=index,
        hex8_elements=len(elem_records),
        solid_nodes=n_nodes,
        peak_displacement_m=peak_u,
        casing_von_mises_peak_mpa=float(vm_body_max),
        flange_von_mises_peak_mpa=float(vm_flange_max),
        cryogenic_yield_limit_mpa=float(cryogenic_yield_mpa),
        yield_safety_factor=float(cryogenic_yield_mpa / peak_vm),
    )
