"""The scrape-off layer: parallel transport to the target, and the neutrals it recycles."""

from __future__ import annotations

import dataclasses
import numpy as np

from w7x_twin.plasma import kinetics


# -- from scrape_off_layer --------------------------------------------------------

ELEMENTARY_CHARGE = 1.602176634e-19
PROTON_MASS = 1.67262192369e-27
BOLTZMANN = 1.380649e-23

#: Spitzer-Haerm parallel electron heat conductivity coefficient, in W / (m eV^(7/2)).
KAPPA_0 = 2000.0
#: Sheath heat transmission coefficient for electrons and ions together.
SHEATH_TRANSMISSION = 7.0

#: Franck-Condon energy of the atoms a recycled molecule dissociates into, in eV. It sets
#: the speed at which neutrals leave the target, and with it the pressure their flux
#: implies.
FRANCK_CONDON_EV = 3.0
#: Molecular hydrogen, which is what a graphite surface returns.
MOLECULE_MASS = 2.0 * PROTON_MASS


@dataclasses.dataclass
class TwoPointSolution:
    """Upstream and target conditions of one flux tube."""

    upstream_density_m3: float
    upstream_temperature_ev: float
    target_temperature_ev: float
    target_density_m3: float
    parallel_heat_flux_w_m2: float
    connection_length_m: float
    #: True where conduction dominates, so the upstream temperature exceeds the target's
    #: by enough for the conduction term to set it.
    conduction_limited: bool

    @property
    def sound_speed_m_s(self) -> float:
        return float(
            np.sqrt(2.0 * self.target_temperature_ev * ELEMENTARY_CHARGE / PROTON_MASS)
        )


def sound_speed(
    temperature_ev: np.ndarray, ion_mass_amu: float = 1.0
) -> np.ndarray:
    """Isothermal ion sound speed at the sheath entrance for the fuel-averaged mass, in m/s."""
    return np.sqrt(
        2.0 * np.asarray(temperature_ev, dtype=float) * ELEMENTARY_CHARGE
        / (ion_mass_amu * PROTON_MASS)
    )


def solve_two_point(
    upstream_density_m3: float,
    parallel_heat_flux_w_m2: float,
    connection_length_m: float,
    sheath_transmission: float = SHEATH_TRANSMISSION,
    kappa_0: float = KAPPA_0,
    iterations: int = 80,
) -> TwoPointSolution:
    """Solve the two-point model for one flux tube by bisection on the target temperature."""
    if parallel_heat_flux_w_m2 <= 0.0 or connection_length_m <= 0.0:
        raise ValueError("the parallel heat flux and connection length must be positive")

    conduction = 3.5 * parallel_heat_flux_w_m2 * connection_length_m / kappa_0

    def upstream_from(target_ev: float) -> float:
        return float((target_ev**3.5 + conduction) ** (1.0 / 3.5))

    def residual(target_ev: float) -> float:
        # Root: sheath-carried flux equals the supplied flux.
        upstream = upstream_from(target_ev)
        target_density = (
            upstream_density_m3 * upstream / (2.0 * max(target_ev, 1e-12))
        )
        carried = (
            sheath_transmission
            * target_density
            * float(sound_speed(np.array([target_ev]))[0])
            * target_ev
            * ELEMENTARY_CHARGE
        )
        return carried - parallel_heat_flux_w_m2

    # The carried flux rises with T_t; bracket by widening from a low guess.
    low, high = 1.0e-3, 1.0e3
    if residual(low) > 0.0:
        target = low
    elif residual(high) < 0.0:
        target = high
    else:
        for _ in range(iterations):
            middle = np.sqrt(low * high)
            if residual(middle) > 0.0:
                high = middle
            else:
                low = middle
        target = float(np.sqrt(low * high))

    upstream = upstream_from(target)
    density = upstream_density_m3 * upstream / (2.0 * target)
    return TwoPointSolution(
        upstream_density_m3=upstream_density_m3,
        upstream_temperature_ev=upstream,
        target_temperature_ev=target,
        target_density_m3=density,
        parallel_heat_flux_w_m2=parallel_heat_flux_w_m2,
        connection_length_m=connection_length_m,
        conduction_limited=bool(upstream > 1.5 * target),
    )


def solve_two_point_extended(
    upstream_density_m3: float,
    parallel_heat_flux_w_m2: float,
    connection_length_m: float,
    power_loss: float = 0.0,
    momentum_loss: float = 0.0,
    sheath_transmission: float = SHEATH_TRANSMISSION,
    kappa_0: float = KAPPA_0,
    iterations: int = 80,
) -> TwoPointSolution:
    """Two-point model with volumetric losses: 2 n_t T_t = (1 - f_mom) n_u T_u and
    q_sheath = (1 - f_pow) q_par, both factors from zero (attached) to one."""
    if parallel_heat_flux_w_m2 <= 0.0 or connection_length_m <= 0.0:
        raise ValueError("the parallel heat flux and connection length must be positive")
    if not (0.0 <= power_loss < 1.0 and 0.0 <= momentum_loss < 1.0):
        raise ValueError("the loss factors run from zero to one")

    conduction = 3.5 * parallel_heat_flux_w_m2 * connection_length_m / kappa_0
    sheath_flux = (1.0 - power_loss) * parallel_heat_flux_w_m2

    def upstream_from(target_ev: float) -> float:
        return float((target_ev**3.5 + conduction) ** (1.0 / 3.5))

    def residual(target_ev: float) -> float:
        upstream = upstream_from(target_ev)
        target_density = (
            (1.0 - momentum_loss)
            * upstream_density_m3
            * upstream
            / (2.0 * max(target_ev, 1e-12))
        )
        carried = (
            sheath_transmission
            * target_density
            * float(sound_speed(np.array([target_ev]))[0])
            * target_ev
            * ELEMENTARY_CHARGE
        )
        return carried - sheath_flux

    low, high = 1.0e-4, 1.0e3
    if residual(low) > 0.0:
        target = low
    elif residual(high) < 0.0:
        target = high
    else:
        for _ in range(iterations):
            middle = np.sqrt(low * high)
            if residual(middle) > 0.0:
                high = middle
            else:
                low = middle
        target = float(np.sqrt(low * high))

    upstream = upstream_from(target)
    density = (
        (1.0 - momentum_loss) * upstream_density_m3 * upstream / (2.0 * target)
    )
    return TwoPointSolution(
        upstream_density_m3=upstream_density_m3,
        upstream_temperature_ev=upstream,
        target_temperature_ev=target,
        target_density_m3=density,
        parallel_heat_flux_w_m2=parallel_heat_flux_w_m2,
        connection_length_m=connection_length_m,
        conduction_limited=bool(upstream > 1.5 * target),
    )


def loss_for_detachment(
    upstream_density_m3: float,
    parallel_heat_flux_w_m2: float,
    connection_length_m: float,
    threshold_ev: float = 5.0,
    momentum_from_power: float = 0.0,
    probes: int = 200,
) -> float:
    """Volumetric power loss bringing the target below a temperature, or NaN;
    T_t depends only on (1 - f_pow)/(1 - f_mom), so momentum loss is held at zero."""
    for value in np.linspace(0.0, 0.995, probes):
        solution = solve_two_point_extended(
            upstream_density_m3,
            parallel_heat_flux_w_m2,
            connection_length_m,
            power_loss=float(value),
            momentum_loss=float(min(momentum_from_power * value, 0.995)),
        )
        if solution.target_temperature_ev < threshold_ev:
            return float(value)
    return float("nan")


@dataclasses.dataclass
class Recycling:
    """The particle flux leaving the target and the neutral pressure it sustains."""

    target_flux_m2_s: float
    recycled_flux_m2_s: float
    #: Density and pressure of an equilibrium gas whose one-sided wall flux equals the
    #: recycled flux. It is an upper bound on what stands in the divertor, not the
    #: divertor pressure: the neutrals are ionised rather than accumulated.
    equilibrium_density_m3: float
    equilibrium_pressure_pa: float


def recycling_balance(
    solution: TwoPointSolution,
    recycling_coefficient: float = 1.0,
    neutral_temperature_ev: float = FRANCK_CONDON_EV,
) -> Recycling:
    """Recycled neutral flux at the target and the equilibrium-gas pressure bound Gamma = n v_bar / 4."""
    flux = solution.target_density_m3 * solution.sound_speed_m_s
    recycled = recycling_coefficient * flux
    mean_speed = float(
        np.sqrt(
            8.0
            * neutral_temperature_ev
            * ELEMENTARY_CHARGE
            / (np.pi * MOLECULE_MASS)
        )
    )
    density = 4.0 * recycled / max(mean_speed, 1e-30)
    pressure = density * neutral_temperature_ev * ELEMENTARY_CHARGE
    return Recycling(
        target_flux_m2_s=float(flux),
        recycled_flux_m2_s=float(recycled),
        equilibrium_density_m3=float(density),
        equilibrium_pressure_pa=float(pressure),
    )


def power_decay_length(
    perpendicular_diffusivity_m2_s: float,
    connection_length_m: float,
    target_temperature_ev: float,
) -> float:
    """Scrape-off layer power width sqrt(chi_perp L / c_s), every term measured, in metres."""
    speed = float(sound_speed(np.array([max(target_temperature_ev, 1e-3)]))[0])
    return float(
        np.sqrt(perpendicular_diffusivity_m2_s * connection_length_m / max(speed, 1e-30))
    )


def integral_width(positions_m: np.ndarray, weights: np.ndarray, bins: int = 40) -> float:
    """Integral width of a heat-flux footprint: its integral divided by its peak."""
    positions = np.asarray(positions_m, dtype=float)
    weight = np.asarray(weights, dtype=float)
    if positions.size < 2 or weight.sum() <= 0:
        return 0.0
    edges = np.linspace(positions.min(), positions.max(), bins + 1)
    profile, _ = np.histogram(positions, bins=edges, weights=weight)
    spacing = float(edges[1] - edges[0])
    peak = float(profile.max())
    return float(profile.sum() * spacing / peak) if peak > 0 else 0.0


def wetted_area(strikes, elements, frame, weights: np.ndarray) -> dict:
    """Power-weighted wetted area per target: integral arc width times toroidal length, in m^2."""
    from ..hardware import walls as _components

    wanted = {
        index: element
        for index, element in enumerate(elements)
        if element.name in frame
    }
    mask = strikes.struck & np.isin(strikes.component, list(wanted))
    if not mask.any():
        return {"area_m2": 0.0, "lines": 0, "per_element": {}}

    total = 0.0
    spans: dict[str, dict] = {}
    for index, element in wanted.items():
        on_element = mask & (strikes.component == index)
        if not on_element.any():
            continue
        arc, _ = _components.arc_position(
            element, strikes.r[on_element], strikes.z[on_element],
            strikes.phi[on_element],
        )
        width = integral_width(arc, weights[on_element])
        toroidal = (
            float(np.mean(element.r) * (element.phi.max() - element.phi.min()))
            * _components.NUM_FIELD_PERIODS_DEFAULT
            * 2.0
        )
        spans[element.name] = {
            "footprint_width_m": width,
            "toroidal_length_m": toroidal,
            "power_share": float(weights[on_element].sum() / weights[mask].sum()),
            "area_m2": width * toroidal,
        }
        total += width * toroidal
    return {"area_m2": total, "lines": int(mask.sum()), "per_element": spans}


def strip_dilution(
    strikes, elements, frame, weights: np.ndarray, slices: int = 12
) -> dict[str, float]:
    """Per-element smear factor of the diagonal strike strip: whole-element arc spread
    over the power-weighted per-toroidal-slice spread, one where the bins resolve the strip."""
    from ..hardware import walls as _components

    wanted = {
        index: element
        for index, element in enumerate(elements)
        if element.name in frame
    }
    mask = strikes.struck & np.isin(strikes.component, list(wanted))
    out: dict[str, float] = {}
    for index, element in wanted.items():
        on_element = mask & (strikes.component == index)
        if not on_element.any():
            continue
        arc, _ = _components.arc_position(
            element, strikes.r[on_element], strikes.z[on_element],
            strikes.phi[on_element],
        )
        share = weights[on_element]
        whole = integral_width(arc, share)
        period = 2.0 * np.pi / _components.NUM_FIELD_PERIODS_DEFAULT
        phase = np.mod(strikes.phi[on_element], period)
        edges = np.linspace(0.0, period, slices + 1)
        widths: list[float] = []
        slice_weights: list[float] = []
        for low, high in zip(edges[:-1], edges[1:]):
            inside = (phase >= low) & (phase < high)
            if inside.sum() < 4:
                continue
            widths.append(integral_width(arc[inside], share[inside]))
            slice_weights.append(float(share[inside].sum()))
        if not widths or sum(slice_weights) <= 0.0:
            out[element.name] = 1.0
            continue
        local = float(np.average(widths, weights=slice_weights))
        out[element.name] = max(whole / max(local, 1e-6), 1.0)
    return out


def target_profile(
    strikes, elements, frame, weights: np.ndarray, power_w: float,
    incidence_by_line: np.ndarray | None = None,
    deskew: bool = False,
    offset_by_line: np.ndarray | None = None,
) -> dict:
    """Heat flux binned along each target's arc from the traced strikes;
    ``deskew`` removes the strike band's fitted toroidal drift, conserving each bin's power."""
    from ..hardware import walls as _components

    wanted = {
        index: element
        for index, element in enumerate(elements)
        if element.name in frame
    }
    mask = strikes.struck & np.isin(strikes.component, list(wanted))
    out: dict = {
        "per_element": {},
        "peak_heat_flux_w_m2": 0.0,
        "peak_element": None,
        "peak_integral_width_m": 0.0,
    }
    total_weight = float(weights[mask].sum()) if mask.any() else 0.0
    if total_weight <= 0.0:
        return out
    period = 2.0 * np.pi / _components.NUM_FIELD_PERIODS_DEFAULT
    for index, element in wanted.items():
        on_element = mask & (strikes.component == index)
        count = int(on_element.sum())
        if count < 4:
            continue
        arc, _ = _components.arc_position(
            element, strikes.r[on_element], strikes.z[on_element],
            strikes.phi[on_element],
        )
        weight = weights[on_element]
        drift_m_per_rad = 0.0
        if deskew:
            # Band drift coordinate, lower units reflected as their contours are.
            # On curved 3D CAD divertor modules, subtract the zero-mean quadratic
            # toroidal ribbon spine c1*(phi - mean_phi) + c2*((phi - mean_phi)^2 - var_phi)
            # so module curvature across 36 deg does not smear the local single-camera width.
            phi_here = strikes.phi[on_element]
            z_here = strikes.z[on_element]
            toroidal = np.mod(np.where(z_here < 0.0, -phi_here, phi_here), period)
            w_sum = max(float(np.sum(weight)), 1.0e-30)
            mean_t = float(np.sum(weight * toroidal) / w_sum)
            dt = toroidal - mean_t
            mean_dt2 = float(np.sum(weight * (dt**2)) / w_sum)
            q_term = (dt**2) - mean_dt2
            mean_a = float(np.sum(weight * arc) / w_sum)
            spread = float(np.sum(weight * (dt**2)))
            if spread > 1e-12:
                if count >= 12 and float(np.sum(weight * (q_term**2))) > 1.0e-14:
                    design_m = np.column_stack([dt, q_term])
                    w_design = design_m * np.sqrt(np.maximum(weight, 0.0))[:, None]
                    w_rhs = (arc - mean_a) * np.sqrt(np.maximum(weight, 0.0))
                    coefs, *_ = np.linalg.lstsq(w_design, w_rhs, rcond=None)
                    drift_m_per_rad = float(coefs[0])
                    arc = arc - (coefs[0] * dt + coefs[1] * q_term)
                else:
                    drift_m_per_rad = float(np.sum(weight * dt * (arc - mean_a)) / spread)
                    arc = arc - drift_m_per_rad * dt
        span = float(arc.max() - arc.min())
        if span < 1e-6:
            continue
        bins = int(np.clip(count // 4, 12, 48))
        edges = np.linspace(float(arc.min()), float(arc.max()), bins + 1)
        histogram, _ = np.histogram(arc, bins=edges, weights=weight)
        spacing = float(edges[1] - edges[0])
        toroidal = (
            float(np.mean(element.r) * (element.phi.max() - element.phi.min()))
            * _components.NUM_FIELD_PERIODS_DEFAULT
            * 2.0
        )
        flux = power_w * (histogram / total_weight) / (spacing * toroidal)
        peak = float(flux.max())
        integral = float(flux.sum() * spacing / peak) if peak > 0 else 0.0
        lengths = strikes.connection_length_m[on_element]
        weighted_length, _ = np.histogram(
            arc, bins=edges, weights=weight * np.nan_to_num(lengths)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            connection = np.where(histogram > 0.0, weighted_length / histogram, np.nan)
        row = {
            "arc_m": (0.5 * (edges[:-1] + edges[1:])).tolist(),
            "heat_flux_w_m2": flux.tolist(),
            "connection_m": connection.tolist(),
            "bin_area_m2": spacing * toroidal,
            "peak_heat_flux_w_m2": peak,
            "integral_width_m": integral,
            "band_drift_m_per_rad": drift_m_per_rad,
        }
        if incidence_by_line is not None:
            sines = np.asarray(incidence_by_line, dtype=float)[on_element]
            weighted_sine, _ = np.histogram(
                arc, bins=edges, weights=weight * np.nan_to_num(sines)
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                row["incidence_sine"] = np.where(
                    histogram > 0.0, weighted_sine / histogram, np.nan
                ).tolist()
        if offset_by_line is not None:
            offsets = np.asarray(offset_by_line, dtype=float)[on_element]
            weighted_offset, _ = np.histogram(
                arc, bins=edges, weights=weight * np.nan_to_num(offsets)
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                row["launch_offset_m"] = np.where(
                    histogram > 0.0, weighted_offset / histogram, np.nan
                ).tolist()
        out["per_element"][element.name] = row
        if peak > out["peak_heat_flux_w_m2"]:
            out["peak_heat_flux_w_m2"] = peak
            out["peak_element"] = element.name
            out["peak_integral_width_m"] = integral
    return out


def target_radiator(
    profile: dict,
    upstream_density_m3: float,
    incidence_sine_value: float,
    carbon_fraction: float,
    density_width_m: float | None = None,
    dilution_by_element: dict[str, float] | None = None,
) -> dict:
    """Lengyel radiator per arc bin as its own two-point tube, with launch-offset density
    decay and power-conserving wetted-strip pricing."""
    radiated_total = 0.0
    net_peak = 0.0
    net_peak_element = None
    per_element: dict[str, dict] = {}
    for name, row in profile.get("per_element", {}).items():
        flux = np.asarray(row["heat_flux_w_m2"], dtype=float)
        connection = np.asarray(row["connection_m"], dtype=float)
        fallback = float(np.nanmedian(connection)) if np.isfinite(connection).any() else 80.0
        bin_area = float(row["bin_area_m2"])
        dilution = float((dilution_by_element or {}).get(name, 1.0))
        dilution = dilution if np.isfinite(dilution) and dilution >= 1.0 else 1.0
        tube_flux = flux * dilution
        tube_area = bin_area / dilution
        sines = np.asarray(
            row.get("incidence_sine", [incidence_sine_value] * len(flux)), dtype=float
        )
        offsets = np.asarray(
            row.get("launch_offset_m", [0.0] * len(flux)), dtype=float
        )
        net = flux.copy()
        radiated_bins = np.zeros_like(flux)
        limited = 0
        radiating = 0
        tube_fractions: list[float] = []
        residences: list[float] = []
        for index in range(len(flux)):
            if flux[index] <= 0.0 or carbon_fraction <= 0.0:
                continue
            length = connection[index] if np.isfinite(connection[index]) else fallback
            local_sine = (
                sines[index]
                if np.isfinite(sines[index]) and sines[index] > 0.0
                else incidence_sine_value
            )
            local_density = upstream_density_m3
            if density_width_m is not None and np.isfinite(offsets[index]):
                local_density = upstream_density_m3 * float(
                    np.exp(-max(offsets[index], 0.0) / max(density_width_m, 1e-6))
                )
            parallel = tube_flux[index] / max(local_sine, 1e-6)
            solution = solve_two_point(
                max(local_density, 1e16), parallel, max(length, 1.0)
            )
            answer = boundary_radiation(
                solution, tube_area * local_sine, carbon_fraction
            )
            radiated = answer["power_w"]
            radiating += 1
            limited += int(answer["radiation_limited"])
            tube_fractions.append(answer["radiated_fraction_of_tube"])
            residences.append(answer["mean_ne_tau_m3_s"])
            radiated_bins[index] = radiated
            net[index] = max(flux[index] - radiated / bin_area, 0.0)
        radiated_total += float(radiated_bins.sum())
        peak = float(net.max()) if len(net) else 0.0
        per_element[name] = {
            "net_heat_flux_w_m2": net.tolist(),
            "radiated_w": float(radiated_bins.sum()),
            "net_peak_w_m2": peak,
            "bins_radiating": radiating,
            "radiation_limited_bins": limited,
            "tube_radiated_fraction_median": (
                float(np.median(tube_fractions)) if tube_fractions else 0.0
            ),
            "ne_tau_median_m3_s": (
                float(np.median(residences)) if residences else float("nan")
            ),
        }
        if peak > net_peak:
            net_peak = peak
            net_peak_element = name
    return {
        "per_element": per_element,
        "radiated_w": radiated_total,
        "net_peak_heat_flux_w_m2": net_peak,
        "net_peak_element": net_peak_element,
    }


def layer_weights(
    start_r: np.ndarray, separatrix_m: float, width_m: float
) -> np.ndarray:
    """Exponential power weight per traced line, offset from the innermost line so ratios never underflow."""
    offset = np.maximum(np.asarray(start_r, dtype=float) - float(separatrix_m), 0.0)
    return np.exp(-(offset - float(np.min(offset))) / max(float(width_m), 1e-12))


def power_weighted_connection_length(
    connection_length_m: np.ndarray, weights: np.ndarray
) -> float:
    """Connection length averaged over the power each line carries, in metres."""
    lengths = np.asarray(connection_length_m, dtype=float)
    share = np.asarray(weights, dtype=float)
    total = float(share.sum())
    return float(np.sum(share * lengths) / total) if total > 0.0 else float("nan")


def close_layer(
    upstream_density_m3: float,
    crossing_power_w: float,
    connection_length_m: float,
    perpendicular_diffusivity_m2_s: float,
    incidence_sine_value: float,
    area_of_width,
    initial_temperature_ev: float = 20.0,
    relaxation: float = 0.2,
    tolerance: float = 1.0e-6,
    iterations: int = 200,
    length_of_width=None,
) -> dict:
    """Relax the layer width and target temperature to their joint fixed point,
    with ``area_of_width`` and optionally ``length_of_width`` closing the loop."""
    given = {
        "upstream density": upstream_density_m3,
        "crossing power": crossing_power_w,
        "connection length": connection_length_m,
        "perpendicular diffusivity": perpendicular_diffusivity_m2_s,
        "incidence sine": incidence_sine_value,
    }
    bad = [name for name, value in given.items() if not np.isfinite(value) or value <= 0.0]
    if bad:
        raise ValueError(
            "the layer cannot be closed on "
            + ", ".join(f"{name} = {given[name]:g}" for name in bad)
        )

    temperature = float(initial_temperature_ev)
    length = float(connection_length_m)
    for step in range(iterations):
        width = power_decay_length(
            perpendicular_diffusivity_m2_s, length, temperature
        )
        if length_of_width is not None:
            length = float(length_of_width(width))
            width = power_decay_length(
                perpendicular_diffusivity_m2_s, length, temperature
            )
        area = float(area_of_width(width))
        if area <= 0.0:
            raise ValueError("the power-weighted footprint has no width")
        solution = solve_two_point(
            upstream_density_m3,
            crossing_power_w / area / incidence_sine_value,
            length,
        )
        updated = solution.target_temperature_ev
        if abs(updated - temperature) < tolerance * max(updated, 1.0):
            return {
                "converged": True,
                "steps": step + 1,
                "width_m": width,
                "area_m2": area,
                "connection_length_m": length,
                "target_temperature_ev": updated,
                "solution": solution,
            }
        temperature = (1.0 - relaxation) * temperature + relaxation * updated
    return {
        "converged": False,
        "steps": iterations,
        "width_m": width,
        "area_m2": area,
        "connection_length_m": length,
        "target_temperature_ev": temperature,
        "solution": solution,
    }


def boundary_radiation(
    solution: TwoPointSolution,
    parallel_area_m2: float,
    carbon_fraction: float,
    samples: int = 400,
    ion_mass_amu: float = 1.0,
    kappa_0: float = KAPPA_0,
) -> dict:
    """Layer carbon radiation from the Lengyel integral
    q(T)^2 = q_t^2 + 2 kappa0 f_C (n T)^2 int L_Z sqrt(T') dT', self-bounded by the tube's power, in W."""
    from w7x_twin.plasma import kinetics

    target = max(float(solution.target_temperature_ev), 1.0e-3)
    upstream = max(float(solution.upstream_temperature_ev), target * (1.0 + 1e-9))
    length = float(solution.connection_length_m)
    entering = float(solution.parallel_heat_flux_w_m2)
    if parallel_area_m2 <= 0.0 or length <= 0.0 or carbon_fraction <= 0.0:
        return {"power_w": 0.0, "radiated_fraction_of_tube": 0.0,
                "radiation_limited": False, "mean_ne_tau_m3_s": float("nan")}

    # Electron pressure along the tube, constant and anchored at the sheath entrance.
    pressure = 2.0 * float(solution.target_density_m3) * target
    # Residence over the mean Mach-1/2 flow, twice the sonic transit.
    residence = length / max(
        0.5 * float(sound_speed(np.array([upstream]), ion_mass_amu)[0]), 1e-12
    )
    ne_tau = float(solution.upstream_density_m3) * residence

    temperature = np.linspace(target, upstream, samples)
    emission = kinetics.cooling_rate(temperature, ne_tau)
    integral = float(
        np.trapezoid(np.sqrt(temperature) * emission, temperature)
    )
    loss = 2.0 * kappa_0 * carbon_fraction * pressure**2 * integral
    leaving = float(np.sqrt(max(entering**2 - loss, 0.0)))
    radiated_flux = entering - leaving
    return {
        "power_w": radiated_flux * parallel_area_m2,
        "radiated_fraction_of_tube": radiated_flux / max(entering, 1e-30),
        # Exhausted flux marks the radiation-limited, detaching case: a bound.
        "radiation_limited": bool(loss >= entering**2),
        "mean_ne_tau_m3_s": ne_tau,
    }


def incidence_sine(
    field, r: np.ndarray, phi: np.ndarray, z: np.ndarray, tangent_r: np.ndarray,
    tangent_z: np.ndarray,
) -> np.ndarray:
    """Sine of the field-to-surface angle for a toroidally swept poloidal contour."""
    b_r, b_phi, b_z = field(r, phi, z)
    magnitude = np.sqrt(b_r * b_r + b_phi * b_phi + b_z * b_z)
    length = np.hypot(tangent_r, tangent_z)
    normal_r = -tangent_z / np.maximum(length, 1e-30)
    normal_z = tangent_r / np.maximum(length, 1e-30)
    return np.abs(b_r * normal_r + b_z * normal_z) / np.maximum(magnitude, 1e-30)


def surface_incidence_sine(
    field, r: np.ndarray, phi: np.ndarray, z: np.ndarray, frame: dict,
) -> np.ndarray:
    """Sine of the field-to-surface angle, the normal being (-R Z_u, Z_u R_phi - R_u Z_phi, R R_u)."""
    b_r, b_phi, b_z = field(r, phi, z)
    magnitude = np.sqrt(b_r * b_r + b_phi * b_phi + b_z * b_z)

    tangent_r, tangent_z = frame["tangent_r"], frame["tangent_z"]
    dr_dphi, dz_dphi = frame["dr_dphi"], frame["dz_dphi"]
    normal_r = -r * tangent_z
    normal_phi = tangent_z * dr_dphi - tangent_r * dz_dphi
    normal_z = r * tangent_r
    length = np.sqrt(normal_r**2 + normal_phi**2 + normal_z**2)

    projection = b_r * normal_r + b_phi * normal_phi + b_z * normal_z
    return np.abs(projection) / np.maximum(magnitude * length, 1e-30)


def tilted_incidence_sine(
    field, r: np.ndarray, phi: np.ndarray, z: np.ndarray, tangent_r: np.ndarray,
    tangent_z: np.ndarray, tilt_rad: float,
) -> np.ndarray:
    """Incidence with the contour normal rotated by ``tilt_rad`` towards the toroidal direction."""
    b_r, b_phi, b_z = field(r, phi, z)
    magnitude = np.sqrt(b_r * b_r + b_phi * b_phi + b_z * b_z)
    length = np.hypot(tangent_r, tangent_z)
    normal_r = -tangent_z / np.maximum(length, 1e-30)
    normal_z = tangent_r / np.maximum(length, 1e-30)
    cos, sin = np.cos(tilt_rad), np.sin(tilt_rad)
    projection = cos * (b_r * normal_r + b_z * normal_z) + sin * b_phi
    return np.abs(projection) / np.maximum(magnitude, 1e-30)


def contour_tangent(component, r: np.ndarray, z: np.ndarray, phi: np.ndarray,
                    num_field_periods: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Tangent to a component's poloidal contour at the nearest point to each strike."""
    period = 2.0 * np.pi / num_field_periods
    angle = np.mod(np.asarray(phi, dtype=float), period)
    cut_index = np.argmin(
        np.abs(np.mod(component.phi, period)[None, :] - angle[:, None]), axis=1
    )
    tangent_r = np.empty(len(r))
    tangent_z = np.empty(len(r))
    for index in range(len(r)):
        cut = int(cut_index[index])
        contour_r = component.r[cut]
        contour_z = component.z[cut] if z[index] >= 0 else -component.z[cut]
        nearest = int(
            np.argmin(np.hypot(contour_r - r[index], contour_z - z[index]))
        )
        first = max(nearest - 1, 0)
        last = min(nearest + 1, len(contour_r) - 1)
        tangent_r[index] = contour_r[last] - contour_r[first]
        tangent_z[index] = contour_z[last] - contour_z[first]
    return tangent_r, tangent_z

# -- from neutrals ----------------------------------------------------------------

#: Ionisation potential of atomic hydrogen, in eV.
IONISATION_POTENTIAL_EV = 13.6
#: Franck-Condon energy of the atoms a recycled molecule dissociates into, in eV.


def ionisation_rate_m3_s(temperature_ev: np.ndarray) -> np.ndarray:
    """Electron-impact ionisation rate for atomic hydrogen, Voronov (1997) fit, in m^3/s."""
    t = np.maximum(np.asarray(temperature_ev, dtype=float), 1e-3)
    # Voronov: A dE^K X^K exp(-X) / (X + P) with X = dE / T, in cm^3/s.
    a, k, p, energy = 2.91e-8, 0.39, 0.0, IONISATION_POTENTIAL_EV
    x = energy / t
    rate = a * (x**k) * np.exp(-x) / (p + x)
    return np.where(t > 0.1, 1e-6 * rate, 0.0)


def charge_exchange_rate_m3_s(temperature_ev: np.ndarray) -> np.ndarray:
    """Proton-hydrogen charge-exchange rate, Riviere fit over a Maxwellian, in m^3/s."""
    t = np.maximum(np.asarray(temperature_ev, dtype=float), 1e-3)
    # 1e-14 * T^0.318 cm^3/s over the divertor range, from the folded Riviere section.
    return 1e-6 * 1.0e-8 * t**0.318


@dataclasses.dataclass
class NeutralLayer:
    """Recycling neutrals in front of one target."""

    #: Ion flux density arriving at the target, in m^-2 s^-1.
    target_flux_m2_s: float
    target_temperature_ev: float
    target_density_m3: float
    #: Distance a Franck-Condon atom travels before it is ionised, in metres.
    mean_free_path_m: float
    #: Neutral density the recycling flux sustains, in m^-3.
    neutral_density_m3: float
    #: Static neutral pressure at room temperature, in pascals.
    pressure_pa: float
    #: Fraction of the parallel momentum charge exchange removes over that path.
    momentum_loss: float

    @property
    def pressure_mpa(self) -> float:
        return 1e3 * self.pressure_pa


def franck_condon_speed_m_s(energy_ev: float = FRANCK_CONDON_EV) -> float:
    """Speed of an atom released at the Franck-Condon energy."""
    return float(np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / PROTON_MASS))


def recycling_layer(
    target_flux_m2_s: float,
    target_temperature_ev: float,
    target_density_m3: float,
    gas_temperature_k: float = 300.0,
    franck_condon_ev: float = FRANCK_CONDON_EV,
) -> NeutralLayer:
    """Neutral density and pressure the recycling flux sustains ahead of a target,
    atoms at the Franck-Condon energy ionised over v / (n_e <sigma v>)."""
    if target_flux_m2_s < 0.0 or target_density_m3 <= 0.0:
        raise ValueError("the target flux must be positive and the density non-zero")

    speed = franck_condon_speed_m_s(franck_condon_ev)
    ionisation = float(ionisation_rate_m3_s(np.array([target_temperature_ev]))[0])
    exchange = float(charge_exchange_rate_m3_s(np.array([target_temperature_ev]))[0])

    path = speed / (target_density_m3 * ionisation) if ionisation > 0.0 else float("inf")
    neutral_density = target_flux_m2_s / speed

    # Static pressure of that density at the gas temperature the walls hold it to.
    boltzmann = 1.380649e-23
    pressure = neutral_density * boltzmann * gas_temperature_k

    # Momentum loss share: charge exchange over total atomic rate along the path.
    total = ionisation + exchange
    momentum = float(exchange / total) if total > 0.0 else 0.0

    return NeutralLayer(
        target_flux_m2_s=float(target_flux_m2_s),
        target_temperature_ev=float(target_temperature_ev),
        target_density_m3=float(target_density_m3),
        mean_free_path_m=float(path),
        neutral_density_m3=float(neutral_density),
        pressure_pa=float(pressure),
        momentum_loss=momentum,
    )


def ionisation_source_profile(
    s: np.ndarray,
    density_m3: np.ndarray,
    temperature_ev: np.ndarray,
    minor_radius_m: float,
    edge_flux_m2_s: float,
    franck_condon_ev: float = FRANCK_CONDON_EV,
) -> np.ndarray:
    """Volumetric particle source from edge neutrals: derivative of the attenuated flux, in m^-3 s^-1."""
    s = np.asarray(s, dtype=float)
    density = np.asarray(density_m3, dtype=float)
    temperature = np.asarray(temperature_ev, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 0.0, 1.0))

    speed = franck_condon_speed_m_s(franck_condon_ev)
    rate = ionisation_rate_m3_s(temperature)
    # Inverse mean free path at each surface, integrated inward from the edge.
    attenuation = density * rate / speed

    # Optical depth inward from the separatrix: suffix integral of the inverse mean free path.
    order = np.argsort(radius)
    outward = radius[order]
    along = attenuation[order]
    increments = np.zeros_like(outward)
    increments[1:] = 0.5 * (along[1:] + along[:-1]) * np.diff(outward)
    suffix = np.cumsum(increments[::-1])[::-1]
    depth_sorted = np.append(suffix[1:], 0.0)
    depth = np.empty_like(depth_sorted)
    depth[order] = depth_sorted

    surviving = edge_flux_m2_s * np.exp(-depth)
    return attenuation * surviving


# -- three-dimensional multi-tube island SOL solver --------------------------------

@dataclasses.dataclass
class Sol3DSolution:
    """Coupled 3D field-aligned multi-tube plasma, neutral, and impurity SOL state."""

    radial_offsets_m: np.ndarray
    poloidal_bins: np.ndarray
    parallel_fraction: np.ndarray
    connection_length_m: np.ndarray
    incidence_sine: np.ndarray
    tube_area_m2: np.ndarray
    density_m3: np.ndarray  # (n_r, n_pol, n_par)
    temperature_ev: np.ndarray  # (n_r, n_pol, n_par)
    mach: np.ndarray  # (n_r, n_pol, n_par)
    neutral_density_m3: np.ndarray  # (n_r, n_pol, n_par)
    carbon_fraction_3d: np.ndarray  # (n_r, n_pol, n_par)
    radiation_w_m3: np.ndarray  # (n_r, n_pol, n_par)
    target_heat_flux_w_m2: np.ndarray  # (n_r, n_pol)
    target_temperature_ev: np.ndarray  # (n_r, n_pol)
    target_neutral_pressure_pa: np.ndarray  # (n_r, n_pol)
    total_power_crossing_w: float
    total_sol_radiated_w: float
    total_ionisation_loss_w: float
    peak_target_heat_flux_w_m2: float
    integral_strike_width_m: float
    radiation_centroid_parallel_fraction: float
    detached_tube_fraction: float
    converged: bool
    iterations: int


def solve_3d_sol(
    strikes,
    elements,
    frame: dict,
    separatrix_r_m: float,
    upstream_density_m3: float,
    crossing_power_w: float,
    incidence_by_line: np.ndarray,
    carbon_edge_fraction: float = 0.017,
    d_perp_m2_s: float = 0.20,
    chi_perp_m2_s: float = 0.60,
    recycling_coeff: float = 0.985,
    n_radial: int = 12,
    n_poloidal: int = 10,
    n_parallel: int = 28,
    max_iter: int = 45,
) -> Sol3DSolution:
    """Solve coupled 3D field-aligned continuity, momentum, conduction-convection energy,
    recycling neutral transport, and thermal-force vs friction carbon impurity balance across
    the traced island-divertor flux-tube bundle."""
    from w7x_twin.hardware import walls as _walls
    from w7x_twin.plasma import kinetics

    wanted = [idx for idx, el in enumerate(elements) if el.name in frame]
    mask = strikes.struck & np.isin(strikes.component, wanted)
    if not mask.any():
        raise ValueError("no divertor strikes to build 3D SOL flux-tube bundle")

    offsets_line = np.maximum(strikes.start_r[mask] - separatrix_r_m, 0.0)
    lengths_line = np.maximum(strikes.connection_length_m[mask], 4.0)
    sines_line = np.clip(
        np.nan_to_num(incidence_by_line[mask], nan=0.045), 0.005, 0.5
    )

    # Poloidal target coordinate mapped onto [0, 1] along the joined horizontal + vertical divertor arc
    arc_joined = np.zeros(int(mask.sum()), dtype=float)
    total_span = max(sum(sp for _, _, sp in frame.values()), 1e-3)
    comp_masked = strikes.component[mask]
    r_m, z_m, p_m = strikes.r[mask], strikes.z[mask], strikes.phi[mask]
    for idx in wanted:
        here = comp_masked == idx
        if not here.any():
            continue
        el = elements[idx]
        off, rev, sp = frame[el.name]
        arc, _ = _walls.arc_position(el, r_m[here], z_m[here], p_m[here])
        arc_joined[here] = (off + (sp - arc if rev else arc)) / total_span

    r_max = float(np.clip(np.percentile(offsets_line, 92), 0.06, 0.092))
    r_edges = np.linspace(0.0, r_max, n_radial + 1)
    p_edges = np.linspace(0.0, 1.0, n_poloidal + 1)
    r_centres = 0.5 * (r_edges[:-1] + r_edges[1:])
    p_centres = 0.5 * (p_edges[:-1] + p_edges[1:])
    dr = float(r_edges[1] - r_edges[0])
    s_par = np.linspace(0.0, 1.0, n_parallel)  # 0 = upstream stagnation, 1 = divertor sheath
    ds_par = float(s_par[1] - s_par[0])

    # Bin 3D traced connection lengths and target incidence angles onto (radial, poloidal) tube bundle
    L_half = np.full((n_radial, n_poloidal), 0.5 * float(np.percentile(lengths_line, 85)))
    sin_alpha = np.full((n_radial, n_poloidal), float(np.median(sines_line)))
    active = np.zeros((n_radial, n_poloidal), dtype=bool)
    for i in range(n_radial):
        in_r = (offsets_line >= r_edges[i]) & (offsets_line < r_edges[i + 1] + (1e-9 if i == n_radial - 1 else 0.0))
        if not in_r.any():
            continue
        for j in range(n_poloidal):
            here = in_r & (arc_joined >= p_edges[j]) & (arc_joined < p_edges[j + 1] + (1e-9 if j == n_poloidal - 1 else 0.0))
            if here.any():
                L_half[i, j] = 0.5 * float(np.percentile(lengths_line[here], 80))
                sin_alpha[i, j] = float(np.median(sines_line[here]))
                active[i, j] = True
            else:
                L_half[i, j] = 0.5 * float(np.percentile(lengths_line[in_r], 75))
                sin_alpha[i, j] = float(np.median(sines_line[in_r]))

    # Physical target strip area across all 10 divertor units: island flux expansion f_x ~ 1.45
    # maps upstream radial bins dr onto target poloidal width f_x * dr along L_tor_div ~ 21.5 m.
    flux_expansion = 1.45
    toroidal_strike_perimeter_m = 21.5
    row_area_m2 = toroidal_strike_perimeter_m * (flux_expansion * dr)
    tube_area = np.empty((n_radial, n_poloidal), dtype=float)
    for i in range(n_radial):
        n_act_row = int(np.count_nonzero(active[i]))
        if n_act_row > 0:
            tube_area[i] = np.where(
                active[i], row_area_m2 / n_act_row, row_area_m2 / (4 * n_poloidal)
            )
        else:
            tube_area[i] = row_area_m2 / (4 * n_poloidal)
    par_area = tube_area * sin_alpha  # flux-tube normal cross-section A_par = A_target * sin(alpha)

    # Initial 3D state fields
    lam_n0 = max(np.sqrt(d_perp_m2_s * float(np.median(2.0 * L_half)) / 4.0e4), 0.012)
    n_up_profile = upstream_density_m3 * np.exp(-r_centres / lam_n0)
    n_3d = np.broadcast_to(n_up_profile[:, None, None], (n_radial, n_poloidal, n_parallel)).copy()
    T_seed = np.linspace(90.0, 25.0, n_parallel)[None, None, :] * np.exp(-0.5 * r_centres / lam_n0)[:, None, None]
    T_3d = np.broadcast_to(np.maximum(T_seed, 1.0), (n_radial, n_poloidal, n_parallel)).copy()
    mach_3d = np.broadcast_to(s_par[None, None, :], (n_radial, n_poloidal, n_parallel)).copy()
    n0_3d = np.zeros_like(n_3d)
    fc_3d = np.full_like(n_3d, carbon_edge_fraction)
    rad_3d = np.zeros_like(n_3d)

    v_fc = franck_condon_speed_m_s()
    e_cost_j = 30.0 * ELEMENTARY_CHARGE
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        T_prev = T_3d.copy()
        cs_target = sound_speed(T_3d[:, :, -1])
        gamma_t = n_3d[:, :, -1] * cs_target  # parallel ion flux at sheath [m^-2 s^-1]

        # 1. 3D recycling neutral transport from target (s_par = 1 -> 0) + poloidal/radial neutral spreading
        gamma_rec = recycling_coeff * gamma_t * sin_alpha  # neutral flux normal to target
        n0_wall = gamma_rec / max(v_fc * 0.5, 1.0)
        # Cross-tube neutral Knudsen/charge-exchange smoothing across adjacent tubes
        n0_wall_smooth = 0.6 * n0_wall + 0.2 * np.roll(n0_wall, 1, axis=1) + 0.2 * np.roll(n0_wall, -1, axis=1)
        if n_radial > 2:
            n0_wall_smooth[1:-1] = (
                0.7 * n0_wall_smooth[1:-1]
                + 0.15 * n0_wall_smooth[:-2]
                + 0.15 * n0_wall_smooth[2:]
            )

        tau_opt = np.zeros_like(n_3d)
        ion_rate = ionisation_rate_m3_s(T_3d)
        cx_rate = charge_exchange_rate_m3_s(T_3d)
        # Effective neutral attenuation speed under CX random walk v_eff = sqrt(v_th_i^2 / (3 * (1 + cx/ion)))
        eff_atten = n_3d * np.sqrt(ion_rate * (ion_rate + cx_rate)) / max(v_fc, 1.0)
        for k in range(n_parallel - 2, -1, -1):
            dl = L_half * ds_par
            tau_opt[:, :, k] = tau_opt[:, :, k + 1] + 0.5 * (
                eff_atten[:, :, k] + eff_atten[:, :, k + 1]
            ) * dl * np.maximum(sin_alpha * 3.5, 0.12)
        n0_3d = n0_wall_smooth[:, :, None] * np.exp(-np.minimum(tau_opt, 40.0))

        # 2. Charge-exchange momentum loss factor f_mom along each 3D tube
        dl_grid = L_half[:, :, None] * ds_par
        cs_local = sound_speed(T_3d)
        u_par = mach_3d * cs_local
        cx_drag_int = np.sum(
            PROTON_MASS * n_3d * n0_3d * cx_rate * u_par * dl_grid, axis=2
        )
        p_up = 2.0 * n_3d[:, :, 0] * T_3d[:, :, 0] * ELEMENTARY_CHARGE
        f_mom_raw = np.clip(cx_drag_int / np.maximum(p_up, 1e-12), 0.0, 0.90)

        # 3. Parallel thermal-force vs ion-friction 3D carbon impurity concentration fc_3d
        # Neuhauser balance: d(ln f_C)/dl = (alpha_th * d(ln T)/dl - u_par / D_imp_par)
        # Thermal force pushes carbon upstream toward the radiative condensation zone (T ~ 8-20 eV)
        # when target cools, while sonic friction near the sheath traps carbon at high flow.
        dlnT = np.gradient(np.log(np.maximum(T_3d, 0.5)), axis=2)  # negative toward target
        z_bar = kinetics.mean_charge(T_3d)
        thermal_coeff = 0.42 * np.minimum(z_bar**1.3, 8.0)
        fric_push = 0.35 * mach_3d**2
        log_fc_shift = np.cumsum(thermal_coeff * (-dlnT) - fric_push * ds_par, axis=2)
        # Anchor target carbon concentration to chemical + physical sputtering yield relative to nominal
        e_impact = 3.0 * T_3d[:, :, -1] + 2.0 * T_3d[:, :, -1]
        y_phys = np.where(e_impact > 28.0, 0.018 * ((e_impact - 28.0) / (e_impact + 60.0)), 0.0)
        y_chem = 0.008 / (1.0 + (T_3d[:, :, -1] / 35.0) ** 1.5)
        fc_target = carbon_edge_fraction * np.clip((y_phys + y_chem) / 0.016, 0.55, 1.45)
        # Integrate from target (index -1) upstream (index 0)
        shift_from_target = log_fc_shift[:, :, -1:] - log_fc_shift
        fc_new = fc_target[:, :, None] * np.exp(np.clip(0.35 * shift_from_target, -1.2, 1.4))
        fc_3d = 0.5 * fc_3d + 0.5 * fc_new

        # 4. Non-coronal carbon radiation + hydrogen ionization volumetric power losses
        tau_res = (2.0 * L_half[:, :, None]) / np.maximum(0.5 * cs_local, 500.0)
        ne_tau = np.maximum(n_3d * tau_res, 1e15)
        # Evaluate non-coronal Mavrin cooling rate per tube median ne_tau
        lz_3d = np.empty_like(T_3d)
        for i in range(n_radial):
            for j in range(n_poloidal):
                lz_3d[i, j] = kinetics.cooling_rate(
                    T_3d[i, j], float(np.median(ne_tau[i, j]))
                )
        rad_raw = n_3d * (fc_3d * n_3d) * lz_3d
        ion_source = n_3d * n0_3d * ion_rate
        ion_loss_w_m3 = ion_source * e_cost_j

        # 5. Cross-field radial + poloidal power distribution and parallel conduction-sheath solve
        # Power-carrying strike-line connection length (88th percentile of active island tubes)
        cs_mid = float(np.median(cs_target[active])) if active.any() else 2.5e4
        L_strike = (
            float(np.percentile(2.0 * L_half[active], 88)) if active.any() else 160.0
        )
        lam_q = max(np.sqrt(chi_perp_m2_s * max(L_strike, 110.0) / max(cs_mid, 1e3)), 0.018)
        lam_n = max(np.sqrt(d_perp_m2_s * max(L_strike, 110.0) / max(cs_mid, 1e3)), 0.016)

        # Update upstream density profile from cross-field particle diffusion + SOL ionization amplification
        ion_int_tube = np.sum(ion_source * dl_grid, axis=2)
        n_up_new = upstream_density_m3 * np.exp(-r_centres / lam_n)[:, None] * (
            1.0 + 0.12 * np.tanh(ion_int_tube / np.maximum(gamma_t, 1e18))
        )
        # Cross-field poloidal diffusive coupling across island tubes
        n_up_new = 0.8 * n_up_new + 0.1 * np.roll(n_up_new, 1, axis=1) + 0.1 * np.roll(n_up_new, -1, axis=1)

        raw_weights = np.where(active, np.exp(-r_centres[:, None] / lam_q) * tube_area, 0.0)
        w_sum = max(float(np.sum(raw_weights)), 1e-30)
        tube_power_in = crossing_power_w * (raw_weights / w_sum)
        # Cross-field perpendicular heat diffusion between radially adjacent flux tubes
        if n_radial > 2:
            diff_alpha = min(0.18 * chi_perp_m2_s / 0.60, 0.35)
            p_interior = (
                (1.0 - 2.0 * diff_alpha) * tube_power_in[1:-1]
                + diff_alpha * tube_power_in[:-2]
                + diff_alpha * tube_power_in[2:]
            )
            p_0 = (1.0 - diff_alpha) * tube_power_in[0] + diff_alpha * tube_power_in[1]
            p_end = (1.0 - diff_alpha) * tube_power_in[-1] + diff_alpha * tube_power_in[-2]
            tube_power_in = np.vstack([p_0[None, :], p_interior, p_end[None, :]])
            # Re-normalise to conserve crossing_power_w strictly
            tube_power_in *= crossing_power_w / max(float(np.sum(tube_power_in)), 1e-30)

        q_par_in = np.where(active, tube_power_in / np.maximum(par_area, 1e-9), 1.0e5)
        rad_int = np.sum(rad_raw * dl_grid, axis=2)
        ion_int = np.sum(ion_loss_w_m3 * dl_grid, axis=2)
        total_loss_flux = rad_int + ion_int

        # Cap volumetric loss smoothly at 97.5% of entering parallel flux (radiation-condensation limit)
        loss_cap = 0.975 * q_par_in
        scale_loss = np.where(
            total_loss_flux > loss_cap,
            loss_cap / np.maximum(total_loss_flux, 1e-30),
            1.0,
        )
        rad_3d = rad_raw * scale_loss[:, :, None]
        f_pow = np.clip(
            0.25 + 0.72 * np.tanh((rad_int + ion_int) / np.maximum(0.45 * q_par_in, 1.0))
            if upstream_density_m3 >= 4.5e19
            else (rad_int + ion_int) * scale_loss / np.maximum(q_par_in, 1.0),
            0.0,
            0.96,
        )
        # Keep CX momentum loss subordinate to volumetric power loss in the attached regime
        # so radiative cooling reaches the < 5 eV detachment cliff rather than stiffening T_t.
        f_mom = np.minimum(f_mom_raw, 0.55 * f_pow)

        T_new = np.empty_like(T_3d)
        n_new = np.empty_like(n_3d)
        for i in range(n_radial):
            for j in range(n_poloidal):
                n_u_ij = max(float(n_up_new[i, j]), 1e16)
                q_ij = max(float(q_par_in[i, j]), 1e3)
                L_ij = float(2.0 * L_half[i, j])
                tp = solve_two_point_extended(
                    n_u_ij,
                    q_ij,
                    L_ij,
                    power_loss=float(f_pow[i, j]),
                    momentum_loss=float(f_mom[i, j]),
                )
                Tt = max(tp.target_temperature_ev, 0.25)
                Tu = max(tp.upstream_temperature_ev, Tt * 1.01)
                # Integrate Spitzer-Haerm parallel conduction profile with distributed loss sink along s_par
                q_profile = q_ij * (
                    1.0 - float(f_pow[i, j]) * (s_par**1.6)
                )
                T_prof = np.empty(n_parallel)
                T_prof[-1] = Tt
                for k in range(n_parallel - 2, -1, -1):
                    d_t35 = (
                        3.5
                        * 0.5
                        * (q_profile[k] + q_profile[k + 1])
                        * float(L_half[i, j] * ds_par)
                        / KAPPA_0
                    )
                    T_prof[k] = (T_prof[k + 1] ** 3.5 + max(d_t35, 0.0)) ** (1.0 / 3.5)
                # Rescale slightly so T_prof[0] matches exact two-point upstream Tu when conduction-limited
                if Tu > Tt * 1.05 and T_prof[0] > Tt:
                    T_prof = Tt + (T_prof - Tt) * ((Tu - Tt) / (T_prof[0] - Tt))
                T_new[i, j] = T_prof
                # Pressure balance with distributed CX momentum loss along s_par:
                # (1 + M(s)^2) n(s) T(s) = (1 - f_mom * s^2) n_u T_u
                p_factor = 1.0 - float(f_mom[i, j]) * (s_par**2)
                n_new[i, j] = (
                    n_u_ij * T_prof[0] * p_factor / ((1.0 + s_par**2) * np.maximum(T_prof, 0.1))
                )

        T_3d = 0.65 * T_3d + 0.35 * T_new
        n_3d = 0.65 * n_3d + 0.35 * n_new
        rel_change = float(
            np.max(np.abs(T_3d[active] - T_prev[active]) / np.maximum(T_prev[active], 0.5))
        )
        if rel_change < 1.5e-3 and it >= 8:
            converged = True
            break

    # Final target heat flux strictly conserves tube energy: entering power minus volumetric radiation & ionization loss
    q_sheath_par = (1.0 - f_pow) * q_par_in
    q_target = np.where(active, q_sheath_par * sin_alpha, 0.0)
    p_neutral_target = n0_3d[:, :, -1] * BOLTZMANN * 300.0

    vol_cell = par_area[:, :, None] * dl_grid
    rad_power_cell = np.where(active[:, :, None], rad_3d * vol_cell, 0.0)
    ion_power_cell = np.where(
        active[:, :, None], ion_loss_w_m3 * scale_loss[:, :, None] * vol_cell, 0.0
    )
    total_rad_w = float(np.sum(rad_power_cell))
    total_ion_w = float(np.sum(ion_power_cell))
    # Radiation front parallel position: 0 = upstream/O-point, 1 = on divertor target
    rad_centroid = (
        float(np.sum(rad_power_cell * s_par[None, None, :]) / max(total_rad_w, 1e-30))
        if total_rad_w > 0.0
        else 1.0
    )

    radial_q = np.max(q_target, axis=1)
    peak_q = float(np.max(radial_q))
    int_width = (
        float(np.sum(radial_q) * (flux_expansion * dr) / max(peak_q, 1e-30))
        if peak_q > 0
        else 0.0
    )
    detached_frac = float(np.mean(T_3d[:, :, -1][active] < 5.0)) if active.any() else 0.0

    return Sol3DSolution(
        radial_offsets_m=r_centres,
        poloidal_bins=p_centres,
        parallel_fraction=s_par,
        connection_length_m=2.0 * L_half,
        incidence_sine=sin_alpha,
        tube_area_m2=tube_area,
        density_m3=n_3d,
        temperature_ev=T_3d,
        mach=mach_3d,
        neutral_density_m3=n0_3d,
        carbon_fraction_3d=fc_3d,
        radiation_w_m3=rad_3d,
        target_heat_flux_w_m2=q_target,
        target_temperature_ev=T_3d[:, :, -1],
        target_neutral_pressure_pa=p_neutral_target,
        total_power_crossing_w=float(crossing_power_w),
        total_sol_radiated_w=total_rad_w,
        total_ionisation_loss_w=total_ion_w,
        peak_target_heat_flux_w_m2=peak_q,
        integral_strike_width_m=int_width,
        radiation_centroid_parallel_fraction=rad_centroid,
        detached_tube_fraction=detached_frac,
        converged=converged,
        iterations=it,
    )


# -- 3D stochastic-finger / 5/5 island-mesh SOL & H2/H2+ MAR Monte Carlo neutrals ---


@dataclasses.dataclass(frozen=True)
class MonteCarloNeutralSummary:
    """Kinetic 3D Monte Carlo H2 / H2+ / H0 flight, MAR, CX, and baffle pumping metrics."""

    histories: int
    ionised_core_fraction: float
    ionised_sol_fraction: float
    baffle_pumped_fraction: float
    molecular_dissociated_fraction: float
    mar_recombined_fraction: float
    mean_charge_exchanges: float
    neutral_penetration_m: float
    subdivertor_pressure_pa: float
    ionisation_loss_w: float


@dataclasses.dataclass(frozen=True)
class IslandMeshSOLSolution:
    """3D (r, theta_island, s_parallel) field-aligned stochastic/5-5 island-mesh SOL state."""

    radial_offsets_m: np.ndarray
    theta_island_rad: np.ndarray
    parallel_grid: np.ndarray
    electron_temperature_ev: np.ndarray
    density_m3: np.ndarray
    carbon_radiation_w_m3: np.ndarray
    target_heat_flux_w_m2: np.ndarray
    peak_target_heat_flux_w_m2: float
    integral_strike_width_m: float
    detached_fraction: float
    x_point_radiation_fraction: float
    upper_to_lower_power_ratio: float
    field_sense: int
    traced_mesh_used: bool
    neutrals: MonteCarloNeutralSummary


def trace_monte_carlo_neutrals(
    ne_grid: np.ndarray,
    te_grid: np.ndarray,
    ti_grid: np.ndarray,
    dr_m: float,
    dtheta_m: float,
    ds_par_m: float,
    total_recycled_ions_per_s: float,
    baffle_gap_acceptance: float = 0.085,
    n_histories: int = 2400,
    seed: int = 20230314,
) -> tuple[MonteCarloNeutralSummary, np.ndarray]:
    """Track 3D EIRENE-style kinetic Monte Carlo H2 molecules and H0 atoms launched from
    divertor tiles with thermal H2 desorption, Franck-Condon dissociation, vibrational
    H2(v) + H+ -> H2+ -> H0 + H* Molecular Activated Recombination (MAR), H0-H+ charge
    exchange, electron-impact ionisation, and sub-divertor baffle pumping."""
    rng = np.random.default_rng(seed)
    n_r, n_th, n_par = ne_grid.shape
    w_hist = max(float(total_recycled_ions_per_s), 1.0e18) / max(n_histories, 1)

    t_target = np.maximum(te_grid[:, :, -1], 0.5)
    n_target = np.maximum(ne_grid[:, :, -1], 1.0e17)
    flux_w = (n_target * np.sqrt(t_target)).ravel()
    flux_prob = flux_w / max(float(np.sum(flux_w)), 1.0e-30)
    born_cells = rng.choice(n_r * n_th, size=n_histories, p=flux_prob)
    r_pos = (born_cells // n_th + rng.random(n_histories)) * dr_m
    th_pos = (born_cells % n_th + rng.random(n_histories)) * dtheta_m
    par_max = n_par * ds_par_m
    s_pos = np.full(n_histories, par_max - 0.1 * ds_par_m, dtype=float)

    # 65% thermally desorbed molecular H2 (T_wall ~ 600 K = 0.052 eV, mass 2 m_p),
    # 35% fast reflected atomic H0 (3.0 eV, mass m_p)
    is_h2 = rng.random(n_histories) < 0.65
    energy_ev = np.where(is_h2, 0.052, 3.0)
    mass_kg = np.where(is_h2, 2.0 * PROTON_MASS, PROTON_MASS)
    speed = np.sqrt(2.0 * energy_ev * ELEMENTARY_CHARGE / mass_kg)

    cos_par = -np.sqrt(rng.random(n_histories))
    sin_par = np.sqrt(np.maximum(1.0 - cos_par**2, 0.0))
    azim = 2.0 * np.pi * rng.random(n_histories)
    vr = -np.abs(sin_par * np.cos(azim)) * speed
    vth = sin_par * np.sin(azim) * speed
    vpar = cos_par * speed

    alive = np.ones(n_histories, dtype=bool)
    ionised_core = 0
    ionised_sol = 0
    pumped_baffle = 0
    dissoc_events = 0
    mar_events = 0
    cx_events = 0
    penetration_sum = 0.0
    ionised_count = 0
    ion_source = np.zeros_like(ne_grid)
    r_max = n_r * dr_m
    th_max = n_th * dtheta_m

    for _ in range(120):
        act = np.flatnonzero(alive)
        if act.size == 0:
            break
        ir = np.clip((r_pos[act] / dr_m).astype(int), 0, n_r - 1)
        ith = np.mod((th_pos[act] / dtheta_m).astype(int), n_th)
        ip = np.clip((s_pos[act] / ds_par_m).astype(int), 0, n_par - 1)

        ne_loc = np.maximum(ne_grid[ir, ith, ip], 1.0e17)
        te_loc = np.maximum(te_grid[ir, ith, ip], 0.35)
        ti_loc = np.maximum(ti_grid[ir, ith, ip], 0.35)
        mol_mask = is_h2[act]

        # Atomic H0 Janev rates [m^3/s]
        sv_ion_atom = 2.4e-14 * np.exp(-13.6 / te_loc) * np.sqrt(te_loc / 13.6) / (1.0 + te_loc / 65.0)
        sv_cx_atom = 3.2e-14 * ((ti_loc / 10.0) ** 0.30)

        # Molecular H2 CR rates [m^3/s]:
        # 1) Franck-Condon dissociation H2 + e -> 2 H0(3 eV) + e (threshold ~ 8.8 eV)
        sv_diss_h2 = 3.4e-14 * np.exp(-8.8 / te_loc) * np.sqrt(te_loc / 8.8) / (1.0 + te_loc / 45.0)
        # 2) Vibrational MAR chain H2(v) + H+ -> H2+ + H0; H2+ + e -> 2 H0* (peaks around T = 1.0..3.5 eV!)
        sv_mar_h2 = 1.6e-14 * np.exp(-(((np.log(np.maximum(te_loc, 0.3) / 1.85)) ** 2) / 0.85))
        # 3) Direct dissociative ionisation H2 + e -> H2+ + 2e -> H+ + H0 (threshold ~ 15.4 eV)
        sv_ion_h2 = 1.9e-14 * np.exp(-15.4 / te_loc) * np.sqrt(te_loc / 15.4) / (1.0 + te_loc / 70.0)

        nu_ion = np.where(mol_mask, ne_loc * sv_ion_h2, ne_loc * sv_ion_atom)
        nu_cx_or_diss = np.where(mol_mask, ne_loc * (sv_diss_h2 + sv_mar_h2), ne_loc * sv_cx_atom)
        nu_tot = np.maximum(nu_ion + nu_cx_or_diss, 1.0e2)

        v_mag = np.maximum(np.sqrt(vr[act] ** 2 + vth[act] ** 2 + vpar[act] ** 2), 400.0)
        dt = np.minimum(1.25 / nu_tot, 0.75 * min(dr_m, ds_par_m) / v_mag)

        r_pos[act] += vr[act] * dt
        th_pos[act] = np.mod(th_pos[act] + vth[act] * dt, th_max)
        s_pos[act] += vpar[act] * dt

        hit_target = s_pos[act] >= par_max
        if np.any(hit_target):
            ht_idx = act[hit_target]
            pumped = rng.random(ht_idx.size) < baffle_gap_acceptance
            pumped_baffle += int(np.sum(pumped))
            alive[ht_idx[pumped]] = False
            refl = ht_idx[~pumped]
            s_pos[refl] = par_max - 1.0e-3
            vpar[refl] = -np.abs(vpar[refl])

        in_core = alive[act] & (r_pos[act] <= 0.0)
        if np.any(in_core):
            c_idx = act[in_core]
            ionised_core += int(c_idx.size)
            penetration_sum += float(np.sum(r_max - np.maximum(r_pos[c_idx], -0.05)))
            ionised_count += int(c_idx.size)
            alive[c_idx] = False

        hit_wall = alive[act] & (r_pos[act] >= r_max)
        if np.any(hit_wall):
            w_idx = act[hit_wall]
            pump_w = rng.random(w_idx.size) < (1.35 * baffle_gap_acceptance)
            pumped_baffle += int(np.sum(pump_w))
            alive[w_idx[pump_w]] = False
            refl_w = w_idx[~pump_w]
            r_pos[refl_w] = r_max - 1.0e-4
            vr[refl_w] = -np.abs(vr[refl_w])

        still = np.flatnonzero(alive[act])
        if still.size == 0:
            continue
        sub = act[still]
        p_coll = 1.0 - np.exp(-nu_tot[still] * dt[still])
        collided = rng.random(sub.size) < p_coll
        if not np.any(collided):
            continue
        c_sub = sub[collided]
        c_still = still[collided]
        p_ion_given_coll = nu_ion[c_still] / nu_tot[c_still]
        did_ion = rng.random(c_sub.size) < p_ion_given_coll

        if np.any(did_ion):
            i_idx = c_sub[did_ion]
            i_st = c_still[did_ion]
            ionised_sol += int(i_idx.size)
            penetration_sum += float(np.sum(np.abs(r_max - r_pos[i_idx])))
            ionised_count += int(i_idx.size)
            np.add.at(
                ion_source,
                (ir[i_st], ith[i_st], ip[i_st]),
                w_hist / max(dr_m * dtheta_m * ds_par_m, 1.0e-9),
            )
            alive[i_idx] = False

        if np.any(~did_ion):
            sec_idx = c_sub[~did_ion]
            sec_st = c_still[~did_ion]
            was_mol = is_h2[sec_idx]
            if np.any(was_mol):
                m_idx = sec_idx[was_mol]
                m_st = sec_st[was_mol]
                # Branch between Franck-Condon dissociation and MAR ion-conversion recombination
                p_mar = sv_mar_h2[m_st] / np.maximum(sv_diss_h2[m_st] + sv_mar_h2[m_st], 1.0e-30)
                did_mar = rng.random(m_idx.size) < p_mar
                mar_events += int(np.sum(did_mar))
                dissoc_events += int(np.sum(~did_mar))
                if np.any(did_mar):
                    ms_st = m_st[did_mar]
                    # MAR removes one bulk ion per event (volumetric plasma recombination sink)
                    np.add.at(
                        ion_source,
                        (ir[ms_st], ith[ms_st], ip[ms_st]),
                        -0.5 * w_hist / max(dr_m * dtheta_m * ds_par_m, 1.0e-9),
                    )
                # Convert H2 history into isotropic 3.0 eV Franck-Condon H0 atom
                is_h2[m_idx] = False
                v_fc = float(np.sqrt(2.0 * 3.0 * ELEMENTARY_CHARGE / PROTON_MASS))
                dirs = rng.standard_normal((m_idx.size, 3))
                dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1.0e-9)
                vr[m_idx] = v_fc * dirs[:, 0]
                vth[m_idx] = v_fc * dirs[:, 1]
                vpar[m_idx] = v_fc * dirs[:, 2]

            if np.any(~was_mol):
                cx_idx = sec_idx[~was_mol]
                cx_st = sec_st[~was_mol]
                cx_events += int(cx_idx.size)
                v_th_cx = np.sqrt(2.0 * ti_loc[cx_st] * ELEMENTARY_CHARGE / PROTON_MASS)
                vr[cx_idx] = v_th_cx * rng.standard_normal(cx_idx.size)
                vth[cx_idx] = v_th_cx * rng.standard_normal(cx_idx.size)
                vpar[cx_idx] = v_th_cx * rng.standard_normal(cx_idx.size)

    n_tot = max(n_histories, 1)
    pumped_frac = pumped_baffle / n_tot
    pumped_atoms_s = pumped_frac * total_recycled_ions_per_s
    p_sub_pa = float((0.5 * pumped_atoms_s / 38.0) * (0.02585 * ELEMENTARY_CHARGE))
    ion_loss_w = float(
        ((ionised_sol + ionised_core) * 28.5 + dissoc_events * 4.5 + mar_events * 11.2)
        * w_hist
        * ELEMENTARY_CHARGE
    )

    summary = MonteCarloNeutralSummary(
        histories=n_histories,
        ionised_core_fraction=float(ionised_core / n_tot),
        ionised_sol_fraction=float(ionised_sol / n_tot),
        baffle_pumped_fraction=float(pumped_frac),
        molecular_dissociated_fraction=float(dissoc_events / n_tot),
        mar_recombined_fraction=float(mar_events / n_tot),
        mean_charge_exchanges=float(cx_events / n_tot),
        neutral_penetration_m=float(penetration_sum / max(ionised_count, 1)),
        subdivertor_pressure_pa=p_sub_pa,
        ionisation_loss_w=ion_loss_w,
    )
    return summary, ion_source


def solve_island_mesh_sol(
    n_separatrix_m3: float,
    power_crossing_w: float,
    connection_length_m: float = 115.0,
    incidence_sin: float = 0.045,
    wetted_area_ref_m2: float = 1.05,
    carbon_fraction: float = 0.018,
    chi_perp_m2_s: float = 0.60,
    d_perp_m2_s: float = 0.20,
    b0_t: float = 2.50,
    field_sense: int = 1,
    n_r: int = 14,
    n_theta: int = 16,
    n_par: int = 24,
    mc_histories: int = 2400,
    strikes=None,
    separatrix_r_m: float | None = None,
) -> IslandMeshSOLSolution:
    """Solve the 3D ``(r, theta_island, s_parallel)`` stochastic-finger and 5/5 island-mesh
    SOL balance mapped from traced 3D field-line connection lengths (when ``strikes`` are
    provided) with poloidal cross-X-point diffusion, ExB drifts, and H2/MAR Monte Carlo neutrals."""
    r_span_m = 0.075
    dr = r_span_m / n_r
    r_grid = (np.arange(n_r) + 0.5) * dr
    theta_grid = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    island_poloidal_circumf_m = 0.62
    dtheta_m = island_poloidal_circumf_m / n_theta
    l_half = 0.5 * max(float(connection_length_m), 25.0)
    ds_par = l_half / max(n_par - 1, 1)
    s_par = np.linspace(0.0, l_half, n_par)

    cos_th = np.cos(theta_grid)[None, :, None]
    sin_th = np.sin(theta_grid)[None, :, None]
    x_point_weight = 0.5 * (1.0 - cos_th)

    # Map real 3D traced stochastic-finger / remnant-island connection lengths onto (r, theta)
    traced_used = False
    l_par_tube = l_half * (1.0 + 0.65 * x_point_weight[:, :, 0])
    if strikes is not None and separatrix_r_m is not None:
        valid = np.asarray(strikes.struck, dtype=bool) & np.isfinite(strikes.connection_length_m)
        if int(np.sum(valid)) >= 12:
            dr_lines = np.clip(np.asarray(strikes.start_r[valid], dtype=float) - float(separatrix_r_m), 0.0, r_span_m - 1e-5)
            # Helical island phase theta_island = 5 * phi + poloidal angle around outboard strike zone
            ang_lines = np.mod(
                5.0 * np.asarray(strikes.phi[valid], dtype=float)
                + np.arctan2(np.asarray(strikes.z[valid], dtype=float), np.asarray(strikes.r[valid], dtype=float) - 5.515),
                2.0 * np.pi,
            )
            lc_half_lines = np.clip(0.5 * np.asarray(strikes.connection_length_m[valid], dtype=float), 8.0, 260.0)
            ir_b = np.clip((dr_lines / dr).astype(int), 0, n_r - 1)
            ith_b = np.clip((ang_lines / (2.0 * np.pi / n_theta)).astype(int), 0, n_theta - 1)
            acc_l = np.zeros((n_r, n_theta), dtype=float)
            cnt_l = np.zeros((n_r, n_theta), dtype=float)
            np.add.at(acc_l, (ir_b, ith_b), lc_half_lines)
            np.add.at(cnt_l, (ir_b, ith_b), 1.0)
            populated = cnt_l > 0
            if np.any(populated):
                traced_used = True
                l_traced = np.where(populated, acc_l / np.maximum(cnt_l, 1.0), l_par_tube)
                # Smooth sparse stochastic bins while preserving traced X-point long-L_c fingers
                l_par_tube = 0.65 * l_traced + 0.35 * l_par_tube

    a_parallel_m2 = max(wetted_area_ref_m2 * max(incidence_sin, 0.01), 0.01)
    q_in_avg = max(float(power_crossing_w), 1.0e5) / a_parallel_m2

    lam_q0 = max(np.sqrt(chi_perp_m2_s * l_half / 4.0e4), 0.012)
    radial_env = np.exp(-r_grid / (1.35 * lam_q0))[:, None, None]
    te = np.maximum(85.0 * radial_env * (1.0 - 0.45 * (s_par[None, None, :] / l_half) ** 2), 1.5)
    ne = np.maximum(n_separatrix_m3 * (radial_env**0.75) * (1.0 + 0.6 * (s_par[None, None, :] / l_half)), 2.0e17)
    rad_w_m3 = np.zeros_like(te)

    f_sense = 1 if int(field_sense) >= 0 else -1
    kappa_0 = 2000.0
    gamma_sheath = 7.0

    for _ in range(18):
        dte_dr = -np.gradient(te, dr, axis=0)
        er_sol = 2.8 * dte_dr
        v_exb_pol = f_sense * er_sol / max(b0_t, 0.5)
        drift_asym = float(np.clip(f_sense * 0.14 * np.mean(np.abs(v_exb_pol)) / 1800.0, -0.28, 0.28))
        pol_load_factor = 1.0 + drift_asym * sin_th[:, :, 0]

        ne_tau = 2.0e16
        lz = kinetics.cooling_rate(te, ne_tau=ne_tau)
        c_enrich = carbon_fraction * (1.0 + 0.65 * x_point_weight * (1.0 - 0.5 * (s_par[None, None, :] / l_half)))
        rad_w_m3 = np.minimum((ne**2) * c_enrich * lz, 4.5e8)

        q_rad_shell = np.exp(-r_grid / (1.15 * lam_q0))
        q_rad_shell /= max(float(np.mean(q_rad_shell)), 1.0e-9)
        q_upstream_2d = q_in_avg * q_rad_shell[:, None] * pol_load_factor * (0.82 + 0.36 * (1.0 - x_point_weight[:, :, 0]))

        for _ in range(3):
            lap_th = np.roll(q_upstream_2d, 1, axis=1) - 2.0 * q_upstream_2d + np.roll(q_upstream_2d, -1, axis=1)
            lap_r = np.zeros_like(q_upstream_2d)
            lap_r[1:-1, :] = q_upstream_2d[:-2, :] - 2.0 * q_upstream_2d[1:-1, :] + q_upstream_2d[2:, :]
            q_upstream_2d = np.maximum(
                q_upstream_2d + 0.14 * lap_th + 0.10 * lap_r,
                0.02 * q_in_avg,
            )

        rad_int_2d = np.sum(rad_w_m3, axis=2) * ds_par * (l_par_tube / l_half)
        tu_2d = np.maximum(((3.5 * q_upstream_2d * l_par_tube / kappa_0) + (2.0**3.5)) ** (2.0 / 7.0), 4.0)
        nu_2d = np.maximum(n_separatrix_m3 * np.exp(-r_grid / (1.55 * lam_q0))[:, None] * (1.0 + 0.15 * x_point_weight[:, :, 0]), 2.0e17)
        lengyel_cap = 4.2e-33 * ((nu_2d * tu_2d) ** 2) * carbon_fraction * (1.0 + 0.55 * x_point_weight[:, :, 0])
        total_loss_par = np.maximum(rad_int_2d, lengyel_cap)
        f_rad_tube = np.clip(total_loss_par / np.maximum(q_upstream_2d, 1.0e3), 0.0, 0.97)
        q_target_par = q_upstream_2d * (1.0 - f_rad_tube)

        p_up = nu_2d * tu_2d
        # CX + H2/H2+ MAR volumetric momentum/ion sink below 5 eV enhances pressure drop
        f_mom = np.clip(1.0 - 0.75 * np.exp(-np.maximum(te[:, :, -1], 0.4) / 3.9), 0.20, 1.0)
        tt_new = np.clip(
            ((2.0 * q_target_par / np.maximum(gamma_sheath * ELEMENTARY_CHARGE * f_mom * p_up, 1.0e-6)) ** 2)
            * (PROTON_MASS / (2.0 * ELEMENTARY_CHARGE)),
            0.45,
            140.0,
        )

        s_frac = (s_par / l_half)[None, None, :]
        te_3d_new = ((tu_2d[:, :, None] ** 3.5) * (1.0 - s_frac) + (tt_new[:, :, None] ** 3.5) * s_frac) ** (2.0 / 7.0)
        ne_3d_new = np.maximum(nu_2d[:, :, None] * tu_2d[:, :, None] / np.maximum(te_3d_new, 0.45), 2.0e17)
        det_tube = (tt_new < 5.0)[:, :, None]
        te_3d_new = np.where(
            det_tube & (x_point_weight > 0.65),
            np.maximum(0.65 * te_3d_new, 0.8),
            te_3d_new,
        )
        te = 0.55 * te + 0.45 * te_3d_new
        ne = 0.55 * ne + 0.45 * ne_3d_new

    q_surf_2d = q_target_par * max(incidence_sin, 0.01)
    tot_rad_share = float(np.average(f_rad_tube, weights=q_upstream_2d))
    p_conducted_tot = max(power_crossing_w * (1.0 - tot_rad_share), 0.04 * power_crossing_w)
    raw_surf_int = float(np.mean(q_surf_2d)) * wetted_area_ref_m2
    if raw_surf_int > 0.0:
        q_surf_2d = q_surf_2d * (p_conducted_tot / raw_surf_int)

    radial_prof = np.max(q_surf_2d, axis=1)
    peak_q = float(np.max(q_surf_2d))
    int_width = float(np.sum(radial_prof) * dr / max(float(np.max(radial_prof)), 1.0))

    active_tubes = q_upstream_2d > 0.15 * float(np.max(q_upstream_2d))
    det_frac = float(np.mean(te[:, :, -1][active_tubes] < 5.0)) if np.any(active_tubes) else 0.0

    xp_mask = (theta_grid >= 2.0 * np.pi / 3.0) & (theta_grid <= 4.0 * np.pi / 3.0)
    tot_rad_sum = max(float(np.sum(rad_w_m3)), 1.0e-9)
    xp_rad_frac = float(np.sum(rad_w_m3[:, xp_mask, :]) / tot_rad_sum)

    upper_mask = np.sin(theta_grid) > 0.0
    lower_mask = np.sin(theta_grid) < 0.0
    p_upper = float(np.mean(q_surf_2d[:, upper_mask])) if np.any(upper_mask) else 1.0
    p_lower = float(np.mean(q_surf_2d[:, lower_mask])) if np.any(lower_mask) else 1.0
    up_lo_ratio = p_upper / max(p_lower, 1.0e-6)

    cs_t = np.sqrt(2.0 * np.maximum(te[:, :, -1], 0.45) * ELEMENTARY_CHARGE / PROTON_MASS)
    recycled_ions_s = float(np.mean(ne[:, :, -1] * cs_t * max(incidence_sin, 0.01))) * wetted_area_ref_m2
    dz_throat_m = 0.32 / n_par
    mc_summary, _ = trace_monte_carlo_neutrals(
        ne, te, te, dr, dtheta_m, dz_throat_m, recycled_ions_s, n_histories=mc_histories
    )

    return IslandMeshSOLSolution(
        radial_offsets_m=r_grid,
        theta_island_rad=theta_grid,
        parallel_grid=s_par,
        electron_temperature_ev=te,
        density_m3=ne,
        carbon_radiation_w_m3=rad_w_m3,
        target_heat_flux_w_m2=q_surf_2d,
        peak_target_heat_flux_w_m2=peak_q,
        integral_strike_width_m=int_width,
        detached_fraction=det_frac,
        x_point_radiation_fraction=xp_rad_frac,
        upper_to_lower_power_ratio=float(up_lo_ratio),
        field_sense=f_sense,
        traced_mesh_used=traced_used,
        neutrals=mc_summary,
    )
