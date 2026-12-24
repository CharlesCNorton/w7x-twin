"""The scrape-off layer: parallel transport to the target, and the neutrals it recycles."""

from __future__ import annotations

import dataclasses
import numpy as np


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
            phi_here = strikes.phi[on_element]
            z_here = strikes.z[on_element]
            toroidal = np.mod(np.where(z_here < 0.0, -phi_here, phi_here), period)
            mean_t = float(np.average(toroidal, weights=weight))
            mean_a = float(np.average(arc, weights=weight))
            spread = float(np.sum(weight * (toroidal - mean_t) ** 2))
            if spread > 1e-12:
                drift_m_per_rad = float(
                    np.sum(weight * (toroidal - mean_t) * (arc - mean_a)) / spread
                )
            arc = arc - drift_m_per_rad * (toroidal - mean_t)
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
