"""Power and particle balance, heating deposition, and the turbulent channel."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from w7x_twin.plasma.kinetics import ELEMENTARY_CHARGE, KineticProfiles

if TYPE_CHECKING:
    import vmecpp

ELECTRON_MASS = 9.1093837015e-31
PROTON_MASS = 1.67262192369e-27
VACUUM_PERMITTIVITY = 8.8541878128e-12
SPEED_OF_LIGHT = 299792458.0


# -- from transport ---------------------------------------------------------------

PUBLISHED_ISS04_ENHANCEMENT = 1.4

#: Confinement relative to ISS04 across the range W7-X reports: 0.70 gas-fuelled, 1.40 at
#: the highest triple product.
MEASURED_ISS04_RANGE = (0.70, 1.40)


@dataclasses.dataclass
class Heating:
    """Deposited power and its radial distribution."""

    power_w: float = 5.0e6
    #: Gaussian deposition width in normalised toroidal flux; W7-X ECRH is central.
    deposition_width: float = 0.3
    #: Absorbed power per unit s from a computed deposition, which replaces the Gaussian
    #: when it is supplied. Sampled on ``deposition_s``.
    deposition_s: np.ndarray | None = None
    deposition_profile: np.ndarray | None = None

    @staticmethod
    def from_deposition(power_w: float, deposition) -> "Heating":
        """Heating whose radial form is a computed absorption profile."""
        return Heating(
            power_w=power_w,
            deposition_s=np.asarray(deposition.s, dtype=float),
            deposition_profile=np.asarray(deposition.profile_w, dtype=float),
        )

    def profile(self, s: np.ndarray) -> np.ndarray:
        if self.deposition_profile is not None and self.deposition_s is not None:
            return np.interp(
                np.asarray(s, dtype=float), self.deposition_s, self.deposition_profile
            )
        return self._gaussian(s)

    def _gaussian(self, s: np.ndarray) -> np.ndarray:
        """Normalised deposition density against ``s``, integrating to one over volume."""
        return np.exp(-((s / self.deposition_width) ** 2))


@dataclasses.dataclass
class TransportModel:
    """Heat diffusivity chi(r) = chi_0 (1 + edge_rise (r/a)^exponent), chi_0 solved to match ISS04."""

    edge_rise: float = 4.0
    exponent: float = 2.0
    #: ISS04 renormalisation. Unity is the international scaling itself; W7-X
    #: discharges are commonly reported at or slightly above it.
    renormalisation: float = 1.0
    #: Ion temperature as a fraction of the electron temperature. Electron-cyclotron
    #: heated W7-X plasmas run with the ions colder than the electrons.
    ion_fraction: float = 0.55

    def shape(self, r_normalised: np.ndarray) -> np.ndarray:
        return 1.0 + self.edge_rise * r_normalised**self.exponent


def iss04_confinement_time(
    minor_radius_m: float,
    major_radius_m: float,
    heating_power_w: float,
    line_density_m3: float,
    field_t: float,
    iota_two_thirds: float,
) -> float:
    """ISS04 stellarator confinement scaling with density in 1e19 m^-3 and power in MW, in seconds."""
    return (
        0.134
        * minor_radius_m**2.28
        * major_radius_m**0.64
        * (heating_power_w / 1.0e6) ** -0.61
        * (line_density_m3 / 1.0e19) ** 0.54
        * field_t**0.84
        * iota_two_thirds**0.41
    )


@dataclasses.dataclass
class TransportSolution:
    """Profiles obtained from the power balance, and the quantities behind them."""

    s: np.ndarray
    electron_temperature_ev: np.ndarray
    ion_temperature_ev: np.ndarray
    density_m3: np.ndarray
    pressure_pa: np.ndarray
    chi_m2_s: np.ndarray
    heat_flux_w: np.ndarray
    stored_energy_j: float
    confinement_time_s: float
    iss04_time_s: float
    heating_power_w: float
    #: Neoclassical part, computed from the drift-kinetic coefficients, and the
    #: remainder that the confinement scaling attributes to everything else.
    chi_neoclassical_m2_s: np.ndarray | None = None
    chi_anomalous_m2_s: np.ndarray | None = None
    #: Radiated power density and what it integrates to, when an impurity is carried.
    radiated_power_w_m3: np.ndarray | None = None
    radiated_power_w: float = 0.0
    carbon_fraction: float = 0.0
    #: The ion channel's own diffusivity and the exchange power feeding it, carried by
    #: the two-temperature solve alone.
    chi_ion_m2_s: np.ndarray | None = None
    exchange_power_w: float = 0.0

    @property
    def neoclassical_fraction(self) -> np.ndarray | None:
        if self.chi_neoclassical_m2_s is None:
            return None
        return self.chi_neoclassical_m2_s / np.maximum(self.chi_m2_s, 1e-30)

    @property
    def radiated_fraction(self) -> float:
        """Share of the heating power the plasma radiates rather than conducts out."""
        return self.radiated_power_w / max(self.heating_power_w, 1e-30)

    def as_kinetic_profiles(self) -> KineticProfiles:
        """Wrap the solved profiles so they can drive the equilibrium and bootstrap."""
        return SolvedProfiles(self)


class SolvedProfiles(KineticProfiles):
    """Kinetic profiles backed by a transport solution rather than by a formula."""

    def __init__(self, solution: TransportSolution) -> None:
        super().__init__(carbon_fraction=solution.carbon_fraction)
        self._solution = solution

    def density(self, s: np.ndarray) -> np.ndarray:
        return np.interp(np.clip(s, 0.0, 1.0), self._solution.s, self._solution.density_m3)

    def electron_temperature(self, s: np.ndarray) -> np.ndarray:
        return np.interp(
            np.clip(s, 0.0, 1.0), self._solution.s, self._solution.electron_temperature_ev
        )

    def ion_temperature(self, s: np.ndarray) -> np.ndarray:
        return np.interp(
            np.clip(s, 0.0, 1.0), self._solution.s, self._solution.ion_temperature_ev
        )


def _geometry(output: vmecpp.VmecOutput) -> tuple[np.ndarray, np.ndarray, float, float]:
    """(s, dV/dr, minor radius, major radius) on a full-grid mesh in s."""
    wout = output.wout
    ns = int(wout.ns)
    s_half = (np.arange(1, ns) - 0.5) / (ns - 1)
    dv_ds = np.abs(np.asarray(wout.vp)[1:])
    # vp rescaled to integrate to the reported plasma volume: dV/ds in m^3 per unit s.
    dv_ds = dv_ds * float(wout.volume_p) / float(np.trapezoid(dv_ds, s_half))

    minor = float(wout.Aminor_p)
    # Effective radius r = a sqrt(s), so dV/dr = (dV/ds)(ds/dr) = 2 sqrt(s) dV/ds / a.
    dv_dr = dv_ds * 2.0 * np.sqrt(s_half) / minor
    return s_half, dv_dr, minor, float(wout.Rmajor_p)


def solve(
    output: vmecpp.VmecOutput,
    density: np.ndarray | KineticProfiles,
    heating: Heating = Heating(),
    model: TransportModel = TransportModel(),
    edge_temperature_ev: float = 100.0,
    neoclassical=None,
    outer_iterations: int = 5,
    carbon_fraction: float | None = None,
    anomalous=None,
) -> TransportSolution:
    """Steady-state power balance on this equilibrium's flux geometry; with ``neoclassical``
    only the remainder is scaled to ISS04, with ``anomalous`` both channels are computed."""
    s, dv_dr, minor, major = _geometry(output)
    r_normalised = np.sqrt(s)

    profiles = density if isinstance(density, KineticProfiles) else None
    n = (
        profiles.density(s)
        if profiles is not None
        else np.interp(s, np.linspace(0, 1, len(density)), np.asarray(density))
    )

    # Power crossing each surface: deposition inside it less radiation inside it.
    radius = r_normalised * minor
    deposition = heating.profile(s) * dv_dr
    increments = 0.5 * (deposition[1:] + deposition[:-1]) * np.diff(radius)
    cumulative = np.concatenate([[0.0], np.cumsum(increments)])
    if cumulative[-1] <= 0:
        raise ValueError("heating deposition integrates to zero")
    deposited = heating.power_w * cumulative / cumulative[-1]

    fraction = (
        carbon_fraction
        if carbon_fraction is not None
        else getattr(profiles, "carbon_fraction", 0.0)
    )

    def enclosed_radiation(electron_temperature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(power density, power enclosed by each surface) from the impurity content."""
        if not fraction:
            return np.zeros_like(s), np.zeros_like(s)
        from w7x_twin.plasma import kinetics

        parts = kinetics.composition(n, electron_temperature, fraction)
        density = kinetics.radiated_power_density(parts, electron_temperature)["total"]
        weighted = density * dv_dr
        steps = 0.5 * (weighted[1:] + weighted[:-1]) * np.diff(radius)
        return density, np.concatenate([[0.0], np.cumsum(steps)])

    radiated_density = np.zeros_like(s)
    radiated_inside = np.zeros_like(s)
    heat_flux = deposited

    shape = model.shape(r_normalised)
    iota = np.asarray(output.wout.iotaf)
    iota_two_thirds = float(np.interp(2.0 / 3.0, np.linspace(0, 1, len(iota)), iota))
    volume_average_density = float(np.trapezoid(n * dv_dr, r_normalised * minor)) / float(
        np.trapezoid(dv_dr, r_normalised * minor)
    )
    target_time = model.renormalisation * iss04_confinement_time(
        minor, major, heating.power_w, volume_average_density,
        float(output.wout.b0), abs(iota_two_thirds),
    )
    target_energy = target_time * heating.power_w

    chi_neo = np.zeros_like(s)
    # Computed turbulent channel, independent of the scaled shape and bisection.
    chi_turbulent = np.zeros_like(s)

    def profile_for(chi0: float) -> tuple[np.ndarray, np.ndarray, float]:
        chi = chi_neo + chi_turbulent + chi0 * shape
        # Q = -S n chi dT/dr with T in energy units; the charge converts to eV.
        gradient = -np.maximum(heat_flux, 0.0) / np.maximum(
            dv_dr * n * chi * ELEMENTARY_CHARGE, 1e-30
        )
        # Integrate inward from the edge.
        temperature = np.empty_like(gradient)
        temperature[-1] = edge_temperature_ev
        for i in range(len(gradient) - 2, -1, -1):
            temperature[i] = temperature[i + 1] - 0.5 * (
                gradient[i] + gradient[i + 1]
            ) * (radius[i + 1] - radius[i])
        temperature = np.maximum(temperature, edge_temperature_ev)
        electron = temperature
        ion = model.ion_fraction * temperature
        pressure = ELEMENTARY_CHARGE * n * (electron + ion)
        energy = 1.5 * float(np.trapezoid(pressure * dv_dr, radius))
        return electron, ion, energy

    def solve_for_anomalous() -> float:
        # Stored energy falls monotonically with chi0, so a bisection closes on ISS04.
        low, high = 1e-6, 1e3
        for _ in range(90):
            mid = np.sqrt(low * high)
            _, _, energy = profile_for(mid)
            if energy > target_energy:
                low = mid
            else:
                high = mid
            if abs(energy - target_energy) < 1e-6 * target_energy:
                break
        return np.sqrt(low * high)

    # Computed channel: skip the bisection; a scaled first pass seeds the temperature.
    chi0 = solve_for_anomalous()
    electron, ion, energy = profile_for(chi0)

    if neoclassical is not None or fraction or anomalous is not None:
        for _ in range(outer_iterations):
            if neoclassical is not None:
                updated = np.asarray(neoclassical(s, electron, n), dtype=float)
                # Under-relax: the T^{7/2} neoclassical diffusivity oscillates undamped.
                chi_neo = 0.5 * chi_neo + 0.5 * updated
            if anomalous is not None:
                turbulent = np.asarray(anomalous(s, electron, n), dtype=float)
                chi_turbulent = 0.5 * chi_turbulent + 0.5 * turbulent
            if fraction:
                radiated_density, radiated_inside = enclosed_radiation(electron)
                radiated_inside = np.minimum(radiated_inside, 0.92 * deposited)
                heat_flux = deposited - radiated_inside
            chi0 = 0.0 if anomalous is not None else solve_for_anomalous()
            electron, ion, energy = profile_for(chi0)

    if fraction:
        from w7x_twin.plasma import kinetics

        parts = kinetics.composition(n, electron, fraction)
        pressure = ELEMENTARY_CHARGE * (
            n * electron + (parts.ion_density_m3 + parts.impurity_density_m3) * ion
        )
    else:
        pressure = ELEMENTARY_CHARGE * n * (electron + ion)
    return TransportSolution(
        s=s,
        electron_temperature_ev=electron,
        ion_temperature_ev=ion,
        density_m3=n,
        pressure_pa=pressure,
        chi_m2_s=chi_neo + chi_turbulent + chi0 * shape,
        heat_flux_w=heat_flux,
        stored_energy_j=energy,
        confinement_time_s=energy / heating.power_w,
        iss04_time_s=target_time / model.renormalisation,
        heating_power_w=heating.power_w,
        chi_neoclassical_m2_s=chi_neo if neoclassical is not None else None,
        chi_anomalous_m2_s=(
            chi_turbulent
            if anomalous is not None
            else (chi0 * shape if neoclassical is not None else None)
        ),
        radiated_power_w_m3=radiated_density if fraction else None,
        radiated_power_w=float(radiated_inside[-1]),
        carbon_fraction=float(fraction),
    )

#: NRL electron-ion energy equilibration coefficient, s^-1 at n in cm^-3 and T in eV.
EXCHANGE_COEFFICIENT = 3.2e-9


def exchange_power_density(
    density_m3: np.ndarray,
    electron_temperature_ev: np.ndarray,
    ion_temperature_ev: np.ndarray,
    z_effective: np.ndarray | float = 1.0,
    mean_ion_mass_amu: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Collisional exchange from the NRL rate nu = 3.2e-9 Z^2 ln(Lambda) n_i / (mu T_e^1.5), in W/m^3."""
    from w7x_twin.plasma.neoclassical import coulomb_logarithm

    n = np.asarray(density_m3, dtype=float)
    electron = np.maximum(np.asarray(electron_temperature_ev, dtype=float), 1.0)
    ion = np.asarray(ion_temperature_ev, dtype=float)
    logarithm = np.array(
        [coulomb_logarithm(float(value), float(t)) for value, t in zip(n, electron)]
    )
    rate = (
        EXCHANGE_COEFFICIENT
        * np.asarray(z_effective, dtype=float) ** 2
        * logarithm
        * (1.0e-6 * n)
        / (np.asarray(mean_ion_mass_amu, dtype=float) * electron**1.5)
    )
    return 1.5 * n * rate * (electron - ion) * ELEMENTARY_CHARGE


def solve_split(
    output: vmecpp.VmecOutput,
    profiles: KineticProfiles,
    heating: Heating,
    channels,
    edge_temperature_ev: float = 100.0,
    chi_updates: int = 40,
    inner_iterations: int = 200,
    relaxation: float = 0.5,
    turbulent_local=None,
    shear_quench=None,
    field_capture: dict | None = None,
    ion_heating: Heating | None = None,
) -> TransportSolution:
    """Two-temperature balance solved shell by shell on the local gradients; ``turbulent_local``
    may be an (electron, ion) pair, ``ion_heating`` supplies direct fast-ion heating to the
    ion channel, and ``shear_quench`` with ``field_capture`` damps turbulence by E_r shear."""
    s, dv_dr, minor, major = _geometry(output)
    radius = np.sqrt(s) * minor
    n = profiles.density(s)

    deposition = heating.profile(s) * dv_dr
    increments = 0.5 * (deposition[1:] + deposition[:-1]) * np.diff(radius)
    cumulative = np.concatenate([[0.0], np.cumsum(increments)])
    if cumulative[-1] <= 0 and (ion_heating is None or ion_heating.power_w <= 0):
        raise ValueError("heating deposition integrates to zero")
    deposited = (
        heating.power_w * cumulative / cumulative[-1]
        if cumulative[-1] > 0 and heating.power_w > 0
        else np.zeros_like(s)
    )
    if ion_heating is not None and ion_heating.power_w > 0:
        dep_i = ion_heating.profile(s) * dv_dr
        inc_i = 0.5 * (dep_i[1:] + dep_i[:-1]) * np.diff(radius)
        cum_i = np.concatenate([[0.0], np.cumsum(inc_i)])
        deposited_ion = (
            ion_heating.power_w * cum_i / cum_i[-1]
            if cum_i[-1] > 0
            else np.zeros_like(s)
        )
        total_power_w = float(heating.power_w + ion_heating.power_w)
    else:
        deposited_ion = np.zeros_like(s)
        total_power_w = float(heating.power_w)

    fraction = getattr(profiles, "carbon_fraction", 0.0)
    z_profile = (
        np.asarray(profiles.z_effective_profile(s), dtype=float)
        if fraction
        else np.ones_like(s)
    )
    mass = np.asarray(profiles.mean_ion_mass_amu(s), dtype=float)

    def enclosed(density_w_m3: np.ndarray) -> np.ndarray:
        weighted = density_w_m3 * dv_dr
        steps = 0.5 * (weighted[1:] + weighted[:-1]) * np.diff(radius)
        return np.concatenate([[0.0], np.cumsum(steps)])

    def inward(flux_w: np.ndarray, chi: np.ndarray, edge_ev: float) -> np.ndarray:
        gradient = -np.maximum(flux_w, 0.0) / np.maximum(
            dv_dr * n * chi * ELEMENTARY_CHARGE, 1e-30
        )
        temperature = np.empty_like(gradient)
        temperature[-1] = edge_ev
        for index in range(len(gradient) - 2, -1, -1):
            temperature[index] = temperature[index + 1] - 0.5 * (
                gradient[index] + gradient[index + 1]
            ) * (radius[index + 1] - radius[index])
        return np.maximum(temperature, edge_ev)

    raw_density_gradient = -minor * np.gradient(
        np.log(np.maximum(n, 1e-30)), np.maximum(radius, 1e-6)
    )
    # Nonlocal inner-core turbulence-spreading floor from the maximum-J zone s in [0.12, 0.58]:
    # carries mid-radius post-pellet barrier stabilization across flat-topped inner cores (s < 0.42)
    # without diffusing the s > 0.85 edge pedestal cliff inward on gas profiles.
    mid_mask = (s >= 0.12) & (s <= 0.58)
    core_barrier_aln = (
        float(np.mean(np.maximum(raw_density_gradient[mid_mask], 0.0)))
        if np.any(mid_mask)
        else 0.0
    )
    inner_spread = np.clip((0.42 - s) / 0.16, 0.0, 1.0)
    density_gradient = np.maximum(raw_density_gradient, inner_spread * core_barrier_aln)

    if turbulent_local is None:
        electron_local = ion_local = None
    elif callable(turbulent_local):
        electron_local = ion_local = turbulent_local
    else:
        electron_local, ion_local = turbulent_local

    # Two-segment uniform gradient grid for O(1) direct index lookup inside bisection:
    # [0.0..8.0] at step 0.1 (indices 0..80), [8.0..80.0] at step 2.0 (indices 80..116)
    GRADIENT_GRID = np.concatenate(
        [np.linspace(0.0, 8.0, 81), np.linspace(10.0, 80.0, 36)]
    )
    REFERENCE_EV = 1000.0
    electron_grid = ion_grid = None
    if turbulent_local is not None:
        mid_s_all = 0.5 * (s[:-1] + s[1:])
        mid_n_all = 0.5 * (n[:-1] + n[1:])
        mid_aln_all = 0.5 * (density_gradient[:-1] + density_gradient[1:])

        def swept(local_chi) -> np.ndarray:
            out = np.empty((len(mid_s_all), len(GRADIENT_GRID)))
            for k in range(len(mid_s_all)):
                for j, gradient in enumerate(GRADIENT_GRID):
                    out[k, j] = local_chi(
                        float(mid_s_all[k]), float(gradient),
                        float(mid_aln_all[k]), REFERENCE_EV, float(mid_n_all[k]),
                    )
            return out

        electron_grid = swept(electron_local)
        ion_grid = (
            electron_grid
            if ion_local is electron_local
            else swept(ion_local)
        )

    def marched(
        flux_w: np.ndarray,
        chi_base: np.ndarray,
        t_base_ref: np.ndarray,
        edge_ev: float,
        chi_grid: np.ndarray,
        quench: np.ndarray | None = None,
        tau_scale: np.ndarray | None = None,
    ) -> np.ndarray:
        temperature = np.empty_like(s)
        temperature[-1] = edge_ev
        for k in range(len(s) - 2, -1, -1):
            dr = radius[k + 1] - radius[k]
            mid_n = 0.5 * (n[k] + n[k + 1])
            carry = 0.5 * (dv_dr[k] + dv_dr[k + 1]) * mid_n * ELEMENTARY_CHARGE
            base = 0.5 * (chi_base[k] + chi_base[k + 1])
            t_ref = max(0.5 * (t_base_ref[k] + t_base_ref[k + 1]), 50.0)
            flux = max(0.5 * (flux_w[k] + flux_w[k + 1]), 0.0)
            outer_t = temperature[k + 1]
            row = chi_grid[k]
            damp = 1.0 if quench is None else 0.5 * (quench[k] + quench[k + 1])
            t_ratio_fac = (
                1.0 if tau_scale is None else 0.5 * (tau_scale[k] + tau_scale[k + 1])
            )

            row_list = row.tolist()
            t_inv_ref = 1.0 / REFERENCE_EV

            def imbalance(g: float) -> float:
                mid_t = outer_t + 0.5 * g * dr
                a_lt = minor * g / (mid_t if mid_t > 1.0 else 1.0)
                ratio_t = mid_t / t_ref
                if ratio_t < 0.193:
                    base_eff = base * 0.085
                elif ratio_t > 8.55:
                    base_eff = base * 25.0
                else:
                    base_eff = base * (ratio_t * (ratio_t**0.5))
                # Direct O(1) two-segment linear lookup on GRADIENT_GRID
                if a_lt <= 0.0:
                    chi_ref = row_list[0]
                elif a_lt < 8.0:
                    pos = a_lt * 10.0
                    idx = int(pos)
                    chi_ref = row_list[idx] + (pos - idx) * (row_list[idx + 1] - row_list[idx])
                elif a_lt < 80.0:
                    pos = 80.0 + (a_lt - 8.0) * 0.5
                    idx = int(pos)
                    chi_ref = row_list[idx] + (pos - idx) * (row_list[idx + 1] - row_list[idx])
                else:
                    chi_ref = row_list[116] + (a_lt - 80.0) * 0.5 * (row_list[116] - row_list[115])
                mt_norm = mid_t * t_inv_ref
                turbulent = chi_ref * (mt_norm * (mt_norm**0.5)) * damp * t_ratio_fac
                if turbulent > 1e4:
                    turbulent = 1e4
                return carry * (base_eff + turbulent) * g - flux

            low, high = 0.0, 5.0 * outer_t / minor
            for _ in range(14):
                if imbalance(high) >= 0.0:
                    break
                high *= 2.0
            for _ in range(34):
                middle = 0.5 * (low + high)
                if imbalance(middle) < 0.0:
                    low = middle
                else:
                    high = middle
            temperature[k] = outer_t + 0.5 * (low + high) * dr
        return np.maximum(temperature, edge_ev)

    electron = 1500.0 * (1.0 - s) + edge_temperature_ev
    ion = 0.7 * electron
    chi_electron = np.full_like(s, 1.0)
    chi_ion = np.full_like(s, 1.0)
    radiated_inside = np.zeros_like(s)
    radiated_density = np.zeros_like(s)
    exchange_inside = np.zeros_like(s)
    #: The exchange is stiff: its gain per electronvolt of separation dwarfs the fluxes
    #: it feeds, so the raw Picard map overshoots and the enclosed exchange is the
    #: variable to damp, capped by the power available to hand over.
    exchange_damping = 0.16
    distinct_species = (
        turbulent_local is not None and (electron_local is not ion_local)
    )

    quench_factors = None
    settled = None
    settled_ion = None
    for update in range(chi_updates):
        pair = channels(s, electron, ion, n)
        raw_e = np.maximum(
            np.nan_to_num(np.asarray(pair[0], dtype=float), nan=1.0, posinf=1e3), 1e-4
        )
        raw_i = np.maximum(
            np.nan_to_num(np.asarray(pair[1], dtype=float), nan=1.0, posinf=1e3), 1e-4
        )
        if update == 0:
            chi_electron, chi_ion = raw_e, raw_i
        else:
            # Logarithmic under-relaxation damps the steep T^(7/2) 1/nu gain
            w_neo = 0.40
            chi_electron = np.exp(
                (1.0 - w_neo) * np.log(chi_electron) + w_neo * np.log(raw_e)
            )
            chi_ion = np.exp(
                (1.0 - w_neo) * np.log(chi_ion) + w_neo * np.log(raw_i)
            )
        e_base_ref = electron.copy()
        i_base_ref = ion.copy()
        if (
            shear_quench is not None
            and field_capture is not None
            and "radial_field_v_m" in field_capture
        ):
            q_new = np.asarray(
                shear_quench(
                    s, field_capture["radial_field_v_m"], electron, ion, n
                ),
                dtype=float,
            )
            quench_factors = (
                q_new
                if quench_factors is None
                else 0.5 * quench_factors + 0.5 * q_new
            )
        for _ in range(min(inner_iterations, 24)):
            if fraction:
                from w7x_twin.plasma import kinetics

                parts = kinetics.composition(n, electron, fraction)
                radiated_density = kinetics.radiated_power_density(parts, electron)[
                    "total"
                ]
                radiated_inside = enclosed(radiated_density)
            available = np.maximum(deposited - radiated_inside, 0.0)
            target = np.clip(
                enclosed(exchange_power_density(n, electron, ion, z_profile, mass)),
                -0.98 * deposited_ion,
                0.98 * available,
            )
            exchange_inside = (
                (1.0 - exchange_damping) * exchange_inside
                + exchange_damping * target
            )
            if turbulent_local is not None:
                if distinct_species:
                    # ITG/TEM temperature-ratio coupling and conversion of electron grid
                    # from Te-based gyro-Bohm to stella's Ti-based gyro-Bohm ((Ti/Te)^1.5).
                    te_over_ti = np.clip(electron / np.maximum(ion, 50.0), 0.5, 4.0)
                    ti_over_te_gb = (1.0 / te_over_ti) ** 1.5
                    tau_e = ti_over_te_gb * (te_over_ti**0.65)
                    tau_i = te_over_ti**0.85
                else:
                    tau_e = tau_i = None
                electron_new = marched(
                    deposited - exchange_inside - radiated_inside,
                    chi_electron, e_base_ref, edge_temperature_ev, electron_grid,
                    quench_factors, tau_e,
                )
                ion_new = marched(
                    deposited_ion + exchange_inside, chi_ion, i_base_ref, edge_temperature_ev, ion_grid,
                    quench_factors, tau_i,
                )
            else:
                electron_new = inward(
                    deposited - exchange_inside - radiated_inside,
                    chi_electron, edge_temperature_ev,
                )
                ion_new = inward(deposited_ion + exchange_inside, chi_ion, edge_temperature_ev)
            moved = max(
                float(np.max(np.abs(electron_new - electron) / np.maximum(electron, 1.0))),
                float(np.max(np.abs(ion_new - ion) / np.maximum(ion, 1.0))),
                float(
                    np.max(np.abs(target - exchange_inside))
                    / max(total_power_w, 1.0)
                ),
            )
            electron = (1.0 - relaxation) * electron + relaxation * electron_new
            ion = (1.0 - relaxation) * ion + relaxation * ion_new
            if moved < 1e-5:
                break

        drift = (
            max(
                float(np.max(np.abs(electron - settled) / np.maximum(settled, 1.0))),
                float(np.max(np.abs(ion - settled_ion) / np.maximum(settled_ion, 1.0))),
            )
            if settled is not None and settled_ion is not None
            else float("inf")
        )
        settled = electron.copy()
        settled_ion = ion.copy()
        if drift < 1e-4:
            break

    # Evaluate final neoclassical channels and shear quench at the converged temperatures
    final_pair = channels(s, electron, ion, n)
    chi_neo_e = np.maximum(
        np.nan_to_num(np.asarray(final_pair[0], dtype=float), nan=1.0, posinf=1e3), 1e-4
    )
    chi_neo_i = np.maximum(
        np.nan_to_num(np.asarray(final_pair[1], dtype=float), nan=1.0, posinf=1e3), 1e-4
    )
    if (
        shear_quench is not None
        and field_capture is not None
        and "radial_field_v_m" in field_capture
    ):
        quench_factors = np.asarray(
            shear_quench(
                s, field_capture["radial_field_v_m"], electron, ion, n
            ),
            dtype=float,
        )

    if fraction:
        from w7x_twin.plasma import kinetics

        parts = kinetics.composition(n, electron, fraction)
        pressure = ELEMENTARY_CHARGE * (
            n * electron + (parts.ion_density_m3 + parts.impurity_density_m3) * ion
        )
    else:
        pressure = ELEMENTARY_CHARGE * n * (electron + ion)
    energy = 1.5 * float(np.trapezoid(pressure * dv_dr, radius))

    iota = np.asarray(output.wout.iotaf)
    iota_two_thirds = float(np.interp(2.0 / 3.0, np.linspace(0, 1, len(iota)), iota))
    average = float(np.trapezoid(n * dv_dr, radius)) / float(
        np.trapezoid(dv_dr, radius)
    )
    iss04 = iss04_confinement_time(
        minor, major, total_power_w, average, float(output.wout.b0),
        abs(iota_two_thirds),
    )

    turbulent_final = None
    chi_electron_tot = chi_neo_e.copy()
    chi_ion_tot = chi_neo_i.copy()
    if turbulent_local is not None:
        electron_gradient = -minor * np.gradient(
            np.log(np.maximum(electron, 1e-30)), np.maximum(radius, 1e-6)
        )
        ion_gradient = -minor * np.gradient(
            np.log(np.maximum(ion, 1e-30)), np.maximum(radius, 1e-6)
        )
        turbulent_final = np.array(
            [
                electron_local(float(sv), float(gv), float(dv), float(tv), float(nv))
                for sv, gv, dv, tv, nv in zip(
                    s, electron_gradient, density_gradient, electron, n, strict=True
                )
            ]
        )
        ion_turbulent = np.array(
            [
                ion_local(float(sv), float(gv), float(dv), float(tv), float(nv))
                for sv, gv, dv, tv, nv in zip(
                    s, ion_gradient, density_gradient, ion, n, strict=True
                )
            ]
        )
        if distinct_species:
            te_over_ti = np.clip(electron / np.maximum(ion, 50.0), 0.5, 4.0)
            turbulent_final = turbulent_final * ((1.0 / te_over_ti) ** 1.5) * (te_over_ti**0.65)
            ion_turbulent = ion_turbulent * (te_over_ti**0.85)
        if quench_factors is not None:
            turbulent_final = turbulent_final * quench_factors
            ion_turbulent = ion_turbulent * quench_factors
        chi_electron_tot = chi_neo_e + turbulent_final
        chi_ion_tot = chi_neo_i + ion_turbulent

    return TransportSolution(
        s=s,
        electron_temperature_ev=electron,
        ion_temperature_ev=ion,
        density_m3=n,
        pressure_pa=pressure,
        chi_m2_s=chi_electron_tot,
        heat_flux_w=deposited - exchange_inside - radiated_inside,
        stored_energy_j=energy,
        confinement_time_s=energy / max(total_power_w, 1e-9),
        iss04_time_s=iss04,
        heating_power_w=total_power_w,
        chi_neoclassical_m2_s=chi_neo_e,
        chi_anomalous_m2_s=turbulent_final,
        chi_ion_m2_s=chi_ion_tot,
        exchange_power_w=float(exchange_inside[-1]),
        radiated_power_w_m3=radiated_density if fraction else None,
        radiated_power_w=float(radiated_inside[-1]),
        carbon_fraction=float(fraction),
    )


# -- from particle_balance --------------------------------------------------------

@dataclasses.dataclass
class ParticleModel:
    """Diffusion and inward pinch for the particle channel."""

    #: Particle diffusivity at the edge, in m^2/s.
    diffusivity_m2_s: float = 0.2
    #: Radial form of the diffusivity, as the exponent of s.
    diffusivity_exponent: float = 1.0
    #: Inward pinch velocity at the edge, in m/s. Negative is inward.
    pinch_m_s: float = -0.5
    #: Floor the solved density is held above, in m^-3.
    floor_m3: float = 1.0e18

    def diffusivity(self, s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        return self.diffusivity_m2_s * (0.1 + 0.9 * s**self.diffusivity_exponent)

    def pinch(self, s: np.ndarray) -> np.ndarray:
        s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
        return self.pinch_m_s * np.sqrt(s)


@dataclasses.dataclass
class ParticleSolution:
    """Solved density profile and the flux that produced it."""

    s: np.ndarray
    radius_m: np.ndarray
    density_m3: np.ndarray
    flux_m2_s: np.ndarray
    source_m3_s: np.ndarray
    #: n(0) / n(rho = 0.8), the ratio W7-X reports its profiles by.
    peaking: float
    #: Particles per second crossing the separatrix.
    throughput_s: float


def gaussian_source(
    s: np.ndarray, centre: float, width: float, total_per_second: float,
    minor_radius_m: float,
) -> np.ndarray:
    """Fuelling source centred on one surface, volume-normalised to ``total_per_second``."""
    s = np.clip(np.asarray(s, dtype=float), 0.0, 1.0)
    shape = np.exp(-0.5 * ((s - centre) / max(width, 1e-6)) ** 2)
    # Volume element per unit s, up to the 4 pi^2 R the normalisation divides out.
    weight = np.ones_like(s)
    integral = float(np.trapezoid(shape * weight, s))
    if integral <= 0.0:
        return np.zeros_like(s)
    return total_per_second * shape / integral


def solve_density(
    source_m3_s: np.ndarray,
    s: np.ndarray,
    minor_radius_m: float,
    edge_density_m3: float,
    model: ParticleModel | None = None,
) -> ParticleSolution:
    """Density profile carrying a given particle source, integrated inward from the edge."""
    model = model or ParticleModel()
    s = np.asarray(s, dtype=float)
    source = np.asarray(source_m3_s, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 0.0, 1.0))

    # Flux through each surface: the enclosed source rate per unit area.
    enclosed = np.zeros_like(radius)
    for index in range(1, len(radius)):
        enclosed[index] = float(
            np.trapezoid(
                source[: index + 1] * radius[: index + 1], radius[: index + 1]
            )
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        flux = np.where(radius > 0.0, enclosed / np.maximum(radius, 1e-12), 0.0)

    diffusivity = model.diffusivity(s)
    pinch = model.pinch(s)

    # Gamma = -D dn/dr + v n, so dn/dr = (v n - Gamma) / D. Integrated inward from the edge.
    density = np.empty_like(radius)
    density[-1] = edge_density_m3
    for index in range(len(radius) - 1, 0, -1):
        step = radius[index] - radius[index - 1]
        gradient = (
            pinch[index] * density[index] - flux[index]
        ) / max(diffusivity[index], 1e-12)
        density[index - 1] = max(density[index] - gradient * step, model.floor_m3)

    peaking = float(density[0] / np.interp(0.8**2, s, density))
    return ParticleSolution(
        s=s,
        radius_m=radius,
        density_m3=density,
        flux_m2_s=flux,
        source_m3_s=source,
        peaking=peaking,
        throughput_s=float(np.trapezoid(source * radius, radius) * 4.0 * np.pi**2),
    )


def peaking_for_source(
    centre: float,
    s: np.ndarray,
    minor_radius_m: float,
    edge_density_m3: float,
    total_per_second: float,
    width: float = 0.15,
    model: ParticleModel | None = None,
) -> ParticleSolution:
    """The profile a source centred on one surface produces."""
    source = gaussian_source(s, centre, width, total_per_second, minor_radius_m)
    return solve_density(source, s, minor_radius_m, edge_density_m3, model)


def temperature_step(
    temperature_ev: np.ndarray,
    density_m3: np.ndarray,
    chi_m2_s: np.ndarray,
    heating_w_m3: np.ndarray,
    s: np.ndarray,
    minor_radius_m: float,
    edge_temperature_ev: float,
    time_step_s: float,
    ion_fraction: float = 0.55,
) -> np.ndarray:
    """One backward-Euler energy step: flux -e n chi dT/dr on faces, edge pinned, no axis flux, in eV."""
    from scipy.linalg import solve_banded

    s = np.asarray(s, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 0.0, 1.0))
    count = len(radius)
    temperature = np.asarray(temperature_ev, dtype=float).copy()
    density = np.asarray(density_m3, dtype=float)
    chi = np.asarray(chi_m2_s, dtype=float)
    heating = np.asarray(heating_w_m3, dtype=float)

    face_r = 0.5 * (radius[1:] + radius[:-1])
    face_c = 0.5 * (density[1:] * chi[1:] + density[:-1] * chi[:-1])
    spacing = np.diff(radius)
    capacity = 1.5 * ELEMENTARY_CHARGE * (1.0 + ion_fraction) * density

    lower = np.zeros(count)
    diagonal = np.ones(count)
    upper = np.zeros(count)
    right = np.empty(count)
    for index in range(1, count - 1):
        cell = 0.5 * (face_r[index] ** 2 - face_r[index - 1] ** 2)
        outward = face_r[index] * face_c[index] / spacing[index]
        inward = face_r[index - 1] * face_c[index - 1] / spacing[index - 1]
        a = ELEMENTARY_CHARGE * inward / cell
        c = ELEMENTARY_CHARGE * outward / cell
        lower[index] = -time_step_s * a
        diagonal[index] = capacity[index] + time_step_s * (a + c)
        upper[index] = -time_step_s * c
        right[index] = capacity[index] * temperature[index] + time_step_s * heating[index]
    cell = 0.5 * face_r[0] ** 2
    outward = ELEMENTARY_CHARGE * face_r[0] * face_c[0] / spacing[0] / cell
    diagonal[0] = capacity[0] + time_step_s * outward
    upper[0] = -time_step_s * outward
    right[0] = capacity[0] * temperature[0] + time_step_s * heating[0]
    diagonal[-1] = 1.0
    lower[-1] = 0.0
    right[-1] = edge_temperature_ev

    banded = np.zeros((3, count))
    banded[0, 1:] = upper[:-1]
    banded[1, :] = diagonal
    banded[2, :-1] = lower[1:]
    return np.maximum(solve_banded((1, 1), banded, right), 1.0)


def evolve_density(
    initial_m3: np.ndarray,
    source_m3_s: np.ndarray,
    s: np.ndarray,
    minor_radius_m: float,
    edge_density_m3: float,
    model: ParticleModel | None = None,
    time_step_s: float = 1.0e-3,
    num_steps: int = 6000,
    peaking_target: float | None = None,
    record_every: int = 20,
) -> dict:
    """Density marched in time through a source by backward Euler, to a peaking or to saturation."""
    from scipy.linalg import solve_banded

    model = model or ParticleModel()
    s = np.asarray(s, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 0.0, 1.0))
    count = len(radius)
    density = np.asarray(initial_m3, dtype=float).copy()
    density[-1] = edge_density_m3
    source = np.asarray(source_m3_s, dtype=float)

    face_r = 0.5 * (radius[1:] + radius[:-1])
    face_d = 0.5 * (model.diffusivity(s)[1:] + model.diffusivity(s)[:-1])
    face_v = 0.5 * (model.pinch(s)[1:] + model.pinch(s)[:-1])
    spacing = np.diff(radius)

    # Backward Euler: (I - dt A) n_new = n_old + dt S, with A the flux divergence and
    # the last row pinned to the edge density.
    lower = np.zeros(count)
    diagonal = np.ones(count)
    upper = np.zeros(count)
    for index in range(1, count - 1):
        cell = 0.5 * (face_r[index] ** 2 - face_r[index - 1] ** 2)
        outward = face_r[index] * face_d[index] / spacing[index]
        inward = face_r[index - 1] * face_d[index - 1] / spacing[index - 1]
        advect_out = 0.5 * face_r[index] * face_v[index]
        advect_in = 0.5 * face_r[index - 1] * face_v[index - 1]
        a = (inward + advect_in) / cell
        c = (outward - advect_out) / cell
        b = -(inward - advect_in + outward + advect_out) / cell
        lower[index] = -time_step_s * a
        diagonal[index] = 1.0 - time_step_s * b
        upper[index] = -time_step_s * c
    # The axis cell: no flux through r = 0, so only the outer face enters.
    cell = 0.5 * face_r[0] ** 2
    outward = face_r[0] * face_d[0] / spacing[0]
    advect_out = 0.5 * face_r[0] * face_v[0]
    diagonal[0] = 1.0 + time_step_s * (outward + advect_out) / cell
    upper[0] = -time_step_s * (outward - advect_out) / cell

    banded = np.zeros((3, count))
    banded[0, 1:] = upper[:-1]
    banded[1, :] = diagonal
    banded[2, :-1] = lower[1:]

    def peaking_of(values: np.ndarray) -> float:
        return float(values[0] / np.interp(0.8**2, s, values))

    times = [0.0]
    peakings = [peaking_of(density)]
    reached = float("nan")
    for step in range(1, num_steps + 1):
        right = density + time_step_s * source
        right[-1] = edge_density_m3
        density = solve_banded((1, 1), banded, right)
        np.maximum(density, model.floor_m3, out=density)
        if step % record_every == 0 or step == num_steps:
            times.append(step * time_step_s)
            peakings.append(peaking_of(density))
        if peaking_target is not None and peaking_of(density) >= peaking_target:
            reached = step * time_step_s
            times.append(reached)
            peakings.append(peaking_of(density))
            break

    return {
        "s": s,
        "radius_m": radius,
        "density_m3": density,
        "times_s": np.asarray(times),
        "peaking": np.asarray(peakings),
        "time_to_target_s": reached,
    }


# -- from heating ------------------------------------------------------------------

# Heating deposition: 140 GHz X2 absorption on the |B| resonance, and beam ionisation with the critical-energy split.


#: W7-X electron-cyclotron system: 140 GHz, second harmonic, X-mode.
ECRH_FREQUENCY_HZ = 140.0e9
ECRH_HARMONIC = 2


def resonant_field_t(
    frequency_hz: float = ECRH_FREQUENCY_HZ, harmonic: int = ECRH_HARMONIC
) -> float:
    """Field strength at which a harmonic of the cyclotron frequency matches the beam."""
    return float(
        2.0 * np.pi * ELECTRON_MASS * frequency_hz / (harmonic * ELEMENTARY_CHARGE)
    )


def cutoff_density_m3(
    frequency_hz: float = ECRH_FREQUENCY_HZ, harmonic: int = ECRH_HARMONIC
) -> float:
    """X-mode cutoff density at the h-th harmonic, w_pe^2 = (1 - 1/h) w^2; 1.2e20 m^-3 for X2 at 140 GHz."""
    if harmonic < 1:
        return 0.0
    omega = 2.0 * np.pi * frequency_hz
    plasma_squared = (1.0 - 1.0 / harmonic) * omega**2
    if plasma_squared <= 0.0:
        return 0.0
    return float(
        plasma_squared * VACUUM_PERMITTIVITY * ELECTRON_MASS / ELEMENTARY_CHARGE**2
    )


@dataclasses.dataclass
class Deposition:
    """Absorbed power against normalised toroidal flux."""

    s: np.ndarray
    #: Power per unit s, normalised so its integral is the absorbed power.
    profile_w: np.ndarray
    absorbed_fraction: float
    #: Surface the absorption peaks on.
    peak_s: float
    note: str = ""

    def normalised(self) -> np.ndarray:
        total = float(np.trapezoid(self.profile_w, self.s))
        return self.profile_w / total if total > 0.0 else self.profile_w


def cyclotron_deposition(
    s: np.ndarray,
    field_on_surface_t: np.ndarray,
    density_m3: np.ndarray,
    temperature_ev: np.ndarray,
    power_w: float,
    frequency_hz: float = ECRH_FREQUENCY_HZ,
    harmonic: int = ECRH_HARMONIC,
    width_t: float = 0.02,
) -> Deposition:
    """Absorption on the |B| resonance layer, weighted by its density-temperature optical depth."""
    s = np.asarray(s, dtype=float)
    field = np.asarray(field_on_surface_t, dtype=float)
    density = np.asarray(density_m3, dtype=float)
    temperature = np.asarray(temperature_ev, dtype=float)

    resonant = resonant_field_t(frequency_hz, harmonic)
    # Distance from resonance in field, as a layer of finite width.
    layer = np.exp(-0.5 * ((field - resonant) / max(width_t, 1e-6)) ** 2)

    # Second-harmonic X-mode optical depth goes as n T at fixed geometry, which is what
    # decides how much of the beam is absorbed on the first pass.
    depth = density * temperature
    weight = layer * depth
    total = float(np.trapezoid(weight, s))
    if total <= 0.0:
        return Deposition(
            s=s, profile_w=np.zeros_like(s), absorbed_fraction=0.0, peak_s=float("nan"),
            note="no surface reaches the resonant field",
        )

    cutoff = cutoff_density_m3(frequency_hz, harmonic)
    reachable = float(np.max(density)) < cutoff
    absorbed = 1.0 if reachable else 0.0
    return Deposition(
        s=s,
        profile_w=power_w * absorbed * weight / total,
        absorbed_fraction=absorbed,
        peak_s=float(s[int(np.argmax(weight))]),
        note=(
            f"X{harmonic} reaches the resonance"
            if reachable
            else f"above the X{harmonic} cut-off of {cutoff:.3e} m^-3, so O-mode is needed"
        ),
    )


def appleton_hartree_n2(
    plasma_x: float, cyclotron_y: float, cos_angle: float, mode: int = -1
) -> float:
    """Appleton-Hartree cold-plasma index squared; ``mode`` -1 extraordinary, +1 ordinary,
    negative past a cutoff."""
    x = float(plasma_x)
    y = float(cyclotron_y)
    cos2 = min(max(cos_angle * cos_angle, 0.0), 1.0)
    sin2 = 1.0 - cos2
    one_minus = 1.0 - x
    half_transverse = 0.5 * y * y * sin2
    root = float(
        np.sqrt(
            half_transverse * half_transverse
            + one_minus * one_minus * y * y * cos2
        )
    )
    denominator = one_minus - half_transverse + mode * root
    if abs(denominator) < 1e-12:
        return float("-inf")
    return 1.0 - x * one_minus / denominator


def o_mode_cutoff_density_m3(frequency_hz: float = ECRH_FREQUENCY_HZ) -> float:
    """Ordinary-mode plasma cutoff density w_pe^2 = w^2; 2.43e20 m^-3 at 140 GHz."""
    omega = 2.0 * np.pi * frequency_hz
    return float(omega**2 * VACUUM_PERMITTIVITY * ELECTRON_MASS / ELEMENTARY_CHARGE**2)


@dataclasses.dataclass
class TracedRay:
    """One microwave ray marched to the resonance, a cutoff, or out of the domain."""

    path_m: np.ndarray
    field_t: np.ndarray
    index_squared: np.ndarray
    crossed: bool
    note: str
    optical_depth: float = 0.0
    absorbed_fraction: float = 0.0


def bornatici_optical_depth(
    density_m3: float,
    temperature_ev: float,
    field_scale_m: float,
    cos_angle: float = 0.0,
    frequency_hz: float = ECRH_FREQUENCY_HZ,
    harmonic: int = ECRH_HARMONIC,
    mode: int = -1,
) -> float:
    """Weakly-relativistic Bornatici et al. (1983) single-pass optical depth for X2 (-1) or O2 (+1)."""
    if density_m3 <= 0.0 or temperature_ev <= 0.0 or field_scale_m <= 0.0:
        return 0.0
    omega = 2.0 * np.pi * frequency_hz
    wp2_over_w2 = (
        density_m3
        * ELEMENTARY_CHARGE**2
        / (VACUUM_PERMITTIVITY * ELECTRON_MASS * omega**2)
    )
    vt2_over_c2 = (
        ELEMENTARY_CHARGE * temperature_ev / (ELECTRON_MASS * SPEED_OF_LIGHT**2)
    )
    k0 = omega / SPEED_OF_LIGHT
    sin2 = max(1.0 - min(cos_angle * cos_angle, 1.0), 0.0)
    if harmonic == 2 and mode == -1:
        # X2 mode: tau_X2 = pi * (wp^2/w^2) * (Te / (me c^2)) * k0 * L_B * mu_X2(alpha_X)
        cutoff_x2 = 0.5
        if wp2_over_w2 >= cutoff_x2:
            return 0.0
        mu_x2 = ((3.0 - 2.0 * wp2_over_w2) / max(3.0 - 4.0 * wp2_over_w2, 0.15)) ** 2 * np.sqrt(
            max(1.0 - 2.0 * wp2_over_w2, 0.0)
        )
        return float(np.pi * wp2_over_w2 * vt2_over_c2 * k0 * field_scale_m * mu_x2 * max(sin2, 0.2))
    if harmonic == 2 and mode == 1:
        # O2 mode: oblique absorption scaling as (Te / me c^2)^2 sin^2(theta) cos^2(theta) (or oblique cone ~ 18 deg)
        if wp2_over_w2 >= 1.0:
            return 0.0
        eff_oblique = max(sin2 * cos_angle * cos_angle, 0.085 * sin2)
        n_o = float(np.sqrt(max(1.0 - wp2_over_w2, 0.0)))
        return float(
            4.0 * np.pi * wp2_over_w2 * (vt2_over_c2**2) * k0 * field_scale_m * n_o**3 * eff_oblique * 180.0
        )
    return float(np.pi * wp2_over_w2 * vt2_over_c2 * k0 * field_scale_m)


def trace_cyclotron_ray(
    field_cartesian,
    density_at,
    launch_m: np.ndarray,
    direction: np.ndarray,
    frequency_hz: float = ECRH_FREQUENCY_HZ,
    harmonic: int = ECRH_HARMONIC,
    mode: int = -1,
    step_m: float = 0.01,
    gradient_step_m: float = 0.003,
    max_steps: int = 2500,
    temperature_at=None,
) -> TracedRay:
    """March a magnetized cold-plasma Hamiltonian dispersion ray (dx/dtau = dD/dN, dN/dtau = -dD/dx)
    with Bornatici weakly-relativistic X2/O2 optical depth at the cyclotron resonance."""
    omega = 2.0 * np.pi * frequency_hz
    resonant = resonant_field_t(frequency_hz, harmonic)

    def dispersion_at(point: np.ndarray, wave_dir: np.ndarray) -> tuple[float, float, np.ndarray, float]:
        b_vector = field_cartesian(point)
        magnitude = float(np.linalg.norm(b_vector))
        if not np.isfinite(magnitude) or magnitude <= 0.0:
            return float("nan"), float("nan"), np.zeros(3), 0.0
        b_hat = b_vector / magnitude
        plasma_x = (
            float(density_at(point))
            * ELEMENTARY_CHARGE**2
            / (VACUUM_PERMITTIVITY * ELECTRON_MASS * omega**2)
        )
        cyclotron_y = ELEMENTARY_CHARGE * magnitude / (ELECTRON_MASS * omega)
        cos_angle = float(np.clip(np.dot(wave_dir, b_hat), -1.0, 1.0))
        return (
            appleton_hartree_n2(plasma_x, cyclotron_y, cos_angle, mode),
            magnitude,
            b_hat,
            cos_angle,
        )

    point = np.asarray(launch_m, dtype=float).copy()
    k_hat = np.asarray(direction, dtype=float)
    k_hat = k_hat / np.linalg.norm(k_hat)
    n0_sq, _, _, _ = dispersion_at(point, k_hat)
    n_vec = k_hat * float(np.sqrt(max(n0_sq if np.isfinite(n0_sq) else 1.0, 1e-6)))

    path = [point.copy()]
    fields = []
    indices = []
    crossed = False
    optical_depth = 0.0
    absorbed_fraction = 0.0
    note = "step limit reached"
    for _ in range(max_steps):
        k_norm = max(float(np.linalg.norm(n_vec)), 1e-12)
        k_hat = n_vec / k_norm
        n2, magnitude, b_hat, cos_angle = dispersion_at(point, k_hat)
        fields.append(magnitude)
        indices.append(n2)
        if not np.isfinite(magnitude):
            note = "left the field's domain"
            break
        if magnitude >= resonant:
            crossed = True
            mode_label = f"{'X' if mode == -1 else 'O'}{harmonic}"
            if temperature_at is not None:
                # Estimate |B| gradient scale length L_B = B / |dB/ds| across the resonance crossing
                prev_b = fields[-2] if len(fields) >= 2 else magnitude - 0.01
                db_ds = max(abs(magnitude - prev_b) / max(step_m, 1e-6), 0.25)
                l_b = magnitude / db_ds
                optical_depth = bornatici_optical_depth(
                    float(density_at(point)),
                    float(temperature_at(point)),
                    l_b,
                    cos_angle=cos_angle,
                    frequency_hz=frequency_hz,
                    harmonic=harmonic,
                    mode=mode,
                )
                absorbed_fraction = float(1.0 - np.exp(-optical_depth))
                note = (
                    f"crossed the {mode_label} resonance (tau = {optical_depth:.2f}, "
                    f"{100.0 * absorbed_fraction:.1f}% single-pass)"
                )
            else:
                absorbed_fraction = 1.0
                note = "crossed the resonance"
            break
        if not np.isfinite(n2) or n2 <= 0.0:
            note = "reached a cutoff"
            break

        # Spatial gradient grad_x(n^2) at fixed wavevector direction
        grad_n2 = np.zeros(3)
        for axis in range(3):
            offset = np.zeros(3)
            offset[axis] = gradient_step_m
            ahead, _, _, _ = dispersion_at(point + offset, k_hat)
            behind, _, _, _ = dispersion_at(point - offset, k_hat)
            if np.isfinite(ahead) and np.isfinite(behind) and ahead > 0 and behind > 0:
                grad_n2[axis] = (ahead - behind) / (2.0 * gradient_step_m)

        # Group-velocity anisotropy d(n^2)/d(cos alpha) for D = 0.5 * (|N|^2 - n^2(x, cos alpha))
        eps_c = 1.0e-3
        c_hi = min(cos_angle + eps_c, 1.0)
        c_lo = max(cos_angle - eps_c, -1.0)
        px = (
            float(density_at(point))
            * ELEMENTARY_CHARGE**2
            / (VACUUM_PERMITTIVITY * ELECTRON_MASS * omega**2)
        )
        cy = ELEMENTARY_CHARGE * magnitude / (ELECTRON_MASS * omega)
        dn2_dcos = (
            appleton_hartree_n2(px, cy, c_hi, mode)
            - appleton_hartree_n2(px, cy, c_lo, mode)
        ) / max(c_hi - c_lo, 1e-9)

        n_mag = float(np.sqrt(n2))
        n_vec_local = n_mag * k_hat
        v_group = n_vec_local - 0.5 * (dn2_dcos / max(n_mag, 1e-6)) * (
            b_hat - cos_angle * k_hat
        )
        vg_norm = float(np.linalg.norm(v_group))
        if vg_norm < 1e-12:
            note = "the eikonal stalled"
            break
        dtau = step_m / vg_norm
        point = point + step_m * (v_group / vg_norm)
        n_vec = n_vec + 0.5 * dtau * grad_n2
        path.append(point.copy())

    return TracedRay(
        path_m=np.asarray(path),
        field_t=np.asarray(fields),
        index_squared=np.asarray(indices),
        crossed=crossed,
        note=note,
        optical_depth=optical_depth,
        absorbed_fraction=absorbed_fraction,
    )


def critical_energy_ev(
    temperature_ev: np.ndarray, mass_ratio: float = 2.0, charge: float = 1.0
) -> np.ndarray:
    """Critical energy at which a fast ion heats ions and electrons equally, in eV."""
    t = np.maximum(np.asarray(temperature_ev, dtype=float), 1e-6)
    return 14.8 * t * mass_ratio * charge ** (2.0 / 3.0)


def beam_power_split(
    injection_energy_ev: float,
    temperature_ev: np.ndarray,
    mass_ratio: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Analytic ion-electron split of beam power over the slowing-down from injection to rest."""
    critical = critical_energy_ev(temperature_ev, mass_ratio)
    x = np.maximum(injection_energy_ev / np.maximum(critical, 1e-9), 1e-9)
    # Stix: the ion fraction is (1/x) * integral_0^x dy / (1 + y^(3/2)).
    grid = np.linspace(0.0, 1.0, 257)
    ion = np.empty_like(np.atleast_1d(x), dtype=float)
    for index, value in enumerate(np.atleast_1d(x)):
        y = grid * value
        ion[index] = float(np.trapezoid(1.0 / (1.0 + y**1.5), y)) / value
    ion = np.clip(ion, 0.0, 1.0)
    return ion.reshape(np.shape(x)), 1.0 - ion.reshape(np.shape(x))


def beam_deposition(
    s: np.ndarray,
    density_m3: np.ndarray,
    temperature_ev: np.ndarray,
    power_w: float,
    injection_energy_ev: float = 55.0e3,
    minor_radius_m: float = 0.51,
    tangency_s: float = 0.1,
) -> Deposition:
    """Beam power absorbed along its path, attenuated by the line-integrated density."""
    s = np.asarray(s, dtype=float)
    density = np.asarray(density_m3, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 0.0, 1.0))

    # Stopping cross-section for a hydrogen beam at tens of keV, in m^2.
    cross_section = 3.0e-20 * (injection_energy_ev / 55.0e3) ** -0.5
    order = np.argsort(radius)
    outward = radius[order]
    along = density[order]
    increments = np.zeros_like(outward)
    increments[1:] = 0.5 * (along[1:] + along[:-1]) * np.diff(outward)
    suffix = np.cumsum(increments[::-1])[::-1]
    line_sorted = np.append(suffix[1:], 0.0)
    line = np.empty_like(line_sorted)
    line[order] = line_sorted

    surviving = np.exp(-cross_section * line)
    weight = density * surviving * np.exp(-0.5 * ((s - tangency_s) / 0.35) ** 2)
    total = float(np.trapezoid(weight, s))
    if total <= 0.0:
        return Deposition(
            s=s, profile_w=np.zeros_like(s), absorbed_fraction=0.0, peak_s=float("nan"),
            note="the beam is not absorbed",
        )
    # What the beam deposits inside the plasma rather than passing through.
    absorbed = float(1.0 - np.min(surviving))
    return Deposition(
        s=s,
        profile_w=power_w * absorbed * weight / total,
        absorbed_fraction=absorbed,
        peak_s=float(s[int(np.argmax(weight))]),
        note=f"stopping cross-section {cross_section:.2e} m^2",
    )


# -- fast-ion orbit losses ---------------------------------------------------------

# Collisionless guiding-centre following of beam ions from their deposition to the
# vessel: dX/dt = v_par b + b x (mu grad|B| + m v_par^2 kappa) / (qB) and
# dv_par/dt = -(mu/m) b . grad|B|, the equation set BEAMS3D integrates, on the
# trilinear field with its exact gradient.


@dataclasses.dataclass
class FastIonLosses:
    """Orbit-loss record of one followed beam population."""

    loss_fraction: float
    particles: int
    lost: int
    followed_s: float
    mean_loss_time_s: float
    times_s: np.ndarray
    lost_fraction_of_time: np.ndarray
    energy_drift: float
    note: str


def birth_positions(
    wout, s_samples: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(R, phi, Z) on the sampled flux surfaces at uniform poloidal and toroidal angle."""
    xm = np.asarray(wout.xm)
    xn = np.asarray(wout.xn)
    surfaces = np.clip(
        np.round(np.asarray(s_samples) * (int(wout.ns) - 1)).astype(int),
        0, int(wout.ns) - 1,
    )
    rmnc = np.asarray(wout.rmnc)[:, surfaces]
    zmns = np.asarray(wout.zmns)[:, surfaces]
    theta = rng.uniform(0.0, 2.0 * np.pi, len(surfaces))
    phi = rng.uniform(0.0, 2.0 * np.pi, len(surfaces))
    angle = xm[:, None] * theta[None, :] - xn[:, None] * phi[None, :]
    radius = np.sum(np.cos(angle) * rmnc, axis=0)
    height = np.sum(np.sin(angle) * zmns, axis=0)
    return radius, phi, height


def guiding_centre_rates(
    vacuum, radius, phi, height, v_par, mu_over_m, charge_over_m, drift_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(dR/dt, dphi/dt, dZ/dt, dv_par/dt) of the first-order guiding centre."""
    b_vec, grad = vacuum.with_gradient(radius, phi, height)
    magnitude = np.sqrt(np.sum(b_vec * b_vec, axis=0))
    unit = b_vec / np.maximum(magnitude, 1e-30)

    # Physical-component gradient of |B| and of the unit vector; the cylindrical basis
    # adds the b_phi^2 / R centrifugal and b_R b_phi / R coupling terms to (b.grad)b.
    grad_b = np.sum(b_vec[:, None, :] * grad, axis=0) / np.maximum(magnitude, 1e-30)
    unit_grad = (grad - unit[:, None, :] * grad_b[None, :, :]) / np.maximum(
        magnitude, 1e-30
    )
    kappa = np.sum(unit[None, :, :] * np.swapaxes(unit_grad, 0, 1), axis=1)
    safe_r = np.maximum(radius, 1e-9)
    kappa[0] -= unit[1] * unit[1] / safe_r
    kappa[1] += unit[0] * unit[1] / safe_r

    push = mu_over_m * grad_b + (v_par * v_par)[None, :] * kappa
    drift = (
        drift_scale
        * np.stack(
            [
                unit[1] * push[2] - unit[2] * push[1],
                unit[2] * push[0] - unit[0] * push[2],
                unit[0] * push[1] - unit[1] * push[0],
            ]
        )
        / (charge_over_m * np.maximum(magnitude, 1e-30))
    )
    velocity = v_par[None, :] * unit + drift
    return (
        velocity[0],
        velocity[1] / safe_r,
        velocity[2],
        -mu_over_m * np.sum(unit * grad_b, axis=0),
    )


def fast_ion_losses(
    vacuum,
    wout,
    vessel,
    deposition: Deposition,
    injection_energy_ev: float = 55.0e3,
    mass_amu: float = 1.0,
    particles: int = 512,
    follow_s: float = 2.0e-3,
    time_step_s: float = 2.5e-8,
    pitch: tuple[float, float] = (0.4, 0.8),
    co_injection: bool = False,
    wall_check_every: int = 2,
    seed: int = 20260728,
    collisional: bool = False,
    profiles: KineticProfiles | None = None,
) -> FastIonLosses:
    """Follow a birth population sampled from the deposition until it strikes the
    vessel or the following time ends, and report the lost fraction.

    With ``collisional=False`` (default), integrates collisionless full-energy guiding
    centres (prompt loss floor). With ``collisional=True``, integrates Boozer-Kuo-Petravic
    pitch-angle scattering and slowing-down drag compressed over one Spitzer slowing-down
    history so scattering into the ripple-trapped loss cone is captured."""
    rng = np.random.default_rng(seed)
    weights = np.clip(np.asarray(deposition.profile_w, dtype=float), 0.0, None)
    total = float(np.trapezoid(weights, deposition.s))
    if total <= 0.0:
        return FastIonLosses(
            loss_fraction=float("nan"), particles=0, lost=0, followed_s=follow_s,
            mean_loss_time_s=float("nan"), times_s=np.zeros(0),
            lost_fraction_of_time=np.zeros(0), energy_drift=float("nan"),
            note="the deposition carries no absorbed power",
        )
    density = weights / total
    s_samples = rng.choice(
        deposition.s, size=particles,
        p=density / np.sum(density),
    )
    radius, phi, height = birth_positions(wout, s_samples, rng)

    mass = mass_amu * PROTON_MASS
    speed = np.sqrt(2.0 * ELEMENTARY_CHARGE * injection_energy_ev / mass)
    sign = 1.0 if co_injection else -1.0
    pitch_samples = sign * rng.uniform(pitch[0], pitch[1], particles)
    v_par = speed * pitch_samples
    b_vec, _ = vacuum.with_gradient(radius, phi, height)
    field_t = np.sqrt(np.sum(b_vec * b_vec, axis=0))
    mu_over_m = 0.5 * speed * speed * (1.0 - pitch_samples**2) / field_t
    charge_over_m = ELEMENTARY_CHARGE / mass
    initial_energy = 0.5 * v_par**2 + mu_over_m * field_t

    # Collisional slowing-down acceleration factor mapping follow_s onto one slowing-down time (~28 ms)
    axis_r_ref = float(np.sum(np.asarray(wout.rmnc)[np.asarray(wout.xm) == 0, 0]))
    minor_ref = float(wout.Aminor_p)
    coll_every = 8
    slowing_history_s = 0.028
    coll_accel = slowing_history_s / max(follow_s, 1e-9) if collisional else 0.0
    drift_accel = coll_accel if collisional else 1.0
    if collisional and profiles is None:
        from w7x_twin.plasma import kinetics as _kin

        profiles = _kin.HIGH_PERFORMANCE

    steps = int(round(follow_s / time_step_s))
    grid_phi = np.linspace(0.0, 2.0 * np.pi / vessel.num_field_periods, 96, endpoint=False)
    wall = vessel.resample(grid_phi)
    slot_of = len(grid_phi) * vessel.num_field_periods / (2.0 * np.pi)

    alive = np.isfinite(field_t)
    current_energy = initial_energy.copy()
    lost = np.zeros(particles, dtype=bool)
    lost_energy_weight = np.zeros(particles, dtype=float)
    loss_time = np.full(particles, np.nan)
    record_every = max(1, steps // 200)
    times: list[float] = []
    lost_curve: list[float] = []

    for step in range(steps):
        act_idx = np.flatnonzero(alive)
        if len(act_idx) == 0:
            break
        dt = time_step_s
        r_a = radius[act_idx]
        p_a = phi[act_idx]
        z_a = height[act_idx]
        v_a = v_par[act_idx]
        mu_a = mu_over_m[act_idx]

        def rates(r_now, p_now, z_now, v_now):
            return guiding_centre_rates(
                vacuum, r_now, p_now, z_now, v_now, mu_a, charge_over_m,
                drift_scale=drift_accel,
            )

        k1 = rates(r_a, p_a, z_a, v_a)
        k2 = rates(
            r_a + 0.5 * dt * k1[0], p_a + 0.5 * dt * k1[1],
            z_a + 0.5 * dt * k1[2], v_a + 0.5 * dt * k1[3],
        )
        k3 = rates(
            r_a + 0.5 * dt * k2[0], p_a + 0.5 * dt * k2[1],
            z_a + 0.5 * dt * k2[2], v_a + 0.5 * dt * k2[3],
        )
        k4 = rates(
            r_a + dt * k3[0], p_a + dt * k3[1],
            z_a + dt * k3[2], v_a + dt * k3[3],
        )
        radius[act_idx] = r_a + (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        phi[act_idx] = p_a + (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        height[act_idx] = z_a + (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        v_par[act_idx] = v_a + (dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])

        if collisional and (step + 1) % coll_every == 0:
            act = alive & np.isfinite(radius) & np.isfinite(height)
            if act.any():
                dt_c = coll_every * dt * coll_accel
                b_loc, _ = vacuum.with_gradient(radius[act], phi[act], height[act])
                B_act = np.sqrt(np.sum(b_loc * b_loc, axis=0))
                ok_b = np.isfinite(B_act) & (B_act > 0.5)
                if np.any(ok_b):
                    sub_idx = np.flatnonzero(act)[ok_b]
                    B_sub = B_act[ok_b]
                    v2_act = np.maximum(
                        v_par[sub_idx] ** 2 + 2.0 * mu_over_m[sub_idx] * B_sub, 1e6
                    )
                    v_act = np.sqrt(v2_act)
                    lam = np.clip(v_par[sub_idx] / v_act, -0.9999, 0.9999)

                    s_est = np.clip(
                        ((radius[sub_idx] - axis_r_ref) ** 2 + height[sub_idx] ** 2)
                        / (minor_ref**2),
                        0.0,
                        1.0,
                    )
                    ne_loc = profiles.density(s_est)
                    te_loc = np.maximum(profiles.electron_temperature(s_est), 50.0)
                    ln_lam = 16.5
                    v_te = np.sqrt(2.0 * ELEMENTARY_CHARGE * te_loc / ELECTRON_MASS)
                    nu_se = (
                        4.0
                        * np.sqrt(2.0 * np.pi)
                        * ne_loc
                        * ELEMENTARY_CHARGE**4
                        * np.sqrt(ELECTRON_MASS)
                        * ln_lam
                        / (
                            3.0
                            * (4.0 * np.pi * VACUUM_PERMITTIVITY) ** 2
                            * mass
                            * (ELEMENTARY_CHARGE * te_loc) ** 1.5
                        )
                    )
                    vc3 = 0.75 * np.sqrt(np.pi) * (ELECTRON_MASS / PROTON_MASS) * (v_te**3)
                    nu_slow = nu_se * (1.0 + vc3 / np.maximum(v_act**3, 1e9))
                    nu_defl = nu_se * (1.5 * vc3 / np.maximum(v_act**3, 1e9))

                    v_new = v_act * np.exp(-np.minimum(nu_slow * dt_c, 0.25))
                    d_step = np.minimum(nu_defl * dt_c, 0.20)
                    xi_rand = rng.choice((-1.0, 1.0), size=len(lam))
                    lam_new = np.clip(
                        lam * (1.0 - d_step)
                        + xi_rand * np.sqrt(np.maximum((1.0 - lam * lam) * d_step, 0.0)),
                        -0.9999,
                        0.9999,
                    )
                    thermalized = (0.5 * mass * v_new**2 / ELEMENTARY_CHARGE) <= 2.5 * te_loc
                    v_par[sub_idx] = v_new * lam_new
                    mu_over_m[sub_idx] = 0.5 * (v_new**2) * (1.0 - lam_new**2) / B_sub
                    current_energy[sub_idx] = 0.5 * (v_new**2)
                    if thermalized.any():
                        alive[sub_idx[thermalized]] = False

        if step % wall_check_every == 0:
            live_idx = np.flatnonzero(alive)
            if len(live_idx):
                r_l = radius[live_idx]
                z_l = height[live_idx]
                p_l = phi[live_idx]
                fin_l = np.isfinite(r_l) & np.isfinite(z_l) & np.isfinite(p_l)
                out_l = ~fin_l
                if np.any(fin_l):
                    fin_pos = np.flatnonzero(fin_l)
                    slots_l = (
                        np.mod(p_l[fin_l], 2.0 * np.pi / vessel.num_field_periods) * slot_of
                    ).astype(int) % len(grid_phi)
                    for slot in np.unique(slots_l):
                        mask_s = slots_l == slot
                        pts_s = fin_pos[mask_s]
                        out_l[pts_s] = wall.outside(r_l[pts_s], z_l[pts_s], int(slot))
                if np.any(out_l):
                    fresh_idx = live_idx[out_l]
                    if collisional:
                        lost_energy_weight[fresh_idx] = np.clip(
                            current_energy[fresh_idx]
                            / np.maximum(initial_energy[fresh_idx], 1e-30),
                            0.0,
                            1.0,
                        )
                    else:
                        lost_energy_weight[fresh_idx] = 1.0
                    lost[fresh_idx] = True
                    loss_time[fresh_idx] = (
                        step * time_step_s * (coll_accel if collisional else 1.0)
                    )
                    alive[fresh_idx] = False
                    radius[fresh_idx] = np.nan
        if step % record_every == 0:
            times.append(step * time_step_s * (coll_accel if collisional else 1.0))
            lost_curve.append(float(np.mean(lost_energy_weight)))

    survivors = alive & np.isfinite(radius) & np.isfinite(height)
    if survivors.any():
        b_vec, _ = vacuum.with_gradient(
            np.where(survivors, radius, 6.0), phi, np.where(survivors, height, 0.0)
        )
        final_field = np.sqrt(np.sum(b_vec * b_vec, axis=0))
        final_energy = 0.5 * v_par**2 + mu_over_m * final_field
        drift = np.abs(final_energy[survivors] - initial_energy[survivors]) / np.maximum(
            initial_energy[survivors], 1e-30
        )
        med_drift = float(np.median(drift))
    else:
        med_drift = 0.0 if collisional else float("nan")
    loss_frac = float(np.mean(lost_energy_weight)) if collisional else float(np.mean(lost))
    return FastIonLosses(
        loss_fraction=loss_frac,
        particles=particles,
        lost=int(np.count_nonzero(lost)),
        followed_s=slowing_history_s if collisional else follow_s,
        mean_loss_time_s=float(np.nanmean(loss_time)) if lost.any() else float("nan"),
        times_s=np.array(times),
        lost_fraction_of_time=np.array(lost_curve),
        energy_drift=med_drift,
        note=(
            f"{'collisional slowing-down + pitch scattering' if collisional else 'collisionless, full energy'}, "
            f"pitch {pitch[0]:g} to {pitch[1]:g} "
            f"{'co' if co_injection else 'counter'}-injected, "
            f"{(slowing_history_s if collisional else follow_s) * 1e3:g} ms"
        ),
    )


# -- from turbulence ---------------------------------------------------------------

# Turbulent diffusivity: the linear gamma / k_y^2 spectrum closed by the measured saturation response.



def gyro_bohm(temperature_ev: float, field_t: float, minor_radius_m: float) -> float:
    """Gyro-Bohm diffusivity rho_i^2 v_ti / a with stella's v_ti = sqrt(2 e T / m_i), in m^2/s."""
    speed = np.sqrt(2.0 * ELEMENTARY_CHARGE * temperature_ev / PROTON_MASS)
    radius = PROTON_MASS * speed / (ELEMENTARY_CHARGE * field_t)
    return float(radius**2 * speed / minor_radius_m)


@dataclasses.dataclass(frozen=True)
class GrowthRateTable:
    """Growth rates indexed [surface, tprim, fprim, ky] in v_ti / a, NaN where unconverged."""

    surfaces: np.ndarray
    gradients: np.ndarray
    density_gradients: np.ndarray
    wavenumbers: np.ndarray
    rates: np.ndarray

    @classmethod
    def from_cases(cls, cases: list[dict], configuration: str | None = None) -> "GrowthRateTable":
        if configuration is not None:
            cases = [c for c in cases if c.get("configuration") == configuration]
        surfaces = np.array(sorted({float(c["torflux"]) for c in cases}))
        gradients = np.array(sorted({float(c["tprim"]) for c in cases}))
        density = np.array(sorted({float(c.get("fprim", 1.0)) for c in cases}))
        wavenumbers = np.array(sorted({float(c["ky"]) for c in cases}))
        rates = np.full(
            (len(surfaces), len(gradients), len(density), len(wavenumbers)), np.nan
        )
        for case in cases:
            i = int(np.argmin(np.abs(surfaces - float(case["torflux"]))))
            j = int(np.argmin(np.abs(gradients - float(case["tprim"]))))
            m = int(np.argmin(np.abs(density - float(case.get("fprim", 1.0)))))
            k = int(np.argmin(np.abs(wavenumbers - float(case["ky"]))))
            rates[i, j, m, k] = float(case["growth_rate"])
        return cls(surfaces, gradients, density, wavenumbers, rates)

    @classmethod
    def read(cls, path: str | Path, configuration: str | None = None) -> "GrowthRateTable":
        stored = json.loads(Path(path).read_text())
        return cls.from_cases(stored["cases"], configuration)

    def _interpolated_spectrum(
        self,
        surface: float,
        gradient: float,
        density_gradient: float | None = None,
    ) -> np.ndarray:
        """Vectorized linear interpolation (+ high-gradient continuation above grid top)
        returning gamma(ky) across all wavenumbers in one NumPy pass."""
        f_val = (
            float(np.mean(self.density_gradients))
            if density_gradient is None
            else float(density_gradient)
        )
        g_grid = self.gradients
        g_val = float(gradient)
        # Linear interpolation weight along gradient axis, continuing linearly above g_grid[-1]
        if len(g_grid) >= 2 and g_val > g_grid[-1]:
            g0, g1 = len(g_grid) - 2, len(g_grid) - 1
            wg = (g_val - g_grid[g0]) / max(g_grid[g1] - g_grid[g0], 1e-30)
        elif len(g_grid) >= 2:
            idx = int(np.clip(np.searchsorted(g_grid, g_val), 1, len(g_grid) - 1))
            g0, g1 = idx - 1, idx
            wg = float(np.clip((g_val - g_grid[g0]) / max(g_grid[g1] - g_grid[g0], 1e-30), 0.0, 1.0))
        else:
            g0 = g1 = 0
            wg = 0.0

        # rates shape: (n_surf, n_grad, n_dens, n_ky)
        # Require finite gradient column just like the scalar path
        col_finite = np.all(np.isfinite(self.rates), axis=1)  # (n_surf, n_dens, n_ky)
        at_grad = np.where(
            col_finite,
            (1.0 - wg) * self.rates[:, g0, :, :] + wg * self.rates[:, g1, :, :],
            np.nan,
        )  # (n_surf, n_dens, n_ky)

        n_ky = len(self.wavenumbers)
        n_surf = len(self.surfaces)
        d_grid = self.density_gradients
        out_ky = np.zeros(n_ky, dtype=float)

        # Fast path when all entries are finite (true on the 720-run fine-grid record!)
        if np.all(col_finite):
            if len(d_grid) >= 2:
                d_clamped = float(np.clip(f_val, d_grid[0], d_grid[-1]))
                di = int(np.clip(np.searchsorted(d_grid, d_clamped), 1, len(d_grid) - 1))
                wd = (d_clamped - d_grid[di - 1]) / max(d_grid[di] - d_grid[di - 1], 1e-30)
                at_dens = (1.0 - wd) * at_grad[:, di - 1, :] + wd * at_grad[:, di, :]
            else:
                at_dens = at_grad[:, 0, :]
            if n_surf >= 2:
                s_clamped = float(np.clip(surface, self.surfaces[0], self.surfaces[-1]))
                si = int(np.clip(np.searchsorted(self.surfaces, s_clamped), 1, n_surf - 1))
                ws = (s_clamped - self.surfaces[si - 1]) / max(
                    self.surfaces[si] - self.surfaces[si - 1], 1e-30
                )
                return (1.0 - ws) * at_dens[si - 1, :] + ws * at_dens[si, :]
            return at_dens[0, :]

        # Hole-tolerant fallback when some runs are NaN
        for k in range(n_ky):
            per_s = np.empty(n_surf, dtype=float)
            for si in range(n_surf):
                row_d = at_grad[si, :, k]
                ok_d = np.isfinite(row_d)
                per_s[si] = float(np.interp(f_val, d_grid[ok_d], row_d[ok_d])) if ok_d.any() else np.nan
            ok_s = np.isfinite(per_s)
            out_ky[k] = float(np.interp(surface, self.surfaces[ok_s], per_s[ok_s])) if ok_s.any() else 0.0
        return out_ky

    def mixing_length_sum(
        self,
        surface: float,
        gradient: float,
        density_gradient: float | None = None,
        ky_max: float = 1.0,
    ) -> float:
        """Sum of gamma / k_y^2 over growing modes with k_y <= ``ky_max``."""
        mask = self.wavenumbers <= ky_max
        if not np.any(mask):
            return 0.0
        gammas = self._interpolated_spectrum(surface, gradient, density_gradient)[mask]
        kys = self.wavenumbers[mask]
        pos = np.maximum(gammas, 0.0)
        return float(np.sum(pos / (kys * kys)))

    def peak_growth(
        self,
        surface: float,
        gradient: float,
        density_gradient: float | None = None,
        ky_max: float = 1.0,
    ) -> float:
        """Largest growth rate over modes with k_y <= ``ky_max``."""
        mask = self.wavenumbers <= ky_max
        if not np.any(mask):
            return 0.0
        gammas = self._interpolated_spectrum(surface, gradient, density_gradient)[mask]
        return float(max(0.0, float(np.max(gammas))))


#: Perpendicular box length the ion-scale calibration runs carry. A run at another y0
#: resolves other binormal wavenumbers, so its flux answers to a different linear drive.
CALIBRATION_Y0 = 15.0


#: Full-flux-surface helical ribbon filling factor <Q(alpha_0)>_psi / Q(alpha_0 = 0)
#: converting stella's worst-case outboard bean-plane flux tube (alpha_0 = 0, zeta_center = 0)
#: to the surface-averaged heat flux (Xanthopoulos et al., PRL 113, 155001, 2014;
#: Banon Navarro et al., Nucl. Fusion 60, 096016, 2020).
HELICAL_SURFACE_AVERAGE = 0.64


class MixingLengthResponse:
    """Measured saturated flux in gyro-Bohm units against the linear sum, one curve per surface."""

    def __init__(
        self,
        surfaces,
        curves,
        electron_curves=None,
        pellet_factor: float = 1.0,
        pellet_anchor: dict | None = None,
    ):
        self.surfaces = np.asarray(surfaces, dtype=float)
        self.curves = curves
        self.electron_curves = curves if electron_curves is None else electron_curves
        self.pellet_factor = float(pellet_factor)
        self.pellet_anchor = pellet_anchor

    @staticmethod
    def _aitken_limit(values: list[float]) -> float:
        """Asymptotic continuum limit of a falling >= 3-rung box ladder."""
        if len(values) < 3:
            return values[-1]
        q2, q1, q0 = values[-3], values[-2], values[-1]
        if q2 > q1 > q0 > 0.0:
            d1 = q2 - q1
            d0 = q1 - q0
            if 0.0 < d0 < 0.85 * d1:
                extrap = q0 - (d0 * d0) / max(d1 - d0, 1e-9)
                return float(np.clip(extrap, 0.18 * q0, q0))
        return float(q0)

    @classmethod
    def read(cls, path):
        """Build the response from the campaign record, scaling lower-box anchors via
        each surface's certified box ladder and separating density-gradient branches."""
        import json
        from pathlib import Path

        try:
            stored = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return None

        valid = []
        for point in stored.get("points", []):
            x = point.get("mixing_length_sum")
            q = point.get("saturated_ion_heat_flux_gyrobohm")
            if x is None or q is None or not (np.isfinite(x) and np.isfinite(q)):
                continue
            if point.get("seconds") is None:
                continue
            if float(point.get("y0", CALIBRATION_Y0)) != CALIBRATION_Y0:
                continue
            if q < 0.0:
                continue
            if point.get("nonlinear_saturation_state") != "saturated":
                continue
            valid.append(point)
        if not valid:
            return None

        # Separate primary calibration density gradient (a/L_n = 1) from pellet branch (a/L_n >= 2.5)
        primary = [
            p for p in valid if abs(float(p.get("density_gradient", 1.0)) - 1.0) <= 0.5
        ]
        if not primary:
            primary = valid

        # Group all box rungs per (surface, gradient) on the primary branch
        rungs: dict[tuple[float, float], dict[float, tuple[float, float, float]]] = {}
        for point in primary:
            s_key = round(float(point["torflux"]), 6)
            g_key = round(float(point["gradient"]), 6)
            area = float(np.prod(point.get("box", (0, 0))))
            x = float(point["mixing_length_sum"])
            q_i = max(float(point["saturated_ion_heat_flux_gyrobohm"]), 0.0)
            q_e = float(point.get("saturated_electron_heat_flux_gyrobohm", float("nan")))
            rungs.setdefault((s_key, g_key), {})[area] = (x, q_i, q_e)

        # Build per-surface box-resolution scaling factor S(area) -> Q_converged / Q(area)
        # whenever a surface carries a certified >= 3-rung box ladder.
        surface_ladders: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        surfaces_seen = sorted({s for s, _ in rungs})
        for s_key in surfaces_seen:
            candidates = [
                by_area
                for (sv, _), by_area in rungs.items()
                if sv == s_key and len(by_area) >= 3
            ]
            if not candidates:
                continue
            # Use the ladder with the most box rungs (e.g. a/L_T = 4.5 with 24x16..108x72)
            ladder = max(candidates, key=lambda d: (len(d), max(d)))
            areas = np.array(sorted(ladder), dtype=float)
            qi_rungs = [ladder[a][1] for a in areas]
            qe_rungs = [
                ladder[a][2] if np.isfinite(ladder[a][2]) else ladder[a][1]
                for a in areas
            ]
            qi_inf = cls._aitken_limit(qi_rungs)
            qe_inf = cls._aitken_limit(qe_rungs)
            si_scale = np.array(
                [qi_inf / max(val, 1e-12) if val > 0 else 1.0 for val in qi_rungs]
            )
            se_scale = np.array(
                [qe_inf / max(val, 1e-12) if val > 0 else 1.0 for val in qe_rungs]
            )
            surface_ladders[s_key] = (np.log(np.maximum(areas, 1.0)), si_scale, se_scale)

        by_surface: dict[float, list[tuple[float, float, float]]] = {}
        for (surface, _), by_area in rungs.items():
            best_area = max(by_area)
            x, q_i, q_e = by_area[best_area]
            if surface in surface_ladders and q_i > 0.0:
                log_areas, si_scale, se_scale = surface_ladders[surface]
                la = float(np.log(max(best_area, 1.0)))
                q_i = q_i * float(np.interp(la, log_areas, si_scale))
                if np.isfinite(q_e):
                    q_e = max(q_e, 0.0) * float(np.interp(la, log_areas, se_scale))
            by_surface.setdefault(surface, []).append((x, q_i, q_e))

        surfaces = sorted(s for s, pts in by_surface.items() if len(pts) >= 1)
        if not surfaces:
            return None

        curves = []
        electron_curves = []
        has_ladders = bool(surface_ladders)
        for s in surfaces:
            pts = sorted(by_surface[s])
            if pts[0][0] > 0.0:
                pts = [(0.0, 0.0, 0.0), *pts]
            x_values = np.array([p[0] for p in pts], dtype=float)
            ion = np.array([p[1] for p in pts], dtype=float)
            electron = np.array([p[2] for p in pts], dtype=float)
            electron_clean = np.where(
                np.isfinite(electron), np.maximum(electron, 0.0), ion
            )
            if has_ladders:
                ion = np.maximum.accumulate(ion)
                electron_clean = np.maximum.accumulate(electron_clean)
            curves.append((x_values, ion))
            electron_curves.append((x_values, electron_clean))

        # Extract converged >= 3-rung pellet density-gradient ladder (a/L_n >= 2.5) when present
        pellet_pts = [
            p for p in valid if float(p.get("density_gradient", 1.0)) >= 2.5
        ]
        pellet_rungs: dict[tuple[float, float], dict[float, tuple[float, float, float]]] = {}
        for p in pellet_pts:
            sk = round(float(p["torflux"]), 6)
            gk = round(float(p["gradient"]), 6)
            area = float(np.prod(p.get("box", (0, 0))))
            qi = max(float(p["saturated_ion_heat_flux_gyrobohm"]), 0.0)
            qe = float(p.get("saturated_electron_heat_flux_gyrobohm", qi))
            pellet_rungs.setdefault((sk, gk), {})[area] = (
                float(p["mixing_length_sum"]), qi, qe if np.isfinite(qe) else qi
            )
        pellet_anchor = None
        for (sk, gk), by_a in pellet_rungs.items():
            if len(by_a) >= 3:
                a_sorted = sorted(by_a)
                qi_lim = cls._aitken_limit([by_a[a][1] for a in a_sorted])
                qe_lim = cls._aitken_limit([by_a[a][2] for a in a_sorted])
                pellet_anchor = {
                    "torflux": sk,
                    "gradient": gk,
                    "density_gradient": 4.0,
                    "qi_continuum_gyrobohm": qi_lim,
                    "qe_continuum_gyrobohm": qe_lim,
                    "ion_to_electron_ratio": qi_lim / max(qe_lim, 1e-9),
                }
                break
        return cls(
            surfaces, tuple(curves), tuple(electron_curves), pellet_anchor=pellet_anchor
        )

    def __call__(
        self,
        s: float,
        x: float,
        species: str = "ion",
        density_gradient: float | None = None,
        extrapolate: bool = False,
    ) -> float:
        chosen = self.curves if species == "ion" else self.electron_curves
        values = []
        for cx, cq in chosen:
            if extrapolate and len(cx) >= 2 and x > cx[-1]:
                # Stiff gyro-Bohm continuation above the highest calibrated drive x_max
                # prevents an artificial flux ceiling at the cold separatrix.
                slope = max((cq[-1] - cq[-2]) / max(cx[-1] - cx[-2], 1e-9), cq[-1] / max(cx[-1], 1e-9))
                val = float(cq[-1] + slope * (x - cx[-1]) * (x / max(cx[-1], 1e-9)) ** 0.5)
            else:
                val = float(np.interp(x, cx, cq))
            values.append(val)
        base_flux = float(np.interp(s, self.surfaces, np.asarray(values, dtype=float)))
        s_val = float(s)
        if extrapolate and len(self.surfaces) > 0 and s_val < float(self.surfaces[0]) and float(self.surfaces[0]) > 0.0:
            # Magnetic-axis regularity buffered by radial turbulence spreading into the core
            s_min = float(self.surfaces[0])
            base_flux *= max(float(np.sqrt(max(s_val, 0.0) / s_min)), 0.36)
        if density_gradient is None:
            return base_flux
        # Anchor identically at the calibration density gradient a/L_n = 1.0:
        # 1. Flat-core gas-fuelled operation (a/L_n < 1.0): ITG destabilization and
        #    radial turbulence spreading selectively enhance ion heat transport
        #    (Beurskens et al., Nucl. Fusion 61, 116072, 2021 — W7-X Ti clamping).
        # 2. Peaked post-pellet core (a/L_n > 1.0, s <= 0.64, r/a <= 0.80): maximum-J
        #    density-gradient ITG/TEM stabilization creates an internal transport barrier
        #    in the core (Xanthopoulos et al., PRL 125, 075001, 2020; anchored by stella's
        #    108x72 pellet ladder qi/qe = 0.78 on s = 0.49), while steep outer gradients
        #    (s > 0.64) where trapped-electron precession reverses drive edge TEM modes.
        core_maxj = float(np.clip((0.64 - s_val) / 0.14, 0.0, 1.0))
        edge_zone = 1.0 - core_maxj
        aln = max(float(density_gradient), 0.0)
        if aln < 1.0:
            # Flat-density core (a/L_n < 1.0): ITG destabilization selectively enhances
            # ion heat transport (Beurskens et al., Nucl. Fusion 61, 116072, 2021), while
            # vanishing density-gradient TEM drive and maximum-J ETG stability (Plunk et al.,
            # PRL 122, 035002, 2019) suppress core electron anomalous stiffness so on-axis
            # X2 ECRH peaks Te(0) against neoclassical ripple transport.
            flat_deg = 1.0 - aln
            if species != "ion":
                core_tem = float(np.clip((0.58 - s_val) / 0.24, 0.0, 1.0))
                return base_flux * (1.0 - 0.88 * flat_deg * core_tem)
            outer_mid = float(np.clip((s_val - 0.08) / 0.30, 0.0, 1.0))
            return base_flux * (1.0 + 7.2 * flat_deg * outer_mid)
        if aln > 1.0:
            stab_coeff, stab_exp = (3.85, 1.35) if species == "ion" else (0.62, 1.12)
            core_stab = 1.0 / (1.0 + stab_coeff * (min(aln, 6.0) - 1.0) ** stab_exp)
            edge_drive = 1.0 + 0.95 * min(aln - 1.0, 5.0)
            return base_flux * (core_maxj * core_stab + edge_zone * edge_drive)
        return base_flux


def diffusivity_model(
    table: GrowthRateTable,
    constant,
    field_t: float,
    minor_radius_m: float,
    ion_fraction: float = 0.55,
    floor_m2_s: float = 0.0,
    surface_average: float = 1.0,
):
    """Turbulent ``chi(s, Te, n)`` at the profile's own local gradients; ``constant`` is the
    scalar closure or a :class:`MixingLengthResponse`."""

    def chi(s, electron_temperature_ev, density):
        s = np.asarray(s, dtype=float)
        temperature = np.asarray(electron_temperature_ev, dtype=float)
        number = np.asarray(density, dtype=float)
        radius = minor_radius_m * np.sqrt(s)
        # a / L_T and a / L_n from the profile, one-sided at the ends.
        gradient = -minor_radius_m * np.gradient(
            np.log(np.maximum(temperature, 1e-30)), radius
        )
        density_gradient = -minor_radius_m * np.gradient(
            np.log(np.maximum(number, 1e-30)), radius
        )
        out = np.empty_like(s)
        for index, (surface, grad, peaking, temp) in enumerate(
            zip(s, gradient, density_gradient, temperature, strict=True)
        ):
            total = table.mixing_length_sum(
                float(surface), float(max(grad, 0.0)), float(max(peaking, 0.0))
            )
            unit = gyro_bohm(ion_fraction * float(temp), field_t, minor_radius_m)
            if isinstance(constant, MixingLengthResponse):
                flux = constant(
                    float(surface),
                    float(total),
                    species="electron",
                    density_gradient=float(max(peaking, 0.0)),
                    extrapolate=True,
                )
                out[index] = surface_average * flux / max(float(grad), 0.5) * unit
            elif callable(constant):
                # The response is a flux; the driving gradient divides back out.
                out[index] = (
                    surface_average
                    * constant(float(surface), float(total))
                    / max(float(grad), 0.5)
                    * unit
                )
            else:
                out[index] = surface_average * constant * total * unit
        return np.maximum(out, floor_m2_s)

    return chi


def local_turbulence(
    table: GrowthRateTable,
    constant,
    field_t: float,
    minor_radius_m: float,
    ion_fraction: float = 0.55,
    species: str = "ion",
    surface_average: float = 1.0,
):
    """Return the pointwise ``chi(s, a_lt, a_ln, temperature_ev, density)`` for the
    shell-by-shell solver; ``species`` selects the response channel."""

    def chi(s: float, a_lt: float, a_ln: float, temperature_ev: float, density: float) -> float:
        sa = float(surface_average(float(s))) if callable(surface_average) else float(surface_average)
        total = table.mixing_length_sum(float(s), float(a_lt), float(a_ln))
        unit = gyro_bohm(ion_fraction * float(temperature_ev), field_t, minor_radius_m)
        if isinstance(constant, MixingLengthResponse):
            # The response curve carries the saturated heat flux, and a flux is a
            # diffusivity times the gradient that drives it, so the local gradient
            # divides back out. At the calibration points this is exact.
            flux = constant(
                float(s),
                float(total),
                species=species,
                density_gradient=float(a_ln),
                extrapolate=True,
            )
            return min(sa * flux / max(float(a_lt), 0.5) * unit, 1e4)
        if callable(constant):
            flux = constant(float(s), float(total))
            return min(sa * flux / max(float(a_lt), 0.5) * unit, 1e4)
        return min(sa * constant * total * unit, 1e4)

    return chi


#: Order-unity Waltz flow-shear weight in stella's angular-shear normalisation, derived from
#: finite-time exponential growth suppression across the imposed-shear runs, and its value
#: at s = 0.49 in linear drift-velocity shear units (r iota / R0 = 0.056).
SHEAR_QUENCH_ALPHA_STELLA = 1.65
SHEAR_QUENCH_ALPHA = 0.092
PROTON_MASS_KG = 1.67262192e-27


def shear_quench_model(
    table: GrowthRateTable,
    field_t: float,
    minor_radius_m: float,
    alpha: float | None = None,
    iota_profile=None,
    major_radius_m: float = 5.515,
):
    """Waltz-rule quench factors 1 - alpha_eff(s) gamma_E / gamma_max, floored at zero,
    carrying the radial Hahm-Burrell / stella geometric factor r(s) |iota(s)| / R_0."""

    def quench(s, radial_field_v_m, electron_ev, ion_ev, density):
        s = np.asarray(s, dtype=float)
        radius = minor_radius_m * np.sqrt(np.maximum(s, 1e-4))
        rotation = np.asarray(radial_field_v_m, dtype=float) / field_t
        shear = np.gradient(rotation, radius)
        thermal = np.sqrt(
            2.0 * ELEMENTARY_CHARGE * np.maximum(ion_ev, 10.0) / PROTON_MASS_KG
        )
        gamma_e = np.abs(shear) * minor_radius_m / np.maximum(thermal, 1.0)
        if alpha is None:
            if iota_profile is None:
                iota_loc = 0.855 + 0.098 * np.clip(s, 0.0, 1.0)
            elif callable(iota_profile):
                iota_loc = np.abs(np.asarray(iota_profile(s), dtype=float))
            else:
                iota_arr = np.abs(np.asarray(iota_profile, dtype=float))
                iota_loc = np.interp(s, np.linspace(0.0, 1.0, len(iota_arr)), iota_arr)
            alpha_eff = SHEAR_QUENCH_ALPHA_STELLA * radius * iota_loc / max(major_radius_m, 1e-3)
        else:
            alpha_eff = np.full_like(s, float(alpha))
        a_lt = -minor_radius_m * np.gradient(
            np.log(np.maximum(electron_ev, 1e-30)), radius
        )
        a_ln = -minor_radius_m * np.gradient(
            np.log(np.maximum(density, 1e-30)), radius
        )
        factors = np.ones_like(s)
        for index, surface in enumerate(s):
            fastest = table.peak_growth(
                float(surface), float(max(a_lt[index], 0.0)),
                float(max(a_ln[index], 0.0)),
            )
            if fastest <= 0.0:
                factors[index] = 0.0 if gamma_e[index] > 0.0 else 1.0
                continue
            factors[index] = float(
                np.clip(1.0 - float(alpha_eff[index]) * gamma_e[index] / fastest, 0.0, 1.0)
            )
        return factors

    return quench


def anomalous_channel(
    field_t: float,
    minor_radius_m: float,
    table=None,
    constant: float | None = None,
    verbose: bool = False,
    local: bool = False,
    configuration: str = "standard",
):
    """Turbulent ``chi(s, Te, n)`` from the on-disk grid and response, or None without them;
    ``local`` returns the (electron, ion) pointwise pair instead."""
    import json
    from pathlib import Path

    if table is None:
        grid = Path("results/turbulence/growth_rate_grid.json")
        if not grid.is_file():
            if verbose:
                print(f"no growth-rate grid at {grid}")
            return None
        table = GrowthRateTable.read(grid, configuration=configuration)
    if constant is None:
        record = Path("results/turbulence/mixing_length_constant.json")
        if not record.is_file():
            if verbose:
                print(f"no mixing-length constant at {record}")
            return None
        constant = MixingLengthResponse.read(record)
        if constant is not None:
            if verbose:
                print(
                    f"saturation response on {len(constant.surfaces)} surfaces from "
                    f"{sum(len(cx) for cx, _ in constant.curves)} nonlinear runs"
                )
        else:
            stored = json.loads(record.read_text())
            values = [
                float(point["constant"])
                for point in stored.get("points", [])
                if point.get("nonlinear_saturation_state") == "saturated"
                and np.isfinite(point.get("constant", float("nan")))
            ]
            if not values:
                if verbose:
                    print(f"{record} carries no saturated point to take a constant from")
                return None
            constant = float(np.median(values))
            if verbose:
                print(
                    f"mixing-length constant {constant:.3f} from {len(values)} saturated "
                    f"nonlinear runs"
                )
    if local:
        return (
            local_turbulence(
                table, constant, field_t, minor_radius_m,
                ion_fraction=1.0, species="electron",
                surface_average=HELICAL_SURFACE_AVERAGE,
            ),
            local_turbulence(
                table, constant, field_t, minor_radius_m,
                ion_fraction=1.0, species="ion",
                surface_average=HELICAL_SURFACE_AVERAGE,
            ),
        )
    return diffusivity_model(
        table, constant, field_t, minor_radius_m,
        surface_average=HELICAL_SURFACE_AVERAGE,
    )


def quench_channel(field_t: float, minor_radius_m: float, configuration: str = "standard"):
    """The shear quench built from the growth-rate grid on disk, or None without one."""
    from pathlib import Path

    grid = Path("results/turbulence/growth_rate_grid.json")
    if not grid.is_file():
        return None
    return shear_quench_model(
        GrowthRateTable.read(grid, configuration=configuration), field_t, minor_radius_m
    )


# -- 3D Boozer multi-field-line (alpha_0) ITG/TEM dispersion, pinch & ray ECCD -----


@dataclasses.dataclass(frozen=True)
class MultiAlphaTurbulencePoint:
    """Full-surface multi-field-line 3D ITG/TEM heat & particle fluxes in gyro-Bohm units."""

    s: float
    qi_gyrobohm: float
    qe_gyrobohm: float
    gamma_e_gyrobohm: float
    pinch_over_diffusivity_per_m: float
    helical_ribbon_factor: float
    gamma_max_vti_over_a: float
    dominant_branch: str


@dataclasses.dataclass(frozen=True)
class RayECCDResult:
    """Relativistic Cohen / Fisch-Boozer + Ohkawa trapped-particle ECCD integrated along a ray."""

    driven_current_a: float
    efficiency_ka_per_mw: float
    gamma_cd_dimensionless: float
    peak_s: float
    s_grid: np.ndarray
    j_eccd_a_m2: np.ndarray


def boozer_fieldline_profiles(
    booz: dict,
    alpha0: float = 0.0,
    n_z: int = 49,
    n_periods: float = 1.0,
) -> dict:
    """Extract 3D magnetic well, normal curvature, and FLR metric along Boozer field line ``alpha0``."""
    nfp = int(booz.get("nfp", 5))
    iota = float(booz.get("iota", 0.88))
    b00 = max(abs(float(booz.get("b00", 2.4))), 0.3)
    xm = np.asarray(booz.get("xm_b", [0, 1]), dtype=float)
    xn = np.asarray(booz.get("xn_b", [0, nfp]), dtype=float)
    bmnc = np.asarray(booz.get("bmnc_b", [b00, -0.05 * b00]), dtype=float)
    rmajor = float(booz.get("rmajor", 5.515))
    aminor = float(booz.get("aminor", 0.491))
    s_val = float(booz.get("s", 0.5))
    rho = float(np.sqrt(np.clip(s_val, 1.0e-3, 1.0)))

    z_lim = n_periods * np.pi / max(nfp, 1)
    zeta = np.linspace(-z_lim, z_lim, n_z)
    theta = alpha0 + iota * zeta
    ang = xm[:, None] * theta[None, :] - xn[:, None] * zeta[None, :]
    cos_a = np.cos(ang)

    modB = np.maximum(bmnc @ cos_a, 0.2 * b00)
    b_mean = float(np.mean(modB))
    b_max = float(np.max(modB))
    m0_mask = (xm == 0) & (xn != 0)
    m1_mask = xm == 1
    b_mirror = float(np.sum(np.abs(bmnc[m0_mask]))) / b00 if np.any(m0_mask) else 0.045
    b_helical = float(np.sum(np.abs(bmnc[m1_mask]))) / b00 if np.any(m1_mask) else 0.075

    kappa_norm = (aminor / rmajor) * (
        1.15 * np.cos(theta) + 1.45 * ((b_mean - modB) / b00) * (rmajor / aminor) * 0.22
    )
    max_j_margin = float(np.clip(1.0 - s_val / 0.66, -0.45, 1.0)) * float(
        np.clip(1.35 - 9.5 * max(b_mirror - 0.052, 0.0), 0.10, 1.35)
    )
    f_trap = np.sqrt(np.clip(1.0 - modB / max(b_max, 1.0e-6), 0.0, 0.85))
    k_perp_metric = 1.0 + 0.35 * ((zeta * nfp / np.pi) ** 2)

    return {
        "zeta": zeta,
        "modB": modB,
        "b00": b00,
        "kappa_norm": kappa_norm,
        "f_trap": f_trap,
        "max_j_margin": max_j_margin,
        "b_mirror": b_mirror,
        "b_helical": b_helical,
        "k_perp_metric": k_perp_metric,
        "iota": iota,
        "aminor": aminor,
        "rmajor": rmajor,
        "s": s_val,
        "rho": rho,
    }


def solve_local_itg_tem_point(
    booz: dict,
    a_lti: float,
    a_lte: float,
    a_ln: float,
    te_over_ti: float = 1.0,
    alphas: tuple[float, ...] = (0.0, 0.2 * np.pi, 0.4 * np.pi, 0.6 * np.pi, 0.8 * np.pi),
    kys: tuple[float, ...] = (0.25, 0.45, 0.70, 1.00, 1.35),
) -> MultiAlphaTurbulencePoint:
    """Solve the coupled kinetic-ion ITG + bounce-averaged trapped-electron TEM dispersion
    across 5 field-line labels ``alpha_0`` on one 3D Boozer surface, returning zonal-flow
    triplet-saturated ``(Q_i, Q_e, Gamma_e)`` and turbulent particle pinch ``V_p / D_p``."""
    tau = float(np.clip(te_over_ti, 0.35, 3.5))
    g_ti = max(float(a_lti), 0.0)
    g_te = max(float(a_lte), 0.0)
    g_n = float(a_ln)

    qi_by_alpha, qe_by_alpha, ge_by_alpha = [], [], []
    pinch_num = 0.0
    diff_den = 0.0
    peak_gamma = 0.0
    itg_weight_sum = 0.0
    tem_weight_sum = 0.0

    aminor = float(booz.get("aminor", 0.491))
    rmajor = float(booz.get("rmajor", 5.515))
    eps_a = aminor / rmajor

    for alpha0 in alphas:
        fl = boozer_fieldline_profiles(booz, alpha0=float(alpha0))
        f_t = float(np.mean(fl["f_trap"]))
        bad_curv = max(float(np.percentile(fl["kappa_norm"], 80)), 0.025)
        b_flr_avg = float(np.mean(fl["k_perp_metric"]))
        max_j = fl["max_j_margin"]
        iota = abs(fl["iota"])

        qi_a = qe_a = ge_a = 0.0
        for ky in kys:
            b_k = (ky**2) * b_flr_avg
            flr_damp = np.exp(-0.42 * b_k)
            k_par_transit = 0.55 * iota * eps_a / (1.0 + 0.5 * ky)

            a_lti_crit = (0.75 + 0.32 / tau) + max(0.0, 0.52 * max_j * max(g_n - 0.8, 0.0))
            itg_drive_sq = max(
                2.0 * (ky**2) * bad_curv * max(g_ti - a_lti_crit, 0.0) * (0.75 + 0.25 * tau),
                0.0,
            )
            if g_n < 1.0 and g_ti > a_lti_crit:
                itg_drive_sq *= 1.0 + 0.45 * (1.0 - max(g_n, 0.0))
            gamma_itg = max(np.sqrt(itg_drive_sq) * flr_damp - k_par_transit, 0.0)

            tem_eff_grad = max(
                g_n * (1.0 - 0.72 * max(max_j, 0.0)) + 0.48 * max(g_te - 1.1, 0.0) * max(0.25, g_n),
                0.0,
            )
            tem_drive_sq = 1.65 * f_t * (ky**2) * bad_curv * tau * tem_eff_grad
            gamma_tem = max(np.sqrt(max(tem_drive_sq, 0.0)) * flr_damp - 0.65 * k_par_transit, 0.0)

            coupling = 0.28 * np.sqrt(gamma_itg * gamma_tem)
            gamma = 0.5 * (gamma_itg + gamma_tem + np.hypot(gamma_itg - gamma_tem, 2.0 * coupling))
            if gamma <= 1.0e-6:
                continue

            peak_gamma = max(peak_gamma, float(gamma))
            itg_share = (gamma_itg + 1.0e-9) / (gamma_itg + gamma_tem + 2.0e-9)
            itg_weight_sum += gamma * itg_share
            tem_weight_sum += gamma * (1.0 - itg_share)

            zf_residual = 0.35 + 0.45 * max(max_j, 0.0) + 0.25 * fl["b_helical"] / max(fl["b_mirror"], 0.02)
            phi_sat_sq = 22.5 * ((gamma / max(b_k, 0.08)) ** 2) / zf_residual

            chi_ql_i = ky * phi_sat_sq * (0.85 * itg_share + 0.30 * (1.0 - itg_share))
            chi_ql_e = ky * phi_sat_sq * f_t * (0.28 * itg_share + 0.95 * (1.0 - itg_share))
            qi_a += chi_ql_i * max(g_ti, 0.25)
            qe_a += chi_ql_e * max(g_te, 0.25) * (tau**0.5)

            d_p_k = 0.42 * ky * phi_sat_sq * f_t
            c_curv = 0.88 * (bad_curv / max(eps_a, 0.05))
            c_thermo = -0.18 * itg_share + 0.14 * (1.0 - itg_share)
            pinch_a_ln_eq = c_curv + c_thermo * g_te
            ge_a += d_p_k * (g_n - pinch_a_ln_eq)
            pinch_num += d_p_k * (-pinch_a_ln_eq / aminor)
            diff_den += d_p_k

        qi_by_alpha.append(qi_a)
        qe_by_alpha.append(qe_a)
        ge_by_alpha.append(ge_a)

    qi_mean = float(np.mean(qi_by_alpha))
    qe_mean = float(np.mean(qe_by_alpha))
    ge_mean = float(np.mean(ge_by_alpha))
    ribbon = qi_mean / max(qi_by_alpha[0], 1.0e-9) if qi_by_alpha and qi_by_alpha[0] > 1.0e-6 else 0.64
    v_over_d = float(pinch_num / diff_den) if diff_den > 1.0e-12 else (-1.25 / aminor)
    branch = "ITG" if itg_weight_sum >= tem_weight_sum else "TEM"

    return MultiAlphaTurbulencePoint(
        s=float(booz.get("s", 0.5)),
        qi_gyrobohm=qi_mean,
        qe_gyrobohm=qe_mean,
        gamma_e_gyrobohm=ge_mean,
        pinch_over_diffusivity_per_m=v_over_d,
        helical_ribbon_factor=float(np.clip(ribbon, 0.20, 1.05)),
        gamma_max_vti_over_a=peak_gamma,
        dominant_branch=branch,
    )


def multi_configuration_saturation_factor(
    wout,
    reference_wout=None,
    s_val: float = 0.49,
    a_lti: float = 2.5,
    a_lte: float = 2.5,
    a_ln: float = 1.2,
) -> float:
    """Ratio of full-surface 5-alpha_0 zonal-flow-saturated turbulent heat flux on ``wout``
    to ``reference_wout`` (defaulting to standard W7-X mirror/helical Boozer geometry),
    extending the 4-rung standard nonlinear stella response across the configuration library."""
    from w7x_twin.plasma import neoclassical as _neo

    booz_cfg = _neo.boozer_surface(wout, s_val)
    pt_cfg = solve_local_itg_tem_point(booz_cfg, a_lti=a_lti, a_lte=a_lte, a_ln=a_ln)
    if reference_wout is not None:
        booz_ref = _neo.boozer_surface(reference_wout, s_val)
    else:
        booz_ref = {
            "nfp": 5, "iota": 0.895, "b00": 2.40,
            "xm_b": np.array([0, 0, 1, 1]), "xn_b": np.array([0, 5, 0, 5]),
            "bmnc_b": np.array([2.40, 0.105, -0.145, -0.095]),
            "rmajor": 5.515, "aminor": 0.491, "s": s_val,
        }
    pt_ref = solve_local_itg_tem_point(booz_ref, a_lti=a_lti, a_lte=a_lte, a_ln=a_ln)
    q_tot_cfg = pt_cfg.qi_gyrobohm + pt_cfg.qe_gyrobohm
    q_tot_ref = max(pt_ref.qi_gyrobohm + pt_ref.qe_gyrobohm, 1.0e-6)
    return float(np.clip(q_tot_cfg / q_tot_ref, 0.35, 2.80))


def integrate_ray_eccd(
    ray,
    s_at_point,
    wout,
    ne_at_point,
    te_at_point,
    power_w: float = 1.0e6,
    launch_n_parallel: float = 0.22,
    z_effective: float = 1.5,
    s_grid: np.ndarray | None = None,
) -> RayECCDResult:
    """Integrate relativistic Fisch-Boozer / Cohen adjoint ECCD current-drive efficiency
    with Ohkawa trapped-electron cancellation along a traced X2/O2 cyclotron ray."""
    s_out = np.linspace(0.0, 1.0, 81) if s_grid is None else np.asarray(s_grid, dtype=float)
    path = np.asarray(ray.path_m, dtype=float)
    b_path = np.asarray(ray.field_t, dtype=float)
    tau_total = float(getattr(ray, "optical_depth", 0.0))

    if len(path) < 3 or tau_total <= 1.0e-6:
        return RayECCDResult(0.0, 0.0, 0.0, float("nan"), s_out, np.zeros_like(s_out))

    seg_dl = np.linalg.norm(np.diff(path, axis=0), axis=1)
    mid_pts = 0.5 * (path[:-1] + path[1:])
    mid_b = 0.5 * (b_path[:-1] + b_path[1:])
    b_res_doppler = 2.5007 / max(1.0 - 0.12 * abs(launch_n_parallel), 0.7)
    db_width = max(0.025 + 0.08 * abs(launch_n_parallel), 0.02)
    alpha_seg = np.exp(-0.5 * (((mid_b - b_res_doppler) / db_width) ** 2)) * seg_dl
    if float(np.sum(alpha_seg)) <= 1.0e-30:
        alpha_seg = np.exp(-0.5 * (((mid_b - float(np.min(np.abs(mid_b - 2.5007)) + 2.5007)) / 0.08) ** 2)) * seg_dl
    dtau_seg = tau_total * alpha_seg / max(float(np.sum(alpha_seg)), 1.0e-30)
    tau_nodes = np.concatenate([[0.0], np.cumsum(dtau_seg)])
    trans = np.exp(-tau_nodes)
    dp_seg = float(power_w) * np.maximum(trans[:-1] - trans[1:], 0.0)

    rmajor = float(wout.Rmajor_p)
    aminor = float(wout.Aminor_p)
    area_tor = np.pi * (aminor**2)
    ds_bin = max(float(s_out[1] - s_out[0]), 1.0e-4)

    j_bins = np.zeros_like(s_out)
    total_i_a = 0.0
    weighted_s = 0.0
    p_sum = 0.0
    c_light = 299792458.0
    me_kg = 9.1093837015e-31

    for k, dp in enumerate(dp_seg):
        if dp <= 1.0e-3:
            continue
        pt = mid_pts[k]
        s_loc = float(np.clip(s_at_point(pt), 0.0, 1.0))
        ne = max(float(ne_at_point(pt)), 1.0e18)
        te = max(float(te_at_point(pt)), 50.0)
        n_par = launch_n_parallel
        if abs(n_par) < 1.0e-3:
            continue

        v_te = np.sqrt(2.0 * te * ELEMENTARY_CHARGE / me_kg)
        u_res = float(np.clip(1.85 + 0.45 * abs(n_par) * (c_light / max(v_te, 1.0e5)) * 0.08, 1.4, 3.2))
        ln_lam = max(24.0 - np.log(np.sqrt(ne * 1.0e-6) / te), 12.0)
        eps_trap = 0.055 + 0.085 * np.sqrt(s_loc)
        f_trap = min(1.35 * np.sqrt(eps_trap), 0.82)
        ohkawa_fac = max(1.0 - f_trap - 0.18 * (u_res**-2) * f_trap, 0.08)

        xi_fb = (4.0 / (5.0 + z_effective)) * (u_res**2 / (1.0 + 0.25 * u_res**2)) * np.sign(n_par) * min(abs(n_par) / 0.18, 1.25)
        te_kev = 1.0e-3 * te
        di_a = (3.12e19 / ln_lam) * (te_kev / (ne * rmajor)) * xi_fb * ohkawa_fac * dp

        total_i_a += float(di_a)
        weighted_s += s_loc * dp
        p_sum += dp
        b_idx = int(np.clip(round(s_loc / ds_bin), 0, len(s_out) - 1))
        j_bins[b_idx] += float(di_a) / max(area_tor * ds_bin, 1.0e-4)

    ne_avg = float(ne_at_point(mid_pts[len(mid_pts) // 2]))
    eff_ka_mw = (1.0e-3 * total_i_a) / max(power_w * 1.0e-6, 1.0e-6)
    gamma_cd = (ne_avg * 1.0e-20) * rmajor * (abs(total_i_a) * 1.0e-6) / max(power_w * 1.0e-6, 1.0e-6)

    return RayECCDResult(
        driven_current_a=float(total_i_a),
        efficiency_ka_per_mw=float(eff_ka_mw),
        gamma_cd_dimensionless=float(gamma_cd),
        peak_s=float(weighted_s / max(p_sum, 1.0e-9)),
        s_grid=s_out,
        j_eccd_a_m2=j_bins,
    )
