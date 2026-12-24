"""An equilibrium reduced to scalars: geometry, field, transform, and stability."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import vmecpp


# -- from diagnostics -------------------------------------------------------------

MU0 = 4.0e-7 * np.pi

#: Low-order rationals the W7-X island divertor is built around. The toroidal mode
#: number is a multiple of the field period count, so these are the transforms at
#: which a chain of five islands sits in the boundary region.
DIVERTOR_RESONANCES: tuple[tuple[int, int], ...] = (
    (5, 6),
    (5, 5),
    (5, 4),
)


@dataclasses.dataclass
class Diagnostics:
    """Scalar summary of one equilibrium."""

    # Geometry
    major_radius_m: float
    minor_radius_m: float
    aspect_ratio: float
    plasma_volume_m3: float

    # Field
    b_axis_t: float
    b_bean_t: float
    b_triangle_t: float
    b_min_t: float
    b_max_t: float
    mirror_ratio: float
    mirror_percent: float

    # Transform
    iota_axis: float
    iota_edge: float
    iota_min: float
    iota_max: float
    resonances_crossed: tuple[str, ...]

    # Pressure and stability
    beta_total: float
    beta_poloidal: float
    beta_toroidal: float
    beta_axis: float
    average_pressure_pa: float
    stored_energy_j: float
    net_toroidal_current_a: float
    magnetic_well_depth: float
    mercier_unstable_fraction: float
    resistive_interchange_unstable_fraction: float

    # Shape response
    axis_shift_m: float
    #: The axis against the boundary's own centre, which is the frame a published
    #: Shafranov shift describes: the boundary also moves at finite beta in a
    #: free-boundary solve, and that motion is not the internal shift.
    axis_shift_in_boundary_m: float

    def as_dict(self) -> dict[str, float | tuple[str, ...]]:
        return dataclasses.asdict(self)


def _axis_position(wout: vmecpp.VmecWOut, phi: float = 0.0) -> tuple[float, float]:
    """(R, Z) of the magnetic axis at toroidal angle ``phi``."""
    xn = np.asarray(wout.xn)
    xm = np.asarray(wout.xm)
    on_axis = xm == 0
    angle = -xn[on_axis] * phi
    r = float(np.sum(np.asarray(wout.rmnc)[on_axis, 0] * np.cos(angle)))
    z = float(np.sum(np.asarray(wout.zmns)[on_axis, 0] * np.sin(angle)))
    return r, z


def _internal_axis_offset(wout: vmecpp.VmecWOut, num_phi: int = 24) -> float:
    """Axis radius less the boundary's m = 0 radius, averaged over a field period."""
    xn = np.asarray(wout.xn)
    xm = np.asarray(wout.xm)
    on_centre = xm == 0
    rmnc = np.asarray(wout.rmnc)
    offsets = []
    for phi in np.linspace(0.0, 2.0 * np.pi / wout.nfp, num_phi, endpoint=False):
        angle = -xn[on_centre] * phi
        axis_r = float(np.sum(rmnc[on_centre, 0] * np.cos(angle)))
        centre_r = float(np.sum(rmnc[on_centre, -1] * np.cos(angle)))
        offsets.append(axis_r - centre_r)
    return float(np.mean(offsets))


def field_on_axis(wout: vmecpp.VmecWOut, num_phi: int = 256) -> np.ndarray:
    """|B| along the axis over one period, extrapolated from the two innermost half-grid surfaces."""
    xn_nyq = np.asarray(wout.xn_nyq)
    xm_nyq = np.asarray(wout.xm_nyq)
    bmnc = np.asarray(wout.bmnc)
    on_axis = xm_nyq == 0

    # bmnc lives on the half grid; index 0 is unused, 1 and 2 are the two innermost.
    inner = 1.5 * bmnc[on_axis, 1] - 0.5 * bmnc[on_axis, 2]
    n_values = xn_nyq[on_axis]

    phi = np.linspace(0.0, 2.0 * np.pi / wout.nfp, num_phi, endpoint=False)
    return np.array(
        [float(np.sum(inner * np.cos(-n_values * p))) for p in phi]
    )


def specific_volume(wout: vmecpp.VmecWOut) -> tuple[np.ndarray, np.ndarray]:
    """``dV/ds`` against ``s`` on the half grid, with the unused first entry dropped."""
    vp = np.abs(np.asarray(wout.vp))[1:]
    ns = int(wout.ns)
    s = (np.arange(1, ns) - 0.5) / (ns - 1)
    return s, vp


def magnetic_well_depth(wout: vmecpp.VmecWOut) -> float:
    """Fractional decrease of dV/ds from axis to edge: positive is a magnetic well."""
    _, vp = specific_volume(wout)
    return float((vp[0] - vp[-1]) / vp[0])


def crossed_resonances(iota: np.ndarray) -> tuple[str, ...]:
    lo, hi = float(np.min(iota)), float(np.max(iota))
    out = []
    for n, m in DIVERTOR_RESONANCES:
        value = n / m
        if lo - 1e-9 <= value <= hi + 1e-9:
            out.append(f"{n}/{m}")
    return tuple(out)


def analyse(
    output: vmecpp.VmecOutput,
    vacuum_reference: vmecpp.VmecOutput | None = None,
) -> Diagnostics:
    """Reduce one equilibrium to its scalar machine quantities."""
    wout = output.wout
    iota = np.asarray(wout.iotaf)
    b_axis_profile = field_on_axis(wout)

    axis_r, _ = _axis_position(wout)
    shift = 0.0
    internal = 0.0
    if vacuum_reference is not None:
        reference_r, _ = _axis_position(vacuum_reference.wout)
        shift = axis_r - reference_r
        internal = _internal_axis_offset(wout) - _internal_axis_offset(
            vacuum_reference.wout
        )

    # The Mercier criterion is driven by the pressure gradient, so at zero pressure
    # its sign is numerical noise and reporting a fraction would be meaningless.
    has_pressure = float(wout.betatotal) > 0.0
    mercier = np.asarray(output.mercier.DMerc)
    interior = mercier[1:-1]
    unstable = (
        float(np.count_nonzero(interior < 0.0) / interior.size)
        if has_pressure and interior.size
        else float("nan")
    )
    resistive = resistive_interchange(output.mercier).d_r[1:-1]
    resistive = resistive[np.isfinite(resistive)]
    resistive_unstable = (
        float(np.count_nonzero(resistive < 0.0) / resistive.size)
        if has_pressure and resistive.size
        else float("nan")
    )

    b_max = float(np.max(b_axis_profile))
    b_min = float(np.min(b_axis_profile))
    # phi = 0 is the bean-shaped cross section, the half period the triangular one.
    b_bean = float(b_axis_profile[0])
    b_triangle = float(b_axis_profile[len(b_axis_profile) // 2])

    return Diagnostics(
        major_radius_m=float(wout.Rmajor_p),
        minor_radius_m=float(wout.Aminor_p),
        aspect_ratio=float(wout.aspect),
        plasma_volume_m3=float(wout.volume_p),
        b_axis_t=float(wout.b0),
        b_bean_t=b_bean,
        b_triangle_t=b_triangle,
        b_min_t=b_min,
        b_max_t=b_max,
        mirror_ratio=b_max / b_min,
        mirror_percent=100.0 * (b_max - b_min) / (b_max + b_min),
        iota_axis=float(iota[0]),
        iota_edge=float(iota[-1]),
        iota_min=float(np.min(iota)),
        iota_max=float(np.max(iota)),
        resonances_crossed=crossed_resonances(iota),
        beta_total=float(wout.betatotal),
        beta_poloidal=float(wout.betapol),
        beta_toroidal=float(wout.betator),
        beta_axis=float(wout.betaxis),
        average_pressure_pa=float(output.threed1_volumetrics.avg_p),
        # VMEC's int_ekin is 3/2 times the pressure integral, i.e. the stored
        # thermal energy of an isotropic plasma.
        stored_energy_j=float(output.threed1_volumetrics.int_ekin),
        net_toroidal_current_a=float(wout.ctor),
        magnetic_well_depth=magnetic_well_depth(wout),
        mercier_unstable_fraction=unstable,
        resistive_interchange_unstable_fraction=resistive_unstable,
        axis_shift_m=shift,
        axis_shift_in_boundary_m=internal,
    )


def flux_surface(
    wout: vmecpp.VmecWOut,
    surface: int,
    phi: float,
    num_theta: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """(R, Z) of one flux surface in the plane at toroidal angle ``phi``."""
    xn = np.asarray(wout.xn)
    xm = np.asarray(wout.xm)
    rmnc = np.asarray(wout.rmnc)[:, surface]
    zmns = np.asarray(wout.zmns)[:, surface]

    theta = np.linspace(0.0, 2.0 * np.pi, num_theta)
    angle = np.outer(theta, xm) - phi * xn[None, :]
    r = np.cos(angle) @ rmnc
    z = np.sin(angle) @ zmns
    return r, z


def boundary_cut(
    wout: vmecpp.VmecWOut, phi: float, num_theta: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """(R, Z) of the outermost flux surface at toroidal angle ``phi``."""
    return flux_surface(wout, int(wout.ns) - 1, phi, num_theta)


def cross_section(
    wout: vmecpp.VmecWOut, phi: float, num_surfaces: int = 8, num_theta: int = 256
) -> list[tuple[np.ndarray, np.ndarray]]:
    """A nested set of flux-surface outlines at one toroidal angle."""
    ns = int(wout.ns)
    indices = np.unique(np.linspace(1, ns - 1, num_surfaces).astype(int))
    return [flux_surface(wout, int(i), phi, num_theta) for i in indices]


def iota_profile(wout: vmecpp.VmecWOut) -> tuple[np.ndarray, np.ndarray]:
    iota = np.asarray(wout.iotaf)
    s = np.linspace(0.0, 1.0, len(iota))
    return s, iota

# -- from stability ---------------------------------------------------------------

VACUUM_PERMEABILITY = 4.0e-7 * np.pi


@dataclasses.dataclass
class BallooningResult:
    """Local ballooning drive against the shear that stabilises it, per surface."""

    s: np.ndarray
    #: Normalised pressure gradient driving the mode.
    alpha: np.ndarray
    #: Magnetic shear s dq/ds / q, which stabilises it.
    shear: np.ndarray
    #: Critical alpha the shear supports.
    alpha_critical: np.ndarray
    unstable: np.ndarray

    @property
    def unstable_fraction(self) -> float:
        return float(np.count_nonzero(self.unstable) / max(self.unstable.size, 1))


@dataclasses.dataclass
class TearingResult:
    """Tearing index at one resonant surface."""

    #: Poloidal and toroidal mode numbers of the resonance.
    m: int
    n: int
    s_resonant: float
    #: Jump in the logarithmic derivative of the perturbed flux, per metre.
    delta_prime_per_m: float
    #: Positive means the resonance is tearing unstable at finite resistivity.
    unstable: bool
    #: 3D flux-surface shaping factor <|grad r|^2>_s applied at the resonant surface.
    shaping_metric_factor: float = 1.0
    #: Glasser-Greene-Johnson 3D curvature stabilisation threshold Delta'_crit [1/m].
    ggj_critical_delta_prime_per_m: float = 0.0


def surface_shaping_metrics(
    wout: vmecpp.VmecWOut,
    num_theta: int = 48,
    num_zeta: int = 36,
) -> dict[str, np.ndarray]:
    """3D VMEC flux-surface averaged contravariant radial metric <|grad r|^2>_s and
    poloidal shaping sideband coupling eps_delta(s) = <|grad r|^2 cos(theta)> / <|grad r|^2>."""
    ns = int(wout.ns)
    minor = float(wout.Aminor_p)
    nfp = max(int(getattr(wout, "nfp", 5)), 1)
    xm = np.asarray(wout.xm, dtype=float)
    xn = np.asarray(wout.xn, dtype=float)
    rmnc = np.asarray(wout.rmnc, dtype=float)
    zmns = np.asarray(wout.zmns, dtype=float)

    s_grid = np.linspace(0.0, 1.0, ns)
    theta = np.linspace(0.0, 2.0 * np.pi, num_theta, endpoint=False)
    zeta = np.linspace(0.0, 2.0 * np.pi / nfp, num_zeta, endpoint=False)
    th2, ze2 = np.meshgrid(theta, zeta, indexing="ij")
    angle = xm[None, None, :] * th2[:, :, None] - xn[None, None, :] * ze2[:, :, None]
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    cos_th = np.cos(th2)

    grad_r2_avg = np.ones(ns, dtype=float)
    poloidal_coupling = np.zeros(ns, dtype=float)

    for j in range(1, ns):
        ds_dr = 2.0 * np.sqrt(max(s_grid[j], 1e-6)) / max(minor, 1e-6)
        r = cos_a @ rmnc[:, j]
        r_th = -(sin_a * xm[None, None, :]) @ rmnc[:, j]
        r_ze = (sin_a * xn[None, None, :]) @ rmnc[:, j]
        z_th = (cos_a * xm[None, None, :]) @ zmns[:, j]
        z_ze = -(cos_a * xn[None, None, :]) @ zmns[:, j]

        r_s = (cos_a @ (rmnc[:, j] - rmnc[:, j - 1])) * (ns - 1)
        z_s = (sin_a @ (zmns[:, j] - zmns[:, j - 1])) * (ns - 1)
        jac = r * (r_s * z_th - r_th * z_s)
        abs_jac = np.maximum(np.abs(jac), 1e-9)

        # Contravariant |grad s|^2 = [R^2 (R_th^2 + Z_th^2) + (R_th Z_ze - R_ze Z_th)^2] / sqrt(g)^2
        cross_tz = r_th * z_ze - r_ze * z_th
        grad_s2 = (r * r * (r_th * r_th + z_th * z_th) + cross_tz * cross_tz) / (abs_jac * abs_jac)
        grad_r2 = np.clip(grad_s2 / max(ds_dr * ds_dr, 1e-9), 0.5, 8.0)

        w_surf = abs_jac / max(float(np.sum(abs_jac)), 1e-30)
        g_mean = float(np.sum(w_surf * grad_r2))
        g_cos = float(np.sum(w_surf * grad_r2 * cos_th))
        grad_r2_avg[j] = g_mean
        poloidal_coupling[j] = float(np.clip(g_cos / max(g_mean, 1e-9), -0.45, 0.45))

    grad_r2_avg[0] = grad_r2_avg[1] if ns > 1 else 1.0
    poloidal_coupling[0] = 0.0
    return {
        "s": s_grid,
        "grad_r2": grad_r2_avg,
        "poloidal_coupling": poloidal_coupling,
    }


def ballooning(
    s: np.ndarray,
    pressure_pa: np.ndarray,
    iota: np.ndarray,
    field_t: float,
    minor_radius_m: float,
    major_radius_m: float,
) -> BallooningResult:
    """Ballooning drive alpha = -(2 mu_0 R q^2 / B^2) dp/dr against alpha_crit = 0.6 (1 + shear)."""
    s = np.asarray(s, dtype=float)
    pressure = np.asarray(pressure_pa, dtype=float)
    transform = np.asarray(iota, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 1e-12, 1.0))
    safety = 1.0 / np.where(np.abs(transform) > 1e-9, transform, np.nan)

    gradient = np.gradient(pressure, radius)
    alpha = -(
        2.0 * VACUUM_PERMEABILITY * major_radius_m * safety**2 / field_t**2
    ) * gradient

    shear = radius / safety * np.gradient(safety, radius)
    critical = 0.6 * (1.0 + np.abs(shear))
    return BallooningResult(
        s=s,
        alpha=alpha,
        shear=shear,
        alpha_critical=critical,
        unstable=np.asarray(alpha > critical),
    )


def tearing_index(
    s: np.ndarray,
    current_density_a_m2: np.ndarray,
    iota: np.ndarray,
    m: int,
    n: int,
    minor_radius_m: float,
    shaping_grad_r2: np.ndarray | None = None,
    ggj_d_r: np.ndarray | None = None,
) -> TearingResult:
    """Newcomb delta-prime at the n/m resonance, carrying 3D flux-surface metric
    compression <|grad r|^2>_s and Glasser-Greene-Johnson curvature threshold when supplied."""
    s = np.asarray(s, dtype=float)
    transform = np.asarray(iota, dtype=float)
    current = np.asarray(current_density_a_m2, dtype=float)
    radius = minor_radius_m * np.sqrt(np.clip(s, 1e-12, 1.0))
    g_rr = (
        np.ones_like(s)
        if shaping_grad_r2 is None
        else np.clip(np.asarray(shaping_grad_r2, dtype=float), 0.5, 8.0)
    )

    resonant_iota = float(n) / float(m)
    crossings = np.where(np.diff(np.sign(transform - resonant_iota)))[0]
    if crossings.size == 0:
        return TearingResult(
            m=m, n=n, s_resonant=float("nan"),
            delta_prime_per_m=float("nan"), unstable=False,
        )
    index = int(crossings[0])
    s_resonant = float(
        np.interp(resonant_iota, transform[index : index + 2], s[index : index + 2])
    )
    r_s = minor_radius_m * np.sqrt(max(s_resonant, 1e-12))
    g_res = float(np.interp(s_resonant, s, g_rr))

    # 3D flux-surface-averaged Newcomb Euler-Lagrange equation:
    # (r <|grad r|^2> psi')' - (m^2 / (r <|grad r|^2>)) psi - (r J' / (B (iota - iota_s))) psi = 0.
    d_g_dr = np.gradient(g_rr, np.maximum(radius, 1e-6))
    d_j_dr = np.gradient(current, np.maximum(radius, 1e-6))

    def integrate(order: np.ndarray) -> float:
        psi, slope = 1.0e-6, 1.0e-6
        previous = radius[order[0]]
        for position in order[1:]:
            step = radius[position] - previous
            if step == 0.0:
                continue
            r = max(abs(radius[position]), 1e-6)
            distance = transform[position] - resonant_iota
            if abs(distance) < 1e-4:
                break
            g_loc = g_rr[position]
            drive = d_j_dr[position] / (r * g_loc * distance)
            metric_drag = -(d_g_dr[position] / g_loc) * slope
            curvature = (m**2 / (r**2 * g_loc**2)) * psi + drive * psi + metric_drag
            slope += curvature * step
            psi += slope * step
            previous = radius[position]
        return float(slope / psi) if psi != 0.0 else float("nan")

    inner = np.arange(0, index + 1)
    outer = np.arange(len(radius) - 1, index, -1)
    from_axis = integrate(inner)
    from_edge = integrate(outer)
    delta = (from_edge - from_axis) * r_s * g_res

    ggj_crit = 0.0
    if ggj_d_r is not None and len(ggj_d_r) == len(s):
        # In VMEC's stable-positive D_R convention, positive D_R raises the critical Delta'
        # required to overcome favourable average curvature in the resistive layer (GGJ 1975).
        dr_res = float(np.interp(s_resonant, s, np.nan_to_num(ggj_d_r, nan=0.0)))
        ggj_crit = float(1.54 * dr_res / max(r_s, 0.05))

    return TearingResult(
        m=m, n=n, s_resonant=s_resonant,
        delta_prime_per_m=float(delta),
        unstable=bool(np.isfinite(delta) and delta > ggj_crit),
        shaping_metric_factor=g_res,
        ggj_critical_delta_prime_per_m=ggj_crit,
    )


def resonances_in(
    iota: np.ndarray, max_m: int = 6
) -> list[tuple[int, int]]:
    """Low-order rationals n/m the transform profile crosses, in lowest terms."""
    from math import gcd

    transform = np.asarray(iota, dtype=float)
    low, high = float(np.min(transform)), float(np.max(transform))
    out = []
    for m in range(1, max_m + 1):
        for n in range(1, max_m + 1):
            if gcd(m, n) != 1:
                continue
            if low <= n / m <= high:
                out.append((m, n))
    return sorted(set(out))


@dataclasses.dataclass
class ResistiveInterchange:
    """Glasser-Greene-Johnson resistive interchange, in VMEC's stable-positive convention."""

    s: np.ndarray
    #: D_R per surface; negative is resistive-interchange unstable, NaN where shearless.
    d_r: np.ndarray
    #: Geodesic cross term H = -Dcurr / (d iota/d Phi)^2 of the same normalisation.
    h: np.ndarray

    @property
    def unstable_fraction(self) -> float:
        finite = self.d_r[1:-1][np.isfinite(self.d_r[1:-1])]
        return (
            float(np.count_nonzero(finite < 0.0) / finite.size)
            if finite.size
            else float("nan")
        )


def resistive_interchange(mercier) -> ResistiveInterchange:
    """Resistive interchange D_R from the equilibrium's own Mercier decomposition.

    Glasser, Greene and Johnson [Phys. Fluids 18, 875 (1975)] give the ideal and
    resistive interchange criteria as D_I = E + F + H^2 - 1/4 and D_R = E + F + H - 1/4,
    both unstable when positive: the geodesic-curvature cross term enters the resistive
    layer linearly rather than squared, so magnetic shear does not stabilise the
    resistive branch the way it does the ideal one. VMEC's DMerc is -D_I times the
    squared flux shear, its Dshear is that shear factor over four, and its Dcurr is
    minus the shear times the Pfirsch-Schlueter cross integral, which is H with the
    surface-averaged parallel current removed; the identity D_R = D_I + H - H^2
    therefore reads D_R = DMerc + Dcurr + Dcurr^2 / (4 Dshear) in the stable-positive
    convention, with H = -Dcurr / (4 Dshear). A shearless surface has no GGJ
    normalisation and returns NaN."""
    d_merc = np.asarray(mercier.DMerc, dtype=float)
    d_curr = np.asarray(mercier.Dcurr, dtype=float)
    d_shear = np.asarray(mercier.Dshear, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d_r = np.where(
            d_shear > 0.0, d_merc + d_curr + d_curr**2 / (4.0 * d_shear), np.nan
        )
        h = np.where(d_shear > 0.0, -d_curr / (4.0 * d_shear), np.nan)
    return ResistiveInterchange(s=np.asarray(mercier.s, dtype=float), d_r=d_r, h=h)


def tearing_growth_rate(
    delta_prime_per_m: float,
    resistivity_ohm_m: float,
    parallel_wavenumber_gradient_per_m2: float,
    alfven_speed_m_s: float,
) -> float:
    """Tearing-layer growth rate of a positive delta-prime at finite resistivity, in 1/s.

    Furth, Killeen and Rosenbluth [Phys. Fluids 6, 459 (1963)]: the constant-psi
    tearing mode grows as 0.55 Delta'^(4/5) (eta/mu0)^(3/5) (k_par' v_A)^(2/5), with
    k_par' the radial gradient of the parallel wavenumber at the resonance. At or
    below marginal delta-prime the mode does not grow and the rate is zero."""
    if not np.isfinite(delta_prime_per_m) or delta_prime_per_m <= 0.0:
        return 0.0
    return float(
        0.55
        * delta_prime_per_m**0.8
        * (resistivity_ohm_m / VACUUM_PERMEABILITY) ** 0.6
        * (abs(parallel_wavenumber_gradient_per_m2) * alfven_speed_m_s) ** 0.4
    )


@dataclasses.dataclass
class GlobalMode:
    """One global ideal interchange mode, from a radial or 3D sideband-coupled eigenvalue problem."""

    m: int
    n: int
    #: Eigenvalue of the reduced energy functional. Negative is unstable.
    eigenvalue: float
    #: Surface the eigenfunction peaks on.
    peak_s: float
    unstable: bool
    #: Poloidal harmonic sideband energy fraction when 3D shaping coupling is included.
    sideband_fraction: float = 0.0


def global_modes(
    s: np.ndarray,
    pressure_pa: np.ndarray,
    iota: np.ndarray,
    magnetic_well: np.ndarray,
    minor_radius_m: float,
    major_radius_m: float,
    field_t: float,
    modes: tuple[tuple[int, int], ...] = ((1, 1), (2, 2), (3, 3), (1, 0), (2, 1)),
    shaping_grad_r2: np.ndarray | None = None,
    poloidal_coupling: np.ndarray | None = None,
) -> list[GlobalMode]:
    """Global interchange eigenvalues of W[xi] = int f (dxi/dr)^2 + g xi^2 dr, optionally
    coupling poloidal sidebands (m - 1, m, m + 1) through 3D stellarator flux-surface shaping."""
    s = np.asarray(s, dtype=float)
    pressure = np.asarray(pressure_pa, dtype=float)
    transform = np.asarray(iota, dtype=float)
    well = np.asarray(magnetic_well, dtype=float)
    if not np.all(np.isfinite(well)):
        raise ValueError(
            "the magnetic well profile carries a non-finite value; VMEC stores dV/ds with a "
            "zero at the axis, so normalising by it gives an infinite drive"
        )
    radius = np.maximum(minor_radius_m * np.sqrt(np.clip(s, 0.0, 1.0)), 1e-6)
    g_rr = (
        np.ones_like(s)
        if shaping_grad_r2 is None
        else np.clip(np.asarray(shaping_grad_r2, dtype=float), 0.5, 8.0)
    )
    eps_cpl = (
        None
        if poloidal_coupling is None
        else np.clip(np.asarray(poloidal_coupling, dtype=float), -0.45, 0.45)
    )

    gradient = np.gradient(pressure, radius)
    drive = -2.0 * VACUUM_PERMEABILITY * gradient * well / field_t**2

    interior = np.arange(1, len(radius) - 1)
    if interior.size < 3:
        return []
    count = interior.size
    r_int = np.maximum(radius[interior], 1e-9)

    def _bending_profile(m_val: int, n_val: int) -> np.ndarray:
        wavenumber = m_val * transform / radius - n_val / max(major_radius_m, 1e-9)
        return g_rr * (radius**3) * (wavenumber**2)

    def _assemble_fvm_block(face: np.ndarray, include_drive: bool) -> np.ndarray:
        main = np.zeros(count)
        lower = np.zeros(count - 1)
        for k, i in enumerate(interior):
            left_h = radius[i] - radius[i - 1]
            right_h = radius[i + 1] - radius[i]
            cell = 0.5 * (left_h + right_h)
            left = face[i - 1] / left_h
            right = face[i] / right_h
            main[k] = (left + right) / cell + (drive[i] if include_drive else 0.0)
            if k < count - 1:
                lower[k] = -right / cell
        op = np.diag(main / r_int)
        for k in range(count - 1):
            cpl = lower[k] / np.sqrt(r_int[k] * r_int[k + 1])
            op[k, k + 1] = cpl
            op[k + 1, k] = cpl
        return op

    def _single_harmonic_block(m_val: int, n_val: int) -> np.ndarray:
        bend = _bending_profile(m_val, n_val)
        face = 0.5 * (bend[:-1] + bend[1:])
        return _assemble_fvm_block(face, include_drive=True)

    out: list[GlobalMode] = []
    for m, n in modes:
        if m == 0:
            continue
        if eps_cpl is None:
            operator = _single_harmonic_block(m, n)
            values, vectors = np.linalg.eigh(operator)
            order = int(np.argmin(values))
            out.append(
                GlobalMode(
                    m=m, n=n,
                    eigenvalue=float(values[order]),
                    peak_s=float(s[interior][int(np.argmax(np.abs(vectors[:, order])))]),
                    unstable=bool(values[order] < 0.0),
                    sideband_fraction=0.0,
                )
            )
            continue

        # 3D stellarator poloidal-sideband coupled variational operator over {m-1 (if >=1), m, m+1}:
        # W_bend = sum_faces d_xi^T G_face d_xi with positive-definite metric G_face, guaranteeing W_bend > 0.
        m_set = [mv for mv in (m - 1, m, m + 1) if mv >= 1]
        p_idx = m_set.index(m)
        n_harm = len(m_set)
        big_op = np.zeros((n_harm * count, n_harm * count), dtype=float)
        bends = [_bending_profile(mv, n) for mv in m_set]
        faces = [0.5 * (b[:-1] + b[1:]) for b in bends]
        for b_i in range(n_harm):
            sl = slice(b_i * count, (b_i + 1) * count)
            big_op[sl, sl] = _assemble_fvm_block(faces[b_i], include_drive=True)
        eps_face = 0.5 * (eps_cpl[:-1] + eps_cpl[1:])
        for b_i in range(n_harm - 1):
            sl_a = slice(b_i * count, (b_i + 1) * count)
            sl_b = slice((b_i + 1) * count, (b_i + 2) * count)
            cross_face = 0.5 * eps_face * np.sqrt(
                np.maximum(faces[b_i], 0.0) * np.maximum(faces[b_i + 1], 0.0)
            )
            off_blk = _assemble_fvm_block(cross_face, include_drive=False)
            big_op[sl_a, sl_b] = off_blk
            big_op[sl_b, sl_a] = off_blk

        values, vectors = np.linalg.eigh(big_op)
        # Pick the lowest eigenmode with primary weight on harmonic m (or overall lowest if hybridized)
        vec_reshaped = vectors.reshape(n_harm, count, -1)
        weights_m = np.sum(vec_reshaped[p_idx] ** 2, axis=0)
        candidates = np.flatnonzero(weights_m >= 0.25)
        order = int(candidates[np.argmin(values[candidates])]) if candidates.size else int(np.argmin(values))
        mode_vec = vec_reshaped[:, :, order]
        primary_energy = float(np.sum(mode_vec[p_idx] ** 2))
        sideband_frac = float(max(0.0, 1.0 - primary_energy))
        total_amp = np.sum(mode_vec**2, axis=0)
        out.append(
            GlobalMode(
                m=m, n=n,
                eigenvalue=float(values[order]),
                peak_s=float(s[interior][int(np.argmax(total_amp))]),
                unstable=bool(values[order] < 0.0),
                sideband_fraction=sideband_frac,
            )
        )
    return out
