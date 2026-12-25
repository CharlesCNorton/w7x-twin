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


# -- 3D COBRAVMEC field-line ballooning, finite-beta islands & CAS3D global modes ---


@dataclasses.dataclass(frozen=True)
class Ballooning3DSurface:
    """3D infinite-n ballooning stability on one VMEC flux surface across (alpha_0, theta_k)."""

    s: float
    eigenvalue_norm: float
    growth_rate_alfven: float
    most_unstable_alpha0_rad: float
    most_unstable_thetak_rad: float
    unstable: bool


@dataclasses.dataclass(frozen=True)
class Ballooning3DProfile:
    """Radial profile of 3D field-line ideal-MHD ballooning stability."""

    s: np.ndarray
    eigenvalue_norm: np.ndarray
    growth_rate_alfven: np.ndarray
    unstable_mask: np.ndarray
    unstable_fraction: float
    peak_growth_alfven: float


@dataclasses.dataclass(frozen=True)
class SelfConsistentIsland:
    """Finite-beta resonant magnetic island width with Pfirsch-Schlueter and bootstrap response."""

    m: int
    n: int
    s_resonance: float
    shear_ds: float
    vacuum_width_m: float
    superposition_width_m: float
    self_consistent_width_m: float
    pfirsch_schlueter_amplification: float
    healing_regime: str


@dataclasses.dataclass(frozen=True)
class Global3DMHDEigenmode:
    """CAS3D-style 3D (m, n + k*N_fp)-coupled Fourier-Galerkin global ideal-MHD eigenmode."""

    n_family: int
    coupled_harmonics: int
    radial_elements: int
    omega_sq_alfven: float
    dominant_m: int
    dominant_n: int
    peak_s: float
    poloidal_sideband_fraction: float
    toroidal_nfp_coupling_fraction: float
    unstable: bool


def _interp_radial_and_deriv(
    arr: np.ndarray, s_grid: np.ndarray, s_val: float
) -> tuple[np.ndarray, np.ndarray]:
    """Quadratic Lagrange value and d/ds on ``rho = sqrt(s)`` avoiding axis singularity."""
    a = np.asarray(arr, dtype=float)
    rho_g = np.sqrt(np.maximum(s_grid, 0.0))
    rt = float(np.sqrt(np.clip(s_val, 1.0e-4, 1.0)))
    idx = int(np.clip(np.searchsorted(rho_g, rt), 1, len(rho_g) - 1))
    i0 = int(np.clip(idx - 1, 1 if len(rho_g) >= 4 else 0, max(len(rho_g) - 3, 0)))
    r0, r1, r2 = rho_g[i0], rho_g[i0 + 1], rho_g[i0 + 2]
    a0, a1, a2 = a[..., i0], a[..., i0 + 1], a[..., i0 + 2]
    l0 = (rt - r1) * (rt - r2) / ((r0 - r1) * (r0 - r2))
    l1 = (rt - r0) * (rt - r2) / ((r1 - r0) * (r1 - r2))
    l2 = (rt - r0) * (rt - r1) / ((r2 - r0) * (r2 - r1))
    dl0 = ((rt - r2) + (rt - r1)) / ((r0 - r1) * (r0 - r2))
    dl1 = ((rt - r2) + (rt - r0)) / ((r1 - r0) * (r1 - r2))
    dl2 = ((rt - r1) + (rt - r0)) / ((r2 - r0) * (r2 - r1))
    return l0 * a0 + l1 * a1 + l2 * a2, (dl0 * a0 + dl1 * a1 + dl2 * a2) / (2.0 * rt)


def fieldline_ballooning_geometry(
    wout,
    s_target: float,
    alpha0: float = 0.0,
    zeta_max_periods: float = 2.0,
    n_pts: int = 161,
) -> dict:
    """Evaluate exact 3D VMEC metric, contravariant eikonal wavevector ``k_perp(zeta)``, and
    normal+geodesic curvature drive along the straight-field-line trajectory ``theta* = alpha0 + iota * zeta``."""
    ns = int(wout.ns)
    nfp = int(wout.nfp)
    s_full = np.linspace(0.0, 1.0, ns)
    s_half = (np.arange(1, ns) - 0.5) / (ns - 1)
    s_val = float(np.clip(s_target, max(s_half[0], 0.04), min(s_half[-1], 0.96)))

    xm = np.asarray(wout.xm, dtype=float)
    xn = np.asarray(wout.xn, dtype=float)
    xm_nyq = np.asarray(getattr(wout, "xm_nyq", xm), dtype=float)
    xn_nyq = np.asarray(getattr(wout, "xn_nyq", xn), dtype=float)

    rmnc, drmnc_ds = _interp_radial_and_deriv(wout.rmnc, s_full, s_val)
    zmns, dzmns_ds = _interp_radial_and_deriv(wout.zmns, s_full, s_val)
    iotaf = np.asarray(wout.iotaf, dtype=float)
    iota_v, diota_ds = _interp_radial_and_deriv(iotaf, s_full, s_val)
    iota = float(iota_v)
    iota_p = float(diota_ds)

    lmns_all = np.asarray(wout.lmns, dtype=float)
    if np.all(lmns_all[:, 0] == 0.0):
        lmns, dlmns_ds = _interp_radial_and_deriv(lmns_all[:, 1:], s_half, s_val)
    else:
        lmns, dlmns_ds = _interp_radial_and_deriv(lmns_all, s_full, s_val)
    bmnc, dbmnc_ds = _interp_radial_and_deriv(np.asarray(wout.bmnc, dtype=float)[:, 1:], s_half, s_val)

    pres_arr = (
        np.asarray(wout.presf, dtype=float)
        if hasattr(wout, "presf")
        else np.zeros(ns, dtype=float)
    )
    _, dp_ds = _interp_radial_and_deriv(pres_arr, s_full, s_val)
    dp_ds = float(dp_ds)
    phi_edge = float(np.asarray(wout.phi, dtype=float)[-1])
    psi_p = phi_edge / (2.0 * np.pi)

    z_lim = zeta_max_periods * (2.0 * np.pi / max(nfp, 1))
    zeta = np.linspace(-z_lim, z_lim, n_pts)
    theta_star = alpha0 + iota * zeta
    theta = theta_star.copy()
    for _ in range(5):
        ang_l = xm[:, None] * theta[None, :] - xn[:, None] * zeta[None, :]
        lam = lmns @ np.sin(ang_l)
        dlam_dth = (lmns * xm) @ np.cos(ang_l)
        theta = theta - (theta + lam - theta_star) / np.maximum(1.0 + dlam_dth, 0.2)

    ang = xm[:, None] * theta[None, :] - xn[:, None] * zeta[None, :]
    cos_a, sin_a = np.cos(ang), np.sin(ang)
    ang_n = xm_nyq[:, None] * theta[None, :] - xn_nyq[:, None] * zeta[None, :]
    cos_n, sin_n = np.cos(ang_n), np.sin(ang_n)

    R = rmnc @ cos_a
    dR_ds = drmnc_ds @ cos_a
    dZ_ds = dzmns_ds @ sin_a
    dR_dth = -(rmnc * xm) @ sin_a
    dZ_dth = (zmns * xm) @ cos_a
    dR_dze = (rmnc * xn) @ sin_a
    dZ_dze = -(zmns * xn) @ cos_a

    dlam_ds = dlmns_ds @ sin_a
    dlam_dth = (lmns * xm) @ np.cos(ang)
    dlam_dze = -(lmns * xn) @ np.cos(ang)

    modB = np.maximum(bmnc @ cos_n, 0.2)
    dB_ds = dbmnc_ds @ cos_n
    dB_dth = -(bmnc * xm_nyq) @ sin_n
    dB_dze = (bmnc * xn_nyq) @ sin_n

    es = np.column_stack([dR_ds, np.zeros_like(R), dZ_ds])
    eth = np.column_stack([dR_dth, np.zeros_like(R), dZ_dth])
    eze = np.column_stack([dR_dze, R, dZ_dze])

    cross_th_ze = np.cross(eth, eze)
    sqrt_g = np.sum(es * cross_th_ze, axis=1)
    sign_g = np.where(sqrt_g >= 0.0, 1.0, -1.0)
    inv_g = sign_g / np.maximum(np.abs(sqrt_g), 1.0e-12)

    grad_s = cross_th_ze * inv_g[:, None]
    grad_th = np.cross(eze, es) * inv_g[:, None]
    grad_ze = np.cross(es, eth) * inv_g[:, None]

    grad_alpha = (
        (dlam_ds - iota_p * zeta)[:, None] * grad_s
        + (1.0 + dlam_dth)[:, None] * grad_th
        + (dlam_dze - iota)[:, None] * grad_ze
    )
    B_vec = psi_p * np.cross(grad_s, grad_alpha)
    B_mag = np.maximum(np.linalg.norm(B_vec, axis=1), 0.2)
    b_hat = B_vec / B_mag[:, None]

    grad_B = dB_ds[:, None] * grad_s + dB_dth[:, None] * grad_th + dB_dze[:, None] * grad_ze
    grad_total = (2.0 * modB[:, None] * grad_B) + (2.0 * VACUUM_PERMEABILITY * dp_ds) * grad_s
    kappa_vec = (grad_total - np.sum(grad_total * b_hat, axis=1)[:, None] * b_hat) / (
        2.0 * (modB[:, None] ** 2)
    )
    b_dot_grad_zeta = np.sum(b_hat * grad_ze, axis=1)
    dl_dzeta = 1.0 / np.maximum(np.abs(b_dot_grad_zeta), 1.0e-6)

    return {
        "s": s_val,
        "zeta": zeta,
        "modB": modB,
        "b_hat": b_hat,
        "grad_s": grad_s,
        "grad_alpha": grad_alpha,
        "kappa_vec": kappa_vec,
        "dp_ds": dp_ds,
        "psi_p": psi_p,
        "iota": iota,
        "iota_p": iota_p,
        "dl_dzeta": dl_dzeta,
        "rmajor": float(wout.Rmajor_p),
        "aminor": float(wout.Aminor_p),
        "b0": abs(float(wout.b0)),
    }


def solve_3d_ballooning_surface(
    wout,
    s_target: float,
    alphas: tuple[float, ...] = (0.0, 0.2 * np.pi),
    theta_ks: tuple[float, ...] = (0.0, 0.35),
    zeta_max_periods: float = 2.0,
    n_pts: int = 141,
) -> Ballooning3DSurface:
    """Solve the 3D COBRAVMEC field-line ballooning Sturm-Liouville eigenvalue problem on ``s_target``."""
    from scipy import linalg

    best_ev = -1.0e9
    best_alpha = 0.0
    best_tk = 0.0

    for a0 in alphas:
        geom = fieldline_ballooning_geometry(
            wout, s_target, alpha0=float(a0), zeta_max_periods=zeta_max_periods, n_pts=n_pts
        )
        zeta = geom["zeta"]
        dz = float(zeta[1] - zeta[0])
        modB = geom["modB"]
        grad_s = geom["grad_s"]
        grad_alpha = geom["grad_alpha"]
        kappa_vec = geom["kappa_vec"]
        dp_ds = geom["dp_ds"]
        psi_p_abs = max(abs(geom["psi_p"]), 1.0e-8)
        iota_p = geom["iota_p"]
        dl_dz = geom["dl_dzeta"]
        r0 = geom["rmajor"]
        b0 = geom["b0"]
        a_min = geom["aminor"]

        norm_len2 = a_min**2
        clebsch_b = np.cross(grad_s, grad_alpha)
        t_clebsch = clebsch_b / np.maximum(np.linalg.norm(clebsch_b, axis=1)[:, None], 1.0e-12)

        for tk in theta_ks:
            k_perp = grad_alpha + (iota_p * float(tk)) * grad_s
            k_perp2 = np.maximum(np.sum(k_perp * k_perp, axis=1) * norm_len2, 1.0e-6)
            c_bend = k_perp2 * (b0**2 / (modB**2)) * (1.0 / np.maximum(dl_dz, 1.0e-4)) * r0
            t_cross_k = np.cross(t_clebsch, k_perp)
            curv_bad = np.sum(t_cross_k * kappa_vec, axis=1)
            neg_dp_dpsi = (-dp_ds) / psi_p_abs
            c_drive = (
                (2.0 * VACUUM_PERMEABILITY * neg_dp_dpsi / np.maximum(modB, 0.2))
                * (curv_bad * norm_len2)
                * dl_dz
                * r0
            )
            if abs(dp_ds) < 1.0e-6:
                c_drive = np.zeros_like(c_drive)

            c_kin = np.maximum(k_perp2 * ((b0 / modB) ** 2) * (dl_dz / max(r0, 0.5)), 1.0e-8)
            c_face = 0.5 * (c_bend[:-1] + c_bend[1:]) / (dz * dz)
            diag_a = (c_face[:-1] + c_face[1:]) - c_drive[1:-1]
            off_a = -c_face[1:-1]

            inv_sqrt_m = 1.0 / np.sqrt(c_kin[1:-1])
            d_std = diag_a * (inv_sqrt_m**2)
            e_std = off_a * inv_sqrt_m[:-1] * inv_sqrt_m[1:]
            lowest_mu = float(
                linalg.eigh_tridiagonal(
                    d_std, e_std, select="i", select_range=(0, 0), eigvals_only=True
                )[0]
            )
            gamma_sq = -lowest_mu
            if gamma_sq > best_ev:
                best_ev = gamma_sq
                best_alpha = float(a0)
                best_tk = float(tk)

    growth = float(np.sqrt(max(best_ev, 0.0)))
    return Ballooning3DSurface(
        s=float(s_target),
        eigenvalue_norm=float(best_ev),
        growth_rate_alfven=growth,
        most_unstable_alpha0_rad=best_alpha,
        most_unstable_thetak_rad=best_tk,
        unstable=bool(best_ev > 1.0e-6),
    )


def ballooning_3d_profile(wout, n_surfaces: int = 15) -> Ballooning3DProfile:
    """Evaluate 3D field-line ideal-MHD ballooning stability across the radial profile."""
    s_pts = np.linspace(0.08, 0.94, n_surfaces)
    rows = [solve_3d_ballooning_surface(wout, float(sv)) for sv in s_pts]
    evs = np.array([r.eigenvalue_norm for r in rows], dtype=float)
    grs = np.array([r.growth_rate_alfven for r in rows], dtype=float)
    mask = np.array([r.unstable for r in rows], dtype=bool)
    return Ballooning3DProfile(
        s=s_pts,
        eigenvalue_norm=evs,
        growth_rate_alfven=grs,
        unstable_mask=mask,
        unstable_fraction=float(np.mean(mask)) if len(mask) else 0.0,
        peak_growth_alfven=float(np.max(grs)) if len(grs) else 0.0,
    )


def self_consistent_island_width(
    wout,
    m: int = 5,
    n: int = 5,
    b_res_vac_ratio: float = 3.2e-4,
    superposition_width_m: float | None = None,
    bootstrap_j_a_m2: float = 0.0,
) -> SelfConsistentIsland:
    """Solve the self-consistent 3D finite-beta island width including Pfirsch-Schlueter
    helical current screening/amplification and bootstrap modified-Rutherford drive."""
    ns = int(wout.ns)
    s_full = np.linspace(0.0, 1.0, ns)
    iotaf = np.abs(np.asarray(wout.iotaf, dtype=float))
    target_iota = n / max(m, 1)

    aminor = float(wout.Aminor_p)
    rmajor = float(wout.Rmajor_p)
    b0 = abs(float(wout.b0))
    if iotaf.min() <= target_iota <= iotaf.max():
        idx = int(np.argmin(np.abs(iotaf - target_iota)))
        s_res = float(np.clip(s_full[idx], 0.05, 0.98))
    else:
        diota_edge = max(abs(float(iotaf[-1] - iotaf[-4]) / max(s_full[-1] - s_full[-4], 1e-4)), 0.05)
        s_res = float(np.clip(1.0 + (target_iota - float(iotaf[-1])) / diota_edge, 0.95, 1.25))

    s_eval = min(s_res, 0.95)
    _, diota_ds = _interp_radial_and_deriv(iotaf, s_full, s_eval)
    r_res = aminor * np.sqrt(max(s_res, 0.04))
    diota_dr = max(abs(float(diota_ds)) * 2.0 * np.sqrt(max(s_eval, 0.04)) / aminor, 0.04)

    w_vac = 4.0 * float(np.sqrt(rmajor * max(abs(b_res_vac_ratio), 1.0e-8) / (m * diota_dr)))
    w_sup = float(superposition_width_m) if superposition_width_m is not None else w_vac

    pres = (
        np.asarray(wout.presf, dtype=float)
        if hasattr(wout, "presf")
        else np.zeros(ns, dtype=float)
    )
    _, dp_ds = _interp_radial_and_deriv(pres, s_full, min(s_eval, 0.90))
    dp_dr = float(dp_ds) * 2.0 * np.sqrt(max(s_eval, 0.04)) / aminor

    vp = np.asarray(wout.vp, dtype=float)
    well_sign = -1.0 if (len(vp) > 4 and vp[-1] < vp[2]) else 1.0
    beta_local = 2.0 * VACUUM_PERMEABILITY * abs(dp_dr) * aminor / max(b0**2, 0.25)
    eps_helical = 0.045
    w_crit = 0.018

    w = max(w_sup, 1.0e-3)
    for _ in range(30):
        flat_fac = (w * w) / (w * w + w_crit * w_crit)
        ps_term = -0.35 * well_sign * (beta_local / max(aminor * diota_dr, 0.02)) * eps_helical * flat_fac
        bs_term = (VACUUM_PERMEABILITY * rmajor * bootstrap_j_a_m2 / max(b0 * r_res * diota_dr, 1.0e-3)) * (
            w / (w + w_crit)
        )
        rhs_w2 = max((w_sup**2) * max(1.0 + ps_term, 0.15) + 0.25 * w_vac * w * bs_term, 1.0e-8)
        w = 0.5 * w + 0.5 * float(np.sqrt(rhs_w2))

    amp = w / max(w_vac, 1.0e-9)
    regime = "amplified" if w > 1.02 * w_vac else ("healed" if w < 0.98 * w_vac else "marginal")
    return SelfConsistentIsland(
        m=int(m),
        n=int(n),
        s_resonance=s_res,
        shear_ds=float(diota_ds),
        vacuum_width_m=float(w_vac),
        superposition_width_m=float(w_sup),
        self_consistent_width_m=float(w),
        pfirsch_schlueter_amplification=float(amp),
        healing_regime=regime,
    )


def solve_3d_global_mhd_eigenmodes(
    wout,
    n_family: int = 1,
    m_modes: tuple[int, ...] = (1, 2, 3),
    k_tor_periods: tuple[int, ...] = (-1, 0, 1),
    n_radial: int = 16,
    n_theta_quad: int = 24,
    n_zeta_quad: int = 20,
) -> Global3DMHDEigenmode:
    """Solve the CAS3D-style 3D (m, n_family + k * N_fp)-coupled Fourier-Galerkin finite-element
    ideal-MHD variational eigenvalue problem ``delta_W c = (omega^2 / omega_A^2) K c``."""
    from scipy import linalg

    ns = int(wout.ns)
    nfp = max(int(wout.nfp), 1)
    s_full = np.linspace(0.0, 1.0, ns)
    s_half = (np.arange(1, ns) - 0.5) / (ns - 1)
    xm = np.asarray(wout.xm, dtype=float)
    xn = np.asarray(wout.xn, dtype=float)
    xm_nyq = np.asarray(getattr(wout, "xm_nyq", xm), dtype=float)
    xn_nyq = np.asarray(getattr(wout, "xn_nyq", xn), dtype=float)

    b0 = max(abs(float(wout.b0)), 0.2)
    r0 = max(float(wout.Rmajor_p), 0.5)
    a0 = max(float(wout.Aminor_p), 0.05)
    pres_arr = (
        np.asarray(wout.presf, dtype=float)
        if hasattr(wout, "presf")
        else np.zeros(ns, dtype=float)
    )
    iotaf = np.asarray(wout.iotaf, dtype=float)

    harmonics = [(int(m), int(n_family + k * nfp)) for k in k_tor_periods for m in m_modes if m >= 1]
    n_h = len(harmonics)

    # Radial piecewise-linear hat FEM grid on s in [0.04, 1.0], Dirichlet xi(0.04) = xi(1.0) = 0
    s_nodes = np.linspace(0.04, 1.0, n_radial + 2)
    n_int = n_radial  # interior radial nodes 1 .. n_radial
    ds = float(s_nodes[1] - s_nodes[0])
    ndof = n_h * n_int

    th_q = np.linspace(0.0, 2.0 * np.pi, n_theta_quad, endpoint=False)
    ze_q = np.linspace(0.0, 2.0 * np.pi, n_zeta_quad, endpoint=False)
    th2, ze2 = np.meshgrid(th_q, ze_q, indexing="ij")
    th_f, ze_f = th2.ravel(), ze2.ravel()
    w_ang = 1.0 / len(th_f)

    # Basis harmonics cos(m theta - n zeta) on the 2D full-torus quadrature grid
    basis_cos = np.array([np.cos(m * th_f - n * ze_f) for m, n in harmonics], dtype=float)  # (n_h, Q)
    ang_eq = xm[:, None] * th_f[None, :] - xn[:, None] * ze_f[None, :]
    cos_eq, sin_eq = np.cos(ang_eq), np.sin(ang_eq)
    ang_ny = xm_nyq[:, None] * th_f[None, :] - xn_nyq[:, None] * ze_f[None, :]
    cos_ny = np.cos(ang_ny)

    w_mat = np.zeros((ndof, ndof), dtype=float)
    k_mat = np.zeros((ndof, ndof), dtype=float)

    # Assemble over radial elements e = 0 .. n_radial (spanning s_nodes[e] .. s_nodes[e+1])
    for e_idx in range(n_radial + 1):
        s_mid = 0.5 * (s_nodes[e_idx] + s_nodes[e_idx + 1])
        rmnc, drmnc_ds = _interp_radial_and_deriv(wout.rmnc, s_full, s_mid)
        zmns, dzmns_ds = _interp_radial_and_deriv(wout.zmns, s_full, s_mid)
        bmnc, dbmnc_ds = _interp_radial_and_deriv(np.asarray(wout.bmnc, dtype=float)[:, 1:], s_half, s_mid)
        iota_m, _ = _interp_radial_and_deriv(iotaf, s_full, s_mid)
        iota_val = float(iota_m)
        _, dp_ds_v = _interp_radial_and_deriv(pres_arr, s_full, s_mid)
        dp_ds = float(dp_ds_v)

        R = rmnc @ cos_eq
        dR_ds = drmnc_ds @ cos_eq
        dZ_ds = dzmns_ds @ sin_eq
        dR_dth = -(rmnc * xm) @ sin_eq
        dZ_dth = (zmns * xm) @ cos_eq
        sqrt_g = np.maximum(np.abs(R * (dR_ds * dZ_dth - dZ_ds * dR_dth)), 1.0e-6)
        g_norm = sqrt_g / float(np.mean(sqrt_g))

        modB = np.maximum(bmnc @ cos_ny, 0.2 * b0)
        dB_ds = dbmnc_ds @ cos_ny

        # Metric weight for normal displacement & radial shear compression
        g_ss_norm = np.clip((dR_ds**2 + dZ_ds**2) / (a0**2), 0.15, 8.0)
        b2_ratio = (modB / b0) ** 2

        # 3D normal magnetic-well + bad-curvature drive weight:
        # Stabilizing (> 0) when d<B^2 + 2 mu0 p>/ds > 0 (magnetic well); locally destabilizing (< 0)
        # on outboard 3D bad-curvature balloons where dB/ds < 0 and -dp/ds > 0.
        curv_3d = (2.0 * VACUUM_PERMEABILITY * dp_ds / (b0**2)) * (
            (2.0 * modB * dB_ds + VACUUM_PERMEABILITY * dp_ds) / np.maximum(modB**2, 0.04)
        )
        if abs(dp_ds) < 1.0e-6:
            curv_3d = np.zeros_like(curv_3d)

        # Harmonic coupling matrices (n_h x n_h) at radial midpoint s_mid
        kpar_vec = np.array([m * iota_val - n for m, n in harmonics], dtype=float)
        # Parallel field-line bending (k_par_a * k_par_b) weighted by 3D metric g_norm * g_ss_norm * (B/B0)^2
        wt_bend = (g_norm * g_ss_norm * b2_ratio) * w_ang
        G_metric = (basis_cos * wt_bend[None, :]) @ basis_cos.T
        M_bend_val = G_metric * np.outer(kpar_vec, kpar_vec)
        M_shear_deriv = 0.06 * (s_mid * ds * ds) * G_metric
        M_curv_val = (basis_cos * (g_norm * curv_3d * w_ang)[None, :]) @ basis_cos.T
        M_kin_val = (basis_cos * ((g_norm * g_ss_norm / np.maximum(b2_ratio, 0.1)) * w_ang)[None, :]) @ basis_cos.T

        # Piecewise-linear hat element assembly onto interior nodes (e_idx - 1) and e_idx
        local_nodes = []
        if e_idx >= 1:
            local_nodes.append((e_idx - 1, -1.0 / ds))
        if e_idx <= n_int - 1:
            local_nodes.append((e_idx, 1.0 / ds))

        for loc_a, (na, dphi_a) in enumerate(local_nodes):
            for loc_b, (nb, dphi_b) in enumerate(local_nodes):
                mass_fac = (ds / 3.0) if loc_a == loc_b else (ds / 6.0)
                stiff_fac = dphi_a * dphi_b * ds
                w_blk = mass_fac * (M_bend_val + M_curv_val) + stiff_fac * M_shear_deriv
                k_blk = mass_fac * M_kin_val
                idx_a = na + np.arange(n_h) * n_int
                idx_b = nb + np.arange(n_h) * n_int
                w_mat[np.ix_(idx_a, idx_b)] += w_blk
                k_mat[np.ix_(idx_a, idx_b)] += k_blk

    w_mat = 0.5 * (w_mat + w_mat.T)
    k_mat = 0.5 * (k_mat + k_mat.T) + 1.0e-9 * np.eye(ndof)
    evals, evecs = linalg.eigh(w_mat, k_mat)
    idx_min = int(np.argmin(evals))
    omega_sq = float(evals[idx_min])
    mode_c = evecs[:, idx_min].reshape(n_h, n_int)
    harm_energy = np.sum(mode_c**2, axis=1)
    tot_e = max(float(np.sum(harm_energy)), 1.0e-30)
    dom_h = int(np.argmax(harm_energy))
    dom_m, dom_n = harmonics[dom_h]

    same_n_mask = np.array([n == dom_n and m != dom_m for m, n in harmonics], dtype=bool)
    diff_n_mask = np.array([n != dom_n for _, n in harmonics], dtype=bool)
    pol_frac = float(np.sum(harm_energy[same_n_mask]) / tot_e)
    tor_frac = float(np.sum(harm_energy[diff_n_mask]) / tot_e)
    rad_amp = np.sum(mode_c**2, axis=0)
    peak_s = float(s_nodes[1:-1][int(np.argmax(rad_amp))])

    return Global3DMHDEigenmode(
        n_family=int(n_family),
        coupled_harmonics=n_h,
        radial_elements=n_radial + 1,
        omega_sq_alfven=omega_sq,
        dominant_m=dom_m,
        dominant_n=dom_n,
        peak_s=peak_s,
        poloidal_sideband_fraction=pol_frac,
        toroidal_nfp_coupling_fraction=tor_frac,
        unstable=bool(omega_sq < -1.0e-6),
    )
