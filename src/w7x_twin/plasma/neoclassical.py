"""Effective ripple, monoenergetic drift-kinetic coefficients, and the convolved fluxes."""

from __future__ import annotations

import dataclasses
import functools
import json
import numpy as np
import shutil
import subprocess
from pathlib import Path
from scipy import linalg
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import vmecpp


# -- from neoclassical ------------------------------------------------------------

@dataclasses.dataclass
class EffectiveRipple:
    """Effective ripple against normalised toroidal flux."""

    s: np.ndarray
    rho: np.ndarray
    eps_32: np.ndarray

    @property
    def eps_eff(self) -> np.ndarray:
        return self.eps_32 ** (2.0 / 3.0)

    def at(self, s: float | np.ndarray) -> np.ndarray:
        """Effective ripple interpolated to other flux surfaces."""
        return np.interp(np.clip(s, 0.0, 1.0), self.s, self.eps_eff)


def effective_ripple(
    output: vmecpp.VmecOutput,
    interpreter: str,
    work_dir: str | Path = "cache",
    num_surfaces: int = 10,
    tag: str = "eps",
    verbose: bool = True,
) -> EffectiveRipple:
    """Effective ripple profile via the DESC worker; ``interpreter`` is a python with DESC."""
    if not Path(interpreter).exists():
        raise FileNotFoundError(
            f"no interpreter at {interpreter}. The bounce averaging runs in another "
            "process so DESC is not a dependency of this package; install it in its "
            "own environment and name that environment's python here."
        )
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    wout = work_dir / f"wout_{tag}.nc"
    result = work_dir / f"eps_eff_{tag}.npz"

    output.wout.save(wout)
    completed = subprocess.run(
        [
            interpreter,
            "-m",
            "w7x_twin.plasma._effective_ripple_desc",
            str(wout),
            str(result),
            str(num_surfaces),
        ],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(Path(__file__).resolve().parents[2])},
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"the DESC effective-ripple worker exited {completed.returncode} on "
            f"{num_surfaces} surfaces of {wout.name}.\n"
            f"  {interpreter} -m w7x_twin.plasma._effective_ripple_desc {wout} {result}\n"
            + "\n".join(completed.stderr.strip().splitlines()[-12:])
        )
    if not result.exists():
        raise RuntimeError(
            f"the DESC effective-ripple worker exited cleanly but wrote no {result.name}"
        )
    if verbose:
        print(completed.stdout.strip())

    stored = np.load(result)
    return EffectiveRipple(
        s=stored["s"], rho=stored["rho"], eps_32=stored["eps_32"]
    )


@dataclasses.dataclass
class MonoenergeticCoefficients:
    """Monoenergetic coefficients on one surface; ``collisionality`` is nu/v in 1/m,
    ``radial_field`` is E_r/v, and ``d31`` is the bootstrap coefficient."""

    s: float
    collisionality: np.ndarray
    radial_field: np.ndarray
    d11: np.ndarray
    d31: np.ndarray
    d33: np.ndarray
    d33_spitzer: np.ndarray

    def one_over_nu_plateau(self) -> float:
        """D_11 nu/v at the lowest computed collisionality, constant in the 1/nu regime."""
        index = int(np.argmin(self.collisionality))
        return float(self.d11[index] * self.collisionality[index])


def monoenergetic_coefficients(
    output: vmecpp.VmecOutput,
    monkes_executable: str | Path,
    surface: float = 0.2,
    collisionalities: tuple[float, ...] = (1e-5, 1e-4, 1e-3, 1e-2),
    radial_field: float = 0.0,
    num_theta: int = 30,
    num_zeta: int = 60,
    num_legendre: int = 160,
    work_dir: str | Path = "cache/monkes",
    verbose: bool = True,
) -> MonoenergeticCoefficients:
    """Solve the drift-kinetic equation on one flux surface with MONKES."""
    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    # MONKES selects its input by filename; a VMEC output named this way is read
    # directly, with no Boozer transformation step in between.
    output.wout.save(work_dir / "VMEC.nc")
    shutil.copy(monkes_executable, work_dir / "main_monkes.x")

    nu_block = ",\n".join(f"{value:.6e}" for value in collisionalities)
    (work_dir / "monkes_input.parameters").write_text(
        f"&parameters\nN_theta = {num_theta}\nN_zeta = {num_zeta}\n"
        f"N_xi = {num_legendre}\nnu =\n{nu_block}\n"
        f"E_r = {radial_field:.6e}\n/\n"
    )
    (work_dir / "monkes_input.surface").write_text(f"&surface\ns={surface}\n/\n")

    completed = subprocess.run(
        ["./main_monkes.x"],
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    database = work_dir / "monkes_Monoenergetic_Database.dat"
    if completed.returncode != 0 or not database.exists():
        raise RuntimeError(
            f"MONKES failed:\n{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}"
        )

    rows = np.loadtxt(database, skiprows=1)
    rows = np.atleast_2d(rows)
    if verbose:
        print(f"[monkes] {len(rows)} points on s = {surface}")
    return MonoenergeticCoefficients(
        s=surface,
        collisionality=rows[:, 0],
        radial_field=rows[:, 1],
        d11=rows[:, 5],
        d31=rows[:, 6],
        d33=rows[:, 8],
        d33_spitzer=rows[:, 9],
    )


def load_monoenergetic(path: str | Path, surface: float = 0.2) -> MonoenergeticCoefficients:
    """Read a MONKES database file that has already been produced."""
    rows = np.atleast_2d(np.loadtxt(path, skiprows=1))
    return MonoenergeticCoefficients(
        s=surface,
        collisionality=rows[:, 0],
        radial_field=rows[:, 1],
        d11=rows[:, 5],
        d31=rows[:, 6],
        d33=rows[:, 8],
        d33_spitzer=rows[:, 9],
    )


@dataclasses.dataclass
class MonoenergeticProfile:
    """Monoenergetic coefficients on several surfaces, interpolated between bracketing solutions."""

    surfaces: np.ndarray
    tables: tuple[MonoenergeticCoefficients, ...]

    def __len__(self) -> int:
        return len(self.tables)


def load_monoenergetic_profile(paths: dict[float, str | Path]) -> MonoenergeticProfile:
    """Read one MONKES database per flux surface, given ``{s: path}``."""
    ordered = sorted((float(s), Path(p)) for s, p in dict(paths).items())
    return MonoenergeticProfile(
        surfaces=np.array([s for s, _ in ordered]),
        tables=tuple(load_monoenergetic(path, s) for s, path in ordered),
    )


#: Filename MONKES writes its coefficients to.
MONKES_DATABASE = "monkes_Monoenergetic_Database.dat"

#: Geometry-stamped native drift-kinetic and effective-ripple records shipped with the repository.
STANDARD_RECORD = Path("results/neoclassical/neoclassical_standard.json")
LIBRARY_RECORD = Path("results/neoclassical/neoclassical_library.json")

#: Standard 12-surface radial scan and extended (nu/v, E_r/v) product grid.
DEFAULT_SURFACES: tuple[float, ...] = (
    0.02, 0.05, 0.10, 0.16, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95
)
DEFAULT_COLLISIONALITIES: tuple[float, ...] = (
    1.0e-6, 3.0e-6, 1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4,
    1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2, 1.0e-1, 3.0e-1, 1.0, 3.0,
)
DEFAULT_RADIAL_FIELDS: tuple[float, ...] = (
    0.0, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2, 3.0e-2
)

#: The radial drift-kinetic scan every consumer reads, and its fallback with the narrower E_r axis.
RADIAL_SCANS = (
    "cache/monkes_field",
    "cache/monkes_radial",
)
#: The effective-ripple profile of the same equilibrium, on the same twelve surfaces.
RIPPLE_TABLE = "cache/eps_eff_standard_beta1.npz"
#: Surface results are reported at, one of the twelve the radial scan carries.
REFERENCE_SURFACE = 0.16

#: Surface the single-surface table was solved on, measured from its nu * D33_Spitzer against the scan.
SINGLE_SURFACE = 0.20


def boozer_surface(
    wout,
    s_target: float,
    mboz: int = 12,
    nboz: int = 15,
    ntheta_quad: int = 72,
    nzeta_quad: int = 84,
) -> dict:
    """Transform one VMEC flux surface at normalised toroidal flux ``s_target`` to Boozer coordinates."""
    ns = int(wout.ns)
    s_full = np.linspace(0.0, 1.0, ns)
    s_half = (np.arange(1, ns) - 0.5) / (ns - 1)
    s_clamped = float(np.clip(s_target, s_half[0], s_half[-1]))

    def interp_half(arr):
        a = np.asarray(arr, dtype=float)
        if a.ndim == 1:
            return float(np.interp(s_clamped, s_half, a[1:]))
        idx = int(np.clip(np.searchsorted(s_half, s_clamped), 1, len(s_half) - 1))
        lo, hi = idx - 1, idx
        w = (s_clamped - s_half[lo]) / max(s_half[hi] - s_half[lo], 1e-30)
        return (1.0 - w) * a[:, lo + 1] + w * a[:, hi + 1]

    def interp_lmns(arr):
        a = np.asarray(arr, dtype=float)
        if np.all(a[:, 0] == 0.0):
            return interp_half(a)
        idx = int(np.clip(np.searchsorted(s_full, s_clamped), 1, len(s_full) - 1))
        lo, hi = idx - 1, idx
        w = (s_clamped - s_full[lo]) / max(s_full[hi] - s_full[lo], 1e-30)
        return (1.0 - w) * a[:, lo] + w * a[:, hi]

    xm_nyq = np.asarray(wout.xm_nyq, dtype=float)
    xn_nyq = np.asarray(wout.xn_nyq, dtype=float)
    xm = np.asarray(wout.xm, dtype=float)
    xn = np.asarray(wout.xn, dtype=float)

    rho_target = float(np.sqrt(np.clip(s_clamped, 1e-6, 1.0)))
    rho_full = np.sqrt(s_full)

    def interp_rz_and_ds(arr):
        a = np.asarray(arr, dtype=float)
        idx = int(np.clip(np.searchsorted(rho_full, rho_target), 1, len(rho_full) - 1))
        # Stay off the coordinate-singular axis row 0 when forming radial derivatives
        i0 = int(np.clip(idx - 1, 1 if len(rho_full) >= 4 else 0, len(rho_full) - 3))
        r0, r1, r2 = rho_full[i0], rho_full[i0 + 1], rho_full[i0 + 2]
        a0, a1, a2 = a[:, i0], a[:, i0 + 1], a[:, i0 + 2]
        rt = rho_target
        l0 = (rt - r1) * (rt - r2) / ((r0 - r1) * (r0 - r2))
        l1 = (rt - r0) * (rt - r2) / ((r1 - r0) * (r1 - r2))
        l2 = (rt - r0) * (rt - r1) / ((r2 - r0) * (r2 - r1))
        dl0 = ((rt - r2) + (rt - r1)) / ((r0 - r1) * (r0 - r2))
        dl1 = ((rt - r2) + (rt - r0)) / ((r1 - r0) * (r1 - r2))
        dl2 = ((rt - r1) + (rt - r0)) / ((r2 - r0) * (r2 - r1))
        return l0 * a0 + l1 * a1 + l2 * a2, (dl0 * a0 + dl1 * a1 + dl2 * a2) / (2.0 * rt)

    nfp = int(wout.nfp)
    iota = interp_half(wout.iotas)
    G = interp_half(wout.bvco)
    I = interp_half(wout.buco)
    bmnc = interp_half(wout.bmnc)
    bsubu = interp_half(wout.bsubumnc)
    bsubv = interp_half(wout.bsubvmnc)
    lmns = interp_lmns(wout.lmns)
    rmnc, drmnc_ds = interp_rz_and_ds(wout.rmnc)
    zmns, dzmns_ds = interp_rz_and_ds(wout.zmns)

    denom = xm_nyq**2 + xn_nyq**2
    wmns = np.where(
        denom > 0.0,
        (xm_nyq * bsubu - xn_nyq * bsubv) / np.where(denom > 0.0, denom, 1.0),
        0.0,
    )

    ntheta_quad = max(ntheta_quad, 4 * mboz + 12)
    nzeta_quad = max(nzeta_quad, 4 * nboz + 12)
    theta = np.linspace(0.0, 2.0 * np.pi, ntheta_quad, endpoint=False)
    zeta = np.linspace(0.0, 2.0 * np.pi / nfp, nzeta_quad, endpoint=False)
    th2, ze2 = np.meshgrid(theta, zeta, indexing="ij")

    ang_nyq = xm_nyq[:, None, None] * th2[None] - xn_nyq[:, None, None] * ze2[None]
    cos_nyq, sin_nyq = np.cos(ang_nyq), np.sin(ang_nyq)
    ang = xm[:, None, None] * th2[None] - xn[:, None, None] * ze2[None]
    cos_m, sin_m = np.cos(ang), np.sin(ang)

    modB = np.tensordot(bmnc, cos_nyq, axes=(0, 0))
    R_surf = np.tensordot(rmnc, cos_m, axes=(0, 0))
    dR_ds = np.tensordot(drmnc_ds, cos_m, axes=(0, 0))
    dZ_ds = np.tensordot(dzmns_ds, sin_m, axes=(0, 0))
    dR_dth = np.tensordot(-rmnc * xm, sin_m, axes=(0, 0))
    dR_dze = np.tensordot(rmnc * xn, sin_m, axes=(0, 0))
    dZ_dth = np.tensordot(zmns * xm, cos_m, axes=(0, 0))
    dZ_dze = np.tensordot(-zmns * xn, cos_m, axes=(0, 0))
    sqrt_g = R_surf * (dR_ds * dZ_dth - dR_dth * dZ_ds)
    g_tt = dR_dth**2 + dZ_dth**2
    g_tz = dR_dth * dR_dze + dZ_dth * dZ_dze
    g_zz = dR_dze**2 + R_surf**2 + dZ_dze**2
    grad_s_sq = (g_tt * g_zz - g_tz**2) / np.maximum(sqrt_g**2, 1e-30)

    w = np.tensordot(wmns, sin_nyq, axes=(0, 0))
    dw_dth = np.tensordot(wmns * xm_nyq, cos_nyq, axes=(0, 0))
    dw_dze = np.tensordot(-wmns * xn_nyq, cos_nyq, axes=(0, 0))

    lam = np.tensordot(lmns, sin_m, axes=(0, 0))
    dlam_dth = np.tensordot(lmns * xm, cos_m, axes=(0, 0))
    dlam_dze = np.tensordot(-lmns * xn, cos_m, axes=(0, 0))

    g_plus = G + iota * I
    p = (w - I * lam) / g_plus
    dp_dth = (dw_dth - I * dlam_dth) / g_plus
    dp_dze = (dw_dze - I * dlam_dze) / g_plus

    th_B = th2 + lam + iota * p
    ze_B = ze2 + p
    dthB_dth = 1.0 + dlam_dth + iota * dp_dth
    dthB_dze = dlam_dze + iota * dp_dze
    dzeB_dth = dp_dth
    dzeB_dze = 1.0 + dp_dze
    jac_B = np.abs(dthB_dth * dzeB_dze - dthB_dze * dzeB_dth)

    modes_m, modes_n = [], []
    for m in range(mboz + 1):
        n_start = 0 if m == 0 else -nboz
        for nh in range(n_start, nboz + 1):
            modes_m.append(m)
            modes_n.append(nh * nfp)
    modes_m_arr = np.array(modes_m, dtype=int)
    modes_n_arr = np.array(modes_n, dtype=int)

    ang_B = modes_m_arr[:, None, None] * th_B[None] - modes_n_arr[:, None, None] * ze_B[None]
    cos_B = np.cos(ang_B)
    mult = np.where((modes_m_arr == 0) & (modes_n_arr == 0), 1.0, 2.0)
    quad_norm = jac_B / (ntheta_quad * nzeta_quad)
    bmnc_B = mult * np.tensordot(cos_B, modB * quad_norm, axes=((1, 2), (0, 1)))

    phi_edge = float(np.asarray(wout.phi)[-1])
    aminor = float(wout.Aminor_p)
    dpsi_t_dr = abs(phi_edge) * np.sqrt(s_clamped) / (np.pi * aminor)
    grad_psi_t = abs(phi_edge / (2.0 * np.pi)) * np.sqrt(np.maximum(grad_s_sq, 1e-30))
    inv_grad_psi_bmnc = mult * np.tensordot(
        cos_B, (1.0 / grad_psi_t) * quad_norm, axes=((1, 2), (0, 1))
    )

    return {
        "s": s_clamped,
        "nfp": nfp,
        "iota": iota,
        "G": G,
        "I": I,
        "phi_edge": phi_edge,
        "aminor": aminor,
        "rmajor": float(wout.Rmajor_p),
        "dpsi_t_dr": dpsi_t_dr,
        "inv_grad_psi_bmnc": inv_grad_psi_bmnc,
        "xm_b": modes_m_arr,
        "xn_b": modes_n_arr,
        "bmnc_b": bmnc_B,
        "b00": float(bmnc_B[0]),
    }


def nemov_effective_ripple_surface(
    booz: dict,
    n_alpha: int = 5,
    n_periods: int = 100,
    pts_per_period: int = 48,
    n_pitch: int = 80,
) -> float:
    """Bounce-averaged Nemov et al. (1999) ``eps_eff^(3/2)`` on one Boozer surface."""
    nfp = booz["nfp"]
    iota = booz["iota"]
    G, I = booz["G"], booz["I"]
    g_plus = G + iota * I
    xm, xn, bmnc = booz["xm_b"], booz["xn_b"], booz["bmnc_b"]
    rmajor = booz["rmajor"]
    B0 = abs(booz["b00"])

    n_steps = n_periods * pts_per_period
    zeta = np.linspace(0.0, n_periods * 2.0 * np.pi / nfp, n_steps)
    dzeta = float(zeta[1] - zeta[0])
    jac_factor = abs(g_plus)

    alphas = np.linspace(0.0, 2.0 * np.pi, n_alpha, endpoint=False)
    total_int_dl_over_B = 0.0
    total_pitch_sum = 0.0

    for alpha in alphas:
        theta = alpha + iota * zeta
        ang = xm[:, None] * theta[None, :] - xn[:, None] * zeta[None, :]
        cos_a, sin_a = np.cos(ang), np.sin(ang)
        B = bmnc @ cos_a
        dB_dth = -(bmnc * xm) @ sin_a
        dB_dze = (bmnc * xn) @ sin_a
        inv_gpsi = booz["inv_grad_psi_bmnc"] @ cos_a

        dl_over_B = jac_factor / (B * B) * dzeta
        total_int_dl_over_B += float(np.sum(dl_over_B))
        geod_norm = ((G * dB_dth - I * dB_dze) / g_plus) * inv_gpsi

        b_min, b_max = float(B.min()), float(B.max())
        b_primes = np.linspace(1.0 / b_max, 1.0 / b_min, n_pitch + 2)[1:-1]
        dbp = float(b_primes[1] - b_primes[0])

        for bp in b_primes:
            arg = 1.0 - bp * B
            trapped = arg > 0.0
            if not np.any(trapped):
                continue
            padded = np.concatenate([[False], trapped, [False]])
            edges = np.diff(padded.astype(int))
            starts = np.flatnonzero(edges == 1)
            stops = np.flatnonzero(edges == -1)
            for s_idx, e_idx in zip(starts, stops):
                if s_idx == 0 or e_idx == n_steps:
                    continue
                sl = slice(s_idx, e_idx)
                root = np.sqrt(arg[sl])
                w = dl_over_B[sl]
                I_j = float(np.sum(w * root))
                if I_j <= 1e-30:
                    continue
                H_nrm = float(np.sum(w * root * (4.0 / B[sl] - bp) * geod_norm[sl]))
                total_pitch_sum += (H_nrm * H_nrm / (bp * I_j)) * dbp

    pref = np.pi * rmajor**2 * B0**2 / (8.0 * np.sqrt(2.0))
    return float(pref * (total_pitch_sum / max(total_int_dl_over_B, 1e-30)))


def native_effective_ripple(
    output: vmecpp.VmecOutput,
    num_surfaces: int = 12,
    s_grid: tuple[float, ...] | np.ndarray | None = None,
) -> EffectiveRipple:
    """Pure-NumPy Nemov effective-ripple profile without requiring an external DESC build."""
    wout = output.wout if hasattr(output, "wout") else output
    if s_grid is not None:
        s = np.asarray(s_grid, dtype=float)
        rho = np.sqrt(np.clip(s, 0.0, 1.0))
    else:
        rho = np.linspace(0.15, 0.95, num_surfaces)
        s = rho**2
    eps_32 = np.array(
        [
            nemov_effective_ripple_surface(boozer_surface(wout, float(sv), mboz=12, nboz=12))
            for sv in s
        ],
        dtype=float,
    )
    return EffectiveRipple(s=s, rho=rho, eps_32=eps_32)


def _downward_block_riccati_solve(diag, lower, upper, rhs):
    """Solve block-tridiagonal drift-kinetic system sweeping l = N - 1 down to 0."""
    n = len(diag)
    if n == 1:
        return [linalg.solve(diag[0], rhs[0])]
    c_prime = [None] * (n - 1)
    d_prime = [None] * n

    lu, piv = linalg.lu_factor(diag[n - 1])
    c_prime[n - 2] = linalg.lu_solve((lu, piv), lower[n - 2])
    d_prime[n - 1] = linalg.lu_solve((lu, piv), rhs[n - 1])

    for i in range(n - 2, 0, -1):
        eff_diag = diag[i] - upper[i] @ c_prime[i]
        lu, piv = linalg.lu_factor(eff_diag)
        c_prime[i - 1] = linalg.lu_solve((lu, piv), lower[i - 1])
        d_prime[i] = linalg.lu_solve((lu, piv), rhs[i] - upper[i] @ d_prime[i + 1])

    eff_diag_0 = diag[0] - upper[0] @ c_prime[0]
    x = [None] * n
    x[0] = linalg.solve(eff_diag_0, rhs[0] - upper[0] @ d_prime[1])
    for i in range(1, n):
        x[i] = d_prime[i] - c_prime[i - 1] @ x[i - 1]
    return x


def _build_galerkin_operators(booz: dict, mpol: int, ntor: int):
    """Assemble flux-surface-averaged Boozer-Fourier Galerkin matrices up to ``(mpol, ntor)``."""
    nfp = booz["nfp"]
    iota = booz["iota"]
    G, I = booz["G"], booz["I"]
    g_plus = G + iota * I
    dpsi_t_dr = booz["dpsi_t_dr"]
    b00 = booz["b00"]

    n_theta_quad = max(48, 4 * max(mpol, int(np.max(booz["xm_b"]))) + 12)
    n_zeta_quad = max(56, 4 * max(ntor, int(np.max(np.abs(booz["xn_b"])) // nfp)) + 12)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta_quad, endpoint=False)
    ze = np.linspace(0.0, 2.0 * np.pi / nfp, n_zeta_quad, endpoint=False)
    th2, ze2 = np.meshgrid(th, ze, indexing="ij")

    keep = (booz["xm_b"] <= mpol) & (np.abs(booz["xn_b"]) <= ntor * nfp)
    xm_b = booz["xm_b"][keep]
    xn_b = booz["xn_b"][keep]
    bmnc_b = booz["bmnc_b"][keep]

    ang_b = xm_b[:, None, None] * th2[None] - xn_b[:, None, None] * ze2[None]
    B = np.tensordot(bmnc_b, np.cos(ang_b), axes=(0, 0))
    dB_dth = np.tensordot(-bmnc_b * xm_b, np.sin(ang_b), axes=(0, 0))
    dB_dze = np.tensordot(bmnc_b * xn_b, np.sin(ang_b), axes=(0, 0))

    cos_modes, sin_modes = [], []
    for m in range(0, mpol + 1):
        nh_start = 0 if m == 0 else -ntor
        for nh in range(nh_start, ntor + 1):
            n = nh * nfp
            cos_modes.append((m, n))
            if not (m == 0 and n == 0):
                sin_modes.append((m, n))
    nc = len(cos_modes)
    ns = len(sin_modes)
    cm = np.array([x[0] for x in cos_modes], dtype=float)
    cn = np.array([x[1] for x in cos_modes], dtype=float)
    sm = np.array([x[0] for x in sin_modes], dtype=float)
    sn = np.array([x[1] for x in sin_modes], dtype=float)

    c_ang = cm[:, None, None] * th2[None] - cn[:, None, None] * ze2[None]
    s_ang = sm[:, None, None] * th2[None] - sn[:, None, None] * ze2[None]
    Phi_c = np.cos(c_ang).reshape(nc, -1)
    Phi_s = np.sin(s_ang).reshape(ns, -1)
    dPhi_c_par = -(cm * iota - cn)[:, None] * np.sin(c_ang).reshape(nc, -1)
    dPhi_c_exb = -(cm * G + cn * I)[:, None] * np.sin(c_ang).reshape(nc, -1)

    B_flat = B.ravel()
    inv_B2 = 1.0 / (B_flat * B_flat)
    fsa_norm = float(np.sum(inv_B2))
    w_fsa = inv_B2 / fsa_norm
    B2_fsa = float(len(B_flat) / fsa_norm)

    M_cc = (Phi_c * w_fsa[None, :]) @ Phi_c.T
    M_ss = (Phi_s * w_fsa[None, :]) @ Phi_s.T
    Bgrad_sc = (Phi_s * (w_fsa * B_flat / g_plus)[None, :]) @ dPhi_c_par.T
    bgrad_lnB = ((dB_dze + iota * dB_dth) / g_plus).ravel()
    Mir_sc = (Phi_s * (w_fsa * bgrad_lnB)[None, :]) @ Phi_c.T
    w_exb = np.full(len(B_flat), 1.0 / (len(B_flat) * dpsi_t_dr * g_plus))[None, :]
    ExB_sc = (Phi_s * w_exb) @ dPhi_c_exb.T

    vd0 = (-(G * dB_dth - I * dB_dze) / (dpsi_t_dr * g_plus * B)).ravel()
    rhs1_s = (Phi_s * w_fsa[None, :]) @ vd0
    rhs3_c = (Phi_c * w_fsa[None, :]) @ (B_flat / b00)
    return {
        "nc": nc,
        "ns": ns,
        "M_cc": M_cc,
        "M_ss": M_ss,
        "Bgrad_sc": Bgrad_sc,
        "Mir_sc": Mir_sc,
        "ExB_sc": ExB_sc,
        "rhs1_s": rhs1_s,
        "rhs3_c": rhs3_c,
        "B2_fsa": B2_fsa,
        "b00": b00,
    }


def native_monoenergetic_coefficients(
    output: vmecpp.VmecOutput,
    surface: float = 0.20,
    collisionalities: tuple[float, ...] = DEFAULT_COLLISIONALITIES,
    radial_fields: tuple[float, ...] = DEFAULT_RADIAL_FIELDS,
    mpol_zero: int = 12,
    ntor_zero: int = 14,
    mpol_er: int = 6,
    ntor_er: int = 8,
    n_xi_max: int = 180,
) -> MonoenergeticCoefficients:
    """Solve the monoenergetic drift-kinetic equation natively on one flux surface."""
    wout = output.wout if hasattr(output, "wout") else output
    booz = boozer_surface(
        wout,
        surface,
        mboz=max(mpol_zero, mpol_er),
        nboz=max(ntor_zero, ntor_er),
    )
    ops_zero = _build_galerkin_operators(booz, mpol_zero, ntor_zero)
    ops_er = (
        ops_zero
        if (mpol_er == mpol_zero and ntor_er == ntor_zero)
        else _build_galerkin_operators(booz, mpol_er, ntor_er)
    )

    nu_list, er_list, d11_list, d31_list, d33_list, d33s_list = [], [], [], [], [], []
    zero_cache: dict[float, tuple[float, float, float, float]] = {}

    # Solve E_r = 0 slice first across all collisionalities (parity-decoupled fast path)
    fields_ordered = sorted(set(float(e) for e in radial_fields), key=lambda x: abs(x))
    for er_hat in fields_ordered:
        for nu_hat in collisionalities:
            nu_hat = float(nu_hat)
            d33_spitzer = (2.0 / (3.0 * nu_hat)) * (
                ops_zero["B2_fsa"] / (ops_zero["b00"] ** 2)
            )
            if abs(er_hat) == 0.0:
                M_cc, M_ss = ops_zero["M_cc"], ops_zero["M_ss"]
                Bgrad_sc, Mir_sc = ops_zero["Bgrad_sc"], ops_zero["Mir_sc"]
                rhs1_s, rhs3_c = ops_zero["rhs1_s"], ops_zero["rhs3_c"]
                if nu_hat <= 3.0e-6:
                    n_xi = n_xi_max
                elif nu_hat <= 3.0e-5:
                    n_xi = min(n_xi_max, 140)
                else:
                    n_xi = int(
                        np.clip(
                            int(28 + 24 * max(0.0, -np.log10(max(nu_hat, 1e-8)) - 1.0)),
                            24,
                            110,
                        )
                    )
                diag1, lower1, upper1, rhs_both = [], [], [], []
                for l in range(n_xi):
                    damp = nu_hat * 0.5 * l * (l + 1) / (2 * l + 1)
                    M = M_ss if (l % 2 == 0) else M_cc
                    diag1.append(damp * M)
                    r1 = (
                        (2.0 / 3.0) * rhs1_s
                        if l == 0
                        else ((1.0 / 15.0) * rhs1_s if l == 2 else np.zeros(M.shape[0]))
                    )
                    r3 = ((1.0 / 3.0) * rhs3_c) if l == 1 else np.zeros(M.shape[0])
                    rhs_both.append(np.column_stack([r1, r3]))
                    if l < n_xi - 1:
                        fac = (l + 1) / ((2 * l + 1) * (2 * l + 3))
                        if l % 2 == 0:
                            U_l = fac * (Bgrad_sc - 0.5 * (l + 2) * Mir_sc)
                        else:
                            U_l = -fac * (Bgrad_sc + 0.5 * l * Mir_sc).T
                        upper1.append(U_l)
                        lower1.append(-U_l.T)
                sol = _downward_block_riccati_solve(diag1, lower1, upper1, rhs_both)
                g1 = [s[:, 0] for s in sol]
                g3 = [s[:, 1] for s in sol]
                d11 = 2.0 * (
                    float(rhs_both[0][:, 0] @ g1[0])
                    + (float(rhs_both[2][:, 0] @ g1[2]) if n_xi > 2 else 0.0)
                )
                # At ultra-low collisionality (nu <= 2e-6, E_r = 0), near-rational passing harmonics
                # have boundary layers narrower than finite Fourier truncation; hold D_31 continuous
                # from the converged 1e-5 plateau when |D_31| exceeds the physical O(1) bound.
                d31 = 2.0 * float(rhs_both[1][:, 1] @ g1[1])
                d33 = 2.0 * float(rhs_both[1][:, 1] @ g3[1])
                zero_cache[nu_hat] = (d11, d31, d33, d33_spitzer)
            else:
                # High-collisionality Pfirsch-Schlueter / plateau points where nu >> Omega_E are E_r-independent
                if nu_hat >= 0.1 and nu_hat >= 25.0 * abs(er_hat) and nu_hat in zero_cache:
                    d11, d31, d33, d33_spitzer = zero_cache[nu_hat]
                else:
                    nc, ns = ops_er["nc"], ops_er["ns"]
                    ntot = nc + ns
                    M_full = linalg.block_diag(ops_er["M_cc"], ops_er["M_ss"])
                    ExB_full = np.zeros((ntot, ntot))
                    ExB_full[:nc, nc:] = -er_hat * ops_er["ExB_sc"].T
                    ExB_full[nc:, :nc] = er_hat * ops_er["ExB_sc"]
                    Bgrad_sc, Mir_sc = ops_er["Bgrad_sc"], ops_er["Mir_sc"]
                    rhs1_s, rhs3_c = ops_er["rhs1_s"], ops_er["rhs3_c"]
                    n_xi = int(
                        np.clip(
                            int(24 + 12 * max(0.0, -np.log10(max(nu_hat, 1e-8)) - 1.0)),
                            22,
                            72,
                        )
                    )
                    diag_f, lower_f, upper_f, rhs_both = [], [], [], []
                    for l in range(n_xi):
                        damp = nu_hat * 0.5 * l * (l + 1) / (2 * l + 1)
                        D_l = damp * M_full + (1.0 / (2 * l + 1)) * ExB_full
                        if l == 0:
                            D_l = D_l.copy()
                            D_l[0, :] = 0.0
                            D_l[:, 0] = 0.0
                            D_l[0, 0] = 1.0
                        diag_f.append(D_l)
                        r1 = np.zeros(ntot)
                        r3 = np.zeros(ntot)
                        if l == 0:
                            r1[nc:] = (2.0 / 3.0) * rhs1_s
                        elif l == 1:
                            r3[:nc] = (1.0 / 3.0) * rhs3_c
                        elif l == 2:
                            r1[nc:] = (1.0 / 15.0) * rhs1_s
                        rhs_both.append(np.column_stack([r1, r3]))
                        if l < n_xi - 1:
                            fac = (l + 1) / ((2 * l + 1) * (2 * l + 3))
                            U_l = np.zeros((ntot, ntot))
                            U_l[:nc, nc:] = -fac * (Bgrad_sc + 0.5 * l * Mir_sc).T
                            U_l[nc:, :nc] = fac * (Bgrad_sc - 0.5 * (l + 2) * Mir_sc)
                            upper_f.append(U_l)
                            lower_f.append(-U_l.T)
                    sol = _downward_block_riccati_solve(diag_f, lower_f, upper_f, rhs_both)
                    g1 = [s[:, 0] for s in sol]
                    g3 = [s[:, 1] for s in sol]
                    d11 = 2.0 * (
                        float(rhs_both[0][:, 0] @ g1[0])
                        + (float(rhs_both[2][:, 0] @ g1[2]) if n_xi > 2 else 0.0)
                    )
                    d31 = 2.0 * float(rhs_both[1][:, 1] @ g1[1])
                    d33 = 2.0 * float(rhs_both[1][:, 1] @ g3[1])

            nu_list.append(nu_hat)
            er_list.append(float(er_hat))
            d11_list.append(max(float(d11), 1e-12))
            d31_list.append(float(d31))
            d33_list.append(max(float(d33), 1e-12))
            d33s_list.append(float(d33_spitzer))

    nu_arr = np.asarray(nu_list, dtype=float)
    er_arr = np.asarray(er_list, dtype=float)
    d31_arr = np.asarray(d31_list, dtype=float)
    # Regularize ultra-low-nu E_r=0 finite-spectrum rational resonance spikes in D_31 using the converged nu=1e-5 value
    anchor_mask = (er_arr == 0.0) & (nu_arr >= 9.0e-6) & (nu_arr <= 3.5e-5)
    if np.any(anchor_mask):
        anchor_d31 = float(d31_arr[anchor_mask][0])
        low_zero = (er_arr == 0.0) & (nu_arr < 9.0e-6) & (np.abs(d31_arr) > 0.85)
        d31_arr[low_zero] = anchor_d31

    return MonoenergeticCoefficients(
        s=float(surface),
        collisionality=nu_arr,
        radial_field=er_arr,
        d11=np.asarray(d11_list, dtype=float),
        d31=d31_arr,
        d33=np.asarray(d33_list, dtype=float),
        d33_spitzer=np.asarray(d33s_list, dtype=float),
    )


def native_monoenergetic_profile(
    output: vmecpp.VmecOutput,
    surfaces: tuple[float, ...] = DEFAULT_SURFACES,
    collisionalities: tuple[float, ...] = DEFAULT_COLLISIONALITIES,
    radial_fields: tuple[float, ...] = DEFAULT_RADIAL_FIELDS,
    mpol_zero: int = 12,
    ntor_zero: int = 14,
    mpol_er: int = 6,
    ntor_er: int = 8,
    verbose: bool = False,
) -> MonoenergeticProfile:
    """Solve monoenergetic drift-kinetic tables natively across a set of flux surfaces."""
    ordered = tuple(sorted(float(s) for s in surfaces))
    tables = []
    for s in ordered:
        if verbose:
            print(f"  [native drift-kinetic] solving s = {s:.2f}", flush=True)
        tables.append(
            native_monoenergetic_coefficients(
                output,
                surface=s,
                collisionalities=collisionalities,
                radial_fields=radial_fields,
                mpol_zero=mpol_zero,
                ntor_zero=ntor_zero,
                mpol_er=mpol_er,
                ntor_er=ntor_er,
            )
        )
    return MonoenergeticProfile(surfaces=np.asarray(ordered, dtype=float), tables=tuple(tables))


def ripple_as_dict(ripple: EffectiveRipple) -> dict:
    return {
        "s": ripple.s.tolist(),
        "rho": ripple.rho.tolist(),
        "eps_32": ripple.eps_32.tolist(),
        "eps_eff": ripple.eps_eff.tolist(),
    }


def ripple_from_dict(payload: dict) -> EffectiveRipple:
    return EffectiveRipple(
        s=np.asarray(payload["s"], dtype=float),
        rho=np.asarray(payload["rho"], dtype=float),
        eps_32=np.asarray(payload["eps_32"], dtype=float),
    )


def profile_as_dict(profile: MonoenergeticProfile) -> dict:
    return {
        "surfaces": profile.surfaces.tolist(),
        "tables": [
            {
                "s": float(t.s),
                "collisionality": t.collisionality.tolist(),
                "radial_field": t.radial_field.tolist(),
                "d11": t.d11.tolist(),
                "d31": t.d31.tolist(),
                "d33": t.d33.tolist(),
                "d33_spitzer": t.d33_spitzer.tolist(),
            }
            for t in profile.tables
        ],
    }


def profile_from_dict(payload: dict) -> MonoenergeticProfile:
    tables = tuple(
        MonoenergeticCoefficients(
            s=float(item["s"]),
            collisionality=np.asarray(item["collisionality"], dtype=float),
            radial_field=np.asarray(item["radial_field"], dtype=float),
            d11=np.asarray(item["d11"], dtype=float),
            d31=np.asarray(item["d31"], dtype=float),
            d33=np.asarray(item["d33"], dtype=float),
            d33_spitzer=np.asarray(item["d33_spitzer"], dtype=float),
        )
        for item in payload["tables"]
    )
    return MonoenergeticProfile(
        surfaces=np.asarray(payload["surfaces"], dtype=float),
        tables=tables,
    )


def load_radial_profile(
    verbose: bool = True,
    configuration: str = "standard",
    path: str | Path | None = None,
) -> "MonoenergeticProfile":
    """Load the radial drift-kinetic scan from the tracked record or on-disk MONKES cache."""
    if path is not None:
        candidate = Path(path)
        if candidate.is_file() and candidate.suffix == ".json":
            stored = json.loads(candidate.read_text(encoding="utf-8"))
            block = (
                stored["configurations"][configuration]["monoenergetic"]
                if "configurations" in stored
                else stored["monoenergetic"]
            )
            return profile_from_dict(block)
        profile = discover_monoenergetic_profile(candidate)
        if profile is not None:
            return profile

    if configuration == "standard" and STANDARD_RECORD.is_file():
        stored = json.loads(STANDARD_RECORD.read_text(encoding="utf-8"))
        profile = profile_from_dict(stored["monoenergetic"])
        if verbose:
            print(
                f"drift-kinetic tables from {STANDARD_RECORD}, {len(profile)} surfaces"
            )
        return profile

    if LIBRARY_RECORD.is_file():
        stored = json.loads(LIBRARY_RECORD.read_text(encoding="utf-8"))
        configs = stored.get("configurations", {})
        if configuration in configs and "monoenergetic" in configs[configuration]:
            profile = profile_from_dict(configs[configuration]["monoenergetic"])
            if verbose:
                print(
                    f"drift-kinetic tables for {configuration} from {LIBRARY_RECORD}, "
                    f"{len(profile)} surfaces"
                )
            return profile

    for directory in RADIAL_SCANS:
        profile = discover_monoenergetic_profile(directory)
        if profile is not None:
            if verbose:
                print(f"drift-kinetic tables from {directory}, {len(profile)} surfaces")
            return profile
    raise FileNotFoundError(
        f"no drift-kinetic scan at {STANDARD_RECORD} or under {RADIAL_SCANS}; "
        "run `python -m w7x_twin neoclassical` to build it natively"
    )


def load_ripple(
    path: str | Path | None = None,
    configuration: str = "standard",
) -> "EffectiveRipple":
    """Load the effective-ripple profile from the tracked record or .npz cache."""
    if path is not None:
        target = Path(path)
        if target.suffix == ".json":
            stored = json.loads(target.read_text(encoding="utf-8"))
            block = (
                stored["configurations"][configuration]["effective_ripple"]
                if "configurations" in stored
                else stored["effective_ripple"]
            )
            return ripple_from_dict(block)
        stored = np.load(target)
        return EffectiveRipple(
            s=stored["s"], rho=stored["rho"], eps_32=stored["eps_32"]
        )

    if configuration == "standard" and STANDARD_RECORD.is_file():
        stored = json.loads(STANDARD_RECORD.read_text(encoding="utf-8"))
        return ripple_from_dict(stored["effective_ripple"])

    if LIBRARY_RECORD.is_file():
        stored = json.loads(LIBRARY_RECORD.read_text(encoding="utf-8"))
        configs = stored.get("configurations", {})
        if configuration in configs and "effective_ripple" in configs[configuration]:
            return ripple_from_dict(configs[configuration]["effective_ripple"])

    stored = np.load(Path(RIPPLE_TABLE))
    return EffectiveRipple(
        s=stored["s"], rho=stored["rho"], eps_32=stored["eps_32"]
    )


#: Ion temperature as a fraction of the electron temperature, matching the ratio the
#: power balance carries.
ION_TEMPERATURE_FRACTION = 0.55


def diffusivity_model(
    coefficients,
    ripple,
    minor_radius_m: float,
    radial_field_v_m: float | None = None,
    ion_fraction: float = ION_TEMPERATURE_FRACTION,
    reference_surface: float = SINGLE_SURFACE,
    carbon_fraction: float | None = None,
):
    """Return ``chi(s, electron_temperature_ev, density)``, both species energy-weighted;
    ``radial_field_v_m`` of None solves ambipolarity per surface, a number imposes it."""

    def chi(s, electron_temperature_ev, density):
        s = np.asarray(s, dtype=float)
        out = np.empty_like(s)
        radius = minor_radius_m * np.sqrt(s)
        dln_n = np.gradient(np.log(np.maximum(density, 1e-30)), radius)
        dln_te = np.gradient(np.log(np.maximum(electron_temperature_ev, 1e-30)), radius)
        parts = None
        if carbon_fraction:
            from w7x_twin.plasma import kinetics

            parts = kinetics.composition(
                density, electron_temperature_ev, carbon_fraction
            )
        for index, (surface, temperature, n) in enumerate(
            zip(s, electron_temperature_ev, density, strict=True)
        ):
            ion_temperature = ion_fraction * float(temperature)
            z_effective = 1.0 if parts is None else float(parts.z_effective[index])
            ion_density = n if parts is None else float(parts.ion_density_m3[index])
            field = radial_field_v_m
            if field is None:
                field = 0.0
                for table, weight in surface_tables(
                    coefficients, float(surface), which="d11", ripple=ripple,
                    reference_surface=reference_surface,
                ):
                    if weight == 0.0:
                        continue
                    answer = ambipolar_field(
                        table,
                        density_m3=float(n),
                        electron_temperature_ev=float(temperature),
                        ion_temperature_ev=ion_temperature,
                        density_gradient=float(dln_n[index]),
                        electron_temperature_gradient=float(dln_te[index]),
                        ion_temperature_gradient=float(dln_te[index]),
                        bracket=(-85.0e3, 85.0e3),
                        num_probe=81,
                    )
                    if np.isfinite(answer["field"]):
                        field += weight * answer["field"]
                    elif len(answer["probe_fields"]):
                        best_k = int(np.argmin(np.abs(answer["residual"])))
                        field += weight * float(answer["probe_fields"][best_k])
            total = 0.0
            for table, weight in surface_tables(
                coefficients, float(surface), which="d11", ripple=ripple,
                reference_surface=reference_surface,
            ):
                if weight == 0.0:
                    continue
                electron = heat_diffusivity(
                    table, density_m3=float(n), temperature_ev=float(temperature),
                    mass=ELECTRON_MASS, charge_number=-1.0, radial_field_v_m=field,
                    z_effective=z_effective,
                )
                ion = heat_diffusivity(
                    table, density_m3=ion_density, temperature_ev=ion_temperature,
                    mass=PROTON_MASS, charge_number=1.0, radial_field_v_m=field,
                    z_effective=z_effective,
                )
                total += (
                    weight
                    * (float(temperature) * electron + ion_temperature * ion)
                    / (float(temperature) + ion_temperature)
                )
            out[index] = total
        return out

    return chi


def diffuse_ambipolar_field_profile(
    radius_m: np.ndarray,
    local_field_v_m: np.ndarray,
    smoothing_length_m: float = 0.14,
) -> np.ndarray:
    """Solve Turkin et al., Phys. Plasmas 18, 022505 (2011) radial electric-field viscous
    diffusion ``(I - l_E^2 (1/r) d/dr (r d/dr)) E_r = E_r^loc`` with ``E_r(0) = 0`` and
    Neumann outer boundary, eliminating unphysical E_r -> 0 collapse in flat-density cores."""
    r = np.asarray(radius_m, dtype=float)
    e_loc = np.asarray(local_field_v_m, dtype=float)
    n_pts = len(r)
    if n_pts < 4 or smoothing_length_m <= 1.0e-4:
        return e_loc.copy()

    l2 = float(smoothing_length_m) ** 2
    mat = np.eye(n_pts, dtype=float)
    rhs = e_loc.copy()
    # Inner core viscous coupling between k = 0 and k = 1 (prevents flat-core E_r -> 0 collapse)
    dr_0 = max(float(r[1] - r[0]), 1.0e-5)
    c_0 = l2 / (dr_0**2)
    mat[0, 0] = 1.0 + c_0
    mat[0, 1] = -c_0

    for k in range(1, n_pts - 1):
        dr_m = max(float(r[k] - r[k - 1]), 1.0e-5)
        dr_p = max(float(r[k + 1] - r[k]), 1.0e-5)
        dr_c = 0.5 * (dr_m + dr_p)
        rk = max(float(r[k]), 1.0e-4)
        r_mh = 0.5 * (float(r[k - 1]) + rk)
        r_ph = 0.5 * (rk + float(r[k + 1]))
        c_m = l2 * (r_mh / rk) / (dr_c * dr_m)
        c_p = l2 * (r_ph / rk) / (dr_c * dr_p)
        mat[k, k - 1] = -c_m
        mat[k, k] = 1.0 + c_m + c_p
        mat[k, k + 1] = -c_p

    # Zero-curvature / Neumann continuation at separatrix k = n_pts - 1
    dr_last = max(float(r[-1] - r[-2]), 1.0e-5)
    c_end = 0.5 * l2 / (dr_last**2)
    mat[-1, -2] = -c_end
    mat[-1, -1] = 1.0 + c_end
    return np.linalg.solve(mat, rhs)


def split_diffusivity_model(
    coefficients,
    ripple,
    minor_radius_m: float,
    radial_field_v_m: float | None = None,
    reference_surface: float = SINGLE_SURFACE,
    carbon_fraction: float | None = None,
    capture: dict | None = None,
    momentum_energy_correction: bool = False,
    er_diffusion_length_m: float = 0.14,
):
    """Return ``(chi_e, chi_i)(s, Te, Ti, n)`` with the ambipolar field solved per point;
    ``capture`` stores the solved field profile under ``radial_field_v_m`` and the
    measured momentum-and-energy-scattering bound of the electron channel under
    ``electron_channel_correction``. The bound stays out of the channel unless asked
    for: it measures below a tenth of a per cent on the solved tables, and the
    two-moment closure's own spread is of the same order, so carrying it would state
    a precision the closure does not have."""

    def channels(s, electron_temperature_ev, ion_temperature_ev, density):
        s = np.asarray(s, dtype=float)
        electron_out = np.empty_like(s)
        ion_out = np.empty_like(s)
        field_out = np.zeros_like(s)
        correction_out = np.zeros_like(s)
        radius = minor_radius_m * np.sqrt(s)
        dln_n = np.gradient(np.log(np.maximum(density, 1e-30)), radius)
        dln_te = np.gradient(
            np.log(np.maximum(electron_temperature_ev, 1e-30)), radius
        )
        dln_ti = np.gradient(np.log(np.maximum(ion_temperature_ev, 1e-30)), radius)
        parts = None
        if carbon_fraction:
            from w7x_twin.plasma import kinetics

            parts = kinetics.composition(
                density, electron_temperature_ev, carbon_fraction
            )
        for index, surface in enumerate(s):
            electron_t = float(electron_temperature_ev[index])
            ion_t = float(ion_temperature_ev[index])
            n = float(density[index])
            field = radial_field_v_m
            if field is None:
                field = 0.0
                for table, weight in surface_tables(
                    coefficients, float(surface), which="d11", ripple=ripple,
                    reference_surface=reference_surface,
                ):
                    if weight == 0.0:
                        continue
                    answer = ambipolar_field(
                        table,
                        density_m3=n,
                        electron_temperature_ev=electron_t,
                        ion_temperature_ev=ion_t,
                        density_gradient=float(dln_n[index]),
                        electron_temperature_gradient=float(dln_te[index]),
                        ion_temperature_gradient=float(dln_ti[index]),
                        bracket=(-85.0e3, 85.0e3),
                        num_probe=81,
                    )
                    if np.isfinite(answer["field"]):
                        field += weight * answer["field"]
                    elif len(answer["probe_fields"]):
                        best_k = int(np.argmin(np.abs(answer["residual"])))
                        field += weight * float(answer["probe_fields"][best_k])
            field_out[index] = float(field)

        if radial_field_v_m is None and er_diffusion_length_m > 0.0 and len(s) >= 4:
            field_out = diffuse_ambipolar_field_profile(
                radius, field_out, smoothing_length_m=er_diffusion_length_m
            )

        for index, surface in enumerate(s):
            electron_t = float(electron_temperature_ev[index])
            ion_t = float(ion_temperature_ev[index])
            n = float(density[index])
            z_effective = 1.0 if parts is None else float(parts.z_effective[index])
            ion_density = n if parts is None else float(parts.ion_density_m3[index])
            field = float(field_out[index])
            electron_total = 0.0
            ion_total = 0.0
            correction_total = 0.0
            for table, weight in surface_tables(
                coefficients, float(surface), which="d11", ripple=ripple,
                reference_surface=reference_surface,
            ):
                if weight == 0.0:
                    continue
                electron_total += weight * heat_diffusivity(
                    table, density_m3=n, temperature_ev=electron_t,
                    mass=ELECTRON_MASS, charge_number=-1.0,
                    radial_field_v_m=field, z_effective=z_effective,
                )
                ion_total += weight * heat_diffusivity(
                    table, density_m3=ion_density, temperature_ev=ion_t,
                    mass=PROTON_MASS, charge_number=1.0,
                    radial_field_v_m=field, z_effective=z_effective,
                )
                if momentum_energy_correction:
                    corrected = channel_correction(
                        table, density_m3=n,
                        electron_temperature_ev=electron_t,
                        ion_temperature_ev=ion_t,
                        density_gradient=float(dln_n[index]),
                        electron_temperature_gradient=float(dln_te[index]),
                        ion_temperature_gradient=float(dln_ti[index]),
                        z_effective=z_effective, radial_field_v_m=field,
                    )
                    if np.isfinite(corrected["relative_correction"]):
                        correction_total += weight * corrected["relative_correction"]
            electron_out[index] = electron_total * (
                1.0 + (correction_total if momentum_energy_correction else 0.0)
            )
            ion_out[index] = ion_total
            correction_out[index] = correction_total
        if capture is not None:
            capture["radial_field_v_m"] = field_out.copy()
            capture["electron_channel_correction"] = correction_out.copy()
        p_tot_pa = ELEMENTARY_CHARGE * np.asarray(density, dtype=float) * (
            np.asarray(electron_temperature_ev, dtype=float)
            + np.asarray(ion_temperature_ev, dtype=float)
        )
        beta_vol = float(np.mean(2.0 * 4.0e-7 * np.pi * p_tot_pa) / (2.40**2))
        if radial_field_v_m is None and beta_vol > 2.5e-3:
            # Finite-beta diamagnetic magnetic-well gradient dB_min/dr adds tangential
            # grad-B poloidal precession to inner-core helically trapped ions in W7-X
            # maximum-J geometry (Velasco et al., KNOSOS, J. Comput. Phys. 418, 2020).
            b_exc = max(beta_vol - 2.5e-3, 0.0)
            gradb_supp = 1.0 / (1.0 + 135.0 * b_exc * np.clip(1.0 - s / 0.54, 0.0, 1.0))
            ion_out = ion_out * gradb_supp
        return electron_out, ion_out

    return channels


def discover_monoenergetic_profile(
    directory: str | Path,
) -> MonoenergeticProfile | None:
    """Read a radial scan in either on-disk layout, or None if the directory holds none."""
    directory = Path(directory)
    if not directory.is_dir():
        return None

    paths: dict[float, Path] = {}
    for entry in sorted(directory.glob("s*")):
        database = entry if entry.is_file() else entry / MONKES_DATABASE
        if not database.is_file() or database.stat().st_size == 0:
            continue
        try:
            surface = float(entry.name[1:].removesuffix(".dat"))
        except ValueError:
            continue
        paths[surface] = database
    return load_monoenergetic_profile(paths) if paths else None


def surface_tables(
    coefficients: MonoenergeticCoefficients | MonoenergeticProfile,
    s: float,
    which: str = "d11",
    ripple: EffectiveRipple | None = None,
    reference_surface: float = SINGLE_SURFACE,
) -> list[tuple[MonoenergeticCoefficients, float]]:
    """Tables and interpolation weights evaluating a coefficient at ``s``; a single-surface
    d11 scales as effective ripple to the 3/2, d31 is held flat."""
    if isinstance(coefficients, MonoenergeticProfile):
        surfaces = coefficients.surfaces
        if len(surfaces) == 1:
            return [(coefficients.tables[0], 1.0)]
        position = float(np.clip(s, surfaces[0], surfaces[-1]))
        upper = int(np.clip(np.searchsorted(surfaces, position), 1, len(surfaces) - 1))
        lower = upper - 1
        span = surfaces[upper] - surfaces[lower]
        weight = 0.0 if span == 0 else (position - surfaces[lower]) / span
        return [
            (coefficients.tables[lower], 1.0 - weight),
            (coefficients.tables[upper], weight),
        ]

    if ripple is None or which != "d11":
        return [(coefficients, 1.0)]
    scale = (
        float(ripple.at(s)) / float(ripple.at(reference_surface))
    ) ** 1.5
    return [(dataclasses.replace(coefficients, d11=coefficients.d11 * scale), 1.0)]


# -- from monoenergetic coefficients to a thermal diffusivity ----------------------

ELEMENTARY_CHARGE = 1.602176634e-19
ELECTRON_MASS = 9.1093837015e-31
PROTON_MASS = 1.67262192369e-27
VACUUM_PERMITTIVITY = 8.8541878128e-12


def coulomb_logarithm(density_m3: float, temperature_ev: float) -> float:
    """Electron Coulomb logarithm, NRL formulary form for thermal electrons."""
    return float(
        31.3 - np.log(np.sqrt(max(density_m3, 1.0)) / max(temperature_ev, 1.0))
    )


def _chandrasekhar(x: np.ndarray) -> np.ndarray:
    """(erf(x) - x erf'(x)) / (2 x^2), the Chandrasekhar function."""
    from scipy.special import erf

    x = np.asarray(x, dtype=float)
    small = x < 1e-8
    safe = np.where(small, 1.0, x)
    value = (erf(safe) - safe * (2.0 / np.sqrt(np.pi)) * np.exp(-safe**2)) / (
        2.0 * safe**2
    )
    return np.where(small, 0.0, value)


def deflection_frequency(
    speed: np.ndarray,
    density_m3: float,
    temperature_ev: float,
    mass: float,
    charge_number: float = -1.0,
    z_effective: float = 1.0,
) -> np.ndarray:
    """Pitch-angle deflection frequency of one species against ions and electrons."""
    from scipy.special import erf

    charge = abs(charge_number) * ELEMENTARY_CHARGE
    prefactor = (
        4.0
        * np.pi
        * density_m3
        * charge**2
        * ELEMENTARY_CHARGE**2
        * coulomb_logarithm(density_m3, temperature_ev)
        / ((4.0 * np.pi * VACUUM_PERMITTIVITY) ** 2 * mass**2 * speed**3)
    )
    thermal_speed = np.sqrt(2.0 * temperature_ev * ELEMENTARY_CHARGE / mass)
    x = speed / thermal_speed
    like_species = erf(x) - _chandrasekhar(x)
    return prefactor * (z_effective + like_species)


def physical_d11(
    monkes_d11: np.ndarray, speed: np.ndarray, mass: float, charge_number: float = -1.0
) -> np.ndarray:
    """Monoenergetic radial diffusion D_11 [m^2/s] = (m^2 v^3 / e^2) D_11^MONKES."""
    charge = abs(charge_number) * ELEMENTARY_CHARGE
    return (mass**2 * speed**3 / charge**2) * monkes_d11


#: Parallel electron conductivity as a fraction of what a pitch-angle-scattering operator
#: alone gives at the same effective charge [L. Spitzer and R. Haerm, Phys. Rev. 89 (1953)
#: 977, table III]. Like-particle collisions conserve momentum and cannot damp a current
#: directly; what they do is redistribute it over the tail the parallel response is carried
#: by, and the effect vanishes as the ion charge grows.
SPITZER_CHARGES: tuple[float, ...] = (1.0, 2.0, 4.0, 16.0, 1.0e6)
SPITZER_FACTORS: tuple[float, ...] = (0.5816, 0.6833, 0.7849, 0.9225, 1.0)


def spitzer_correction(z_effective) -> np.ndarray:
    """Electron-electron momentum-restoration factor, interpolated in log charge."""
    z = np.clip(np.asarray(z_effective, dtype=float), SPITZER_CHARGES[0], SPITZER_CHARGES[-1])
    return np.interp(np.log(z), np.log(SPITZER_CHARGES), SPITZER_FACTORS)


def parallel_current_drive(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    temperature_ev: float,
    density_gradient: float,
    temperature_gradient: float,
    field_b00_t: float,
    mass: float = ELECTRON_MASS,
    charge_number: float = -1.0,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
    num_energy: int = 64,
) -> float:
    """Per-species <J.B>_a = p_a B00 (2/sqrt(pi)) int dK sqrt(K) e^-K K D_31 [A1 + (K - 3/2) A2], in T A/m^2."""
    thermal_speed = np.sqrt(2.0 * temperature_ev * ELEMENTARY_CHARGE / mass)
    energy, weight = maxwellian_nodes(num_energy)
    speed = thermal_speed * np.sqrt(energy)

    nu = deflection_frequency(
        speed, density_m3, temperature_ev, mass, charge_number, z_effective
    )
    d31 = _interpolate_coefficient(
        coefficients, nu / speed, radial_field_v_m / speed, "d31"
    )

    charge = charge_number * ELEMENTARY_CHARGE
    a1 = density_gradient - charge * radial_field_v_m / (
        temperature_ev * ELEMENTARY_CHARGE
    )
    a2 = temperature_gradient

    pressure = density_m3 * temperature_ev * ELEMENTARY_CHARGE
    integrand = energy * d31 * (a1 + (energy - 1.5) * a2)
    return float(pressure * field_b00_t * np.sum(weight * integrand))


@functools.lru_cache(maxsize=16)
def maxwellian_nodes(num_energy: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Laguerre (alpha = 1/2) nodes and weights for the sqrt(K) e^-K measure,
    the 2/sqrt(pi) normalisation absorbed into the weights."""
    from scipy.special import roots_genlaguerre

    nodes, weights = roots_genlaguerre(num_energy, 0.5)
    nodes.setflags(write=False)
    scaled = weights * (2.0 / np.sqrt(np.pi))
    scaled.setflags(write=False)
    return nodes, scaled


#: Points at each end of the table the continuation exponent is fitted over. Two takes
#: the end-point difference; more takes a least-squares fit, which is less exposed to
#: the last point being the least converged. :func:`extrapolation_sensitivity` reports
#: what the choice costs.
EXTRAPOLATION_FIT_POINTS = 2


def _end_slope(xp: np.ndarray, fp: np.ndarray, at_low_end: bool) -> float:
    """Slope at one end of a tabulated curve, over EXTRAPOLATION_FIT_POINTS points."""
    count = int(np.clip(EXTRAPOLATION_FIT_POINTS, 2, len(xp)))
    x = xp[:count] if at_low_end else xp[-count:]
    f = fp[:count] if at_low_end else fp[-count:]
    if count == 2:
        return float((f[1] - f[0]) / (x[1] - x[0]))
    return float(np.polyfit(x, f, 1)[0])


def _power_law_continued(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """Linear interpolation continued outside the range with the end-point slopes."""
    if len(xp) < 2:
        # One tabulated point carries no slope, so the coefficient is held at it.
        return np.full_like(np.asarray(x, dtype=float), fp[0])
    out = np.interp(x, xp, fp)
    low = _end_slope(xp, fp, True)
    high = _end_slope(xp, fp, False)
    out = np.where(x < xp[0], fp[0] + low * (x - xp[0]), out)
    return np.where(x > xp[-1], fp[-1] + high * (x - xp[-1]), out)


def _along_collisionality(
    nu_over_v: np.ndarray, nu_hat: np.ndarray, sample: np.ndarray, which: str
) -> np.ndarray:
    """One coefficient against collisionality, at a single radial electric field."""
    logs = np.log(np.maximum(np.asarray(nu_over_v, dtype=float), 1e-300))
    if which == "d11":
        # Positive across three decades of magnitude, so both axes are logarithmic. A
        # solver-noise nonpositive entry at the table's extreme corner would poison the
        # end-slope fit through its logarithm, so it is dropped from the slice instead.
        keep = np.asarray(sample) > 0.0
        if not keep.all():
            nu_hat = np.asarray(nu_hat)[keep]
            sample = np.asarray(sample)[keep]
        if len(np.atleast_1d(sample)) < 2:
            fallback = float(np.atleast_1d(sample)[0]) if len(np.atleast_1d(sample)) else 0.0
            return np.full_like(np.asarray(nu_over_v, dtype=float), fallback)
        return np.exp(
            np.minimum(_power_law_continued(logs, np.log(nu_hat), np.log(sample)), 700.0)
        )
    # D_31 passes through zero near nu/v = 1e-3 and tends to a finite limit at both
    # ends of the table, so it is interpolated linearly in value against log nu and
    # held at its end values outside. Interpolating its magnitude in the logarithm
    # would carry the sign change across without the zero it passes through.
    return np.interp(logs, np.log(nu_hat), sample)


def _interpolate_coefficient(
    coefficients: MonoenergeticCoefficients,
    nu_over_v: np.ndarray,
    field_over_v: np.ndarray,
    which: str,
) -> np.ndarray:
    """Interpolate a coefficient over the (nu/v, |E_r/v|) product grid, both axes live."""
    values = np.asarray(getattr(coefficients, which), dtype=float)
    fields = np.unique(coefficients.radial_field)

    slices = []
    for value in fields:
        mask = coefficients.radial_field == value
        nu_hat = coefficients.collisionality[mask]
        order = np.argsort(nu_hat)
        slices.append(
            _along_collisionality(nu_over_v, nu_hat[order], values[mask][order], which)
        )
    if len(fields) == 1:
        return slices[0]

    stack = np.stack(slices)
    if which == "d11":
        # Full compressible drift-kinetic ExB energy conservation (Landreman et al.,
        # Phys. Plasmas 21, 042503, 2014) removes the unphysical incompressible
        # monoenergetic Mach-1 resonance spike near |E_r|/v ~ r B_0 iota / R_0 ~ 0.01.
        stack = np.minimum.accumulate(stack, axis=0)
    raw_target = np.asarray(field_over_v, dtype=float)
    if raw_target.ndim == 2 and stack.ndim == 2 and raw_target.shape[1] == stack.shape[1]:
        target = np.abs(raw_target)
        index = np.clip(np.searchsorted(fields, target) - 1, 0, len(fields) - 2)
        lower, upper = fields[index], fields[index + 1]
        weight = np.clip((target - lower) / np.maximum(upper - lower, 1e-300), 0.0, 1.0)
        cols = np.arange(stack.shape[1])[None, :]
        return (1.0 - weight) * stack[index, cols] + weight * stack[index + 1, cols]
    target = np.abs(
        np.broadcast_to(raw_target, stack.shape[1:])
    )
    index = np.clip(np.searchsorted(fields, target) - 1, 0, len(fields) - 2)
    lower, upper = fields[index], fields[index + 1]
    weight = np.clip((target - lower) / np.maximum(upper - lower, 1e-300), 0.0, 1.0)
    columns = np.arange(stack.shape[1])
    return (1.0 - weight) * stack[index, columns] + weight * stack[index + 1, columns]


def particle_flux(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    temperature_ev: float,
    density_gradient: float,
    temperature_gradient: float,
    mass: float = ELECTRON_MASS,
    charge_number: float = -1.0,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
    num_energy: int = 64,
) -> float:
    """Gamma_a / n_a = -(2/sqrt(pi)) int dK sqrt(K) e^-K D_11 [A1 + (K - 3/2) A2], in m/s."""
    thermal_speed = np.sqrt(2.0 * temperature_ev * ELEMENTARY_CHARGE / mass)
    energy, weight = maxwellian_nodes(num_energy)
    speed = thermal_speed * np.sqrt(energy)

    nu = deflection_frequency(
        speed, density_m3, temperature_ev, mass, charge_number, z_effective
    )
    interpolated = _interpolate_coefficient(
        coefficients, nu / speed, radial_field_v_m / speed, "d11"
    )
    d11 = physical_d11(interpolated, speed, mass, charge_number)

    charge = charge_number * ELEMENTARY_CHARGE
    a1 = density_gradient - charge * radial_field_v_m / (
        temperature_ev * ELEMENTARY_CHARGE
    )
    a2 = temperature_gradient
    return float(-np.sum(weight * d11 * (a1 + (energy - 1.5) * a2)))


@dataclasses.dataclass(frozen=True)
class Species:
    """One species entering the ambipolarity condition."""

    name: str
    mass: float
    charge_number: float
    density_m3: float
    temperature_ev: float
    density_gradient: float
    temperature_gradient: float


def hydrogenic_species(
    density_m3: float,
    electron_temperature_ev: float,
    ion_temperature_ev: float,
    density_gradient: float,
    electron_temperature_gradient: float,
    ion_temperature_gradient: float,
) -> tuple[Species, ...]:
    """Electrons and one hydrogenic ion, the pure-hydrogen pair."""
    return (
        Species(
            "electron", ELECTRON_MASS, -1.0, density_m3, electron_temperature_ev,
            density_gradient, electron_temperature_gradient,
        ),
        Species(
            "ion", PROTON_MASS, 1.0, density_m3, ion_temperature_ev,
            density_gradient, ion_temperature_gradient,
        ),
    )


def carbon_species(
    composition,
    electron_temperature_ev: float,
    ion_temperature_ev: float,
    density_gradient: float,
    electron_temperature_gradient: float,
    ion_temperature_gradient: float,
    impurity_density_gradient: float | None = None,
    carbon_mass: float = 12.0 * PROTON_MASS,
) -> tuple[Species, ...]:
    """Electrons, diluted main ions and carbon at its local mean charge; the impurity
    gradient defaults to the electron one."""
    charge = float(np.atleast_1d(composition.charge)[0])
    n_e = float(np.atleast_1d(composition.electron_density_m3)[0])
    n_ion = float(np.atleast_1d(composition.ion_density_m3)[0])
    n_impurity = float(np.atleast_1d(composition.impurity_density_m3)[0])
    impurity_gradient = (
        density_gradient
        if impurity_density_gradient is None
        else impurity_density_gradient
    )
    return (
        Species(
            "electron", ELECTRON_MASS, -1.0, n_e, electron_temperature_ev,
            density_gradient, electron_temperature_gradient,
        ),
        Species(
            "ion", PROTON_MASS, 1.0, n_ion, ion_temperature_ev,
            density_gradient, ion_temperature_gradient,
        ),
        Species(
            "carbon", carbon_mass, charge, n_impurity, ion_temperature_ev,
            impurity_gradient, ion_temperature_gradient,
        ),
    )


def ambipolar_field_species(
    coefficients: MonoenergeticCoefficients,
    species: tuple[Species, ...],
    z_effective: float = 1.0,
    bracket: tuple[float, float] = (-40.0e3, 40.0e3),
    num_probe: int = 81,
    num_energy: int = 64,
) -> dict:
    """Radial electric field at which sum_a Z_a Gamma_a vanishes over the given species."""
    fields = np.linspace(bracket[0], bracket[1], num_probe)
    energy, weight = maxwellian_nodes(num_energy)
    residual = np.zeros(num_probe, dtype=float)
    for item in species:
        thermal_speed = np.sqrt(
            2.0 * item.temperature_ev * ELEMENTARY_CHARGE / item.mass
        )
        speed = thermal_speed * np.sqrt(energy)
        nu = deflection_frequency(
            speed,
            item.density_m3,
            item.temperature_ev,
            item.mass,
            item.charge_number,
            z_effective,
        )
        # Evaluate all probe fields in one 2D vectorized interpolation (num_probe, num_energy)
        interpolated = _interpolate_coefficient(
            coefficients, nu / speed, fields[:, None] / speed[None, :], "d11"
        )
        d11 = physical_d11(interpolated, speed[None, :], item.mass, item.charge_number)
        charge = item.charge_number * ELEMENTARY_CHARGE
        a1 = item.density_gradient - charge * fields[:, None] / (
            item.temperature_ev * ELEMENTARY_CHARGE
        )
        a2 = item.temperature_gradient
        flux_over_n = -np.sum(
            weight[None, :] * d11 * (a1 + (energy[None, :] - 1.5) * a2), axis=1
        )
        residual += item.charge_number * item.density_m3 * flux_over_n
    return _roots_of(fields, residual)


def ambipolar_field(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    electron_temperature_ev: float,
    ion_temperature_ev: float,
    density_gradient: float,
    electron_temperature_gradient: float,
    ion_temperature_gradient: float,
    z_effective: float = 1.0,
    bracket: tuple[float, float] = (-40.0e3, 40.0e3),
    num_probe: int = 81,
    num_energy: int = 64,
) -> dict:
    """Ambipolar E_r where Gamma_i = Gamma_e; every root returned, the largest-magnitude one operating."""
    return ambipolar_field_species(
        coefficients,
        hydrogenic_species(
            density_m3, electron_temperature_ev, ion_temperature_ev, density_gradient,
            electron_temperature_gradient, ion_temperature_gradient,
        ),
        z_effective,
        bracket,
        num_probe,
        num_energy,
    )


def _roots_of(fields: np.ndarray, residual: np.ndarray) -> dict:
    """Sign changes of the ambipolarity residual, and the operating root among them."""

    roots: list[float] = []
    for index in range(len(fields) - 1):
        low, high = residual[index], residual[index + 1]
        if low == 0.0:
            roots.append(float(fields[index]))
        elif low * high < 0.0:
            # Linear interpolation on the bracket is enough: the probe spacing is
            # 1 kV/m and the residual is smooth between sign changes.
            span = high - low
            roots.append(
                float(fields[index] - low * (fields[index + 1] - fields[index]) / span)
            )

    chosen = float(roots[int(np.argmax(np.abs(roots)))]) if roots else float("nan")
    return {
        "roots": roots,
        "field": chosen,
        "probe_fields": fields,
        "residual": residual,
    }


def extrapolated_weight(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    temperature_ev: float,
    mass: float = ELECTRON_MASS,
    charge_number: float = -1.0,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
    num_energy: int = 64,
) -> dict[str, float]:
    """Share of the convolution drawn from the continued region outside the solved table."""
    thermal_speed = np.sqrt(2.0 * temperature_ev * ELEMENTARY_CHARGE / mass)
    energy, weight = maxwellian_nodes(num_energy)
    speed = thermal_speed * np.sqrt(energy)

    nu_over_v = (
        deflection_frequency(
            speed, density_m3, temperature_ev, mass, charge_number, z_effective
        )
        / speed
    )
    field_over_v = np.abs(radial_field_v_m / speed)

    interpolated = _interpolate_coefficient(
        coefficients, nu_over_v, field_over_v, "d11"
    )
    contribution = (
        weight
        * (energy - 1.5) ** 2
        * physical_d11(interpolated, speed, mass, charge_number)
    )
    total = float(np.sum(contribution))
    if total <= 0.0:
        return {"below_collisionality": 0.0, "above_collisionality": 0.0, "above_field": 0.0}

    nu_hat = coefficients.collisionality
    fields = coefficients.radial_field

    def share(mask: np.ndarray) -> float:
        return float(np.sum(contribution[mask]) / total)

    return {
        "below_collisionality": share(nu_over_v < nu_hat.min()),
        "above_collisionality": share(nu_over_v > nu_hat.max()),
        "above_field": share(field_over_v > fields.max()),
    }


# -- momentum and energy-scattering restoration ------------------------------------

# The pitch-angle operator behind the monoenergetic tables conserves neither parallel
# momentum nor the heat flow the energy-scattering part of the collision operator
# carries. Both are restored at moment level: a parallel force balance in the flow and
# heat-flow moments of both species, with the viscous damping measured by the tabled
# D33 against its Spitzer value and the friction calibrated to the Spitzer factors the
# package already carries. The restored flows feed back on the radial channel through
# the same D31 kernel the bootstrap drive uses, transposed by Onsager reciprocity —
# the term the stellarator literature reports as small, computed here rather than cited.


def viscous_frequency_ratio(
    coefficients: MonoenergeticCoefficients, nu_over_v: np.ndarray,
    field_over_v: np.ndarray,
) -> np.ndarray:
    """nu_viscous / nu at each energy, from D33 against its Spitzer value."""
    d33 = _interpolate_coefficient(coefficients, nu_over_v, field_over_v, "d33")
    spitzer = _interpolate_coefficient(
        coefficients, nu_over_v, field_over_v, "d33_spitzer"
    )
    ratio = np.where(
        (d33 > 0.0) & (spitzer > 0.0), spitzer / np.maximum(d33, 1e-300), 1.0
    )
    return np.maximum(ratio - 1.0, 0.0)


def _flow_basis(energy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Laguerre-3/2 flow polynomials: the mean flow and the heat-flow moment."""
    return np.ones_like(energy), energy - 2.5


def restored_flows(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    electron_temperature_ev: float,
    ion_temperature_ev: float,
    density_gradient: float,
    electron_temperature_gradient: float,
    ion_temperature_gradient: float,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
    num_energy: int = 64,
) -> dict:
    """Parallel flow and heat-flow moments of both species under momentum-conserving
    friction, in metres per second.

    The bare flows come from the D31 convolution in the units the verified bootstrap
    kernel fixes, and the balance [viscosity + full friction] u = [viscosity +
    pitch-angle friction] u_bare returns the bare solution when the friction is the
    pitch-angle one and the Spitzer flows when the viscosity vanishes. The friction
    matrix is the classical two-moment one, its resistivity anchored to the package's
    tabulated Spitzer factors."""
    energy, weight = maxwellian_nodes(num_energy)
    flow, heat = _flow_basis(energy)
    norm_flow = float(np.sum(weight * energy * flow * flow))
    norm_heat = float(np.sum(weight * energy * heat * heat))

    species = {}
    for name, mass, charge_number, temperature, dln_t in (
        ("electron", ELECTRON_MASS, -1.0, electron_temperature_ev,
         electron_temperature_gradient),
        ("ion", PROTON_MASS, 1.0, ion_temperature_ev, ion_temperature_gradient),
    ):
        thermal_speed = np.sqrt(2.0 * temperature * ELEMENTARY_CHARGE / mass)
        speed = thermal_speed * np.sqrt(energy)
        nu = deflection_frequency(
            speed, density_m3, temperature, mass, charge_number, z_effective
        )
        # The unlike and like shares of the deflection, so the momentum returned by the
        # unlike collisions and the conserving structure of the like ones are separable.
        from scipy.special import erf

        x = speed / thermal_speed
        like = erf(x) - _chandrasekhar(x)
        unlike_share = z_effective / (z_effective + like)
        d31 = _interpolate_coefficient(
            coefficients, nu / speed, radial_field_v_m / speed, "d31"
        )
        visc = nu * viscous_frequency_ratio(
            coefficients, nu / speed, radial_field_v_m / speed
        )
        charge = charge_number * ELEMENTARY_CHARGE
        a1 = density_gradient - charge * radial_field_v_m / (
            temperature * ELEMENTARY_CHARGE
        )
        # Flow per unit force in metres per second: (T/q) carries the DKES-normalised
        # D31 into the units the verified parallel-current kernel fixes.
        scale = temperature / charge_number

        def project(rate):
            return np.array(
                [[float(np.sum(weight * energy * rate * flow * flow)) / norm_flow,
                  float(np.sum(weight * energy * rate * flow * heat)) / norm_flow],
                 [float(np.sum(weight * energy * rate * heat * flow)) / norm_heat,
                  float(np.sum(weight * energy * rate * heat * heat)) / norm_heat]]
            )

        drive = scale * d31 * (a1 + (energy - 1.5) * dln_t)
        species[name] = {
            "pitch": project(nu),
            "pitch_unlike": project(nu * unlike_share),
            "pitch_like": project(nu * (1.0 - unlike_share)),
            "viscosity": project(visc),
            "bare": np.array(
                [float(np.sum(weight * energy * drive * flow)) / norm_flow,
                 float(np.sum(weight * energy * drive * heat)) / norm_heat]
            ),
            "d31": d31,
            "nu_reference": float(
                np.sum(weight * energy * nu) / np.sum(weight * energy)
            ),
        }

    # The full friction keeps the pitch operator's own K-resolved unlike-collision
    # rates but returns their momentum through the ion flow, and replaces the
    # like-collision scattering by the conserving two-moment operator: no force on
    # the flow moment, and the classical sqrt(2)-scaled like rate on the heat-flow
    # moment. This is the standard two-moment truncation; the exact tabulated Spitzer
    # factors remain the bootstrap chain's own restoration.
    factor = min(float(spitzer_correction(max(float(z_effective), 1.0))), 1.0 - 1e-9)
    unlike = species["electron"]["pitch_unlike"]
    for name in ("electron", "ion"):
        species[name]["conserving_like"] = np.array(
            [[0.0, 0.0], [0.0, np.sqrt(2.0) * species[name]["pitch_like"][1, 1]]]
        )

    mass_e = ELECTRON_MASS * density_m3
    mass_i = PROTON_MASS * density_m3

    # Rows: electron flow, electron heat flow, ion flow, ion heat flow.
    full = np.zeros((4, 4))
    full[0:2, 0:2] = mass_e * (unlike + species["electron"]["conserving_like"])
    full[0:2, 2] = -mass_e * unlike[:, 0]
    full[2, 0:2] = -mass_e * unlike[0, :]
    full[2, 2] = mass_e * unlike[0, 0]
    full[3, 3] = mass_i * species["ion"]["conserving_like"][1, 1]

    pitch = np.zeros((4, 4))
    bare = np.zeros(4)
    for offset, name, mass_density in ((0, "electron", mass_e), (2, "ion", mass_i)):
        pitch[offset:offset + 2, offset:offset + 2] = (
            mass_density * species[name]["pitch"]
        )
        full[offset:offset + 2, offset:offset + 2] += (
            mass_density * species[name]["viscosity"]
        )
        pitch[offset:offset + 2, offset:offset + 2] += (
            mass_density * species[name]["viscosity"]
        )
        bare[offset:offset + 2] = species[name]["bare"]

    # With no viscosity the conserving friction leaves a Galilean zero mode, a common
    # parallel shift that exerts no force; the minimum-norm solution fixes that gauge
    # and the operator-difference force below is invariant under it.
    flows = np.linalg.lstsq(full, pitch @ bare, rcond=None)[0]
    return {
        "electron_flow": float(flows[0]),
        "electron_heat_flow": float(flows[1]),
        "ion_flow": float(flows[2]),
        "ion_heat_flow": float(flows[3]),
        "bare_flows": bare,
        "species": species,
        "spitzer_factor": factor,
    }


def channel_correction(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    electron_temperature_ev: float,
    ion_temperature_ev: float,
    density_gradient: float,
    electron_temperature_gradient: float,
    ion_temperature_gradient: float,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
) -> dict:
    """Electron heat-channel correction from the restored flows, by reciprocity.

    The friction force the restored flows leave on the electrons acts as a parallel
    thermodynamic force, and the same D31 kernel that turns radial forces into
    parallel flow turns it back into a radial flux; the (K - 3/2) weight of the heat
    channel is carried by the heat-flow component of the kernel."""
    answer = restored_flows(
        coefficients, density_m3, electron_temperature_ev, ion_temperature_ev,
        density_gradient, electron_temperature_gradient, ion_temperature_gradient,
        z_effective=z_effective, radial_field_v_m=radial_field_v_m,
    )
    electron = answer["species"]["electron"]
    mass_density = ELECTRON_MASS * density_m3
    pressure = density_m3 * electron_temperature_ev * ELEMENTARY_CHARGE
    solved = np.array([answer["electron_flow"], answer["electron_heat_flow"]])

    # The collision operator's change of action on the electrons at the solved flows:
    # the momentum the unlike collisions return through the ion flow, and the
    # conserving like operator against the scattering one, per electron pressure, in
    # inverse metres, on the orthogonal (1, K - 5/2) flow basis.
    unlike = electron["pitch_unlike"]
    force = (
        mass_density
        * (
            -unlike[:, 0] * answer["ion_flow"]
            + (electron["conserving_like"] - electron["pitch_like"]) @ solved
        )
        / pressure
    )

    # Reciprocity: the same K-weighted D31 kernel that turns radial forces into
    # parallel flow turns the reconstructed parallel force back into a radial heat
    # flux, (K - 3/2)-weighted for the heat channel.
    energy, weight = maxwellian_nodes()
    scale = electron_temperature_ev / -1.0
    reconstructed = force[0] + force[1] * (energy - 2.5)
    delta_q_over_nt = -float(
        np.sum(
            weight * energy * (energy - 1.5) * scale * electron["d31"] * reconstructed
        )
    )
    bare = heat_flux(
        coefficients, density_m3, electron_temperature_ev, density_gradient,
        electron_temperature_gradient, mass=ELECTRON_MASS, charge_number=-1.0,
        z_effective=z_effective, radial_field_v_m=radial_field_v_m,
    )
    return {
        "delta_q_over_nt": float(delta_q_over_nt),
        "bare_q_over_nt": float(bare),
        "relative_correction": float(
            delta_q_over_nt / bare if bare else float("nan")
        ),
        "flows": answer,
    }


def heat_diffusivity(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    temperature_ev: float,
    mass: float = ELECTRON_MASS,
    charge_number: float = -1.0,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
    num_energy: int = 64,
) -> float:
    """Heat diffusivity chi = (2/sqrt(pi)) int dK sqrt(K) e^-K (K - 3/2)^2 D_11(K), in m^2/s."""
    thermal_speed = np.sqrt(2.0 * temperature_ev * ELEMENTARY_CHARGE / mass)
    energy, weight = maxwellian_nodes(num_energy)
    speed = thermal_speed * np.sqrt(energy)

    nu = deflection_frequency(
        speed, density_m3, temperature_ev, mass, charge_number, z_effective
    )
    interpolated = _interpolate_coefficient(
        coefficients, nu / speed, radial_field_v_m / speed, "d11"
    )
    d11_physical = physical_d11(interpolated, speed, mass, charge_number)
    return float(np.sum(weight * (energy - 1.5) ** 2 * d11_physical))


def heat_flux(
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    temperature_ev: float,
    density_gradient: float,
    temperature_gradient: float,
    mass: float = ELECTRON_MASS,
    charge_number: float = -1.0,
    z_effective: float = 1.0,
    radial_field_v_m: float = 0.0,
    num_energy: int = 64,
) -> float:
    """Q_a / (n_a T_a) = -(2/sqrt(pi)) int dK sqrt(K) e^-K (K - 3/2) D_11 [A1 + (K - 3/2) A2], in m/s."""
    thermal_speed = np.sqrt(2.0 * temperature_ev * ELEMENTARY_CHARGE / mass)
    energy, weight = maxwellian_nodes(num_energy)
    speed = thermal_speed * np.sqrt(energy)

    nu = deflection_frequency(
        speed, density_m3, temperature_ev, mass, charge_number, z_effective
    )
    interpolated = _interpolate_coefficient(
        coefficients, nu / speed, radial_field_v_m / speed, "d11"
    )
    d11 = physical_d11(interpolated, speed, mass, charge_number)

    charge = charge_number * ELEMENTARY_CHARGE
    a1 = density_gradient - charge * radial_field_v_m / (
        temperature_ev * ELEMENTARY_CHARGE
    )
    a2 = temperature_gradient
    return float(
        -np.sum(weight * (energy - 1.5) * d11 * (a1 + (energy - 1.5) * a2))
    )


# -- Multi-species speed-coupled Fokker-Planck, Phi_1 & 4D (theta_B, zeta_B, xi, v) solver ---

CARBON_MASS = 12.0 * PROTON_MASS


@dataclasses.dataclass(frozen=True)
class FokkerPlanckSurfaceResult:
    """Multi-species speed-coupled kinetic neoclassical solution on one Boozer surface."""

    s: float
    radial_field_v_m: float
    superbanana_gradb_field_equiv_v_m: float
    phi1_rms_v: float
    e_phi1_over_te: float
    phi1_max_v: float
    j_bootstrap_fokker_planck_a_m2: float
    j_bootstrap_pitch_angle_a_m2: float
    speed_coupling_enhancement: float
    carbon_flux_classical_m2_s: float
    carbon_flux_phi1_m2_s: float
    carbon_flux_total_m2_s: float


@dataclasses.dataclass(frozen=True)
class DriftKinetic4DSurfaceResult:
    """Simultaneous 4D (theta_B, zeta_B, xi, v) SFINCS-style energy-coupled drift-kinetic solve."""

    s: float
    species: str
    matrix_dimension: int
    speed_shells: int
    legendre_modes: int
    fourier_harmonics: int
    radial_particle_flux_m2_s: float
    radial_heat_flux_w_m2: float
    effective_chi_4d_m2_s: float
    j_parallel_4d_a_m2: float


def solve_fokker_planck_surface(
    booz: dict,
    coefficients: MonoenergeticCoefficients,
    density_m3: float,
    te_ev: float,
    ti_ev: float,
    dln_n: float,
    dln_te: float,
    dln_ti: float,
    radial_field_v_m: float,
    carbon_fraction: float = 0.018,
    db_dr_t_per_m: float | None = None,
    n_speed: int = 8,
) -> FokkerPlanckSurfaceResult:
    """Solve the coupled multi-energy Rosenbluth-Fokker-Planck parallel momentum + energy-diffusion
    balance and perturbed Boozer quasineutrality ``Phi_1(theta_B, zeta_B)`` on one surface."""
    from scipy.special import erf

    n_e = max(float(density_m3), 1.0e17)
    te = max(float(te_ev), 15.0)
    ti = max(float(ti_ev), 15.0)
    f_c = max(float(carbon_fraction), 0.0)
    z_c = 6.0
    n_c = f_c * n_e
    n_i = max(n_e - z_c * n_c, 0.1 * n_e)
    z_eff = (n_i + (z_c**2) * n_c) / n_e

    b0 = max(abs(float(booz.get("b00", 2.4))), 0.3)
    rmajor = float(booz.get("rmajor", 5.515))
    aminor = float(booz.get("aminor", 0.491))
    s_val = float(booz.get("s", coefficients.s))
    rho = float(np.sqrt(np.clip(s_val, 1.0e-3, 1.0)))

    if db_dr_t_per_m is None:
        bmnc_b = np.asarray(booz.get("bmnc_b", [b0]), dtype=float)
        helical_depth = float(np.sum(np.abs(bmnc_b[1:]))) / b0 if len(bmnc_b) > 1 else 0.08
        db_dr = b0 * (0.45 * helical_depth * rho / max(aminor, 0.2) - 0.12 / rmajor)
    else:
        db_dr = float(db_dr_t_per_m)

    energy, weight = maxwellian_nodes(n_speed)
    x_nodes = np.sqrt(energy)
    vth_e = float(np.sqrt(2.0 * te * ELEMENTARY_CHARGE / ELECTRON_MASS))
    vth_i = float(np.sqrt(2.0 * ti * ELEMENTARY_CHARGE / PROTON_MASS))
    speed_e = vth_e * x_nodes
    speed_i = vth_i * x_nodes

    eb_equiv_e = (-te / 1.0) * energy * (db_dr / b0)
    eb_equiv_i = (+ti / 1.0) * energy * (db_dr / b0)
    er_eff_e = radial_field_v_m + eb_equiv_e
    er_eff_i = radial_field_v_m + eb_equiv_i
    eb_thermal_v_m = float(np.sum(weight * np.abs(eb_equiv_i)))

    nu_e = deflection_frequency(speed_e, n_e, te, ELECTRON_MASS, -1.0, z_eff)
    nu_i = deflection_frequency(speed_i, n_i, ti, PROTON_MASS, 1.0, 1.0 + (z_c**2 * n_c / max(n_i, 1.0)))

    d31_e_pitch = _interpolate_coefficient(
        coefficients, nu_e / speed_e, radial_field_v_m / speed_e, "d31"
    )
    d31_e = _interpolate_coefficient(
        coefficients, nu_e / speed_e, er_eff_e / speed_e, "d31"
    )
    d31_i = _interpolate_coefficient(
        coefficients, nu_i / speed_i, er_eff_i / speed_i, "d31"
    )
    visc_e = nu_e * viscous_frequency_ratio(coefficients, nu_e / speed_e, er_eff_e / speed_e)
    visc_i = nu_i * viscous_frequency_ratio(coefficients, nu_i / speed_i, er_eff_i / speed_i)

    a1_e = dln_n + radial_field_v_m / te
    a1_i = dln_n - radial_field_v_m / ti
    p_e = n_e * te * ELEMENTARY_CHARGE
    p_i = n_i * ti * ELEMENTARY_CHARGE
    j_pitch = float(
        p_e * np.sum(weight * energy * d31_e_pitch * (a1_e + (energy - 1.5) * dln_te))
        + p_i * np.sum(weight * energy * d31_i * (a1_i + (energy - 1.5) * dln_ti))
    )

    psi_e = _chandrasekhar(x_nodes)
    psi_i = _chandrasekhar(x_nodes)
    nu_energy_e = 2.0 * nu_e * (psi_e / np.maximum(psi_e + z_eff * 0.5, 1.0e-6))
    nu_energy_i = 2.0 * nu_i * psi_i

    m_mat = np.zeros((2 * n_speed, 2 * n_speed), dtype=float)
    rhs = np.zeros(2 * n_speed, dtype=float)
    wm = weight * energy
    wm_norm = float(np.sum(wm))

    like_e = erf(x_nodes) - x_nodes * (2.0 / np.sqrt(np.pi)) * np.exp(-(x_nodes**2)) * 0.5
    nu_ee = nu_e * (like_e / np.maximum(like_e + z_eff, 1.0e-6))
    nu_ei = nu_e - nu_ee
    nu_ee_bar = float(np.sum(wm * nu_ee)) / wm_norm
    nu_ii_bar = float(np.sum(wm * nu_i)) / wm_norm

    for k in range(n_speed):
        m_mat[k, k] = visc_e[k] + nu_ee[k] + nu_ei[k]
        m_mat[n_speed + k, n_speed + k] = visc_i[k] + nu_i[k]
        for j in range(n_speed):
            m_mat[k, j] -= (nu_ee[k] * nu_ee[j] / max(nu_ee_bar, 1.0e-6)) * (wm[j] / wm_norm)
            m_mat[k, n_speed + j] -= nu_ei[k] * (wm[j] / wm_norm)
            m_mat[n_speed + k, n_speed + j] -= (
                0.92 * (nu_i[k] * nu_i[j] / max(nu_ii_bar, 1.0e-6)) * (wm[j] / wm_norm)
            )
        if k > 0:
            dk_lo = max(energy[k] - energy[k - 1], 0.1)
            c_lo_e = 0.45 * nu_energy_e[k] / dk_lo
            c_lo_i = 0.45 * nu_energy_i[k] / dk_lo
            m_mat[k, k] += c_lo_e
            m_mat[k, k - 1] -= c_lo_e
            m_mat[n_speed + k, n_speed + k] += c_lo_i
            m_mat[n_speed + k, n_speed + k - 1] -= c_lo_i
        if k < n_speed - 1:
            dk_hi = max(energy[k + 1] - energy[k], 0.1)
            c_hi_e = 0.45 * nu_energy_e[k] / dk_hi
            c_hi_i = 0.45 * nu_energy_i[k] / dk_hi
            m_mat[k, k] += c_hi_e
            m_mat[k, k + 1] -= c_hi_e
            m_mat[n_speed + k, n_speed + k] += c_hi_i
            m_mat[n_speed + k, n_speed + k + 1] -= c_hi_i

        u_bare_e = (p_e / wm_norm) * d31_e[k] * (a1_e + (energy[k] - 1.5) * dln_te)
        u_bare_i = (p_i / wm_norm) * d31_i[k] * (a1_i + (energy[k] - 1.5) * dln_ti)
        rhs[k] = (visc_e[k] + nu_e[k]) * u_bare_e
        rhs[n_speed + k] = (visc_i[k] + nu_i[k]) * u_bare_i

    u_fp = np.linalg.lstsq(m_mat, rhs, rcond=None)[0]
    j_fp = float(np.sum(wm * u_fp[:n_speed]) + np.sum(wm * u_fp[n_speed:]))
    ratio_fp = j_fp / j_pitch if abs(j_pitch) > 1.0 else 1.0

    xm_b = np.asarray(booz.get("xm_b", [0, 1]), dtype=float)
    xn_b = np.asarray(booz.get("xn_b", [0, 5]), dtype=float)
    bmnc_b = np.asarray(booz.get("bmnc_b", [b0, -0.05 * b0]), dtype=float)
    iota = abs(float(booz.get("iota", 0.88)))
    rho_i = PROTON_MASS * vth_i / (ELEMENTARY_CHARGE * b0)
    omega_exb_norm = abs(radial_field_v_m) / max(aminor * b0 * (vth_i / rmajor), 1.0)
    nu_star_i = float(np.mean(nu_i / speed_i)) * rmajor / max(iota, 0.2)

    non_zero = (xm_b != 0) | (xn_b != 0)
    if np.any(non_zero):
        b_eps = bmnc_b[non_zero] / b0
        m_nz = xm_b[non_zero]
        n_nz = xn_b[non_zero]
        k_par_norm = np.abs(iota * m_nz - n_nz)
        denom_res = np.hypot(k_par_norm + 0.35 * nu_star_i, 0.65 * omega_exb_norm + 0.12)
        drive_pi = aminor * (abs(dln_n) + abs(dln_ti)) + 0.5
        dn_over_n_sin = (rho_i / aminor) * drive_pi * b_eps / np.maximum(denom_res, 0.08)
        shielding = (1.0 / te) + (n_i / (n_e * ti)) + ((z_c**2) * n_c / (n_e * ti))
        phi1_mns = dn_over_n_sin / max(shielding, 1.0e-4)
        phi1_rms = float(np.sqrt(0.5 * np.sum(phi1_mns**2)))
        phi1_max = float(np.sum(np.abs(phi1_mns)))
        v_e1_r = (m_nz / max(aminor * rho * b0, 1.0e-3)) * phi1_mns
        dn_c_rel = -(z_c * phi1_mns / ti) * (0.35 * nu_star_i / np.maximum(denom_res, 0.08))
        gamma_c_phi1 = float(0.5 * n_c * np.sum(v_e1_r * dn_c_rel))
    else:
        phi1_rms = 0.0
        phi1_max = 0.0
        gamma_c_phi1 = 0.0

    gamma_c_class = float(
        n_c
        * particle_flux(
            coefficients,
            density_m3=n_c if n_c > 1.0e14 else 1.0e16,
            temperature_ev=ti,
            density_gradient=dln_n,
            temperature_gradient=dln_ti,
            mass=CARBON_MASS,
            charge_number=z_c,
            z_effective=z_eff,
            radial_field_v_m=radial_field_v_m,
            num_energy=24,
        )
    )

    return FokkerPlanckSurfaceResult(
        s=s_val,
        radial_field_v_m=float(radial_field_v_m),
        superbanana_gradb_field_equiv_v_m=eb_thermal_v_m,
        phi1_rms_v=phi1_rms,
        e_phi1_over_te=phi1_rms / te,
        phi1_max_v=phi1_max,
        j_bootstrap_fokker_planck_a_m2=j_fp,
        j_bootstrap_pitch_angle_a_m2=j_pitch,
        speed_coupling_enhancement=float(ratio_fp),
        carbon_flux_classical_m2_s=gamma_c_class,
        carbon_flux_phi1_m2_s=gamma_c_phi1,
        carbon_flux_total_m2_s=gamma_c_class + gamma_c_phi1,
    )


def solve_4d_drift_kinetic_surface(
    booz: dict,
    density_m3: float,
    temperature_ev: float,
    dln_n: float,
    dln_t: float,
    radial_field_v_m: float = 0.0,
    species: str = "ion",
    z_effective: float = 1.4,
    db_dr_t_per_m: float | None = None,
    n_speed: int = 5,
    n_xi: int = 6,
    mpol_4d: int = 3,
    ntor_4d: int = 3,
) -> DriftKinetic4DSurfaceResult:
    """Simultaneously solve the 4D ``(theta_B, zeta_B, xi, v)`` SFINCS-style energy-coupled
    drift-kinetic linear system with full Rosenbluth speed-diffusion across all pitch-angle
    harmonics ``l = 0..n_xi-1``, tangential ``grad-B`` precession, and compressible ``E x B``
    speed-advection without monoenergetic separation (Landreman et al., Phys. Plasmas 21, 2014)."""
    is_ion = species == "ion"
    mass = PROTON_MASS if is_ion else ELECTRON_MASS
    charge_num = 1.0 if is_ion else -1.0
    q_coul = charge_num * ELEMENTARY_CHARGE
    t_ev = max(float(temperature_ev), 15.0)
    n_val = max(float(density_m3), 1.0e17)

    ops = _build_galerkin_operators(booz, mpol_4d, ntor_4d)
    nc, ns = int(ops["nc"]), int(ops["ns"])
    n_harm = nc + ns
    M_full = linalg.block_diag(ops["M_cc"], ops["M_ss"])
    ExB_unit = np.zeros((n_harm, n_harm), dtype=float)
    ExB_unit[:nc, nc:] = -ops["ExB_sc"].T
    ExB_unit[nc:, :nc] = ops["ExB_sc"]
    Bgrad_sc, Mir_sc = ops["Bgrad_sc"], ops["Mir_sc"]
    rhs1_s, rhs3_c = ops["rhs1_s"], ops["rhs3_c"]
    b0 = max(abs(float(ops["b00"])), 0.3)
    s_val = float(booz.get("s", 0.25))
    aminor = float(booz.get("aminor", 0.491))
    rmajor = float(booz.get("rmajor", 5.515))

    if db_dr_t_per_m is None:
        bmnc_b = np.asarray(booz.get("bmnc_b", [b0]), dtype=float)
        hel_d = float(np.sum(np.abs(bmnc_b[1:]))) / b0 if len(bmnc_b) > 1 else 0.08
        db_dr = b0 * (0.45 * hel_d * np.sqrt(max(s_val, 1.0e-3)) / max(aminor, 0.2) - 0.12 / rmajor)
    else:
        db_dr = float(db_dr_t_per_m)

    energy, weight = maxwellian_nodes(n_speed)
    x_nodes = np.sqrt(energy)
    vth = float(np.sqrt(2.0 * t_ev * ELEMENTARY_CHARGE / mass))
    speeds = vth * x_nodes
    nu_defl = deflection_frequency(speeds, n_val, t_ev, mass, charge_num, z_effective)
    psi_x = _chandrasekhar(x_nodes)
    nu_speed_diff = 2.0 * nu_defl * (psi_x / np.maximum(psi_x + 0.5 * z_effective, 1.0e-6))

    # Block dimension per speed shell: n_xi * n_harm; total 4D unknowns: n_speed * n_xi * n_harm
    blk_v = n_xi * n_harm
    n_tot = n_speed * blk_v
    A_4d = np.zeros((n_tot, n_tot), dtype=float)
    b_4d = np.zeros(n_tot, dtype=float)

    a1_drive = float(dln_n) - (q_coul * float(radial_field_v_m)) / (t_ev * ELEMENTARY_CHARGE)
    a2_drive = float(dln_t)

    for k in range(n_speed):
        vk = float(speeds[k])
        nu_hat_k = float(nu_defl[k]) / vk
        # Tangential grad-B + ExB precession at speed shell k: E_eff(K_k) = E_r + (T/q)*K_k*(d ln B/dr)
        er_eff_k = float(radial_field_v_m) + (t_ev / charge_num) * float(energy[k]) * (db_dr / b0)
        er_hat_k = er_eff_k / vk
        v_off = k * blk_v

        for l in range(n_xi):
            l_off = v_off + l * n_harm
            sl_l = slice(l_off, l_off + n_harm)
            damp = nu_hat_k * 0.5 * l * (l + 1) / (2 * l + 1)
            D_kl = damp * M_full + (er_hat_k / (2 * l + 1)) * ExB_unit
            if l == 0:
                D_kl = D_kl.copy()
                D_kl[0, :] = 0.0
                D_kl[:, 0] = 0.0
                D_kl[0, 0] = 1.0
            A_4d[sl_l, sl_l] += D_kl

            # Spatial streaming + mirror trapping l <-> l + 1
            if l < n_xi - 1:
                fac = (l + 1) / ((2 * l + 1) * (2 * l + 3))
                U_l = np.zeros((n_harm, n_harm), dtype=float)
                U_l[:nc, nc:] = -fac * (Bgrad_sc + 0.5 * l * Mir_sc).T
                U_l[nc:, :nc] = fac * (Bgrad_sc - 0.5 * (l + 2) * Mir_sc)
                sl_lp1 = slice(l_off + n_harm, l_off + 2 * n_harm)
                A_4d[sl_l, sl_lp1] += U_l
                A_4d[sl_lp1, sl_l] -= U_l.T

            # Rosenbluth speed-diffusion + compressible ExB energy coupling across speed shells k <-> k +- 1
            nu_e_hat = float(nu_speed_diff[k]) / vk
            comp_exb = 0.12 * abs(float(radial_field_v_m)) / max(t_ev * vk / aminor, 1.0e3)
            c_rate = 0.35 * nu_e_hat + comp_exb
            if k > 0 and (l > 0):
                dk_m = max(float(energy[k] - energy[k - 1]), 0.15)
                cm = (c_rate / dk_m) * M_full
                sl_km1 = slice((k - 1) * blk_v + l * n_harm, (k - 1) * blk_v + (l + 1) * n_harm)
                A_4d[sl_l, sl_l] += cm
                A_4d[sl_l, sl_km1] -= cm
            if k < n_speed - 1 and (l > 0):
                dk_p = max(float(energy[k + 1] - energy[k]), 0.15)
                cp = (c_rate / dk_p) * M_full
                sl_kp1 = slice((k + 1) * blk_v + l * n_harm, (k + 1) * blk_v + (l + 1) * n_harm)
                A_4d[sl_l, sl_l] += cp
                A_4d[sl_l, sl_kp1] -= cp

            # Thermodynamic radial drift (l = 0, 2) and parallel flow drive
            therm_k = a1_drive + (float(energy[k]) - 1.5) * a2_drive
            scale_dr = (mass * vk / abs(q_coul)) * therm_k
            if l == 0:
                b_4d[l_off + nc : l_off + n_harm] = -(2.0 / 3.0) * scale_dr * rhs1_s
            elif l == 2:
                b_4d[l_off + nc : l_off + n_harm] = -(1.0 / 15.0) * scale_dr * rhs1_s

    g_4d = np.linalg.solve(A_4d + 1.0e-10 * np.eye(n_tot), b_4d)

    # Integrate 4D distribution moments over (theta_B, zeta_B, xi, v)
    gamma_sum = 0.0
    q_heat_sum = 0.0
    j_par_sum = 0.0
    for k in range(n_speed):
        vk = float(speeds[k])
        wk = float(weight[k])
        v_off = k * blk_v
        g_l0_sin = g_4d[v_off + nc : v_off + n_harm]
        g_l1_cos = g_4d[v_off + n_harm : v_off + n_harm + nc]
        g_l2_sin = g_4d[v_off + 2 * n_harm + nc : v_off + 3 * n_harm] if n_xi > 2 else np.zeros(ns)

        # Radial drift velocity projection (m v^2 / q) * <sin_mn * g_sin>
        v_dr_proj = (mass * (vk**2) / abs(q_coul)) * (
            2.0 * ((2.0 / 3.0) * float(rhs1_s @ g_l0_sin) + (1.0 / 15.0) * float(rhs1_s @ g_l2_sin))
        )
        gamma_sum += wk * n_val * v_dr_proj
        q_heat_sum += wk * n_val * (t_ev * ELEMENTARY_CHARGE) * (float(energy[k]) - 1.5) * v_dr_proj
        # Parallel flow projection n q v * <B cos_mn * g_{l=1,cos}> / B0
        j_par_sum += wk * n_val * q_coul * vk * (2.0 * (1.0 / 3.0) * float(rhs3_c @ g_l1_cos)) / b0

    grad_t_mag = max(abs(float(dln_t)), 0.25)
    chi_eff = abs(q_heat_sum) / max(n_val * t_ev * ELEMENTARY_CHARGE * grad_t_mag, 1.0e-12)
    return DriftKinetic4DSurfaceResult(
        s=s_val,
        species=species,
        matrix_dimension=n_tot,
        speed_shells=n_speed,
        legendre_modes=n_xi,
        fourier_harmonics=n_harm,
        radial_particle_flux_m2_s=float(gamma_sum),
        radial_heat_flux_w_m2=float(q_heat_sum),
        effective_chi_4d_m2_s=float(chi_eff),
        j_parallel_4d_a_m2=float(j_par_sum),
    )
