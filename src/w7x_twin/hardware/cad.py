"""Reading the released CAD: STEP entities, solids, and tube cross-sections, in millimetres."""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np

#: Entity types the walker keeps; all others are skipped at parse time.
KEPT = (
    "CARTESIAN_POINT",
    "VERTEX_POINT",
    "MANIFOLD_SOLID_BREP",
    "BREP_WITH_VOIDS",
    "CLOSED_SHELL",
    "OPEN_SHELL",
    "SHELL_BASED_SURFACE_MODEL",
    "ADVANCED_FACE",
    "FACE_OUTER_BOUND",
    "FACE_BOUND",
    "EDGE_LOOP",
    "ORIENTED_EDGE",
    "EDGE_CURVE",
    "VERTEX_LOOP",
    "PLANE",
)

_ENTITY = re.compile(r"^#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*)\)\s*;\s*$")
_REFERENCE = re.compile(r"#(\d+)")
_TRIPLE = re.compile(r"\(\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*\)")


def parse_entities(path: str | Path) -> dict[int, tuple[str, str]]:
    """Entity id to (type, argument text), for the kept types only."""
    out: dict[int, tuple[str, str]] = {}
    with open(path, "r", encoding="latin-1", errors="replace") as handle:
        for line in handle:
            if not line.startswith("#"):
                continue
            match = _ENTITY.match(line.strip())
            if match is None:
                continue
            kind = match.group(2)
            if kind in KEPT:
                out[int(match.group(1))] = (kind, match.group(3))
    return out


def cartesian_point(argument: str) -> np.ndarray | None:
    triple = _TRIPLE.search(argument)
    if triple is None:
        return None
    return np.array([float(triple.group(k)) for k in (1, 2, 3)])


@dataclasses.dataclass
class Solid:
    """One B-rep solid: the exact corner vertices, and every point it references."""

    identifier: int
    vertices: np.ndarray
    points: np.ndarray


def solids(path: str | Path) -> list[Solid]:
    """Every solid of a STEP file, its points assigned by entity-reference closure from the solid root."""
    entities = parse_entities(path)
    roots = [
        identifier
        for identifier, (kind, _) in entities.items()
        if kind in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS", "SHELL_BASED_SURFACE_MODEL")
    ]
    out = []
    for root in roots:
        seen: set[int] = set()
        stack = [root]
        vertices, points = [], []
        while stack:
            identifier = stack.pop()
            if identifier in seen or identifier not in entities:
                continue
            seen.add(identifier)
            kind, argument = entities[identifier]
            if kind == "CARTESIAN_POINT":
                value = cartesian_point(argument)
                if value is not None:
                    points.append(value)
                continue
            if kind == "VERTEX_POINT":
                for reference in _REFERENCE.findall(argument):
                    target = entities.get(int(reference))
                    if target and target[0] == "CARTESIAN_POINT":
                        value = cartesian_point(target[1])
                        if value is not None:
                            vertices.append(value)
                continue
            stack.extend(int(r) for r in _REFERENCE.findall(argument))
        if vertices or points:
            vertex_array = np.array(vertices) if vertices else np.empty((0, 3))
            out.append(
                Solid(
                    identifier=root,
                    vertices=vertex_array,
                    points=np.array(points) if points else vertex_array,
                )
            )
    return out


def _ear_clip(polygon: np.ndarray) -> list[tuple[int, int, int]]:
    """Triangles of a simple planar polygon by ear clipping, robust to either winding."""
    count = len(polygon)
    if count < 3:
        return []
    indices = list(range(count))
    x, y = polygon[:, 0], polygon[:, 1]
    area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    sign = 1.0 if area >= 0.0 else -1.0
    out: list[tuple[int, int, int]] = []
    guard = 0
    while len(indices) > 3 and guard < 4 * count:
        guard += 1
        clipped = False
        for k in range(len(indices)):
            a, b, c = (
                indices[k - 1],
                indices[k],
                indices[(k + 1) % len(indices)],
            )
            u = polygon[b] - polygon[a]
            v = polygon[c] - polygon[b]
            if sign * (u[0] * v[1] - u[1] * v[0]) <= 1e-12:
                continue
            triangle = polygon[[a, b, c]]
            others = [i for i in indices if i not in (a, b, c)]
            if others and _any_inside(triangle, polygon[others]):
                continue
            out.append((a, b, c))
            indices.pop(k)
            clipped = True
            break
        if not clipped:
            break
    if len(indices) == 3:
        out.append((indices[0], indices[1], indices[2]))
    return out


def _any_inside(triangle: np.ndarray, points: np.ndarray) -> bool:
    """True if any point lies strictly inside the triangle."""
    a, b, c = triangle
    v0, v1 = c - a, b - a
    v2 = points - a
    dot00, dot01, dot11 = v0 @ v0, v0 @ v1, v1 @ v1
    dot02 = v2 @ v0
    dot12 = v2 @ v1
    denominator = dot00 * dot11 - dot01 * dot01
    if abs(denominator) < 1e-18:
        return False
    u = (dot11 * dot02 - dot01 * dot12) / denominator
    v = (dot00 * dot12 - dot01 * dot02) / denominator
    return bool(np.any((u > 1e-9) & (v > 1e-9) & (u + v < 1.0 - 1e-9)))


def planar_face_triangles(
    path: str | Path, include_curved: bool = True
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Every face of a STEP file triangulated from its own edge loops.
    Curved edges are taken by chord and curved faces by the best-fit plane; counts tallies the approximation."""
    entities = parse_entities(path)

    def loop_vertices(loop_id: int) -> list[int]:
        kind, argument = entities.get(loop_id, ("", ""))
        if kind != "EDGE_LOOP":
            return []
        ordered: list[int] = []
        for edge_id in (int(r) for r in _REFERENCE.findall(argument)):
            edge_kind, edge_argument = entities.get(edge_id, ("", ""))
            if edge_kind != "ORIENTED_EDGE":
                continue
            references = [int(r) for r in _REFERENCE.findall(edge_argument)]
            forward = ".T." in edge_argument
            for curve_id in references:
                curve_kind, curve_argument = entities.get(curve_id, ("", ""))
                if curve_kind != "EDGE_CURVE":
                    continue
                ends = [int(r) for r in _REFERENCE.findall(curve_argument)[:2]]
                if len(ends) == 2:
                    ordered.append(ends[0] if forward else ends[1])
                break
        return ordered

    def vertex_point(vertex_id: int) -> np.ndarray | None:
        kind, argument = entities.get(vertex_id, ("", ""))
        if kind != "VERTEX_POINT":
            return None
        for reference in _REFERENCE.findall(argument):
            target = entities.get(int(reference))
            if target and target[0] == "CARTESIAN_POINT":
                return cartesian_point(target[1])
        return None

    positions: list[np.ndarray] = []
    triangles: list[tuple[int, int, int]] = []
    index_of: dict[int, int] = {}
    counts = {"planar": 0, "chorded": 0, "curved": 0, "degenerate": 0}

    for identifier, (kind, argument) in entities.items():
        if kind != "ADVANCED_FACE":
            continue
        references = [int(r) for r in _REFERENCE.findall(argument)]
        surface = next(
            (r for r in references if entities.get(r, ("",))[0] == "PLANE"), None
        )
        if surface is None and not include_curved:
            counts["curved"] += 1
            continue
        bounds = [
            r
            for r in references
            if entities.get(r, ("",))[0] in ("FACE_OUTER_BOUND", "FACE_BOUND")
        ]
        outer = None
        for bound in bounds:
            if entities[bound][0] == "FACE_OUTER_BOUND" or outer is None:
                loop = next(
                    (
                        int(r)
                        for r in _REFERENCE.findall(entities[bound][1])
                        if entities.get(int(r), ("",))[0] == "EDGE_LOOP"
                    ),
                    None,
                )
                if loop is not None:
                    outer = loop
                    if entities[bound][0] == "FACE_OUTER_BOUND":
                        break
        if outer is None:
            counts["degenerate"] += 1
            continue

        vertex_ids = loop_vertices(outer)
        points = [vertex_point(v) for v in vertex_ids]
        points = [p for p in points if p is not None]
        if len(points) < 3:
            counts["degenerate"] += 1
            continue
        polygon = np.array(points)
        centred = polygon - polygon.mean(axis=0)
        basis = np.linalg.svd(centred, full_matrices=False)[2][:2]
        local = centred @ basis.T
        ears = _ear_clip(local)
        if not ears:
            counts["degenerate"] += 1
            continue
        counts["planar" if surface is not None else "chorded"] += 1
        base_indices = []
        for vertex_id, point in zip(vertex_ids, points, strict=False):
            if vertex_id not in index_of:
                index_of[vertex_id] = len(positions)
                positions.append(point)
            base_indices.append(index_of[vertex_id])
        for a, b, c in ears:
            triangles.append((base_indices[a], base_indices[b], base_indices[c]))

    vertices = (np.array(positions) / 1e3).astype(np.float32)
    return vertices, np.array(triangles, dtype=np.uint32), counts


def all_points(path: str | Path) -> np.ndarray:
    """Every cartesian point of a file, when the solid structure is not needed."""
    out = []
    with open(path, "r", encoding="latin-1", errors="replace") as handle:
        for line in handle:
            if "CARTESIAN_POINT" not in line:
                continue
            value = _TRIPLE.search(line, line.find("CARTESIAN_POINT"))
            if value is not None:
                out.append([float(value.group(k)) for k in (1, 2, 3)])
    return np.array(out)


def minimal_rectangle(planar: np.ndarray) -> tuple[float, float]:
    """Width and height of the smallest-area enclosing rectangle of planar points, by rotating calipers."""
    if len(planar) < 3:
        return float("nan"), float("nan")
    hull = _convex_hull(planar)
    best = (float("inf"), float("nan"), float("nan"))
    for index in range(len(hull)):
        edge = hull[(index + 1) % len(hull)] - hull[index]
        norm = np.linalg.norm(edge)
        if norm < 1e-12:
            continue
        u = edge / norm
        v = np.array([-u[1], u[0]])
        a = hull @ u
        b = hull @ v
        width, height = float(a.max() - a.min()), float(b.max() - b.min())
        if width * height < best[0]:
            best = (width * height, min(width, height), max(width, height))
    return best[1], best[2]


def _convex_hull(planar: np.ndarray) -> np.ndarray:
    """Convex hull by the monotone chain, counter-clockwise."""
    points = np.unique(planar, axis=0)
    if len(points) < 3:
        return points
    order = np.lexsort((points[:, 1], points[:, 0]))
    points = points[order]

    def turn(o, a, b) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def half(sequence):
        chain: list[np.ndarray] = []
        for p in sequence:
            while len(chain) >= 2 and turn(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return np.array(half(points) + half(points[::-1]))


def rings(parts: list[Solid], link_mm: float = 180.0, minimum: int = 20) -> list[np.ndarray]:
    """Group prism solids into coil rings by connected components over their centres."""
    from scipy.spatial import cKDTree

    boxes = [s.vertices for s in parts if len(s.vertices) >= 8]
    centres = np.array([b.mean(axis=0) for b in boxes])
    if not len(centres):
        return []
    parent = list(range(len(centres)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in cKDTree(centres).query_pairs(r=link_mm):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    labels = np.array([find(i) for i in range(len(centres))])
    out = []
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        if len(members) >= minimum:
            out.append(np.vstack([boxes[i] for i in members]))
    return out


def rib_sections(corners: np.ndarray) -> list[tuple[float, float]]:
    """(width, height) of each end rib from its corner pairwise distances, free of sweep shear."""
    if len(corners) != 8:
        return []
    centre = corners.mean(axis=0)
    shifted = corners - centre
    axis = np.linalg.svd(shifted, full_matrices=False)[2][0]
    along = shifted @ axis
    order = np.argsort(along)
    out = []
    for half in (order[:4], order[4:]):
        rib = corners[half]
        distances = np.sort(
            [
                float(np.linalg.norm(rib[i] - rib[j]))
                for i in range(4)
                for j in range(i + 1, 4)
            ]
        )
        width = float(np.mean(distances[0:2]))
        height = float(np.mean(distances[2:4]))
        diagonal = float(np.mean(distances[4:6]))
        # A rib that is not a rectangle fails Pythagoras, and a split that put corners of
        # both ribs in one half fails it too, so the check is the filter.
        if abs(diagonal - float(np.hypot(width, height))) < 0.02 * diagonal:
            out.append((width, height))
    return out


def face_planes(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The brick's two end faces split along its longest axis, both required to pass the rectangle test."""
    if len(corners) != 8:
        return None
    centre = corners.mean(axis=0)
    shifted = corners - centre
    axis = np.linalg.svd(shifted, full_matrices=False)[2][0]
    order = np.argsort(shifted @ axis)
    bottom, top = corners[order[:4]], corners[order[4:]]
    for face in (bottom, top):
        distances = np.sort(
            [
                float(np.linalg.norm(face[i] - face[j]))
                for i in range(4)
                for j in range(i + 1, 4)
            ]
        )
        width = float(np.mean(distances[0:2]))
        height = float(np.mean(distances[2:4]))
        diagonal = float(np.mean(distances[4:6]))
        if abs(diagonal - float(np.hypot(width, height))) > 0.02 * diagonal:
            return None
    return bottom, top


def face_frame(face: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(unit normal, long side, short side) of one four-corner rectangle."""
    spread = face - face.mean(axis=0)
    axes = np.linalg.svd(spread, full_matrices=False)[2]
    sides = np.sort([float(np.ptp(spread @ axes[0])), float(np.ptp(spread @ axes[1]))])
    return axes[2], sides[1], sides[0]


class MeshSections:
    """Exact half-plane chord sections of a triangle mesh and its stellarator images."""

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=float)
        self.triangles = np.asarray(triangles, dtype=np.int64)
        phi = np.arctan2(self.vertices[:, 1], self.vertices[:, 0])
        corner = phi[self.triangles]
        # A triangle straddling the pi branch cut would smear across the angle table;
        # its interval is widened to the whole circle instead.
        spread = corner.max(axis=1) - corner.min(axis=1)
        wraps = spread > np.pi
        self.phi_min = np.where(wraps, -np.pi, corner.min(axis=1))
        self.phi_max = np.where(wraps, np.pi, corner.max(axis=1))

    def section(
        self, angle: float, mirror: bool = False, slab_rad: float = 0.035
    ) -> np.ndarray:
        """(n, 2, 2) chord segments in (R, Z) at one angle; ``mirror`` cuts the stellarator image."""
        cut = -angle if mirror else angle
        cut = float(np.arctan2(np.sin(cut), np.cos(cut)))
        near = (self.phi_min - slab_rad <= cut) & (cut <= self.phi_max + slab_rad)
        if not near.any():
            return np.empty((0, 2, 2))
        triangles = self.triangles[near]
        corners = self.vertices[triangles]
        distance = corners[:, :, 0] * np.sin(cut) - corners[:, :, 1] * np.cos(cut)
        radial = corners[:, :, 0] * np.cos(cut) + corners[:, :, 1] * np.sin(cut)

        points, owners = [], []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            crossing = (distance[:, a] * distance[:, b]) < 0.0
            if not crossing.any():
                continue
            da, db = distance[crossing, a], distance[crossing, b]
            t = da / (da - db)
            r = radial[crossing, a] + t * (radial[crossing, b] - radial[crossing, a])
            z = (
                corners[crossing, a, 2]
                + t * (corners[crossing, b, 2] - corners[crossing, a, 2])
            )
            points.append(np.stack([r, z], axis=1))
            owners.append(np.flatnonzero(crossing))
        if not points:
            return np.empty((0, 2, 2))
        stacked = np.concatenate(points)
        owner = np.concatenate(owners)
        order = np.argsort(owner, kind="stable")
        stacked, owner = stacked[order], owner[order]
        first = np.flatnonzero(np.diff(owner, prepend=-1))
        counts = np.diff(np.append(first, len(owner)))
        starts = first[counts == 2]
        if not len(starts):
            return np.empty((0, 2, 2))
        pairs = np.stack([stacked[starts], stacked[starts + 1]], axis=1)
        pairs = pairs[(pairs[:, :, 0] > 0.0).all(axis=1)]
        if mirror:
            pairs = pairs.copy()
            pairs[:, :, 1] *= -1.0
        return pairs


def segment_displacement(
    points: np.ndarray, segments: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Displacement of each point to its nearest segment, and the distance."""
    if not len(segments):
        return np.full_like(points, np.nan), np.full(len(points), np.inf)
    start = segments[:, 0]
    span = segments[:, 1] - segments[:, 0]
    squared = np.einsum("ij,ij->i", span, span)
    squared = np.where(squared > 0.0, squared, 1.0)
    offset = points[:, None, :] - start[None, :, :]
    t = np.clip(np.einsum("pij,ij->pi", offset, span) / squared[None, :], 0.0, 1.0)
    foot = start[None, :, :] + t[:, :, None] * span[None, :, :]
    distance = np.linalg.norm(points[:, None, :] - foot, axis=2)
    best = np.argmin(distance, axis=1)
    rows = np.arange(len(points))
    return foot[rows, best] - points, distance[rows, best]


def tube_sections(
    cloud: np.ndarray, corners: np.ndarray, bins: int = 72, minimum: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-section width and height along a closed tube, per station perpendicular to the tangent."""
    centre = cloud.mean(axis=0)
    _, _, axes = np.linalg.svd(cloud - centre, full_matrices=False)
    u, v = axes[0], axes[1]

    def angles(points):
        shifted = points - centre
        return np.arctan2(shifted @ v, shifted @ u)

    edges = np.linspace(-np.pi, np.pi, bins + 1)
    which_cloud = np.clip(np.digitize(angles(cloud), edges) - 1, 0, bins - 1)
    which_corner = np.clip(np.digitize(angles(corners), edges) - 1, 0, bins - 1)
    centres = np.full((bins, 3), np.nan)
    for b in range(bins):
        sel = cloud[which_cloud == b]
        if len(sel) >= minimum:
            centres[b] = sel.mean(axis=0)

    widths, heights = [], []
    for b in range(bins):
        if not np.isfinite(centres[b]).all():
            continue
        after = centres[(b + 1) % bins]
        before = centres[(b - 1) % bins]
        if not (np.isfinite(after).all() and np.isfinite(before).all()):
            continue
        tangent = after - before
        norm = np.linalg.norm(tangent)
        if norm < 1e-9:
            continue
        tangent /= norm
        sel = corners[which_corner == b] - centres[b]
        if len(sel) < 4:
            continue
        sel = sel - np.outer(sel @ tangent, tangent)
        basis = np.linalg.svd(sel, full_matrices=False)[2][:2]
        width, height = minimal_rectangle(sel @ basis.T)
        if np.isfinite(width):
            widths.append(width)
            heights.append(height)
    return np.array(widths), np.array(heights)


# -- CAD-constrained multi-view photogrammetry (PnP, triangulation & PBR bake) -----


@dataclasses.dataclass(frozen=True)
class CameraPose:
    """Calibrated pinhole camera pose ``X_cam = R X_world + t`` anchored to 3D CAD fiducials."""

    rotation: np.ndarray  # (3, 3) in SO(3)
    translation_m: np.ndarray  # (3,)
    intrinsics_k: np.ndarray  # (3, 3)
    reprojection_rmse_px: float

    @property
    def camera_center_world_m(self) -> np.ndarray:
        return -(self.rotation.T @ self.translation_m)


@dataclasses.dataclass(frozen=True)
class PhotogrammetricBakeResult:
    """Multi-view specular-filtered RGB radiance and Shape-from-Shading tangent normals."""

    albedo_rgb: np.ndarray  # (N_surf, 3) in [0, 1]
    tangent_normals: np.ndarray  # (N_surf, 3) unit normal perturbation
    coverage_mask: np.ndarray  # (N_surf,) bool
    mean_views_per_vertex: float


def _rodrigues_exp(omega: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(omega))
    if theta < 1.0e-12:
        return np.eye(3) + np.array(
            [[0.0, -omega[2], omega[1]], [omega[2], 0.0, -omega[0]], [-omega[1], omega[0], 0.0]]
        )
    k = omega / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def project_points_3d(points_3d_m: np.ndarray, pose: CameraPose) -> tuple[np.ndarray, np.ndarray]:
    """Project world 3D coordinates ``(N, 3)`` into pixel ``(u, v)`` and camera depth ``z_cam``."""
    pts = np.atleast_2d(np.asarray(points_3d_m, dtype=float))
    x_cam = (pts @ pose.rotation.T) + pose.translation_m[None, :]
    z = x_cam[:, 2]
    z_safe = np.where(np.abs(z) > 1.0e-9, z, 1.0e-9)
    x_norm = x_cam[:, :2] / z_safe[:, None]
    k_mat = pose.intrinsics_k
    u = k_mat[0, 0] * x_norm[:, 0] + k_mat[0, 1] * x_norm[:, 1] + k_mat[0, 2]
    v = k_mat[1, 1] * x_norm[:, 1] + k_mat[1, 2]
    return np.column_stack([u, v]), z


def solve_pnp_dlt_gauss_newton(
    points_3d_m: np.ndarray,
    pixels_uv: np.ndarray,
    intrinsics_k: np.ndarray,
    iterations: int = 20,
) -> CameraPose:
    """Register a 2D photograph onto 3D W7-X CAD fiducials (port flanges, tile corners,
    hall columns) via normalized 12-parameter DLT + SO(3) projection + SE(3) Gauss-Newton."""
    X = np.atleast_2d(np.asarray(points_3d_m, dtype=float))
    uv = np.atleast_2d(np.asarray(pixels_uv, dtype=float))
    K = np.asarray(intrinsics_k, dtype=float)
    if len(X) < 6:
        raise ValueError("DLT PnP registration requires at least 6 non-coplanar 3D-2D correspondences")

    K_inv = np.linalg.inv(K)
    uv_h = np.column_stack([uv, np.ones(len(uv))])
    xy_n = (uv_h @ K_inv.T)[:, :2]

    # Hartley isotropic 3D normalization for conditioned DLT SVD
    x_mean = X.mean(axis=0)
    x_scale = max(float(np.mean(np.linalg.norm(X - x_mean, axis=1))), 1.0e-6) / np.sqrt(3.0)
    Xn = (X - x_mean) / x_scale
    Xh = np.column_stack([Xn, np.ones(len(Xn))])

    A = np.zeros((2 * len(Xn), 12), dtype=float)
    for i in range(len(Xn)):
        A[2 * i, 0:4] = Xh[i]
        A[2 * i, 8:12] = -xy_n[i, 0] * Xh[i]
        A[2 * i + 1, 4:8] = Xh[i]
        A[2 * i + 1, 8:12] = -xy_n[i, 1] * Xh[i]

    _, _, vt = np.linalg.svd(A)
    P_norm = vt[-1].reshape(3, 4)
    # Denormalize [R_raw | t_raw] back to metric world coordinates
    T_norm = np.eye(4)
    T_norm[:3, :3] /= x_scale
    T_norm[:3, 3] = -x_mean / x_scale
    P_metric = P_norm @ T_norm

    M = P_metric[:, :3]
    u_svd, s_svd, vt_svd = np.linalg.svd(M)
    R = u_svd @ vt_svd
    scale = float(np.mean(s_svd))
    if np.linalg.det(R) < 0:
        R = -R
        scale = -scale
    t = P_metric[:, 3] / (scale if abs(scale) > 1.0e-12 else 1.0)
    # Ensure points lie in front of camera (z_cam > 0)
    if float(np.median((X @ R.T)[:, 2] + t[2])) < 0.0:
        R = -R
        t = -t
        if np.linalg.det(R) < 0:
            R[2, :] *= -1.0
            t[2] *= -1.0

    # SE(3) left-perturbation Gauss-Newton bundle refinement on pixel reprojection error
    fx, fy = float(K[0, 0]), float(K[1, 1])
    for _ in range(iterations):
        pose_curr = CameraPose(R, t, K, 0.0)
        uv_pred, z_c = project_points_3d(X, pose_curr)
        res = (uv - uv_pred).ravel()
        xc = (X @ R.T) + t[None, :]
        J = np.zeros((2 * len(X), 6), dtype=float)
        for i in range(len(X)):
            xi, yi, zi = xc[i, 0], xc[i, 1], max(xc[i, 2], 1.0e-6)
            inv_z = 1.0 / zi
            inv_z2 = inv_z * inv_z
            # d(u, v)/d(xc, yc, zc)
            du_dxc = np.array([[fx * inv_z, 0.0, -fx * xi * inv_z2], [0.0, fy * inv_z, -fy * yi * inv_z2]])
            # d(exp([w]_x) xc + dt) / d(w, dt) = [-[xc]_x | I_3]
            dxc_dxi = np.array(
                [
                    [0.0, zi, -yi, 1.0, 0.0, 0.0],
                    [-zi, 0.0, xi, 0.0, 1.0, 0.0],
                    [yi, -xi, 0.0, 0.0, 0.0, 1.0],
                ]
            )
            J[2 * i : 2 * i + 2, :] = du_dxc @ dxc_dxi
        delta = np.linalg.solve(J.T @ J + 1.0e-6 * np.eye(6), J.T @ res)
        dR = _rodrigues_exp(delta[:3])
        R = dR @ R
        t = dR @ t + delta[3:]
        if float(np.linalg.norm(delta)) < 1.0e-9:
            break

    uv_fin, _ = project_points_3d(X, CameraPose(R, t, K, 0.0))
    rmse = float(np.sqrt(np.mean(np.sum((uv - uv_fin) ** 2, axis=1))))
    return CameraPose(rotation=R, translation_m=t, intrinsics_k=K, reprojection_rmse_px=rmse)


def triangulate_multiview_tracks(
    poses: list[CameraPose],
    pixel_tracks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate 3D world coordinates ``(N, 3)`` and reprojection RMSE ``(N,)`` [px] for
    non-CAD hall/in-vessel features across ``M >= 2`` calibrated views ``(M, N, 2)``."""
    if len(poses) < 2:
        raise ValueError("multi-view triangulation requires at least 2 calibrated camera poses")
    tracks = np.asarray(pixel_tracks, dtype=float)  # (M, N, 2)
    m_views, n_pts, _ = tracks.shape
    proj_mats = [p.intrinsics_k @ np.hstack([p.rotation, p.translation_m[:, None]]) for p in poses]

    pts_3d = np.empty((n_pts, 3), dtype=float)
    rmses = np.empty(n_pts, dtype=float)
    for j in range(n_pts):
        A = np.empty((2 * m_views, 4), dtype=float)
        for v_i in range(m_views):
            P = proj_mats[v_i]
            u_px, v_px = tracks[v_i, j]
            A[2 * v_i] = u_px * P[2] - P[0]
            A[2 * v_i + 1] = v_px * P[2] - P[1]
        _, _, vt = np.linalg.svd(A)
        xh = vt[-1]
        pt = xh[:3] / (xh[3] if abs(xh[3]) > 1.0e-12 else 1.0)

        # 5-step Gauss-Newton 3D ray-intersection refinement
        for _ in range(5):
            r_list, j_list = [], []
            for v_i, pose in enumerate(poses):
                uv_p, _ = project_points_3d(pt[None, :], pose)
                r_list.append(tracks[v_i, j] - uv_p[0])
                xc = pose.rotation @ pt + pose.translation_m
                zi = max(float(xc[2]), 1.0e-6)
                fx, fy = float(pose.intrinsics_k[0, 0]), float(pose.intrinsics_k[1, 1])
                du_dxc = np.array(
                    [[fx / zi, 0.0, -fx * xc[0] / (zi * zi)], [0.0, fy / zi, -fy * xc[1] / (zi * zi)]]
                )
                j_list.append(du_dxc @ pose.rotation)
            Jv = np.vstack(j_list)
            rv = np.concatenate(r_list)
            pt = pt + np.linalg.solve(Jv.T @ Jv + 1.0e-8 * np.eye(3), Jv.T @ rv)

        sq_err = []
        for v_i, pose in enumerate(poses):
            uv_p, _ = project_points_3d(pt[None, :], pose)
            sq_err.append(float(np.sum((tracks[v_i, j] - uv_p[0]) ** 2)))
        pts_3d[j] = pt
        rmses[j] = float(np.sqrt(np.mean(sq_err)))
    return pts_3d, rmses


def projective_photogrammetric_bake(
    surface_points_3d: np.ndarray,
    surface_normals_3d: np.ndarray,
    views: list[tuple[CameraPose, np.ndarray]],
    max_reprojection_rmse_px: float = 4.0,
    min_image_dim_px: int = 240,
) -> PhotogrammetricBakeResult:
    """Projectively fuse calibrated high-resolution multi-view RGB images ``(H, W, 3)`` onto
    known 3D CAD vertices, rejecting poorly registered (``reprojection_rmse_px >
    max_reprojection_rmse_px``) or sub-threshold resolution views, suppressing grazing
    specular glare via ``(n . v)^2`` weighting, and leaving uncovered CAD vertices clean."""
    pts = np.atleast_2d(np.asarray(surface_points_3d, dtype=float))
    nrms = np.atleast_2d(np.asarray(surface_normals_3d, dtype=float))
    nrms = nrms / np.maximum(np.linalg.norm(nrms, axis=1, keepdims=True), 1.0e-9)
    n_v = len(pts)

    rgb_acc = np.zeros((n_v, 3), dtype=float)
    grad_acc = np.zeros((n_v, 2), dtype=float)
    w_acc = np.zeros(n_v, dtype=float)
    view_counts = np.zeros(n_v, dtype=float)

    for pose, img in views:
        if pose.reprojection_rmse_px > max_reprojection_rmse_px:
            continue
        arr = np.asarray(img, dtype=float)
        if arr.ndim < 2 or min(arr.shape[0], arr.shape[1]) < min_image_dim_px:
            continue
        if arr.max() > 1.5:
            arr = arr / 255.0
        h_px, w_px = arr.shape[:2]
        luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        gy, gx = np.gradient(luma)

        uv, z_cam = project_points_3d(pts, pose)
        cam_pos = pose.camera_center_world_m
        view_dir = cam_pos[None, :] - pts
        dist = np.maximum(np.linalg.norm(view_dir, axis=1), 1.0e-3)
        view_dir /= dist[:, None]
        cos_inc = np.sum(nrms * view_dir, axis=1)

        ui = np.round(uv[:, 0]).astype(int)
        vi = np.round(uv[:, 1]).astype(int)
        vis = (z_cam > 0.05) & (cos_inc > 0.15) & (ui >= 0) & (ui < w_px) & (vi >= 0) & (vi < h_px)
        if not np.any(vis):
            continue

        # Squared normal-incidence weight suppresses oblique specular highlights on vessel steel
        wt = (cos_inc[vis] ** 2) / (1.0 + 0.05 * (dist[vis] ** 2))
        sampled_rgb = arr[vi[vis], ui[vis], :3]
        # De-weight saturated specular hot-spots (> 0.96 luminance) when multiple views exist
        spec_damp = np.where(np.mean(sampled_rgb, axis=1) > 0.95, 0.15, 1.0)
        wt_eff = wt * spec_damp

        rgb_acc[vis] += sampled_rgb * wt_eff[:, None]
        grad_acc[vis, 0] += gx[vi[vis], ui[vis]] * wt_eff
        grad_acc[vis, 1] += gy[vi[vis], ui[vis]] * wt_eff
        w_acc[vis] += wt_eff
        view_counts[vis] += 1.0

    cov = w_acc > 1.0e-9
    albedo = np.full((n_v, 3), 0.52, dtype=float)
    albedo[cov] = np.clip(rgb_acc[cov] / w_acc[cov, None], 0.0, 1.0)

    t_nrm = np.zeros((n_v, 3), dtype=float)
    t_nrm[:, 2] = 1.0
    if np.any(cov):
        du = -2.4 * grad_acc[cov, 0] / w_acc[cov]
        dv = -2.4 * grad_acc[cov, 1] / w_acc[cov]
        tn = np.column_stack([du, dv, np.ones_like(du)])
        tn /= np.maximum(np.linalg.norm(tn, axis=1, keepdims=True), 1.0e-9)
        t_nrm[cov] = tn

    return PhotogrammetricBakeResult(
        albedo_rgb=albedo,
        tangent_normals=t_nrm,
        coverage_mask=cov,
        mean_views_per_vertex=float(np.mean(view_counts)),
    )
