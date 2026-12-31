"""Geometry closure wrappers, Free-Space Violation Rate (FSVR), and topological manifold verification.

This module provides three core capabilities for PhysCert3D:

1. **Watertight Geometry Closure (3-way + visibility-carved SPR)**:
   - :func:`close_mesh_spr`: Screened Poisson Surface Reconstruction (Open3D / PyMeshLab,
     with pure-NumPy/SciPy FFT Screened Poisson + Marching Tetrahedra fallback).
   - :func:`close_mesh_spr_visibility_carved`: Screened Poisson with observed free-space
     visibility carving to eliminate hallucinated cavity domes while remaining watertight.
   - :func:`close_mesh_gwn_dipole`: Generalized Winding Number (exact Van Oosterom-Strackee
     solid angle for triangle meshes; Barill et al. dipole field for oriented point clouds)
     with Marching Tetrahedra isosurface extraction.
   - :func:`close_mesh_alpha_wrap`: CGAL / PyMeshLab Alpha Wrapping with pure-NumPy/SciPy
     volumetric morphological offset-envelope fallback.

2. **Exact Free-Space Violation Rate (FSVR)**:
   - :func:`compute_fsvr`: Computes the exact fraction of closed mesh triangles whose
     centroids lie inside observed empty training rays, catching Screened Poisson
     hallucinated cavity domes, alongside area-weighted FSVR and exact Möller-Trumbore
     ray-triangle piercing FSVR.

3. **Topological Manifold Verification**:
   - :func:`verify_topological_manifold`: Verifies watertightness (every edge shared by
     exactly 2 oppositely oriented faces), edge and vertex manifoldness, Euler
     characteristic :math:`\\chi = V - E + F`, genus :math:`g = 1 - \\chi / 2`
     (generalized to multi-component meshes), connected components, positive signed
     volume, and exact 3D triangle-triangle self-intersection checks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.fft import fftn, ifftn, fftfreq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------
# Optional third-party geometry backends (graceful fallback in CPU CI)
# ---------------------------------------------------------------------------
try:
    import open3d as o3d  # type: ignore[import-not-found]

    _HAS_OPEN3D = True
except ImportError:
    o3d = None
    _HAS_OPEN3D = False

try:
    import pymeshlab  # type: ignore[import-not-found]

    _HAS_PYMESHLAB = True
except ImportError:
    pymeshlab = None
    _HAS_PYMESHLAB = False

try:
    import trimesh  # type: ignore[import-not-found]

    _HAS_TRIMESH = True
except ImportError:
    trimesh = None
    _HAS_TRIMESH = False



# ===========================================================================
# Data Structures
# ===========================================================================


@dataclass
class ClosureResult:
    """Result returned by watertight mesh closure wrappers."""

    vertices: np.ndarray
    faces: np.ndarray
    method: str
    backend: str
    used_fallback: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize summary metadata (excluding large mesh arrays)."""
        return {
            "method": self.method,
            "backend": self.backend,
            "used_fallback": self.used_fallback,
            "num_vertices": int(len(self.vertices)),
            "num_faces": int(len(self.faces)),
            "metadata": dict(self.metadata),
        }


@dataclass
class FSVRResult:
    """Exact Free-Space Violation Rate (FSVR) diagnostic report."""

    fsvr: float
    area_weighted_fsvr: float
    ray_pierced_fsvr: float
    num_violating_faces: int
    num_pierced_faces: int
    num_total_faces: int
    violating_face_mask: np.ndarray
    violating_face_indices: np.ndarray
    pierced_face_mask: np.ndarray
    min_ray_distance: np.ndarray
    ray_radius_used: float
    depth_margin: float
    ray_set_role: str = "train_carving"
    num_rays_used: int = 0

    def __float__(self) -> float:
        return float(self.fsvr)

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable scalar metrics."""
        return {
            "fsvr": float(self.fsvr),
            "area_weighted_fsvr": float(self.area_weighted_fsvr),
            "ray_pierced_fsvr": float(self.ray_pierced_fsvr),
            "num_violating_faces": int(self.num_violating_faces),
            "num_pierced_faces": int(self.num_pierced_faces),
            "num_total_faces": int(self.num_total_faces),
            "ray_radius_used": float(self.ray_radius_used),
            "depth_margin": float(self.depth_margin),
            "ray_set_role": str(self.ray_set_role),
            "num_rays_used": int(self.num_rays_used),
        }


@dataclass
class ManifoldReport:
    """Comprehensive topological and geometric manifold verification report."""

    is_watertight: bool
    is_edge_manifold: bool
    is_vertex_manifold: bool
    is_manifold: bool
    is_orientable: bool
    num_vertices: int
    num_referenced_vertices: int
    num_edges: int
    num_faces: int
    num_degenerate_faces: int
    num_boundary_edges: int
    num_non_manifold_edges: int
    num_inconsistent_edges: int
    num_non_manifold_vertices: int
    euler_characteristic: int
    genus: Optional[float]
    component_euler_characteristics: List[int]
    component_genera: List[Optional[float]]
    num_components: int
    signed_volume: float
    has_positive_volume: bool
    has_self_intersections: bool
    num_self_intersections: int
    self_intersecting_pairs: List[Tuple[int, int]] = field(default_factory=list)

    @property
    def has_pinch_vertices(self) -> bool:
        """True iff the mesh contains any non-manifold / pinch vertices."""
        return self.num_non_manifold_vertices > 0

    @property
    def is_single_component(self) -> bool:
        """True iff the mesh consists of exactly one connected component."""
        return self.num_components == 1

    @property
    def is_certified_solid(self) -> bool:
        """True iff mesh is a single-component, watertight, edge/vertex-manifold (zero pinch vertices), orientable, positive-volume, non-self-intersecting solid."""
        return (
            self.is_watertight
            and self.is_edge_manifold
            and self.is_vertex_manifold
            and self.is_manifold
            and self.num_non_manifold_vertices == 0
            and self.num_components == 1
            and self.is_orientable
            and self.has_positive_volume
            and not self.has_self_intersections
            and self.num_degenerate_faces == 0
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable dictionary summary."""
        return {
            "is_watertight": self.is_watertight,
            "is_edge_manifold": self.is_edge_manifold,
            "is_vertex_manifold": self.is_vertex_manifold,
            "is_manifold": self.is_manifold,
            "is_orientable": self.is_orientable,
            "is_certified_solid": self.is_certified_solid,
            "is_single_component": self.is_single_component,
            "has_pinch_vertices": self.has_pinch_vertices,
            "num_vertices": self.num_vertices,
            "num_referenced_vertices": self.num_referenced_vertices,
            "num_edges": self.num_edges,
            "num_faces": self.num_faces,
            "num_degenerate_faces": self.num_degenerate_faces,
            "num_boundary_edges": self.num_boundary_edges,
            "num_non_manifold_edges": self.num_non_manifold_edges,
            "num_inconsistent_edges": self.num_inconsistent_edges,
            "num_non_manifold_vertices": self.num_non_manifold_vertices,
            "euler_characteristic": self.euler_characteristic,
            "genus": self.genus,
            "component_euler_characteristics": list(self.component_euler_characteristics),
            "component_genera": list(self.component_genera),
            "num_components": self.num_components,
            "signed_volume": self.signed_volume,
            "has_positive_volume": self.has_positive_volume,
            "has_self_intersections": self.has_self_intersections,
            "num_self_intersections": self.num_self_intersections,
        }


# ===========================================================================
# Mesh Validation & Low-Level Geometric Helpers
# ===========================================================================


def _as_mesh_arrays(
    vertices: np.ndarray, faces: Optional[np.ndarray]
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate and coerce vertices to (V, 3) float64 and faces to (F, 3) int64."""
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"vertices must have shape (V, 3), got {v.shape}")
    if faces is None:
        return v, None
    f = np.asarray(faces, dtype=np.int64)
    if f.size == 0:
        return v, f.reshape(0, 3)
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"faces must have shape (F, 3), got {f.shape}")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError(
            f"face indices out of bounds [0, {len(v) - 1}]: min={f.min()}, max={f.max()}"
        )
    return v, f


def _compute_face_normals_and_areas(
    vertices: np.ndarray, faces: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute unit face normals and triangle areas."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    safe_norms = np.where(norms > 1e-15, norms, 1.0)
    normals = cross / safe_norms[:, None]
    return normals, areas


def _compute_signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact signed volume via the divergence theorem."""
    if len(faces) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    vol6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
    return float(np.sum(vol6) / 6.0)


def _ensure_positive_volume_orientation(
    vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Flip face winding globally if signed volume is negative."""
    if len(faces) == 0:
        return faces
    if _compute_signed_volume(vertices, faces) < 0.0:
        return faces[:, [0, 2, 1]].copy()
    return faces


def _estimate_point_normals(
    points: np.ndarray,
    k: int = 16,
    camera_positions: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate consistently oriented point normals and local area weights.

    Uses local k-NN PCA followed by Hoppe et al. (1992) Minimum Spanning Tree
    (MST) consistent tangent-plane propagation so concave interior walls (e.g.,
    cups and bowls) are not inverted by naive centroid-outward heuristics.
    Each connected MST component is oriented toward observed ``camera_positions``
    when available, or outward at its extremal hull point otherwise.
    """
    n = len(points)
    if n < 3:
        return np.tile(np.array([0.0, 0.0, 1.0]), (n, 1)), np.ones(n, dtype=np.float64)
    k_eff = min(max(k, 4), n)
    tree = cKDTree(points)
    dists, idx = tree.query(points, k=k_eff)

    normals = np.zeros((n, 3), dtype=np.float64)
    areas = np.zeros(n, dtype=np.float64)
    for i in range(n):
        nbrs = points[idx[i]]
        centered = nbrs - nbrs.mean(axis=0)
        cov = centered.T @ centered
        _, evecs = np.linalg.eigh(cov)
        normal = evecs[:, 0]
        n_len = float(np.linalg.norm(normal))
        if n_len > 1e-15:
            normal = normal / n_len
        normals[i] = normal
        r_local = float(np.mean(dists[i, 1:])) if k_eff > 1 else 1e-2
        areas[i] = np.pi * (0.5 * r_local) ** 2

    # Build Riemannian k-NN graph weighted by 1 - |n_i . n_j| + small tie-breaker
    k_mst = min(max(8, k_eff // 2), n)
    rows_g: List[int] = []
    cols_g: List[int] = []
    weights_g: List[float] = []
    for i in range(n):
        ni = normals[i]
        for j_pos in range(1, k_mst):
            j = int(idx[i, j_pos])
            if j == i:
                continue
            w = 1.0 - abs(float(np.dot(ni, normals[j]))) + 1e-6
            rows_g.append(i)
            cols_g.append(j)
            weights_g.append(w)

    cams = (
        np.asarray(camera_positions, dtype=np.float64).reshape(-1, 3)
        if camera_positions is not None and len(camera_positions) > 0
        else None
    )

    if rows_g:
        graph = coo_matrix((weights_g, (rows_g, cols_g)), shape=(n, n))
        mst = minimum_spanning_tree(graph)
        mst_sym = (mst + mst.T).tocsr()
        n_comp, comp_labels = connected_components(mst_sym, directed=False)
        indptr = mst_sym.indptr
        indices = mst_sym.indices

        for c in range(n_comp):
            comp_nodes = np.flatnonzero(comp_labels == c)
            if len(comp_nodes) == 0:
                continue
            # Pick extremal root point (furthest from component centroid)
            c_pts = points[comp_nodes]
            c_mean = c_pts.mean(axis=0)
            ext_local = int(np.argmax(np.sum((c_pts - c_mean) ** 2, axis=1)))
            root = int(comp_nodes[ext_local])

            # Orient root outward at extremal point
            if float(np.dot(normals[root], points[root] - c_mean)) < 0.0:
                normals[root] = -normals[root]

            # BFS along MST to propagate consistent sign across the surface
            visited = np.zeros(n, dtype=bool)
            visited[root] = True
            queue = [root]
            q_head = 0
            while q_head < len(queue):
                u = queue[q_head]
                q_head += 1
                nu = normals[u]
                for ptr in range(indptr[u], indptr[u + 1]):
                    v_nb = int(indices[ptr])
                    if not visited[v_nb]:
                        if float(np.dot(nu, normals[v_nb])) < 0.0:
                            normals[v_nb] = -normals[v_nb]
                        visited[v_nb] = True
                        queue.append(v_nb)

            # Verify component global sign against camera visibility when cameras are provided
            if cams is not None:
                # For each point in component, vote with direction to its nearest camera
                cam_tree = cKDTree(cams)
                _, nearest_cam_idx = cam_tree.query(c_pts, k=1)
                view_dirs = cams[nearest_cam_idx] - c_pts
                dots = np.einsum("ij,ij->i", normals[comp_nodes], view_dirs)
                if float(np.mean(dots >= 0.0)) < 0.5:
                    normals[comp_nodes] = -normals[comp_nodes]

    return normals, areas


def _sample_surface_points(
    vertices: np.ndarray,
    faces: Optional[np.ndarray],
    normals: Optional[np.ndarray] = None,
    target_samples: int = 4096,
    seed: int = 42,
    camera_positions: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return oriented surface points (pts, unit_normals, area_weights) from mesh or point cloud."""
    if faces is not None and len(faces) > 0:
        f_normals, f_areas = _compute_face_normals_and_areas(vertices, faces)
        valid = f_areas > 1e-15
        if not np.any(valid):
            return _sample_surface_points(vertices, None, normals, target_samples, seed, camera_positions=camera_positions)
        valid_faces = faces[valid]
        valid_normals = f_normals[valid]
        valid_areas = f_areas[valid]
        total_area = float(np.sum(valid_areas))

        # Include all triangle centroids plus area-proportional random samples if needed
        centroids = vertices[valid_faces].mean(axis=1)
        if len(valid_faces) >= target_samples:
            return centroids, valid_normals, valid_areas

        rng = np.random.default_rng(seed)
        n_extra = max(0, target_samples - len(valid_faces))
        probs = valid_areas / total_area
        chosen = rng.choice(len(valid_faces), size=n_extra, p=probs)
        r1 = np.sqrt(rng.random(n_extra))
        r2 = rng.random(n_extra)
        w0 = 1.0 - r1
        w1 = r1 * (1.0 - r2)
        w2 = r1 * r2
        tris = vertices[valid_faces[chosen]]
        extra_pts = w0[:, None] * tris[:, 0] + w1[:, None] * tris[:, 1] + w2[:, None] * tris[:, 2]
        extra_normals = valid_normals[chosen]

        pts = np.vstack([centroids, extra_pts])
        nrm = np.vstack([valid_normals, extra_normals])
        weights = np.full(len(pts), total_area / len(pts), dtype=np.float64)
        return pts, nrm, weights

    # Point-cloud path
    if normals is not None:
        nrm = np.asarray(normals, dtype=np.float64)
        if nrm.shape != vertices.shape:
            raise ValueError(f"normals must have shape {vertices.shape}, got {nrm.shape}")
        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm = nrm / np.where(nrm_len > 1e-15, nrm_len, 1.0)
        tree = cKDTree(vertices)
        k_eff = min(8, len(vertices))
        dists, _ = tree.query(vertices, k=k_eff)
        r_local = np.mean(dists[:, 1:], axis=1) if k_eff > 1 else np.ones(len(vertices)) * 1e-2
        weights = np.pi * (0.5 * r_local) ** 2
        return vertices.copy(), nrm, weights

    nrm, weights = _estimate_point_normals(vertices, camera_positions=camera_positions)
    return vertices.copy(), nrm, weights


# ===========================================================================
# Pure-NumPy Watertight Marching Tetrahedra (Zero Ambiguity)
# ===========================================================================

# 6 Kuhn tetrahedra partitioning the unit cube along main diagonal (0 -> 6).
# Every tetrahedron is positively oriented: det([v1-v0, v2-v0, v3-v0]) = +1.
# Corner indices:
# 0:(0,0,0), 1:(1,0,0), 2:(1,1,0), 3:(0,1,0),
# 4:(0,0,1), 5:(1,0,1), 6:(1,1,1), 7:(0,1,1)
_KUHN_TETS = np.array(
    [
        [0, 1, 2, 6],
        [0, 1, 6, 5],
        [0, 3, 6, 2],
        [0, 3, 7, 6],
        [0, 4, 5, 6],
        [0, 4, 6, 7],
    ],
    dtype=np.int64,
)

# Local offsets for the 8 corners of a voxel cube
_CUBE_OFFSETS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int64,
)

# 6 undirected edges of a tetrahedron (local vertex index pairs)
_TET_EDGES = np.array(
    [
        [0, 1],  # edge 0
        [0, 2],  # edge 1
        [0, 3],  # edge 2
        [1, 2],  # edge 3
        [1, 3],  # edge 4
        [2, 3],  # edge 5
    ],
    dtype=np.int64,
)


def _build_mt_lookup_table() -> List[List[Tuple[int, int, int]]]:
    """Build exact outward-oriented triangle table for Marching Tetrahedra.

    Convention: scalar > level is INSIDE; normals point from INSIDE to OUTSIDE.
    Reference positively oriented tetrahedron has vertices:
        v0=(0,0,0), v1=(1,0,0), v2=(0,1,0), v3=(0,0,1), det = +1.
    """
    ref_v = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    edge_mid = 0.5 * (ref_v[_TET_EDGES[:, 0]] + ref_v[_TET_EDGES[:, 1]])
    table: List[List[Tuple[int, int, int]]] = [[] for _ in range(16)]

    for mask in range(1, 15):
        inside = [i for i in range(4) if (mask >> i) & 1]
        outside = [i for i in range(4) if not ((mask >> i) & 1)]
        in_center = ref_v[inside].mean(axis=0)
        out_center = ref_v[outside].mean(axis=0)
        desired_dir = out_center - in_center

        # Find cut edges between inside and outside
        cut_edges: List[int] = []
        for e_idx, (a, b) in enumerate(_TET_EDGES):
            if ((mask >> a) & 1) != ((mask >> b) & 1):
                cut_edges.append(e_idx)

        if len(cut_edges) == 3:
            e0, e1, e2 = cut_edges
            p0, p1, p2 = edge_mid[e0], edge_mid[e1], edge_mid[e2]
            nrm = np.cross(p1 - p0, p2 - p0)
            if np.dot(nrm, desired_dir) < 0.0:
                table[mask] = [(e0, e2, e1)]
            else:
                table[mask] = [(e0, e1, e2)]
        elif len(cut_edges) == 4:
            # Order the 4 edge midpoints cyclically around their mean projected
            # onto the plane orthogonal to desired_dir so the quad is convex.
            pts = edge_mid[cut_edges]
            center = pts.mean(axis=0)
            axis_z = desired_dir / np.linalg.norm(desired_dir)
            tmp = np.array([1.0, 0.0, 0.0]) if abs(axis_z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            axis_x = np.cross(axis_z, tmp)
            axis_x /= np.linalg.norm(axis_x)
            axis_y = np.cross(axis_z, axis_x)
            rel = pts - center
            angles = np.arctan2(rel @ axis_y, rel @ axis_x)
            order = np.argsort(angles)
            c0, c1, c2, c3 = [cut_edges[idx] for idx in order]
            # Split quad into two consistently oriented triangles
            t1 = (c0, c1, c2)
            t2 = (c0, c2, c3)
            # Verify orientation against desired_dir
            n1 = np.cross(edge_mid[t1[1]] - edge_mid[t1[0]], edge_mid[t1[2]] - edge_mid[t1[0]])
            if np.dot(n1, desired_dir) < 0.0:
                t1 = (c0, c2, c1)
                t2 = (c0, c3, c2)
            table[mask] = [t1, t2]
    return table


_MT_TABLE = _build_mt_lookup_table()


def _marching_tetrahedra(
    field: np.ndarray,
    grid_min: np.ndarray,
    grid_max: np.ndarray,
    level: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a guaranteed-watertight, outward-oriented triangle mesh via Marching Tetrahedra.

    Parameters
    ----------
    field : (nx, ny, nz) float64 array
        Scalar field where ``field > level`` denotes the interior of the solid.
    grid_min, grid_max : (3,) float64 arrays
        World-space bounding box of the grid centers.
    level : float
        Isosurface level.

    Returns
    -------
    vertices : (V, 3) float64 array
    faces : (F, 3) int64 array
    """
    nx, ny, nz = field.shape
    if nx < 2 or ny < 2 or nz < 2:
        raise ValueError(f"Grid must be at least 2x2x2, got {field.shape}")

    # Pad with 1-voxel outer border strictly below `level` to guarantee closure
    pad_val = float(min(np.min(field), level) - 1.0)
    padded = np.full((nx + 2, ny + 2, nz + 2), pad_val, dtype=np.float64)
    padded[1:-1, 1:-1, 1:-1] = field
    # Break exact ties on `level` deterministically so no zero-area triangles form
    padded = np.where(padded == level, level - 1e-12, padded)

    step = (grid_max - grid_min) / np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)
    p_min = grid_min - step
    pnx, pny, pnz = padded.shape

    flat_field = padded.ravel()
    inside_flat = flat_field > level

    # Build grid vertex indices for all cells (pnx-1, pny-1, pnz-1)
    gx, gy, gz = np.meshgrid(
        np.arange(pnx - 1, dtype=np.int64),
        np.arange(pny - 1, dtype=np.int64),
        np.arange(pnz - 1, dtype=np.int64),
        indexing="ij",
    )
    # 8 corner flat indices per cell: shape (N_cells, 8)
    stride_x = pny * pnz
    stride_y = pnz
    base = (gx * stride_x + gy * stride_y + gz).ravel()
    corner_offsets = (
        _CUBE_OFFSETS[:, 0] * stride_x
        + _CUBE_OFFSETS[:, 1] * stride_y
        + _CUBE_OFFSETS[:, 2]
    )
    cell_corners = base[:, None] + corner_offsets[None, :]  # (N_cells, 8)

    # Filter to active cells (neither all-inside nor all-outside)
    cell_in = inside_flat[cell_corners]
    cell_sum = cell_in.sum(axis=1)
    active_cells = cell_corners[(cell_sum > 0) & (cell_sum < 8)]
    if len(active_cells) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    # Expand active cells into 6 Kuhn tetrahedra each: shape (N_tets, 4)
    tets = active_cells[:, _KUHN_TETS].reshape(-1, 4)
    tet_in = inside_flat[tets]
    masks = (
        tet_in[:, 0].astype(np.int64)
        | (tet_in[:, 1].astype(np.int64) << 1)
        | (tet_in[:, 2].astype(np.int64) << 2)
        | (tet_in[:, 3].astype(np.int64) << 3)
    )

    active_mask = (masks > 0) & (masks < 15)
    tets = tets[active_mask]
    masks = masks[active_mask]
    if len(tets) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    # Collect triangle edge-key triples (each vertex identified by canonical grid edge (u, v))
    tri_edge_u: List[np.ndarray] = []
    tri_edge_v: List[np.ndarray] = []

    for m in range(1, 15):
        tris = _MT_TABLE[m]
        if not tris:
            continue
        sel = tets[masks == m]
        if len(sel) == 0:
            continue
        for e0, e1, e2 in tris:
            edges_abc = np.stack(
                [
                    sel[:, _TET_EDGES[e0]],
                    sel[:, _TET_EDGES[e1]],
                    sel[:, _TET_EDGES[e2]],
                ],
                axis=1,
            )  # (K, 3, 2)
            u = np.minimum(edges_abc[:, :, 0], edges_abc[:, :, 1])
            v = np.maximum(edges_abc[:, :, 0], edges_abc[:, :, 1])
            tri_edge_u.append(u)
            tri_edge_v.append(v)

    if not tri_edge_u:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    all_u = np.vstack(tri_edge_u)  # (F, 3)
    all_v = np.vstack(tri_edge_v)  # (F, 3)

    # Deduplicate edge vertices using a single int64 key: u * total_grid_verts + v
    total_gv = int(pnx * pny * pnz)
    keys = all_u.ravel() * total_gv + all_v.ravel()
    uniq_keys, inverse = np.unique(keys, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int64)

    # Recover grid coordinates for unique edge endpoints and interpolate linearly
    u_uniq = uniq_keys // total_gv
    v_uniq = uniq_keys % total_gv

    fu = flat_field[u_uniq]
    fv = flat_field[v_uniq]
    denom = fv - fu
    t = np.where(np.abs(denom) > 1e-15, (level - fu) / np.where(np.abs(denom) > 1e-15, denom, 1.0), 0.5)
    t = np.clip(t, 1e-6, 1.0 - 1e-6)

    def _flat_to_xyz(flat_idx: np.ndarray) -> np.ndarray:
        ix = flat_idx // stride_x
        rem = flat_idx % stride_x
        iy = rem // stride_y
        iz = rem % stride_y
        return p_min[None, :] + np.stack([ix, iy, iz], axis=1) * step[None, :]

    pu = _flat_to_xyz(u_uniq)
    pv = _flat_to_xyz(v_uniq)
    vertices = pu + t[:, None] * (pv - pu)

    faces = _ensure_positive_volume_orientation(vertices, faces)
    return vertices, faces


def _make_grid(
    points: np.ndarray, resolution: int, pad_fraction: float = 0.20
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a uniform 3D bounding grid around `points`."""
    bmin = points.min(axis=0)
    bmax = points.max(axis=0)
    span = bmax - bmin
    max_span = float(np.max(span))
    if max_span < 1e-12:
        max_span = 1.0
    pad = pad_fraction * max_span
    center = 0.5 * (bmin + bmax)
    half = 0.5 * max_span + pad
    gmin = center - half
    gmax = center + half
    xs = np.linspace(gmin[0], gmax[0], resolution)
    ys = np.linspace(gmin[1], gmax[1], resolution)
    zs = np.linspace(gmin[2], gmax[2], resolution)
    return gmin, gmax, xs, ys, zs


# ===========================================================================
# 1. Three-Way Watertight Closure Wrappers (+ Visibility-Carved SPR)
# ===========================================================================


def _compute_spr_indicator_field(
    pts: np.ndarray,
    normals: np.ndarray,
    weights: np.ndarray,
    resolution: int = 36,
    pad_fraction: float = 0.25,
    smoothing_sigma: float = 1.2,
    screening_weight: float = 1e-3,
) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Compute a 3D Screened Poisson indicator field via spectral FFT Poisson solve.

    Solves :math:`(-\\Delta + \\alpha)\\chi = -\\nabla \\cdot \\mathbf{V}` where
    :math:`\\mathbf{V}` is the trilinearly splatted inward-pointing surface normal field,
    then sets the isosurface threshold to the weighted average of :math:`\\chi` at the
    input surface samples (Kazhdan & Hoppe 2013).
    """
    gmin, gmax, xs, ys, zs = _make_grid(pts, resolution, pad_fraction=pad_fraction)
    res = resolution
    step = (gmax - gmin) / (res - 1)

    # Trilinear splatting of oriented area-weighted normals onto grid
    coords = (pts - gmin[None, :]) / step[None, :]
    coords = np.clip(coords, 0.0, res - 1.0001)
    i0 = np.floor(coords).astype(np.int64)
    frac = coords - i0

    vec_field = np.zeros((res, res, res, 3), dtype=np.float64)
    # Inward normal = -outward normal so indicator is positive inside
    inward_n = -normals * weights[:, None]

    for dx in (0, 1):
        wx = frac[:, 0] if dx else (1.0 - frac[:, 0])
        ix = i0[:, 0] + dx
        for dy in (0, 1):
            wy = frac[:, 1] if dy else (1.0 - frac[:, 1])
            iy = i0[:, 1] + dy
            for dz in (0, 1):
                wz = frac[:, 2] if dz else (1.0 - frac[:, 2])
                iz = i0[:, 2] + dz
                w = wx * wy * wz
                for c in range(3):
                    np.add.at(vec_field[:, :, :, c], (ix, iy, iz), w * inward_n[:, c])

    # Smooth the splatted vector field (corresponds to finite-depth B-spline basis)
    if smoothing_sigma > 0.0:
        for c in range(3):
            vec_field[:, :, :, c] = ndimage.gaussian_filter(
                vec_field[:, :, :, c], sigma=smoothing_sigma, mode="constant", cval=0.0
            )

    # Spectral divergence & screened Poisson solve: (|k|^2 + alpha) * chi_hat = i k . V_hat
    kx = 2.0 * np.pi * fftfreq(res, d=step[0])
    ky = 2.0 * np.pi * fftfreq(res, d=step[1])
    kz = 2.0 * np.pi * fftfreq(res, d=step[2])
    KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
    k2 = KX**2 + KY**2 + KZ**2

    vx_hat = fftn(vec_field[:, :, :, 0])
    vy_hat = fftn(vec_field[:, :, :, 1])
    vz_hat = fftn(vec_field[:, :, :, 2])

    # Since inward normal points inside, div(inward_n) = -laplacian(chi) -> -i k . V_hat / (k^2 + alpha)
    div_hat = 1j * (KX * vx_hat + KY * vy_hat + KZ * vz_hat)
    denom = k2 + screening_weight
    denom[0, 0, 0] = 1.0
    chi_hat = -div_hat / denom
    chi_hat[0, 0, 0] = 0.0
    chi = np.real(ifftn(chi_hat))

    # Shift so exterior boundary mean is 0, and compute Kazhdan-Hoppe iso-level at samples
    boundary_vals = np.concatenate(
        [
            chi[0, :, :].ravel(),
            chi[-1, :, :].ravel(),
            chi[:, 0, :].ravel(),
            chi[:, -1, :].ravel(),
            chi[:, :, 0].ravel(),
            chi[:, :, -1].ravel(),
        ]
    )
    chi -= float(np.mean(boundary_vals))

    # Trilinearly sample chi at input points to determine iso-level
    sample_vals = ndimage.map_coordinates(chi, coords.T, order=1, mode="nearest")
    iso_level = float(np.average(sample_vals, weights=np.maximum(weights, 1e-12)))

    # Ensure interior has higher value than iso_level; flip sign if normals were inward
    if np.mean(chi > iso_level) > 0.5:
        chi = -chi
        iso_level = -iso_level

    return chi, iso_level, gmin, gmax


def close_mesh_spr(
    vertices: np.ndarray,
    faces: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
    depth: int = 8,
    resolution: int = 36,
    smoothing_sigma: float = 1.2,
    prefer_backend: Optional[str] = None,
    camera_positions: Optional[np.ndarray] = None,
) -> ClosureResult:
    """Close an open mesh or oriented point cloud via Screened Poisson Surface Reconstruction.

    Uses Open3D (``create_from_point_cloud_poisson``) or PyMeshLab when installed,
    and falls back gracefully to a pure-NumPy/SciPy spectral Screened Poisson solver
    with watertight Marching Tetrahedra isosurface extraction in CPU CI.
    """
    v, f = _as_mesh_arrays(vertices, faces)
    pts, nrm, weights = _sample_surface_points(v, f, normals=normals, camera_positions=camera_positions)

    # Backend 1: Open3D
    if _HAS_OPEN3D and prefer_backend in (None, "open3d"):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd.normals = o3d.utility.Vector3dVector(nrm)
        mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd, depth=int(depth)
        )
        out_v = np.asarray(mesh.vertices, dtype=np.float64)
        out_f = _ensure_positive_volume_orientation(
            out_v, np.asarray(mesh.triangles, dtype=np.int64)
        )
        return ClosureResult(
            vertices=out_v,
            faces=out_f,
            method="spr",
            backend="open3d",
            used_fallback=False,
            metadata={"depth": int(depth)},
        )

    # Backend 2: PyMeshLab
    if _HAS_PYMESHLAB and prefer_backend in (None, "pymeshlab"):
        ms = pymeshlab.MeshSet()
        m = pymeshlab.Mesh(vertex_matrix=pts, v_normals_matrix=nrm)
        ms.add_mesh(m, "input")
        ms.generate_surface_reconstruction_screened_poisson(depth=int(depth))
        rec = ms.current_mesh()
        out_v = np.asarray(rec.vertex_matrix(), dtype=np.float64)
        out_f = _ensure_positive_volume_orientation(
            out_v, np.asarray(rec.face_matrix(), dtype=np.int64)
        )
        return ClosureResult(
            vertices=out_v,
            faces=out_f,
            method="spr",
            backend="pymeshlab",
            used_fallback=False,
            metadata={"depth": int(depth)},
        )

    # Fallback: Pure NumPy/SciPy spectral Screened Poisson + Marching Tetrahedra
    chi, iso_level, gmin, gmax = _compute_spr_indicator_field(
        pts, nrm, weights, resolution=resolution, smoothing_sigma=smoothing_sigma
    )
    out_v, out_f = _marching_tetrahedra(chi, gmin, gmax, level=iso_level)
    return ClosureResult(
        vertices=out_v,
        faces=out_f,
        method="spr",
        backend="scipy_fft_spr_marching_tetrahedra",
        used_fallback=True,
        metadata={
            "resolution": int(resolution),
            "smoothing_sigma": float(smoothing_sigma),
            "iso_level": float(iso_level),
        },
    )


def _mark_free_space_voxels(
    gmin: np.ndarray,
    gmax: np.ndarray,
    shape: Tuple[int, int, int],
    train_rays_o: np.ndarray,
    train_rays_d: np.ndarray,
    train_free_depth: np.ndarray,
    depth_margin: float = 0.0,
    carve_radius: Optional[float] = None,
    near_clip: float = 0.0,
) -> np.ndarray:
    """Return a boolean 3D grid mask of voxels lying inside observed empty train rays."""
    rays_o = np.asarray(train_rays_o, dtype=np.float64)
    rays_d = np.asarray(train_rays_d, dtype=np.float64)
    free_d = np.asarray(train_free_depth, dtype=np.float64).ravel()

    d_norm = np.linalg.norm(rays_d, axis=1, keepdims=True)
    rays_d = rays_d / np.where(d_norm > 1e-15, d_norm, 1.0)

    nx, ny, nz = shape
    step = (gmax - gmin) / np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)
    voxel_diag = float(np.linalg.norm(step))
    radius = float(carve_radius) if carve_radius is not None else 0.50 * voxel_diag

    xs = np.linspace(gmin[0], gmax[0], nx)
    ys = np.linspace(gmin[1], gmax[1], ny)
    zs = np.linspace(gmin[2], gmax[2], nz)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    free_mask = np.zeros(len(grid_pts), dtype=bool)
    max_t = free_d - depth_margin
    valid_rays = max_t > near_clip
    if not np.any(valid_rays):
        return free_mask.reshape(shape)

    ro_v = rays_o[valid_rays]
    rd_v = rays_d[valid_rays]
    mt_v = max_t[valid_rays]

    # Process in ray chunks to keep peak memory bounded
    # Patch #11: cap each (N_pts, C) float64 temporary at 2**26 elements (~0.5 GB). Identical to the
    # original chunk=256 for grids <= 64^3; smaller ray chunks for finer grids (thin objects -> 128^3).
    # free_mask is an OR over rays, so the result does not depend on the chunking.
    chunk = int(min(256, max(1, (1 << 26) // max(1, len(grid_pts)))))
    r2 = radius * radius
    for start in range(0, len(ro_v), chunk):
        ro = ro_v[start : start + chunk]  # (C, 3)
        rd = rd_v[start : start + chunk]  # (C, 3)
        mt = mt_v[start : start + chunk]  # (C,)

        # Project grid points onto chunk rays: (N_pts, C)
        # diff = grid_pts[:, None, :] - ro[None, :, :]
        # Use algebraic identities to avoid (N_pts, C, 3) allocation:
        # t = (p - o) . d = p . d - (o . d)
        od = np.einsum("ij,ij->i", ro, rd)  # (C,)
        t = grid_pts @ rd.T - od[None, :]  # (N_pts, C)

        in_range = (t > near_clip) & (t < mt[None, :])
        if not np.any(in_range):
            continue

        # ||(p - o) - t d||^2 = ||p - o||^2 - t^2
        p_norm2 = np.sum(grid_pts * grid_pts, axis=1)[:, None]
        o_norm2 = np.sum(ro * ro, axis=1)[None, :]
        po_dot = grid_pts @ ro.T
        dist2_po = np.maximum(0.0, p_norm2 + o_norm2 - 2.0 * po_dot)
        perp2 = np.maximum(0.0, dist2_po - t * t)

        hit = in_range & (perp2 <= r2)
        free_mask |= np.any(hit, axis=1)

    return free_mask.reshape(shape)


def close_mesh_spr_visibility_carved(
    vertices: np.ndarray,
    faces: Optional[np.ndarray],
    train_rays_o: np.ndarray,
    train_rays_d: np.ndarray,
    train_free_depth: np.ndarray,
    normals: Optional[np.ndarray] = None,
    depth: int = 8,
    resolution: int = 36,
    smoothing_sigma: float = 1.2,
    depth_margin: float = 0.02,
    carve_radius: Optional[float] = None,
    near_clip: float = 0.0,
    camera_positions: Optional[np.ndarray] = None,
    ray_splits: Optional[Sequence[str]] = None,
) -> ClosureResult:
    """Screened Poisson closure with smooth volumetric visibility carving of observed free space.

    Eliminates hallucinated cavity domes (which violate observed empty training rays)
    by applying a continuous signed-distance carving ramp on observed free-space voxels
    before extracting a guaranteed-watertight Marching Tetrahedra isosurface.
    """
    if ray_splits is not None:
        bad = [s for s in ray_splits if s != "train"]
        if bad:
            raise ValueError(
                f"Visibility carving zero-leakage violation: received non-train ray splits {sorted(set(bad))}"
            )

    v, f = _as_mesh_arrays(vertices, faces)
    cams = camera_positions
    if cams is None and len(train_rays_o) > 0:
        cams = np.unique(np.asarray(train_rays_o, dtype=np.float64), axis=0)
    pts, nrm, weights = _sample_surface_points(v, f, normals=normals, camera_positions=cams)

    # First obtain baseline SPR indicator field
    chi, iso_level, gmin, gmax = _compute_spr_indicator_field(
        pts, nrm, weights, resolution=resolution, smoothing_sigma=smoothing_sigma
    )

    # Evaluate baseline SPR FSVR for diagnostic logging
    base_v, base_f = _marching_tetrahedra(chi, gmin, gmax, level=iso_level)
    fsvr_before = (
        compute_fsvr(
            base_v,
            base_f,
            train_rays_o,
            train_rays_d,
            train_free_depth,
            depth_margin=depth_margin,
            ray_splits=ray_splits,
            ray_set_role="train_carving",
        ).fsvr
        if len(base_f) > 0
        else 0.0
    )

    # Carve voxels observed as free space along training rays
    free_voxels = _mark_free_space_voxels(
        gmin,
        gmax,
        chi.shape,
        train_rays_o,
        train_rays_d,
        train_free_depth,
        depth_margin=depth_margin,
        carve_radius=carve_radius,
        near_clip=near_clip,
    )

    # Smooth signed-distance carving ramp (avoids discontinuous cliff & MT sliver faces)
    carved_chi = chi.copy()
    if np.any(free_voxels):
        chi_scale = max(float(np.std(chi)), abs(float(np.max(chi) - iso_level)), 1e-3)
        dist_inside_free = ndimage.distance_transform_edt(free_voxels)
        # Smoothly ramp below iso_level proportional to distance inside carved region
        # so boundary interpolation t lies smoothly in (0, 1) rather than snapping to 1e-6.
        carve_target = iso_level - chi_scale * np.minimum(dist_inside_free / 1.5, 2.0)
        carved_chi = np.where(free_voxels, np.minimum(carved_chi, carve_target), carved_chi)
        # Apply light local smoothing only on the carved transition shell while preserving strict exterior sign
        smoothed = ndimage.gaussian_filter(carved_chi, sigma=0.5, mode="nearest")
        carved_chi = np.where(
            free_voxels,
            np.minimum(smoothed, iso_level - 1e-4 * chi_scale),
            carved_chi,
        )

    out_v, out_f = _marching_tetrahedra(carved_chi, gmin, gmax, level=iso_level)
    fsvr_after = (
        compute_fsvr(
            out_v,
            out_f,
            train_rays_o,
            train_rays_d,
            train_free_depth,
            depth_margin=depth_margin,
            ray_splits=ray_splits,
            ray_set_role="train_carving",
        ).fsvr
        if len(out_f) > 0
        else 0.0
    )

    return ClosureResult(
        vertices=out_v,
        faces=out_f,
        method="spr_visibility_carved",
        backend="scipy_fft_spr_visibility_carved",
        used_fallback=False,
        metadata={
            "resolution": int(resolution),
            "depth": int(depth),
            "num_carved_voxels": int(np.sum(free_voxels)),
            "fsvr_before_carving": float(fsvr_before),
            "fsvr_after_carving": float(fsvr_after),
        },
    )


def _evaluate_gwn_mesh(
    query_pts: np.ndarray, vertices: np.ndarray, faces: np.ndarray, chunk_size: int = 512
) -> np.ndarray:
    """Exact Generalized Winding Number for a triangle mesh (Van Oosterom & Strackee 1983)."""
    v0 = vertices[faces[:, 0]]  # (F, 3)
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    n_q = len(query_pts)
    wn = np.zeros(n_q, dtype=np.float64)

    for start in range(0, n_q, chunk_size):
        q = query_pts[start : start + chunk_size]  # (Q, 3)
        a = v0[None, :, :] - q[:, None, :]  # (Q, F, 3)
        b = v1[None, :, :] - q[:, None, :]
        c = v2[None, :, :] - q[:, None, :]

        la = np.linalg.norm(a, axis=2)
        lb = np.linalg.norm(b, axis=2)
        lc = np.linalg.norm(c, axis=2)

        num = np.einsum("qfi,qfi->qf", a, np.cross(b, c))
        denom = (
            la * lb * lc
            + np.einsum("qfi,qfi->qf", a, b) * lc
            + np.einsum("qfi,qfi->qf", b, c) * la
            + np.einsum("qfi,qfi->qf", c, a) * lb
        )
        solid_angles = 2.0 * np.arctan2(num, denom)
        wn[start : start + chunk_size] = np.sum(solid_angles, axis=1) / (4.0 * np.pi)

    return wn


def _evaluate_gwn_dipole(
    query_pts: np.ndarray,
    pts: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    eps: float = 1e-3,
    chunk_size: int = 512,
) -> np.ndarray:
    """Dipole Generalized Winding Number for oriented point clouds (Barill et al. 2018)."""
    n_q = len(query_pts)
    wn = np.zeros(n_q, dtype=np.float64)
    an = normals * areas[:, None]  # (P, 3)
    eps3 = float(eps) ** 3

    for start in range(0, n_q, chunk_size):
        q = query_pts[start : start + chunk_size]  # (Q, 3)
        diff = pts[None, :, :] - q[:, None, :]  # (Q, P, 3)
        dist2 = np.sum(diff * diff, axis=2)
        denom = np.power(dist2, 1.5) + eps3
        dots = np.einsum("qpi,pi->qp", diff, an)
        wn[start : start + chunk_size] = np.sum(dots / denom, axis=1) / (4.0 * np.pi)

    return wn


def close_mesh_gwn_dipole(
    vertices: np.ndarray,
    faces: Optional[np.ndarray] = None,
    normals: Optional[np.ndarray] = None,
    resolution: int = 32,
    iso_value: float = 0.5,
    dipole_eps: Optional[float] = None,
    use_dipole_for_mesh: bool = False,
    camera_positions: Optional[np.ndarray] = None,
) -> ClosureResult:
    """Close an open mesh or oriented point cloud via Generalized Winding Number / Dipole field.

    For triangle meshes (when ``use_dipole_for_mesh=False``), evaluates the exact
    Van Oosterom-Strackee solid-angle winding number; for point clouds (or when
    ``use_dipole_for_mesh=True``), evaluates the Barill et al. (2018) dipole field.
    Extracts the watertight ``iso_value`` isosurface via Marching Tetrahedra.
    """
    v, f = _as_mesh_arrays(vertices, faces)
    gmin, gmax, xs, ys, zs = _make_grid(v, resolution, pad_fraction=0.22)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    if f is not None and len(f) > 0 and not use_dipole_for_mesh:
        wn_flat = _evaluate_gwn_mesh(grid_pts, v, f)
        mode = "exact_solid_angle_gwn"
    else:
        pts, nrm, areas = _sample_surface_points(v, f, normals=normals, target_samples=2048, camera_positions=camera_positions)
        bbox_diag = float(np.linalg.norm(gmax - gmin))
        eps = float(dipole_eps) if dipole_eps is not None else max(0.015 * bbox_diag, 1e-4)
        wn_flat = _evaluate_gwn_dipole(grid_pts, pts, nrm, areas, eps=eps)
        mode = "dipole_gwn"

    wn_grid = wn_flat.reshape(resolution, resolution, resolution)
    # If input faces/normals were oriented inward, winding number will be negative inside
    if np.abs(np.min(wn_grid)) > np.abs(np.max(wn_grid)) and np.min(wn_grid) < -0.5 * iso_value:
        wn_grid = -wn_grid

    out_v, out_f = _marching_tetrahedra(wn_grid, gmin, gmax, level=float(iso_value))
    return ClosureResult(
        vertices=out_v,
        faces=out_f,
        method="gwn_dipole",
        backend=f"numpy_{mode}_marching_tetrahedra",
        used_fallback=True,
        metadata={
            "mode": mode,
            "resolution": int(resolution),
            "iso_value": float(iso_value),
            "wn_min": float(np.min(wn_grid)),
            "wn_max": float(np.max(wn_grid)),
        },
    )


def close_mesh_alpha_wrap(
    vertices: np.ndarray,
    faces: Optional[np.ndarray] = None,
    alpha: Optional[float] = None,
    offset: Optional[float] = None,
    resolution: int = 36,
    prefer_backend: Optional[str] = None,
) -> ClosureResult:
    """Close an open mesh or point cloud via 3D Alpha Wrapping.

    Uses CGAL ``alpha_wrap_3`` or PyMeshLab ``generate_alpha_wrap`` when installed,
    and falls back gracefully to a pure-NumPy/SciPy volumetric offset-envelope +
    exterior flood-fill + Marching Tetrahedra implementation in CPU CI.
    """
    v, f = _as_mesh_arrays(vertices, faces)
    bbox_diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    if bbox_diag < 1e-12:
        bbox_diag = 1.0
    alpha_val = float(alpha) if alpha is not None else 0.05 * bbox_diag
    offset_val = float(offset) if offset is not None else 0.02 * bbox_diag

    # Backend 1: PyMeshLab Alpha Wrap
    if _HAS_PYMESHLAB and prefer_backend in (None, "pymeshlab"):
        ms = pymeshlab.MeshSet()
        if f is not None and len(f) > 0:
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=v, face_matrix=f), "input")
        else:
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=v), "input")
        alpha_pct = 100.0 * alpha_val / bbox_diag
        offset_pct = 100.0 * offset_val / bbox_diag
        # Phase-3 compat fix: pymeshlab 2023.12.x takes float alpha_fraction/offset_fraction;
        # pymeshlab >= 2025.7 takes alpha/offset as PercentageValue. Same values either way.
        try:
            ms.generate_alpha_wrap(
                alpha_fraction=alpha_val / bbox_diag,
                offset_fraction=offset_val / bbox_diag,
            )
        except Exception:  # newer API
            ms.generate_alpha_wrap(
                alpha=pymeshlab.PercentageValue(alpha_pct),
                offset=pymeshlab.PercentageValue(offset_pct),
            )
        rec = ms.current_mesh()
        out_v = np.asarray(rec.vertex_matrix(), dtype=np.float64)
        out_f = _ensure_positive_volume_orientation(
            out_v, np.asarray(rec.face_matrix(), dtype=np.int64)
        )
        return ClosureResult(
            vertices=out_v,
            faces=out_f,
            method="alpha_wrap",
            backend="pymeshlab",
            used_fallback=False,
            metadata={"alpha": alpha_val, "offset": offset_val},
        )

    # Fallback: Volumetric Morphological Alpha-Wrap Envelope + Exterior Flood-Fill
    pts, _, _ = _sample_surface_points(v, f, target_samples=4096)
    gmin, gmax, xs, ys, zs = _make_grid(pts, resolution, pad_fraction=0.25)
    step = float((gmax[0] - gmin[0]) / (resolution - 1))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    tree = cKDTree(pts)
    dists, _ = tree.query(grid_pts, k=1)
    dist_grid = dists.reshape(resolution, resolution, resolution)

    # 1. Offset shell around input surface (at least 1.1 voxels thick so it has no pinholes)
    eff_offset = max(offset_val, 1.15 * step)
    shell = dist_grid <= eff_offset

    # 2. Morphological closing of radius ~alpha to bridge gaps smaller than alpha
    alpha_vox = max(1, int(round(alpha_val / step)))
    if alpha_vox > 0:
        # Spherical structuring element of radius alpha_vox (capped for CPU speed)
        r_cap = min(alpha_vox, max(1, resolution // 6))
        grid_r = np.arange(-r_cap, r_cap + 1)
        sx, sy, sz = np.meshgrid(grid_r, grid_r, grid_r, indexing="ij")
        struct = (sx * sx + sy * sy + sz * sz) <= (r_cap * r_cap)
        closed_shell = ndimage.binary_closing(shell, structure=struct)
    else:
        closed_shell = shell

    # 3. Flood-fill exterior from the 6 faces of the bounding grid to seal interior volume
    empty = ~closed_shell
    labeled, _ = ndimage.label(empty)
    border_labels = np.unique(
        np.concatenate(
            [
                labeled[0, :, :].ravel(),
                labeled[-1, :, :].ravel(),
                labeled[:, 0, :].ravel(),
                labeled[:, -1, :].ravel(),
                labeled[:, :, 0].ravel(),
                labeled[:, :, -1].ravel(),
            ]
        )
    )
    border_labels = border_labels[border_labels > 0]
    exterior = np.isin(labeled, border_labels)
    solid = ~exterior

    # 4. Signed distance field (positive inside) and watertight Marching Tetrahedra extraction
    dist_in = ndimage.distance_transform_edt(solid) * step
    dist_out = ndimage.distance_transform_edt(~solid) * step
    sdf = dist_in - dist_out

    out_v, out_f = _marching_tetrahedra(sdf, gmin, gmax, level=0.0)
    return ClosureResult(
        vertices=out_v,
        faces=out_f,
        method="alpha_wrap",
        backend="scipy_volumetric_alpha_wrap_marching_tetrahedra",
        used_fallback=True,
        metadata={
            "alpha": alpha_val,
            "offset": eff_offset,
            "resolution": int(resolution),
        },
    )


# ===========================================================================
# 2. Exact Free-Space Violation Rate (FSVR)
# ===========================================================================


def _moller_trumbore_ray_segments(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    rays_o: np.ndarray,
    rays_d: np.ndarray,
    t_min: float,
    t_max: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """Exact Möller-Trumbore intersection: returns boolean mask of faces pierced by any ray segment."""
    n_faces = len(v0)
    pierced = np.zeros(n_faces, dtype=bool)
    if n_faces == 0 or len(rays_o) == 0:
        return pierced

    e1 = v1 - v0  # (F, 3)
    e2 = v2 - v0  # (F, 3)
    eps = 1e-12

    for start in range(0, len(rays_o), chunk_size):
        ro = rays_o[start : start + chunk_size]  # (R, 3)
        rd = rays_d[start : start + chunk_size]  # (R, 3)
        tmax = t_max[start : start + chunk_size]  # (R,)

        # Only test faces not yet marked pierced
        rem_idx = np.flatnonzero(~pierced)
        if len(rem_idx) == 0:
            break

        v0_r = v0[rem_idx]  # (K, 3)
        e1_r = e1[rem_idx]
        e2_r = e2[rem_idx]

        # h = rd x e2: shape (K, R, 3)
        # Process over faces in sub-chunks if K * R is large
        f_chunk = max(1, min(len(rem_idx), 512))
        for f0 in range(0, len(rem_idx), f_chunk):
            sub_idx = rem_idx[f0 : f0 + f_chunk]
            fv0 = v0_r[f0 : f0 + f_chunk]  # (Fc, 3)
            fe1 = e1_r[f0 : f0 + f_chunk]
            fe2 = e2_r[f0 : f0 + f_chunk]

            # Cross(rd[None, :, :], fe2[:, None, :]) -> (Fc, R, 3)
            h = np.cross(rd[None, :, :], fe2[:, None, :])
            a = np.einsum("fi,fri->fr", fe1, h)
            valid = np.abs(a) > eps
            inv_a = np.where(valid, 1.0 / np.where(valid, a, 1.0), 0.0)

            s = ro[None, :, :] - fv0[:, None, :]  # (Fc, R, 3)
            u = inv_a * np.einsum("fri,fri->fr", s, h)
            valid &= (u >= 0.0) & (u <= 1.0)

            q = np.cross(s, fe1[:, None, :])
            v_bary = inv_a * np.einsum("ri,fri->fr", rd, q)
            valid &= (v_bary >= 0.0) & (u + v_bary <= 1.0)

            t = inv_a * np.einsum("fi,fri->fr", fe2, q)
            hit = valid & (t > t_min) & (t < tmax[None, :])
            pierced[sub_idx] |= np.any(hit, axis=1)

    return pierced


def compute_fsvr(
    vertices: np.ndarray,
    faces: np.ndarray,
    train_rays_o: np.ndarray,
    train_rays_d: np.ndarray,
    train_free_depth: np.ndarray,
    *,
    ray_radius: Optional[float] = None,
    cone_half_angle_rad: float = 0.0,
    depth_margin: float = 1e-3,
    near_clip: float = 0.0,
    compute_ray_pierced: bool = True,
    ray_splits: Optional[Sequence[str]] = None,
    allowed_splits: Tuple[str, ...] = ("train",),
    ray_set_role: str = "train_carving",
) -> FSVRResult:
    """Compute exact Free-Space Violation Rate (FSVR) for a closed triangle mesh.

    FSVR is defined as the fraction of closed-mesh triangles whose centroids lie
    inside the observed empty segments of training rays:
    :math:`t_{\\text{near}} < (c_f - o_r) \\cdot \\hat{d}_r < d_r - \\delta` and
    :math:`d_{\\perp}(c_f, r) \\le \\tau + t \\tan(\\theta)`.

    This metric directly catches hallucinated Screened Poisson cavity domes that
    bridge across open regions previously observed to be empty in training views.

    Parameters
    ----------
    vertices : (V, 3) array_like
        Mesh vertex coordinates.
    faces : (F, 3) array_like
        Triangle vertex indices.
    train_rays_o : (R, 3) array_like
        Training ray origins.
    train_rays_d : (R, 3) array_like
        Training ray directions (automatically normalized).
    train_free_depth : (R,) array_like
        Observed free-space depth along each ray (surface hit distance or far bound).
    ray_radius : float, optional
        Transverse tube radius around each ray. If ``None``, defaults to
        ``max(0.5 * median_edge_length, 1e-4 * bbox_diag)``.
    cone_half_angle_rad : float, default 0.0
        Optional perspective pixel-cone half-angle in radians added to ``ray_radius``.
    depth_margin : float, default 1e-3
        Safety margin subtracted from ``train_free_depth`` so true surface triangles
        near ``t = train_free_depth`` are not falsely flagged.
    near_clip : float, default 0.0
        Minimum ray parameter ``t`` considered observed empty space.
    compute_ray_pierced : bool, default True
        Also compute exact Möller-Trumbore ray-segment triangle piercing FSVR.

    Returns
    -------
    FSVRResult
        Detailed FSVR report (supports ``float(result)`` returning ``result.fsvr``).
    """
    v, f = _as_mesh_arrays(vertices, faces)
    assert f is not None

    n_faces = len(f)
    if n_faces == 0:
        empty_bool = np.zeros(0, dtype=bool)
        return FSVRResult(
            fsvr=0.0,
            area_weighted_fsvr=0.0,
            ray_pierced_fsvr=0.0,
            num_violating_faces=0,
            num_pierced_faces=0,
            num_total_faces=0,
            violating_face_mask=empty_bool,
            violating_face_indices=np.zeros(0, dtype=np.int64),
            pierced_face_mask=empty_bool,
            min_ray_distance=np.zeros(0, dtype=np.float64),
            ray_radius_used=0.0,
            depth_margin=float(depth_margin),
            ray_set_role=str(ray_set_role),
            num_rays_used=0,
        )

    rays_o = np.asarray(train_rays_o, dtype=np.float64)
    rays_d = np.asarray(train_rays_d, dtype=np.float64)
    free_d = np.asarray(train_free_depth, dtype=np.float64).ravel()

    if rays_o.ndim != 2 or rays_o.shape[1] != 3:
        raise ValueError(f"train_rays_o must have shape (R, 3), got {rays_o.shape}")
    if rays_d.shape != rays_o.shape:
        raise ValueError(f"train_rays_d shape {rays_d.shape} != train_rays_o shape {rays_o.shape}")
    if len(free_d) != len(rays_o):
        raise ValueError(f"train_free_depth length {len(free_d)} != num rays {len(rays_o)}")
    if ray_splits is not None:
        if len(ray_splits) != len(rays_o):
            raise ValueError(f"ray_splits length {len(ray_splits)} != num rays {len(rays_o)}")
        disallowed = sorted({str(s) for s in ray_splits if str(s) not in allowed_splits})
        if disallowed:
            raise ValueError(
                f"FSVR zero-leakage violation ({ray_set_role}): "
                f"ray_splits contains disallowed splits {disallowed}; allowed={allowed_splits}"
            )

    d_norm = np.linalg.norm(rays_d, axis=1, keepdims=True)
    rays_d = rays_d / np.where(d_norm > 1e-15, d_norm, 1.0)

    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0
    _, areas = _compute_face_normals_and_areas(v, f)

    if ray_radius is None:
        e01 = np.linalg.norm(v1 - v0, axis=1)
        e12 = np.linalg.norm(v2 - v1, axis=1)
        e20 = np.linalg.norm(v0 - v2, axis=1)
        median_edge = float(np.median(np.concatenate([e01, e12, e20])))
        bbox_diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
        eff_radius = max(0.5 * median_edge, 1e-4 * max(bbox_diag, 1.0))
    else:
        eff_radius = float(ray_radius)

    tan_half = float(np.tan(cone_half_angle_rad)) if cone_half_angle_rad > 0.0 else 0.0
    t_max = free_d - float(depth_margin)
    valid_rays = t_max > near_clip

    violating = np.zeros(n_faces, dtype=bool)
    min_dist = np.full(n_faces, np.inf, dtype=np.float64)

    if np.any(valid_rays):
        ro_v = rays_o[valid_rays]
        rd_v = rays_d[valid_rays]
        tm_v = t_max[valid_rays]

        c_norm2 = np.sum(centroids * centroids, axis=1)[:, None]  # (F, 1)
        # Patch #11b: cap each (F, C) float64 temporary at 2**26 elements (~0.5 GB). Identical to the
        # original chunk=512 for meshes <= 131072 faces. Violating/pierced masks and all FSVR scalars are
        # chunk-invariant (verified bit-identical); min_ray_distance may differ at ~1e-13 m (BLAS blocking)
        # and is not used by any downstream metric.
        chunk = int(min(512, max(1, (1 << 26) // max(1, len(centroids)))))
        for start in range(0, len(ro_v), chunk):
            ro = ro_v[start : start + chunk]  # (C, 3)
            rd = rd_v[start : start + chunk]  # (C, 3)
            tm = tm_v[start : start + chunk]  # (C,)

            od = np.einsum("ij,ij->i", ro, rd)
            t = centroids @ rd.T - od[None, :]  # (F, C)
            in_seg = (t > near_clip) & (t < tm[None, :])
            if not np.any(in_seg):
                continue

            o_norm2 = np.sum(ro * ro, axis=1)[None, :]
            co_dot = centroids @ ro.T
            dist2_co = np.maximum(0.0, c_norm2 + o_norm2 - 2.0 * co_dot)
            perp = np.sqrt(np.maximum(0.0, dist2_co - t * t))

            # Update closest observed empty ray distance for centroids in-segment
            masked_perp = np.where(in_seg, perp, np.inf)
            min_dist = np.minimum(min_dist, np.min(masked_perp, axis=1))

            thresh = eff_radius + tan_half * np.maximum(t, 0.0)
            violating |= np.any(in_seg & (perp <= thresh), axis=1)

        if compute_ray_pierced:
            pierced = _moller_trumbore_ray_segments(
                v0, v1, v2, ro_v, rd_v, near_clip, tm_v
            )
        else:
            pierced = np.zeros(n_faces, dtype=bool)
    else:
        pierced = np.zeros(n_faces, dtype=bool)

    num_viol = int(np.sum(violating))
    num_pierced = int(np.sum(pierced))
    total_area = float(np.sum(areas))
    area_fsvr = (
        float(np.sum(areas[violating]) / total_area) if total_area > 1e-15 else 0.0
    )

    return FSVRResult(
        fsvr=float(num_viol / n_faces),
        area_weighted_fsvr=area_fsvr,
        ray_pierced_fsvr=float(num_pierced / n_faces),
        num_violating_faces=num_viol,
        num_pierced_faces=num_pierced,
        num_total_faces=n_faces,
        violating_face_mask=violating,
        violating_face_indices=np.flatnonzero(violating).astype(np.int64),
        pierced_face_mask=pierced,
        min_ray_distance=min_dist,
        ray_radius_used=eff_radius,
        depth_margin=float(depth_margin),
        ray_set_role=str(ray_set_role),
        num_rays_used=int(np.sum(valid_rays)),
    )


# ===========================================================================
# 3. Topological Manifold Verification & Exact Self-Intersection Check
# ===========================================================================


def _segment_intersects_triangle(
    p0: np.ndarray,
    p1: np.ndarray,
    t0: np.ndarray,
    t1: np.ndarray,
    t2: np.ndarray,
    eps: float = 1e-10,
    strict_endpoints: bool = False,
) -> bool:
    """Exact 3D segment [p0, p1] vs triangle (t0, t1, t2) intersection test."""
    d = p1 - p0
    e1 = t1 - t0
    e2 = t2 - t0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < eps:
        return False
    inv_a = 1.0 / a
    s = p0 - t0
    u = inv_a * float(np.dot(s, h))
    if u < -eps or u > 1.0 + eps:
        return False
    q = np.cross(s, e1)
    v = inv_a * float(np.dot(d, q))
    if v < -eps or u + v > 1.0 + eps:
        return False
    t = inv_a * float(np.dot(e2, q))
    if strict_endpoints:
        return eps < t < 1.0 - eps
    return -eps <= t <= 1.0 + eps


def _coplanar_triangles_overlap(
    tri_a: np.ndarray, tri_b: np.ndarray, normal: np.ndarray, eps: float = 1e-10
) -> bool:
    """2D Separating Axis Theorem (SAT) test for two coplanar 3D triangles."""
    # Project onto the 2D coordinate plane with largest normal component
    drop = int(np.argmax(np.abs(normal)))
    keep = [i for i in range(3) if i != drop]
    pa = tri_a[:, keep]
    pb = tri_b[:, keep]

    for poly in (pa, pb):
        for i in range(3):
            edge = poly[(i + 1) % 3] - poly[i]
            axis = np.array([-edge[1], edge[0]], dtype=np.float64)
            norm = float(np.hypot(axis[0], axis[1]))
            if norm < eps:
                continue
            axis /= norm
            proj_a = pa @ axis
            proj_b = pb @ axis
            if proj_a.max() < proj_b.min() - eps or proj_b.max() < proj_a.min() - eps:
                return False
    return True


def _coplanar_1shared_triangles_overlap(
    s_pt: np.ndarray,
    a1: np.ndarray,
    b1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    normal: np.ndarray,
    eps: float = 1e-10,
) -> bool:
    """Check whether two coplanar triangles (S, A1, B1) and (S, A2, B2) overlap beyond S."""
    drop = int(np.argmax(np.abs(normal)))
    keep = [i for i in range(3) if i != drop]
    s = s_pt[keep]
    p1 = a1[keep] - s
    q1 = b1[keep] - s
    p2 = a2[keep] - s
    q2 = b2[keep] - s

    def _cross2(u: np.ndarray, v: np.ndarray) -> float:
        return float(u[0] * v[1] - u[1] * v[0])

    def _pt_in_tri_excluding_origin(pt: np.ndarray, u: np.ndarray, v: np.ndarray) -> bool:
        # Barycentric coords of pt in triangle (0, u, v)
        denom = _cross2(u, v)
        if abs(denom) < eps:
            return False
        alpha = _cross2(pt, v) / denom
        beta = _cross2(u, pt) / denom
        return (alpha >= -eps) and (beta >= -eps) and (alpha + beta <= 1.0 + eps) and (alpha + beta > eps)

    def _seg_intersect_2d(u0: np.ndarray, u1: np.ndarray, v0: np.ndarray, v1: np.ndarray) -> bool:
        du = u1 - u0
        dv = v1 - v0
        denom = _cross2(du, dv)
        if abs(denom) < eps:
            return False
        diff = v0 - u0
        t = _cross2(diff, dv) / denom
        u = _cross2(diff, du) / denom
        return (-eps <= t <= 1.0 + eps) and (-eps <= u <= 1.0 + eps)

    # Test non-shared vertices and midpoints of opposite edges inside the other triangle
    for pt in (p1, q1, 0.5 * (p1 + q1)):
        if _pt_in_tri_excluding_origin(pt, p2, q2):
            return True
    for pt in (p2, q2, 0.5 * (p2 + q2)):
        if _pt_in_tri_excluding_origin(pt, p1, q1):
            return True

    # Test opposite edge vs all 3 edges of the other triangle
    o = np.zeros(2, dtype=np.float64)
    for e_start, e_end in ((o, p2), (o, q2), (p2, q2)):
        if _seg_intersect_2d(p1, q1, e_start, e_end):
            return True
    for e_start, e_end in ((o, p1), (o, q1), (p1, q1)):
        if _seg_intersect_2d(p2, q2, e_start, e_end):
            return True
    return False


def _triangles_intersect_exact(
    vertices: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    eps: float = 1e-10,
) -> bool:
    """Exact 3D triangle-triangle intersection test handling 0, 1, or 2 shared vertices."""
    shared = set(int(x) for x in f1).intersection(int(x) for x in f2)
    n_shared = len(shared)
    if n_shared == 3:
        return True  # Duplicate / overlapping identical triangle

    t1 = vertices[f1]
    t2 = vertices[f2]

    if n_shared == 2:
        # Adjacent faces sharing an edge: intersect improperly iff coplanar and folded
        shared_list = list(shared)
        p_a = vertices[shared_list[0]]
        p_b = vertices[shared_list[1]]
        opp1 = [int(x) for x in f1 if int(x) not in shared][0]
        opp2 = [int(x) for x in f2 if int(x) not in shared][0]
        v_o1 = vertices[opp1]
        v_o2 = vertices[opp2]
        n1 = np.cross(p_b - p_a, v_o1 - p_a)
        n2 = np.cross(p_b - p_a, v_o2 - p_a)
        l1 = float(np.linalg.norm(n1))
        l2 = float(np.linalg.norm(n2))
        if l1 < eps or l2 < eps:
            return False
        cos_ang = float(np.dot(n1, n2) / (l1 * l2))
        # Folded back onto each other (dihedral angle ~0, same half-plane)
        return cos_ang > 1.0 - 1e-8

    if n_shared == 1:
        # Share one vertex: improper intersection iff opposite edge pierces the other triangle
        # OR triangles are coplanar and overlap beyond the single shared vertex.
        s_v = next(iter(shared))
        opp1 = [int(x) for x in f1 if int(x) != s_v]
        opp2 = [int(x) for x in f2 if int(x) != s_v]
        if _segment_intersects_triangle(
            vertices[opp1[0]], vertices[opp1[1]], t2[0], t2[1], t2[2], eps=eps, strict_endpoints=False
        ):
            return True
        if _segment_intersects_triangle(
            vertices[opp2[0]], vertices[opp2[1]], t1[0], t1[1], t1[2], eps=eps, strict_endpoints=False
        ):
            return True
        # Check coplanar 1-shared-vertex overlap (missed by _segment_intersects_triangle)
        n1_c = np.cross(t1[1] - t1[0], t1[2] - t1[0])
        l1_c = float(np.linalg.norm(n1_c))
        n2_c = np.cross(t2[1] - t2[0], t2[2] - t2[0])
        l2_c = float(np.linalg.norm(n2_c))
        if l1_c >= eps and l2_c >= eps:
            n1_u = n1_c / l1_c
            if np.all(np.abs((t2 - t1[0]) @ n1_u) <= eps):
                return _coplanar_1shared_triangles_overlap(
                    vertices[s_v],
                    vertices[opp1[0]],
                    vertices[opp1[1]],
                    vertices[opp2[0]],
                    vertices[opp2[1]],
                    n1_u,
                    eps=eps,
                )
        return False

    # 0 shared vertices: full plane-separation + edge-triangle + coplanar SAT test
    n1 = np.cross(t1[1] - t1[0], t1[2] - t1[0])
    l1 = float(np.linalg.norm(n1))
    if l1 < eps:
        return False
    n1 /= l1
    d2 = (t2 - t1[0]) @ n1
    if np.all(d2 > eps) or np.all(d2 < -eps):
        return False

    n2 = np.cross(t2[1] - t2[0], t2[2] - t2[0])
    l2 = float(np.linalg.norm(n2))
    if l2 < eps:
        return False
    n2 /= l2
    d1 = (t1 - t2[0]) @ n2
    if np.all(d1 > eps) or np.all(d1 < -eps):
        return False

    # Coplanar case
    if np.all(np.abs(d2) <= eps):
        return _coplanar_triangles_overlap(t1, t2, n1, eps=eps)

    # Non-coplanar: check if any edge of t1 intersects t2 or any edge of t2 intersects t1
    for i in range(3):
        if _segment_intersects_triangle(t1[i], t1[(i + 1) % 3], t2[0], t2[1], t2[2], eps=eps):
            return True
        if _segment_intersects_triangle(t2[i], t2[(i + 1) % 3], t1[0], t1[1], t1[2], eps=eps):
            return True
    return False


def _detect_self_intersections(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_pairs: int = 1000,
) -> List[Tuple[int, int]]:
    """Detect self-intersecting triangle pairs via X-axis AABB sweep-and-prune + exact test."""
    n_faces = len(faces)
    if n_faces < 2:
        return []

    tris = vertices[faces]  # (F, 3, 3)
    bmin = tris.min(axis=1)  # (F, 3)
    bmax = tris.max(axis=1)  # (F, 3)
    tol = 1e-10

    order = np.argsort(bmin[:, 0], kind="mergesort")
    bmin_s = bmin[order]
    bmax_s = bmax[order]

    intersections: List[Tuple[int, int]] = []
    # Sweep-and-prune along X-axis
    for i in range(n_faces):
        x_max_i = bmax_s[i, 0] + tol
        # Binary search upper bound on bmin_s[:, 0]
        j_end = int(np.searchsorted(bmin_s[:, 0], x_max_i, side="right"))
        if j_end <= i + 1:
            continue

        # Vectorized Y and Z AABB overlap filter for candidates j in [i+1, j_end)
        cand_min = bmin_s[i + 1 : j_end]
        cand_max = bmax_s[i + 1 : j_end]
        yz_overlap = (
            (cand_min[:, 1] <= bmax_s[i, 1] + tol)
            & (cand_max[:, 1] >= bmin_s[i, 1] - tol)
            & (cand_min[:, 2] <= bmax_s[i, 2] + tol)
            & (cand_max[:, 2] >= bmin_s[i, 2] - tol)
        )
        rel_hits = np.flatnonzero(yz_overlap)
        if len(rel_hits) == 0:
            continue

        fi = int(order[i])
        f_i = faces[fi]
        for rel in rel_hits:
            fj = int(order[i + 1 + int(rel)])
            f_j = faces[fj]
            if _triangles_intersect_exact(vertices, f_i, f_j):
                pair = (min(fi, fj), max(fi, fj))
                intersections.append(pair)
                if len(intersections) >= max_pairs:
                    return intersections

    return intersections


def _count_non_manifold_vertices(faces: np.ndarray, n_vertices: int) -> int:
    """Count vertices whose incident face link is disconnected or has branching (>2 edges/node)."""
    if len(faces) == 0:
        return 0
    # For each vertex v, collect the opposite edges (a, b) in faces incident to v
    links: Dict[int, List[Tuple[int, int]]] = {}
    for f in faces:
        i, j, k = int(f[0]), int(f[1]), int(f[2])
        if i == j or j == k or k == i:
            continue
        links.setdefault(i, []).append((j, k))
        links.setdefault(j, []).append((k, i))
        links.setdefault(k, []).append((i, j))

    non_manifold = 0
    for _, edges in links.items():
        adj: Dict[int, List[int]] = {}
        for a, b in edges:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        # In a 2-manifold vertex link, every link node has degree 1 or 2,
        # and the link graph must have exactly 1 connected component.
        if any(len(nbrs) > 2 for nbrs in adj.values()):
            non_manifold += 1
            continue
        # BFS to check single connected component of the link
        visited = set()
        start = next(iter(adj))
        stack = [start]
        while stack:
            curr = stack.pop()
            if curr in visited:
                continue
            visited.add(curr)
            for nb in adj[curr]:
                if nb not in visited:
                    stack.append(nb)
        if len(visited) != len(adj):
            non_manifold += 1
    return non_manifold


def verify_topological_manifold(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    check_self_intersections: bool = True,
    max_self_intersection_pairs: int = 1000,
) -> ManifoldReport:
    """Verify topological manifoldness, watertightness, Euler characteristic, genus, volume, and self-intersections.

    Checks:
    - **Watertightness**: every undirected edge is shared by exactly 2 oppositely oriented faces.
    - **Edge & vertex manifoldness**: no edge with >2 incident faces and no pinch vertices.
    - **Euler characteristic**: :math:`\\chi = V - E + F` (computed over referenced vertices).
    - **Genus**: :math:`g = 1 - \\chi / 2` for a single closed orientable component
      (and :math:`g = C - \\chi / 2` in total for :math:`C` closed orientable components).
    - **Connected components**: graph connected components over referenced vertices/faces.
    - **Positive signed volume**: divergence-theorem signed volume > 0.
    - **Self-intersection check**: exact AABB sweep-and-prune + triangle-triangle intersection test.
    """
    v, f = _as_mesh_arrays(vertices, faces)
    assert f is not None

    n_total_v = int(len(v))
    n_total_f = int(len(f))

    if n_total_f == 0:
        return ManifoldReport(
            is_watertight=False,
            is_edge_manifold=False,
            is_vertex_manifold=False,
            is_manifold=False,
            is_orientable=False,
            num_vertices=n_total_v,
            num_referenced_vertices=0,
            num_edges=0,
            num_faces=0,
            num_degenerate_faces=0,
            num_boundary_edges=0,
            num_non_manifold_edges=0,
            num_inconsistent_edges=0,
            num_non_manifold_vertices=0,
            euler_characteristic=0,
            genus=None,
            component_euler_characteristics=[],
            component_genera=[],
            num_components=0,
            signed_volume=0.0,
            has_positive_volume=False,
            has_self_intersections=False,
            num_self_intersections=0,
            self_intersecting_pairs=[],
        )

    # Identify degenerate faces (duplicate vertex indices or near-zero area)
    _, areas = _compute_face_normals_and_areas(v, f)
    dup_idx = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
    degen_mask = dup_idx | (areas <= 1e-15)
    num_degen = int(np.sum(degen_mask))

    # Referenced vertices
    used_verts = np.unique(f.ravel())
    n_ref_v = int(len(used_verts))

    # Build all directed half-edges: (F*3, 2)
    he_u = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    he_v = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])

    # Canonical undirected edge key: (min(u, v), max(u, v))
    e_min = np.minimum(he_u, he_v)
    e_max = np.maximum(he_u, he_v)
    is_forward = he_u < he_v

    # Encode canonical edge as a single int64 key
    stride = max(n_total_v, 1)
    edge_keys = e_min * stride + e_max
    uniq_edges, inv = np.unique(edge_keys, return_inverse=True)
    n_edges = int(len(uniq_edges))

    fwd_counts = np.bincount(inv, weights=is_forward.astype(np.int64), minlength=n_edges).astype(np.int64)
    rev_counts = np.bincount(inv, weights=(~is_forward).astype(np.int64), minlength=n_edges).astype(np.int64)
    tot_counts = fwd_counts + rev_counts

    num_boundary = int(np.sum(tot_counts == 1))
    num_non_manifold_edges = int(np.sum(tot_counts > 2))
    # Interior edges (count == 2) that do NOT have 1 forward + 1 reverse half-edge
    num_inconsistent = int(np.sum((tot_counts == 2) & ~((fwd_counts == 1) & (rev_counts == 1))))

    is_edge_manifold = num_non_manifold_edges == 0
    is_orientable = is_edge_manifold and (num_inconsistent == 0)
    # Strict watertightness: every edge shared by exactly 2 oppositely oriented faces
    is_watertight = (
        n_edges > 0
        and num_boundary == 0
        and num_non_manifold_edges == 0
        and num_inconsistent == 0
    )

    num_non_manifold_verts = _count_non_manifold_vertices(f, n_total_v)
    is_vertex_manifold = num_non_manifold_verts == 0
    is_manifold = is_edge_manifold and is_vertex_manifold

    # Connected components over referenced vertices via undirected edge adjacency
    u_edges = uniq_edges // stride
    v_edges = uniq_edges % stride
    remap = np.full(n_total_v, -1, dtype=np.int64)
    remap[used_verts] = np.arange(n_ref_v, dtype=np.int64)
    ru = remap[u_edges]
    rv = remap[v_edges]
    adj_mat = coo_matrix(
        (np.ones(2 * n_edges, dtype=np.int8), (np.concatenate([ru, rv]), np.concatenate([rv, ru]))),
        shape=(n_ref_v, n_ref_v),
    )
    num_components, comp_labels = connected_components(adj_mat, directed=False)

    # Global and per-component Euler characteristic & genus
    chi = int(n_ref_v - n_edges + n_total_f)
    face_comps = comp_labels[remap[f[:, 0]]]
    edge_comps = comp_labels[ru]

    comp_chis: List[int] = []
    comp_genera: List[Optional[float]] = []
    for c in range(num_components):
        vc = int(np.sum(comp_labels == c))
        ec = int(np.sum(edge_comps == c))
        fc = int(np.sum(face_comps == c))
        c_chi = vc - ec + fc
        comp_chis.append(c_chi)
        if is_watertight and is_orientable and is_vertex_manifold:
            comp_genera.append(float(1.0 - 0.5 * c_chi))
        else:
            comp_genera.append(None)

    if is_watertight and is_orientable and is_vertex_manifold:
        # For a single closed orientable 2-manifold component: g = 1 - chi / 2.
        # For C closed orientable 2-manifold components: total genus = sum_k (1 - chi_k / 2) = C - chi / 2.
        genus: Optional[float] = float(num_components - 0.5 * chi)
    else:
        genus = None

    signed_vol = _compute_signed_volume(v, f)
    has_pos_vol = bool(signed_vol > 0.0)

    if check_self_intersections:
        si_pairs = _detect_self_intersections(v, f, max_pairs=max_self_intersection_pairs)
    else:
        si_pairs = []

    return ManifoldReport(
        is_watertight=is_watertight,
        is_edge_manifold=is_edge_manifold,
        is_vertex_manifold=is_vertex_manifold,
        is_manifold=is_manifold,
        is_orientable=is_orientable,
        num_vertices=n_total_v,
        num_referenced_vertices=n_ref_v,
        num_edges=n_edges,
        num_faces=n_total_f,
        num_degenerate_faces=num_degen,
        num_boundary_edges=num_boundary,
        num_non_manifold_edges=num_non_manifold_edges,
        num_inconsistent_edges=num_inconsistent,
        num_non_manifold_vertices=num_non_manifold_verts,
        euler_characteristic=chi,
        genus=genus,
        component_euler_characteristics=comp_chis,
        component_genera=comp_genera,
        num_components=int(num_components),
        signed_volume=signed_vol,
        has_positive_volume=has_pos_vol,
        has_self_intersections=len(si_pairs) > 0,
        num_self_intersections=len(si_pairs),
        self_intersecting_pairs=si_pairs,
    )


__all__ = [
    "ClosureResult",
    "FSVRResult",
    "ManifoldReport",
    "close_mesh_spr",
    "close_mesh_spr_visibility_carved",
    "close_mesh_gwn_dipole",
    "close_mesh_alpha_wrap",
    "compute_fsvr",
    "verify_topological_manifold",
]
