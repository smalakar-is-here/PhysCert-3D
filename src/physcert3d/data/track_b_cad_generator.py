"""Turnkey generator and loader for the 45-object Track B Multi-Part CAD Suite.

Implements:
- 15 hollow/thin-walled shells with explicit wall thickness (cups, bowls, bottles, etc.)
- 15 thin/elongated tools (wrenches, blades, rulers, L-keys, spatulas, etc.)
- 15 multi-material assemblies using independent ASM/MatWeb engineering densities

All meshes are constructed as exact, closed, outward-oriented watertight 2-manifold
triangle meshes in pure NumPy, with optional seamless conversion to ``trimesh.Trimesh``
when ``trimesh`` is installed.

Ground-truth physical properties are computed via exact signed-tetrahedron divergence
integration (Mirtich 1996 / Eberly 2002) and the Parallel Axis Theorem:
- Volume (m^3), Mass (kg), 3D Center of Mass (m), Geometric Centroid (m)
- Central SPD(3) Inertia Tensor (kg*m^2) and principal moments
- 3D RMS Radius of Gyration r_g (m)
- Cavity Fraction eta in [0, 1)
- Density Contrast kappa >= 1.0
- Dimensionless Hull CoM Shift s_hull and Density CoM Shift s_dens

Exports a deterministic 45-object manifest JSON alongside hemisphere 30-view and
12-view camera poses.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import ConvexHull

try:
    import trimesh  # type: ignore

    HAS_TRIMESH = True
except ImportError:  # pragma: no cover - pure-numpy fallback
    trimesh = None  # type: ignore
    HAS_TRIMESH = False


# =============================================================================
# Independent ASM / MatWeb Engineering Material Densities (kg / m^3)
# =============================================================================

MATERIAL_DENSITIES_KG_M3: Dict[str, float] = {
    "steel": 7850.0,     # AISI 1018 / carbon structural steel (ASM Handbook / MatWeb)
    "aluminum": 2700.0,  # AA 6061-T6 wrought aluminum alloy (ASM Handbook / MatWeb)
    "abs": 1050.0,       # Molded ABS thermoplastic (MatWeb median)
    "silicone": 1200.0,  # Solid silicone elastomer (MatWeb)
    "brass": 8500.0,     # C36000 free-cutting brass (ASM Handbook / MatWeb)
    "glass": 2500.0,     # Soda-lime silicate glass (MatWeb)
    "ceramic": 2400.0,   # Dense stoneware / porcelain ceramic (MatWeb)
    "wood": 650.0,       # Air-dried hardwood / maple-ash median (ASM / FPL)
}

MATERIAL_PROVENANCE: Dict[str, str] = {
    "steel": "ASM Handbook Vol. 1 / MatWeb AISI 1018 Carbon Steel (7850 kg/m^3)",
    "aluminum": "ASM Handbook Vol. 2 / MatWeb AA 6061-T6 Aluminum (2700 kg/m^3)",
    "abs": "MatWeb Extruded/Molded ABS Thermoplastic (1050 kg/m^3)",
    "silicone": "MatWeb Solid Silicone Elastomer (1200 kg/m^3)",
    "brass": "ASM Handbook Vol. 2 / MatWeb C36000 Brass (8500 kg/m^3)",
    "glass": "MatWeb Soda-Lime Silicate Glass (2500 kg/m^3)",
    "ceramic": "MatWeb Dense Porcelain/Stoneware Ceramic (2400 kg/m^3)",
    "wood": "USDA FPL / MatWeb Hardwood Median (650 kg/m^3)",
}

CATEGORIES: Tuple[str, ...] = (
    "hollow_shell",
    "thin_elongated_tool",
    "multi_material_assembly",
)


# =============================================================================
# Core Data Structures
# =============================================================================


@dataclass
class MeshData:
    """Watertight triangle mesh container with pure-NumPy physics & trimesh interop."""

    vertices: np.ndarray  # (N, 3) float64 in meters
    faces: np.ndarray     # (M, 3) int64 CCW outward-facing triangles
    part_name: str = "body"
    material: str = "steel"
    density_kg_m3: float = 7850.0

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 3:
            raise ValueError(f"vertices must have shape (N, 3), got {self.vertices.shape}")
        if self.faces.ndim != 2 or self.faces.shape[1] != 3:
            raise ValueError(f"faces must have shape (M, 3), got {self.faces.shape}")

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return int(self.faces.shape[0])

    def copy(self) -> "MeshData":
        return MeshData(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            part_name=self.part_name,
            material=self.material,
            density_kg_m3=self.density_kg_m3,
        )

    def translate(self, offset: Sequence[float]) -> "MeshData":
        off = np.asarray(offset, dtype=np.float64).reshape(1, 3)
        return MeshData(
            vertices=self.vertices + off,
            faces=self.faces.copy(),
            part_name=self.part_name,
            material=self.material,
            density_kg_m3=self.density_kg_m3,
        )

    def transform(self, matrix_4x4: np.ndarray) -> "MeshData":
        """Apply a rigid/affine 4x4 transform; flips winding if det(R) < 0."""
        mat = np.asarray(matrix_4x4, dtype=np.float64)
        if mat.shape != (4, 4):
            raise ValueError(f"Expected 4x4 matrix, got {mat.shape}")
        rot = mat[:3, :3]
        trans = mat[:3, 3]
        new_verts = self.vertices @ rot.T + trans
        new_faces = self.faces.copy()
        if np.linalg.det(rot) < 0.0:
            new_faces = new_faces[:, [0, 2, 1]]
        return MeshData(
            vertices=new_verts,
            faces=new_faces,
            part_name=self.part_name,
            material=self.material,
            density_kg_m3=self.density_kg_m3,
        )

    def is_watertight(self, tol_area: float = 1e-14) -> bool:
        """Pure-NumPy watertightness & consistent outward-manifold verification.

        Checks:
        1. Non-empty faces with strictly positive triangle areas.
        2. Every directed half-edge (u, v) has a unique opposite half-edge (v, u)
           and no duplicate directed half-edges (closed 2-manifold).
        3. Strictly positive signed volume (outward winding).
        """
        if self.faces.shape[0] < 4:
            return False

        v0 = self.vertices[self.faces[:, 0]]
        v1 = self.vertices[self.faces[:, 1]]
        v2 = self.vertices[self.faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        if np.any(areas <= tol_area):
            return False

        # Directed half-edges: (u, v) for all 3 edges per face
        e0 = self.faces[:, [0, 1]]
        e1 = self.faces[:, [1, 2]]
        e2 = self.faces[:, [2, 0]]
        directed = np.vstack([e0, e1, e2])
        if np.any(directed[:, 0] == directed[:, 1]):
            return False

        n_v = self.vertices.shape[0]
        fwd_keys = directed[:, 0] * n_v + directed[:, 1]
        rev_keys = directed[:, 1] * n_v + directed[:, 0]

        fwd_sorted = np.sort(fwd_keys)
        # No duplicate directed edges
        if np.any(fwd_sorted[1:] == fwd_sorted[:-1]):
            return False
        rev_sorted = np.sort(rev_keys)
        # Every directed edge (u, v) matches exactly one opposite (v, u)
        if not np.array_equal(fwd_sorted, rev_sorted):
            return False

        vol = compute_signed_volume(self.vertices, self.faces)
        return bool(vol > 0.0)

    def ensure_outward_winding(self) -> "MeshData":
        """Flip face orientation if signed volume is negative."""
        if compute_signed_volume(self.vertices, self.faces) < 0.0:
            self.faces = np.ascontiguousarray(self.faces[:, [0, 2, 1]], dtype=np.int64)
        return self

    def to_trimesh(self) -> Any:
        """Convert to ``trimesh.Trimesh`` when ``trimesh`` is installed."""
        if not HAS_TRIMESH:
            raise ImportError(
                "trimesh is not installed in this environment; use MeshData directly."
            )
        return trimesh.Trimesh(
            vertices=self.vertices.copy(),
            faces=self.faces.copy(),
            process=False,
        )

    def export_obj(self, path: Path) -> None:
        """Write mesh to Wavefront OBJ format (pure NumPy)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# Track B CAD Mesh: {self.part_name} ({self.material}, {self.density_kg_m3:.1f} kg/m^3)",
            f"o {self.part_name}",
        ]
        for x, y, z in self.vertices:
            lines.append(f"v {x:.9f} {y:.9f} {z:.9f}")
        for i0, i1, i2 in self.faces + 1:
            lines.append(f"f {i0} {i1} {i2}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def export_ply(self, path: Path) -> None:
        """Write mesh to ASCII PLY format (pure NumPy)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = [
            "ply",
            "format ascii 1.0",
            f"comment part={self.part_name} material={self.material} density={self.density_kg_m3:.1f}",
            f"element vertex {self.num_vertices}",
            "property float x",
            "property float y",
            "property float z",
            f"element face {self.num_faces}",
            "property list uchar int vertex_indices",
            "end_header",
        ]
        body_v = [f"{x:.9f} {y:.9f} {z:.9f}" for x, y, z in self.vertices]
        body_f = [f"3 {i0} {i1} {i2}" for i0, i1, i2 in self.faces]
        path.write_text("\n".join(header + body_v + body_f) + "\n", encoding="utf-8")

    @classmethod
    def from_obj(
        cls,
        path: Path,
        part_name: str = "body",
        material: str = "steel",
        density_kg_m3: float = 7850.0,
    ) -> "MeshData":
        """Load a Wavefront OBJ file into ``MeshData`` (pure NumPy)."""
        verts: List[List[float]] = []
        faces: List[List[int]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("v "):
                    parts = line.split()
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                elif line.startswith("f "):
                    parts = line.split()[1:]
                    idx = [int(p.split("/")[0]) - 1 for p in parts]
                    for k in range(1, len(idx) - 1):
                        faces.append([idx[0], idx[k], idx[k + 1]])
        return cls(
            vertices=np.asarray(verts, dtype=np.float64),
            faces=np.asarray(faces, dtype=np.int64),
            part_name=part_name,
            material=material,
            density_kg_m3=density_kg_m3,
        )


@dataclass
class PartPhysics:
    """Exact polyhedral physical properties of a single homogeneous watertight part."""

    part_name: str
    material: str
    density_kg_m3: float
    volume_m3: float
    mass_kg: float
    com_m: List[float]
    inertia_central_kg_m2: List[List[float]]
    num_vertices: int
    num_faces: int
    watertight: bool

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class GroundTruthPhysics:
    """Exact analytic/polyhedral ground-truth physics for a Track B CAD object."""

    volume_m3: float
    mass_kg: float
    com_m: List[float]                          # True mass-weighted 3D CoM (m)
    com_geom_m: List[float]                     # Uniform-density geometric CoM (m)
    com_hull_m: List[float]                     # Convex hull uniform-density CoM (m)
    com_outer_m: List[float]                    # Outer envelope uniform-density CoM (m)
    inertia_central_kg_m2: List[List[float]]    # Central SPD(3) inertia tensor (kg*m^2)
    principal_moments_kg_m2: List[float]        # Descending eigenvalues of I_central
    r_g_m: float                                # 3D RMS gyration radius sqrt(tr(I)/(2M))
    eta: float                                  # Cavity fraction (V_outer - V_solid)/V_outer
    convex_void_fraction: float                 # (V_conv - V_solid) / V_conv
    kappa: float                                # Density contrast rho_max / rho_min
    s_hull: float                               # ||com_geom - com_hull|| / bbox_diagonal
    s_dens: float                               # ||com_mass - com_geom|| / bbox_diagonal
    s_hull_m: float                             # ||com_geom - com_hull|| in meters
    s_dens_m: float                             # ||com_mass - com_geom|| in meters
    bbox_min_m: List[float]
    bbox_max_m: List[float]
    bbox_extents_m: List[float]
    bbox_diagonal_m: float
    aspect_ratio: float                         # max(extents) / min(extents)
    outer_envelope_volume_m3: float
    convex_hull_volume_m3: float
    is_spd3: bool
    watertight_all_parts: bool
    parts: List[PartPhysics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["parts"] = [p.to_dict() for p in self.parts]
        return d


@dataclass
class CameraPose:
    """Single calibrated pinhole camera pose (OpenCV convention: +X right, +Y down, +Z forward)."""

    view_id: int
    azimuth_deg: float
    elevation_deg: float
    radius_m: float
    position_m: List[float]
    look_at_m: List[float]
    c2w: List[List[float]]
    w2c: List[List[float]]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass
class CameraRig:
    """Hemisphere multi-view camera rig."""

    rig_name: str
    num_views: int
    image_width: int
    image_height: int
    fov_y_deg: float
    intrinsics: List[List[float]]
    elevation_range_deg: List[float]
    radius_m: float
    look_at_m: List[float]
    poses: List[CameraPose]

    def to_dict(self) -> Dict[str, Any]:
        d = dataclasses.asdict(self)
        d["poses"] = [p.to_dict() for p in self.poses]
        return d


@dataclass
class TrackBCADObject:
    """Complete Track B CAD object with watertight parts, physics GT, and camera rigs."""

    object_id: str
    name: str
    category: str
    description: str
    parts: List[MeshData]
    physics: GroundTruthPhysics
    camera_rig_30: CameraRig
    camera_rig_12: CameraRig
    wall_thickness_m: Optional[float] = None
    outer_envelope_mesh: Optional[MeshData] = None
    design_params: Dict[str, Any] = field(default_factory=dict)

    def combined_mesh(self) -> MeshData:
        """Return a single concatenated ``MeshData`` across all parts."""
        return concatenate_meshes(self.parts, part_name=self.object_id)

    def to_trimesh_scene(self) -> Any:
        """Convert to a ``trimesh.Scene`` if ``trimesh`` is installed."""
        if not HAS_TRIMESH:
            raise ImportError(
                "trimesh is not installed in this environment; use object.parts directly."
            )
        scene = trimesh.Scene()
        for part in self.parts:
            scene.add_geometry(part.to_trimesh(), node_name=part.part_name, geom_name=part.part_name)
        return scene

    def manifest_entry(self, mesh_relpaths: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        return {
            "object_id": self.object_id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "wall_thickness_m": self.wall_thickness_m,
            "materials": sorted({p.material for p in self.parts}),
            "num_parts": len(self.parts),
            "total_vertices": sum(p.num_vertices for p in self.parts),
            "total_faces": sum(p.num_faces for p in self.parts),
            "design_params": self.design_params,
            "mesh_files": mesh_relpaths or {},
            "physics": self.physics.to_dict(),
            "cameras": {
                "hemisphere_30": self.camera_rig_30.to_dict(),
                "hemisphere_12": self.camera_rig_12.to_dict(),
            },
        }


# =============================================================================
# Exact Polyhedral Geometry & Physics Integration (Mirtich / Eberly)
# =============================================================================


def compute_signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact signed volume of a closed triangle mesh."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    # Shift by mean vertex to prevent catastrophic cancellation
    origin = v.mean(axis=0, keepdims=True)
    vs = v - origin
    v0 = vs[f[:, 0]]
    v1 = vs[f[:, 1]]
    v2 = vs[f[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def compute_mesh_volume_moments(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact polyhedral volume, centroid, and central volume covariance tensor.

    For each tetrahedron (0, a, b, c) with signed volume V_k = a . (b x c) / 6:
        int_{T_k} x dV = V_k * (a + b + c) / 4
        int_{T_k} x x^T dV = (V_k / 20) * (a a^T + b b^T + c c^T + s s^T),  s = a + b + c

    Returns:
        volume (float): Signed volume in m^3 (positive for outward-oriented mesh).
        centroid (np.ndarray): (3,) volume centroid in meters.
        cov_central (np.ndarray): (3, 3) central covariance int (x - c)(x - c)^T dV in m^5.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    shift = v.mean(axis=0)
    vs = v - shift

    a = vs[f[:, 0]]
    b = vs[f[:, 1]]
    c = vs[f[:, 2]]

    vol_k = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    total_vol = float(np.sum(vol_k))
    if abs(total_vol) < 1e-18:
        raise ValueError("Degenerate mesh with near-zero signed volume.")

    s = a + b + c
    centroid_shifted = np.sum(vol_k[:, None] * s, axis=0) / (4.0 * total_vol)

    # Vectorized covariance accumulation: sum_k (vol_k / 20) * (a a^T + b b^T + c c^T + s s^T)
    w = vol_k / 20.0
    cov_shifted = (
        np.einsum("i,ij,ik->jk", w, a, a)
        + np.einsum("i,ij,ik->jk", w, b, b)
        + np.einsum("i,ij,ik->jk", w, c, c)
        + np.einsum("i,ij,ik->jk", w, s, s)
    )
    cov_central = cov_shifted - total_vol * np.outer(centroid_shifted, centroid_shifted)
    cov_central = 0.5 * (cov_central + cov_central.T)

    centroid = centroid_shifted + shift
    return total_vol, centroid, cov_central


def compute_part_physics(part: MeshData) -> PartPhysics:
    """Compute exact polyhedral physics for a single homogeneous watertight part."""
    watertight = part.is_watertight()
    vol, com, cov_central = compute_mesh_volume_moments(part.vertices, part.faces)
    if vol < 0.0:
        vol = -vol
        cov_central = -cov_central
    rho = float(part.density_kg_m3)
    mass = rho * vol
    inertia = rho * (np.trace(cov_central) * np.eye(3, dtype=np.float64) - cov_central)
    inertia = 0.5 * (inertia + inertia.T)
    return PartPhysics(
        part_name=part.part_name,
        material=part.material,
        density_kg_m3=rho,
        volume_m3=float(vol),
        mass_kg=float(mass),
        com_m=[float(x) for x in com],
        inertia_central_kg_m2=[[float(v) for v in row] for row in inertia],
        num_vertices=part.num_vertices,
        num_faces=part.num_faces,
        watertight=watertight,
    )


def compute_convex_hull_moments(vertices: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute exact volume and centroid of the 3D convex hull of a vertex set."""
    hull = ConvexHull(vertices)
    hull_verts = vertices
    hull_faces = np.asarray(hull.simplices, dtype=np.int64)
    # Orient hull faces consistently outward relative to interior reference point
    interior = hull_verts[hull.vertices].mean(axis=0)
    v0 = hull_verts[hull_faces[:, 0]]
    v1 = hull_verts[hull_faces[:, 1]]
    v2 = hull_verts[hull_faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    dots = np.einsum("ij,ij->i", normals, v0 - interior)
    flip = dots < 0.0
    if np.any(flip):
        hull_faces = hull_faces.copy()
        hull_faces[flip] = hull_faces[flip][:, [0, 2, 1]]
    vol, com, _ = compute_mesh_volume_moments(hull_verts, hull_faces)
    return float(abs(vol)), com


def compute_assembly_physics(
    parts: Sequence[MeshData],
    outer_envelope_mesh: Optional[MeshData] = None,
) -> GroundTruthPhysics:
    """Aggregate exact multi-part physics via Parallel Axis Theorem & hull metrics."""
    if not parts:
        raise ValueError("Assembly must contain at least one part.")

    part_stats = [compute_part_physics(p) for p in parts]
    total_vol = sum(p.volume_m3 for p in part_stats)
    total_mass = sum(p.mass_kg for p in part_stats)
    if total_vol <= 0.0 or total_mass <= 0.0:
        raise ValueError("Assembly has non-positive total volume or mass.")

    com_geom = sum(p.volume_m3 * np.asarray(p.com_m) for p in part_stats) / total_vol
    com_mass = sum(p.mass_kg * np.asarray(p.com_m) for p in part_stats) / total_mass

    # Parallel Axis Theorem for central inertia about com_mass
    inertia_total = np.zeros((3, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for p in part_stats:
        i_part = np.asarray(p.inertia_central_kg_m2, dtype=np.float64)
        d = np.asarray(p.com_m, dtype=np.float64) - com_mass
        inertia_total += i_part + p.mass_kg * (float(np.dot(d, d)) * eye3 - np.outer(d, d))
    inertia_total = 0.5 * (inertia_total + inertia_total.T)

    eigvals = np.linalg.eigvalsh(inertia_total)
    eigvals_desc = np.sort(eigvals)[::-1]
    is_spd3 = bool(
        np.all(eigvals_desc > 0.0)
        and np.allclose(inertia_total, inertia_total.T, atol=1e-15)
        and (eigvals_desc[1] + eigvals_desc[2] >= eigvals_desc[0] - 1e-12)
    )

    # 3D RMS radius of gyration: r_g = sqrt(tr(I_central) / (2 * M))
    r_g = float(math.sqrt(max(float(np.trace(inertia_total)), 0.0) / (2.0 * total_mass)))

    all_verts = np.vstack([p.vertices for p in parts])
    bbox_min = all_verts.min(axis=0)
    bbox_max = all_verts.max(axis=0)
    bbox_extents = bbox_max - bbox_min
    bbox_diag = float(np.linalg.norm(bbox_extents))
    aspect_ratio = float(np.max(bbox_extents) / max(float(np.min(bbox_extents)), 1e-9))

    # Convex hull volume & centroid
    conv_vol, com_hull = compute_convex_hull_moments(all_verts)
    convex_void_fraction = float(max(0.0, 1.0 - total_vol / max(conv_vol, total_vol)))

    # Outer envelope volume & centroid (exact cavity fraction eta)
    if outer_envelope_mesh is not None:
        outer_vol, com_outer, _ = compute_mesh_volume_moments(
            outer_envelope_mesh.vertices, outer_envelope_mesh.faces
        )
        outer_vol = float(abs(outer_vol))
        if outer_vol < total_vol:
            outer_vol = total_vol
    else:
        outer_vol = float(total_vol)
        com_outer = com_geom.copy()

    eta = float(max(0.0, (outer_vol - total_vol) / max(outer_vol, 1e-18)))

    densities = [p.density_kg_m3 for p in part_stats]
    kappa = float(max(densities) / min(densities))

    s_hull_m = float(np.linalg.norm(com_geom - com_hull))
    s_dens_m = float(np.linalg.norm(com_mass - com_geom))
    s_hull = float(s_hull_m / max(bbox_diag, 1e-12))
    s_dens = float(s_dens_m / max(bbox_diag, 1e-12))

    return GroundTruthPhysics(
        volume_m3=float(total_vol),
        mass_kg=float(total_mass),
        com_m=[float(x) for x in com_mass],
        com_geom_m=[float(x) for x in com_geom],
        com_hull_m=[float(x) for x in com_hull],
        com_outer_m=[float(x) for x in com_outer],
        inertia_central_kg_m2=[[float(v) for v in row] for row in inertia_total],
        principal_moments_kg_m2=[float(x) for x in eigvals_desc],
        r_g_m=r_g,
        eta=eta,
        convex_void_fraction=convex_void_fraction,
        kappa=kappa,
        s_hull=s_hull,
        s_dens=s_dens,
        s_hull_m=s_hull_m,
        s_dens_m=s_dens_m,
        bbox_min_m=[float(x) for x in bbox_min],
        bbox_max_m=[float(x) for x in bbox_max],
        bbox_extents_m=[float(x) for x in bbox_extents],
        bbox_diagonal_m=bbox_diag,
        aspect_ratio=aspect_ratio,
        outer_envelope_volume_m3=outer_vol,
        convex_hull_volume_m3=conv_vol,
        is_spd3=is_spd3,
        watertight_all_parts=all(p.watertight for p in part_stats),
        parts=part_stats,
    )


# =============================================================================
# Pure-NumPy Watertight Primitive & CAD Geometry Builders
# =============================================================================


def concatenate_meshes(meshes: Sequence[MeshData], part_name: str = "combined") -> MeshData:
    """Concatenate multiple MeshData objects into a single MeshData."""
    verts_list: List[np.ndarray] = []
    faces_list: List[np.ndarray] = []
    offset = 0
    for m in meshes:
        verts_list.append(m.vertices)
        faces_list.append(m.faces + offset)
        offset += m.num_vertices
    return MeshData(
        vertices=np.vstack(verts_list),
        faces=np.vstack(faces_list),
        part_name=part_name,
        material=meshes[0].material,
        density_kg_m3=meshes[0].density_kg_m3,
    )


def rotation_matrix(axis: str, angle_rad: float) -> np.ndarray:
    """Return 4x4 homogeneous rotation matrix around x, y, or z."""
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.eye(4, dtype=np.float64)
    if axis == "x":
        m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    elif axis == "y":
        m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    elif axis == "z":
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    else:
        raise ValueError(f"Unsupported rotation axis: {axis}")
    return m


def _material_density(material: str) -> float:
    if material not in MATERIAL_DENSITIES_KG_M3:
        raise KeyError(
            f"Unknown material '{material}'. Allowed: {sorted(MATERIAL_DENSITIES_KG_M3)}"
        )
    return MATERIAL_DENSITIES_KG_M3[material]


def make_box(
    size_xyz: Tuple[float, float, float],
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    part_name: str = "box",
    material: str = "steel",
) -> MeshData:
    """Build an exact watertight axis-aligned box."""
    sx, sy, sz = (float(size_xyz[0]), float(size_xyz[1]), float(size_xyz[2]))
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    cx, cy, cz = (float(center[0]), float(center[1]), float(center[2]))
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int64,
    )
    return MeshData(
        vertices=verts,
        faces=faces,
        part_name=part_name,
        material=material,
        density_kg_m3=_material_density(material),
    )


def make_surface_of_revolution(
    profile_rz: Sequence[Tuple[float, float]],
    sections: int = 64,
    part_name: str = "revolved",
    material: str = "ceramic",
) -> MeshData:
    """Build an exact watertight closed surface of revolution around the Z-axis.

    Args:
        profile_rz: Ordered list of ``(r, z)`` points with ``r >= 0``.
            First point MUST lie on the axis (``r == 0``), last point MUST lie on
            the axis (``r == 0``), and all interior points MUST have ``r > 0``.
            Tracing CCW in the (r, z) half-plane produces outward-facing normals.
        sections: Number of angular subdivisions (>= 8).
    """
    if sections < 8:
        raise ValueError("sections must be >= 8")
    pts = [(float(r), float(z)) for r, z in profile_rz]
    if len(pts) < 4:
        raise ValueError("profile_rz requires at least 4 points (2 poles + >=2 rings).")
    if abs(pts[0][0]) > 1e-12 or abs(pts[-1][0]) > 1e-12:
        raise ValueError("First and last profile_rz points must have r == 0.")

    # Deduplicate consecutive identical points
    cleaned: List[Tuple[float, float]] = [pts[0]]
    for r, z in pts[1:]:
        pr, pz = cleaned[-1]
        if math.hypot(r - pr, z - pz) > 1e-12:
            cleaned.append((r, z))
    pts = cleaned

    if any(r <= 1e-12 for r, _ in pts[1:-1]):
        raise ValueError("All interior profile_rz points must have strictly positive r.")

    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts: List[np.ndarray] = []
    # Pole 0 (index 0)
    verts.append(np.array([[0.0, 0.0, pts[0][1]]], dtype=np.float64))
    ring_starts: List[int] = []
    cur = 1
    for r, z in pts[1:-1]:
        ring = np.column_stack([r * cos_a, r * sin_a, np.full(sections, z, dtype=np.float64)])
        verts.append(ring)
        ring_starts.append(cur)
        cur += sections
    # Pole 1 (index cur)
    pole_end = cur
    verts.append(np.array([[0.0, 0.0, pts[-1][1]]], dtype=np.float64))

    all_verts = np.vstack(verts)
    faces: List[List[int]] = []

    # Bottom pole fan (pole 0 -> ring 0)
    r0 = ring_starts[0]
    for j in range(sections):
        jn = (j + 1) % sections
        faces.append([0, r0 + jn, r0 + j])

    # Quad strips between consecutive rings
    for idx in range(len(ring_starts) - 1):
        ra = ring_starts[idx]
        rb = ring_starts[idx + 1]
        for j in range(sections):
            jn = (j + 1) % sections
            a0, a1 = ra + j, ra + jn
            b0, b1 = rb + j, rb + jn
            faces.append([a0, a1, b1])
            faces.append([a0, b1, b0])

    # Top/inner pole fan (last ring -> pole_end)
    rl = ring_starts[-1]
    for j in range(sections):
        jn = (j + 1) % sections
        faces.append([rl + j, rl + jn, pole_end])

    mesh = MeshData(
        vertices=all_verts,
        faces=np.asarray(faces, dtype=np.int64),
        part_name=part_name,
        material=material,
        density_kg_m3=_material_density(material),
    )
    mesh.ensure_outward_winding()
    return mesh


def make_frustum(
    r_bottom: float,
    r_top: float,
    height: float,
    z_min: float = 0.0,
    sections: int = 48,
    part_name: str = "frustum",
    material: str = "aluminum",
) -> MeshData:
    """Build a watertight circular frustum or cylinder along the Z-axis."""
    profile = [
        (0.0, z_min),
        (float(r_bottom), z_min),
        (float(r_top), z_min + float(height)),
        (0.0, z_min + float(height)),
    ]
    return make_surface_of_revolution(
        profile_rz=profile,
        sections=sections,
        part_name=part_name,
        material=material,
    )


def make_cylinder(
    radius: float,
    height: float,
    z_min: float = 0.0,
    sections: int = 48,
    part_name: str = "cylinder",
    material: str = "steel",
) -> MeshData:
    """Build a watertight right circular cylinder along the Z-axis."""
    return make_frustum(
        r_bottom=radius,
        r_top=radius,
        height=height,
        z_min=z_min,
        sections=sections,
        part_name=part_name,
        material=material,
    )


def make_sphere(
    radius: float,
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    lat_sections: int = 20,
    lon_sections: int = 40,
    part_name: str = "sphere",
    material: str = "brass",
) -> MeshData:
    """Build a watertight UV sphere."""
    thetas = np.linspace(-0.5 * math.pi, 0.5 * math.pi, lat_sections + 1)
    profile = [(0.0, -radius)]
    for th in thetas[1:-1]:
        profile.append((radius * math.cos(th), radius * math.sin(th)))
    profile.append((0.0, radius))
    mesh = make_surface_of_revolution(
        profile_rz=profile,
        sections=lon_sections,
        part_name=part_name,
        material=material,
    )
    return mesh.translate(center)


def make_hollow_shell_from_outer_profile(
    outer_rz: Sequence[Tuple[float, float]],
    wall_thickness_m: float,
    bottom_thickness_m: Optional[float] = None,
    sections: int = 64,
    part_name: str = "shell",
    material: str = "ceramic",
) -> Tuple[MeshData, MeshData]:
    """Build a watertight hollow shell AND its exact filled outer envelope mesh.

    Args:
        outer_rz: Sequence of ``(r, z)`` points along the outer wall from bottom
            (``r > 0, z = 0``) monotonically upward to the open rim ``(r_rim, H)``.
        wall_thickness_m: Explicit radial wall thickness (m).
        bottom_thickness_m: Explicit floor thickness (m); defaults to ``1.5 * wall_thickness_m``.
        sections: Angular resolution.

    Returns:
        (shell_mesh, outer_envelope_mesh): Both provably watertight.
    """
    t_wall = float(wall_thickness_m)
    t_bot = float(bottom_thickness_m if bottom_thickness_m is not None else 1.5 * t_wall)
    outer = [(float(r), float(z)) for r, z in outer_rz]
    if len(outer) < 2:
        raise ValueError("outer_rz must have at least 2 points.")

    z0 = outer[0][1]
    z_inner_floor = z0 + t_bot
    z_top = outer[-1][1]
    if z_inner_floor >= z_top - 1e-4:
        raise ValueError("bottom_thickness_m is too large for shell height.")

    # Compute inner wall points corresponding to z >= z_inner_floor
    inner_rev: List[Tuple[float, float]] = []
    # Interpolate outer radius at z_inner_floor
    r_at_floor = float(
        np.interp(
            z_inner_floor,
            [p[1] for p in outer],
            [p[0] for p in outer],
        )
    )
    r_inner_floor = max(r_at_floor - t_wall, 0.002)

    for r_out, z_out in reversed(outer):
        if z_out > z_inner_floor + 1e-6:
            r_in = max(r_out - t_wall, 0.002)
            inner_rev.append((r_in, z_out))
    inner_rev.append((r_inner_floor, z_inner_floor))

    # Full closed CCW profile: bottom pole -> outer wall -> rim -> inner wall -> inner floor pole
    shell_profile: List[Tuple[float, float]] = [(0.0, z0)]
    shell_profile.extend(outer)
    shell_profile.extend(inner_rev)
    shell_profile.append((0.0, z_inner_floor))

    outer_profile: List[Tuple[float, float]] = [(0.0, z0)]
    outer_profile.extend(outer)
    outer_profile.append((0.0, z_top))

    shell_mesh = make_surface_of_revolution(
        profile_rz=shell_profile,
        sections=sections,
        part_name=part_name,
        material=material,
    )
    outer_mesh = make_surface_of_revolution(
        profile_rz=outer_profile,
        sections=sections,
        part_name=f"{part_name}_outer_envelope",
        material=material,
    )
    return shell_mesh, outer_mesh


def _triangulate_polygon_2d(poly: np.ndarray) -> np.ndarray:
    """Ear-clipping triangulation of a simple CCW 2D polygon -> (M, 3) indices."""
    n = poly.shape[0]
    if n < 3:
        raise ValueError("Polygon needs at least 3 vertices.")
    # Ensure CCW orientation via shoelace signed area
    x, y = poly[:, 0], poly[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    indices = list(range(n)) if area2 > 0.0 else list(reversed(range(n)))

    def cross2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def point_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        c1 = cross2d(a, b, p)
        c2 = cross2d(b, c, p)
        c3 = cross2d(c, a, p)
        return (c1 >= -1e-12) and (c2 >= -1e-12) and (c3 >= -1e-12)

    tris: List[List[int]] = []
    guard = 0
    while len(indices) > 3 and guard < 10 * n * n:
        guard += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]
            a, b, c = poly[i_prev], poly[i_curr], poly[i_next]
            if cross2d(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in indices:
                if j in (i_prev, i_curr, i_next):
                    continue
                if point_in_tri(poly[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append([i_prev, i_curr, i_next])
                indices.pop(i)
                ear_found = True
                break
        if not ear_found:
            break
    if len(indices) == 3:
        tris.append([indices[0], indices[1], indices[2]])
    return np.asarray(tris, dtype=np.int64)


def make_extruded_polygon(
    poly_xy: Sequence[Tuple[float, float]],
    height: float,
    z_min: float = 0.0,
    part_name: str = "extrusion",
    material: str = "steel",
) -> MeshData:
    """Build a watertight prism by extruding a simple 2D polygon along +Z."""
    poly = np.asarray(poly_xy, dtype=np.float64)
    n = poly.shape[0]
    x, y = poly[:, 0], poly[:, 1]
    if float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) < 0.0:
        poly = poly[::-1].copy()

    z0 = float(z_min)
    z1 = z0 + float(height)
    bottom_v = np.column_stack([poly, np.full(n, z0, dtype=np.float64)])
    top_v = np.column_stack([poly, np.full(n, z1, dtype=np.float64)])
    verts = np.vstack([bottom_v, top_v])

    cap_tris = _triangulate_polygon_2d(poly)
    faces: List[List[int]] = []
    # Bottom cap (-Z normal -> reversed winding)
    for t in cap_tris:
        faces.append([int(t[0]), int(t[2]), int(t[1])])
    # Top cap (+Z normal)
    for t in cap_tris:
        faces.append([int(t[0]) + n, int(t[1]) + n, int(t[2]) + n])
    # Side walls
    for i in range(n):
        inext = (i + 1) % n
        b0, b1 = i, inext
        t0, t1 = i + n, inext + n
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])

    mesh = MeshData(
        vertices=verts,
        faces=np.asarray(faces, dtype=np.int64),
        part_name=part_name,
        material=material,
        density_kg_m3=_material_density(material),
    )
    mesh.ensure_outward_winding()
    return mesh


def make_regular_prism(
    sides: int,
    radius: float,
    height: float,
    z_min: float = 0.0,
    part_name: str = "prism",
    material: str = "steel",
) -> MeshData:
    """Build a watertight regular N-sided prism (e.g., hexagonal shaft/nut)."""
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    poly = [(radius * math.cos(a), radius * math.sin(a)) for a in angles]
    return make_extruded_polygon(
        poly_xy=poly,
        height=height,
        z_min=z_min,
        part_name=part_name,
        material=material,
    )


def canonicalize_parts_on_support_plane(
    parts: List[MeshData],
    outer_envelope_mesh: Optional[MeshData] = None,
) -> Tuple[List[MeshData], Optional[MeshData]]:
    """Center parts in XY at (0, 0) and rest minimum Z cleanly on z = 0."""
    all_v = np.vstack([p.vertices for p in parts])
    bmin = all_v.min(axis=0)
    bmax = all_v.max(axis=0)
    shift = np.array(
        [-0.5 * (bmin[0] + bmax[0]), -0.5 * (bmin[1] + bmax[1]), -bmin[2]],
        dtype=np.float64,
    )
    new_parts = [p.translate(shift) for p in parts]
    new_outer = outer_envelope_mesh.translate(shift) if outer_envelope_mesh is not None else None
    return new_parts, new_outer


# =============================================================================
# Deterministic Hemisphere Camera Pose Generator (30-view & 12-view)
# =============================================================================


def generate_hemisphere_camera_rig(
    num_views: int,
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    rig_name: Optional[str] = None,
    image_width: int = 512,
    image_height: int = 512,
    fov_y_deg: float = 40.0,
    elevation_min_deg: float = 12.0,
    elevation_max_deg: float = 72.0,
    radius_scale: float = 2.2,
) -> CameraRig:
    """Generate deterministic Fibonacci upper-hemisphere camera poses looking at bbox center.

    Uses OpenCV camera convention:
    - Camera +X points right
    - Camera +Y points down
    - Camera +Z points forward (from camera toward target)
    """
    bmin = np.asarray(bbox_min, dtype=np.float64)
    bmax = np.asarray(bbox_max, dtype=np.float64)
    look_at = 0.5 * (bmin + bmax)
    diag = float(np.linalg.norm(bmax - bmin))
    radius = max(radius_scale * diag, 0.15)

    # Pin-hole intrinsics
    fy = 0.5 * image_height / math.tan(0.5 * math.radians(fov_y_deg))
    fx = fy
    cx = 0.5 * image_width
    cy = 0.5 * image_height
    intrinsics = [
        [float(fx), 0.0, float(cx)],
        [0.0, float(fy), float(cy)],
        [0.0, 0.0, 1.0],
    ]

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    sin_min = math.sin(math.radians(elevation_min_deg))
    sin_max = math.sin(math.radians(elevation_max_deg))
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    poses: List[CameraPose] = []
    for k in range(num_views):
        t = (k + 0.5) / float(num_views)
        sin_el = sin_min + t * (sin_max - sin_min)
        el_rad = math.asin(np.clip(sin_el, -1.0, 1.0))
        az_rad = (k * golden_angle) % (2.0 * math.pi)

        cos_el = math.cos(el_rad)
        cam_pos = look_at + radius * np.array(
            [cos_el * math.cos(az_rad), cos_el * math.sin(az_rad), sin_el],
            dtype=np.float64,
        )

        # OpenCV camera axes: z_cam forward, x_cam right, y_cam down
        z_cam = look_at - cam_pos
        z_cam /= np.linalg.norm(z_cam)
        x_cam = np.cross(z_cam, world_up)
        x_norm = float(np.linalg.norm(x_cam))
        if x_norm < 1e-8:
            x_cam = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            x_cam /= x_norm
        y_cam = np.cross(z_cam, x_cam)
        y_cam /= np.linalg.norm(y_cam)

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = x_cam
        c2w[:3, 1] = y_cam
        c2w[:3, 2] = z_cam
        c2w[:3, 3] = cam_pos

        w2c = np.eye(4, dtype=np.float64)
        r_inv = c2w[:3, :3].T
        w2c[:3, :3] = r_inv
        w2c[:3, 3] = -(r_inv @ cam_pos)

        poses.append(
            CameraPose(
                view_id=k,
                azimuth_deg=float(math.degrees(az_rad)),
                elevation_deg=float(math.degrees(el_rad)),
                radius_m=float(radius),
                position_m=[float(v) for v in cam_pos],
                look_at_m=[float(v) for v in look_at],
                c2w=[[float(v) for v in row] for row in c2w],
                w2c=[[float(v) for v in row] for row in w2c],
            )
        )

    return CameraRig(
        rig_name=rig_name or f"hemisphere_{num_views}",
        num_views=num_views,
        image_width=image_width,
        image_height=image_height,
        fov_y_deg=float(fov_y_deg),
        intrinsics=intrinsics,
        elevation_range_deg=[float(elevation_min_deg), float(elevation_max_deg)],
        radius_m=float(radius),
        look_at_m=[float(v) for v in look_at],
        poses=poses,
    )


# =============================================================================
# 45-Object Track B CAD Suite Definitions
# =============================================================================


@dataclass(frozen=True)
class ObjectSpec:
    """Declarative specification for one object in the 45-object Track B suite."""

    object_id: str
    name: str
    category: str
    description: str
    builder: Callable[[], Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]]


# -----------------------------------------------------------------------------
# Category 1: 15 Hollow / Thin-Walled Shells (explicit wall thickness)
# -----------------------------------------------------------------------------


def _shell_spec_builder(
    outer_rz: List[Tuple[float, float]],
    wall_t: float,
    bottom_t: float,
    material: str,
    part_name: str,
    sections: int = 64,
) -> Callable[[], Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]]:
    def _build() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        shell, outer = make_hollow_shell_from_outer_profile(
            outer_rz=outer_rz,
            wall_thickness_m=wall_t,
            bottom_thickness_m=bottom_t,
            sections=sections,
            part_name=part_name,
            material=material,
        )
        params = {
            "wall_thickness_m": wall_t,
            "bottom_thickness_m": bottom_t,
            "height_m": outer_rz[-1][1] - outer_rz[0][1],
            "max_outer_radius_m": max(r for r, _ in outer_rz),
            "material": material,
        }
        return [shell], outer, wall_t, params

    return _build


def _build_hollow_shell_specs() -> List[ObjectSpec]:
    """Return all 15 hollow/thin-walled shell specs with explicit wall thickness."""
    defs: List[Tuple[str, str, str, str, float, float, List[Tuple[float, float]]]] = [
        (
            "tb_shell_01_ceramic_mug",
            "Ceramic Coffee Mug (Thick Base)",
            "Cylindrical ceramic mug with 4.5 mm wall and heavy 12 mm base.",
            "ceramic",
            0.0045,
            0.0120,
            [(0.040, 0.0), (0.041, 0.010), (0.041, 0.095)],
        ),
        (
            "tb_shell_02_glass_tumbler",
            "Tapered Glass Tumbler",
            "Tapered soda-lime glass tumbler with 3.5 mm wall and heavy 16 mm sham base.",
            "glass",
            0.0035,
            0.0160,
            [(0.032, 0.0), (0.035, 0.020), (0.042, 0.125)],
        ),
        (
            "tb_shell_03_ceramic_bowl",
            "Deep Ceramic Ramen Bowl",
            "Curved stoneware bowl with 5.0 mm wall and footed base ring.",
            "ceramic",
            0.0050,
            0.0110,
            [
                (0.042, 0.0),
                (0.045, 0.010),
                (0.068, 0.032),
                (0.086, 0.060),
                (0.095, 0.088),
            ],
        ),
        (
            "tb_shell_04_glass_bottle",
            "Narrow-Neck Glass Bottle",
            "Soda-lime glass bottle with 3.2 mm wall, curved shoulder, and cylindrical neck.",
            "glass",
            0.0032,
            0.0100,
            [
                (0.036, 0.0),
                (0.038, 0.012),
                (0.038, 0.135),
                (0.030, 0.165),
                (0.016, 0.195),
                (0.015, 0.245),
            ],
        ),
        (
            "tb_shell_05_aluminum_canteen",
            "Thin-Walled Aluminum Bottle",
            "Spun aluminum sport bottle with 1.8 mm thin wall and tapered neck.",
            "aluminum",
            0.0018,
            0.0050,
            [
                (0.035, 0.0),
                (0.037, 0.010),
                (0.037, 0.160),
                (0.025, 0.190),
                (0.018, 0.215),
            ],
        ),
        (
            "tb_shell_06_steel_mixing_bowl",
            "Stainless Steel Mixing Bowl",
            "Thin-walled 1.5 mm stamped steel mixing bowl with flared lip.",
            "steel",
            0.0015,
            0.0035,
            [
                (0.055, 0.0),
                (0.085, 0.025),
                (0.110, 0.065),
                (0.122, 0.105),
                (0.126, 0.112),
            ],
        ),
        (
            "tb_shell_07_abs_pitcher",
            "Molded ABS Water Pitcher",
            "Tapered ABS pitcher shell with 3.0 mm wall and flared collar.",
            "abs",
            0.0030,
            0.0070,
            [
                (0.055, 0.0),
                (0.062, 0.025),
                (0.066, 0.130),
                (0.060, 0.175),
                (0.066, 0.205),
            ],
        ),
        (
            "tb_shell_08_ceramic_vase",
            "Bulbous Ceramic Flower Vase",
            "Hourglass ceramic vase with 5.5 mm wall and weighted base.",
            "ceramic",
            0.0055,
            0.0140,
            [
                (0.042, 0.0),
                (0.058, 0.040),
                (0.066, 0.090),
                (0.052, 0.140),
                (0.032, 0.180),
                (0.036, 0.215),
            ],
        ),
        (
            "tb_shell_09_glass_beaker",
            "Laboratory Glass Beaker",
            "Thin-walled 2.4 mm cylindrical borosilicate-style beaker.",
            "glass",
            0.0024,
            0.0060,
            [(0.044, 0.0), (0.045, 0.008), (0.045, 0.120), (0.047, 0.126)],
        ),
        (
            "tb_shell_10_silicone_collapsible_cup",
            "Silicone Camp Cup",
            "Flexible silicone cup with 3.0 mm stepped wall.",
            "silicone",
            0.0030,
            0.0065,
            [
                (0.030, 0.0),
                (0.034, 0.028),
                (0.038, 0.056),
                (0.043, 0.088),
            ],
        ),
        (
            "tb_shell_11_brass_goblet",
            "Turned Brass Chalice Goblet",
            "Hollow brass goblet with solid pedestal stem and 2.5 mm cup wall.",
            "brass",
            0.0025,
            0.0680,
            [
                (0.038, 0.0),
                (0.036, 0.008),
                (0.011, 0.022),
                (0.010, 0.062),
                (0.034, 0.088),
                (0.040, 0.125),
                (0.039, 0.160),
            ],
        ),
        (
            "tb_shell_12_wood_salad_bowl",
            "Turned Hardwood Salad Bowl",
            "Lathe-turned thick-walled 9.0 mm wooden bowl.",
            "wood",
            0.0090,
            0.0160,
            [
                (0.052, 0.0),
                (0.078, 0.022),
                (0.102, 0.055),
                (0.112, 0.092),
            ],
        ),
        (
            "tb_shell_13_abs_planter_pot",
            "Tapered ABS Planter Pot",
            "Thin-walled 2.8 mm tapered planter with rolled rim.",
            "abs",
            0.0028,
            0.0060,
            [
                (0.050, 0.0),
                (0.064, 0.070),
                (0.075, 0.130),
                (0.080, 0.136),
                (0.080, 0.145),
            ],
        ),
        (
            "tb_shell_14_aluminum_canister",
            "Tall Aluminum Storage Canister",
            "Deep cylindrical aluminum canister with 2.0 mm wall.",
            "aluminum",
            0.0020,
            0.0055,
            [(0.048, 0.0), (0.050, 0.006), (0.050, 0.175), (0.048, 0.180)],
        ),
        (
            "tb_shell_15_steel_bucket",
            "Tapered Galvanized Steel Pail",
            "Thin-walled 1.6 mm conical steel bucket with heavy bottom seam.",
            "steel",
            0.0016,
            0.0050,
            [
                (0.068, 0.0),
                (0.072, 0.012),
                (0.092, 0.145),
                (0.098, 0.185),
            ],
        ),
    ]

    specs: List[ObjectSpec] = []
    for obj_id, name, desc, mat, wall_t, bot_t, prof in defs:
        specs.append(
            ObjectSpec(
                object_id=obj_id,
                name=name,
                category="hollow_shell",
                description=desc,
                builder=_shell_spec_builder(prof, wall_t, bot_t, mat, part_name="shell"),
            )
        )
    return specs


# -----------------------------------------------------------------------------
# Category 2: 15 Thin / Elongated Tools (single-material high-aspect-ratio CAD)
# -----------------------------------------------------------------------------


def _tool_builder(
    poly_xy: Sequence[Tuple[float, float]],
    thickness: float,
    material: str,
    part_name: str = "tool",
    extra_params: Optional[Dict[str, Any]] = None,
) -> Callable[[], Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]]:
    def _build() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        mesh = make_extruded_polygon(
            poly_xy=poly_xy,
            height=thickness,
            z_min=0.0,
            part_name=part_name,
            material=material,
        )
        params = {"thickness_m": thickness, "material": material}
        if extra_params:
            params.update(extra_params)
        return [mesh], None, None, params

    return _build


def _build_thin_elongated_tool_specs() -> List[ObjectSpec]:
    """Return all 15 thin/elongated tool specs (exact watertight extruded/revolved CAD)."""
    specs: List[ObjectSpec] = []

    # 1. Steel machinist ruler (300 x 28 x 1.5 mm)
    specs.append(
        ObjectSpec(
            object_id="tb_tool_01_steel_ruler",
            name="300mm Steel Machinist Ruler",
            category="thin_elongated_tool",
            description="Ultra-thin high-aspect-ratio steel straightedge ruler (300x28x1.5 mm).",
            builder=lambda: (
                [make_box((0.300, 0.028, 0.0015), part_name="ruler", material="steel")],
                None,
                None,
                {"length_m": 0.300, "width_m": 0.028, "thickness_m": 0.0015, "material": "steel"},
            ),
        )
    )

    # 2. Open-end steel wrench (C-jaw at both ends, non-convex)
    wrench_poly = [
        (-0.110, -0.006), (-0.110, -0.017), (-0.092, -0.017), (-0.092, -0.007),
        (-0.075, -0.007), (0.075, -0.008), (0.090, -0.020), (0.112, -0.020),
        (0.112, -0.008), (0.096, -0.008), (0.096, 0.008), (0.112, 0.008),
        (0.112, 0.020), (0.090, 0.020), (0.075, 0.008), (-0.075, 0.007),
        (-0.092, 0.007), (-0.092, 0.017), (-0.110, 0.017), (-0.110, 0.006),
        (-0.098, 0.006), (-0.098, -0.006),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_02_open_end_wrench",
            name="Double Open-End Steel Wrench",
            category="thin_elongated_tool",
            description="Flat forged steel wrench with asymmetric open jaws.",
            builder=_tool_builder(wrench_poly, 0.0065, "steel", "wrench", {"length_m": 0.222}),
        )
    )

    # 3. L-shaped Hex Allen Key (non-convex L-bar)
    allen_poly = [
        (0.0, 0.0), (0.140, 0.0), (0.140, 0.006), (0.006, 0.006),
        (0.006, 0.048), (0.0, 0.048),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_03_allen_hex_key",
            name="L-Shaped Steel Allen Key",
            category="thin_elongated_tool",
            description="Slender L-shaped steel hex key with high convex-hull shift.",
            builder=_tool_builder(allen_poly, 0.006, "steel", "allen_key", {"long_arm_m": 0.140}),
        )
    )

    # 4. Monoblock Stainless Butter/Palette Knife
    knife_poly = [
        (-0.115, -0.006), (0.005, -0.007), (0.015, -0.012), (0.105, -0.010),
        (0.118, -0.002), (0.112, 0.008), (0.015, 0.011), (0.005, 0.007),
        (-0.115, 0.006),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_04_palette_knife",
            name="Monoblock Steel Palette Knife",
            category="thin_elongated_tool",
            description="Thin asymmetric steel palette knife blade and handle.",
            builder=_tool_builder(knife_poly, 0.0022, "steel", "palette_knife", {"length_m": 0.233}),
        )
    )

    # 5. Aluminum Carpenter's L-Square
    lsquare_poly = [
        (0.0, 0.0), (0.240, 0.0), (0.240, 0.032), (0.032, 0.032),
        (0.032, 0.160), (0.0, 0.160),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_05_carpenter_square",
            name="Aluminum Carpenter Framing Square",
            category="thin_elongated_tool",
            description="Flat 2.5 mm thick L-shaped aluminum framing square.",
            builder=_tool_builder(lsquare_poly, 0.0025, "aluminum", "square", {"arms_m": [0.24, 0.16]}),
        )
    )

    # 6. Steel Pry Bar / Crowbar (J-hook profile)
    crowbar_poly = [
        (-0.150, -0.008), (0.110, -0.008), (0.145, -0.002), (0.158, 0.024),
        (0.144, 0.040), (0.134, 0.033), (0.142, 0.020), (0.132, 0.007),
        (0.105, 0.006), (-0.150, 0.006),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_06_steel_crowbar",
            name="Curved Steel Pry Bar",
            category="thin_elongated_tool",
            description="Elongated forged steel pry bar with curved J-hook claw.",
            builder=_tool_builder(crowbar_poly, 0.010, "steel", "crowbar", {"length_m": 0.308}),
        )
    )

    # 7. Flat Kitchen Spatula (ABS)
    spatula_poly = [
        (-0.140, -0.007), (0.025, -0.007), (0.055, -0.034), (0.135, -0.034),
        (0.135, 0.034), (0.055, 0.034), (0.025, 0.007), (-0.140, 0.007),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_07_abs_spatula",
            name="Flat ABS Turner Spatula",
            category="thin_elongated_tool",
            description="Thin molded ABS kitchen turner with wide blade and slender handle.",
            builder=_tool_builder(spatula_poly, 0.0040, "abs", "spatula", {"length_m": 0.275}),
        )
    )

    # 8. Precision Tweezers (V-prong aluminum)
    tweezers_poly = [
        (-0.080, -0.004), (0.080, -0.011), (0.080, -0.008), (-0.062, -0.001),
        (-0.062, 0.001), (0.080, 0.008), (0.080, 0.011), (-0.080, 0.004),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_08_aluminum_tweezers",
            name="Precision Aluminum Tweezers",
            category="thin_elongated_tool",
            description="Ultra-slender forked tweezers with narrow V-gap.",
            builder=_tool_builder(tweezers_poly, 0.0020, "aluminum", "tweezers", {"length_m": 0.160}),
        )
    )

    # 9. Brass Tuning Fork (U-prong acoustic fork)
    fork_poly = [
        (-0.060, -0.004), (0.000, -0.004), (0.012, -0.014), (0.095, -0.014),
        (0.095, -0.009), (0.018, -0.009), (0.012, 0.000), (0.018, 0.009),
        (0.095, 0.009), (0.095, 0.014), (0.012, 0.014), (0.000, 0.004),
        (-0.060, 0.004),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_09_brass_tuning_fork",
            name="Brass Acoustic Tuning Fork",
            category="thin_elongated_tool",
            description="Slender U-pronged brass tuning fork with stem.",
            builder=_tool_builder(fork_poly, 0.0050, "brass", "tuning_fork", {"length_m": 0.155}),
        )
    )

    # 10. Steel Cold Chisel (revolved/tapered elongated rod)
    def _build_chisel() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        chisel_poly = [
            (-0.110, -0.008), (0.065, -0.008), (0.110, -0.0015),
            (0.110, 0.0015), (0.065, 0.008), (-0.110, 0.008),
        ]
        m = make_extruded_polygon(chisel_poly, 0.012, part_name="chisel", material="steel")
        return [m], None, None, {"length_m": 0.220, "material": "steel"}

    specs.append(
        ObjectSpec(
            object_id="tb_tool_10_cold_chisel",
            name="Forged Steel Cold Chisel",
            category="thin_elongated_tool",
            description="Elongated wedge-tipped forged steel cold chisel.",
            builder=_build_chisel,
        )
    )

    # 11. Wooden Mixing Paddle / Paint Stirrer
    paddle_poly = [
        (-0.160, -0.012), (0.040, -0.012), (0.060, -0.022), (0.160, -0.022),
        (0.160, 0.022), (0.060, 0.022), (0.040, 0.012), (-0.160, 0.012),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_11_wood_paddle",
            name="Hardwood Mixing Paddle",
            category="thin_elongated_tool",
            description="Thin elongated hardwood kitchen/paint stirring paddle (320 mm).",
            builder=_tool_builder(paddle_poly, 0.0060, "wood", "paddle", {"length_m": 0.320}),
        )
    )

    # 12. Silicone Baking Scraper / Dough Spatula
    scraper_poly = [
        (-0.125, -0.008), (0.030, -0.009), (0.045, -0.026), (0.125, -0.022),
        (0.125, 0.026), (0.045, 0.026), (0.030, 0.009), (-0.125, 0.008),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_12_silicone_scraper",
            name="Silicone Pastry Scraper",
            category="thin_elongated_tool",
            description="Asymmetric thin silicone pastry scraper blade and stem.",
            builder=_tool_builder(scraper_poly, 0.0055, "silicone", "scraper", {"length_m": 0.250}),
        )
    )

    # 13. Aluminum Vernier Caliper Beam (T-head + long jaw)
    caliper_poly = [
        (-0.115, -0.007), (0.085, -0.007), (0.085, -0.042), (0.102, -0.042),
        (0.112, -0.018), (0.112, 0.024), (0.098, 0.024), (0.088, 0.007),
        (-0.115, 0.007),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_13_caliper_beam",
            name="Aluminum Caliper Main Beam",
            category="thin_elongated_tool",
            description="Thin asymmetric aluminum caliper beam with fixed measuring jaws.",
            builder=_tool_builder(caliper_poly, 0.0035, "aluminum", "caliper_beam", {"length_m": 0.227}),
        )
    )

    # 14. Steel Tent Stake / Ground Peg (shepherd's hook)
    peg_poly = [
        (-0.110, -0.003), (0.080, -0.003), (0.098, 0.006), (0.096, 0.024),
        (0.076, 0.028), (0.074, 0.021), (0.089, 0.018), (0.089, 0.009),
        (0.076, 0.003), (-0.110, 0.003),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_14_tent_peg",
            name="Hooked Steel Tent Peg",
            category="thin_elongated_tool",
            description="Slender steel tent stake with curved shepherd's hook top.",
            builder=_tool_builder(peg_poly, 0.0050, "steel", "tent_peg", {"length_m": 0.208}),
        )
    )

    # 15. Brass Protractor / Angle Arm (T-bevel blade)
    bevel_poly = [
        (-0.120, -0.009), (0.065, -0.009), (0.120, 0.025),
        (0.112, 0.036), (0.060, 0.009), (-0.120, 0.009),
    ]
    specs.append(
        ObjectSpec(
            object_id="tb_tool_15_brass_bevel_arm",
            name="Angled Brass Bevel Arm",
            category="thin_elongated_tool",
            description="Thin bent brass bevel gauge arm with 30-degree offset tip.",
            builder=_tool_builder(bevel_poly, 0.0030, "brass", "bevel_arm", {"length_m": 0.240}),
        )
    )

    return specs


# -----------------------------------------------------------------------------
# Category 3: 15 Multi-Material Assemblies (exact disjoint watertight parts)
# -----------------------------------------------------------------------------


def _build_multi_material_specs() -> List[ObjectSpec]:
    """Return all 15 multi-material assembly specs spanning all 8 ASM/MatWeb materials."""
    specs: List[ObjectSpec] = []

    # 1. Claw Hammer: Steel head + Wood handle (kappa = 7850 / 650 = 12.08)
    def _hammer() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        handle = make_box((0.280, 0.024, 0.030), center=(0.0, 0.0, 0.015), part_name="wood_handle", material="wood")
        head = make_box((0.036, 0.115, 0.034), center=(0.122, 0.010, 0.017), part_name="steel_head", material="steel")
        return [handle, head], None, None, {"assembly": "hammer", "materials": ["wood", "steel"]}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_01_claw_hammer",
            name="Steel-Head Wood-Handle Hammer",
            category="multi_material_assembly",
            description="Heavy steel hammer head mounted on a lightweight hardwood handle.",
            builder=_hammer,
        )
    )

    # 2. Screwdriver: Steel blade + ABS handle (kappa = 7850 / 1050 = 7.48)
    def _screwdriver() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        grip = make_cylinder(0.015, 0.105, z_min=0.0, sections=36, part_name="abs_handle", material="abs")
        shaft = make_cylinder(0.0035, 0.145, z_min=0.105, sections=24, part_name="steel_shaft", material="steel")
        # Lay flat along X axis so it rests stably on z=0
        rot = rotation_matrix("y", 0.5 * math.pi)
        return [grip.transform(rot), shaft.transform(rot)], None, None, {"assembly": "screwdriver"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_02_screwdriver",
            name="Precision Screwdriver (Steel + ABS)",
            category="multi_material_assembly",
            description="Cylindrical ABS grip with elongated steel driver shaft.",
            builder=_screwdriver,
        )
    )

    # 3. Brass-Weighted Ceramic Mug (hollow ceramic body + brass base plate)
    def _weighted_mug() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        wall_t = 0.0045
        base = make_cylinder(0.041, 0.014, z_min=0.0, sections=64, part_name="brass_base", material="brass")
        shell, outer_shell = make_hollow_shell_from_outer_profile(
            outer_rz=[(0.041, 0.014), (0.042, 0.105)],
            wall_thickness_m=wall_t,
            bottom_thickness_m=0.008,
            sections=64,
            part_name="ceramic_body",
            material="ceramic",
        )
        # Full outer envelope = brass base + filled ceramic body
        outer_full = make_surface_of_revolution(
            [(0.0, 0.0), (0.041, 0.0), (0.041, 0.014), (0.042, 0.105), (0.0, 0.105)],
            sections=64,
            part_name="outer_envelope",
            material="ceramic",
        )
        return [base, shell], outer_full, wall_t, {"assembly": "weighted_mug"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_03_weighted_ceramic_mug",
            name="Brass-Base Weighted Ceramic Mug",
            category="multi_material_assembly",
            description="Hollow ceramic mug bonded to a dense solid brass base disc.",
            builder=_weighted_mug,
        )
    )

    # 4. Chef's Knife: Steel blade + Brass bolster + Wood handle
    def _chef_knife() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        handle = make_box((0.115, 0.024, 0.018), center=(-0.065, 0.0, 0.009), part_name="wood_handle", material="wood")
        bolster = make_box((0.014, 0.028, 0.018), center=(-0.0005, 0.0, 0.009), part_name="brass_bolster", material="brass")
        blade_poly = [(0.0065, -0.018), (0.165, -0.010), (0.185, 0.004), (0.160, 0.014), (0.0065, 0.016)]
        blade = make_extruded_polygon(blade_poly, 0.0030, z_min=0.0075, part_name="steel_blade", material="steel")
        return [handle, bolster, blade], None, None, {"assembly": "chef_knife"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_04_chef_knife",
            name="3-Part Chef's Knife (Steel + Brass + Wood)",
            category="multi_material_assembly",
            description="Full-tang steel blade with heavy brass bolster and hardwood handle.",
            builder=_chef_knife,
        )
    )

    # 5. Insulated Bottle: Silicone base pad + Steel hollow shell + ABS cap
    def _thermos() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        wall_t = 0.0022
        pad = make_cylinder(0.036, 0.008, z_min=0.0, sections=64, part_name="silicone_pad", material="silicone")
        body, _ = make_hollow_shell_from_outer_profile(
            outer_rz=[(0.036, 0.008), (0.037, 0.165), (0.024, 0.190)],
            wall_thickness_m=wall_t,
            bottom_thickness_m=0.005,
            sections=64,
            part_name="steel_shell",
            material="steel",
        )
        cap = make_cylinder(0.025, 0.028, z_min=0.190, sections=48, part_name="abs_cap", material="abs")
        outer_full = make_surface_of_revolution(
            [(0.0, 0.0), (0.036, 0.0), (0.036, 0.008), (0.037, 0.165), (0.024, 0.190), (0.025, 0.190), (0.025, 0.218), (0.0, 0.218)],
            sections=64,
            part_name="outer_envelope",
            material="steel",
        )
        return [pad, body, cap], outer_full, wall_t, {"assembly": "insulated_bottle"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_05_insulated_bottle",
            name="Insulated Bottle (Steel + Silicone + ABS)",
            category="multi_material_assembly",
            description="Hollow steel thermos body with silicone base pad and ABS screw cap.",
            builder=_thermos,
        )
    )

    # 6. Machinist Mallet: Brass head + Aluminum shaft + Silicone grip
    def _mallet() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        grip = make_cylinder(0.014, 0.110, z_min=0.0, sections=36, part_name="silicone_grip", material="silicone")
        shaft = make_cylinder(0.009, 0.120, z_min=0.110, sections=32, part_name="aluminum_shaft", material="aluminum")
        head = make_cylinder(0.022, 0.088, z_min=-0.044, sections=40, part_name="brass_head", material="brass")
        head = head.transform(rotation_matrix("x", 0.5 * math.pi)).translate((0.0, 0.0, 0.245))
        rot = rotation_matrix("y", 0.5 * math.pi)
        return [grip.transform(rot), shaft.transform(rot), head.transform(rot)], None, None, {"assembly": "mallet"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_06_brass_mallet",
            name="Machinist Mallet (Brass + Aluminum + Silicone)",
            category="multi_material_assembly",
            description="Heavy brass cylindrical mallet head on aluminum shaft with silicone grip.",
            builder=_mallet,
        )
    )

    # 7. Weighted Desk Stand: Brass base + Aluminum post + ABS top cap
    def _desk_stand() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        base = make_cylinder(0.055, 0.022, z_min=0.0, sections=48, part_name="brass_base", material="brass")
        post = make_cylinder(0.008, 0.175, z_min=0.022, sections=32, part_name="aluminum_post", material="aluminum")
        shade = make_frustum(0.052, 0.028, 0.055, z_min=0.197, sections=48, part_name="abs_shade", material="abs")
        return [base, post, shade], None, None, {"assembly": "desk_stand"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_07_weighted_lamp_stand",
            name="Weighted Desk Lamp (Brass + Aluminum + ABS)",
            category="multi_material_assembly",
            description="Heavy brass base stabilizing a tall aluminum stem and lightweight ABS shade.",
            builder=_desk_stand,
        )
    )

    # 8. Glass Carafe with Steel Lid & Silicone Collar
    def _carafe() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        wall_t = 0.0035
        body, _ = make_hollow_shell_from_outer_profile(
            outer_rz=[(0.045, 0.0), (0.048, 0.080), (0.044, 0.150)],
            wall_thickness_m=wall_t,
            bottom_thickness_m=0.009,
            sections=64,
            part_name="glass_carafe",
            material="glass",
        )
        lid = make_cylinder(0.045, 0.014, z_min=0.150, sections=48, part_name="steel_lid", material="steel")
        knob = make_sphere(0.011, center=(0.0, 0.0, 0.175), part_name="silicone_knob", material="silicone")
        outer_full = make_surface_of_revolution(
            [(0.0, 0.0), (0.045, 0.0), (0.048, 0.080), (0.044, 0.150), (0.045, 0.150), (0.045, 0.164), (0.0, 0.164)],
            sections=64,
            part_name="outer_envelope",
            material="glass",
        )
        return [body, lid, knob], outer_full, wall_t, {"assembly": "glass_carafe"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_08_glass_carafe_lid",
            name="Glass Carafe Assembly (Glass + Steel + Silicone)",
            category="multi_material_assembly",
            description="Hollow glass carafe topped with heavy steel lid and silicone knob.",
            builder=_carafe,
        )
    )

    # 9. Grip-Dipped Wrench: Steel head/shank + Silicone grip sleeve
    def _dipped_wrench() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        steel_head = make_box((0.085, 0.036, 0.008), center=(0.080, 0.0, 0.006), part_name="steel_head", material="steel")
        silicone_handle = make_box((0.145, 0.022, 0.012), center=(-0.035, 0.0, 0.006), part_name="silicone_grip", material="silicone")
        return [steel_head, silicone_handle], None, None, {"assembly": "dipped_wrench"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_09_dipped_grip_wrench",
            name="Silicone-Grip Steel Wrench",
            category="multi_material_assembly",
            description="Steel wrench head joined to a thick cushioned silicone handle.",
            builder=_dipped_wrench,
        )
    )

    # 10. Induction Skillet: Steel base plate + Aluminum pan body + ABS handle
    def _skillet() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        wall_t = 0.0035
        ind_plate = make_cylinder(0.088, 0.004, z_min=0.0, sections=64, part_name="steel_induction_plate", material="steel")
        pan, _ = make_hollow_shell_from_outer_profile(
            outer_rz=[(0.090, 0.004), (0.105, 0.042)],
            wall_thickness_m=wall_t,
            bottom_thickness_m=0.005,
            sections=64,
            part_name="aluminum_pan",
            material="aluminum",
        )
        handle = make_box((0.140, 0.024, 0.014), center=(0.174, 0.0, 0.032), part_name="abs_handle", material="abs")
        outer_full = make_surface_of_revolution(
            [(0.0, 0.0), (0.088, 0.0), (0.090, 0.004), (0.105, 0.042), (0.0, 0.042)],
            sections=64,
            part_name="outer_envelope",
            material="aluminum",
        )
        return [ind_plate, pan, handle], outer_full, wall_t, {"assembly": "induction_skillet"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_10_induction_skillet",
            name="Induction Skillet (Steel + Aluminum + ABS)",
            category="multi_material_assembly",
            description="Aluminum frying pan with steel induction base plate and ABS handle.",
            builder=_skillet,
        )
    )

    # 11. Brass-on-Wood Pedestal Trophy (brass 8500 vs wood 650 -> kappa = 13.08)
    def _trophy() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        base = make_box((0.095, 0.095, 0.038), center=(0.0, 0.0, 0.019), part_name="wood_pedestal", material="wood")
        column = make_cylinder(0.014, 0.065, z_min=0.038, sections=36, part_name="aluminum_column", material="aluminum")
        orb = make_sphere(0.032, center=(0.0, 0.0, 0.135), part_name="brass_orb", material="brass")
        return [base, column, orb], None, None, {"assembly": "trophy_pedestal"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_11_brass_wood_trophy",
            name="Top-Heavy Brass Trophy on Wood Base",
            category="multi_material_assembly",
            description="Solid brass orb atop an aluminum column and lightweight wood plinth.",
            builder=_trophy,
        )
    )

    # 12. Paint Roller / Basting Brush: Wood handle + Aluminum ferrule + Silicone head
    def _basting_brush() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        handle = make_box((0.140, 0.022, 0.014), center=(-0.070, 0.0, 0.007), part_name="wood_handle", material="wood")
        ferrule = make_box((0.026, 0.034, 0.015), center=(0.013, 0.0, 0.0075), part_name="aluminum_ferrule", material="aluminum")
        head = make_box((0.055, 0.036, 0.012), center=(0.0535, 0.0, 0.006), part_name="silicone_head", material="silicone")
        return [handle, ferrule, head], None, None, {"assembly": "basting_brush"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_12_basting_brush",
            name="Basting Brush (Wood + Aluminum + Silicone)",
            category="multi_material_assembly",
            description="Hardwood handle with aluminum ferrule and silicone bristle head.",
            builder=_basting_brush,
        )
    )

    # 13. Optical Lens Barrel: Aluminum housing + Glass front/rear elements + Silicone focus ring
    def _lens_barrel() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        rear_glass = make_cylinder(0.026, 0.012, z_min=0.0, sections=48, part_name="rear_glass_element", material="glass")
        barrel = make_cylinder(0.036, 0.058, z_min=0.012, sections=48, part_name="aluminum_barrel", material="aluminum")
        ring = make_cylinder(0.038, 0.022, z_min=0.070, sections=48, part_name="silicone_ring", material="silicone")
        front_glass = make_cylinder(0.034, 0.016, z_min=0.092, sections=48, part_name="front_glass_element", material="glass")
        return [rear_glass, barrel, ring, front_glass], None, None, {"assembly": "optical_lens"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_13_optical_lens_barrel",
            name="Camera Lens Barrel (Aluminum + Glass + Silicone)",
            category="multi_material_assembly",
            description="Stacked optical barrel with glass elements, aluminum body, and silicone focus ring.",
            builder=_lens_barrel,
        )
    )

    # 14. Surveyor Plumb Bob: Brass cone + Aluminum cap + Glass level vial
    def _plumb_bob() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        bob = make_frustum(0.002, 0.024, 0.075, z_min=0.0, sections=48, part_name="brass_bob", material="brass")
        cap = make_cylinder(0.022, 0.024, z_min=0.075, sections=48, part_name="aluminum_cap", material="aluminum")
        vial = make_cylinder(0.010, 0.030, z_min=0.099, sections=32, part_name="glass_vial", material="glass")
        return [bob, cap, vial], None, None, {"assembly": "plumb_bob"}

    specs.append(
        ObjectSpec(
            object_id="tb_multi_14_surveyor_plumb_bob",
            name="Surveyor Plumb Bob (Brass + Aluminum + Glass)",
            category="multi_material_assembly",
            description="Dense conical brass plumb bob with aluminum cap and glass reference vial.",
            builder=_plumb_bob,
        )
    )

    # 15. Ceramic Mortar & Brass-Capped Pestle Assembly (placed side-by-side / nested)
    def _pestle_tool() -> Tuple[List[MeshData], Optional[MeshData], Optional[float], Dict[str, Any]]:
        ceramic_head = make_frustum(0.024, 0.017, 0.055, z_min=0.0, sections=48, part_name="ceramic_head", material="ceramic")
        wood_shank = make_cylinder(0.015, 0.085, z_min=0.055, sections=36, part_name="wood_shank", material="wood")
        brass_pommel = make_sphere(0.019, center=(0.0, 0.0, 0.159), part_name="brass_pommel", material="brass")
        rot = rotation_matrix("y", 0.5 * math.pi)
        return (
            [ceramic_head.transform(rot), wood_shank.transform(rot), brass_pommel.transform(rot)],
            None,
            None,
            {"assembly": "weighted_pestle"},
        )

    specs.append(
        ObjectSpec(
            object_id="tb_multi_15_weighted_pestle",
            name="Weighted Pestle (Ceramic + Wood + Brass)",
            category="multi_material_assembly",
            description="Ceramic grinding head on a wood shank counterweighted by a solid brass pommel.",
            builder=_pestle_tool,
        )
    )

    return specs


# =============================================================================
# Turnkey Generator & Loader
# =============================================================================


class TrackBCADGenerator:
    """Turnkey generator for the 45-object Track B Multi-Part CAD Benchmark Suite."""

    SCHEMA_VERSION = "1.0.0"

    def __init__(
        self,
        image_width: int = 512,
        image_height: int = 512,
        fov_y_deg: float = 40.0,
    ) -> None:
        self.image_width = int(image_width)
        self.image_height = int(image_height)
        self.fov_y_deg = float(fov_y_deg)
        self._specs: List[ObjectSpec] = (
            _build_hollow_shell_specs()
            + _build_thin_elongated_tool_specs()
            + _build_multi_material_specs()
        )
        if len(self._specs) != 45:
            raise RuntimeError(f"Expected 45 Track B specs, found {len(self._specs)}")
        self._spec_map: Dict[str, ObjectSpec] = {s.object_id: s for s in self._specs}

    def list_object_ids(self, category: Optional[str] = None) -> List[str]:
        """Return deterministic ordered object IDs, optionally filtered by category."""
        if category is None:
            return [s.object_id for s in self._specs]
        return [s.object_id for s in self._specs if s.category == category]

    def get_spec(self, object_id: str) -> ObjectSpec:
        if object_id not in self._spec_map:
            raise KeyError(f"Unknown Track B object_id: {object_id}")
        return self._spec_map[object_id]

    def build_object(self, object_id: str) -> TrackBCADObject:
        """Build a single Track B CAD object with exact GT physics and 30/12-view rigs."""
        spec = self.get_spec(object_id)
        parts, outer_mesh, wall_t, design_params = spec.builder()
        parts, outer_mesh = canonicalize_parts_on_support_plane(parts, outer_mesh)

        physics = compute_assembly_physics(parts, outer_envelope_mesh=outer_mesh)
        if not physics.watertight_all_parts:
            raise RuntimeError(f"Watertightness check failed for {object_id}")
        if not physics.is_spd3:
            raise RuntimeError(f"SPD(3) inertia check failed for {object_id}")

        rig_30 = generate_hemisphere_camera_rig(
            num_views=30,
            bbox_min=physics.bbox_min_m,
            bbox_max=physics.bbox_max_m,
            rig_name="hemisphere_30",
            image_width=self.image_width,
            image_height=self.image_height,
            fov_y_deg=self.fov_y_deg,
        )
        rig_12 = generate_hemisphere_camera_rig(
            num_views=12,
            bbox_min=physics.bbox_min_m,
            bbox_max=physics.bbox_max_m,
            rig_name="hemisphere_12",
            image_width=self.image_width,
            image_height=self.image_height,
            fov_y_deg=self.fov_y_deg,
        )

        return TrackBCADObject(
            object_id=spec.object_id,
            name=spec.name,
            category=spec.category,
            description=spec.description,
            parts=parts,
            physics=physics,
            camera_rig_30=rig_30,
            camera_rig_12=rig_12,
            wall_thickness_m=wall_t,
            outer_envelope_mesh=outer_mesh,
            design_params=design_params,
        )

    def build_all(self) -> List[TrackBCADObject]:
        """Build all 45 objects in deterministic order."""
        return [self.build_object(s.object_id) for s in self._specs]

    def generate_suite(
        self,
        output_dir: Path | str,
        export_meshes: bool = True,
        mesh_format: str = "obj",
    ) -> Dict[str, Any]:
        """Generate all 45 objects, export meshes, camera pose bundles, and deterministic manifest JSON."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        mesh_format = mesh_format.lower().lstrip(".")
        if mesh_format not in ("obj", "ply"):
            raise ValueError(f"Unsupported mesh_format '{mesh_format}'; choose 'obj' or 'ply'.")

        objects = self.build_all()
        entries: List[Dict[str, Any]] = []
        cam30_bundle: Dict[str, Any] = {}
        cam12_bundle: Dict[str, Any] = {}

        for obj in objects:
            relpaths: Dict[str, str] = {}
            if export_meshes:
                obj_mesh_dir = out / "meshes" / obj.object_id
                obj_mesh_dir.mkdir(parents=True, exist_ok=True)
                for part in obj.parts:
                    fname = f"{part.part_name}.{mesh_format}"
                    fpath = obj_mesh_dir / fname
                    if mesh_format == "obj":
                        part.export_obj(fpath)
                    else:
                        part.export_ply(fpath)
                    relpaths[part.part_name] = str(Path("meshes") / obj.object_id / fname)

            entries.append(obj.manifest_entry(mesh_relpaths=relpaths))
            cam30_bundle[obj.object_id] = obj.camera_rig_30.to_dict()
            cam12_bundle[obj.object_id] = obj.camera_rig_12.to_dict()

        category_counts = {
            cat: sum(1 for o in objects if o.category == cat) for cat in CATEGORIES
        }

        manifest: Dict[str, Any] = {
            "suite_name": "PhysCert3D_TrackB_MultiPart_CAD_45",
            "schema_version": self.SCHEMA_VERSION,
            "num_objects": len(objects),
            "category_counts": category_counts,
            "trimesh_available": HAS_TRIMESH,
            "material_densities_kg_m3": dict(MATERIAL_DENSITIES_KG_M3),
            "material_provenance": dict(MATERIAL_PROVENANCE),
            "camera_conventions": {
                "coordinate_frame": "right_handed_z_up_support_plane_z0",
                "camera_axes": "opencv_x_right_y_down_z_forward",
                "rigs": ["hemisphere_30", "hemisphere_12"],
                "image_width": self.image_width,
                "image_height": self.image_height,
                "fov_y_deg": self.fov_y_deg,
            },
            "objects": entries,
        }

        # Deterministic content hash over canonical JSON payload
        canonical_payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["deterministic_sha256"] = hashlib.sha256(canonical_payload).hexdigest()

        manifest_path = out / "track_b_manifest.json"
        cam30_path = out / "hemisphere_30view_cameras.json"
        cam12_path = out / "hemisphere_12view_cameras.json"

        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        cam30_path.write_text(json.dumps(cam30_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        cam12_path.write_text(json.dumps(cam12_bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        return manifest


class TrackBCADLoader:
    """Loader for a generated Track B Multi-Part CAD Suite manifest and meshes."""

    def __init__(self, manifest_path: Path | str) -> None:
        self.manifest_path = Path(manifest_path)
        self.root_dir = self.manifest_path.parent
        self.manifest: Dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self._objects_by_id: Dict[str, Dict[str, Any]] = {
            item["object_id"]: item for item in self.manifest["objects"]
        }

    @property
    def num_objects(self) -> int:
        return int(self.manifest["num_objects"])

    def list_object_ids(self, category: Optional[str] = None) -> List[str]:
        if category is None:
            return [item["object_id"] for item in self.manifest["objects"]]
        return [
            item["object_id"]
            for item in self.manifest["objects"]
            if item["category"] == category
        ]

    def get_metadata(self, object_id: str) -> Dict[str, Any]:
        if object_id not in self._objects_by_id:
            raise KeyError(f"Object '{object_id}' not found in manifest.")
        return self._objects_by_id[object_id]

    def get_ground_truth(self, object_id: str) -> Dict[str, Any]:
        return self.get_metadata(object_id)["physics"]

    def get_camera_rig(self, object_id: str, num_views: int = 30) -> Dict[str, Any]:
        key = f"hemisphere_{int(num_views)}"
        cams = self.get_metadata(object_id)["cameras"]
        if key not in cams:
            raise KeyError(f"Camera rig '{key}' not found. Available: {list(cams.keys())}")
        return cams[key]

    def load_parts(self, object_id: str, as_trimesh: bool = False) -> List[Any]:
        """Load part meshes from disk (or regenerate on-the-fly if meshes were not exported)."""
        meta = self.get_metadata(object_id)
        mesh_files: Dict[str, str] = meta.get("mesh_files", {})
        part_meta_by_name = {p["part_name"]: p for p in meta["physics"]["parts"]}

        if mesh_files:
            loaded: List[MeshData] = []
            for part_name, relpath in mesh_files.items():
                pinfo = part_meta_by_name[part_name]
                full_path = self.root_dir / relpath
                if full_path.suffix.lower() == ".obj":
                    mesh = MeshData.from_obj(
                        full_path,
                        part_name=part_name,
                        material=pinfo["material"],
                        density_kg_m3=pinfo["density_kg_m3"],
                    )
                elif HAS_TRIMESH:
                    tm = trimesh.load(str(full_path), process=False)
                    mesh = MeshData(
                        vertices=np.asarray(tm.vertices, dtype=np.float64),
                        faces=np.asarray(tm.faces, dtype=np.int64),
                        part_name=part_name,
                        material=pinfo["material"],
                        density_kg_m3=pinfo["density_kg_m3"],
                    )
                else:
                    raise ValueError(
                        f"Loading '{full_path.suffix}' requires trimesh; export as '.obj' for pure-NumPy loading."
                    )
                loaded.append(mesh)
        else:
            loaded = TrackBCADGenerator().build_object(object_id).parts

        if as_trimesh:
            return [m.to_trimesh() for m in loaded]
        return loaded


# =============================================================================
# CLI Entrypoint
# =============================================================================


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate and verify the 45-object Track B Multi-Part CAD Benchmark Suite."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("./track_b_cad_suite"),
        help="Destination directory for manifest JSON, camera poses, and meshes.",
    )
    parser.add_argument(
        "--no-meshes",
        action="store_true",
        help="Export manifest and camera JSONs only without writing mesh files.",
    )
    parser.add_argument(
        "--mesh-format",
        choices=("obj", "ply"),
        default="obj",
        help="Mesh file format when exporting geometry.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    gen = TrackBCADGenerator()
    manifest = gen.generate_suite(
        output_dir=args.output_dir,
        export_meshes=not args.no_meshes,
        mesh_format=args.mesh_format,
    )
    print(
        f"Generated {manifest['num_objects']} Track B CAD objects "
        f"({manifest['category_counts']}) -> {args.output_dir}"
    )
    print(f"Deterministic SHA-256: {manifest['deterministic_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
