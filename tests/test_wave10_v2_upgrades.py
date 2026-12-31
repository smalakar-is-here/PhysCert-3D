"""Regression tests added with version 2 of the code."""

from __future__ import annotations

import ast
import inspect
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from physcert3d.certifier.crc_physroute import log_euclidean_spd_distance
from physcert3d.geometry.closure_and_fsvr import verify_topological_manifold
from physcert3d.paradigms.runner_neus_and_dust3r import check_mesh_watertight

REPO_ROOT = Path(__file__).resolve().parents[1]

AI_BUZZWORD_PATTERN = re.compile(
    r"(?<!\\)\b("
    r"crucial|pivotal|groundbreaking|delve|tapestry|leverage|underscore"
    r")\b",
    re.IGNORECASE,
)


def _make_pinch_vertex_tetrahedra() -> tuple[np.ndarray, np.ndarray]:
    """Return two outward-oriented tetrahedra sharing a single pinch vertex at origin."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],   # 0: shared pinch vertex
            [1.0, 0.0, 0.0],   # 1: tet 1
            [0.0, 1.0, 0.0],   # 2: tet 1
            [0.0, 0.0, 1.0],   # 3: tet 1
            [-1.0, 0.0, 0.0],  # 4: tet 2
            [0.0, -1.0, 0.0],  # 5: tet 2
            [0.0, 0.0, -1.0],  # 6: tet 2
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Tetrahedron 1 (positive signed volume, outward normals)
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
            # Tetrahedron 2 (positive signed volume, outward normals)
            [0, 4, 5],
            [0, 6, 4],
            [0, 5, 6],
            [4, 6, 5],
        ],
        dtype=np.int64,
    )
    return vertices, faces






def test_plot_scripts_portable_and_clean() -> None:
    """Verify plotting scripts have no hardcoded sandbox paths or legacy Figure 1 labels."""
    paper_plot_path = REPO_ROOT / "scripts" / "plot_paper02_figures.py"
    fig1_plot_path = REPO_ROOT / "scripts" / "plot_fig1_teaser.py"
    assert paper_plot_path.is_file(), f"Missing script: {paper_plot_path}"
    assert fig1_plot_path.is_file(), f"Missing script: {fig1_plot_path}"

    paper_text = paper_plot_path.read_text(encoding="utf-8")
    fig1_text = fig1_plot_path.read_text(encoding="utf-8")

    assert "/working_dir/" not in paper_text, (
        "scripts/plot_paper02_figures.py must not contain hardcoded '/working_dir/' paths"
    )
    assert "/working_dir/" not in fig1_text, (
        "scripts/plot_fig1_teaser.py must not contain hardcoded '/working_dir/' paths"
    )
    assert "legacy m4" not in fig1_text.lower(), (
        "scripts/plot_fig1_teaser.py must not contain 'Legacy M4' references"
    )
    assert re.search(r"S_\{\\?\\mathrm\{geom\}\}", fig1_text), (
        "scripts/plot_fig1_teaser.py must use S_{\\mathrm{geom}} in Panel (b)"
    )




def test_crc_asymmetric_spd_rejected() -> None:
    """Verify log_euclidean_spd_distance raises ValueError on clearly asymmetric 3x3 matrices."""
    asym = np.array(
        [
            [2.0, 0.5, 0.0],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 2.0],
        ],
        dtype=np.float64,
    )
    eye = np.eye(3, dtype=np.float64)

    with pytest.raises(ValueError):
        log_euclidean_spd_distance(asym, eye)

    with pytest.raises(ValueError):
        log_euclidean_spd_distance(eye, asym)


def test_check_mesh_watertight_signature() -> None:
    """Verify check_mesh_watertight accepts check_self_intersections as a keyword argument."""
    sig = inspect.signature(check_mesh_watertight)
    assert "check_self_intersections" in sig.parameters, (
        "check_mesh_watertight must accept 'check_self_intersections' keyword argument"
    )
    param = sig.parameters["check_self_intersections"]
    assert param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ), f"check_self_intersections must be passable by keyword, got {param.kind}"


def test_verify_topological_manifold_vertex_guard() -> None:
    """Verify verify_topological_manifold returns genus=None on a non-vertex-manifold pinch mesh."""
    vertices, faces = _make_pinch_vertex_tetrahedra()
    report = verify_topological_manifold(
        vertices,
        faces,
        check_self_intersections=False,
    )
    assert report.is_vertex_manifold is False
    assert report.num_non_manifold_vertices >= 1
    assert report.is_manifold is False
    assert report.genus is None


def test_ablation_a2_open_meshes_hook() -> None:
    """Verify scripts/run_ablations_a1_to_a6.py exposes --open-meshes-dir in --help."""
    script_path = REPO_ROOT / "scripts" / "run_ablations_a1_to_a6.py"
    assert script_path.is_file(), f"Missing ablation script: {script_path}"

    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"--help failed (rc={proc.returncode}): {proc.stderr}"
    assert "--open-meshes-dir" in proc.stdout, (
        "scripts/run_ablations_a1_to_a6.py --help must expose '--open-meshes-dir'"
    )
