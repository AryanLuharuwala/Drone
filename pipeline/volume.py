"""
Volume calculation from a 3D mesh.

Supports:
  1. Total enclosed volume (watertight mesh).
  2. Cut-fill volume relative to a reference plane (for stockpile / excavation).
  3. Volume above a ground plane estimated from the mesh's lowest points.
"""

import logging
from pathlib import Path

import numpy as np
import trimesh

log = logging.getLogger(__name__)


def load_mesh(mesh_path: str | Path) -> trimesh.Trimesh:
    """Load a mesh from PLY/OBJ/STL etc."""
    mesh = trimesh.load(str(mesh_path), force="mesh")
    log.info("Loaded mesh: %d vertices, %d faces", len(mesh.vertices), len(mesh.faces))
    return mesh


def enclosed_volume(mesh: trimesh.Trimesh) -> float:
    """
    Compute the signed volume of a mesh using the divergence theorem.
    Works best on watertight meshes. For non-watertight meshes the result
    is an approximation.
    """
    if not mesh.is_watertight:
        log.warning("Mesh is not watertight — volume is approximate. "
                     "Consider using cut_fill_volume() with a reference plane instead.")
    vol = float(mesh.volume)
    log.info("Enclosed volume: %.4f cubic units", vol)
    return vol


def cut_fill_volume(mesh: trimesh.Trimesh, plane_origin: np.ndarray | None = None,
                    plane_normal: np.ndarray | None = None) -> dict:
    """
    Compute cut (above plane) and fill (below plane) volumes relative to
    a horizontal reference plane.

    This works by slicing the mesh into thin horizontal layers and summing
    the signed area × layer height (numerical integration).

    Args:
        mesh: The 3D mesh.
        plane_origin: A point on the reference plane. Defaults to the mesh centroid
                      at the minimum Z height.
        plane_normal: Normal of the reference plane. Defaults to [0, 0, 1] (horizontal).

    Returns:
        Dict with keys: cut_volume, fill_volume, net_volume, plane_z
    """
    if plane_normal is None:
        plane_normal = np.array([0.0, 0.0, 1.0])

    bounds = mesh.bounds  # (2, 3) — min and max corners
    z_min, z_max = bounds[0][2], bounds[1][2]

    if plane_origin is None:
        # Default: put the reference plane at the 5th percentile of vertex Z values
        # This approximates a "ground level" for stockpile measurement.
        z_ref = float(np.percentile(mesh.vertices[:, 2], 5))
        plane_origin = np.array([0.0, 0.0, z_ref])
    else:
        z_ref = float(plane_origin[2])

    log.info("Reference plane Z = %.4f  (mesh Z range: %.4f – %.4f)", z_ref, z_min, z_max)

    # Numerical integration via horizontal slices
    n_slices = max(500, int((z_max - z_min) * 100))  # adaptive resolution
    z_values = np.linspace(z_min, z_max, n_slices)
    dz = (z_max - z_min) / n_slices

    cut_vol = 0.0
    fill_vol = 0.0

    for z in z_values:
        try:
            section = mesh.section(plane_origin=np.array([0, 0, z]),
                                   plane_normal=np.array([0, 0, 1]))
            if section is None:
                continue
            path_2d, _ = section.to_planar()
            area = float(path_2d.area)
        except Exception:
            continue

        if z > z_ref:
            cut_vol += area * dz
        else:
            fill_vol += area * dz

    result = {
        "cut_volume": cut_vol,
        "fill_volume": fill_vol,
        "net_volume": cut_vol - fill_vol,
        "plane_z": z_ref,
        "unit": "cubic (same unit as mesh coordinates)",
    }
    log.info("Cut/fill result: %s", result)
    return result


def stockpile_volume(mesh: trimesh.Trimesh, ground_percentile: float = 5.0) -> dict:
    """
    Estimate the volume of a stockpile sitting on flat ground.

    Sets the reference plane at the given percentile of Z-values
    and computes volume above that plane.

    Args:
        mesh: The 3D mesh.
        ground_percentile: Percentile of Z-values to use as ground level.

    Returns:
        Dict with volume and ground_z.
    """
    z_ground = float(np.percentile(mesh.vertices[:, 2], ground_percentile))
    log.info("Estimated ground Z (percentile %.1f): %.4f", ground_percentile, z_ground)

    result = cut_fill_volume(mesh, plane_origin=np.array([0.0, 0.0, z_ground]))
    return {
        "volume_above_ground": result["cut_volume"],
        "ground_z": z_ground,
        "unit": result["unit"],
    }


def volume_between_meshes(mesh_before: trimesh.Trimesh,
                          mesh_after: trimesh.Trimesh,
                          n_samples: int = 500_000) -> dict:
    """
    Estimate the volume difference between two meshes by ray-casting.

    Useful for comparing two surveys (e.g., before/after excavation).

    Shoots rays downward on a grid, measures height difference.
    """
    bounds = np.vstack([mesh_before.bounds, mesh_after.bounds])
    x_min, y_min = bounds[:, 0].min(), bounds[:, 1].min()
    x_max, y_max = bounds[:, 0].max(), bounds[:, 1].max()

    area = (x_max - x_min) * (y_max - y_min)
    n_side = int(np.sqrt(n_samples))
    xs = np.linspace(x_min, x_max, n_side)
    ys = np.linspace(y_min, y_max, n_side)
    cell_area = (xs[1] - xs[0]) * (ys[1] - ys[0]) if n_side > 1 else area / n_samples

    grid_x, grid_y = np.meshgrid(xs, ys)
    origins = np.column_stack([
        grid_x.ravel(),
        grid_y.ravel(),
        np.full(grid_x.size, bounds[:, 2].max() + 10.0),
    ])
    directions = np.tile([0.0, 0.0, -1.0], (len(origins), 1))

    # Cast rays on both meshes
    hits_before, _, _ = mesh_before.ray.intersects_location(origins, directions)
    hits_after, _, _ = mesh_after.ray.intersects_location(origins, directions)

    if len(hits_before) == 0 or len(hits_after) == 0:
        raise RuntimeError("Ray casting missed one of the meshes — check alignment")

    # For each (x, y) cell take the highest intersection Z
    def _z_map(hits):
        z_map = {}
        for pt in hits:
            key = (round(pt[0], 6), round(pt[1], 6))
            if key not in z_map or pt[2] > z_map[key]:
                z_map[key] = pt[2]
        return z_map

    z_before = _z_map(hits_before)
    z_after = _z_map(hits_after)

    common_keys = set(z_before) & set(z_after)
    if not common_keys:
        raise RuntimeError("No overlapping ray hits between meshes")

    diffs = np.array([z_after[k] - z_before[k] for k in common_keys])
    cut = float(np.sum(diffs[diffs < 0]) * cell_area * -1)
    fill = float(np.sum(diffs[diffs > 0]) * cell_area)

    result = {
        "cut_volume": cut,
        "fill_volume": fill,
        "net_volume": fill - cut,
        "samples_used": len(common_keys),
        "unit": "cubic (same unit as mesh coordinates)",
    }
    log.info("Mesh comparison: %s", result)
    return result
