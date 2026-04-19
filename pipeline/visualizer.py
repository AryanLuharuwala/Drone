"""
Interactive mesh visualizer with slicing planes for volume calculation.

Uses PyVista for 3D rendering with interactive clip planes.
"""

import logging
from pathlib import Path

import numpy as np
import pyvista as pv
import trimesh

log = logging.getLogger(__name__)


def _trimesh_to_pyvista(mesh: trimesh.Trimesh) -> pv.PolyData:
    """Convert trimesh mesh to PyVista PolyData."""
    faces = mesh.faces
    # PyVista needs faces prefixed with vertex count per face
    pv_faces = np.column_stack([
        np.full(len(faces), 3, dtype=np.int64),
        faces,
    ]).ravel()
    return pv.PolyData(mesh.vertices, pv_faces)


class MeshVisualizer:
    """Interactive mesh viewer with volume calculation via clip planes."""

    def __init__(self, mesh_path: str | Path):
        self.mesh_path = Path(mesh_path)
        self.tri_mesh = trimesh.load(str(self.mesh_path), force="mesh")
        self.pv_mesh = _trimesh_to_pyvista(self.tri_mesh)
        self.clipped_mesh = None
        self.clip_bounds = None
        self.plotter = None

    def _compute_volume(self, clipped: pv.PolyData) -> dict:
        """Compute volume of a clipped region."""
        if clipped.n_cells == 0:
            return {"volume": 0.0, "n_faces": 0, "n_vertices": 0}

        # Convert back to trimesh for volume calculation
        faces = clipped.faces.reshape(-1, 4)[:, 1:]  # strip the "3" prefix
        tri = trimesh.Trimesh(vertices=clipped.points, faces=faces)

        vol = float(tri.volume) if tri.is_watertight else float(abs(tri.volume))
        return {
            "volume": vol,
            "n_faces": len(faces),
            "n_vertices": len(clipped.points),
            "watertight": tri.is_watertight,
            "bounds_min": clipped.bounds[0].tolist(),
            "bounds_max": clipped.bounds[1].tolist(),
        }

    def run(self):
        """Launch the interactive visualizer."""
        pl = pv.Plotter(title="Mesh Volume Calculator")
        pl.set_background("white", top="lightblue")

        bounds = self.pv_mesh.bounds
        x_range = bounds[1] - bounds[0]
        y_range = bounds[3] - bounds[2]
        z_range = bounds[5] - bounds[4]
        center = self.pv_mesh.center

        # State for tracking
        state = {
            "clip_widget_active": False,
            "box_bounds": None,
            "volume_text": None,
            "clipped_actor": None,
        }

        # Add the full mesh
        pl.add_mesh(
            self.pv_mesh,
            color="lightgrey",
            opacity=0.3,
            label="Full mesh",
        )

        # Volume display text
        state["volume_text"] = pl.add_text(
            "Press 'B' for box clip | 'X/Y/Z' for axis slice | 'R' to reset | 'V' for volume",
            position="upper_left",
            font_size=10,
            color="black",
        )

        def _update_volume_text(msg):
            pl.add_text(
                msg,
                position="upper_left",
                font_size=10,
                color="black",
                name="info_text",
            )

        def _on_box_clip(clipped):
            """Called when the box clip widget changes."""
            state["clipped_mesh"] = clipped
            if clipped.n_cells > 0:
                vol_info = self._compute_volume(clipped)
                self.clipped_mesh = clipped
                _update_volume_text(
                    f"Selected region: {vol_info['n_faces']:,} faces | "
                    f"Volume: {vol_info['volume']:,.4f} cubic units | "
                    f"Watertight: {vol_info['watertight']}"
                )

        def toggle_box_clip():
            if state["clip_widget_active"]:
                pl.clear_box_widgets()
                state["clip_widget_active"] = False
                _update_volume_text("Box clip removed. Press 'B' to add again.")
            else:
                pl.add_box_widget(
                    callback=_on_box_clip,
                    bounds=self.pv_mesh.bounds,
                    factor=1.1,
                    rotation_enabled=True,
                    color="red",
                    use_planes=False,
                )
                state["clip_widget_active"] = True
                _update_volume_text("Drag the box handles to select a region. Press 'V' for volume.")

        def clip_x():
            pl.clear_box_widgets()
            state["clip_widget_active"] = False
            clipped = self.pv_mesh.clip("x", origin=center)
            pl.add_mesh(clipped, color="steelblue", opacity=0.8, name="clipped")
            vol_info = self._compute_volume(clipped)
            self.clipped_mesh = clipped
            _update_volume_text(
                f"X+ half: {vol_info['n_faces']:,} faces | "
                f"Volume: {vol_info['volume']:,.4f} cubic units"
            )

        def clip_y():
            pl.clear_box_widgets()
            state["clip_widget_active"] = False
            clipped = self.pv_mesh.clip("y", origin=center)
            pl.add_mesh(clipped, color="steelblue", opacity=0.8, name="clipped")
            vol_info = self._compute_volume(clipped)
            self.clipped_mesh = clipped
            _update_volume_text(
                f"Y+ half: {vol_info['n_faces']:,} faces | "
                f"Volume: {vol_info['volume']:,.4f} cubic units"
            )

        def clip_z():
            pl.clear_box_widgets()
            state["clip_widget_active"] = False
            clipped = self.pv_mesh.clip("z", origin=center)
            pl.add_mesh(clipped, color="steelblue", opacity=0.8, name="clipped")
            vol_info = self._compute_volume(clipped)
            self.clipped_mesh = clipped
            _update_volume_text(
                f"Z+ half (above center): {vol_info['n_faces']:,} faces | "
                f"Volume: {vol_info['volume']:,.4f} cubic units"
            )

        def reset_view():
            pl.clear_box_widgets()
            state["clip_widget_active"] = False
            pl.remove_actor("clipped")
            self.clipped_mesh = None
            _update_volume_text(
                "Press 'B' for box clip | 'X/Y/Z' for axis slice | 'R' to reset | 'V' for volume"
            )

        def show_volume():
            if self.clipped_mesh is not None and self.clipped_mesh.n_cells > 0:
                vol_info = self._compute_volume(self.clipped_mesh)
                msg = (
                    f"VOLUME: {vol_info['volume']:,.4f} cubic units\n"
                    f"Faces: {vol_info['n_faces']:,} | Vertices: {vol_info['n_vertices']:,}\n"
                    f"Watertight: {vol_info['watertight']}\n"
                    f"Bounds: {vol_info['bounds_min']} → {vol_info['bounds_max']}"
                )
                _update_volume_text(msg)
                print("\n" + "=" * 50)
                print(msg)
                print("=" * 50)
            else:
                _update_volume_text("No region selected. Use B/X/Y/Z to clip first.")

        def add_slice_along_z():
            """Add an interactive Z-plane slider for slicing."""
            pl.clear_box_widgets()
            state["clip_widget_active"] = False

            def slice_callback(value):
                clipped = self.pv_mesh.clip("z", origin=(center[0], center[1], value))
                pl.add_mesh(clipped, color="steelblue", opacity=0.8, name="clipped")
                vol_info = self._compute_volume(clipped)
                self.clipped_mesh = clipped
                _update_volume_text(
                    f"Z slice at {value:.2f} | "
                    f"Volume above: {vol_info['volume']:,.4f} cubic units | "
                    f"Faces: {vol_info['n_faces']:,}"
                )

            pl.add_slider_widget(
                slice_callback,
                rng=(bounds[4], bounds[5]),
                value=center[2],
                title="Z Slice Height",
                pointa=(0.02, 0.1),
                pointb=(0.02, 0.9),
                style="modern",
                color="steelblue",
            )

        # Key bindings
        pl.add_key_event("b", toggle_box_clip)
        pl.add_key_event("x", clip_x)
        pl.add_key_event("y", clip_y)
        pl.add_key_event("z", clip_z)
        pl.add_key_event("r", reset_view)
        pl.add_key_event("v", show_volume)
        pl.add_key_event("s", add_slice_along_z)

        # Add axes and info
        pl.add_axes()
        pl.add_bounding_box(color="grey", opacity=0.1)

        print("\n" + "=" * 60)
        print("INTERACTIVE MESH VOLUME CALCULATOR")
        print("=" * 60)
        print(f"Mesh: {self.mesh_path.name}")
        print(f"Vertices: {self.pv_mesh.n_points:,} | Faces: {self.pv_mesh.n_cells:,}")
        print(f"Bounds: X[{bounds[0]:.2f}, {bounds[1]:.2f}] "
              f"Y[{bounds[2]:.2f}, {bounds[3]:.2f}] "
              f"Z[{bounds[4]:.2f}, {bounds[5]:.2f}]")
        print("-" * 60)
        print("Controls:")
        print("  B - Box clip (drag handles to select region)")
        print("  S - Slider slice along Z axis")
        print("  X - Clip X+ half")
        print("  Y - Clip Y+ half")
        print("  Z - Clip Z+ half")
        print("  V - Print volume of selected region")
        print("  R - Reset (remove all clips)")
        print("  Left-click + drag  - Rotate")
        print("  Scroll             - Zoom")
        print("  Middle-click + drag - Pan")
        print("=" * 60 + "\n")

        pl.show()

        return self.clipped_mesh


def visualize(mesh_path: str | Path):
    """Launch the interactive visualizer."""
    viz = MeshVisualizer(mesh_path)
    return viz.run()
