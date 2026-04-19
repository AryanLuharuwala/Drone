#!/usr/bin/env python3
"""
Drone Photogrammetry Pipeline
==============================
Images → COLMAP SfM → Dense reconstruction → Mesh → Volume calculation.

Usage:
    # Full pipeline: reconstruct mesh and compute volume
    python run_pipeline.py --images ./drone_photos --output ./results

    # Only compute volume on an existing mesh
    python run_pipeline.py --mesh ./results/mvs/scene_dense_mesh.ply --volume

    # Compare two meshes (before/after)
    python run_pipeline.py --mesh-before before.ply --mesh-after after.ply --compare

    # Set a custom ground plane Z for stockpile volume
    python run_pipeline.py --mesh ./mesh.ply --volume --ground-z 10.5

    # Interactive visualizer with volume slicing
    python run_pipeline.py --mesh ./results/dense/scene_dense_mesh.ply --visualize
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path so pipeline package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.reconstruction import reconstruct, reconstruct_batch
from pipeline.visualizer import visualize
from pipeline.volume import (
    cut_fill_volume,
    enclosed_volume,
    load_mesh,
    stockpile_volume,
    volume_between_meshes,
)

import numpy as np


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)-7s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Drone photogrammetry: 3D mesh reconstruction & volume calculation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Reconstruction args
    recon = parser.add_argument_group("Reconstruction")
    recon.add_argument("--images", type=Path, help="Directory of drone images")
    recon.add_argument("--output", type=Path, default=Path("./output"),
                       help="Output directory (default: ./output)")
    recon.add_argument("--camera-model", default="OPENCV",
                       choices=["OPENCV", "PINHOLE", "SIMPLE_RADIAL", "RADIAL"],
                       help="COLMAP camera model (default: OPENCV)")
    recon.add_argument("--mesh-method", default="openmvs",
                       choices=["openmvs", "colmap_dense"],
                       help="Meshing: openmvs (CPU-friendly) or colmap_dense (GPU PatchMatch)")
    recon.add_argument("--no-gpu", action="store_true", help="Disable GPU acceleration")
    recon.add_argument("--quality", default="medium",
                       choices=["fast", "medium", "high", "ultra"],
                       help="Quality preset (default: medium)")
    recon.add_argument("--batch-size", type=int, default=0,
                       help="Enable batch processing with N images per batch (0=disabled)")
    recon.add_argument("--max-gpu", action="store_true",
                       help="Auto-tune to fill all available GPU memory for max speed")

    # Volume args
    vol = parser.add_argument_group("Volume calculation")
    vol.add_argument("--mesh", type=Path, help="Path to existing mesh for volume calculation")
    vol.add_argument("--volume", action="store_true",
                     help="Compute volume after reconstruction (or on --mesh)")
    vol.add_argument("--ground-z", type=float, default=None,
                     help="Custom ground plane Z height for cut/fill volume")
    vol.add_argument("--ground-percentile", type=float, default=5.0,
                     help="Percentile of Z values to use as ground (default: 5)")

    # Comparison args
    comp = parser.add_argument_group("Mesh comparison (before/after)")
    comp.add_argument("--mesh-before", type=Path, help="Mesh from earlier survey")
    comp.add_argument("--mesh-after", type=Path, help="Mesh from later survey")
    comp.add_argument("--compare", action="store_true", help="Compare two meshes")

    # Visualizer
    vis = parser.add_argument_group("Visualization")
    vis.add_argument("--visualize", action="store_true",
                     help="Launch interactive visualizer with volume slicing")

    parser.add_argument("-v", "--verbose", action="store_true")

    args = parser.parse_args()
    setup_logging(args.verbose)
    log = logging.getLogger("pipeline")

    mesh_path = args.mesh

    # --- Reconstruction ---
    if args.images:
        if not args.images.is_dir():
            parser.error(f"Image directory does not exist: {args.images}")

        n_images = len(list(args.images.glob("*.[jJpP][pPnN][gG]")) +
                       list(args.images.glob("*.[tT][iI][fF]")) +
                       list(args.images.glob("*.[tT][iI][fF][fF]")))
        log.info("Found %d images in %s", n_images, args.images)
        if n_images < 3:
            parser.error(f"Need at least 3 images, found {n_images}")

        if args.batch_size > 0:
            mesh_paths = reconstruct_batch(
                image_dir=args.images,
                output_dir=args.output,
                batch_size=args.batch_size,
                use_gpu=not args.no_gpu,
                camera_model=args.camera_model,
                quality=args.quality,
                mesh_method=args.mesh_method,
                max_gpu=args.max_gpu,
            )
            mesh_path = mesh_paths[0] if mesh_paths else None
            log.info("Batch processing produced %d meshes", len(mesh_paths))
        else:
            mesh_path = reconstruct(
                image_dir=args.images,
                output_dir=args.output,
                use_gpu=not args.no_gpu,
                camera_model=args.camera_model,
                quality=args.quality,
                mesh_method=args.mesh_method,
                max_gpu=args.max_gpu,
            )
        args.volume = True  # auto-compute volume after reconstruction
        log.info("Mesh saved to: %s", mesh_path)

    # --- Volume on single mesh ---
    if args.volume or (mesh_path and not args.compare):
        if mesh_path is None:
            parser.error("Provide --images or --mesh for volume calculation")

        mesh = load_mesh(mesh_path)

        print("\n" + "=" * 60)
        print("VOLUME RESULTS")
        print("=" * 60)

        # Enclosed volume
        vol = enclosed_volume(mesh)
        print(f"  Enclosed volume:      {vol:,.4f} cubic units")
        print(f"  Mesh is watertight:   {mesh.is_watertight}")

        # Stockpile / cut-fill volume
        if args.ground_z is not None:
            origin = np.array([0.0, 0.0, args.ground_z])
            result = cut_fill_volume(mesh, plane_origin=origin)
        else:
            result = stockpile_volume(mesh, ground_percentile=args.ground_percentile)

        ground_z = result.get("ground_z", result.get("plane_z"))
        above = result.get("volume_above_ground", result.get("cut_volume"))
        print(f"  Ground plane Z:       {ground_z:,.4f}")
        print(f"  Volume above ground:  {above:,.4f} cubic units")
        if "fill_volume" in result:
            print(f"  Volume below ground:  {result['fill_volume']:,.4f} cubic units")
            print(f"  Net volume:           {result.get('net_volume', 0):,.4f} cubic units")
        print("=" * 60)

        # Save results to JSON
        results_file = (args.output / "volume_results.json") if args.images else (
            mesh_path.parent / "volume_results.json")
        results_file.parent.mkdir(parents=True, exist_ok=True)
        with open(results_file, "w") as f:
            json.dump({
                "mesh_path": str(mesh_path),
                "enclosed_volume": vol,
                "is_watertight": mesh.is_watertight,
                "ground_z": ground_z,
                "volume_above_ground": above,
                **{k: v for k, v in result.items() if isinstance(v, (int, float))},
            }, f, indent=2)
        print(f"\nResults saved to: {results_file}")

    # --- Mesh comparison ---
    if args.compare:
        if not args.mesh_before or not args.mesh_after:
            parser.error("--compare requires --mesh-before and --mesh-after")

        mesh_b = load_mesh(args.mesh_before)
        mesh_a = load_mesh(args.mesh_after)
        result = volume_between_meshes(mesh_b, mesh_a)

        print("\n" + "=" * 60)
        print("MESH COMPARISON (before → after)")
        print("=" * 60)
        print(f"  Material removed (cut):   {result['cut_volume']:,.4f} cubic units")
        print(f"  Material added (fill):    {result['fill_volume']:,.4f} cubic units")
        print(f"  Net change:               {result['net_volume']:,.4f} cubic units")
        print(f"  Ray samples used:         {result['samples_used']:,}")
        print("=" * 60)

    # --- Interactive visualizer ---
    if args.visualize:
        if mesh_path is None:
            parser.error("Provide --images or --mesh for visualization")
        visualize(mesh_path)

    if not args.images and not args.volume and not args.compare and not args.mesh and not args.visualize:
        parser.print_help()


if __name__ == "__main__":
    main()
