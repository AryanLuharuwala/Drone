"""
Photogrammetry pipeline: drone images → sparse → dense → mesh.

Uses COLMAP for SfM + dense reconstruction, OpenMVS for meshing.

Optimizations for speed:
  - Sequential matcher instead of exhaustive (O(n) vs O(n²) for drone flights)
  - GPU-accelerated SIFT extraction + matching
  - Reduced PatchMatch iterations + image size for VRAM-constrained GPUs
  - Batch processing: split large datasets into chunks
  - Multi-threaded mapper and feature extraction
"""

import logging
import math
import os
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

OPENMVS_BIN = Path("/home/boom/startup/Photogammetry/openMVS/make/bin")
COLMAP_BIN = str(Path("/home/boom/startup/Photogammetry/colmap-3.13.0/install/bin/colmap"))

# Detect available CPU cores
NUM_THREADS = str(os.cpu_count() or 12)


def _run(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    """Run a subprocess, log it, and raise on failure."""
    log.info("Running: %s", " ".join(str(c) for c in cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("%s failed (exit %d):\nstdout: %s\nstderr: %s",
                  desc, result.returncode, result.stdout[-2000:], result.stderr[-2000:])
        raise RuntimeError(f"{desc} failed with exit code {result.returncode}")
    log.info("%s completed successfully.", desc)
    return result


def _count_images(image_dir: Path) -> int:
    """Count image files in a directory."""
    exts = ("*.jpg", "*.JPG", "*.jpeg", "*.JPEG", "*.png", "*.PNG",
            "*.tif", "*.TIF", "*.tiff", "*.TIFF")
    return sum(len(list(image_dir.glob(e))) for e in exts)


# ---------------------------------------------------------------------------
# Quality presets — tunable knobs for speed vs. quality tradeoff
# ---------------------------------------------------------------------------

QUALITY_PRESETS = {
    "fast": {
        "max_image_size": 1200,
        "max_num_features": 2048,
        "matcher": "sequential",
        "sequential_overlap": 10,
        "pms_max_image_size": 1200,
        "pms_num_iterations": 3,
        "pms_window_radius": 3,
        "pms_geom_consistency": 0,
        "mvs_resolution_level": 3,
    },
    "medium": {
        "max_image_size": 1600,
        "max_num_features": 4096,
        "matcher": "sequential",
        "sequential_overlap": 15,
        "pms_max_image_size": 1600,
        "pms_num_iterations": 5,
        "pms_window_radius": 5,
        "pms_geom_consistency": 0,
        "mvs_resolution_level": 2,
    },
    "high": {
        "max_image_size": 2400,
        "max_num_features": 8192,
        "matcher": "sequential",
        "sequential_overlap": 20,
        "pms_max_image_size": 2000,
        "pms_num_iterations": 5,
        "pms_window_radius": 5,
        "pms_geom_consistency": 1,
        "mvs_resolution_level": 1,
    },
    "ultra": {
        # No limits — use all available GPU memory
        "max_image_size": -1,   # full resolution, no downscale
        "max_num_features": -1, # unlimited SIFT features
        "matcher": "exhaustive",
        "sequential_overlap": 25,
        "pms_max_image_size": -1,  # full resolution PatchMatch
        "pms_num_iterations": 7,
        "pms_window_radius": 5,
        "pms_geom_consistency": 1,
        "mvs_resolution_level": 0, # full resolution MVS
    },
}


def _get_gpu_vram_mb() -> int:
    """Try to detect GPU VRAM in MB. Returns 4096 as fallback."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return int(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return 4096  # fallback: assume 4GB


def auto_tune_for_gpu(vram_mb: int, n_images: int) -> dict:
    """
    Auto-tune parameters to saturate GPU memory.

    Fills VRAM by maximizing image size and feature count
    relative to available memory.
    """
    # SIFT GPU needs ~4 bytes/pixel + overhead. PatchMatch needs ~40 bytes/pixel.
    # Target: use 90% of VRAM for the heaviest step (PatchMatch).
    usable_mb = int(vram_mb * 0.90)

    # PatchMatch memory per image pair: ~40 bytes/pixel × 2 images
    # max_pixels = usable_bytes / 80
    max_pixels = (usable_mb * 1024 * 1024) // 80
    max_side = int(math.sqrt(max_pixels * (4 / 3)))  # assume 4:3 aspect

    # SIFT extraction is less memory-hungry, can go higher
    sift_max = min(max_side + 800, 4000)

    # Features scale with image size
    max_features = min(32768, max(4096, max_side * 5))

    # Matcher strategy depends on dataset size
    if n_images > 500:
        matcher = "sequential"
    elif n_images > 200:
        matcher = "sequential"
    else:
        matcher = "exhaustive"

    preset = {
        "max_image_size": sift_max,
        "max_num_features": max_features,
        "matcher": matcher,
        "sequential_overlap": min(25, max(10, n_images // 10)),
        "pms_max_image_size": max_side,
        "pms_num_iterations": 5,
        "pms_window_radius": 5,
        "pms_geom_consistency": 1 if usable_mb > 3000 else 0,
        "mvs_resolution_level": 0 if usable_mb > 6000 else 1 if usable_mb > 3000 else 2,
    }
    log.info("Auto-tuned for %d MB VRAM, %d images: max_image=%d, max_features=%d, "
             "pms_image=%d, matcher=%s",
             vram_mb, n_images, sift_max, max_features, max_side, matcher)
    return preset


# ---------------------------------------------------------------------------
# Batch splitting for large datasets
# ---------------------------------------------------------------------------

def _split_images_into_batches(image_dir: Path, batch_size: int) -> list[list[Path]]:
    """Split images into batches for processing."""
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in exts
    )
    if not images:
        raise RuntimeError(f"No images found in {image_dir}")

    batches = []
    for i in range(0, len(images), batch_size):
        batches.append(images[i:i + batch_size])
    return batches


def _create_batch_dir(workspace: Path, batch_idx: int, images: list[Path]) -> Path:
    """Create a temporary directory with symlinks to batch images."""
    batch_dir = workspace / f"batch_{batch_idx:03d}" / "images"
    batch_dir.mkdir(parents=True, exist_ok=True)
    for img in images:
        link = batch_dir / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
    return batch_dir


# ---------------------------------------------------------------------------
# SfM pipeline
# ---------------------------------------------------------------------------

def run_colmap_sfm(image_dir: Path, workspace: Path, *, camera_model: str = "OPENCV",
                   use_gpu: bool = True, quality: str = "medium") -> Path:
    """Run COLMAP feature extraction + matching + sparse reconstruction."""
    preset = QUALITY_PRESETS[quality]
    database_path = workspace / "database.db"
    sparse_dir = workspace / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)

    gpu_flag = "1" if use_gpu else "0"

    # Feature extraction — GPU + multi-threaded
    _run([
        COLMAP_BIN, "feature_extractor",
        "--database_path", str(database_path),
        "--image_path", str(image_dir),
        "--ImageReader.camera_model", camera_model,
        "--ImageReader.single_camera", "1",
        "--FeatureExtraction.use_gpu", gpu_flag,
        "--FeatureExtraction.num_threads", NUM_THREADS,
        "--SiftExtraction.max_image_size", str(preset["max_image_size"]),
        "--SiftExtraction.max_num_features", str(preset["max_num_features"]),
    ], "Feature extraction")

    # Matching — sequential for drone (images are in flight order)
    n_images = _count_images(image_dir)
    if preset["matcher"] == "sequential" and n_images > 30:
        log.info("Using sequential matcher (n=%d, overlap=%d)",
                 n_images, preset["sequential_overlap"])
        _run([
            COLMAP_BIN, "sequential_matcher",
            "--database_path", str(database_path),
            "--FeatureMatching.use_gpu", gpu_flag,
            "--FeatureMatching.num_threads", NUM_THREADS,
            "--SequentialMatching.overlap", str(preset["sequential_overlap"]),
            "--SequentialMatching.quadratic_overlap", "1",
        ], "Sequential matching")
    else:
        log.info("Using exhaustive matcher (n=%d)", n_images)
        _run([
            COLMAP_BIN, "exhaustive_matcher",
            "--database_path", str(database_path),
            "--FeatureMatching.use_gpu", gpu_flag,
            "--FeatureMatching.num_threads", NUM_THREADS,
            "--ExhaustiveMatching.block_size", "50",
        ], "Exhaustive matching")

    # Sparse reconstruction — multi-threaded mapper
    _run([
        COLMAP_BIN, "mapper",
        "--database_path", str(database_path),
        "--image_path", str(image_dir),
        "--output_path", str(sparse_dir),
        "--Mapper.num_threads", NUM_THREADS,
    ], "Sparse reconstruction")

    # Use the largest model (usually sparse/0)
    models = sorted(sparse_dir.iterdir())
    if not models:
        raise RuntimeError("COLMAP mapper produced no models")
    best_model = models[0]
    log.info("Using sparse model: %s", best_model)
    return best_model


# ---------------------------------------------------------------------------
# Dense reconstruction (COLMAP PatchMatch — GPU required)
# ---------------------------------------------------------------------------

def run_colmap_dense(image_dir: Path, sparse_model: Path, workspace: Path,
                     *, use_gpu: bool = True, quality: str = "medium") -> Path:
    """Run COLMAP dense reconstruction with GPU-optimized PatchMatch."""
    preset = QUALITY_PRESETS[quality]
    dense_dir = workspace / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    # Image undistortion
    _run([
        COLMAP_BIN, "image_undistorter",
        "--image_path", str(image_dir),
        "--input_path", str(sparse_model),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
    ], "Image undistortion")

    if use_gpu:
        # GPU PatchMatch stereo — tuned for 4GB VRAM
        _run([
            COLMAP_BIN, "patch_match_stereo",
            "--workspace_path", str(dense_dir),
            "--PatchMatchStereo.gpu_index", "0",
            "--PatchMatchStereo.max_image_size", str(preset["pms_max_image_size"]),
            "--PatchMatchStereo.num_iterations", str(preset["pms_num_iterations"]),
            "--PatchMatchStereo.window_radius", str(preset["pms_window_radius"]),
            "--PatchMatchStereo.geom_consistency", str(preset["pms_geom_consistency"]),
            # Speed: skip geometric consistency pass on fast/medium
            "--PatchMatchStereo.filter", "1",
            "--PatchMatchStereo.filter_min_num_consistent", "2",
        ], "Patch-match stereo")
    else:
        raise RuntimeError("COLMAP PatchMatch requires a GPU. Use --mesh-method openmvs for CPU.")

    # Stereo fusion → dense point cloud
    fused_ply = dense_dir / "fused.ply"
    _run([
        COLMAP_BIN, "stereo_fusion",
        "--workspace_path", str(dense_dir),
        "--output_path", str(fused_ply),
        "--StereoFusion.min_num_pixels", "3",
    ], "Stereo fusion")

    if not fused_ply.exists():
        raise RuntimeError("Stereo fusion did not produce fused.ply")
    log.info("Dense point cloud: %s", fused_ply)
    return fused_ply


# ---------------------------------------------------------------------------
# Undistortion only (for OpenMVS path)
# ---------------------------------------------------------------------------

def run_colmap_undistort(image_dir: Path, sparse_model: Path, workspace: Path) -> Path:
    """Run only COLMAP image undistortion (no dense stereo)."""
    dense_dir = workspace / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)

    _run([
        COLMAP_BIN, "image_undistorter",
        "--image_path", str(image_dir),
        "--input_path", str(sparse_model),
        "--output_path", str(dense_dir),
        "--output_type", "COLMAP",
    ], "Image undistortion")

    log.info("Undistorted images: %s", dense_dir)
    return dense_dir


# ---------------------------------------------------------------------------
# OpenMVS pipeline (CPU-friendly alternative to COLMAP dense)
# ---------------------------------------------------------------------------

def run_openmvs_mesh(sparse_model: Path, dense_dir: Path, workspace: Path,
                     *, use_gpu: bool = True, quality: str = "medium") -> Path:
    """Convert COLMAP output to OpenMVS, densify (CPU), and reconstruct mesh."""
    preset = QUALITY_PRESETS[quality]
    mvs_dir = workspace / "mvs"
    mvs_dir.mkdir(parents=True, exist_ok=True)

    # Place MVS files in dense_dir so the default relative "images/" path
    # resolves to dense_dir/images/ where the undistorted images live.
    abs_dense = str(dense_dir.resolve())
    scene_mvs = dense_dir / "scene.mvs"
    dense_mvs = dense_dir / "scene_dense.mvs"
    mesh_mvs = dense_dir / "scene_dense_mesh.mvs"
    mesh_ply = dense_dir / "scene_dense_mesh.ply"

    # InterfaceCOLMAP: working-folder = dense_dir so "images/" resolves correctly
    _run([
        str(OPENMVS_BIN / "InterfaceCOLMAP"),
        "--working-folder", abs_dense,
        "--input-file", abs_dense,
        "--output-file", str(scene_mvs.resolve()),
    ], "InterfaceCOLMAP")

    # Densify point cloud (OpenMVS)
    _run([
        str(OPENMVS_BIN / "DensifyPointCloud"),
        "--working-folder", abs_dense,
        "--input-file", str(scene_mvs.resolve()),
        "--output-file", str(dense_mvs.resolve()),
        "--resolution-level", str(preset["mvs_resolution_level"]),
        "--number-views", "4",
        "--max-threads", NUM_THREADS,
    ], "DensifyPointCloud")

    # Reconstruct mesh
    _run([
        str(OPENMVS_BIN / "ReconstructMesh"),
        "--working-folder", abs_dense,
        "--input-file", str(dense_mvs.resolve()),
        "--output-file", str(mesh_mvs.resolve()),
    ], "ReconstructMesh")

    if not mesh_ply.exists():
        raise RuntimeError(f"Mesh reconstruction did not produce {mesh_ply}")
    log.info("Mesh: %s", mesh_ply)
    return mesh_ply


def run_colmap_poisson_mesh(dense_dir: Path, workspace: Path) -> Path:
    """Alternative: use COLMAP's Poisson mesher on the fused point cloud."""
    fused_ply = dense_dir / "fused.ply"
    mesh_ply = workspace / "mesh_poisson.ply"

    _run([
        COLMAP_BIN, "poisson_mesher",
        "--input_path", str(fused_ply),
        "--output_path", str(mesh_ply),
    ], "Poisson mesher")

    if not mesh_ply.exists():
        raise RuntimeError("Poisson mesher did not produce mesh")
    log.info("Poisson mesh: %s", mesh_ply)
    return mesh_ply


# ---------------------------------------------------------------------------
# Batch processing for large datasets
# ---------------------------------------------------------------------------

def reconstruct_batch(image_dir: Path, output_dir: Path, *,
                      batch_size: int = 200,
                      use_gpu: bool = True,
                      camera_model: str = "OPENCV",
                      quality: str = "medium",
                      mesh_method: str = "openmvs",
                      max_gpu: bool = False) -> list[Path]:
    """
    Process a large dataset in batches.

    Splits images into overlapping batches, runs reconstruction on each,
    and returns a list of mesh paths. Overlap between batches ensures
    coverage at boundaries.

    Args:
        image_dir: Directory containing all drone images.
        output_dir: Output root directory.
        batch_size: Images per batch (with 20% overlap).
        use_gpu: Use GPU acceleration.
        camera_model: COLMAP camera model.
        quality: Quality preset (fast/medium/high/ultra).
        mesh_method: Meshing method.

    Returns:
        List of paths to mesh PLY files (one per batch).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_images = _count_images(image_dir)
    if n_images <= batch_size:
        log.info("Dataset has %d images, no batching needed.", n_images)
        mesh = reconstruct(image_dir, output_dir, use_gpu=use_gpu,
                           camera_model=camera_model, quality=quality,
                           mesh_method=mesh_method, max_gpu=max_gpu)
        return [mesh]

    # Overlap batches by 20% for continuity
    overlap = max(10, batch_size // 5)
    step = batch_size - overlap

    batches = _split_images_into_batches(image_dir, batch_size)
    # Re-split with overlap
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    all_images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
    batches = []
    for start in range(0, len(all_images), step):
        batch = all_images[start:start + batch_size]
        if len(batch) < 5:
            # Too few images for SfM — merge with previous batch
            if batches:
                batches[-1].extend(batch)
            continue
        batches.append(batch)

    log.info("Split %d images into %d batches (size=%d, overlap=%d)",
             n_images, len(batches), batch_size, overlap)

    mesh_paths = []
    for i, batch_images in enumerate(batches):
        log.info("=== Batch %d/%d (%d images) ===", i + 1, len(batches), len(batch_images))
        batch_image_dir = _create_batch_dir(output_dir, i, batch_images)
        batch_output = output_dir / f"batch_{i:03d}"

        try:
            mesh = reconstruct(
                batch_image_dir, batch_output,
                use_gpu=use_gpu,
                camera_model=camera_model,
                quality=quality,
                mesh_method=mesh_method,
                max_gpu=max_gpu,
            )
            mesh_paths.append(mesh)
        except RuntimeError as e:
            log.error("Batch %d failed: %s — skipping", i, e)
            continue

    log.info("Completed %d/%d batches successfully.", len(mesh_paths), len(batches))
    return mesh_paths


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def reconstruct(image_dir: Path, output_dir: Path, *,
                use_gpu: bool = True,
                camera_model: str = "OPENCV",
                quality: str = "medium",
                mesh_method: str = "openmvs",
                max_gpu: bool = False) -> Path:
    """
    Full pipeline: images → mesh.

    Args:
        image_dir: Directory containing drone images.
        output_dir: Where to write all outputs.
        use_gpu: Use GPU acceleration.
        camera_model: COLMAP camera model (OPENCV, PINHOLE, etc.).
        quality: Quality preset — "fast", "medium", "high", "ultra".
        mesh_method: "openmvs" (CPU-friendly) or "colmap_dense" (GPU, then Poisson).
        max_gpu: Auto-tune to fill all available GPU memory.

    Returns:
        Path to the final mesh PLY file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_images = _count_images(image_dir)
    if max_gpu and use_gpu:
        vram_mb = _get_gpu_vram_mb()
        preset = auto_tune_for_gpu(vram_mb, n_images)
        # Override QUALITY_PRESETS temporarily for sub-functions
        QUALITY_PRESETS["_auto"] = preset
        quality = "_auto"

    preset = QUALITY_PRESETS[quality]
    log.info("Quality preset: %s — %s", quality, preset)

    log.info("=== Step 1/3: Sparse reconstruction (SfM) ===")
    sparse_model = run_colmap_sfm(image_dir, output_dir, camera_model=camera_model,
                                  use_gpu=use_gpu, quality=quality)

    if mesh_method == "colmap_dense" and use_gpu:
        # Full GPU path: COLMAP dense → Poisson mesh
        log.info("=== Step 2/3: Dense reconstruction (COLMAP GPU PatchMatch) ===")
        fused_ply = run_colmap_dense(image_dir, sparse_model, output_dir,
                                     use_gpu=use_gpu, quality=quality)
        log.info("=== Step 3/3: Poisson mesh ===")
        dense_dir = output_dir / "dense"
        mesh_ply = run_colmap_poisson_mesh(dense_dir, output_dir)
    else:
        # CPU-friendly path: undistort → OpenMVS
        log.info("=== Step 2/3: Image undistortion ===")
        dense_dir = run_colmap_undistort(image_dir, sparse_model, output_dir)

        log.info("=== Step 3/3: Dense reconstruction + Mesh (OpenMVS) ===")
        mesh_ply = run_openmvs_mesh(sparse_model, dense_dir, output_dir,
                                    use_gpu=use_gpu, quality=quality)

    log.info("=== Pipeline complete. Mesh: %s ===", mesh_ply)
    return mesh_ply
