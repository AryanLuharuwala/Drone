"""
GPS/EXIF extraction for geotagged drone images.

Extracts GPS coordinates from image EXIF, converts them to a local ENU
(East-North-Up) Cartesian frame, and writes COLMAP-compatible priors.

COLMAP accepts GPS priors through:
  1. `image_list.txt` with image names (passed to feature_extractor).
  2. `model_aligner` applied post-SfM with known image positions to
     rigidly align the sparse model to the world frame (metric scale +
     georeference).

This module does (2) — the cleanest approach since COLMAP's feature
extractor doesn't consume GPS priors directly during SfM.
"""

from __future__ import annotations

import json
import logging
import math
import subprocess
from pathlib import Path
from typing import Optional

from PIL import Image
from PIL.ExifTags import GPSTAGS, TAGS

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EXIF parsing
# ---------------------------------------------------------------------------

def _to_deg(val) -> float:
    """Convert EXIF rational GPS coord [(deg,min,sec)] → decimal degrees."""
    if val is None:
        return float("nan")
    d, m, s = val
    return float(d) + float(m) / 60.0 + float(s) / 3600.0


def extract_gps(image_path: Path) -> Optional[dict]:
    """Return {lat, lon, alt} decimal degrees/meters, or None if no GPS tag."""
    try:
        with Image.open(image_path) as img:
            exif = img._getexif() or {}
    except Exception as e:
        log.debug("Failed to read EXIF from %s: %s", image_path.name, e)
        return None

    gps_info = {}
    for tag, val in exif.items():
        if TAGS.get(tag) == "GPSInfo":
            for t, v in val.items():
                gps_info[GPSTAGS.get(t, t)] = v
            break

    if not gps_info or "GPSLatitude" not in gps_info or "GPSLongitude" not in gps_info:
        return None

    lat = _to_deg(gps_info["GPSLatitude"])
    lon = _to_deg(gps_info["GPSLongitude"])
    if gps_info.get("GPSLatitudeRef") == "S":
        lat = -lat
    if gps_info.get("GPSLongitudeRef") == "W":
        lon = -lon

    alt = float(gps_info.get("GPSAltitude", 0) or 0)
    if gps_info.get("GPSAltitudeRef") in (1, b"\x01"):
        alt = -alt

    return {"lat": lat, "lon": lon, "alt": alt}


# ---------------------------------------------------------------------------
# WGS84 → local ENU conversion
# ---------------------------------------------------------------------------

_WGS84_A = 6378137.0           # equatorial radius (m)
_WGS84_F = 1.0 / 298.257223563 # flattening
_WGS84_E2 = _WGS84_F * (2 - _WGS84_F)


def _geodetic_to_ecef(lat_deg: float, lon_deg: float, alt: float):
    """WGS84 (lat,lon,alt) → ECEF (X,Y,Z) meters."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    N = _WGS84_A / math.sqrt(1 - _WGS84_E2 * math.sin(lat) ** 2)
    x = (N + alt) * math.cos(lat) * math.cos(lon)
    y = (N + alt) * math.cos(lat) * math.sin(lon)
    z = (N * (1 - _WGS84_E2) + alt) * math.sin(lat)
    return x, y, z


def _ecef_to_enu(x, y, z, lat0_deg, lon0_deg, alt0):
    """ECEF → local ENU relative to (lat0,lon0,alt0)."""
    x0, y0, z0 = _geodetic_to_ecef(lat0_deg, lon0_deg, alt0)
    dx, dy, dz = x - x0, y - y0, z - z0
    lat0 = math.radians(lat0_deg)
    lon0 = math.radians(lon0_deg)
    sl, cl = math.sin(lat0), math.cos(lat0)
    so, co = math.sin(lon0), math.cos(lon0)
    e = -so * dx + co * dy
    n = -sl * co * dx - sl * so * dy + cl * dz
    u =  cl * co * dx + cl * so * dy + sl * dz
    return e, n, u


def geodetic_to_enu(lat, lon, alt, origin):
    """Convert (lat,lon,alt) → local ENU relative to origin=(lat0,lon0,alt0)."""
    x, y, z = _geodetic_to_ecef(lat, lon, alt)
    return _ecef_to_enu(x, y, z, *origin)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_all_geotags(image_dir: Path) -> dict[str, dict]:
    """Scan a directory and return {image_name: {lat,lon,alt,east,north,up}}."""
    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in exts)
    geotags = {}
    for img in images:
        gps = extract_gps(img)
        if gps is not None:
            geotags[img.name] = gps

    if not geotags:
        log.warning("No GPS EXIF found in %s", image_dir)
        return {}

    # Use median lat/lon as origin to keep ENU coordinates small
    lats = sorted(g["lat"] for g in geotags.values())
    lons = sorted(g["lon"] for g in geotags.values())
    alts = sorted(g["alt"] for g in geotags.values())
    origin = (lats[len(lats) // 2], lons[len(lons) // 2], alts[len(alts) // 2])

    for name, g in geotags.items():
        e, n, u = geodetic_to_enu(g["lat"], g["lon"], g["alt"], origin)
        g["east"] = e
        g["north"] = n
        g["up"] = u

    log.info("Extracted GPS from %d/%d images. ENU origin: (%.6f, %.6f, %.2f)",
             len(geotags), len(images), *origin)
    return {"origin": origin, "images": geotags}


def write_colmap_geo_priors(geotags: dict, output_file: Path) -> Path:
    """
    Write COLMAP `model_aligner` input file.

    Format (one per line): image_name.jpg  X  Y  Z
    where X,Y,Z are local ENU meters.
    """
    images = geotags.get("images", {})
    if not images:
        raise RuntimeError("No geotags to write")

    with open(output_file, "w") as f:
        for name, g in sorted(images.items()):
            f.write(f"{name} {g['east']:.6f} {g['north']:.6f} {g['up']:.6f}\n")
    log.info("Wrote %d GPS priors to %s", len(images), output_file)
    return output_file


def align_sparse_to_gps(colmap_bin: str, sparse_model: Path, geo_file: Path,
                        output_dir: Path) -> Path:
    """
    Run `colmap model_aligner` to georeference the sparse model.

    Input:  sparse model (BIN/TXT) and geo_file (image_name X Y Z per line).
    Output: aligned sparse model in `output_dir`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        colmap_bin, "model_aligner",
        "--input_path", str(sparse_model),
        "--output_path", str(output_dir),
        "--ref_images_path", str(geo_file),
        "--ref_is_gps", "0",          # ENU meters, not lat/lon
        "--alignment_type", "ecef",
        "--robust_alignment", "1",
        "--robust_alignment_max_error", "3.0",
    ]
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.warning("model_aligner failed: %s", result.stderr[-800:])
        raise RuntimeError("model_aligner failed")
    log.info("Sparse model georeferenced → %s", output_dir)
    return output_dir


def save_geotags_json(geotags: dict, output_file: Path) -> Path:
    """Save the full geotag dict (origin + per-image) as JSON."""
    with open(output_file, "w") as f:
        json.dump(geotags, f, indent=2)
    return output_file
