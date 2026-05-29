"""
GeoCube slope-monitoring backend.

Architecture:
  - Base Station: bolted to stable bedrock, does not move. Its GPS position
    is the fixed reference. Only tiny GPS receiver noise is added each tick.
  - GeoCubes: embedded in the slope surface, they physically drift with the
    slope. Each tick their GPS position is updated by the slope velocity.
  - Relative displacement = (cube_GPS - base_GPS) − initial_baseline
    This cancels any common-mode GPS error and isolates real slope movement.
"""

import asyncio
import json
import math
import random
from dataclasses import dataclass, field
from typing import List
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

app = FastAPI(title="GeoCube Slope Monitor")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Survey-grade GPS reference location (WGS-84)
REF_LAT = 45.9200
REF_LON  = 7.8600

TERRAIN_EXTENT = 100   # metres — terrain grid side length
TERRAIN_RES    = 64    # heightmap resolution (64×64)


# ─── helpers ────────────────────────────────────────────────────────────────

def meters_to_deg(delta_e_m: float, delta_n_m: float, ref_lat: float):
    """Convert ENU metres offset → GPS degree offsets."""
    d_lon = delta_e_m / (111_000 * math.cos(math.radians(ref_lat)))
    d_lat = delta_n_m / 111_000
    return d_lon, d_lat


def gps_to_enu(lat: float, lon: float, elev: float,
               ref_lat: float, ref_lon: float, ref_elev: float):
    """GPS position → local ENU metres relative to a reference point."""
    e = (lon - ref_lon) * 111_000 * math.cos(math.radians(ref_lat))
    n = (lat - ref_lat) * 111_000
    u = elev - ref_elev
    return e, n, u


# ─── data models ────────────────────────────────────────────────────────────

@dataclass
class BaseStation:
    """Fixed GPS anchor on stable bedrock. Never drifts; tiny receiver noise only."""
    id: str   = "BASE"
    name: str = "Base Station"
    lat: float  = REF_LAT - 0.00005   # ~5 m south of grid centre, on bedrock
    lon: float  = REF_LON - 0.00004
    elev: float = 8.2                  # low elevation — bedrock outcrop
    # GPS receiver jitter (σ ≈ 0.3 mm in horizontal, 0.6 mm vertical)
    noise_h: float = 3e-6    # degrees σ in lat/lon  (≈ 0.33 m × 10⁻³ in ENU)
    noise_v: float = 6e-4    # metres σ in elevation

    def to_dict(self):
        return {"id": self.id, "name": self.name,
                "lat": self.lat, "lon": self.lon, "elev": self.elev}


@dataclass
class GeoCube:
    """
    GPS sensor bolted to the slope surface.
    lat/lon/elev are the *raw* GPS readings — they drift with the slope.
    disp_e/n/u are the *relative* displacements (cube minus base, minus baseline).
    """
    id: str
    name: str
    # Initial GPS position (recorded at deployment)
    lat0: float
    lon0: float
    elev0: float
    # Current GPS position (updated each tick as slope moves)
    lat: float
    lon: float
    elev: float
    # Slope drift velocity (metres / tick, roughly mm/day in the simulation)
    vel_e: float = 0.0
    vel_n: float = 0.0
    vel_u: float = 0.0
    # Relative displacement from base station (metres, ENU) — the measurement
    disp_e: float = 0.0
    disp_n: float = 0.0
    disp_u: float = 0.0
    # Position history for trail rendering (list of [disp_e, disp_n, disp_u])
    trail: List[List[float]] = field(default_factory=list)

    def total_disp(self) -> float:
        return math.sqrt(self.disp_e ** 2 + self.disp_n ** 2 + self.disp_u ** 2)

    def to_dict(self):
        return {
            "id":         self.id,
            "name":       self.name,
            "lat0":       self.lat0,
            "lon0":       self.lon0,
            "elev0":      self.elev0,
            "lat":        self.lat,
            "lon":        self.lon,
            "elev":       self.elev,
            "disp_e":     round(self.disp_e, 4),
            "disp_n":     round(self.disp_n, 4),
            "disp_u":     round(self.disp_u, 4),
            "total_disp": round(self.total_disp(), 4),
            "trail":      self.trail[-40:],
        }


# ─── initial state ──────────────────────────────────────────────────────────

def _make_base() -> BaseStation:
    return BaseStation()


def _make_cubes() -> dict:
    """Five GeoCubes placed across the slope face."""
    cubes = {}
    specs = [
        # (id, name, lat_off, lon_off, elev, vel_e, vel_n, vel_u)
        ("GC001", "Alpha",   +0.00025, +0.00010, 48.2,  0.003,  -0.002,  -0.0006),
        ("GC002", "Beta",    -0.00010, +0.00035, 36.8,  0.005,  -0.0035, -0.0012),
        ("GC003", "Gamma",   +0.00040, -0.00020, 54.5,  0.002,  -0.0015, -0.0004),
        ("GC004", "Delta",   -0.00030, -0.00010, 29.4,  0.007,  -0.005,  -0.0020),
        ("GC005", "Epsilon", +0.00010, +0.00040, 61.1,  0.0015, -0.001,  -0.0003),
    ]
    for cid, name, dlat, dlon, elev, ve, vn, vu in specs:
        lat = REF_LAT + dlat
        lon = REF_LON + dlon
        cubes[cid] = GeoCube(
            id=cid, name=name,
            lat0=lat, lon0=lon, elev0=elev,
            lat=lat,  lon=lon,  elev=elev,
            vel_e=ve, vel_n=vn, vel_u=vu,
        )
    return cubes


base_station: BaseStation = _make_base()
geocubes: dict             = _make_cubes()

# initial_baselines[id] = (e0, n0, u0) — baseline at deployment time
initial_baselines: dict = {}


def _record_baselines():
    """Record ENU vector from base to each cube at time-zero."""
    global initial_baselines
    initial_baselines = {}
    for cube in geocubes.values():
        e, n, u = gps_to_enu(cube.lat0, cube.lon0, cube.elev0,
                              base_station.lat, base_station.lon, base_station.elev)
        initial_baselines[cube.id] = (e, n, u)


_record_baselines()

# ─── broadcast ──────────────────────────────────────────────────────────────

clients: List[WebSocket] = []
sim_running: bool = True
sim_speed:   float = 1.0


async def broadcast(msg: dict):
    payload = json.dumps(msg)
    dead = []
    for ws in clients:
        try:
            await ws.send_text(payload)
        except Exception:
            dead.append(ws)
    for ws in dead:
        clients.remove(ws)


# ─── terrain ────────────────────────────────────────────────────────────────
# x = east from REF (metres), z = north from REF (metres)
# The frontend uses the same formula (mirrored via the heightmap array).

def terrain_height(x_m: float, z_m: float) -> float:
    nx = x_m / 50.0
    nz = z_m / 50.0
    h = (
        22 * math.exp(-((nx - 0.15) ** 2 + (nz - 0.05) ** 2) / 0.10)
        + 14 * math.exp(-((nx + 0.22) ** 2 + (nz + 0.18) ** 2) / 0.18)
        +  3 * math.sin(nx * 4.2) * math.cos(nz * 3.1) * 0.6
        - 10 * nz
    )
    return max(0.0, h)


def _build_heightmap() -> dict:
    s = TERRAIN_RES
    heights = []
    for row in range(s):
        for col in range(s):
            x = (col / (s - 1) - 0.5) * TERRAIN_EXTENT
            z = (row / (s - 1) - 0.5) * TERRAIN_EXTENT
            heights.append(round(terrain_height(x, z), 3))
    return {"size": s, "extent": TERRAIN_EXTENT, "heights": heights}


_HEIGHTMAP = _build_heightmap()


# ─── simulation loop ─────────────────────────────────────────────────────────

async def sim_loop():
    while True:
        await asyncio.sleep(max(0.2, 2.0 / sim_speed))
        if not sim_running:
            continue

        # Add tiny GPS noise to base station (it's fixed; noise is just receiver jitter)
        base_station.lat  += random.gauss(0, base_station.noise_h)
        base_station.lon  += random.gauss(0, base_station.noise_h)
        base_station.elev += random.gauss(0, base_station.noise_v)

        for cube in geocubes.values():
            # Archive current relative displacement before updating
            cube.trail.append([round(cube.disp_e, 4),
                                round(cube.disp_n, 4),
                                round(cube.disp_u, 4)])
            if len(cube.trail) > 60:
                cube.trail.pop(0)

            # Move the cube's GPS position with slope velocity + measurement noise
            noise_e = random.gauss(0, 0.0005)   # ~0.5 mm noise
            noise_n = random.gauss(0, 0.0005)
            noise_u = random.gauss(0, 0.0002)

            d_lon, d_lat = meters_to_deg(
                cube.vel_e + noise_e,
                cube.vel_n + noise_n,
                REF_LAT,
            )
            cube.lat  += d_lat
            cube.lon  += d_lon
            cube.elev += cube.vel_u + noise_u

            # Compute relative displacement  =  baseline_now − baseline_initial
            curr_e, curr_n, curr_u = gps_to_enu(
                cube.lat, cube.lon, cube.elev,
                base_station.lat, base_station.lon, base_station.elev,
            )
            ie, in_, iu = initial_baselines[cube.id]
            cube.disp_e = curr_e - ie
            cube.disp_n = curr_n - in_
            cube.disp_u = curr_u - iu

        await broadcast({
            "type":  "update",
            "base":  base_station.to_dict(),
            "cubes": [c.to_dict() for c in geocubes.values()],
        })


@app.on_event("startup")
async def startup():
    asyncio.create_task(sim_loop())


# ─── WebSocket ───────────────────────────────────────────────────────────────

@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    await websocket.send_text(json.dumps({
        "type":    "init",
        "base":    base_station.to_dict(),
        "cubes":   [c.to_dict() for c in geocubes.values()],
        "ref":     {"lat": REF_LAT, "lon": REF_LON},
        "terrain": _HEIGHTMAP,
    }))
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        clients.remove(websocket)


# ─── REST ────────────────────────────────────────────────────────────────────

@app.get("/api/geocubes")
def list_cubes():
    return [c.to_dict() for c in geocubes.values()]


@app.get("/api/base")
def get_base():
    return base_station.to_dict()


@app.post("/api/reset")
def reset_sim():
    global geocubes, base_station
    base_station = _make_base()
    geocubes     = _make_cubes()
    _record_baselines()
    return {"status": "ok"}


@app.post("/api/sim/pause")
def pause_sim():
    global sim_running
    sim_running = False
    return {"running": sim_running}


@app.post("/api/sim/resume")
def resume_sim():
    global sim_running
    sim_running = True
    return {"running": sim_running}


@app.post("/api/sim/speed/{speed}")
def set_speed(speed: float):
    global sim_speed
    sim_speed = max(0.1, min(20.0, speed))
    return {"speed": sim_speed}


# Serve frontend (must be last)
_frontend = Path(__file__).parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
