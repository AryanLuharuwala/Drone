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

app = FastAPI(title="GeoCube 3D Visualizer")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Reference GPS anchor — centre of terrain grid
REF_LAT = 45.9200
REF_LON = 7.8600

TERRAIN_EXTENT = 100   # metres, grid is 100×100 m
TERRAIN_RES    = 64    # heightmap grid resolution


@dataclass
class GeoCube:
    id: str
    name: str
    lat: float          # GPS latitude
    lon: float          # GPS longitude
    elev: float         # GPS elevation (m)
    # Cumulative ENU displacement from initial position (metres)
    disp_e: float = 0.0
    disp_n: float = 0.0
    disp_u: float = 0.0
    # Drift velocity per simulation tick (metres/tick ≈ mm/day)
    vel_e: float = 0.0
    vel_n: float = 0.0
    vel_u: float = 0.0
    # Circular displacement history (ENU metres tuples)
    trail: List[List[float]] = field(default_factory=list)

    def total_disp(self) -> float:
        return math.sqrt(self.disp_e ** 2 + self.disp_n ** 2 + self.disp_u ** 2)

    def to_dict(self):
        return {
            "id":         self.id,
            "name":       self.name,
            "lat":        self.lat,
            "lon":        self.lon,
            "elev":       self.elev,
            "disp_e":     round(self.disp_e, 4),
            "disp_n":     round(self.disp_n, 4),
            "disp_u":     round(self.disp_u, 4),
            "vel_e":      round(self.vel_e, 4),
            "vel_n":      round(self.vel_n, 4),
            "vel_u":      round(self.vel_u, 4),
            "total_disp": round(self.total_disp(), 4),
            "trail":      self.trail[-30:],
        }


def _make_cubes() -> dict:
    # Five GeoCubes scattered across the hillside slope
    return {
        "GC001": GeoCube("GC001", "Alpha",
                         REF_LAT + 0.00025, REF_LON + 0.00010, 48.2,
                         vel_e= 0.003, vel_n=-0.002,  vel_u=-0.0006),
        "GC002": GeoCube("GC002", "Beta",
                         REF_LAT - 0.00010, REF_LON + 0.00035, 36.8,
                         vel_e= 0.005, vel_n=-0.0035, vel_u=-0.0012),
        "GC003": GeoCube("GC003", "Gamma",
                         REF_LAT + 0.00040, REF_LON - 0.00020, 54.5,
                         vel_e= 0.002, vel_n=-0.0015, vel_u=-0.0004),
        "GC004": GeoCube("GC004", "Delta",
                         REF_LAT - 0.00030, REF_LON - 0.00010, 29.4,
                         vel_e= 0.007, vel_n=-0.005,  vel_u=-0.0020),
        "GC005": GeoCube("GC005", "Epsilon",
                         REF_LAT + 0.00010, REF_LON + 0.00040, 61.1,
                         vel_e= 0.0015, vel_n=-0.001,  vel_u=-0.0003),
    }


geocubes: dict = _make_cubes()
clients: List[WebSocket] = []
sim_running: bool = True
sim_speed: float = 1.0


# ---------------------------------------------------------------------------
# Terrain height function (same formula used by the Three.js frontend)
# x = metres east from REF, z = metres north from REF (backend convention)
# ---------------------------------------------------------------------------
def terrain_height(x_m: float, z_m: float) -> float:
    nx = x_m / 50.0
    nz = z_m / 50.0
    h = (
        22 * math.exp(-((nx - 0.15) ** 2 + (nz - 0.05) ** 2) / 0.10)   # main peak
        + 14 * math.exp(-((nx + 0.22) ** 2 + (nz + 0.18) ** 2) / 0.18)  # secondary hill
        +  3 * math.sin(nx * 4.2) * math.cos(nz * 3.1) * 0.6            # micro-terrain
        - 10 * nz                                                          # overall downhill slope
    )
    return max(0.0, h)


def _build_heightmap() -> dict:
    size = TERRAIN_RES
    heights: List[float] = []
    for row in range(size):
        for col in range(size):
            # col→x (east), row→z (north) — matches Three.js PlaneGeometry after rotateX(-PI/2)
            x = (col / (size - 1) - 0.5) * TERRAIN_EXTENT
            z = (row / (size - 1) - 0.5) * TERRAIN_EXTENT
            heights.append(round(terrain_height(x, z), 3))
    return {"size": size, "extent": TERRAIN_EXTENT, "heights": heights}


_HEIGHTMAP = _build_heightmap()  # pre-compute once


def gps_to_local(lat: float, lon: float):
    """Convert GPS to local metres (east, north) relative to REF."""
    east  = (lon - REF_LON) * 111_000 * math.cos(math.radians(REF_LAT))
    north = (lat - REF_LAT) * 111_000
    return east, north


# ---------------------------------------------------------------------------
# WebSocket broadcast
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Simulation loop — fires every 2 s (divided by sim_speed)
# ---------------------------------------------------------------------------
async def sim_loop():
    while True:
        interval = max(0.2, 2.0 / sim_speed)
        await asyncio.sleep(interval)
        if not sim_running:
            continue

        for cube in geocubes.values():
            # Save trail waypoint before moving
            cube.trail.append([round(cube.disp_e, 4),
                                round(cube.disp_n, 4),
                                round(cube.disp_u, 4)])
            if len(cube.trail) > 60:
                cube.trail.pop(0)

            # Apply velocity + small Gaussian noise
            cube.disp_e += cube.vel_e + random.gauss(0, 0.0004)
            cube.disp_n += cube.vel_n + random.gauss(0, 0.0004)
            cube.disp_u += cube.vel_u + random.gauss(0, 0.0002)

        await broadcast({
            "type":  "update",
            "cubes": [c.to_dict() for c in geocubes.values()],
        })


@app.on_event("startup")
async def startup():
    asyncio.create_task(sim_loop())


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------
@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    clients.append(websocket)
    # Push full init state immediately on connect
    await websocket.send_text(json.dumps({
        "type":    "init",
        "cubes":   [c.to_dict() for c in geocubes.values()],
        "ref":     {"lat": REF_LAT, "lon": REF_LON},
        "terrain": _HEIGHTMAP,
    }))
    try:
        while True:
            await websocket.receive_text()   # keep connection alive
    except WebSocketDisconnect:
        clients.remove(websocket)


# ---------------------------------------------------------------------------
# REST API
# ---------------------------------------------------------------------------
@app.get("/api/geocubes")
def list_cubes():
    return [c.to_dict() for c in geocubes.values()]


@app.post("/api/reset")
def reset_sim():
    global geocubes
    geocubes = _make_cubes()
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


# Serve the frontend (must be last — catches all remaining routes)
_frontend = Path(__file__).parent.parent / "frontend"
app.mount("/", StaticFiles(directory=str(_frontend), html=True), name="frontend")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
