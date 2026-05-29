/**
 * GeoCube 3D Slope Monitor
 *
 * Measurement model:
 *   Base station = fixed anchor on stable bedrock.
 *   GeoCubes     = sensors on the slope — move WITH the slope.
 *   Relative displacement = (cube_GPS − base_GPS) − initial_baseline
 *
 * Risk zones:
 *   Each GeoCube has three concentric overlay circles on the terrain surface.
 *   Yellow  (r=12 m) — caution   : disp > 10 mm
 *   Orange  (r= 8 m) — warning   : disp > 30 mm
 *   Red     (r= 5 m) — critical  : disp > 60 mm
 *   Rings pulse faster as severity increases.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ─────────────────────────────────────────────
//  Risk zone config
// ─────────────────────────────────────────────
const RISK = [
    { key: 'caution',  threshold: 0.010, color: 0xffee00, radius: 12, ringW: 1.2,
      fillOp: 0.07, ringOp: 0.50, pulseHz: 0.8  },
    { key: 'warning',  threshold: 0.030, color: 0xff8800, radius:  8, ringW: 1.2,
      fillOp: 0.12, ringOp: 0.65, pulseHz: 1.6  },
    { key: 'critical', threshold: 0.060, color: 0xff2200, radius:  5, ringW: 1.0,
      fillOp: 0.20, ringOp: 0.80, pulseHz: 3.2  },
];

function riskLevel(totalM) {
    if (totalM >= 0.060) return 'critical';
    if (totalM >= 0.030) return 'warning';
    if (totalM >= 0.010) return 'caution';
    return 'stable';
}

// ─────────────────────────────────────────────
//  Renderer
// ─────────────────────────────────────────────
const wrap     = document.getElementById('canvas-wrap');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type    = THREE.PCFSoftShadowMap;
renderer.toneMapping       = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
wrap.appendChild(renderer.domElement);

// ─────────────────────────────────────────────
//  Scene / Camera / Controls
// ─────────────────────────────────────────────
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x07101e);
scene.fog = new THREE.FogExp2(0x07101e, 0.006);

const camera = new THREE.PerspectiveCamera(55, 1, 0.5, 600);
camera.position.set(70, 55, 70);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 10, 0);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.minDistance   = 15;
controls.maxDistance   = 220;
controls.maxPolarAngle = Math.PI * 0.47;

// ─────────────────────────────────────────────
//  Lighting
// ─────────────────────────────────────────────
scene.add(new THREE.AmbientLight(0x2a3f5a, 2.2));

const sun = new THREE.DirectionalLight(0xfff8e8, 3.5);
sun.position.set(50, 90, 30);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left   = -80;
sun.shadow.camera.right  =  80;
sun.shadow.camera.top    =  80;
sun.shadow.camera.bottom = -80;
sun.shadow.camera.far    = 250;
sun.shadow.bias = -0.001;
scene.add(sun);

const fill = new THREE.DirectionalLight(0x6080b0, 0.9);
fill.position.set(-60, 30, -50);
scene.add(fill);

// ─────────────────────────────────────────────
//  State
// ─────────────────────────────────────────────
let refCoords   = { lat: 45.92, lon: 7.86 };
let terrainData = null;
let terrainMesh = null;
let terrainWire = null;

const cubeObjects = {};   // id → { mesh, arrowGroup, trailLine, baseline, riskZone, label, data }
let   baseObject  = null;

let showTrails = true;
let showArrows = true;
let showZones  = true;
let showWire   = false;

const raycaster = new THREE.Raycaster();
const mouse     = new THREE.Vector2(-9999, -9999);

// ─────────────────────────────────────────────
//  GPS → Three.js  (x=east, z=south)
// ─────────────────────────────────────────────
function gpsToLocal(lat, lon) {
    const x =  (lon - refCoords.lon) * 111000 * Math.cos(refCoords.lat * Math.PI / 180);
    const z = -(lat - refCoords.lat) * 111000;
    return { x, z };
}

// ─────────────────────────────────────────────
//  Terrain
// ─────────────────────────────────────────────
function buildTerrain(td) {
    terrainData = td;
    const { size, extent, heights } = td;

    const geo = new THREE.PlaneGeometry(extent, extent, size - 1, size - 1);
    geo.rotateX(-Math.PI / 2);

    const pos    = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);

    for (let i = 0; i < pos.count; i++) {
        const h = heights[i];
        pos.setY(i, h);
        let c;
        if      (h <  2) c = new THREE.Color(0.22, 0.40, 0.18);
        else if (h <  8) c = new THREE.Color(0.42, 0.38, 0.22);
        else if (h < 16) c = new THREE.Color(0.50, 0.42, 0.28);
        else if (h < 22) c = new THREE.Color(0.46, 0.40, 0.34);
        else             c = new THREE.Color(0.60, 0.56, 0.54);
        colors[i * 3]     = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();

    terrainMesh = new THREE.Mesh(geo,
        new THREE.MeshPhongMaterial({ vertexColors: true, shininess: 4 }));
    terrainMesh.receiveShadow = true;
    terrainMesh.renderOrder   = 0;
    scene.add(terrainMesh);

    terrainWire = new THREE.Mesh(geo.clone(),
        new THREE.MeshBasicMaterial({
            color: 0x1a3d6f, wireframe: true, transparent: true, opacity: 0.18,
        }));
    terrainWire.visible = false;
    scene.add(terrainWire);

    const grid = new THREE.GridHelper(extent, 20, 0x0d2040, 0x0d2040);
    grid.position.y = -0.1;
    scene.add(grid);
}

function sampleHeight(x, z) {
    if (!terrainData) return 0;
    const { size, extent, heights } = terrainData;
    const nx = (x / extent + 0.5) * (size - 1);
    const nz = (z / extent + 0.5) * (size - 1);
    const xi = Math.max(0, Math.min(size - 2, Math.floor(nx)));
    const zi = Math.max(0, Math.min(size - 2, Math.floor(nz)));
    const tx = nx - xi, tz = nz - zi;
    const h00 = heights[ zi      * size + xi    ];
    const h10 = heights[ zi      * size + xi + 1];
    const h01 = heights[(zi + 1) * size + xi    ];
    const h11 = heights[(zi + 1) * size + xi + 1];
    return h00*(1-tx)*(1-tz) + h10*tx*(1-tz) + h01*(1-tx)*tz + h11*tx*tz;
}

// ─────────────────────────────────────────────
//  Risk zone circles
//  Three concentric flat discs + rings per GeoCube.
//  Opacity driven by displacement; animation done in render loop.
// ─────────────────────────────────────────────
function createRiskZone(cx, cz) {
    const group = new THREE.Group();
    group.renderOrder = 2;

    for (const lvl of RISK) {
        // Filled disc
        const fill = new THREE.Mesh(
            new THREE.CircleGeometry(lvl.radius, 48),
            new THREE.MeshBasicMaterial({
                color: lvl.color, transparent: true, opacity: 0,
                side: THREE.DoubleSide, depthWrite: false,
            })
        );
        fill.rotation.x = -Math.PI / 2;
        fill.renderOrder = 2;
        fill.userData = { riskKey: lvl.key, part: 'fill' };
        group.add(fill);

        // Ring border
        const ring = new THREE.Mesh(
            new THREE.RingGeometry(lvl.radius - lvl.ringW, lvl.radius, 48),
            new THREE.MeshBasicMaterial({
                color: lvl.color, transparent: true, opacity: 0,
                side: THREE.DoubleSide, depthWrite: false,
            })
        );
        ring.rotation.x = -Math.PI / 2;
        ring.renderOrder = 2;
        ring.userData = { riskKey: lvl.key, part: 'ring' };
        group.add(ring);
    }

    group.position.set(cx, sampleHeight(cx, cz) + 0.08, cz);
    group.visible = showZones;
    scene.add(group);
    return group;
}

function updateRiskZone(group, cx, cz, totalDisp) {
    group.position.set(cx, sampleHeight(cx, cz) + 0.08, cz);
    group.visible = showZones;

    for (const child of group.children) {
        const lvl = RISK.find(r => r.key === child.userData.riskKey);
        if (!lvl) continue;
        const active = totalDisp >= lvl.threshold;
        // Store target opacity — render loop applies pulse on top
        child.userData.baseOp   = active ? (child.userData.part === 'ring' ? lvl.ringOp : lvl.fillOp) : 0;
        child.userData.active   = active;
        child.userData.pulseHz  = lvl.pulseHz;
    }
}

// ─────────────────────────────────────────────
//  Animate risk zones — called every frame
// ─────────────────────────────────────────────
function animateRiskZones(t) {
    for (const obj of Object.values(cubeObjects)) {
        if (!obj.riskZone) continue;
        for (const child of obj.riskZone.children) {
            if (!child.userData.active) {
                child.material.opacity = 0;
                continue;
            }
            const pulse = 0.55 + 0.45 * Math.sin(t * child.userData.pulseHz * Math.PI * 2);
            child.material.opacity = child.userData.baseOp * pulse;
        }
    }
}

// ─────────────────────────────────────────────
//  Base station tower
// ─────────────────────────────────────────────
function buildBaseStation(data) {
    const { x, z } = gpsToLocal(data.lat, data.lon);
    const y = sampleHeight(x, z);
    const group = new THREE.Group();

    const pole = new THREE.Mesh(
        new THREE.CylinderGeometry(0.18, 0.25, 6, 8),
        new THREE.MeshPhongMaterial({ color: 0xd8e8f0, shininess: 60 })
    );
    pole.position.y = 3;
    pole.castShadow = true;
    group.add(pole);

    const dish = new THREE.Mesh(
        new THREE.SphereGeometry(0.8, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2),
        new THREE.MeshPhongMaterial({ color: 0xffffff, shininess: 120, side: THREE.DoubleSide })
    );
    dish.rotation.x = Math.PI;
    dish.position.y = 6.2;
    group.add(dish);

    const base = new THREE.Mesh(
        new THREE.CylinderGeometry(1.2, 1.2, 0.3, 8),
        new THREE.MeshPhongMaterial({ color: 0x607080 })
    );
    base.position.y = 0.15;
    group.add(base);

    const beacon = new THREE.Mesh(
        new THREE.SphereGeometry(0.15, 8, 8),
        new THREE.MeshBasicMaterial({ color: 0xff3300 })
    );
    beacon.position.y = 6.6;
    beacon.userData.beacon = true;
    group.add(beacon);

    group.position.set(x, y, z);
    group.castShadow = true;
    scene.add(group);

    const label = makeLabel('BASE', 0x00ccff);
    label.position.set(x, y + 8.5, z);
    scene.add(label);

    return { group, label, data };
}

// ─────────────────────────────────────────────
//  Label sprite
// ─────────────────────────────────────────────
function makeLabel(text, borderColor = 0x38b2f4) {
    const W = 128, H = 36;
    const cv = document.createElement('canvas');
    cv.width = W; cv.height = H;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = 'rgba(4,14,32,0.90)';
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = '#' + borderColor.toString(16).padStart(6, '0');
    ctx.lineWidth = 1.5;
    ctx.strokeRect(1, 1, W - 2, H - 2);
    ctx.fillStyle    = '#ddeeff';
    ctx.font         = 'bold 15px monospace';
    ctx.textAlign    = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, W / 2, H / 2);
    const spr = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(cv), transparent: true })
    );
    spr.scale.set(7.5, 2.2, 1);
    return spr;
}

// ─────────────────────────────────────────────
//  GeoCube world position
// ─────────────────────────────────────────────
function cubeWorldPos(data) {
    const { x: x0, z: z0 } = gpsToLocal(data.lat0, data.lon0);
    const cx = x0 + data.disp_e;
    const cz = z0 - data.disp_n;
    const cy = sampleHeight(cx, cz) + 0.9 + Math.max(0, data.disp_u);
    return new THREE.Vector3(cx, cy, cz);
}

// ─────────────────────────────────────────────
//  Movement vector
// ─────────────────────────────────────────────
function buildArrow(data, origin) {
    const group = new THREE.Group();
    const hd = Math.sqrt(data.disp_e ** 2 + data.disp_n ** 2);
    if (hd < 0.005) return group;
    const dir = new THREE.Vector3(data.disp_e, 0, -data.disp_n).normalize();
    const len = Math.max(2.5, hd * 60);
    group.add(new THREE.ArrowHelper(dir, new THREE.Vector3(0, 1.2, 0), len,
        0xff6820, Math.min(len * 0.25, 2.5), 1.0));
    group.position.copy(origin);
    group.visible = showArrows;
    return group;
}

// ─────────────────────────────────────────────
//  Displacement trail
// ─────────────────────────────────────────────
function buildTrail(data) {
    const { x: x0, z: z0 } = gpsToLocal(data.lat0, data.lon0);
    const pts = data.trail.map(([de, dn, du]) => {
        const tx = x0 + de, tz = z0 - dn;
        return new THREE.Vector3(tx, sampleHeight(tx, tz) + 0.5 + Math.max(0, du), tz);
    });
    if (pts.length < 2) pts.push(new THREE.Vector3(
        x0 + data.disp_e,
        sampleHeight(x0 + data.disp_e, z0 - data.disp_n) + 0.5,
        z0 - data.disp_n
    ));
    const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(pts),
        new THREE.LineBasicMaterial({ color: 0x38b2f4, transparent: true, opacity: 0.55 })
    );
    line.visible = showTrails;
    return line;
}

// ─────────────────────────────────────────────
//  Baseline: base → cube
// ─────────────────────────────────────────────
function buildBaseline(baseData, cubeData) {
    const { x: bx, z: bz } = gpsToLocal(baseData.lat, baseData.lon);
    const by = sampleHeight(bx, bz) + 6.3;
    const cp = cubeWorldPos(cubeData);
    const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(bx, by, bz), cp]),
        new THREE.LineDashedMaterial({
            color: 0x1a4060, dashSize: 1.5, gapSize: 1.0,
            transparent: true, opacity: 0.30,
        })
    );
    line.computeLineDistances();
    return line;
}

// ─────────────────────────────────────────────
//  Create / update full cube scene object
// ─────────────────────────────────────────────
function createCubeObject(data, baseData) {
    const pos = cubeWorldPos(data);
    const col = dispColor(data.total_disp);

    const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(1.8, 1.8, 1.8),
        new THREE.MeshPhongMaterial({ color: col, emissive: col.clone().multiplyScalar(0.12), shininess: 90 })
    );
    mesh.castShadow  = true;
    mesh.renderOrder = 1;
    mesh.position.copy(pos);
    mesh.userData.cubeId = data.id;
    scene.add(mesh);

    const arrowGroup = buildArrow(data, pos);
    scene.add(arrowGroup);

    const trailLine = buildTrail(data);
    scene.add(trailLine);

    const baseline = buildBaseline(baseData, data);
    scene.add(baseline);

    const riskZone = createRiskZone(pos.x, pos.z);
    updateRiskZone(riskZone, pos.x, pos.z, data.total_disp);

    const label = makeLabel(data.name);
    label.position.copy(pos).add(new THREE.Vector3(0, 2.8, 0));
    scene.add(label);

    return { mesh, arrowGroup, trailLine, baseline, riskZone, label, data };
}

function updateCubeObject(obj, data, baseData) {
    obj.data = data;
    const pos = cubeWorldPos(data);
    const col = dispColor(data.total_disp);

    obj.mesh.position.copy(pos);
    obj.mesh.material.color.set(col);
    obj.mesh.material.emissive.set(col.clone().multiplyScalar(0.12));

    scene.remove(obj.arrowGroup);
    obj.arrowGroup = buildArrow(data, pos);
    scene.add(obj.arrowGroup);

    scene.remove(obj.trailLine);
    obj.trailLine.geometry.dispose();
    obj.trailLine = buildTrail(data);
    scene.add(obj.trailLine);

    scene.remove(obj.baseline);
    obj.baseline.geometry.dispose();
    obj.baseline = buildBaseline(baseData, data);
    scene.add(obj.baseline);

    updateRiskZone(obj.riskZone, pos.x, pos.z, data.total_disp);

    obj.label.position.copy(pos).add(new THREE.Vector3(0, 2.8, 0));
}

// ─────────────────────────────────────────────
//  Colour helpers
// ─────────────────────────────────────────────
function dispColor(totalM) {
    const t = Math.min(1.0, totalM / 0.10);
    return new THREE.Color(Math.min(1, t * 2), Math.min(1, 2 - t * 2) * 0.85, 0.05);
}

// ─────────────────────────────────────────────
//  Side panel
// ─────────────────────────────────────────────
const RISK_META = {
    critical: { label: 'CRITICAL', css: 'critical', valCls: 'hi' },
    warning:  { label: 'WARNING',  css: 'warning',  valCls: 'md' },
    caution:  { label: 'CAUTION',  css: 'caution',  valCls: 'ca' },
    stable:   { label: 'STABLE',   css: 'stable',   valCls: 'ok' },
};

function updatePanel(cubes, baseData) {
    // Base station
    const baseEl = document.getElementById('base-info');
    if (baseEl) {
        baseEl.innerHTML = `
          <span class="lbl">Lat</span> <span class="val">${baseData.lat.toFixed(6)}°</span>
          <span class="lbl">Lon</span> <span class="val">${baseData.lon.toFixed(6)}°</span>
          <span class="lbl">Elev</span><span class="val">${baseData.elev.toFixed(2)} m</span>
          <span class="lbl">Status</span><span class="val ok">FIXED</span>`;
    }

    // Alert banner
    const critical = cubes.filter(d => d.total_disp >= 0.060);
    const banner   = document.getElementById('alert-banner');
    const alertTxt = document.getElementById('alert-text');
    if (critical.length) {
        banner.style.display = 'block';
        alertTxt.textContent = critical.map(d => `${d.name}: ${(d.total_disp*1000).toFixed(0)} mm`).join(' · ');
    } else {
        banner.style.display = 'none';
    }

    // Sensor cards
    const list = document.getElementById('cube-list');
    list.innerHTML = '';
    for (const d of cubes) {
        const col     = dispColor(d.total_disp);
        const hex     = '#' + col.getHexString();
        const rl      = riskLevel(d.total_disp);
        const rm      = RISK_META[rl];
        const barW    = Math.min(100, (d.total_disp / 0.1) * 100).toFixed(1);

        const card = document.createElement('div');
        card.className  = 'cube-card';
        card.dataset.id = d.id;
        card.innerHTML = `
          <div class="cube-head">
            <div class="cube-swatch" style="background:${hex}"></div>
            <span class="cube-name">${d.name}</span>
            <span class="risk-badge ${rm.css}">${rm.label}</span>
          </div>
          <div class="cube-grid">
            <span class="lbl">ΔE</span>
            <span class="val">${(d.disp_e*1000).toFixed(1)} mm</span>
            <span class="lbl">ΔN</span>
            <span class="val">${(d.disp_n*1000).toFixed(1)} mm</span>
            <span class="lbl">ΔU</span>
            <span class="val">${(d.disp_u*1000).toFixed(1)} mm</span>
            <span class="lbl">|Δ|</span>
            <span class="val ${rm.valCls}">${(d.total_disp*1000).toFixed(1)} mm</span>
          </div>
          <div class="disp-bar-wrap">
            <div class="disp-bar" style="width:${barW}%;background:${hex}"></div>
          </div>`;
        card.addEventListener('click', () => focusCube(d.id));
        list.appendChild(card);
    }
}

function focusCube(id) {
    const obj = cubeObjects[id];
    if (!obj) return;
    const p = obj.mesh.position;
    controls.target.set(p.x, p.y, p.z);
    camera.position.set(p.x + 18, p.y + 12, p.z + 18);
    document.querySelectorAll('.cube-card').forEach(el =>
        el.classList.toggle('selected', el.dataset.id === id));
}

// ─────────────────────────────────────────────
//  Hover tooltip
// ─────────────────────────────────────────────
const tooltip = document.getElementById('tooltip');

wrap.addEventListener('mousemove', (e) => {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x =  ((e.clientX - rect.left)  / rect.width)  * 2 - 1;
    mouse.y = -((e.clientY - rect.top)   / rect.height) * 2 + 1;
    raycaster.setFromCamera(mouse, camera);

    const hits = raycaster.intersectObjects(Object.values(cubeObjects).map(o => o.mesh));
    if (hits.length) {
        const d  = cubeObjects[hits[0].object.userData.cubeId]?.data;
        const rl = d ? riskLevel(d.total_disp) : 'stable';
        const rm = RISK_META[rl];
        if (d) {
            tooltip.style.cssText = `display:block;left:${e.clientX+14}px;top:${e.clientY+12}px`;
            tooltip.innerHTML = `
              <b>${d.name} · ${d.id}</b>
              <span>ΔE  ${(d.disp_e*1000).toFixed(2)} mm</span>
              <span>ΔN  ${(d.disp_n*1000).toFixed(2)} mm</span>
              <span>ΔU  ${(d.disp_u*1000).toFixed(2)} mm</span>
              <span>|Δ| ${(d.total_disp*1000).toFixed(2)} mm</span>
              <span style="margin-top:5px;display:block">
                <span class="risk-badge ${rm.css}">${rm.label}</span>
              </span>
              <span style="color:#3d5a72;margin-top:4px;display:block">rel. to BASE</span>`;
        }
    } else {
        tooltip.style.display = 'none';
    }
});
wrap.addEventListener('mouseleave', () => { tooltip.style.display = 'none'; });

// ─────────────────────────────────────────────
//  WebSocket
// ─────────────────────────────────────────────
let ws;
function connect() {
    ws = new WebSocket(`ws://${location.host}/ws`);
    ws.onopen  = () => {
        document.getElementById('ws-dot').className    = 'dot live';
        document.getElementById('ws-label').textContent = 'Live';
    };
    ws.onclose = () => {
        document.getElementById('ws-dot').className    = 'dot';
        document.getElementById('ws-label').textContent = 'Reconnecting…';
        setTimeout(connect, 3000);
    };
    ws.onerror = () => ws.close();

    ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);
        if (msg.type === 'init') {
            refCoords = msg.ref;
            buildTerrain(msg.terrain);
            baseObject = buildBaseStation(msg.base);
            for (const d of msg.cubes) {
                cubeObjects[d.id] = createCubeObject(d, msg.base);
            }
            updatePanel(msg.cubes, msg.base);
        }
        if (msg.type === 'update') {
            for (const d of msg.cubes) {
                if (cubeObjects[d.id]) updateCubeObject(cubeObjects[d.id], d, msg.base);
            }
            updatePanel(msg.cubes, msg.base);
        }
    };
}
connect();

// ─────────────────────────────────────────────
//  Controls
// ─────────────────────────────────────────────
const speedRange = document.getElementById('speed-range');
const speedVal   = document.getElementById('speed-val');
speedRange.addEventListener('input', () => {
    const s = (speedRange.value / 5).toFixed(1);
    speedVal.textContent = s + '×';
    fetch(`/api/sim/speed/${s}`, { method: 'POST' });
});

let simRunning = true;
const btnPause = document.getElementById('btn-pause');
btnPause.addEventListener('click', () => {
    simRunning = !simRunning;
    btnPause.textContent = simRunning ? '⏸ Pause' : '▶ Resume';
    fetch(simRunning ? '/api/sim/resume' : '/api/sim/pause', { method: 'POST' });
});

document.getElementById('btn-reset').addEventListener('click', () =>
    fetch('/api/reset', { method: 'POST' }));

document.getElementById('btn-trails').addEventListener('click', function () {
    showTrails = !showTrails;
    this.textContent = `◎ Trails: ${showTrails ? 'ON' : 'OFF'}`;
    this.classList.toggle('active', showTrails);
    for (const o of Object.values(cubeObjects)) o.trailLine.visible = showTrails;
});

document.getElementById('btn-arrows').addEventListener('click', function () {
    showArrows = !showArrows;
    this.textContent = `→ Vectors: ${showArrows ? 'ON' : 'OFF'}`;
    this.classList.toggle('active', showArrows);
    for (const o of Object.values(cubeObjects)) o.arrowGroup.visible = showArrows;
});

document.getElementById('btn-zones').addEventListener('click', function () {
    showZones = !showZones;
    this.textContent = `◉ Risk zones: ${showZones ? 'ON' : 'OFF'}`;
    this.classList.toggle('active', showZones);
    for (const o of Object.values(cubeObjects)) o.riskZone.visible = showZones;
});

document.getElementById('btn-wire').addEventListener('click', function () {
    showWire = !showWire;
    this.textContent = `⊞ Wireframe: ${showWire ? 'ON' : 'OFF'}`;
    this.classList.toggle('active', showWire);
    if (terrainWire) terrainWire.visible = showWire;
});

// ─────────────────────────────────────────────
//  Beacon blink
// ─────────────────────────────────────────────
let beaconT = 0;
function updateBeacon(dt) {
    if (!baseObject) return;
    beaconT += dt;
    const on = Math.sin(beaconT * 2.5) > 0.5;
    baseObject.group.traverse(c => {
        if (c.userData.beacon) c.material.color.set(on ? 0xff2200 : 0x220000);
    });
}

// ─────────────────────────────────────────────
//  Resize
// ─────────────────────────────────────────────
function resize() {
    const w = wrap.clientWidth, h = wrap.clientHeight;
    renderer.setSize(w, h);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
}
window.addEventListener('resize', resize);
resize();

// ─────────────────────────────────────────────
//  Render loop
// ─────────────────────────────────────────────
let last = performance.now();
function animate() {
    requestAnimationFrame(animate);
    const now = performance.now();
    const dt  = (now - last) / 1000;
    const t   = now / 1000;
    last = now;

    controls.update();
    updateBeacon(dt);
    animateRiskZones(t);
    renderer.render(scene, camera);
}
animate();
