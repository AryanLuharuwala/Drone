import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// ─────────────────────────────────────────────
//  Renderer + Scene + Camera
// ─────────────────────────────────────────────
const wrap     = document.getElementById('canvas-wrap');
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type    = THREE.PCFSoftShadowMap;
renderer.toneMapping       = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
wrap.appendChild(renderer.domElement);

const scene  = new THREE.Scene();
scene.background = new THREE.Color(0x07101e);
scene.fog = new THREE.FogExp2(0x07101e, 0.006);

const camera = new THREE.PerspectiveCamera(55, 1, 0.5, 600);
camera.position.set(70, 55, 70);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 10, 0);
controls.enableDamping  = true;
controls.dampingFactor  = 0.07;
controls.minDistance    = 15;
controls.maxDistance    = 220;
controls.maxPolarAngle  = Math.PI * 0.47;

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
sun.shadow.camera.far    =  250;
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

// cubeObjects[id] = { mesh, arrowGroup, trailLine, label, data }
const cubeObjects = {};

let showTrails  = true;
let showArrows  = true;
let showWire    = false;
let simRunning  = true;

const raycaster = new THREE.Raycaster();
const mouse     = new THREE.Vector2(-9999, -9999);

// ─────────────────────────────────────────────
//  Color helpers
// ─────────────────────────────────────────────
function dispColor(totalM) {
    const t = Math.min(1.0, totalM / 0.10);   // 0–0.1 m range → 0–1
    const r = Math.min(1, t * 2);
    const g = Math.min(1, 2 - t * 2);
    return new THREE.Color(r, g * 0.85, 0.05);
}

function dispClass(totalM) {
    if (totalM > 0.06) return 'hi';
    if (totalM > 0.03) return 'md';
    return 'ok';
}

// ─────────────────────────────────────────────
//  Terrain
// ─────────────────────────────────────────────
function buildTerrain(td) {
    terrainData = td;
    const { size, extent, heights } = td;

    // Solid mesh with vertex colours
    const geo = new THREE.PlaneGeometry(extent, extent, size - 1, size - 1);
    geo.rotateX(-Math.PI / 2);

    const pos    = geo.attributes.position;
    const colors = new Float32Array(pos.count * 3);

    for (let i = 0; i < pos.count; i++) {
        const h = heights[i];
        pos.setY(i, h);

        let c;
        if      (h < 2)  c = new THREE.Color(0.22, 0.40, 0.18);   // dark grass
        else if (h < 8)  c = new THREE.Color(0.42, 0.38, 0.22);   // soil
        else if (h < 16) c = new THREE.Color(0.50, 0.42, 0.28);   // brown slope
        else if (h < 22) c = new THREE.Color(0.46, 0.40, 0.34);   // rocky
        else             c = new THREE.Color(0.60, 0.56, 0.54);   // peak
        colors[i * 3]     = c.r;
        colors[i * 3 + 1] = c.g;
        colors[i * 3 + 2] = c.b;
    }
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    geo.computeVertexNormals();

    const mat = new THREE.MeshPhongMaterial({ vertexColors: true, shininess: 4 });
    terrainMesh = new THREE.Mesh(geo, mat);
    terrainMesh.receiveShadow = true;
    scene.add(terrainMesh);

    // Wireframe overlay (hidden by default)
    const wireMat = new THREE.MeshBasicMaterial({
        color: 0x1a3d6f, wireframe: true, transparent: true, opacity: 0.18,
    });
    terrainWire = new THREE.Mesh(geo.clone(), wireMat);
    terrainWire.visible = false;
    scene.add(terrainWire);

    // Faint grid plane under the terrain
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
    return h00 * (1-tx)*(1-tz) + h10 * tx*(1-tz) + h01 * (1-tx)*tz + h11 * tx*tz;
}

// ─────────────────────────────────────────────
//  GPS → Three.js local coords
//  x = east, z = south (Three.js forward), y = up
// ─────────────────────────────────────────────
function gpsToLocal(lat, lon) {
    const x =  (lon - refCoords.lon) * 111000 * Math.cos(refCoords.lat * Math.PI / 180);
    const z = -(lat - refCoords.lat) * 111000;   // north-positive → negate for Three.js
    return { x, z };
}

function cubeWorldPos(data) {
    const { x, z } = gpsToLocal(data.lat, data.lon);
    const cx = x + data.disp_e;
    const cz = z - data.disp_n;   // north-positive displacement → subtract from z
    const cy = sampleHeight(cx, cz) + 0.9 + Math.max(0, data.disp_u);
    return new THREE.Vector3(cx, cy, cz);
}

// ─────────────────────────────────────────────
//  Label sprite
// ─────────────────────────────────────────────
function makeLabel(text) {
    const W = 128, H = 36;
    const cv  = document.createElement('canvas');
    cv.width  = W; cv.height = H;
    const ctx = cv.getContext('2d');
    ctx.fillStyle = 'rgba(4,14,32,0.88)';
    ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = '#38b2f4';
    ctx.lineWidth = 1.2;
    ctx.strokeRect(1, 1, W - 2, H - 2);
    ctx.fillStyle   = '#d8eeff';
    ctx.font        = 'bold 15px monospace';
    ctx.textAlign   = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, W / 2, H / 2);
    const tex = new THREE.CanvasTexture(cv);
    const spr = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
    spr.scale.set(7.5, 2.2, 1);
    return spr;
}

// ─────────────────────────────────────────────
//  Build/update arrow showing movement vector
// ─────────────────────────────────────────────
function buildArrow(data, origin) {
    const group = new THREE.Group();

    const hd = Math.sqrt(data.disp_e ** 2 + data.disp_n ** 2);
    if (hd < 0.005) return group;   // too small to show

    const dir = new THREE.Vector3(data.disp_e, 0, -data.disp_n).normalize();
    const len = Math.max(2.5, hd * 60);

    const arrow = new THREE.ArrowHelper(dir, new THREE.Vector3(0, 1.2, 0), len,
        0xff6820, Math.min(len * 0.25, 2.5), 1.0);
    group.add(arrow);
    group.position.copy(origin);
    group.visible = showArrows;
    return group;
}

// ─────────────────────────────────────────────
//  Build trail line
// ─────────────────────────────────────────────
function buildTrail(data) {
    const { x, z } = gpsToLocal(data.lat, data.lon);
    const pts = data.trail.map(([de, dn, du]) => {
        const tx = x + de;
        const tz = z - dn;
        const ty = sampleHeight(tx, tz) + 0.5 + Math.max(0, du);
        return new THREE.Vector3(tx, ty, tz);
    });
    if (pts.length < 2) pts.push(new THREE.Vector3(x + data.disp_e, sampleHeight(x + data.disp_e, z - data.disp_n) + 0.5, z - data.disp_n));

    const geo  = new THREE.BufferGeometry().setFromPoints(pts);
    const mat  = new THREE.LineBasicMaterial({ color: 0x38b2f4, transparent: true, opacity: 0.55 });
    const line = new THREE.Line(geo, mat);
    line.visible = showTrails;
    return line;
}

// ─────────────────────────────────────────────
//  Create full cube object
// ─────────────────────────────────────────────
function createCubeObject(data) {
    const pos = cubeWorldPos(data);
    const col = dispColor(data.total_disp);

    const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(1.8, 1.8, 1.8),
        new THREE.MeshPhongMaterial({ color: col, emissive: col.clone().multiplyScalar(0.12), shininess: 90 })
    );
    mesh.castShadow = true;
    mesh.position.copy(pos);
    mesh.userData.cubeId = data.id;
    scene.add(mesh);

    const arrowGroup = buildArrow(data, pos);
    scene.add(arrowGroup);

    const trailLine = buildTrail(data);
    scene.add(trailLine);

    const label = makeLabel(data.name);
    label.position.copy(pos).add(new THREE.Vector3(0, 2.8, 0));
    scene.add(label);

    return { mesh, arrowGroup, trailLine, label, data };
}

// ─────────────────────────────────────────────
//  Update existing cube object
// ─────────────────────────────────────────────
function updateCubeObject(obj, data) {
    obj.data = data;
    const pos = cubeWorldPos(data);
    const col = dispColor(data.total_disp);

    obj.mesh.position.copy(pos);
    obj.mesh.material.color.set(col);
    obj.mesh.material.emissive.set(col.clone().multiplyScalar(0.12));

    // Rebuild arrow
    scene.remove(obj.arrowGroup);
    obj.arrowGroup = buildArrow(data, pos);
    scene.add(obj.arrowGroup);

    // Rebuild trail
    scene.remove(obj.trailLine);
    obj.trailLine.geometry.dispose();
    obj.trailLine = buildTrail(data);
    scene.add(obj.trailLine);

    obj.label.position.copy(pos).add(new THREE.Vector3(0, 2.8, 0));
}

// ─────────────────────────────────────────────
//  Side panel DOM update
// ─────────────────────────────────────────────
function updatePanel(cubes) {
    const list = document.getElementById('cube-list');
    list.innerHTML = '';

    for (const d of cubes) {
        const col      = dispColor(d.total_disp);
        const hex      = '#' + col.getHexString();
        const cls      = dispClass(d.total_disp);
        const barWidth = Math.min(100, (d.total_disp / 0.1) * 100).toFixed(1);

        const card = document.createElement('div');
        card.className = 'cube-card';
        card.dataset.id = d.id;
        card.innerHTML = `
          <div class="cube-head">
            <div class="cube-swatch" style="background:${hex}"></div>
            <span class="cube-name">${d.name}</span>
            <span class="cube-id">${d.id}</span>
          </div>
          <div class="cube-grid">
            <span class="lbl">E</span>
            <span class="val">${(d.disp_e * 1000).toFixed(1)} mm</span>
            <span class="lbl">N</span>
            <span class="val">${(d.disp_n * 1000).toFixed(1)} mm</span>
            <span class="lbl">U</span>
            <span class="val">${(d.disp_u * 1000).toFixed(1)} mm</span>
            <span class="lbl">|Δ|</span>
            <span class="val ${cls}">${(d.total_disp * 1000).toFixed(1)} mm</span>
          </div>
          <div class="disp-bar-wrap">
            <div class="disp-bar" style="width:${barWidth}%;background:${hex}"></div>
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
//  WebSocket
// ─────────────────────────────────────────────
let ws;

function connect() {
    ws = new WebSocket(`ws://${location.host}/ws`);

    ws.onopen = () => {
        document.getElementById('ws-dot').className   = 'dot live';
        document.getElementById('ws-label').textContent = 'Live';
    };
    ws.onclose = () => {
        document.getElementById('ws-dot').className   = 'dot';
        document.getElementById('ws-label').textContent = 'Reconnecting…';
        setTimeout(connect, 3000);
    };
    ws.onerror = () => ws.close();

    ws.onmessage = (e) => {
        const msg = JSON.parse(e.data);

        if (msg.type === 'init') {
            refCoords = msg.ref;
            buildTerrain(msg.terrain);
            for (const d of msg.cubes) {
                cubeObjects[d.id] = createCubeObject(d);
            }
            updatePanel(msg.cubes);
        }

        if (msg.type === 'update') {
            for (const d of msg.cubes) {
                if (cubeObjects[d.id]) updateCubeObject(cubeObjects[d.id], d);
            }
            updatePanel(msg.cubes);
        }
    };
}

connect();

// ─────────────────────────────────────────────
//  Hover tooltip via raycasting
// ─────────────────────────────────────────────
const tooltip = document.getElementById('tooltip');
const cubeMeshes = () => Object.values(cubeObjects).map(o => o.mesh);

wrap.addEventListener('mousemove', (e) => {
    const rect = renderer.domElement.getBoundingClientRect();
    mouse.x =  ((e.clientX - rect.left)  / rect.width)  * 2 - 1;
    mouse.y = -((e.clientY - rect.top)   / rect.height) * 2 + 1;

    raycaster.setFromCamera(mouse, camera);
    const hits = raycaster.intersectObjects(cubeMeshes());

    if (hits.length) {
        const id  = hits[0].object.userData.cubeId;
        const obj = cubeObjects[id];
        if (obj) {
            const d = obj.data;
            tooltip.style.display = 'block';
            tooltip.style.left    = (e.clientX + 12) + 'px';
            tooltip.style.top     = (e.clientY + 12) + 'px';
            tooltip.innerHTML = `
              <b>${d.name} · ${d.id}</b>
              <span>E: ${(d.disp_e*1000).toFixed(2)} mm</span>
              <span>N: ${(d.disp_n*1000).toFixed(2)} mm</span>
              <span>U: ${(d.disp_u*1000).toFixed(2)} mm</span>
              <span>|Δ|: ${(d.total_disp*1000).toFixed(2)} mm</span>`;
        }
    } else {
        tooltip.style.display = 'none';
    }
});
wrap.addEventListener('mouseleave', () => { tooltip.style.display = 'none'; });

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

document.getElementById('btn-wire').addEventListener('click', function () {
    showWire = !showWire;
    this.textContent = `⊞ Wireframe: ${showWire ? 'ON' : 'OFF'}`;
    this.classList.toggle('active', showWire);
    if (terrainWire) terrainWire.visible = showWire;
});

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
function animate() {
    requestAnimationFrame(animate);
    controls.update();
    renderer.render(scene, camera);
}
animate();
