// SKEL web viewer: three.js scene in the middle, display options on the left,
// model controls (sex, shape, pose) on the right. The model runs in webviewer/server.py.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { h, button, section, slider, select, toggle, colorInput, segmented, toast, ICONS } from "./panel.js";

window.skelViewerStarted = true;

const $ = (id) => document.getElementById(id);
const DEG = 180 / Math.PI;
const STORE_KEY = "skel-webviewer-v1";

const DEFAULT_DISPLAY = {
  skin: true, skinOpacity: 0.4, skinColoring: "plain", skinColor: "#d8a48f", skinWire: false,
  skel: true, skelColoring: "plain", skelColor: "#ece5d4", skelWire: false,
  joints: false, kintree: false, frames: false, jointNames: false, onTop: true,
  weightBone: 0,
  floor: true, axes: false,
};

const POSE_GROUPS = [
  ["Pelvis (global)", [0, 1, 2]],
  ["Spine", [17, 18, 19, 20, 21, 22]],
  ["Head", [23, 24, 25]],
  ["Right leg", [3, 4, 5, 6, 7, 8, 9]],
  ["Left leg", [10, 11, 12, 13, 14, 15, 16]],
  ["Right arm", [26, 27, 28, 29, 30, 31, 32, 33, 34, 35]],
  ["Left arm", [36, 37, 38, 39, 40, 41, 42, 43, 44, 45]],
];

// ---------------------------------------------------------------- state
const saved = (() => { try { return JSON.parse(localStorage.getItem(STORE_KEY)) || {}; } catch { return {}; } })();
const display = { ...DEFAULT_DISPLAY, ...(saved.display || {}) };
const params = { version: saved.version || null, gender: saved.gender || null, betas: saved.betas || null, pose: saved.pose || null, limits: saved.limits ?? true };   // clamp to joint limits: on unless turned off
let info = null;          // the server's init message
// A SKEL sequence played on the model (Motion section). Not kept across reloads.
const motion = {
  data: null,             // {name, gender, fps, num_frames, floor: {y_up, z_up}, poses (F*46), betas, trans (F*3)}
  frame: 0, playing: false, clockFrame: 0, clockStart: 0,
  speed: 1, loop: true, trans: true, zUp: true, follow: true,
  fit: false, lastPelvis: null,
};
const widgets = {};       // panel elements updated from outside the panels
let saveTimer = null;
const save = () => {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => localStorage.setItem(STORE_KEY, JSON.stringify({ display, ...params })), 300);
};

// ---------------------------------------------------------------- scene
const canvas = $("canvas");
const viewport = $("viewport");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(window.devicePixelRatio);
renderer.setClearColor(0x0e1014);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(30, 1, 0.01, 100);
camera.position.set(0, 0, 5);
scene.add(camera);
scene.add(new THREE.HemisphereLight(0xffffff, 0x3a3f47, 1.4));
const keyLight = new THREE.DirectionalLight(0xffffff, 1.6);
keyLight.position.set(-1.2, 1.5, 2);
camera.add(keyLight);
camera.add(keyLight.target);
keyLight.target.position.set(0, 0, -1);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.12;

const floor = new THREE.GridHelper(4, 40, 0x3a414c, 0x23272e);
scene.add(floor);
const axes = new THREE.AxesHelper(0.3);
scene.add(axes);

// Skin: drawn after the skeleton; a depth-only pass first, so that when it is transparent only its
// front-most surface blends over the bones (no sorting artefacts from the skin's own back layers).
const skinGeom = new THREE.BufferGeometry();
const skinMat = new THREE.MeshStandardMaterial({ roughness: 0.6, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
const skinDepthMat = new THREE.MeshBasicMaterial({ colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
const skinMesh = new THREE.Mesh(skinGeom, skinMat);
const skinDepth = new THREE.Mesh(skinGeom, skinDepthMat);
const skinWire = new THREE.Mesh(skinGeom, new THREE.MeshBasicMaterial({ wireframe: true, color: 0x000000, transparent: true, opacity: 0.25, depthWrite: false }));
skinDepth.renderOrder = 1;
skinMesh.renderOrder = 2;
skinWire.renderOrder = 3;

const skelGeom = new THREE.BufferGeometry();
const skelMat = new THREE.MeshStandardMaterial({ roughness: 0.5, metalness: 0, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
const skelMesh = new THREE.Mesh(skelGeom, skelMat);
const skelWire = new THREE.Mesh(skelGeom, new THREE.MeshBasicMaterial({ wireframe: true, color: 0x000000, transparent: true, opacity: 0.3, depthWrite: false }));

for (const m of [skinMesh, skinDepth, skinWire, skelMesh, skelWire]) { m.frustumCulled = false; scene.add(m); }

// Joints, kinematic tree, joint frames (overlays)
const JOINT_RADIUS = 0.012, BONE_RADIUS = 0.005, FRAME_LENGTH = 0.07;
const jointMat = new THREE.MeshStandardMaterial({ roughness: 0.4 });
const boneMat = new THREE.MeshStandardMaterial({ color: 0xffb101, roughness: 0.5 });
const frameMat = new THREE.LineBasicMaterial({ vertexColors: true });
let jointsMesh = null, bonesMesh = null;
const framesGeom = new THREE.BufferGeometry();
const framesLines = new THREE.LineSegments(framesGeom, frameMat);
framesLines.frustumCulled = false;
scene.add(framesLines);

let state = { skin_v: null, skel_v: null, joints: null, joints_ori: null, pose_offsets: null };
let model = null;   // per-gender static arrays (faces, colorings)
const colorCache = new Map();

function resize() {
  const { clientWidth: w, clientHeight: h } = viewport;
  renderer.setSize(w, h, false);
  camera.aspect = w / Math.max(1, h);
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(viewport);

// ---------------------------------------------------------------- geometry
function srgbU8ToLinear(u8) {
  const out = new Float32Array(u8.length);
  const c = new THREE.Color();
  for (let i = 0; i < u8.length; i += 3) {
    c.setRGB(u8[i] / 255, u8[i + 1] / 255, u8[i + 2] / 255, THREE.SRGBColorSpace);
    out[i] = c.r; out[i + 1] = c.g; out[i + 2] = c.b;
  }
  return out;
}
function linearColors(name) {
  if (!colorCache.has(name)) colorCache.set(name, srgbU8ToLinear(model[name]));
  return colorCache.get(name);
}

function buildModel(arrays) {
  colorCache.clear();
  model = arrays;
  const nSkin = arrays.skin_v.length / 3;
  skinGeom.setIndex(new THREE.BufferAttribute(arrays.skin_f, 1));
  skinGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nSkin * 3), 3));
  skinGeom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nSkin * 3), 3));
  const nSkel = arrays.skel_bone_id.length;
  skelGeom.setIndex(new THREE.BufferAttribute(arrays.skel_f, 1));
  skelGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nSkel * 3), 3));
  skelGeom.setAttribute("color", new THREE.BufferAttribute(new Float32Array(nSkel * 3), 3));

  const nJ = info.joint_names.length;
  if (jointsMesh) { scene.remove(jointsMesh); jointsMesh.dispose(); }
  if (bonesMesh) { scene.remove(bonesMesh); bonesMesh.dispose(); }
  jointsMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 16, 12), jointMat, nJ);
  const jc = srgbU8ToLinear(arrays.joint_color);
  for (let i = 0; i < nJ; i++) jointsMesh.setColorAt(i, new THREE.Color(jc[3 * i], jc[3 * i + 1], jc[3 * i + 2]));
  bonesMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8, 1), boneMat, nJ - 1);
  for (const m of [jointsMesh, bonesMesh]) { m.frustumCulled = false; scene.add(m); }

  framesGeom.setAttribute("position", new THREE.BufferAttribute(new Float32Array(nJ * 6 * 3), 3));
  const fc = new Float32Array(nJ * 6 * 3);
  const axisColors = [[0.9, 0.2, 0.2], [0.2, 0.8, 0.3], [0.25, 0.45, 1.0]];
  for (let j = 0; j < nJ; j++) for (let k = 0; k < 3; k++) for (let e = 0; e < 2; e++) fc.set(axisColors[k], ((j * 3 + k) * 2 + e) * 3);
  framesGeom.setAttribute("color", new THREE.BufferAttribute(fc, 3));

  buildLabels();
  updateSkinColors();
  updateSkelColors();
}

function applyFrame(arrays) {
  for (const k of ["skin_v", "joints", "joints_ori"]) state[k] = arrays[k];
  state.skel_v = arrays.skel_v || null;
  state.pose_offsets = arrays.pose_offsets || null;

  const sp = skinGeom.getAttribute("position");
  sp.array.set(state.skin_v); sp.needsUpdate = true;
  skinGeom.computeVertexNormals();
  if (state.skel_v) {
    const kp = skelGeom.getAttribute("position");
    kp.array.set(state.skel_v); kp.needsUpdate = true;
    skelGeom.computeVertexNormals();
  }
  if (display.skinColoring === "pose_offsets") updateSkinColors();

  // Floor: the sequence's ground when playing a motion with its root translation, else under the feet.
  // It follows the pelvis horizontally, by whole grid cells (so the lines do not slide).
  if (motion.data && motion.trans) {
    floor.position.y = motion.data.floor[motion.zUp ? "z_up" : "y_up"];
  } else {
    let minY = Infinity;
    for (let i = 1; i < state.skin_v.length; i += 3) minY = Math.min(minY, state.skin_v[i]);
    floor.position.y = minY;
  }
  const J = state.joints, CELL = 0.1;
  floor.position.x = Math.round(J[0] / CELL) * CELL;
  floor.position.z = Math.round(J[2] / CELL) * CELL;
  followPelvis();

  updateOverlays();
  applyVisibility();
}

const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _s = new THREE.Vector3();
const _a = new THREE.Vector3(), _b = new THREE.Vector3(), _up = new THREE.Vector3(0, 1, 0);
function updateOverlays() {
  if (!jointsMesh || !state.joints) return;
  const J = state.joints, R = state.joints_ori, parents = info.parents;
  for (let i = 0; i < parents.length; i++) {
    _p.set(J[3 * i], J[3 * i + 1], J[3 * i + 2]);
    _m.compose(_p, _q.identity(), _s.setScalar(JOINT_RADIUS));
    jointsMesh.setMatrixAt(i, _m);
  }
  jointsMesh.instanceMatrix.needsUpdate = true;
  for (let i = 1; i < parents.length; i++) {
    const p = parents[i];
    _a.set(J[3 * p], J[3 * p + 1], J[3 * p + 2]);
    _b.set(J[3 * i], J[3 * i + 1], J[3 * i + 2]);
    const len = _a.distanceTo(_b);
    _p.addVectors(_a, _b).multiplyScalar(0.5);
    _q.setFromUnitVectors(_up, _b.sub(_a).normalize());
    _m.compose(_p, _q, _s.set(BONE_RADIUS, Math.max(len, 1e-6), BONE_RADIUS));
    bonesMesh.setMatrixAt(i - 1, _m);
  }
  bonesMesh.instanceMatrix.needsUpdate = true;
  // Joint frames: column k of each joint's 3x3 global orientation (row-major)
  const fp = framesGeom.getAttribute("position").array;
  for (let j = 0; j < parents.length; j++) {
    for (let k = 0; k < 3; k++) {
      const o = (j * 3 + k) * 6;
      fp[o] = J[3 * j]; fp[o + 1] = J[3 * j + 1]; fp[o + 2] = J[3 * j + 2];
      fp[o + 3] = J[3 * j] + FRAME_LENGTH * R[9 * j + k];
      fp[o + 4] = J[3 * j + 1] + FRAME_LENGTH * R[9 * j + 3 + k];
      fp[o + 5] = J[3 * j + 2] + FRAME_LENGTH * R[9 * j + 6 + k];
    }
  }
  framesGeom.getAttribute("position").needsUpdate = true;
}

// Pose-dependent offsets: grey -> red, scaled to the frame's largest offset.
const OFFSET_LO = new THREE.Color("#b9b4ab"), OFFSET_HI = new THREE.Color("#d21f1f");
let offsetMax = 0;

// Weight of one bone: grey (0) -> yellow -> red (1), from the quantised weights (n_vertices x n_joints, uint8).
const WEIGHT_STOPS = ["#b9b4ab", "#f2c12e", "#d21f1f"].map((c) => new THREE.Color(c));
const WEIGHT_GRADIENT = `linear-gradient(to right, ${WEIGHT_STOPS.map((c) => `#${c.getHexString()}`).join(", ")})`;
function boneWeightColors(name, bone) {
  const key = `${name}:${bone}`;
  if (!colorCache.has(key)) {
    const w = model[name], nJ = info.joint_names.length, n = w.length / nJ;
    const lut = Array.from({ length: 256 }, (_, i) => {
      const t = i / 255, c = new THREE.Color();
      return t < 0.5 ? c.lerpColors(WEIGHT_STOPS[0], WEIGHT_STOPS[1], 2 * t) : c.lerpColors(WEIGHT_STOPS[1], WEIGHT_STOPS[2], 2 * t - 1);
    });
    const out = new Float32Array(n * 3);
    for (let v = 0; v < n; v++) {
      const c = lut[w[v * nJ + bone]];
      out[3 * v] = c.r; out[3 * v + 1] = c.g; out[3 * v + 2] = c.b;
    }
    colorCache.set(key, out);
  }
  return colorCache.get(key);
}
function updateSkinColors() {
  if (!model) return;
  const attr = skinGeom.getAttribute("color");
  const mode = display.skinColoring;
  if (mode === "skinning_weights") {
    attr.array.set(linearColors("skin_weights_color"));
  } else if (mode === "bone_weight") {
    attr.array.set(boneWeightColors("skin_weights_u8", display.weightBone));
  } else if (mode === "pose_offsets" && state.pose_offsets) {
    const v = state.pose_offsets;
    offsetMax = Math.max(1e-4, v.reduce((m, x) => Math.max(m, x), 0));
    const c = new THREE.Color();
    for (let i = 0; i < v.length; i++) {
      c.lerpColors(OFFSET_LO, OFFSET_HI, Math.min(1, v[i] / offsetMax));
      attr.array[3 * i] = c.r; attr.array[3 * i + 1] = c.g; attr.array[3 * i + 2] = c.b;
    }
    widgets.offsetLegendMax && (widgets.offsetLegendMax.textContent = `${(offsetMax * 1000).toFixed(1)} mm`);
  }
  attr.needsUpdate = true;
  const useVertex = mode !== "plain";
  if (skinMat.vertexColors !== useVertex) { skinMat.vertexColors = useVertex; skinMat.needsUpdate = true; }
  skinMat.color.set(useVertex ? "#ffffff" : display.skinColor);
}

function updateSkelColors() {
  if (!model) return;
  const mode = display.skelColoring;
  const useVertex = mode !== "plain";
  if (useVertex) {
    const attr = skelGeom.getAttribute("color");
    attr.array.set(mode === "bone_weight" ? boneWeightColors("skel_weights_u8", display.weightBone)
      : linearColors(mode === "bone_label" ? "skel_bone_color" : "skel_weights_color"));
    attr.needsUpdate = true;
  }
  if (skelMat.vertexColors !== useVertex) { skelMat.vertexColors = useVertex; skelMat.needsUpdate = true; }
  skelMat.color.set(useVertex ? "#ffffff" : display.skelColor);
}

function applyVisibility() {
  const loaded = !!state.skin_v;
  const opaque = display.skinOpacity >= 0.999;
  skinMesh.visible = loaded && display.skin;
  skinDepth.visible = skinMesh.visible && !opaque;
  skinWire.visible = skinMesh.visible && display.skinWire;
  if (skinMat.transparent === opaque) { skinMat.transparent = !opaque; skinMat.needsUpdate = true; }  // OPAQUE is a shader define
  skinMat.opacity = display.skinOpacity;
  skinMat.depthWrite = opaque;
  skelMesh.visible = loaded && display.skel && !!state.skel_v;
  skelWire.visible = skelMesh.visible && display.skelWire;
  floor.visible = display.floor;
  axes.visible = display.axes;
  const onTop = display.onTop;
  for (const [obj, mat, show] of [[jointsMesh, jointMat, display.joints], [bonesMesh, boneMat, display.kintree], [framesLines, frameMat, display.frames]]) {
    if (!obj) continue;
    obj.visible = loaded && show;
    // On top: drawn last (after the transparent skin), ignoring depth
    if (mat.depthTest === onTop) { mat.depthTest = !onTop; mat.transparent = onTop; mat.needsUpdate = true; }
    obj.renderOrder = onTop ? 10 : 0;
  }
  $("labels").classList.toggle("hidden", !(loaded && display.jointNames));
}

// ---------------------------------------------------------------- joint labels
let labelEls = [];
function buildLabels() {
  labelEls = info.joint_names.map((n) => h("div", { class: "joint-label" }, n));
  $("labels").replaceChildren(...labelEls);
}
function updateLabels() {
  if (!display.jointNames || !state.joints) return;
  const { clientWidth: w, clientHeight: hgt } = viewport;
  const J = state.joints;
  labelEls.forEach((el, i) => {
    _p.set(J[3 * i], J[3 * i + 1], J[3 * i + 2]).project(camera);
    const visible = _p.z < 1;
    el.style.display = visible ? "" : "none";
    el.style.left = `${(_p.x * 0.5 + 0.5) * w}px`;
    el.style.top = `${(-_p.y * 0.5 + 0.5) * hgt}px`;
  });
}

// ---------------------------------------------------------------- camera
// While a motion plays with its root translation, move the camera with the pelvis (horizontally).
function followPelvis() {
  const J = state.joints;
  const pelvis = new THREE.Vector3(J[0], J[1], J[2]);
  if (motion.fit) {   // a motion was loaded or closed, or its placement changed
    motion.fit = false;
    frameView();
  } else if (motion.data && motion.follow && motion.trans && motion.lastPelvis) {
    const d = pelvis.clone().sub(motion.lastPelvis).setY(0);
    camera.position.add(d);
    controls.target.add(d);
  }
  motion.lastPelvis = pelvis;
}
function bodyBox() {
  const box = new THREE.Box3();
  if (state.skin_v) box.setFromArray(state.skin_v); else box.set(new THREE.Vector3(-0.5, -1, -0.2), new THREE.Vector3(0.5, 0.8, 0.2));
  return box;
}
function frameView(dir) {
  const box = bodyBox();
  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const radius = 0.5 * Math.max(size.y, size.x, size.z);
  const dist = radius / Math.tan((camera.fov * Math.PI) / 360) * 1.15;
  const d = dir ? dir.clone().normalize() : camera.position.clone().sub(controls.target).normalize();
  controls.target.copy(center);
  camera.position.copy(center).addScaledVector(d, dist);
  camera.up.set(0, 1, 0);
  controls.update();
}
const VIEWS = { Front: [0, 0, 1], Side: [1, 0, 0], Back: [0, 0, -1], Top: [0, 1, 0.001] };
$("view-buttons").append(
  ...Object.entries(VIEWS).map(([name, d]) => h("button", { type: "button", onClick: () => frameView(new THREE.Vector3(...d)) }, name)),
  h("button", { type: "button", title: "Frame the body, keeping the view direction", onClick: () => frameView() }, "Fit"),
);

function animate() {
  requestAnimationFrame(animate);
  tickMotion();
  controls.update();
  renderer.render(scene, camera);
  updateLabels();
}
resize();
animate();

// ---------------------------------------------------------------- server
let ws = null, seq = 0, inflight = false, pending = null, firstModel = true, sentAt = 0;
const overlay = (text) => {
  $("overlay").classList.toggle("visible", !!text);
  if (text) $("overlay-text").textContent = text;
};

function need() {
  return { skel: display.skel, pose_offsets: display.skin && display.skinColoring === "pose_offsets" };
}
function send(type) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (inflight) { pending = pending === "load" ? "load" : type; return; }
  inflight = true;
  sentAt = performance.now();
  ws.send(JSON.stringify({ type, seq: ++seq, version: params.version, gender: params.gender, betas: params.betas, pose: params.pose,
    ...placement(), need: need() }));
}
// Root translation and Z-up rotation of the played motion (none otherwise)
function placement() {
  if (!motion.data) return {};
  const f = motion.frame, T = motion.data.trans;
  return { trans: motion.trans ? [T[3 * f], T[3 * f + 1], T[3 * f + 2]] : null, z_up: motion.zUp };
}
const requestLoad = () => { overlay(`Loading SKEL ${params.gender} v${params.version}…`); send("load"); };
const requestFrame = () => { if (model) send("params"); };

function parseBinary(buf) {
  const n = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
  const base = 4 + n + ((4 - ((4 + n) % 4)) % 4);
  const types = { float32: Float32Array, float64: Float64Array, uint32: Uint32Array, uint8: Uint8Array, int32: Int32Array };
  const arrays = {};
  for (const [name, m] of Object.entries(header.arrays)) arrays[name] = new types[m.dtype](buf, base + m.offset, m.length);
  return { header, arrays };
}

function connect() {
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => $("status-dot").classList.add("connected");
  ws.onclose = () => {
    $("status-dot").classList.remove("connected");
    inflight = false; pending = null;
    overlay("Disconnected from the server, retrying…");
    setTimeout(connect, 1500);
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") {
      const msg = JSON.parse(ev.data);
      if (msg.type === "init") onInit(msg);
      else if (msg.type === "error") {
        inflight = false;
        overlay(null);
        widgets.motionFailed?.();
        toast($("toasts"), { title: "Server error", message: msg.message, level: "error" });
      }
      return;
    }
    const { header, arrays } = parseBinary(ev.data);
    if (header.type === "motion") { onMotion(header, arrays); return; }   // not part of the frame queue
    const ms = performance.now() - sentAt;
    inflight = false;
    if (header.type === "model") {
      buildModel(arrays);
      applyFrame(arrays);
      overlay(null);
      if (firstModel) { frameView(new THREE.Vector3(0, 0, 1)); firstModel = false; }
    } else if (header.type === "frame") {
      applyFrame(arrays);
    }
    const nSkel = model ? model.skel_bone_id.length : 0;
    const motionStat = motion.data ? ` · ${motion.data.name} ${motion.frame + 1}/${motion.data.num_frames}` : "";
    $("stats").textContent = `v${params.version} · ${params.gender}${motionStat} · skin ${state.skin_v.length / 3} v · skeleton ${nSkel} v · ${ms.toFixed(0)} ms`;
    if (pending) { const p = pending; pending = null; p === "load" ? requestLoad() : requestFrame(); }
  };
}

// ---------------------------------------------------------------- panels

function onInit(msg) {
  info = msg;
  if (!info.versions[params.version]) params.version = info.version;
  if (!info.versions[params.version].includes(params.gender)) params.gender = info.versions[params.version][0];
  if (!Array.isArray(params.betas) || params.betas.length !== info.num_betas) params.betas = Array(info.num_betas).fill(0);
  if (!Array.isArray(params.pose) || params.pose.length !== info.pose_names.length) params.pose = Array(info.pose_names.length).fill(0);
  motion.data = null; motion.playing = false;
  buildDisplayPanel();
  buildControlsPanel();
  requestLoad();
}

function setDisplay(key, value) {
  display[key] = value;
  save();
}

function buildDisplayPanel() {
  const P = $("display-panel");
  P.replaceChildren(h("div", { class: "panel-title" }, "Display"));
  const refreshNeed = () => { applyVisibility(); requestFrame(); };

  const skin = section("Skin");
  const legend = h("div", { class: "legend" },
    h("div", { class: "legend-bar", style: `background: linear-gradient(to right, #${OFFSET_LO.getHexString()}, #${OFFSET_HI.getHexString()})` }),
    h("div", { class: "legend-ticks" }, h("span", {}, "0"), widgets.offsetLegendMax = h("span", {}, "–")));
  // "Weight of one bone": a bone picker and a 0..1 legend, one per section, sharing display.weightBone.
  const boneControls = [];
  const weightControls = () => {
    const pick = select({ label: "Bone", value: String(display.weightBone),
      options: info.joint_names.map((n, i) => [String(i), n]),
      onChange: (v) => {
        setDisplay("weightBone", Number(v));
        for (const c of boneControls) c.pick.set(v);
        updateSkinColors(); updateSkelColors();
      } });
    const bar = h("div", { class: "legend" },
      h("div", { class: "legend-bar", style: `background: ${WEIGHT_GRADIENT}` }),
      h("div", { class: "legend-ticks" }, h("span", {}, "0"), h("span", {}, "0.5"), h("span", {}, "1")));
    const c = { pick, el: h("div", { class: "weight-controls" }, pick.el, bar) };
    boneControls.push(c);
    return c;
  };
  const skinWeight = weightControls();
  const showLegend = () => {
    legend.classList.toggle("hidden", display.skinColoring !== "pose_offsets");
    skinWeight.el.classList.toggle("hidden", display.skinColoring !== "bone_weight");
  };
  skin.body.append(
    toggle({ label: "Show", value: display.skin, onChange: (v) => { setDisplay("skin", v); refreshNeed(); } }).el,
    slider({ label: "Opacity", min: 0, max: 1, step: 0.01, value: display.skinOpacity, reset: 1,
      onInput: (v) => { setDisplay("skinOpacity", v); applyVisibility(); } }).el,
    select({ label: "Coloring", value: display.skinColoring,
      options: [["plain", "Plain"], ["skinning_weights", "Skinning weights"], ["bone_weight", "Weight of one bone"], ["pose_offsets", "Pose offsets"]],
      title: "Skinning weights: blend of the bone colours. Weight of one bone: heatmap of the chosen bone's weight. Pose offsets: norm of the pose-dependent blend shapes on each vertex",
      onChange: (v) => { setDisplay("skinColoring", v); showLegend(); updateSkinColors(); refreshNeed(); } }).el,
    legend,
    skinWeight.el,
    colorInput({ label: "Color", value: display.skinColor, onInput: (v) => { setDisplay("skinColor", v); updateSkinColors(); } }).el,
    toggle({ label: "Wireframe", value: display.skinWire, onChange: (v) => { setDisplay("skinWire", v); applyVisibility(); } }).el,
  );
  showLegend();

  const skel = section("Skeleton");
  const skelWeight = weightControls();
  const showSkelWeight = () => skelWeight.el.classList.toggle("hidden", display.skelColoring !== "bone_weight");
  skel.body.append(
    toggle({ label: "Show", value: display.skel, onChange: (v) => { setDisplay("skel", v); refreshNeed(); } }).el,
    select({ label: "Coloring", value: display.skelColoring,
      options: [["plain", "Plain"], ["bone_label", "Bone label"], ["skinning_weights", "Skinning weights"], ["bone_weight", "Weight of one bone"]],
      title: "Skinning weights: blend of the bone colours. Weight of one bone: heatmap of the chosen bone's weight (skel_weights)",
      onChange: (v) => { setDisplay("skelColoring", v); showSkelWeight(); updateSkelColors(); } }).el,
    skelWeight.el,
    colorInput({ label: "Color", value: display.skelColor, onInput: (v) => { setDisplay("skelColor", v); updateSkelColors(); } }).el,
    toggle({ label: "Wireframe", value: display.skelWire, onChange: (v) => { setDisplay("skelWire", v); applyVisibility(); } }).el,
  );
  showSkelWeight();

  const joints = section("Joints");
  const t = (label, key, title) => toggle({ label, value: display[key], title, onChange: (v) => { setDisplay(key, v); applyVisibility(); } }).el;
  joints.body.append(
    t("Joints", "joints", "Joint centres, coloured like the bone labels"),
    t("Kinematic tree", "kintree"),
    t("Joint frames", "frames", "Global orientation of each joint (x red, y green, z blue)"),
    t("Joint names", "jointNames"),
    t("Draw on top", "onTop", "Draw joints, tree and frames through the meshes"),
  );

  const sceneSec = section("Scene");
  sceneSec.body.append(t("Floor grid", "floor"), t("World axes", "axes", "x red, y green, z blue, 30 cm"));

  P.append(skin.el, skel.el, joints.el, sceneSec.el);
}

function prettyPoseName(name) {
  return name.replace(/_[rl]$/, "").replace(/_/g, " ");
}

function buildControlsPanel() {
  const P = $("controls-panel");
  P.replaceChildren(h("div", { class: "panel-title" }, "Model"));

  // Model version: the released model v1.1.1 and SKEL v3 (data/skel/v3)
  const available = (v) => info.versions[v] || [];
  const ver = section("Version");
  let sexControl = null;
  ver.body.append(
    select({ label: "Model", value: params.version,
      options: Object.keys(info.versions).map((v) => [v, v === "1.1.1" ? "v1.1.1 (released)" : `v${v}`]),
      onChange: (v) => {
        params.version = v;
        if (!available(v).includes(params.gender)) {
          toast($("toasts"), { message: `v${v} has no ${params.gender} model, switching to ${available(v)[0]}` });
          params.gender = available(v)[0];
          sexControl.set(params.gender);
        }
        save(); requestLoad();
      } }).el,
  );

  // Sex
  const sex = section("Sex");
  sexControl = segmented({ options: info.genders, value: params.gender,
    onChange: (g) => {
      if (g === params.gender) return;
      if (!available(params.version).includes(g)) {
        toast($("toasts"), { message: `v${params.version} has no ${g} model`, level: "error" });
        sexControl.set(params.gender);
        return;
      }
      params.gender = g; save(); requestLoad();
    } });
  sex.body.append(sexControl.el);
  widgets.sexControl = sexControl;

  // Shape
  const betaSliders = [];
  const setBetas = (values) => {
    params.betas = values.map((v, i) => betaSliders[i].set(v));
    save(); requestFrame();
  };
  const shape = section("Shape", { actions: [
    button({ label: "Random", icon: "dice", title: "Random shape, β ~ N(0, 1)",
      onClick: () => setBetas(params.betas.map(() => Math.max(-3, Math.min(3, gaussian())))) }),
    button({ label: "Reset", icon: "reset", onClick: () => setBetas(params.betas.map(() => 0)) }),
  ] });
  const betaTitles = { 0: "β0 (roughly height)", 1: "β1 (roughly weight)" };
  for (let i = 0; i < info.num_betas; i++) {
    const s = slider({ label: `β${i}`, min: -3, max: 3, step: 0.01, value: params.betas[i], compact: true, title: betaTitles[i],
      onInput: (v) => { params.betas[i] = v; save(); requestFrame(); } });
    betaSliders.push(s);
    shape.body.append(s.el);
  }

  // Pose (sliders in degrees, sent in radians)
  const poseSliders = [];
  const rangeOf = (i) => {
    const lim = info.pose_limits[info.pose_names[i]];
    return params.limits && lim ? [lim[0] * DEG, lim[1] * DEG] : [-180, 180];
  };
  const applyRanges = () => {
    poseSliders.forEach((s, i) => { params.pose[i] = s.setRange(...rangeOf(i)) / DEG; });
    save(); requestFrame();
  };
  const setPose = (values) => {
    pauseMotion();
    params.pose = values.map((v, i) => poseSliders[i].set(v * DEG) / DEG);
    save(); requestFrame();
  };
  // Motion frames: the sliders show the pose (clamped to their range), params.pose keeps the exact values.
  widgets.showPose = (values) => {
    params.pose = Array.from(values);
    poseSliders.forEach((s, i) => s.set(values[i] * DEG));
  };
  widgets.showBetas = (values) => {
    params.betas = Array.from(values);
    betaSliders.forEach((s, i) => s.set(values[i]));
  };
  const pose = section("Pose", { actions: [
    button({ label: "Reset", icon: "reset", title: "All angles to 0", onClick: () => setPose(params.pose.map(() => 0)) }),
  ] });
  pose.body.append(
    toggle({ label: "Clamp to joint limits", value: params.limits,
      title: "Restrict the sliders to the joint limits of skel/kin_skel.py (pose_limits). Joints without limits keep ±180°",
      onChange: (v) => { params.limits = v; applyRanges(); } }).el,
    h("div", { class: "hint" }, "Angles in degrees. Double-click a slider to reset it."),
  );
  for (let i = 0; i < info.pose_names.length; i++) {
    const name = info.pose_names[i];
    const [lo, hi] = rangeOf(i);
    poseSliders.push(slider({ label: prettyPoseName(name), min: lo, max: hi, step: 0.5, value: params.pose[i] * DEG,
      title: `${name} (#${i})${info.pose_limits[name] ? `\nlimits: ${info.pose_limits[name].map((x) => (x * DEG).toFixed(1)).join(" … ")}°` : ""}`,
      onInput: (v) => { pauseMotion(); params.pose[i] = v / DEG; save(); requestFrame(); } }));
  }
  for (const [title, idx] of POSE_GROUPS) {
    const g = section(title, { open: false, sub: true, actions: [
      button({ icon: "reset", title: `Reset ${title.toLowerCase()}`,
        onClick: () => setPose(params.pose.map((v, i) => (idx.includes(i) ? 0 : v))) }),
    ] });
    g.body.append(...idx.map((i) => poseSliders[i].el));
    pose.body.append(g.el);
  }
  // Clamp stored values to the current ranges
  params.pose = poseSliders.map((s) => s.get() / DEG);

  // Export
  const exp = section("Export", { open: false });
  exp.body.append(h("div", { class: "btn-row" },
    button({ label: "Copy parameters", icon: "copy",
      title: "Copy {version, gender, betas, pose} as JSON (pose in radians); with a motion, also {motion, frame, trans, z_up}",
      onClick: async () => {
        const m = motion.data ? { motion: motion.data.name, frame: motion.frame, ...placement() } : {};
        const text = JSON.stringify({ version: params.version, gender: params.gender, betas: params.betas, pose: params.pose, ...m });
        try { await navigator.clipboard.writeText(text); toast($("toasts"), { message: "Parameters copied", duration: 2000 }); }
        catch { window.prompt("Parameters", text); }
      } }),
  ));

  P.append(ver.el, sex.el, buildMotionSection().el, shape.el, pose.el, exp.el);
}

// ---------------------------------------------------------------- motion
function buildMotionSection() {
  const sec = section("Motion", { open: info.motions.length > 0 });
  if (!info.motions.length) {
    sec.body.append(h("div", { class: "hint" }, `No SKEL sequence in ${info.motion_dir}`));
    return sec;
  }
  const player = h("div", { class: "motion-player hidden" });
  const status = h("div", { class: "hint" });
  const pick = select({ label: "Sequence", value: "",
    options: [["", "None (free pose)"], ...info.motions.map((n) => [n, n])],
    title: `SKEL sequences of ${info.motion_dir} (server option --motion-dir)`,
    onChange: (name) => {
      if (!name) { closeMotion(); return; }
      if (!ws || ws.readyState !== WebSocket.OPEN) { pick.set(motion.data ? motion.data.name : ""); return; }
      pauseMotion();
      status.textContent = `Loading ${name}…`;
      overlay(`Loading motion ${name}…`);
      ws.send(JSON.stringify({ type: "motion", seq: ++seq, name }));
    } });
  widgets.motionFailed = () => { if (!motion.data) { pick.set(""); status.textContent = ""; } };
  widgets.motionPick = pick;
  widgets.motionPlayer = player;
  widgets.motionStatus = status;
  sec.body.append(pick.el, status, player);
  return sec;
}

// Rebuilt for each sequence (the frame slider's range depends on it)
function buildMotionPlayer() {
  const M = motion.data, P = widgets.motionPlayer;
  const time = h("span", { class: "motion-time" });
  const scrub = slider({ label: "Frame", min: 0, max: M.num_frames - 1, step: 1, value: motion.frame,
    title: "Frame of the sequence (from 0)", onInput: (v) => { pauseMotion(); setMotionFrame(v); } });
  const playBtn = button({ icon: "play", title: "Play / pause (space)", onClick: () => (motion.playing ? pauseMotion() : playMotion()) });
  const step = (d) => { pauseMotion(); setMotionFrame(motion.frame + d); };
  const fmt = (f) => (f / M.fps).toFixed(2);
  // The icon is replaced only when the play state changes: Firefox drops a click whose mousedown target
  // (the svg) was removed before mouseup, which happened when it was rewritten on every frame.
  let shownIcon = null;
  widgets.motionUpdate = () => {
    scrub.set(motion.frame);
    time.textContent = `${fmt(motion.frame)} / ${fmt(M.num_frames - 1)} s`;
    const icon = motion.playing ? "pause" : "play";
    if (icon !== shownIcon) { playBtn.firstChild.innerHTML = ICONS[icon]; shownIcon = icon; }
  };
  const t = (label, key, title, then) => toggle({ label, value: motion[key], title,
    onChange: (v) => { motion[key] = v; then?.(); requestFrame(); } }).el;
  P.replaceChildren(
    h("div", { class: "motion-transport" },
      button({ icon: "prev", title: "Previous frame (←)", onClick: () => step(-1) }),
      playBtn,
      button({ icon: "next", title: "Next frame (→)", onClick: () => step(1) }),
      time),
    scrub.el,
    select({ label: "Speed", value: String(motion.speed),
      options: [0.1, 0.25, 0.5, 1, 2].map((x) => [String(x), `${x}×`]),
      onChange: (v) => { const playing = motion.playing; pauseMotion(); motion.speed = Number(v); if (playing) playMotion(); } }).el,
    t("Loop", "loop"),
    t("Root translation", "trans", "Apply the sequence's translation. Off: the pelvis stays at the origin (the floor then follows the feet)",
      () => { motion.fit = true; }),
    t("Z-up data", "zUp", "The sequence is in a Z-up world (AMASS, the sample motion): rotate it to the viewer's Y-up",
      () => { motion.fit = true; }),
    t("Camera follows", "follow", "Move the camera with the pelvis when the root translation is on"),
  );
  P.classList.remove("hidden");
  widgets.motionUpdate();
}

function onMotion(header, arrays) {
  overlay(null);
  motion.data = { ...header, poses: arrays.poses, betas: arrays.betas, trans: arrays.trans };
  motion.frame = 0; motion.playing = false; motion.fit = true; motion.lastPelvis = null;
  widgets.motionStatus.textContent = `${header.gender} · ${header.num_frames} frames · ${header.fps} fps · `
    + "β set from the sequence. Editing a slider pauses it.";
  widgets.showBetas(arrays.betas);
  buildMotionPlayer();
  setMotionFrame(0, false);
  save();
  const g = header.gender;
  if (g !== params.gender && (info.versions[params.version] || []).includes(g)) {
    params.gender = g;
    widgets.sexControl.set(g);
    requestLoad();
  } else {
    if (g !== params.gender) toast($("toasts"), { message: `v${params.version} has no ${g} model, playing on ${params.gender}` });
    requestFrame();
  }
}

function setMotionFrame(f, send = true) {
  const M = motion.data;
  if (!M) return;
  const n = M.num_frames;
  f = Math.round(f);
  f = motion.loop ? ((f % n) + n) % n : Math.max(0, Math.min(n - 1, f));
  motion.frame = f;
  widgets.showPose(M.poses.subarray(46 * f, 46 * f + 46));
  widgets.motionUpdate?.();
  if (send) { save(); requestFrame(); }
}

function playMotion() {
  if (!motion.data) return;
  if (!motion.loop && motion.frame >= motion.data.num_frames - 1) motion.frame = 0;
  motion.playing = true;
  motion.clockFrame = motion.frame;
  motion.clockStart = performance.now();
  widgets.motionUpdate?.();
}

function pauseMotion() {
  if (!motion.playing) return;
  motion.playing = false;
  widgets.motionUpdate?.();
}

// Called every animation frame: the frame of the sequence at the current time. The server answers
// one request at a time (send() keeps only the latest), so slow updates skip frames instead of slowing down.
function tickMotion() {
  if (!motion.playing || !motion.data) return;
  const M = motion.data;
  let f = Math.floor(motion.clockFrame + ((performance.now() - motion.clockStart) / 1000) * M.fps * motion.speed);
  if (!motion.loop && f >= M.num_frames - 1) { f = M.num_frames - 1; motion.playing = false; }
  if (f % M.num_frames !== motion.frame || !motion.playing) setMotionFrame(f);
}

function closeMotion() {
  motion.data = null; motion.playing = false; motion.lastPelvis = null;
  widgets.motionPlayer.classList.add("hidden");
  widgets.motionStatus.textContent = "";
  widgets.motionPick.set("");
  // The pelvis rotation (q 0-2) of a frame is in the sequence's world (often Z-up): reset it so the
  // model stands upright facing front, keeping the joint angles of the frame.
  widgets.showPose(params.pose.map((v, i) => (i < 3 ? 0 : v)));
  save();
  motion.fit = true;
  requestFrame();
}

window.addEventListener("keydown", (e) => {
  if (!motion.data || e.target.closest?.("input, select, textarea, button")) return;
  if (e.key === " ") { e.preventDefault(); motion.playing ? pauseMotion() : playMotion(); }
  else if (e.key === "ArrowLeft") { pauseMotion(); setMotionFrame(motion.frame - 1); }
  else if (e.key === "ArrowRight") { pauseMotion(); setMotionFrame(motion.frame + 1); }
});

function gaussian() {
  const u = 1 - Math.random(), v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

connect();
