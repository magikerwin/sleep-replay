// Zero-dependency WebGL2 renderer for the Double-Shell Spiking Neural Network.
// Reads flat Float32Array views directly from WASM linear memory (zero-copy).
// Pipeline:
//   1. Offscreen scene pass (RGBA16F if EXT_color_buffer_float supported, else RGBA8)
//      - Concentric geodesic wireframe shells (R=1.15 inner cyan, R=2.35 outer gold)
//      - Dynamic synapse line buffer (gl.LINES, additive-alpha)
//      - Instanced icosphere neurons (128 instances, Fresnel rim + HDR spike flash)
//      - Instanced camera-facing billboard pulses (additive Gaussian glow)
//   2. Half-res Bloom pass A: bright-pass extraction + 9-tap horizontal Gaussian blur
//   3. Half-res Bloom pass B: 9-tap vertical Gaussian blur
//   4. Composite pass: scene + additive bloom with smooth ACES-inspired highlight rolloff

const MODE_WAKE = 0;
const MODE_DEEP_SLEEP = 1;
const MODE_RECALL = 2;

const MLP_HUE_RGB = [
  [0.220, 0.741, 0.973], // 0: Cyan
  [0.753, 0.518, 0.988], // 1: Violet
  [0.957, 0.447, 0.714], // 2: Magenta
  [0.984, 0.749, 0.141], // 3: Gold
  [0.984, 0.443, 0.522], // 4: Crimson
];

function bufToL1(cell) {
  return 64 + ((cell >> 4) * 4 + ((cell & 7) >> 1));
}

function mat4Perspective(fovRad, aspect, near, far) {
  const f = 1.0 / Math.tan(fovRad * 0.5);
  const nf = 1.0 / (near - far);
  const out = new Float32Array(16);
  out[0] = f / aspect;
  out[5] = f;
  out[10] = (far + near) * nf;
  out[11] = -1.0;
  out[14] = 2.0 * far * near * nf;
  return out;
}

function mat4LookAt(eye, target, up) {
  let zx = eye[0] - target[0];
  let zy = eye[1] - target[1];
  let zz = eye[2] - target[2];
  let zLen = Math.hypot(zx, zy, zz) || 1.0;
  zx /= zLen; zy /= zLen; zz /= zLen;

  let xx = up[1] * zz - up[2] * zy;
  let xy = up[2] * zx - up[0] * zz;
  let xz = up[0] * zy - up[1] * zx;
  let xLen = Math.hypot(xx, xy, xz) || 1.0;
  xx /= xLen; xy /= xLen; xz /= xLen;

  const yx = zy * xz - zz * xy;
  const yy = zz * xx - zx * xz;
  const yz = zx * xy - zy * xx;

  const out = new Float32Array(16);
  out[0] = xx; out[1] = yx; out[2] = zx; out[3] = 0;
  out[4] = xy; out[5] = yy; out[6] = zy; out[7] = 0;
  out[8] = xz; out[9] = yz; out[10] = zz; out[11] = 0;
  out[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  out[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  out[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  out[15] = 1;
  return out;
}

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`WebGL2 shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl, vsSrc, fsSrc) {
  const prog = gl.createProgram();
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`WebGL2 program link error: ${info}`);
  }
  return prog;
}

// Generate subdivision-2 unit icosphere vertices and normals (162 verts, 320 tris).
function buildIcosphere(subdivisions = 2) {
  const t = (1.0 + Math.sqrt(5.0)) * 0.5;
  const rawVerts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ].map(([x, y, z]) => {
    const l = Math.hypot(x, y, z);
    return [x / l, y / l, z / l];
  });

  let faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];

  const midpointCache = new Map();
  const getMidpoint = (i1, i2) => {
    const key = i1 < i2 ? `${i1}_${i2}` : `${i2}_${i1}`;
    if (midpointCache.has(key)) return midpointCache.get(key);
    const a = rawVerts[i1];
    const b = rawVerts[i2];
    const mx = (a[0] + b[0]) * 0.5;
    const my = (a[1] + b[1]) * 0.5;
    const mz = (a[2] + b[2]) * 0.5;
    const l = Math.hypot(mx, my, mz);
    const idx = rawVerts.length;
    rawVerts.push([mx / l, my / l, mz / l]);
    midpointCache.set(key, idx);
    return idx;
  };

  for (let s = 0; s < subdivisions; s++) {
    const nextFaces = [];
    for (const [a, b, c] of faces) {
      const ab = getMidpoint(a, b);
      const bc = getMidpoint(b, c);
      const ca = getMidpoint(c, a);
      nextFaces.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nextFaces;
  }

  const positions = new Float32Array(rawVerts.length * 3);
  for (let i = 0; i < rawVerts.length; i++) {
    positions[i * 3] = rawVerts[i][0];
    positions[i * 3 + 1] = rawVerts[i][1];
    positions[i * 3 + 2] = rawVerts[i][2];
  }
  const indices = new Uint16Array(faces.length * 3);
  for (let i = 0; i < faces.length; i++) {
    indices[i * 3] = faces[i][0];
    indices[i * 3 + 1] = faces[i][1];
    indices[i * 3 + 2] = faces[i][2];
  }
  return { positions, indices };
}

// Match the exact Rust layout_pos brain deformation so wireframes hug both silhouettes cleanly.
function deformBrainPoint(x, y, z, radius, isOuter) {
  if (!isOuter) {
    const nz = z / radius;
    return [x * 0.92, y * 0.72 + 0.18 * (1.0 - nz * nz), z * 1.12];
  }
  const nx = x / radius;
  const ny = y / radius;
  const ax = Math.abs(nx);
  const fissure = ax < 0.34 ? 0.76 + 0.24 * (ax / 0.34) : 1.0 + 0.08 * ax;
  const baseFlat = ny < -0.22 ? 0.80 : 1.0;
  return [x * 0.96 * fissure, y * 0.84 * baseFlat * fissure, z * 1.18];
}

// Build subtle latitude/meridian wireframe hugging the sculpted brain silhouette.
function buildWireSphereLines(radius, latCount = 5, lonCount = 8, segs = 64, isOuter = false) {
  const verts = [];
  const pushPt = (x, y, z) => {
    const p = deformBrainPoint(x, y, z, radius, isOuter);
    verts.push(p[0], p[1], p[2]);
  };
  for (let i = 1; i <= latCount; i++) {
    const phi = -Math.PI * 0.5 + (Math.PI * i) / (latCount + 1);
    const y = Math.sin(phi) * radius;
    const r = Math.cos(phi) * radius;
    for (let s = 0; s < segs; s++) {
      const a0 = (s / segs) * Math.PI * 2;
      const a1 = ((s + 1) / segs) * Math.PI * 2;
      pushPt(Math.cos(a0) * r, y, Math.sin(a0) * r);
      pushPt(Math.cos(a1) * r, y, Math.sin(a1) * r);
    }
  }
  for (let j = 0; j < lonCount; j++) {
    const theta = (j / lonCount) * Math.PI;
    const ct = Math.cos(theta);
    const st = Math.sin(theta);
    for (let s = 0; s < segs; s++) {
      const p0 = (s / segs) * Math.PI * 2;
      const p1 = ((s + 1) / segs) * Math.PI * 2;
      pushPt(Math.cos(p0) * ct * radius, Math.sin(p0) * radius, Math.cos(p0) * st * radius);
      pushPt(Math.cos(p1) * ct * radius, Math.sin(p1) * radius, Math.cos(p1) * st * radius);
    }
  }
  return new Float32Array(verts);
}

// Build crisp left 8x8 Replay Buffer grid + 4 vertical 4x4 Base Model layers matching Rust layout_pos 1:1.
function buildNeuralNetLines() {
  const lower = [];
  const upper = [];
  const pillars = [];

  // Left vertical 8x8 Replay Buffer outer frame at x = -1.90 (no intra-layer lines).
  const bx = -1.90;
  const bHalf = 3.5 * 0.32;
  const bPad = bHalf + 0.14;
  lower.push(bx, -bPad, -bPad, bx, bPad, -bPad);
  lower.push(bx, bPad, -bPad, bx, bPad, bPad);
  lower.push(bx, bPad, bPad, bx, -bPad, bPad);
  lower.push(bx, -bPad, bPad, bx, -bPad, -bPad);

  // 4 vertical 4x4 Base Model outer frames at x = -0.55, 0.27, 1.09, 1.91 (no intra-layer lines).
  const lHalf = 1.5 * 0.56;
  const lPad = lHalf + 0.16;
  for (let l = 0; l < 4; l++) {
    const lx = -0.55 + l * 0.82;
    upper.push(lx, -lPad, -lPad, lx, lPad, -lPad);
    upper.push(lx, lPad, -lPad, lx, lPad, lPad);
    upper.push(lx, lPad, lPad, lx, -lPad, lPad);
    upper.push(lx, -lPad, lPad, lx, -lPad, -lPad);
  }

  // 4 subtle horizontal violet bus rails enclosing only the 4-layer MLP (L1 -> L2 -> L3 -> L4),
  // visually detaching the left external Replay Buffer slab across a clean gap.
  const xEnd = -0.55 + 3 * 0.82;
  const corners = [[-lPad, -lPad], [lPad, -lPad], [lPad, lPad], [-lPad, lPad]];
  for (const [cy, cz] of corners) {
    pillars.push(-0.55, cy, cz, xEnd, cy, cz);
  }
  return {
    lower: new Float32Array(lower),
    upper: new Float32Array(upper),
    pillars: new Float32Array(pillars),
  };
}

const WIRE_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
uniform mat4 uViewProj;
void main() {
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const WIRE_FS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 fragColor;
void main() {
  fragColor = uColor;
}`;

const LINE_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
uniform mat4 uViewProj;
out vec4 vColor;
void main() {
  vColor = aColor;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const LINE_FS = `#version 300 es
precision highp float;
in vec4 vColor;
out vec4 fragColor;
void main() {
  fragColor = vec4(vColor.rgb * (vColor.a * 1.35), vColor.a);
}`;

const NEURON_VS = `#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aInst0; // [x, y, z, v_norm]
layout(location = 2) in vec4 aInst1; // [flash, layer, hue_id, scale]

uniform mat4 uViewProj;
uniform vec3 uCamPos;
uniform float uDomainMix;

out vec3 vNormal;
out vec3 vWorldPos;
out vec3 vViewDir;
out float vNormV;
out float vFlash;
out float vLayer;
out float vHue;

void main() {
  // Morph smoothly between organic sculpted somas (Neuro) and beveled compute voxels (AI/ML).
  float somaRipple = 1.0 + 0.10 * sin(aPos.x * 5.0) * cos(aPos.y * 5.0) * sin(aPos.z * 5.0);
  vec3 bioPos = aPos * somaRipple;
  vec3 pAbs = abs(aPos);
  float mMax = max(pAbs.x, max(pAbs.y, pAbs.z));
  vec3 cubePos = (aPos / max(mMax, 0.001)) * 0.78;
  vec3 morphed = mix(bioPos, mix(cubePos, aPos, 0.14), uDomainMix);
  float scale = aInst1.w * mix(1.0, 1.12, uDomainMix);
  vec3 worldPos = aInst0.xyz + morphed * scale;
  vNormal = morphed;
  vWorldPos = worldPos;
  vViewDir = normalize(uCamPos - worldPos);
  vNormV = aInst0.w;
  vFlash = aInst1.x;
  vLayer = aInst1.y;
  vHue = aInst1.z;
  gl_Position = uViewProj * vec4(worldPos, 1.0);
}`;

const NEURON_FS = `#version 300 es
precision highp float;
uniform float uDomainMix;
in vec3 vNormal;
in vec3 vWorldPos;
in vec3 vViewDir;
in float vNormV;
in float vFlash;
in float vLayer;
in float vHue;
out vec4 fragColor;

vec3 palette(float id) {
  if (id < 0.5) return vec3(0.220, 0.741, 0.973); // Cyan #38bdf8
  if (id < 1.5) return vec3(0.753, 0.518, 0.988); // Violet #c084fc
  if (id < 2.5) return vec3(0.957, 0.447, 0.714); // Magenta #f472b6
  if (id < 3.5) return vec3(0.984, 0.749, 0.141); // Gold #fbbf24
  return vec3(0.984, 0.443, 0.522);               // Crimson #fb7185
}

void main() {
  vec3 nSmooth = normalize(vNormal);
  vec3 dpdx = dFdx(vWorldPos);
  vec3 dpdy = dFdy(vWorldPos);
  vec3 nFlat = normalize(cross(dpdx, dpdy));
  // Blend organic cell shading (Neuro) with crisp flat-faceted silicon shading (AI/ML).
  vec3 n = normalize(mix(nSmooth, nFlat, uDomainMix * 0.85));
  vec3 v = normalize(vViewDir);
  float ndotv = clamp(dot(n, v), 0.0, 1.0);
  float fresnel = pow(1.0 - ndotv, mix(2.2, 3.2, uDomainMix));

  vec3 neuroRest = mix(vec3(0.22, 0.72, 0.98), vec3(0.98, 0.74, 0.22), vLayer);
  vec3 aiRest = mix(vec3(0.12, 0.78, 0.98), vec3(0.98, 0.74, 0.24), vLayer);
  vec3 baseCol = mix(neuroRest, aiRest, uDomainMix);
  vec3 flashCol = palette(vHue);
  vec3 coreCol = mix(baseCol, flashCol, clamp(vFlash * 1.15, 0.0, 1.0));

  vec3 keyDir = normalize(vec3(0.4, 0.8, 0.5));
  float light = mix(0.50, 0.54, uDomainMix) + 0.55 * clamp(dot(n, keyDir), 0.0, 1.0);
  vec3 halfVec = normalize(keyDir + v);
  float spec = pow(clamp(dot(n, halfVec), 0.0, 1.0), 28.0) * 0.55 * uDomainMix;
  float emissive = 0.44 + 0.42 * vNormV + 2.75 * vFlash;
  vec3 rgb = coreCol * (light * 0.72 + fresnel * mix(0.95, 1.15, uDomainMix)) * emissive;
  rgb += vec3(0.82, 0.94, 1.0) * spec * (0.4 + vFlash);
  rgb += vec3(0.95, 0.97, 1.0) * pow(vFlash, 2.2) * 0.85;

  fragColor = vec4(rgb, 1.0);
}`;

const PULSE_VS = `#version 300 es
layout(location = 0) in vec2 aCorner;
layout(location = 1) in vec4 aInst0; // [x, y, z, r]
layout(location = 2) in vec4 aInst1; // [g, b, size, alpha]

uniform mat4 uViewProj;
uniform vec3 uCamRight;
uniform vec3 uCamUp;

out vec2 vUv;
out vec3 vColor;
out float vAlpha;

void main() {
  vUv = aCorner;
  vColor = vec3(aInst0.w, aInst1.x, aInst1.y);
  float size = aInst1.z;
  vAlpha = aInst1.w;
  vec3 worldPos = aInst0.xyz + (uCamRight * aCorner.x + uCamUp * aCorner.y) * size;
  gl_Position = uViewProj * vec4(worldPos, 1.0);
}`;

const PULSE_FS = `#version 300 es
precision highp float;
uniform float uDomainMix;
in vec2 vUv;
in vec3 vColor;
in float vAlpha;
out vec4 fragColor;

void main() {
  // Organic mode: soft radial action-potential orb.
  float d2 = dot(vUv, vUv);
  if (d2 > 1.0) discard;
  float orbHalo = exp(-d2 * 6.5);
  float orbCore = exp(-d2 * 22.0);
  vec3 orbRgb = vColor * orbHalo * 1.15 + vec3(1.0) * orbCore * 0.38;

  // AI/ML mode: crisp diamond/chip digital data packet with subtle cross-glint.
  vec2 a = abs(vUv);
  float diamond = a.x + a.y;
  float chipCore = smoothstep(0.36, 0.14, max(a.x, a.y));
  float chipHalo = exp(-diamond * 4.4);
  float crossFlare = (exp(-a.x * 16.0 - a.y * 2.8) + exp(-a.y * 16.0 - a.x * 2.8)) * 0.24;
  vec3 pktRgb = vColor * (chipHalo * 1.1 + crossFlare) + vec3(0.95, 0.99, 1.0) * chipCore * 0.52;

  vec3 rgb = mix(orbRgb, pktRgb, uDomainMix);
  fragColor = vec4(rgb * vAlpha, 1.0);
}`;

const FULLSCREEN_VS = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
uniform float uExtract;
out vec4 fragColor;

void main() {
  const float w0 = 0.227027;
  const float w1 = 0.1945946;
  const float w2 = 0.1216216;
  const float w3 = 0.054054;
  const float w4 = 0.016216;

  vec3 c0 = texture(uTex, vUv).rgb;
  vec3 c1 = texture(uTex, vUv + uDir * 1.0).rgb + texture(uTex, vUv - uDir * 1.0).rgb;
  vec3 c2 = texture(uTex, vUv + uDir * 2.0).rgb + texture(uTex, vUv - uDir * 2.0).rgb;
  vec3 c3 = texture(uTex, vUv + uDir * 3.0).rgb + texture(uTex, vUv - uDir * 3.0).rgb;
  vec3 c4 = texture(uTex, vUv + uDir * 4.0).rgb + texture(uTex, vUv - uDir * 4.0).rgb;

  vec3 sum = c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3 + c4 * w4;
  if (uExtract > 0.5) {
    float lum = dot(sum, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(0.18, 0.95, lum);
    sum *= soft * 1.15;
  }
  fragColor = vec4(sum, 1.0);
}`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomStrength;
uniform float uDomainMix;
out vec4 fragColor;

vec3 acesToneMap(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 scene = texture(uScene, vUv).rgb;
  vec3 bloom = texture(uBloom, vUv).rgb;
  vec3 neuroVoid = vec3(0.0275, 0.0353, 0.0588); // Warm obsidian #07090f
  vec3 aiVoid = vec3(0.0157, 0.0431, 0.0824);    // Deep slate blueprint #040b15
  vec3 voidBg = mix(neuroVoid, aiVoid, uDomainMix);
  // Subtle blueprint dot-grid visible only in AI/ML mode.
  vec2 g = abs(fract(vUv * 28.0) - 0.5);
  float dotGrid = smoothstep(0.47, 0.495, max(g.x, g.y)) * 0.012 * uDomainMix;
  voidBg += vec3(0.22, 0.74, 0.97) * dotGrid;

  vec3 hdr = scene + bloom * uBloomStrength;
  vec3 mapped = pow(acesToneMap(hdr * 1.18), vec3(1.0 / 1.38));
  vec2 centered = vUv - 0.5;
  float vig = 1.0 - dot(centered, centered) * 0.42;
  vec3 finalCol = mix(voidBg, mapped * vig, clamp(length(mapped) * 12.0, 0.0, 1.0));
  finalCol = max(finalCol, voidBg * vig);
  fragColor = vec4(finalCol, 1.0);
}`;

export class WebGLRenderer {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext('webgl2', {
      antialias: true,
      alpha: false,
      depth: true,
      stencil: false,
      powerPreference: 'high-performance',
    });
    if (!gl) {
      throw new Error('WebGL2 is not supported in this browser.');
    }
    this.gl = gl;
    this.reducedMotion = Boolean(opts.reducedMotion);

    // Camera state (smooth auto-orbit + drag + wheel/pinch zoom).
    this.yaw = 0.55;
    this.pitch = 0.34;
    this.distance = 6.2;
    this.targetDistance = 6.2;
    this.autoOrbit = !this.reducedMotion;
    this.orbitPauseTimer = 0.0;

    // Input drag tracking.
    this._dragging = false;
    this._lastX = 0;
    this._lastY = 0;
    this._pointers = new Map();
    this._lastPinchDist = 0;

    // Framebuffer size tracking.
    this.width = 1;
    this.height = 1;
    this.bloomW = 1;
    this.bloomH = 1;

    // Safe unobstructed viewport insets (CSS px) for Story/mobile framing.
    this.safeTopPx = 0;
    this.safeBottomPx = 0;
    this.lastViewProj = new Float32Array(16);

    // Visual aesthetic morph: 0.0 = sculpted Brain hemispheres, 1.0 = 4-layer AI MLP.
    this.domainMix = 0.0;
    this.targetDomainMix = 0.0;
    this._lastSentLayoutMix = -1.0;

    // Preallocated GC-free buffers for true layer-by-layer MLP propagation (Buffer -> L1 -> L2 -> L3 -> L4).
    this._mlpNeuronBuf = new Float32Array(128 * 8);
    this._mlpLineBuf = new Float32Array(2048 * 14);
    this._mlpPulseBuf = new Float32Array(512 * 8);
    this._mlpPrevBufFlash = new Float32Array(64);
    this._mlpNodeFlash = new Float32Array(64);
    this._mlpNodeHue = new Float32Array(64).fill(3);
    this._mlpPackets = [];
    this._mlpPrevMode = -1;
    this._mlpEvalCooldown = 0;
    this._mlpEdges = [];
    for (let n = 0; n < 16; n++) {
      this._mlpEdges.push([64 + n, 80 + ((n + 1) & 15)]);
      this._mlpEdges.push([64 + n, 80 + ((n + 5) & 15)]);
      this._mlpEdges.push([80 + n, 96 + ((n + 2) & 15)]);
      this._mlpEdges.push([80 + n, 96 + ((n + 6) & 15)]);
      this._mlpEdges.push([96 + n, 112 + ((n + 3) & 15)]);
      this._mlpEdges.push([96 + n, 112 + ((n + 7) & 15)]);
    }

    // Preallocated GC-free hover linking overlay buffers (2D maze tile -> 3D neuron + target cortex/MLP tether).
    this.hoveredCell = -1;
    this._hoverNeuronBuf = new Float32Array(128 * 8);
    this._hoverLineBuf = new Float32Array(2048 * 14);

    // Check HDR float color buffer extension (optional; graceful RGBA8 fallback).
    this.hasFloatFbo = Boolean(gl.getExtension('EXT_color_buffer_float'));

    this._initPrograms();
    this._initGeometry();
    this._initFbos();
    this._bindCameraInput();
    this.resize();
  }

  setHoveredCell(cell) {
    this.hoveredCell = (Number.isInteger(cell) && cell >= 0 && cell < 64) ? cell : -1;
  }

  setDomain(isMl, instant = false) {
    this.targetDomainMix = isMl ? 1.0 : 0.0;
    if (instant || this.reducedMotion) {
      this.domainMix = this.targetDomainMix;
    }
    if (!isMl) {
      this._mlpPackets.length = 0;
      this._mlpNodeFlash.fill(0);
    }
  }

  _buildMlpFrame(sim, wasmMemory, neuronView, synView, synVertCount, pulseView, pulseCount, dt) {
    const buffer = wasmMemory.buffer;
    const telem = new Float32Array(buffer, sim.telemetry_ptr(), sim.telemetry_len());
    const ltStrength = telem[1];
    const mode = Math.round(telem[10]);
    const noisy = telem[11] > 0.5;

    // Decay Base Model layer node flashes smoothly.
    for (let j = 0; j < 64; j++) {
      this._mlpNodeFlash[j] = Math.max(0.0, this._mlpNodeFlash[j] - dt * 2.6);
    }

    const spawnPacket = (from, to, stage, hue) => {
      if (this._mlpPackets.length < 96) {
        this._mlpPackets.push({ from, to, stage, t: 0.0, hue, speed: 7.5 });
      }
    };

    // Trigger layer-by-layer cascade from real WASM Replay Buffer spikes or Recall eval wave.
    if (mode !== MODE_RECALL) {
      for (let c = 0; c < 64; c++) {
        const bf = neuronView[c * 8 + 4];
        if (bf > 0.62 && this._mlpPrevBufFlash[c] <= 0.62 && mode === MODE_DEEP_SLEEP) {
          spawnPacket(c, bufToL1(c), 0, 1);
        }
        this._mlpPrevBufFlash[c] = bf;
      }
    } else {
      this._mlpEvalCooldown -= dt;
      if (this._mlpPrevMode !== MODE_RECALL || this._mlpEvalCooldown <= 0) {
        this._mlpEvalCooldown = 1.35;
        if (ltStrength > 0.30) {
          const inputs = [65, 70, 76, 79];
          for (const inp of inputs) {
            const j = inp - 64;
            this._mlpNodeFlash[j] = 1.0;
            this._mlpNodeHue[j] = 3;
            const n = j & 15;
            spawnPacket(inp, 80 + ((n + 1) & 15), 1, 3);
            spawnPacket(inp, 80 + ((n + 5) & 15), 1, 3);
          }
        } else {
          // Untrained eval: single input enters L1 and stalls (no fake diagonal firing inside L1).
          const j = 69 - 64;
          this._mlpNodeFlash[j] = 1.0;
          this._mlpNodeHue[j] = 4;
        }
      }
    }
    this._mlpPrevMode = mode;

    // Advance active packets strictly one adjacent layer at a time (0: Buf->L1, 1: L1->L2, 2: L2->L3, 3: L3->L4).
    const nextPackets = [];
    for (let i = 0; i < this._mlpPackets.length; i++) {
      const p = this._mlpPackets[i];
      p.t += dt * p.speed;
      if (noisy && mode === MODE_DEEP_SLEEP && p.t > 0.45 && ((p.from * 17 + p.stage * 31) & 3) === 0) {
        const j = p.to - 64;
        if (j >= 0 && j < 64) {
          this._mlpNodeFlash[j] = 1.0;
          this._mlpNodeHue[j] = 4; // Crimson disruption flash
        }
        continue;
      }
      if (p.t >= 1.0) {
        const j = p.to - 64;
        if (j >= 0 && j < 64) {
          this._mlpNodeFlash[j] = 1.0;
          this._mlpNodeHue[j] = p.stage === 0 ? 1 : 3;
          if (p.stage < 3 && (mode === MODE_DEEP_SLEEP || (mode === MODE_RECALL && ltStrength > 0.30))) {
            const n = j & 15;
            const nextBase = 64 + (p.stage + 1) * 16;
            const o1 = p.stage === 0 ? 1 : p.stage === 1 ? 2 : 3;
            const o2 = p.stage === 0 ? 5 : p.stage === 1 ? 6 : 7;
            spawnPacket(p.to, nextBase + ((n + o1) & 15), p.stage + 1, 3);
            if (p.stage === 1 || mode === MODE_RECALL) {
              spawnPacket(p.to, nextBase + ((n + o2) & 15), p.stage + 1, 3);
            }
          }
        }
      } else {
        nextPackets.push(p);
      }
    }
    this._mlpPackets = nextPackets;

    // 1. Pack neuron buffer (keep Replay Buffer intact; drive L1..L4 flashes from cascade).
    const nBuf = this._mlpNeuronBuf;
    nBuf.set(neuronView.subarray(0, 128 * 8));
    // Show Wake overload clutter as tinted crimson buffer slots instead of illegal lateral wires.
    if (mode === MODE_WAKE && telem[4] > 15) {
      const targetClutter = Math.min(64, Math.round((telem[4] / 100) * 32));
      let tinted = 0;
      for (let i = 0; i < 64 && tinted < targetClutter; i++) {
        const c = (i * 29 + 7) & 63;
        const off = c * 8;
        if (nBuf[off + 4] < 0.25) {
          nBuf[off + 4] = 0.36;
          nBuf[off + 6] = 4; // Crimson clutter tint
          tinted++;
        }
      }
    }
    for (let j = 0; j < 64; j++) {
      const off = (64 + j) * 8;
      const fl = this._mlpNodeFlash[j];
      nBuf[off + 4] = fl;
      nBuf[off + 6] = this._mlpNodeHue[j];
      nBuf[off + 7] = 0.050 * (1.0 + 1.25 * fl);
    }

    // 2. Pack line buffer: ONLY Buffer->L1 distillation links + adjacent-layer MLP edges (zero lateral/skip lines).
    const lBuf = this._mlpLineBuf;
    let lv = 0;
    const maxLineVerts = 2048 * 2;
    const pushSeg = (i0, i1, rgb, a0, a1) => {
      if (lv + 2 > maxLineVerts) return;
      const b0 = i0 * 8;
      const b1 = i1 * 8;
      const o0 = lv * 7;
      lBuf[o0] = nBuf[b0]; lBuf[o0 + 1] = nBuf[b0 + 1]; lBuf[o0 + 2] = nBuf[b0 + 2];
      lBuf[o0 + 3] = rgb[0] * 0.85; lBuf[o0 + 4] = rgb[1] * 0.85; lBuf[o0 + 5] = rgb[2] * 0.85;
      lBuf[o0 + 6] = a0;
      const o1 = (lv + 1) * 7;
      lBuf[o1] = nBuf[b1]; lBuf[o1 + 1] = nBuf[b1 + 1]; lBuf[o1 + 2] = nBuf[b1 + 2];
      lBuf[o1 + 3] = rgb[0] * 1.15; lBuf[o1 + 4] = rgb[1] * 1.15; lBuf[o1 + 5] = rgb[2] * 1.15;
      lBuf[o1 + 6] = a1;
      lv += 2;
    };

    // Active Buffer -> L1 violet distillation links.
    const violet = MLP_HUE_RGB[1];
    const gold = MLP_HUE_RGB[3];
    const crimson = MLP_HUE_RGB[4];
    for (let i = 0; i < this._mlpPackets.length; i++) {
      const p = this._mlpPackets[i];
      if (p.stage === 0) {
        pushSeg(p.from, p.to, noisy ? crimson : violet, 0.35, 0.85);
      }
    }
    // Deterministic adjacent-layer golden MLP weights (L1->L2, L2->L3, L3->L4).
    const baseAlpha = 0.04 + 0.38 * ltStrength;
    for (let e = 0; e < this._mlpEdges.length; e++) {
      const [pre, post] = this._mlpEdges[e];
      const fl = Math.max(this._mlpNodeFlash[pre - 64], this._mlpNodeFlash[post - 64]);
      const a = Math.min(1.0, baseAlpha + 0.65 * fl);
      pushSeg(pre, post, gold, a * 0.72, a);
    }

    // 3. Pack pulse buffer: ONLY active left-to-right layer-by-layer MLP packets (no intra-buffer pulses).
    const pBuf = this._mlpPulseBuf;
    let pc = 0;
    for (let i = 0; i < this._mlpPackets.length && pc < 512; i++) {
      const p = this._mlpPackets[i];
      const b0 = p.from * 8;
      const b1 = p.to * 8;
      const t = Math.min(1.0, Math.max(0.0, p.t));
      const rgb = MLP_HUE_RGB[noisy && mode === MODE_DEEP_SLEEP && p.stage === 0 ? 4 : p.hue];
      const off = pc * 8;
      pBuf[off] = nBuf[b0] + (nBuf[b1] - nBuf[b0]) * t;
      pBuf[off + 1] = nBuf[b0 + 1] + (nBuf[b1 + 1] - nBuf[b0 + 1]) * t;
      pBuf[off + 2] = nBuf[b0 + 2] + (nBuf[b1 + 2] - nBuf[b0 + 2]) * t;
      pBuf[off + 3] = rgb[0] * 1.3;
      pBuf[off + 4] = rgb[1] * 1.3;
      pBuf[off + 5] = rgb[2] * 1.3;
      pBuf[off + 6] = 0.082;
      pBuf[off + 7] = 0.94;
      pc++;
    }

    return {
      neuronView: nBuf,
      synView: lBuf.subarray(0, lv * 7),
      synVertCount: lv,
      pulseView: pBuf.subarray(0, pc * 8),
      pulseCount: pc,
    };
  }

  _initPrograms() {
    const gl = this.gl;
    this.progWire = createProgram(gl, WIRE_VS, WIRE_FS);
    this.locWire = {
      uViewProj: gl.getUniformLocation(this.progWire, 'uViewProj'),
      uColor: gl.getUniformLocation(this.progWire, 'uColor'),
    };

    this.progLine = createProgram(gl, LINE_VS, LINE_FS);
    this.locLine = {
      uViewProj: gl.getUniformLocation(this.progLine, 'uViewProj'),
    };

    this.progNeuron = createProgram(gl, NEURON_VS, NEURON_FS);
    this.locNeuron = {
      uViewProj: gl.getUniformLocation(this.progNeuron, 'uViewProj'),
      uCamPos: gl.getUniformLocation(this.progNeuron, 'uCamPos'),
      uDomainMix: gl.getUniformLocation(this.progNeuron, 'uDomainMix'),
    };

    this.progPulse = createProgram(gl, PULSE_VS, PULSE_FS);
    this.locPulse = {
      uViewProj: gl.getUniformLocation(this.progPulse, 'uViewProj'),
      uCamRight: gl.getUniformLocation(this.progPulse, 'uCamRight'),
      uCamUp: gl.getUniformLocation(this.progPulse, 'uCamUp'),
      uDomainMix: gl.getUniformLocation(this.progPulse, 'uDomainMix'),
    };

    this.progBlur = createProgram(gl, FULLSCREEN_VS, BLUR_FS);
    this.locBlur = {
      uTex: gl.getUniformLocation(this.progBlur, 'uTex'),
      uDir: gl.getUniformLocation(this.progBlur, 'uDir'),
      uExtract: gl.getUniformLocation(this.progBlur, 'uExtract'),
    };

    this.progComp = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);
    this.locComp = {
      uScene: gl.getUniformLocation(this.progComp, 'uScene'),
      uBloom: gl.getUniformLocation(this.progComp, 'uBloom'),
      uBloomStrength: gl.getUniformLocation(this.progComp, 'uBloomStrength'),
      uDomainMix: gl.getUniformLocation(this.progComp, 'uDomainMix'),
    };
  }

  _initGeometry() {
    const gl = this.gl;

    // 1. Sculpted brain wireframes (inner hippocampus arch & outer two-hemisphere cortex).
    const innerLines = buildWireSphereLines(1.15, 5, 8, 64, false);
    this.innerWireCount = innerLines.length / 3;
    this.vaoInnerWire = gl.createVertexArray();
    gl.bindVertexArray(this.vaoInnerWire);
    const vboInner = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboInner);
    gl.bufferData(gl.ARRAY_BUFFER, innerLines, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const outerLines = buildWireSphereLines(2.35, 5, 8, 64, true);
    this.outerWireCount = outerLines.length / 3;
    this.vaoOuterWire = gl.createVertexArray();
    gl.bindVertexArray(this.vaoOuterWire);
    const vboOuter = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboOuter);
    gl.bufferData(gl.ARRAY_BUFFER, outerLines, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    // 1b. Left 8x8 Replay Buffer + 4 vertical 4x4 Base Model layers + horizontal bus rails.
    const tensor = buildNeuralNetLines();
    const makeStaticLineVao = (arr) => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      const vbo = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.bufferData(gl.ARRAY_BUFFER, arr, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      return { vao, count: arr.length / 3 };
    };
    this.tensorLow = makeStaticLineVao(tensor.lower);
    this.tensorHigh = makeStaticLineVao(tensor.upper);
    this.tensorPillars = makeStaticLineVao(tensor.pillars);

    // 2. Dynamic synapse line buffer (MAX_SYNAPSES=2048 * 2 verts * 7 floats).
    this.maxSynapseFloats = 2048 * 14;
    this.vaoLines = gl.createVertexArray();
    gl.bindVertexArray(this.vaoLines);
    this.vboLines = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboLines);
    gl.bufferData(gl.ARRAY_BUFFER, this.maxSynapseFloats * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 28, 12);

    // 3. Instanced icosphere neurons (128 * 8 floats).
    const ico = buildIcosphere(2);
    this.icoIndexCount = ico.indices.length;
    this.vaoNeuron = gl.createVertexArray();
    gl.bindVertexArray(this.vaoNeuron);

    const vboIco = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboIco);
    gl.bufferData(gl.ARRAY_BUFFER, ico.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const eboIco = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, eboIco);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ico.indices, gl.STATIC_DRAW);

    this.vboNeuronInst = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboNeuronInst);
    gl.bufferData(gl.ARRAY_BUFFER, 128 * 8 * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 32, 16);
    gl.vertexAttribDivisor(2, 1);

    // 4. Instanced pulse billboards (MAX_PULSES=512 * 8 floats).
    this.maxPulseFloats = 512 * 8;
    const quadVerts = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
    this.vaoPulse = gl.createVertexArray();
    gl.bindVertexArray(this.vaoPulse);

    const vboQuad = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboQuad);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    this.vboPulseInst = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPulseInst);
    gl.bufferData(gl.ARRAY_BUFFER, this.maxPulseFloats * 4, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 4, gl.FLOAT, false, 32, 0);
    gl.vertexAttribDivisor(1, 1);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 4, gl.FLOAT, false, 32, 16);
    gl.vertexAttribDivisor(2, 1);

    // 5. Fullscreen quad for bloom & composite passes.
    this.vaoQuad = gl.createVertexArray();
    gl.bindVertexArray(this.vaoQuad);
    const vboFs = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboFs);
    gl.bufferData(gl.ARRAY_BUFFER, quadVerts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
  }

  _createColorTarget(w, h, tryFloat) {
    const gl = this.gl;
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

    const internalFmt = tryFloat ? gl.RGBA16F : gl.RGBA8;
    const type = tryFloat ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE;
    gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, w, h, 0, gl.RGBA, type, null);
    return tex;
  }

  _initFbos() {
    this.sceneFbo = null;
    this.sceneTex = null;
    this.sceneDepth = null;
    this.bloomFboA = null;
    this.bloomTexA = null;
    this.bloomFboB = null;
    this.bloomTexB = null;
    this.activeFloatFbo = false;
  }

  _rebuildFbos(w, h) {
    const gl = this.gl;
    const del = () => {
      if (this.sceneFbo) gl.deleteFramebuffer(this.sceneFbo);
      if (this.sceneTex) gl.deleteTexture(this.sceneTex);
      if (this.sceneDepth) gl.deleteRenderbuffer(this.sceneDepth);
      if (this.bloomFboA) gl.deleteFramebuffer(this.bloomFboA);
      if (this.bloomTexA) gl.deleteTexture(this.bloomTexA);
      if (this.bloomFboB) gl.deleteFramebuffer(this.bloomFboB);
      if (this.bloomTexB) gl.deleteTexture(this.bloomTexB);
    };
    del();

    this.bloomW = Math.max(1, Math.floor(w * 0.5));
    this.bloomH = Math.max(1, Math.floor(h * 0.5));

    const attemptBuild = (useFloat) => {
      this.sceneTex = this._createColorTarget(w, h, useFloat);
      this.sceneDepth = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, this.sceneDepth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);

      this.sceneFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.sceneTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.sceneDepth);
      const okScene = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

      this.bloomTexA = this._createColorTarget(this.bloomW, this.bloomH, useFloat);
      this.bloomFboA = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFboA);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.bloomTexA, 0);
      const okA = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

      this.bloomTexB = this._createColorTarget(this.bloomW, this.bloomH, useFloat);
      this.bloomFboB = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFboB);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.bloomTexB, 0);
      const okB = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      return okScene && okA && okB;
    };

    if (this.hasFloatFbo && attemptBuild(true)) {
      this.activeFloatFbo = true;
    } else {
      del();
      attemptBuild(false);
      this.activeFloatFbo = false;
    }
  }

  _bindCameraInput() {
    const el = this.canvas;
    el.addEventListener('pointerdown', (e) => {
      el.setPointerCapture(e.pointerId);
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this._pointers.size === 1) {
        this._dragging = true;
        this._lastX = e.clientX;
        this._lastY = e.clientY;
        this.orbitPauseTimer = 2.5;
      } else if (this._pointers.size === 2) {
        const pts = [...this._pointers.values()];
        this._lastPinchDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      }
    });

    el.addEventListener('pointermove', (e) => {
      if (!this._pointers.has(e.pointerId)) return;
      this._pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      if (this._pointers.size === 2) {
        const pts = [...this._pointers.values()];
        const d = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
        if (this._lastPinchDist > 0) {
          this.targetDistance = Math.min(9.6, Math.max(3.6, this.targetDistance - (d - this._lastPinchDist) * 0.015));
        }
        this._lastPinchDist = d;
        this.orbitPauseTimer = 2.5;
        return;
      }
      if (!this._dragging) return;
      const dx = e.clientX - this._lastX;
      const dy = e.clientY - this._lastY;
      this._lastX = e.clientX;
      this._lastY = e.clientY;
      this.yaw -= dx * 0.007;
      this.pitch = Math.min(1.25, Math.max(-1.25, this.pitch + dy * 0.007));
      this.orbitPauseTimer = 2.5;
    });

    const endPtr = (e) => {
      this._pointers.delete(e.pointerId);
      if (this._pointers.size < 2) this._lastPinchDist = 0;
      if (this._pointers.size === 0) this._dragging = false;
    };
    el.addEventListener('pointerup', endPtr);
    el.addEventListener('pointercancel', endPtr);

    el.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.targetDistance = Math.min(9.6, Math.max(3.6, this.targetDistance + e.deltaY * 0.004));
      this.orbitPauseTimer = 2.5;
    }, { passive: false });
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (w !== this.width || h !== this.height || !this.sceneFbo) {
      this.width = w;
      this.height = h;
      this.canvas.width = w;
      this.canvas.height = h;
      this._rebuildFbos(w, h);
    }
  }

  setSafeInsets(topPx, bottomPx) {
    this.safeTopPx = Math.max(0, topPx || 0);
    this.safeBottomPx = Math.max(0, bottomPx || 0);
  }

  render(sim, wasmMemory, frameDtSec) {
    const gl = this.gl;
    const dt = Math.min(0.05, Math.max(0.001, frameDtSec));

    if (this.orbitPauseTimer > 0) {
      this.orbitPauseTimer = Math.max(0, this.orbitPauseTimer - dt);
    } else if (this.autoOrbit) {
      this.yaw += 0.14 * dt;
    }
    this.distance += (this.targetDistance - this.distance) * Math.min(1.0, dt * 8.0);

    // Frame the full outer golden shell inside the unobstructed region between
    // the top header and the bottom Story card / mobile controls.
    const cssW = Math.max(1, this.canvas.clientWidth || this.width);
    const cssH = Math.max(1, this.canvas.clientHeight || this.height);
    const aspect = cssW / cssH;
    const topPx = Math.min(this.safeTopPx, cssH * 0.42);
    const bottomPx = Math.min(this.safeBottomPx, cssH * 0.56);
    const visibleH = Math.max(cssH * 0.24, cssH - topPx - bottomPx);
    const visibleCenterY = topPx + visibleH * 0.5;
    const ndcOffsetY = 1.0 - (2.0 * visibleCenterY) / cssH;

    const fovRad = (46 * Math.PI) / 180;
    const tanHalfY = Math.tan(fovRad * 0.5);
    const spherePadRadius = 2.72;
    const tanHalfSafeY = tanHalfY * Math.max(0.24, visibleH / cssH);
    const sinHalfSafeY = tanHalfSafeY / Math.hypot(1.0, tanHalfSafeY);
    const tanHalfW = tanHalfY * Math.max(0.35, aspect);
    const sinHalfW = tanHalfW / Math.hypot(1.0, tanHalfW);
    const minFitDist = Math.max(spherePadRadius / sinHalfSafeY, spherePadRadius / sinHalfW);
    const autoScale = Math.max(1.0, minFitDist / 6.2);
    const dist = this.distance * autoScale;

    const cp = Math.cos(this.pitch);
    const camPos = [
      Math.sin(this.yaw) * cp * dist,
      Math.sin(this.pitch) * dist,
      Math.cos(this.yaw) * cp * dist,
    ];
    const target = [0, 0, 0];
    const up = [0, 1, 0];
    const view = mat4LookAt(camPos, target, up);
    const proj = mat4Perspective(fovRad, aspect, 0.2, 40.0);
    // Oblique lens shift moves (0,0,0) vertically into the open safe zone
    // without tilting the camera or distorting spherical symmetry.
    proj[9] = -ndcOffsetY;

    // viewProj = proj * view (column-major).
    const vp = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        vp[c * 4 + r] =
          proj[0 * 4 + r] * view[c * 4 + 0] +
          proj[1 * 4 + r] * view[c * 4 + 1] +
          proj[2 * 4 + r] * view[c * 4 + 2] +
          proj[3 * 4 + r] * view[c * 4 + 3];
      }
    }
    this.lastViewProj.set(vp);

    const camRight = [view[0], view[4], view[8]];
    const camUp = [view[1], view[5], view[9]];

    // Smoothly morph visual topology between Neuroscience spheres (0.0) and AI tensor stack (1.0).
    if (this.domainMix !== this.targetDomainMix) {
      const diff = this.targetDomainMix - this.domainMix;
      const step = Math.min(1.0, dt * 6.0);
      this.domainMix = Math.abs(diff) < 0.002 ? this.targetDomainMix : this.domainMix + diff * step;
    }
    if (Math.abs(this.domainMix - this._lastSentLayoutMix) > 0.0005) {
      sim.set_layout_mix(this.domainMix);
      this._lastSentLayoutMix = this.domainMix;
    }
    const mixVal = this.domainMix;
    const neuroAlpha = 1.0 - mixVal;
    const aiAlpha = mixVal;

    // Zero-copy Float32Array views directly into WASM linear memory.
    const buffer = wasmMemory.buffer;
    const neuronCount = sim.neuron_count();
    let neuronView = new Float32Array(buffer, sim.neuron_instance_ptr(), neuronCount * 8);

    let synVertCount = sim.synapse_vertex_count();
    let synView = new Float32Array(buffer, sim.synapse_line_ptr(), synVertCount * 7);

    let pulseCount = sim.pulse_count();
    let pulseView = new Float32Array(buffer, sim.pulse_instance_ptr(), pulseCount * 8);

    if (mixVal > 0.55) {
      const mlp = this._buildMlpFrame(sim, wasmMemory, neuronView, synView, synVertCount, pulseView, pulseCount, dt);
      neuronView = mlp.neuronView;
      synView = mlp.synView;
      synVertCount = mlp.synVertCount;
      pulseView = mlp.pulseView;
      pulseCount = mlp.pulseCount;
    }

    // Hover linking overlay: highlight hovered 2D tile's cyan cell + paired cortex/L1 target + tether beam.
    if (this.hoveredCell >= 0) {
      const c = this.hoveredCell;
      const target = mixVal > 0.55 ? bufToL1(c) : (64 + c);
      let nBuf = neuronView;
      if (mixVal <= 0.55) {
        this._hoverNeuronBuf.set(neuronView.subarray(0, 128 * 8));
        nBuf = this._hoverNeuronBuf;
      }
      const cOff = c * 8;
      const tOff = target * 8;
      nBuf[cOff + 4] = 1.0;
      nBuf[cOff + 6] = 0; // Cyan
      nBuf[cOff + 7] = Math.max(nBuf[cOff + 7], 0.115);
      nBuf[tOff + 4] = 1.0;
      nBuf[tOff + 6] = 3; // Gold
      nBuf[tOff + 7] = Math.max(nBuf[tOff + 7], 0.115);
      neuronView = nBuf;

      const copyVerts = Math.min(synVertCount, 4094);
      const lBuf = this._hoverLineBuf;
      if (copyVerts > 0) {
        lBuf.set(synView.subarray(0, copyVerts * 7), 0);
      }
      const o0 = copyVerts * 7;
      lBuf[o0] = nBuf[cOff]; lBuf[o0 + 1] = nBuf[cOff + 1]; lBuf[o0 + 2] = nBuf[cOff + 2];
      lBuf[o0 + 3] = 0.22; lBuf[o0 + 4] = 0.88; lBuf[o0 + 5] = 1.0; lBuf[o0 + 6] = 1.0;
      const o1 = (copyVerts + 1) * 7;
      lBuf[o1] = nBuf[tOff]; lBuf[o1 + 1] = nBuf[tOff + 1]; lBuf[o1 + 2] = nBuf[tOff + 2];
      lBuf[o1 + 3] = 1.0; lBuf[o1 + 4] = 0.82; lBuf[o1 + 5] = 0.22; lBuf[o1 + 6] = 1.0;
      synVertCount = copyVerts + 2;
      synView = lBuf.subarray(0, synVertCount * 7);
    }

    const isRecall = sim.mode() === MODE_RECALL;

    // --- Pass 0: Render scene into offscreen FBO ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneFbo);
    gl.viewport(0, 0, this.width, this.height);
    gl.clearColor(0.0, 0.0, 0.0, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);

    // Guide cages: concentric geodesic spheres (Neuro) <-> 8x8 tensor planes (AI/ML).
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(this.progWire);
    gl.uniformMatrix4fv(this.locWire.uViewProj, false, vp);

    if (neuroAlpha > 0.01) {
      gl.bindVertexArray(this.vaoInnerWire);
      gl.uniform4f(this.locWire.uColor, 0.22, 0.74, 0.97, (isRecall ? 0.04 : 0.14) * neuroAlpha);
      gl.drawArrays(gl.LINES, 0, this.innerWireCount);

      gl.bindVertexArray(this.vaoOuterWire);
      gl.uniform4f(this.locWire.uColor, 0.98, 0.75, 0.14, (isRecall ? 0.16 : 0.10) * neuroAlpha);
      gl.drawArrays(gl.LINES, 0, this.outerWireCount);
    }

    if (aiAlpha > 0.01) {
      gl.bindVertexArray(this.tensorLow.vao);
      gl.uniform4f(this.locWire.uColor, 0.22, 0.78, 0.98, (isRecall ? 0.08 : 0.20) * aiAlpha);
      gl.drawArrays(gl.LINES, 0, this.tensorLow.count);

      gl.bindVertexArray(this.tensorHigh.vao);
      gl.uniform4f(this.locWire.uColor, 0.98, 0.75, 0.14, (isRecall ? 0.22 : 0.18) * aiAlpha);
      gl.drawArrays(gl.LINES, 0, this.tensorHigh.count);

      gl.bindVertexArray(this.tensorPillars.vao);
      gl.uniform4f(this.locWire.uColor, 0.75, 0.52, 0.99, (isRecall ? 0.10 : 0.24) * aiAlpha);
      gl.drawArrays(gl.LINES, 0, this.tensorPillars.count);
    }

    // Dynamic synapses / tensor buses (additive-alpha glow lines).
    if (synVertCount > 0) {
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.useProgram(this.progLine);
      gl.uniformMatrix4fv(this.locLine.uViewProj, false, vp);
      gl.bindVertexArray(this.vaoLines);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboLines);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, synView);
      gl.drawArrays(gl.LINES, 0, synVertCount);
    }

    // Instanced nodes: organic icospheres (Neuro) <-> beveled compute voxels (AI/ML).
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.useProgram(this.progNeuron);
    gl.uniformMatrix4fv(this.locNeuron.uViewProj, false, vp);
    gl.uniform3fv(this.locNeuron.uCamPos, camPos);
    gl.uniform1f(this.locNeuron.uDomainMix, mixVal);
    gl.bindVertexArray(this.vaoNeuron);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vboNeuronInst);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, neuronView);
    gl.drawElementsInstanced(gl.TRIANGLES, this.icoIndexCount, gl.UNSIGNED_SHORT, 0, neuronCount);

    // Instanced pulses: glowing spike orbs (Neuro) <-> diamond data packets (AI/ML).
    if (pulseCount > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE);
      gl.depthMask(false);
      gl.useProgram(this.progPulse);
      gl.uniformMatrix4fv(this.locPulse.uViewProj, false, vp);
      gl.uniform3fv(this.locPulse.uCamRight, camRight);
      gl.uniform3fv(this.locPulse.uCamUp, camUp);
      gl.uniform1f(this.locPulse.uDomainMix, mixVal);
      gl.bindVertexArray(this.vaoPulse);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vboPulseInst);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, pulseView);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, pulseCount);
      gl.depthMask(true);
    }

    // --- Pass 1: Bright extraction + Horizontal Gaussian Blur ---
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.vaoQuad);

    gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFboA);
    gl.viewport(0, 0, this.bloomW, this.bloomH);
    gl.useProgram(this.progBlur);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.uniform1i(this.locBlur.uTex, 0);
    gl.uniform2f(this.locBlur.uDir, 1.35 / this.bloomW, 0.0);
    gl.uniform1f(this.locBlur.uExtract, 1.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // --- Pass 2: Vertical Gaussian Blur ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.bloomFboB);
    gl.bindTexture(gl.TEXTURE_2D, this.bloomTexA);
    gl.uniform2f(this.locBlur.uDir, 0.0, 1.35 / this.bloomH);
    gl.uniform1f(this.locBlur.uExtract, 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // --- Composite Pass: Scene + Additive Bloom ---
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.width, this.height);
    gl.useProgram(this.progComp);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.sceneTex);
    gl.uniform1i(this.locComp.uScene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.bloomTexB);
    gl.uniform1i(this.locComp.uBloom, 1);
    gl.uniform1f(this.locComp.uBloomStrength, this.activeFloatFbo ? 0.92 : 0.78);
    gl.uniform1f(this.locComp.uDomainMix, mixVal);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindVertexArray(null);
  }
}
