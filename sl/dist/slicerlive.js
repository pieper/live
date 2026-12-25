// render/device.ts
async function initDevice() {
  const gpu = navigator.gpu;
  if (!gpu) throw new Error("WebGPU not available (need Chrome/Edge/Safari or Deno --unstable-webgpu)");
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("no WebGPU adapter");
  const want = ["float32-filterable", "timestamp-query", "shader-f16"].filter((f) => adapter.features.has(f));
  const lim = adapter.limits;
  const requiredLimits = {};
  const raise = (k) => {
    const v = lim[k];
    if (typeof v === "number") requiredLimits[k] = v;
  };
  raise("maxBufferSize");
  raise("maxStorageBufferBindingSize");
  raise("maxTextureDimension3D");
  const device = await adapter.requestDevice({ requiredFeatures: want, requiredLimits });
  return { adapter, device, features: new Set(want) };
}

// render/mat4.ts
function identity() {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}
function multiply(a, b) {
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      o[c * 4 + r] = s;
    }
  }
  return o;
}
function perspectiveZO(fovy, aspect, near, far) {
  const f = 1 / Math.tan(fovy / 2);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[11] = -1;
  m[10] = far / (near - far);
  m[14] = far * near / (near - far);
  return m;
}
function perspectiveZOTile(fovy, viewW, viewH, x, y, w, h2, near, far) {
  const t = near * Math.tan(fovy / 2), b = -t;
  const r = t * (viewW / viewH), l = -r;
  const l2 = l + (r - l) * x / viewW, r2 = l + (r - l) * (x + w) / viewW;
  const t2 = t - (t - b) * y / viewH, b2 = t - (t - b) * (y + h2) / viewH;
  const m = new Float32Array(16);
  m[0] = 2 * near / (r2 - l2);
  m[5] = 2 * near / (t2 - b2);
  m[8] = (r2 + l2) / (r2 - l2);
  m[9] = (t2 + b2) / (t2 - b2);
  m[10] = far / (near - far);
  m[11] = -1;
  m[14] = far * near / (near - far);
  return m;
}
function lookAt(eye, center, up) {
  let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
  let zl = Math.hypot(zx, zy, zz) || 1;
  zx /= zl;
  zy /= zl;
  zz /= zl;
  let xx = up[1] * zz - up[2] * zy, xy = up[2] * zx - up[0] * zz, xz = up[0] * zy - up[1] * zx;
  let xl = Math.hypot(xx, xy, xz) || 1;
  xx /= xl;
  xy /= xl;
  xz /= xl;
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  const m = new Float32Array(16);
  m[0] = xx;
  m[4] = xy;
  m[8] = xz;
  m[12] = -(xx * eye[0] + xy * eye[1] + xz * eye[2]);
  m[1] = yx;
  m[5] = yy;
  m[9] = yz;
  m[13] = -(yx * eye[0] + yy * eye[1] + yz * eye[2]);
  m[2] = zx;
  m[6] = zy;
  m[10] = zz;
  m[14] = -(zx * eye[0] + zy * eye[1] + zz * eye[2]);
  m[15] = 1;
  return m;
}
function invert(a) {
  const m = a;
  const b00 = m[0] * m[5] - m[1] * m[4], b01 = m[0] * m[6] - m[2] * m[4];
  const b02 = m[0] * m[7] - m[3] * m[4], b03 = m[1] * m[6] - m[2] * m[5];
  const b04 = m[1] * m[7] - m[3] * m[5], b05 = m[2] * m[7] - m[3] * m[6];
  const b06 = m[8] * m[13] - m[9] * m[12], b07 = m[8] * m[14] - m[10] * m[12];
  const b08 = m[8] * m[15] - m[11] * m[12], b09 = m[9] * m[14] - m[10] * m[13];
  const b10 = m[9] * m[15] - m[11] * m[13], b11 = m[10] * m[15] - m[11] * m[14];
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return identity();
  det = 1 / det;
  const o = new Float32Array(16);
  o[0] = (m[5] * b11 - m[6] * b10 + m[7] * b09) * det;
  o[1] = (m[2] * b10 - m[1] * b11 - m[3] * b09) * det;
  o[2] = (m[13] * b05 - m[14] * b04 + m[15] * b03) * det;
  o[3] = (m[10] * b04 - m[9] * b05 - m[11] * b03) * det;
  o[4] = (m[6] * b08 - m[4] * b11 - m[7] * b07) * det;
  o[5] = (m[0] * b11 - m[2] * b08 + m[3] * b07) * det;
  o[6] = (m[14] * b02 - m[12] * b05 - m[15] * b01) * det;
  o[7] = (m[8] * b05 - m[10] * b02 + m[11] * b01) * det;
  o[8] = (m[4] * b10 - m[5] * b08 + m[7] * b06) * det;
  o[9] = (m[1] * b08 - m[0] * b10 - m[3] * b06) * det;
  o[10] = (m[12] * b04 - m[13] * b02 + m[15] * b00) * det;
  o[11] = (m[9] * b02 - m[8] * b04 - m[11] * b00) * det;
  o[12] = (m[5] * b07 - m[4] * b09 - m[6] * b06) * det;
  o[13] = (m[0] * b09 - m[1] * b07 + m[2] * b06) * det;
  o[14] = (m[13] * b01 - m[12] * b03 - m[14] * b00) * det;
  o[15] = (m[8] * b03 - m[9] * b01 + m[10] * b00) * det;
  return o;
}
function patientToTexture(dims, spacing, center = [0, 0, 0]) {
  const m = new Float32Array(16);
  for (let a = 0; a < 3; a++) {
    const s = 1 / (spacing[a] * dims[a]);
    m[a * 4 + a] = s;
    m[12 + a] = 0.5 - center[a] * s;
  }
  m[15] = 1;
  return m;
}
function volumeAABB(dims, spacing, center = [0, 0, 0]) {
  const ext = [dims[0] * spacing[0] / 2, dims[1] * spacing[1] / 2, dims[2] * spacing[2] / 2];
  return [
    [center[0] - ext[0], center[1] - ext[1], center[2] - ext[2]],
    [center[0] + ext[0], center[1] + ext[1], center[2] + ext[2]]
  ];
}
function transpose4(m) {
  const o = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[c * 4 + r] = m[r * 4 + c];
  return o;
}
function patientToTextureFromIjkToRAS(ijkToRAS, dims) {
  return invert(texToRASFromIjkToRAS(ijkToRAS, dims));
}
function texToRASFromIjkToRAS(ijkToRAS, dims) {
  const M = transpose4(ijkToRAS);
  const A = new Float32Array(16);
  for (let a = 0; a < 3; a++) {
    A[a * 4 + a] = dims[a];
    A[12 + a] = -0.5;
  }
  A[15] = 1;
  return multiply(M, A);
}
function volumeAABBFromIjkToRAS(ijkToRAS, dims) {
  const t2r = texToRASFromIjkToRAS(ijkToRAS, dims);
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (let c = 0; c < 8; c++) {
    const u = c & 1, v = c >> 1 & 1, w = c >> 2 & 1;
    for (let r = 0; r < 3; r++) {
      const p = t2r[r] * u + t2r[4 + r] * v + t2r[8 + r] * w + t2r[12 + r];
      if (p < lo[r]) lo[r] = p;
      if (p > hi[r]) hi[r] = p;
    }
  }
  return [lo, hi];
}
function applyMat4(m, p) {
  const x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12];
  const y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
  const z = m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14];
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15] || 1;
  return [x / w, y / w, z / w];
}
function spacingFromIjkToRAS(ijkToRAS) {
  const col = (c) => Math.hypot(ijkToRAS[c], ijkToRAS[4 + c], ijkToRAS[8 + c]);
  return [col(0), col(1), col(2)];
}

// render/scene-renderer.ts
var DEFAULT_FORMAT = "rgba8unorm-srgb";
var SCENE_FLOATS = 16;
var CLIP_FLOATS = 36;
var MESH_WGSL = (
  /* wgsl */
  `
struct MU { view_proj : mat4x4<f32>, eye : vec4<f32>, color : vec4<f32> };
@group(0) @binding(0) var<uniform> mu : MU;
struct VO { @builtin(position) pos : vec4<f32>, @location(0) wp : vec3<f32> };
@vertex fn vs_mesh(@location(0) p : vec3<f32>) -> VO { var o : VO; o.pos = mu.view_proj * vec4<f32>(p, 1.0); o.wp = p; return o; }
struct FO { @location(0) col : vec4<f32>, @location(1) depth : vec4<f32> };
@fragment fn fs_mesh(i : VO) -> FO {
  let n = normalize(cross(dpdx(i.wp), dpdy(i.wp)));       // flat face normal (no normals on the wire)
  let l = normalize(mu.eye.xyz - i.wp);                   // headlight
  let lam = 0.25 + 0.75 * abs(dot(n, l));
  let a = mu.color.a;
  var o : FO;
  o.col = vec4<f32>(mu.color.rgb * lam * a, a);           // premultiplied
  o.depth = vec4<f32>(distance(mu.eye.xyz, i.wp), 0.0, 0.0, 1.0);
  return o;
}`
);
var SceneRenderer = class _SceneRenderer {
  // ── surface meshes (models): rasterised before each trace into colour+depth targets the march composites ──
  meshPipeline;
  gpuMeshes = [];
  meshTargetsBySize = /* @__PURE__ */ new Map();
  viewProj = new Float32Array(16);
  eyePos = [0, 0, 0];
  /** Replace the surface meshes (world/RAS float32 xyz + uint32 triangles, colour, opacity). */
  setMeshes(meshes) {
    for (const m of this.gpuMeshes) {
      m.vbuf.destroy();
      m.ibuf.destroy();
      m.ubuf.destroy();
    }
    this.gpuMeshes = meshes.filter((m) => m.indices.length >= 3).map((m) => {
      const vbuf = this.dev.createBuffer({ size: Math.ceil(m.positions.byteLength / 4) * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      this.dev.queue.writeBuffer(vbuf, 0, m.positions);
      const ibuf = this.dev.createBuffer({ size: Math.ceil(m.indices.byteLength / 4) * 4, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      this.dev.queue.writeBuffer(ibuf, 0, m.indices);
      const ubuf = this.dev.createBuffer({ size: 24 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      return { vbuf, ibuf, count: m.indices.length, ubuf, color: m.color, opacity: m.opacity };
    });
  }
  hasMeshes() {
    return this.gpuMeshes.length > 0;
  }
  ensureMeshPipeline() {
    if (this.meshPipeline) return;
    const mod = this.dev.createShaderModule({ code: MESH_WGSL });
    this.meshPipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: mod, entryPoint: "vs_mesh", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: { module: mod, entryPoint: "fs_mesh", targets: [{ format: "rgba16float" }, { format: "r32float" }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" }
    });
  }
  /** Colour/depth targets (+ the group-1 bind group of the trace pipeline) for a given trace size. */
  meshTargets(w, h2) {
    const key = w + "x" + h2;
    let t = this.meshTargetsBySize.get(key);
    if (!t) {
      if (this.meshTargetsBySize.size > 4) {
        for (const old of this.meshTargetsBySize.values()) {
          old.col.destroy();
          old.depth.destroy();
          old.z.destroy();
        }
        this.meshTargetsBySize.clear();
      }
      t = {
        w,
        h: h2,
        col: this.dev.createTexture({ size: [w, h2], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
        depth: this.dev.createTexture({ size: [w, h2], format: "r32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
        z: this.dev.createTexture({ size: [w, h2], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT })
      };
      this.meshTargetsBySize.set(key, t);
    }
    if (!t.bind) t.bind = this.dev.createBindGroup({ layout: this.pipeline.getBindGroupLayout(1), entries: [{ binding: 0, resource: t.col.createView() }, { binding: 1, resource: t.depth.createView() }] });
    return t;
  }
  /** Rasterise the meshes for this frame's trace size; returns the bind group the trace pass needs. */
  meshPass(enc, w, h2) {
    const t = this.meshTargets(w, h2);
    const pass = enc.beginRenderPass({
      colorAttachments: [
        { view: t.col.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
        { view: t.depth.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 1e30, g: 0, b: 0, a: 1 } }
      ],
      depthStencilAttachment: { view: t.z.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" }
    });
    if (this.gpuMeshes.length) {
      this.ensureMeshPipeline();
      pass.setPipeline(this.meshPipeline);
      for (const m of this.gpuMeshes) {
        const u = new Float32Array(24);
        u.set(this.viewProj, 0);
        u[16] = this.eyePos[0];
        u[17] = this.eyePos[1];
        u[18] = this.eyePos[2];
        u[19] = 1;
        u[20] = m.color[0];
        u[21] = m.color[1];
        u[22] = m.color[2];
        u[23] = m.opacity;
        this.dev.queue.writeBuffer(m.ubuf, 0, u);
        pass.setBindGroup(0, this.dev.createBindGroup({ layout: this.meshPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: m.ubuf } }] }));
        pass.setVertexBuffer(0, m.vbuf);
        pass.setIndexBuffer(m.ibuf, "uint32");
        pass.drawIndexed(m.count);
      }
    }
    pass.end();
    return t.bind;
  }
  dev;
  format;
  placed = [];
  pipeline;
  sampler;
  camBuf;
  matBuf;
  mat;
  bind;
  // PICK pass: a 1x1 ray-trace that reuses the field compositing to find the RAS point where
  // front-to-back opacity first crosses 50% (Slicer's 3D volume pick). Ghost handles excluded.
  pickPipeline;
  pickBind;
  pickOff = 0;
  // mat[] offset of the pick_cursor uniform (NDC)
  pickTarget;
  // 1x1 rgba32float (wp.xyz, hit)
  pickReadBuf;
  // PRODUCER→RECONSTRUCTOR seam (docs/UNIFIED-RENDERING-PLAN.md M1). The ray-march writes the
  // premultiplied composited sample into `traceTex` (rgba32float, lossless); `resolvePipeline`
  // composites it over the background into the output view. 1:1 for now (byte-identical); the
  // resolve pass is where spatial upsample + temporal accumulation (time-averaged AA) will live.
  resolvePipeline;
  resolveBind;
  resolveBgBuf;
  traceTex;
  traceView;
  traceW = 0;
  traceH = 0;
  // TEMPORAL ACCUMULATION (M2a, docs/UNIFIED-RENDERING-PLAN.md §3). When the view is still, each
  // frame jitters the CAMERA sub-pixel (Halton, via a clip-space translation of invVP — the shader
  // is untouched, so a non-jittered frame is byte-identical) and the Reconstructor folds it into a
  // running mean, converging to a supersampled, time-averaged-AA image. Ping-pong accum + running n.
  baseInvVP = new Float32Array(16);
  // last setCamera invVP (unjittered)
  focalPx = 1;
  // last setCamera focal (view→pixels); used to keep screen-space handles view-sized under low-res trace
  accumPipeline;
  // MRT: trace + prev-accum -> new-accum + presented view
  accumBind = [void 0, void 0];
  accumUniformBuf;
  // (bg.rgb, blend)
  accumTex = [void 0, void 0];
  accumView = [void 0, void 0];
  accumPing = 0;
  accumN = 0;
  lastAccumCam = new Float32Array(16);
  // camera (invVP) of the last accumulated frame
  lastAccumValid = false;
  // false forces a reset (after a rebuild / first frame)
  streamPipeline;
  // trace -> rgba8unorm, for compact sample readback (remote)
  streamBind;
  // its OWN bind group (auto-layout differs from this.pipeline's)
  // RESOLUTION-SCALED reconstruction (M2b): while interacting, trace at a fraction of the view
  // (BudgetController) and Catmull-Rom UPSAMPLE the low-res trace to the view — the client-superres
  // ported from the Python spike. A settled view renders native + accumulates instead.
  superresPipeline;
  superresBind;
  superresBuf;
  // (traceW, traceH, viewW, viewH)
  // The moving/upscale path traces into its OWN low-res target so it never resizes/destroys the
  // full-size traceTex the accumulation bind groups reference (that sharing caused destroyed-texture
  // submits + MRT attachment-size mismatches → 3D flicker/blank during interaction).
  lowTex;
  lowView;
  lowW = 0;
  lowH = 0;
  accumW = 0;
  accumH = 0;
  /** Emit a default AABB-distance skip for fields that don't supply their own bound.
   *
   *  OFF because it MEASURED AS A NET LOSS (render/test/profile-boxskip.ts, 448², M-series):
   *      MultiVolume +8.7%   Volume+Fiducials +7.3%   Segmentation +96.5%   SingleVolume -15.5%
   *  The appealing theory — "Panoramix sits +200mm R of CTACardio, so rays spend much of the
   *  scene box outside one volume" — is true but worthless: ImageField's out-of-box sample was
   *  ALREADY nearly free (it early-returns on the texture-bounds test), so there was no per-step
   *  cost to remove. Meanwhile every field pays a box distance + horizon bookkeeping at every
   *  step it is INSIDE its box, which is most of the march since the scene box is the union of
   *  the field boxes. Fields with their own cheap early-out are hurt worst — SegmentField
   *  (`v<=0.02||v>=0.98`) nearly doubles. The lone SingleVolume win survives warm-up but has no
   *  algorithmic explanation (the box IS the scene box there, so the bound is 0 at every sample)
   *  and is almost certainly a shader-compiler/occupancy artifact — not something to bank on.
   *
   *  Kept behind a flag rather than deleted so the negative result stays reproducible, and
   *  because it may behave differently on other GPUs (NVIDIA/AMD) — re-measure before enabling.
   *  The real win for dense volumes is an occupancy grid over air INSIDE the box, not the box. */
  static boxSkip = false;
  canTime;
  clipOff = 0;
  constructor(gpu, format = DEFAULT_FORMAT) {
    this.dev = gpu.device;
    this.format = format;
    this.canTime = gpu.features.has("timestamp-query");
    this.sampler = this.dev.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
    this.camBuf = this.dev.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.resolveBgBuf = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const rmod = this.dev.createShaderModule({ code: this.resolveWgsl() });
    this.resolvePipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: rmod, entryPoint: "vs_resolve" },
      fragment: { module: rmod, entryPoint: "fs_resolve", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
    this.accumUniformBuf = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const amod = this.dev.createShaderModule({ code: this.accumWgsl() });
    this.accumPipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: amod, entryPoint: "vs_resolve" },
      fragment: { module: amod, entryPoint: "fs_accum", targets: [{ format: "rgba32float" }, { format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
    this.superresBuf = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const smod = this.dev.createShaderModule({ code: this.superresWgsl() });
    this.superresPipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: smod, entryPoint: "vs_resolve" },
      fragment: { module: smod, entryPoint: "fs_superres", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
  }
  /** RECONSTRUCTOR (upsampling): Catmull-Rom (bicubic, 9 bilinear taps) reconstruction of the
   *  low-res premultiplied trace, composited over the background — the client-superres from the
   *  Python spike (435b28d), on WebGPU. Slight edge sharpening from the negative lobes; premultiplied
   *  so the alpha reconstructs correctly. Used only when the trace is smaller than the view. */
  superresWgsl() {
    return (
      /* wgsl */
      `
@group(0) @binding(0) var t_trace : texture_2d<f32>;
@group(0) @binding(1) var s_lin : sampler;
@group(0) @binding(2) var<uniform> u_sr : vec4<f32>;   // (traceW, traceH, viewW, viewH)
@group(0) @binding(3) var<uniform> u_bg : vec4<f32>;
fn srgb2physical(c : vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(lo, hi, c > vec3<f32>(0.04045));
}
// Catmull-Rom via 9 bilinear taps (Sigg/Hadwiger form).
fn cr(uv : vec2<f32>, texSize : vec2<f32>) -> vec4<f32> {
  let sp = uv * texSize;
  let tp1 = floor(sp - 0.5) + 0.5;
  let f = sp - tp1;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let off12 = w2 / w12;
  let inv = 1.0 / texSize;
  let p0 = (tp1 - 1.0) * inv;
  let p3 = (tp1 + 2.0) * inv;
  let p12 = (tp1 + off12) * inv;
  var r = vec4<f32>(0.0);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p0.x,  p0.y),  0.0) * (w0.x  * w0.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p12.x, p0.y),  0.0) * (w12.x * w0.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p3.x,  p0.y),  0.0) * (w3.x  * w0.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p0.x,  p12.y), 0.0) * (w0.x  * w12.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p12.x, p12.y), 0.0) * (w12.x * w12.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p3.x,  p12.y), 0.0) * (w3.x  * w12.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p0.x,  p3.y),  0.0) * (w0.x  * w3.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p12.x, p3.y),  0.0) * (w12.x * w3.y);
  r += textureSampleLevel(t_trace, s_lin, vec2<f32>(p3.x,  p3.y),  0.0) * (w3.x  * w3.y);
  return r;
}
struct RV { @builtin(position) position : vec4<f32> };
@vertex
fn vs_resolve(@builtin(vertex_index) vi : u32) -> RV {
  let x = select(-1.0, 3.0, vi == 1u);
  let y = select(-1.0, 3.0, vi == 2u);
  var o : RV; o.position = vec4<f32>(x, y, 0.0, 1.0); return o;
}
@fragment
fn fs_superres(v : RV) -> @location(0) vec4<f32> {
  let uv = v.position.xy / u_sr.zw;
  let s = cr(uv, u_sr.xy);
  let a = clamp(s.a, 0.0, 1.0);
  let bg = srgb2physical(u_bg.rgb);
  return vec4<f32>(mix(bg, s.rgb, a), 1.0);
}`
    );
  }
  /** Accumulating RECONSTRUCTOR: fold this frame's traced sample into the running mean (blend =
   *  1/n; blend=1 on reset → mean=this frame) and present it over the background. MRT so one pass
   *  updates the accumulation texture AND the swap-chain view. Frame N jitters the ray sub-pixel,
   *  so the mean over N frames is a supersampled, time-averaged-AA image (still camera). */
  accumWgsl() {
    return (
      /* wgsl */
      `
@group(0) @binding(0) var t_trace : texture_2d<f32>;
@group(0) @binding(1) var t_accum : texture_2d<f32>;
@group(0) @binding(2) var<uniform> u_ra : vec4<f32>;   // (bg.r, bg.g, bg.b, blend)
fn srgb2physical(c : vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(lo, hi, c > vec3<f32>(0.04045));
}
struct RV { @builtin(position) position : vec4<f32> };
@vertex
fn vs_resolve(@builtin(vertex_index) vi : u32) -> RV {
  let x = select(-1.0, 3.0, vi == 1u);
  let y = select(-1.0, 3.0, vi == 2u);
  var o : RV; o.position = vec4<f32>(x, y, 0.0, 1.0); return o;
}
struct FO { @location(0) accum : vec4<f32>, @location(1) present : vec4<f32> };
@fragment
fn fs_accum(v : RV) -> FO {
  let p = vec2<i32>(v.position.xy);
  let cur = textureLoad(t_trace, p, 0);
  let prev = textureLoad(t_accum, p, 0);
  let acc = mix(prev, cur, u_ra.w);        // blend=1 on reset -> acc = cur
  let bg = srgb2physical(u_ra.rgb);
  var o : FO;
  o.accum = acc;
  o.present = vec4<f32>(mix(bg, acc.rgb, acc.a), 1.0);
  return o;
}`
    );
  }
  /** RECONSTRUCTOR (M1: identity resolve). Composites the traced premultiplied sample over the
   *  background — the exact `mix(bg, rgb, a)` the fused fs_main used. `textureLoad` at integer
   *  coords is a 1:1 fetch (no filtering), so the output is byte-identical to the fused path.
   *  M2 replaces this with a spatial-upsample + temporal-accumulate resolve. */
  resolveWgsl() {
    return (
      /* wgsl */
      `
@group(0) @binding(0) var t_trace : texture_2d<f32>;
@group(0) @binding(1) var<uniform> u_bg : vec4<f32>;
fn srgb2physical(c : vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(lo, hi, c > vec3<f32>(0.04045));
}
struct RV { @builtin(position) position : vec4<f32> };
@vertex
fn vs_resolve(@builtin(vertex_index) vi : u32) -> RV {
  let x = select(-1.0, 3.0, vi == 1u);
  let y = select(-1.0, 3.0, vi == 2u);
  var o : RV; o.position = vec4<f32>(x, y, 0.0, 1.0); return o;
}
@fragment
fn fs_resolve(v : RV) -> @location(0) vec4<f32> {
  let s = textureLoad(t_trace, vec2<i32>(v.position.xy), 0);
  let bg = srgb2physical(u_bg.rgb);
  return vec4<f32>(mix(bg, s.rgb, s.a), 1.0);
}`
    );
  }
  /** (Re)allocate the trace target + resolve bind group when the view size changes. */
  ensureTrace(width, height) {
    if (this.traceTex && this.traceW === width && this.traceH === height) return;
    this.traceTex?.destroy();
    this.traceTex = this.dev.createTexture({
      size: [width, height],
      format: "rgba32float",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING
    });
    this.traceView = this.traceTex.createView();
    this.traceW = width;
    this.traceH = height;
    this.resolveBind = this.dev.createBindGroup({
      layout: this.resolvePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: this.traceView }, { binding: 1, resource: { buffer: this.resolveBgBuf } }]
    });
  }
  /** (Re)allocate the low-res trace target + superres bind group when the moving render size changes.
   *  Separate from traceTex so a moving frame never disturbs the accumulation textures. */
  ensureLow(width, height) {
    if (this.lowTex && this.lowW === width && this.lowH === height) return;
    this.lowTex?.destroy();
    this.lowTex = this.dev.createTexture({ size: [width, height], format: "rgba32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.lowView = this.lowTex.createView();
    this.lowW = width;
    this.lowH = height;
    this.superresBind = this.dev.createBindGroup({
      layout: this.superresPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: this.lowView },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: { buffer: this.superresBuf } },
        { binding: 3, resource: { buffer: this.resolveBgBuf } }
      ]
    });
  }
  /** Adaptive (moving-frame) render: trace at `renderW×renderH` and Catmull-Rom upsample to the
   *  `viewW×viewH` output. The caller MUST have set the camera size to renderW×renderH (so the
   *  low-res rays fill the same frustum). Single frame, no accumulation — use while interacting;
   *  switch to renderAccum when the view settles. */
  renderUpscaled(view, renderW, renderH, viewW, viewH) {
    this.ensureLow(renderW, renderH);
    this.flush();
    this.dev.queue.writeBuffer(this.camBuf, 72, new Float32Array([this.focalPx * (viewH / renderH)]));
    this.dev.queue.writeBuffer(this.superresBuf, 0, new Float32Array([renderW, renderH, viewW, viewH]));
    this.dev.queue.writeBuffer(this.resolveBgBuf, 0, this.mat.subarray(12, 16));
    const enc = this.dev.createCommandEncoder();
    const mb = this.meshPass(enc, renderW, renderH);
    const tp = enc.beginRenderPass({ colorAttachments: [{ view: this.lowView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    tp.setPipeline(this.pipeline);
    tp.setBindGroup(0, this.bind);
    tp.setBindGroup(1, mb);
    tp.draw(3);
    tp.end();
    const sp = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    sp.setPipeline(this.superresPipeline);
    sp.setBindGroup(0, this.superresBind);
    sp.draw(3);
    sp.end();
    this.dev.queue.submit([enc.finish()]);
  }
  /** Encode trace (producer) + resolve (reconstructor) into `enc`, output to `outView`. */
  encodeFrame(enc, outView) {
    const mb = this.meshPass(enc, this.traceW, this.traceH);
    const tp = enc.beginRenderPass({ colorAttachments: [{ view: this.traceView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    tp.setPipeline(this.pipeline);
    tp.setBindGroup(0, this.bind);
    tp.setBindGroup(1, mb);
    tp.draw(3);
    tp.end();
    const rp = enc.beginRenderPass({ colorAttachments: [{ view: outView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    rp.setPipeline(this.resolvePipeline);
    rp.setBindGroup(0, this.resolveBind);
    rp.draw(3);
    rp.end();
  }
  /** (Re)allocate the ping-pong accumulation targets + their bind groups on a size change. Tracks its
   *  OWN size and always rebuilds accumBind against the current traceView (which ensureTrace, called
   *  first in renderAccum, has just refreshed) — so the bind never dangles on a destroyed trace. */
  ensureAccum(width, height) {
    if (this.accumTex[0] && this.accumW === width && this.accumH === height) return;
    this.accumW = width;
    this.accumH = height;
    for (let k = 0; k < 2; k++) {
      this.accumTex[k]?.destroy();
      this.accumTex[k] = this.dev.createTexture({ size: [width, height], format: "rgba32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this.accumView[k] = this.accumTex[k].createView();
    }
    for (let k = 0; k < 2; k++) {
      this.accumBind[k] = this.dev.createBindGroup({
        layout: this.accumPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: this.traceView },
          { binding: 1, resource: this.accumView[k] },
          { binding: 2, resource: { buffer: this.accumUniformBuf } }
        ]
      });
    }
    this.accumN = 0;
    this.accumPing = 0;
  }
  /** Reset temporal accumulation — call when the view changes (camera move, scene edit, resize). */
  resetAccumulation() {
    this.accumN = 0;
  }
  /** ROLLING accumulation for scenes whose content keeps changing (an animation): each frame blends
   *  in with weight 1/min(n, accumWindow) — an exponential window of ~accumWindow frames instead of
   *  the running mean — so static content still converges toward jittered temporal AA while moving
   *  content keeps a short trail rather than smearing. Infinity (default) = the running mean. */
  accumWindow = Infinity;
  /** Frames accumulated since the last reset (0 before the first accumulated frame). */
  accumCount() {
    return this.accumN;
  }
  /** Accumulating render: trace this frame (sub-pixel jittered) and fold it into the running mean,
   *  presenting the mean over the background. `reset` (or a view change) restarts the mean at this
   *  frame (n=1, no jitter — byte-identical to renderToView). Call repeatedly while the view is
   *  still to converge to a supersampled, time-averaged-AA image. */
  renderAccum(view, width, height, reset) {
    this.ensureTrace(width, height);
    this.ensureAccum(width, height);
    let camChanged = !this.lastAccumValid;
    const cam = this.baseInvVP;
    for (let i = 0; i < 16 && !camChanged; i++) if (cam[i] !== this.lastAccumCam[i]) camChanged = true;
    if (camChanged) reset = true;
    this.lastAccumCam.set(cam);
    this.lastAccumValid = true;
    if (reset) this.accumN = 0;
    this.accumN += 1;
    const n = this.accumN;
    if (n > 1) {
      const jx = _SceneRenderer.halton(n, 2) - 0.5, jy = _SceneRenderer.halton(n, 3) - 0.5;
      const T = new Float32Array(16);
      T[0] = T[5] = T[10] = T[15] = 1;
      T[12] = 2 * jx / width;
      T[13] = -2 * jy / height;
      this.dev.queue.writeBuffer(this.camBuf, 0, multiply(this.baseInvVP, T));
    } else {
      this.dev.queue.writeBuffer(this.camBuf, 0, this.baseInvVP);
    }
    this.dev.queue.writeBuffer(this.camBuf, 76, new Float32Array([n - 1]));
    this.flush();
    this.dev.queue.writeBuffer(this.accumUniformBuf, 0, new Float32Array([this.mat[12], this.mat[13], this.mat[14], 1 / Math.min(n, this.accumWindow)]));
    const prev = this.accumPing, next = 1 - this.accumPing;
    const enc = this.dev.createCommandEncoder();
    const mb = this.meshPass(enc, width, height);
    const tp = enc.beginRenderPass({ colorAttachments: [{ view: this.traceView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    tp.setPipeline(this.pipeline);
    tp.setBindGroup(0, this.bind);
    tp.setBindGroup(1, mb);
    tp.draw(3);
    tp.end();
    const ap = enc.beginRenderPass({ colorAttachments: [
      { view: this.accumView[next], loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } },
      { view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }
    ] });
    ap.setPipeline(this.accumPipeline);
    ap.setBindGroup(0, this.accumBind[prev]);
    ap.draw(3);
    ap.end();
    this.dev.queue.submit([enc.finish()]);
    this.accumPing = next;
  }
  /** (Re)build the pipeline for a set of fields. */
  build(fields) {
    const kindCount = {};
    let uoff = SCENE_FLOATS, bbase = 3;
    this.placed = fields.map((field) => {
      const slot = kindCount[field.kind] ?? 0;
      kindCount[field.kind] = slot + 1;
      const p = { field, slot, uoff, bbase };
      uoff += field.uniformFloats();
      bbase += field.bindingCount;
      return p;
    });
    this.clipOff = uoff;
    this.pickOff = uoff + CLIP_FLOATS;
    this.mat = new Float32Array(uoff + CLIP_FLOATS + 12);
    this.matBuf = this.dev.createBuffer({ size: (uoff + CLIP_FLOATS + 12) * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    for (const t of this.meshTargetsBySize.values()) t.bind = void 0;
    const module = this.dev.createShaderModule({ code: this.wgsl() });
    this.pipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint: "fs_trace", targets: [{ format: "rgba32float" }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
    this.pickPipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint: "fs_pick", targets: [{ format: "rgba32float" }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
    this.streamPipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: "vs_main" },
      fragment: { module, entryPoint: "fs_trace", targets: [{ format: "rgba8unorm" }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
    this.bind = this.dev.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: this.bindGroupEntries() });
    this.streamBind = this.dev.createBindGroup({ layout: this.streamPipeline.getBindGroupLayout(0), entries: this.bindGroupEntries() });
    if (this.pickPipeline) this.pickBind = this.dev.createBindGroup({ layout: this.pickPipeline.getBindGroupLayout(0), entries: this.bindGroupEntries() });
    this.setBackground(0.07, 0.08, 0.12);
    const step = this.placed.length ? Math.min(...this.placed.map((p) => p.field.sampleStep())) : 1;
    this.setSampleStep(step * 0.7);
    this.recomputeBounds();
    for (const p of this.placed) p.field.fillUniforms(this.mat, p.uoff);
    this.accumN = 0;
    this.lastAccumValid = false;
  }
  wgsl() {
    const members = this.placed.map((p) => p.field.structMembers(p.slot)).join("\n");
    const decls = this.placed.map((p) => p.field.declareBindings(p.slot, p.bbase)).join("\n");
    const modifiers = this.placed.filter((p) => p.field.modifier);
    const receivers = this.placed.filter((p) => !p.field.modifier);
    const modFns = modifiers.map((p) => p.field.samplingWGSL(p.slot)).join("\n");
    const slotOf = new Map(this.placed.map((p) => [p.field, p.slot]));
    const tpFns = receivers.map((p) => {
      const tf = p.field.transform;
      const tfSlot = tf && tf.modifier ? slotOf.get(tf) : void 0;
      const body = tfSlot === void 0 ? "  return wp;" : `  return wp + displacement_grid${tfSlot}(wp);`;
      return `fn transform_point_${p.field.kind}${p.slot}(wp : vec3<f32>) -> vec3<f32> {
${body}
}`;
    }).join("\n");
    const fieldFns = receivers.map((p) => p.field.samplingWGSL(p.slot)).join("\n");
    const wf = (v) => (Number.isFinite(v) ? v : 0).toFixed(6);
    const boxSkipWGSL = (p) => {
      const [lo, hi] = p.field.aabb();
      return `
fn skip_${p.field.kind}${p.slot}(wp : vec3<f32>) -> f32 {
  let q = max(vec3<f32>(${wf(lo[0])}, ${wf(lo[1])}, ${wf(lo[2])}) - wp,
              wp - vec3<f32>(${wf(hi[0])}, ${wf(hi[1])}, ${wf(hi[2])}));
  return length(max(q, vec3<f32>(0.0)));   // 0 inside the box, exact distance outside
}`;
    };
    const ghostFields = receivers.filter((p) => p.field.ghost);
    const normalReceivers = receivers.filter((p) => !p.field.ghost);
    const clipGuard = (p, expr) => p.field.clippable === false ? expr : `if (!clipped) { ${expr} }`;
    const args = (p) => p.field.intervalSampling ? `wp, rd, s_here - last_${p.field.kind}${p.slot}` : "wp, rd";
    const advance = (p) => p.field.intervalSampling ? ` last_${p.field.kind}${p.slot} = s_here;` : "";
    const sampleInto = (p, ghost) => {
      const call = `sample_field_${p.field.kind}${p.slot}(${args(p)})`;
      return ghost ? `let c = ${call}; if (c.a > g_op) { g_op = c.a; g_col = c.rgb / max(c.a, 1e-4); }` : `let c = ${call}; sum += c;`;
    };
    const skipBranch = (p, clip, ghost = false) => {
      const nm = `${p.field.kind}${p.slot}`;
      const smp = sampleInto(p, ghost);
      return `    if (t >= resume_${nm}) {
      let d_${nm} = max(skip_${nm}(wp) - step, 0.0);
      if (d_${nm} > 0.0) { resume_${nm} = t + d_${nm}; }
      else { ${clip ? clipGuard(p, smp) : smp}${advance(p)} }
    }
    if (t < resume_${nm}) { jump_t = min(jump_t, resume_${nm}); } else { all_defer = false; }`;
    };
    const plainBranch = (p, clip, ghost = false) => {
      const smp = sampleInto(p, ghost);
      return `    { ${clip ? clipGuard(p, smp) : smp}${advance(p)} all_defer = false; }`;
    };
    const normalSkippers = normalReceivers.filter((p) => !p.field.transform).filter((p) => _SceneRenderer.boxSkip || p.field.providesSkip && p.field.skipWGSL);
    const ghostSkippers = ghostFields.filter((p) => p.field.providesSkip && p.field.skipWGSL);
    const canSkip = new Set(normalSkippers.map((p) => p.field));
    const ghostCanSkip = new Set(ghostSkippers.map((p) => p.field));
    const skipFns = [
      ...normalSkippers.map((p) => p.field.providesSkip && p.field.skipWGSL ? p.field.skipWGSL(p.slot) : boxSkipWGSL(p)),
      ...ghostSkippers.map((p) => p.field.skipWGSL(p.slot))
    ].join("\n");
    const fns = [modFns, tpFns, fieldFns, skipFns].filter((s) => s.trim()).join("\n");
    const skipInit = [...normalSkippers, ...ghostSkippers].map((p) => `  var resume_${p.field.kind}${p.slot} : f32 = -1.0e30;`).join("\n");
    const intervalInit = receivers.filter((p) => p.field.intervalSampling).map((p) => `  var last_${p.field.kind}${p.slot} : f32 = max(t_near - step, 0.0);`).join("\n");
    const dispatch = normalReceivers.map(
      (p) => canSkip.has(p.field) ? skipBranch(p, true) : plainBranch(p, true)
    ).join("\n");
    const ghostDispatch = ghostFields.map(
      (p) => ghostCanSkip.has(p.field) ? skipBranch(p, false, true) : plainBranch(p, false, true)
    ).join("\n");
    const hasGhost = ghostFields.length > 0;
    const pickDispatch = normalReceivers.map(
      (p) => `    ${clipGuard(p, `{ let c = sample_field_${p.field.kind}${p.slot}(wp, rd${p.field.intervalSampling ? ", step" : ""}); sum += c; }`)}`
    ).join("\n");
    return (
      /* wgsl */
      `
struct Camera { inv_view_proj : mat4x4<f32>, size : vec4<f32>, eye : vec4<f32> };
struct Material {
  bmin : vec4<f32>,
  bmax : vec4<f32>,
  scene : vec4<f32>,   // sample_step, _, _, _
  bg : vec4<f32>,
${members}
  clip_planes : array<vec4<f32>, 8>,   // (nx, ny, nz, offset) inward; tail so field offsets are stable
  clip_count : vec4<f32>,              // (count, _, _, _)
  pick_cursor : vec4<f32>,             // (ndc_x, ndc_y, _, _) \u2014 the ray for fs_pick
  probe_origin : vec4<f32>,            // explicit-ray probe: world origin
  probe_dir : vec4<f32>,               // (dx, dy, dz, enabled) \u2014 w>0 uses this ray instead of the cursor
};
@group(0) @binding(0) var<uniform> u_cam : Camera;
@group(0) @binding(1) var<uniform> u_material : Material;
// Rasterised surface meshes (models): nearest-surface colour (premultiplied) + its distance along the
// ray, produced by the mesh pass before each trace. The march composites the surface at that depth,
// so volumes in front occlude it and it occludes what is behind \u2014 the depth-composite seam.
@group(1) @binding(0) var t_mesh_col : texture_2d<f32>;
@group(1) @binding(1) var t_mesh_depth : texture_2d<f32>;
${this.usesSampler() ? "@group(0) @binding(2) var s_lin : sampler;" : ""}
${decls}

struct Varyings { @builtin(position) position : vec4<f32> };
@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> Varyings {
  let x = select(-1.0, 3.0, vi == 1u);
  let y = select(-1.0, 3.0, vi == 2u);
  var o : Varyings; o.position = vec4<f32>(x, y, 0.0, 1.0); return o;
}
fn srgb2physical(c : vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92;
  let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(lo, hi, c > vec3<f32>(0.04045));
}
fn ndc_to_world(ndc : vec4<f32>) -> vec3<f32> { let w = u_cam.inv_view_proj * ndc; return w.xyz / w.w; }
fn ign(p : vec2<f32>) -> f32 { return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715)))); }
${fns}

// PRODUCER (fs_trace): march the ray and return the composited PREMULTIPLIED sample
// (integrated.rgb, integrated.a) BEFORE the background composite \u2014 a "traced pixel". The
// Reconstructor (fs_resolve / reconstructor.ts) composites it over the background. Splitting
// trace from assemble is the seam the unified local/remote pipeline turns on (see
// docs/UNIFIED-RENDERING-PLAN.md); the background composite is identical to the fused path, so
// output is byte-identical at full density. An empty slab returns transparent (0) \u2192 resolve = bg.
@fragment
fn fs_trace(v : Varyings) -> @location(0) vec4<f32> {
  let size = u_cam.size.xy;
  let ndc_x = (v.position.x / size.x) * 2.0 - 1.0;
  let ndc_y = 1.0 - (v.position.y / size.y) * 2.0;
  let ro = ndc_to_world(vec4<f32>(ndc_x, ndc_y, 0.0, 1.0));
  let rd = normalize(ndc_to_world(vec4<f32>(ndc_x, ndc_y, 1.0, 1.0)) - ro);

  let mpix = vec2<i32>(v.position.xy);
  let mesh_c = textureLoad(t_mesh_col, mpix, 0);          // premultiplied surface colour (0 = no mesh)
  let mesh_t = textureLoad(t_mesh_depth, mpix, 0).r;      // distance along the ray (1e30 = none)
  var mesh_done = mesh_c.a <= 0.0;

  let inv = vec3<f32>(1.0) / rd;
  let tb = (u_material.bmin.xyz - ro) * inv;
  let tt = (u_material.bmax.xyz - ro) * inv;
  let tmn = min(tt, tb); let tmx = max(tt, tb);
  var t_near = max(max(tmn.x, tmn.y), tmn.z);
  var t_far  = min(min(tmx.x, tmx.y), tmx.z);
  if (t_far <= t_near || t_far <= 0.0) { return mesh_c; }

  let step = max(u_material.scene.x, 1e-3);
  t_near = max(t_near + step, 0.0);
  t_far  = t_far - step;
  if (t_far <= t_near) { return mesh_c; }
  let seed = ign(v.position.xy);
  var t = t_near;
  var integrated = vec4<f32>(0.0);
  var safety : i32 = 0;
  var saturated = false;   // LATCH: once opaque, normal fields stay off even after a ghost
                           // handle dims the accumulation (else the volume behind the handle
                           // would re-opaque over it and re-bury the shine-through).
  var g_op = 0.0;          // ghost (handle) surface: max opacity along the ray (0.5 inactive /
  var g_col = vec3<f32>(0.0);  // 1.0 active) and its colour \u2014 tracked, never accumulated.
${skipInit}
${intervalInit}
  loop {
    if (t >= t_far || safety >= 5000${hasGhost ? "" : " || integrated.a >= 0.99"}) { break; }
    // Per-(pixel, step, ACCUM FRAME) ray-offset jitter. The frame term (u_cam.size.w, the
    // accumulation index) is what makes temporal AA actually converge: with a frame-invariant
    // offset the jitter turns banding into FIXED-PATTERN noise that averaging can never remove
    // (measured: 32 samples was as grainy as 1). Varying it per frame decorrelates the samples
    // so the mean approaches the true integral \u2014 no banding AND no noise. size.w is 0 for every
    // non-accumulating path, so frame 1 stays byte-identical to a plain renderToView.
    // Base offset: decorrelated per (pixel, step) so a single frame shows noise, not banding.
    let jbase = fract(sin(dot(v.position.xy + vec2<f32>(f32(safety) * 0.7548, f32(safety) * 0.5698), vec2<f32>(12.9898, 78.233))) * 43758.5453);
    // Advance it across accumulation frames by the golden-ratio additive recurrence
    // (Cranley-Patterson rotation). MEASURED: this converges at the same 1/sqrt(n) rate as an
    // independent random offset per frame (high-freq energy 1.36 vs 1.31 at n=64) \u2014 the low-
    // discrepancy walk is NOT faster here, because the variance is dominated by the step size
    // against a sharp transfer function, not by the sequence. Kept because it is deterministic
    // and costs nothing; reduce sampleStep if you need less residual speckle.
    // At size.w = 0 this is exactly jbase, so the first accumulated frame stays byte-identical
    // to a plain renderToView \u2014 the property render/test baselines depend on.
    let js = fract(jbase + u_cam.size.w * 0.6180339887) - 0.5;
    if (!mesh_done && t + 0.5 * step >= mesh_t) {         // the ray reaches the surface: composite it here
      integrated = integrated + (1.0 - integrated.a) * mesh_c;
      mesh_done = true;
    }
    let s_here = t + js * step;   // ray distance of this (jittered) sample
    let wp = ro + rd * s_here;
    var sum = vec4<f32>(0.0);
    var all_defer = true;        // every field guarantees emptiness here -> we may leap
    var jump_t = 1.0e30;         // nearest field horizon
    var clipped = false;         // ROI clip: sample on the negative side of any active plane
    let ccount = u32(u_material.clip_count.x);
    for (var ci = 0u; ci < ccount; ci = ci + 1u) {
      let cp = u_material.clip_planes[ci];
      if (dot(wp, cp.xyz) + cp.w < 0.0) { clipped = true; break; }
    }
    // Normal fields stop being sampled once the ray is opaque (latched); GHOST fields keep
    // their skip horizons and keep going, so a handle behind an opaque region still shines
    // through and the ray LEAPS between handles on the ghost skip (early-termination kept).
${hasGhost ? "    if (integrated.a >= 0.99) { saturated = true; }\n    if (!saturated) {" : ""}
${dispatch}
      if (sum.a > 0.0) { integrated = integrated + (1.0 - integrated.a) * vec4<f32>(sum.rgb, clamp(sum.a, 0.0, 1.0)); }
${hasGhost ? "    }" : ""}
${ghostDispatch}
    if (all_defer && jump_t > t + step) { t = jump_t; } else { t = t + step; }
    safety = safety + 1;
  }
  if (!mesh_done) { integrated = integrated + (1.0 - integrated.a) * mesh_c; }   // surface beyond the slab
  // GHOST x-ray, applied ONCE (never compounding): the volume IN FRONT of a handle is shown
  // at residual = 1 - handle_opacity (50% for an inactive handle at opacity 0.5, 0% for an
  // active/hovered handle at opacity 1.0), then the handle (colour g_col at opacity g_op)
  // draws over it.
  if (g_op > 0.001) {
    let ga = clamp(g_op, 0.0, 1.0);
    let residual = 1.0 - ga;
    let fA = integrated.a * residual;
    integrated = vec4<f32>(integrated.rgb * residual + (1.0 - fA) * g_col * ga, fA + (1.0 - fA) * ga);
  }
  return integrated;   // premultiplied (rgb, a); resolve composites over the background
}

// PICK: trace the cursor ray (pick_cursor NDC) through the SAME field compositing and return the
// world (RAS) position where front-to-back opacity first crosses 50% \u2014 Slicer's 3D volume pick.
// Output: (wp.x, wp.y, wp.z, hit). hit=0 means the ray never reached 50% (empty/miss).
@fragment
fn fs_pick() -> @location(0) vec4<f32> {
  // Two ray sources: the screen cursor (pick) or an explicit world ray (probe). The explicit
  // form exists because the cursor ray can only ever probe what is ON SCREEN \u2014 useless for
  // "how much room is BEHIND me?", which endovascular navigation needs for reverse and for
  // lateral clearance.
  var ro = ndc_to_world(vec4<f32>(u_material.pick_cursor.x, u_material.pick_cursor.y, 0.0, 1.0));
  var rd = normalize(ndc_to_world(vec4<f32>(u_material.pick_cursor.x, u_material.pick_cursor.y, 1.0, 1.0)) - ro);
  if (u_material.probe_dir.w > 0.5) {
    ro = u_material.probe_origin.xyz;
    rd = normalize(u_material.probe_dir.xyz);
  }
  let inv = vec3<f32>(1.0) / rd;
  let tb = (u_material.bmin.xyz - ro) * inv;
  let tt = (u_material.bmax.xyz - ro) * inv;
  let tmn = min(tt, tb); let tmx = max(tt, tb);
  var t_near = max(max(tmn.x, tmn.y), tmn.z);
  var t_far  = min(min(tmx.x, tmx.y), tmx.z);
  if (t_far <= t_near || t_far <= 0.0) { return vec4<f32>(0.0); }
  let step = max(u_material.scene.x, 1e-3);
  t_near = max(t_near + step, 0.0);
  t_far  = t_far - step;
  var t = t_near;
  var acc = 0.0;
  var safety : i32 = 0;
  loop {
    if (t >= t_far || safety >= 5000 || acc >= 0.5) { break; }
    let wp = ro + rd * t;
    var clipped = false;
    let ccount = u32(u_material.clip_count.x);
    for (var ci = 0u; ci < ccount; ci = ci + 1u) {
      let cp = u_material.clip_planes[ci];
      if (dot(wp, cp.xyz) + cp.w < 0.0) { clipped = true; break; }
    }
    var sum = vec4<f32>(0.0);
${pickDispatch}
    if (sum.a > 0.0) {
      let a_new = acc + (1.0 - acc) * clamp(sum.a, 0.0, 1.0);
      if (a_new >= 0.5) { return vec4<f32>(wp, 1.0); }   // 50% crossing -> the pick point
      acc = a_new;
    }
    t = t + step;
  }
  return vec4<f32>(0.0);
}`
    );
  }
  setBackground(r, g, b) {
    this.mat[12] = r;
    this.mat[13] = g;
    this.mat[14] = b;
    this.mat[15] = 1;
  }
  setSampleStep(step) {
    this.mat[8] = step;
  }
  /** Van der Corput / Halton radical inverse in `base`. */
  static halton(i, base) {
    let f = 1, r = 0;
    while (i > 0) {
      f /= base;
      r += f * (i % base);
      i = Math.floor(i / base);
    }
    return r;
  }
  /** Set up to 8 clip planes (nx,ny,nz,offset), inward-normal, keep-side `dot(wp,n)+offset>=0`.
   *  Written into the uniform tail — a Tier-A update the next flush() uploads; no rebuild. */
  setClipPlanes(planes) {
    const n = Math.min(planes.length, 8);
    for (let i = 0; i < n; i++) this.mat.set(planes[i], this.clipOff + i * 4);
    this.mat[this.clipOff + 32] = n;
  }
  clearClip() {
    this.mat[this.clipOff + 32] = 0;
  }
  /** Axis-aligned RAS crop box [lo,hi] → 6 inward planes. offset = -dot(faceOrigin, n). */
  setClipBox(lo, hi) {
    this.setClipPlanes([
      [1, 0, 0, -lo[0]],
      [-1, 0, 0, hi[0]],
      // keep lo.x <= x <= hi.x
      [0, 1, 0, -lo[1]],
      [0, -1, 0, hi[1]],
      [0, 0, 1, -lo[2]],
      [0, 0, -1, hi[2]]
    ]);
  }
  /** Scene AABB = union of field AABBs; also picks a default sample step from the smallest field extent. */
  recomputeBounds() {
    if (!this.placed.length) return;
    let mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
    for (const p of this.placed) {
      const [a, b] = p.field.aabb();
      for (let i = 0; i < 3; i++) {
        mn[i] = Math.min(mn[i], a[i]);
        mx[i] = Math.max(mx[i], b[i]);
      }
    }
    this.mat[0] = mn[0];
    this.mat[1] = mn[1];
    this.mat[2] = mn[2];
    this.mat[4] = mx[0];
    this.mat[5] = mx[1];
    this.mat[6] = mx[2];
  }
  /** Tier-A interactive update: re-pack every field's uniform block into the resident
   *  material buffer WITHOUT recompiling the pipeline or rebuilding the bind group. This is
   *  the render-side of the interaction architecture (ARCHITECTURE-2026-07-24 §7): a
   *  lightweight drag — clip planes, ROI box geometry, fiducial position, TPS displacement
   *  grid — mutates node state, the field re-derives its uniforms, and the SAME per-frame
   *  flush() the renderer already does uploads them. Cost is a CPU re-pack; no shader build.
   *
   *  Also refreshes the scene AABB (which is uniform-resident), so a moved field's ray-clip
   *  bounds stay correct. REQUIRES the field SET and each field's uniformFloats() to be
   *  unchanged since build() — geometry/appearance may change, STRUCTURE may not. A structural
   *  change (add/remove a field, a field that resizes its uniform block, or a texture swap
   *  needing refreshBindings) still goes through build()/refreshBindings(). This is exactly
   *  why moving geometry must be uniform-resident, never baked into generated WGSL — see the
   *  box-skip note above and RENDER-PERFORMANCE.md. */
  syncUniforms() {
    for (const p of this.placed) p.field.fillUniforms(this.mat, p.uoff);
    this.recomputeBounds();
  }
  /** Rebuild the bind group from the fields' current resources (e.g. after a field
   *  swapped a texture) without recompiling the pipeline. Field set/structure must be unchanged. */
  refreshBindings() {
    this.bind = this.dev.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: this.bindGroupEntries() });
    this.streamBind = this.dev.createBindGroup({ layout: this.streamPipeline.getBindGroupLayout(0), entries: this.bindGroupEntries() });
    if (this.pickPipeline) this.pickBind = this.dev.createBindGroup({ layout: this.pickPipeline.getBindGroupLayout(0), entries: this.bindGroupEntries() });
  }
  /** Only fields with texture bindings use the shared sampler. `layout: "auto"` derives the
   *  layout from what the shader ACTUALLY references, so in a scene of purely procedural
   *  fields (e.g. fiducials/markups only) binding 2 is absent from the layout — supplying it
   *  anyway fails validation and the whole view silently renders nothing. Emit the sampler
   *  declaration and its bind entry under the SAME condition so the two can't drift. */
  usesSampler() {
    return this.placed.some((p) => p.field.usesSampler ?? p.field.bindingCount > 0);
  }
  bindGroupEntries() {
    const entries = [
      { binding: 0, resource: { buffer: this.camBuf } },
      { binding: 1, resource: { buffer: this.matBuf } }
    ];
    if (this.usesSampler()) entries.push({ binding: 2, resource: this.sampler });
    for (const p of this.placed) entries.push(...p.field.bindEntries(p.slot, p.bbase));
    return entries;
  }
  setCamera(eye, center, up, fovyDeg, width, height) {
    const view = lookAt(eye, center, up);
    const proj = perspectiveZO(fovyDeg * Math.PI / 180, width / height, 1, 1e5);
    const invVP = invert(multiply(proj, view));
    this.baseInvVP = invVP;
    this.viewProj = multiply(proj, view);
    this.eyePos = eye;
    const cam = new Float32Array(24);
    cam.set(invVP, 0);
    this.focalPx = height / 2 / Math.tan(fovyDeg * Math.PI / 360);
    cam[16] = width;
    cam[17] = height;
    cam[18] = height / 2 / Math.tan(fovyDeg * Math.PI / 360);
    cam[19] = 0;
    cam[20] = eye[0];
    cam[21] = eye[1];
    cam[22] = eye[2];
    this.dev.queue.writeBuffer(this.camBuf, 0, cam);
  }
  /** Camera for ONE TILE of the view: the same rays the full frame would cast for `rect`, into a
   *  rect.w×rect.h target. Screen-space glyph sizing stays keyed to the FULL view height, so a
   *  patch of the gizmo is drawn at exactly the size the full frame drew it. Pair with
   *  traceSamples(rect.w, rect.h) — its focal rewrite is then a no-op. */
  setCameraTile(eye, center, up, fovyDeg, viewW, viewH, rect) {
    const view = lookAt(eye, center, up);
    const proj = perspectiveZOTile(fovyDeg * Math.PI / 180, viewW, viewH, rect.x, rect.y, rect.w, rect.h, 1, 1e5);
    const invVP = invert(multiply(proj, view));
    this.baseInvVP = invVP;
    this.viewProj = multiply(proj, view);
    this.eyePos = eye;
    const cam = new Float32Array(24);
    cam.set(invVP, 0);
    this.focalPx = viewH / 2 / Math.tan(fovyDeg * Math.PI / 360);
    cam[16] = rect.w;
    cam[17] = rect.h;
    cam[18] = this.focalPx;
    cam[19] = 0;
    cam[20] = eye[0];
    cam[21] = eye[1];
    cam[22] = eye[2];
    this.dev.queue.writeBuffer(this.camBuf, 0, cam);
  }
  flush() {
    this.dev.queue.writeBuffer(this.matBuf, 0, this.mat);
  }
  /** Ray-trace the cursor (u,v in [0,1], y down) through the composited fields and return the
   *  RAS point where front-to-back opacity first reaches 50% — Slicer's 3D volume pick. Traces
   *  whatever renders (DVR volumes, SegmentField iso shells, RGBA), EXCLUDING ghost handles.
   *  Uses the camera set by the last setCamera(); returns null if the ray never reaches 50%. */
  async pick(u, v) {
    if (!this.pickPipeline || !this.pickBind || !this.placed.length) return null;
    return this.serialise(async () => {
      this.mat[this.pickOff] = u * 2 - 1;
      this.mat[this.pickOff + 1] = 1 - v * 2;
      this.mat[this.pickOff + 11] = 0;
      this.flush();
      return await this.tracePick();
    });
  }
  /** Trace an EXPLICIT world ray and return the distance (mm) to the first point where
   *  front-to-back opacity reaches 50%, or Infinity if it never does. Unlike pick(), the ray
   *  is independent of the camera, so it can look backwards and sideways — which is what makes
   *  collision "rails" possible in a first-person flythrough. */
  async probe(origin, dir) {
    if (!this.pickPipeline || !this.pickBind || !this.placed.length) return Infinity;
    const l = Math.hypot(dir[0], dir[1], dir[2]) || 1;
    return this.serialise(async () => {
      this.mat[this.pickOff + 4] = origin[0];
      this.mat[this.pickOff + 5] = origin[1];
      this.mat[this.pickOff + 6] = origin[2];
      this.mat[this.pickOff + 8] = dir[0] / l;
      this.mat[this.pickOff + 9] = dir[1] / l;
      this.mat[this.pickOff + 10] = dir[2] / l;
      this.mat[this.pickOff + 11] = 1;
      this.flush();
      const hit = await this.tracePick();
      this.mat[this.pickOff + 11] = 0;
      this.flush();
      if (!hit) return Infinity;
      return Math.hypot(hit[0] - origin[0], hit[1] - origin[1], hit[2] - origin[2]);
    });
  }
  /** Serialises pick/probe. They share ONE uniform buffer and ONE readback buffer, so
   *  concurrent calls would overwrite each other's ray and double-map the buffer — a
   *  Promise.all of probes silently returns garbage. Callers may fire as many as they like;
   *  they queue here. */
  pickChain = Promise.resolve();
  serialise(fn) {
    const next = this.pickChain.then(fn, fn);
    this.pickChain = next.catch(() => {
    });
    return next;
  }
  /** The shared 1x1 render + readback behind pick() and probe(). */
  async tracePick() {
    if (!this.pickTarget) {
      this.pickTarget = this.dev.createTexture({ size: [1, 1], format: "rgba32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
      this.pickReadBuf = this.dev.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.pickTarget.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    pass.setPipeline(this.pickPipeline);
    pass.setBindGroup(0, this.pickBind);
    pass.draw(3);
    pass.end();
    enc.copyTextureToBuffer({ texture: this.pickTarget }, { buffer: this.pickReadBuf, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1]);
    this.dev.queue.submit([enc.finish()]);
    await this.pickReadBuf.mapAsync(GPUMapMode.READ);
    const r = new Float32Array(this.pickReadBuf.getMappedRange().slice(0, 16));
    this.pickReadBuf.unmap();
    return r[3] > 0.5 ? [r[0], r[1], r[2]] : null;
  }
  renderToView(view, width, height) {
    this.ensureTrace(width, height);
    this.flush();
    this.dev.queue.writeBuffer(this.resolveBgBuf, 0, this.mat.subarray(12, 16));
    const enc = this.dev.createCommandEncoder();
    this.encodeFrame(enc, view);
    this.dev.queue.submit([enc.finish()]);
  }
  /** Exact GPU time of the ray-march pass (median ms over `iters`), via timestamp-query.
   *  Times ONLY the render pass — no texture copy/readback — so it reflects shader cost.
   *  Returns NaN if the device lacks timestamp-query. Deno gives full-resolution timestamps;
   *  Chrome quantizes them unless cross-origin isolated, so profile headless for sharp numbers. */
  async timePass(width, height, iters = 40) {
    if (!this.canTime) return NaN;
    this.flush();
    const target = this.dev.createTexture({ size: [width, height], format: "rgba32float", usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const view = target.createView();
    const qs = this.dev.createQuerySet({ type: "timestamp", count: 2 });
    const resolve = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const read = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const samples = [];
    for (let i = 0; i < iters; i++) {
      const enc = this.dev.createCommandEncoder();
      const mb = this.meshPass(enc, width, height);
      const pass = enc.beginRenderPass({
        colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }
      });
      pass.setPipeline(this.pipeline);
      pass.setBindGroup(0, this.bind);
      pass.setBindGroup(1, mb);
      pass.draw(3);
      pass.end();
      enc.resolveQuerySet(qs, 0, 2, resolve, 0);
      enc.copyBufferToBuffer(resolve, 0, read, 0, 16);
      this.dev.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const t = new BigUint64Array(read.getMappedRange());
      const ms = Number(t[1] - t[0]) / 1e6;
      read.unmap();
      if (ms > 0 && Number.isFinite(ms)) samples.push(ms);
    }
    target.destroy();
    qs.destroy();
    resolve.destroy();
    read.destroy();
    if (!samples.length) return NaN;
    samples.sort((a, b) => a - b);
    return samples[samples.length >> 1];
  }
  async renderToRGBA(width, height) {
    this.ensureTrace(width, height);
    this.flush();
    this.dev.queue.writeBuffer(this.resolveBgBuf, 0, this.mat.subarray(12, 16));
    const target = this.dev.createTexture({ size: [width, height], format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const enc = this.dev.createCommandEncoder();
    this.encodeFrame(enc, target.createView());
    const bpr = Math.ceil(width * 4 / 256) * 256;
    const buf = this.dev.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: height }, [width, height]);
    this.dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) out.set(padded.subarray(y * bpr, y * bpr + width * 4), y * width * 4);
    buf.unmap();
    target.destroy();
    buf.destroy();
    return out;
  }
  /** REMOTE PRODUCER (M3): trace at width×height and read back the PREMULTIPLIED sample (pre-
   *  background) as tightly-packed rgba8 — the bytes streamed to the remote client, which runs the
   *  same reconstruction (upsample + background composite) the local resolve does. The caller sets
   *  the camera to width×height first (like renderUpscaled). Returns width*height*4 bytes. */
  async traceSamples(width, height, viewH = height) {
    this.flush();
    this.dev.queue.writeBuffer(this.camBuf, 64, new Float32Array([width, height]));
    this.dev.queue.writeBuffer(this.camBuf, 72, new Float32Array([this.focalPx * (viewH / height)]));
    const target = this.dev.createTexture({ size: [width, height], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const enc = this.dev.createCommandEncoder();
    this.meshPass(enc, width, height);
    const smt = this.meshTargets(width, height);
    const streamMb = this.dev.createBindGroup({ layout: this.streamPipeline.getBindGroupLayout(1), entries: [{ binding: 0, resource: smt.col.createView() }, { binding: 1, resource: smt.depth.createView() }] });
    const tp = enc.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    tp.setPipeline(this.streamPipeline);
    tp.setBindGroup(0, this.streamBind);
    tp.setBindGroup(1, streamMb);
    tp.draw(3);
    tp.end();
    const bpr = Math.ceil(width * 4 / 256) * 256;
    const buf = this.dev.createBuffer({ size: bpr * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: height }, [width, height]);
    this.dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) out.set(padded.subarray(y * bpr, y * bpr + width * 4), y * width * 4);
    buf.unmap();
    target.destroy();
    buf.destroy();
    return out;
  }
};

// render/slice-renderer.ts
var DEFAULT_FORMAT2 = "rgba8unorm-srgb";
var SHADER = (
  /* wgsl */
  `
struct U {
  p2t : mat4x4<f32>,     // RAS -> texture[0,1] (folds in ijkToRAS: rotation + anisotropy)
  origin : vec4<f32>,    // RAS of the plane center (for the current scrub offset)
  uvec : vec4<f32>,      // xyz: RAS vector spanning the view width (isotropic mm); w: segmentation
                         //      outline width in SCREEN PIXELS (see setOutlineWidth)
  vvec : vec4<f32>,      // RAS vector spanning the view height (isotropic mm)
  params : vec4<f32>,    // win, lev, fillOpacity, outlineOpacity
  size : vec4<f32>,      // sizeX, sizeY, labelOverlayMode, bgLutMode (0 gray, 1 LUT row 0)
  // \u2500\u2500 Slicer slice-composite layers (vtkMRMLSliceCompositeNode): a FOREGROUND volume blended over the
  //    background with its own geometry, W/L and LUT, and a LABEL volume coloured through a colour table.
  p2tFg : mat4x4<f32>,   // RAS -> foreground texture[0,1]
  fgParams : vec4<f32>,  // win, lev, opacity (0 = no foreground), compositing (0 alpha,1 reverse alpha,2 add,3 subtract)
  p2tLabel : mat4x4<f32>,// RAS -> label texture[0,1]
  labelParams : vec4<f32>, // opacity (0 = no label layer), lutEntries, fgLutMode (0 gray, 1 LUT row 1), _
  bgColor : vec4<f32>,     // rgb shown OUTSIDE the volume (the letterbox), a unused. Default black.
  slab : vec4<f32>,        // thicknessMm, mode (0 single, 1 max, 2 mean, 3 min), steps, fgMode
  nrm : vec4<f32>,         // plane normal in RAS (unit), for marching through the slab
};
@group(0) @binding(0) var<uniform> u : U;
@group(0) @binding(1) var s_lin : sampler;
@group(0) @binding(2) var t_scalar : texture_3d<f32>;
@group(0) @binding(3) var t_overlay : texture_3d<f32>;
@group(0) @binding(4) var s_nn : sampler;   // NEAREST \u2014 labelmap overlay is per-voxel crisp (matches Slicer)
// Label-overlay mode (size.z > 0.5): instead of a pre-coloured rgba volume, take the segment
// number from a u8 label volume and its colour+opacity from the same 256x2 palette the
// ColorizeField uses. A coloured overlay of a 509x365x299 CT would be 222 MB; label + palette
// is 55 MB and, because it shares the palette, hiding an organ group in 3D hides it here too.
@group(0) @binding(5) var t_labels : texture_3d<u32>;
@group(0) @binding(6) var t_palette : texture_2d<f32>;
@group(0) @binding(7) var t_fg : texture_3d<f32>;       // foreground scalar volume
@group(0) @binding(8) var t_lut : texture_2d<f32>;      // 256x2 colour LUTs: row 0 background, row 1 foreground (sampled over the W/L ramp)
@group(0) @binding(9) var t_labelVol : texture_3d<f32>; // label volume (integer values stored as float)
@group(0) @binding(10) var t_labelLut : texture_2d<f32>;// Nx1 colour table indexed by label value

struct V { @builtin(position) position : vec4<f32> };
@vertex
fn vs_main(@builtin(vertex_index) vi : u32) -> V {
  let x = select(-1.0, 3.0, vi == 1u);
  let y = select(-1.0, 3.0, vi == 2u);
  var o : V; o.position = vec4<f32>(x, y, 0.0, 1.0); return o;
}
fn srgb2physical(c : vec3<f32>) -> vec3<f32> {
  let lo = c / 12.92; let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(lo, hi, c > vec3<f32>(0.04045));
}
/** The overlay colour of ONE label layer at a texture coordinate.
 *
 *  size.z is the number of label layers (0 = the pre-coloured rgba overlay, which is one layer by
 *  definition). The layers are stacked along z in a single label texture \u2014 depth = nz * layers \u2014
 *  because DICOM SEG segments may overlap and one label per voxel cannot hold that: segments that
 *  overlap are decoded into different layers and composited here, the way OHIF composites one
 *  representation per layer. */
fn ov_layer(t : vec3<f32>, layer : i32) -> vec4<f32> {
  if (u.size.z > 0.5) {
    let full = vec3<f32>(textureDimensions(t_labels));
    let nz = full.z / max(u.size.z, 1.0);                    // depth of ONE layer
    let d = vec3<f32>(full.x, full.y, nz);
    let vi = vec3<i32>(clamp(floor(t * d), vec3<f32>(0.0), d - vec3<f32>(1.0)));
    let lab = i32(textureLoad(t_labels, vec3<i32>(vi.x, vi.y, vi.z + layer * i32(nz)), 0).r);
    if (lab == 0) { return vec4<f32>(0.0); }
    return textureLoad(t_palette, vec2<i32>(lab, 1), 0);
  }
  if (layer > 0) { return vec4<f32>(0.0); }
  return textureSampleLevel(t_overlay, s_nn, t, 0.0);
}
fn ov_at(ras : vec3<f32>, layer : i32) -> vec4<f32> {   // overlay at a RAS point (0 outside the volume)
  let t = (u.p2t * vec4<f32>(ras, 1.0)).xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return vec4<f32>(0.0); }
  return ov_layer(t, layer);
}
// Composite the background volume through a SLAB of slab.x millimetres centred on the plane.
//
// This is what a clinical reader's "Thickness" spinbox does, and with the thickness set to the
// whole volume it is also a MIP \u2014 which is why the rotating MIP needs no separate renderer, just
// an oblique basis and a full-depth slab. Slicer has no 2D slab/MIP renderer at all (the usual
// answer is 3D volume rendering with the MIP technique), so this is new capability, not a port.
//
// Returns the composited scalar, and hit = false when every sample fell outside the volume.
struct SlabSample { value : f32, hit : bool };
fn sample_slab_tex(ras : vec3<f32>, p2t : mat4x4<f32>, fg : bool, mode : i32) -> SlabSample {
  let steps = max(1, i32(u.slab.z));
  var acc = 0.0;
  var best = -3.402823e38;
  var worst = 3.402823e38;
  var n = 0;
  for (var i = 0; i < steps; i = i + 1) {
    // Centre the slab on the plane: a 10 mm slab reads 5 mm either side, so the displayed slice
    // stays where the scrollbar says it is.
    let f = select(f32(i) / f32(steps - 1) - 0.5, 0.0, steps == 1);
    let p = ras + u.nrm.xyz * (f * u.slab.x);
    let t = (p2t * vec4<f32>(p, 1.0)).xyz;
    if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { continue; }
    var sv = 0.0;
    if (fg) { sv = textureSampleLevel(t_fg, s_lin, t, 0.0).r; }
    else { sv = textureSampleLevel(t_scalar, s_lin, t, 0.0).r; }
    acc = acc + sv;
    best = max(best, sv);
    worst = min(worst, sv);
    n = n + 1;
  }
  if (n == 0) { return SlabSample(0.0, false); }
  if (mode == 1) { return SlabSample(best, true); }
  if (mode == 2) { return SlabSample(acc / f32(n), true); }
  if (mode == 3) { return SlabSample(worst, true); }
  return SlabSample(acc / f32(n), true);
}
fn sample_slab(ras : vec3<f32>) -> SlabSample {
  return sample_slab_tex(ras, u.p2t, false, i32(u.slab.y + 0.5));
}

@fragment
fn fs_main(v : V) -> @location(0) vec4<f32> {
  let uv = v.position.xy / u.size.xy;                 // [0,1], y down
  let ras = u.origin.xyz + u.uvec.xyz * (uv.x - 0.5) + u.vvec.xyz * (0.5 - uv.y);
  let t4 = u.p2t * vec4<f32>(ras, 1.0);
  let tex = t4.xyz;
  // Outside the volume. Not always black: standalone PET is read as inverted grey on WHITE, so a
  // black letterbox would invert the figure/ground around the image and bury the annotations.
  // With a slab we must ask the SLAB whether anything was hit \u2014 an oblique MIP has plenty of rays
  // whose centre sample misses the volume while the slab still crosses it.
  let slab = sample_slab(ras);
  if (!slab.hit) { return vec4<f32>(srgb2physical(u.bgColor.rgb), 1.0); }
  let val = slab.value;
  let win = max(u.params.x, 1e-6);
  let g = clamp((val - (u.params.y - win * 0.5)) / win, 0.0, 1.0);
  var col = vec3<f32>(g);
  if (u.size.w > 0.5) { col = textureLoad(t_lut, vec2<i32>(i32(g * 255.0), 0), 0).rgb; }
  // \u2500\u2500 foreground layer (Slicer's vtkImageBlend semantics per compositing mode) \u2500\u2500
  if (u.fgParams.z > 0.0) {
    // The foreground is composited through the SAME slab as the background, with its own mode:
    // a thick PET/CT slab normally wants MEAN on the CT (to suppress noise) and MAX on the PET
    // (so a small avid node inside the slab is not averaged away). Thickening only the CT would
    // misrepresent where the uptake is.
    let fs = sample_slab_tex(ras, u.p2tFg, true, i32(u.slab.w + 0.5));
    if (fs.hit) {
      let fv = fs.value;
      let fwin = max(u.fgParams.x, 1e-6);
      let fg = clamp((fv - (u.fgParams.y - fwin * 0.5)) / fwin, 0.0, 1.0);
      var fcol = vec3<f32>(fg);
      // The foreground LUT's ALPHA is a per-value opacity ramp multiplied into the layer opacity.
      // PET/CT fusion needs it: a hot-metal ramp is black at low uptake, so a constant alpha
      // washes the CT toward black everywhere the PET is cold. A ramp that is transparent at low
      // SUV and opaque at high SUV is the convention every clinical viewer uses (OHIF expresses
      // the same thing as colormap opacity control points). Every existing colour table has
      // alpha 255 throughout, so this is a no-op for them.
      var fa = 1.0;
      if (u.labelParams.z > 0.5) {
        let ftex = textureLoad(t_lut, vec2<i32>(i32(fg * 255.0), 1), 0);
        fcol = ftex.rgb;
        fa = ftex.a;
      }
      let a = u.fgParams.z * fa;
      let mode = i32(u.fgParams.w + 0.5);
      if (mode == 0) { col = mix(col, fcol, a); }                       // alpha: fg over bg
      else if (mode == 1) { col = mix(fcol, col, a); }                  // reverse alpha: bg over fg
      else if (mode == 2) { col = clamp(col + fcol * a, vec3<f32>(0.0), vec3<f32>(1.0)); }   // add
      else { col = clamp(col - fcol * a, vec3<f32>(0.0), vec3<f32>(1.0)); }                   // subtract
    }
  }
  // \u2500\u2500 label layer: integer label -> colour table entry, blended at labelOpacity (label 0 = transparent) \u2500\u2500
  if (u.labelParams.x > 0.0) {
    let tl = (u.p2tLabel * vec4<f32>(ras, 1.0)).xyz;
    if (all(tl >= vec3<f32>(0.0)) && all(tl <= vec3<f32>(1.0))) {
      let lv = i32(textureSampleLevel(t_labelVol, s_nn, tl, 0.0).r + 0.5);
      let nEntries = i32(u.labelParams.y);
      if (lv > 0 && lv < nEntries) {
        let lc = textureLoad(t_labelLut, vec2<i32>(lv, 0), 0);
        col = mix(col, lc.rgb, clamp(lc.a * u.labelParams.x, 0.0, 1.0));
      }
    }
  }
  // Slicer-style 2D segmentation: a semi-transparent per-voxel FILL plus a brighter boundary
  // OUTLINE, with independent opacities (params.z = fill, params.w = outline). The outline is
  // screen-space (constant pixel width under zoom), drawn in the segment's own colour along its
  // inner edge \u2014 at both label\u2194label and label\u2194background boundaries.
  //
  // Each label layer composites over the one below, so a voxel claimed by two segments comes out
  // MORE OPAQUE than either alone (1-(1-a1)(1-a2)) and in the blend of their colours \u2014 which is
  // how an overlap reads as an overlap rather than as whichever segment was decoded last. Each
  // layer is also edge-tested on its OWN labels, so every segment keeps its own contour through
  // the region it shares; the contours blend only where they coincide.
  let nL = max(i32(u.size.z), 1);
  let w = max(u.uvec.w, 1.0);
  let du = u.uvec.xyz / u.size.x * w;     // w px right, in RAS
  let dv = u.vvec.xyz / u.size.y * w;     // w px up
  let dd = 0.70710678;                    // diagonals at the same distance
  var fillC = vec3<f32>(0.0); var fillA = 0.0;   // premultiplied
  var edgeC = vec3<f32>(0.0); var edgeA = 0.0;
  for (var l = 0; l < nL; l = l + 1) {
    let ov = ov_layer(tex, l);
    if (ov.a <= 0.0) { continue; }                 // segment hidden, or no label in this layer
    // The display alpha is folded in PER LAYER, before compositing \u2014 that is what makes an
    // overlap more opaque: one layer gives exactly a, two give 1-(1-a)^2.
    let fa = clamp(ov.a * u.params.z, 0.0, 1.0);
    fillC = ov.rgb * fa + fillC * (1.0 - fa);
    fillA = fa + fillA * (1.0 - fa);
    if (u.params.w <= 0.0) { continue; }
    // The contour is the band of voxels within w SCREEN pixels of a boundary, so it keeps the
    // same visual weight at every zoom. Eight neighbours, not four: at four, a boundary running
    // diagonally is only sampled across its corners and the line thins and breaks up as w grows.
    // A neighbour is a DIFFERENT segment iff its overlay texel differs at all. The overlay is
    // sampled NEAREST from a crisp per-voxel bake, so every texel is an exact palette entry and
    // an exact comparison is the label test: two touching segments whose colours happen to be
    // close still get a boundary, where a distance threshold used to merge them into one blob.
    // A hidden segment (palette alpha 0) differs from a visible neighbour, so the visible one
    // keeps its contour there; and its own voxels have ov.a = 0, so it draws nothing itself.
    let n0 = ov_at(ras + du, l); let n1 = ov_at(ras - du, l);
    let n2 = ov_at(ras + dv, l); let n3 = ov_at(ras - dv, l);
    let n4 = ov_at(ras + (du + dv) * dd, l); let n5 = ov_at(ras + (du - dv) * dd, l);
    let n6 = ov_at(ras - (du + dv) * dd, l); let n7 = ov_at(ras - (du - dv) * dd, l);
    if (any(n0 != ov) || any(n1 != ov) || any(n2 != ov) || any(n3 != ov) ||
        any(n4 != ov) || any(n5 != ov) || any(n6 != ov) || any(n7 != ov)) {
      let ea = clamp(ov.a * u.params.w, 0.0, 1.0);
      edgeC = ov.rgb * ea + edgeC * (1.0 - ea);
      edgeA = ea + edgeA * (1.0 - ea);
    }
  }
  // Fill first, then the contours over it (the contour of a segment reads over its own fill and
  // over anything it overlaps).
  if (fillA > 0.0) { col = mix(col, fillC / fillA, fillA); }
  if (edgeA > 0.0) { col = mix(col, edgeC / edgeA, edgeA); }
  return vec4<f32>(srgb2physical(col), 1.0);
}
`
);
var BASES = {
  axial: { uDir: [-1, 0, 0], vDir: [0, 1, 0], nDir: [0, 0, 1] },
  coronal: { uDir: [-1, 0, 0], vDir: [0, 0, 1], nDir: [0, 1, 0] },
  sagittal: { uDir: [0, -1, 0], vDir: [0, 0, 1], nDir: [1, 0, 0] }
};
var dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
var SliceRenderer = class {
  dev;
  format;
  pipeline;
  sampler;
  nnSampler;
  ubuf;
  u = new Float32Array(88);
  // p2t(16) origin(4) uvec(4) vvec(4) params(4) size(4) | p2tFg(16) fgParams(4) p2tLabel(16) labelParams(4) bgColor(4)
  bind;
  // Adaptive downsample (moving frames): render the reslice into a low-res target, then bilinear-blit
  // it up to the view — the 2D analogue of SceneRenderer.renderUpscaled. Lets a slice cell degrade
  // resolution under load to keep interactive latency low, snapping back to native when settled.
  blitPipeline;
  lowTex;
  lowView;
  lowW = 0;
  lowH = 0;
  blitBind;
  overlay;
  labels;
  palette;
  scalarTex;
  fgTex;
  lutTex;
  // 256x2 rgba8: row 0 bg LUT, row 1 fg LUT
  labelVolTex;
  labelLutTex;
  // actual in-plane extents (mm) spanned by the LAST rendered viewport, aspect-corrected so
  // pixels stay isotropic on a non-square view (0 until first render → fall back to the square span).
  uSpanMm = 0;
  vSpanMm = 0;
  // volume geometry + current plane
  p2t = new Float32Array(16);
  rasLo = [-1, -1, -1];
  rasHi = [1, 1, 1];
  orient = "axial";
  offset01 = 0.5;
  // Per-orientation pan (mm along the plane's uDir/vDir) + zoom (1 = fitted). Slicer-style
  // slice navigation: pan translates the in-plane view centre, zoom scales the field of view.
  viewState = {
    axial: { panU: 0, panV: 0, zoom: 1 },
    coronal: { panU: 0, panV: 0, zoom: 1 },
    sagittal: { panU: 0, panV: 0, zoom: 1 }
  };
  cX = [0, 0, 0];
  // in-plane centre of the LAST rendered frame (for viewToTex picking)
  // Optional per-orientation basis override (reslice along a volume's own axes). null = the
  // anatomical preset.
  basisOverride = {};
  constructor(gpu, format = DEFAULT_FORMAT2) {
    this.dev = gpu.device;
    this.format = format;
    const m = this.dev.createShaderModule({ code: SHADER });
    this.pipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: m, entryPoint: "vs_main" },
      fragment: { module: m, entryPoint: "fs_main", targets: [{ format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
    this.sampler = this.dev.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
    this.nnSampler = this.dev.createSampler({ magFilter: "nearest", minFilter: "nearest", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
    this.ubuf = this.dev.createBuffer({ size: this.u.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.setWindowLevel(255, 127);
    this.setOverlayOpacity(0.55);
  }
  /** 1x1x1 stand-ins so the label-overlay bindings always exist. The pipeline layout is fixed,
   *  so every caller must bind them even when it only wants a plain MPR. */
  emptyLabels;
  emptyPalette;
  noLabels() {
    if (!this.emptyLabels) {
      this.emptyLabels = this.dev.createTexture({ size: [1, 1, 1], dimension: "3d", format: "r8uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.dev.queue.writeTexture({ texture: this.emptyLabels }, new Uint8Array(1), { bytesPerRow: 1, rowsPerImage: 1 }, [1, 1, 1]);
    }
    return this.emptyLabels;
  }
  noPalette() {
    if (!this.emptyPalette) {
      this.emptyPalette = this.dev.createTexture({ size: [256, 2], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.dev.queue.writeTexture({ texture: this.emptyPalette }, new Uint8Array(256 * 2 * 4), { bytesPerRow: 256 * 4 }, [256, 2]);
    }
    return this.emptyPalette;
  }
  emptyScalar;
  noScalar() {
    if (!this.emptyScalar) {
      this.emptyScalar = this.dev.createTexture({ size: [1, 1, 1], dimension: "3d", format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.dev.queue.writeTexture({ texture: this.emptyScalar }, new Float32Array(1), { bytesPerRow: 4, rowsPerImage: 1 }, [1, 1, 1]);
    }
    return this.emptyScalar;
  }
  emptyLut;
  noLut() {
    if (!this.emptyLut) {
      this.emptyLut = this.dev.createTexture({ size: [256, 2], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.dev.queue.writeTexture({ texture: this.emptyLut }, new Uint8Array(256 * 2 * 4), { bytesPerRow: 256 * 4 }, [256, 2]);
    }
    return this.emptyLut;
  }
  /** Foreground layer: a second scalar volume with its own RAS->texture mapping, W/L, opacity and
   *  compositing mode (Slicer's slice composite node). Pass null to remove. */
  setForeground(tex, p2t, win, lev, opacity, compositing = 0) {
    this.fgTex = tex ?? void 0;
    if (p2t) this.u.set(p2t, 36);
    this.u[52] = win;
    this.u[53] = lev;
    this.u[54] = tex ? opacity : 0;
    this.u[55] = compositing;
    if (this.scalarTex) this.rebind();
  }
  /** Colour LUTs over the W/L ramp for the background (row 0) and foreground (row 1): 256 rgba8 entries
   *  each, or null for the grayscale ramp. */
  setLayerLUTs(bg, fg) {
    if (!bg && !fg) {
      this.lutTex = void 0;
      this.u[35] = 0;
      this.u[74] = 0;
      if (this.scalarTex) this.rebind();
      return;
    }
    if (!this.lutTex) this.lutTex = this.dev.createTexture({ size: [256, 2], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const gray = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      gray[i * 4] = gray[i * 4 + 1] = gray[i * 4 + 2] = i;
      gray[i * 4 + 3] = 255;
    }
    this.dev.queue.writeTexture({ texture: this.lutTex, origin: [0, 0] }, bg ?? gray, { bytesPerRow: 256 * 4 }, [256, 1]);
    this.dev.queue.writeTexture({ texture: this.lutTex, origin: [0, 1] }, fg ?? gray, { bytesPerRow: 256 * 4 }, [256, 1]);
    this.u[35] = bg ? 1 : 0;
    this.u[74] = fg ? 1 : 0;
    if (this.scalarTex) this.rebind();
  }
  /** Label layer: a label volume (integer values in a float texture) coloured through a colour table
   *  (rgba8 entries, index = label value), blended at `opacity`. Pass null to remove. */
  setLabelLayer(tex, p2t, table, opacity) {
    this.labelVolTex = tex ?? void 0;
    if (p2t) this.u.set(p2t, 56);
    const n = table ? table.length / 4 : 0;
    if (table && n > 0) {
      if (!this.labelLutTex || this.labelLutTex.width !== n) {
        this.labelLutTex?.destroy();
        this.labelLutTex = this.dev.createTexture({ size: [n, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      }
      this.dev.queue.writeTexture({ texture: this.labelLutTex }, table, { bytesPerRow: n * 4 }, [n, 1]);
    }
    this.u[72] = tex && table ? opacity : 0;
    this.u[73] = n;
    if (this.scalarTex) this.rebind();
  }
  emptyOverlay;
  transparentOverlay() {
    if (!this.emptyOverlay) {
      this.emptyOverlay = this.dev.createTexture({ size: [1, 1, 1], dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.dev.queue.writeTexture({ texture: this.emptyOverlay }, new Uint16Array(4), { bytesPerRow: 8, rowsPerImage: 1 }, [1, 1, 1]);
    }
    return this.emptyOverlay;
  }
  /** Reslice this orientation along an arbitrary RAS basis instead of the anatomical preset.
   *  Pass null to restore. The vectors should be unit length and mutually orthogonal; they are
   *  used verbatim, so the caller owns the display convention for a non-anatomical frame. */
  setBasis(orient, basis) {
    this.basisOverride[orient] = basis;
  }
  /** offset01 (the setPlane scrub coordinate) for a RAS point, along the plane's current normal — the
   *  inverse of what setPlane does internally, so a caller holding a position in mm (a slice node's
   *  centre, a crosshair) can address the same slice for anatomical AND oblique bases. */
  offset01Along(orient, ras2) {
    const n = this.basisOf(orient).nDir;
    const { lo, hi } = this.extentAlong(n);
    return Math.max(0, Math.min(1, (dot3(ras2, n) - lo) / Math.max(hi - lo, 1e-6)));
  }
  /** Slide a RAS point along the plane's current normal, only if needed, so that its scrub position
   *  lies inside the volume — the mm-space form of setPlane's 0..1 clamp, for a caller stepping a
   *  focus point through the slices of an anatomical OR oblique basis. In-plane coordinates are kept. */
  clampAlongNormal(orient, ras2) {
    const n = this.basisOf(orient).nDir;
    const { lo, hi } = this.extentAlong(n);
    const have = dot3(ras2, n), want = Math.max(lo, Math.min(hi, have));
    return [ras2[0] + n[0] * (want - have), ras2[1] + n[1] * (want - have), ras2[2] + n[2] * (want - have)];
  }
  basisOf(orient) {
    return this.basisOverride[orient] ?? BASES[orient];
  }
  /** Extent of the volume's RAS bounding box projected onto a direction — the generalisation
   *  of "rasHi[axis] - rasLo[axis]" to an oblique axis. Reduces to exactly that for the
   *  anatomical bases, since projecting an axis-aligned box on its own axis is the axis span. */
  extentAlong(d) {
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < 8; i++) {
      const c = [
        i & 1 ? this.rasHi[0] : this.rasLo[0],
        i & 2 ? this.rasHi[1] : this.rasLo[1],
        i & 4 ? this.rasHi[2] : this.rasLo[2]
      ];
      const t = dot3(c, d);
      if (t < lo) lo = t;
      if (t > hi) hi = t;
    }
    return { lo, hi };
  }
  /** Volume geometry: patientToTexture (RAS->tex[0,1], encodes ijkToRAS) + the RAS
   *  bounding box (for plane extents/scrub range). Get both from the ImageField. */
  setVolume(p2t, rasLo, rasHi) {
    this.p2t = p2t;
    this.rasLo = rasLo;
    this.rasHi = rasHi;
    this.u.set(p2t, 0);
  }
  /** Set the grayscale scalar (r32float 3d) and, optionally, a colored overlay
   *  (rgba16float 3d) — which MUST share the same geometry (ijkToRAS/dims) so the
   *  same RAS->tex mapping addresses both. Omit overlay for a plain MPR. */
  setTextures(scalar, overlay) {
    this.overlay = overlay ?? this.transparentOverlay();
    this.scalarTex = scalar;
    this.rebind();
  }
  /** Colour the overlay from a u8 label volume + the 256x2 palette (row 1 = colour/opacity),
   *  instead of a pre-coloured rgba volume. Same geometry requirement as setTextures. Pass
   *  nulls to go back to the rgba overlay. */
  setLabelOverlay(labels, palette, layers = 1) {
    this.labels = labels ?? void 0;
    this.palette = palette ?? void 0;
    this.u[34] = labels && palette ? Math.max(1, layers) : 0;
    if (this.scalarTex) this.rebind();
  }
  rebind() {
    if (!this.scalarTex) return;
    this.bind = this.dev.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.ubuf } },
        { binding: 1, resource: this.sampler },
        { binding: 2, resource: this.scalarTex.createView() },
        { binding: 3, resource: (this.overlay ?? this.transparentOverlay()).createView() },
        { binding: 4, resource: this.nnSampler },
        { binding: 5, resource: (this.labels ?? this.noLabels()).createView() },
        { binding: 6, resource: (this.palette ?? this.noPalette()).createView() },
        { binding: 7, resource: (this.fgTex ?? this.noScalar()).createView() },
        { binding: 8, resource: (this.lutTex ?? this.noLut()).createView() },
        { binding: 9, resource: (this.labelVolTex ?? this.noScalar()).createView() },
        { binding: 10, resource: (this.labelLutTex ?? this.noPalette()).createView() }
      ]
    });
  }
  // Uniform float layout: p2t[0..15] origin[16..19] uvec[20..23] vvec[24..27] params[28..31] size[32..35]
  /** Select the anatomical plane and scrub position (0..1 along the plane normal, RAS bbox). */
  setPlane(orient, offset01) {
    this.orient = orient;
    this.offset01 = Math.max(0, Math.min(1, offset01));
  }
  setWindowLevel(win, lev) {
    this.u[28] = win;
    this.u[29] = lev;
  }
  /** Colour shown outside the volume (the isotropic-mm letterbox). Default black. Set it to white
   *  for a standalone PET panel, which is read as inverted grey on white. */
  setBackground(r, g, b) {
    this.u[76] = r;
    this.u[77] = g;
    this.u[78] = b;
    this.u[79] = 1;
  }
  /** Thick-slab compositing through the background volume.
   *
   *  `thicknessMm` 0 (or mode "single") is an ordinary one-sample slice. `mode` follows the
   *  conventional projections: "max" is a MIP, "mean" an average-intensity projection (the usual
   *  choice for thin CT slabs), "min" a MinIP. `steps` defaults to roughly one sample per
   *  half-millimetre, clamped, which is dense enough not to alias a 4 mm PET grid. */
  setSlab(thicknessMm, mode = "mean", steps, fgMode = mode) {
    const t = Math.max(0, thicknessMm);
    const code = (x) => t <= 0 || x === "single" ? 0 : x === "max" ? 1 : x === "mean" ? 2 : 3;
    const m = code(mode);
    const n = m === 0 ? 1 : Math.max(2, Math.min(512, steps ?? Math.ceil(t * 2) + 1));
    this.u[80] = t;
    this.u[81] = m;
    this.u[82] = n;
    this.u[83] = code(fgMode);
  }
  /** Current slab thickness in mm (0 = single slice). */
  slabThicknessMm() {
    return this.u[81] > 0 ? this.u[80] : 0;
  }
  /** Overlay FILL opacity (per-voxel coloured regions). 0 hides the fill. */
  setOverlayOpacity(o) {
    this.u[30] = o;
  }
  /** Overlay OUTLINE opacity (boundary line, composited over the fill). 0 hides the outline. */
  setOutlineOpacity(o) {
    this.u[31] = o;
  }
  /** Convenience toggle: outline on (opacity 1) / off (0). Composites over the fill. */
  setOverlayOutline(on) {
    this.u[31] = on ? 1 : 0;
  }
  /** Overlay outline width, in SCREEN pixels (constant under zoom). Rides in uvec.w, which the
   *  per-frame uniform update writes alongside the view vectors. */
  setOutlineWidth(px) {
    this.outlineWidth = Math.max(1, px);
  }
  outlineWidth = 2;
  /** Physical size (mm) of the square view for the current plane (isotropic, letterboxed).
   *  Matches Slicer's FitSliceToBackground: the field of view is exactly the volume's
   *  extent along the limiting in-plane axis — NO extra margin. (Verified against
   *  Slicer: Red FOV=[891.78,256] at viewport 634x182 -> vertical FOV == the 256mm
   *  A-extent, horizontal follows viewport aspect.) */
  viewSpanMm() {
    const b = this.basisOf(this.orient);
    const u = this.extentAlong(b.uDir), v = this.extentAlong(b.vDir);
    return Math.max(u.hi - u.lo, v.hi - v.lo);
  }
  /** The fitted in-plane extent (mm) used for a given orientation — the value directly
   *  comparable to a Slicer slice node's fitted fieldOfView. */
  spanMmFor(orient) {
    const prev = this.orient;
    this.orient = orient;
    const s = this.viewSpanMm();
    this.orient = prev;
    return s;
  }
  /** Letterbox fit at zoom=1 (Slicer's FitSliceToVolume): the in-plane FOV (uS0×vS0) that
   *  exactly contains the slice's bounding box in a viewport of the given aspect — the whole
   *  slice is visible and the LIMITING axis touches the window edge (so the largest fitting
   *  axis fills the window, no needless margin). Replaces the old max(uExt,vExt) span, which
   *  under-zoomed whenever the larger extent wasn't on the viewport's limiting axis. */
  fitUV(orient, aspectWH) {
    const b = this.basisOf(orient);
    const u = this.extentAlong(b.uDir), v = this.extentAlong(b.vDir);
    const uExt = u.hi - u.lo, vExt = v.hi - v.lo;
    const uS0 = Math.max(uExt, vExt * aspectWH);
    return { uS0, vS0: uS0 / aspectWH };
  }
  /** The complete in-plane view frame for an orientation at a given viewport aspect, folding
   *  in pan (mm along uDir/vDir) + zoom. Single source of truth shared by drawInto, rasToView,
   *  viewToRas — so the rendered image and the markup projection stay pixel-aligned under
   *  pan/zoom. Returns the plane centre `c` (RAS, incl. scrub offset + pan) and the half-... no:
   *  uS/vS are the FULL in-plane extents mapped across the viewport width/height. */
  frameFor(orient, offset01, aspectWH) {
    const b = this.basisOf(orient);
    const vs = this.viewState[orient];
    const { uS0, vS0 } = this.fitUV(orient, aspectWH);
    const uS = uS0 / vs.zoom, vS = vS0 / vs.zoom;
    const c = [(this.rasLo[0] + this.rasHi[0]) / 2, (this.rasLo[1] + this.rasHi[1]) / 2, (this.rasLo[2] + this.rasHi[2]) / 2];
    const nx = this.extentAlong(b.nDir);
    const want = nx.lo + Math.max(0, Math.min(1, offset01)) * (nx.hi - nx.lo);
    const have = dot3(c, b.nDir);
    c[0] += b.nDir[0] * (want - have);
    c[1] += b.nDir[1] * (want - have);
    c[2] += b.nDir[2] * (want - have);
    c[0] += b.uDir[0] * vs.panU + b.vDir[0] * vs.panV;
    c[1] += b.uDir[1] * vs.panU + b.vDir[1] * vs.panV;
    c[2] += b.uDir[2] * vs.panU + b.vDir[2] * vs.panV;
    return { b, c, uS, vS };
  }
  /** Zoom factor for an orientation (1 = fitted). */
  zoom(orient) {
    return this.viewState[orient].zoom;
  }
  /** Pan the in-plane view by a pixel delta (drag): the anatomy under the cursor follows it. */
  panByPixels(orient, dxPx, dyPx, w, h2) {
    const z = this.viewState[orient].zoom;
    const { uS0, vS0 } = this.fitUV(orient, w / h2);
    const uS = uS0 / z, vS = vS0 / z;
    this.viewState[orient].panU -= dxPx / w * uS;
    this.viewState[orient].panV += dyPx / h2 * vS;
  }
  /** Zoom by `factor` (>1 zooms in) about a pivot (u,v in [0,1]); the pivot point stays fixed. */
  zoomAbout(orient, factor, pu, pv, w, h2) {
    const vs = this.viewState[orient];
    const { uS0, vS0 } = this.fitUV(orient, w / h2);
    const z = Math.max(0.2, Math.min(50, vs.zoom * factor));
    vs.panU += (pu - 0.5) * (uS0 / vs.zoom - uS0 / z);
    vs.panV += (0.5 - pv) * (vS0 / vs.zoom - vS0 / z);
    vs.zoom = z;
  }
  /** Reset pan/zoom for an orientation to the fitted view. */
  resetView(orient) {
    this.viewState[orient] = { panU: 0, panV: 0, zoom: 1 };
  }
  /** Centre the in-plane view on `centerRAS` WITHOUT touching zoom — move the view, don't refit it.
   *  setMirrorFrame sets both because it mirrors a slice node's centre AND field of view; an app
   *  that is following a target from one place to another wants only the pan. */
  recenter(orient, centerRAS) {
    const b = this.basisOf(orient);
    const volC = [(this.rasLo[0] + this.rasHi[0]) / 2, (this.rasLo[1] + this.rasHi[1]) / 2, (this.rasLo[2] + this.rasHi[2]) / 2];
    const d = [centerRAS[0] - volC[0], centerRAS[1] - volC[1], centerRAS[2] - volC[2]];
    const vs = this.viewState[orient];
    vs.panU = d[0] * b.uDir[0] + d[1] * b.uDir[1] + d[2] * b.uDir[2];
    vs.panV = d[0] * b.vDir[0] + d[1] * b.vDir[1] + d[2] * b.vDir[2];
  }
  /** Snapshot per-orientation pan+zoom (e.g. to persist a view across reloads). */
  getViewState() {
    return structuredClone(this.viewState);
  }
  /** Restore a (possibly partial) snapshot from getViewState(). */
  setViewState(vs) {
    for (const k of Object.keys(vs)) {
      const v = vs[k];
      if (v && Number.isFinite(v.zoom) && v.zoom > 0) this.viewState[k] = { ...v };
    }
  }
  /** Mirror Slicer's in-plane navigation for an orientation: drive pan + zoom from the slice
   *  node's RAS centre and field of view (mm). zoom = extent/FOV on the limiting axis (== 1 when
   *  Slicer is fitted, per FitSliceToBackground's no-margin fit), so SlicerLive tracks Slicer's
   *  zoom proportionally; pan is the centre's offset from the volume centre projected onto the
   *  plane's in-plane axes. The out-of-plane offset is applied separately via setPlane. */
  setMirrorFrame(orient, centerRAS, fovX, fovY) {
    const b = this.basisOf(orient);
    const aspect = fovX / Math.max(fovY, 1e-6);
    const { uS0 } = this.fitUV(orient, aspect);
    const zoom = Math.max(1e-3, uS0 / Math.max(fovX, 1e-6));
    const volC = [(this.rasLo[0] + this.rasHi[0]) / 2, (this.rasLo[1] + this.rasHi[1]) / 2, (this.rasLo[2] + this.rasHi[2]) / 2];
    const d = [centerRAS[0] - volC[0], centerRAS[1] - volC[1], centerRAS[2] - volC[2]];
    const panU = d[0] * b.uDir[0] + d[1] * b.uDir[1] + d[2] * b.uDir[2];
    const panV = d[0] * b.vDir[0] + d[1] * b.vDir[1] + d[2] * b.vDir[2];
    this.viewState[orient] = { panU, panV, zoom };
  }
  /** The current pan/zoom of a plane expressed the way Slicer's slice node stores it: in-plane centre
   *  (RAS, without the out-of-plane offset which the caller owns) + field of view (mm) — the inverse
   *  of setMirrorFrame, so a local pan/zoom can be written back to the app as a slice frame. */
  mirrorFrame(orient, aspectWH) {
    const b = this.basisOf(orient);
    const st = this.viewState[orient];
    const { uS0, vS0 } = this.fitUV(orient, aspectWH);
    const fovX = uS0 / st.zoom, fovY = vS0 / st.zoom;
    const volC = [(this.rasLo[0] + this.rasHi[0]) / 2, (this.rasLo[1] + this.rasHi[1]) / 2, (this.rasLo[2] + this.rasHi[2]) / 2];
    const centerRAS = [
      volC[0] + b.uDir[0] * st.panU + b.vDir[0] * st.panV,
      volC[1] + b.uDir[1] * st.panU + b.vDir[1] * st.panV,
      volC[2] + b.uDir[2] * st.panU + b.vDir[2] * st.panV
    ];
    return { centerRAS, fovX, fovY };
  }
  /** Map a view (u,v) in [0,1] (y down) to normalized texture coords for the current
   *  plane — for click picking. Returns the tex coord; the caller converts to IJK via
   *  ijk = tex*dims - 0.5. Anisotropy/rotation are handled by the same p2t the shader uses. */
  viewToTex(u, v) {
    const b = this.basisOf(this.orient);
    const uS = this.uSpanMm || this.viewSpanMm();
    const vS = this.vSpanMm || this.viewSpanMm();
    const c = this.cX;
    const ras2 = [
      c[0] + b.uDir[0] * (u - 0.5) * uS + b.vDir[0] * (0.5 - v) * vS,
      c[1] + b.uDir[1] * (u - 0.5) * uS + b.vDir[1] * (0.5 - v) * vS,
      c[2] + b.uDir[2] * (u - 0.5) * uS + b.vDir[2] * (0.5 - v) * vS
    ];
    return applyMat4(this.p2t, ras2);
  }
  /** Project a RAS point onto a plane's view: returns u,v in [0,1] (y down, matching the
   *  rendered pixels for a viewport of aspect w/h) and the signed distance (mm) from the
   *  point to the plane along its normal. Inverse of viewToTex; used to place 2D markup
   *  glyphs and hit-test clicks on them. */
  rasToView(orient, offset01, ras2, aspectWH) {
    const { b, c, uS, vS } = this.frameFor(orient, offset01, aspectWH);
    const d = [ras2[0] - c[0], ras2[1] - c[1], ras2[2] - c[2]];
    const u = 0.5 + (d[0] * b.uDir[0] + d[1] * b.uDir[1] + d[2] * b.uDir[2]) / uS;
    const v = 0.5 - (d[0] * b.vDir[0] + d[1] * b.vDir[1] + d[2] * b.vDir[2]) / vS;
    return { u, v, distMm: dot3(d, b.nDir) };
  }
  /** Map a view (u,v in [0,1], y down) on a plane back to a RAS point ON that plane —
   *  the exact inverse of rasToView (same pan/zoom/aspect). Used to drag a 2D markup:
   *  the point lands on the current slice (its out-of-plane coord becomes the plane offset). */
  viewToRas(orient, offset01, u, v, aspectWH) {
    const { b, c, uS, vS } = this.frameFor(orient, offset01, aspectWH);
    const du = (u - 0.5) * uS, dv = (0.5 - v) * vS;
    return [
      c[0] + b.uDir[0] * du + b.vDir[0] * dv,
      c[1] + b.uDir[1] * du + b.vDir[1] * dv,
      c[2] + b.uDir[2] * du + b.vDir[2] * dv
    ];
  }
  drawInto(view, w, h2) {
    const { b, c, uS, vS } = this.frameFor(this.orient, this.offset01, w / h2);
    this.uSpanMm = uS;
    this.vSpanMm = vS;
    this.cX = c;
    this.u.set(this.p2t, 0);
    this.u[16] = c[0];
    this.u[17] = c[1];
    this.u[18] = c[2];
    this.u[19] = 0;
    this.u[20] = b.uDir[0] * uS;
    this.u[21] = b.uDir[1] * uS;
    this.u[22] = b.uDir[2] * uS;
    this.u[23] = this.outlineWidth;
    this.u[24] = b.vDir[0] * vS;
    this.u[25] = b.vDir[1] * vS;
    this.u[26] = b.vDir[2] * vS;
    this.u[27] = 0;
    this.u[32] = w;
    this.u[33] = h2;
    this.u[84] = b.nDir[0];
    this.u[85] = b.nDir[1];
    this.u[86] = b.nDir[2];
    this.u[87] = 0;
    this.dev.queue.writeBuffer(this.ubuf, 0, this.u);
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bind);
    pass.draw(3);
    pass.end();
    this.dev.queue.submit([enc.finish()]);
  }
  renderToView(view, w, h2) {
    this.drawInto(view, w, h2);
  }
  /** Bilinear-blit pipeline (fullscreen triangle) that upsamples the low-res reslice to the view. */
  ensureBlit() {
    if (this.blitPipeline) return;
    const m = this.dev.createShaderModule({
      code: (
        /* wgsl */
        `
struct VO { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  var p = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var o: VO; o.pos = vec4<f32>(p[i], 0.0, 1.0);
  o.uv = vec2<f32>((p[i].x + 1.0) * 0.5, (1.0 - p[i].y) * 0.5); return o;
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;
@fragment fn fs(in: VO) -> @location(0) vec4<f32> { return textureSample(src, samp, in.uv); }`
      )
    });
    this.blitPipeline = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: m, entryPoint: "vs" },
      fragment: { module: m, entryPoint: "fs", targets: [{ format: this.format }] },
      primitive: { topology: "triangle-list", cullMode: "none" }
    });
  }
  ensureLow(w, h2) {
    this.ensureBlit();
    if (this.lowTex && this.lowW === w && this.lowH === h2) return;
    this.lowTex?.destroy();
    this.lowTex = this.dev.createTexture({ size: [w, h2], format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.lowView = this.lowTex.createView();
    this.lowW = w;
    this.lowH = h2;
    this.blitBind = this.dev.createBindGroup({
      layout: this.blitPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: this.lowView }, { binding: 1, resource: this.sampler }]
    });
  }
  /** Adaptive (moving-frame) render: reslice at `rw×rh` into an off-screen target, then bilinear-blit
   *  up to the `vw×vh` view. Single frame, no accumulation — use while interacting; call renderToView
   *  (native) when the view settles. At rw==vw/rh==vh this is a native render plus a pass-through blit. */
  renderUpscaled(view, rw, rh, vw, vh) {
    if (rw >= vw && rh >= vh) {
      this.drawInto(view, vw, vh);
      return;
    }
    this.ensureLow(rw, rh);
    this.drawInto(this.lowView, rw, rh);
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
    pass.setPipeline(this.blitPipeline);
    pass.setBindGroup(0, this.blitBind);
    pass.draw(3);
    pass.end();
    this.dev.queue.submit([enc.finish()]);
  }
  async renderToRGBA(w, h2) {
    const target = this.dev.createTexture({ size: [w, h2], format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.drawInto(target.createView(), w, h2);
    const bpr = Math.ceil(w * 4 / 256) * 256;
    const buf = this.dev.createBuffer({ size: bpr * h2, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: h2 }, [w, h2]);
    this.dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(w * h2 * 4);
    for (let y = 0; y < h2; y++) out.set(padded.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
    buf.unmap();
    target.destroy();
    buf.destroy();
    return out;
  }
};

// render/slice-interactor.ts
var NORMAL = {
  axial: { axis: 2, sign: 1 },
  // sliceToRAS col2 = +S
  coronal: { axis: 1, sign: 1 },
  // sliceToRAS col2 = +A
  sagittal: { axis: 0, sign: -1 }
  // sliceToRAS col2 = -R
};
function ijkAxisForRasAxis(ijkToRAS, rasAxis) {
  let best = 0, bestMag = -1;
  for (let c = 0; c < 3; c++) {
    const mag = Math.abs(ijkToRAS[rasAxis * 4 + c]);
    if (mag > bestMag) {
      bestMag = mag;
      best = c;
    }
  }
  return best;
}
function sliceSpacingFor(orient, ijkToRAS) {
  const n = NORMAL[orient].axis;
  const a = ijkAxisForRasAxis(ijkToRAS, n);
  return Math.hypot(ijkToRAS[a], ijkToRAS[4 + a], ijkToRAS[8 + a]);
}

// logic/slice-logic.ts
var IN_PLANE = {
  axial: [0, 1],
  // R (horizontal), A (vertical)
  coronal: [0, 2],
  // R, S
  sagittal: [1, 2]
  // A, S
};
function fitFovToVolume(orient, rasLo, rasHi, ijkToRAS, viewW, viewH) {
  const [rx, cy] = IN_PLANE[orient];
  const ex = Math.abs(rasHi[rx] - rasLo[rx]);
  const ey = Math.abs(rasHi[cy] - rasLo[cy]);
  const slab = sliceSpacingFor(orient, ijkToRAS);
  let fovX, fovY;
  if (viewH > viewW) {
    const px = ex / viewW;
    fovX = ex;
    fovY = px * viewH;
  } else {
    const px = ey / viewH;
    fovY = ey;
    fovX = px * viewW;
  }
  return [fovX, fovY, slab];
}
function containFovToVolume(orient, rasLo, rasHi, ijkToRAS, viewW, viewH) {
  const [rx, cy] = IN_PLANE[orient];
  const ex = Math.abs(rasHi[rx] - rasLo[rx]), ey = Math.abs(rasHi[cy] - rasLo[cy]);
  const px = Math.max(ex / viewW, ey / viewH);
  return [px * viewW, px * viewH, sliceSpacingFor(orient, ijkToRAS)];
}
function reformatSliceToRAS(orient, center) {
  const [cx, cy, cz] = center;
  switch (orient) {
    case "axial":
      return [1, 0, 0, cx, 0, 1, 0, cy, 0, 0, 1, cz, 0, 0, 0, 1];
    case "sagittal":
      return [0, 0, 1, cx, 1, 0, 0, cy, 0, 1, 0, cz, 0, 0, 0, 1];
    case "coronal":
      return [1, 0, 0, cx, 0, 0, 1, cy, 0, 1, 0, cz, 0, 0, 0, 1];
  }
}

// logic/link.ts
var axis = (m, i) => {
  const v = [m[i], m[4 + i], m[8 + i]];
  const L = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / L, v[1] / L, v[2] / L];
};
function isOrientationMatching(a, b, tol = 1e-3) {
  for (let i = 0; i < 3; i++) {
    const va = axis(a, i), vb = axis(b, i);
    if (Math.abs(va[0] - vb[0]) > tol || Math.abs(va[1] - vb[1]) > tol || Math.abs(va[2] - vb[2]) > tol) return false;
  }
  return true;
}
function broadcastSlice(source, others, flags) {
  const set = new Set(flags);
  const vg = source.viewGroup ?? 0;
  const out = /* @__PURE__ */ new Map();
  for (const o of others) {
    if (o.name === source.name || (o.viewGroup ?? 0) !== vg) continue;
    const u = {};
    if (set.has("SliceToRAS") && isOrientationMatching(source.sliceToRAS, o.sliceToRAS)) u.sliceToRAS = source.sliceToRAS.slice();
    if (set.has("Orientation")) u.sliceToRAS = source.sliceToRAS.slice();
    if (set.has("FieldOfView")) u.fieldOfView = [source.fieldOfView[0], source.fieldOfView[0] * o.fieldOfView[1] / o.fieldOfView[0], o.fieldOfView[2]];
    if (u.sliceToRAS || u.fieldOfView) out.set(o.name, u);
  }
  return out;
}

// logic/markups/placer.ts
var POINTS_NEEDED = {
  fiducial: 1,
  line: 2,
  angle: 3,
  plane: 3,
  roi: 2,
  curve: Infinity,
  closedCurve: Infinity
};
var DEFAULT_COLOR = [1, 0.85, 0.2, 1];
function newMarkupNode(id, markupType, first, opts = {}) {
  const source = { mrmlClass: MRML_CLASS[markupType] };
  return {
    type: "markup",
    id,
    name: opts.name ?? defaultName(markupType),
    markupType,
    frame: "RAS",
    controlPoints: [{ position: first, label: pointLabel(markupType, 0) }],
    color: opts.color ?? DEFAULT_COLOR,
    glyphScale: 3,
    visible: true,
    locked: false,
    refs: {},
    source,
    origin: { local: true }
  };
}
function placeClick(markupType, node, ras2, newId) {
  if (!node) {
    const complete2 = POINTS_NEEDED[markupType] <= 1;
    return { ops: [{ op: "put", id: newId, node: newMarkupNode(newId, markupType, ras2) }], complete: complete2, nodeId: newId };
  }
  const cps = (node.controlPoints ?? []).slice();
  const next = [...cps, { position: ras2, label: pointLabel(markupType, cps.length) }];
  const complete = next.length >= POINTS_NEEDED[markupType];
  return { ops: [{ op: "patch", id: node.id, path: "#/controlPoints", value: next }], nodeId: node.id, complete };
}
function removeControlPointOp(node, index) {
  const cps = (node.controlPoints ?? []).slice();
  if (index < 0 || index >= cps.length || cps.length <= 1) return null;
  cps.splice(index, 1);
  return { op: "patch", id: node.id, path: "#/controlPoints", value: cps };
}
function defaultName(t) {
  return { fiducial: "F", line: "L", angle: "A", curve: "C", closedCurve: "CC", plane: "P", roi: "R" }[t];
}
function pointLabel(t, i) {
  return `${defaultName(t)}-${i + 1}`;
}
var MRML_CLASS = {
  fiducial: "vtkMRMLMarkupsFiducialNode",
  line: "vtkMRMLMarkupsLineNode",
  angle: "vtkMRMLMarkupsAngleNode",
  curve: "vtkMRMLMarkupsCurveNode",
  closedCurve: "vtkMRMLMarkupsClosedCurveNode",
  plane: "vtkMRMLMarkupsPlaneNode",
  roi: "vtkMRMLMarkupsROINode"
};

// logic/markups/measurements.ts
var sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
var norm = (a) => Math.hypot(a[0], a[1], a[2]);
function distance(a, b) {
  return norm(sub(a, b));
}
function polylineLength(points, closed = false) {
  if (points.length < 2) return 0;
  let L = 0;
  for (let i = 1; i < points.length; i++) L += distance(points[i], points[i - 1]);
  if (closed && points.length > 2) L += distance(points[0], points[points.length - 1]);
  return L;
}
function angleDeg(p0, p1, p2) {
  const a = sub(p0, p1), b = sub(p2, p1);
  const la = norm(a), lb = norm(b);
  if (la === 0 || lb === 0) return 0;
  const c = Math.max(-1, Math.min(1, dot(a, b) / (la * lb)));
  return Math.acos(c) * 180 / Math.PI;
}
function polygonArea(points) {
  if (points.length < 3) return 0;
  let nx = 0, ny = 0, nz = 0;
  for (let i = 0; i < points.length; i++) {
    const a = points[i], b = points[(i + 1) % points.length];
    nx += (a[1] - b[1]) * (a[2] + b[2]);
    ny += (a[2] - b[2]) * (a[0] + b[0]);
    nz += (a[0] - b[0]) * (a[1] + b[1]);
  }
  return norm([nx, ny, nz]) / 2;
}
function boxVolume(size) {
  return Math.abs(size[0] * size[1] * size[2]);
}
function measurementsFor(type, controlPoints, roiSize) {
  switch (type) {
    case "line":
      return controlPoints.length >= 2 ? [{ name: "length", value: distance(controlPoints[0], controlPoints[1]), units: "mm" }] : [];
    case "angle":
      return controlPoints.length >= 3 ? [{ name: "angle", value: angleDeg(controlPoints[0], controlPoints[1], controlPoints[2]), units: "deg" }] : [];
    case "curve":
      return [{ name: "length", value: polylineLength(controlPoints, false), units: "mm" }];
    case "closedCurve":
      return [
        { name: "length", value: polylineLength(controlPoints, true), units: "mm" },
        { name: "area", value: polygonArea(controlPoints), units: "mm2" }
      ];
    case "roi":
      return roiSize ? [{ name: "volume", value: boxVolume(roiSize), units: "mm3" }] : [];
    default:
      return [];
  }
}

// logic/markups/curve.ts
var POINTS_PER_SEGMENT = 10;
function fitOpen(x, y) {
  const size = x.length;
  const c = Array.from({ length: size }, () => [0, 0, 0, 0]);
  const w = new Array(size).fill(0);
  c[0][1] = 1;
  c[0][2] = 0;
  w[0] = 0;
  for (let k = 1; k < size - 1; k++) {
    const xlk = x[k] - x[k - 1], xlkp = x[k + 1] - x[k];
    c[k][0] = xlkp;
    c[k][1] = 2 * (xlkp + xlk);
    c[k][2] = xlk;
    w[k] = 3 * (xlkp * (y[k] - y[k - 1]) / xlk + xlk * (y[k + 1] - y[k]) / xlkp);
  }
  c[size - 1][0] = 0;
  c[size - 1][1] = 1;
  w[size - 1] = 0;
  c[0][2] = c[0][2] / c[0][1];
  w[0] = w[0] / c[0][1];
  c[size - 1][2] = 0;
  for (let k = 1; k < size; k++) {
    c[k][1] = c[k][1] - c[k][0] * c[k - 1][2];
    c[k][2] = c[k][2] / c[k][1];
    w[k] = (w[k] - c[k][0] * w[k - 1]) / c[k][1];
  }
  for (let k = size - 2; k >= 0; k--) w[k] = w[k] - c[k][2] * w[k + 1];
  let b = 0;
  for (let k = 0; k < size - 1; k++) {
    b = x[k + 1] - x[k];
    c[k][0] = y[k];
    c[k][1] = w[k];
    c[k][2] = 3 * (y[k + 1] - y[k]) / (b * b) - (w[k + 1] + 2 * w[k]) / b;
    c[k][3] = 2 * (y[k] - y[k + 1]) / (b * b * b) + (w[k + 1] + w[k]) / (b * b);
  }
  c[size - 1][0] = y[size - 1];
  c[size - 1][1] = w[size - 1];
  c[size - 1][2] = c[size - 2][2] + 3 * c[size - 2][3] * b;
  c[size - 1][3] = c[size - 2][3];
  return c;
}
function fitClosed(x, y) {
  const size = x.length, N = size - 1;
  const c = Array.from({ length: size }, () => [0, 0, 0, 0]);
  const w = new Array(size).fill(0);
  for (let k = 1; k < N; k++) {
    const xlk2 = x[k] - x[k - 1], xlkp2 = x[k + 1] - x[k];
    c[k][0] = xlkp2;
    c[k][1] = 2 * (xlkp2 + xlk2);
    c[k][2] = xlk2;
    w[k] = 3 * (xlkp2 * (y[k] - y[k - 1]) / xlk2 + xlk2 * (y[k + 1] - y[k]) / xlkp2);
  }
  const xlk = x[N] - x[N - 1], xlkp = x[1] - x[0];
  const aN = c[N][0] = xlkp, bN = c[N][1] = 2 * (xlkp + xlk), cN = c[N][2] = xlk;
  const dN = w[N] = 3 * (xlkp * (y[N] - y[N - 1]) / xlk + xlk * (y[1] - y[0]) / xlkp);
  c[0][2] = 0;
  w[0] = 0;
  c[0][3] = 1;
  for (let k = 1; k <= N; k++) {
    c[k][1] = c[k][1] - c[k][0] * c[k - 1][2];
    c[k][2] = c[k][2] / c[k][1];
    w[k] = (w[k] - c[k][0] * w[k - 1]) / c[k][1];
    c[k][3] = -1 * c[k][0] * c[k - 1][3] / c[k][1];
  }
  c[N][0] = 1;
  c[N][1] = 0;
  for (let k = N - 1; k > 0; k--) {
    c[k][0] = c[k][3] - c[k][2] * c[k + 1][0];
    c[k][1] = w[k] - c[k][2] * c[k + 1][1];
  }
  w[0] = w[N] = (dN - cN * c[1][1] - aN * c[N - 1][1]) / (bN + cN * c[1][0] + aN * c[N - 1][0]);
  for (let k = 1; k < N; k++) w[k] = c[k][0] * w[N] + c[k][1];
  let b = 0;
  for (let k = 0; k < N; k++) {
    b = x[k + 1] - x[k];
    c[k][0] = y[k];
    c[k][1] = w[k];
    c[k][2] = 3 * (y[k + 1] - y[k]) / (b * b) - (w[k + 1] + 2 * w[k]) / b;
    c[k][3] = 2 * (y[k] - y[k + 1]) / (b * b * b) + (w[k + 1] + w[k]) / (b * b);
  }
  c[N][0] = y[N];
  c[N][1] = w[N];
  c[N][2] = c[0][2];
  c[N][3] = c[0][3];
  return c;
}
function findIndex(intervals, size, t) {
  let i = 0;
  while (i < size - 2 && intervals[i + 1] <= t) i++;
  return i;
}
function evalAxis(coeffs, intervals, size, t) {
  const lo = intervals[0], hi = intervals[size - 1];
  t = t < lo ? lo : t > hi ? hi : t;
  const i = findIndex(intervals, size, t);
  const dt = t - intervals[i];
  const k = coeffs[i];
  return ((k[3] * dt + k[2]) * dt + k[1]) * dt + k[0];
}
function interpolateCurve(controlPoints, closed, pointsPerSegment = POINTS_PER_SEGMENT) {
  const n = controlPoints.length;
  if (n < 2) return controlPoints.map((p) => [...p]);
  const segments = closed ? n : n - 1;
  const total = pointsPerSegment * segments + 1;
  const L = closed ? n : n - 1;
  const axisCoeffs = [], axisIntervals = [], axisSize = [];
  for (let a = 0; a < 3; a++) {
    const y = controlPoints.map((p) => p[a]);
    if (closed) {
      const x = [];
      for (let i = 0; i < n; i++) x.push(i);
      x.push(n);
      const yy = [...y, y[0]];
      axisCoeffs[a] = fitClosed(x, yy);
      axisIntervals[a] = x;
      axisSize[a] = n + 1;
    } else {
      const x = [];
      for (let i = 0; i < n; i++) x.push(i);
      axisCoeffs[a] = fitOpen(x, y);
      axisIntervals[a] = x;
      axisSize[a] = n;
    }
  }
  const out = [];
  for (let i = 0; i < total; i++) {
    const u = i / (total - 1);
    const t = u * L;
    out.push([
      evalAxis(axisCoeffs[0], axisIntervals[0], axisSize[0], t),
      evalAxis(axisCoeffs[1], axisIntervals[1], axisSize[1], t),
      evalAxis(axisCoeffs[2], axisIntervals[2], axisSize[2], t)
    ]);
  }
  return out;
}

// render/vtk-camera.ts
var sub2 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
var scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
var cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]
];
var dot2 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
var norm2 = (a) => Math.hypot(a[0], a[1], a[2]);
var normalize = (a) => {
  const n = norm2(a) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
};
function rotateAboutAxis(v, axis2, deg) {
  const k = normalize(axis2);
  const t = deg * Math.PI / 180;
  const c = Math.cos(t), s = Math.sin(t);
  const kv = cross(k, v);
  const kd = dot2(k, v);
  return [
    v[0] * c + kv[0] * s + k[0] * kd * (1 - c),
    v[1] * c + kv[1] * s + k[1] * kd * (1 - c),
    v[2] * c + kv[2] * s + k[2] * kd * (1 - c)
  ];
}
var VtkCamera = class _VtkCamera {
  position;
  focalPoint;
  viewUp;
  viewAngle;
  // degrees (vtkCamera default 30)
  parallelProjection = false;
  parallelScale = 1;
  constructor(position = [0, 0, 1], focalPoint = [0, 0, 0], viewUp = [0, 1, 0], viewAngle = 30) {
    this.position = [...position];
    this.focalPoint = [...focalPoint];
    this.viewUp = [...viewUp];
    this.viewAngle = viewAngle;
  }
  /** Slicer's default 3D camera (vtkMRMLCameraNode): (0,500,0) -> origin, +S up, 30 deg. */
  static slicerDefault() {
    return new _VtkCamera([0, 500, 0], [0, 0, 0], [0, 0, 1], 30);
  }
  clone() {
    const c = new _VtkCamera(this.position, this.focalPoint, this.viewUp, this.viewAngle);
    c.parallelProjection = this.parallelProjection;
    c.parallelScale = this.parallelScale;
    return c;
  }
  get distance() {
    return norm2(sub2(this.focalPoint, this.position));
  }
  /** normalize(focalPoint - position) — vtkCamera::DirectionOfProjection. */
  get directionOfProjection() {
    return normalize(sub2(this.focalPoint, this.position));
  }
  /** Rows of the view transform, per vtkTransform::SetupCamera. */
  basis(viewUp = this.viewUp) {
    const back = normalize(sub2(this.position, this.focalPoint));
    const right = normalize(cross(viewUp, back));
    const up = cross(back, right);
    return { right, up, back };
  }
  /** vtkCamera::Azimuth — rotate position about viewUp through the focal point. */
  azimuth(deg) {
    const rel = sub2(this.position, this.focalPoint);
    this.position = add(this.focalPoint, rotateAboutAxis(rel, this.viewUp, deg));
  }
  /** vtkCamera::Elevation — rotate position about -right through the focal point.
   *  Returns the rotated view-up VTK uses internally (see class comment); callers that
   *  mirror Slicer follow with orthogonalizeViewUp(rotatedUp). */
  elevation(deg) {
    const axis2 = scale(this.basis().right, -1);
    const rotatedUp = rotateAboutAxis(this.viewUp, axis2, deg);
    const rel = sub2(this.position, this.focalPoint);
    this.position = add(this.focalPoint, rotateAboutAxis(rel, axis2, deg));
    return rotatedUp;
  }
  /** vtkCamera::OrthogonalizeViewUp — viewUp = row1 of the view transform. */
  orthogonalizeViewUp(usingUp = this.viewUp) {
    this.viewUp = this.basis(usingUp).up;
  }
  /** vtkCamera::Dolly — factor > 1 moves the camera toward the focal point. */
  dolly(factor) {
    if (factor <= 0) return;
    if (this.parallelProjection) {
      this.parallelScale = this.parallelScale / factor;
      return;
    }
    const d = this.distance / factor;
    const dop = this.directionOfProjection;
    this.position = sub2(this.focalPoint, scale(dop, d));
  }
  /** Translate both position and focal point (used by pan). */
  translate(v) {
    this.position = add(this.position, v);
    this.focalPoint = add(this.focalPoint, v);
  }
  /** Half-height of the view plane at the focal point (perspective). */
  focalPlaneHalfHeight() {
    return this.parallelProjection ? this.parallelScale : this.distance * Math.tan(this.viewAngle * Math.PI / 360);
  }
  /** Pan by a display-space delta, moving the world under the cursor 1:1 at focal depth.
   *  Equivalent to vtkMRMLCameraWidget::ProcessTranslate's focal-depth unprojection, but
   *  expressed directly in the camera basis (exact for a centred perspective view).
   *  dxDisplay/dyDisplay are in VTK display convention (y UP). */
  panByDisplayDelta(dxDisplay, dyDisplay, viewportWidth, viewportHeight) {
    const halfH = this.focalPlaneHalfHeight();
    const mmPerPixel = 2 * halfH / viewportHeight;
    const { right, up } = this.basis();
    const motion = add(scale(right, -dxDisplay * mmPerPixel), scale(up, -dyDisplay * mmPerPixel));
    this.translate(motion);
  }
  /** Project a world (RAS) point to display pixels (y DOWN, origin top-left) for a w×h viewport.
   *  Vertical-FOV perspective matching SceneRenderer.setCamera (perspectiveZO(fovy, w/h)). `depth`
   *  is the distance along the view direction (>0 in front of the camera). Used to hit-test
   *  screen-space markup glyphs. */
  worldToDisplay(p, w, h2) {
    const { right, up } = this.basis();
    const dop = this.directionOfProjection;
    const rel = sub2(p, this.position);
    const depth = dot2(rel, dop);
    const halfH = Math.max(1e-6, depth) * Math.tan(this.viewAngle * Math.PI / 360);
    const aspect = w / h2;
    const ndcx = dot2(rel, right) / (halfH * aspect);
    const ndcy = dot2(rel, up) / halfH;
    return { x: (ndcx * 0.5 + 0.5) * w, y: (0.5 - ndcy * 0.5) * h2, depth };
  }
  /** Inverse of worldToDisplay at a FIXED view-depth: the world point under display pixel (x,y)
   *  lying in the plane perpendicular to the view at `depth`. Dragging a 3D handle in this plane
   *  keeps its distance from the camera, so it tracks the cursor without depth ambiguity. */
  displayToWorldAtDepth(x, y, depth, w, h2) {
    const { right, up } = this.basis();
    const dop = this.directionOfProjection;
    const halfH = Math.max(1e-6, depth) * Math.tan(this.viewAngle * Math.PI / 360);
    const aspect = w / h2;
    const ndcx = x / w * 2 - 1;
    const ndcy = 1 - y / h2 * 2;
    const offset2 = add(scale(right, ndcx * halfH * aspect), scale(up, ndcy * halfH));
    return add(add(this.position, scale(dop, depth)), offset2);
  }
  /** vtkCamera-comparable snapshot for the harness. */
  state() {
    return {
      position: [...this.position],
      focalPoint: [...this.focalPoint],
      viewUp: [...this.viewUp],
      viewAngle: this.viewAngle,
      distance: this.distance
    };
  }
};

// render/fiber-field.ts
var PAL = 256;
var MAX_HITS = 4;
var MAX_CELLS = 16;
var LOOKBACK = 2.5;
var MAX_GRID_CELLS = 1 << 23;
function chessboardDistance(counts, nx, ny, nz) {
  const d = new Uint8Array(counts.length);
  for (let c = 0; c < d.length; c++) d[c] = counts[c] ? 0 : 255;
  for (const dir of [1, -1]) {
    for (let zi = 0; zi < nz; zi++) {
      const z = dir > 0 ? zi : nz - 1 - zi;
      for (let yi = 0; yi < ny; yi++) {
        const y = dir > 0 ? yi : ny - 1 - yi;
        for (let xi = 0; xi < nx; xi++) {
          const x = dir > 0 ? xi : nx - 1 - xi;
          const c = x + nx * (y + ny * z);
          let v = d[c];
          if (v === 0) continue;
          for (let dz = -1; dz <= 0; dz++) {
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                if (dz === 0 && (dy > 0 || dy === 0 && dx >= 0)) continue;
                const X = x + dir * dx, Y = y + dir * dy, Z = z + dir * dz;
                if (X < 0 || Y < 0 || Z < 0 || X >= nx || Y >= ny || Z >= nz) continue;
                const w = d[X + nx * (Y + ny * Z)] + 1;
                if (w < v) v = w;
              }
            }
          }
          d[c] = v;
        }
      }
    }
  }
  return d;
}
var FiberField = class {
  kind = "fib";
  bindingCount = 2;
  // segment/palette floats + grid u32s (storage buffers)
  usesSampler = false;
  intervalSampling = true;
  providesSkip = true;
  clippable;
  segmentCount;
  strandCount;
  indexCount;
  gridDims;
  cellMm;
  dev;
  fBuf;
  // [palette rgba x256][segment A (xyz, flags), B (xyz, bundle)]...
  uBuf;
  // [cell (offset, count | chessboard<<24)]...[segment indices]
  palette = new Float32Array(PAL * 4);
  lo;
  hi;
  radius;
  shade;
  opacity = 1;
  aoStrength;
  aoRadiusMm;
  aoDensityScale;
  aoDirs;
  aoSteps;
  haloStrength;
  haloWidth;
  constructor(dev, strands, opts = {}) {
    this.dev = dev;
    this.radius = opts.radius ?? 0.2;
    this.shade = opts.shade ?? [0.2, 0.65, 0.2, 96];
    this.aoStrength = Math.max(0, opts.aoStrength ?? 0);
    this.aoRadiusMm = opts.aoRadiusMm ?? 3;
    this.aoDensityScale = opts.aoDensityScale ?? 0.08;
    this.aoDirs = Math.max(1, Math.round(opts.aoDirections ?? 5));
    this.aoSteps = Math.max(1, Math.round(opts.aoSteps ?? 3));
    this.haloStrength = Math.max(0, opts.haloStrength ?? 0);
    this.haloWidth = opts.haloWidthMm ?? 0.5;
    this.clippable = opts.clippable ?? true;
    for (const [id, c] of Object.entries(opts.bundleColors ?? {})) {
      const i = Number(id);
      if (i >= 1 && i < PAL) this.palette.set(c, i * 4);
    }
    let maxSeg = 0;
    for (const s of strands) maxSeg += Math.max(0, Math.floor(s.points.length / 3) - 1);
    const seg = new Float32Array(maxSeg * 8);
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    const grow = (x, y, z) => {
      if (x < lo[0]) lo[0] = x;
      if (y < lo[1]) lo[1] = y;
      if (z < lo[2]) lo[2] = z;
      if (x > hi[0]) hi[0] = x;
      if (y > hi[1]) hi[1] = y;
      if (z > hi[2]) hi[2] = z;
    };
    let n = 0, used = 0;
    for (const s of strands) {
      const P = s.points, m = Math.floor(P.length / 3);
      if (m < 2) continue;
      const bundle = Math.min(PAL - 1, Math.max(1, Math.round(s.bundle ?? 1)));
      const first = n;
      let ax = P[0], ay = P[1], az = P[2];
      for (let i = 1; i < m; i++) {
        const bx = P[i * 3], by = P[i * 3 + 1], bz = P[i * 3 + 2];
        if (Math.hypot(bx - ax, by - ay, bz - az) < 1e-6) continue;
        const o = n * 8;
        seg[o] = ax;
        seg[o + 1] = ay;
        seg[o + 2] = az;
        seg[o + 4] = bx;
        seg[o + 5] = by;
        seg[o + 6] = bz;
        seg[o + 7] = bundle;
        grow(ax, ay, az);
        grow(bx, by, bz);
        ax = bx;
        ay = by;
        az = bz;
        n++;
      }
      for (let j = first; j < n; j++) seg[j * 8 + 3] = (j > first ? 1 : 0) | (j < n - 1 ? 2 : 0);
      if (n > first) used++;
    }
    if (n === 0) {
      lo.splice(0, 3, -1, -1, -1);
      hi.splice(0, 3, 1, 1, 1);
    }
    this.segmentCount = n;
    this.strandCount = used;
    const r = this.radius;
    const ext = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) + 2 * r;
    let cell = opts.cellMm ?? Math.max(ext / 96, 4 * r);
    let margin = 0, glo = [0, 0, 0], dims = [1, 1, 1];
    for (; ; ) {
      margin = r + 0.01 * cell;
      glo = [lo[0] - margin, lo[1] - margin, lo[2] - margin];
      dims = [0, 1, 2].map((a) => Math.max(1, Math.ceil((hi[a] + margin - glo[a]) / cell)));
      if (dims[0] * dims[1] * dims[2] <= MAX_GRID_CELLS) break;
      cell *= 1.25;
    }
    const [nx, ny, nz] = dims, ncell = nx * ny * nz;
    this.cellMm = cell;
    this.gridDims = dims;
    this.lo = glo;
    this.hi = [glo[0] + nx * cell, glo[1] + ny * cell, glo[2] + nz * cell];
    const reach2 = (margin + cell * Math.sqrt(3) / 2) ** 2;
    const cl = (v, hiI) => Math.min(hiI, Math.max(0, v));
    const visit = (i, fn) => {
      const o = i * 8;
      const ax = seg[o], ay = seg[o + 1], az = seg[o + 2], dx = seg[o + 4] - ax, dy = seg[o + 5] - ay, dz = seg[o + 6] - az;
      const dd = dx * dx + dy * dy + dz * dz;
      const x0 = cl(Math.floor((Math.min(ax, ax + dx) - margin - glo[0]) / cell), nx - 1), x1 = cl(Math.floor((Math.max(ax, ax + dx) + margin - glo[0]) / cell), nx - 1);
      const y0 = cl(Math.floor((Math.min(ay, ay + dy) - margin - glo[1]) / cell), ny - 1), y1 = cl(Math.floor((Math.max(ay, ay + dy) + margin - glo[1]) / cell), ny - 1);
      const z0 = cl(Math.floor((Math.min(az, az + dz) - margin - glo[2]) / cell), nz - 1), z1 = cl(Math.floor((Math.max(az, az + dz) + margin - glo[2]) / cell), nz - 1);
      for (let z = z0; z <= z1; z++) {
        const cz = glo[2] + (z + 0.5) * cell - az;
        for (let y = y0; y <= y1; y++) {
          const cy = glo[1] + (y + 0.5) * cell - ay;
          for (let x = x0; x <= x1; x++) {
            const cx = glo[0] + (x + 0.5) * cell - ax;
            const h2 = Math.min(1, Math.max(0, (cx * dx + cy * dy + cz * dz) / dd));
            const ex = cx - dx * h2, ey = cy - dy * h2, ez = cz - dz * h2;
            if (ex * ex + ey * ey + ez * ez <= reach2) fn(x + nx * (y + ny * z));
          }
        }
      }
    };
    const counts = new Uint32Array(ncell);
    for (let i = 0; i < n; i++) visit(i, (c) => {
      counts[c]++;
    });
    let nidx = 0;
    for (let c = 0; c < ncell; c++) nidx += counts[c];
    this.indexCount = nidx;
    const u = new Uint32Array(2 * ncell + Math.max(1, nidx));
    let at = 2 * ncell;
    for (let c = 0; c < ncell; c++) {
      u[2 * c] = at;
      at += counts[c];
    }
    const fill = new Uint32Array(ncell);
    for (let i = 0; i < n; i++) visit(i, (c) => {
      u[u[2 * c] + fill[c]++] = i;
    });
    const cheb = chessboardDistance(counts, nx, ny, nz);
    for (let c = 0; c < ncell; c++) {
      if (counts[c] >= 1 << 24) throw new Error(`FiberField: ${counts[c]} capsules in one grid cell \u2014 pass a smaller cellMm`);
      u[2 * c + 1] = counts[c] | cheb[c] << 24;
    }
    const f = new Float32Array((PAL + 2 * n) * 4);
    f.set(this.palette, 0);
    f.set(seg.subarray(0, n * 8), PAL * 4);
    this.fBuf = dev.createBuffer({ size: f.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.fBuf, 0, f);
    this.uBuf = dev.createBuffer({ size: u.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.uBuf, 0, u);
  }
  /** Recolour one bundle live (a palette write — no rebuild, no bind-group churn). */
  setBundleColor(id, rgba) {
    if (id < 1 || id >= PAL) return;
    this.palette.set(rgba, id * 4);
    this.dev.queue.writeBuffer(this.fBuf, id * 16, this.palette.subarray(id * 4, id * 4 + 4));
  }
  bundleColor(id) {
    return Array.from(this.palette.subarray(id * 4, id * 4 + 4));
  }
  /** Field-level opacity multiplier; caller does scene.syncUniforms(). */
  setOpacity(o) {
    this.opacity = Math.max(0, Math.min(1, o));
  }
  /** Live AO tuning (strength/radius/density are uniform-resident — no rebuild). The sample PATTERN
   *  is baked into the shader, so changing directions/steps needs a new field. */
  setAO(strength, radiusMm, densityScale) {
    this.aoStrength = Math.max(0, strength);
    if (radiusMm !== void 0) this.aoRadiusMm = radiusMm;
    if (densityScale !== void 0) this.aoDensityScale = densityScale;
  }
  /** Phong constants [ka, kd, ks, shininess], live (uniform-resident — no rebuild), so a demo can
   *  tune how bright the tubes read without rebuilding the grid. */
  setShade(shade) {
    this.shade = [shade[0], shade[1], shade[2], shade[3]];
  }
  get shading() {
    return [this.shade[0], this.shade[1], this.shade[2], this.shade[3]];
  }
  /** Depth-dependent halo strength/width, live (uniform-resident — no rebuild). */
  setHalo(strength, widthMm) {
    this.haloStrength = Math.max(0, Math.min(1, strength));
    if (widthMm !== void 0) this.haloWidth = widthMm;
  }
  get halo() {
    return { strength: this.haloStrength, widthMm: this.haloWidth };
  }
  get ao() {
    return { strength: this.aoStrength, radiusMm: this.aoRadiusMm, densityScale: this.aoDensityScale, dirs: this.aoDirs, steps: this.aoSteps };
  }
  destroy() {
    this.fBuf.destroy();
    this.uBuf.destroy();
  }
  uniformFloats() {
    return 24;
  }
  // lo + dims + hi + shade + params + halo, 4 each
  aabb() {
    return [this.lo, this.hi];
  }
  /** Tubes need no fine step (crossings are found per interval), so this only caps how coarse the
   *  march may get before intervals walk many cells. */
  sampleStep() {
    return this.cellMm;
  }
  structMembers(s) {
    return [
      `  fib${s}_lo : vec4<f32>,`,
      // grid origin xyz, cell mm
      `  fib${s}_dims : vec4<f32>,`,
      // nx, ny, nz, _
      `  fib${s}_hi : vec4<f32>,`,
      // grid max xyz, tube radius
      `  fib${s}_shade : vec4<f32>,`,
      // ka, kd, ks, shininess
      `  fib${s}_params : vec4<f32>,`,
      // opacity, ao strength, ao radius mm, ao density scale
      `  fib${s}_halo : vec4<f32>,`
      // halo strength, halo width mm, _, _
    ].join("\n");
  }
  declareBindings(s, base) {
    return [
      `@group(0) @binding(${base}) var<storage, read> fib${s}_f : array<vec4<f32>>;`,
      `@group(0) @binding(${base + 1}) var<storage, read> fib${s}_u : array<u32>;`
    ].join("\n");
  }
  bindEntries(_s, base) {
    return [
      { binding: base, resource: { buffer: this.fBuf } },
      { binding: base + 1, resource: { buffer: this.uBuf } }
    ];
  }
  skipWGSL(s) {
    return (
      /* wgsl */
      `
fn skip_fib${s}(wp : vec3<f32>) -> f32 {
  let lo = u_material.fib${s}_lo.xyz; let cell = u_material.fib${s}_lo.w;
  let hi = u_material.fib${s}_hi.xyz;
  let dims = vec3<i32>(u_material.fib${s}_dims.xyz);
  let o = max(lo - wp, wp - hi);
  var d = length(max(o, vec3<f32>(0.0)));
  if (d <= 0.0) {
    let g = (wp - lo) / cell;
    let ci = clamp(vec3<i32>(floor(g)), vec3<i32>(0), dims - vec3<i32>(1));
    let k = f32(fib${s}_u[2u * u32(ci.x + dims.x * (ci.y + dims.y * ci.z)) + 1u] >> 24u);
    if (k < 1.0) { return 0.0; }
    let f = clamp(g - vec3<f32>(ci), vec3<f32>(0.0), vec3<f32>(1.0));
    let edge = min(min(min(f.x, 1.0 - f.x), min(f.y, 1.0 - f.y)), min(f.z, 1.0 - f.z));
    d = (k - 1.0 + edge) * cell;
  }
  return max(d - ${LOOKBACK.toFixed(1)} * max(u_material.scene.x, 1e-3), 0.0);
}`
    );
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
// Entry distance of the ray (ro, unit rd) into the capsule [pa, pb] of radius r (Quilez), or -1 on a
// miss or when ro already lies inside (the entry was behind ro).
fn fib_cap${s}(ro : vec3<f32>, rd : vec3<f32>, pa : vec3<f32>, pb : vec3<f32>, r : f32) -> f32 {
  let ba = pb - pa; let oa = ro - pa;
  let baba = dot(ba, ba); let bard = dot(ba, rd); let baoa = dot(ba, oa);
  let a = baba - bard * bard;
  var cap = pa;
  if (a > 1e-7 * baba) {
    let b = baba * dot(rd, oa) - baoa * bard;
    let c = baba * dot(oa, oa) - baoa * baoa - r * r * baba;
    let h = b * b - a * c;
    if (h < 0.0) { return -1.0; }            // misses the infinite cylinder, so the capsule too
    let t = (-b - sqrt(h)) / a;
    let y = baoa + t * bard;
    if (y > 0.0 && y < baba) { return t; }  // the cylindrical body
    cap = select(pb, pa, y <= 0.0);
  } else {
    cap = select(pb, pa, bard > 0.0);        // ray parallel to the axis: the near end cap
  }
  let oc = ro - cap;
  let b2 = dot(rd, oc);
  let h2 = b2 * b2 - (dot(oc, oc) - r * r);
  if (h2 < 0.0) { return -1.0; }
  return -b2 - sqrt(h2);
}
fn fib_dseg${s}(p : vec3<f32>, a : vec3<f32>, b : vec3<f32>) -> f32 {
  let ba = b - a;
  return length(p - a - ba * clamp(dot(p - a, ba) / dot(ba, ba), 0.0, 1.0));
}
// Closest approach between the ray and a segment: returns (distance, ray distance at that point).
// This is what the halo band needs \u2014 the radial distance where the ray passes NEAREST the tube. (An
// intersection against an inflated radius cannot answer it: its entry point always sits exactly on
// the inflated surface, so every halo measured the same distance and cancelled itself out.)
fn fib_rayseg${s}(ro : vec3<f32>, rd : vec3<f32>, a : vec3<f32>, b : vec3<f32>) -> vec2<f32> {
  let ba = b - a;
  let w0 = ro - a;
  let bb = dot(rd, ba);
  let cc = dot(ba, ba);
  let dd = dot(rd, w0);
  let ee = dot(ba, w0);
  let u = clamp((ee - bb * dd) / max(cc - bb * bb, 1e-8), 0.0, 1.0);
  let p = a + ba * u;
  let t = max(dot(p - ro, rd), 0.0);
  return vec2<f32>(length(ro + rd * t - p), t);
}
// Line density at p, straight from the grid's per-cell capsule count \u2014 the occupancy structure the
// march already needs. No depth buffer, no normals, and occluders off-screen or behind the nearest
// surface count exactly the same as visible ones.
fn fib_density${s}(p : vec3<f32>) -> f32 {
  let lo = u_material.fib${s}_lo.xyz; let cell = u_material.fib${s}_lo.w;
  let dims = vec3<i32>(u_material.fib${s}_dims.xyz);
  let g = vec3<i32>(floor((p - lo) / cell));
  if (any(g < vec3<i32>(0)) || any(g >= dims)) { return 0.0; }
  let cnt = fib${s}_u[2u * u32(g.x + dims.x * (g.y + dims.y * g.z)) + 1u] & 0xFFFFFFu;
  return clamp(f32(cnt) * u_material.fib${s}_params.w, 0.0, 1.0);
}
// Hemisphere occlusion about the surface normal, with a quadratic falloff so near occluders dominate
// (LineAO's weighting) and a floor so nothing goes fully black \u2014 dark holes read as missing data.
fn fib_ao${s}(q : vec3<f32>, n : vec3<f32>, r : f32) -> f32 {
  let strength = u_material.fib${s}_params.y;
  if (strength <= 0.0) { return 1.0; }
  let R = max(u_material.fib${s}_params.z, 1e-3);
  let up = select(vec3<f32>(0.0, 0.0, 1.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.z) > 0.9);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  let base = q + n * (3.0 * r);      // bias off the tube's own surface
  var occ = 0.0;
  var wsum = 0.0;
  for (var d = 0; d < ${this.aoDirs}; d = d + 1) {
    var dir = n;
    if (d > 0) {
      let a = 6.2831853 * f32(d - 1) / f32(${Math.max(1, this.aoDirs - 1)});
      dir = normalize(n * 0.57 + (t * cos(a) + b * sin(a)) * 0.82);
    }
    for (var k = 1; k <= ${this.aoSteps}; k = k + 1) {
      let dist = R * f32(k) / f32(${this.aoSteps});
      let w = 1.0 / (1.0 + 4.0 * (dist / R) * (dist / R));
      occ += w * fib_density${s}(base + dir * dist);
      wsum += w;
    }
  }
  return clamp(1.0 - strength * (occ / max(wsum, 1e-6)), 0.12, 1.0);
}
fn sample_field_fib${s}(wp_world : vec3<f32>, rd : vec3<f32>, seg : f32) -> vec4<f32> {
  let wp = transform_point_fib${s}(wp_world);
  let lo = u_material.fib${s}_lo.xyz; let cell = u_material.fib${s}_lo.w;
  let hi = u_material.fib${s}_hi.xyz; let r = u_material.fib${s}_hi.w;
  let dims = vec3<i32>(u_material.fib${s}_dims.xyz);
  let len = min(seg, ${LOOKBACK.toFixed(1)} * max(u_material.scene.x, 1e-3));
  if (!(len > 0.0)) { return vec4<f32>(0.0); }
  // The interval runs from q0 (t = 0, excluded) to wp (t = len, included), clipped to the grid.
  let q0 = wp - rd * len;
  let axis_ok = abs(rd) > vec3<f32>(1e-8);
  let inv = select(vec3<f32>(1e30), vec3<f32>(1.0) / rd, axis_ok);
  let ta = (lo - q0) * inv; let tb = (hi - q0) * inv;
  let t0 = max(max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z)), 0.0);
  let t1 = min(min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z)), len);
  if (t1 <= t0) { return vec4<f32>(0.0); }
  // 3D-DDA through the cells the interval crosses (Amanatides-Woo). A crossing counts only in the
  // cell whose stretch (tc, te] of the interval contains it, so a capsule listed in several of the
  // walked cells is still counted once.
  let tn = t0 + min(1e-3 * cell, 0.5 * (t1 - t0));
  var ci = clamp(vec3<i32>(floor((q0 + rd * tn - lo) / cell)), vec3<i32>(0), dims - vec3<i32>(1));
  let pos = rd > vec3<f32>(0.0);
  let stp = select(vec3<i32>(-1), vec3<i32>(1), pos);
  let tdelta = abs(inv) * cell;
  let face = lo + (vec3<f32>(ci) + select(vec3<f32>(0.0), vec3<f32>(1.0), pos)) * cell;
  var tmax = select(vec3<f32>(1e30), (face - q0) * inv, axis_ok);
  let ka = u_material.fib${s}_shade.x; let kd = u_material.fib${s}_shade.y;
  let ks = u_material.fib${s}_shade.z; let sh = u_material.fib${s}_shade.w;
  let fop = u_material.fib${s}_params.x;
  var ht : array<f32, ${MAX_HITS}>;
  var hc : array<vec4<f32>, ${MAX_HITS}>;
  var nh = 0;
  var tc = t0;
  for (var it = 0; it < ${MAX_CELLS}; it = it + 1) {
    let tx = min(min(tmax.x, tmax.y), tmax.z);
    let te = min(tx, t1);
    let cidx = u32(ci.x + dims.x * (ci.y + dims.y * ci.z));
    let off = fib${s}_u[2u * cidx];
    let cnt = fib${s}_u[2u * cidx + 1u] & 0xFFFFFFu;
    for (var k = 0u; k < cnt; k = k + 1u) {
      let si = fib${s}_u[off + k];
      let A = fib${s}_f[${PAL}u + 2u * si];
      let B = fib${s}_f[${PAL + 1}u + 2u * si];
      let th = fib_cap${s}(q0, rd, A.xyz, B.xyz, r);
      if (th <= tc || th > te) {
        // The ray missed this tube here. If halos are on, check whether it passed close enough to sit
        // in the tube's halo band, measured at the ray's CLOSEST APPROACH to the segment.
        let hs = u_material.fib${s}_halo.x;
        if (hs <= 0.0) { continue; }
        let hw = max(u_material.fib${s}_halo.y, 1e-4);
        let ca = fib_rayseg${s}(q0, rd, A.xyz, B.xyz);   // (radial distance, ray distance)
        if (ca.x <= r || ca.x >= r + hw) { continue; }
        if (ca.y <= tc || ca.y > te) { continue; }
        let ramp = clamp(1.0 - (ca.x - r) / hw, 0.0, 1.0);   // darkest hugging the tube
        // Scale by the tube's OWN opacity \u2014 the same pal.a * fop the lit surface uses below. A halo
        // is the tube occluding what is behind it, so a group dialled down must darken proportionally
        // less and a group switched off must not darken at all. (It used to emit full-strength black
        // regardless, so a hidden group still cast shadows over everything behind it.) Read after the
        // band rejects above, so a ray that misses the halo never pays for the palette fetch.
        let hop = clamp(fib${s}_f[u32(B.w + 0.5)].a * fop, 0.0, 1.0);
        let ha = clamp(hs * ramp * ramp * hop, 0.0, 1.0);
        if (ha <= 0.004) { continue; }
        if (nh == ${MAX_HITS} && ca.y >= ht[${MAX_HITS - 1}]) { continue; }
        // Black, premultiplied, at the tube's own depth: front-to-back compositing then occludes
        // whatever lies behind it, which is what separates bundles \u2014 and leaves nearer tubes alone.
        var j = min(nh, ${MAX_HITS - 1});
        loop {
          if (j == 0 || ht[j - 1] <= ca.y) { break; }
          ht[j] = ht[j - 1]; hc[j] = hc[j - 1]; j = j - 1;
        }
        ht[j] = ca.y; hc[j] = vec4<f32>(0.0, 0.0, 0.0, ha);
        nh = min(nh + 1, ${MAX_HITS});
        continue;
      }
      if (nh == ${MAX_HITS} && th >= ht[${MAX_HITS - 1}]) { continue; }
      let q = q0 + rd * th;
      let ba = B.xyz - A.xyz;
      let y = dot(q - A.xyz, ba) / dot(ba, ba);
      // Keep only crossings on the strand's capsule-UNION surface (see the header).
      let flags = u32(A.w + 0.5);
      if ((flags & 2u) != 0u) {
        if (y >= 1.0) { continue; }
        if (fib_dseg${s}(q, B.xyz, fib${s}_f[${PAL + 1}u + 2u * (si + 1u)].xyz) < r * 0.9999) { continue; }
      }
      if ((flags & 1u) != 0u && fib_dseg${s}(q, fib${s}_f[${PAL}u + 2u * (si - 1u)].xyz, A.xyz) < r * 0.9999) { continue; }
      let pal = fib${s}_f[u32(B.w + 0.5)];
      let op = clamp(pal.a * fop, 0.0, 1.0);
      if (op <= 0.0) { continue; }
      // Headlight Phong on the analytic tube normal.
      let nrm = normalize(q - (A.xyz + ba * clamp(y, 0.0, 1.0)));
      let ldn = max(dot(nrm, -rd), 0.0);
      let refl = normalize(2.0 * ldn * nrm + rd);
      let rdv = max(dot(refl, -rd), 0.0);
      let ao = fib_ao${s}(q, nrm, r);
      let lit = pal.rgb * ((ka + kd * ldn) * ao) + vec3<f32>(ks * pow(rdv, sh));
      let col = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
      var j = min(nh, ${MAX_HITS - 1});       // insertion, nearest first (the farthest drops off)
      loop {
        if (j == 0 || ht[j - 1] <= th) { break; }
        ht[j] = ht[j - 1]; hc[j] = hc[j - 1]; j = j - 1;
      }
      ht[j] = th; hc[j] = vec4<f32>(col * op, op);
      nh = min(nh + 1, ${MAX_HITS});
    }
    if (tx >= t1) { break; }
    tc = tx;
    if (tmax.x <= tmax.y && tmax.x <= tmax.z) { ci.x = ci.x + stp.x; tmax.x = tmax.x + tdelta.x; }
    else if (tmax.y <= tmax.z) { ci.y = ci.y + stp.y; tmax.y = tmax.y + tdelta.y; }
    else { ci.z = ci.z + stp.z; tmax.z = tmax.z + tdelta.z; }
    if (any(ci < vec3<i32>(0)) || any(ci >= dims)) { break; }
  }
  var acc = vec4<f32>(0.0);
  for (var j = 0; j < nh; j = j + 1) { acc = acc + (1.0 - acc.a) * hc[j]; }
  return acc;
}`
    );
  }
  fillUniforms(out, off) {
    out[off + 0] = this.lo[0];
    out[off + 1] = this.lo[1];
    out[off + 2] = this.lo[2];
    out[off + 3] = this.cellMm;
    out[off + 4] = this.gridDims[0];
    out[off + 5] = this.gridDims[1];
    out[off + 6] = this.gridDims[2];
    out[off + 8] = this.hi[0];
    out[off + 9] = this.hi[1];
    out[off + 10] = this.hi[2];
    out[off + 11] = this.radius;
    out[off + 12] = this.shade[0];
    out[off + 13] = this.shade[1];
    out[off + 14] = this.shade[2];
    out[off + 15] = this.shade[3];
    out[off + 16] = this.opacity;
    out[off + 17] = this.aoStrength;
    out[off + 18] = this.aoRadiusMm;
    out[off + 19] = this.aoDensityScale;
    out[off + 20] = this.haloStrength;
    out[off + 21] = this.haloWidth;
  }
};

// render/zarr.ts
var ZDT = {
  "<f4": Float32Array,
  "<f8": Float64Array,
  "<i4": Int32Array,
  "<u4": Uint32Array,
  "<i2": Int16Array,
  "<u2": Uint16Array,
  "|i1": Int8Array,
  "|u1": Uint8Array,
  "<i1": Int8Array,
  "<u1": Uint8Array
};
async function inflateDeflate(buf) {
  const ds = new DecompressionStream("deflate");
  return await new Response(new Response(buf).body.pipeThrough(ds)).arrayBuffer();
}
var blobFetch = (url) => fetch(url);
function setBlobFetch(f) {
  blobFetch = f ?? ((url) => fetch(url));
}
function getBlobFetch() {
  return blobFetch;
}
async function fetchZarrVolume(blobBase, z, onBytes, concurrency = 12) {
  const zv = await fetchZarrVolumeNative(blobBase, z, onBytes, concurrency);
  const data = zv.data instanceof Float32Array ? zv.data : Float32Array.from(zv.data);
  return { data, dims: zv.dims, range: zv.range };
}
async function fetchZarrVolumeNative(blobBase, z, onBytes, concurrency = 12) {
  const Ctor = ZDT[z.dtype] ?? Int16Array;
  const [nz, ny, nx] = z.shape, [cz, cy, cx] = z.chunks, [ncz, ncy, ncx] = z.chunkGrid;
  const hashes = z.chunkHashes;
  const posBase = blobBase + z.dir + "/" + z.dataset + "/";
  const chunkUrl = (kk, jj, ii) => hashes ? blobBase + hashes[kk + "." + jj + "." + ii] : posBase + kk + "." + jj + "." + ii;
  const out = new Ctor(nz * ny * nx);
  let lo = Infinity, hi = -Infinity;
  const jobs = [];
  for (let kk = 0; kk < ncz; kk++) for (let jj = 0; jj < ncy; jj++) for (let ii = 0; ii < ncx; ii++) jobs.push([kk, jj, ii]);
  let idx = 0;
  const worker = async () => {
    while (idx < jobs.length) {
      const [kk, jj, ii] = jobs[idx++];
      const resp = await blobFetch(chunkUrl(kk, jj, ii));
      let gz;
      if (resp.body && onBytes) {
        const parts = [];
        const rd = resp.body.getReader();
        let total = 0;
        for (; ; ) {
          const { done, value } = await rd.read();
          if (done) break;
          parts.push(value);
          total += value.byteLength;
          onBytes(value.byteLength);
        }
        const all = new Uint8Array(total);
        let o = 0;
        for (const p of parts) {
          all.set(p, o);
          o += p.byteLength;
        }
        gz = all.buffer;
      } else {
        gz = await resp.arrayBuffer();
        onBytes?.(gz.byteLength);
      }
      const chunk = new Ctor(await inflateDeflate(gz));
      const z0 = kk * cz, y0 = jj * cy, x0 = ii * cx;
      const zw = Math.min(cz, nz - z0), yw = Math.min(cy, ny - y0), xw = Math.min(cx, nx - x0);
      for (let zz = 0; zz < zw; zz++) {
        for (let yy = 0; yy < yw; yy++) {
          const src = (zz * cy + yy) * cx;
          const dst = ((z0 + zz) * ny + (y0 + yy)) * nx + x0;
          for (let xx = 0; xx < xw; xx++) {
            const v = chunk[src + xx];
            out[dst + xx] = v;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
          }
        }
      }
    }
  };
  await Promise.all(Array.from({ length: Math.min(concurrency, jobs.length) }, worker));
  return { data: out, dtype: z.dtype, dims: [nx, ny, nz], range: [lo, hi] };
}

// logic/hierarchy.ts
function parentFolderId(node) {
  return (node?.refs?.folder ?? [])[0];
}
function folderChain(node, nodes) {
  const out = [];
  const seen = /* @__PURE__ */ new Set();
  let cur = parentFolderId(node);
  while (cur && !seen.has(cur)) {
    seen.add(cur);
    out.push(cur);
    cur = parentFolderId(nodes.get(cur));
  }
  return out;
}
function effectiveVisible(node, nodes, own) {
  if (!node) return false;
  const self = own ?? node.visible !== false;
  if (!self) return false;
  for (const fid of folderChain(node, nodes)) {
    const f = nodes.get(fid);
    if (f && f.type === "folder" && f.visible === false) return false;
  }
  return true;
}

// render/fiber-manager.ts
var GOLDEN = 0.6180339887498949;
var PAL_MAX = 255;
var FiberDisplayableManager = class {
  constructor(dev, opts = {}) {
    this.dev = dev;
    this.opts = opts;
  }
  interestedTypes = ["mesh", "modelDisplay", "folder"];
  meshes = /* @__PURE__ */ new Map();
  displays = /* @__PURE__ */ new Map();
  geom = /* @__PURE__ */ new Map();
  loading = /* @__PURE__ */ new Set();
  blobBaseHref = "";
  field;
  built = "";
  // signature of what the current field was built from
  slots = /* @__PURE__ */ new Map();
  // mesh id -> palette id
  timer;
  scene;
  /** Numbers for the status line / tests. */
  stats = { bundles: 0, strands: 0, capsules: 0, fraction: 1 };
  onNodeAdded(node, scene) {
    this.scene = scene;
    this.blobBaseHref = scene.blobBase();
    if (node.type === "mesh") {
      if (node.lines && node.lineOffsets && node.points) {
        this.meshes.set(node.id, node);
        void this.ensureGeom(node);
      } else if (this.meshes.delete(node.id)) this.geom.delete(node.id);
    } else if (node.type === "modelDisplay") this.displays.set(node.id, node);
    this.schedule();
  }
  onNodeRemoved(id) {
    this.meshes.delete(id);
    this.displays.delete(id);
    this.geom.delete(id);
    this.schedule();
  }
  onSceneClosed(scene) {
    this.meshes.clear();
    this.displays.clear();
    this.geom.clear();
    this.slots.clear();
    this.field = void 0;
    this.built = "";
    scene.view?.removeField("fibers");
  }
  /** The display node that decides how this bundle looks: the first VISIBLE one (SlicerDMRI keeps a
   *  line, a tube and a glyph display per bundle; usually only the line display is on). */
  displayFor(mesh) {
    const ids = mesh.refs?.display ?? [];
    let first;
    for (const id of ids) {
      const d = this.displays.get(id);
      if (!d) continue;
      first ??= d;
      if (d.visible !== false) return d;
    }
    return first;
  }
  async ensureGeom(mesh) {
    const key = `${mesh.points}|${mesh.lines}|${mesh.lineOffsets}`;
    if (this.geom.get(mesh.id)?.key === key || this.loading.has(mesh.id)) return;
    this.loading.add(mesh.id);
    try {
      const get = (h2) => getBlobFetch()(new URL(h2, this.blobBaseHref).href).then((r) => {
        if (!r.ok) throw new Error(`${r.status} fetching ${h2}`);
        return r.arrayBuffer();
      });
      const [p, l, o] = await Promise.all([get(mesh.points), get(mesh.lines), get(mesh.lineOffsets)]);
      this.geom.set(mesh.id, { key, points: new Float32Array(p), conn: new Uint32Array(l), offsets: new Uint32Array(o) });
    } catch (e) {
      console.warn("[fibers]", mesh.id, e.message);
    } finally {
      this.loading.delete(mesh.id);
    }
    this.schedule();
  }
  schedule() {
    if (this.timer !== void 0) return;
    this.timer = setTimeout(() => {
      this.timer = void 0;
      this.refresh();
    }, 60);
  }
  /** Colour + opacity of a bundle's palette slot: display colour, display opacity, and alpha 0 when the
   *  bundle, its display or any folder above it is hidden. */
  rgbaFor(mesh) {
    const d = this.displayFor(mesh);
    const col = d?.color ?? [0.8, 0.8, 0.8, 1];
    const shown = this.scene ? effectiveVisible(mesh, this.scene.nodes, d ? d.visible !== false : true) : d?.visible !== false;
    const alpha = shown ? d?.opacity ?? 1 : 0;
    return [col[0], col[1], col[2], alpha];
  }
  refresh() {
    const view = this.scene?.view;
    if (!view) return;
    const ready = [...this.meshes.values()].filter((m) => this.geom.get(m.id)?.key === `${m.points}|${m.lines}|${m.lineOffsets}`);
    if (!ready.length) {
      if (this.field) {
        this.field = void 0;
        this.built = "";
        view.removeField("fibers");
      }
      this.stats = { bundles: 0, strands: 0, capsules: 0, fraction: 1 };
      return;
    }
    for (const m of ready) if (!this.slots.has(m.id)) this.slots.set(m.id, this.nextSlot());
    const sig = ready.map((m) => `${m.id}:${this.geom.get(m.id).key}:${this.slots.get(m.id)}`).join("\n") + `
${this.radiusFor(ready)}`;
    if (sig !== this.built || !this.field) {
      this.build(ready, view);
      this.built = sig;
    } else {
      for (const m of ready) this.field.setBundleColor(this.slots.get(m.id), this.rgbaFor(m));
      view.redraw();
    }
  }
  nextSlot() {
    const used = new Set(this.slots.values());
    for (let i = 1; i <= PAL_MAX; i++) if (!used.has(i)) return i;
    return PAL_MAX;
  }
  /** One radius for the field: a visible tube display's radius, else the line-display default. */
  radiusFor(ready) {
    const radii = [];
    for (const m of ready) {
      const d = this.displayFor(m);
      if (d && d.visible !== false && typeof d.tubeRadius === "number" && d.representation === "surface") radii.push(d.tubeRadius);
    }
    if (!radii.length) return this.opts.lineRadiusMm ?? 0.2;
    radii.sort((a, b) => a - b);
    return radii[radii.length >> 1];
  }
  build(ready, view) {
    const budget = this.opts.maxCapsules ?? 15e5;
    let total = 0;
    for (const m of ready) {
      const g = this.geom.get(m.id);
      total += Math.max(0, g.conn.length - (g.offsets.length - 1));
    }
    const fraction = total > budget ? budget / total : 1;
    const strands = [];
    const colors = {};
    let capsules = 0;
    for (const m of ready) {
      const g = this.geom.get(m.id), slot = this.slots.get(m.id);
      colors[slot] = this.rgbaFor(m);
      const n = g.offsets.length - 1;
      for (let i = 0; i < n; i++) {
        if (fraction < 1 && i * GOLDEN % 1 >= fraction) continue;
        const a = g.offsets[i], b = g.offsets[i + 1];
        if (b - a < 2) continue;
        const pts = new Float32Array((b - a) * 3);
        for (let k = a, j = 0; k < b; k++, j += 3) {
          const p = g.conn[k] * 3;
          pts[j] = g.points[p];
          pts[j + 1] = g.points[p + 1];
          pts[j + 2] = g.points[p + 2];
        }
        strands.push({ points: pts, bundle: slot });
        capsules += b - a - 1;
      }
    }
    this.field = new FiberField(this.dev, strands, {
      radius: this.radiusFor(ready),
      bundleColors: colors,
      // the tracts demo's tuned look (render/demos/tracts-scene.ts): brighter shading than the field's
      // default because a mass of sub-pixel tubes is lit at grazing angles, object-space occlusion for the
      // regional sense of depth, light halos so neighbouring strands separate instead of matting.
      shade: [0.45, 1.1, 0.3, 48],
      aoStrength: 0.7,
      aoRadiusMm: 2,
      aoDensityScale: 0.012,
      haloStrength: 0.4,
      haloWidthMm: 0.5
    });
    this.stats = { bundles: ready.length, strands: strands.length, capsules, fraction };
    view.setField("fibers", this.field);
  }
};

// render/slice-plane-field.ts
var SlicePlaneField = class {
  kind = "slice";
  bindingCount = 1;
  // shared volume texture (3d)
  clippable = false;
  // a dropped slice isn't cropped by ROI clip planes
  providesSkip = true;
  volTex;
  o;
  halfThick;
  normScale;
  constructor(volTex, opts) {
    this.volTex = volTex;
    this.o = opts;
    this.halfThick = opts.halfThick ?? 0.5;
    this.normScale = opts.normScale ?? 1;
  }
  /** Hot update: re-place the plane (scroll/pan/zoom) and/or re-window. Repacked on the next syncUniforms(). */
  setPlane(opts) {
    this.o = { ...this.o, ...opts };
    if (opts.halfThick !== void 0) this.halfThick = opts.halfThick;
  }
  setClim(lo, hi) {
    this.o.clim = [lo, hi];
  }
  uniformFloats() {
    return 36;
  }
  // mat4(16) + origin/thick(4) + normal(4) + uAxis/extU(4) + vAxis/extV(4) + clim(4)
  sampleStep() {
    return Math.max(0.25, this.halfThick);
  }
  aabb() {
    const { origin: c, uAxis: u, vAxis: v, normal: n, halfExtU: hu, halfExtV: hv } = this.o;
    const t = this.halfThick;
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (const su of [-1, 1]) for (const sv of [-1, 1]) for (const sn of [-1, 1]) {
      for (let a = 0; a < 3; a++) {
        const p = c[a] + su * hu * u[a] + sv * hv * v[a] + sn * t * n[a];
        if (p < lo[a]) lo[a] = p;
        if (p > hi[a]) hi[a] = p;
      }
    }
    return [lo, hi];
  }
  structMembers(s) {
    return [
      `  slice${s}_p2t : mat4x4<f32>,`,
      `  slice${s}_origin : vec4<f32>,`,
      // ox,oy,oz, halfThick
      `  slice${s}_normal : vec4<f32>,`,
      // nx,ny,nz, _
      `  slice${s}_u : vec4<f32>,`,
      // ux,uy,uz, halfExtU
      `  slice${s}_v : vec4<f32>,`,
      // vx,vy,vz, halfExtV
      `  slice${s}_clim : vec4<f32>,`
      // lo, hi, _, _
    ].join("\n");
  }
  declareBindings(s, base) {
    return `@group(0) @binding(${base}) var t_vol_slice${s} : texture_3d<f32>;`;
  }
  skipWGSL(s) {
    return (
      /* wgsl */
      `
fn skip_slice${s}(wp : vec3<f32>) -> f32 {
  let d = abs(dot(wp - u_material.slice${s}_origin.xyz, u_material.slice${s}_normal.xyz)) - u_material.slice${s}_origin.w;
  return max(d, 0.0);
}`
    );
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
fn sample_field_slice${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  let rel = wp - u_material.slice${s}_origin.xyz;
  if (abs(dot(rel, u_material.slice${s}_normal.xyz)) > u_material.slice${s}_origin.w) { return vec4<f32>(0.0); }
  let pu = dot(rel, u_material.slice${s}_u.xyz);
  let pv = dot(rel, u_material.slice${s}_v.xyz);
  if (abs(pu) > u_material.slice${s}_u.w || abs(pv) > u_material.slice${s}_v.w) { return vec4<f32>(0.0); }
  let t4 = u_material.slice${s}_p2t * vec4<f32>(wp, 1.0);
  if (any(t4.xyz < vec3<f32>(0.0)) || any(t4.xyz > vec3<f32>(1.0))) { return vec4<f32>(0.0); }
  let val = textureSampleLevel(t_vol_slice${s}, s_lin, t4.xyz, 0.0).r;
  let lo = u_material.slice${s}_clim.x; let hi = u_material.slice${s}_clim.y;
  let g = clamp((val - lo) / max(hi - lo, 1e-6), 0.0, 1.0);
  let lin = srgb2physical(vec3<f32>(g, g, g));   // opaque grayscale slice
  return vec4<f32>(lin, 1.0);
}`
    );
  }
  fillUniforms(out, off) {
    const { p2t, origin: c, normal: n, uAxis: u, vAxis: v, halfExtU: hu, halfExtV: hv, clim } = this.o;
    out.set(p2t, off);
    out[off + 16] = c[0];
    out[off + 17] = c[1];
    out[off + 18] = c[2];
    out[off + 19] = this.halfThick;
    out[off + 20] = n[0];
    out[off + 21] = n[1];
    out[off + 22] = n[2];
    out[off + 24] = u[0];
    out[off + 25] = u[1];
    out[off + 26] = u[2];
    out[off + 27] = hu;
    out[off + 28] = v[0];
    out[off + 29] = v[1];
    out[off + 30] = v[2];
    out[off + 31] = hv;
    out[off + 32] = clim[0] / this.normScale;
    out[off + 33] = clim[1] / this.normScale;
  }
  bindEntries(_s, base) {
    return [{ binding: base, resource: this.volTex.createView() }];
  }
};

// render/budget-controller.ts
var BudgetController = class {
  budgetPx;
  /** Mutable so a demo can expose it: a viewer who would rather have detail than frame rate raises
   *  the target frame time, and the loop then keeps a bigger fraction of the native resolution while
   *  interacting instead of downsampling into aliasing. */
  targetMs;
  minPx;
  maxPx;
  constructor(opts = {}) {
    this.targetMs = opts.targetMs ?? 16;
    this.minPx = opts.minPx ?? 3e4;
    this.maxPx = opts.maxPx ?? 8e6;
    this.budgetPx = opts.startPx ?? 35e4;
  }
  /** Nudge the budget toward hitting targetMs. Multiplicative, clamped per step (0.8–1.25×) so the
   *  loop is stable, and bounded to [minPx, maxPx]. Faster-than-target grows it; slower shrinks it. */
  update(measuredMs) {
    if (!(measuredMs > 0) || !Number.isFinite(measuredMs)) return;
    const adj = Math.max(0.35, Math.min(1.2, this.targetMs / measuredMs));
    this.budgetPx = Math.max(this.minPx, Math.min(this.maxPx, this.budgetPx * adj));
  }
  /** Resolution scale for a `w×h` view: sqrt(budget / area), clamped to [0.25, 1]. 1 when the view
   *  already fits the budget (small window); a fraction for a big/retina window under load. */
  scale(w, h2) {
    const area = Math.max(1, w * h2);
    return Math.max(0.25, Math.min(1, Math.sqrt(this.budgetPx / area)));
  }
};

// render/demos/accum-loop.ts
function mountAdaptiveLoop(opts) {
  const target = opts.target ?? 32;
  const idleGap = opts.idleGapMs ?? 120;
  const paced = () => Promise.race([
    new Promise((r) => requestAnimationFrame(() => r())),
    new Promise((r) => setTimeout(r, 33))
  ]);
  const sync = opts.sync ?? (() => Promise.resolve());
  let running = false, stopped = false, lastKick = -1e12, wasMoving = false;
  const step = () => {
    if (performance.now() - lastKick < idleGap) {
      opts.renderMoving();
      wasMoving = true;
      return true;
    }
    if (wasMoving) {
      wasMoving = false;
      opts.renderSettled(true);
      return true;
    }
    if (opts.count() < target) {
      opts.renderSettled(false);
      return true;
    }
    return false;
  };
  const run = async () => {
    running = true;
    stopped = false;
    while (!stopped && step()) await Promise.all([sync(), paced()]);
    running = false;
  };
  return {
    kick() {
      lastKick = performance.now();
      if (!running) run();
    },
    // run() renders the 1st frame synchronously
    stop() {
      stopped = true;
    }
  };
}
function mountAdaptive3d(opts) {
  const budget = new BudgetController({ targetMs: opts.targetMs ?? 16, startPx: opts.startPx });
  const DBG = typeof location !== "undefined" && new URLSearchParams(location.search).has("perf");
  let dbgN = 0, dbgMoving = 0, dbgSettled = 0, dbgLast = 0;
  const dbgTick = (kind, ms, s, k = 1) => {
    if (!DBG) return;
    dbgN++;
    if (kind === "mov") dbgMoving += ms;
    else dbgSettled += ms;
    const now = performance.now();
    if (now - dbgLast > 500) {
      console.log(`[perf] mov=${dbgMoving.toFixed(0)}ms/${dbgN}f settled=${dbgSettled.toFixed(0)}ms lastScale=${s.toFixed(2)} samples=${k} last=${ms.toFixed(1)}ms`);
      dbgLast = now;
      dbgMoving = dbgSettled = dbgN = 0;
    }
  };
  const movingCap = opts.movingScaleCap ?? 1;
  const maxMovingSamples = Math.max(1, Math.round(opts.maxMovingSamples ?? 1));
  let sampleMs = 0;
  const renderMoving = () => {
    const sc = opts.scene();
    if (!sc) return;
    const { w: vw, h: vh } = opts.size();
    if (!vw || !vh) return;
    const s = Math.min(movingCap, budget.scale(vw, vh)), t0 = performance.now();
    const k = maxMovingSamples > 1 && s > 0.98 && sampleMs > 0 ? Math.max(1, Math.min(maxMovingSamples, Math.floor(budget.targetMs / sampleMs))) : 1;
    if (s > 0.98) {
      opts.setCamera(sc, vw, vh);
      if (k > 1) {
        const view = opts.view();
        sc.renderAccum(view, vw, vh, true);
        for (let i = 1; i < k; i++) {
          opts.setCamera(sc, vw, vh);
          sc.renderAccum(view, vw, vh, false);
        }
      } else {
        sc.renderToView(opts.view(), vw, vh);
      }
    } else {
      const rw = Math.max(16, Math.round(vw * s)), rh = Math.max(16, Math.round(vh * s));
      opts.setCamera(sc, rw, rh);
      sc.renderUpscaled(opts.view(), rw, rh, vw, vh);
    }
    opts.gpu.device.queue.onSubmittedWorkDone().then(() => {
      const ms = performance.now() - t0;
      sampleMs = ms / k;
      budget.update(sampleMs);
      dbgTick("mov", ms, s, k);
    });
    opts.onFrame?.();
  };
  const renderSettled = (reset) => {
    const sc = opts.scene();
    if (!sc) return;
    const { w: vw, h: vh } = opts.size();
    if (!vw || !vh) return;
    const t0 = performance.now();
    opts.setCamera(sc, vw, vh);
    sc.renderAccum(opts.view(), vw, vh, reset);
    if (DBG) opts.gpu.device.queue.onSubmittedWorkDone().then(() => dbgTick("set", performance.now() - t0, 1));
    opts.onFrame?.();
  };
  const loop = mountAdaptiveLoop({
    renderMoving,
    renderSettled,
    count: () => opts.scene()?.accumCount() ?? 1e9,
    target: opts.target ?? 24,
    idleGapMs: opts.idleGapMs,
    sync: () => opts.gpu.device.queue.onSubmittedWorkDone()
    // GPU-paced: no backlog, input preempts
  });
  let kickN = 0, kickLast = 0;
  const draw = () => {
    if (DBG) {
      kickN++;
      const now = performance.now();
      if (now - kickLast > 500) {
        console.log(`[perf] kicks=${kickN} in 500ms`);
        kickN = 0;
        kickLast = now;
      }
    }
    loop.kick();
  };
  return { draw, budget, renderSettled, renderMoving, loop };
}

// render/slice-scheduler.ts
function mountSliceScheduler(opts) {
  const idleGap = opts.idleGapMs ?? 120;
  const now = opts.now ?? (() => performance.now());
  const raf = globalThis.requestAnimationFrame;
  const schedule = opts.schedule ?? ((fn) => {
    if (raf) raf(() => fn());
    else setTimeout(fn, 16);
  });
  const dirtySlices = /* @__PURE__ */ new Set();
  const dirtyOverlays = /* @__PURE__ */ new Set();
  const moved = /* @__PURE__ */ new Set();
  let lastMark = -1e12;
  let scheduled = false;
  let stopped = false;
  let forceNative = false;
  const wake = () => {
    if (scheduled || stopped) return;
    scheduled = true;
    schedule(tick);
  };
  const interacting = () => now() - lastMark < idleGap;
  const busy = () => dirtySlices.size > 0 || dirtyOverlays.size > 0 || moved.size > 0;
  const tick = () => {
    scheduled = false;
    if (stopped) return;
    const moving = !forceNative && interacting();
    if (dirtySlices.size) {
      const cells = [...dirtySlices];
      dirtySlices.clear();
      for (const c of cells) {
        dirtyOverlays.delete(c);
        opts.drawSlice(c, moving);
        if (moving) moved.add(c);
        else moved.delete(c);
      }
    } else if (!moving && moved.size) {
      const cells = [...moved];
      moved.clear();
      for (const c of cells) opts.drawSlice(c, false);
    }
    if (dirtyOverlays.size) {
      const cells = [...dirtyOverlays];
      dirtyOverlays.clear();
      for (const c of cells) opts.drawOverlay(c);
    }
    forceNative = false;
    if (busy() || interacting()) wake();
  };
  return {
    markSlice(cell) {
      lastMark = now();
      dirtySlices.add(cell);
      wake();
    },
    markOverlay(cell) {
      dirtyOverlays.add(cell);
      wake();
    },
    markAll() {
      lastMark = now();
      for (const c of opts.listCells()) dirtySlices.add(c);
      wake();
    },
    render() {
      forceNative = true;
      for (const c of opts.listCells()) dirtySlices.add(c);
      moved.clear();
      wake();
    },
    moving: interacting,
    busy,
    stop() {
      stopped = true;
    }
  };
}

// render/rate-limiter.ts
var Coalescer = class {
  /**
   * @param intervalMs minimum wall time between wire flushes (e.g. 33 = ~30Hz).
   * @param flush       called with the coalesced batch (latest value per key) to put on the wire.
   * @param now         clock (overridable for tests); defaults to performance.now.
   */
  constructor(intervalMs, flush, now = () => performance.now()) {
    this.intervalMs = intervalMs;
    this.flush = flush;
    this.now = now;
  }
  pending = /* @__PURE__ */ new Map();
  timer = null;
  lastFlush = -Infinity;
  /** Record the latest value for `key`. Cheap — safe to call every animation frame. */
  update(key, value) {
    this.pending.set(key, value);
    this.schedule();
  }
  schedule() {
    if (this.timer !== null || this.pending.size === 0) return;
    const wait = Math.max(0, this.intervalMs - (this.now() - this.lastFlush));
    this.timer = setTimeout(() => this.doFlush(), wait);
  }
  doFlush() {
    this.timer = null;
    if (this.pending.size === 0) return;
    this.lastFlush = this.now();
    const batch = this.pending;
    this.pending = /* @__PURE__ */ new Map();
    this.flush(batch);
    this.schedule();
  }
  /** Force the pending batch out now (e.g. on pointer-up: the authoritative final value must land
   *  without waiting out the interval). Resets the rate window so the next update can flush at once. */
  flushNow() {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    this.lastFlush = -Infinity;
    this.doFlush();
  }
  /** Drop any pending values without sending (e.g. interaction cancelled). */
  clear() {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    this.pending.clear();
  }
  get pendingCount() {
    return this.pending.size;
  }
};

// render/livesync.ts
function opKey(op) {
  if (op.op === "cmd") return `${op.id}:${op.cmd}:${op.args?.index ?? ""}`;
  if (op.op === "patch") return `${op.id}:${op.path}`;
  return `${op.id}:${op.op}`;
}
var LiveSync = class {
  constructor(scene, transport, opts = {}) {
    this.scene = scene;
    this.transport = transport;
    this.peerId = opts.peerId ?? "remote";
    this.relay = !!opts.relay;
    this.relayTypes = opts.relayTypes ? new Set(opts.relayTypes) : void 0;
    this.now = opts.now ?? (() => Date.now());
    this.out = new Coalescer(
      opts.intervalMs ?? 33,
      (batch) => {
        const ops = [...batch.values()];
        const tag = ++this.tag;
        this.pending.set(tag, ops);
        this.transport.send({ op: "applyOps", ops, tag });
      },
      opts.now ?? (() => typeof performance !== "undefined" ? performance.now() : Date.now())
    );
    transport.onMessage = (m) => this.onMessage(m);
    transport.onOpen = () => this.onOpen();
    transport.onClose = () => this.onClose();
  }
  onStatus;
  out;
  tag = 0;
  /** Sent batches not yet acknowledged by the peer (tag -> ops). Re-sent after a reconnect so a burst
   *  that raced the drop is not lost; cleared by OpAck. */
  pending = /* @__PURE__ */ new Map();
  /** Highest peer seq seen (a checkpoint for resumable reconnects). */
  lastSeq = 0;
  everConnected = false;
  unsub;
  inq = Promise.resolve();
  // serialize inbound handling in arrival order
  // event-driven reconnect (no heartbeat)
  backoff = { base: 1e3, factor: 2, max: 3e4 };
  attempt = 0;
  retryTimer;
  wantClose = false;
  firstOpen;
  now;
  peerId;
  relayTypes;
  relay;
  relayed = /* @__PURE__ */ new Map();
  // node id -> last content relayed to this peer
  relayedDel = /* @__PURE__ */ new Set();
  relayCount = 0;
  emit(s) {
    try {
      this.onStatus?.(s);
    } catch {
    }
  }
  /** Connect and keep connected. Resolves on the FIRST open; later drops auto-reconnect. No reject —
   *  a down peer just keeps retrying (progress via onStatus). */
  connect() {
    this.wantClose = false;
    return new Promise((resolve) => {
      this.firstOpen = resolve;
      this.transport.connect();
    });
  }
  onOpen() {
    this.attempt = 0;
    const reconnect = this.everConnected;
    this.everConnected = true;
    this.transport.send({ op: "subscribe", types: this.scene.subscribedTypes(), localBulk: this.scene.localBulk(), lastSeq: this.lastSeq });
    this.unsub?.();
    this.unsub = this.scene.subscribe((c) => this.onLocalChange(c));
    if (reconnect) {
      this.reconcileAfter = true;
      this.reconcileSnapshot = JSON.parse(JSON.stringify(Object.fromEntries(this.scene.nodes)));
    }
    this.emit({ state: "connected" });
    this.firstOpen?.();
    this.firstOpen = void 0;
  }
  reconcileAfter = false;
  reconcileSnapshot = {};
  /** After a reconnect the peer (a restarted app, or one that diverged while we were away) re-snapshots;
   *  authority inversion means OUR node map wins: send it as a reconcile, then re-send unacked batches. */
  reconcile() {
    this.reconcileAfter = false;
    this.transport.send({ op: "reconcile", nodes: this.reconcileSnapshot });
    this.reconcileSnapshot = {};
    for (const [tag, ops] of this.pending) this.transport.send({ op: "applyOps", ops, tag });
  }
  onLocalChange(c) {
    if (c.origin === this.peerId) return;
    if (this.relayTypes && c.type && !this.relayTypes.has(c.type)) return;
    if (c.op && c.origin === this.scene.origin) {
      this.out.update(opKey(c.op), c.op);
      return;
    }
    if (!this.relay || c.origin === this.scene.origin) return;
    if (c.kind === "upsert" && c.node) {
      const body = JSON.stringify(c.node);
      if (this.relayed.get(c.id) === body) return;
      this.relayed.set(c.id, body);
      if (++this.relayCount > 5e3) {
        console.warn("LiveSync: relay cap reached \u2014 possible loop; relay disabled for", this.peerId);
        this.relay = false;
        return;
      }
      this.out.update(`${c.id}:put`, { op: "put", id: c.id, node: c.node, origin: c.origin, role: "module" });
    } else if (c.kind === "remove") {
      if (!this.relayed.has(c.id) && this.relayedDel.has(c.id)) return;
      this.relayed.delete(c.id);
      this.relayedDel.add(c.id);
      this.out.update(`${c.id}:del`, { op: "del", id: c.id, origin: c.origin });
    }
  }
  onMessage(m) {
    const msg = m;
    if (!msg || typeof msg !== "object" || !("event" in msg)) return;
    if (typeof msg.seq === "number" && msg.seq > this.lastSeq) this.lastSeq = msg.seq;
    if (msg.event === "OpAck") {
      if (typeof msg.tag === "number") this.pending.delete(msg.tag);
      if (msg.created) for (const [clientId, realId] of Object.entries(msg.created)) this.scene.aliasNode(clientId, realId);
      return;
    }
    if (msg.event === "Reconciled") return;
    if (this.relay && msg.event === "NodeAdded" && msg.node?.id) {
      const n = msg.node;
      this.relayed.set(n.id, JSON.stringify(n));
    }
    this.inq = this.inq.then(() => this.scene.receiveEvent(msg, this.peerId));
    if (msg.event === "SnapshotComplete" && this.reconcileAfter) this.inq = this.inq.then(() => this.reconcile());
  }
  onClose() {
    this.unsub?.();
    this.unsub = void 0;
    if (!this.wantClose) this.scheduleReconnect();
  }
  scheduleReconnect() {
    if (this.wantClose || this.retryTimer !== void 0) return;
    const delay = Math.min(this.backoff.max, this.backoff.base * this.backoff.factor ** this.attempt);
    this.attempt++;
    this.emit({ state: "waiting", attempt: this.attempt, nextRetryAt: this.now() + delay });
    this.retryTimer = setTimeout(() => {
      this.retryTimer = void 0;
      this.emit({ state: "connecting", attempt: this.attempt });
      this.transport.connect();
    }, delay);
  }
  /** Force an immediate reconnect (the "Try now" button); does not reset the backoff schedule. */
  reconnectNow() {
    if (this.retryTimer !== void 0) {
      clearTimeout(this.retryTimer);
      this.retryTimer = void 0;
    }
    this.emit({ state: "connecting", attempt: this.attempt });
    this.transport.connect();
  }
  /** Direct outbound (e.g. a pointer drag that owns its own optimistic local update): coalesced onto
   *  the wire exactly like a feed-driven write. Ops are stamped local-origin if unset. */
  sendOps(ops) {
    for (const o of ops) {
      const op = o.origin ? o : { ...o, origin: this.scene.origin };
      this.out.update(opKey(op), op);
    }
  }
  /** Flush pending outbound now (e.g. on pointer-up — the authoritative final value must not wait). */
  flush() {
    this.out.flushNow();
  }
  close() {
    this.wantClose = true;
    if (this.retryTimer !== void 0) {
      clearTimeout(this.retryTimer);
      this.retryTimer = void 0;
    }
    this.unsub?.();
    this.unsub = void 0;
    this.out.clear();
    this.transport.close();
  }
};

// render/transport.ts
var WsTransport = class {
  constructor(url) {
    this.url = url;
  }
  ws;
  onMessage;
  onOpen;
  onClose;
  get isOpen() {
    return this.ws?.readyState === WebSocket.OPEN;
  }
  connect() {
    let ws;
    try {
      ws = new WebSocket(this.url);
    } catch {
      this.onClose?.();
      return;
    }
    this.ws = ws;
    ws.onopen = () => this.onOpen?.();
    ws.onmessage = (m) => {
      let msg;
      try {
        msg = JSON.parse(m.data);
      } catch {
        return;
      }
      this.onMessage?.(msg);
    };
    ws.onerror = () => {
    };
    ws.onclose = () => {
      if (this.ws === ws) this.ws = void 0;
      this.onClose?.();
    };
  }
  send(msg) {
    if (this.isOpen) this.ws.send(JSON.stringify(msg));
  }
  close() {
    const ws = this.ws;
    this.ws = void 0;
    ws?.close();
  }
};

// render/vtk-interactor.ts
var MOTION_FACTOR = 10;
var MOUSE_WHEEL_MOTION_FACTOR = 1;
function actionForButton(button, m = {}) {
  const shift = !!m.shift, ctrl = !!m.ctrl, alt = !!m.alt;
  if (button === 0) {
    if (shift && ctrl) return "scale";
    if (ctrl) return "spin";
    if (shift) return "translate";
    return "rotate";
  }
  if (button === 1) return "translate";
  if (button === 2) return "scale";
  return "none";
}
var CameraInteractor = class _CameraInteractor {
  camera;
  action = "none";
  prev = null;
  // previous position, VTK display coords
  onChange;
  constructor(camera, onChange) {
    this.camera = camera;
    this.onChange = onChange;
  }
  /** Convert browser (cssX, cssY within the view) to VTK display coords (y up). */
  static toDisplay(cssX, cssY, height) {
    return [cssX, height - cssY];
  }
  start(button, cssX, cssY, height, m = {}) {
    this.action = actionForButton(button, m);
    this.prev = _CameraInteractor.toDisplay(cssX, cssY, height);
  }
  end() {
    this.action = "none";
    this.prev = null;
  }
  /** Mouse move while dragging. width/height are the view size in CSS pixels. */
  move(cssX, cssY, width, height) {
    if (this.action === "none" || !this.prev) return;
    const [x, y] = _CameraInteractor.toDisplay(cssX, cssY, height);
    const dx = x - this.prev[0];
    const dy = y - this.prev[1];
    if (dx === 0 && dy === 0) return;
    switch (this.action) {
      case "rotate":
        this.rotate(dx, dy, width, height);
        break;
      case "translate":
        this.camera.panByDisplayDelta(dx, dy, width, height);
        break;
      case "scale":
        this.scale(dy, height);
        break;
      case "spin":
        this.spin(x, y, this.prev[0], this.prev[1], width, height);
        break;
    }
    this.prev = [x, y];
    this.onChange?.();
  }
  /** vtkMRMLCameraWidget::ProcessRotate */
  rotate(dx, dy, width, height) {
    const deltaAzimuth = -20 / width;
    const deltaElevation = -20 / height;
    const rxf = dx * deltaAzimuth * MOTION_FACTOR;
    const ryf = dy * deltaElevation * MOTION_FACTOR;
    this.camera.azimuth(rxf);
    const rotatedUp = this.camera.elevation(ryf);
    this.camera.orthogonalizeViewUp(rotatedUp);
  }
  /** vtkMRMLCameraWidget::ProcessScale — note the sign flip vs plain VTK. */
  scale(dy, height) {
    const centerY = height / 2;
    const dyf = MOTION_FACTOR * dy / centerY;
    this.camera.dolly(Math.pow(1.1, -dyf));
  }
  /** vtkMRMLCameraWidget::ProcessSpin — roll about the view plane normal. */
  spin(x, y, px, py, width, height) {
    const cx = width / 2, cy = height / 2;
    const newAngle = Math.atan2(y - cy, x - cx) * 180 / Math.PI;
    const oldAngle = Math.atan2(py - cy, px - cx) * 180 / Math.PI;
    this.roll(newAngle - oldAngle);
  }
  /** vtkCamera::Roll — rotate viewUp about the direction of projection. */
  roll(deg) {
    const cam = this.camera;
    const axis2 = cam.directionOfProjection;
    const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    const v = cam.viewUp;
    const k = axis2;
    const kv = [k[1] * v[2] - k[2] * v[1], k[2] * v[0] - k[0] * v[2], k[0] * v[1] - k[1] * v[0]];
    const kd = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    cam.viewUp = [
      v[0] * c + kv[0] * s + k[0] * kd * (1 - c),
      v[1] * c + kv[1] * s + k[1] * kd * (1 - c),
      v[2] * c + kv[2] * s + k[2] * kd * (1 - c)
    ];
    cam.orthogonalizeViewUp();
    this.onChange?.();
  }
  /** Mouse wheel. `forward` = wheel away from the user = zoom in. */
  wheel(forward) {
    const e = 0.2 * MOTION_FACTOR * MOUSE_WHEEL_MOTION_FACTOR;
    this.camera.dolly(Math.pow(1.1, forward ? e : -e));
    this.onChange?.();
  }
};

// render/demos/slice-control.ts
function attachSliceControls(canvas, cfg) {
  const SCROLL_PX = cfg.scrollPx ?? 7;
  const h2 = cfg.hooks ?? {};
  const uv = (e) => {
    const r = canvas.getBoundingClientRect();
    return { u: (e.clientX - r.left) / r.width, v: (e.clientY - r.top) / r.height, w: r.width, h: r.height };
  };
  let lastDown = 0, lastX = 0, lastY = 0;
  let view = null;
  let scroll = null;
  let grabbed = null;
  let wlDrag = null;
  const onContext = (e) => e.preventDefault();
  const onWheel = (e) => {
    e.preventDefault();
    if (e.ctrlKey || e.metaKey) {
      const { u, v, w, h: hh } = uv(e);
      cfg.getSlice().zoomAbout(cfg.orient, Math.exp(-e.deltaY * 15e-4), u, v, w, hh);
      cfg.redraw();
      h2.onZoom?.();
      return;
    }
    cfg.step(e.deltaY < 0);
    cfg.redraw();
    h2.onScroll?.(e.deltaY < 0);
  };
  const onDown = (e) => {
    if (e.button === 0) {
      const now = e.timeStamp, dbl = now - lastDown < 350 && Math.hypot(e.clientX - lastX, e.clientY - lastY) < 6;
      lastDown = dbl ? 0 : now;
      lastX = e.clientX;
      lastY = e.clientY;
      if (dbl && (e.ctrlKey || e.metaKey) && cfg.wl?.enabled() && cfg.wl.reset) {
        e.preventDefault();
        cfg.wl.reset();
        cfg.redraw();
        return;
      }
      if (dbl && h2.onDoubleClick?.()) {
        e.preventDefault();
        return;
      }
    }
    const wantPan = e.button === 1 || e.button === 0 && e.shiftKey;
    const wantZoom = e.button === 2;
    if (wantPan || wantZoom) {
      e.preventDefault();
      const { u: u2, v: v2 } = uv(e);
      view = { mode: wantZoom ? "zoom" : "pan", x: e.clientX, y: e.clientY, pu: u2, pv: v2 };
      canvas.style.cursor = wantZoom ? "ns-resize" : "grabbing";
      canvas.setPointerCapture(e.pointerId);
      return;
    }
    if (e.button !== 0) return;
    e.preventDefault();
    const { u, v, w, h: hh } = uv(e);
    const mode = cfg.leftMode?.() ?? (cfg.wl?.enabled() ? "wl" : "scroll");
    if (h2.onLeftGrab?.(u, v, w, hh)) {
      grabbed = { moved: 0 };
    } else if (mode === "wl" && cfg.wl) {
      const [win, lev] = cfg.wl.get();
      wlDrag = { x: e.clientX, y: e.clientY, win, lev };
      canvas.style.cursor = "crosshair";
    } else if (mode === "zoom" || mode === "pan") {
      view = { mode, x: e.clientX, y: e.clientY, pu: u, pv: v };
      canvas.style.cursor = mode === "zoom" ? "ns-resize" : "grabbing";
    } else scroll = { x: e.clientX, y: e.clientY, acc: 0 };
    canvas.setPointerCapture(e.pointerId);
  };
  const onMove = (e) => {
    if (view) {
      const dx = e.clientX - view.x, dy = e.clientY - view.y;
      const r = canvas.getBoundingClientRect();
      if (view.mode === "pan") cfg.getSlice().panByPixels(cfg.orient, dx, dy, r.width, r.height);
      else cfg.getSlice().zoomAbout(cfg.orient, Math.exp(dy * 6e-3), 0.5, 0.5, r.width, r.height);
      view.x = e.clientX;
      view.y = e.clientY;
      cfg.redraw();
      return;
    }
    if (grabbed) {
      grabbed.moved += Math.abs(e.movementX) + Math.abs(e.movementY);
      const { u, v, w, h: hh } = uv(e);
      h2.onLeftDrag?.(u, v, w, hh);
      return;
    }
    if (wlDrag && cfg.wl) {
      const [lo, hi] = cfg.wl.range();
      const r = canvas.getBoundingClientRect();
      const gain = (hi - lo) / Math.max(1, Math.min(r.width, r.height));
      let win = wlDrag.win + gain * (e.clientX - wlDrag.x);
      if (win < 0) win = 0;
      let lev = wlDrag.lev + gain * (wlDrag.y - e.clientY);
      if (lev < lo - win / 2) lev = lo - win / 2;
      if (lev > hi + win / 2) lev = hi + win / 2;
      cfg.wl.set(win, lev);
      wlDrag = { x: e.clientX, y: e.clientY, win, lev };
      cfg.redraw();
      return;
    }
    if (scroll) {
      scroll.acc += e.clientX - scroll.x - (e.clientY - scroll.y);
      scroll.x = e.clientX;
      scroll.y = e.clientY;
      const per = cfg.scrollMmPerPx && cfg.stepMm ? Math.max(0.05, cfg.stepMm() / cfg.scrollMmPerPx) : SCROLL_PX;
      for (let i = 0; Math.abs(scroll.acc) >= per && i < 400; i++) {
        const f = scroll.acc > 0;
        cfg.step(f);
        scroll.acc -= f ? per : -per;
      }
      if (Math.abs(scroll.acc) >= per) scroll.acc = 0;
      cfg.redraw();
      return;
    }
    if (e.buttons === 0 && h2.onHover) {
      const { u, v, w, h: hh } = uv(e);
      h2.onHover(u, v, w, hh);
    }
  };
  const onUp = (e) => {
    try {
      canvas.releasePointerCapture(e.pointerId);
    } catch {
    }
    if (view) {
      view = null;
      canvas.style.cursor = "default";
      return;
    }
    if (grabbed) {
      const m = grabbed.moved;
      grabbed = null;
      h2.onLeftDrop?.(m);
      return;
    }
    if (wlDrag) {
      wlDrag = null;
      canvas.style.cursor = "default";
      return;
    }
    scroll = null;
  };
  canvas.addEventListener("contextmenu", onContext);
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("pointerdown", onDown);
  canvas.addEventListener("pointermove", onMove);
  canvas.addEventListener("pointerup", onUp);
  canvas.addEventListener("pointercancel", onUp);
  return {
    resetView() {
      cfg.getSlice().resetView(cfg.orient);
      cfg.redraw();
    },
    detach() {
      canvas.removeEventListener("contextmenu", onContext);
      canvas.removeEventListener("wheel", onWheel);
      canvas.removeEventListener("pointerdown", onDown);
      canvas.removeEventListener("pointermove", onMove);
      canvas.removeEventListener("pointerup", onUp);
      canvas.removeEventListener("pointercancel", onUp);
    }
  };
}

// render/demos/view-grid.ts
function attachDoubleClick(canvas, onDbl) {
  let last = 0, lx = 0, ly = 0;
  canvas.addEventListener("pointerdown", (e) => {
    const dbl = e.timeStamp - last < 350 && Math.hypot(e.clientX - lx, e.clientY - ly) < 6;
    last = dbl ? 0 : e.timeStamp;
    lx = e.clientX;
    ly = e.clientY;
    if (dbl) {
      e.preventDefault();
      onDbl();
    }
  });
}

// render/demos/widget-control.ts
var sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var dot4 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function camMatrices(cam, w, h2) {
  const view = lookAt(cam.position, cam.focalPoint, cam.viewUp);
  const proj = perspectiveZO(cam.viewAngle * Math.PI / 180, w / h2, 1, 1e5);
  const vp = multiply(proj, view);
  return { vp, invVp: invert(vp) };
}
function worldToClip(vp, p) {
  return [
    vp[0] * p[0] + vp[4] * p[1] + vp[8] * p[2] + vp[12],
    vp[1] * p[0] + vp[5] * p[1] + vp[9] * p[2] + vp[13],
    vp[2] * p[0] + vp[6] * p[1] + vp[10] * p[2] + vp[14],
    vp[3] * p[0] + vp[7] * p[1] + vp[11] * p[2] + vp[15]
  ];
}
function attachWidgetControls(canvas, camera, opts) {
  const cursorCss = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top, rw: r.width, rh: r.height };
  };
  const project = (vp, world, rw, rh) => {
    const c = worldToClip(vp, world);
    if (c[3] <= 0) return null;
    const ndcx = c[0] / c[3], ndcy = c[1] / c[3];
    return { x: (ndcx * 0.5 + 0.5) * rw, y: (1 - (ndcy * 0.5 + 0.5)) * rh };
  };
  const unprojectToPlane = (invVp, px, py, rw, rh, planePt) => {
    const ndcx = px / rw * 2 - 1, ndcy = 1 - py / rh * 2;
    const near = applyMat4(invVp, [ndcx, ndcy, 0]);
    const far = applyMat4(invVp, [ndcx, ndcy, 1]);
    const ro = near, rd = sub3(far, near);
    const n = sub3(camera.position, camera.focalPoint);
    const denom = dot4(rd, n);
    if (Math.abs(denom) < 1e-9) return [...planePt];
    const t = dot4(sub3(planePt, ro), n) / denom;
    return [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
  };
  const pick = (e) => {
    const { x, y, rw, rh } = cursorCss(e);
    const { w, h: h2 } = opts.getSize();
    const { vp } = camMatrices(camera, w, h2);
    const touch = e.pointerType === "touch";
    let best = null, bestD = Infinity;
    for (const hnd of opts.getHandles()) {
      const s = project(vp, hnd.world, rw, rh);
      if (!s) continue;
      const r = (hnd.pickPx ?? 16) * (touch ? 2.75 : 1);
      const d = Math.hypot(s.x - x, s.y - y);
      if (d < r && d < bestD) {
        bestD = d;
        best = hnd;
      }
    }
    return best;
  };
  let grabbed = null, hovered = null, grabbedId = -1;
  const release = (pointerId) => {
    if (!grabbed) return;
    const g = grabbed;
    grabbed = null;
    grabbedId = -1;
    try {
      canvas.releasePointerCapture(pointerId);
    } catch {
    }
    window.removeEventListener("pointermove", onMove, true);
    window.removeEventListener("pointerup", onUp, true);
    window.removeEventListener("pointercancel", onCancel, true);
    canvas.style.cursor = "";
    opts.onDragEnd?.(g);
  };
  const onDown = (e) => {
    if (e.button !== 0) return;
    if (grabbed) {
      release(e.pointerId);
      return;
    }
    if (e.isPrimary === false) return;
    const h2 = pick(e);
    if (!h2) return;
    e.stopPropagation();
    e.preventDefault();
    grabbed = h2;
    grabbedId = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = h2.cursor ? h2.cursor : "grabbing";
    opts.onDragStart?.(h2);
    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onCancel, true);
  };
  const onMove = (e) => {
    if (!grabbed || e.pointerId !== grabbedId) return;
    e.stopPropagation();
    const { x, y, rw, rh } = cursorCss(e);
    const { w, h: h2 } = opts.getSize();
    const { invVp } = camMatrices(camera, w, h2);
    const world = unprojectToPlane(invVp, x, y, rw, rh, grabbed.world);
    opts.onDrag(grabbed, world);
    opts.onChange?.();
  };
  const onUp = (e) => {
    if (!grabbed || e.pointerId !== grabbedId) return;
    e.stopPropagation();
    release(e.pointerId);
  };
  const onCancel = (e) => {
    if (grabbed && e.pointerId === grabbedId) release(e.pointerId);
  };
  const onHoverMove = (e) => {
    if (grabbed) return;
    const h2 = pick(e);
    if (h2 !== hovered) {
      hovered = h2;
      canvas.style.cursor = h2 ? h2.cursor ?? "grab" : "";
      opts.onHover?.(h2);
      opts.onChange?.();
    }
  };
  canvas.addEventListener("pointerdown", onDown, true);
  canvas.addEventListener("pointermove", onHoverMove);
  return {
    detach() {
      canvas.removeEventListener("pointerdown", onDown, true);
      canvas.removeEventListener("pointermove", onHoverMove);
      window.removeEventListener("pointermove", onMove, true);
      window.removeEventListener("pointerup", onUp, true);
      window.removeEventListener("pointercancel", onCancel, true);
    }
  };
}

// render/fiducial-field.ts
var MAX = 64;
var FiducialField = class {
  kind = "fid";
  bindingCount = 0;
  // procedural — all state lives in the uniform block
  spheres = new Float32Array(MAX * 4);
  // (cx,cy,cz,radius)
  colors = new Float32Array(MAX * 4);
  // (r,g,b,a)
  n = 0;
  maxR = 0;
  // largest radius in this field (for the skip bound)
  active = -1;
  // hovered/active sphere index (ghost mode: it goes full opacity)
  clippable;
  ghost;
  providesSkip;
  // off in screen-space mode (radius varies with the camera)
  screen;
  sh;
  ka;
  kd;
  ks;
  light;
  constructor(spheres = [], opts = {}) {
    this.setSpheres(spheres);
    this.sh = opts.shininess ?? 80;
    this.ka = opts.kAmbient ?? 0.2;
    this.kd = opts.kDiffuse ?? 0.85;
    this.ks = opts.kSpecular ?? 0.5;
    this.light = opts.lightColor ?? [1, 1, 1];
    this.clippable = opts.clippable ?? true;
    this.ghost = opts.ghost ?? false;
    this.screen = opts.screenSpace ?? false;
    this.providesSkip = true;
  }
  setSpheres(list) {
    this.n = Math.min(list.length, MAX);
    this.spheres.fill(0);
    this.colors.fill(0);
    this.maxR = 0;
    for (let i = 0; i < this.n; i++) {
      const s = list[i];
      this.spheres.set([s.center[0], s.center[1], s.center[2], s.radius], i * 4);
      this.colors.set(s.color, i * 4);
      this.maxR = Math.max(this.maxR, s.radius);
    }
  }
  get count() {
    return this.n;
  }
  /** Hovered/active sphere (ghost mode only): it renders at full opacity while the others stay
   *  half-visible (partially hidden inside the volume). Pass null/-1 to clear. */
  setActive(i) {
    this.active = i ?? -1;
  }
  get activeIndex() {
    return this.active;
  }
  uniformFloats() {
    return 12 + MAX * 4 * 2;
  }
  // params(4)+params2(4)+light(4) + spheres + colors
  sampleStep() {
    return 1;
  }
  aabb() {
    if (this.n === 0) return [[-1, -1, -1], [1, 1, 1]];
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < this.n; i++) {
      const r = this.screen ? 0 : this.spheres[i * 4 + 3];
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], this.spheres[i * 4 + a] - r);
        hi[a] = Math.max(hi[a], this.spheres[i * 4 + a] + r);
      }
    }
    if (this.screen) {
      const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
      const m = Math.max(40, diag * 0.15);
      for (let a = 0; a < 3; a++) {
        lo[a] -= m;
        hi[a] += m;
      }
    }
    return [lo, hi];
  }
  structMembers(s) {
    return [
      `  fid${s}_params : vec4<f32>,`,
      // n_spheres, visible, shininess, k_ambient
      `  fid${s}_params2 : vec4<f32>,`,
      // k_diffuse, k_specular, max_radius, _
      `  fid${s}_light : vec4<f32>,`,
      // light_color.rgb, _
      `  fid${s}_spheres : array<vec4<f32>, ${MAX}>,`,
      `  fid${s}_colors : array<vec4<f32>, ${MAX}>,`
    ].join("\n");
  }
  declareBindings(_s, _base) {
    return "";
  }
  bindEntries(_s, _base) {
    return [];
  }
  // --- empty-space skipping -------------------------------------------------
  // The spheres are an exact SDF, so we can hand the ray-marcher a real distance to
  // leap. Conservative form: nearest-CENTRE distance minus the field's LARGEST radius.
  // Since min_j(d_j) <= d_k and max_r >= r_k for every k, this never exceeds the true
  // min_k(d_k - r_k) — so it can't skip over a sphere — and it costs only squared
  // distances in the loop plus ONE sqrt at the end (cheaper than the sampling loop).
  // (providesSkip is false in screen-space mode — the world radius varies with the camera.)
  skipWGSL(s) {
    if (this.screen) {
      return (
        /* wgsl */
        `
fn skip_fid${s}(wp : vec3<f32>) -> f32 {
  let n = i32(u_material.fid${s}_params.x);
  if (n <= 0) { return 1.0e6; }
  var best = 1.0e12;
  for (var k = 0; k < n; k = k + 1) {
    let sp = u_material.fid${s}_spheres[k];
    if (sp.w <= 0.0) { continue; }
    let r = sp.w * length(u_cam.eye.xyz - sp.xyz) / max(u_cam.size.z, 1.0);
    best = min(best, length(wp - sp.xyz) - r);
  }
  return max(best, 0.0);
}`
      );
    }
    return (
      /* wgsl */
      `
fn skip_fid${s}(wp : vec3<f32>) -> f32 {
  let n = i32(u_material.fid${s}_params.x);
  if (n <= 0) { return 1.0e6; }        // nothing here: unbounded empty space
  var min_d2 = 1.0e12;
  for (var k = 0; k < n; k = k + 1) {
    let sp = u_material.fid${s}_spheres[k];
    if (sp.w <= 0.0) { continue; }
    let dv = wp - sp.xyz;
    min_d2 = min(min_d2, dot(dv, dv));
  }
  return max(sqrt(min_d2) - u_material.fid${s}_params2.z, 0.0);
}`
    );
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
fn sample_field_fid${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  // an attached TransformField warps where the spheres appear (slicer_wgpu parity)
  let wp_r = transform_point_fid${s}(wp);
  let n = i32(u_material.fid${s}_params.x);
  var best_depth = -1.0;
  var best_center = vec3<f32>(0.0);
  var best_color = vec4<f32>(0.0);
  var best_k = -1;
  var found = false;
  for (var k = 0; k < n; k = k + 1) {
    let sp = u_material.fid${s}_spheres[k];
    if (sp.w <= 0.0) { continue; }
    // screen-space: sp.w is a PIXEL radius -> world radius = px * distance(eye) / focal_px,
    // so the sphere stays a constant size on screen. Otherwise sp.w is a world radius.
    ${this.screen ? `let r = sp.w * length(u_cam.eye.xyz - sp.xyz) / max(u_cam.size.z, 1.0);` : `let r = sp.w;`}
    let depth = r - length(wp_r - sp.xyz);   // > 0 -> inside this sphere
    if (depth > best_depth) { best_depth = depth; best_center = sp.xyz; best_color = u_material.fid${s}_colors[k]; best_k = k; found = true; }
  }
  if (!found || best_depth <= 0.0) { return vec4<f32>(0.0); }

  let to_wp = wp_r - best_center;
  var n_hat = to_wp / max(length(to_wp), 1e-6);
  if (dot(n_hat, -rd) < 0.0) { n_hat = -n_hat; }
  let view_dir = normalize(-rd);            // headlight (== normalize(ray_origin - wp) for t>0)
  let ldotn = max(dot(view_dir, n_hat), 0.0);
  let refl = normalize(2.0 * ldotn * n_hat - view_dir);
  let rdotv = max(dot(refl, view_dir), 0.0);

  let sh = u_material.fid${s}_params.z;
  let ka = u_material.fid${s}_params.w; let kd = u_material.fid${s}_params2.x; let ks = u_material.fid${s}_params2.y;
  let base = best_color.rgb;
  let highlight = mix(base, u_material.fid${s}_light.rgb, 0.85);
  let lit = base * ka + base * (kd * ldotn) + highlight * (ks * pow(rdotv, sh));
  let col = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  // Ghost mode: a non-active glyph emits HALF opacity so the ghost compositor leaves 50% of the
  // volume in front of it (partially hidden inside the render); the hovered one emits full (0%
  // residual -> fully visible). Same trick the transform gizmo uses for its active handle.
  ${this.ghost ? `let ghostScale = select(0.5, 1.0, best_k == i32(u_material.fid${s}_params2.w));` : `let ghostScale = 1.0;`}
  let opacity = clamp(best_color.a, 0.0, 1.0) * ghostScale;
  return vec4<f32>(col * opacity, opacity);
}`
    );
  }
  fillUniforms(out, off) {
    out[off + 0] = this.n;
    out[off + 1] = 1;
    out[off + 2] = this.sh;
    out[off + 3] = this.ka;
    out[off + 4] = this.kd;
    out[off + 5] = this.ks;
    out[off + 6] = this.maxR;
    out[off + 7] = this.active;
    out[off + 8] = this.light[0];
    out[off + 9] = this.light[1];
    out[off + 10] = this.light[2];
    out.set(this.spheres, off + 12);
    out.set(this.colors, off + 12 + MAX * 4);
  }
};

// render/roi-box-field.ts
var RoiBoxField = class {
  kind = "roi";
  bindingCount = 0;
  // procedural — all state in the uniform block
  clippable = false;
  // the frame sits on the clip planes; never clip it
  providesSkip = true;
  // sparse SDF -> cheap via empty-space skipping
  center;
  half;
  color;
  opacity;
  bar;
  constructor(center, half, opts = {}) {
    this.center = [...center];
    this.half = [...half];
    this.color = opts.color ?? [1, 0.85, 0.25];
    this.opacity = opts.opacity ?? 1;
    this.bar = opts.barHalfMm ?? 1.5;
  }
  /** Update the box (a drag) — caller does scene.syncUniforms() + redraw. */
  setBox(center, half) {
    this.center = [...center];
    this.half = [...half];
  }
  get boxCenter() {
    return [...this.center];
  }
  get boxHalf() {
    return [...this.half];
  }
  uniformFloats() {
    return 16;
  }
  // center(4) + half(4) + color(4) + params(4)
  sampleStep() {
    return Math.max(0.5 * this.bar, 0.25);
  }
  aabb() {
    const m = this.bar + 0.5;
    return [
      [this.center[0] - this.half[0] - m, this.center[1] - this.half[1] - m, this.center[2] - this.half[2] - m],
      [this.center[0] + this.half[0] + m, this.center[1] + this.half[1] + m, this.center[2] + this.half[2] + m]
    ];
  }
  structMembers(s) {
    return [
      `  roi${s}_center : vec4<f32>,`,
      // cx,cy,cz,_
      `  roi${s}_half : vec4<f32>,`,
      // hx,hy,hz,_
      `  roi${s}_color : vec4<f32>,`,
      // rgb, opacity
      `  roi${s}_params : vec4<f32>,`
      // bar_half, _, _, _
    ].join("\n");
  }
  declareBindings() {
    return "";
  }
  bindEntries() {
    return [];
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
fn sd_box_frame${s}(p0 : vec3<f32>, b : vec3<f32>, e : f32) -> f32 {
  let p = abs(p0) - b;
  let q = abs(p + vec3<f32>(e)) - vec3<f32>(e);
  return min(min(
    length(max(vec3<f32>(p.x, q.y, q.z), vec3<f32>(0.0))) + min(max(p.x, max(q.y, q.z)), 0.0),
    length(max(vec3<f32>(q.x, p.y, q.z), vec3<f32>(0.0))) + min(max(q.x, max(p.y, q.z)), 0.0)),
    length(max(vec3<f32>(q.x, q.y, p.z), vec3<f32>(0.0))) + min(max(q.x, max(q.y, p.z)), 0.0));
}
fn sd_roi${s}(wp : vec3<f32>) -> f32 {
  return sd_box_frame${s}(wp - u_material.roi${s}_center.xyz, u_material.roi${s}_half.xyz, u_material.roi${s}_params.x);
}
fn skip_roi${s}(wp : vec3<f32>) -> f32 {
  // exact exterior distance to the bars, minus a bar-width margin (stays conservative)
  return max(sd_roi${s}(wp) - u_material.roi${s}_params.x, 0.0);
}
fn sample_field_roi${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  let op0 = u_material.roi${s}_color.a;
  if (op0 <= 0.0) { return vec4<f32>(0.0); }
  let sd = sd_roi${s}(wp);
  // crisp opaque bar: ~1 inside, AA-ramp to 0 across ~half a sample step at the surface
  let op = clamp(0.5 - sd / max(u_material.scene.x, 1e-3), 0.0, 1.0) * op0;
  if (op <= 0.0) { return vec4<f32>(0.0); }
  let col = srgb2physical(u_material.roi${s}_color.rgb);   // flat/unlit, the Slicer widget look
  return vec4<f32>(col * op, op);
}`
    );
  }
  skipWGSL(s) {
    return "";
  }
  // skip_roi<s> is emitted by samplingWGSL above
  fillUniforms(out, off) {
    out[off + 0] = this.center[0];
    out[off + 1] = this.center[1];
    out[off + 2] = this.center[2];
    out[off + 4] = this.half[0];
    out[off + 5] = this.half[1];
    out[off + 6] = this.half[2];
    out[off + 8] = this.color[0];
    out[off + 9] = this.color[1];
    out[off + 10] = this.color[2];
    out[off + 11] = this.opacity;
    out[off + 12] = this.bar;
  }
};

// render/demos/roi-widget.ts
function createRoiWidget(lo, hi, opts = {}) {
  const MIN_HALF = opts.minHalfMm ?? 5;
  const cov = opts.coverage ?? 0.35;
  const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  const half = [(hi[0] - lo[0]) * cov, (hi[1] - lo[1]) * cov, (hi[2] - lo[2]) * cov];
  const hR = Math.max(3, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) * 0.012);
  const bar = Math.max(1.2, hR * 0.35);
  const box = new RoiBoxField(center, half, { color: [1, 0.85, 0.25], barHalfMm: bar });
  const handles = new FiducialField([], { shininess: 60, kSpecular: 0.4, clippable: false, screenSpace: true, ghost: true });
  let hover = null;
  const metas = [];
  for (let axis2 = 0; axis2 < 3; axis2++) for (const sign of [-1, 1]) metas.push({ kind: "face", axis: axis2, sign });
  for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) metas.push({ kind: "corner", s: [sx, sy, sz] });
  metas.push({ kind: "center" });
  const worldOf = (m) => {
    if (m.kind === "center") return [...center];
    if (m.kind === "face") {
      const w = [...center];
      w[m.axis] += m.sign * half[m.axis];
      return w;
    }
    return [center[0] + m.s[0] * half[0], center[1] + m.s[1] * half[1], center[2] + m.s[2] * half[2]];
  };
  const refreshHandles = () => {
    const pins = metas.map((m, i) => {
      const on = i === hover;
      const base = m.kind === "center" ? [0.4, 1, 0.5] : [0.35, 0.8, 1];
      return { center: worldOf(m), radius: on ? 13 : 8, color: on ? [1, 0.9, 0.3, 1] : [base[0], base[1], base[2], 0.5] };
    });
    handles.setSpheres(pins);
  };
  refreshHandles();
  const moveFace = (axis2, sign, box0, deltaAxis) => {
    const opp = box0.center[axis2] - sign * box0.half[axis2];
    let face = box0.center[axis2] + sign * box0.half[axis2] + deltaAxis;
    face = sign > 0 ? Math.max(face, opp + 2 * MIN_HALF) : Math.min(face, opp - 2 * MIN_HALF);
    return [(face + opp) / 2, Math.abs(face - opp) / 2];
  };
  return {
    box,
    handles,
    center,
    half,
    lo: () => [center[0] - half[0], center[1] - half[1], center[2] - half[2]],
    hi: () => [center[0] + half[0], center[1] + half[1], center[2] + half[2]],
    handleList: () => metas.map((m, i) => ({
      id: i,
      world: worldOf(m),
      data: m,
      cursor: m.kind === "center" ? "move" : "grab"
    })),
    applyDrag(meta, box0, delta) {
      if (meta.kind === "center") {
        for (let a = 0; a < 3; a++) center[a] = box0.center[a] + delta[a];
      } else if (meta.kind === "face") {
        const [c, h2] = moveFace(meta.axis, meta.sign, box0, delta[meta.axis]);
        center[meta.axis] = c;
        half[meta.axis] = h2;
      } else {
        for (let a = 0; a < 3; a++) {
          const [c, h2] = moveFace(a, meta.s[a], box0, delta[a]);
          center[a] = c;
          half[a] = h2;
        }
      }
      box.setBox(center, half);
      refreshHandles();
    },
    setHover(i) {
      hover = i;
      refreshHandles();
    },
    snapshot: () => ({ center: [...center], half: [...half] }),
    setBox(c, h2) {
      for (let a = 0; a < 3; a++) {
        center[a] = c[a];
        half[a] = h2[a];
      }
      box.setBox(center, half);
      refreshHandles();
    }
  };
}

// render/demos/slice-controller.ts
var ORIENT_LABEL = { axial: "Axial", coronal: "Coronal", sagittal: "Sagittal" };
function mountSliceController(host2, cellName, a) {
  const bar = document.createElement("div");
  bar.className = "sl-slice-bar";
  bar.dataset.cell = cellName;
  const orientHtml = a.setOrientation ? `<select class="sl-slice-orient" aria-label="Slice orientation"><option value="axial">Axial</option><option value="sagittal">Sagittal</option><option value="coronal">Coronal</option></select>` : `<span class="sl-slice-orient"></span>`;
  bar.innerHTML = `
    ${orientHtml}
    <input class="sl-slice-offset" type="range" step="any" aria-label="Slice offset">
    <span class="sl-slice-value"></span>
    ${a.toggle3D ? `<button class="sl-slice-3d" title="Show this slice in 3D">3D</button>` : ""}
    <button class="sl-slice-fit" title="Fit to volume">\u2922</button>`;
  host2.appendChild(bar);
  const orient = bar.querySelector(".sl-slice-orient");
  if (a.setOrientation) orient.addEventListener("change", (e) => {
    a.setOrientation(e.target.value);
  });
  const slider = bar.querySelector(".sl-slice-offset");
  const value = bar.querySelector(".sl-slice-value");
  const fit = bar.querySelector(".sl-slice-fit");
  const btn3d = bar.querySelector(".sl-slice-3d");
  let editing = false;
  const refresh = () => {
    if (editing) return;
    const o = a.orientation(), r = a.range(), off = a.offset();
    if (a.setOrientation) {
      if (o) orient.value = o;
    } else orient.textContent = o ? ORIENT_LABEL[o] : "";
    const disabled = !r || off == null;
    slider.disabled = disabled;
    fit.disabled = disabled;
    if (r) {
      slider.min = String(r.min);
      slider.max = String(r.max);
      slider.step = String(r.step > 0 ? r.step : "any");
    }
    if (btn3d && a.in3D) btn3d.classList.toggle("sl-active", a.in3D());
    if (off != null) {
      slider.value = String(off);
      value.textContent = off.toFixed(1);
    } else value.textContent = "";
  };
  slider.addEventListener("input", () => {
    editing = true;
    const mm = Number(slider.value);
    value.textContent = mm.toFixed(1);
    a.setOffset(mm);
  });
  slider.addEventListener("change", () => {
    editing = false;
    refresh();
  });
  slider.addEventListener("pointerup", () => {
    editing = false;
  });
  fit.addEventListener("click", () => {
    a.fit();
    refresh();
  });
  btn3d?.addEventListener("click", () => {
    a.toggle3D?.();
    refresh();
  });
  const unsub = a.onChange(refresh);
  refresh();
  return { el: bar, refresh, detach() {
    unsub();
    bar.remove();
  } };
}

// logic/stroke-path.ts
var STROKE_OVERLAP = 2;

// render/liveops.ts
function pointerKeys(path) {
  return path.replace(/^#/, "").split("/").filter((k) => k.length > 0);
}
function setByPointer(obj, path, value) {
  const keys = pointerKeys(path);
  if (keys.length === 0) return false;
  let cur = obj;
  for (let i = 0; i < keys.length - 1; i++) {
    const k = keys[i];
    if (cur == null || typeof cur !== "object") return false;
    const container = cur;
    let next = container[k];
    if (next == null || typeof next !== "object") {
      next = /^\d+$/.test(keys[i + 1]) ? [] : {};
      container[k] = next;
    }
    cur = next;
  }
  if (cur == null || typeof cur !== "object") return false;
  cur[keys[keys.length - 1]] = value;
  return true;
}
var CMDS = {
  // move one markup control point (SlicerLive drag). World (RAS) coords, latest-wins.
  setControlPoint(node, args) {
    const i = Number(args.index ?? 0);
    const pos = args.position;
    const cps = node.controlPoints;
    if (!cps || !cps[i] || !Array.isArray(pos)) return false;
    cps[i].position = [Number(pos[0]), Number(pos[1]), Number(pos[2])];
    return true;
  },
  setCameraPose(node, args) {
    let did = false;
    for (const k of ["position", "focalPoint", "viewUp"]) {
      if (Array.isArray(args[k])) {
        node[k] = [...args[k]];
        did = true;
      }
    }
    return did;
  },
  setRoi(node, args) {
    let did = false;
    for (const k of ["center", "size"]) {
      if (Array.isArray(args[k])) {
        node[k] = [...args[k]];
        did = true;
      }
    }
    return did;
  }
};
function registerCmd(name, handler) {
  CMDS[name] = handler;
}
function applyOp(nodes, op) {
  const id = op.id;
  switch (op.op) {
    case "put": {
      if (!op.node || typeof op.node !== "object") return { changed: false, id, kind: "noop" };
      nodes.set(id, { ...op.node, id });
      return { changed: true, id, kind: "put" };
    }
    case "del": {
      return { changed: nodes.delete(id), id, kind: "del" };
    }
    case "patch": {
      const node = nodes.get(id);
      if (!node) return { changed: false, id, kind: "noop", path: op.path };
      const ok = setByPointer(node, op.path, op.value);
      return { changed: ok, id, kind: ok ? "patch" : "noop", path: op.path };
    }
    case "cmd": {
      const node = nodes.get(id);
      const handler = CMDS[op.cmd];
      if (!node || !handler) return { changed: false, id, kind: "noop" };
      const ok = handler(node, op.args ?? {});
      return { changed: ok, id, kind: ok ? "cmd" : "noop" };
    }
    default:
      return { changed: false, id, kind: "noop" };
  }
}

// render/moduleserver/view-cmds.ts
registerCmd("setCursor", (node, args) => {
  node.cursorRAS = Array.isArray(args.ras) ? [...args.ras] : null;
  node.cursorView = args.view ?? null;
  return true;
});
registerCmd("setSliceFrame", (node, args) => {
  const m = node.sliceToRAS;
  let did = false;
  if (m && Array.isArray(args.center)) {
    const c = args.center;
    m[3] = c[0];
    m[7] = c[1];
    m[11] = c[2];
    did = true;
  }
  if (Array.isArray(args.fov)) {
    node.fieldOfView = [...args.fov];
    did = true;
  }
  return did;
});
registerCmd("viewContextMenu", (node, args) => {
  node.contextMenuRequest = { ras: args.ras, x: args.x, y: args.y, at: Date.now() };
  return true;
});
registerCmd("placeAt", (node, args) => {
  node.placeRequest = { ras: args.ras, at: Date.now() };
  return true;
});
registerCmd("segPaint", (node, args) => {
  node.lastStroke = { n: args.points?.length ?? 0, at: Date.now(), seq: args.seq };
  return true;
});
registerCmd("markCenter", (node, args) => {
  node.lastRequest = { args, at: Date.now() };
  return true;
});

// render/fields.ts
function transformedAABB(m, lo, hi) {
  const mn = [Infinity, Infinity, Infinity], mx = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < 8; i++) {
    const c = applyMat4(m, [i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]]);
    for (let a = 0; a < 3; a++) {
      mn[a] = Math.min(mn[a], c[a]);
      mx[a] = Math.max(mx[a], c[a]);
    }
  }
  return [mn, mx];
}
var ImageField = class {
  kind = "img";
  bindingCount = 2;
  // volume (3d) + lut (2d)
  volTex;
  lutTex;
  dev;
  p2t;
  clim;
  shade;
  unit;
  stepMm;
  box;
  normScale = 1;
  // r8unorm samples return raw/255; clim is packed /normScale so shader math is unchanged
  dims;
  constructor(dev, data, dims, spacing, lut, opts) {
    this.dims = dims;
    const center = opts.center ?? [0, 0, 0];
    let src = data, fmt = "r32float", bpe = 4;
    this.normScale = 1;
    if (data instanceof Uint8Array) {
      fmt = "r8unorm";
      bpe = 1;
      this.normScale = 255;
    } else if (data instanceof Uint16Array) {
      src = Float32Array.from(data);
      fmt = "r32float";
      bpe = 4;
    }
    this.volTex = dev.createTexture({ size: dims, dimension: "3d", format: fmt, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    {
      const bytesPerRow = dims[0] * bpe, rowsPerImage = dims[1], sliceBytes = bytesPerRow * rowsPerImage;
      const CHUNK = 256 * 1024 * 1024;
      const slab = Math.max(1, Math.min(dims[2], Math.floor(CHUNK / Math.max(1, sliceBytes))));
      const u8 = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
      for (let z = 0; z < dims[2]; z += slab) {
        const depth = Math.min(slab, dims[2] - z);
        const slabBytes = depth * sliceBytes;
        const slabData = u8.slice(z * sliceBytes, z * sliceBytes + slabBytes);
        dev.queue.writeTexture(
          { texture: this.volTex, origin: { x: 0, y: 0, z } },
          slabData,
          { offset: 0, bytesPerRow, rowsPerImage },
          [dims[0], dims[1], depth]
        );
      }
    }
    this.lutTex = dev.createTexture({ size: [256, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    dev.queue.writeTexture({ texture: this.lutTex }, lut, { bytesPerRow: 256 * 4 }, [256, 1]);
    if (opts.ijkToRAS) {
      this.p2t = patientToTextureFromIjkToRAS(opts.ijkToRAS, dims);
      this.box = volumeAABBFromIjkToRAS(opts.ijkToRAS, dims);
      this.stepMm = Math.min(...spacingFromIjkToRAS(opts.ijkToRAS));
    } else {
      this.p2t = patientToTexture(dims, spacing, center);
      this.box = volumeAABB(dims, spacing, center);
      this.stepMm = Math.min(...spacing);
    }
    this.clim = opts.clim;
    this.shade = opts.shade ?? [0.35, 0.75, 0.35, 20];
    this.unit = opts.opacityUnitDistance ?? this.stepMm;
    this.dev = dev;
  }
  /** Replace the 256-entry rgba8 color/opacity LUT in place (no texture/bind-group churn).
   *  The bind group holds a stable view of lutTex, so the next render uses the new LUT. */
  setLUT(lut) {
    this.dev.queue.writeTexture({ texture: this.lutTex }, lut, { bytesPerRow: 256 * 4 }, [256, 1]);
  }
  /** The scalar range the LUT spans — window/level for the volume rendering. Re-packed into
   *  the material uniform on the next syncUniforms()/render, so no pipeline rebuild. */
  setClim(lo, hi) {
    this.clim = [lo, hi];
  }
  getClim() {
    return [this.clim[0], this.clim[1]];
  }
  /** Phong shading tuple [ka, kd, ks, shininess] — re-packed into the material uniform next
   *  render (VR presets carry their own lighting). [1,0,0,1] = flat emission (no shading). */
  setShade(shade) {
    this.shade = [shade[0], shade[1], shade[2], shade[3]];
  }
  origP2t;
  // sampling matrix + box at identity, for setWorldTransform
  origBox;
  uniformFloats() {
    return 28;
  }
  // mat4(16) + clim(4) + shade(4) + params(4)
  aabb() {
    return this.box;
  }
  sampleStep() {
    return this.stepMm;
  }
  /** The r32float 3D scalar texture (e.g. to share with a SliceRenderer for MPR). */
  volumeTexture() {
    return this.volTex;
  }
  /** Overwrite `depth` z-slices of the volume starting at `z`, in place. The bind group holds a
   *  stable view of volTex, so a render after this picks the new voxels up with no rebuild —
   *  which is what lets a volume be allocated first and filled as its slices arrive. `data` is
   *  one slab in the texture's own dtype (f32 unless the volume was created from a Uint8Array). */
  updateSlab(z, data, depth = 1) {
    const [nx, ny, nz] = this.dims;
    if (z < 0 || z + depth > nz) return;
    const bpe = data instanceof Uint8Array ? 1 : 4;
    this.dev.queue.writeTexture(
      { texture: this.volTex, origin: { x: 0, y: 0, z } },
      data,
      { offset: 0, bytesPerRow: nx * bpe, rowsPerImage: ny },
      [nx, ny, depth]
    );
  }
  /** r8unorm volumes sample /255, so clim is packed /normScale in the shader; a slice plane sharing this
   *  texture must use the same factor. 1 for f32 volumes. */
  normScaleOf() {
    return this.normScale;
  }
  /** Free this field's GPU textures (call when replacing it, e.g. a low-res proxy upgraded to full,
   *  or an LRU-evicted specimen) so VRAM isn't leaked across a menu of large volumes. */
  destroy() {
    this.volTex.destroy();
    this.lutTex.destroy();
  }
  /** Centre of the volume in world (RAS) at identity — a natural pivot for a transform widget. */
  worldCenter() {
    const [lo, hi] = this.origBox ?? this.box;
    return [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  }
  /** Place the volume in the world by a rigid transform M (worldFromLocal): the ray samples
   *  at p2t·M⁻¹·wp, so the volume appears moved/rotated. A Tier-A interactive update — caller
   *  does scene.syncUniforms() (which re-packs p2t AND refreshes the ray-entry AABB). */
  setWorldTransform(m) {
    if (!this.origP2t) {
      this.origP2t = this.p2t;
      this.origBox = this.box;
    }
    this.p2t = multiply(this.origP2t, invert(m));
    this.box = transformedAABB(m, this.origBox[0], this.origBox[1]);
  }
  /** RAS(patient) -> texture[0,1] matrix (encodes the real ijkToRAS geometry). */
  patientToTexture() {
    return this.p2t;
  }
  /** Re-place the volume in RAS without re-uploading voxels (a parent transform moved it). */
  setIjkToRAS(ijkToRAS) {
    this.p2t = patientToTextureFromIjkToRAS(ijkToRAS, this.dims);
    this.box = volumeAABBFromIjkToRAS(ijkToRAS, this.dims);
    this.stepMm = Math.min(...spacingFromIjkToRAS(ijkToRAS));
  }
  structMembers(s) {
    return [
      `  img${s}_p2t : mat4x4<f32>,`,
      `  img${s}_clim : vec4<f32>,`,
      // lo, hi, _, _
      `  img${s}_shade : vec4<f32>,`,
      // ka, kd, ks, shininess
      `  img${s}_params : vec4<f32>,`
      // opacity_unit_distance, _, _, _
    ].join("\n");
  }
  declareBindings(s, base) {
    return [
      `@group(0) @binding(${base}) var t_vol_img${s} : texture_3d<f32>;`,
      `@group(0) @binding(${base + 1}) var t_lut_img${s} : texture_2d<f32>;`
    ].join("\n");
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
fn sampc_img${s}(wp : vec3<f32>) -> f32 {
  let t4 = u_material.img${s}_p2t * vec4<f32>(transform_point_img${s}(wp), 1.0);
  return textureSampleLevel(t_vol_img${s}, s_lin, clamp(t4.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
}
fn sample_field_img${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  let t4 = u_material.img${s}_p2t * vec4<f32>(transform_point_img${s}(wp), 1.0);
  let tex = t4.xyz;
  if (any(tex < vec3<f32>(0.0)) || any(tex > vec3<f32>(1.0))) { return vec4<f32>(0.0); }
  let val = textureSampleLevel(t_vol_img${s}, s_lin, tex, 0.0).r;
  let lo = u_material.img${s}_clim.x; let hi = u_material.img${s}_clim.y;
  let tf = textureSampleLevel(t_lut_img${s}, s_lin, vec2<f32>(clamp((val - lo) / max(hi - lo, 1e-6), 0.0, 1.0), 0.5), 0.0);
  let step = u_material.scene.x;
  let unit = max(u_material.img${s}_params.x, 1e-3);
  let opacity = clamp(1.0 - pow(1.0 - clamp(tf.a, 0.0, 1.0), step / unit), 0.0, 1.0);
  if (opacity <= 0.001) { return vec4<f32>(0.0); }
  let h = step * 2.0;   // wider central difference -> smoother normals (less shading aliasing on coarse volumes)
  let g = vec3<f32>(
    sampc_img${s}(wp + vec3<f32>(h,0,0)) - sampc_img${s}(wp - vec3<f32>(h,0,0)),
    sampc_img${s}(wp + vec3<f32>(0,h,0)) - sampc_img${s}(wp - vec3<f32>(0,h,0)),
    sampc_img${s}(wp + vec3<f32>(0,0,h)) - sampc_img${s}(wp - vec3<f32>(0,0,h))) / (2.0 * h);
  let glen = length(g);
  let ka = u_material.img${s}_shade.x; let kd = u_material.img${s}_shade.y;
  let ks = u_material.img${s}_shade.z; let sh = u_material.img${s}_shade.w;
  var lit_srgb = tf.rgb * ka;
  if (glen > 1e-6) {
    var n = g / glen;
    if (dot(n, -rd) < 0.0) { n = -n; }
    let view_dir = normalize(-rd);
    let ldotn = dot(view_dir, n);
    if (ldotn > 0.0) {
      let refl = normalize(2.0 * ldotn * n - view_dir);
      let rdotv = max(0.0, dot(refl, view_dir));
      lit_srgb = tf.rgb * (ka + kd * ldotn) + vec3<f32>(ks * pow(rdotv, sh));
    }
  }
  let lit = srgb2physical(clamp(lit_srgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * opacity, opacity);
}`
    );
  }
  fillUniforms(out, off) {
    out.set(this.p2t, off);
    out[off + 16] = this.clim[0] / this.normScale;
    out[off + 17] = this.clim[1] / this.normScale;
    out[off + 20] = this.shade[0];
    out[off + 21] = this.shade[1];
    out[off + 22] = this.shade[2];
    out[off + 23] = this.shade[3];
    out[off + 24] = this.unit;
  }
  bindEntries(_s, base) {
    return [
      { binding: base, resource: this.volTex.createView() },
      { binding: base + 1, resource: this.lutTex.createView() }
    ];
  }
};
var RGBAVolumeField = class {
  kind = "rgba";
  bindingCount = 1;
  // baked rgba texture (sampler shared)
  clippable;
  tex;
  p2t;
  shade;
  unit;
  stepMm;
  box;
  constructor(tex, dims, spacing, opts = {}) {
    const center = opts.center ?? [0, 0, 0];
    this.tex = tex;
    if (opts.ijkToRAS) {
      this.p2t = patientToTextureFromIjkToRAS(opts.ijkToRAS, dims);
      this.box = volumeAABBFromIjkToRAS(opts.ijkToRAS, dims);
      this.stepMm = Math.min(...spacingFromIjkToRAS(opts.ijkToRAS));
    } else {
      this.p2t = patientToTexture(dims, spacing, center);
      this.box = volumeAABB(dims, spacing, center);
      this.stepMm = Math.min(...spacing);
    }
    this.shade = opts.shade ?? [0.3, 0.75, 0.45, 24];
    this.unit = opts.opacityUnitDistance ?? this.stepMm;
    this.clippable = opts.clippable ?? true;
  }
  uniformFloats() {
    return 24;
  }
  // mat4(16) + params(4) + shade(4)
  aabb() {
    return this.box;
  }
  sampleStep() {
    return this.stepMm;
  }
  /** Swap the baked texture in place (e.g. after re-baking an updated mask). The
   *  geometry is unchanged; the caller refreshes the SceneRenderer bind group. */
  setTexture(tex, destroyPrev = true) {
    if (destroyPrev && this.tex !== tex) this.tex.destroy();
    this.tex = tex;
  }
  get texture() {
    return this.tex;
  }
  structMembers(s) {
    return [
      `  rgba${s}_p2t : mat4x4<f32>,`,
      `  rgba${s}_params : vec4<f32>,`,
      // opacity_unit_distance, _, _, _
      `  rgba${s}_shade : vec4<f32>,`
      // ka, kd, ks, shininess
    ].join("\n");
  }
  declareBindings(s, base) {
    return `@group(0) @binding(${base}) var t_rgba${s} : texture_3d<f32>;`;
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
fn alpha_rgba${s}(wp : vec3<f32>) -> f32 {
  let t4 = u_material.rgba${s}_p2t * vec4<f32>(transform_point_rgba${s}(wp), 1.0);
  return textureSampleLevel(t_rgba${s}, s_lin, clamp(t4.xyz, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).a;
}
fn sample_field_rgba${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  let t4 = u_material.rgba${s}_p2t * vec4<f32>(transform_point_rgba${s}(wp), 1.0);
  let tex = t4.xyz;
  if (any(tex < vec3<f32>(0.0)) || any(tex > vec3<f32>(1.0))) { return vec4<f32>(0.0); }
  let c = textureSampleLevel(t_rgba${s}, s_lin, tex, 0.0);
  let step = u_material.scene.x;
  let unit = max(u_material.rgba${s}_params.x, 1e-3);
  let opacity = clamp(1.0 - pow(1.0 - clamp(c.a, 0.0, 1.0), step / unit), 0.0, 1.0);
  if (opacity <= 0.001) { return vec4<f32>(0.0); }
  let h = step * 2.0;   // wider central difference -> smoother normals (less shading aliasing on coarse volumes)
  let g = vec3<f32>(
    alpha_rgba${s}(wp + vec3<f32>(h,0,0)) - alpha_rgba${s}(wp - vec3<f32>(h,0,0)),
    alpha_rgba${s}(wp + vec3<f32>(0,h,0)) - alpha_rgba${s}(wp - vec3<f32>(0,h,0)),
    alpha_rgba${s}(wp + vec3<f32>(0,0,h)) - alpha_rgba${s}(wp - vec3<f32>(0,0,h))) / (2.0 * h);
  let glen = length(g);
  let ka = u_material.rgba${s}_shade.x; let kd = u_material.rgba${s}_shade.y;
  let ks = u_material.rgba${s}_shade.z; let sh = u_material.rgba${s}_shade.w;
  var lit_srgb = c.rgb * ka;
  if (glen > 1e-6) {
    var n = g / glen;
    if (dot(n, -rd) < 0.0) { n = -n; }
    let view_dir = normalize(-rd);
    let ldotn = dot(view_dir, n);
    if (ldotn > 0.0) {
      let refl = normalize(2.0 * ldotn * n - view_dir);
      let rdotv = max(0.0, dot(refl, view_dir));
      lit_srgb = c.rgb * (ka + kd * ldotn) + vec3<f32>(ks * pow(rdotv, sh));
    }
  }
  let lit = srgb2physical(clamp(lit_srgb, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * opacity, opacity);
}`
    );
  }
  fillUniforms(out, off) {
    out.set(this.p2t, off);
    out[off + 16] = this.unit;
    out[off + 20] = this.shade[0];
    out[off + 21] = this.shade[1];
    out[off + 22] = this.shade[2];
    out[off + 23] = this.shade[3];
  }
  bindEntries(_s, base) {
    return [{ binding: base, resource: this.tex.createView() }];
  }
};

// render/capsule-field.ts
var MAX2 = 256;
var CapsuleField = class {
  kind = "cap";
  bindingCount = 0;
  segA = new Float32Array(MAX2 * 4);
  // (ax,ay,az,radius)
  segB = new Float32Array(MAX2 * 4);
  // (bx,by,bz,_)
  colors = new Float32Array(MAX2 * 4);
  n = 0;
  maxR = 0;
  clippable;
  ghost;
  providesSkip = true;
  screen;
  sh;
  ka;
  kd;
  ks;
  light;
  constructor(segments = [], opts = {}) {
    this.setSegments(segments);
    this.sh = opts.shininess ?? 40;
    this.ka = opts.kAmbient ?? 0.35;
    this.kd = opts.kDiffuse ?? 0.8;
    this.ks = opts.kSpecular ?? 0.35;
    this.light = opts.lightColor ?? [1, 1, 1];
    this.clippable = opts.clippable ?? true;
    this.ghost = opts.ghost ?? false;
    this.screen = opts.screenSpace ?? false;
  }
  setSegments(list) {
    this.n = Math.min(list.length, MAX2);
    this.segA.fill(0);
    this.segB.fill(0);
    this.colors.fill(0);
    this.maxR = 0;
    for (let i = 0; i < this.n; i++) {
      const s = list[i];
      this.segA.set([s.a[0], s.a[1], s.a[2], s.radius], i * 4);
      this.segB.set([s.b[0], s.b[1], s.b[2], 0], i * 4);
      this.colors.set(s.color, i * 4);
      this.maxR = Math.max(this.maxR, s.radius);
    }
  }
  get count() {
    return this.n;
  }
  uniformFloats() {
    return 12 + MAX2 * 4 * 3;
  }
  // params + params2 + light + segA + segB + colors
  sampleStep() {
    return 1;
  }
  aabb() {
    if (this.n === 0) return [[-1, -1, -1], [1, 1, 1]];
    const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (let i = 0; i < this.n; i++) {
      const r = this.screen ? 0 : this.segA[i * 4 + 3];
      for (let a = 0; a < 3; a++) {
        lo[a] = Math.min(lo[a], this.segA[i * 4 + a] - r, this.segB[i * 4 + a] - r);
        hi[a] = Math.max(hi[a], this.segA[i * 4 + a] + r, this.segB[i * 4 + a] + r);
      }
    }
    if (this.screen) {
      const diag = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
      const m = Math.max(40, diag * 0.15);
      for (let a = 0; a < 3; a++) {
        lo[a] -= m;
        hi[a] += m;
      }
    }
    return [lo, hi];
  }
  structMembers(s) {
    return [
      `  cap${s}_params : vec4<f32>,`,
      // n_segments, visible, shininess, k_ambient
      `  cap${s}_params2 : vec4<f32>,`,
      // k_diffuse, k_specular, max_radius, _
      `  cap${s}_light : vec4<f32>,`,
      // light_color.rgb, _
      `  cap${s}_segA : array<vec4<f32>, ${MAX2}>,`,
      `  cap${s}_segB : array<vec4<f32>, ${MAX2}>,`,
      `  cap${s}_colors : array<vec4<f32>, ${MAX2}>,`
    ].join("\n");
  }
  declareBindings(_s, _base) {
    return "";
  }
  bindEntries(_s, _base) {
    return [];
  }
  skipWGSL(s) {
    return (
      /* wgsl */
      `
fn cap_closest${s}(p : vec3<f32>, a : vec3<f32>, b : vec3<f32>) -> vec3<f32> {
  let ba = b - a;
  let h = clamp(dot(p - a, ba) / max(dot(ba, ba), 1e-8), 0.0, 1.0);
  return a + ba * h;
}
fn skip_cap${s}(wp : vec3<f32>) -> f32 {
  let n = i32(u_material.cap${s}_params.x);
  if (n <= 0) { return 1.0e6; }
  var best = 1.0e12;
  for (var k = 0; k < n; k = k + 1) {
    let A = u_material.cap${s}_segA[k];
    if (A.w <= 0.0) { continue; }
    let c = cap_closest${s}(wp, A.xyz, u_material.cap${s}_segB[k].xyz);
    ${this.screen ? `let r = A.w * length(u_cam.eye.xyz - c) / max(u_cam.size.z, 1.0);` : `let r = A.w;`}
    best = min(best, length(wp - c) - r);
  }
  return max(best, 0.0);
}`
    );
  }
  samplingWGSL(s) {
    return (
      /* wgsl */
      `
fn sample_field_cap${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  let wp_r = transform_point_cap${s}(wp);
  let n = i32(u_material.cap${s}_params.x);
  var best_depth = -1.0;
  var best_c = vec3<f32>(0.0);
  var best_color = vec4<f32>(0.0);
  var found = false;
  for (var k = 0; k < n; k = k + 1) {
    let A = u_material.cap${s}_segA[k];
    if (A.w <= 0.0) { continue; }
    let c = cap_closest${s}(wp_r, A.xyz, u_material.cap${s}_segB[k].xyz);
    ${this.screen ? `let r = A.w * length(u_cam.eye.xyz - c) / max(u_cam.size.z, 1.0);` : `let r = A.w;`}
    let depth = r - length(wp_r - c);
    if (depth > best_depth) { best_depth = depth; best_c = c; best_color = u_material.cap${s}_colors[k]; found = true; }
  }
  if (!found || best_depth <= 0.0) { return vec4<f32>(0.0); }

  let to_wp = wp_r - best_c;
  var n_hat = to_wp / max(length(to_wp), 1e-6);
  if (dot(n_hat, -rd) < 0.0) { n_hat = -n_hat; }
  let view_dir = normalize(-rd);
  let ldotn = max(dot(view_dir, n_hat), 0.0);
  let refl = normalize(2.0 * ldotn * n_hat - view_dir);
  let rdotv = max(dot(refl, view_dir), 0.0);
  let sh = u_material.cap${s}_params.z;
  let ka = u_material.cap${s}_params.w; let kd = u_material.cap${s}_params2.x; let ks = u_material.cap${s}_params2.y;
  let base = best_color.rgb;
  let highlight = mix(base, u_material.cap${s}_light.rgb, 0.85);
  let lit = base * ka + base * (kd * ldotn) + highlight * (ks * pow(rdotv, sh));
  let col = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  ${this.ghost ? `let ghostScale = 0.5;` : `let ghostScale = 1.0;`}
  let opacity = clamp(best_color.a, 0.0, 1.0) * ghostScale;
  return vec4<f32>(col * opacity, opacity);
}`
    );
  }
  fillUniforms(out, off) {
    out[off + 0] = this.n;
    out[off + 1] = 1;
    out[off + 2] = this.sh;
    out[off + 3] = this.ka;
    out[off + 4] = this.kd;
    out[off + 5] = this.ks;
    out[off + 6] = this.maxR;
    out[off + 7] = -1;
    out[off + 8] = this.light[0];
    out[off + 9] = this.light[1];
    out[off + 10] = this.light[2];
    out.set(this.segA, off + 12);
    out.set(this.segB, off + 12 + MAX2 * 4);
    out.set(this.colors, off + 12 + MAX2 * 8);
  }
};

// render/bake.ts
var INIT_WGSL = (
  /* wgsl */
  `
struct U { dims : vec4<u32>, lo : vec4<u32> };   // lo = dispatch origin, so a paint stroke re-bakes only the box it touched
@group(0) @binding(0) var t_label : texture_3d<u32>;
@group(0) @binding(1) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u_pal : array<vec4<f32>, 256>;
@group(0) @binding(3) var<uniform> u : U;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let g = gid + u.lo.xyz;
  if (any(g >= u.dims.xyz)) { return; }
  let label = textureLoad(t_label, vec3<i32>(g), 0).r;
  let pal = u_pal[label & 255u];
  let present = select(0.0, 1.0, label != 0u);
  textureStore(t_out, vec3<i32>(g), vec4<f32>(pal.rgb, present * pal.a));
}`
);
var BLUR_WGSL = (
  /* wgsl */
  `
struct U { dims : vec4<u32>, axis_r : vec4<u32>, w : array<vec4<f32>, 4> };  // axis, radius; half-kernel weights
@group(0) @binding(0) var t_in : texture_3d<f32>;
@group(0) @binding(1) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u : U;
fn wt(i : u32) -> f32 { return u.w[i >> 2u][i & 3u]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (any(gid >= u.dims.xyz)) { return; }
  let c = vec3<i32>(gid);
  let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
  var av = vec3<i32>(0);
  if (u.axis_r.x == 0u) { av = vec3<i32>(1,0,0); } else if (u.axis_r.x == 1u) { av = vec3<i32>(0,1,0); } else { av = vec3<i32>(0,0,1); }
  let center = textureLoad(t_in, c, 0);
  var asum = center.a * wt(0u);
  let R = i32(u.axis_r.y);
  for (var i = 1; i <= R; i = i + 1) {
    let o = av * i;
    let p1 = clamp(c + o, vec3<i32>(0), dmax);
    let p2 = clamp(c - o, vec3<i32>(0), dmax);
    asum = asum + wt(u32(i)) * (textureLoad(t_in, p1, 0).a + textureLoad(t_in, p2, 0).a);
  }
  textureStore(t_out, c, vec4<f32>(center.rgb, asum));
}`
);
var BLUR_W_OFFSET = 32;
var BLUR_U_SIZE = BLUR_W_OFFSET + 64;
function gaussHalfKernel(sigma) {
  const radius = Math.max(1, Math.min(15, Math.ceil(3 * sigma)));
  const raw = new Float32Array(radius + 1);
  let total = 0;
  for (let i = 0; i <= radius; i++) {
    raw[i] = Math.exp(-(i * i) / (2 * sigma * sigma));
    total += (i === 0 ? 1 : 2) * raw[i];
  }
  const w = new Float32Array(16);
  for (let i = 0; i <= radius; i++) w[i] = raw[i] / total;
  return { radius, w };
}
var ColorizeBaker = class {
  /** `label` is either a CPU labelmap (baker allocates + uploads its own r8uint texture, the classic
   *  path) OR an EXTERNAL r8uint 3D texture the baker only READS (the shared-buffer path used by
   *  `algorithms/EditableSegmentation` — a compute effect writes the label texture on-GPU and the baker
   *  re-colorizes from it, no CPU round-trip). An external texture must be `r8uint` with at least
   *  TEXTURE_BINDING usage; the baker never writes or destroys it. */
  constructor(dev, label, dims) {
    this.dev = dev;
    this.dims = dims;
    const [dx, dy, dz] = dims;
    if (label instanceof GPUTexture) {
      this.labelTex = label;
      this.ownsLabel = false;
    } else {
      this.labelTex = dev.createTexture({ size: dims, dimension: "3d", format: "r8uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      dev.queue.writeTexture({ texture: this.labelTex }, label, { bytesPerRow: dx, rowsPerImage: dy }, dims);
      this.ownsLabel = true;
    }
    this.palBuf = dev.createBuffer({ size: 256 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.dimsBuf = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.dimsBuf, 0, new Uint32Array([dx, dy, dz, 0, 0, 0, 0, 0]));
    this.initPipe = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: INIT_WGSL }), entryPoint: "main" } });
    this.blurPipe = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: BLUR_WGSL }), entryPoint: "main" } });
    this.g = [Math.ceil(dx / 4), Math.ceil(dy / 4), Math.ceil(dz / 4)];
  }
  labelTex;
  ownsLabel;
  // false when the label texture is owned externally (shared buffer)
  scratch;
  // blur ping-pong (lazy; only when sigma > 0)
  palBuf;
  dimsBuf;
  initPipe;
  blurPipe;
  g;
  /** Re-upload an EDITED labelmap (same dims). Follow with bakeInto() to re-colorize into the caller's
   *  existing output textures — an in-place replace (no re-allocation, so a segmentation edit updates
   *  smoothly with no flash). */
  updateLabelmap(labelmap) {
    if (!this.ownsLabel) throw new Error("ColorizeBaker.updateLabelmap: label texture is external (write it via the owner, e.g. a compute effect), then call bakeInto()");
    const [dx, dy] = this.dims;
    this.dev.queue.writeTexture({ texture: this.labelTex }, labelmap, { bytesPerRow: dx, rowsPerImage: dy }, this.dims);
  }
  /** Re-upload only the voxel box `lo..hi` (inclusive) of an edited labelmap. A brush stamp touches a
   *  few thousand voxels; re-uploading the whole labelmap for them is what made live paint wait for
   *  the mouse button. Rows of a sub-box are not contiguous in the source, so they are repacked into
   *  a tight staging buffer first - still orders of magnitude less traffic than the full volume. */
  updateRegion(labelmap, lo, hi) {
    if (!this.ownsLabel) throw new Error("ColorizeBaker.updateRegion: label texture is external");
    const [dx, dy, dz] = this.dims;
    const x0 = Math.max(0, lo[0] | 0), y0 = Math.max(0, lo[1] | 0), z0 = Math.max(0, lo[2] | 0);
    const x1 = Math.min(dx - 1, hi[0] | 0), y1 = Math.min(dy - 1, hi[1] | 0), z1 = Math.min(dz - 1, hi[2] | 0);
    if (x1 < x0 || y1 < y0 || z1 < z0) return;
    const w = x1 - x0 + 1, h2 = y1 - y0 + 1, d = z1 - z0 + 1;
    if (w === dx && h2 === dy && d === dz) {
      this.updateLabelmap(labelmap);
      return;
    }
    const box = new Uint8Array(w * h2 * d);
    for (let k = 0; k < d; k++) {
      const srcZ = (z0 + k) * dx * dy, dstZ = k * w * h2;
      for (let j = 0; j < h2; j++) {
        const src = srcZ + (y0 + j) * dx + x0;
        box.set(labelmap.subarray(src, src + w), dstZ + j * w);
      }
    }
    this.dev.queue.writeTexture({ texture: this.labelTex, origin: [x0, y0, z0] }, box, { bytesPerRow: w, rowsPerImage: h2 }, [w, h2, d]);
  }
  /** Allocate an output texture sized/typed for this baker's labelmap (caller owns it). */
  output() {
    return this.dev.createTexture({ size: this.dims, dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
  }
  /** (Re)colorize into `out` with `palette` (256*4 f32: rgb + presence*opacity) and Gaussian
   *  `sigmaVoxels` (0 = crisp, for the 2D slice overlay). In place — reuses everything resident.
   *
   *  `region` rewrites only that voxel box of `out`, leaving the rest as it stands — the live paint
   *  path, where a brush stamp must not cost a pass over the whole volume. It applies to the CRISP
   *  bake only, and is ignored when smoothing, because the separable blur ping-pongs THROUGH `out`:
   *  the X pass would leave X-only-blurred alpha in the halo ring that the final Z pass does not
   *  cover, and no choice of boxes avoids it with two textures (the box would have to grow by the
   *  kernel radius in z and shrink by it in y at the same time). A region-accurate smooth bake needs
   *  a third scratch volume, which is not worth 8 bytes per voxel here. */
  bakeInto(out, palette, sigmaVoxels = 1.5, region) {
    const dev = this.dev, [dx, dy, dz] = this.dims;
    const palData = new Float32Array(256 * 4);
    palData.set(palette.subarray(0, Math.min(palette.length, 256 * 4)));
    dev.queue.writeBuffer(this.palBuf, 0, palData);
    const enc = dev.createCommandEncoder();
    const smooth = sigmaVoxels > 0;
    if (smooth && !this.scratch) this.scratch = this.output();
    const lo = [0, 0, 0];
    let g = this.g;
    if (region && !smooth) {
      const dims = [dx, dy, dz];
      const gg = [1, 1, 1];
      for (let a = 0; a < 3; a++) {
        const l = Math.max(0, Math.floor(region.lo[a])), h2 = Math.min(dims[a] - 1, Math.ceil(region.hi[a]));
        if (h2 < l) return;
        lo[a] = l;
        gg[a] = Math.ceil((h2 - l + 1) / 4);
      }
      g = gg;
    }
    dev.queue.writeBuffer(this.dimsBuf, 0, new Uint32Array([dx, dy, dz, 0, lo[0], lo[1], lo[2], 0]));
    const initDst = smooth ? this.scratch : out;
    const initBind = dev.createBindGroup({ layout: this.initPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: this.labelTex.createView() },
      { binding: 1, resource: initDst.createView() },
      { binding: 2, resource: { buffer: this.palBuf } },
      { binding: 3, resource: { buffer: this.dimsBuf } }
    ] });
    {
      const p = enc.beginComputePass();
      p.setPipeline(this.initPipe);
      p.setBindGroup(0, initBind);
      p.dispatchWorkgroups(...g);
      p.end();
    }
    if (smooth) {
      const s = this.scratch;
      const { radius, w } = gaussHalfKernel(sigmaVoxels);
      const passes = [[s, out, 0], [out, s, 1], [s, out, 2]];
      for (const [src, dst, axis2] of passes) {
        const ub = dev.createBuffer({ size: BLUR_U_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(ub, 0, new Uint32Array([dx, dy, dz, 0, axis2, radius, 0, 0]));
        dev.queue.writeBuffer(ub, BLUR_W_OFFSET, w);
        const b = dev.createBindGroup({ layout: this.blurPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: src.createView() },
          { binding: 1, resource: dst.createView() },
          { binding: 2, resource: { buffer: ub } }
        ] });
        const p = enc.beginComputePass();
        p.setPipeline(this.blurPipe);
        p.setBindGroup(0, b);
        p.dispatchWorkgroups(...this.g);
        p.end();
      }
    }
    dev.queue.submit([enc.finish()]);
  }
  destroy() {
    if (this.ownsLabel) this.labelTex.destroy();
    this.scratch?.destroy();
    this.palBuf.destroy();
    this.dimsBuf.destroy();
  }
};

// logic/paint-bus.ts
var listeners = /* @__PURE__ */ new Set();
function onPaint(cb) {
  listeners.add(cb);
  return () => listeners.delete(cb);
}

// logic/telemetry.ts
var DEFAULTS = { maxEvents: 2e4, maxSamples: 65536, idleGapMs: 6e4 };
function monotonic() {
  const p = globalThis.performance;
  return typeof p?.now === "function" ? () => p.now() : () => Date.now();
}
var SessionTelemetry = class {
  session;
  provenance;
  subject;
  now;
  wall;
  maxEvents;
  maxSamples;
  idleGapMs;
  t0;
  wall0;
  ev = [];
  evDropped = 0;
  countBy = /* @__PURE__ */ new Map();
  totalBy = /* @__PURE__ */ new Map();
  samples = /* @__PURE__ */ new Map();
  sampleDropped = /* @__PURE__ */ new Map();
  lastT = 0;
  idleSum = 0;
  longestIdle = 0;
  constructor(options2 = {}) {
    this.now = options2.now ?? monotonic();
    this.wall = options2.wall ?? (() => Date.now());
    this.maxEvents = options2.maxEvents ?? DEFAULTS.maxEvents;
    this.maxSamples = options2.maxSamples ?? DEFAULTS.maxSamples;
    this.idleGapMs = options2.idleGapMs ?? DEFAULTS.idleGapMs;
    this.t0 = this.now();
    this.wall0 = this.wall();
    this.session = options2.session ?? `s${this.wall0.toString(36)}`;
  }
  /** Record something that happened. The whole hot path is this function. */
  mark(kind, fields) {
    this.record(kind, void 0, fields);
  }
  /** Record something that took `ms`. Samples feed the exact percentiles in `summary()`. */
  time(kind, ms, fields) {
    this.record(kind, ms, fields);
  }
  /** Start a stopwatch; call the returned function when the thing finishes. */
  start(kind) {
    const begin = this.now();
    return (fields) => {
      const ms = this.now() - begin;
      this.record(kind, ms, fields);
      return ms;
    };
  }
  /** Record how long ago something started - for latency measured from a timestamp you were handed
   *  (a pointer event's own `timeStamp`, say) rather than from a stopwatch you started. */
  since(kind, startedAt, fields) {
    const ms = Math.max(0, this.now() - startedAt);
    this.record(kind, ms, fields);
    return ms;
  }
  /** Accumulate a running total (voxels painted, bytes stored). Not an event; no trace entry. */
  add(key, amount) {
    if (!Number.isFinite(amount)) return;
    this.totalBy.set(key, (this.totalBy.get(key) ?? 0) + amount);
  }
  count(kind) {
    return this.countBy.get(kind) ?? 0;
  }
  total(key) {
    return this.totalBy.get(key) ?? 0;
  }
  record(kind, ms, fields) {
    const t = this.now() - this.t0;
    if (this.countBy.size > 0 || this.ev.length > 0) {
      const gap = t - this.lastT;
      if (gap > this.idleGapMs) this.idleSum += gap;
      if (gap > this.longestIdle) this.longestIdle = gap;
    }
    this.lastT = t;
    this.countBy.set(kind, (this.countBy.get(kind) ?? 0) + 1);
    if (ms !== void 0 && Number.isFinite(ms)) {
      let s = this.samples.get(kind);
      if (!s) {
        s = [];
        this.samples.set(kind, s);
      }
      if (s.length < this.maxSamples) s.push(ms);
      else this.sampleDropped.set(kind, (this.sampleDropped.get(kind) ?? 0) + 1);
    }
    if (this.ev.length < this.maxEvents) {
      const e = { t, kind };
      if (ms !== void 0) e.ms = ms;
      if (fields) e.fields = fields;
      this.ev.push(e);
    } else this.evDropped++;
  }
  /** Everything derived, computed here and not while the user is working. */
  summary() {
    const span = this.lastT;
    const durations = {};
    for (const [kind, raw] of this.samples) {
      const s = [...raw].sort((a, b) => a - b);
      const at = (q) => s[Math.min(s.length - 1, Math.max(0, Math.ceil(q * s.length) - 1))];
      let sum = 0;
      for (const v of s) sum += v;
      durations[kind] = {
        n: s.length,
        sum,
        min: s[0],
        max: s[s.length - 1],
        mean: sum / s.length,
        p50: at(0.5),
        p90: at(0.9),
        p99: at(0.99),
        dropped: this.sampleDropped.get(kind) ?? 0
      };
    }
    return {
      session: this.session,
      started: new Date(this.wall0).toISOString(),
      ended: new Date(this.wall0 + span).toISOString(),
      durationMs: span,
      activeMs: Math.max(0, span - this.idleSum),
      longestIdleMs: this.longestIdle,
      provenance: this.provenance,
      subject: this.subject,
      counts: Object.fromEntries([...this.countBy].sort(([a], [b]) => a < b ? -1 : 1)),
      durations,
      totals: Object.fromEntries([...this.totalBy].sort(([a], [b]) => a < b ? -1 : 1)),
      events: this.ev,
      eventsDropped: this.evDropped
    };
  }
  /** Forget everything but the identity - for starting a new case in the same application. */
  reset() {
    this.ev = [];
    this.evDropped = 0;
    this.countBy.clear();
    this.totalBy.clear();
    this.samples.clear();
    this.sampleDropped.clear();
    this.t0 = this.now();
    this.wall0 = this.wall();
    this.lastT = 0;
    this.idleSum = 0;
    this.longestIdle = 0;
  }
};
var active = new SessionTelemetry();
function telemetry() {
  return active;
}

// logic/transforms.ts
var IDENTITY4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function rowMul(a, b) {
  const out = new Array(16).fill(0);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[r * 4 + k] * b[k * 4 + c];
    out[r * 4 + c] = s;
  }
  return out;
}
var parentTransformId = (n) => (n?.refs?.transform ?? [])[0];
function worldMatrix(transformId, nodes, _seen = /* @__PURE__ */ new Set()) {
  if (!transformId) return IDENTITY4.slice();
  if (_seen.has(transformId)) return IDENTITY4.slice();
  _seen.add(transformId);
  const t = nodes.get(transformId);
  if (!t || t.type !== "transform") return IDENTITY4.slice();
  const local = t.matrix ?? IDENTITY4;
  const parent = parentTransformId(t);
  return parent ? rowMul(worldMatrix(parent, nodes, _seen), local) : local.slice();
}
function worldForNode(node, nodes) {
  return worldMatrix(parentTransformId(node), nodes);
}

// render/scene-volume.ts
function interpTF(tf, s, comps) {
  if (!tf.length) return new Array(comps).fill(0);
  if (s <= tf[0][0]) return tf[0].slice(1, 1 + comps);
  const last = tf[tf.length - 1];
  if (s >= last[0]) return last.slice(1, 1 + comps);
  for (let i = 1; i < tf.length; i++) {
    if (s <= tf[i][0]) {
      const a = tf[i - 1], b = tf[i];
      const u = (s - a[0]) / Math.max(b[0] - a[0], 1e-9);
      return Array.from({ length: comps }, (_, c) => a[1 + c] + u * (b[1 + c] - a[1 + c]));
    }
  }
  return last.slice(1, 1 + comps);
}
function lutFromTransferFunctions(colorTF, opacityTF, clim) {
  const lut = new Uint8Array(256 * 4);
  for (let i = 0; i < 256; i++) {
    const s = clim[0] + i / 255 * (clim[1] - clim[0]);
    const [r, g, b] = interpTF(colorTF, s, 3);
    const [a] = interpTF(opacityTF, s, 1);
    lut[i * 4 + 0] = Math.round(Math.max(0, Math.min(1, r)) * 255);
    lut[i * 4 + 1] = Math.round(Math.max(0, Math.min(1, g)) * 255);
    lut[i * 4 + 2] = Math.round(Math.max(0, Math.min(1, b)) * 255);
    lut[i * 4 + 3] = Math.round(Math.max(0, Math.min(1, a)) * 255);
  }
  return lut;
}

// render/livescene.ts
var LiveScene = class {
  // LiveScene is the pure data model — no wire. A LiveSync (render/livesync.ts) owns the transport,
  // reconnect, coalescing, and echo suppression; it drives this model via receiveEvent()/applyRemote()
  // and observes it via subscribe(). httpBase stays only so managers can resolve blob URLs (blobBase).
  constructor(httpBase, managers) {
    this.httpBase = httpBase;
    this.managers = managers;
  }
  nodes = /* @__PURE__ */ new Map();
  view;
  // the renderer surface managers drive
  /** This place's origin id — stamps local writes and drives echo suppression. */
  origin = "local";
  seq = 0;
  // monotonic _changes sequence
  changeSubs = /* @__PURE__ */ new Set();
  /** Where this scene's blobs live when it was loaded from a static mrson document (its `blobBase`,
   *  resolved against the document URL) rather than served by a peer. */
  blobBaseHref;
  blobBase() {
    return this.blobBaseHref ?? new URL("blobs/", this.httpBase).href;
  }
  find(type) {
    for (const n of this.nodes.values()) if (n.type === type) return n;
    return void 0;
  }
  /** The union of node types the DisplayableManagers care about; LiveSync subscribes the peer to
   *  these on (re)connect. Public because LiveSync — not the model — owns the wire. */
  subscribedTypes() {
    return [...new Set(this.managers.flatMap((m) => m.interestedTypes))];
  }
  /** Union of node types the managers reproduce locally — the peer skips re-streaming their bulk updates
   *  (ARCHITECTURE: consumer-declared local authority over deterministic bulk). LiveSync sends it on subscribe. */
  localBulk() {
    return [...new Set(this.managers.flatMap((m) => m.localBulkTypes ?? []))];
  }
  interested(type) {
    return type ? this.managers.filter((m) => m.interestedTypes.includes(type)) : [];
  }
  // ── local authority + the _changes feed (ARCHITECTURE-2026-08-02) ───────────
  /** Observe the `_changes` feed. Controls use it to reflect current node state; LiveSync uses it to
   *  replicate out. Returns an unsubscribe function. */
  subscribe(cb) {
    this.changeSubs.add(cb);
    return () => {
      this.changeSubs.delete(cb);
    };
  }
  // A subscriber may itself write (a logic that derives one node from another, e.g.
  // logic/sequences.ts). Those nested changes are queued and delivered after the change that
  // caused them has reached EVERY subscriber, so the feed is in causal order for all of them —
  // LiveSync and a recorder see the cause before its consequences. The model itself is already
  // updated when write() returns; only the notification is ordered.
  feedQueue = [];
  feeding = false;
  feed(c) {
    this.feedQueue.push(c);
    if (this.feeding) return;
    this.feeding = true;
    try {
      for (let next = this.feedQueue.shift(); next; next = this.feedQueue.shift()) {
        for (const cb of this.changeSubs) {
          try {
            cb(next);
          } catch {
          }
        }
      }
    } finally {
      this.feeding = false;
    }
  }
  /** LOCAL authoritative write — how a Control or Interactor changes the scene. Applies the op to the
   *  model IMMEDIATELY (optimistic), notifies displayers, emits on the `_changes` feed, and — if the
   *  op is locally-originated — queues it for sync. Standalone and connected run the identical path;
   *  "connected" only adds a LiveSync peer downstream. Echo suppression is by construction: only
   *  local-origin ops are sent out, and an inbound remote op is applied via `applyRemote`, never here. */
  write(op) {
    const stamped = { ...op, origin: op.origin ?? this.origin, v: op.v ?? ++this.seq, role: op.role ?? "human" };
    const r = applyOp(this.nodes, stamped);
    if (r.changed) this.applied(r, stamped.origin, stamped.v, stamped);
  }
  writeMany(ops) {
    for (const o of ops) this.write(o);
  }
  /** Apply an op that arrived from a peer (inbound remote). Same mutation + notify as a local write,
   *  but NOT re-sent (echo suppression). Not yet on the wire path (inbound is still event-shaped in
   *  `handle`); present so Controls/tests exercise the symmetric remote path. */
  applyRemote(op) {
    const r = applyOp(this.nodes, op);
    if (r.changed) this.applied(r, op.origin ?? "remote", op.v ?? ++this.seq);
  }
  /** Fan a completed op mutation out to displayers + the `_changes` feed. `op` is set only for LOCAL
   *  writes so LiveSync replicates them (echo suppression: remote/event changes carry no op). */
  applied(r, origin, v, op) {
    if (r.kind === "del") {
      for (const m of this.managers) m.onNodeRemoved?.(r.id, this);
      this.feed({ id: r.id, kind: "remove", origin, v, op });
      return;
    }
    const node = this.nodes.get(r.id);
    if (!node) return;
    for (const m of this.interested(node.type)) m.onNodeAdded?.(node, this);
    this.feed({ id: r.id, type: node.type, kind: "upsert", origin, v, node, op });
  }
  // ── replay (SceneRecorder) ──────────────────────────────────────────────────
  // When applyView is false the model + _changes feed still update on every inbound event (so a
  // SceneRecorder keeps a LOSSLESS record of the live session), but the DISPLAYABLE MANAGERS are NOT
  // driven — the view is under replay control via applySnapshot(). Resuming live re-attaches the view
  // to the current model. This is the DVR head advancing while you scrub the past.
  applyView = true;
  /** Enter/leave replay mode. Leaving does NOT itself repaint — the caller reconciles the view to the
   *  desired node map (present or a seeked past) with applySnapshot(). */
  setLive(on) {
    this.applyView = on;
  }
  /** Drive the displayable managers so the VIEW reflects `target` (a full node map — the live model, or
   *  a SceneRecorder.seek(t) reconstruction), reconciling from `from` (what the view currently shows).
   *  Emits nothing on the _changes feed and does NOT mutate this.nodes — replay must not pollute the
   *  recording nor the authoritative model. Removes gone nodes, (re)adds new/changed ones (JSON-diff);
   *  heavy GPU resources keyed by id are reused by the managers, so scrubbing is cheap after the first
   *  fetch. */
  async applySnapshot(target, from, opts) {
    for (const [id, node] of from) {
      if (!target.has(id)) for (const m of this.interested(node.type)) m.onNodeRemoved?.(id, this);
    }
    for (const [id, node] of target) {
      const prev = from.get(id);
      if (!prev || JSON.stringify(prev) !== JSON.stringify(node) || opts?.force?.(node)) {
        for (const m of this.interested(node.type)) await m.onNodeAdded?.(node, this);
      }
    }
  }
  /** Apply one inbound event from a peer (via LiveSync). Slicer sends event-shaped changes (NodeAdded
   *  upsert / NodeRemoved / CameraModified / SceneClosed); each mutates the model, notifies displayers
   *  (unless replay froze the view), and emits on the `_changes` feed with a remote origin so Controls
   *  and the SceneRecorder reflect it. */
  /** A node this place created with a provisional id (put) now has the peer's real id: move it. */
  aliasNode(clientId, realId) {
    if (clientId === realId) return;
    const node = this.nodes.get(clientId);
    if (!node) return;
    this.nodes.delete(clientId);
    node.id = realId;
    this.nodes.set(realId, node);
    if (this.applyView) for (const m of this.interested(node.type)) {
      m.onNodeRemoved?.(clientId, this);
      m.onNodeAdded?.(node, this);
    }
    this.feed({ id: clientId, type: node.type, kind: "remove", origin: "remote", v: ++this.seq });
    this.feed({ id: realId, type: node.type, kind: "upsert", origin: "remote", v: ++this.seq, node });
  }
  async receiveEvent(ev, origin = "remote") {
    const e = ev.event;
    const live = this.applyView;
    if (e === "NodeAdded" && ev.node) {
      const node = ev.node;
      if (typeof ev.clientId === "string") this.aliasNode(ev.clientId, node.id);
      this.nodes.set(node.id, node);
      if (live) for (const m of this.interested(node.type)) await m.onNodeAdded?.(node, this);
      this.feed({ id: node.id, type: node.type, kind: "upsert", origin, v: ++this.seq, node });
    } else if (e === "NodeRemoved") {
      const id = ev.sourceId;
      const node = this.nodes.get(id);
      this.nodes.delete(id);
      if (live) for (const m of this.interested(node?.type)) m.onNodeRemoved?.(id, this);
      this.feed({ id, type: node?.type, kind: "remove", origin, v: ++this.seq });
    } else if (e === "SnapshotComplete") {
    } else if (e === "SceneClosed") {
      this.nodes.clear();
      if (live) for (const m of this.managers) m.onSceneClosed?.(this);
      this.feed({ id: "", kind: "reset", origin, v: ++this.seq });
    } else if (e === "SegmentationDisplayModified") {
      const id = ev.sourceId;
      const node = this.nodes.get(id);
      const disp = ev.display;
      if (node && disp) {
        for (const k of ["visible", "visible3D", "opacity", "fill2D", "outline2D", "segments"]) {
          if (k in disp) node[k] = disp[k];
        }
      }
      if (live) for (const m of this.interested("segmentation")) await m.onEvent?.(ev, this);
      if (node) this.feed({ id, type: "segmentation", kind: "upsert", origin, v: ++this.seq, node });
    } else if (e === "CameraModified") {
      const id = ev.sourceId;
      const node = this.nodes.get(id);
      if (node) {
        for (const k of ["position", "focalPoint", "viewUp", "viewAngle", "parallelScale"]) {
          if (k in ev) node[k] = ev[k];
        }
      }
      if (live) for (const m of this.interested("camera")) await m.onEvent?.(ev, this);
      if (node) this.feed({ id, type: "camera", kind: "upsert", origin, v: ++this.seq, node });
    } else {
      const t = this.nodes.get(ev.sourceId)?.type;
      if (live) for (const m of this.interested(t)) await m.onEvent?.(ev, this);
    }
  }
};
var CameraDisplayableManager = class {
  interestedTypes = ["camera"];
  last;
  apply(n, scene) {
    this.last = {
      position: n.position,
      focalPoint: n.focalPoint,
      viewUp: n.viewUp,
      viewAngle: n.viewAngle,
      parallelScale: n.parallelScale
    };
    scene.view?.setCamera(this.last);
  }
  onNodeAdded(node, scene) {
    this.apply(node, scene);
  }
  onEvent(ev, scene) {
    if (ev.event === "CameraModified") this.apply(ev, scene);
  }
};
var MarkupsDisplayableManager = class {
  interestedTypes = ["markup"];
  nodes = /* @__PURE__ */ new Map();
  // markup id -> its full node (points + geometry)
  field;
  // control-point glyphs (all markup types)
  lines;
  // connectors: line/angle/curve/plane geometry
  spheresFor(node) {
    const col = node.color ?? [1, 0.85, 0.2, 1];
    const cps = node.controlPoints ?? [];
    const radius = 3 * (node.glyphScale ?? 3);
    return cps.map((cp) => ({ center: cp.position, radius, color: [col[0], col[1], col[2], 1] }));
  }
  roiFields = /* @__PURE__ */ new Map();
  syncRoi(node, scene) {
    const key = "roi:" + node.id;
    if (node.markupType !== "roi" || node.visible === false || !node.center || !node.size) {
      if (this.roiFields.delete(key)) scene.view?.removeField(key);
      return;
    }
    const c = node.center, sz = node.size, col = node.color ?? [1, 0.85, 0.25, 1];
    const have = this.roiFields.get(key);
    if (have) {
      have.setBox(c, [sz[0] / 2, sz[1] / 2, sz[2] / 2]);
      scene.view?.redraw();
      return;
    }
    const f = new RoiBoxField(c, [sz[0] / 2, sz[1] / 2, sz[2] / 2], { color: [col[0], col[1], col[2]] });
    this.roiFields.set(key, f);
    scene.view?.setField(key, f);
  }
  /** Per-type connector geometry: line/angle connect consecutive control points; curve/closedCurve
   *  use Slicer's interpolated world polyline (closedCurve wraps); plane uses its 4 world corners. */
  segmentsFor(node) {
    const t = node.markupType;
    const col = node.color ?? [1, 0.85, 0.2, 1];
    const c = [col[0], col[1], col[2], 1];
    const cps = (node.controlPoints ?? []).map((p) => p.position);
    let pts = [];
    let closed = false;
    if (t === "line" || t === "angle") pts = cps;
    else if (t === "curve") pts = node.linePoints ?? cps;
    else if (t === "closedCurve") {
      pts = node.linePoints ?? cps;
      closed = true;
    } else if (t === "plane") {
      pts = node.corners ?? [];
      closed = true;
    } else return [];
    const segs = [];
    for (let i = 0; i + 1 < pts.length; i++) segs.push({ a: pts[i], b: pts[i + 1], radius: 3, color: c });
    if (closed && pts.length > 2) segs.push({ a: pts[pts.length - 1], b: pts[0], radius: 3, color: c });
    return segs;
  }
  allSpheres() {
    const out = [];
    for (const n of this.nodes.values()) out.push(...this.spheresFor(n));
    return out;
  }
  allSegments() {
    const out = [];
    for (const n of this.nodes.values()) out.push(...this.segmentsFor(n));
    return out;
  }
  /** 2D overlay items for the slice views: every control point (drawn in-plane or as a projection)
   *  and the connector polylines. Mirrors vtkMRMLMarkupsDisplayableManager's slice-view actors. */
  overlayItems() {
    const out = [];
    for (const n of this.nodes.values()) {
      const col = n.color ?? [1, 0.85, 0.2, 1];
      if (n.visible === false) continue;
      const cps = n.controlPoints ?? [];
      const radiusPx = Math.max(2, (n.glyphScale ?? 3) * 2);
      for (const cp of cps) out.push({ kind: "point", ras: cp.position, color: col, radiusPx, label: cp.label });
      const segs = this.segmentsFor(n);
      if (segs.length) {
        const pts = [segs[0].a, ...segs.map((sg) => sg.b)];
        out.push({ kind: "polyline", points: pts, color: col, widthPx: 2 });
      }
    }
    return out;
  }
  refresh(scene, first = false) {
    scene.view?.setOverlay?.("*", "markups", this.overlayItems());
    if (!this.field) this.field = new FiducialField(this.allSpheres(), { screenSpace: true, ghost: true, shininess: 60 });
    else this.field.setSpheres(this.allSpheres());
    if (!this.lines) this.lines = new CapsuleField(this.allSegments(), { screenSpace: true, ghost: true });
    else this.lines.setSegments(this.allSegments());
    if (first) {
      scene.view?.setField("markups", this.field);
      scene.view?.setField("markupLines", this.lines);
    } else scene.view?.redraw();
  }
  /** Every draggable control point, in the same order allSpheres() lays them out. */
  handles() {
    const out = [];
    for (const n of this.nodes.values()) {
      const cps = n.controlPoints ?? [];
      cps.forEach((cp, index) => out.push({ id: n.id, index, ras: cp.position }));
    }
    return out;
  }
  /** Optimistic local move of one control point (SlicerLive drag), before Slicer echoes it back.
   *  Keeps the glyph under the cursor with zero round-trip latency. */
  moveLocal(id, index, ras2, scene) {
    const n = this.nodes.get(id);
    const cps = n?.controlPoints;
    if (!cps || !cps[index]) return;
    cps[index].position = [...ras2];
    this.refresh(scene);
  }
  // ORIGIN / echo suppression: while the user drags a control point locally, that point is the
  // authoritative source — suppress the (stale) echo of our OWN move so it can't rubber-band the
  // glyph. AUTO-EXPIRING (a deadline, not a sticky flag): `touch()` on every drag frame extends the
  // window; it lapses ~holdMs after the last move, so a drag that never cleanly releases (pointer
  // left the canvas, JS error) can NEVER permanently freeze a markup's sync. The final flushed op's
  // echo (arriving well within holdMs) then re-syncs to the same value → no jump.
  heldUntil = /* @__PURE__ */ new Map();
  // "id:index" -> perf.now() deadline
  touch(id, index, holdMs = 250) {
    this.heldUntil.set(id + ":" + index, performance.now() + holdMs);
  }
  isHeld(id) {
    const now = performance.now();
    let held = false;
    for (const [k, t] of this.heldUntil) {
      if (t <= now) {
        this.heldUntil.delete(k);
        continue;
      }
      if (k.startsWith(id + ":")) held = true;
    }
    return held;
  }
  onNodeAdded(node, scene) {
    if (node.markupType === "roi") {
      this.syncRoi(node, scene);
      return;
    }
    if (node.visible === false) {
      this.onNodeRemoved(node.id, scene);
      return;
    }
    if (this.isHeld(node.id)) return;
    const first = !this.field;
    this.nodes.set(node.id, node);
    this.refresh(scene, first);
  }
  onNodeRemoved(id, scene) {
    if (this.roiFields.delete("roi:" + id)) scene.view?.removeField("roi:" + id);
    if (!this.nodes.delete(id) || !this.field) return;
    this.field.setSpheres(this.allSpheres());
    this.lines?.setSegments(this.allSegments());
    scene.view?.setOverlay?.("*", "markups", this.overlayItems());
    scene.view?.redraw();
  }
  onSceneClosed(scene) {
    this.nodes.clear();
    this.field = void 0;
    this.lines = void 0;
    scene.view?.setOverlay?.("*", "markups", []);
    scene.view?.removeField("markupLines");
    scene.view?.removeField("markups");
  }
};
var RoiCropDisplayableManager = class {
  interestedTypes = ["volumeRenderingDisplay", "markup"];
  crop = { enabled: false };
  rois = /* @__PURE__ */ new Map();
  recompute(scene) {
    const r = this.crop.enabled && this.crop.roiId ? this.rois.get(this.crop.roiId) : void 0;
    if (r) {
      const c = r.center, s = r.size;
      scene.view?.setClipBox(
        [c[0] - s[0] / 2, c[1] - s[1] / 2, c[2] - s[2] / 2],
        [c[0] + s[0] / 2, c[1] + s[1] / 2, c[2] + s[2] / 2]
      );
    } else {
      scene.view?.setClipBox(null);
    }
  }
  onNodeAdded(node, scene) {
    if (node.type === "volumeRenderingDisplay") {
      this.crop = { enabled: !!node.cropEnabled, roiId: node.refs?.roi?.[0] };
      this.recompute(scene);
    } else if (node.markupType === "roi" && node.center && node.size) {
      this.rois.set(node.id, { center: node.center, size: node.size });
      this.recompute(scene);
    }
  }
  onNodeRemoved(id, scene) {
    let changed = this.rois.delete(id);
    if (this.crop.roiId === id) {
      this.crop.roiId = void 0;
      changed = true;
    }
    if (changed) this.recompute(scene);
  }
  onSceneClosed(scene) {
    this.crop = { enabled: false };
    this.rois.clear();
    scene.view?.setClipBox(null);
  }
};
var SliceDisplayableManager = class _SliceDisplayableManager {
  interestedTypes = ["view"];
  static ORIENT = { Axial: "axial", Coronal: "coronal", Sagittal: "sagittal" };
  onNodeAdded(node, scene) {
    if (node.type !== "view" || node.kind !== "slice") return;
    const cell = node.layoutName;
    const m = node.sliceToRAS;
    if (!cell || !m || m.length < 16) return;
    const col = (c) => [m[c], m[4 + c], m[8 + c]];
    const norm3 = (v) => {
      const l = Math.hypot(v[0], v[1], v[2]) || 1;
      return [v[0] / l, v[1] / l, v[2] / l];
    };
    const nDir = norm3(col(2)), uDir = norm3(col(0)), vDir = norm3(col(1));
    const trans = [m[3], m[7], m[11]];
    const ax = [Math.abs(nDir[0]), Math.abs(nDir[1]), Math.abs(nDir[2])];
    const axis2 = ax[2] >= ax[0] && ax[2] >= ax[1] ? 2 : ax[1] >= ax[0] ? 1 : 0;
    const orient = _SliceDisplayableManager.ORIENT[node.orientation] ?? ["sagittal", "coronal", "axial"][axis2];
    const anatomical = ax[axis2] > 0.9999 && _SliceDisplayableManager.ORIENT[node.orientation] !== void 0;
    const plane = anatomical ? { orient, posMm: trans[axis2] } : { orient, posMm: trans[0] * nDir[0] + trans[1] * nDir[1] + trans[2] * nDir[2], basis: { uDir, vDir, nDir } };
    const fov = node.fieldOfView;
    if (fov && fov.length >= 2 && fov[0] > 0 && fov[1] > 0) {
      plane.centerRAS = trans;
      plane.fovX = fov[0];
      plane.fovY = fov[1];
    }
    plane.chrome = { orientationMarkerType: node.orientationMarkerType ?? 0, orientationMarkerSize: node.orientationMarkerSize ?? 20, rulerType: node.rulerType ?? 0 };
    scene.view?.setSlicePlane(cell, plane);
  }
};
var ViewStateDisplayableManager = class {
  interestedTypes = ["interaction", "selection", "crosshair", "segmentEditor"];
  state = {};
  push(scene) {
    scene.view?.setViewState?.(this.state);
  }
  onNodeAdded(node, scene) {
    if (node.type === "interaction") this.state.interaction = node;
    else if (node.type === "selection") this.state.selection = node;
    else if (node.type === "crosshair") this.state.crosshair = node;
    else if (node.type === "segmentEditor") this.state.segmentEditor = node;
    this.push(scene);
  }
  onSceneClosed(scene) {
    for (const k of Object.keys(this.state)) delete this.state[k];
    this.push(scene);
  }
  // same object: views hold a reference
};
var TransformDisplayableManager = class {
  interestedTypes = ["transform"];
  nodes = /* @__PURE__ */ new Map();
  onNodeAdded(node) {
    this.nodes.set(node.id, node);
  }
  onNodeRemoved(id) {
    this.nodes.delete(id);
  }
  onSceneClosed() {
    this.nodes.clear();
  }
};
var ThreeDViewDisplayableManager = class {
  interestedTypes = ["view"];
  onNodeAdded(node, scene) {
    if (node.type !== "view" || node.kind !== "3d") return;
    scene.view?.setViewChrome?.({
      id: node.id,
      layoutName: node.layoutName,
      boxVisible: node.boxVisible !== false,
      axisLabelsVisible: node.axisLabelsVisible !== false,
      backgroundColor: node.backgroundColor ?? [0.76, 0.76, 0.91],
      backgroundColor2: node.backgroundColor2 ?? [0.45, 0.45, 0.6],
      orientationMarkerType: node.orientationMarkerType ?? 0,
      rulerType: node.rulerType ?? 0
    });
  }
};
var LayoutDisplayableManager = class {
  interestedTypes = ["layout"];
  onNodeAdded(node, scene) {
    if (node.type === "layout") scene.view?.setLayout(node.arrangementName ?? "fourUp");
  }
};
function slice2DOpacities(node, visible) {
  if (!visible) return [0, 0];
  const overall = typeof node.opacity === "number" ? node.opacity : 1;
  const f = node.fill2D;
  const o = node.outline2D;
  const fill = f?.visible ?? true ? overall * (f?.opacity ?? 0.5) : 0;
  const outline = o?.visible ?? true ? overall * (o?.opacity ?? 1) : 0;
  return [fill, outline];
}
var segAlpha = (s) => s.visible === false ? 0 : Math.max(0, Math.min(1, typeof s.opacity === "number" ? s.opacity : 1));
var opacity3DOf = (node) => Math.max(0, Math.min(1, typeof node.opacity3D === "number" ? node.opacity3D : 1));
function segPalette(segments, scale2 = 1) {
  const p = new Float32Array(256 * 4);
  for (const s of segments ?? []) {
    const lv = s.labelValue, a = segAlpha(s) * scale2;
    if (lv > 0 && lv < 256 && a > 0) {
      p[lv * 4] = s.color[0];
      p[lv * 4 + 1] = s.color[1];
      p[lv * 4 + 2] = s.color[2];
      p[lv * 4 + 3] = a;
    }
  }
  return p;
}
function paletteKey(segments, opacity3D = 1) {
  return (segments ?? []).map((s) => `${s.labelValue}:${s.color.map((x) => x.toFixed(3)).join(",")}:${segAlpha(s).toFixed(3)}`).join("|") + "@" + opacity3D.toFixed(3);
}
var SegmentationDisplayableManager = class {
  constructor(dev, sigma = 1.5, onBytes) {
    this.dev = dev;
    this.sigma = sigma;
    this.onBytes = onBytes;
    onPaint((ev) => this.onPaintEvent(ev));
  }
  interestedTypes = ["segmentation"];
  baker;
  // resident: labelmap uploaded once, re-colorized in place
  overlayTex;
  // crisp (σ=0) — 2D slice overlay (reused every re-bake)
  volTex;
  // smoothed (σ) — 3D colorized field (reused every re-bake)
  field;
  segId;
  blobBaseHref = "";
  dims;
  ijkToRAS;
  palKey = "";
  palette;
  // the palette the resident bakes were made with (region re-bakes reuse it)
  palette3D;
  // ... and the 3D field's: the same colours, alpha scaled by opacity3D
  added = false;
  // is the 3D field currently in the view?
  scene;
  // ── live paint (logic/paint-bus.ts) ───────────────────────────────────────────────────────────
  // The brush hands over the box it touched; the label texture is updated there and then, and the
  // BAKES are coalesced to one per displayed frame. Two queues, because the two bakes cost very
  // different amounts: the 2D overlay is one compute pass over the touched box and runs every frame
  // the user paints, while the smoothed 3D field is four passes over the whole volume and runs only
  // when the GPU has caught up. The 3D queue is a flag, not a box: a full bake reads the current
  // label texture, so whenever it does run it has consumed every stroke since the last one - which
  // is exactly the "take everything that happened while I was busy" behaviour wanted, for free.
  pending2D = null;
  dirty3D = false;
  baking3D = false;
  drainQueued = false;
  absorbed = 0;
  // regions taken in since the last 3D bake, i.e. how far behind 3D is
  queuedAt = 0;
  // when the oldest region in the current drain arrived
  /** The zarr signature whose voxels the live path has already shown; a patch carrying it is a no-op. */
  liveSig = "";
  zarrSig = "";
  // signature of the current labelmap; changes when the segmentation is EDITED
  onPaintEvent(ev) {
    if (ev.kind === "reset") {
      if (!ev.segId || ev.segId === this.segId) this.liveSig = "";
      return;
    }
    if (ev.segId !== this.segId) return;
    if (ev.kind === "commit") {
      this.liveSig = JSON.stringify(ev.zarr);
      return;
    }
    if (!this.baker || !this.dims) return;
    if (ev.dims[0] !== this.dims[0] || ev.dims[1] !== this.dims[1] || ev.dims[2] !== this.dims[2]) return;
    const t = telemetry();
    const uploaded = t.start("seg.upload.region");
    this.baker.updateRegion(ev.labelmap, ev.lo, ev.hi);
    const box = [ev.hi[0] - ev.lo[0] + 1, ev.hi[1] - ev.lo[1] + 1, ev.hi[2] - ev.lo[2] + 1];
    uploaded({ voxels: box[0] * box[1] * box[2] });
    if (!this.pending2D) this.queuedAt = performance.now();
    this.pending2D = this.pending2D ? { lo: min3(this.pending2D.lo, ev.lo), hi: max3(this.pending2D.hi, ev.hi) } : { lo: ev.lo, hi: ev.hi };
    this.dirty3D = true;
    this.absorbed++;
    this.queueDrain();
  }
  queueDrain() {
    if (this.drainQueued) return;
    this.drainQueued = true;
    const run = () => {
      this.drainQueued = false;
      this.drain();
    };
    const raf = globalThis.requestAnimationFrame;
    if (raf) raf(run);
    else setTimeout(run, 8);
  }
  drain() {
    if (!this.baker || !this.palette) return;
    let drew = false;
    const t = telemetry();
    const box = this.pending2D;
    if (box && this.overlayTex) {
      this.pending2D = null;
      t.since("seg.2d.latency", this.queuedAt);
      const baked = t.start("seg.2d.bake");
      this.baker.bakeInto(this.overlayTex, this.palette, 0, box);
      baked({ voxels: (box.hi[0] - box.lo[0] + 1) * (box.hi[1] - box.lo[1] + 1) * (box.hi[2] - box.lo[2] + 1) });
      drew = true;
    }
    if (this.dirty3D && !this.baking3D && this.volTex) {
      this.dirty3D = false;
      this.baking3D = true;
      const baked = t.start("seg.3d.bake");
      this.baker.bakeInto(this.volTex, this.palette3D ?? this.palette, this.sigma);
      baked({ absorbed: this.absorbed });
      this.absorbed = 0;
      drew = true;
      void this.dev.queue.onSubmittedWorkDone().then(() => {
        this.baking3D = false;
        if (this.dirty3D) this.queueDrain();
      });
    }
    if (drew) this.scene?.view?.redraw();
  }
  async onNodeAdded(node, scene) {
    if (node.type !== "segmentation" || !node.zarr) return;
    this.scene = scene;
    const sig = JSON.stringify(node.zarr);
    if (this.baker && sig === this.zarrSig) {
      this.recolorizeIfChanged(node);
      this.apply(node, scene);
      return;
    }
    if (this.baker && sig === this.liveSig) {
      this.zarrSig = sig;
      this.recolorizeIfChanged(node);
      this.apply(node, scene);
      return;
    }
    this.blobBaseHref = scene.blobBase();
    const zv = await fetchZarrVolume(this.blobBaseHref, node.zarr, this.onBytes);
    const lab = Uint8Array.from(zv.data);
    const segments = node.segments ?? [];
    const sameDims = !!(this.baker && this.dims && zv.dims[0] === this.dims[0] && zv.dims[1] === this.dims[1] && zv.dims[2] === this.dims[2]);
    if (this.baker && sameDims) {
      this.zarrSig = sig;
      this.baker.updateLabelmap(lab);
      this.palKey = paletteKey(segments, opacity3DOf(node));
      this.recolorize(segments, opacity3DOf(node));
      this.apply(node, scene);
      return;
    }
    if (this.baker) this.reset(scene);
    this.zarrSig = sig;
    this.segId = node.id;
    this.dims = zv.dims;
    this.ijkToRAS = node.ijkToRAS;
    this.baker = new ColorizeBaker(this.dev, lab, zv.dims);
    this.overlayTex = this.baker.output();
    this.volTex = this.baker.output();
    this.palKey = paletteKey(segments, opacity3DOf(node));
    this.recolorize(segments, opacity3DOf(node));
    this.field = new RGBAVolumeField(this.volTex, zv.dims, [1, 1, 1], { ijkToRAS: this.ijkToRAS, shade: [0.3, 0.78, 0.5, 28], clippable: false });
    this.apply(node, scene);
  }
  /** Live display change (opacity/visibility/colour). Re-colorize IN PLACE only when the palette
   *  (colour or per-segment visibility) changed — the bulk labelmap is never re-fetched or
   *  re-uploaded, and the output textures are reused, so the 3D field + slice bind stay valid
   *  (a redraw suffices). Opacity-only changes skip the bake entirely. */
  onEvent(ev, scene) {
    if (ev.event !== "SegmentationDisplayModified" || ev.sourceId !== this.segId || !this.baker) return;
    const d = ev.display;
    this.recolorizeIfChanged(d);
    this.apply(d, scene);
  }
  recolorizeIfChanged(disp) {
    const segments = disp.segments ?? [], o3 = opacity3DOf(disp);
    const key = paletteKey(segments, o3);
    if (key !== this.palKey) {
      this.palKey = key;
      this.recolorize(segments, o3);
    }
  }
  /** Push current visibility/opacity to the view. The output textures are stable objects, so an
   *  in-place re-colorize needs only a redraw (no setField / scene rebuild); visibility flips add
   *  or remove the 3D field. */
  apply(disp, scene) {
    const visible = disp.visible !== false;
    const [fill, outline] = slice2DOpacities(disp, visible);
    scene.view?.setSegmentationOverlay(visible ? this.overlayTex : null, fill, outline);
    if (visible && disp.visible3D !== false && opacity3DOf(disp) > 0) {
      if (!this.added) {
        scene.view?.setField("seg:" + this.segId, this.field);
        this.added = true;
      } else scene.view?.redraw();
    } else if (this.added) {
      scene.view?.removeField("seg:" + this.segId);
      this.added = false;
    }
  }
  /** Re-colorize the crisp slice overlay (σ=0) + smoothed 3D field (σ) into the resident output
   *  textures from a palette — reuses the baker's uploaded labelmap, pipelines, and scratch. */
  recolorize(segments, opacity3D = 1) {
    const palette = this.palette = segPalette(segments);
    this.palette3D = opacity3D === 1 ? palette : segPalette(segments, opacity3D);
    this.baker.bakeInto(this.overlayTex, palette, 0);
    this.baker.bakeInto(this.volTex, this.palette3D, this.sigma);
    this.pending2D = null;
    this.dirty3D = false;
  }
  onNodeRemoved(id, scene) {
    if (id === this.segId) this.reset(scene);
  }
  onSceneClosed(scene) {
    this.reset(scene);
  }
  reset(scene) {
    if (this.added && this.segId) scene.view?.removeField("seg:" + this.segId);
    scene.view?.setSegmentationOverlay(null, 0, 0);
    this.baker?.destroy();
    this.overlayTex?.destroy();
    this.volTex?.destroy();
    this.baker = void 0;
    this.overlayTex = void 0;
    this.volTex = void 0;
    this.field = void 0;
    this.segId = void 0;
    this.added = false;
    this.palKey = "";
    this.palette = void 0;
    this.palette3D = void 0;
    this.zarrSig = "";
    this.liveSig = "";
    this.pending2D = null;
    this.dirty3D = false;
  }
};
function min3(a, b) {
  return [Math.min(a[0], b[0]), Math.min(a[1], b[1]), Math.min(a[2], b[2])];
}
function max3(a, b) {
  return [Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.max(a[2], b[2])];
}
var ModelDisplayableManager = class {
  interestedTypes = ["mesh", "modelDisplay", "folder"];
  // a folder's visibility hides its branch
  meshes = /* @__PURE__ */ new Map();
  displays = /* @__PURE__ */ new Map();
  geom = /* @__PURE__ */ new Map();
  loading = /* @__PURE__ */ new Set();
  blobBaseHref = "";
  timer;
  onNodeAdded(node, scene) {
    this.blobBaseHref = scene.blobBase();
    if (node.type === "mesh") this.meshes.set(node.id, node);
    else if (node.type === "modelDisplay") this.displays.set(node.id, node);
    this.schedule(scene);
  }
  onNodeRemoved(id, scene) {
    this.meshes.delete(id);
    this.displays.delete(id);
    this.geom.delete(id);
    this.schedule(scene);
  }
  onSceneClosed(scene) {
    this.meshes.clear();
    this.displays.clear();
    this.geom.clear();
    scene.view?.setMeshes?.([]);
  }
  /** setMeshes re-uploads EVERY mesh's buffers, so a burst of nodes (an atlas with hundreds of
   *  structures) is coalesced into one hand-over per ~frame instead of one per node. */
  schedule(scene) {
    if (this.timer !== void 0) return;
    this.timer = setTimeout(() => {
      this.timer = void 0;
      void this.refresh(scene);
    }, 30);
  }
  /** The display node that decides how this mesh looks: the first VISIBLE one, else the first. */
  displayFor(mesh) {
    let first;
    for (const id of mesh.refs?.display ?? []) {
      const d = this.displays.get(id);
      if (!d) continue;
      first ??= d;
      if (d.visible !== false) return d;
    }
    return first;
  }
  async ensureGeom(mesh, scene) {
    const key = `${mesh.points}|${mesh.triangles}`;
    if (!mesh.points || !mesh.triangles) return;
    const have = this.geom.get(mesh.id);
    if (have?.key === key || this.loading.has(mesh.id)) return;
    this.loading.add(mesh.id);
    try {
      const [p, t] = await Promise.all([
        getBlobFetch()(new URL(mesh.points, this.blobBaseHref).href).then((r) => r.arrayBuffer()),
        getBlobFetch()(new URL(mesh.triangles, this.blobBaseHref).href).then((r) => r.arrayBuffer())
      ]);
      this.geom.set(mesh.id, { key, positions: new Float32Array(p), indices: new Uint32Array(t) });
    } finally {
      this.loading.delete(mesh.id);
    }
    this.schedule(scene);
  }
  // deno-lint-ignore require-await
  async refresh(scene) {
    const view = scene.view;
    if (!view?.setMeshes) return;
    const out = [];
    for (const m of this.meshes.values()) {
      if (!m.points || !m.triangles) continue;
      const d = this.displayFor(m);
      if (!effectiveVisible(m, scene.nodes, d ? d.visible !== false : true)) continue;
      const g = this.geom.get(m.id);
      if (!g || g.key !== `${m.points}|${m.triangles}`) {
        void this.ensureGeom(m, scene);
        continue;
      }
      const col = d?.color ?? [0.8, 0.8, 0.8, 1];
      out.push({ id: m.id, positions: g.positions, indices: g.indices, color: [col[0], col[1], col[2]], opacity: d?.opacity ?? 1 });
    }
    view.setMeshes(out);
  }
};
var VolumeLayersDisplayableManager = class {
  constructor(dev, onBytes) {
    this.dev = dev;
    this.onBytes = onBytes;
  }
  interestedTypes = ["image", "scalarVolumeDisplay", "labelMapDisplay", "colorTable", "sliceComposite", "transform"];
  images = /* @__PURE__ */ new Map();
  displays = /* @__PURE__ */ new Map();
  tables = /* @__PURE__ */ new Map();
  composites = /* @__PURE__ */ new Map();
  // layoutName -> node
  blobBaseHref = "";
  /** Free an image's GPU volume as soon as its node is removed, instead of leaving it to the garbage
   *  collector. For a page that replaces its data over and over (a case list, SEGRoulette's spin): GC
   *  does not see GPU memory, so several volumes can pile up before one is collected. Off by default,
   *  because another view may still hold the texture (a slice dropped in 3D). */
  releaseOnRemove = false;
  async onNodeAdded(node, scene) {
    this.blobBaseHref = scene.blobBase();
    if (node.type === "image") {
      const e = this.images.get(node.id);
      if (e) {
        e.node = node;
        this.applyEffectiveIjk(node.id, scene);
      } else this.images.set(node.id, { node });
    } else if (node.type === "transform") {
      for (const id of this.images.keys()) this.applyEffectiveIjk(id, scene);
    } else if (node.type === "scalarVolumeDisplay" || node.type === "labelMapDisplay") this.displays.set(node.id, node);
    else if (node.type === "colorTable") this.tables.set(node.id, node);
    else if (node.type === "sliceComposite") this.composites.set(node.layoutName, node);
    await this.refresh(scene);
  }
  onNodeRemoved(id, scene) {
    const gone = this.images.get(id)?.field;
    this.images.delete(id);
    this.displays.delete(id);
    this.tables.delete(id);
    for (const [k, c] of this.composites) if (c.id === id) this.composites.delete(k);
    void this.refresh(scene).then(() => {
      if (gone && this.releaseOnRemove) gone.destroy();
    });
  }
  onSceneClosed(scene) {
    this.images.clear();
    this.displays.clear();
    this.tables.clear();
    for (const k of this.composites.keys()) scene.view?.setSliceLayers?.(k, {});
    this.composites.clear();
  }
  /** world(transform chain) · base ijkToRAS — the geometry the field is actually placed with. */
  effIjkOf(node, scene) {
    return rowMul(worldForNode(node, scene.nodes), node.ijkToRAS);
  }
  /** Re-place an image's field if its effective (transform-composed) geometry changed. */
  applyEffectiveIjk(id, scene) {
    const e = this.images.get(id);
    if (!e) return;
    const eff = this.effIjkOf(e.node, scene);
    const sig = JSON.stringify(eff);
    if (sig === e.effIjk) return;
    e.effIjk = sig;
    if (e.field) e.field.setIjkToRAS(eff);
  }
  displayFor(image) {
    const ids = image.refs?.display ?? [];
    for (const id of ids) {
      const d = this.displays.get(id);
      if (d) return d;
    }
    return void 0;
  }
  lutFor(display) {
    const cid = (display?.refs?.color ?? [])[0];
    const t = cid ? this.tables.get(cid) : void 0;
    const entries = t?.entries;
    if (!entries || entries.length !== 256) return void 0;
    const lut = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      lut[i * 4] = entries[i][0] * 255;
      lut[i * 4 + 1] = entries[i][1] * 255;
      lut[i * 4 + 2] = entries[i][2] * 255;
      lut[i * 4 + 3] = 255;
    }
    if (entries.every((e, i) => Math.abs(e[0] * 255 - i) < 1 && Math.abs(e[1] * 255 - i) < 1 && Math.abs(e[2] * 255 - i) < 1)) return void 0;
    return lut;
  }
  labelTableFor(display) {
    const cid = (display?.refs?.color ?? [])[0];
    const t = cid ? this.tables.get(cid) : void 0;
    const entries = t?.entries;
    if (!entries?.length) return void 0;
    const table = new Uint8Array(entries.length * 4);
    entries.forEach((e, i) => {
      table[i * 4] = e[0] * 255;
      table[i * 4 + 1] = e[1] * 255;
      table[i * 4 + 2] = e[2] * 255;
      table[i * 4 + 3] = (e[3] ?? 1) * 255;
    });
    return table;
  }
  async ensureField(id, scene) {
    const e = this.images.get(id);
    if (!e || !e.node.zarr) return void 0;
    if (e.field) return e.field;
    if (e.loading) return void 0;
    e.loading = true;
    try {
      e.zv = await fetchZarrVolume(this.blobBaseHref, e.node.zarr, this.onBytes);
      const lut = new Uint8Array(256 * 4);
      for (let i = 0; i < 256; i++) {
        lut[i * 4] = lut[i * 4 + 1] = lut[i * 4 + 2] = i;
        lut[i * 4 + 3] = 255;
      }
      const eff = this.effIjkOf(e.node, scene);
      e.effIjk = JSON.stringify(eff);
      e.field = new ImageField(this.dev, e.zv.data, e.zv.dims, [1, 1, 1], lut, { clim: e.zv.range, ijkToRAS: eff });
    } finally {
      e.loading = false;
    }
    void this.refresh(scene);
    return e.field;
  }
  scalarLayer(id, scene) {
    if (!id) return void 0;
    const e = this.images.get(id);
    if (!e) return void 0;
    if (e.node.visible === false) return void 0;
    if (!e.field) {
      void this.ensureField(id, scene);
      return void 0;
    }
    const d = this.displayFor(e.node);
    const range = e.zv?.range ?? [0, 1];
    const win = d?.window ?? range[1] - range[0];
    const lev = d?.level ?? (range[0] + range[1]) / 2;
    return { field: e.field, win, lev, lut: this.lutFor(d), interpolate: d?.interpolate ?? true, name: e.node.name };
  }
  // deno-lint-ignore require-await
  async refresh(scene) {
    const view = scene.view;
    if (!view?.setSliceLayers) return;
    for (const [layoutName, comp] of this.composites) {
      const refs = comp.refs ?? {};
      const layers = { linked: !!comp.linkedControl };
      const bg = this.scalarLayer(refs.background?.[0], scene);
      if (bg) layers.background = bg;
      const fg = this.scalarLayer(refs.foreground?.[0], scene);
      if (fg) layers.foreground = { ...fg, opacity: comp.foregroundOpacity ?? 0, compositing: comp.compositing ?? 0 };
      const lid = refs.label?.[0];
      if (lid) {
        const e = this.images.get(lid);
        if (e && !e.field) void this.ensureField(lid, scene);
        const table = this.labelTableFor(e ? this.displayFor(e.node) : void 0);
        if (e?.field && table) layers.label = { field: e.field, table, opacity: comp.labelOpacity ?? 1, name: e.node.name };
      }
      view.setSliceLayers(layoutName, layers);
    }
  }
};
var VolumeRenderingDisplayableManager = class {
  constructor(dev, onBytes) {
    this.dev = dev;
    this.onBytes = onBytes;
  }
  interestedTypes = ["image", "volumeRenderingDisplay", "scalarVolumeDisplay", "transferFunction", "transform"];
  image;
  tf;
  scalarDisp;
  vrDisplayId;
  vrVisible = false;
  zv;
  field;
  building = false;
  blobBaseHref = "";
  view;
  /** As VolumeLayersDisplayableManager.releaseOnRemove: free the GPU volume when its image node goes. */
  releaseOnRemove = false;
  async onNodeAdded(node, scene) {
    this.blobBaseHref = scene.blobBase();
    this.view = scene.view;
    if (node.type === "image") {
      if (!this.image) this.image = node;
      else if (node.id === this.image.id) {
        const prev = this.effSig;
        this.image = node;
        this.replaceGeometry(scene, prev);
      }
    } else if (node.type === "transform") {
      if (this.image) {
        const prev = this.effSig;
        this.replaceGeometry(scene, prev);
      }
    } else if (node.type === "volumeRenderingDisplay") {
      this.vrDisplayId = node.id;
      this.vrVisible = !!node.visible;
    } else if (node.type === "transferFunction") {
      this.tf = node;
      this.reLUT();
    } else if (node.type === "scalarVolumeDisplay") {
      const mine = (this.image?.refs?.display ?? []).includes(node.id);
      if (mine || !this.image && !this.scalarDisp) {
        this.scalarDisp = node;
        this.pushVolume();
      }
    }
    await this.ensureField(scene);
    this.view?.showVolume3D(!!(this.field && this.vrVisible));
  }
  onEvent() {
  }
  onNodeRemoved(id, scene) {
    if (id === this.image?.id) {
      this.reset(scene);
      return;
    }
    if (id === this.vrDisplayId) {
      this.vrVisible = false;
      this.vrDisplayId = void 0;
      scene.view?.showVolume3D(false);
    }
  }
  onSceneClosed(scene) {
    this.reset(scene);
  }
  reset(scene) {
    const gone = this.field;
    this.image = this.tf = this.scalarDisp = void 0;
    this.zv = this.field = void 0;
    this.vrVisible = false;
    this.vrDisplayId = void 0;
    scene.view?.setVolumeField(null);
    scene.view?.showVolume3D(false);
    if (gone && this.releaseOnRemove) gone.destroy();
  }
  effSig = "";
  /** world(transform chain) · base ijkToRAS for the tracked image. */
  effIjk(scene) {
    return this.image ? rowMul(worldForNode(this.image, scene.nodes), this.image.ijkToRAS) : IDENTITY4.slice();
  }
  /** Re-place the 3D field if the effective geometry changed (base moved or a transform edited). */
  replaceGeometry(scene, prevSig) {
    const eff = this.effIjk(scene);
    const sig = JSON.stringify(eff);
    if (sig === prevSig) return;
    this.effSig = sig;
    if (this.field) {
      this.field.setIjkToRAS(eff);
      this.view?.setVolumeField(this.field, this.wl());
      this.view?.redraw();
    }
  }
  wl() {
    const range = this.zv?.range ?? [0, 1];
    const win = this.scalarDisp?.window ?? range[1] - range[0];
    const lev = this.scalarDisp?.level ?? (range[0] + range[1]) / 2;
    return { win, lev };
  }
  pushVolume() {
    if (this.field) this.view?.setVolumeField(this.field, this.wl());
  }
  reLUT() {
    if (this.field && this.zv) {
      this.field.setLUT(this.buildLUT(this.zv.range));
      this.view?.redraw();
    }
  }
  async ensureField(scene) {
    if (this.field || this.building || !this.image?.zarr) return;
    this.building = true;
    if (!this.zv) this.zv = await fetchZarrVolume(this.blobBaseHref, this.image.zarr, this.onBytes);
    const ijkToRAS = rowMul(worldForNode(this.image, scene.nodes), this.image.ijkToRAS);
    this.effSig = JSON.stringify(ijkToRAS);
    this.field = new ImageField(this.dev, this.zv.data, this.zv.dims, [1, 1, 1], this.buildLUT(this.zv.range), { clim: this.zv.range, ijkToRAS, shade: [0.25, 0.75, 0.5, 24] });
    this.building = false;
    this.view?.setVolumeField(this.field, this.wl());
  }
  // 256-entry rgba8 LUT sampled across the DATA RANGE (clim is fixed to that range).
  buildLUT(range) {
    const cs = this.tf?.colorStops;
    const os = this.tf?.scalarOpacity;
    if (cs?.length && os?.length) {
      const colorTF = cs.map((s) => [s.value, s.rgba[0], s.rgba[1], s.rgba[2]]);
      const opac = os.map((s) => [s.value, s.opacity]);
      return lutFromTransferFunctions(colorTF, opac, range);
    }
    const win = this.scalarDisp?.window ?? range[1] - range[0];
    const lev = this.scalarDisp?.level ?? (range[0] + range[1]) / 2;
    const lo = lev - win / 2, hi = lev + win / 2;
    const lut = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      const v = range[0] + i / 255 * (range[1] - range[0]);
      const g = Math.max(0, Math.min(1, (v - lo) / Math.max(hi - lo, 1e-6)));
      lut[i * 4] = lut[i * 4 + 1] = lut[i * 4 + 2] = Math.round(g * 255);
      lut[i * 4 + 3] = Math.round(Math.max(0, Math.min(1, (g - 0.15) / 0.85)) * 200);
    }
    return lut;
  }
};
var ModuleRegistryDisplayableManager = class {
  interestedTypes = ["module"];
  modules = /* @__PURE__ */ new Map();
  onNodeAdded(node) {
    this.modules.set(node.id, node);
  }
  onNodeRemoved(id) {
    this.modules.delete(id);
  }
  onSceneClosed() {
    this.modules.clear();
  }
  /** Modules offered by one server (from `node.server`, or `source.server`). */
  byServer(server) {
    return [...this.modules.values()].filter((m) => (m.server ?? m.source?.server) === server);
  }
};

// render/moduleserver/live-views.ts
var PEER_STROKE_MS = 60;
var PAINT_COMMIT_IDLE_MS = 120;
var PAINT_COMMIT_MAX_MS = 1500;
var SLAB_MM = 1.5;
var CELL_COLORS = { Red: "#f05a5a", Yellow: "#f0d24a", Green: "#5ad07a" };
function mountLiveViews(gpu, root, cfg) {
  const withChrome = cfg.chrome !== false;
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = preferred + "-srgb";
  const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
  root.style.display = "block";
  const makeCanvas2 = (parent, css2) => {
    const c = document.createElement("canvas");
    c.style.cssText = css2;
    parent.appendChild(c);
    return c;
  };
  const makeCell = (name, label, color) => {
    const el = document.createElement("div");
    el.className = "lv-cell";
    el.dataset.cell = name;
    el.style.cssText = "position:absolute;display:none;overflow:hidden;background:#0a0b10";
    const canvas = makeCanvas2(el, "position:absolute;inset:0;width:100%;height:100%;display:block;background:#000;touch-action:none");
    const lab = document.createElement("div");
    lab.textContent = label;
    lab.className = "lv-cell-label";
    lab.style.cssText = `position:absolute;top:4px;left:6px;font:700 11px system-ui;pointer-events:none;opacity:.85;color:${color}`;
    el.appendChild(lab);
    root.appendChild(el);
    const ctx = canvas.getContext("webgpu");
    ctx.configure({ device: gpu.device, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
    return { el, canvas, ctx };
  };
  const three = makeCell("3D", "3D", "#9fb3d0");
  const threeOverlay = makeCanvas2(three.el, "position:absolute;inset:0;width:100%;height:100%;pointer-events:none");
  let chrome3d;
  const AXIS_LABELS = [[[1, 0, 0], "R"], [[-1, 0, 0], "L"], [[0, 1, 0], "A"], [[0, -1, 0], "P"], [[0, 0, 1], "S"], [[0, 0, -1], "I"]];
  const drawThreeOverlay = () => {
    const ov = threeOverlay, g = ov.getContext("2d");
    if (ov.width !== three.canvas.width || ov.height !== three.canvas.height) {
      ov.width = three.canvas.width;
      ov.height = three.canvas.height;
    }
    g.clearRect(0, 0, ov.width, ov.height);
    if (!threeVisible || !chrome3d) return;
    const w = ov.width, h2 = ov.height;
    const proj = (p) => camera.worldToDisplay(p, w, h2);
    let lo = [-100, -100, -100], hi = [100, 100, 100];
    if (volumeField) [lo, hi] = volumeField.aabb().map((v) => [...v]);
    for (const m of meshes) {
      const b = m.positions;
      for (let i = 0; i < b.length; i += 3) {
        lo = [Math.min(lo[0], b[i]), Math.min(lo[1], b[i + 1]), Math.min(lo[2], b[i + 2])];
        hi = [Math.max(hi[0], b[i]), Math.max(hi[1], b[i + 1]), Math.max(hi[2], b[i + 2])];
      }
      if (b.length > 3e3) break;
    }
    if (chrome3d.boxVisible) {
      g.strokeStyle = "rgba(255,255,255,0.75)";
      g.lineWidth = 1 * dpr;
      g.beginPath();
      const cs = [];
      for (let i = 0; i < 8; i++) cs.push([i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]]);
      const P = cs.map(proj);
      for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) {
        const j = i | bit;
        if (j !== i && P[i].depth > 0 && P[j].depth > 0) {
          g.moveTo(P[i].x, P[i].y);
          g.lineTo(P[j].x, P[j].y);
        }
      }
      g.stroke();
    }
    if (chrome3d.axisLabelsVisible) {
      const c = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
      const half = [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2, (hi[2] - lo[2]) / 2];
      g.font = `bold ${13 * dpr}px system-ui`;
      g.textAlign = "center";
      g.textBaseline = "middle";
      for (const [d, label] of AXIS_LABELS) {
        const p = proj([c[0] + d[0] * half[0] * 1.08, c[1] + d[1] * half[1] * 1.08, c[2] + d[2] * half[2] * 1.08]);
        if (p.depth <= 0) continue;
        g.fillStyle = "rgba(0,0,0,0.6)";
        g.beginPath();
        g.arc(p.x, p.y, 10 * dpr, 0, Math.PI * 2);
        g.fill();
        g.fillStyle = "#fff";
        g.fillText(label, p.x, p.y);
      }
    }
    if (chrome3d.orientationMarkerType > 0) drawOrientationMarker(g, w, h2, (p) => {
      const q = camera.worldToDisplay([camera.focalPoint[0] + p[0], camera.focalPoint[1] + p[1], camera.focalPoint[2] + p[2]], w, h2);
      const f = camera.worldToDisplay(camera.focalPoint, w, h2);
      return { dx: q.x - f.x, dy: q.y - f.y };
    }, 1);
  };
  const drawOrientationMarker = (g, w, h2, dir, scaleMm) => {
    const size = 36 * dpr, cx = w - size - 10 * dpr, cy = h2 - size - 10 * dpr;
    const axes = [[[1, 0, 0], "R", "#ff6b6b"], [[0, 1, 0], "A", "#6bff8f"], [[0, 0, 1], "S", "#6b9bff"]];
    g.lineWidth = 2 * dpr;
    g.font = `bold ${11 * dpr}px system-ui`;
    g.textAlign = "center";
    g.textBaseline = "middle";
    for (const [d, label, col] of axes) {
      const v = dir([d[0] * scaleMm, d[1] * scaleMm, d[2] * scaleMm]);
      const l = Math.hypot(v.dx, v.dy) || 1;
      const ex = cx + v.dx / l * size * 0.8, ey = cy + v.dy / l * size * 0.8;
      g.strokeStyle = col;
      g.beginPath();
      g.moveTo(cx, cy);
      g.lineTo(ex, ey);
      g.stroke();
      g.fillStyle = col;
      g.fillText(label, cx + v.dx / l * size, cy + v.dy / l * size);
    }
  };
  const camera = VtkCamera.slicerDefault();
  let scene = null;
  const fields3d = /* @__PURE__ */ new Map();
  let volumeField = null, volumeShown3D = false;
  let clip = null;
  let threeVisible = false;
  const sizeCanvas = (c) => {
    c.width = Math.max(1, Math.round(c.clientWidth * dpr));
    c.height = Math.max(1, Math.round(c.clientHeight * dpr));
  };
  const clearCanvas = (ctx) => {
    const enc = gpu.device.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: ctx.getCurrentTexture().createView({ format: srgb }), clearValue: { r: 0.02, g: 0.024, b: 0.04, a: 1 }, loadOp: "clear", storeOp: "store" }] });
    pass.end();
    gpu.device.queue.submit([enc.finish()]);
  };
  const INTERACTIVE_MS = 700;
  const a3d = mountAdaptive3d({
    scene: () => scene,
    view: () => three.ctx.getCurrentTexture().createView({ format: srgb }),
    size: () => ({ w: threeVisible ? three.canvas.width : 0, h: three.canvas.height }),
    setCamera: (s, w, h2) => s.setCamera(camera.position, camera.focalPoint, camera.viewUp, camera.viewAngle, w, h2),
    gpu,
    movingScaleCap: 1,
    targetMs: INTERACTIVE_MS,
    startPx: 8e6,
    target: 8,
    onFrame: () => {
      drawThreeOverlay();
      cfg.on3dFrame?.();
      cfg.onFrame?.();
    }
  });
  let meshes = [];
  const rebuild3d = () => {
    const fs = [...fields3d.values()];
    if (volumeShown3D && volumeField) fs.unshift(volumeField);
    if (fs.length === 0 && meshes.length === 0) {
      scene = null;
      if (threeVisible) clearCanvas(three.ctx);
      return;
    }
    if (!scene) scene = new SceneRenderer(gpu, srgb);
    scene.build(fs);
    scene.setMeshes(meshes);
    if (clip) scene.setClipBox(clip.lo, clip.hi);
    a3d.draw();
  };
  const cells = /* @__PURE__ */ new Map();
  const sliceChangeListeners = /* @__PURE__ */ new Set();
  let segOverlay = null, segFill = 0.5, segOutline = 1;
  const overlays = /* @__PURE__ */ new Map();
  const viewStateDM = new ViewStateDisplayableManager();
  const viewState = viewStateDM.state;
  const stateNode = (type) => live.find(type);
  const interactionMode = () => stateNode("interaction")?.mode ?? "viewTransform";
  let nextOrient = 0;
  const ORIENTS = ["axial", "coronal", "sagittal"];
  const sliceCell = (name) => {
    let c = cells.get(name);
    if (c) return c;
    const made = makeCell(name, name, CELL_COLORS[name] ?? "#c0c8d8");
    const overlay = makeCanvas2(made.el, "position:absolute;inset:0;width:100%;height:100%;pointer-events:none");
    const orientKey = name === "Red" ? "axial" : name === "Green" ? "coronal" : name === "Yellow" ? "sagittal" : ORIENTS[nextOrient++ % 3];
    const sr = new SliceRenderer(gpu, srgb);
    if (volumeField) {
      const [lo, hi] = volumeField.aabb();
      sr.setVolume(volumeField.patientToTexture(), lo, hi);
      sr.setTextures(volumeField.volumeTexture(), segOverlay ?? void 0);
    }
    c = { name, ...made, overlay, orientKey, slice: sr };
    cells.set(name, c);
    attachInteraction(c);
    return c;
  };
  const fieldNames = /* @__PURE__ */ new WeakMap();
  const imageName = (f) => fieldNames.get(f) ?? "";
  const bgField = (c) => c.layers?.background?.field ?? volumeField;
  const applyLayers = (c) => {
    const L = c.layers, sr = c.slice, bg = bgField(c);
    if (!bg) return;
    const [lo, hi] = bg.aabb();
    sr.setVolume(bg.patientToTexture(), lo, hi);
    sr.setTextures(bg.volumeTexture(), segOverlay ?? void 0);
    if (L?.background) sr.setWindowLevel(L.background.win, L.background.lev);
    else if (legacyWL) sr.setWindowLevel(legacyWL.win, legacyWL.lev);
    sr.setLayerLUTs(L?.background?.lut ?? null, L?.foreground?.lut ?? null);
    if (L?.foreground) sr.setForeground(L.foreground.field.volumeTexture(), L.foreground.field.patientToTexture(), L.foreground.win, L.foreground.lev, L.foreground.opacity, L.foreground.compositing);
    else sr.setForeground(null, null, 0, 0, 0);
    if (L?.label) sr.setLabelLayer(L.label.field.volumeTexture(), L.label.field.patientToTexture(), L.label.table, L.label.opacity);
    else sr.setLabelLayer(null, null, null, 0);
    sr.setOverlayOpacity(segOverlay ? segFill : 0);
    sr.setOutlineOpacity(segOverlay ? segOutline : 0);
  };
  let legacyWL;
  const planeOffset01 = (c) => {
    const pl = c.plane;
    if (pl.basis) return c.slice.offset01Along(c.orientKey, [pl.basis.nDir[0] * pl.posMm, pl.basis.nDir[1] * pl.posMm, pl.basis.nDir[2] * pl.posMm]);
    const [lo, hi] = bgField(c).aabb();
    const axis2 = pl.orient === "axial" ? 2 : pl.orient === "coronal" ? 1 : 0;
    return Math.max(0, Math.min(1, (pl.posMm - lo[axis2]) / Math.max(hi[axis2] - lo[axis2], 1e-6)));
  };
  const applyPlane = (c) => {
    const pl = c.plane, slice = c.slice;
    slice.setBasis(c.orientKey, pl.basis ? { uDir: pl.basis.uDir, vDir: pl.basis.vDir, nDir: pl.basis.nDir } : null);
    if (!c.branched) {
      if (pl.centerRAS && pl.fovX && pl.fovY) slice.setMirrorFrame(c.orientKey, pl.centerRAS, pl.fovX, pl.fovY);
      else slice.resetView(c.orientKey);
    }
    slice.setPlane(c.orientKey, planeOffset01(c));
  };
  const drawOverlay = (c) => {
    const ov = c.overlay, g = ov.getContext("2d");
    if (ov.width !== c.canvas.width || ov.height !== c.canvas.height) {
      ov.width = c.canvas.width;
      ov.height = c.canvas.height;
    }
    g.clearRect(0, 0, ov.width, ov.height);
    if (!bgField(c) || !c.plane) return;
    const off = planeOffset01(c), aspect = ov.width / ov.height;
    const proj = (ras2) => {
      const r = c.slice.rasToView(c.orientKey, off, ras2, aspect);
      return { x: r.u * ov.width, y: r.v * ov.height, d: r.distMm };
    };
    const rgba = (col, a = 1) => `rgba(${Math.round(col[0] * 255)},${Math.round(col[1] * 255)},${Math.round(col[2] * 255)},${a})`;
    g.lineWidth = 2 * dpr;
    g.font = `${11 * dpr}px system-ui`;
    for (const items of overlays.values()) {
      for (const it of items) {
        if (it.kind === "point") {
          const p = proj(it.ras);
          const inPlane = Math.abs(p.d) <= SLAB_MM;
          g.beginPath();
          g.arc(p.x, p.y, (it.radiusPx ?? 5) * dpr * (inPlane ? 1 : 0.7), 0, Math.PI * 2);
          if (inPlane) {
            g.fillStyle = rgba(it.color);
            g.fill();
          } else {
            g.strokeStyle = rgba(it.color, 0.6);
            g.stroke();
          }
          if (it.label) {
            g.fillStyle = rgba(it.color, inPlane ? 1 : 0.6);
            g.fillText(it.label, p.x + 7 * dpr, p.y - 7 * dpr);
          }
        } else if (it.kind === "polyline") {
          g.strokeStyle = rgba(it.color, 0.9);
          g.lineWidth = (it.widthPx ?? 2) * dpr;
          g.beginPath();
          const pts = it.points.map(proj);
          for (let i = 0; i + 1 < pts.length; i++) {
            if (Math.abs(pts[i].d) <= SLAB_MM && Math.abs(pts[i + 1].d) <= SLAB_MM) {
              g.moveTo(pts[i].x, pts[i].y);
              g.lineTo(pts[i + 1].x, pts[i + 1].y);
            }
          }
          if (it.closed && pts.length > 2) {
            const a = pts[pts.length - 1], b = pts[0];
            if (Math.abs(a.d) <= SLAB_MM && Math.abs(b.d) <= SLAB_MM) {
              g.moveTo(a.x, a.y);
              g.lineTo(b.x, b.y);
            }
          }
          g.stroke();
        } else if (it.kind === "text") {
          const p = proj(it.ras);
          g.fillStyle = rgba(it.color);
          g.fillText(it.text, p.x, p.y);
        }
      }
    }
    if (sliceIntersections) {
      const crossV = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const scl = (v, k) => [v[0] * k, v[1] * k, v[2] * k];
      const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
      const normalOf = (cc) => cc.plane?.basis ? cc.plane.basis.nDir : cc.orientKey === "axial" ? [0, 0, 1] : cc.orientKey === "coronal" ? [0, 1, 0] : [1, 0, 0];
      const nc = normalOf(c), dc = c.plane.posMm;
      for (const o of cells.values()) {
        if (o === c || o.el.style.display === "none" || !o.plane) continue;
        const no = normalOf(o), doff = o.plane.posMm;
        const dir = crossV(nc, no), dd = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if (dd < 1e-9) continue;
        const p0 = scl(add3(scl(crossV(no, dir), dc), scl(crossV(dir, nc), doff)), 1 / dd);
        const L = 1e4;
        const a = proj(add3(p0, scl(dir, L))), b = proj(add3(p0, scl(dir, -L)));
        g.strokeStyle = CELL_COLORS[o.name] ?? "#c0c8d8";
        g.globalAlpha = 0.85;
        g.lineWidth = 1.5 * dpr;
        g.beginPath();
        g.moveTo(a.x, a.y);
        g.lineTo(b.x, b.y);
        g.stroke();
        g.globalAlpha = 1;
      }
    }
    const chrome = c.plane.chrome;
    if (chrome?.orientationMarkerType) drawOrientationMarker(g, ov.width, ov.height, (p) => {
      const o = c.slice.rasToView(c.orientKey, off, [0, 0, 0], aspect);
      const q = c.slice.rasToView(c.orientKey, off, p, aspect);
      return { dx: (q.u - o.u) * ov.width, dy: (q.v - o.v) * ov.height };
    }, 10);
    if (chrome?.rulerType) {
      const f = c.slice.mirrorFrame(c.orientKey, aspect);
      const mmPerPx = f.fovX / (ov.width / dpr);
      const steps = [1, 2, 5, 10, 20, 50, 100, 200];
      const targetPx = ov.width / dpr * 0.25;
      const mm = steps.reduce((best, sMm) => Math.abs(sMm / mmPerPx - targetPx) < Math.abs(best / mmPerPx - targetPx) ? sMm : best, steps[0]);
      const px = mm / mmPerPx * dpr, x0 = ov.width / 2 - px / 2, y = ov.height - 14 * dpr;
      g.strokeStyle = "#fff";
      g.lineWidth = (chrome.rulerType === 2 ? 3 : 1.5) * dpr;
      g.beginPath();
      g.moveTo(x0, y);
      g.lineTo(x0 + px, y);
      g.moveTo(x0, y - 5 * dpr);
      g.lineTo(x0, y + 5 * dpr);
      g.moveTo(x0 + px, y - 5 * dpr);
      g.lineTo(x0 + px, y + 5 * dpr);
      g.stroke();
      g.fillStyle = "#fff";
      g.font = `${10 * dpr}px system-ui`;
      g.textAlign = "center";
      g.textBaseline = "bottom";
      g.fillText(mm >= 10 ? `${mm / 10} cm` : `${mm} mm`, x0 + px / 2, y - 3 * dpr);
    }
    {
      const L = c.layers;
      const bgName = L?.background ? imageName(L.background.field) : volumeField ? "volume" : "";
      g.font = `${11 * dpr}px system-ui`;
      g.textAlign = "left";
      g.textBaseline = "top";
      g.fillStyle = "rgba(255,255,255,0.85)";
      let y = 22 * dpr;
      if (bgName) {
        g.fillText("B: " + bgName, 6 * dpr, y);
        y += 13 * dpr;
      }
      if (L?.foreground) {
        g.fillText("F: " + imageName(L.foreground.field), 6 * dpr, y);
        y += 13 * dpr;
      }
      if (L?.label) {
        g.fillText("L: " + imageName(L.label.field), 6 * dpr, y);
      }
      g.textBaseline = "bottom";
      const wl = L?.background ? `W:${L.background.win.toFixed(0)} L:${L.background.lev.toFixed(0)}` : legacyWL ? `W:${legacyWL.win.toFixed(0)} L:${legacyWL.lev.toFixed(0)}` : "";
      g.fillText(`${c.plane.orient === "axial" ? "S" : c.plane.orient === "coronal" ? "A" : "R"}: ${c.plane.posMm.toFixed(1)} mm  ${wl}`, 6 * dpr, ov.height - 6 * dpr);
    }
    if (brushEffect() && (brushCursor?.cell === c || brushStroke?.cell === c)) {
      const f = c.slice.mirrorFrame(c.orientKey, aspect);
      const pxPerMm = ov.width / f.fovX;
      const rPx = brushDiameterMm() / 2 * pxPerMm;
      const col = brushEffect() === "remove" ? "rgba(255,80,80,0.9)" : "rgba(255,255,80,0.9)";
      if (brushStroke?.cell === c && brushStroke.points.length) {
        g.strokeStyle = brushEffect() === "remove" ? "rgba(255,80,80,0.35)" : "rgba(255,255,80,0.35)";
        g.lineWidth = rPx * 2;
        g.lineCap = "round";
        g.lineJoin = "round";
        g.beginPath();
        brushStroke.points.forEach((p, i) => {
          const q = proj(p);
          if (i === 0) g.moveTo(q.x, q.y);
          else g.lineTo(q.x, q.y);
        });
        if (brushStroke.points.length === 1) {
          const q = proj(brushStroke.points[0]);
          g.lineTo(q.x + 0.01, q.y);
        }
        g.stroke();
        g.lineCap = "butt";
        g.lineJoin = "miter";
      }
      if (brushCursor?.cell === c) {
        const q = proj(brushCursor.ras);
        g.strokeStyle = col;
        g.lineWidth = 1.5 * dpr;
        g.beginPath();
        g.arc(q.x, q.y, rPx, 0, Math.PI * 2);
        g.stroke();
      }
    }
    const ch = stateNode("crosshair");
    if (ch && ch.mode && ch.crosshairRAS) {
      const p = proj(ch.crosshairRAS);
      g.strokeStyle = "rgba(255,255,80,0.8)";
      g.lineWidth = (ch.thickness || 1) * dpr;
      g.beginPath();
      g.moveTo(0, p.y);
      g.lineTo(ov.width, p.y);
      g.moveTo(p.x, 0);
      g.lineTo(p.x, ov.height);
      g.stroke();
    }
  };
  const sliceBudget = new BudgetController({ targetMs: 250, startPx: 8e6 });
  const paintSlice = (c, moving) => {
    if (c.el.style.display === "none") return;
    if (!bgField(c) || !c.plane) {
      clearCanvas(c.ctx);
      drawOverlay(c);
      cfg.onFrame?.();
      return;
    }
    applyLayers(c);
    applyPlane(c);
    const view2 = c.ctx.getCurrentTexture().createView({ format: srgb });
    const vw = c.canvas.width, vh = c.canvas.height;
    const s = moving ? sliceBudget.scale(vw, vh) : 1;
    if (s > 0.98) c.slice.renderToView(view2, vw, vh);
    else {
      const rw = Math.max(16, Math.round(vw * s)), rh = Math.max(16, Math.round(vh * s)), t0 = performance.now();
      c.slice.renderUpscaled(view2, rw, rh, vw, vh);
      gpu.device.queue.onSubmittedWorkDone().then(() => sliceBudget.update(performance.now() - t0)).catch(() => {
      });
    }
    drawOverlay(c);
    cfg.onFrame?.();
  };
  const sched = mountSliceScheduler({
    listCells: () => [...cells.keys()],
    drawSlice: (cell, moving) => {
      const c = cells.get(cell);
      if (c) paintSlice(c, moving);
    },
    drawOverlay: (cell) => {
      const c = cells.get(cell);
      if (c) {
        drawOverlay(c);
        cfg.onFrame?.();
      }
    }
  });
  const renderSlice = (c) => sched.markSlice(c.name);
  const renderSlices = () => sched.markAll();
  const notifyBars = () => {
    for (const l of sliceChangeListeners) l();
  };
  const resizeAll = () => {
    sizeCanvas(three.canvas);
    for (const c of cells.values()) sizeCanvas(c.canvas);
  };
  const crosshairOverlay = () => {
    const ch = stateNode("crosshair");
    const mode = ch?.mode ?? 0, ras2 = ch?.crosshairRAS;
    if (!mode || !ras2) {
      overlays.delete("crosshair");
      return;
    }
    overlays.set("crosshair", [{ kind: "point", ras: ras2, color: [1, 1, 0.3, 1], radiusPx: 3, label: "" }]);
  };
  const view = {
    setViewState(_st) {
      crosshairOverlay();
      for (const c of cells.keys()) sched.markOverlay(c);
    },
    setOverlay(_cell, layer, items) {
      if (items.length) overlays.set(layer, items);
      else overlays.delete(layer);
      for (const c of cells.keys()) sched.markOverlay(c);
    },
    setField(k, f) {
      fields3d.set(k, f);
      rebuild3d();
    },
    removeField(k) {
      if (fields3d.delete(k)) rebuild3d();
    },
    redraw() {
      scene?.syncUniforms();
      a3d.draw();
    },
    setCamera(c) {
      if (cam3d.action !== "none") return;
      camera.position = c.position;
      camera.focalPoint = c.focalPoint;
      camera.viewUp = c.viewUp;
      if (c.viewAngle) camera.viewAngle = c.viewAngle;
      a3d.draw();
    },
    setClipBox(lo, hi) {
      clip = lo ? { lo, hi } : null;
      if (scene) {
        if (clip) scene.setClipBox(clip.lo, clip.hi);
        else scene.setClipPlanes([]);
      }
      a3d.draw();
    },
    setSliceLayers(cell, layers) {
      const c = sliceCell(cell);
      c.layers = layers;
      for (const l of [layers.background, layers.foreground, layers.label]) if (l && !fieldNames.has(l.field)) fieldNames.set(l.field, l.name ?? "");
      renderSlice(c);
      notifyBars();
    },
    setViewChrome(ch) {
      chrome3d = ch;
      if (scene) scene.setBackground?.(ch.backgroundColor[0], ch.backgroundColor[1], ch.backgroundColor[2]);
      drawThreeOverlay();
      a3d.draw();
    },
    setMeshes(list) {
      meshes = list;
      if (scene) {
        scene.setMeshes(meshes);
        a3d.draw();
      } else rebuild3d();
    },
    setVolumeField(f, wl) {
      const replaced = f !== volumeField;
      volumeField = f;
      legacyWL = wl;
      renderSlices();
      if (replaced) rebuild3d();
      notifyBars();
    },
    showVolume3D(show) {
      if (show === volumeShown3D) return;
      volumeShown3D = show;
      rebuild3d();
    },
    // the manager re-asserts this on every node it hears; only a flip rebuilds
    setSlicePlane(cell, pl) {
      const c = sliceCell(cell);
      c.plane = pl;
      renderSlice(c);
      notifyBars();
    },
    setLayout(_name) {
    },
    setSegmentationOverlay(tex, fillOpacity, outlineOpacity) {
      segOverlay = tex;
      segFill = fillOpacity;
      segOutline = outlineOpacity;
      renderSlices();
    }
  };
  const markupsDM = new MarkupsDisplayableManager();
  const fiberDM = new FiberDisplayableManager(gpu.device);
  const moduleRegistry = new ModuleRegistryDisplayableManager();
  const vrDM = new VolumeRenderingDisplayableManager(gpu.device), layersDM = new VolumeLayersDisplayableManager(gpu.device);
  vrDM.releaseOnRemove = layersDM.releaseOnRemove = !!cfg.releaseOnRemove;
  const live = new LiveScene(cfg.httpBase, [
    new LayoutDisplayableManager(),
    new CameraDisplayableManager(),
    vrDM,
    layersDM,
    new SliceDisplayableManager(),
    new SegmentationDisplayableManager(gpu.device, 1.5),
    markupsDM,
    new RoiCropDisplayableManager(),
    viewStateDM,
    new TransformDisplayableManager(),
    new ModelDisplayableManager(),
    fiberDM,
    new ThreeDViewDisplayableManager(),
    moduleRegistry
  ]);
  live.view = view;
  const hub = (cfg.peers?.length ?? 0) > 0;
  const sync = new LiveSync(live, new WsTransport(cfg.wsUrl), { peerId: "app", relay: hub });
  const peers = (cfg.peers ?? []).map((url, i) => new LiveSync(live, new WsTransport(url), { peerId: "peer" + (i + 1), relay: true }));
  sync.onStatus = (s) => cfg.onStatus?.(s.state === "connected" ? "mirroring Slicer" : s.state === "connecting" ? "connecting\u2026" : "connection lost \u2014 retrying");
  const nodeIdFor = (pred) => {
    for (const [id, n] of live.nodes) if (pred(n)) return id;
    return null;
  };
  const cam3d = new CameraInteractor(camera, () => {
    a3d.draw();
    pushCamera();
  });
  const pushCamera = () => {
    const id = nodeIdFor((n) => n.type === "camera");
    if (id) live.write({ op: "cmd", id, cmd: "setCameraPose", args: { position: camera.position, focalPoint: camera.focalPoint, viewUp: camera.viewUp } });
  };
  const volumeCenterRadius = () => {
    let lo = null, hi = null;
    const consider = (f) => {
      if (!f) return;
      const [a, b] = f.aabb();
      if (!lo) {
        lo = [...a];
        hi = [...b];
      } else for (let i = 0; i < 3; i++) {
        lo[i] = Math.min(lo[i], a[i]);
        hi[i] = Math.max(hi[i], b[i]);
      }
    };
    if (volumeField) consider(volumeField);
    else for (const c of cells.values()) consider(bgField(c));
    if (!lo || !hi) return { center: camera.focalPoint, radius: Math.max(1, camera.distance / 2.6) };
    const L = lo, H = hi;
    return { center: [(L[0] + H[0]) / 2, (L[1] + H[1]) / 2, (L[2] + H[2]) / 2], radius: Math.max(1, Math.hypot(H[0] - L[0], H[1] - L[1], H[2] - L[2]) / 2) };
  };
  const VIEW_DIRS = {
    R: { dir: [1, 0, 0], up: [0, 0, 1] },
    L: { dir: [-1, 0, 0], up: [0, 0, 1] },
    A: { dir: [0, 1, 0], up: [0, 0, 1] },
    P: { dir: [0, -1, 0], up: [0, 0, 1] },
    S: { dir: [0, 0, 1], up: [0, 1, 0] },
    I: { dir: [0, 0, -1], up: [0, 1, 0] }
  };
  const resetCamera3D = (which) => {
    const v = VIEW_DIRS[which];
    if (!v) return;
    const { center, radius } = volumeCenterRadius(), dist = radius * 2.6;
    camera.focalPoint = [...center];
    camera.position = [center[0] + v.dir[0] * dist, center[1] + v.dir[1] * dist, center[2] + v.dir[2] * dist];
    camera.viewUp = [...v.up];
    camera.orthogonalizeViewUp();
    camera.parallelScale = radius;
    a3d.draw();
    pushCamera();
    sync.flush();
  };
  const setOrthographic = (on) => {
    camera.parallelProjection = on;
    if (on) camera.parallelScale = volumeCenterRadius().radius;
    a3d.draw();
    pushCamera();
  };
  if (!withChrome) three.el.querySelector(".lv-cell-label").style.display = "none";
  else {
    const bar = document.createElement("div");
    bar.className = "sl-3d-bar";
    for (const k of ["R", "A", "S", "L", "P", "I"]) {
      const b = document.createElement("button");
      b.textContent = k;
      b.title = `Look from ${k}`;
      b.addEventListener("click", () => resetCamera3D(k));
      bar.appendChild(b);
    }
    const ortho = document.createElement("button");
    ortho.textContent = "\u2B1A";
    ortho.title = "Orthographic projection";
    ortho.addEventListener("click", () => {
      const on = !camera.parallelProjection;
      setOrthographic(on);
      ortho.setAttribute("aria-pressed", String(on));
    });
    bar.appendChild(ortho);
    three.el.appendChild(bar);
  }
  if (cfg.roiHandles) {
    let grip = null;
    const syncGrip = () => {
      const n = [...live.nodes.values()].find((x) => x.type === "markup" && x.markupType === "roi" && x.visible !== false && !x.locked && x.center && x.size);
      if (!n) {
        if (grip) {
          grip = null;
          fields3d.delete("roiHandles");
          rebuild3d();
        }
        return;
      }
      const c = n.center, s = n.size, half = [s[0] / 2, s[1] / 2, s[2] / 2];
      if (grip?.id === n.id) {
        grip.widget.setBox(c, half);
        scene?.syncUniforms();
        a3d.draw();
        return;
      }
      const widget = createRoiWidget([c[0] - half[0], c[1] - half[1], c[2] - half[2]], [c[0] + half[0], c[1] + half[1], c[2] + half[2]], { coverage: 0.5 });
      grip = { id: n.id, widget };
      fields3d.set("roiHandles", widget.handles);
      rebuild3d();
    };
    live.subscribe((ch) => {
      if (ch.kind === "reset" || ch.type === "markup" || ch.kind === "remove" && ch.id === grip?.id) syncGrip();
    });
    let box0 = null;
    attachWidgetControls(three.canvas, camera, {
      getHandles: () => grip && threeVisible ? grip.widget.handleList().map((h2) => ({ id: h2.id, world: h2.world, data: h2.data, cursor: h2.cursor })) : [],
      getSize: () => ({ w: three.canvas.width, h: three.canvas.height }),
      onDragStart: () => {
        box0 = grip?.widget.snapshot() ?? null;
      },
      onDrag: (h2, world) => {
        if (!grip || !box0) return;
        const w = grip.widget;
        w.applyDrag(h2.data, box0, [world[0] - h2.world[0], world[1] - h2.world[1], world[2] - h2.world[2]]);
        live.write({ op: "cmd", id: grip.id, cmd: "setRoi", args: { center: [...w.center], size: [w.half[0] * 2, w.half[1] * 2, w.half[2] * 2] } });
      },
      onHover: (h2) => {
        grip?.widget.setHover(h2 ? h2.id : null);
        scene?.syncUniforms();
        a3d.draw();
      },
      onChange: () => a3d.draw()
    });
  }
  const xy3d = (e) => {
    const r = three.canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  three.canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  three.canvas.addEventListener("pointerdown", (e) => {
    const { x, y } = xy3d(e);
    cam3d.start(e.button, x, y, three.canvas.clientHeight, { shift: e.shiftKey, ctrl: e.ctrlKey || e.metaKey, alt: e.altKey });
    three.canvas.setPointerCapture(e.pointerId);
  });
  let picking = false, pickQueued = null;
  const pick3d = async (u, v) => {
    if (!scene) return;
    picking = true;
    const p = await scene.pick(u, v).catch(() => null);
    picking = false;
    if (p) jumpTo(p);
    if (pickQueued) {
      const q = pickQueued;
      pickQueued = null;
      void pick3d(q[0], q[1]);
    }
  };
  three.canvas.addEventListener("pointermove", (e) => {
    if (cam3d.action === "none") {
      if (e.shiftKey && e.buttons === 0 && crosshairId()) {
        const r = three.canvas.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, v = (e.clientY - r.top) / r.height;
        if (picking) pickQueued = [u, v];
        else void pick3d(u, v);
      }
      return;
    }
    const { x, y } = xy3d(e);
    cam3d.move(x, y, three.canvas.clientWidth, three.canvas.clientHeight);
  });
  const end3d = (e) => {
    if (cam3d.action !== "none") {
      cam3d.end();
      pushCamera();
      sync.flush();
      try {
        three.canvas.releasePointerCapture(e.pointerId);
      } catch {
      }
    }
  };
  three.canvas.addEventListener("pointerup", end3d);
  three.canvas.addEventListener("pointercancel", end3d);
  three.canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    cam3d.wheel(e.deltaY < 0);
    pushCamera();
  }, { passive: false });
  const sliceNodeId = (name) => nodeIdFor((nd) => nd.type === "view" && nd.kind === "slice" && nd.layoutName === name);
  const scalarDisplayId = () => nodeIdFor((nd) => nd.type === "scalarVolumeDisplay");
  const bgDisplayId = (c) => {
    const comp = [...live.nodes.values()].find((n) => n.type === "sliceComposite" && n.layoutName === c.name);
    const imgId = (comp?.refs?.background ?? [])[0];
    const img = imgId ? live.nodes.get(imgId) : void 0;
    const did = (img?.refs?.display ?? [])[0];
    return did ?? scalarDisplayId() ?? void 0;
  };
  const crosshairId = () => stateNode("crosshair")?.id ?? null;
  const cellRas = (c, u, v) => {
    applyPlane(c);
    return c.slice.viewToRas(c.orientKey, planeOffset01(c), u, v, c.canvas.width / c.canvas.height);
  };
  const pickMarkup = (c, u, v, w, h2, px = 12) => {
    applyPlane(c);
    const off = planeOffset01(c), aspect = w / h2;
    let best = null, bestD = px * dpr;
    for (const hd of markupsDM.handles()) {
      if (live.nodes.get(hd.id)?.locked) continue;
      const r = c.slice.rasToView(c.orientKey, off, hd.ras, aspect);
      if (Math.abs(r.distMm) > SLAB_MM) continue;
      const d = Math.hypot((r.u - u) * w, (r.v - v) * h2);
      if (d < bestD) {
        bestD = d;
        best = { id: hd.id, index: hd.index, ras: hd.ras };
      }
    }
    return best;
  };
  let sliceDrag = null;
  const brushEffect = () => {
    const e = (stateNode("segmentEditor")?.activeEffect ?? "").toLowerCase();
    return e === "paint" ? "add" : e === "erase" ? "remove" : null;
  };
  const brushDiameterMm = () => {
    const P = stateNode("segmentEditor")?.params ?? {};
    const abs = parseFloat(P.BrushAbsoluteDiameter ?? "");
    return Number.isFinite(abs) && abs > 0 ? abs : 5;
  };
  let brushStroke = null;
  let strokeSeq = 0;
  let brushCursor = null;
  let paintCommitTimer;
  let paintCommittedAt = 0;
  const localSegForEditor = () => {
    const se = stateNode("segmentEditor");
    if (!se) return null;
    const segId = (se.refs?.segmentation ?? [])[0];
    const seg = segId ? live.nodes.get(segId) : void 0;
    if (!seg || !seg.origin?.local) return null;
    return { segId, segment: Number(se.selectedSegmentId ?? 1) || 1 };
  };
  const sendStroke = (final = false) => {
    if (!brushStroke) return;
    const id = stateNode("segmentEditor")?.id;
    if (!id) return;
    const pts = brushStroke.points.slice(brushStroke.lastSent);
    if (pts.length === 0) return;
    const send = brushStroke.lastSent > 0 ? [...brushStroke.points.slice(Math.max(0, brushStroke.lastSent - STROKE_OVERLAP), brushStroke.lastSent), ...pts] : pts;
    const pl = brushStroke.cell.plane;
    const normal = pl.basis ? pl.basis.nDir : pl.orient === "axial" ? [0, 0, 1] : pl.orient === "coronal" ? [0, 1, 0] : [1, 0, 0];
    const P = stateNode("segmentEditor")?.params ?? {};
    const local = localSegForEditor();
    if (local && cfg.onNativePaint) {
      cfg.onNativePaint(local.segId, local.segment, send, brushEffect() ?? "add", brushDiameterMm() / 2, P.BrushSphere === "1", normal);
      const now = performance.now();
      if (final) {
        clearTimeout(paintCommitTimer);
        paintCommitTimer = void 0;
        paintCommittedAt = now;
        cfg.onNativePaintCommit?.(local.segId);
      } else if (now - paintCommittedAt > PAINT_COMMIT_MAX_MS) {
        clearTimeout(paintCommitTimer);
        paintCommitTimer = void 0;
        paintCommittedAt = now;
        cfg.onNativePaintCommit?.(local.segId);
      } else {
        clearTimeout(paintCommitTimer);
        paintCommitTimer = setTimeout(() => {
          paintCommitTimer = void 0;
          paintCommittedAt = performance.now();
          cfg.onNativePaintCommit?.(local.segId);
        }, PAINT_COMMIT_IDLE_MS);
      }
    } else {
      const now = performance.now();
      if (!final && now - brushStroke.sentAt < PEER_STROKE_MS) return;
      brushStroke.sentAt = now;
      live.write({ op: "cmd", id, cmd: "segPaint", args: { points: send, mode: brushEffect() ?? "add", diameterMm: brushDiameterMm(), sphere: P.BrushSphere === "1", normal, seq: ++strokeSeq, index: strokeSeq } });
      if (final) sync.flush();
    }
    brushStroke.lastSent = brushStroke.points.length;
    brushStroke.lastPt = pts[pts.length - 1];
  };
  const pushSliceFrame = (c) => {
    const id = sliceNodeId(c.name);
    const pl = c.plane;
    if (!id || !pl) return;
    const f = c.slice.mirrorFrame(c.orientKey, c.canvas.width / c.canvas.height);
    const n = pl.basis ? pl.basis.nDir : pl.orient === "axial" ? [0, 0, 1] : pl.orient === "coronal" ? [0, 1, 0] : [1, 0, 0];
    const along = f.centerRAS[0] * n[0] + f.centerRAS[1] * n[1] + f.centerRAS[2] * n[2];
    const center = [f.centerRAS[0] + (pl.posMm - along) * n[0], f.centerRAS[1] + (pl.posMm - along) * n[1], f.centerRAS[2] + (pl.posMm - along) * n[2]];
    live.write({ op: "cmd", id, cmd: "setSliceFrame", args: { center, fov: [f.fovX, f.fovY] } });
    pl.centerRAS = center;
    pl.fovX = f.fovX;
    pl.fovY = f.fovY;
    c.branched = false;
  };
  let frameTimer;
  const branch = (c) => {
    c.branched = true;
    clearTimeout(frameTimer);
    frameTimer = setTimeout(() => pushSliceFrame(c), 200);
  };
  const leftDrag = (c) => {
    const m = stateNode("interaction"), d = m?.leftDrag;
    if (d === "zoom" || d === "pan") return d;
    return (m ? m.mode === "adjustWindowLevel" : !!bgDisplayId(c)) ? "wl" : "scroll";
  };
  function attachInteraction(c) {
    c.controls = attachSliceControls(c.canvas, {
      orient: c.orientKey,
      getSlice: () => c.slice,
      step: (fwd) => {
        const cur = getSliceOffset(c.name);
        const range = sliceOffsetRange(c.name);
        if (cur == null || !range) return;
        const stepMm = range.step > 0 ? range.step : 1;
        setSliceOffset(c.name, cur + stepMm * (fwd ? -1 : 1));
      },
      redraw: () => renderSlice(c),
      leftMode: () => leftDrag(c),
      // Slicer's AdjustWindowLevel mouse mode: gated by the interaction node streamed from the app
      wl: {
        enabled: () => {
          const m = stateNode("interaction");
          return m ? m.mode === "adjustWindowLevel" : !!bgDisplayId(c);
        },
        // Slicer default 2D mouse mode
        get: () => {
          const d = live.nodes.get(bgDisplayId(c) ?? "");
          return [d?.window ?? 100, d?.level ?? 50];
        },
        set: (win, lev) => {
          const id = bgDisplayId(c);
          if (!id) return;
          live.write({ op: "patch", id, path: "#/window", value: win });
          live.write({ op: "patch", id, path: "#/level", value: lev });
          live.write({ op: "patch", id, path: "#/autoWindowLevel", value: false });
          c.slice.setWindowLevel(win, lev);
          renderSlice(c);
        },
        range: () => bgField(c) ? bgField(c).getClim() : [0, 1]
      },
      hooks: {
        onZoom: () => branch(c),
        onLeftGrab: (u, v, w, h2) => {
          if (brushEffect()) {
            brushStroke = { cell: c, points: [cellRas(c, u, v)], seq: 0, lastSent: 0, lastPt: cellRas(c, u, v), sentAt: 0 };
            sendStroke();
            return true;
          }
          if (interactionMode() === "place") {
            const ras2 = cellRas(c, u, v);
            if (placeAtNative(ras2)) return true;
            const id = stateNode("interaction")?.id;
            if (!id) return true;
            live.write({ op: "cmd", id, cmd: "placeAt", args: { ras: ras2, view: c.name } });
            sync.flush();
            return true;
          }
          const hit = pickMarkup(c, u, v, w, h2);
          if (!hit) return false;
          sliceDrag = { id: hit.id, index: hit.index };
          markupsDM.touch(hit.id, hit.index);
          return true;
        },
        onLeftDrag: (u, v) => {
          if (brushStroke) {
            const ras3 = cellRas(c, u, v);
            brushStroke.points.push(ras3);
            brushCursor = { cell: c, ras: ras3 };
            sendStroke();
            sched.markOverlay(c.name);
            return;
          }
          if (!sliceDrag) return;
          const ras2 = cellRas(c, u, v);
          markupsDM.moveLocal(sliceDrag.id, sliceDrag.index, ras2, live);
          markupsDM.touch(sliceDrag.id, sliceDrag.index);
          live.write({ op: "cmd", id: sliceDrag.id, cmd: "setControlPoint", args: { index: sliceDrag.index, position: ras2 } });
          storeMeasurements(sliceDrag.id);
        },
        onLeftDrop: () => {
          if (brushStroke) {
            sendStroke(true);
            brushStroke = null;
            sched.markOverlay(c.name);
          }
          if (sliceDrag) {
            sync.flush();
            sliceDrag = null;
          }
        },
        onHover: (u, v, w, h2) => {
          const id = crosshairId();
          if (!id) return;
          const ras2 = cellRas(c, u, v);
          live.write({ op: "cmd", id, cmd: "setCursor", args: { ras: ras2, view: c.name } });
          if (shiftHeld) {
            live.write({ op: "patch", id, path: "#/crosshairRAS", value: ras2 });
            jumpLocal(ras2);
          }
          if (brushEffect()) {
            brushCursor = { cell: c, ras: ras2 };
            c.canvas.style.cursor = "none";
            sched.markOverlay(c.name);
          } else c.canvas.style.cursor = interactionMode() === "place" ? "crosshair" : pickMarkup(c, u, v, w, h2) ? "grab" : "default";
        }
      }
    });
    attachDoubleClick(c.canvas, () => toggleMaximize(c.name));
    const lbl = c.el.querySelector(".lv-cell-label");
    if (lbl) lbl.style.display = "none";
    if (withChrome) c.controller = mountSliceController(c.el, c.name, {
      orientation: () => c.orientKey,
      offset: () => getSliceOffset(c.name),
      range: () => sliceOffsetRange(c.name),
      setOffset: (mm) => setSliceOffset(c.name, mm),
      fit: () => fitCell(c.name),
      setOrientation: (o) => reformatCell(c.name, o),
      toggle3D: () => setSliceIn3D(c.name, !sliceIn3D.has(c.name)),
      in3D: () => sliceIn3D.has(c.name),
      onChange: (cb) => {
        sliceChangeListeners.add(cb);
        return () => sliceChangeListeners.delete(cb);
      }
    });
    c.canvas.addEventListener("pointerdown", (e) => {
      if (e.button === 1 || e.button === 2 || e.button === 0 && (e.shiftKey || leftDrag(c) === "zoom" || leftDrag(c) === "pan")) c.branched = true;
    }, true);
    c.canvas.addEventListener("pointerup", () => {
      if (c.branched && !sliceDrag) pushSliceFrame(c);
    });
    c.canvas.addEventListener("pointerleave", () => {
      const id = crosshairId();
      if (id) live.write({ op: "cmd", id, cmd: "setCursor", args: { ras: null, view: c.name } });
    });
    c.canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
      const id = sliceNodeId(c.name);
      if (!id) return;
      const r = c.canvas.getBoundingClientRect();
      const ras2 = cellRas(c, (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height);
      live.write({ op: "cmd", id, cmd: "viewContextMenu", args: { ras: ras2, x: Math.round(e.clientX - r.left), y: Math.round(e.clientY - r.top) } });
      sync.flush();
    });
  }
  let sliceIntersections = true;
  let shiftHeld = false;
  addEventListener("keydown", (e) => {
    if (e.key === "Shift") shiftHeld = true;
  }, true);
  addEventListener("keyup", (e) => {
    if (e.key === "Shift") shiftHeld = false;
  }, true);
  let lastRects = [];
  let maximizedCell = null;
  const applyCells = () => {
    const origin = root.getBoundingClientRect();
    const rects = maximizedCell ? lastRects.filter((r) => r.name === maximizedCell).map((r) => ({ ...r, view: { x: origin.left, y: origin.top, w: origin.width, h: origin.height } })) : lastRects;
    const shownSlices = /* @__PURE__ */ new Set();
    threeVisible = hosted.has("1");
    for (const r of rects) {
      if (hosted.has(r.name)) continue;
      const css2 = `position:absolute;overflow:hidden;background:#0a0b10;left:${r.view.x - origin.left}px;top:${r.view.y - origin.top}px;width:${r.view.w}px;height:${r.view.h}px;display:block`;
      if (r.kind === "slice") {
        const c = sliceCell(r.name);
        c.el.style.cssText = css2;
        shownSlices.add(r.name);
      } else if (r.kind === "3d") {
        if (r.name === "1") {
          three.el.style.cssText = css2;
          threeVisible = true;
        } else console.warn("live-views: second 3D view not yet supported:", r.name);
      }
    }
    for (const [name, c] of cells) if (!shownSlices.has(name) && !hosted.has(name)) c.el.style.display = "none";
    if (!threeVisible) three.el.style.display = "none";
    resizeAll();
    sched.render();
    if (threeVisible) a3d.draw();
  };
  const setCells = (rects) => {
    lastRects = rects;
    if (maximizedCell && !rects.some((r) => r.name === maximizedCell)) maximizedCell = null;
    applyCells();
  };
  const toggleMaximize = (name) => {
    if (hosted.has(name)) {
      cfg.onToggleMaximize?.(name);
      return;
    }
    maximizedCell = maximizedCell === name ? null : name;
    applyCells();
  };
  const hosted = /* @__PURE__ */ new Set();
  const HOSTED_CSS = "position:absolute;inset:0;overflow:hidden;background:#000;display:block";
  const hostCell = (name, kind, host2) => {
    const key = kind === "3d" ? "1" : name;
    const cell = kind === "3d" ? three : sliceCell(name);
    hosted.add(key);
    host2.appendChild(cell.el);
    cell.el.style.cssText = HOSTED_CSS;
    if (kind === "3d") threeVisible = true;
    const fit = () => {
      sizeCanvas(cell.canvas);
      if (kind === "3d") a3d.draw();
      else sched.markSlice(name);
    };
    new ResizeObserver(fit).observe(host2);
    fit();
    return { el: cell.el, canvas: cell.canvas, overlay: kind === "3d" ? threeOverlay : cell.overlay };
  };
  attachDoubleClick(three.canvas, () => toggleMaximize("1"));
  const NATIVE_SLICE = {
    Red: { orientation: "Axial", axis: 2, transIdx: 11, mat: (c) => [1, 0, 0, c[0], 0, 1, 0, c[1], 0, 0, 1, c[2], 0, 0, 0, 1] },
    Yellow: { orientation: "Sagittal", axis: 0, transIdx: 3, mat: (c) => [0, 0, 1, c[0], 1, 0, 0, c[1], 0, 1, 0, c[2], 0, 0, 0, 1] },
    Green: { orientation: "Coronal", axis: 1, transIdx: 7, mat: (c) => [1, 0, 0, c[0], 0, 0, 1, c[1], 0, 1, 0, c[2], 0, 0, 0, 1] }
  };
  const nativeSliceId = (cell) => `nativeSlice-${cell}`;
  const ensureNativeSlices = (rasLo, rasHi, ijkToRAS, center) => {
    for (const [cell, def] of Object.entries(NATIVE_SLICE)) {
      const c = cells.get(cell);
      if (!c || c.el.style.display === "none") continue;
      const w = c.canvas.width || 1, h2 = c.canvas.height || 1;
      const [fovX, fovY, slab] = (cfg.sliceFit === "contain" ? containFovToVolume : fitFovToVolume)(c.orientKey, rasLo, rasHi, ijkToRAS, w, h2);
      const id = nativeSliceId(cell);
      live.write({ op: "put", id, node: { type: "view", kind: "slice", id, name: cell, layoutName: cell, orientation: def.orientation, sliceToRAS: def.mat(center), fieldOfView: [fovX, fovY, slab], offset: center[def.axis], source: { local: true } } });
    }
    renderSlices();
  };
  const compositeLinked = (cell) => {
    const comp = [...live.nodes.values()].find((n) => n.type === "sliceComposite" && n.layoutName === cell);
    return !!comp?.linkedControl;
  };
  const linkStateOf = (cell) => {
    const n = live.nodes.get(nativeSliceId(cell));
    if (!n) return null;
    return { name: cell, sliceToRAS: n.sliceToRAS, fieldOfView: n.fieldOfView ?? [250, 250, 1], viewGroup: 0 };
  };
  const normalOfMatrix = (m) => {
    const v = [m[2], m[6], m[10]];
    const L = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / L, v[1] / L, v[2] / L];
  };
  const propagateLink = (sourceCell, flags) => {
    if (!compositeLinked(sourceCell)) return;
    const src = linkStateOf(sourceCell);
    if (!src) return;
    const others = [...cells.keys()].map(linkStateOf).filter((x) => !!x && x.name !== sourceCell);
    const updates = broadcastSlice(src, others, flags);
    for (const [cell, u] of updates) {
      const id = nativeSliceId(cell);
      if (!live.nodes.has(id)) continue;
      if (u.sliceToRAS) {
        live.write({ op: "patch", id, path: "#/sliceToRAS", value: u.sliceToRAS });
        const n = normalOfMatrix(u.sliceToRAS);
        live.write({ op: "patch", id, path: "#/offset", value: u.sliceToRAS[3] * n[0] + u.sliceToRAS[7] * n[1] + u.sliceToRAS[11] * n[2] });
      }
      if (u.fieldOfView) live.write({ op: "patch", id, path: "#/fieldOfView", value: u.fieldOfView });
    }
    renderSlices();
  };
  const patchNativeOffset = (cell, mm) => {
    const id = nativeSliceId(cell);
    const node = live.nodes.get(id);
    if (!node) return false;
    const m = node.sliceToRAS.slice();
    const n = normalOfMatrix(m);
    const t = [m[3], m[7], m[11]];
    const cur = t[0] * n[0] + t[1] * n[1] + t[2] * n[2];
    const d = mm - cur;
    m[3] = t[0] + d * n[0];
    m[7] = t[1] + d * n[1];
    m[11] = t[2] + d * n[2];
    live.write({ op: "patch", id, path: "#/sliceToRAS", value: m });
    live.write({ op: "patch", id, path: "#/offset", value: mm });
    propagateLink(cell, ["SliceToRAS"]);
    return true;
  };
  const sliceIn3D = /* @__PURE__ */ new Map();
  const unit = (v) => {
    const L = Math.hypot(v[0], v[1], v[2]) || 1;
    return [v[0] / L, v[1] / L, v[2] / L];
  };
  const slicePlaneOpts = (c) => {
    const bg = bgField(c);
    const node = live.nodes.get(nativeSliceId(c.name));
    const m = node?.sliceToRAS;
    if (!bg || !m) return null;
    const origin = [m[3], m[7], m[11]];
    const normal = unit([m[2], m[6], m[10]]), uAxis = unit([m[0], m[4], m[8]]), vAxis = unit([m[1], m[5], m[9]]);
    const [lo, hi] = bg.aabb();
    let hu = 0, hv = 0;
    for (const sx of [lo[0], hi[0]]) for (const sy of [lo[1], hi[1]]) for (const sz of [lo[2], hi[2]]) {
      const r = [sx - origin[0], sy - origin[1], sz - origin[2]];
      hu = Math.max(hu, Math.abs(r[0] * uAxis[0] + r[1] * uAxis[1] + r[2] * uAxis[2]));
      hv = Math.max(hv, Math.abs(r[0] * vAxis[0] + r[1] * vAxis[1] + r[2] * vAxis[2]));
    }
    const d = live.nodes.get(bgDisplayId(c) ?? "");
    const cr = bg.getClim();
    const win = d?.window ?? cr[1] - cr[0];
    const lev = d?.level ?? (cr[0] + cr[1]) / 2;
    return { p2t: bg.patientToTexture(), origin, normal, uAxis, vAxis, halfExtU: hu, halfExtV: hv, clim: [lev - win / 2, lev + win / 2], halfThick: Math.max(0.25, bg.stepMm ? bg.stepMm / 2 : 0.5), normScale: bg.normScaleOf() };
  };
  const sliceFieldKey = (cell) => "slice3d:" + cell;
  const setSliceIn3D = (cell, on) => {
    const c = cells.get(cell);
    if (!c) return;
    if (!on) {
      if (sliceIn3D.delete(cell)) {
        fields3d.delete(sliceFieldKey(cell));
        rebuild3d();
      }
      return;
    }
    const opts = slicePlaneOpts(c);
    const bg = bgField(c);
    if (!opts || !bg) return;
    const f = new SlicePlaneField(bg.volumeTexture(), opts);
    sliceIn3D.set(cell, f);
    fields3d.set(sliceFieldKey(cell), f);
    rebuild3d();
    const node = live.nodes.get(nativeSliceId(cell));
    if (node) live.write({ op: "patch", id: node.id, path: "#/visibleIn3D", value: true });
  };
  const refreshSlicesIn3D = () => {
    if (!sliceIn3D.size) return;
    for (const [cell, f] of sliceIn3D) {
      const c = cells.get(cell);
      const o = c ? slicePlaneOpts(c) : null;
      if (o) f.setPlane(o);
    }
    scene?.syncUniforms();
    a3d.draw();
  };
  const SLICE3D_DEPS = /* @__PURE__ */ new Set(["scalarVolumeDisplay", "labelMapDisplay", "sliceComposite", "image", "transform", "colorTable", "view"]);
  live.subscribe((ch) => {
    if (ch.kind !== "reset" && (ch.type == null || !SLICE3D_DEPS.has(ch.type))) return;
    if (sliceIn3D.size) refreshSlicesIn3D();
  });
  const reformatCell = (cell, orientation) => {
    const id = nativeSliceId(cell);
    const node = live.nodes.get(id);
    if (!node) return false;
    const m = node.sliceToRAS;
    const center = [m[3], m[7], m[11]];
    const nm = reformatSliceToRAS(orientation, center);
    const nrm = normalOfMatrix(nm);
    const c = cells.get(cell);
    if (c) c.orientKey = orientation;
    live.write({ op: "patch", id, path: "#/sliceToRAS", value: nm });
    live.write({ op: "patch", id, path: "#/orientation", value: orientation[0].toUpperCase() + orientation.slice(1) });
    live.write({ op: "patch", id, path: "#/offset", value: center[0] * nrm[0] + center[1] * nrm[1] + center[2] * nrm[2] });
    if (c) {
      const bg = bgField(c);
      if (bg) {
        const [lo, hi] = bg.aabb();
        const w = c.canvas.width || 1, h2 = c.canvas.height || 1;
        const [fx, fy] = fitFovToVolume(orientation, lo, hi, [], w, h2);
        c.slice.setMirrorFrame(orientation, center, fx, fy);
        c.branched = false;
      }
    }
    propagateLink(cell, ["Orientation"]);
    renderSlices();
    return true;
  };
  const NORMAL_OF = (c) => c.plane?.basis ? c.plane.basis.nDir : c.orientKey === "axial" ? [0, 0, 1] : c.orientKey === "coronal" ? [0, 1, 0] : [1, 0, 0];
  const getSliceOffset = (cell) => {
    const c = cells.get(cell);
    return c?.plane ? c.plane.posMm : null;
  };
  const sliceOffsetRange = (cell) => {
    const c = cells.get(cell);
    const bg = c ? bgField(c) : null;
    if (!c || !bg) return null;
    const [lo, hi] = bg.aabb(), n = NORMAL_OF(c);
    const a = lo[0] * n[0] + lo[1] * n[1] + lo[2] * n[2], b = hi[0] * n[0] + hi[1] * n[1] + hi[2] * n[2];
    let step = bg.stepMm ?? 1;
    const comp = [...live.nodes.values()].find((nd) => nd.type === "sliceComposite" && nd.layoutName === c.name);
    const imgId = (comp?.refs?.background ?? [])[0];
    const m = imgId ? live.nodes.get(imgId)?.ijkToRAS : void 0;
    if (m) {
      let bestDot = 0;
      for (let ax = 0; ax < 3; ax++) {
        const dx = m[ax], dy = m[4 + ax], dz = m[8 + ax];
        const sp = Math.hypot(dx, dy, dz) || 1;
        const dot5 = Math.abs((dx * n[0] + dy * n[1] + dz * n[2]) / sp);
        if (dot5 > bestDot) {
          bestDot = dot5;
          step = sp;
        }
      }
    }
    return { min: Math.min(a, b), max: Math.max(a, b), step: step || 1 };
  };
  const fitCell = (cell) => {
    const c = cells.get(cell), bg = c ? bgField(c) : null;
    if (!c || !bg) return;
    const [lo, hi] = bg.aabb();
    const center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    const w = c.canvas.width || 1, h2 = c.canvas.height || 1;
    const [fx, fy] = fitFovToVolume(c.orientKey, lo, hi, [], w, h2);
    patchNativeOffset(cell, center[c.orientKey === "axial" ? 2 : c.orientKey === "coronal" ? 1 : 0]);
    c.slice.setMirrorFrame(c.orientKey, center, fx, fy);
    c.branched = false;
    renderSlice(c);
  };
  const setSliceOffset = (cell, mm) => {
    const c = cells.get(cell);
    if (!c) return;
    if (patchNativeOffset(cell, mm)) return;
    if (!c.plane) return;
    c.plane.posMm = mm;
    const id = sliceNodeId(cell);
    if (id) live.write({ op: "patch", id, path: "#/offset", value: mm });
    renderSlice(c);
  };
  const jumpLocal = (ras2) => {
    for (const c of cells.values()) {
      if (c.el.style.display === "none") continue;
      const n = c.plane?.basis ? c.plane.basis.nDir : c.orientKey === "axial" ? [0, 0, 1] : c.orientKey === "coronal" ? [0, 1, 0] : [1, 0, 0];
      const mm = ras2[0] * n[0] + ras2[1] * n[1] + ras2[2] * n[2];
      if (patchNativeOffset(c.name, mm)) continue;
      if (!c.plane) continue;
      c.plane.posMm = mm;
      const id = sliceNodeId(c.name);
      if (id) live.write({ op: "patch", id, path: "#/offset", value: mm });
      renderSlice(c);
    }
  };
  function jumpTo(ras2) {
    const id = crosshairId();
    if (id) live.write({ op: "patch", id, path: "#/crosshairRAS", value: [...ras2] });
    jumpLocal(ras2);
  }
  let markupSeq = 0;
  const nextMarkupId = () => `local-markup-${++markupSeq}`;
  const INTERACTION_ID = "local-interaction";
  const ensureInteraction = () => {
    if (!live.nodes.has(INTERACTION_ID)) live.write({ op: "put", id: INTERACTION_ID, node: { type: "interaction", id: INTERACTION_ID, name: "Interaction", mode: "viewTransform", placeNodeId: "", markupType: "", placeModePersistence: false, source: { mrmlClass: "vtkMRMLInteractionNode" }, origin: { local: true } } });
    return live.nodes.get(INTERACTION_ID);
  };
  const startPlace = (markupType, persistent = false) => {
    ensureInteraction();
    live.write({ op: "patch", id: INTERACTION_ID, path: "#/mode", value: "place" });
    live.write({ op: "patch", id: INTERACTION_ID, path: "#/markupType", value: markupType });
    live.write({ op: "patch", id: INTERACTION_ID, path: "#/placeModePersistence", value: persistent });
    live.write({ op: "patch", id: INTERACTION_ID, path: "#/placeNodeId", value: "" });
  };
  const endPlace = () => {
    if (live.nodes.has(INTERACTION_ID)) {
      live.write({ op: "patch", id: INTERACTION_ID, path: "#/mode", value: "viewTransform" });
      live.write({ op: "patch", id: INTERACTION_ID, path: "#/placeNodeId", value: "" });
    }
  };
  const storeMeasurements = (id) => {
    const n = live.nodes.get(id);
    if (!n || n.type !== "markup") return;
    const t = n.markupType;
    const cps = (n.controlPoints ?? []).map((c) => c.position);
    if ((t === "curve" || t === "closedCurve") && cps.length >= 2) {
      const closed = t === "closedCurve";
      const lp = interpolateCurve(cps, closed);
      live.write({ op: "patch", id, path: "#/linePoints", value: lp });
      const ms2 = closed ? [{ name: "length", value: polylineLength(lp, false), units: "mm" }, { name: "area", value: polygonArea(lp), units: "mm2" }] : [{ name: "length", value: polylineLength(lp, false), units: "mm" }];
      live.write({ op: "patch", id, path: "#/measurements", value: ms2 });
      return;
    }
    const ms = measurementsFor(t, cps, n.size);
    if (ms.length) live.write({ op: "patch", id, path: "#/measurements", value: ms });
  };
  const placeAtNative = (ras2) => {
    const inter = live.nodes.get(INTERACTION_ID);
    if (!inter || inter.mode !== "place" || !inter.markupType) return false;
    const markupType = inter.markupType;
    const placeId = inter.placeNodeId || "";
    const node = placeId ? live.nodes.get(placeId) ?? null : null;
    const newId = placeId || nextMarkupId();
    const r = placeClick(markupType, node, ras2, newId);
    for (const op of r.ops) live.write(op);
    storeMeasurements(r.nodeId);
    if (r.complete) {
      live.write({ op: "patch", id: INTERACTION_ID, path: "#/placeNodeId", value: "" });
      if (!inter.placeModePersistence) live.write({ op: "patch", id: INTERACTION_ID, path: "#/mode", value: "viewTransform" });
    } else {
      live.write({ op: "patch", id: INTERACTION_ID, path: "#/placeNodeId", value: r.nodeId });
    }
    renderSlices();
    return true;
  };
  addEventListener("resize", () => {
    resizeAll();
    sched.render();
    a3d.draw();
  });
  Object.assign(globalThis, {
    __live: live,
    __sync: sync,
    __cells: () => [...cells.keys()],
    __overlays: () => Object.fromEntries(overlays),
    __viewState: () => viewState,
    __brush: () => ({ effect: brushEffect(), diam: brushDiameterMm() }),
    __layers: () => Object.fromEntries([...cells].map(([k, c]) => [k, { bg: !!c.layers?.background, fg: c.layers?.foreground ? [c.layers.foreground.opacity, c.layers.foreground.compositing] : null, label: c.layers?.label ? c.layers.label.opacity : null, bgLut: !!c.layers?.background?.lut }]))
  });
  if (cfg.connect !== false) {
    sync.connect();
    for (const p of peers) p.connect();
  }
  Object.assign(globalThis, {
    __peers: peers,
    __modules: () => [...moduleRegistry.modules.values()],
    // local (not node) slice-plane offsets per cell — the truth of a native jump/scroll (a peer-owned view
    // node can be re-asserted by the peer; pl.posMm is what the renderer actually shows)
    __cellPlanes: () => Object.fromEntries([...cells].filter(([, c]) => c.plane).map(([k, c]) => [k, c.plane.posMm])),
    __jumpTo: (ras2) => jumpLocal(ras2),
    // Reformat (W2): set a native slice cell to a standard orientation (vtkMRMLSliceNode::SetOrientation).
    __reformatCell: (cell, orientation) => reformatCell(cell, orientation),
    // Slice linking (W2): toggle linkedControl on every sliceComposite (Slicer's link button), and read a
    // native slice node's plane/offset for tests.
    __setLinked: (on) => {
      for (const n of live.nodes.values()) if (n.type === "sliceComposite") live.write({ op: "patch", id: n.id, path: "#/linkedControl", value: on });
    },
    __isLinked: () => [...live.nodes.values()].some((n) => n.type === "sliceComposite" && n.linkedControl),
    __sliceNode: (cell) => {
      const n = live.nodes.get(nativeSliceId(cell));
      return n ? { orientation: n.orientation, offset: n.offset, sliceToRAS: n.sliceToRAS } : null;
    },
    __setSliceOffset: (cell, mm) => setSliceOffset(cell, mm),
    __setSliceIn3D: (cell, on) => setSliceIn3D(cell, on),
    __sliceIn3D: () => [...sliceIn3D.keys()],
    __sliceZoom: (cell) => {
      const c = cells.get(cell);
      return c ? c.slice.zoom(c.orientKey) : null;
    },
    // Markups (W4): place mode, list, delete a control point, and read a node's measurements.
    __startPlace: (markupType, persistent = false) => startPlace(markupType, persistent),
    __endPlace: () => endPlace(),
    __placeState: () => {
      const i = live.nodes.get("local-interaction");
      return i ? { mode: i.mode, markupType: i.markupType, persistent: i.placeModePersistence, placeNodeId: i.placeNodeId } : null;
    },
    __markups: () => [...live.nodes.values()].filter((n) => n.type === "markup").map((n) => ({ id: n.id, markupType: n.markupType, name: n.name, points: (n.controlPoints ?? []).length, measurements: n.measurements ?? [], visible: n.visible !== false, locked: !!n.locked })),
    __removeControlPoint: (id, index) => {
      const n = live.nodes.get(id);
      if (!n) return false;
      const op = removeControlPointOp(n, index);
      if (op) {
        live.write(op);
        storeMeasurements(id);
        renderSlices();
        return true;
      }
      live.write({ op: "del", id });
      renderSlices();
      return true;
    },
    __deleteMarkup: (id) => {
      if (live.nodes.has(id)) {
        live.write({ op: "del", id });
        renderSlices();
        return true;
      }
      return false;
    },
    __setMarkupProp: (id, prop, value) => {
      if (live.nodes.has(id)) {
        live.write({ op: "patch", id, path: `#/${prop}`, value });
        renderSlices();
        return true;
      }
      return false;
    },
    __setGlyphScale: (scale2) => {
      for (const n of live.nodes.values()) if (n.type === "markup") live.write({ op: "patch", id: n.id, path: "#/glyphScale", value: scale2 });
      renderSlices();
    },
    __glyphScale: () => {
      const m = [...live.nodes.values()].find((n) => n.type === "markup");
      return m?.glyphScale ?? 3;
    }
  });
  return {
    live,
    sync,
    resize() {
      resizeAll();
      sched.render();
      a3d.draw();
    },
    setCells,
    // W2: frame a volume in every slice cell (vtkMRMLSliceLogic::FitSliceToVolumes) — used on a native load
    // and by the controller "fit" button; the mirrored plane path (setMirrorFrame) still wins when a Slicer
    // peer streams a slice frame, so this only takes effect for standalone/native scenes.
    fitVolume(rasLo, rasHi, ijkToRAS) {
      const center = [(rasLo[0] + rasHi[0]) / 2, (rasLo[1] + rasHi[1]) / 2, (rasLo[2] + rasHi[2]) / 2];
      if (!sync.transport.isOpen) {
        ensureNativeSlices(rasLo, rasHi, ijkToRAS, center);
        return;
      }
      for (const c of cells.values()) {
        if (c.el.style.display === "none") continue;
        const w = c.canvas.width || 1, h2 = c.canvas.height || 1;
        const [fovX, fovY] = fitFovToVolume(c.orientKey, rasLo, rasHi, ijkToRAS, w, h2);
        c.slice.setMirrorFrame(c.orientKey, center, fovX, fovY);
      }
      renderSlices();
    },
    // numeric state for tests (render/introspect.ts): the 3D camera as a vtkCamera-comparable pose
    camera: () => ({ position: [...camera.position], focalPoint: [...camera.focalPoint], viewUp: [...camera.viewUp], viewAngle: camera.viewAngle }),
    fibers: () => fiberDM.stats,
    budget3d: () => ({ targetMs: a3d.budget.targetMs, budgetPx: a3d.budget.budgetPx, scale: a3d.budget.scale(three.canvas.width, three.canvas.height) }),
    cells: () => [...cells.keys()],
    getSliceOffset,
    setSliceOffset,
    sliceOffsetRange,
    setSliceIn3D,
    sliceIn3D: () => [...sliceIn3D.keys()],
    setSliceIntersections: (on) => {
      sliceIntersections = on;
      renderSlices();
    },
    resetCamera3D,
    setOrthographic,
    isOrthographic: () => camera.parallelProjection,
    sliceIntersectionLines: (cell) => {
      const c = cells.get(cell);
      if (!c || !c.plane) return [];
      const ov = c.overlay, off = planeOffset01(c), aspect = ov.width / ov.height;
      const normalOf = (cc) => cc.plane?.basis ? cc.plane.basis.nDir : cc.orientKey === "axial" ? [0, 0, 1] : cc.orientKey === "coronal" ? [0, 1, 0] : [1, 0, 0];
      const crossV = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
      const nc = normalOf(c), dc = c.plane.posMm;
      const out = [];
      for (const o of cells.values()) {
        if (o === c || o.el.style.display === "none" || !o.plane) continue;
        const no = normalOf(o), dd0 = crossV(nc, no);
        const dd = dd0[0] ** 2 + dd0[1] ** 2 + dd0[2] ** 2;
        if (dd < 1e-9) continue;
        const co1 = crossV(no, dd0), co2 = crossV(dd0, nc);
        const p0 = [(co1[0] * dc + co2[0] * o.plane.posMm) / dd, (co1[1] * dc + co2[1] * o.plane.posMm) / dd, (co1[2] * dc + co2[2] * o.plane.posMm) / dd];
        const pa = c.slice.rasToView(c.orientKey, off, [p0[0] + dd0[0] * 1e4, p0[1] + dd0[1] * 1e4, p0[2] + dd0[2] * 1e4], aspect);
        const pb = c.slice.rasToView(c.orientKey, off, [p0[0] - dd0[0] * 1e4, p0[1] - dd0[1] * 1e4, p0[2] - dd0[2] * 1e4], aspect);
        out.push({ cell: o.name, a: [pa.u, pa.v], b: [pb.u, pb.v] });
      }
      return out;
    },
    orientationOf: (cell) => cells.get(cell)?.orientKey ?? null,
    fitCell,
    hostCell,
    jumpTo,
    cellToRas: (cell, u, v) => {
      const c = cells.get(cell);
      return c?.plane && bgField(c) ? cellRas(c, u, v) : null;
    },
    rasToCell: (cell, ras2) => {
      const c = cells.get(cell);
      if (!c?.plane || !bgField(c)) return null;
      applyPlane(c);
      const r = c.slice.rasToView(c.orientKey, planeOffset01(c), ras2, (c.canvas.clientWidth || 1) / (c.canvas.clientHeight || 1));
      return { u: r.u, v: r.v, distMm: r.distMm };
    },
    three: { canvas: three.canvas, context: three.ctx, camera, format: srgb, redraw: () => a3d.draw() },
    shown: () => ({ volume3d: !!(scene && volumeField && volumeShown3D), backgrounds: [...cells].filter(([, c]) => !!c.layers?.background).map(([k]) => k), segmentation: !!segOverlay })
  };
}

// logic/bytes.ts
async function deflateBytes(raw) {
  const cs = new CompressionStream("deflate");
  return new Uint8Array(
    await new Response(new Blob([raw]).stream().pipeThrough(cs)).arrayBuffer()
  );
}
function hexOf(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += bytes[i].toString(16).padStart(2, "0");
  return out;
}
async function sha256Bytes(bytes) {
  const h2 = await crypto.subtle.digest("SHA-256", bytes);
  return hexOf(new Uint8Array(h2));
}
async function sha256Name(bytes) {
  return "sha256-" + await sha256Bytes(bytes);
}

// logic/window-level.ts
var isIntType = (a) => !(a instanceof Float32Array || a instanceof Float64Array);
function histogramPercentiles(data, loP = 1e-3, hiP = 0.999) {
  const n = data.length;
  if (n === 0) return [0, 1];
  const step = n > 4e6 ? Math.floor(n / 4e6) : 1;
  let mn = Infinity, mx = -Infinity;
  for (let i = 0; i < n; i += step) {
    const v = data[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  if (mx <= mn) return [mn, mn];
  const intType = isIntType(data);
  const bins = intType ? Math.min(mx - mn + 1, 1 << 16) : 1e3;
  const scale2 = (bins - 1) / (mx - mn);
  const hist = new Float64Array(bins);
  let total = 0;
  for (let i = 0; i < n; i += step) {
    hist[Math.round((data[i] - mn) * scale2)]++;
    total++;
  }
  const binValue = (b) => mn + b / scale2;
  const at = (frac) => {
    const target = frac * total;
    let c = 0;
    for (let b = 0; b < bins; b++) {
      c += hist[b];
      if (c >= target) return binValue(b);
    }
    return mx;
  };
  return [at(loP), at(hiP)];
}
var CT_WL_PRESETS = [
  { name: "CT Soft Tissue", window: 400, level: 40 },
  { name: "CT Lung", window: 1500, level: -600 },
  { name: "CT Bone", window: 1800, level: 400 },
  { name: "CT Brain", window: 80, level: 40 },
  { name: "CT Abdomen", window: 350, level: 50 },
  { name: "CT Angio", window: 600, level: 300 },
  { name: "CT Mediastinum", window: 350, level: 40 },
  { name: "PET", window: 1e4, level: 5e3 }
];

// logic/ingest.ts
var CHUNK_MAX = [64, 128, 128];
async function volumeToZarr(data, dims, dtype, only) {
  const [nx, ny, nz] = dims;
  const shape = [nz, ny, nx];
  const chunks = [Math.min(CHUNK_MAX[0], nz), Math.min(CHUNK_MAX[1], ny), Math.min(CHUNK_MAX[2], nx)];
  const grid = [Math.ceil(nz / chunks[0]), Math.ceil(ny / chunks[1]), Math.ceil(nx / chunks[2])];
  const [cz, cy, cx] = chunks;
  const Ctor = data.constructor;
  const bpe = data.BYTES_PER_ELEMENT;
  const blobs = /* @__PURE__ */ new Map();
  const chunkHashes = {};
  let bytes = 0;
  const wanted = only ? new Set(only.keys) : null;
  if (only) {
    Object.assign(chunkHashes, only.previous.chunkHashes);
    bytes = only.previous.bytes ?? 0;
  }
  for (let kk = 0; kk < grid[0]; kk++) for (let jj = 0; jj < grid[1]; jj++) for (let ii = 0; ii < grid[2]; ii++) {
    if (wanted && !wanted.has(`${kk}.${jj}.${ii}`)) continue;
    const sub4 = new Ctor(cz * cy * cx);
    const z0 = kk * cz, y0 = jj * cy, x0 = ii * cx;
    const zw = Math.min(cz, nz - z0), yw = Math.min(cy, ny - y0), xw = Math.min(cx, nx - x0);
    for (let z = 0; z < zw; z++) for (let y = 0; y < yw; y++) {
      const src = ((z0 + z) * ny + (y0 + y)) * nx + x0, dst = (z * cy + y) * cx;
      sub4.set(data.subarray(src, src + xw), dst);
    }
    const raw = new Uint8Array(sub4.buffer, sub4.byteOffset, sub4.length * bpe);
    const comp = await deflateBytes(raw);
    const h2 = await sha256Name(comp);
    if (!blobs.has(h2)) {
      blobs.set(h2, comp);
      bytes += comp.byteLength;
    }
    chunkHashes[`${kk}.${jj}.${ii}`] = h2;
  }
  return { desc: { shape, chunks, chunkGrid: grid, dtype, bytes, chunkHashes }, blobs };
}
var LocalBlobStore = class {
  blobs = /* @__PURE__ */ new Map();
  installed = false;
  onStore;
  constructor(opts = {}) {
    this.onStore = opts.onStore;
  }
  add(blobs) {
    for (const [h2, b] of blobs) {
      if (!this.blobs.has(h2)) {
        this.blobs.set(h2, b);
        this.onStore?.(h2, b);
      }
    }
    this.install();
  }
  /** Forget blobs nothing refers to any more (the chunks of a volume whose node was removed). */
  remove(hashes) {
    for (const h2 of hashes) this.blobs.delete(h2);
  }
  has(hash) {
    return this.blobs.has(hash);
  }
  get(hash) {
    return this.blobs.get(hash);
  }
  size() {
    return this.blobs.size;
  }
  install() {
    if (this.installed) return;
    this.installed = true;
    const prev = getBlobFetch();
    setBlobFetch((url) => {
      const h2 = url.slice(url.lastIndexOf("/") + 1);
      const b = this.blobs.get(h2);
      return b ? Promise.resolve(new Response(b, { status: 200 })) : prev(url);
    });
  }
};
var seq = 0;
var nextLocalId = (kind) => `local-${kind}-${++seq}-${Date.now().toString(36)}`;
function percentileWindowLevel(data, lo = 1e-3, hi = 0.999) {
  const [a, b] = histogramPercentiles(data, lo, hi);
  let mn = Infinity, mx = -Infinity;
  const n = data.length, step = Math.max(1, Math.floor(n / 5e5));
  for (let i = 0; i < n; i += step) {
    const v = data[i];
    if (v < mn) mn = v;
    if (v > mx) mx = v;
  }
  return { window: Math.max(1e-6, b - a), level: (a + b) / 2, range: [mn, mx] };
}
async function volumeNodes(vol, opts = {}) {
  const { desc, blobs } = await volumeToZarr(vol.data, vol.dims, vol.dtype);
  const imageId = nextLocalId("image"), displayId = nextLocalId("display");
  const wl = percentileWindowLevel(vol.data);
  const name = opts.name ?? vol.name ?? "Volume";
  const image = {
    type: "image",
    id: imageId,
    name,
    frame: "RAS",
    dims: vol.dims,
    comps: 1,
    ijkToRAS: vol.ijkToRAS,
    zarr: desc,
    labelmap: !!opts.labelmap,
    refs: { display: [displayId] },
    source: { mrmlClass: opts.labelmap ? "vtkMRMLLabelMapVolumeNode" : "vtkMRMLScalarVolumeNode" },
    origin: { local: true, dtype: vol.dtype, ...vol.meta ?? {} }
  };
  const display = opts.labelmap ? { type: "labelMapDisplay", id: displayId, name: `${name} display`, frame: "RAS", visible: true, interpolate: false, refs: {}, source: { mrmlClass: "vtkMRMLLabelMapVolumeDisplayNode" }, origin: { local: true } } : {
    type: "scalarVolumeDisplay",
    id: displayId,
    name: `${name} display`,
    frame: "RAS",
    visible: true,
    window: wl.window,
    level: wl.level,
    autoWindowLevel: true,
    interpolate: true,
    applyThreshold: false,
    threshold: [wl.range[0], wl.range[1]],
    color: [1, 1, 1, 1],
    refs: {},
    source: { mrmlClass: "vtkMRMLScalarVolumeDisplayNode" },
    origin: { local: true }
  };
  return { nodes: [display, image], blobs, imageId, displayId };
}
function showInSliceComposites(live, imageId, layer = "background") {
  const composites = [...live.nodes.values()].filter((n) => n.type === "sliceComposite");
  if (composites.length === 0) {
    for (const ln of ["Red", "Yellow", "Green"]) {
      const id = `local-sliceComposite-${ln}`;
      live.write({ op: "put", id, node: { type: "sliceComposite", id, name: `${ln} composite`, layoutName: ln, refs: { [layer]: [imageId] }, foregroundOpacity: 0, labelOpacity: 1, compositing: 0, linkedControl: false, hotLinkedControl: false, source: { mrmlClass: "vtkMRMLSliceCompositeNode" }, origin: { local: true } } });
    }
  } else {
    for (const c of composites) live.write({ op: "patch", id: c.id, path: `#/refs/${layer}`, value: [imageId] });
  }
}

// render/sdf-text.ts
function layoutText(font, text, opts = {}) {
  const pxSize = opts.pxSize ?? font.sizePx;
  const s = pxSize / font.sizePx;
  const maxW = opts.maxWidthPx ?? Infinity;
  const lineH = (font.lineHeight + (opts.lineGap ?? 0)) * s;
  const space = (font.glyphs.get(" ")?.advance ?? font.sizePx * 0.3) * s;
  const quads = [];
  let maxLineW = 0, lineIdx = 0;
  const paragraphs = text.split("\n");
  for (const para of paragraphs) {
    const words = para.split(" ").filter((w, _i, a) => w.length > 0 || a.length === 1);
    let penX = 0;
    const baseline = () => lineIdx * lineH + font.ascent * s;
    const wordWidth = (w) => {
      let x = 0;
      for (const ch of w) x += (font.glyphs.get(ch)?.advance ?? space / s) * s;
      return x;
    };
    const emit = (w) => {
      for (const ch of w) {
        const g = font.glyphs.get(ch);
        if (g) {
          if (g.aw > 0 && g.ah > 0) quads.push({
            x: penX + g.offX * s,
            y: baseline() + g.offY * s,
            w: g.aw * s,
            h: g.ah * s,
            u0: g.ax / font.atlasW,
            v0: g.ay / font.atlasH,
            u1: (g.ax + g.aw) / font.atlasW,
            v1: (g.ay + g.ah) / font.atlasH
          });
          penX += g.advance * s;
        } else penX += space;
      }
    };
    for (let wi = 0; wi < words.length; wi++) {
      const w = words[wi];
      const need = (penX > 0 ? space : 0) + wordWidth(w);
      if (penX > 0 && penX + need > maxW) {
        maxLineW = Math.max(maxLineW, penX);
        lineIdx++;
        penX = 0;
      } else if (penX > 0) penX += space;
      emit(w);
    }
    maxLineW = Math.max(maxLineW, penX);
    lineIdx++;
  }
  return { quads, width: maxLineW, height: lineIdx * lineH, lines: lineIdx };
}
var INF = 1e20;
function edt1d(f, n, d, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -INF;
  z[1] = INF;
  for (let q = 1; q < n; q++) {
    let s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    while (s <= z[k]) {
      k--;
      s = (f[q] + q * q - (f[v[k]] + v[k] * v[k])) / (2 * q - 2 * v[k]);
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = INF;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while (z[k + 1] < q) k++;
    const dv = q - v[k];
    d[q] = dv * dv + f[v[k]];
  }
}
function edt2d(mask, w, h2) {
  const g = new Float64Array(w * h2);
  for (let i = 0; i < w * h2; i++) g[i] = mask[i] ? 0 : INF;
  const maxn = Math.max(w, h2);
  const f = new Float64Array(maxn), d = new Float64Array(maxn), z = new Float64Array(maxn + 1);
  const v = new Int32Array(maxn);
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h2; y++) f[y] = g[y * w + x];
    edt1d(f, h2, d, v, z);
    for (let y = 0; y < h2; y++) g[y * w + x] = d[y];
  }
  for (let y = 0; y < h2; y++) {
    for (let x = 0; x < w; x++) f[x] = g[y * w + x];
    edt1d(f, w, d, v, z);
    for (let x = 0; x < w; x++) g[y * w + x] = d[x];
  }
  return g;
}
function sdfFromMask(alpha, w, h2, spread) {
  const inside = new Uint8Array(w * h2), outside = new Uint8Array(w * h2);
  for (let i = 0; i < w * h2; i++) {
    const on = alpha[i] >= 128 ? 1 : 0;
    inside[i] = on;
    outside[i] = on ? 0 : 1;
  }
  const dOut = edt2d(inside, w, h2);
  const dIn = edt2d(outside, w, h2);
  const out = new Uint8Array(w * h2);
  for (let i = 0; i < w * h2; i++) {
    const signed = inside[i] ? Math.sqrt(dIn[i]) : -Math.sqrt(dOut[i]);
    out[i] = Math.max(0, Math.min(255, Math.round((0.5 + signed / (2 * spread)) * 255)));
  }
  return out;
}
function makeCanvas(w, h2) {
  const g = globalThis;
  if (g.OffscreenCanvas) return new g.OffscreenCanvas(w, h2);
  if (g.document) {
    const c = g.document.createElement("canvas");
    c.width = w;
    c.height = h2;
    return c;
  }
  throw new Error("sdf-text: no canvas available (browser only)");
}
var DEFAULT_CHARS = " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~\xB0\xB1\xD7\xB5\u2013\u2014";
function buildFontAtlas(opts = {}) {
  const sizePx = opts.sizePx ?? 44;
  const spread = opts.spread ?? 6;
  const chars = [...opts.chars ?? DEFAULT_CHARS];
  const fontStr = `${opts.weight ?? "normal"} ${sizePx}px ${opts.fontFamily ?? "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"}`;
  const cell = Math.ceil(sizePx * 1.6) + spread * 2;
  const atlasW = opts.atlasW ?? 1024;
  const cols = Math.max(1, Math.floor(atlasW / cell));
  const rows = Math.ceil(chars.length / cols);
  const atlasH = rows * cell;
  const cv = makeCanvas(atlasW, atlasH);
  const ctx = cv.getContext("2d");
  if (!ctx) throw new Error("sdf-text: no 2d context");
  ctx.font = fontStr;
  ctx.textBaseline = "alphabetic";
  ctx.fillStyle = "#fff";
  const glyphs = /* @__PURE__ */ new Map();
  let ascent = 0, descent = 0;
  const placed = [];
  chars.forEach((ch, i) => {
    const m = ctx.measureText(ch);
    const asc = m.actualBoundingBoxAscent ?? sizePx * 0.75, desc = m.actualBoundingBoxDescent ?? sizePx * 0.2;
    const left = m.actualBoundingBoxLeft ?? 0, right = m.actualBoundingBoxRight ?? m.width;
    ascent = Math.max(ascent, asc);
    descent = Math.max(descent, desc);
    const cx = i % cols * cell, cy = Math.floor(i / cols) * cell;
    const inkW = Math.max(0, left + right), inkH = Math.max(0, asc + desc);
    const drawX = cx + spread + left, drawY = cy + spread + asc;
    if (ch !== " " && inkW > 0 && inkH > 0) ctx.fillText(ch, drawX, drawY);
    placed.push({ ch, cx, cy, iw: inkW, ih: inkH, offX: -(spread + left), offY: -(spread + asc), advance: m.width });
  });
  const img = ctx.getImageData(0, 0, atlasW, atlasH).data;
  const alpha = new Uint8Array(atlasW * atlasH);
  for (let i = 0; i < atlasW * atlasH; i++) alpha[i] = img[i * 4 + 3];
  const data = new Uint8Array(atlasW * atlasH);
  data.fill(0);
  for (const p of placed) {
    const cw = Math.min(cell, atlasW - p.cx), chh = Math.min(cell, atlasH - p.cy);
    if (p.iw <= 0 || p.ih <= 0) {
      glyphs.set(p.ch, { advance: p.advance, ax: p.cx, ay: p.cy, aw: 0, ah: 0, offX: 0, offY: 0 });
      continue;
    }
    const sub4 = new Uint8Array(cw * chh);
    for (let y = 0; y < chh; y++) for (let x = 0; x < cw; x++) sub4[y * cw + x] = alpha[(p.cy + y) * atlasW + (p.cx + x)];
    const sdf = sdfFromMask(sub4, cw, chh, spread);
    for (let y = 0; y < chh; y++) for (let x = 0; x < cw; x++) data[(p.cy + y) * atlasW + (p.cx + x)] = sdf[y * cw + x];
    const aw = Math.ceil(p.iw) + spread * 2, ah = Math.ceil(p.ih) + spread * 2;
    glyphs.set(p.ch, { advance: p.advance, ax: p.cx, ay: p.cy, aw: Math.min(aw, cw), ah: Math.min(ah, chh), offX: p.offX, offY: p.offY });
  }
  return { sizePx, spread, atlasW, atlasH, data, glyphs, ascent, descent, lineHeight: ascent + descent };
}

// render/label-layout.ts
var DEFAULTS2 = {
  anchorSpring: 26,
  repulsion: 200,
  damping: 0.86,
  maxSpeed: 1600,
  margin: 8,
  gap: 10,
  standoff: 96,
  ringGap: 14,
  keepOutForce: 40
};
function seedCards(anchorsPx, sizes, standoff = DEFAULTS2.standoff) {
  const GA = 2.399963229728653;
  return anchorsPx.map((a, i) => {
    const ang = i * GA;
    return { x: a.x + Math.cos(ang) * standoff, y: a.y + Math.sin(ang) * standoff, vx: 0, vy: 0, w: sizes[i].w, h: sizes[i].h };
  });
}
function segmentsCross(p1, p2, q1, q2) {
  const d = (a, b, c) => Math.sign((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
  const d1 = d(p1, p2, q1), d2 = d(p1, p2, q2), d3 = d(q1, q2, p1), d4 = d(q1, q2, p2);
  return d1 !== d2 && d3 !== d4 && d1 !== 0 && d2 !== 0 && d3 !== 0 && d4 !== 0;
}
function uncrossLeaders(cards, anchorsPx, passes = 4) {
  let swaps = 0;
  for (let p = 0; p < passes; p++) {
    let moved = 0;
    for (let i = 0; i < cards.length; i++) {
      for (let j = i + 1; j < cards.length; j++) {
        if (!segmentsCross(anchorsPx[i], cards[i], anchorsPx[j], cards[j])) continue;
        const a = cards[i], b = cards[j];
        [a.x, b.x] = [b.x, a.x];
        [a.y, b.y] = [b.y, a.y];
        a.vx = a.vy = b.vx = b.vy = 0;
        moved++;
        swaps++;
      }
    }
    if (!moved) break;
  }
  return swaps;
}
function settleLayout(cards, anchorsPx, viewport, opts = {}, maxIters = 600) {
  const STEP = 1 / 60;
  const run = (iters) => {
    for (let i = 0; i < iters; i++) {
      layoutStep(cards, anchorsPx, viewport, STEP, opts);
      let ms = 0;
      for (const c of cards) ms = Math.max(ms, Math.hypot(c.vx, c.vy));
      if (ms < 1) return;
    }
  };
  run(maxIters);
  if (uncrossLeaders(cards, anchorsPx)) run(Math.floor(maxIters / 3));
  for (const c of cards) {
    c.vx = 0;
    c.vy = 0;
  }
}
function layoutStep(cards, anchorsPx, viewport, dtSec, opts = {}) {
  const o = { ...DEFAULTS2, ...opts };
  const dt = Math.min(Math.max(dtSec, 0), 0.05);
  if (dt === 0) return;
  const n = cards.length;
  const fx = new Float64Array(n), fy = new Float64Array(n);
  const kos = o.keepOuts;
  const GA = 2.399963229728653;
  let gx = 0, gy = 0;
  if (kos && kos.length) {
    for (const k of kos) {
      gx += k.x;
      gy += k.y;
    }
    gx /= kos.length;
    gy /= kos.length;
  }
  let slotArc = null;
  let slotRX = 0, slotRY = 0, slotOriginX = 0, slotOriginY = 0;
  if (o.boundary && n > 1) {
    const bnd = o.boundary;
    const fc = o.fanCenter ?? { x: (bnd.minX + bnd.maxX) / 2, y: (bnd.minY + bnd.maxY) / 2 };
    const bcx = fc.x, bcy = fc.y;
    slotRX = (bnd.maxX - bnd.minX) / 2 + o.ringGap;
    slotRY = (bnd.maxY - bnd.minY) / 2 + o.ringGap;
    const boxCx = (bnd.minX + bnd.maxX) / 2, boxCy = (bnd.minY + bnd.maxY) / 2;
    slotOriginX = boxCx;
    slotOriginY = boxCy;
    let P = 2 * (2 * slotRX + 2 * slotRY);
    const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => Math.atan2(anchorsPx[i].y - bcy, anchorsPx[i].x - bcx) - Math.atan2(anchorsPx[j].y - bcy, anchorsPx[j].x - bcx));
    const foot = order.map((idx) => Math.max(cards[idx].w, cards[idx].h) + o.gap);
    let total = 0;
    for (const f of foot) total += f;
    if (total > P && P > 0) {
      const grow = total / P;
      const maxRX = Math.max(slotRX, viewport.w / 2 - o.margin), maxRY = Math.max(slotRY, viewport.h / 2 - o.margin);
      slotRX = Math.min(maxRX, slotRX * grow);
      slotRY = Math.min(maxRY, slotRY * grow);
      P = 2 * (2 * slotRX + 2 * slotRY);
    }
    const extra = Math.max(0, P - total) / n;
    slotArc = new Float64Array(n);
    let acc = 0;
    for (let k = 0; k < n; k++) {
      acc += (foot[k] + extra) / 2;
      slotArc[order[k]] = acc % P;
      acc += (foot[k] + extra) / 2;
    }
  }
  for (let i = 0; i < n; i++) {
    const a = anchorsPx[i], c = cards[i];
    const halfDiag = 0.5 * Math.hypot(c.w, c.h);
    const bnd = o.boundary;
    const own = kos && kos[i];
    let tx, ty;
    if (bnd) {
      const bcx = (bnd.minX + bnd.maxX) / 2, bcy = (bnd.minY + bnd.maxY) / 2;
      const bhx = (bnd.maxX - bnd.minX) / 2, bhy = (bnd.maxY - bnd.minY) / 2;
      if (slotArc) {
        const RX = slotRX, RY = slotRY, W = 2 * RX, H = 2 * RY;
        let s = slotArc[i];
        let rx, ry, nx, ny;
        if (s < W) {
          rx = -RX + s;
          ry = -RY;
          nx = 0;
          ny = -1;
        } else if ((s -= W) < H) {
          rx = RX;
          ry = -RY + s;
          nx = 1;
          ny = 0;
        } else if ((s -= H) < W) {
          rx = RX - s;
          ry = RY;
          nx = 0;
          ny = 1;
        } else {
          s -= W;
          rx = -RX;
          ry = RY - s;
          nx = -1;
          ny = 0;
        }
        tx = slotOriginX + rx + nx * halfDiag;
        ty = slotOriginY + ry + ny * halfDiag;
      } else {
        let dirx = a.x - bcx, diry = a.y - bcy;
        let dl = Math.hypot(dirx, diry);
        if (dl < 0.01) {
          dirx = Math.cos(i * GA);
          diry = Math.sin(i * GA);
          dl = 1;
        }
        dirx /= dl;
        diry /= dl;
        const tEdge = Math.min(bhx / Math.max(Math.abs(dirx), 1e-4), bhy / Math.max(Math.abs(diry), 1e-4));
        const Rr = tEdge + halfDiag + o.ringGap;
        tx = bcx + dirx * Rr;
        ty = bcy + diry * Rr;
      }
    } else if (own) {
      let dirx = own.x - gx, diry = own.y - gy;
      let dl = Math.hypot(dirx, diry);
      if (dl < 0.01) {
        dirx = Math.cos(i * GA);
        diry = Math.sin(i * GA);
        dl = 1;
      }
      dirx /= dl;
      diry /= dl;
      const R = own.radius + halfDiag + o.ringGap;
      tx = own.x + dirx * R;
      ty = own.y + diry * R;
    } else {
      const dx = c.x - a.x, dy = c.y - a.y, d = Math.hypot(dx, dy) || 1;
      tx = a.x + dx / d * o.standoff;
      ty = a.y + dy / d * o.standoff;
    }
    fx[i] += (tx - c.x) * o.anchorSpring;
    fy[i] += (ty - c.y) * o.anchorSpring;
    if (o.boundary) {
      const k = o.boundary;
      const bcx = (k.minX + k.maxX) / 2, bcy = (k.minY + k.maxY) / 2;
      const bhx = (k.maxX - k.minX) / 2 + halfDiag, bhy = (k.maxY - k.minY) / 2 + halfDiag;
      const penx = bhx - Math.abs(c.x - bcx), peny = bhy - Math.abs(c.y - bcy);
      if (penx > 0 && peny > 0) {
        if (penx < peny) fx[i] += Math.sign(c.x - bcx || 1) * penx * o.keepOutForce;
        else fy[i] += Math.sign(c.y - bcy || 1) * peny * o.keepOutForce;
      }
    }
    if (o.reserved) for (const r of o.reserved) {
      const rcx = r.x + r.w / 2, rcy = r.y + r.h / 2;
      const px = (c.w + r.w) / 2 + o.gap - Math.abs(c.x - rcx);
      const py = (c.h + r.h) / 2 + o.gap - Math.abs(c.y - rcy);
      if (px > 0 && py > 0) {
        const F = o.keepOutForce * 2.5;
        if (px < py) fx[i] += Math.sign(c.x - rcx || 1) * px * F;
        else fy[i] += Math.sign(c.y - rcy || 1) * py * F;
      }
    }
    if (kos) for (const k of kos) {
      let dx = c.x - k.x, dy = c.y - k.y;
      let d = Math.hypot(dx, dy);
      if (d < 1e-3) {
        dx = Math.cos(i * GA);
        dy = Math.sin(i * GA);
        d = 1;
      }
      const need = k.radius + halfDiag;
      if (d < need) {
        const push = (need - d) * o.keepOutForce;
        fx[i] += dx / d * push;
        fy[i] += dy / d * push;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) {
      const a = cards[i], b = cards[j];
      const ox = (a.w + b.w) / 2 + o.gap - Math.abs(a.x - b.x);
      const oy = (a.h + b.h) / 2 + o.gap - Math.abs(a.y - b.y);
      if (ox <= 0 || oy <= 0) continue;
      if (ox <= oy) {
        const s = Math.sign(a.x - b.x || i - j || 1), f = o.repulsion * ox;
        fx[i] += s * f;
        fx[j] -= s * f;
      } else {
        const s = Math.sign(a.y - b.y || i - j || 1), f = o.repulsion * oy;
        fy[i] += s * f;
        fy[j] -= s * f;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    const c = cards[i];
    c.vx = (c.vx + fx[i] * dt) * Math.pow(o.damping, dt / (1 / 60));
    c.vy = (c.vy + fy[i] * dt) * Math.pow(o.damping, dt / (1 / 60));
    const sp = Math.hypot(c.vx, c.vy);
    if (sp > o.maxSpeed) {
      c.vx = c.vx / sp * o.maxSpeed;
      c.vy = c.vy / sp * o.maxSpeed;
    }
    c.x += c.vx * dt;
    c.y += c.vy * dt;
    const hw = c.w / 2 + o.margin, hh = c.h / 2 + o.margin;
    if (c.x < hw) {
      c.x = hw;
      if (c.vx < 0) c.vx = 0;
    } else if (c.x > viewport.w - hw) {
      c.x = viewport.w - hw;
      if (c.vx > 0) c.vx = 0;
    }
    if (c.y < hh) {
      c.y = hh;
      if (c.vy < 0) c.vy = 0;
    } else if (c.y > viewport.h - hh) {
      c.y = viewport.h - hh;
      if (c.vy > 0) c.vy = 0;
    }
  }
  for (let iter = 0; iter < 4; iter++) {
    let moved = false;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const a = cards[i], b = cards[j];
        const ox = (a.w + b.w) / 2 + o.gap - Math.abs(a.x - b.x);
        const oy = (a.h + b.h) / 2 + o.gap - Math.abs(a.y - b.y);
        if (ox <= 0 || oy <= 0) continue;
        moved = true;
        if (ox <= oy) {
          const m = Math.sign(a.x - b.x || i - j || 1) * ox / 2;
          a.x += m;
          b.x -= m;
        } else {
          const m = Math.sign(a.y - b.y || i - j || 1) * oy / 2;
          a.y += m;
          b.y -= m;
        }
      }
    }
    if (o.reserved) for (let i = 0; i < n; i++) {
      const c = cards[i];
      for (const r of o.reserved) {
        const rcx = r.x + r.w / 2, rcy = r.y + r.h / 2;
        const px = (c.w + r.w) / 2 + o.gap - Math.abs(c.x - rcx);
        const py = (c.h + r.h) / 2 + o.gap - Math.abs(c.y - rcy);
        if (px > 0 && py > 0) {
          moved = true;
          if (px < py) c.x += Math.sign(c.x - rcx || 1) * px;
          else c.y += Math.sign(c.y - rcy || 1) * py;
        }
      }
    }
    for (let i = 0; i < n; i++) {
      const c = cards[i], hw = c.w / 2 + o.margin, hh = c.h / 2 + o.margin;
      c.x = Math.min(Math.max(c.x, hw), viewport.w - hw);
      c.y = Math.min(Math.max(c.y, hh), viewport.h - hh);
    }
    if (!moved) break;
  }
}

// render/label-cards.ts
var BUTTONS = [
  { label: "Isolate", part: "isolate" },
  { label: "Hide", part: "hide" },
  { label: "Reset opacities", part: "reset" }
];
var BLACK = [0, 0, 0, 1];
var GREY = [0.32, 0.32, 0.36, 1];
var THUMB_WGSL = (
  /* wgsl */
  `
struct VP { size : vec4<f32> };
@group(0) @binding(0) var<uniform> u : VP;
@group(0) @binding(1) var tex : texture_2d<f32>;
@group(0) @binding(2) var samp : sampler;
struct TO { @builtin(position) pos : vec4<f32>, @location(0) uv : vec2<f32> };
@vertex fn vs(@location(0) posPx : vec2<f32>, @location(1) uv : vec2<f32>) -> TO {
  var o : TO;
  o.pos = vec4<f32>(posPx.x / u.size.x * 2.0 - 1.0, 1.0 - posPx.y / u.size.y * 2.0, 0.0, 1.0);
  o.uv = uv;
  return o;
}
@fragment fn fs(i : TO) -> @location(0) vec4<f32> {
  let c = textureSample(tex, samp, i.uv);
  return vec4<f32>(c.rgb * c.a, c.a);   // premultiplied, matching the other two passes
}
`
);
var SHAPE_WGSL = (
  /* wgsl */
  `
struct VP { size : vec4<f32> };
@group(0) @binding(0) var<uniform> u : VP;
struct VO { @builtin(position) pos : vec4<f32>, @location(0) p : vec2<f32>, @location(1) center : vec2<f32>,
            @location(2) half : vec2<f32>, @location(3) params : vec4<f32>, @location(4) fill : vec4<f32>, @location(5) border : vec4<f32> };
@vertex fn vs(@location(0) posPx : vec2<f32>, @location(1) center : vec2<f32>, @location(2) half : vec2<f32>,
              @location(3) params : vec4<f32>, @location(4) fill : vec4<f32>, @location(5) border : vec4<f32>) -> VO {
  var o : VO;
  o.pos = vec4<f32>(posPx.x / u.size.x * 2.0 - 1.0, 1.0 - posPx.y / u.size.y * 2.0, 0.0, 1.0);
  o.p = posPx; o.center = center; o.half = half; o.params = params; o.fill = fill; o.border = border;
  return o;
}
fn sdRoundBox(p : vec2<f32>, b : vec2<f32>, r : f32) -> f32 {
  let q = abs(p) - b + vec2<f32>(r);
  return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - r;
}
@fragment fn fs(i : VO) -> @location(0) vec4<f32> {
  if (i.params.z > 0.5) { return vec4<f32>(i.fill.rgb * i.fill.a, i.fill.a); }   // plain (leader lines)
  let d = sdRoundBox(i.p - i.center, i.half, i.params.x);
  let cov = 1.0 - smoothstep(0.0, 1.0, d);
  if (cov <= 0.0) { discard; }
  let inner = 1.0 - smoothstep(0.0, 1.0, d + i.params.y);
  var col = mix(i.border, i.fill, inner);
  col.a = col.a * cov;
  return vec4<f32>(col.rgb * col.a, col.a);
}`
);
var TEXT_WGSL = (
  /* wgsl */
  `
struct VP { size : vec4<f32> };
@group(0) @binding(0) var<uniform> u : VP;
@group(0) @binding(1) var atlas : texture_2d<f32>;
@group(0) @binding(2) var samp : sampler;
struct TO { @builtin(position) pos : vec4<f32>, @location(0) uv : vec2<f32>, @location(1) color : vec4<f32> };
@vertex fn vs(@location(0) posPx : vec2<f32>, @location(1) uv : vec2<f32>, @location(2) color : vec4<f32>) -> TO {
  var o : TO;
  o.pos = vec4<f32>(posPx.x / u.size.x * 2.0 - 1.0, 1.0 - posPx.y / u.size.y * 2.0, 0.0, 1.0);
  o.uv = uv; o.color = color; return o;
}
@fragment fn fs(i : TO) -> @location(0) vec4<f32> {
  let d = textureSample(atlas, samp, i.uv).r;
  let aa = fwidth(d) + 1e-4;
  let a = smoothstep(0.5 - aa, 0.5 + aa, d) * i.color.a;
  if (a <= 0.001) { discard; }
  return vec4<f32>(i.color.rgb * a, a);
}`
);
var PREMUL_BLEND = {
  color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" }
};
var CardOverlay = class {
  highlightId = null;
  thumbPipe;
  thumbBind;
  thumbTex;
  thumbSampler;
  thumbPx = 0;
  // chip edge in device px (0 = no card has silhouettes)
  thumbBuf;
  thumbCap = 0;
  dev;
  shapePipe;
  textPipe;
  vpBuf;
  shapeBind;
  textBind;
  atlasTex;
  font;
  st;
  dpr = 1;
  compact = false;
  // many segments → cards collapse to a mini card (swatch + name), full card on click
  shapeBuf;
  shapeCap = 0;
  textBuf;
  textCap = 0;
  cards = [];
  bodies = [];
  seeded = false;
  lastVisible = [];
  perf = { layoutMs: 0, buildMs: 0, submitMs: 0 };
  maxSpeed = 0;
  /** True when every card is at rest — lets the host stop rendering (dormant) until the next change. */
  settled() {
    return this.maxSpeed < 1.5;
  }
  constructor(gpu, format, font, style = {}) {
    this.dev = gpu.device;
    this.font = font;
    const sc = style.scale ?? 1;
    this.st = {
      titlePx: (style.titlePx ?? 15) * sc,
      bodyPx: (style.bodyPx ?? 12) * sc,
      padPx: (style.padPx ?? 10) * sc,
      gapPx: (style.gapPx ?? 5) * sc,
      maxTextPx: (style.maxTextPx ?? 240) * sc,
      radiusPx: (style.radiusPx ?? 6) * sc,
      borderPx: (style.borderPx ?? 1.25) * sc,
      glassRGBA: style.glassRGBA ?? [1, 1, 1, 0.82],
      borderRGBA: style.borderRGBA ?? [0, 0, 0, 0.92],
      leaderRGBA: style.leaderRGBA ?? [0.05, 0.05, 0.05, 0.85],
      leaderPx: (style.leaderPx ?? 1.5) * sc,
      buttonRGBA: style.buttonRGBA ?? [0.9, 0.91, 0.95, 1]
    };
    this.atlasTex = this.dev.createTexture({ size: [font.atlasW, font.atlasH], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.dev.queue.writeTexture({ texture: this.atlasTex }, font.data, { bytesPerRow: font.atlasW, rowsPerImage: font.atlasH }, [font.atlasW, font.atlasH]);
    const sampler = this.dev.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    this.vpBuf = this.dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const shapeMod = this.dev.createShaderModule({ code: SHAPE_WGSL });
    this.shapePipe = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: shapeMod, entryPoint: "vs", buffers: [{ arrayStride: 72, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x2" },
        { shaderLocation: 1, offset: 8, format: "float32x2" },
        { shaderLocation: 2, offset: 16, format: "float32x2" },
        { shaderLocation: 3, offset: 24, format: "float32x4" },
        { shaderLocation: 4, offset: 40, format: "float32x4" },
        { shaderLocation: 5, offset: 56, format: "float32x4" }
      ] }] },
      fragment: { module: shapeMod, entryPoint: "fs", targets: [{ format, blend: PREMUL_BLEND }] },
      primitive: { topology: "triangle-list" }
    });
    const textMod = this.dev.createShaderModule({ code: TEXT_WGSL });
    this.textPipe = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: textMod, entryPoint: "vs", buffers: [{ arrayStride: 32, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x2" },
        { shaderLocation: 1, offset: 8, format: "float32x2" },
        { shaderLocation: 2, offset: 16, format: "float32x4" }
      ] }] },
      fragment: { module: textMod, entryPoint: "fs", targets: [{ format, blend: PREMUL_BLEND }] },
      primitive: { topology: "triangle-list" }
    });
    const thumbMod = this.dev.createShaderModule({ code: THUMB_WGSL });
    this.thumbPipe = this.dev.createRenderPipeline({
      layout: "auto",
      vertex: { module: thumbMod, entryPoint: "vs", buffers: [{ arrayStride: 16, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x2" },
        { shaderLocation: 1, offset: 8, format: "float32x2" }
      ] }] },
      fragment: { module: thumbMod, entryPoint: "fs", targets: [{ format, blend: PREMUL_BLEND }] },
      primitive: { topology: "triangle-list" }
    });
    this.thumbSampler = sampler;
    this.shapeBind = this.dev.createBindGroup({ layout: this.shapePipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.vpBuf } }] });
    this.textBind = this.dev.createBindGroup({ layout: this.textPipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.vpBuf } }, { binding: 1, resource: this.atlasTex.createView() }, { binding: 2, resource: sampler }] });
  }
  setCards(specs, dpr = 1, compact = false) {
    this.dpr = dpr;
    this.compact = compact;
    const s = this.st, titlePx = s.titlePx * dpr, bodyPx = s.bodyPx * dpr, pad = s.padPx * dpr, gap = s.gapPx * dpr, maxT = s.maxTextPx * dpr;
    const sw = Math.round(titlePx), btnH = Math.round(bodyPx + 10 * dpr), btnGap = 4 * dpr, btnInnerPad = 8 * dpr;
    const miniPx = Math.max(9 * dpr, Math.round(titlePx * 0.72)), miniSw = Math.round(miniPx);
    const miniPad = Math.round(pad * 0.55), miniGap = Math.round(gap * 0.7);
    const num2 = (n) => n.toLocaleString("en-US");
    const withThumbs = specs.filter((sp) => sp.thumbs);
    this.thumbPx = withThumbs.length ? Math.round(this.st.titlePx * dpr * 2.6) : 0;
    if (withThumbs.length) {
      const sz = withThumbs[0].thumbs.size, slots = withThumbs.length * 2;
      const atlas = new Uint8Array(slots * sz * sz * 4);
      withThumbs.forEach((sp, i) => {
        for (const [c, buf] of [sp.thumbs.ap, sp.thumbs.lat].entries()) {
          const col = (i * 2 + c) * sz;
          for (let y = 0; y < sz; y++) {
            atlas.set(buf.subarray(y * sz * 4, (y + 1) * sz * 4), (y * slots * sz + col) * 4);
          }
        }
      });
      this.thumbTex?.destroy();
      this.thumbTex = this.dev.createTexture({ size: [slots * sz, sz], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      this.dev.queue.writeTexture({ texture: this.thumbTex }, atlas, { bytesPerRow: slots * sz * 4, rowsPerImage: sz }, [slots * sz, sz]);
      this.thumbBind = this.dev.createBindGroup({ layout: this.thumbPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.vpBuf } },
        { binding: 1, resource: this.thumbTex.createView() },
        { binding: 2, resource: this.thumbSampler }
      ] });
    } else {
      this.thumbBind = void 0;
    }
    let thumbSlot = 0;
    this.cards = specs.map((spec) => {
      const titleL = layoutText(this.font, spec.title, { pxSize: titlePx, maxWidthPx: maxT - sw - gap });
      const subL = spec.subtitle ? layoutText(this.font, spec.subtitle, { pxSize: bodyPx, maxWidthPx: maxT }) : null;
      const titleX = pad + (spec.swatch ? sw + gap : 0);
      const row1H = Math.max(titleL.height, spec.swatch ? sw : 0);
      const headBottom = pad + row1H + (subL ? gap + subL.height : 0);
      const headContentW = Math.max(titleX - pad + titleL.width, subL ? subL.width : 0);
      const head = {
        runs: [{ quads: offset(titleL.quads, titleX, pad), color: BLACK }],
        swatch: spec.swatch ? { x: pad, y: pad, w: sw, h: sw, color: [spec.swatch[0], spec.swatch[1], spec.swatch[2], 1] } : void 0
      };
      if (subL) head.runs.push({ quads: offset(subL.quads, pad, pad + row1H + gap), color: GREY });
      const tpx = spec.thumbs ? this.thumbPx : 0;
      const thumbRow = spec.thumbs ? { x: pad, y: headBottom + gap, px: tpx, gap: Math.round(gap), slot: thumbSlot++ } : void 0;
      const thumbW = thumbRow ? tpx * 2 + thumbRow.gap : 0;
      const cw = Math.ceil(Math.max(headContentW, thumbW) + pad * 2);
      const ch = Math.ceil((thumbRow ? thumbRow.y + tpx : headBottom) + pad);
      const nameL = layoutText(this.font, spec.title, { pxSize: miniPx, maxWidthPx: maxT });
      const mRow = Math.max(nameL.height, spec.swatch ? miniSw : 0);
      const mTitleX = miniPad + (spec.swatch ? miniSw + miniGap : 0);
      const miniHead = {
        runs: [{ quads: offset(nameL.quads, mTitleX, miniPad + (mRow - nameL.height) / 2), color: BLACK }],
        swatch: spec.swatch ? { x: miniPad, y: miniPad + (mRow - miniSw) / 2, w: miniSw, h: miniSw, color: [spec.swatch[0], spec.swatch[1], spec.swatch[2], 1] } : void 0
      };
      const mw = Math.ceil(mTitleX + nameL.width + miniPad), mh = Math.ceil(mRow + miniPad * 2);
      const lines = [];
      if (spec.stat) {
        lines.push(`${num2(spec.stat.voxels)} voxels`);
        lines.push(`${spec.stat.volumeCc.toFixed(1)} cc`);
        if (spec.stat.hu) lines.push(`${spec.stat.hu.mean.toFixed(0)} \xB1 ${spec.stat.hu.std.toFixed(0)} HU`);
      }
      const lineLs = lines.map((t) => layoutText(this.font, t, { pxSize: bodyPx, maxWidthPx: maxT }));
      const btnLabels = BUTTONS.map((b) => layoutText(this.font, b.label, { pxSize: bodyPx, maxWidthPx: maxT }));
      const contentW = Math.max(headContentW, ...lineLs.map((l) => l.width), ...btnLabels.map((l) => l.width + btnInnerPad * 2));
      const ew = Math.ceil(contentW + pad * 2), btnW = ew - pad * 2;
      const extra = { runs: [], buttons: [] };
      let y = (thumbRow ? thumbRow.y + tpx : headBottom) + gap;
      for (const l of lineLs) {
        extra.runs.push({ quads: offset(l.quads, pad, y), color: BLACK });
        y += l.height + gap * 0.6;
      }
      y += gap * 0.4;
      for (let k = 0; k < BUTTONS.length; k++) {
        const lab = btnLabels[k], lx = pad + (btnW - lab.width) / 2, ly = y + (btnH - lab.height) / 2;
        extra.buttons.push({ x: pad, y, w: btnW, h: btnH, part: BUTTONS[k].part, label: { quads: offset(lab.quads, lx, ly), color: BLACK } });
        y += btnH + btnGap;
      }
      const eh = Math.ceil(y - btnGap + pad);
      return { spec, cw, ch, ew, eh: Math.max(eh, ch), mw, mh, miniHead, head, extra, thumbRow, expanded: false };
    });
    this.seeded = false;
  }
  sizeOf(c) {
    if (c.expanded) return { w: c.ew, h: c.eh };
    if (this.compact) return { w: c.mw, h: c.mh };
    return { w: c.cw, h: c.ch };
  }
  hitTest(px, py) {
    for (let i = this.cards.length - 1; i >= 0; i--) {
      if (!this.lastVisible[i]) continue;
      const b = this.bodies[i], c = this.cards[i], sz = this.sizeOf(c);
      if (px < b.x - sz.w / 2 || px > b.x + sz.w / 2 || py < b.y - sz.h / 2 || py > b.y + sz.h / 2) continue;
      if (c.expanded) {
        const lx = px - (b.x - sz.w / 2), ly = py - (b.y - sz.h / 2);
        for (const bt of c.extra.buttons) if (lx >= bt.x && lx <= bt.x + bt.w && ly >= bt.y && ly <= bt.y + bt.h) return { index: i, action: bt.part };
      }
      return { index: i, action: "toggle" };
    }
    return null;
  }
  toggle(index) {
    const c = this.cards[index];
    if (c) c.expanded = !c.expanded;
  }
  spec(index) {
    return this.cards[index]?.spec;
  }
  /** Ring the card for this segment id in the accent colour (null = none). Used by the 3D probe to
   *  point at a segment that ALREADY has a standing card, instead of stacking a duplicate on it. */
  setHighlight(id) {
    this.highlightId = id;
  }
  /** Is there a card for this id that was actually DRAWN last frame? The probe asks this before
   *  adding its own: a card suppressed by the space budget is not an answer to "what is this",
   *  so treating it as one would leave a hover naming nothing. */
  hasId(id) {
    return this.cards.some((c, i) => c.spec.id === id && this.lastVisible[i]);
  }
  cardCenter(index) {
    const b = this.bodies[index];
    return b ? { x: b.x, y: b.y } : null;
  }
  buttonCenter(index, part) {
    const b = this.bodies[index], c = this.cards[index];
    if (!b || !c) return null;
    const bt = c.extra.buttons.find((x) => x.part === part);
    if (!bt) return null;
    const sz = this.sizeOf(c);
    return { x: b.x - sz.w / 2 + bt.x + bt.w / 2, y: b.y - sz.h / 2 + bt.y + bt.h / 2 };
  }
  /** Run the force layout for one frame WITHOUT drawing (the CardField path renders via the ray-march).
   *  Updates card body positions + visibility. Returns true while still moving. */
  layout(camera, vp, dtSec, keepOuts, extra) {
    if (!this.cards.length) return false;
    const anchors = this.cards.map((c) => camera.worldToDisplay(c.spec.anchorRAS, vp.w, vp.h));
    this.lastVisible = anchors.map((a) => a.depth > 0);
    const anchorsPx = anchors.map((a) => ({ x: a.x, y: a.y }));
    const sizes = this.cards.map((c) => this.sizeOf(c));
    let fresh = false;
    if (!this.seeded || this.bodies.length !== this.cards.length) {
      this.bodies = seedCards(anchorsPx, sizes);
      this.seeded = true;
      fresh = true;
    } else for (let i = 0; i < this.bodies.length; i++) {
      this.bodies[i].w = sizes[i].w;
      this.bodies[i].h = sizes[i].h;
    }
    const lo = { keepOuts, boundary: extra?.boundary, reserved: extra?.reserved, ringGap: extra?.ringGap, fanCenter: extra?.fanCenter };
    if (fresh) settleLayout(this.bodies, anchorsPx, { w: vp.w, h: vp.h }, lo);
    layoutStep(this.bodies, anchorsPx, { w: vp.w, h: vp.h }, dtSec, lo);
    return !this.settled();
  }
  /** Card body (screen centre + size) for index — for the CardField billboard. */
  body(index) {
    const b = this.bodies[index];
    return b ? { x: b.x, y: b.y, w: b.w, h: b.h } : null;
  }
  visible(index) {
    return !!this.lastVisible[index];
  }
  count() {
    return this.cards.length;
  }
  expanded(index) {
    return !!this.cards[index]?.expanded;
  }
  render(view, camera, vp, dtSec, keepOuts, extra) {
    if (!this.cards.length) return;
    const shown = extra?.shown;
    const anchors = this.cards.map((c) => camera.worldToDisplay(c.spec.anchorRAS, vp.w, vp.h));
    this.lastVisible = anchors.map((a, i) => a.depth > 0 && (shown ? shown[i] : true));
    const anchorsPx = anchors.map((a) => ({ x: a.x, y: a.y }));
    const sizes = this.cards.map((c) => this.sizeOf(c));
    let fresh = false;
    if (!this.seeded || this.bodies.length !== this.cards.length) {
      this.bodies = seedCards(anchorsPx, sizes);
      this.seeded = true;
      fresh = true;
    } else for (let i = 0; i < this.bodies.length; i++) {
      this.bodies[i].w = sizes[i].w;
      this.bodies[i].h = sizes[i].h;
    }
    const _t0 = performance.now();
    const active2 = [];
    for (let i = 0; i < this.cards.length; i++) if (this.lastVisible[i]) active2.push(i);
    const ab = active2.map((i) => this.bodies[i]), aa = active2.map((i) => anchorsPx[i]);
    const ako = keepOuts ? active2.map((i) => keepOuts[i]) : void 0;
    const lopts = { keepOuts: ako, boundary: extra?.boundary, reserved: extra?.reserved, ringGap: extra?.ringGap, fanCenter: extra?.fanCenter };
    if (fresh) settleLayout(ab, aa, { w: vp.w, h: vp.h }, lopts);
    layoutStep(ab, aa, { w: vp.w, h: vp.h }, dtSec, lopts);
    this.perf.layoutMs = performance.now() - _t0;
    let ms = 0;
    for (const b of ab) ms = Math.max(ms, Math.hypot(b.vx, b.vy));
    this.maxSpeed = ms;
    const _t1 = performance.now();
    const thumbSlots = this.cards.reduce((n, c) => n + (c.thumbRow ? 2 : 0), 0);
    const shape = [], text = [], thumb = [];
    const chip = (x, y, px, slot, slots) => {
      const u0 = slot / slots, u1 = (slot + 1) / slots;
      const x1 = x + px, y1 = y + px;
      for (const [vx, vy, uu, vv] of [[x, y, u0, 0], [x1, y, u1, 0], [x1, y1, u1, 1], [x, y, u0, 0], [x1, y1, u1, 1], [x, y1, u0, 1]]) thumb.push(vx, vy, uu, vv);
    };
    const rect = (cx, cy, hw, hh, radius, border, fill, brd) => {
      const x0 = cx - hw, x1 = cx + hw, y0 = cy - hh, y1 = cy + hh;
      for (const [px, py] of [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]) shape.push(px, py, cx, cy, hw, hh, radius, border, 0, 0, ...fill, ...brd);
    };
    const line = (ax, ay, bx, by, width, col) => {
      let dx = bx - ax, dy = by - ay;
      const L = Math.hypot(dx, dy) || 1;
      dx /= L;
      dy /= L;
      const nx = -dy * width / 2, ny = dx * width / 2;
      for (const [px, py] of [[ax + nx, ay + ny], [bx + nx, by + ny], [bx - nx, by - ny], [ax + nx, ay + ny], [bx - nx, by - ny], [ax - nx, ay - ny]]) shape.push(px, py, 0, 0, -1, -1, 0, 0, 1, 0, ...col, 0, 0, 0, 0);
    };
    const glyphs = (runs, ox, oy) => {
      for (const run of runs) for (const q of run.quads) {
        const x0 = ox + q.x, x1 = ox + q.x + q.w, y0 = oy + q.y, y1 = oy + q.y + q.h, co = run.color;
        for (const [px, py, uu, vv] of [[x0, y0, q.u0, q.v0], [x1, y0, q.u1, q.v0], [x1, y1, q.u1, q.v1], [x0, y0, q.u0, q.v0], [x1, y1, q.u1, q.v1], [x0, y1, q.u0, q.v1]]) text.push(px, py, uu, vv, ...co);
      }
    };
    for (let i = 0; i < this.cards.length; i++) {
      if (!this.lastVisible[i]) continue;
      const c = this.cards[i], b = this.bodies[i], a = anchorsPx[i], sz = this.sizeOf(c);
      const hw = sz.w / 2, hh = sz.h / 2, ox = b.x - hw, oy = b.y - hh;
      const lit = this.highlightId != null && c.spec.id === this.highlightId;
      const bCol = lit ? [0.13, 0.69, 0.94, 1] : this.st.borderRGBA;
      const bPx = (lit ? this.st.borderPx * 2.6 : this.st.borderPx) * this.dpr;
      const edge = boxEdgeToward(b.x, b.y, hw, hh, a.x, a.y);
      line(edge.x, edge.y, a.x, a.y, this.st.leaderPx * this.dpr, this.st.leaderRGBA);
      if (this.compact && !c.expanded) {
        rect(b.x, b.y, hw, hh, this.st.radiusPx * this.dpr, bPx, this.st.glassRGBA, bCol);
        if (c.miniHead.swatch) {
          const w2 = c.miniHead.swatch;
          rect(ox + w2.x + w2.w / 2, oy + w2.y + w2.h / 2, w2.w / 2, w2.h / 2, 2 * this.dpr, 1.25 * this.dpr, w2.color, BLACK);
        }
        glyphs(c.miniHead.runs, ox, oy);
        continue;
      }
      rect(b.x, b.y, hw, hh, this.st.radiusPx * this.dpr, bPx, this.st.glassRGBA, bCol);
      if (c.head.swatch) {
        const w2 = c.head.swatch;
        rect(ox + w2.x + w2.w / 2, oy + w2.y + w2.h / 2, w2.w / 2, w2.h / 2, 2 * this.dpr, 1.5 * this.dpr, w2.color, BLACK);
      }
      glyphs(c.head.runs, ox, oy);
      if (c.thumbRow) {
        const t = c.thumbRow;
        rect(ox + t.x + t.px / 2, oy + t.y + t.px / 2, t.px / 2, t.px / 2, 3 * this.dpr, 1 * this.dpr, [0, 0, 0, 0.05], [0, 0, 0, 0.18]);
        rect(ox + t.x + t.px * 1.5 + t.gap, oy + t.y + t.px / 2, t.px / 2, t.px / 2, 3 * this.dpr, 1 * this.dpr, [0, 0, 0, 0.05], [0, 0, 0, 0.18]);
        chip(ox + t.x, oy + t.y, t.px, t.slot * 2, thumbSlots);
        chip(ox + t.x + t.px + t.gap, oy + t.y, t.px, t.slot * 2 + 1, thumbSlots);
      }
      if (c.expanded) {
        for (const bt of c.extra.buttons) rect(ox + bt.x + bt.w / 2, oy + bt.y + bt.h / 2, bt.w / 2, bt.h / 2, 4 * this.dpr, 1 * this.dpr, this.st.buttonRGBA, BLACK);
        glyphs(c.extra.runs, ox, oy);
        glyphs(c.extra.buttons.map((bt) => bt.label), ox, oy);
      }
    }
    this.perf.buildMs = performance.now() - _t1;
    const _t2 = performance.now();
    this.dev.queue.writeBuffer(this.vpBuf, 0, new Float32Array([vp.w, vp.h, vp.dpr, 0]));
    const shapeArr = new Float32Array(shape), textArr = new Float32Array(text);
    this.shapeBuf = this.ensure(this.shapeBuf, shapeArr.byteLength, "shape");
    if (shapeArr.length) this.dev.queue.writeBuffer(this.shapeBuf, 0, shapeArr);
    this.textBuf = this.ensure(this.textBuf, textArr.byteLength, "text");
    if (textArr.length) this.dev.queue.writeBuffer(this.textBuf, 0, textArr);
    const thumbArr = new Float32Array(thumb);
    this.thumbBuf = this.ensure(this.thumbBuf, thumbArr.byteLength, "thumb");
    if (thumbArr.length) this.dev.queue.writeBuffer(this.thumbBuf, 0, thumbArr);
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "load", storeOp: "store" }] });
    if (shapeArr.length) {
      pass.setPipeline(this.shapePipe);
      pass.setBindGroup(0, this.shapeBind);
      pass.setVertexBuffer(0, this.shapeBuf);
      pass.draw(shapeArr.length / 18);
    }
    if (thumbArr.length && this.thumbBind) {
      pass.setPipeline(this.thumbPipe);
      pass.setBindGroup(0, this.thumbBind);
      pass.setVertexBuffer(0, this.thumbBuf);
      pass.draw(thumbArr.length / 4);
    }
    if (textArr.length) {
      pass.setPipeline(this.textPipe);
      pass.setBindGroup(0, this.textBind);
      pass.setVertexBuffer(0, this.textBuf);
      pass.draw(textArr.length / 8);
    }
    pass.end();
    this.dev.queue.submit([enc.finish()]);
    this.perf.submitMs = performance.now() - _t2;
  }
  ensure(buf, bytes, tag) {
    const need = Math.max(64, bytes);
    const cap = tag === "shape" ? this.shapeCap : tag === "text" ? this.textCap : this.thumbCap;
    if (buf && cap >= need) return buf;
    buf?.destroy();
    const nb = this.dev.createBuffer({ size: need, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    if (tag === "shape") this.shapeCap = need;
    else if (tag === "text") this.textCap = need;
    else this.thumbCap = need;
    return nb;
  }
  /** Current card size (device px) for the given index. */
  cardSize(index) {
    const c = this.cards[index];
    return c ? this.sizeOf(c) : null;
  }
  /** Bake ONE card's INK (border + swatch + buttons + text; NO glass fill) into an RGBA texture in
   *  card-local coordinates, for use as a CardField's front-face content. Glass transparent (a=0). */
  bakeCard(index, ss = 2) {
    const c = this.cards[index];
    if (!c) return null;
    const sz = this.sizeOf(c), w = Math.max(2, Math.ceil(sz.w * ss)), h2 = Math.max(2, Math.ceil(sz.h * ss));
    const dpr = this.dpr;
    const tex = this.dev.createTexture({ size: [w, h2], format: "rgba8unorm", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    const shape = [], text = [];
    const rect = (cx, cy, hw, hh, radius, border, fill, brd) => {
      const x0 = cx - hw, x1 = cx + hw, y0 = cy - hh, y1 = cy + hh;
      for (const [px, py] of [[x0, y0], [x1, y0], [x1, y1], [x0, y0], [x1, y1], [x0, y1]]) shape.push(px, py, cx, cy, hw, hh, radius, border, 0, 0, ...fill, ...brd);
    };
    const glyphs = (runs, ox, oy) => {
      for (const run of runs) for (const q of run.quads) {
        const x0 = ox + q.x * ss, x1 = ox + (q.x + q.w) * ss, y0 = oy + q.y * ss, y1 = oy + (q.y + q.h) * ss, co = run.color;
        for (const [px, py, uu, vv] of [[x0, y0, q.u0, q.v0], [x1, y0, q.u1, q.v0], [x1, y1, q.u1, q.v1], [x0, y0, q.u0, q.v0], [x1, y1, q.u1, q.v1], [x0, y1, q.u0, q.v1]]) text.push(px, py, uu, vv, ...co);
      }
    };
    const transparent = [0, 0, 0, 0];
    rect(sz.w / 2 * ss, sz.h / 2 * ss, sz.w / 2 * ss, sz.h / 2 * ss, this.st.radiusPx * dpr * ss, this.st.borderPx * dpr * ss, transparent, this.st.borderRGBA);
    if (c.head.swatch) {
      const w2 = c.head.swatch;
      rect((w2.x + w2.w / 2) * ss, (w2.y + w2.h / 2) * ss, w2.w / 2 * ss, w2.h / 2 * ss, 2 * dpr * ss, 1.5 * dpr * ss, w2.color, BLACK);
    }
    glyphs(c.head.runs, 0, 0);
    if (c.expanded) {
      for (const bt of c.extra.buttons) rect((bt.x + bt.w / 2) * ss, (bt.y + bt.h / 2) * ss, bt.w / 2 * ss, bt.h / 2 * ss, 4 * dpr * ss, 1 * dpr * ss, this.st.buttonRGBA, BLACK);
      glyphs(c.extra.runs, 0, 0);
      glyphs(c.extra.buttons.map((bt) => bt.label), 0, 0);
    }
    this.dev.queue.writeBuffer(this.vpBuf, 0, new Float32Array([w, h2, dpr, 0]));
    const sArr = new Float32Array(shape), tArr = new Float32Array(text);
    const sBuf = this.dev.createBuffer({ size: Math.max(64, sArr.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    const tBuf = this.dev.createBuffer({ size: Math.max(64, tArr.byteLength), usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    if (sArr.length) this.dev.queue.writeBuffer(sBuf, 0, sArr);
    if (tArr.length) this.dev.queue.writeBuffer(tBuf, 0, tArr);
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    if (sArr.length) {
      pass.setPipeline(this.shapePipe);
      pass.setBindGroup(0, this.shapeBind);
      pass.setVertexBuffer(0, sBuf);
      pass.draw(sArr.length / 18);
    }
    if (tArr.length) {
      pass.setPipeline(this.textPipe);
      pass.setBindGroup(0, this.textBind);
      pass.setVertexBuffer(0, tBuf);
      pass.draw(tArr.length / 8);
    }
    pass.end();
    this.dev.queue.submit([enc.finish()]);
    sBuf.destroy();
    tBuf.destroy();
    return { tex, w, h: h2 };
  }
  dispose() {
    this.atlasTex.destroy();
    this.vpBuf.destroy();
    this.shapeBuf?.destroy();
    this.textBuf?.destroy();
  }
};
function offset(quads, dx, dy) {
  return quads.map((q) => ({ ...q, x: q.x + dx, y: q.y + dy }));
}
function boxEdgeToward(cx, cy, hw, hh, tx, ty) {
  const dx = tx - cx, dy = ty - cy;
  if (dx === 0 && dy === 0) return { x: cx, y: cy + hh };
  const sx = dx !== 0 ? hw / Math.abs(dx) : Infinity, sy = dy !== 0 ? hh / Math.abs(dy) : Infinity;
  const t = Math.min(sx, sy);
  return { x: cx + dx * t, y: cy + dy * t };
}

// render/segment-cards.ts
function bodyText(term, name) {
  if (!term || !term.type && !term.region) return void 0;
  const norm3 = (t) => (t ?? "").trim().toLowerCase();
  const parts = [];
  if (term.type?.meaning && norm3(term.type.meaning) !== norm3(name)) parts.push(term.type.meaning);
  if (term.region?.meaning && norm3(term.region.meaning) !== norm3(name) && norm3(term.region.meaning) !== norm3(term.type?.meaning)) parts.push(term.region.meaning);
  if (!parts.length && term.type) parts.push(`${term.type.scheme} ${term.type.value}`.trim());
  return parts.length ? parts.join(" \xB7 ") : void 0;
}
function build(ct, seg, segments, maxCards, thumbs) {
  const [nx, ny, nz] = ct.dims, M = ct.ijkToRAS;
  const isCT = (ct.modality ?? "CT") === "CT";
  const wanted = new Set([...segments].sort((a, b) => b.voxels - a.voxels).slice(0, maxCards).map((s) => s.num));
  const acc = /* @__PURE__ */ new Map();
  for (let k = 0; k < nz; k++) for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
    const idx = (k * ny + j) * nx + i, v = seg.lab[idx];
    if (!v || !wanted.has(v)) continue;
    let e = acc.get(v);
    if (!e) {
      e = { n: 0, x: 0, y: 0, z: 0, s: 0, s2: 0, lo: [i, j, k], hi: [i, j, k] };
      acc.set(v, e);
    }
    e.n++;
    e.x += i;
    e.y += j;
    e.z += k;
    if (i < e.lo[0]) e.lo[0] = i;
    if (j < e.lo[1]) e.lo[1] = j;
    if (k < e.lo[2]) e.lo[2] = k;
    if (i > e.hi[0]) e.hi[0] = i;
    if (j > e.hi[1]) e.hi[1] = j;
    if (k > e.hi[2]) e.hi[2] = k;
    if (isCT) {
      const hu = ct.vol[idx];
      e.s += hu;
      e.s2 += hu * hu;
    }
  }
  const voxMm3 = Math.abs(M[0] * (M[5] * M[10] - M[6] * M[9]) - M[1] * (M[4] * M[10] - M[6] * M[8]) + M[2] * (M[4] * M[9] - M[5] * M[8]));
  const ras2 = (i, j, k) => [M[0] * i + M[1] * j + M[2] * k + M[3], M[4] * i + M[5] * j + M[6] * k + M[7], M[8] * i + M[9] * j + M[10] * k + M[11]];
  const term = seg.terminology ?? {};
  const specs = [], geom = [];
  for (const s of segments) {
    const e = acc.get(s.num);
    if (!e) continue;
    const c = ras2(e.x / e.n, e.y / e.n, e.z / e.n);
    const hu = isCT ? { mean: e.s / e.n, std: Math.sqrt(Math.max(0, e.s2 / e.n - (e.s / e.n) ** 2)) } : void 0;
    specs.push({ anchorRAS: c, id: s.num, title: s.name, subtitle: bodyText(term[s.num], s.name), swatch: s.color, thumbs: thumbs?.(s.num), stat: { voxels: e.n, volumeCc: e.n * voxMm3 / 1e3, hu } });
    const [lx, ly, lz] = e.lo, [hx, hy, hz] = e.hi;
    geom.push({ corners: [[lx, ly, lz], [hx, ly, lz], [lx, hy, lz], [hx, hy, lz], [lx, ly, hz], [hx, ly, hz], [lx, hy, hz], [hx, hy, hz]].map(([i, j, k]) => ras2(i, j, k)) });
  }
  return { specs, geom };
}
function mountSegmentCards(gpu, format, font, canvas, camera, hooks) {
  const overlay = new CardOverlay(gpu, format, font, hooks.style);
  const dpr = globalThis.devicePixelRatio || 1;
  let geom = [];
  let segs = [];
  let sceneBox = [];
  const px = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: (e.clientX - r.left) * dpr, y: (e.clientY - r.top) * dpr };
  };
  let down = null;
  canvas.addEventListener("pointerdown", (e) => {
    const p = px(e);
    if (overlay.hitTest(p.x, p.y)) {
      down = { x: e.clientX, y: e.clientY, hit: true };
      e.stopPropagation();
      canvas.setPointerCapture(e.pointerId);
    } else down = { x: e.clientX, y: e.clientY, hit: false };
  }, true);
  canvas.addEventListener("pointerup", (e) => {
    if (down?.hit && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) {
      const p = px(e), h2 = overlay.hitTest(p.x, p.y);
      if (h2) {
        if (h2.action === "toggle") overlay.toggle(h2.index);
        else {
          const spec = overlay.spec(h2.index);
          if (spec?.id != null) hooks.apply(spec.id, h2.action, segs);
        }
        hooks.redraw();
      }
    }
    down = null;
  }, true);
  return {
    setScene(ct, seg, segments) {
      segs = segments;
      if (!ct || !seg) {
        geom = [];
        sceneBox = [];
        overlay.setCards([], dpr);
        return;
      }
      const compact = segments.length > (hooks.compactThreshold ?? 10);
      const cap = compact ? hooks.maxCardsCompact ?? 15 : hooks.maxCards ?? 12;
      const r = build(ct, seg, segments, cap, hooks.thumbs);
      geom = r.geom;
      overlay.setCards(r.specs, dpr, compact);
      const [nx, ny, nz] = ct.dims, M = ct.ijkToRAS;
      const ras2 = (i, j, k) => [M[0] * i + M[1] * j + M[2] * k + M[3], M[4] * i + M[5] * j + M[6] * k + M[7], M[8] * i + M[9] * j + M[10] * k + M[11]];
      sceneBox = [[0, 0, 0], [nx, 0, 0], [0, ny, 0], [nx, ny, 0], [0, 0, nz], [nx, 0, nz], [0, ny, nz], [nx, ny, nz]].map(([i, j, k]) => ras2(i, j, k));
    },
    draw(view, w, h2, _dpr, dt) {
      if (!geom.length) return false;
      let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
      for (const c of sceneBox) {
        const p = camera.worldToDisplay(c, w, h2);
        if (p.depth <= 0) continue;
        minX = Math.min(minX, p.x);
        maxX = Math.max(maxX, p.x);
        minY = Math.min(minY, p.y);
        maxY = Math.max(maxY, p.y);
      }
      const reserved = hooks.reserved?.();
      const sv = hooks.segVisible;
      const shown = geom.map((_, i) => {
        const id = overlay.spec(i)?.id;
        return id == null || !sv ? true : sv(id);
      });
      let extra;
      if (Number.isFinite(minX)) {
        const bnd = { minX: Math.max(minX, 0), minY: Math.max(minY, 0), maxX: Math.min(maxX, w), maxY: Math.min(maxY, h2) };
        let cw = 0, ch = 0;
        for (let i = 0; i < overlay.count(); i++) {
          const b = overlay.cardSize(i);
          if (b) {
            cw = Math.max(cw, b.w);
            ch = Math.max(ch, b.h);
          }
        }
        const gap = 8 * dpr;
        const strip = (thickness, along, cardAcross, cardAlong) => Math.max(0, Math.floor(thickness / (cardAcross + gap))) * Math.max(0, Math.floor(along / (cardAlong + gap)));
        const cap = cw > 0 && ch > 0 ? strip(bnd.minX, h2, cw, ch) + strip(w - bnd.maxX, h2, cw, ch) + strip(bnd.minY, w, ch, cw) + strip(h2 - bnd.maxY, w, ch, cw) : overlay.count();
        if (cap < overlay.count()) {
          const order = geom.map((_, i) => i).filter((i) => shown[i]).sort((a, b2) => (overlay.spec(b2)?.stat?.voxels ?? 0) - (overlay.spec(a)?.stat?.voxels ?? 0));
          for (const i of order.slice(Math.max(0, cap))) shown[i] = false;
        }
        let fx = 0, fy = 0, fn = 0;
        for (let i = 0; i < overlay.count(); i++) {
          if (!shown[i]) continue;
          const sp = overlay.spec(i);
          if (!sp) continue;
          const q = camera.worldToDisplay(sp.anchorRAS, w, h2);
          if (q.depth <= 0) continue;
          fx += q.x;
          fy += q.y;
          fn++;
        }
        extra = { boundary: bnd, reserved, shown, ringGap: 22 * dpr, fanCenter: fn ? { x: fx / fn, y: fy / fn } : void 0 };
      } else extra = { reserved, shown };
      overlay.render(view, camera, { w, h: h2, dpr }, dt, void 0, extra);
      return !overlay.settled();
    },
    clear() {
      geom = [];
      sceneBox = [];
      overlay.setCards([], dpr);
    },
    count() {
      return geom.length;
    },
    bodyCss(i) {
      const b = overlay.body(i);
      return b ? { x: b.x / dpr, y: b.y / dpr } : null;
    },
    has(num2) {
      return overlay.hasId(num2);
    },
    setHighlight(num2) {
      overlay.setHighlight(num2);
    }
  };
}

// render/progress.ts
function nextPaint() {
  return new Promise((resolve) => {
    let done = false;
    const go = () => {
      if (!done) {
        done = true;
        setTimeout(resolve, 0);
      }
    };
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(go);
    setTimeout(go, 100);
  });
}

// render/ct-vr-presets.ts
var CT_VR_PRESETS = [
  {
    name: "CT-AAA",
    label: "CT AAA (angio)",
    shade: true,
    light: [0.1, 0.9, 0.2, 10],
    colorTF: [[-3024, 0, 0, 0], [143.556, 0.6157, 0.3569, 0.1843], [166.222, 0.8824, 0.6039, 0.2902], [214.389, 1, 1, 1], [419.736, 1, 0.937, 0.9545], [3071, 0.8275, 0.6588, 1]],
    opacityTF: [[-3024, 0], [143.556, 0], [166.222, 0.6863], [214.389, 0.6961], [419.736, 0.8333], [3071, 0.8039]]
  },
  {
    name: "CT-Bone",
    label: "CT Bone",
    shade: true,
    light: [0.1, 0.9, 0.2, 10],
    colorTF: [[-3024, 0, 0, 0], [-16.446, 0.7294, 0.2549, 0.302], [641.385, 0.9059, 0.8157, 0.5529], [3071, 1, 1, 1]],
    opacityTF: [[-3024, 0], [-16.446, 0], [641.385, 0.7157], [3071, 0.7059]]
  },
  {
    name: "CT-Bones",
    label: "CT Bones",
    shade: true,
    light: [0.2, 1, 0, 1],
    colorTF: [[-1e3, 0.3, 0.3, 1], [-488, 0.3, 1, 0.3], [463.28, 1, 0, 0], [659.15, 1, 0.9125, 0.0375], [953, 1, 0.3, 0.3]],
    opacityTF: [[-1e3, 0], [152.19, 0], [278.93, 0.1905], [952, 0.2]]
  },
  {
    name: "CT-Cardiac",
    label: "CT Cardiac",
    shade: true,
    light: [0.1, 0.9, 0.2, 10],
    colorTF: [[-3024, 0, 0, 0], [-77.688, 0.549, 0.251, 0.149], [94.952, 0.8824, 0.6039, 0.2902], [179.052, 1, 0.937, 0.9545], [260.439, 0.6157, 0, 0], [3071, 0.8275, 0.6588, 1]],
    opacityTF: [[-3024, 0], [-77.688, 0], [94.952, 0.2857], [179.052, 0.5536], [260.439, 0.8482], [3071, 0.875]]
  },
  {
    name: "CT-Chest-Contrast-Enhanced",
    label: "CT Chest (contrast)",
    shade: true,
    light: [0.1, 0.9, 0.2, 10],
    colorTF: [[-3024, 0, 0, 0], [67.011, 0.549, 0.251, 0.149], [251.105, 0.8824, 0.6039, 0.2902], [439.291, 1, 0.937, 0.9545], [3071, 0.8275, 0.6588, 1]],
    opacityTF: [[-3024, 0], [67.011, 0], [251.105, 0.4464], [439.291, 0.625], [3071, 0.6161]]
  },
  {
    name: "CT-Coronary-Arteries",
    label: "CT Coronary",
    shade: false,
    light: [0.2, 1, 0, 1],
    colorTF: [[-2048, 0, 0, 0], [136.47, 0, 0, 0], [159.215, 0.1598, 0.1598, 0.1598], [318.43, 0.7647, 0.7647, 0.7647], [478.693, 1, 1, 1], [3661, 1, 1, 1]],
    opacityTF: [[-2048, 0], [136.47, 0], [159.215, 0.2589], [318.43, 0.5714], [478.693, 0.7768], [3661, 1]]
  },
  {
    name: "CT-Fat",
    label: "CT Fat",
    shade: false,
    light: [0.2, 1, 0, 1],
    colorTF: [[-1e3, 0.3, 0.3, 1], [-497.5, 0.3, 1, 0.3], [-99, 0, 0, 1], [-76.946, 0, 1, 0], [-65.481, 0.8354, 0.8889, 0.0165], [83.89, 1, 0, 0], [463.28, 1, 0, 0], [659.15, 1, 0.9125, 0.0375], [2952, 1, 0.3003, 0.2999]],
    opacityTF: [[-1e3, 0], [-100, 0], [-99, 0.15], [-60, 0.15], [-59, 0], [101.2, 0], [952, 0]]
  },
  {
    name: "CT-Lung",
    label: "CT Lung",
    shade: true,
    light: [0.2, 1, 0, 1],
    colorTF: [[-1e3, 0.3, 0.3, 1], [-600, 0, 0, 1], [-530, 0.1347, 0.7817, 0.0725], [-460, 0.9292, 1, 0.1095], [-400, 0.8889, 0.2549, 0.024], [2952, 1, 0.3, 0.3]],
    opacityTF: [[-1e3, 0], [-600, 0], [-599, 0.15], [-400, 0.15], [-399, 0], [2952, 0]]
  },
  {
    name: "CT-MIP",
    label: "CT MIP",
    shade: true,
    light: [0.1, 0.9, 0.2, 10],
    colorTF: [[-3024, 0, 0, 0], [-637.62, 1, 1, 1], [700, 1, 1, 1], [3071, 1, 1, 1]],
    opacityTF: [[-3024, 0], [-637.62, 0], [700, 1], [3071, 1]]
  },
  {
    name: "CT-Muscle",
    label: "CT Muscle",
    shade: true,
    light: [0.1, 0.9, 0.2, 10],
    colorTF: [[-3024, 0, 0, 0], [-155.407, 0.549, 0.251, 0.149], [217.641, 0.8824, 0.6039, 0.2902], [419.736, 1, 0.937, 0.9545], [3071, 0.8275, 0.6588, 1]],
    opacityTF: [[-3024, 0], [-155.407, 0], [217.641, 0.6765], [419.736, 0.8333], [3071, 0.8039]]
  },
  {
    name: "CT-Pulmonary-Arteries",
    label: "CT Pulmonary",
    shade: true,
    light: [0.2, 1, 0, 1],
    colorTF: [[-2048, 0, 0, 0], [-568.625, 0, 0, 0], [-364.081, 0.3961, 0.302, 0.1804], [-244.813, 0.6118, 0.3529, 0.0706], [18.277, 0.8431, 0.0157, 0.1569], [447.798, 0.7529, 0.7529, 0.7529], [3592.73, 1, 1, 1]],
    opacityTF: [[-2048, 0], [-568.625, 0], [-364.081, 0.0714], [-244.813, 0.4018], [18.277, 0.6071], [447.798, 0.8304], [3592.73, 0.8393]]
  },
  {
    name: "CT-Soft-Tissue",
    label: "CT Soft Tissue",
    shade: false,
    light: [0.2, 1, 0, 1],
    colorTF: [[-2048, 0, 0, 0], [-167.01, 0, 0, 0], [-160, 0.0556, 0.0556, 0.0556], [240, 1, 1, 1], [3661, 1, 1, 1]],
    opacityTF: [[-2048, 0], [-167.01, 0], [-160, 1], [240, 1], [3661, 1]]
  }
];

// render/vendor/idc_tools/s3.js
var idcS3 = (bucket) => "https://" + (bucket || "idc-open-data") + ".s3.us-east-1.amazonaws.com/";
async function fetchRetry(url, opts, tries = 6) {
  let err;
  for (let i = 0; i < tries; i++) {
    const ac = new AbortController();
    const to = setTimeout(() => ac.abort(), 2e4);
    try {
      const r = await fetch(url, { ...opts || {}, signal: ac.signal });
      if (!r.ok && r.status !== 206)
        throw new Error("HTTP " + r.status);
      return r;
    } catch (e) {
      err = e;
      if (i < tries - 1)
        await new Promise((res) => setTimeout(res, Math.min(4e3, 250 * 2 ** i) * (0.6 + 0.8 * Math.random())));
    } finally {
      clearTimeout(to);
    }
  }
  throw err;
}
async function s3ListKeys(prefix, bucket) {
  if (!prefix.endsWith("/"))
    prefix += "/";
  const base = idcS3(bucket);
  const keys = [];
  let token = null, more = true;
  while (more) {
    let url = `${base}?list-type=2&prefix=${encodeURIComponent(prefix)}`;
    if (token)
      url += `&continuation-token=${encodeURIComponent(token)}`;
    const xml = new DOMParser().parseFromString(await fetchRetry(url).then((r) => r.text()), "application/xml");
    for (const e of Array.from(xml.getElementsByTagName("Key"))) {
      const k = e.textContent;
      if (k && /\.dcm$/i.test(k))
        keys.push(k);
    }
    more = xml.getElementsByTagName("IsTruncated")[0]?.textContent === "true";
    token = more ? xml.getElementsByTagName("NextContinuationToken")[0]?.textContent ?? null : null;
  }
  return keys;
}

// render/vendor/idc_tools/roulette.js
async function loadManifest(url = "segroulette.json") {
  const data = await fetchRetry(url + (url.includes("?") ? "&" : "?") + "t=" + Date.now()).then((r) => r.json());
  return { rows: data.rows || data, stats: data.stats || null };
}
function pickRandom(manifest, filter) {
  const byCol = {};
  for (const e of manifest.rows) {
    if (filter && !filter(e))
      continue;
    (byCol[e.col] = byCol[e.col] || []).push(e);
  }
  const cols = Object.keys(byCol);
  if (!cols.length)
    throw new Error("idc_tools: no series match the filter");
  const list = byCol[cols[Math.floor(Math.random() * cols.length)]];
  return list[Math.floor(Math.random() * list.length)];
}

// render/vendor/idc_tools/loader.js
var _worker = null;
function resolveWorkerURL(opts) {
  if (opts?.workerUrl)
    return opts.workerUrl;
  return new URL("./idc-worker.js", import.meta.url);
}
function runWorker(ctKeys, segKeys, ctBucket, segBucket, modality, handlers, opts, geometry) {
  if (_worker) {
    try {
      _worker.terminate();
    } catch {
    }
    _worker = null;
  }
  return new Promise((resolve, reject) => {
    const w = new Worker(resolveWorkerURL(opts));
    _worker = w;
    let ct, seg;
    let chain = Promise.resolve();
    w.onmessage = (e) => {
      const m = e.data;
      switch (m.t) {
        case "ctinfo":
          handlers.onSliceCount?.(m.count);
          break;
        case "thumb":
          handlers.onThumb?.(m.n, m.w, m.h, m.rgba);
          break;
        case "preview":
          handlers.onPreview?.(m.w, m.h, m.rgba);
          break;
        case "geometry":
          handlers.onGeometry?.(m);
          break;
        case "slice":
          handlers.onSlice?.(m.k, new Float32Array(m.px));
          break;
        case "voi":
          handlers.onVOI?.(m.win, m.lev);
          break;
        case "geomcheck":
          handlers.onGeomCheck?.({ stack: m.stack, reasons: m.reasons, notes: m.notes, kept: m.kept, total: m.total, spacing: m.spacing });
          break;
        case "ctdone":
          handlers.onVolumeDone?.(m.placed, m.expected, m.dropped ?? 0, m.outside ?? 0);
          break;
        case "segerror":
          console.warn("[idc_tools] SEG failed:", m.error);
          handlers.onSegError?.(m.error);
          break;
        case "seg":
          handlers.onSegName?.(m.name);
          break;
        case "progress":
          handlers.onProgress?.({ frac: m.frac, msg: m.msg });
          break;
        case "ct": {
          const Ctor = m.dtype === "float32" ? Float32Array : Int16Array;
          ct = { vol: new Ctor(m.vol), dims: m.dims, ijkToRAS: m.ijkToRAS, win: m.win, lev: m.lev, dtype: m.dtype, modality };
          chain = chain.then(() => handlers.onCT?.(ct)).catch((err) => console.error("[idc_tools] onCT", err));
          break;
        }
        case "labelmap": {
          seg = { lab: new Uint8Array(m.lab), extra: (m.extra ?? []).map((e2) => new Uint8Array(e2)), colors: m.colors, names: m.names, terminology: m.terminology, overlap: m.overlap };
          chain = chain.then(() => handlers.onLabelmap?.(seg)).catch((err) => console.error("[idc_tools] onLabelmap", err));
          break;
        }
        case "error":
          w.terminate();
          if (_worker === w)
            _worker = null;
          reject(new Error(m.error));
          break;
        case "alldone":
          w.terminate();
          if (_worker === w)
            _worker = null;
          chain.then(() => resolve({ ct, seg }));
          break;
      }
    };
    w.onerror = (e) => {
      w.terminate();
      if (_worker === w)
        _worker = null;
      reject(new Error("idc_tools worker: " + (e.message || e)));
    };
    w.postMessage({ ctKeys, segKeys, ctBucket, segBucket, modality, geometry });
  });
}
async function loadSeries(entry, handlers = {}, opts) {
  const modality = { CT: "CT", MR: "MR", PT: "PET" }[entry.m] || entry.m;
  const ctKeys = await s3ListKeys(entry.c, entry.cb);
  if (!ctKeys.length)
    throw new Error("idc_tools: no DICOM under CT prefix " + entry.c);
  const segKeys = entry.s ? await s3ListKeys(entry.s, entry.sb) : [];
  const r = await runWorker(ctKeys, segKeys, entry.cb, entry.sb, modality, handlers, opts, opts?.geometry);
  r.entry = entry;
  return r;
}

// api/errors.ts
var SlError = class extends Error {
  constructor(message) {
    super(message);
    this.name = "SlError";
  }
};
function distance2(a, b) {
  const row = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i++) {
    let prev = row[0];
    row[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const keep = row[j];
      row[j] = a[i - 1] === b[j - 1] ? prev : 1 + Math.min(prev, row[j], row[j - 1]);
      prev = keep;
    }
  }
  return row[b.length];
}
function nearest(name, names) {
  const low = name.toLowerCase();
  let best = null, bestD = Infinity;
  for (const n of names) {
    const d = distance2(low, n.toLowerCase());
    if (d < bestD) {
      bestD = d;
      best = n;
    }
  }
  return best !== null && bestD <= Math.max(2, Math.floor(name.length / 3)) ? best : null;
}
function unknown(what, name, names) {
  const hint = nearest(name, names);
  return new SlError(`${what} has no "${name}".${hint ? ` Did you mean "${hint}"?` : ""} It has: ${names.join(", ")}.`);
}
function sealed(target, what) {
  const names = () => Object.keys(target);
  return new Proxy(target, {
    get(t, p, r) {
      if (typeof p === "symbol" || p in t || p === "then" || p === "toJSON") return Reflect.get(t, p, r);
      throw unknown(what, p, names());
    },
    set(t, p, v, r) {
      if (typeof p === "symbol") return Reflect.set(t, p, v, r);
      if (!(p in t)) throw unknown(what, p, names());
      const d = Object.getOwnPropertyDescriptor(t, p);
      if (d && typeof d.value === "function") throw new SlError(`${what}.${p} is a method; call it instead of assigning to it.`);
      if (!d || !d.set) throw new SlError(`${what}.${p} is read-only.`);
      return Reflect.set(t, p, v, r);
    },
    defineProperty(_t, p) {
      throw new SlError(`${what} cannot be given a new property "${String(p)}".`);
    }
  });
}
function oneOf(value, allowed, what) {
  if (typeof value === "string" && allowed.includes(value)) return value;
  const hint = typeof value === "string" ? nearest(value, allowed) : null;
  throw new SlError(`${what} cannot be ${JSON.stringify(value)}.${hint ? ` Did you mean "${hint}"?` : ""} Use one of: ${allowed.join(", ")}.`);
}
function num(value, what, lo = -Infinity, hi = Infinity) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new SlError(`${what} must be a number, not ${JSON.stringify(value)}.`);
  }
  if (value < lo || value > hi) throw new SlError(`${what} must be between ${lo} and ${hi}, not ${value}.`);
  return value;
}
function ras(value, what) {
  if (!Array.isArray(value) || value.length !== 3 || value.some((x) => typeof x !== "number" || !Number.isFinite(x))) {
    throw new SlError(`${what} must be a RAS point [r, a, s] in mm, not ${JSON.stringify(value)}.`);
  }
  return [value[0], value[1], value[2]];
}
function options(value, allowed, what) {
  if (value === void 0 || value === null) return {};
  if (typeof value !== "object" || Array.isArray(value)) throw new SlError(`${what} must be an object of options.`);
  for (const k of Object.keys(value)) {
    if (!allowed.includes(k)) throw unknown(what, k, allowed);
  }
  return value;
}

// render/demos/mosaic.ts
function trackPointers() {
  const g = globalThis;
  if (g.__slPointersTracked) return;
  g.__slPointersTracked = true;
  g.__slPointersDown = 0;
  const opt = { capture: true, passive: true };
  globalThis.addEventListener("pointerdown", () => g.__slPointersDown = (g.__slPointersDown ?? 0) + 1, opt);
  const up = () => g.__slPointersDown = Math.max(0, (g.__slPointersDown ?? 0) - 1);
  globalThis.addEventListener("pointerup", up, opt);
  globalThis.addEventListener("pointercancel", up, opt);
}
function createMosaic(host2, opts = {}) {
  const strip = !!opts.strip;
  trackPointers();
  const wrap = document.createElement("div");
  wrap.style.cssText = strip ? "position:relative;flex:0 0 auto;display:block;height:var(--sl-strip-h,132px);box-sizing:border-box;overflow:hidden;background:#070a11;border-top:1px solid #1b2740;transition:height 420ms cubic-bezier(.4,0,.2,1),opacity 260ms ease-out;" : "position:absolute;inset:0;z-index:20;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px;background:radial-gradient(60% 60% at 50% 45%,rgba(20,24,38,.35),rgba(6,8,14,.75));opacity:1;transition:opacity 350ms ease-out;";
  const preview_ = document.createElement("canvas");
  const PREVIEW_CSS = "max-width:min(62vmin,540px);border-radius:8px;box-shadow:0 10px 40px rgba(0,0,0,.5);";
  preview_.style.cssText = PREVIEW_CSS + (strip ? "max-height:100%;" : "max-height:46vh;") + "display:none;";
  const canvas = document.createElement("canvas");
  const TILES_FULL = "max-width:min(70vmin,620px);max-height:70vh;";
  const TILES_UNDER_PREVIEW = "max-width:min(52vmin,440px);max-height:26vh;opacity:.85;";
  const TILES_CSS = "border-radius:8px;box-shadow:0 10px 40px rgba(0,0,0,.5);image-rendering:auto;";
  const TILES_STRIP = "display:block;width:100%;height:100%;object-fit:cover;";
  canvas.style.cssText = strip ? TILES_STRIP : TILES_FULL + TILES_CSS;
  const cap = document.createElement("div");
  cap.style.cssText = strip ? "position:absolute;left:50%;bottom:7px;transform:translateX(-50%);z-index:1;font:600 12px ui-monospace,Menlo,monospace;color:#9fe9ff;text-shadow:0 0 5px #000,0 0 5px #000;background:rgba(5,8,14,.55);padding:2px 10px;border-radius:6px;pointer-events:none;white-space:nowrap;" : "font:600 12px ui-monospace,Menlo,monospace;color:#9fe9ff;text-shadow:0 0 4px #000;";
  const bar = document.createElement("div");
  bar.style.cssText = (strip ? "position:absolute;left:0;right:0;bottom:0;height:3px;z-index:1;pointer-events:none;" : "width:min(52vmin,440px);height:4px;border-radius:2px;overflow:hidden;") + "background:rgba(159,233,255,.14);visibility:hidden;";
  const fill = document.createElement("div");
  fill.style.cssText = "height:100%;width:0%;background:#9fe9ff;box-shadow:0 0 6px rgba(159,233,255,.6);transition:width 160ms linear;";
  bar.appendChild(fill);
  let barFrac = 0;
  wrap.appendChild(preview_);
  wrap.appendChild(canvas);
  wrap.appendChild(cap);
  wrap.appendChild(bar);
  if (!strip) {
    const hostPos = getComputedStyle(host2).position;
    if (hostPos === "static") host2.style.position = "relative";
  }
  host2.appendChild(wrap);
  const idle = () => {
    const down = () => globalThis.__slPointersDown ?? 0;
    if (!down()) return Promise.resolve();
    return new Promise((resolve) => {
      const check = () => {
        if (down()) return;
        globalThis.removeEventListener("pointerup", check, true);
        globalThis.removeEventListener("pointercancel", check, true);
        setTimeout(resolve, 32);
      };
      globalThis.addEventListener("pointerup", check, true);
      globalThis.addEventListener("pointercancel", check, true);
    });
  };
  const ctx = canvas.getContext("2d");
  const tmp = document.createElement("canvas");
  const tctx = tmp.getContext("2d");
  let cols = 1, rows = 1, cw = 0, ch = 0, count = 0, filled = 0, laidOut = false;
  const gridFor = (n, aspect) => {
    if (!strip) {
      const c = Math.ceil(Math.sqrt(n));
      return [c, Math.ceil(n / c)];
    }
    const box = wrap.getBoundingClientRect();
    const W = Math.max(1, box.width), H = Math.max(1, box.height || 132);
    let best = [n, 1], bestScale = 0;
    for (let r = 1; r <= Math.min(n, 12); r++) {
      const c = Math.ceil(n / r);
      const scale2 = Math.min(W / (c * aspect), H / r);
      if (scale2 > bestScale) {
        bestScale = scale2;
        best = [c, r];
      }
    }
    return best;
  };
  const layout = (n, aspect = 1) => {
    count = Math.max(1, n);
    [cols, rows] = gridFor(count, aspect);
    const cellW = strip ? Math.max(8, Math.round(1600 / cols)) : 96;
    cw = cellW;
    ch = Math.round(cellW / aspect);
    canvas.width = cols * cw;
    canvas.height = rows * ch;
    ctx.fillStyle = "#0b0e14";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  };
  return {
    setCount(n) {
      layout(n);
    },
    thumb(n, w, h2, rgba) {
      const aspect = w / h2;
      if (!count || cols * rows < count) layout(Math.max(count, n), aspect);
      else if (!laidOut) {
        laidOut = true;
        layout(count, aspect);
      }
      if (ch !== Math.round(cw / aspect)) {
        ch = Math.round(cw / aspect);
        canvas.height = rows * ch;
        ctx.fillStyle = "#0b0e14";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
      }
      tmp.width = w;
      tmp.height = h2;
      tctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h2), 0, 0);
      const idx = Math.max(0, (n | 0) - 1) % (cols * rows);
      const cx = idx % cols * cw, cy = Math.floor(idx / cols) * ch;
      ctx.drawImage(tmp, cx, cy, cw, ch);
      filled++;
      cap.textContent = `streaming ${filled}${count ? " / " + count : ""} slices\u2026`;
    },
    status(msg) {
      cap.textContent = msg;
    },
    progress(frac) {
      if (!Number.isFinite(frac)) return;
      barFrac = Math.max(barFrac, Math.min(1, Math.max(0, frac)));
      bar.style.visibility = "visible";
      fill.style.width = `${(barFrac * 100).toFixed(1)}%`;
    },
    preview(w, h2, rgba) {
      preview_.width = w;
      preview_.height = h2;
      preview_.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h2), 0, 0);
      preview_.style.display = "block";
      canvas.style.cssText = TILES_UNDER_PREVIEW + TILES_CSS;
    },
    fail(title, detail, hint) {
      preview_.remove();
      canvas.remove();
      cap.remove();
      bar.remove();
      const card = document.createElement("div");
      card.style.cssText = "max-width:min(560px,86vw);padding:16px 18px;border-radius:12px;background:rgba(18,10,12,.92);border:1px solid rgba(255,107,116,.5);color:#ffd9dc;font:13px/1.5 -apple-system,system-ui,sans-serif;box-shadow:0 10px 40px rgba(0,0,0,.5);";
      const h2 = document.createElement("div");
      h2.textContent = title;
      h2.style.cssText = "font:700 14px -apple-system,system-ui,sans-serif;color:#ff6b74;margin-bottom:7px;";
      const d = document.createElement("div");
      d.textContent = detail;
      d.style.cssText = "word-break:break-word;color:#f2dfe1;";
      card.appendChild(h2);
      card.appendChild(d);
      if (hint) {
        const t = document.createElement("div");
        t.textContent = hint;
        t.style.cssText = "margin-top:9px;padding-top:9px;border-top:1px solid rgba(255,255,255,.14);color:#cdb8bb;font-size:12px;";
        card.appendChild(t);
      }
      const copy = document.createElement("button");
      copy.textContent = "Copy details";
      copy.style.cssText = "margin-top:11px;padding:5px 11px;border-radius:7px;cursor:pointer;background:rgba(255,255,255,.1);color:#ffd9dc;border:1px solid rgba(255,255,255,.22);font:inherit;";
      copy.onclick = () => {
        const text = `${title}
${detail}${hint ? "\n" + hint : ""}
${location.href}`;
        navigator.clipboard?.writeText(text).then(
          () => copy.textContent = "Copied",
          () => copy.textContent = "Press \u2318C"
        );
      };
      card.appendChild(copy);
      wrap.appendChild(card);
    },
    done() {
      if (!strip) {
        wrap.style.opacity = "0";
        setTimeout(() => wrap.remove(), 400);
        return Promise.resolve();
      }
      return idle().then(
        () => new Promise((resolve) => {
          wrap.style.height = "0px";
          wrap.style.padding = "0px";
          wrap.style.opacity = "0";
          setTimeout(() => {
            wrap.remove();
            resolve();
          }, 460);
        })
      );
    },
    reset() {
      filled = 0;
      count = 0;
      laidOut = false;
      barFrac = 0;
      fill.style.width = "0%";
      bar.style.visibility = "hidden";
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      preview_.style.display = "none";
      canvas.style.cssText = (strip ? "max-height:100%;max-width:62vw;" : TILES_FULL) + TILES_CSS;
      wrap.style.opacity = "1";
      if (!wrap.isConnected) host2.appendChild(wrap);
    }
  };
}

// api/components.ts
var CSS = `
:where(.sl-ui) { font: 12px system-ui, sans-serif; color: inherit; }
:where(.sl-row) { display: flex; align-items: center; gap: 6px; padding: 2px 0; }
:where(.sl-row > label) { flex: 0 0 5.5em; opacity: .8; }
:where(.sl-row > input[type=range]) { flex: 1 1 auto; min-width: 0; }
:where(.sl-row > select) { flex: 1 1 auto; min-width: 0; }
:where(.sl-swatch) { flex: 0 0 auto; width: 12px; height: 12px; border-radius: 3px; border: 1px solid #0006; cursor: pointer; }
:where(.sl-segment) { cursor: pointer; }
:where(.sl-segment.sl-off) { opacity: .4; }
:where(.sl-segment > span:last-child) { flex: 1 1 auto; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
:where(.sl-presets) { display: flex; flex-wrap: wrap; gap: 4px; }
:where(.sl-readout) { opacity: .7; font-variant-numeric: tabular-nums; }
:where(.sl-progress) { position: relative; }
`;
function host(el, what, cls) {
  if (!(el instanceof HTMLElement)) throw new SlError(`${what}(el): el must be an element of the page, e.g. document.getElementById(...).`);
  if (!document.getElementById("sl-ui-style")) {
    const st = document.createElement("style");
    st.id = "sl-ui-style";
    st.textContent = CSS;
    document.head.prepend(st);
  }
  el.classList.add("sl-ui", cls);
  return el;
}
function h(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}
var css = (c) => `rgb(${c.map((x) => Math.round(x * 255)).join(",")})`;
function mountSegmentList(sl2, el) {
  host(el, "sl.segmentList", "sl-segments");
  let isolated = null;
  const render = () => {
    el.replaceChildren(...sl2.segmentation.segments.map((s) => {
      const row = h("div", { className: "sl-row sl-segment" + (s.visible ? "" : " sl-off"), title: `${s.name} \xB7 ${s.voxels} voxels` });
      const swatch = h("span", { className: "sl-swatch" });
      swatch.style.background = css(s.color);
      swatch.onclick = (e) => {
        e.stopPropagation();
        s.visible = !s.visible;
      };
      row.onclick = () => {
        if (isolated === s.id) {
          isolated = null;
          sl2.segmentation.showAll();
        } else {
          isolated = s.id;
          sl2.segmentation.isolate(s.id);
        }
      };
      row.append(swatch, h("span", {}, s.name));
      return row;
    }));
  };
  sl2.on("load", () => {
    isolated = null;
    render();
  });
  sl2.on("change", (d) => {
    if (d.what === "segments") render();
  });
  if (sl2.loaded) render();
}
function mountWindowLevel(sl2, el, opts = {}) {
  host(el, "sl.windowLevel", "sl-window-level");
  const names = opts.presets ?? sl2.presets.windowLevel;
  const readout = h("div", { className: "sl-readout" });
  const buttons = h("div", { className: "sl-presets" }, ...names.map((n) => {
    const b = h("button", { type: "button" }, n.replace(/^CT /, ""));
    b.onclick = () => sl2.volume.applyPreset(n);
    return b;
  }));
  el.replaceChildren(buttons, readout);
  const show = () => {
    readout.textContent = sl2.loaded ? `W ${Math.round(sl2.volume.window)}  L ${Math.round(sl2.volume.level)}` : "";
  };
  sl2.on("load", show);
  sl2.on("change", (d) => {
    if (d.what === "windowLevel") show();
  });
  show();
}
function mountLayers(sl2, el) {
  host(el, "sl.layers", "sl-layers");
  const slider = (label, get, set) => {
    const input = h("input", { type: "range", min: "0", max: "1", step: "0.01" });
    input.oninput = () => set(+input.value);
    return { row: h("div", { className: "sl-row" }, h("label", {}, label), input), sync: () => {
      input.value = String(get());
    } };
  };
  const check = (label, get, set) => {
    const input = h("input", { type: "checkbox" });
    input.onchange = () => set(input.checked);
    return { row: h("div", { className: "sl-row" }, h("label", {}, label), input), sync: () => {
      input.checked = get();
    } };
  };
  const r = () => sl2.volume.rendering, g = () => sl2.segmentation;
  const preset = h("select", {}, h("option", { value: "" }, "Grayscale"), ...sl2.presets.rendering.map((n) => h("option", { value: n }, n.replace(/^CT-/, ""))));
  preset.onchange = () => {
    r().preset = preset.value || null;
  };
  const parts = [
    slider("Volume", () => r().opacity, (x) => {
      r().opacity = x;
    }),
    { row: h("div", { className: "sl-row" }, h("label", {}, "Rendering"), preset), sync: () => {
      preset.value = r().preset ?? "";
    } },
    check("Crop", () => r().crop, (on) => {
      r().crop = on;
      r().cropBox = on;
    }),
    slider("Segments", () => g().opacity, (x) => {
      g().opacity = x;
    }),
    slider("Slice fill", () => g().fill, (x) => {
      g().fill = x;
    }),
    check("Outline", () => g().outline, (on) => {
      g().outline = on;
    })
  ];
  el.replaceChildren(...parts.map((p) => p.row));
  const sync = () => {
    if (sl2.loaded) for (const p of parts) p.sync();
  };
  sl2.on("load", sync);
  sl2.on("change", (d) => {
    if (d.what === "rendering" || d.what === "segments") sync();
  });
  sync();
}
function mountProgress(sl2, el) {
  host(el, "sl.progress", "sl-progress");
  let mosaic = null;
  sl2.on("progress", (p) => {
    if (p.start) {
      mosaic?.done();
      mosaic = createMosaic(el);
    }
    if (!mosaic) return;
    if (p.sliceCount) mosaic.setCount(p.sliceCount);
    if (p.thumb) mosaic.thumb(p.thumb.n, p.thumb.w, p.thumb.h, p.thumb.rgba);
    if (p.failed) {
      mosaic.fail("Could not load", p.msg);
      return;
    }
    if (p.msg) mosaic.status(p.msg);
    if (typeof p.frac === "number" && !p.start) mosaic.progress(p.frac);
    if (p.done) {
      mosaic.done();
      mosaic = null;
    }
  });
}

// api/model.ts
var ID = {
  camera: "sl-camera",
  crosshair: "sl-crosshair",
  interaction: "local-interaction",
  // the id render/moduleserver/live-views.ts uses for its place mode
  rendering: "sl-volumeRendering",
  transferFunction: "sl-transferFunction",
  cropBox: "sl-cropBox",
  segmentation: "sl-segmentation"
};
var LOCAL = { origin: { local: true } };
var clamp01 = (x) => Math.max(0, Math.min(1, x));
function transferFunction(input) {
  const p = input.preset ? CT_VR_PRESETS.find((x) => x.name === input.preset) : void 0;
  const s = input.shift, k = clamp01(input.opacity);
  if (p) {
    return {
      colorStops: p.colorTF.map(([v, r, g, b]) => ({ value: v + s, rgba: [r, g, b, 1] })),
      scalarOpacity: p.opacityTF.map(([v, a]) => ({ value: v + s, opacity: a * k }))
    };
  }
  const lo = input.level - input.window / 2 + s, hi = input.level + input.window / 2 + s;
  const at = (t) => lo + t * (hi - lo);
  const m = (input.modality ?? "CT").toUpperCase();
  if (m === "PET" || m === "PT") {
    return {
      colorStops: [[0, 0, 0, 0], [1 / 3, 1, 0, 0], [2 / 3, 1, 1, 0], [1, 1, 1, 1]].map(([t, r, g, b]) => ({ value: at(t), rgba: [r, g, b, 1] })),
      scalarOpacity: [{ value: at(0.25), opacity: 0 }, { value: at(1), opacity: 0.9 * k }]
    };
  }
  const FOOT = 0.42, CAP = 0.42, top = FOOT + 0.58 * Math.sqrt(CAP);
  const ts = [FOOT, FOOT + (top - FOOT) * 0.25, FOOT + (top - FOOT) * 0.5, FOOT + (top - FOOT) * 0.75, top, 1];
  return {
    colorStops: [{ value: lo, rgba: [0, 0, 0, 1] }, { value: hi, rgba: [1, 1, 1, 1] }],
    scalarOpacity: ts.map((t) => ({ value: at(t), opacity: Math.min(CAP, ((t - FOOT) / 0.58) ** 2) * k }))
  };
}
var hue = (i) => {
  const h2 = i * 0.61803398875 % 1, f = (n) => {
    const t = (n + h2 * 6) % 6;
    return 0.9 - 0.7 * Math.max(0, Math.min(t, 4 - t, 1));
  };
  return [f(5), f(3), f(1)];
};
function segmentsOf(seg) {
  const counts = new Uint32Array(256);
  const lab = seg.lab;
  for (let i = 0; i < lab.length; i++) counts[lab[i]]++;
  const total = lab.length || 1;
  const out = [];
  for (const [num2, r, g, b] of seg.colors) {
    if (num2 <= 0 || num2 > 255) continue;
    const n = counts[num2];
    const color = r === 0 && g === 0 && b === 0 ? hue(out.length) : [r, g, b];
    const opacity = n > total * 0.98 ? 0 : n > total * 0.5 ? 0.35 : 1;
    out.push({ labelValue: num2, name: seg.names[num2] ?? `Segment ${num2}`, color, visible: opacity > 0, opacity, voxels: n });
  }
  return out;
}
function sampleRange(v) {
  let lo = Infinity, hi = -Infinity;
  const stride = Math.max(1, Math.floor(v.length / 2e5));
  for (let i = 0; i < v.length; i += stride) {
    const x = v[i];
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return [lo, hi];
}
var SceneModel = class {
  // the chunks of what is loaded now, forgotten at the next load
  constructor(live, store) {
    this.live = live;
    this.store = store;
  }
  imageId = null;
  displayId = null;
  blobs = [];
  // ---- plumbing ------------------------------------------------------------------------------
  get(id) {
    return id ? this.live.nodes.get(id) : void 0;
  }
  put(node) {
    this.live.write({ op: "put", id: node.id, node });
  }
  patch(id, path, value) {
    this.live.write({ op: "patch", id, path, value });
  }
  del(id) {
    if (id && this.live.nodes.has(id)) this.live.write({ op: "del", id });
  }
  get image() {
    return this.get(this.imageId);
  }
  get display() {
    return this.get(this.displayId);
  }
  get renderingNode() {
    return this.get(ID.rendering);
  }
  get segmentationNode() {
    return this.get(ID.segmentation);
  }
  get loaded() {
    return !!this.image;
  }
  // ---- view state: there from the start, so an interactor always has a node to write to -------
  ensureViewState() {
    if (!this.get(ID.camera)) {
      this.put({ type: "camera", id: ID.camera, name: "Camera", position: [0, 500, 0], focalPoint: [0, 0, 0], viewUp: [0, 0, 1], viewAngle: 30, source: { mrmlClass: "vtkMRMLCameraNode" }, ...LOCAL });
    }
    if (!this.get(ID.crosshair)) this.hideCrosshair();
    if (!this.get(ID.interaction)) {
      this.put({ type: "interaction", id: ID.interaction, name: "Interaction", mode: "viewTransform", leftDrag: "scroll", placeNodeId: "", markupType: "", placeModePersistence: false, source: { mrmlClass: "vtkMRMLInteractionNode" }, ...LOCAL });
    }
  }
  /** A crosshair that is on but has no position draws nothing until the first jump gives it one. */
  hideCrosshair() {
    this.put({ type: "crosshair", id: ID.crosshair, name: "Crosshair", mode: 1, thickness: 1, source: { mrmlClass: "vtkMRMLCrosshairNode" }, ...LOCAL });
  }
  showCrosshair(ras2) {
    this.patch(ID.crosshair, "#/crosshairRAS", [...ras2]);
  }
  get tool() {
    const n = this.get(ID.interaction);
    if (n?.leftDrag === "zoom" || n?.leftDrag === "pan") return n.leftDrag;
    return n?.mode === "adjustWindowLevel" ? "windowLevel" : "scroll";
  }
  set tool(t) {
    this.patch(ID.interaction, "#/mode", t === "windowLevel" ? "adjustWindowLevel" : "viewTransform");
    this.patch(ID.interaction, "#/leftDrag", t === "zoom" || t === "pan" ? t : "scroll");
  }
  // ---- data ----------------------------------------------------------------------------------
  /** Replace what is loaded. The voxels are chunked and hashed first; the scene then goes from the
   *  old data to the new in one synchronous run of writes. */
  async setData(ct, seg, meta = {}) {
    const dtype = ct.vol instanceof Float32Array ? "<f4" : "<i2";
    const name = meta.name ?? "Volume";
    const built = await volumeNodes(
      { data: ct.vol, dims: ct.dims, dtype, ijkToRAS: ct.ijkToRAS, name, meta: { modality: ct.modality ?? "CT", scalarRange: sampleRange(ct.vol), info: meta.info ?? {} } },
      { name }
    );
    const segments = seg ? segmentsOf(seg) : [];
    const segZarr = seg && segments.length ? await volumeToZarr(seg.lab, ct.dims, "|u1") : null;
    const old = this.blobs;
    this.clear();
    this.store.add(built.blobs);
    if (segZarr) this.store.add(segZarr.blobs);
    this.blobs = [...built.blobs.keys(), ...segZarr ? segZarr.blobs.keys() : []];
    this.store.remove(old.filter((h2) => !this.blobs.includes(h2)));
    const win = Math.max(1e-6, ct.win), lev = ct.lev;
    for (const n of built.nodes) {
      if (n.type === "scalarVolumeDisplay") {
        n.window = win;
        n.level = lev;
        n.autoWindowLevel = false;
      }
      this.put(n);
    }
    this.imageId = built.imageId;
    this.displayId = built.displayId;
    const [lo, hi] = this.bounds;
    const state = { preset: null, shift: 0, opacity: 1 };
    this.put({ type: "transferFunction", id: ID.transferFunction, name: "Rendering transfer function", ...transferFunction({ ...state, window: win, level: lev, modality: ct.modality }), refs: {}, source: { mrmlClass: "vtkMRMLVolumePropertyNode" }, ...LOCAL });
    this.put({
      type: "markup",
      id: ID.cropBox,
      name: "Crop box",
      markupType: "roi",
      controlPoints: [],
      visible: false,
      color: [1, 0.85, 0.25, 1],
      center: [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2],
      size: [(hi[0] - lo[0]) * 0.7, (hi[1] - lo[1]) * 0.7, (hi[2] - lo[2]) * 0.7],
      refs: {},
      source: { mrmlClass: "vtkMRMLMarkupsROINode" },
      ...LOCAL
    });
    this.put({
      type: "volumeRenderingDisplay",
      id: ID.rendering,
      name: "Volume rendering",
      visible: true,
      cropEnabled: false,
      ...state,
      refs: { volume: [built.imageId], roi: [ID.cropBox], transferFunction: [ID.transferFunction] },
      source: { mrmlClass: "vtkMRMLGPURayCastVolumeRenderingDisplayNode" },
      ...LOCAL
    });
    showInSliceComposites(this.live, built.imageId, "background");
    if (segZarr) {
      this.put({
        type: "segmentation",
        id: ID.segmentation,
        name: "Segmentation",
        frame: "RAS",
        dims: [...ct.dims],
        ijkToRAS: [...ct.ijkToRAS],
        zarr: segZarr.desc,
        segments,
        visible: true,
        visible3D: true,
        opacity: 1,
        opacity3D: 1,
        fill2D: { visible: true, opacity: 0.5 },
        outline2D: { visible: false, opacity: 1 },
        refs: { source: [built.imageId] },
        source: { mrmlClass: "vtkMRMLSegmentationNode" },
        ...LOCAL
      });
    }
    this.resetCamera();
    this.hideCrosshair();
  }
  /** Remove the loaded data's nodes. View state (camera, crosshair, tool) and the composites stay. */
  clear() {
    for (const id of [ID.segmentation, ID.rendering, ID.transferFunction, ID.cropBox, this.imageId, this.displayId]) this.del(id);
    this.imageId = this.displayId = null;
  }
  // ---- the image -----------------------------------------------------------------------------
  get dims() {
    return [...this.image.dims];
  }
  get ijkToRAS() {
    return [...this.image.ijkToRAS];
  }
  get bounds() {
    const [lo, hi] = volumeAABBFromIjkToRAS(this.image.ijkToRAS, this.image.dims);
    return [[...lo], [...hi]];
  }
  get center() {
    const [lo, hi] = this.bounds;
    return [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
  }
  get radius() {
    const [lo, hi] = this.bounds;
    return Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2;
  }
  get provenance() {
    return this.image?.origin ?? {};
  }
  get modality() {
    return this.provenance.modality ?? "CT";
  }
  get range() {
    const r = this.provenance.scalarRange ?? [0, 1];
    return [r[0], r[1]];
  }
  get info() {
    return { ...this.provenance.info ?? {} };
  }
  get window() {
    return this.display?.window ?? 1;
  }
  get level() {
    return this.display?.level ?? 0;
  }
  setWindowLevel(window2, level) {
    const id = this.displayId;
    const w = Math.max(1e-6, window2);
    if (w !== this.window) this.patch(id, "#/window", w);
    if (level !== this.level) this.patch(id, "#/level", level);
    if (this.display?.autoWindowLevel) this.patch(id, "#/autoWindowLevel", false);
    this.syncTransferFunction();
  }
  // ---- its 3D rendering ----------------------------------------------------------------------
  get rendering() {
    const n = this.renderingNode, roi = this.get(ID.cropBox);
    return {
      opacity: n?.opacity ?? 1,
      preset: n?.preset ?? null,
      shift: n?.shift ?? 0,
      crop: !!n?.cropEnabled,
      cropBox: !!roi && roi.visible !== false
    };
  }
  setRendering(change) {
    const now = this.rendering;
    if (change.preset !== void 0 && change.preset !== now.preset) this.patch(ID.rendering, "#/preset", change.preset);
    if (change.shift !== void 0 && change.shift !== now.shift) this.patch(ID.rendering, "#/shift", change.shift);
    if (change.opacity !== void 0 && change.opacity !== now.opacity) {
      this.patch(ID.rendering, "#/opacity", change.opacity);
      if (change.opacity > 0 !== !!this.renderingNode?.visible) this.patch(ID.rendering, "#/visible", change.opacity > 0);
    }
    if (change.crop !== void 0 && change.crop !== now.crop) this.patch(ID.rendering, "#/cropEnabled", change.crop);
    if (change.cropBox !== void 0 && change.cropBox !== now.cropBox) this.patch(ID.cropBox, "#/visible", change.cropBox);
    this.syncTransferFunction();
  }
  /** Rewrite the transferFunction node if what it is derived from has moved. */
  syncTransferFunction() {
    const tf = this.get(ID.transferFunction);
    if (!tf || !this.renderingNode) return;
    const r = this.rendering;
    const want = transferFunction({ preset: r.preset, shift: r.shift, opacity: r.opacity, window: this.window, level: this.level, modality: this.modality });
    if (JSON.stringify(want.colorStops) === JSON.stringify(tf.colorStops) && JSON.stringify(want.scalarOpacity) === JSON.stringify(tf.scalarOpacity)) return;
    this.put({ ...tf, ...want });
  }
  // ---- the segmentation ----------------------------------------------------------------------
  get segments() {
    return this.segmentationNode?.segments ?? [];
  }
  /** Set the opacity (and with it the visibility) of some segments in one write. */
  setSegmentOpacities(entries) {
    if (!this.segmentationNode) return;
    const want = new Map(entries);
    let changed = false;
    const next = this.segments.map((s) => {
      const o = want.get(s.labelValue);
      if (o === void 0 || o === s.opacity && o > 0 === s.visible) return s;
      changed = true;
      return { ...s, opacity: clamp01(o), visible: o > 0 };
    });
    if (changed) this.patch(ID.segmentation, "#/segments", next);
  }
  get segmentation() {
    const n = this.segmentationNode;
    const fill = n?.fill2D, line = n?.outline2D;
    return { opacity: n ? n.opacity3D ?? 1 : 1, fill: n ? fill?.opacity ?? 0.5 : 0, outline: !!n && line?.visible === true && fill?.visible === false };
  }
  setSegmentation(change) {
    const n = this.segmentationNode;
    if (!n) return;
    const now = this.segmentation;
    if (change.opacity !== void 0 && change.opacity !== now.opacity) this.patch(ID.segmentation, "#/opacity3D", change.opacity);
    if (change.fill !== void 0 && change.fill !== now.fill) this.patch(ID.segmentation, "#/fill2D/opacity", change.fill);
    if (change.outline !== void 0 && change.outline !== now.outline) {
      this.patch(ID.segmentation, "#/fill2D/visible", !change.outline);
      this.patch(ID.segmentation, "#/outline2D/visible", change.outline);
    }
  }
  // ---- camera and focus ----------------------------------------------------------------------
  get camera() {
    const n = this.get(ID.camera);
    return {
      position: [...n?.position ?? [0, 500, 0]],
      focalPoint: [...n?.focalPoint ?? [0, 0, 0]],
      viewUp: [...n?.viewUp ?? [0, 0, 1]],
      viewAngle: n?.viewAngle ?? 30
    };
  }
  setCamera(change) {
    const now = this.camera;
    for (const k of ["position", "focalPoint", "viewUp"]) if (change[k] && change[k].some((x, i) => x !== now[k][i])) this.patch(ID.camera, "#/" + k, [...change[k]]);
    if (change.viewAngle !== void 0 && change.viewAngle !== now.viewAngle) this.patch(ID.camera, "#/viewAngle", change.viewAngle);
  }
  /** Look at the whole image from the front (anterior), up = superior: Slicer's default direction,
   *  at a distance that frames the volume. */
  resetCamera() {
    if (!this.image) return;
    const c = this.center, r = this.radius;
    this.setCamera({ position: [c[0], c[1] + r * 2.6, c[2]], focalPoint: c, viewUp: [0, 0, 1], viewAngle: 30 });
  }
  /** The point the slice views pass through: each slice view node gives the coordinate along its
   *  normal; an axis no view covers comes from the crosshair, else the image centre. */
  get focus() {
    const p = this.image ? this.center : [0, 0, 0];
    const ch = this.get(ID.crosshair)?.crosshairRAS;
    if (Array.isArray(ch)) {
      p[0] = ch[0];
      p[1] = ch[1];
      p[2] = ch[2];
    }
    for (const n of this.live.nodes.values()) {
      const m = n.sliceToRAS;
      if (n.type !== "view" || n.kind !== "slice" || !m || m.length < 16) continue;
      const nrm = [m[2], m[6], m[10]], len = Math.hypot(nrm[0], nrm[1], nrm[2]) || 1;
      const along = (m[3] * nrm[0] + m[7] * nrm[1] + m[11] * nrm[2]) / len;
      for (let a = 0; a < 3; a++) if (Math.abs(nrm[a] / len) > 0.999) p[a] = along / (nrm[a] / len);
    }
    return p;
  }
};

// api/sl.ts
var KINDS = ["axial", "coronal", "sagittal", "3d"];
var TOOLS = ["scroll", "windowLevel", "zoom", "pan"];
var EVENTS = ["load", "progress", "change", "scene"];
var CELL = { axial: "Red", coronal: "Green", sagittal: "Yellow", "3d": "1" };
var LABEL = {
  axial: ["AXIAL", "#f05a5a"],
  coronal: ["CORONAL", "#5ad07a"],
  sagittal: ["SAGITTAL", "#e8c85a"],
  "3d": ["3D", "#9fe9ff"]
};
var DEFAULT_MANIFEST = "https://pieper.github.io/live/legacy/segroulette.json";
var WHAT = {
  view: ["focus"],
  crosshair: ["focus"],
  scalarVolumeDisplay: ["windowLevel"],
  camera: ["camera"],
  segmentation: ["segments"],
  volumeRenderingDisplay: ["rendering"],
  markup: ["rendering"],
  interaction: ["tool"]
};
var CSS2 = `
.sl-view { position: relative; min-width: 0; min-height: 0; overflow: hidden; background: #000; }
.sl-view > .sl-label { position: absolute; z-index: 1; top: 6px; left: 8px; font: 700 11px system-ui, sans-serif; letter-spacing: .3px; pointer-events: none; opacity: .9; }
.sl-has-max > .sl-view:not(.sl-max) { display: none !important; }
.sl-has-max > .sl-view.sl-max { grid-area: 1 / 1 / -1 / -1 !important; }
`;
function createSl() {
  let gpu = null;
  let lv = null;
  let model = null;
  let shown = false;
  let data = null;
  let origin = null;
  const views = [];
  let cards = null;
  let cardTime = 0;
  let pendingTool = "scroll";
  let segHandles = [];
  let manifest = null;
  let loadSeq = 0;
  const listeners2 = /* @__PURE__ */ new Map();
  const emit = (event, detail) => {
    for (const fn of listeners2.get(event) ?? []) {
      try {
        fn(detail);
      } catch (e) {
        console.error(`sl: a "${event}" listener threw`, e);
      }
    }
  };
  let applyingRemote = false;
  const changed = (what) => emit("change", { what, remote: applyingRemote });
  const read = {
    focus: () => JSON.stringify(model.focus),
    windowLevel: () => `${model.window}|${model.level}`,
    camera: () => JSON.stringify(model.camera),
    segments: () => JSON.stringify([model.segmentation, model.segments.map((s) => [s.labelValue, s.opacity, s.visible])]),
    rendering: () => JSON.stringify(model.rendering),
    tool: () => model.tool
  };
  const last = {};
  let quiet = 0;
  const remember = () => {
    for (const k of Object.keys(read)) last[k] = read[k]();
  };
  const onFeed = (c) => {
    if (quiet || !model || c.kind !== "upsert") return;
    for (const what of WHAT[c.type ?? ""] ?? []) {
      if (what !== "tool" && !shown) continue;
      const now = read[what]();
      if (now !== last[what]) {
        last[what] = now;
        changed(what);
      }
    }
  };
  const gpuReady = (async () => {
    const nav = navigator;
    if (!nav.gpu) throw new SlError("WebGPU is not available in this browser. Chrome or Edge 113+, or Safari 18+, will work.");
    gpu = await initDevice();
    const holder = document.createElement("div");
    lv = mountLiveViews(gpu, holder, {
      httpBase: "http://sl.invalid/mrson/",
      wsUrl: "ws://sl.invalid/",
      connect: false,
      chrome: false,
      releaseOnRemove: true,
      sliceFit: "contain",
      roiHandles: true,
      onToggleMaximize: (cell) => {
        const v = views.find((x) => x.cell === cell);
        if (v) v.handle.maximized = !v.handle.maximized;
      },
      on3dFrame: drawCards
    });
    model = new SceneModel(lv.live, new LocalBlobStore());
    model.ensureViewState();
    model.tool = pendingTool;
    remember();
    lv.live.subscribe(onFeed);
    for (const v of views) host2(v);
  })();
  gpuReady.catch(() => {
  });
  function host2(v) {
    if (!lv || v.canvas) return;
    const cell = lv.hostCell(v.cell, v.kind === "3d" ? "3d" : "slice", v.el);
    cell.overlay.classList.add("sl-overlay");
    v.canvas = cell.canvas;
    if (v.kind === "3d" && v.opts.segmentLabels) setupCards(v);
    if (shown) refit();
  }
  function setupCards(v) {
    const three = lv.three;
    const font = buildFontAtlas({ sizePx: 44, spread: 6, fontFamily: 'Helvetica, "Helvetica Neue", Arial, sans-serif' });
    cards = mountSegmentCards(gpu, three.format, font, three.canvas, three.camera, {
      apply: (id, action) => {
        if (action === "reset") segmentation.showAll();
        else if (action === "hide") segmentation.segment(id).visible = false;
        else segmentation.isolate(id, 0.4);
      },
      redraw: () => three.redraw(),
      maxCards: 12,
      // Keep cards off the view's corner label (device pixels, relative to the canvas).
      reserved: () => {
        const lab = v.el.querySelector(".sl-label"), cr = three.canvas.getBoundingClientRect();
        if (!lab || !cr.width) return [];
        const r = lab.getBoundingClientRect(), k = three.canvas.width / cr.width, pad = 6;
        return [{ x: (r.left - cr.left) * k - pad, y: (r.top - cr.top) * k - pad, w: r.width * k + 2 * pad, h: r.height * k + 2 * pad }];
      },
      segVisible: (id) => {
        const s = model?.segments.find((x) => x.labelValue === id);
        return !!s && s.visible && s.opacity > 0;
      }
    });
    if (shown && data) cards.setScene(data.ct, data.seg ?? null, cardSegments());
  }
  function drawCards() {
    const now = performance.now(), dt = (now - cardTime) / 1e3;
    cardTime = now;
    if (!cards || !lv) return;
    const three = lv.three, dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    if (cards.draw(three.context.getCurrentTexture().createView({ format: three.format }), three.canvas.width, three.canvas.height, dpr, dt)) three.redraw();
  }
  const cardSegments = () => model.segments.map((s) => ({ num: s.labelValue, name: s.name, color: s.color, voxels: s.voxels }));
  const size = (v) => ({ w: v.canvas?.clientWidth ?? 0, h: v.canvas?.clientHeight ?? 0 });
  const toScreen = (v, p) => {
    const { w, h: h2 } = size(v);
    if (!lv || !shown || !w || !h2) return null;
    if (v.kind === "3d") {
      const s2 = lv.three.camera.worldToDisplay(p, w, h2);
      return s2.depth > 0 ? { x: s2.x, y: s2.y } : null;
    }
    const s = lv.rasToCell(v.cell, p);
    return s ? { x: s.u * w, y: s.v * h2 } : null;
  };
  const view = (el, kindArg, optsArg) => {
    if (!(el instanceof HTMLElement)) throw new SlError("sl.view(el, kind): el must be an element of the page, e.g. document.getElementById(...).");
    const kind = oneOf(kindArg, KINDS, "A view's kind");
    const opts = options(optsArg, ["label", "segmentLabels"], "sl.view options");
    if (views.some((v) => v.el === el)) throw new SlError("That element already holds a view.");
    if (kind === "3d" && views.some((v) => v.kind === "3d")) throw new SlError("This page already has a 3D view; only one is supported.");
    if (views.some((v) => v.kind === kind)) {
      throw new SlError(`This page already has ${kind === "axial" ? "an" : "a"} ${kind} view. A second view of one kind is not yet supported on LiveScene: each kind is one cell of the scene's layout (${KINDS.map((k) => `${k} = ${CELL[k]}`).join(", ")}).`);
    }
    if (!document.getElementById("sl-style")) {
      const st = document.createElement("style");
      st.id = "sl-style";
      st.textContent = CSS2;
      document.head.prepend(st);
    }
    el.classList.add("sl-view");
    el.dataset.slView = kind;
    if (opts.label !== false) {
      const lab = el.appendChild(document.createElement("span"));
      lab.className = "sl-label";
      lab.textContent = opts.label ?? LABEL[kind][0];
      lab.style.color = LABEL[kind][1];
    }
    const rec = { el, kind, cell: CELL[kind], canvas: null, opts, handle: null };
    rec.handle = sealed({
      el,
      kind,
      get maximized() {
        return el.classList.contains("sl-max");
      },
      set maximized(on) {
        const parent = el.parentElement;
        for (const x of views) if (x.el.parentElement === parent) x.el.classList.toggle("sl-max", !!on && x === rec);
        parent?.classList.toggle("sl-has-max", !!on);
      },
      toScreen: (p) => toScreen(rec, ras(p, "view.toScreen(ras)")),
      toRAS: (x, y) => {
        if (kind === "3d") throw new SlError("view.toRAS works on slice views; a 3D view has no single point under the cursor.");
        need("view.toRAS");
        const { w, h: h2 } = size(rec);
        const p = lv.cellToRas(rec.cell, num(x, "x") / (w || 1), num(y, "y") / (h2 || 1));
        if (!p) throw new SlError("view.toRAS: this view is not showing the image yet.");
        return p;
      }
    }, "A view");
    views.push(rec);
    host2(rec);
    return rec.handle;
  };
  const nothingLoaded = (what) => new SlError(`${what} needs data: nothing is loaded yet. Use "await sl.load(...)" first.`);
  const need = (what) => {
    if (!model || !shown) throw nothingLoaded(what);
    return model;
  };
  const toEntry = (s) => {
    const o = options(s, ["series", "bucket", "segmentation", "segmentationBucket", "modality", "collection", "study", "description"], "An idc source");
    if (typeof o.series !== "string" || !o.series) throw new SlError('An idc source needs "series": the crdc series uuid of the images.');
    return {
      c: o.series,
      cb: o.bucket ?? "idc-open-data",
      s: o.segmentation,
      sb: o.segmentation ? o.segmentationBucket ?? "idc-open-data" : void 0,
      m: (o.modality ?? "CT").toUpperCase(),
      col: o.collection ?? "IDC",
      st: o.study,
      sd: o.description
    };
  };
  const fromEntry = (e) => {
    const s = { series: e.c };
    if (e.cb) s.bucket = e.cb;
    if (e.s) s.segmentation = e.s;
    if (e.sb) s.segmentationBucket = e.sb;
    if (e.m) s.modality = e.m;
    if (e.col) s.collection = e.col;
    if (e.st) s.study = e.st;
    if (e.sd) s.description = e.sd;
    return s;
  };
  const refit = () => {
    const m = model;
    const [lo, hi] = m.bounds;
    lv.fitVolume(lo, hi, m.ijkToRAS);
  };
  const drawn = async (hasSeg) => {
    const want = views.filter((v) => v.kind !== "3d").map((v) => v.cell), has3d = views.some((v) => v.kind === "3d");
    const end = performance.now() + 3e4;
    for (; ; ) {
      const s = lv.shown();
      if (want.every((c) => s.backgrounds.includes(c)) && (!has3d || s.volume3d) && (!hasSeg || s.segmentation)) break;
      if (performance.now() > end) {
        console.warn("sl: the views were not all drawn 30 s after the load", s);
        break;
      }
      await new Promise((r) => setTimeout(r, 50));
    }
    await nextPaint();
  };
  async function loadFrom(source, onProgress, carried) {
    if (!source || typeof source !== "object") throw new SlError("sl.load(source): source must be { idc: {...} }, { random: true } or { volume: {...} }.");
    const kinds = ["idc", "random", "volume"].filter((k) => k in source);
    if (kinds.length !== 1) {
      throw new SlError(`sl.load(source): source must have exactly one of "idc", "random" or "volume"; this one has ${kinds.length ? kinds.join(" and ") : "none (" + Object.keys(source).join(", ") + ")"}.`);
    }
    await gpuReady;
    const seq2 = ++loadSeq;
    const progress = (p) => {
      if (seq2 === loadSeq) {
        emit("progress", p);
        onProgress?.(p);
      }
    };
    emit("progress", { msg: "starting\u2026", frac: 0, start: true });
    const handlers = {
      onProgress: progress,
      onSliceCount: (n2) => emit("progress", { sliceCount: n2 }),
      onThumb: (n2, w, h2, rgba) => emit("progress", { thumb: { n: n2, w, h: h2, rgba } })
    };
    let res, from, meta = {};
    try {
      if ("volume" in source) {
        const v = source.volume;
        if (!v?.vol || !v.dims || !v.ijkToRAS) throw new SlError("A volume source needs vol (Int16Array or Float32Array), dims [nx, ny, nz] and ijkToRAS (row-major 4x4).");
        res = { ct: v, seg: source.segmentation };
        from = carried?.origin ?? null;
        meta = carried?.info ?? {};
      } else {
        let entry;
        if ("random" in source) {
          const o = options(source, ["random", "collection", "manifest"], "A random source");
          manifest ??= await loadManifest(o.manifest ?? DEFAULT_MANIFEST);
          const pool = o.collection ? manifest.rows.filter((e) => e.col === o.collection) : manifest.rows;
          if (!pool.length) {
            const cols = [...new Set(manifest.rows.map((e) => e.col))].sort();
            throw new SlError(`No series in collection "${o.collection}". Collections: ${cols.join(", ")}.`);
          }
          entry = pickRandom({ rows: pool });
        } else entry = toEntry(source.idc);
        res = await loadSeries(entry, handlers);
        from = { idc: fromEntry(entry) };
        meta = { collection: entry.col ?? "", modality: entry.m ?? "", description: entry.sd ?? "", licence: entry.lic ?? "", study: entry.st ?? "" };
      }
    } catch (e) {
      emit("progress", { msg: "load failed: " + (e?.message ?? e), failed: true });
      throw e;
    }
    if (seq2 !== loadSeq) return;
    const n = res.seg ? res.seg.colors.filter(([id]) => id !== 0).length : 0;
    progress({ msg: n ? `building the scene \xB7 ${n} segment${n === 1 ? "" : "s"}\u2026` : "building the scene\u2026", frac: 0.96 });
    await nextPaint();
    if (res.seg?.extra?.length) console.warn(`sl: this segmentation has overlapping segments (${res.seg.extra.length + 1} label layers); only the first layer is shown on LiveScene for now.`);
    const m = model;
    quiet++;
    try {
      await m.setData(res.ct, res.seg, { name: [meta.collection, meta.modality].filter(Boolean).join(" ") || "Volume", info: meta });
      if (seq2 !== loadSeq) return;
      data = { ct: res.ct, seg: res.seg };
      origin = from;
      shown = true;
      refit();
      segHandles = m.segments.map((s) => makeSegment(s.labelValue));
      cards?.setScene(res.ct, res.seg ?? null, cardSegments());
      progress({ msg: "drawing\u2026", frac: 0.98 });
      await drawn(m.segments.length > 0);
    } finally {
      quiet--;
    }
    if (seq2 !== loadSeq) return;
    remember();
    emit("progress", { msg: "", frac: 1, done: true });
    emit("load", { volume, segmentation });
    changed("load");
  }
  const WL_NAMES = CT_WL_PRESETS.map((p) => p.name);
  const VR_NAMES = CT_VR_PRESETS.map((p) => p.name);
  const rendering = sealed({
    get opacity() {
      return need("sl.volume.rendering").rendering.opacity;
    },
    set opacity(o) {
      need("sl.volume.rendering").setRendering({ opacity: num(o, "rendering.opacity", 0, 1) });
    },
    get preset() {
      return need("sl.volume.rendering").rendering.preset;
    },
    set preset(name) {
      const m = need("sl.volume.rendering");
      if (name !== null) name = VR_NAMES.find((n) => n.toLowerCase() === String(name).toLowerCase()) ?? oneOf(name, VR_NAMES, "rendering.preset");
      m.setRendering({ preset: name });
    },
    get shift() {
      return need("sl.volume.rendering").rendering.shift;
    },
    set shift(x) {
      need("sl.volume.rendering").setRendering({ shift: num(x, "rendering.shift") });
    },
    get crop() {
      return need("sl.volume.rendering").rendering.crop;
    },
    set crop(on) {
      need("sl.volume.rendering").setRendering({ crop: !!on });
    },
    get cropBox() {
      return need("sl.volume.rendering").rendering.cropBox;
    },
    set cropBox(on) {
      need("sl.volume.rendering").setRendering({ cropBox: !!on });
    }
  }, "sl.volume.rendering");
  const volume = sealed({
    get window() {
      return need("sl.volume").window;
    },
    set window(w) {
      const m = need("sl.volume");
      m.setWindowLevel(num(w, "volume.window", 0), m.level);
    },
    get level() {
      return need("sl.volume").level;
    },
    set level(l) {
      const m = need("sl.volume");
      m.setWindowLevel(m.window, num(l, "volume.level"));
    },
    applyPreset(name) {
      const low = String(name).toLowerCase();
      const hit = CT_WL_PRESETS.find((p) => p.name.toLowerCase() === low || p.name.toLowerCase() === "ct " + low);
      if (!hit) {
        oneOf(name, WL_NAMES, "A window/level preset");
        return;
      }
      need("Window/level").setWindowLevel(hit.window, hit.level);
    },
    get range() {
      return need("sl.volume").range;
    },
    get dims() {
      return need("sl.volume").dims;
    },
    get modality() {
      return need("sl.volume").modality;
    },
    get bounds() {
      const [min, max] = need("sl.volume").bounds;
      return { min, max };
    },
    get info() {
      return need("sl.volume").info;
    },
    rendering
  }, "sl.volume");
  const makeSegment = (id) => {
    const s = () => need("A segment").segments.find((x) => x.labelValue === id);
    return sealed({
      id,
      get name() {
        return s().name;
      },
      get color() {
        return [...s().color];
      },
      get voxels() {
        return s().voxels;
      },
      get opacity() {
        return s().opacity;
      },
      set opacity(o) {
        need("A segment").setSegmentOpacities([[id, num(o, "segment.opacity", 0, 1)]]);
      },
      get visible() {
        const x = s();
        return x.visible && x.opacity > 0;
      },
      set visible(on) {
        need("A segment").setSegmentOpacities([[id, on ? 1 : 0]]);
      }
    }, `Segment ${id}`);
  };
  const segmentation = sealed({
    get segments() {
      return segHandles;
    },
    get opacity() {
      return model && shown ? model.segmentation.opacity : 1;
    },
    set opacity(o) {
      need("sl.segmentation").setSegmentation({ opacity: num(o, "segmentation.opacity", 0, 1) });
    },
    get fill() {
      return model && shown ? model.segmentation.fill : 0;
    },
    set fill(o) {
      need("sl.segmentation").setSegmentation({ fill: num(o, "segmentation.fill", 0, 1) });
    },
    get outline() {
      return model && shown ? model.segmentation.outline : false;
    },
    set outline(on) {
      need("sl.segmentation").setSegmentation({ outline: !!on });
    },
    isolate(id, others = 0) {
      segmentation.segment(id);
      num(others, "isolate(id, others)", 0, 1);
      need("sl.segmentation").setSegmentOpacities(segHandles.map((s) => [s.id, s.id === id ? 1 : others]));
    },
    showAll() {
      need("sl.segmentation").setSegmentOpacities(segHandles.map((s) => [s.id, 1]));
    },
    segment(id) {
      const hit = segHandles.find((s) => s.id === id);
      if (!hit) throw new SlError(`There is no segment ${JSON.stringify(id)}. Segment ids: ${segHandles.map((s) => `${s.id} (${s.name})`).join(", ") || "none loaded"}.`);
      return hit;
    }
  }, "sl.segmentation");
  const scene0 = () => {
    if (!model) throw new SlError('sl.camera is not ready: the GPU is still starting. Use it after "await sl.load(...)".');
    return model;
  };
  const cam = sealed({
    get position() {
      return scene0().camera.position;
    },
    set position(p) {
      scene0().setCamera({ position: ras(p, "camera.position") });
    },
    get focalPoint() {
      return scene0().camera.focalPoint;
    },
    set focalPoint(p) {
      scene0().setCamera({ focalPoint: ras(p, "camera.focalPoint") });
    },
    get viewUp() {
      return scene0().camera.viewUp;
    },
    set viewUp(p) {
      scene0().setCamera({ viewUp: ras(p, "camera.viewUp") });
    },
    get viewAngle() {
      return scene0().camera.viewAngle;
    },
    set viewAngle(a) {
      scene0().setCamera({ viewAngle: num(a, "camera.viewAngle", 1, 179) });
    }
  }, "sl.camera");
  const toJSON = () => {
    const m = need("sl.scene.toJSON");
    const g = m.segmentation;
    return {
      format: "slicerlive-scene/0",
      source: origin,
      volume: { window: m.window, level: m.level, rendering: m.rendering },
      segmentation: {
        opacity: g.opacity,
        fill: g.fill,
        outline: g.outline,
        segments: m.segments.map((s) => ({ id: s.labelValue, name: s.name, color: [...s.color], opacity: s.visible ? s.opacity : 0 }))
      },
      focus: m.focus,
      camera: m.camera
    };
  };
  const checkDoc = (doc, what) => {
    if (!doc || doc.format !== "slicerlive-scene/0") throw new SlError(`${what}: not a scene document (its "format" must be "slicerlive-scene/0"). Make one with sl.scene.toJSON().`);
  };
  const apply = (doc) => {
    checkDoc(doc, "sl.scene.apply(doc)");
    const m = need("sl.scene.apply");
    const v = doc.volume, r = v?.rendering;
    if (v) m.setWindowLevel(v.window, v.level);
    if (r) m.setRendering({ preset: r.preset, opacity: r.opacity, shift: r.shift, crop: r.crop, cropBox: r.cropBox });
    const g = doc.segmentation;
    if (g && m.segments.length) {
      m.setSegmentation({ opacity: g.opacity, fill: g.fill, outline: g.outline });
      m.setSegmentOpacities(g.segments.map((x) => [x.id, x.opacity]));
    }
    if (doc.camera) m.setCamera(doc.camera);
    if (doc.focus && JSON.stringify(doc.focus) !== JSON.stringify(m.focus)) lv.jumpTo([...doc.focus]);
  };
  let channel = null, channelName = null;
  let stateQueued = false;
  const sameImages = (doc) => shown && JSON.stringify(doc.source) === JSON.stringify(origin) && doc.segmentation.segments.length === segHandles.length;
  const share = (name = "slicerlive") => {
    if (channelName === name) return;
    channel?.close();
    channelName = String(name);
    channel = new BroadcastChannel("sl-scene:" + channelName);
    channel.onmessage = async (ev) => {
      const msg = ev.data;
      try {
        if (msg.type === "state") {
          if (!sameImages(msg.doc)) return;
          applyingRemote = true;
          try {
            apply(msg.doc);
          } finally {
            applyingRemote = false;
          }
        } else if (msg.type === "scene") {
          applyingRemote = true;
          try {
            if (msg.data) await loadFrom({ volume: msg.data.ct, segmentation: msg.data.seg }, void 0, { origin: msg.doc.source, info: msg.info ?? {} });
            else if (msg.doc.source) await loadFrom(msg.doc.source, void 0);
            apply(msg.doc);
          } finally {
            applyingRemote = false;
          }
          emit("scene", { doc: msg.doc });
        }
      } catch (e) {
        console.error("sl: could not take a shared scene", e);
      }
    };
  };
  listeners2.set("change", /* @__PURE__ */ new Set([(d) => {
    if (!channel || d.remote || stateQueued || !shown) return;
    stateQueued = true;
    requestAnimationFrame(() => {
      stateQueued = false;
      if (channel && shown) channel.postMessage({ type: "state", doc: toJSON() });
    });
  }]));
  const scene = sealed({
    toJSON,
    async load(doc) {
      checkDoc(doc, "sl.scene.load(doc)");
      if (!doc.source) throw new SlError("sl.scene.load(doc): this document has no source to load from (its images were given as arrays). Use sl.scene.push() to hand it to another page, or sl.scene.apply(doc) on a page that already has the images.");
      await loadFrom(doc.source, void 0);
      apply(doc);
    },
    apply,
    share,
    push() {
      const m = need("sl.scene.push");
      if (!channel) share();
      channel.postMessage({ type: "scene", doc: toJSON(), data, info: m.info });
    },
    get sharing() {
      return channelName;
    }
  }, "sl.scene");
  const api = {
    view,
    get views() {
      return views.map((v) => v.handle);
    },
    async load(source, optsArg) {
      const o = options(optsArg, ["onProgress"], "sl.load options");
      await loadFrom(source, o.onProgress);
    },
    get loaded() {
      return shown;
    },
    get volume() {
      need("sl.volume");
      return volume;
    },
    get segmentation() {
      return segmentation;
    },
    get focus() {
      return model && shown ? model.focus : [0, 0, 0];
    },
    set focus(p) {
      api.jumpTo(p);
    },
    jumpTo(p) {
      const q = ras(p, "sl.jumpTo(ras)");
      need("sl.jumpTo");
      lv.jumpTo(q);
    },
    get tool() {
      return model ? model.tool : pendingTool;
    },
    set tool(t) {
      pendingTool = oneOf(t, TOOLS, "sl.tool");
      if (model) model.tool = pendingTool;
      else changed("tool");
    },
    reset() {
      const m = need("sl.reset");
      refit();
      m.resetCamera();
      m.hideCrosshair();
    },
    get camera() {
      return cam;
    },
    set camera(c) {
      const o = options(c, ["position", "focalPoint", "viewUp", "viewAngle"], "sl.camera");
      scene0().setCamera({
        position: o.position && ras(o.position, "camera.position"),
        focalPoint: o.focalPoint && ras(o.focalPoint, "camera.focalPoint"),
        viewUp: o.viewUp && ras(o.viewUp, "camera.viewUp"),
        viewAngle: o.viewAngle === void 0 ? void 0 : num(o.viewAngle, "camera.viewAngle", 1, 179)
      });
    },
    segmentList: (el) => mountSegmentList(api, el),
    windowLevel: (el, o) => mountWindowLevel(api, el, o),
    layers: (el) => mountLayers(api, el),
    progress: (el) => mountProgress(api, el),
    on(event, fn) {
      oneOf(event, EVENTS, "An event name");
      if (typeof fn !== "function") throw new SlError("sl.on(event, fn): fn must be a function.");
      if (!listeners2.has(event)) listeners2.set(event, /* @__PURE__ */ new Set());
      listeners2.get(event).add(fn);
      return () => {
        listeners2.get(event).delete(fn);
      };
    },
    scene,
    state() {
      const tool = api.tool;
      if (!model || !shown) return { loaded: false, views: views.map((v) => v.kind), tool };
      const doc = toJSON();
      return {
        loaded: true,
        views: views.map((v) => ({ kind: v.kind, maximized: v.handle.maximized, size: [size(v).w, size(v).h] })),
        tool,
        volume: { ...doc.volume, modality: volume.modality, dims: volume.dims, range: volume.range, bounds: volume.bounds, info: volume.info },
        segmentation: doc.segmentation,
        focus: doc.focus,
        camera: doc.camera,
        source: doc.source,
        sharing: channelName,
        nodes: [...model.live.nodes.values()].map((n) => `${n.type}:${n.id}`)
      };
    },
    presets: Object.freeze({ windowLevel: WL_NAMES, rendering: VR_NAMES }),
    get gpu() {
      return gpu;
    },
    lib: Object.freeze({
      get live() {
        return lv?.live ?? null;
      },
      // the LiveScene: nodes, write(op), subscribe()
      get views() {
        return lv;
      },
      // mountLiveViews: the cells and their interactors
      get model() {
        return model;
      },
      // which nodes sl keeps (api/model.ts)
      ids: ID,
      redraw: () => lv?.resize(),
      ready: gpuReady,
      CT_VR_PRESETS,
      CT_WL_PRESETS
    })
  };
  return sealed(api, "sl");
}
var sl = createSl();
globalThis.sl = sl;
export {
  SlError,
  sl
};
//# sourceMappingURL=slicerlive.js.map
