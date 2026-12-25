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
function perspectiveZOTile(fovy, viewW, viewH, x, y, w, h, near, far) {
  const t = near * Math.tan(fovy / 2), b = -t;
  const r = t * (viewW / viewH), l = -r;
  const l2 = l + (r - l) * x / viewW, r2 = l + (r - l) * (x + w) / viewW;
  const t2 = t - (t - b) * y / viewH, b2 = t - (t - b) * (y + h) / viewH;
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
  meshTargets(w, h) {
    const key = w + "x" + h;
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
        h,
        col: this.dev.createTexture({ size: [w, h], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
        depth: this.dev.createTexture({ size: [w, h], format: "r32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }),
        z: this.dev.createTexture({ size: [w, h], format: "depth24plus", usage: GPUTextureUsage.RENDER_ATTACHMENT })
      };
      this.meshTargetsBySize.set(key, t);
    }
    if (!t.bind) t.bind = this.dev.createBindGroup({ layout: this.pipeline.getBindGroupLayout(1), entries: [{ binding: 0, resource: t.col.createView() }, { binding: 1, resource: t.depth.createView() }] });
    return t;
  }
  /** Rasterise the meshes for this frame's trace size; returns the bind group the trace pass needs. */
  meshPass(enc, w, h) {
    const t = this.meshTargets(w, h);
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
  static halton(i, base2) {
    let f = 1, r = 0;
    while (i > 0) {
      f /= base2;
      r += f * (i % base2);
      i = Math.floor(i / base2);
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

// render/vtk-camera.ts
var sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
var scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
var cross = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]
];
var dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
var norm = (a) => Math.hypot(a[0], a[1], a[2]);
var normalize = (a) => {
  const n = norm(a) || 1;
  return [a[0] / n, a[1] / n, a[2] / n];
};
function rotateAboutAxis(v, axis, deg) {
  const k = normalize(axis);
  const t = deg * Math.PI / 180;
  const c = Math.cos(t), s = Math.sin(t);
  const kv = cross(k, v);
  const kd = dot(k, v);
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
    return norm(sub(this.focalPoint, this.position));
  }
  /** normalize(focalPoint - position) — vtkCamera::DirectionOfProjection. */
  get directionOfProjection() {
    return normalize(sub(this.focalPoint, this.position));
  }
  /** Rows of the view transform, per vtkTransform::SetupCamera. */
  basis(viewUp = this.viewUp) {
    const back = normalize(sub(this.position, this.focalPoint));
    const right = normalize(cross(viewUp, back));
    const up = cross(back, right);
    return { right, up, back };
  }
  /** vtkCamera::Azimuth — rotate position about viewUp through the focal point. */
  azimuth(deg) {
    const rel = sub(this.position, this.focalPoint);
    this.position = add(this.focalPoint, rotateAboutAxis(rel, this.viewUp, deg));
  }
  /** vtkCamera::Elevation — rotate position about -right through the focal point.
   *  Returns the rotated view-up VTK uses internally (see class comment); callers that
   *  mirror Slicer follow with orthogonalizeViewUp(rotatedUp). */
  elevation(deg) {
    const axis = scale(this.basis().right, -1);
    const rotatedUp = rotateAboutAxis(this.viewUp, axis, deg);
    const rel = sub(this.position, this.focalPoint);
    this.position = add(this.focalPoint, rotateAboutAxis(rel, axis, deg));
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
    this.position = sub(this.focalPoint, scale(dop, d));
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
  worldToDisplay(p, w, h) {
    const { right, up } = this.basis();
    const dop = this.directionOfProjection;
    const rel = sub(p, this.position);
    const depth = dot(rel, dop);
    const halfH = Math.max(1e-6, depth) * Math.tan(this.viewAngle * Math.PI / 360);
    const aspect = w / h;
    const ndcx = dot(rel, right) / (halfH * aspect);
    const ndcy = dot(rel, up) / halfH;
    return { x: (ndcx * 0.5 + 0.5) * w, y: (0.5 - ndcy * 0.5) * h, depth };
  }
  /** Inverse of worldToDisplay at a FIXED view-depth: the world point under display pixel (x,y)
   *  lying in the plane perpendicular to the view at `depth`. Dragging a 3D handle in this plane
   *  keeps its distance from the camera, so it tracks the cursor without depth ambiguity. */
  displayToWorldAtDepth(x, y, depth, w, h) {
    const { right, up } = this.basis();
    const dop = this.directionOfProjection;
    const halfH = Math.max(1e-6, depth) * Math.tan(this.viewAngle * Math.PI / 360);
    const aspect = w / h;
    const ndcx = x / w * 2 - 1;
    const ndcy = 1 - y / h * 2;
    const offset = add(scale(right, ndcx * halfH * aspect), scale(up, ndcy * halfH));
    return add(add(this.position, scale(dop, depth)), offset);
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
    const axis = cam.directionOfProjection;
    const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
    const v = cam.viewUp;
    const k = axis;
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

// render/demos/camera-control.ts
function attachCameraControls(canvas, camera, opts = {}) {
  const interactor = new CameraInteractor(camera, opts.onChange);
  const local = (e) => {
    const r = canvas.getBoundingClientRect();
    return { x: e.clientX - r.left, y: e.clientY - r.top };
  };
  canvas.style.touchAction = "none";
  const docEl = (canvas.ownerDocument ?? document).documentElement;
  if (docEl) docEl.style.overscrollBehavior = "none";
  canvas.addEventListener("touchmove", (e) => e.preventDefault(), { passive: false });
  const pointers = /* @__PURE__ */ new Map();
  let pinch = null;
  let triple = null;
  const centroid = () => {
    let mx = 0, my = 0;
    for (const p of pointers.values()) {
      mx += p.x;
      my += p.y;
    }
    const n = pointers.size || 1;
    return { mx: mx / n, my: my / n };
  };
  const pinchState = () => {
    const [a, b] = [...pointers.values()];
    return { dist: Math.hypot(b.x - a.x, b.y - a.y), mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2 };
  };
  const on = () => opts.enabled?.() ?? true;
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    if (!on()) return;
    const { x, y } = local(e);
    pointers.set(e.pointerId, { x, y });
    canvas.setPointerCapture(e.pointerId);
    if (pointers.size === 1) {
      interactor.start(e.button, x, y, canvas.clientHeight, { shift: e.shiftKey, ctrl: e.ctrlKey || e.metaKey, alt: e.altKey });
      opts.onLog?.("cameraStart", { action: interactor.action, x, y, button: e.button, shift: e.shiftKey, ctrl: e.ctrlKey, alt: e.altKey });
    } else if (pointers.size === 2) {
      interactor.end();
      pinch = pinchState();
    } else if (pointers.size === 3) {
      pinch = null;
      const c = centroid();
      triple = { mx: c.mx, my: c.my };
      opts.onVolumeDragStart?.();
    }
  });
  const endPointer = (e) => {
    if (!pointers.delete(e.pointerId)) return;
    if (!on()) {
      interactor.end();
      pinch = null;
      return;
    }
    canvas.releasePointerCapture?.(e.pointerId);
    if (pointers.size < 2) pinch = null;
    if (pointers.size < 3 && triple) {
      triple = null;
      opts.onVolumeDragEnd?.();
    }
    if (pointers.size === 1) {
      const p = [...pointers.values()][0];
      interactor.start(0, p.x, p.y, canvas.clientHeight, { shift: false, ctrl: false, alt: false });
    } else if (pointers.size === 0) {
      interactor.end();
    }
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("pointermove", (e) => {
    if (!on()) return;
    if (!pointers.has(e.pointerId)) return;
    const { x, y } = local(e);
    pointers.set(e.pointerId, { x, y });
    if (pointers.size >= 3) {
      const c = centroid();
      if (triple) opts.onVolumeDrag?.(c.mx - triple.mx, c.my - triple.my);
      return;
    }
    if (pointers.size === 2) {
      const p = pinchState();
      if (pinch) {
        if (p.dist > 0 && pinch.dist > 0) camera.dolly(p.dist / pinch.dist);
        camera.panByDisplayDelta(p.mx - pinch.mx, pinch.my - p.my, canvas.clientWidth, canvas.clientHeight);
        opts.onChange?.();
      }
      pinch = p;
    } else if (interactor.action !== "none") {
      interactor.move(x, y, canvas.clientWidth, canvas.clientHeight);
    }
  });
  canvas.addEventListener("wheel", (e) => {
    if (!on()) return;
    e.preventDefault();
    interactor.wheel(e.deltaY < 0);
    opts.onLog?.("cameraWheel", { deltaY: e.deltaY, distance: camera.distance });
  }, { passive: false });
  return interactor;
}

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
  scale(w, h) {
    const area = Math.max(1, w * h);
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
  const budget = new BudgetController({ targetMs: opts.targetMs ?? 16 });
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

// explorer/layout.ts
var PLATE_W = 1400;
var PLATE_D = 820;
var GAP = 330;
var TILE_H = 14;
function treemap(items2, r) {
  const out = /* @__PURE__ */ new Map();
  const sorted = [...items2].sort((a, b) => b.w - a.w || (a.id < b.id ? -1 : 1));
  const total = sorted.reduce((s, i2) => s + i2.w, 0);
  if (!total || r.w <= 0 || r.h <= 0) return out;
  const k = r.w * r.h / total;
  let { x, y, w, h } = r, i = 0;
  const worst = (row, side) => {
    const s = row.reduce((a, b) => a + b, 0);
    return Math.max(side * side * Math.max(...row) / (s * s), s * s / (side * side * Math.min(...row)));
  };
  while (i < sorted.length) {
    const side = Math.min(w, h);
    const row = [sorted[i].w * k];
    let j = i + 1;
    while (j < sorted.length && worst([...row, sorted[j].w * k], side) <= worst(row, side)) row.push(sorted[j++].w * k);
    const s = row.reduce((a, b) => a + b, 0), thick = s / side;
    let o = 0;
    row.forEach((a, n) => {
      const len = a / thick;
      out.set(sorted[i + n].id, w >= h ? { x, y: y + o, w: thick, h: len } : { x: x + o, y, w: len, h: thick });
      o += len;
    });
    if (w >= h) {
      x += thick;
      w -= thick;
    } else {
      y += thick;
      h -= thick;
    }
    i = j;
  }
  return out;
}
var folderOf = (id) => {
  const p = id.split("/");
  p.pop();
  return p.slice(0, 2).join("/") || ".";
};
var base = (id) => id.split("/").pop().replace(/\.(ts|html)$/, "");
function items(model) {
  const raw = [];
  for (const m of model.modules) {
    raw.push({
      id: m.id,
      kind: "module",
      layer: m.layer,
      group: m.external ? m.id.split(":")[0] : folderOf(m.id),
      label: base(m.id),
      w: Math.min(40, Math.max(7, Math.sqrt(m.lines))),
      file: m.id,
      line: 1
    });
    for (const g of m.managers ?? []) {
      raw.push({ id: `manager:${g.name}`, kind: "manager", layer: "core", group: "displayable managers", label: g.name.replace(/DisplayableManager$/, ""), w: 11, file: m.id, line: g.line });
    }
  }
  for (const t of model.nodeTypes) raw.push({ id: `type:${t.name}`, kind: "nodeType", layer: "mrson", group: "node types", label: t.name, w: 8, file: "mrson/schema/mrson-core.schema.json" });
  for (const s of model.sl) {
    const parts = s.path.split(".");
    raw.push({ id: `sl:${s.path}`, kind: "sl", layer: "api", group: parts.length > 2 ? parts.slice(0, -1).join(".") : "sl", label: parts[parts.length - 1], w: 7, file: "api/sl.d.ts", line: s.line });
  }
  return raw;
}
function layout(model) {
  const raw = items(model);
  const perLayer = model.layers.map((l) => raw.filter((r) => r.layer === l.id));
  const maxW = Math.max(...perLayer.map((rs) => rs.reduce((s, r) => s + r.w, 0)));
  const tiles = [], plates = [], groups = [];
  model.layers.forEach((l, index) => {
    const z = index * GAP, rs = perLayer[index];
    plates.push({ layer: l.id, name: l.name, index, z, min: [-PLATE_W / 2, -PLATE_D / 2, z - 4], max: [PLATE_W / 2, PLATE_D / 2, z] });
    const total = rs.reduce((s, r) => s + r.w, 0);
    if (!total) return;
    const f = Math.sqrt(Math.max(0.04, total / maxW)) * 0.94;
    const isl = { x: -PLATE_W * f / 2, y: -PLATE_D * f / 2, w: PLATE_W * f, h: PLATE_D * f };
    const names = [...new Set(rs.map((r) => r.group))];
    const gRects = treemap(names.map((n) => ({ id: n, w: rs.filter((r) => r.group === n).reduce((s, r) => s + r.w, 0) })), isl);
    for (const n of names) {
      const g = gRects.get(n);
      const pad = Math.min(7, g.w * 0.06, g.h * 0.06);
      groups.push({ layer: l.id, name: n, min: [-(g.x + g.w), g.y, z], max: [-g.x, g.y + g.h, z + 1.5] });
      const inner = treemap(rs.filter((r) => r.group === n), { x: g.x + pad, y: g.y + pad, w: g.w - 2 * pad, h: g.h - 2 * pad });
      for (const r of rs.filter((x) => x.group === n)) {
        const t = inner.get(r.id);
        const gap = Math.min(1.6, t.w * 0.12, t.h * 0.12);
        tiles.push({
          id: r.id,
          kind: r.kind,
          layer: r.layer,
          group: r.group,
          label: r.label,
          file: r.file,
          line: r.line,
          min: [-(t.x + t.w - gap), t.y + gap, z + 1.5],
          max: [-(t.x + gap), t.y + t.h - gap, z + 1.5 + (r.kind === "module" ? TILE_H : TILE_H * 0.6)]
        });
      }
    }
  });
  const top = (model.layers.length - 1) * GAP + TILE_H;
  const center = [0, 0, top / 2];
  return { tiles, plates, groups, center, radius: Math.hypot(PLATE_W / 2, PLATE_D / 2, top / 2), byId: new Map(tiles.map((t) => [t.id, t])) };
}
function layoutHash(l) {
  let h = 2166136261;
  for (const t of l.tiles) for (const c of `${t.id}|${t.min.map((v) => v.toFixed(2))}|${t.max.map((v) => v.toFixed(2))}`) h = Math.imul(h ^ c.charCodeAt(0), 16777619);
  return (h >>> 0).toString(16);
}
function pickTile(tiles, origin, dir) {
  let best = null, bestT = Infinity;
  for (const t of tiles) {
    let t0 = 0, t1 = Infinity;
    for (let a = 0; a < 3 && t0 <= t1; a++) {
      if (Math.abs(dir[a]) < 1e-9) {
        if (origin[a] < t.min[a] || origin[a] > t.max[a]) t0 = Infinity;
        continue;
      }
      let n = (t.min[a] - origin[a]) / dir[a], f = (t.max[a] - origin[a]) / dir[a];
      if (n > f) [n, f] = [f, n];
      t0 = Math.max(t0, n);
      t1 = Math.min(t1, f);
    }
    if (t0 <= t1 && t0 < bestT) {
      bestT = t0;
      best = t;
    }
  }
  return best;
}
function flatLayout(model, w, h, opts = {}) {
  const gutter = opts.gutter ?? 0, head = opts.head ?? 0, gap = opts.gap ?? 4;
  const raw = items(model);
  const layers = [...model.layers].reverse().filter((l) => !opts.solo || l.id === opts.solo);
  const weight = layers.map((l) => raw.filter((r) => r.layer === l.id).reduce((s, r) => s + r.w, 0));
  const share = weight.map((x) => Math.sqrt(Math.max(x, 1))), sum = share.reduce((a, b) => a + b, 0);
  const usable = h - gap * (layers.length - 1);
  const out = { bands: [], groups: [], tiles: [] };
  let y = 0;
  layers.forEach((l, i) => {
    const bh = usable * share[i] / sum, rs = raw.filter((r) => r.layer === l.id);
    out.bands.push({ layer: l.id, name: l.name, count: rs.length, x: 0, y, w, h: bh });
    const names = [...new Set(rs.map((r) => r.group))];
    const gRects = treemap(names.map((n) => ({ id: n, w: rs.filter((r) => r.group === n).reduce((s, r) => s + r.w, 0) })), { x: gutter, y, w: w - gutter, h: bh });
    for (const n of names) {
      const g = gRects.get(n), hd = g.h > head * 2.5 && g.w > 40 ? head : 0;
      out.groups.push({ layer: l.id, name: n, x: g.x, y: g.y, w: g.w, h: g.h });
      const inner = treemap(rs.filter((r) => r.group === n), { x: g.x + 2, y: g.y + hd + 2, w: g.w - 4, h: g.h - hd - 4 });
      for (const r of rs.filter((x) => x.group === n)) {
        const t = inner.get(r.id);
        if (t) out.tiles.push({ id: r.id, kind: r.kind, layer: r.layer, group: r.group, label: r.label, ...t });
      }
    }
    y += bh + gap;
  });
  return out;
}

// explorer/flat.ts
var css = (c, a = 1) => `rgba(${c.map((x) => Math.round(Math.min(1, x) * 255)).join(",")},${a})`;
var esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
var STYLE = `
.flat { position: absolute; inset: 0; overflow: hidden; }
.flat .band-name { position: absolute; left: 0; padding: 6px 10px; cursor: pointer; overflow: hidden; border-left: 4px solid; }
.flat .band-name b { display: block; font-size: 16px; line-height: 1.15; }
.flat .band-name span { display: block; font-size: 12px; color: #8b95a8; margin-top: 3px; }
.flat .band-name:hover b { text-decoration: underline; }
.flat .grp { position: absolute; border-radius: 4px; }
.flat .grp > i { position: absolute; left: 5px; top: 0; right: 4px; font: 600 11px/16px system-ui; font-style: normal; color: #aeb7c7; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.flat .tile { position: absolute; border-radius: 3px; color: #0b0d12; overflow: hidden; cursor: pointer; display: flex; align-items: center; justify-content: center; text-align: center; font-weight: 600; line-height: 1.1; padding: 0 2px; }
.flat .tile.sl { border-radius: 10px; }
.flat .tile.nodeType { border-radius: 0; box-shadow: inset 0 0 0 1.5px #0b0d1299; }
.flat .tile.manager { border-radius: 0 10px 0 10px; }
.flat .tile.v0 { background-image: repeating-linear-gradient(135deg, #0000 0 6px, #0b0d1220 6px 8px); }
.flat .tile.dim { opacity: .16; }
.flat .tile.onlyB { opacity: 1; background: none !important; color: #d8dee9; box-shadow: inset 0 0 0 2px #fff9; }
.flat .tile.both { box-shadow: inset 0 0 0 2px #fff; }
.flat .tile:hover { filter: brightness(1.25); z-index: 2; }
.flat .tile.sel { box-shadow: 0 0 0 3px #fff, 0 0 12px 3px #fff8; z-index: 3; opacity: 1; }
.flat .tile.nb { opacity: 1; box-shadow: 0 0 0 2px #ffffffb0; z-index: 2; }
.flat svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 4; }
.flat .key { position: absolute; left: 8px; right: 8px; bottom: 4px; text-align: right; font-size: 12px; color: #8b95a8; background: #0b0d12cc; padding: 2px 8px; border-radius: 4px; z-index: 5; }
.mx { position: absolute; inset: 0; overflow: auto; padding: 10px 14px; }
.mx table { border-collapse: collapse; }
.mx td { width: var(--c); height: var(--c); min-width: var(--c); padding: 0; text-align: center; font: 600 11px/1 system-ui; color: #fff; border: 1px solid #0b0d12; cursor: default; }
.mx td.c { cursor: pointer; } .mx td.c:hover { outline: 2px solid #fff; }
.mx td.d { background: #1a1f2a; }
.mx th { font: 500 12px/1.1 system-ui; white-space: nowrap; padding: 0 8px 0 0; text-align: right; }
.mx th.col { height: 150px; vertical-align: bottom; padding: 0; text-align: left; }
.mx th.col div { width: var(--c); writing-mode: vertical-rl; transform: rotate(180deg); padding: 6px 0; }
.mx th.lay { text-align: left; padding: 0 10px 0 0; font-weight: 700; font-size: 13px; }
.mx p { margin: 0 0 8px; color: #8b95a8; font-size: 13px; max-width: 70em; }
.multi { position: absolute; inset: 0; display: grid; gap: 10px; padding: 10px; overflow: auto; }
.multi figure { margin: 0; display: grid; grid-template-rows: auto 1fr; min-height: 0; cursor: pointer; border: 1px solid #232836; border-radius: 6px; padding: 6px 8px 8px; }
.multi figure:hover { border-color: #6fb1ff; }
.multi figcaption { font-size: 14px; font-weight: 600; display: flex; justify-content: space-between; gap: 8px; padding-bottom: 4px; }
.multi figcaption span { color: #8b95a8; font-weight: 400; font-size: 12px; }
.multi canvas { width: 100%; height: 100%; min-height: 0; display: block; }
`;
function mountFlat(host, ctx) {
  const { model } = ctx;
  if (!document.getElementById("flat-style")) {
    const st = document.createElement("style");
    st.id = "flat-style";
    st.textContent = STYLE;
    document.head.append(st);
  }
  const color = new Map(model.layers.map((l) => [l.id, l.color]));
  const blurb = new Map(model.layers.map((l) => [l.id, l.blurb]));
  const layerIx = new Map(model.layers.map((l, i) => [l.id, i]));
  const modules = new Map(model.modules.map((m) => [m.id, m]));
  let mode = "layers", flat = null;
  const root = document.createElement("div");
  host.append(root);
  const GUT = 190;
  function layers() {
    const w = host.clientWidth, h = host.clientHeight, solo = ctx.solo();
    flat = flatLayout(model, w - 8, h - 34, { solo, gutter: GUT, head: 16, gap: 6 });
    const A = ctx.litA(), B = ctx.litB(), sel = ctx.selected();
    const edges = ctx.edges(), nb = new Set(edges.flatMap((e) => [e.a, e.b]));
    const parts = [];
    for (const b of flat.bands) {
      const c = color.get(b.layer);
      parts.push(`<div class="band-name" data-layer="${b.layer}" title="${solo ? "Back to all layers" : "Look at this layer alone"}" style="top:${b.y + 4}px;width:${GUT - 8}px;height:${b.h}px;border-color:${css(c)}"><b style="color:${css(c)}">${esc(b.name)}</b><span>${b.h > 62 ? esc(blurb.get(b.layer) ?? "") : ""}</span><span>${b.count} blocks${solo ? " \xB7 click to go back" : ""}</span></div>`);
    }
    for (const g of flat.groups) {
      parts.push(`<div class="grp" style="left:${g.x + 4}px;top:${g.y + 4}px;width:${g.w}px;height:${g.h}px;background:${css(color.get(g.layer), 0.1)}">${g.h > 40 && g.w > 40 ? `<i>${esc(g.name)}</i>` : ""}</div>`);
    }
    for (const t of flat.tiles) {
      const inA = !A || A.has(t.id), inB = !!B && B.has(t.id);
      const cls = ["tile", t.kind];
      if (modules.get(t.id)?.gen === "v0") cls.push("v0");
      if (t.id === sel) cls.push("sel");
      else if (nb.has(t.id)) cls.push("nb");
      if (B) cls.push(inA && inB ? "both" : inB ? "onlyB" : inA ? "" : "dim");
      else if (!inA) cls.push("dim");
      const fs = Math.max(9, Math.min(15, t.h * 0.42, t.w / Math.max(4, t.label.length) * 1.75));
      const text = t.w > 30 && t.h > 13 ? esc(t.label) : "";
      const c = t.kind === "module" ? color.get(t.layer) : color.get(t.layer).map((x) => x + (1 - x) * 0.35);
      parts.push(`<div class="${cls.join(" ")}" data-id="${esc(t.id)}" title="${esc(t.id)}" style="left:${t.x + 5}px;top:${t.y + 5}px;width:${Math.max(1, t.w - 2)}px;height:${Math.max(1, t.h - 2)}px;background:${css(c)};font-size:${fs}px">${text}</div>`);
    }
    const at = new Map(flat.tiles.map((t) => [t.id, t]));
    const paths = edges.map((e) => {
      const a = at.get(e.a), b = at.get(e.b);
      if (!a || !b) return "";
      const x1 = a.x + a.w / 2 + 4, y1 = a.y + a.h / 2 + 4, x2 = b.x + b.w / 2 + 4, y2 = b.y + b.h / 2 + 4, k = Math.max(30, Math.abs(y2 - y1) * 0.45);
      const d = Math.abs(y2 - y1) < 8 ? `M${x1},${y1} Q${(x1 + x2) / 2},${y1 - 40} ${x2},${y2}` : `M${x1},${y1} C${x1},${y1 + Math.sign(y2 - y1) * k} ${x2},${y2 - Math.sign(y2 - y1) * k} ${x2},${y2}`;
      return `<path d="${d}" fill="none" stroke="${css(e.c, 0.6)}" stroke-width="1.5"/><circle cx="${x2}" cy="${y2}" r="4" fill="${css(e.c)}"/>`;
    }).join("");
    const key = B ? "solid: first app \xB7 outline: second app only \xB7 white edge: both" : sel ? "blue: imports \xB7 orange: imported by \xB7 red: points up a layer" : "hatched: v0 demo code \xB7 rounded: sl member \xB7 square: node type";
    root.className = "flat";
    root.innerHTML = parts.join("") + `<svg>${paths}</svg><div class="key">${key}</div>`;
  }
  root.addEventListener("click", (e) => {
    const el = e.target;
    const tile = el.closest("[data-id]"), band = el.closest("[data-layer]"), cell = el.closest("[data-cell]"), fig = el.closest("[data-app]");
    if (tile) ctx.select(tile.dataset.id === ctx.selected() ? null : tile.dataset.id);
    else if (band) ctx.setSolo(ctx.solo() ? null : band.dataset.layer);
    else if (cell) cellInfo(cell.dataset.cell);
    else if (fig) ctx.chooseApp(fig.dataset.app);
    else if (mode === "layers" && ctx.selected()) ctx.select(null);
  });
  let grps = [], cells = /* @__PURE__ */ new Map();
  function matrix() {
    const A = ctx.litA();
    const groupOf = (id) => {
      const m = modules.get(id);
      const p = id.split("/");
      p.pop();
      return `${m.layer}|${m.external ? id.split(":")[0] : p.slice(0, 2).join("/") || "."}`;
    };
    const mods = model.modules.filter((m) => !A || A.has(m.id));
    grps = [...new Set(mods.map((m) => groupOf(m.id)))].map((key) => ({ key, layer: key.split("|")[0], name: key.split("|")[1] })).sort((a, b) => layerIx.get(b.layer) - layerIx.get(a.layer) || (a.name < b.name ? -1 : 1));
    cells = /* @__PURE__ */ new Map();
    for (const e of model.edges) {
      if (A && !(A.has(e.from) && A.has(e.to))) continue;
      const k = `${groupOf(e.from)}>${groupOf(e.to)}`;
      (cells.get(k) ?? cells.set(k, []).get(k)).push(e);
    }
    const n = grps.length, c = Math.max(18, Math.min(30, Math.floor(Math.min(host.clientWidth - 330, host.clientHeight - 230) / n)));
    const max = Math.max(1, ...[...cells.values()].map((v) => v.length));
    let html = `<p>Each row imports each column it has a number in. Rows and columns are folders in layer order, top layer first, so imports that respect the layers sit above the diagonal. <b style="color:#ff6b6b">Red</b> cells are a lower layer importing a higher one. Click a cell for the imports behind it.${A ? " Showing only the chosen app." : ""}</p><table style="--c:${c}px"><tr><th></th><th></th>` + grps.map((g) => `<th class="col"><div style="color:${css(color.get(g.layer))}">${esc(g.name)}</div></th>`).join("") + "</tr>";
    grps.forEach((r, i) => {
      const firstOfLayer = i === 0 || grps[i - 1].layer !== r.layer;
      html += `<tr${firstOfLayer ? ' style="border-top:6px solid #0b0d12"' : ""}><th class="lay" style="color:${css(color.get(r.layer))}">${firstOfLayer ? esc(model.layers.find((l) => l.id === r.layer).name) : ""}</th><th style="color:${css(color.get(r.layer))}">${esc(r.name)}</th>`;
      grps.forEach((col, j) => {
        const es = cells.get(`${r.key}>${col.key}`);
        if (!es) {
          html += `<td class="${i === j ? "d" : ""}"></td>`;
          return;
        }
        const up = layerIx.get(r.layer) < layerIx.get(col.layer), t = 0.25 + 0.75 * Math.log(1 + es.length) / Math.log(1 + max);
        html += `<td class="c" data-cell="${esc(r.key)}>${esc(col.key)}" title="${esc(r.name)} imports ${esc(col.name)}: ${es.length}" style="background:${up ? css([1, 0.25, 0.22], t) : i === j ? css([0.5, 0.55, 0.65], t * 0.7) : css([0.3, 0.6, 1], t)}">${c >= 18 ? es.length : ""}</td>`;
      });
      html += "</tr>";
    });
    root.className = "mx";
    root.innerHTML = html + "</table>";
  }
  function cellInfo(key) {
    const es = cells.get(key) ?? [], [a, b] = key.split(">").map((k) => k.split("|")[1]);
    ctx.info(`<h3>${esc(a)} imports ${esc(b)}</h3><p>${es.length} import${es.length === 1 ? "" : "s"}</p>` + es.map((e) => `<div class="${ctx.isUp(e) ? "bad" : ""}"><a data-sel="${esc(e.from)}">${esc(e.from.split("/").pop())}</a>:${e.line} \u2192 <a data-sel="${esc(e.to)}">${esc(e.to.split("/").pop())}</a></div>`).join(""));
  }
  function apps() {
    const n = model.apps.length, cols = n > 6 ? 4 : n > 2 ? 3 : n;
    root.className = "multi";
    root.style.gridTemplateColumns = `repeat(${cols}, 1fr)`;
    root.style.gridAutoRows = `minmax(${Math.max(230, Math.floor((host.clientHeight - 30) / Math.ceil(n / cols)))}px, 1fr)`;
    root.innerHTML = model.apps.map((a) => `<figure data-app="${a.id}" title="Open ${esc(a.name)} in the layer view"><figcaption>${esc(a.name)}<span>${a.modules.length} modules${a.sl.length ? ` \xB7 ${a.sl.length} sl members` : ""}${a.missing.length ? " \xB7 broken import" : ""}</span></figcaption><canvas></canvas></figure>`).join("");
    requestAnimationFrame(() => {
      for (const fig of root.querySelectorAll("figure")) {
        const cv = fig.querySelector("canvas"), dpr = Math.min(2, devicePixelRatio || 1);
        const w = cv.clientWidth, h = cv.clientHeight;
        cv.width = w * dpr;
        cv.height = h * dpr;
        const g = cv.getContext("2d");
        g.scale(dpr, dpr);
        const lit = ctx.litOf(fig.dataset.app), f = flatLayout(model, w, h, { gutter: 0, gap: 3 });
        for (const b of f.bands) {
          g.fillStyle = css(color.get(b.layer), 0.08);
          g.fillRect(b.x, b.y, b.w, b.h);
        }
        for (const t of f.tiles) {
          const on = lit.has(t.id);
          g.fillStyle = css(color.get(t.layer), on ? 1 : 0.13);
          g.fillRect(t.x + 0.5, t.y + 0.5, Math.max(1, t.w - 1), Math.max(1, t.h - 1));
        }
        g.font = "600 11px system-ui";
        g.textBaseline = "top";
        for (const b of f.bands) {
          const count = f.tiles.filter((t) => t.layer === b.layer && lit.has(t.id)).length;
          if (b.h < 13) continue;
          const text = `${b.name}  ${count}`;
          g.fillStyle = "#0b0d12c0";
          g.fillRect(b.x, b.y, g.measureText(text).width + 8, 14);
          g.fillStyle = count ? css(color.get(b.layer).map((x) => x + (1 - x) * 0.3)) : "#6b7486";
          g.fillText(text, b.x + 4, b.y + 1.5);
        }
      }
    });
  }
  function refresh() {
    root.style.cssText = "";
    if (mode === "layers") layers();
    else if (mode === "matrix") matrix();
    else apps();
  }
  new ResizeObserver(() => {
    if (host.style.display !== "none" && host.clientWidth) refresh();
  }).observe(host);
  return {
    show(m) {
      mode = m;
      refresh();
    },
    refresh,
    get mode() {
      return mode;
    },
    /** Where a block is on the page, for tests. */
    rectOf: (id) => root.querySelector(`[data-id="${CSS.escape(id)}"]`)?.getBoundingClientRect() ?? null,
    counts: () => ({ tiles: root.querySelectorAll(".tile").length, labelled: [...root.querySelectorAll(".tile")].filter((t) => t.textContent).length, dim: root.querySelectorAll(".tile.dim").length, paths: root.querySelectorAll("svg path").length, cells: root.querySelectorAll("td.c").length, red: [...root.querySelectorAll("td.c")].filter((c) => c.style.background.includes("255, 64")).length, figures: root.querySelectorAll("figure").length })
  };
}

// explorer/classbrowser.ts
var esc2 = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
var short = (id) => id.split("#").pop();
var GLYPH = { class: "\u25A0", protocol: "\u25C7", record: "\u25AB" };
var STYLE2 = `
.cb { position:absolute; inset:0; display:grid; grid-template-rows:minmax(180px,44%) 1fr; }
.cb-cols { display:grid; grid-template-columns: 0.8fr 1.3fr 0.9fr 1.2fr; min-height:0; border-bottom:1px solid var(--line); }
.cb-col { min-height:0; overflow:auto; border-right:1px solid var(--line); }
.cb-col h5 { position:sticky; top:0; margin:0; padding:5px 10px; background:var(--panel); color:var(--dim); font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:.04em; border-bottom:1px solid var(--line); display:flex; gap:10px; align-items:center; z-index:1; }
.cb-col h5 label { text-transform:none; letter-spacing:0; font-weight:400; }
.cb-row { padding:3px 10px; cursor:pointer; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:14px; }
.cb-row:hover { background:#1a2030; } .cb-row.on { background:#2b4a75; color:#fff; }
.cb-row.dim { opacity:.38; } .cb-row .n { float:right; margin-left:8px; }
.cb-row .g { display:inline-block; width:1.2em; } .cb-row .tag { color:var(--dim); font-size:12px; margin-left:6px; }
.cb-row.priv { color:var(--dim); } .cb-row.dyn { color:#ffd166; } .cb-row.over { box-shadow: inset 3px 0 0 #ffd166; }
.cb-rel { min-height:0; overflow:auto; padding:8px 12px; }
.cb-rel h4 { margin:0 0 6px; font-size:15px; } .cb-rel h4 small { color:var(--dim); font-weight:400; margin-left:8px; }
.cb-chips { margin:0 0 8px; display:flex; flex-wrap:wrap; gap:4px 6px; align-items:center; color:var(--dim); font-size:13px; }
.cb-chips a { color:var(--text); background:#1a1f2a; border:1px solid var(--line); border-radius:10px; padding:0 8px; cursor:pointer; } .cb-chips a:hover { border-color:var(--accent); }
.cb-tabs a { margin-right:6px; }
.cb-tabs a.on { border-color:var(--accent); color:#fff; }
table.cb-m { border-collapse:collapse; font-size:13px; }
table.cb-m th.c { height:118px; vertical-align:bottom; padding:0; font-weight:400; }
table.cb-m th.c div { width:22px; transform: translate(4px,-4px) rotate(-55deg); transform-origin:left bottom; white-space:nowrap; cursor:default; }
table.cb-m th.c.opt div { color:var(--dim); } table.cb-m th.c.on div { color:#fff; font-weight:600; }
table.cb-m th.r { text-align:left; font-weight:400; padding:1px 12px 1px 0; white-space:nowrap; cursor:pointer; max-width:340px; overflow:hidden; text-overflow:ellipsis; }
table.cb-m th.r:hover { color:var(--accent); } table.cb-m tr.on th.r { color:#fff; font-weight:600; } table.cb-m tr.dim { opacity:.35; }
table.cb-m th.r small { color:var(--dim); }
table.cb-m td { width:22px; height:20px; padding:1px; }
table.cb-m td i { display:block; width:18px; height:16px; border-radius:3px; }
table.cb-m td.y i { background:var(--c); cursor:pointer; } table.cb-m td.n i { border:1px solid #2a3040; } table.cb-m td.miss i { border:1px solid #ff6b6b; }
table.cb-m td.sel i { outline:2px solid #fff; }
table.cb-m tr.sep td, table.cb-m tr.sep th { padding-top:8px; color:var(--dim); font-size:12px; text-align:left; text-transform:uppercase; letter-spacing:.04em; }
.cb-live { color:#7ee787; }
`;
function mountClassBrowser(host, ctx) {
  let cm = null, live = null;
  let byId = /* @__PURE__ */ new Map();
  const subs = /* @__PURE__ */ new Map(), literals = /* @__PURE__ */ new Map(), makersOf = /* @__PURE__ */ new Map(), heldBy = /* @__PURE__ */ new Map();
  const refsTo = /* @__PURE__ */ new Map();
  const st = { layer: "", type: null, group: "all", member: null, records: false, tree: true, proto: null, liveCls: null };
  const layerOfFile = new Map(ctx.model.modules.map((m) => [m.id, m.layer]));
  layerOfFile.set("api/sl.d.ts", "api");
  const layerOf = (t) => layerOfFile.get(t.file) ?? ctx.layerOf?.(t.file) ?? "app";
  const color = (layer) => {
    const c = ctx.model.layers.find((l) => l.id === layer)?.color ?? [0.6, 0.6, 0.6];
    return `rgb(${c.map((x) => Math.round(x * 255)).join(",")})`;
  };
  const style = document.createElement("style");
  style.textContent = STYLE2;
  document.head.append(style);
  host.innerHTML = `<div class="cb"><div class="cb-cols"><div class="cb-col" data-col="cat"></div><div class="cb-col" data-col="type"></div><div class="cb-col" data-col="group"></div><div class="cb-col" data-col="member"></div></div><div class="cb-rel"></div></div>`;
  const col = (n) => host.querySelector(`[data-col=${n}]`);
  const relEl = host.querySelector(".cb-rel");
  async function load(again = false) {
    if (cm && !again) return;
    cm = ctx.classes ? ctx.classes() : await (await fetch("dist/classes.json")).json();
    byId = new Map(cm.types.map((t) => [t.id, t]));
    for (const m of [subs, literals, makersOf, heldBy, refsTo]) m.clear();
    const push = (m, k, v) => {
      (m.get(k) ?? m.set(k, []).get(k)).push(v);
    };
    for (const t of cm.types) {
      for (const s of [...t.extends, ...t.implements]) if (byId.has(s)) push(subs, s, t);
      for (const h of t.has) push(heldBy, h.type, { type: t.id, member: h.member });
    }
    for (const m of cm.makers) {
      push(makersOf, m.type, m);
      if (m.how === "literal") push(literals, m.type, m);
    }
    for (const r of cm.refs) push(refsTo, r.to, r);
    if (ctx.live) live = ctx.live();
    else try {
      const r = await fetch("dist/live.json");
      if (r.ok) live = await r.json();
    } catch {
    }
  }
  const inApp = (file) => {
    const l = ctx.lit();
    return !l || l.has(file);
  };
  const shown = (t) => (st.records || t.role !== "record") && (!st.layer || layerOf(t) === st.layer);
  const implCount = (t) => (subs.get(t.id)?.length ?? 0) + new Set((literals.get(t.id) ?? []).map((m) => m.in)).size;
  const liveCount = (t) => live?.classes.find((c) => c.name === t.name || c.name === "_" + t.name)?.count ?? 0;
  const knownClass = (n) => cm.types.find((t) => t.kind === "class" && (t.name === n || "_" + t.name === n));
  function drawCats() {
    const n = (layer) => cm.types.filter((t) => (st.records || t.role !== "record") && (!layer || layerOf(t) === layer)).length;
    const rows = [`<div class="cb-row ${st.layer === "" ? "on" : ""}" data-layer=""><span class="n">${n("")}</span>All layers</div>`];
    for (const l of [...ctx.model.layers].reverse()) rows.push(`<div class="cb-row ${st.layer === l.id ? "on" : ""}" data-layer="${l.id}"><span class="n">${n(l.id)}</span><span class="g" style="color:${color(l.id)}">\u25CF</span>${esc2(l.name)}</div>`);
    if (live) rows.push(`<div class="cb-row cb-live ${st.layer === "live" ? "on" : ""}" data-layer="live"><span class="n">${live.classes.length}</span><span class="g">\u25B6</span>Running: ${esc2(live.title)}</div>`);
    col("cat").innerHTML = `<h5>Layer</h5>` + rows.join("");
  }
  function typeRow(t, depth) {
    const k = implCount(t), lv = liveCount(t);
    return `<div class="cb-row ${t.id === st.type ? "on" : ""} ${inApp(t.file) ? "" : "dim"} ${t.dynamic ? "dyn" : ""}" data-type="${esc2(t.id)}" style="padding-left:${10 + depth * 16}px" title="${esc2(t.file)}:${t.line}"><span class="n">${lv ? `<span class="cb-live">${lv}\u25B6</span> ` : ""}${k || ""}</span><span class="g" style="color:${color(layerOf(t))}">${GLYPH[t.role]}</span>${esc2(t.name)}${t.dynamic ? `<span class="tag">run time</span>` : ""}</div>`;
  }
  function drawTypes() {
    const head = `<h5>Type <label><input type="checkbox" data-opt="tree" ${st.tree ? "checked" : ""}>hierarchy</label><label><input type="checkbox" data-opt="records" ${st.records ? "checked" : ""}>data records</label></h5>`;
    if (st.layer === "live" && live) {
      col("type").innerHTML = `<h5>Classes alive in ${esc2(live.title)}</h5>` + live.classes.map((c) => {
        const known = knownClass(c.name);
        return `<div class="cb-row ${c.name === st.liveCls ? "on" : ""} ${known ? "" : "dyn"}" data-live="${esc2(c.name)}"><span class="n">${c.count}</span><span class="g">\u25A0</span>${esc2(c.name)}${known ? "" : `<span class="tag">not in the source model</span>`}${c.overrides ? `<span class="tag">${c.overrides} per-instance override${c.overrides > 1 ? "s" : ""}</span>` : ""}</div>`;
      }).join("");
      return;
    }
    const vis = cm.types.filter(shown).sort((a2, b) => a2.name.localeCompare(b.name));
    let rows = [];
    if (st.tree) {
      const hasSuper = (t) => [...t.extends, ...t.implements].some((s) => byId.has(s));
      const emit = (t, d, seen) => {
        rows.push(typeRow(t, d));
        if (seen.has(t.id)) return;
        seen.add(t.id);
        for (const s of [...subs.get(t.id) ?? []].sort((a2, b) => a2.name.localeCompare(b.name))) emit(s, d + 1, seen);
      };
      const roots = vis.filter((t) => !hasSuper(t));
      for (const t of roots.filter((t2) => implCount(t2)).sort((a2, b) => implCount(b) - implCount(a2))) emit(t, 0, /* @__PURE__ */ new Set());
      for (const t of roots.filter((t2) => !implCount(t2))) rows.push(typeRow(t, 0));
    } else rows = vis.map((t) => typeRow(t, 0));
    col("type").innerHTML = head + rows.join("");
  }
  const groupsOf = (t) => {
    const g = [{ id: "all", name: "everything", members: t.members }];
    const add2 = (id, name, f) => {
      const members = t.members.filter(f);
      if (members.length) g.push({ id, name, members });
    };
    if (t.kind === "class") {
      add2("ctor", "construction", (m) => m.kind === "constructor");
      for (const from of [...new Set(t.members.map((m) => m.from).filter(Boolean))]) add2(`as:${from}`, `as ${short(from)}`, (m) => m.from === from);
      add2("own", "own behaviour", (m) => !m.from && !m.static && m.vis === "public" && m.kind !== "property" && m.kind !== "constructor");
      add2("state", "state", (m) => !m.from && !m.static && m.vis === "public" && m.kind === "property");
      add2("private", "private", (m) => m.vis !== "public" && !m.static);
      add2("static", "class side", (m) => !!m.static);
    } else {
      add2("req", "required behaviour", (m) => m.kind === "method" && !m.optional);
      add2("opt", "optional behaviour", (m) => m.kind === "method" && !!m.optional);
      add2("data", "data", (m) => m.kind !== "method");
    }
    return g;
  };
  function drawGroups() {
    const t = st.type ? byId.get(st.type) : null;
    if (st.layer === "live" && live) {
      const c = live.classes.find((x) => x.name === st.liveCls);
      col("group").innerHTML = `<h5>Prototype chain</h5>` + (c ? c.chain.map((lv, i) => `<div class="cb-row ${st.group === String(i) ? "on" : ""}" data-group="${i}"><span class="n">${lv.own.length}</span>${"\xB7 ".repeat(i)}${esc2(lv.name)}</div>`).join("") + (c.overridden.length ? `<div class="cb-row over ${st.group === "inst" ? "on" : ""}" data-group="inst"><span class="n">${c.overridden.length}</span>replaced on an instance</div>` : "") : "");
      return;
    }
    col("group").innerHTML = `<h5>Members of</h5>` + (t ? groupsOf(t).map((g) => `<div class="cb-row ${g.id === st.group ? "on" : ""}" data-group="${esc2(g.id)}"><span class="n">${g.members.length}</span>${esc2(g.name)}</div>`).join("") : "");
  }
  function drawMembers() {
    if (st.layer === "live" && live) {
      const c = live.classes.find((x) => x.name === st.liveCls);
      const names = !c ? [] : st.group === "inst" ? c.overridden : c.chain[+st.group || 0]?.own ?? [];
      const shadow = new Set(c && st.group !== "inst" ? c.chain.slice(0, +st.group || 0).flatMap((l) => l.own) : []);
      col("member").innerHTML = `<h5>Defined here</h5>` + names.map((n) => `<div class="cb-row ${shadow.has(n) ? "priv" : ""}" data-livemem="${esc2(n)}">${esc2(n)}${shadow.has(n) ? `<span class="tag">overridden below</span>` : ""}</div>`).join("");
      return;
    }
    const t = st.type ? byId.get(st.type) : null;
    const g = t ? groupsOf(t).find((x) => x.id === st.group) ?? groupsOf(t)[0] : null;
    col("member").innerHTML = `<h5>Member</h5>` + (g ? g.members.map((m) => `<div class="cb-row ${m.name === st.member ? "on" : ""} ${m.vis !== "public" ? "priv" : ""}" data-member="${esc2(m.name)}" title="${esc2(m.sig)}"><span class="g">${m.kind === "method" ? "\u0192" : m.kind === "constructor" ? "\u2726" : m.kind === "accessor" ? "\u21C4" : "\xB7"}</span>${esc2(m.name)}${m.optional ? "?" : ""}${m.from ? `<span class="tag">${esc2(short(m.from))}</span>` : ""}${m.static ? `<span class="tag">static</span>` : ""}</div>`).join("") : "");
  }
  const protocolsOf = (t) => {
    if (t.kind === "interface") return [t];
    const out = [], walk = (x) => {
      for (const s of [...x.implements, ...x.extends]) {
        const p = byId.get(s);
        if (p && !out.includes(p)) {
          out.push(p);
          walk(p);
        }
      }
    };
    walk(t);
    return out;
  };
  const a = (attrs, text) => `<a ${attrs}>${esc2(text)}</a>`;
  const tlink = (id) => byId.has(id) ? a(`data-cls="${esc2(id)}"`, short(id)) : esc2(id);
  function drawRel() {
    const t = st.type ? byId.get(st.type) : null;
    if (st.layer === "live" && live) {
      relEl.innerHTML = liveRel();
      return;
    }
    if (!t) {
      const c = (r) => cm.types.filter((x) => x.role === r).length;
      relEl.innerHTML = `<h4>The code as types</h4><p>${c("class")} classes, ${c("protocol")} protocols (interfaces with behaviour), ${c("record")} data records, resolved with the TypeScript checker.</p><p>Only ${cm.types.filter((x) => x.kind === "class" && x.extends.length).length} classes use <code>extends</code> (${[...new Set(cm.types.filter((x) => x.kind === "class").flatMap((x) => x.extends).map(short))].join(", ")}). The hierarchy is protocols and what implements them: a class, or an object of functions passed in by an app. Pick a protocol to see who answers each of its members.</p>`;
      return;
    }
    const chips = (label, items2) => items2.length ? `<div class="cb-chips">${label} ${items2.join("")}</div>` : "";
    const holds = t.has.map((h) => a(`data-cls="${esc2(h.type)}" title="${esc2(h.member)}"`, `${short(h.type)}${h.many ? " \xD7n" : ""}`));
    const held = [...new Map((heldBy.get(t.id) ?? []).map((h) => [h.type, h])).values()].map((h) => a(`data-cls="${esc2(h.type)}" title="in ${esc2(h.member)}"`, short(h.type)));
    const made = (makersOf.get(t.id) ?? []).filter((m) => m.how !== "literal").slice(0, 40).map((m) => a(`data-at="${esc2(m.file)}:${m.line}" title="${esc2(m.file)}:${m.line}"`, `${m.how === "new" ? "new in" : "returned by"} ${short(m.in).replace(/^.*\//, "")}`));
    const protos = protocolsOf(t);
    const p = protos.find((x) => x.id === st.proto) ?? protos[0];
    let html = `<h4>${GLYPH[t.role]} ${esc2(t.name)}<small>${esc2(t.role)} \xB7 ${esc2(t.file)}:${t.line}</small></h4>` + chips("is a", [...t.extends, ...t.implements].map(tlink)) + chips("holds", holds) + chips("held by", held) + chips("made", made);
    if (p) {
      if (protos.length > 1) html += `<div class="cb-chips cb-tabs">protocol ${protos.map((x) => `<a data-proto="${esc2(x.id)}" class="${x === p ? "on" : ""}">${esc2(x.name)}</a>`).join("")}</div>`;
      html += matrix(p, t);
    }
    relEl.innerHTML = html;
  }
  function matrix(p, sel) {
    const cols = [...p.members.filter((m) => !m.optional), ...p.members.filter((m) => m.optional)];
    const classes = [...subs.get(p.id) ?? []].sort((x, y) => x.name.localeCompare(y.name));
    const lits = /* @__PURE__ */ new Map();
    for (const m of literals.get(p.id) ?? []) {
      const e = lits.get(m.in) ?? lits.set(m.in, { m, keys: /* @__PURE__ */ new Set(), n: 0 }).get(m.in);
      e.n++;
      for (const k of m.keys ?? []) e.keys.add(k);
    }
    if (!classes.length && !lits.size) return `<p class="n">Nothing implements ${esc2(p.name)} as a class or a typed object literal.</p>`;
    const head = `<tr><th></th>${cols.map((m) => `<th class="c ${m.optional ? "opt" : ""} ${sel.id === p.id && st.member === m.name ? "on" : ""}" title="${esc2(m.sig)}"><div>${esc2(m.name)}${m.optional ? "?" : ""}</div></th>`).join("")}</tr>`;
    const rowC = classes.map((c) => `<tr class="${c.id === sel.id ? "on" : ""} ${inApp(c.file) ? "" : "dim"}"><th class="r" data-cls="${esc2(c.id)}">\u25A0 ${esc2(c.name)}</th>${cols.map((m) => {
      const has = c.members.some((x) => x.name === m.name);
      return `<td class="${has ? "y" : m.optional ? "n" : "miss"} ${c.id === sel.id && st.member === m.name ? "sel" : ""}" style="--c:${color(layerOf(c))}" ${has ? `data-cls="${esc2(c.id)}" data-mem="${esc2(m.name)}"` : ""} title="${esc2(c.name)}.${esc2(m.name)}"><i></i></td>`;
    }).join("")}</tr>`);
    const rowL = [...lits].sort((x, y) => x[0].localeCompare(y[0])).map(([where, e]) => `<tr class="${inApp(e.m.file) ? "" : "dim"}"><th class="r" data-at="${esc2(e.m.file)}:${e.m.line}" title="${esc2(e.m.file)}:${e.m.line}">{ } ${esc2(where.replace(/^.*\//, ""))}${e.n > 1 ? ` <small>\xD7${e.n}</small>` : ""}</th>${cols.map((m) => `<td class="${e.keys.has(m.name) ? "y" : "n"}" style="--c:${color(layerOfFile.get(e.m.file) ?? "app")}" ${e.keys.has(m.name) ? `data-at="${esc2(e.m.file)}:${e.m.line}"` : ""}><i></i></td>`).join("")}</tr>`);
    const sep = (s) => `<tr class="sep"><th colspan="${cols.length + 1}">${s}</th></tr>`;
    return `<table class="cb-m">${head}${rowC.length ? sep(`classes implementing ${esc2(p.name)} \xB7 ${rowC.length}`) + rowC.join("") : ""}${rowL.length ? sep(`objects written in place, by where \xB7 ${rowL.length}`) + rowL.join("") : ""}</table>`;
  }
  function liveRel() {
    const c = live.classes.find((x) => x.name === st.liveCls);
    if (!c) return `<h4 class="cb-live">\u25B6 ${esc2(live.title)}</h4><p>${live.classes.length} classes with ${live.classes.reduce((s, x) => s + x.count, 0)} live instances, captured ${esc2(live.captured.slice(0, 16).replace("T", " "))} from <code>${esc2(live.url)}</code>.</p><p>Yellow rows are classes that exist in the running program but not in the source model: made at run time, or from code outside the model.</p>`;
    const known = knownClass(c.name);
    const refs = c.refs.map((r) => `<a data-live="${esc2(r.to)}" title="via ${esc2(r.key)}">${esc2(r.to)} \xD7${r.n}</a>`), by = c.heldBy.map((r) => `<a data-live="${esc2(r.from)}" title="via ${esc2(r.key)}">${esc2(r.from)} \xD7${r.n}</a>`);
    return `<h4 class="cb-live">\u25B6 ${esc2(c.name)}<small>${c.count} alive${c.location ? ` \xB7 defined at ${esc2(c.location)}` : ""}</small></h4>` + (known ? `<div class="cb-chips">source ${a(`data-cls="${esc2(known.id)}"`, known.name)}</div>` : `<div class="cb-chips">no declaration with this name in the source model</div>`) + (refs.length ? `<div class="cb-chips">instances point at ${refs.join("")}</div>` : "") + (by.length ? `<div class="cb-chips">held by ${by.join("")}</div>` : "") + (c.overridden.length ? `<div class="cb-chips">replaced on an instance ${c.overridden.map((n) => `<a>${esc2(n)}</a>`).join("")}</div>` : "");
  }
  function describe() {
    const t = st.type ? byId.get(st.type) : null;
    if (!t || st.layer === "live") return;
    const m = st.member ? t.members.find((x) => x.name === st.member) : null;
    const list = (title, items2) => items2.length ? `<h4>${title} <span class="n">${items2.length}</span></h4><div class="links">${items2.join(" ")}</div>` : "";
    const at = (file, line, text) => `<a data-at="${esc2(file)}:${line}" title="${esc2(file)}:${line}">${esc2(text)}</a>`;
    if (!m) {
      const lit = [...new Map((literals.get(t.id) ?? []).map((x) => [x.in, x])).values()];
      ctx.info(`<h3>${esc2(t.name)}</h3><p><code>${esc2(t.file)}:${t.line}</code></p><p>${esc2(t.role)}${t.dynamic ? " made at run time" : ""}${t.exported ? "" : " \xB7 not exported"} \xB7 ${t.members.length} members</p><p>${esc2(t.doc)}</p>` + list("Is a", [...t.extends, ...t.implements].map(tlink)) + list("Implemented by classes", (subs.get(t.id) ?? []).map((s) => tlink(s.id))) + list("Written in place at", lit.map((x) => at(x.file, x.line, short(x.in).replace(/^.*\//, "")))) + list("Holds", t.has.map((h) => tlink(h.type))) + list("Created at", (makersOf.get(t.id) ?? []).filter((x) => x.how === "new").map((x) => at(x.file, x.line, `${x.file.replace(/^.*\//, "")}:${x.line}`))));
      ctx.showCode(t.file, t.line);
      return;
    }
    const root = m.from ?? t.id;
    const impls = cm.types.filter((x) => x.id !== t.id && x.members.some((y) => y.name === m.name && y.from === root));
    const lits = (literals.get(root) ?? []).filter((x) => x.keys?.includes(m.name));
    const direct = refsTo.get(`${t.id}.${m.name}`) ?? [], via = m.from ? refsTo.get(`${m.from}.${m.name}`) ?? [] : [];
    const sender = (r) => at(r.file, r.line, `${short(r.in).replace(/^.*\//, "")}:${r.line}`);
    ctx.info(`<h3>${esc2(t.name)}.${esc2(m.name)}</h3><p><code>${esc2(m.sig)}</code></p><p>${esc2(m.kind)} \xB7 ${esc2(m.vis)}${m.optional ? " \xB7 optional" : ""}${m.static ? " \xB7 static" : ""}</p><p>${esc2(m.doc)}</p>` + (m.from ? `<h4>Answers</h4><p><a data-cls="${esc2(m.from)}" data-mem="${esc2(m.name)}">${esc2(short(m.from))}.${esc2(m.name)}</a></p>` : "") + list("Other implementors", [...impls.map((x) => `<a data-cls="${esc2(x.id)}" data-mem="${esc2(m.name)}">${esc2(x.name)}</a>`), ...lits.map((x) => at(x.file, x.line, `{ } ${short(x.in).replace(/^.*\//, "")}`))]) + list("Senders", direct.map(sender)) + (m.from ? list(`Senders through ${esc2(short(m.from))}`, via.map(sender)) : ""));
    ctx.showCode(t.file, m.line);
  }
  function draw() {
    drawCats();
    drawTypes();
    drawGroups();
    drawMembers();
    drawRel();
  }
  function select(type, member = null) {
    const t = type ? byId.get(type) : null;
    if (t && st.layer === "live") st.layer = "";
    if (t && !shown(t)) {
      if (t.role === "record") st.records = true;
      if (st.layer && layerOf(t) !== st.layer) st.layer = layerOf(t);
    }
    if (st.type !== type) {
      st.group = "all";
      st.proto = null;
    }
    st.type = t ? t.id : null;
    st.member = member;
    draw();
    describe();
    ctx.changed();
    host.querySelector(".cb-row.on[data-type]")?.scrollIntoView({ block: "nearest" });
  }
  const goto = (s) => {
    const i = s.lastIndexOf(":");
    ctx.showCode(s.slice(0, i), +s.slice(i + 1));
  };
  const onClick = (e) => {
    const el = e.target.closest("[data-layer],[data-type],[data-group],[data-member],[data-cls],[data-at],[data-proto],[data-live],[data-opt]");
    if (!el || !cm) return;
    const d = el.dataset;
    if (d.opt) {
      st[d.opt] = el.checked;
      draw();
      return;
    }
    if (d.layer !== void 0) {
      st.layer = d.layer;
      st.group = d.layer === "live" ? "0" : "all";
      draw();
      ctx.changed();
    } else if (d.live) {
      st.layer = "live";
      st.liveCls = d.live;
      st.group = "0";
      draw();
      const k = knownClass(d.live);
      if (k) ctx.showCode(k.file, k.line);
    } else if (d.type) select(d.type);
    else if (d.group) {
      st.group = d.group;
      st.member = null;
      drawGroups();
      drawMembers();
    } else if (d.member) select(st.type, d.member);
    else if (d.proto) {
      st.proto = d.proto;
      drawRel();
    } else if (d.cls) select(d.cls, d.mem ?? null);
    else if (d.at) goto(d.at);
  };
  host.addEventListener("click", onClick);
  document.getElementById("side")?.addEventListener("click", (e) => {
    if (host.style.display !== "none") onClick(e);
  });
  return {
    async show() {
      await load();
      draw();
      if (st.type) describe();
      else ctx.info(`<h3>Class browser</h3><p>Layer, type, member group, member: each column narrows the next. \u25C7 is a protocol, \u25A0 a class, \u25AB a data record. The number beside a type is how many things implement it. The table below shows which implementor answers which member; click a square for that code.</p>`);
    },
    refresh() {
      if (cm) draw();
    },
    /** Read the model again (it changed under us) and redraw, keeping the selection if it still exists. */
    async reload() {
      await load(true);
      if (st.type && !byId.has(st.type)) {
        st.type = null;
        st.member = null;
      }
      draw();
      if (st.type) describe();
    },
    select,
    find(q) {
      const s = q.toLowerCase();
      const t = cm?.types.find((x) => x.name.toLowerCase() === s) ?? cm?.types.find((x) => x.name.toLowerCase().startsWith(s));
      if (t) select(t.id);
      return !!t;
    },
    state: () => ({ ...st, types: cm?.types.length ?? 0, rows: host.querySelectorAll("[data-type]").length, matrixRows: host.querySelectorAll("table.cb-m th.r").length, filled: host.querySelectorAll("table.cb-m td.y").length, live: live?.classes.length ?? 0 })
  };
}

// explorer/explorer-browser.ts
var $ = (id) => document.getElementById(id);
var esc3 = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
var mix = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
var css2 = (c) => `rgb(${c.map((x) => Math.round(Math.min(1, x) * 255)).join(",")})`;
var Bucket = class {
  pos = [];
  idx = [];
  box(min, max) {
    const b = this.pos.length / 3;
    for (let i = 0; i < 8; i++) this.pos.push(i & 1 ? max[0] : min[0], i & 2 ? max[1] : min[1], i & 4 ? max[2] : min[2]);
    for (const f of [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]) this.idx.push(b + f[0], b + f[1], b + f[2], b + f[0], b + f[2], b + f[3]);
  }
  /** A square prism from a to b. */
  rod(a, b, r) {
    const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const len = Math.hypot(...d);
    if (len < 1e-6) return;
    const ref = Math.abs(d[2]) / len < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const cross2 = (p, q) => [p[1] * q[2] - p[2] * q[1], p[2] * q[0] - p[0] * q[2], p[0] * q[1] - p[1] * q[0]];
    const unit = (p) => {
      const l = Math.hypot(...p);
      return [p[0] / l * r, p[1] / l * r, p[2] / l * r];
    };
    const u = unit(cross2(d, ref)), v = unit(cross2(d, u));
    const base2 = this.pos.length / 3;
    for (const p of [a, b]) for (const [su, sv] of [[1, 1], [-1, 1], [-1, -1], [1, -1]]) this.pos.push(p[0] + u[0] * su + v[0] * sv, p[1] + u[1] * su + v[1] * sv, p[2] + u[2] * su + v[2] * sv);
    for (let i = 0; i < 4; i++) {
      const j = (i + 1) % 4;
      this.idx.push(base2 + i, base2 + j, base2 + 4 + j, base2 + i, base2 + 4 + j, base2 + 4 + i);
    }
  }
  mesh(id, color) {
    return { id, positions: new Float32Array(this.pos), indices: new Uint32Array(this.idx), color, opacity: 1 };
  }
};
var Buckets = class {
  m = /* @__PURE__ */ new Map();
  get(c) {
    const k = c.map((x) => x.toFixed(3)).join();
    let e = this.m.get(k);
    if (!e) this.m.set(k, e = { b: new Bucket(), c });
    return e.b;
  }
  meshes() {
    return [...this.m].map(([k, e]) => e.b.mesh(k, e.c));
  }
};
async function main() {
  const model = await (await fetch("dist/model.json")).json();
  const lay = layout(model);
  const layerColor = new Map(model.layers.map((l) => [l.id, l.color]));
  const layerIndex = new Map(model.layers.map((l, i) => [l.id, i]));
  const modules = new Map(model.modules.map((m) => [m.id, m]));
  const slByPath = new Map(model.sl.map((s) => [s.path, s]));
  const outE = /* @__PURE__ */ new Map(), inE = /* @__PURE__ */ new Map();
  for (const e of model.edges) {
    (outE.get(e.from) ?? outE.set(e.from, []).get(e.from)).push(e);
    (inE.get(e.to) ?? inE.set(e.to, []).get(e.to)).push(e);
  }
  const isUp = (e) => layerIndex.get(modules.get(e.from).layer) < layerIndex.get(modules.get(e.to).layer);
  const upEdges = model.edges.filter(isUp);
  const managers = model.modules.flatMap((m) => (m.managers ?? []).map((g) => ({ ...g, module: m.id })));
  const litOf = (a) => {
    const s = new Set(a.modules);
    for (const p of a.sl) {
      s.add(`sl:${p}`);
      const parts = p.split(".");
      for (let n = parts.length - 1; n > 1; n--) s.add(`sl:${parts.slice(0, n).join(".")}`);
    }
    for (const g of managers) if (s.has(g.module)) {
      s.add(`manager:${g.name}`);
      for (const t of g.types) s.add(`type:${t}`);
    }
    return s;
  };
  const gpu = await initDevice();
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = preferred + "-srgb";
  const camera = new VtkCamera();
  const state = { selected: null, hover: null, solo: null, showUp: false, preset: "stack", mode: "layers" };
  const setPreset = (name, layer = null) => {
    const c = layer ? [0, 0, lay.plates.find((p) => p.layer === layer).z] : lay.center;
    const R = layer ? lay.radius * 0.72 : lay.radius;
    const dir = name === "top" ? [0, 0.02, 1] : name === "front" ? [0, 1, 0.04] : [-0.42, 1, 0.42];
    const n = Math.hypot(...dir), dist = R * (name === "stack" ? 4.1 : 3.6);
    camera.focalPoint = [...c];
    camera.position = [c[0] + dir[0] / n * dist, c[1] + dir[1] / n * dist, c[2] + dir[2] / n * dist];
    camera.viewUp = name === "top" ? [0, -1, 0] : [0, 0, 1];
    camera.viewAngle = 30;
    state.preset = name;
    drawAll();
  };
  const panes = [];
  const visible = (t) => !state.solo || t.layer === state.solo;
  const tileColor = (t, p) => {
    let c = layerColor.get(t.layer);
    if (t.kind !== "module") c = mix(c, [1, 1, 1], 0.3);
    if (p.lit && !p.lit.has(t.id)) c = mix(c, [0.07, 0.08, 0.11], 0.86);
    if (t.id === state.selected) c = [1, 1, 1];
    else if (t.id === state.hover) c = mix(c, [1, 1, 1], 0.45);
    return c;
  };
  const top = (t) => [(t.min[0] + t.max[0]) / 2, (t.min[1] + t.max[1]) / 2, t.max[2]];
  const bottom = (t) => [(t.min[0] + t.max[0]) / 2, (t.min[1] + t.max[1]) / 2, t.min[2]];
  const shownEdges = () => {
    const out = [];
    const RED = [1, 0.22, 0.2];
    const sel = state.selected;
    if (sel && modules.has(sel)) {
      for (const e of outE.get(sel) ?? []) out.push({ a: e.from, b: e.to, c: isUp(e) ? RED : [0.45, 0.72, 1] });
      for (const e of inE.get(sel) ?? []) out.push({ a: e.from, b: e.to, c: isUp(e) ? RED : [1, 0.74, 0.32] });
    }
    if (sel?.startsWith("manager:")) {
      const g = managers.find((x) => `manager:${x.name}` === sel);
      for (const t of g?.types ?? []) out.push({ a: sel, b: `type:${t}`, c: [0.8, 0.6, 1] });
    }
    if (sel?.startsWith("type:")) {
      for (const g of managers) if (g.types.includes(sel.slice(5))) out.push({ a: `manager:${g.name}`, b: sel, c: [0.8, 0.6, 1] });
    }
    if (state.showUp) {
      for (const e of upEdges) if (e.from !== sel && e.to !== sel) out.push({ a: e.from, b: e.to, c: RED });
    }
    return out;
  };
  const rebuild = (p) => {
    const bk = new Buckets();
    for (const pl of lay.plates) {
      if (state.solo && pl.layer !== state.solo) continue;
      const c = mix(layerColor.get(pl.layer), [0.07, 0.08, 0.11], 0.45), w = 5;
      const [x0, y0] = pl.min, [x1, y1] = pl.max, z0 = pl.min[2], z1 = pl.max[2];
      const b = bk.get(c);
      b.box([x0, y0, z0], [x1, y0 + w, z1]);
      b.box([x0, y1 - w, z0], [x1, y1, z1]);
      b.box([x0, y0, z0], [x0 + w, y1, z1]);
      b.box([x1 - w, y0, z0], [x1, y1, z1]);
    }
    for (const g of lay.groups) if (!state.solo || g.layer === state.solo) bk.get(mix(layerColor.get(g.layer), [0.07, 0.08, 0.11], 0.8)).box(g.min, g.max);
    for (const t of lay.tiles) if (visible(t)) bk.get(tileColor(t, p)).box(t.min, t.max);
    for (const e of shownEdges()) {
      const a = lay.byId.get(e.a), b = lay.byId.get(e.b);
      if (!a || !b || !visible(a) || !visible(b)) continue;
      const down = a.max[2] > b.max[2];
      bk.get(e.c).rod(a.layer === b.layer ? top(a) : down ? bottom(a) : top(a), a.layer === b.layer ? top(b) : down ? top(b) : bottom(b), 1.6);
    }
    p.scene.setMeshes(bk.meshes());
  };
  const labels = (p) => {
    const dpr = p.canvas.width / Math.max(1, p.canvas.clientWidth);
    const ctx = p.over.getContext("2d"), w = p.canvas.width, h2 = p.canvas.height;
    ctx.clearRect(0, 0, w, h2);
    ctx.textBaseline = "middle";
    for (const pl of lay.plates) {
      if (state.solo && pl.layer !== state.solo) continue;
      const s = camera.worldToDisplay([pl.max[0], pl.max[1], pl.max[2]], w, h2);
      if (s.depth <= 0) continue;
      ctx.font = `700 ${17 * dpr}px system-ui, sans-serif`;
      ctx.textAlign = "left";
      ctx.fillStyle = css2(mix(layerColor.get(pl.layer), [1, 1, 1], 0.25));
      ctx.fillText(pl.name, s.x + 8 * dpr, s.y);
    }
    const cand = [];
    for (const t of lay.tiles) {
      if (!visible(t)) continue;
      const a = camera.worldToDisplay([t.min[0], (t.min[1] + t.max[1]) / 2, t.max[2]], w, h2);
      const b = camera.worldToDisplay([t.max[0], (t.min[1] + t.max[1]) / 2, t.max[2]], w, h2);
      if (a.depth <= 0 || b.depth <= 0) continue;
      const wpx = Math.abs(a.x - b.x), special = t.id === state.selected || t.id === state.hover;
      const lit = !p.lit || p.lit.has(t.id);
      if (!special && (!lit || wpx < (p.lit ? 26 : 40) * dpr)) continue;
      cand.push({ t, x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, wpx, pri: special ? 1e6 : wpx });
    }
    cand.sort((a, b) => b.pri - a.pri);
    ctx.textAlign = "center";
    for (const c of cand.slice(0, 220)) {
      const special = c.t.id === state.selected || c.t.id === state.hover;
      const size = (special ? 15 : Math.max(11, Math.min(14, c.wpx / dpr / 6))) * dpr;
      ctx.font = `${special ? 600 : 500} ${size}px system-ui, sans-serif`;
      let text = c.t.label;
      if (!special) while (text.length > 3 && ctx.measureText(text).width > c.wpx * 0.96) text = text.slice(0, -2) + "\u2026".slice(0, text.endsWith("\u2026") ? 0 : 1);
      if (special) {
        const m = ctx.measureText(text).width;
        ctx.fillStyle = "#0b0d12d9";
        ctx.fillRect(c.x - m / 2 - 5 * dpr, c.y - size * 0.8, m + 10 * dpr, size * 1.6);
      }
      ctx.fillStyle = c.t.id === state.selected && !special ? "#000" : special ? "#fff" : "#0b0d12";
      ctx.fillText(text, c.x, c.y);
    }
  };
  const makePane = (host) => {
    const el = document.createElement("div");
    el.className = "pane";
    const canvas = document.createElement("canvas"), over = document.createElement("canvas"), title = document.createElement("div");
    over.className = "over";
    title.className = "pane-title";
    el.append(canvas, over, title);
    host.append(el);
    const ctx = canvas.getContext("webgpu");
    ctx.configure({ device: gpu.device, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
    const scene = new SceneRenderer(gpu, srgb);
    const r = lay.radius * 1.2;
    scene.build([new FiducialField([{ center: [-r, -r, -r * 0.4], radius: 0.01, color: [0, 0, 0, 0] }, { center: [r, r, lay.center[2] * 2 + r * 0.4], radius: 0.01, color: [0, 0, 0, 0] }])]);
    scene.setBackground(0.045, 0.05, 0.07);
    const p = { el, canvas, over, scene, app: null, lit: null, title };
    const a3d = mountAdaptive3d({
      scene: () => scene,
      view: () => ctx.getCurrentTexture().createView({ format: srgb }),
      size: () => ({ w: canvas.width, h: canvas.height }),
      setCamera: (s, w, h2) => s.setCamera(camera.position, camera.focalPoint, camera.viewUp, camera.viewAngle, w, h2),
      gpu,
      onFrame: () => labels(p)
    });
    p.draw = () => a3d.draw();
    new ResizeObserver(() => {
      const dpr = Math.min(2, devicePixelRatio || 1);
      const w = Math.max(2, Math.floor(el.clientWidth * dpr)), h2 = Math.max(2, Math.floor(el.clientHeight * dpr));
      if (canvas.width === w && canvas.height === h2) return;
      canvas.width = over.width = w;
      canvas.height = over.height = h2;
      a3d.renderSettled(true);
      labels(p);
    }).observe(el);
    const at = (e) => {
      const b = canvas.getBoundingClientRect(), sx = canvas.width / b.width, sy = canvas.height / b.height;
      const q = camera.displayToWorldAtDepth((e.clientX - b.left) * sx, (e.clientY - b.top) * sy, 1, canvas.width, canvas.height);
      const d = [q[0] - camera.position[0], q[1] - camera.position[1], q[2] - camera.position[2]];
      return pickTile(lay.tiles.filter(visible), camera.position, d);
    };
    let down = null;
    canvas.addEventListener("pointerdown", (e) => {
      down = { x: e.clientX, y: e.clientY };
    });
    canvas.addEventListener("pointermove", (e) => {
      if (e.buttons) return;
      const id = at(e)?.id ?? null;
      if (id !== state.hover) {
        state.hover = id;
        canvas.style.cursor = id ? "pointer" : "";
        redraw();
      }
    });
    canvas.addEventListener("pointerup", (e) => {
      if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) select(at(e)?.id ?? null);
      down = null;
    });
    canvas.addEventListener("pointerleave", () => {
      if (state.hover) {
        state.hover = null;
        redraw();
      }
    });
    attachCameraControls(canvas, camera, { onChange: drawAll });
    panes.push(p);
    return p;
  };
  const redraw = () => {
    if (state.mode === "stack") for (const p of panes) {
      rebuild(p);
      p.draw();
    }
    else if (state.mode === "classes") classes.refresh();
    else flat.refresh();
  };
  function drawAll() {
    for (const p of panes) p.draw();
  }
  const usedBy = (id) => model.apps.filter((a) => litOf(a).has(id)).map((a) => a.name);
  const link = (id, text) => `<a data-sel="${esc3(id)}">${esc3(text ?? lay.byId.get(id)?.label ?? id)}</a>`;
  const chip = (layer) => {
    const l = model.layers.find((x) => x.id === layer);
    return `<span class="chip" style="background:${css2(l.color)}">${esc3(l.name)}</span>`;
  };
  const list = (title, items2) => items2.length ? `<h4>${title} <span class="n">${items2.length}</span></h4><div class="links">${items2.join(" ")}</div>` : "";
  let shownFile = "";
  async function showCode(file, line = 1, marks = /* @__PURE__ */ new Map()) {
    const pre = $("code");
    if (file !== shownFile) {
      const res = await fetch("src/" + encodeURI(file));
      const text = res.ok ? await res.text() : `(could not read ${file})`;
      shownFile = file;
      pre.innerHTML = text.split("\n").map((l, i) => `<div id="L${i + 1}"><span class="ln">${i + 1}</span>${esc3(l) || " "}</div>`).join("");
      $("code-title").textContent = file;
    }
    for (const d of pre.querySelectorAll(".hit, .go")) {
      d.classList.remove("hit", "go");
      d.removeAttribute("data-sel");
    }
    for (const [n, id] of marks) {
      const d = pre.querySelector(`#L${n}`);
      if (d) {
        d.classList.add("go");
        d.dataset.sel = id;
      }
    }
    const target = pre.querySelector(`#L${line}`);
    if (target) {
      if (line > 1) target.classList.add("hit");
      pre.scrollTop = Math.max(0, target.offsetTop - pre.clientHeight * 0.25);
    }
  }
  const marksFor = (file, text) => {
    const m = /* @__PURE__ */ new Map();
    for (const e of outE.get(file) ?? []) m.set(e.line, e.to);
    if (text && file.endsWith(".html")) text.split("\n").forEach((l, i) => {
      const hit = l.match(/\bsl((?:\.[A-Za-z_]\w*)+)/);
      if (!hit) return;
      const parts = hit[1].slice(1).split(".");
      for (let n = parts.length; n > 0; n--) {
        const p = "sl." + parts.slice(0, n).join(".");
        if (slByPath.has(p)) {
          m.set(i + 1, `sl:${p}`);
          break;
        }
      }
    });
    return m;
  };
  async function describe() {
    const id = state.selected, info = $("info");
    const t = id ? lay.byId.get(id) : null;
    if (!t) {
      const p = panes.find((x) => x.app) ?? null;
      if (!p?.app) {
        info.innerHTML = `<h3>SlicerLive architecture</h3><p>${model.modules.length} modules, ${model.edges.length} imports, ${model.sl.length} sl members, ${model.nodeTypes.length} node types. Extracted from the code ${esc3(model.generated.slice(0, 16).replace("T", " "))}.</p><p>Click a block for its code and its imports. Pick an app to light what it uses, and a second to compare. Click a layer name to see it alone. Hatched blocks are v0: demos from before the shared API.</p>` + (model.missing.length ? `<h4>Imports that do not resolve <span class="n">${model.missing.length}</span></h4>` + model.missing.map((m) => `<div class="bad">${esc3(m.from)}:${m.line} \u2192 ${esc3(m.spec)}</div>`).join("") : "");
        return;
      }
      const a = p.app, per = model.layers.map((l) => [l, a.modules.filter((m) => modules.get(m).layer === l.id).length]).filter(([, n]) => n).reverse();
      info.innerHTML = `<h3>${esc3(a.name)}</h3><p>${a.modules.length} modules reached from <code>${esc3(a.entry)}</code></p><table>${per.map(([l, n]) => `<tr><td>${chip(l.id)}</td><td class="n">${n}</td></tr>`).join("")}</table>` + list("sl members used", a.sl.map((s) => link(`sl:${s}`, s))) + (a.missing.length ? `<h4>Imports that do not resolve</h4>` + a.missing.map((m) => `<div class="bad">${esc3(m)}</div>`).join("") : "");
      const text = await (await fetch("src/" + encodeURI(a.entry))).text().catch(() => "");
      await showCode(a.entry, 1, marksFor(a.entry, text));
      return;
    }
    const apps = usedBy(t.id), appsHtml = `<h4>Used by</h4><p>${apps.length ? apps.map(esc3).join(", ") : "none of the named apps"}</p>`;
    if (t.kind === "module") {
      const m = modules.get(t.id);
      const out = (outE.get(t.id) ?? []).map((e) => `<span class="${isUp(e) ? "bad" : ""}">${link(e.to)}</span>`);
      const inn = (inE.get(t.id) ?? []).map((e) => `<span class="${isUp(e) ? "bad" : ""}">${link(e.from)}</span>`);
      info.innerHTML = `<h3>${esc3(t.label)}</h3><p><code>${esc3(t.id)}</code></p><p>${chip(m.layer)} ${esc3(m.kind)}${m.fieldKind ? ` \xB7 field kind <code>${esc3(m.fieldKind)}</code>` : ""} \xB7 ${m.lines} lines${m.gen ? ` \xB7 <b>${m.gen}</b>${m.gen === "v0" ? " (a demo from before the shared API)" : ""}` : ""}</p>` + appsHtml + (m.exports.length ? `<h4>Exports <span class="n">${m.exports.length}</span></h4>` + m.exports.map((x) => `<div class="exp" data-line="${x.line}" title="${esc3(x.doc)}"><i>${esc3(x.kind)}</i> ${esc3(x.name)}</div>`).join("") : "") + list("Imports", out) + list("Imported by", inn);
      await showCode(t.id, 1, marksFor(t.id));
    } else if (t.kind === "sl") {
      const s = slByPath.get(t.id.slice(3));
      info.innerHTML = `<h3>${esc3(s.path)}${s.call ? "()" : ""}</h3><p>${chip("api")} ${s.call ? "method" : s.readonly ? "read-only" : "property"} \xB7 <code>${esc3(s.type)}</code></p><p>${esc3(s.doc)}</p>` + appsHtml;
      await showCode("api/sl.d.ts", s.line);
    } else if (t.kind === "manager") {
      const g = managers.find((x) => `manager:${x.name}` === t.id);
      info.innerHTML = `<h3>${esc3(g.name)}</h3><p>${chip("core")} displayable manager (a view: reads nodes, never writes)</p>` + list("Observes node types", g.types.map((x) => link(`type:${x}`))) + appsHtml;
      await showCode(g.module, g.line);
    } else {
      const n = model.nodeTypes.find((x) => `type:${x.name}` === t.id);
      info.innerHTML = `<h3>${esc3(n.name)}</h3><p>${chip("mrson")} node type</p>` + list("Fields", n.fields.map((f) => `<code>${esc3(f)}</code>`)) + list("Observed by", managers.filter((g) => g.types.includes(n.name)).map((g) => link(`manager:${g.name}`))) + appsHtml;
    }
  }
  function select(id) {
    state.selected = id && lay.byId.has(id) ? id : null;
    const t = state.selected ? lay.byId.get(state.selected) : null;
    if (t && state.solo && t.layer !== state.solo) state.solo = null;
    redraw();
    describe();
    writeHash();
  }
  $("side").addEventListener("click", (e) => {
    const el = e.target.closest("[data-sel], [data-line]");
    if (el?.dataset.sel) select(el.dataset.sel);
    else if (el?.dataset.line) showCode(shownFile, +el.dataset.line, marksFor(shownFile));
  });
  const appSel = [$("appA"), $("appB")];
  const opts = model.apps.map((a) => `<option value="${a.id}">${esc3(a.name)}</option>`).join("");
  appSel[0].innerHTML = `<option value="">Whole architecture</option>` + opts;
  appSel[1].innerHTML = `<option value="">No comparison</option>` + opts;
  const first = makePane($("stage"));
  const flat = mountFlat($("flat"), {
    model,
    litA: () => first.lit,
    litB: () => second && appSel[1].value ? second.lit : null,
    litOf: (id) => litOf(model.apps.find((a) => a.id === id)),
    selected: () => state.selected,
    select: (id) => select(id),
    solo: () => state.solo,
    setSolo: (l) => {
      state.solo = l;
      syncLegend();
      redraw();
    },
    edges: shownEdges,
    isUp,
    info: (html) => {
      $("info").innerHTML = html;
    },
    chooseApp: (id) => {
      appSel[0].value = id;
      setMode("layers");
      applyApps();
    }
  });
  const syncLegend = () => {
    for (const x of $("legend").children) x.classList.toggle("on", x.dataset.layer === state.solo);
  };
  const classes = mountClassBrowser($("classes"), {
    model,
    lit: () => first.lit,
    showCode: (file, line) => {
      showCode(file, line, marksFor(file));
    },
    info: (html) => {
      $("info").innerHTML = html;
    },
    changed: () => writeHash()
  });
  function setMode(m) {
    state.mode = m;
    $("stage").style.display = m === "stack" ? "" : "none";
    $("flat").style.display = m === "stack" || m === "classes" ? "none" : "";
    $("classes").style.display = m === "classes" ? "" : "none";
    if (m === "classes") {
      for (const b of document.querySelectorAll("[data-mode]")) b.classList.toggle("on", b.dataset.mode === m);
      $("presets").style.display = "none";
      classes.show();
      writeHash();
      return;
    }
    $("presets").style.display = m === "stack" ? "" : "none";
    for (const b of document.querySelectorAll("[data-mode]")) b.classList.toggle("on", b.dataset.mode === m);
    if (m !== "stack") flat.show(m);
    else {
      for (const p of panes) rebuild(p);
      requestAnimationFrame(drawAll);
    }
    writeHash();
  }
  for (const b of document.querySelectorAll("[data-mode]")) b.onclick = () => setMode(b.dataset.mode);
  let second = null;
  const setApp = (p, id) => {
    p.app = model.apps.find((a) => a.id === id) ?? null;
    p.lit = p.app ? litOf(p.app) : null;
    p.title.textContent = p.app ? p.app.name : "";
  };
  const applyApps = () => {
    setApp(first, appSel[0].value);
    if (appSel[1].value && !second) second = makePane($("stage"));
    if (second) {
      setApp(second, appSel[1].value);
      second.el.style.display = appSel[1].value ? "" : "none";
    }
    redraw();
    describe();
    writeHash();
  };
  for (const s of appSel) s.onchange = applyApps;
  for (const b of document.querySelectorAll("[data-preset]")) b.onclick = () => {
    state.solo = null;
    redraw();
    setPreset(b.dataset.preset);
  };
  const up = $("up");
  $("upLabel").textContent = `Upward imports (${upEdges.length})`;
  up.onchange = () => {
    state.showUp = up.checked;
    redraw();
  };
  $("legend").innerHTML = [...model.layers].reverse().map((l) => `<button data-layer="${l.id}"><span class="sw" style="background:${css2(l.color)}"></span>${esc3(l.name)}</button>`).join("");
  $("legend").addEventListener("click", (e) => {
    const b = e.target.closest("[data-layer]");
    if (!b) return;
    state.solo = state.solo === b.dataset.layer ? null : b.dataset.layer;
    syncLegend();
    redraw();
    if (state.mode === "stack") setPreset(state.solo ? "top" : "stack", state.solo);
  });
  const find = $("find");
  find.oninput = () => {
    const q = find.value.trim().toLowerCase();
    if (q.length < 2) return;
    if (state.mode === "classes") {
      classes.find(q);
      return;
    }
    const hit = lay.tiles.find((t) => t.label.toLowerCase() === q) ?? lay.tiles.find((t) => t.label.toLowerCase().startsWith(q)) ?? lay.tiles.find((t) => t.id.toLowerCase().includes(q));
    if (hit) select(hit.id);
  };
  const writeHash = () => {
    const h2 = new URLSearchParams();
    if (state.mode !== "layers") h2.set("mode", state.mode);
    if (appSel[0].value) h2.set("app", appSel[0].value);
    if (appSel[1].value) h2.set("vs", appSel[1].value);
    if (state.selected) h2.set("sel", state.selected);
    const cs = classes.state();
    if (state.mode === "classes" && cs.type) {
      h2.set("cls", cs.type);
      if (cs.member) h2.set("mem", cs.member);
    }
    history.replaceState(null, "", "#" + h2.toString());
  };
  const h = new URLSearchParams(location.hash.slice(1));
  appSel[0].value = h.get("app") ?? "";
  appSel[1].value = h.get("vs") ?? "";
  setPreset("stack");
  applyApps();
  const cls0 = h.get("cls"), mem0 = h.get("mem");
  setMode(h.get("mode") ?? "layers");
  if (cls0) classes.show().then(() => classes.select(cls0, mem0));
  if (h.get("sel")) select(h.get("sel"));
  globalThis.__explorer = {
    state: () => ({
      modules: model.modules.length,
      tiles: lay.tiles.length,
      layoutHash: layoutHash(lay),
      selected: state.selected,
      hover: state.hover,
      solo: state.solo,
      panes: panes.map((p) => ({ app: p.app?.id ?? null, lit: p.lit?.size ?? null, w: p.canvas.width, h: p.canvas.height })),
      edges: shownEdges().length,
      upward: upEdges.length,
      codeFile: shownFile,
      codeHit: +(document.querySelector("#code .hit")?.id.slice(1) ?? 0)
    }),
    select,
    setPreset,
    setMode,
    flat,
    classes,
    mode: () => state.mode,
    /** Where a block's top centre falls in the first pane, in CSS pixels from the page corner. */
    screenOf: (id) => {
      const t = lay.byId.get(id);
      if (!t) return null;
      const c = first.canvas, b = c.getBoundingClientRect(), s = camera.worldToDisplay(top(t), c.width, c.height);
      return { x: b.left + s.x * b.width / c.width, y: b.top + s.y * b.height / c.height };
    },
    model,
    layout: lay
  };
  $("status").textContent = "";
}
main().catch((e) => {
  document.getElementById("status").textContent = String(e?.message ?? e);
  console.error(e);
});
//# sourceMappingURL=explorer.js.map
