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

// render/slice-renderer.ts
var DEFAULT_FORMAT = "rgba8unorm-srgb";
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
function slicerDefaultOffset01(orient, dims, ijkToRAS, rasLo, rasHi) {
  const b = BASES[orient];
  const nAbs = b.nDir.map(Math.abs);
  const n = nAbs[0] >= nAbs[1] && nAbs[0] >= nAbs[2] ? 0 : nAbs[1] >= nAbs[2] ? 1 : 2;
  const a = ijkAxisForRasAxis(ijkToRAS, n);
  const m = Math.floor((dims[a] - 1) / 2);
  const ijk = [(dims[0] - 1) / 2, (dims[1] - 1) / 2, (dims[2] - 1) / 2];
  ijk[a] = m;
  const ras = ijkToRAS[n * 4 + 0] * ijk[0] + ijkToRAS[n * 4 + 1] * ijk[1] + ijkToRAS[n * 4 + 2] * ijk[2] + ijkToRAS[n * 4 + 3];
  const span = rasHi[n] - rasLo[n];
  return span === 0 ? 0.5 : (ras - rasLo[n]) / span;
}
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
  constructor(gpu, format = DEFAULT_FORMAT) {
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
  offset01Along(orient, ras) {
    const n = this.basisOf(orient).nDir;
    const { lo, hi } = this.extentAlong(n);
    return Math.max(0, Math.min(1, (dot3(ras, n) - lo) / Math.max(hi - lo, 1e-6)));
  }
  /** Slide a RAS point along the plane's current normal, only if needed, so that its scrub position
   *  lies inside the volume — the mm-space form of setPlane's 0..1 clamp, for a caller stepping a
   *  focus point through the slices of an anatomical OR oblique basis. In-plane coordinates are kept. */
  clampAlongNormal(orient, ras) {
    const n = this.basisOf(orient).nDir;
    const { lo, hi } = this.extentAlong(n);
    const have = dot3(ras, n), want = Math.max(lo, Math.min(hi, have));
    return [ras[0] + n[0] * (want - have), ras[1] + n[1] * (want - have), ras[2] + n[2] * (want - have)];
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
  panByPixels(orient, dxPx, dyPx, w, h) {
    const z = this.viewState[orient].zoom;
    const { uS0, vS0 } = this.fitUV(orient, w / h);
    const uS = uS0 / z, vS = vS0 / z;
    this.viewState[orient].panU -= dxPx / w * uS;
    this.viewState[orient].panV += dyPx / h * vS;
  }
  /** Zoom by `factor` (>1 zooms in) about a pivot (u,v in [0,1]); the pivot point stays fixed. */
  zoomAbout(orient, factor, pu, pv, w, h) {
    const vs = this.viewState[orient];
    const { uS0, vS0 } = this.fitUV(orient, w / h);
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
    const ras = [
      c[0] + b.uDir[0] * (u - 0.5) * uS + b.vDir[0] * (0.5 - v) * vS,
      c[1] + b.uDir[1] * (u - 0.5) * uS + b.vDir[1] * (0.5 - v) * vS,
      c[2] + b.uDir[2] * (u - 0.5) * uS + b.vDir[2] * (0.5 - v) * vS
    ];
    return applyMat4(this.p2t, ras);
  }
  /** Project a RAS point onto a plane's view: returns u,v in [0,1] (y down, matching the
   *  rendered pixels for a viewport of aspect w/h) and the signed distance (mm) from the
   *  point to the plane along its normal. Inverse of viewToTex; used to place 2D markup
   *  glyphs and hit-test clicks on them. */
  rasToView(orient, offset01, ras, aspectWH) {
    const { b, c, uS, vS } = this.frameFor(orient, offset01, aspectWH);
    const d = [ras[0] - c[0], ras[1] - c[1], ras[2] - c[2]];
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
  drawInto(view, w, h) {
    const { b, c, uS, vS } = this.frameFor(this.orient, this.offset01, w / h);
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
    this.u[33] = h;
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
  renderToView(view, w, h) {
    this.drawInto(view, w, h);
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
  ensureLow(w, h) {
    this.ensureBlit();
    if (this.lowTex && this.lowW === w && this.lowH === h) return;
    this.lowTex?.destroy();
    this.lowTex = this.dev.createTexture({ size: [w, h], format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.lowView = this.lowTex.createView();
    this.lowW = w;
    this.lowH = h;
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
  async renderToRGBA(w, h) {
    const target = this.dev.createTexture({ size: [w, h], format: this.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    this.drawInto(target.createView(), w, h);
    const bpr = Math.ceil(w * 4 / 256) * 256;
    const buf = this.dev.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: target }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: h }, [w, h]);
    this.dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buf.getMappedRange());
    const out = new Uint8Array(w * h * 4);
    for (let y = 0; y < h; y++) out.set(padded.subarray(y * bpr, y * bpr + w * 4), y * w * 4);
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
function ijkAxisForRasAxis2(ijkToRAS, rasAxis) {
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
  const a = ijkAxisForRasAxis2(ijkToRAS, n);
  return Math.hypot(ijkToRAS[a], ijkToRAS[4 + a], ijkToRAS[8 + a]);
}
function sliceBoundsFor(orient, rasLo, rasHi) {
  const { axis, sign } = NORMAL[orient];
  return sign > 0 ? [rasLo[axis], rasHi[axis]] : [-rasHi[axis], -rasLo[axis]];
}
function offset01ToMm(orient, offset01, rasLo, rasHi) {
  const { axis, sign } = NORMAL[orient];
  return sign * (rasLo[axis] + offset01 * (rasHi[axis] - rasLo[axis]));
}
function mmToOffset01(orient, mm, rasLo, rasHi) {
  const { axis, sign } = NORMAL[orient];
  const ras = sign * mm;
  const span = rasHi[axis] - rasLo[axis];
  return span === 0 ? 0.5 : (ras - rasLo[axis]) / span;
}
var SliceInteractor = class {
  constructor(geom) {
    this.geom = geom;
  }
  setGeometry(g) {
    this.geom = g;
  }
  spacing(orient) {
    return sliceSpacingFor(orient, this.geom.ijkToRAS);
  }
  bounds(orient) {
    return sliceBoundsFor(orient, this.geom.rasLo, this.geom.rasHi);
  }
  /** vtkMRMLSliceIntersectionWidget::MoveSlice — returns the NEW offset01, or the
   *  unchanged one if the step would leave the slice bounds (Slicer rejects, not clamps). */
  moveSlice(orient, offset01, deltaMm) {
    const { rasLo, rasHi } = this.geom;
    const cur = offset01ToMm(orient, offset01, rasLo, rasHi);
    const next = cur + deltaMm;
    const [lo, hi] = this.bounds(orient);
    if (next < lo || next > hi) return offset01;
    return mmToOffset01(orient, next, rasLo, rasHi);
  }
  incrementSlice(orient, offset01) {
    return this.moveSlice(orient, offset01, this.spacing(orient));
  }
  decrementSlice(orient, offset01) {
    return this.moveSlice(orient, offset01, -this.spacing(orient));
  }
  /** Map a wheel event to a step. Returns the new offset01. */
  wheel(orient, offset01, forward) {
    return forward ? this.incrementSlice(orient, offset01) : this.decrementSlice(orient, offset01);
  }
  /** Slicer's slice-view keyboard bindings. Returns the new offset01 (unchanged if the
   *  key isn't a stepping key). `key` is a DOM KeyboardEvent.key value. */
  key(orient, offset01, key) {
    switch (key) {
      case "f":
      case "F":
      case "ArrowRight":
      case "ArrowUp":
        return this.incrementSlice(orient, offset01);
      case "b":
      case "B":
      case "ArrowLeft":
      case "ArrowDown":
        return this.decrementSlice(orient, offset01);
      default:
        return offset01;
    }
  }
  /** True if this key is one Slicer's slice view consumes for stepping. */
  static isStepKey(key) {
    return ["f", "F", "b", "B", "ArrowRight", "ArrowLeft", "ArrowUp", "ArrowDown"].includes(key);
  }
};

// render/scene-renderer.ts
var DEFAULT_FORMAT2 = "rgba8unorm-srgb";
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
  constructor(gpu, format = DEFAULT_FORMAT2) {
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
var SegmentField = class {
  kind = "seg";
  bindingCount;
  // 1 (value texture) + 1 when an sdf attr (opacity) texture is bound
  clippable;
  tex;
  attrTex;
  // sdf per-voxel attributes (.r = opacity)
  p2t;
  box;
  color;
  opacity;
  shade;
  bandMm;
  stepMm;
  mode;
  colorFromTex;
  interfaceMode;
  voxelMm = 1;
  providesSkip;
  /** The band-limited SOLID path: sdf mode, outer boundary, with the attr texture that carries the
   *  band-limited label field. This is the only variant that uses the interval crossing test. */
  outerSolid;
  /** Interval sampling (Field): the shader is handed the ray distance back to THIS field's previous
   *  sample, so consecutive intervals tile the ray exactly — what makes the crossing test immune to
   *  the per-step ray jitter and to an empty-space leap. */
  intervalSampling;
  constructor(tex, dims, spacing, opts) {
    this.tex = tex;
    const center = opts.center ?? [0, 0, 0];
    let voxelMm;
    if (opts.ijkToRAS) {
      this.p2t = patientToTextureFromIjkToRAS(opts.ijkToRAS, dims);
      this.box = volumeAABBFromIjkToRAS(opts.ijkToRAS, dims);
      voxelMm = Math.min(...spacingFromIjkToRAS(opts.ijkToRAS));
    } else {
      this.p2t = patientToTexture(dims, spacing, center);
      this.box = volumeAABB(dims, spacing, center);
      voxelMm = Math.min(...spacing);
    }
    this.color = opts.color;
    this.opacity = opts.opacity ?? 1;
    this.shade = opts.shade ?? [0.2, 0.85, 0.3, 32];
    this.bandMm = opts.bandMm ?? voxelMm;
    this.stepMm = opts.sampleStepMm ?? Math.max(0.5 * voxelMm, 0.1);
    this.clippable = opts.clippable ?? true;
    this.voxelMm = voxelMm;
    this.mode = opts.mode ?? "iso";
    this.providesSkip = this.mode === "sdf";
    this.colorFromTex = opts.colorFromTexture ?? false;
    this.interfaceMode = this.mode === "sdf" && (opts.interfaceMode ?? false);
    this.attrTex = this.mode === "sdf" ? opts.attrTexture : void 0;
    this.bindingCount = this.attrTex ? 2 : 1;
    this.outerSolid = this.mode === "sdf" && !this.interfaceMode && !!this.attrTex;
    this.intervalSampling = this.outerSolid;
  }
  /** Field-level opacity (multiplies every segment's per-label opacity in the shader). Live global
   *  segmentation opacity — the caller does scene.syncUniforms() + redraw to apply. */
  setOpacity(o) {
    this.opacity = Math.max(0, Math.min(1, o));
  }
  /** Render the sdf field as VOXEL CUBES instead of its smooth iso-surface (sdf mode only).
   *  What "no smoothing" should mean for a labelmap: one cube per voxel, flat-shaded per face. */
  setVoxelMode(on) {
    this.voxelMode = on;
  }
  voxelMode = false;
  /** Reconstruction width σ (VOXELS) of the band-limited label field the sdf surface is the 0.5
   *  level set of. The field itself is baked by JfaSdfBaker (attr.b); the renderer only needs σ to
   *  keep the sphere-trace skip from leaping over a surface that has moved off the sharp one.
   *  Caller does scene.syncUniforms(). */
  setSmoothingVox(sigmaVoxels) {
    this.sigmaVox = Math.max(0, sigmaVoxels);
  }
  sigmaVox = 0;
  uniformFloats() {
    return 36;
  }
  // mat4(16) + color(4) + shade(4) + params(4) + bmin(4) + bmax(4)
  aabb() {
    return this.box;
  }
  sampleStep() {
    return this.stepMm;
  }
  setTexture(tex, destroyPrev = true) {
    if (destroyPrev && this.tex !== tex) this.tex.destroy();
    this.tex = tex;
  }
  /** Empty-space skip for "sdf" mode: the texture .a is a TRUE distance-to-surface (mm), so the ray can
   *  leap |sdf| minus the shell band toward the surface — sphere tracing. A one-voxel safety margin
   *  absorbs the JFA distance approximation so the leap never overshoots a thin shell (image unchanged,
   *  just far fewer march steps). Self-contained (no dependency on the sampling fns' emission order). */
  skipWGSL(s) {
    return (
      /* wgsl */
      `
fn skip_seg${s}(wp : vec3<f32>) -> f32 {
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) {
    // OUTSIDE the SDF grid: leap only to the seg's AABB (a contract-valid lower bound), never past it.
    let cen = (u_material.seg${s}_bmin.xyz + u_material.seg${s}_bmax.xyz) * 0.5;
    let ext = (u_material.seg${s}_bmax.xyz - u_material.seg${s}_bmin.xyz) * 0.5;
    let q = abs(transform_point_seg${s}(wp) - cen) - ext;
    return max(0.0, length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0));
  }
  let sd = textureSampleLevel(t_seg${s}, s_lin, t, 0.0).a;                      // SIGNED distance to the labelmap surface (mm)
  // An UNSEEDED voxel \u2014 one the jump flood never reached a seed from \u2014 reports 1e3 mm. That is not a
  // distance, it is "unknown", and leaping on it sails through whatever surface is really there,
  // which is how a partial re-flood used to come back as a flat cut across the shell. No real SDF
  // grid here spans 500 mm, so treat anything beyond that as unknown and march instead of leaping.
  if (abs(sd) > 500.0) { return 0.0; }
  // params.w = \u03C3 in mm. The rendered surface is the band-limited field's 0.5 level set, which sits
  // within ~\u03C3 of this sharp one, so the leap has to stop that much short of it or a \u03C3-wide feature
  // can be jumped clean over.
  var leap = max(0.0, abs(sd) - u_material.seg${s}_params.x - u_material.seg${s}_params.y - u_material.seg${s}_params.w);
${this.clippable && this.outerSolid ? `  // INSIDE the solid, a clip plane is a surface too (the cut face). Leaping on |sd| alone would sail
  // past it \u2014 the ray enters through the clip, sees a big interior distance, and jumps to the far
  // wall, so the cap never gets sampled. Clamp the leap to the nearest plane while inside.
  if (sd < 0.0) {
    let ccount = u32(u_material.clip_count.x);
    for (var ci = 0u; ci < ccount; ci = ci + 1u) {
      let cp = u_material.clip_planes[ci];
      leap = min(leap, abs(dot(wp, cp.xyz) + cp.w));
    }
  }` : ``}
  return leap;
}`
    );
  }
  structMembers(s) {
    return [
      `  seg${s}_p2t : mat4x4<f32>,`,
      `  seg${s}_color : vec4<f32>,`,
      // rgb, opacity
      `  seg${s}_shade : vec4<f32>,`,
      // ka, kd, ks, shininess
      `  seg${s}_params : vec4<f32>,`,
      // band_mm, voxel_mm, voxel_cubes, smoothing_mm
      `  seg${s}_bmin : vec4<f32>,`,
      // aabb min (RAS) — for a contract-valid skip outside the texture
      `  seg${s}_bmax : vec4<f32>,`
    ].join("\n");
  }
  declareBindings(s, base) {
    const value = `@group(0) @binding(${base}) var t_seg${s} : texture_3d<f32>;`;
    return this.attrTex ? `${value}
@group(0) @binding(${base + 1}) var t_attr${s} : texture_3d<f32>;` : value;
  }
  samplingWGSL(s) {
    if (this.mode === "sdf") {
      return (
        /* wgsl */
        `
fn v_seg${s}(wp : vec3<f32>) -> f32 {   // signed distance (mm)
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return 1e3; }   // far outside \u2192 culled
  return textureSampleLevel(t_seg${s}, s_lin, t, 0.0).a;
}
fn vgrad_seg${s}(wp : vec3<f32>) -> f32 {   // signed distance for the NORMAL finite-difference
  // A gradient tap that steps just outside the (padded) SDF texture must read BACKGROUND, not the
  // out-of-volume cull sentinel (1e3) \u2014 a huge sentinel would fabricate an enormous fake gradient that
  // points out through the volume face and unlights the surface (black speckle at the seg/boundary
  // interface). Clamp to the texture edge: with the padded grid that edge IS background, so the normal
  // near a cap stays correct. This is the "artificial background boundary sample" for the normal.
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = clamp(t4.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  return textureSampleLevel(t_seg${s}, s_lin, t, 0.0).a;
}
fn col_seg${s}(wp : vec3<f32>) -> vec3<f32> {   // per-label colour of the nearest region
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return vec3<f32>(0.0); }
  let pm = textureSampleLevel(t_seg${s}, s_lin, t, 0.0).rgb;   // PREMULTIPLIED (rgb\xB7opacity)${this.attrTex ? `
  let a = textureSampleLevel(t_attr${s}, s_lin, t, 0.0).r;      // per-segment opacity (crisp) \u2014 un-premultiply to the true colour, so a hidden neighbour's colour doesn't bleed in
  return pm / max(a, 1e-3);` : `
  return pm;`}
}${this.attrTex ? `
fn attr_seg${s}(wp : vec3<f32>) -> vec2<f32> {   // per-segment (.x = opacity, .y = shading mode)
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return vec2<f32>(0.0); }
  return textureSampleLevel(t_attr${s}, s_lin, t, 0.0).rg;
}` : ""}${this.interfaceMode && this.attrTex ? `
fn bdist_seg${s}(wp : vec3<f32>) -> f32 {   // SMOOTHED interface distance from attr.b (interface mode)
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = clamp(t4.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  return textureSampleLevel(t_attr${s}, s_lin, t, 0.0).b;
}
fn pres_seg${s}(wp : vec3<f32>) -> f32 {   // CRISP in-segment presence (attr.a), linear-sampled for ~1-voxel AA
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return 0.0; }
  return textureSampleLevel(t_attr${s}, s_lin, t, 0.0).a;
}` : ""}${this.outerSolid ? `
fn pfield_seg${s}(wp : vec3<f32>) -> f32 {
  // THE BAND-LIMITED LABEL FIELD: p = G_\u03C3 * 1(label != 0), carried in attr.b (JfaSdfBaker finalize
  // writes the 0/1 indicator there, the attr blur low-passes it at the smoothing \u03C3). Clamped to the
  // texture edge so a gradient tap just outside the padded grid reads real background instead of a
  // cull sentinel. The surface is the p = 0.5 level set of this, and nothing else.
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = clamp(t4.xyz, vec3<f32>(0.0), vec3<f32>(1.0));
  return textureSampleLevel(t_attr${s}, s_lin, t, 0.0).b;
}` : ""}${this.interfaceMode ? `
fn g1_seg${s}(c : f32, wp : vec3<f32>, dir : vec3<f32>, h : f32) -> f32 {
  // One-sided difference of the SMOOTH interface distance along dir, picking the STEEPER side. The
  // unsigned distance has a V-crease at the surface: a central difference straddling it cancels (fake
  // zero gradient \u2192 degenerate normal). Taking the steeper one-sided difference follows the true \xB11
  // slope AWAY from the interface, so the normal stays well-defined right at the shell \u2014 computed on
  // the fly only at shell samples, no stored normal. Uses the blurred distance (attr.b) so the normal
  // is smooth (no JFA facets); the SHARP sdfTex.a still drives shell membership (surface stays at 0).
  let dp = bdist_seg${s}(wp + dir * h) - c;
  let dm = c - bdist_seg${s}(wp - dir * h);
  return select(dm, dp, abs(dp) > abs(dm)) / h;
}` : ""}
// VOXEL CUBES (params.z): the labelmap AS SEGMENTED, one cube per voxel, flat-shaded per face.
//
// This exists because reading the distance field with LINEAR sampling cannot produce it. The zero
// level set of a Euclidean distance field is a smooth surface, and its gradient \u2014 the shading
// normal \u2014 has RIDGES along the medial lines where the distances from neighbouring source voxels
// meet. Turning the blur off therefore does not reveal voxels; it reveals those ridges, which is
// what "no smoothing" used to look like.
//
// So this path never interpolates: it reads the same texture with textureLoad at the voxel the
// sample falls in. That voxel is solid iff ITS OWN CENTRE is inside (.a < 0), the surface is the
// cube faces of the solid voxels, and the normal is the face normal \u2014 constant across each face,
// which is what makes a face read as a face. A face whose neighbour is also solid is interior and
// draws nothing, so the result is the outside of the voxel set, not a lattice.
//
// It is still the same ray-march through the same field: no geometry is built, and the opacity
// uses the same shell profile as the smooth path, measured to the cube face instead of to the
// iso-surface, so the opacity controls behave identically at every smoothing setting.
fn solid_seg${s}(ix : vec3<i32>) -> bool {
  // "Is this voxel part of the segmentation?" \u2014 which channel answers that depends on the field.
  // The signed (outer) field says it with the sign of the distance; the multi-material INTERFACE
  // field's distance is UNSIGNED (it measures to the nearest label change, not to the outside),
  // so there it is the crisp per-voxel presence in the attr texture that knows. Reading the sign
  // of an unsigned field is how voxel mode first came out completely empty on every nested
  // segmentation \u2014 which is every segmentation with a tumour inside an organ.
${this.interfaceMode && this.attrTex ? `  return textureLoad(t_attr${s}, ix, 0).a > 0.5;` : `  return textureLoad(t_seg${s}, ix, 0).a < 0.0;`}
}
fn voxels_seg${s}(wp : vec3<f32>, rd : vec3<f32>, band : f32, step : f32, seg_op : f32, op0 : f32) -> vec4<f32> {
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return vec4<f32>(0.0); }
  let dimsf = vec3<f32>(textureDimensions(t_seg${s}));
  let ci = floor(t * dimsf - vec3<f32>(0.5) + vec3<f32>(0.5));   // the voxel this sample is in
  let idx = vec3<i32>(ci);
  let me = textureLoad(t_seg${s}, idx, 0);
  if (!solid_seg${s}(idx)) { return vec4<f32>(0.0); }  // this voxel's centre is outside the segmentation
  // A face perpendicular to texture axis k has texture-space normal e_k; a normal maps from
  // texture to world by the TRANSPOSE of the world\u2192texture linear part (row k of p2t).
  let M = u_material.seg${s}_p2t;
  var rows = array<vec3<f32>, 3>(
    normalize(vec3<f32>(M[0][0], M[1][0], M[2][0])),
    normalize(vec3<f32>(M[0][1], M[1][1], M[2][1])),
    normalize(vec3<f32>(M[0][2], M[1][2], M[2][2])));
  var offs = array<vec3<i32>, 6>(
    vec3<i32>(1, 0, 0), vec3<i32>(-1, 0, 0), vec3<i32>(0, 1, 0),
    vec3<i32>(0, -1, 0), vec3<i32>(0, 0, 1), vec3<i32>(0, 0, -1));
  // Which faces of this cube are EXPOSED (their neighbour is outside)? Of those, shade the one
  // the ray meets most squarely. Picking the geometrically nearest face instead leaves the
  // surface stippled: a ray crossing near a cube's edge is often nearest an INTERIOR face, and
  // that sample then draws nothing even though the cube is visible there.
  let lim = vec3<i32>(dimsf) - vec3<i32>(1);
  var bestDot = -2.0;
  var n = vec3<f32>(0.0);
  var exposed = false;
  var open = array<bool, 6>(false, false, false, false, false, false);
  for (var f = 0; f < 6; f = f + 1) {
    if (solid_seg${s}(clamp(idx + offs[f], vec3<i32>(0), lim))) { continue; }   // interior face
    open[f] = true;
    exposed = true;
    let sgn = select(-1.0, 1.0, (f & 1) == 0);
    let nw = rows[f >> 1] * sgn;
    let dd = -dot(nw, rd);
    if (dd > bestDot) { bestDot = dd; n = nw; }
  }
  if (!exposed) { return vec4<f32>(0.0); }             // fully buried voxel \u2014 the shell is one cube thick
  // Which face did the ray actually come IN through? That \u2014 not the face most square to the
  // camera \u2014 is what makes a cube read as a cube: the step faces catch the light differently
  // from the faces around them, which is the whole visual signal that this is voxels. Slab
  // entry test in voxel space; if that face turns out to be interior (possible when the march
  // steps past a thin feature), fall back to the exposed face the ray meets most squarely.
  let rv = vec3<f32>(
    dot(vec3<f32>(M[0][0], M[1][0], M[2][0]), rd),
    dot(vec3<f32>(M[0][1], M[1][1], M[2][1]), rd),
    dot(vec3<f32>(M[0][2], M[1][2], M[2][2]), rd)) * dimsf;
  let r = t * dimsf - vec3<f32>(0.5) - ci;             // position within the voxel, [-0.5, 0.5]
  var tIn = -1e9;
  var face = -1;
  if (abs(rv.x) > 1e-6) { let tk = (-0.5 * sign(rv.x) - r.x) / rv.x; if (tk > tIn) { tIn = tk; face = select(1, 0, rv.x < 0.0); } }
  if (abs(rv.y) > 1e-6) { let tk = (-0.5 * sign(rv.y) - r.y) / rv.y; if (tk > tIn) { tIn = tk; face = select(3, 2, rv.y < 0.0); } }
  if (abs(rv.z) > 1e-6) { let tk = (-0.5 * sign(rv.z) - r.z) / rv.z; if (tk > tIn) { tIn = tk; face = select(5, 4, rv.z < 0.0); } }
  if (face >= 0 && open[face]) {
    n = rows[face >> 1] * select(-1.0, 1.0, (face & 1) == 0);
  }
${this.attrTex ? `  let at = textureLoad(t_attr${s}, idx, 0);
  let vop = at.r;                                      // per-segment opacity, this voxel's own
  let vcol = me.rgb / max(vop, 1e-3);                  // un-premultiply` : `  let vop = seg_op;
  let vcol = me.rgb;`}
  let T = clamp(op0 * vop, 0.0, 1.0);
  if (T <= 0.0) { return vec4<f32>(0.0); }
  // Optical depth calibrated so crossing ONE voxel accumulates exactly T \u2014 the cube-sized
  // equivalent of the shell profile the smooth path uses, so the opacity controls mean the same
  // thing at every smoothing setting.
  let vox = max(u_material.seg${s}_params.y, 1e-4);
  let rate = max(abs(dot(rd, n)), 1e-3);
  let tau = -log(1.0 - min(T, 0.9999)) * (step * rate) / vox;
  let op = 1.0 - exp(-tau);
  if (op <= 0.0004) { return vec4<f32>(0.0); }
  let ka = u_material.seg${s}_shade.x; let kd = u_material.seg${s}_shade.y;
  let ldn = max(dot(-rd, n), 0.0);
  // Faces need to differ in brightness by WHICH WAY THEY FACE, not by how square they are to the
  // camera. A head-lit cube surface viewed down one of its own axes has every visible face at the
  // same angle to the light, and with ka+kd \u2248 1 they all clip to the same flat colour \u2014 which is
  // exactly what "voxel mode" looked like before this: a flat silhouette with stepped edges.
  // A fixed overhead sky term (superior-facing brightest, inferior darkest, sides between) makes
  // each face of each cube read separately from any viewpoint, which is the whole point of the
  // mode. No specular: a highlight across flat faces reads as curvature.
  let sky = 0.55 + 0.45 * clamp(0.5 + 0.5 * n.z, 0.0, 1.0);
  var lit = vcol * sky * (ka + kd * ldn);
  lit = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * op, op);
}
// Surface contribution at wp: a crisp Phong surface. Weighted by (1-mode) so it morphs smoothly
// into the volume contribution across a blurred surface\u2194volume boundary.
fn surface_seg${s}(wp : vec3<f32>, rd : vec3<f32>, ds : f32, sdf : f32, band : f32, step : f32, seg_op : f32, op0 : f32) -> vec4<f32> {
  if (u_material.seg${s}_params.z > 0.5) { return voxels_seg${s}(wp, rd, band, step, seg_op, op0); }
${this.outerSolid ? `  // A BAND-LIMITED SOLID, found by an INTERVAL CROSSING TEST.
  //
  // A labelmap is a SAMPLED indicator function, and its voxel steps are above the grid's Nyquist
  // limit \u2014 they are aliasing, not anatomy. So the faithful surface is the 0.5 level set of that
  // indicator RECONSTRUCTED with a kernel at the limit: p = G_\u03C3 * 1(label != 0), which the baker
  // low-passes into attr.b and the smoothing control sets the \u03C3 of. Reconstructing with plain
  // trilinear interpolation instead (what \u03C3\u21920 gives) reproduces the ALIASED surface \u2014 flat voxel
  // faces and chamfered edges, which is the chunk. Band-limited, the surface still passes through
  // the voxel faces but carries no energy above Nyquist, which is the smooth.
  //
  // This MOVES the geometry with \u03C3, which earlier versions refused to do because smoothing the
  // signed DISTANCE closed the disc space between two vertebrae and fused them. A BOUNDED
  // indicator cannot: at the centre of a 4-voxel gap p \u2248 2\xB7\u03A6(-2) \u2248 0.05, nowhere near 0.5. What it
  // does cost is the curvature term, \u2248 \u03C3\xB2/2R inward on a convex ridge of radius R \u2014 a quarter of a
  // voxel at \u03C3=1 on a 2-voxel vertebral process. Bounded and predictable, which is the trade a
  // smoothing control is supposed to offer.
  //
  // WHY A CROSSING TEST AND NOT A SHELL BAND. A band wants the PERPENDICULAR distance to the
  // surface, and the only way to get that from a scalar field is (0.5 - p)/|grad p| \u2014 which falls
  // apart exactly where |grad p| collapses: concave creases where two surfaces meet, and thin
  // features. There the estimated distance diverges, no sample falls inside the band, and an
  // OPAQUE segment renders dusty, with background showing through it. (Measured on a sphere with a
  // plate through it: 5-7% of interior pixels leaking, up to 31% on a single pixel; the shell-band
  // design leaked 8-15%.) The test p > 0.5 has no such failure: it is well defined everywhere, so
  // asking whether THIS interval contains the crossing cannot miss a surface, at any \u03C3, curvature or
  // incidence. Field.intervalSampling hands us the exact distance back to this field's previous
  // sample, so consecutive intervals tile the ray with no gap and no overlap \u2014 which is what makes
  // the test exact under the per-step ray jitter, and across an empty-space leap.
  let p1 = pfield_seg${s}(wp);
  let back = wp - rd * max(ds, 1.0e-4);
  let p0 = pfield_seg${s}(back);
  let in1 = p1 > 0.5;
  let in0 = p0 > 0.5;
  var capNormal = vec3<f32>(0.0);
  var prevClipped = false;` : ``}${this.outerSolid && this.clippable ? `
  // SOLID: where a clip plane cuts the body, the body has a FACE there. The ray enters the kept
  // half-space already inside the solid \u2014 no surface crossing \u2014 so the cut would be a hole into a
  // bubble unless we treat that entry as a face of its own, with the plane's normal. The previous
  // sample is the test: if it was on the discarded side, this interval crossed the plane.
  let ccount = u32(u_material.clip_count.x);
  for (var ci = 0u; ci < ccount; ci = ci + 1u) {
    let cp = u_material.clip_planes[ci];
    if (dot(back, cp.xyz) + cp.w < 0.0) { prevClipped = true; capNormal = -cp.xyz; }
  }` : ``}${this.outerSolid ? `
  let surfaceCross = in1 != in0;
  if (!(surfaceCross || (in1 && prevClipped))) { return vec4<f32>(0.0); }
  // Where in the interval: linear in p, which is exact to first order and sub-voxel in practice.
  let u = select(1.0, clamp((0.5 - p0) / (p1 - p0), 0.0, 1.0), surfaceCross);
  let wc = back + (wp - back) * u;
  let T = clamp(op0 * seg_op, 0.0, 1.0);
  if (T <= 0.0) { return vec4<f32>(0.0); }
  // Normal from a FULL-VOXEL central difference of p. attr.b is read trilinearly, so the field is
  // only C0 and its gradient jumps at every voxel-face plane; differencing inside a single cell
  // (h = half a voxel) reports that cell's own gradient and the jumps show up as a rectangular
  // lattice of dark creases over the surface \u2014 a maze, worst at small \u03C3 where the field is
  // steepest. A full-voxel difference straddles the discontinuity and averages it out. Geometry
  // and normal now come from the SAME field, which is what stops a stepped silhouette from being
  // lit like a smooth one.
  let hg = max(u_material.seg${s}_params.y, step);
  let gp = vec3<f32>(
    pfield_seg${s}(wc + vec3<f32>(hg,0,0)) - pfield_seg${s}(wc - vec3<f32>(hg,0,0)),
    pfield_seg${s}(wc + vec3<f32>(0,hg,0)) - pfield_seg${s}(wc - vec3<f32>(0,hg,0)),
    pfield_seg${s}(wc + vec3<f32>(0,0,hg)) - pfield_seg${s}(wc - vec3<f32>(0,0,hg))) / (2.0 * hg);
  let glen = length(gp);
  // p increases INWARD, so the outward normal is -grad p. On a cap (entered through a clip plane
  // with no crossing) the face is the plane, so its normal is the plane's.
  var n = select(capNormal, -gp / max(glen, 1.0e-6), surfaceCross && glen > 1.0e-5);
  if (dot(n, n) < 0.25) { n = -rd; }     // degenerate: face the camera rather than drop the sample
  if (dot(n, -rd) < 0.0) { n = -n; }
  // ONE crossing = exactly the target opacity T, by construction \u2014 no band, no profile integral,
  // no dependence on the sample step or the incidence angle. Front and back faces of a translucent
  // segment still compose to 1-(1-T)\xB2, as a pair of polydata surfaces would.
  let op = T;
  let ka = u_material.seg${s}_shade.x; let kd = u_material.seg${s}_shade.y;
  let ks = u_material.seg${s}_shade.z; let sh = u_material.seg${s}_shade.w;
  let ldn = max(dot(-rd, n), 0.0);
  let refl = normalize(2.0 * ldn * n + rd);
  let rdv = max(dot(refl, -rd), 0.0);
  let col = col_seg${s}(wc);
  var lit = col * ka + col * (kd * ldn) + vec3<f32>(ks * pow(rdv, max(sh, 1.0)));
  lit = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * op, op);` : `
  let d_mm = abs(sdf);
  if (d_mm > band + step) { return vec4<f32>(0.0); }
  let T = clamp(op0 * seg_op, 0.0, 1.0);      // TARGET surface opacity (per-segment \xD7 field)
  if (T <= 0.0) { return vec4<f32>(0.0); }
  let h = step;
${this.interfaceMode ? `  let hg = 1.5 * step;
  let dc = bdist_seg${s}(wp);
  let g = vec3<f32>(
    g1_seg${s}(dc, wp, vec3<f32>(1,0,0), hg),
    g1_seg${s}(dc, wp, vec3<f32>(0,1,0), hg),
    g1_seg${s}(dc, wp, vec3<f32>(0,0,1), hg));` : `  let g = vec3<f32>(
    vgrad_seg${s}(wp + vec3<f32>(h,0,0)) - vgrad_seg${s}(wp - vec3<f32>(h,0,0)),
    vgrad_seg${s}(wp + vec3<f32>(0,h,0)) - vgrad_seg${s}(wp - vec3<f32>(0,h,0)),
    vgrad_seg${s}(wp + vec3<f32>(0,0,h)) - vgrad_seg${s}(wp - vec3<f32>(0,0,h))) / (2.0 * h);`}
  let glen = length(g);
  if (glen < 1.0e-5) { return vec4<f32>(0.0); }
  var n = g / glen;
  if (dot(n, -rd) < 0.0) { n = -n; }
  // SURFACE opacity (Slicer polydata parity): the shell is a THIN surface of opacity T, not a solid
  // band. A raymarch crosses it in several samples; giving each \u03B1=T lets the front-to-back OVER
  // saturate toward opaque (50% looked like ~100%). Instead accumulate OPTICAL DEPTH with a shell
  // profile \u03C1 = a/band that integrates to 1 across the crossing, scaled by -ln(1-T): \u03A3d\u03C4 = -ln(1-T),
  // so net opacity = 1-e^(-\u03A3d\u03C4) = T EXACTLY \u2014 independent of band thickness and sample rate, and T\u21921
  // stays crisply opaque. |dot(rd,n)| converts ray-step to shell-normal distance (\u21920 at grazing =
  // built-in silhouette AA).
  let a = max(1.0 - d_mm / band, 0.0);
  if (a <= 0.0) { return vec4<f32>(0.0); }
  let rate = max(abs(dot(rd, ${this.interfaceMode ? "n" : "g"})), 1.0e-3);
  let tau = -log(1.0 - min(T, 0.9999)) * (a / band) * (step * rate);
  var op = 1.0 - exp(-tau);
${this.interfaceMode ? `  op = op * pres_seg${s}(wp);   // gate to GENUINELY in-segment voxels \u2014 kills the bled colour/opacity halo beyond the real edge` : ""}
  if (op <= 0.0004) { return vec4<f32>(0.0); }
  let ka = u_material.seg${s}_shade.x; let kd = u_material.seg${s}_shade.y;
  let ks = u_material.seg${s}_shade.z; let sh = u_material.seg${s}_shade.w;
  let ldn = max(dot(-rd, n), 0.0);
  let refl = normalize(2.0 * ldn * n + rd);
  let rdv = max(dot(refl, -rd), 0.0);
  let col = col_seg${s}(wp);
  var lit = col * ka + col * (kd * ldn) + vec3<f32>(ks * pow(rdv, max(sh, 1.0)));
  lit = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * op, op);`}
}
fn sample_field_seg${s}(wp : vec3<f32>, rd : vec3<f32>${this.intervalSampling ? ", ds : f32" : ""}) -> vec4<f32> {
  let op0 = u_material.seg${s}_color.a;
  if (op0 <= 0.0) { return vec4<f32>(0.0); }
  let sdf = v_seg${s}(wp);
  let band = max(u_material.seg${s}_params.x, 1e-3);
  let step = max(u_material.scene.x, 1e-3);
${this.attrTex ? `  let at = attr_seg${s}(wp);        // (opacity, shading mode)
  let seg_op = at.x;
  if (seg_op <= 0.0) { return vec4<f32>(0.0); }
  let mode = clamp(at.y, 0.0, 1.0);
  // Surface and volume are BLENDED by the (seam-blurred, fractional) mode, so an opaque-surface
  // segment and a translucent-volume segment meet with a smooth transition instead of a jagged,
  // voxel-quantized classification edge.
  var acc = vec4<f32>(0.0);
  if (mode > 0.001 && sdf < 0.0) {
    // VOLUME: translucent DVR fill of the interior (~24 mm opacity-unit-distance).
    let vop = clamp(op0 * seg_op * step / 24.0, 0.0, 1.0);
    if (vop > 0.0) {
      let vcol = srgb2physical(clamp(col_seg${s}(wp), vec3<f32>(0.0), vec3<f32>(1.0)));
      acc += mode * vec4<f32>(vcol * vop, vop);
    }
  }
  if (mode < 0.999) {
    acc += (1.0 - mode) * surface_seg${s}(wp, rd, ${this.intervalSampling ? "ds" : "step"}, sdf, band, step, seg_op, op0);
  }
  return acc;` : `  return surface_seg${s}(wp, rd, step, sdf, band, step, 1.0, op0);`}
}`
      );
    }
    const alphaWGSL = this.mode === "surface" ? (
      /* wgsl */
      `
  let step = max(u_material.scene.x, 1e-3);
  let op = clamp(op0 * glen * step, 0.0, 1.0);
  if (op <= 0.0) { return vec4<f32>(0.0); }`
    ) : (
      /* wgsl */
      `
  // Local first-order signed distance to the v=0.5 isosurface (mm), then a
  // 1-voxel opacity band around it: crisp opaque shell, sub-voxel anti-aliased.
  let d_mm = abs((v - 0.5) / glen);
  let band = max(u_material.seg${s}_params.x, 1e-3);
  let a = 1.0 - clamp(d_mm / band, 0.0, 1.0);
  if (a <= 0.0) { return vec4<f32>(0.0); }
  let op = clamp(a * op0, 0.0, 1.0);`
    );
    const colWGSL = this.colorFromTex ? (
      /* wgsl */
      `
fn col_seg${s}(wp : vec3<f32>) -> vec3<f32> {
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return vec3<f32>(0.0); }
  return textureSampleLevel(t_seg${s}, s_lin, t, 0.0).rgb;
}`
    ) : "";
    const colExpr = this.colorFromTex ? `col_seg${s}(wp)` : `u_material.seg${s}_color.rgb`;
    return (
      /* wgsl */
      `
fn v_seg${s}(wp : vec3<f32>) -> f32 {
  let t4 = u_material.seg${s}_p2t * vec4<f32>(transform_point_seg${s}(wp), 1.0);
  let t = t4.xyz;
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return 0.0; }
  return textureSampleLevel(t_seg${s}, s_lin, t, 0.0).a;   // Gaussian-smoothed presence in .a
}${colWGSL}
fn sample_field_seg${s}(wp : vec3<f32>, rd : vec3<f32>) -> vec4<f32> {
  let op0 = u_material.seg${s}_color.a;
  if (op0 <= 0.0) { return vec4<f32>(0.0); }
  let v = v_seg${s}(wp);
  // Skip deep interior / exterior: |grad| ~ 0 there so no shell to emit.
  if (v <= 0.02 || v >= 0.98) { return vec4<f32>(0.0); }
  let h = max(u_material.scene.x, 1e-3);
  let g = vec3<f32>(
    v_seg${s}(wp + vec3<f32>(h,0,0)) - v_seg${s}(wp - vec3<f32>(h,0,0)),
    v_seg${s}(wp + vec3<f32>(0,h,0)) - v_seg${s}(wp - vec3<f32>(0,h,0)),
    v_seg${s}(wp + vec3<f32>(0,0,h)) - v_seg${s}(wp - vec3<f32>(0,0,h))) / (2.0 * h);
  let glen = length(g);
  if (glen < 1e-5) { return vec4<f32>(0.0); }${alphaWGSL}
  // Phong from the same gradient, normal flipped to face the camera.
  var n = g / glen;
  if (dot(n, -rd) < 0.0) { n = -n; }
  let ka = u_material.seg${s}_shade.x; let kd = u_material.seg${s}_shade.y;
  let ks = u_material.seg${s}_shade.z; let sh = u_material.seg${s}_shade.w;
  let ldn = max(dot(-rd, n), 0.0);
  let refl = normalize(2.0 * ldn * n + rd);
  let rdv = max(dot(refl, -rd), 0.0);
  let col = ${colExpr};
  var lit = col * ka + col * (kd * ldn) + vec3<f32>(ks * pow(rdv, max(sh, 1.0)));
  lit = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * op, op);
}`
    );
  }
  fillUniforms(out, off) {
    out.set(this.p2t, off);
    out[off + 16] = this.color[0];
    out[off + 17] = this.color[1];
    out[off + 18] = this.color[2];
    out[off + 19] = this.opacity;
    out[off + 20] = this.shade[0];
    out[off + 21] = this.shade[1];
    out[off + 22] = this.shade[2];
    out[off + 23] = this.shade[3];
    out[off + 24] = this.bandMm;
    out[off + 25] = this.voxelMm;
    out[off + 26] = this.voxelMode ? 1 : 0;
    out[off + 27] = this.sigmaVox * this.voxelMm;
    out[off + 28] = this.box[0][0];
    out[off + 29] = this.box[0][1];
    out[off + 30] = this.box[0][2];
    out[off + 32] = this.box[1][0];
    out[off + 33] = this.box[1][1];
    out[off + 34] = this.box[1][2];
  }
  bindEntries(_s, base) {
    const e = [{ binding: base, resource: this.tex.createView() }];
    if (this.attrTex) e.push({ binding: base + 1, resource: this.attrTex.createView() });
    return e;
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
function bakeColorizeRGBA(dev, labelmap, dims, palette, sigmaVoxels = 1.5) {
  const [dx, dy, dz] = dims;
  const storageUsage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING;
  const labelTex = dev.createTexture({ size: dims, dimension: "3d", format: "r8uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  dev.queue.writeTexture({ texture: labelTex }, labelmap, { bytesPerRow: dx, rowsPerImage: dy }, dims);
  const texA = dev.createTexture({ size: dims, dimension: "3d", format: "rgba16float", usage: storageUsage });
  const texB = dev.createTexture({ size: dims, dimension: "3d", format: "rgba16float", usage: storageUsage });
  const palBuf = dev.createBuffer({ size: 256 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const palData = new Float32Array(256 * 4);
  palData.set(palette.subarray(0, Math.min(palette.length, 256 * 4)));
  dev.queue.writeBuffer(palBuf, 0, palData);
  const dimsBuf = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  dev.queue.writeBuffer(dimsBuf, 0, new Uint32Array([dx, dy, dz, 0, 0, 0, 0, 0]));
  const gx = Math.ceil(dx / 4), gy = Math.ceil(dy / 4), gz = Math.ceil(dz / 4);
  const initPipe = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: INIT_WGSL }), entryPoint: "main" } });
  const initBind = dev.createBindGroup({ layout: initPipe.getBindGroupLayout(0), entries: [
    { binding: 0, resource: labelTex.createView() },
    { binding: 1, resource: texA.createView() },
    { binding: 2, resource: { buffer: palBuf } },
    { binding: 3, resource: { buffer: dimsBuf } }
  ] });
  const enc = dev.createCommandEncoder();
  {
    const p = enc.beginComputePass();
    p.setPipeline(initPipe);
    p.setBindGroup(0, initBind);
    p.dispatchWorkgroups(gx, gy, gz);
    p.end();
  }
  if (sigmaVoxels <= 0) {
    dev.queue.submit([enc.finish()]);
    labelTex.destroy();
    texB.destroy();
    return texA;
  }
  const { radius, w } = gaussHalfKernel(sigmaVoxels);
  const blurPipe = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code: BLUR_WGSL }), entryPoint: "main" } });
  const passes = [[texA, texB, 0], [texB, texA, 1], [texA, texB, 2]];
  for (const [src, dst, axis] of passes) {
    const ub = dev.createBuffer({ size: BLUR_U_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(ub, 0, new Uint32Array([dx, dy, dz, 0, axis, radius, 0, 0]));
    dev.queue.writeBuffer(ub, BLUR_W_OFFSET, w);
    const b = dev.createBindGroup({ layout: blurPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: src.createView() },
      { binding: 1, resource: dst.createView() },
      { binding: 2, resource: { buffer: ub } }
    ] });
    const p = enc.beginComputePass();
    p.setPipeline(blurPipe);
    p.setBindGroup(0, b);
    p.dispatchWorkgroups(gx, gy, gz);
    p.end();
  }
  dev.queue.submit([enc.finish()]);
  labelTex.destroy();
  texA.destroy();
  return texB;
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
    const w = x1 - x0 + 1, h = y1 - y0 + 1, d = z1 - z0 + 1;
    if (w === dx && h === dy && d === dz) {
      this.updateLabelmap(labelmap);
      return;
    }
    const box = new Uint8Array(w * h * d);
    for (let k = 0; k < d; k++) {
      const srcZ = (z0 + k) * dx * dy, dstZ = k * w * h;
      for (let j = 0; j < h; j++) {
        const src = srcZ + (y0 + j) * dx + x0;
        box.set(labelmap.subarray(src, src + w), dstZ + j * w);
      }
    }
    this.dev.queue.writeTexture({ texture: this.labelTex, origin: [x0, y0, z0] }, box, { bytesPerRow: w, rowsPerImage: h }, [w, h, d]);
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
        const l = Math.max(0, Math.floor(region.lo[a])), h = Math.min(dims[a] - 1, Math.ceil(region.hi[a]));
        if (h < l) return;
        lo[a] = l;
        gg[a] = Math.ceil((h - l + 1) / 4);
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
      for (const [src, dst, axis] of passes) {
        const ub = dev.createBuffer({ size: BLUR_U_SIZE, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(ub, 0, new Uint32Array([dx, dy, dz, 0, axis, radius, 0, 0]));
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
  for (let axis = 0; axis < 3; axis++) for (const sign of [-1, 1]) metas.push({ kind: "face", axis, sign });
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
  const moveFace = (axis, sign, box0, deltaAxis) => {
    const opp = box0.center[axis] - sign * box0.half[axis];
    let face = box0.center[axis] + sign * box0.half[axis] + deltaAxis;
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
        const [c, h] = moveFace(meta.axis, meta.sign, box0, delta[meta.axis]);
        center[meta.axis] = c;
        half[meta.axis] = h;
      } else {
        for (let a = 0; a < 3; a++) {
          const [c, h] = moveFace(a, meta.s[a], box0, delta[a]);
          center[a] = c;
          half[a] = h;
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
    setBox(c, h) {
      for (let a = 0; a < 3; a++) {
        center[a] = c[a];
        half[a] = h[a];
      }
      box.setBox(center, half);
      refreshHandles();
    }
  };
}

// algorithms/geom.ts
function labelmapHasInternalBoundary(lab, dims) {
  const [nx, ny, nz] = dims;
  const at = (x, y, z) => lab[(z * ny + y) * nx + x];
  for (let z = 0; z < nz; z++) for (let y = 0; y < ny; y++) for (let x = 0; x < nx; x++) {
    const v = at(x, y, z);
    if (v === 0) continue;
    if (x + 1 < nx) {
      const n = at(x + 1, y, z);
      if (n !== 0 && n !== v) return true;
    }
    if (y + 1 < ny) {
      const n = at(x, y + 1, z);
      if (n !== 0 && n !== v) return true;
    }
    if (z + 1 < nz) {
      const n = at(x, y, z + 1);
      if (n !== 0 && n !== v) return true;
    }
  }
  return false;
}
function resampleToFit(lab, dims, ijkToRAS, maxDim, maxVoxels = Infinity) {
  const sp = spacingFromIjkToRAS2(ijkToRAS);
  const ext = [dims[0] * sp[0], dims[1] * sp[1], dims[2] * sp[2]];
  const size = (V2) => [0, 1, 2].map((a) => Math.min(dims[a], Math.max(1, Math.round(ext[a] / Math.max(sp[a], V2, ext[a] / maxDim)))));
  const total = (V2) => {
    const c = size(V2);
    return c[0] * c[1] * c[2];
  };
  let V = 0, coarsened = false;
  if (total(0) > maxVoxels) {
    let lo = 0, hi = Math.max(...ext);
    for (let i = 0; i < 48; i++) {
      const mid = 0.5 * (lo + hi);
      if (total(mid) > maxVoxels) lo = mid;
      else hi = mid;
    }
    V = hi;
    coarsened = true;
  }
  const cd = size(V);
  const [nx, ny, nz] = dims, [cx, cy, cz] = cd;
  const vox = Math.max(ext[0] / cx, ext[1] / cy, ext[2] / cz);
  const out = new Uint32Array(cx * cy * cz);
  if (cx === nx && cy === ny && cz === nz) {
    for (let i = 0; i < out.length; i++) out[i] = lab[i];
    return { lab: out, dims: [nx, ny, nz], ijkToRAS: ijkToRAS.slice(), vox, coarsened };
  }
  for (let z = 0; z < cz; z++) {
    const sz = Math.min(nz - 1, Math.floor((z + 0.5) * nz / cz));
    for (let y = 0; y < cy; y++) {
      const sy = Math.min(ny - 1, Math.floor((y + 0.5) * ny / cy));
      for (let x = 0; x < cx; x++) {
        const sx = Math.min(nx - 1, Math.floor((x + 0.5) * nx / cx));
        out[(z * cy + y) * cx + x] = lab[(sz * ny + sy) * nx + sx];
      }
    }
  }
  const r = [nx / cx, ny / cy, nz / cz], m = ijkToRAS.slice();
  for (let row = 0; row < 3; row++) {
    m[row * 4] *= r[0];
    m[row * 4 + 1] *= r[1];
    m[row * 4 + 2] *= r[2];
  }
  return { lab: out, dims: cd, ijkToRAS: m, vox, coarsened };
}
function spacingFromIjkToRAS2(ijkToRAS) {
  const col = (c) => Math.hypot(ijkToRAS[c], ijkToRAS[4 + c], ijkToRAS[8 + c]);
  return [col(0), col(1), col(2)];
}

// algorithms/editable-segmentation.ts
var EditableSegmentation = class {
  dims;
  ijkToRAS;
  device;
  // effects (algorithms/effects/*) build their own pipelines against this
  labelTex;
  // master (r32uint, STORAGE) — the shared buffer effects write
  dirtyCbs = [];
  constructor(device, dims, opts) {
    this.device = device;
    this.dims = dims;
    this.ijkToRAS = Array.from(opts.ijkToRAS);
    this.labelTex = device.createTexture({
      size: dims,
      dimension: "3d",
      format: "r32uint",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC
    });
  }
  /** The master labelmap (r32uint storage). The logic layer reads it (to derive a presence texture);
   *  editing effects write it on-GPU (A-1+). */
  masterTexture() {
    return this.labelTex;
  }
  /** Register a callback fired after any edit — the logic layer rebakes + redraws. Returns an
   *  unsubscribe (so a logic can be swapped/disposed without leaking a stale rebake). */
  onDirty(cb) {
    this.dirtyCbs.push(cb);
    return () => {
      const i = this.dirtyCbs.indexOf(cb);
      if (i >= 0) this.dirtyCbs.splice(i, 1);
    };
  }
  /** Signal that the master was edited (effects call this after writing the label texture on-GPU). */
  markDirty() {
    for (const cb of this.dirtyCbs) cb();
  }
  /** Voxel spacing (mm) from the geometry — for mm↔voxel effect params. */
  spacingMm() {
    return spacingFromIjkToRAS2(this.ijkToRAS);
  }
  /** Load a full labelmap (ids 0..255) from CPU into the master, then notify. */
  loadLabelmap(data) {
    const [dx, dy, dz] = this.dims;
    const u32 = data instanceof Uint32Array ? data : Uint32Array.from(data);
    this.device.queue.writeTexture({ texture: this.labelTex }, u32, { bytesPerRow: dx * 4, rowsPerImage: dy }, [dx, dy, dz]);
    this.markDirty();
  }
  /** Region-limited labelmap write (`lo`/`size` in label-grid ijk; data x-fastest, tightly packed).
   *  Deliberately NO dirty notification: the caller pairs it with a region-limited rebake
   *  (SegmentationLogic.rebakeShellRegion) — an onDirty full rebake would defeat the point. */
  writeLabelRegion(data, lo, size) {
    this.device.queue.writeTexture(
      { texture: this.labelTex, origin: lo },
      data,
      { bytesPerRow: size[0] * 4, rowsPerImage: size[1] },
      size
    );
  }
  /** Read the master labelmap back to CPU (ids per voxel, x-fastest). Handles WebGPU's 256-byte
   *  bytesPerRow alignment. For tests + zarr serialization (A-7); not on the interactive path. */
  async readLabelmap() {
    const [dx, dy, dz] = this.dims;
    const bpr = Math.ceil(dx * 4 / 256) * 256;
    const rowU32 = bpr / 4;
    const buf = this.device.createBuffer({ size: bpr * dy * dz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.labelTex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: dy }, [dx, dy, dz]);
    this.device.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const padded = new Uint32Array(buf.getMappedRange());
    const out = new Uint32Array(dx * dy * dz);
    for (let z = 0; z < dz; z++) for (let y = 0; y < dy; y++) {
      const src = (z * dy + y) * rowU32, dst = (z * dy + y) * dx;
      for (let x = 0; x < dx; x++) out[dst + x] = padded[src + x];
    }
    buf.unmap();
    buf.destroy();
    return out;
  }
  destroy() {
    this.labelTex.destroy();
  }
};

// render/sdf-bake.ts
var INIT_WGSL2 = (
  /* wgsl */
  `
struct U { ijkToRAS : mat4x4<f32>, dims : vec4<u32>, params : vec4<f32>, origin : vec4<i32> };
@group(0) @binding(0) var t_label : texture_3d<u32>;
@group(0) @binding(1) var t_seed_out : texture_storage_3d<rgba32float, write>;
@group(0) @binding(2) var<uniform> u : U;
// PADDED SDF GRID: the seed/SDF textures are LARGER than the labelmap by 'pad' voxels on every side
// (dims.w). Coord c is a padded-grid coord; the label lives at c-pad, and everything outside the label
// range is background (0). This gives a real spatial margin of background BEYOND the segmentation, so
// a segment touching the labelmap edge closes as a genuine capped surface with room for the SDF to go
// positive \u2014 and gradient/finite-difference samples near that cap stay in-bounds (they read real
// background) instead of hitting the out-of-volume cull sentinel, which used to poison the normal.
fn labelAt(c : vec3<i32>) -> u32 {
  let pad = i32(u.dims.w);
  let ld = vec3<i32>(u.dims.xyz) - vec3<i32>(2 * pad);   // label dims = padded dims - 2\xB7pad
  let lc = c - vec3<i32>(pad);
  if (any(lc < vec3<i32>(0)) || any(lc >= ld)) { return 0u; }
  return textureLoad(t_label, lc, 0).r;
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid) + u.origin.xyz;   // region-limited dispatch offsets into the grid
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }
  let my = labelAt(c);
  let meIn = my != 0u;
  let allMode = u.params.y > 0.5;                   // 0 = outer boundary only; 1 = ANY label change (multi-material interfaces)
  var boundary = false;
  var region = my;                                  // inside voxel \u2192 own label
  let offs = array<vec3<i32>, 6>(vec3<i32>(1,0,0), vec3<i32>(-1,0,0), vec3<i32>(0,1,0), vec3<i32>(0,-1,0), vec3<i32>(0,0,1), vec3<i32>(0,0,-1));
  for (var i = 0; i < 6; i = i + 1) {
    let nl = labelAt(c + offs[i]);
    // outer mode: boundary at inside\u2194outside (segment\u2194background). all mode: boundary at ANY label change
    // (segment\u2194background AND segment\u2194segment) so embedded/nested structures get an interface shell too.
    let isChange = select((nl != 0u) != meIn, nl != my, allMode);
    // outer: a background boundary voxel adopts the neighbour's label (so the outer shell renders on both
    // sides). all: every voxel keeps its OWN label (background stays 0 = transparent), so the region
    // COLOUR changes across EVERY interface \u2014 including the outer one \u2014 which the shader's on-the-fly
    // re-signing needs to recover a clean inside/outside normal there too.
    if (isChange) { boundary = true; if (my == 0u && !allMode) { region = nl; } }
  }
  var seed = vec4<f32>(0.0, 0.0, 0.0, 0.0);
  if (boundary) { seed = vec4<f32>((u.ijkToRAS * vec4<f32>(vec3<f32>(c), 1.0)).xyz, f32(region)); }
  textureStore(t_seed_out, c, seed);
}`
);
var JFA_WGSL = (
  /* wgsl */
  `
struct U { ijkToRAS : mat4x4<f32>, dims : vec4<u32>, params : vec4<f32>, origin : vec4<i32> };
@group(0) @binding(0) var t_seed_in : texture_3d<f32>;
@group(0) @binding(1) var t_seed_out : texture_storage_3d<rgba32float, write>;
@group(0) @binding(2) var<uniform> u : U;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid) + u.origin.xyz;   // region-limited dispatch offsets into the grid
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }
  let p = (u.ijkToRAS * vec4<f32>(vec3<f32>(c), 1.0)).xyz;
  let step = i32(u.params.x);
  let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
  var best = textureLoad(t_seed_in, c, 0);
  var bestD = select(1e30, distance(p, best.xyz), best.w > 0.5);
  for (var dz = -1; dz <= 1; dz = dz + 1) {
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0 && dz == 0) { continue; }
        let nc = clamp(c + vec3<i32>(dx, dy, dz) * step, vec3<i32>(0), dmax);
        let s = textureLoad(t_seed_in, nc, 0);
        if (s.w > 0.5) {
          let d = distance(p, s.xyz);
          if (d < bestD) { bestD = d; best = s; }
        }
      }
    }
  }
  textureStore(t_seed_out, c, best);
}`
);
var FINAL_WGSL = (
  /* wgsl */
  `
struct U { ijkToRAS : mat4x4<f32>, dims : vec4<u32>, params : vec4<f32>, origin : vec4<i32> };
@group(0) @binding(0) var t_seed_in : texture_3d<f32>;
@group(0) @binding(1) var t_label : texture_3d<u32>;
@group(0) @binding(2) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(3) var<uniform> u : U;
@group(0) @binding(4) var<uniform> u_pal : array<vec4<f32>, 256>;
@group(0) @binding(5) var t_attr : texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var<uniform> u_mode : array<vec4<f32>, 256>;   // .x = shading mode (0 surface, 1 volume)
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid) + u.origin.xyz;   // region-limited dispatch offsets into the grid
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }
  let p = (u.ijkToRAS * vec4<f32>(vec3<f32>(c), 1.0)).xyz;
  let s = textureLoad(t_seed_in, c, 0);
  let valid = s.w > 0.5;
  let dist = select(1e3, distance(p, s.xyz), valid);
  let pad = i32(u.dims.w);                                       // label is offset by pad; pad region = background (outside)
  let lc = c - vec3<i32>(pad);
  let ld = vec3<i32>(u.dims.xyz) - vec3<i32>(2 * pad);
  let inRange = all(lc >= vec3<i32>(0)) && all(lc < ld);
  let ins = inRange && textureLoad(t_label, lc, 0).r != 0u;
  // outer mode: SIGNED (neg inside the union) \u2014 smooth zero-crossing = clean normals. all mode:
  // UNSIGNED distance to the nearest interface (every label change is a wall; no global inside/outside).
  let sdf = select(select(dist, -dist, ins), dist, u.params.y > 0.5);
  let lbl = u32(s.w + 0.5) & 255u;
  let pal = select(vec4<f32>(0.0), u_pal[lbl], valid);
  let mode = select(0.0, u_mode[lbl].x, valid);
  // PREMULTIPLIED colour (rgb\xB7opacity): the colour-seam blur then can't bleed a HIDDEN (opacity 0)
  // segment's colour into a visible neighbour \u2014 an invisible organ was still tinting the organ it
  // abutted (looked like half-opacity). The shader divides by the per-segment opacity to recover the
  // true colour, so a 0-opacity region contributes nothing to the blend.
  textureStore(t_out, c, vec4<f32>(pal.rgb * pal.a, sdf));
  // .r = opacity, .g = shading mode, .a = CRISP presence (1 inside a real segment, 0 background) \u2014
  // the FULLBLUR carries .a unblurred so the shader can tell a genuine in-segment voxel from one that
  // merely caught BLED colour/opacity outside any segment, and gate the shell to the real edge.
  //
  // .b is the BAND-LIMITED LABEL FIELD, and in outer mode it is what the surface IS. It starts as the
  // crisp 0/1 presence and FULLBLUR low-passes it, so the shader reads p = G_\u03C3 * 1(label\u22600) and takes
  // the surface to be its p = 0.5 level set. A labelmap is a SAMPLED indicator function: its voxel
  // staircase is ALIASING, not data, and the faithful surface is that indicator reconstructed with a
  // kernel at the grid's Nyquist limit \u2014 which is what the smoothing control now sets. Thresholding a
  // BOUNDED field at 0.5 also cannot do what blurring the unbounded SIGNED DISTANCE did (fuse two
  // vertebrae across a disc space): in the middle of a 4-voxel gap p \u2248 2\xB7\u03A6(-2) \u2248 0.05, nowhere near
  // 0.5, so the gap stays open at every \u03C3 in range.
  //
  // Interface ("all") mode keeps the blurred DISTANCE here instead: its field is UNSIGNED (distance to
  // the nearest label change), so a union indicator says nothing about the internal interfaces that
  // mode exists to show, and its normal still comes from the smoothed distance.
  let bchan = select(select(0.0, 1.0, ins), sdf, u.params.y > 0.5);
  textureStore(t_attr, c, vec4<f32>(pal.a, mode, bchan, select(0.0, 1.0, ins)));
}`
);
var BLUR_WGSL2 = (
  /* wgsl */
  `
struct BU { dims : vec4<u32>, axis_r : vec4<u32>, w : array<vec4<f32>, 4>, origin : vec4<i32> };
@group(0) @binding(0) var t_in : texture_3d<f32>;
@group(0) @binding(1) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u : BU;
fn wt(i : u32) -> f32 { return u.w[i >> 2u][i & 3u]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid) + u.origin.xyz;
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }
  let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
  var av = vec3<i32>(0);
  if (u.axis_r.x == 0u) { av = vec3<i32>(1,0,0); } else if (u.axis_r.x == 1u) { av = vec3<i32>(0,1,0); } else { av = vec3<i32>(0,0,1); }
  let center = textureLoad(t_in, c, 0);
  var sum = center.a * wt(0u);
  let R = i32(u.axis_r.y);
  for (var i = 1; i <= R; i = i + 1) {
    sum = sum + wt(u32(i)) * (textureLoad(t_in, clamp(c + av * i, vec3<i32>(0), dmax), 0).a
                            + textureLoad(t_in, clamp(c - av * i, vec3<i32>(0), dmax), 0).a);
  }
  textureStore(t_out, c, vec4<f32>(center.rgb, sum));
}`
);
var COLBLUR_WGSL = (
  /* wgsl */
  `
struct BU { dims : vec4<u32>, axis_r : vec4<u32>, w : array<vec4<f32>, 4>, origin : vec4<i32> };
@group(0) @binding(0) var t_in : texture_3d<f32>;
@group(0) @binding(1) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u : BU;
fn wt(i : u32) -> f32 { return u.w[i >> 2u][i & 3u]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid) + u.origin.xyz;
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }
  let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
  var av = vec3<i32>(0);
  if (u.axis_r.x == 0u) { av = vec3<i32>(1,0,0); } else if (u.axis_r.x == 1u) { av = vec3<i32>(0,1,0); } else { av = vec3<i32>(0,0,1); }
  let center = textureLoad(t_in, c, 0);
  var sum = center.rgb * wt(0u);
  let R = i32(u.axis_r.y);
  for (var i = 1; i <= R; i = i + 1) {
    sum = sum + wt(u32(i)) * (textureLoad(t_in, clamp(c + av * i, vec3<i32>(0), dmax), 0).rgb
                            + textureLoad(t_in, clamp(c - av * i, vec3<i32>(0), dmax), 0).rgb);
  }
  textureStore(t_out, c, vec4<f32>(sum, center.a));
}`
);
var FULLBLUR_WGSL = (
  /* wgsl */
  `
struct BU { dims : vec4<u32>, axis_r : vec4<u32>, w : array<vec4<f32>, 4>, origin : vec4<i32> };
@group(0) @binding(0) var t_in : texture_3d<f32>;
@group(0) @binding(1) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u : BU;
fn wt(i : u32) -> f32 { return u.w[i >> 2u][i & 3u]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid) + u.origin.xyz;
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }
  let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
  var av = vec3<i32>(0);
  if (u.axis_r.x == 0u) { av = vec3<i32>(1,0,0); } else if (u.axis_r.x == 1u) { av = vec3<i32>(0,1,0); } else { av = vec3<i32>(0,0,1); }
  let center = textureLoad(t_in, c, 0);
  var gb = center.gb * wt(0u);
  let R = i32(u.axis_r.y);
  for (var i = 1; i <= R; i = i + 1) {
    gb = gb + wt(u32(i)) * (textureLoad(t_in, clamp(c + av * i, vec3<i32>(0), dmax), 0).gb
                          + textureLoad(t_in, clamp(c - av * i, vec3<i32>(0), dmax), 0).gb);
  }
  textureStore(t_out, c, vec4<f32>(center.r, gb.x, gb.y, center.a));
}`
);
function gaussHalfKernel2(sigma) {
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
var JfaSdfBaker = class _JfaSdfBaker {
  // 0 = outer boundary (signed); 1 = any label change (unsigned, multi-material)
  constructor(dev, labelTex, dims, ijkToRAS, smoothSigmaVoxels = 1, pad = 2, boundaryMode = "outer") {
    this.labelTex = labelTex;
    this.dims = dims;
    this.ijkToRAS = ijkToRAS;
    this.dev = dev;
    this.smoothSigma = smoothSigmaVoxels;
    this.bmode = boundaryMode === "all" ? 1 : 0;
    this.pad = pad;
    this.labelDims = [dims[0], dims[1], dims[2]];
    this.dims = [dims[0] + 2 * pad, dims[1] + 2 * pad, dims[2] + 2 * pad];
    const m = ijkToRAS.slice();
    for (let r = 0; r < 3; r++) m[r * 4 + 3] -= pad * (m[r * 4] + m[r * 4 + 1] + m[r * 4 + 2]);
    this.ijkToRAS = m;
    const [dx, dy, dz] = this.dims;
    const mk = (fmt, extra = 0) => dev.createTexture({ size: this.dims, dimension: "3d", format: fmt, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | extra });
    const seedUsage = GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST;
    this.seed = [mk("rgba32float", seedUsage), mk("rgba32float", seedUsage)];
    this.sdfTex = mk("rgba16float", GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC);
    this.attrTex = mk("rgba16float", GPUTextureUsage.COPY_DST);
    this.scratch = mk("rgba16float", GPUTextureUsage.COPY_SRC);
    this.uni = dev.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.palBuf = dev.createBuffer({ size: 256 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.modeBuf = dev.createBuffer({ size: 256 * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const mod = (code) => dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code }), entryPoint: "main" } });
    this.initPipe = mod(INIT_WGSL2);
    this.jfaPipe = mod(JFA_WGSL);
    this.finalPipe = mod(FINAL_WGSL);
    this.blurPipe = mod(BLUR_WGSL2);
    this.colBlurPipe = mod(COLBLUR_WGSL);
    this.fullBlurPipe = mod(FULLBLUR_WGSL);
    this.g = [Math.ceil(dx / 4), Math.ceil(dy / 4), Math.ceil(dz / 4)];
    const maxDim = Math.max(dx, dy, dz);
    const steps = [];
    for (let s = 1 << Math.floor(Math.log2(maxDim - 1)); s >= 1; s >>= 1) steps.push(s);
    this.steps = steps;
  }
  dev;
  seed;
  // rgba32float ping-pong (RAS seed xyz + regionLabel)
  sdfTex;
  // rgba16float: .rgb = per-label colour, .a = signed dist (mm) — sampled by SegmentField
  attrTex;
  // rgba16float: .r = per-segment opacity, .g = shading mode — sampled by SegmentField
  // ONE blur scratch, shared by the colour, distance and attribute blurs. They are the same format
  // and size and blurStage runs them one at a time, so a second copy was 8 B per voxel of pure
  // duplication — 12% of this pipeline, which is the difference between fitting a device and losing
  // it. Named `scratch` rather than per-target so it cannot drift back into two.
  scratch;
  // rgba16float blur ping-pong (shared)
  lastSeed = 0;
  // seed buffer the last sweep finalized from
  uni;
  palBuf;
  // 256 × vec4 label→colour palette (.a = opacity)
  modeBuf;
  // 256 × vec4 label→shading mode (.x = 0 surface / 1 volume)
  initPipe;
  jfaPipe;
  finalPipe;
  blurPipe;
  // blurs .a (distance), carries .rgb
  colBlurPipe;
  // blurs .rgb (colour), carries .a
  fullBlurPipe;
  // blurs all channels — the attr texture (opacity + mode)
  g;
  steps;
  smoothSigma;
  pad;
  // background margin (voxels) padded around the labelmap
  labelDims;
  // original (label) dims, before padding
  // `pad` voxels of background are added on every side so segments touching the labelmap edge get a
  // real cap + in-bounds gradient neighbourhood (docs/ALGORITHMS.md border artifact). The SDF textures,
  // dispatch, seeds, blur and readback all run on the PADDED grid; `dims`/`ijkToRAS` become the padded
  // grid's, and `sdfDims()`/`sdfIjkToRAS()` expose them to the SegmentField.
  bmode;
  /** GPU bytes this baker holds, and what it WOULD hold for a given label grid.
   *
   *  The JFA is the memory-hungry part of the pipeline by a wide margin: the seed ping-pong is two
   *  rgba32float volumes (32 B/voxel between them) and there are four more rgba16float volumes
   *  (sdf, attr, and a scratch for each). On the PADDED grid that is 68 B per voxel including the
   *  r32uint master the caller owns — so a 250³ grid is 1.06 GB, per segmentation. Two of them side
   *  by side is how a comparison view walks off the end of a laptop's VRAM: the device is lost and
   *  the canvas goes white, with no error a user can act on. Callers size their grid against this
   *  (see render/gpu-budget.ts) instead of finding out the hard way. */
  static bytesPerVoxel() {
    return 2 * 16 + 8 + 8 + 8 + 4;
  }
  /** Bytes for a label grid of `dims` once padded by `pad` voxels on every side. */
  static estimateBytes(dims, pad = 2) {
    const n = (dims[0] + 2 * pad) * (dims[1] + 2 * pad) * (dims[2] + 2 * pad);
    return n * _JfaSdfBaker.bytesPerVoxel();
  }
  /** Bytes this instance actually holds. */
  byteSize() {
    const n = this.dims[0] * this.dims[1] * this.dims[2];
    return n * _JfaSdfBaker.bytesPerVoxel();
  }
  /** The resident colorized-SDF texture (rgba16float: .rgb = per-label colour, .a = signed mm).
   *  Identity stable across bakes → the SceneRenderer bind group stays valid; a live edit updates in
   *  place. */
  sdfTexture() {
    return this.sdfTex;
  }
  /** The resident per-segment attribute texture (rgba16float; .r = opacity). Identity stable. */
  attrTexture() {
    return this.attrTex;
  }
  /** The PADDED grid the SDF/attr textures live on (labelDims + 2·pad), and the ijkToRAS that maps it
   *  to RAS — hand these to the SegmentField so its patient→texture transform covers the padded extent. */
  sdfDims() {
    return this.dims;
  }
  sdfIjkToRAS() {
    return this.ijkToRAS;
  }
  /** Background margin (voxels) padded on each side; readDistance() is on the padded grid, so a label
   *  voxel (x,y,z) is at padded (x+pad, y+pad, z+pad). */
  padVoxels() {
    return this.pad;
  }
  /** Read back the per-voxel signed distance (sdfTex .a, mm) to CPU. For accuracy comparison/tests. */
  async readDistance() {
    const [dx, dy, dz] = this.dims;
    const bpr = Math.ceil(dx * 8 / 256) * 256;
    const rowU16 = bpr / 2;
    const buf = this.dev.createBuffer({ size: bpr * dy * dz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.sdfTex }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: dy }, [dx, dy, dz]);
    this.dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const u16 = new Uint16Array(buf.getMappedRange());
    const h2f = (h) => {
      const s = h & 32768 ? -1 : 1, e = (h & 31744) >> 10, f = h & 1023;
      if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
      if (e === 31) return f ? NaN : s * Infinity;
      return s * Math.pow(2, e - 15) * (1 + f / 1024);
    };
    const out = new Float32Array(dx * dy * dz);
    for (let z = 0; z < dz; z++) for (let y = 0; y < dy; y++) for (let x = 0; x < dx; x++) {
      out[(z * dy + y) * dx + x] = h2f(u16[(z * dy + y) * rowU16 + x * 4 + 3]);
    }
    buf.unmap();
    buf.destroy();
    return out;
  }
  /** Set the label→colour palette (256 × rgba f32: rgb = colour, a = opacity). Call before bake(). */
  setPalette(palette) {
    const pal = new Float32Array(256 * 4);
    pal.set(palette.subarray(0, Math.min(palette.length, 256 * 4)));
    this.dev.queue.writeBuffer(this.palBuf, 0, pal);
  }
  /** Set the per-label shading mode palette (256 × vec4; .x = 0 surface shell / 1 volume DVR fill). */
  setModePalette(modes) {
    const m = new Float32Array(256 * 4);
    m.set(modes.subarray(0, Math.min(modes.length, 256 * 4)));
    this.dev.queue.writeBuffer(this.modeBuf, 0, m);
  }
  writeUni(step, origin = [0, 0, 0]) {
    const ab = new ArrayBuffer(112);
    const f = new Float32Array(ab), u = new Uint32Array(ab);
    f.set(transpose4(this.ijkToRAS), 0);
    u[16] = this.dims[0];
    u[17] = this.dims[1];
    u[18] = this.dims[2];
    u[19] = this.pad;
    f[20] = step;
    f[21] = this.bmode;
    f[22] = 0;
    f[23] = 0;
    const i32v = new Int32Array(ab);
    i32v[24] = origin[0];
    i32v[25] = origin[1];
    i32v[26] = origin[2];
    i32v[27] = 0;
    this.dev.queue.writeBuffer(this.uni, 0, ab);
  }
  /** Distance-blur σ, in VOXELS, applied to the signed distance on every bake/refine (0 = none).
   *  The zero level set barely moves, so the silhouette stays where the labelmap put it; what the
   *  blur smooths is the GRADIENT, i.e. the shading normal — which is what turns a voxel-faceted
   *  "golf ball" into a surface. Takes effect on the next bake(); the caller decides when that is,
   *  since a sweep is ~20 compute passes. */
  setSmoothing(sigmaVoxels) {
    this.smoothSigma = Math.max(0, sigmaVoxels);
  }
  smoothing() {
    return this.smoothSigma;
  }
  /** σ for the COLOUR-seam blur, which is NOT the geometry σ and must not follow it up.
   *
   *  The seam blur exists for one narrow job: the region colour is flooded per voxel, so the border
   *  between two labels is a voxel staircase in COLOUR even when the surface is smooth. A fraction of
   *  a voxel of blur hides that. Tying it to the geometry σ (it used to be min(1, σ)) meant that
   *  asking for a smoother SURFACE also dissolved the label boundaries — and a boundary is the entire
   *  signal in a comparison view. It showed up worst on the SPINEPS disc layer: a near-white disc
   *  between two saturated vertebra colours, blurred a full voxel, reads as a milky smear over both
   *  bones instead of a disc. Capped well below a voxel, the seam stays a seam. */
  seamSigma() {
    return Math.min(0.4, this.smoothSigma);
  }
  /** FAST bake for LIVE editing: plain JFA (approximate) + the attr blur that band-limits the label
   *  field (no colour-seam blur). Cheap, so it keeps up with an in-progress stroke; the colour seams
   *  stay voxel-jagged until the edit settles and refine() runs. */
  bake() {
    this.sweep([], this.smoothSigma, 0);
  }
  /** REFINE for a STATIC labelmap (run once the edit settles): JFA+2 extra passes → a near-exact
   *  Voronoi/SDF (fixes the small JFA mistakes near close/overlapping segments) and a colour-seam blur
   *  so neighbouring-label boundaries are smooth, not a voxel staircase. The attr blur stays at the
   *  caller's σ — it is the geometry, not a quality knob. Higher quality lives in the resident
   *  texture, so camera renders stay cheap. */
  refine() {
    this.sweep([2, 1], this.smoothSigma, this.seamSigma());
  }
  /** REGION-LIMITED refine: re-flood ONLY `regionIjk` (padded-grid coords) after a labelmap edit
   *  confined to it — a per-vertebra visibility flip re-bakes a few % of the grid instead of the
   *  whole volume, which is what makes level stepping feel instant. The seed ping-pong pair is
   *  first made consistent with a full-texture copy, so region passes can ping-pong while JFA
   *  taps read valid exterior seeds (surfaces just outside the region flood in correctly).
   *  Exterior distances that referenced a surface REMOVED inside the region go stale, but only
   *  ≫band away from any visible shell — invisible, and the next full sweep cleans them. */
  refineRegion(regionIjk, maxStep = Infinity) {
    const dev = this.dev, [dx, dy, dz] = this.dims;
    const lo = [Math.max(0, regionIjk.lo[0]), Math.max(0, regionIjk.lo[1]), Math.max(0, regionIjk.lo[2])];
    const hi = [Math.min(dx, regionIjk.hi[0]), Math.min(dy, regionIjk.hi[1]), Math.min(dz, regionIjk.hi[2])];
    const [rx, ry, rz] = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
    if (rx <= 0 || ry <= 0 || rz <= 0) return;
    const g = [Math.ceil(rx / 4), Math.ceil(ry / 4), Math.ceil(rz / 4)];
    const region = { lo, hi };
    let src = this.lastSeed;
    let enc = dev.createCommandEncoder();
    enc.copyTextureToTexture({ texture: this.seed[src] }, { texture: this.seed[src ^ 1] }, this.dims);
    dev.queue.submit([enc.finish()]);
    this.writeUni(0, lo);
    enc = dev.createCommandEncoder();
    {
      const b = dev.createBindGroup({ layout: this.initPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.labelTex.createView() },
        { binding: 1, resource: this.seed[src].createView() },
        { binding: 2, resource: { buffer: this.uni } }
      ] });
      const p2 = enc.beginComputePass();
      p2.setPipeline(this.initPipe);
      p2.setBindGroup(0, b);
      p2.dispatchWorkgroups(g[0], g[1], g[2]);
      p2.end();
    }
    dev.queue.submit([enc.finish()]);
    const steps = [...this.steps.filter((v) => v <= maxStep), 2, 1];
    for (const step of steps) {
      this.writeUni(step, lo);
      const dst = src ^ 1;
      enc = dev.createCommandEncoder();
      const b = dev.createBindGroup({ layout: this.jfaPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.seed[src].createView() },
        { binding: 1, resource: this.seed[dst].createView() },
        { binding: 2, resource: { buffer: this.uni } }
      ] });
      const p2 = enc.beginComputePass();
      p2.setPipeline(this.jfaPipe);
      p2.setBindGroup(0, b);
      p2.dispatchWorkgroups(g[0], g[1], g[2]);
      p2.end();
      dev.queue.submit([enc.finish()]);
      src = dst;
    }
    this.lastSeed = src;
    this.writeUni(0, lo);
    enc = dev.createCommandEncoder();
    const bf = dev.createBindGroup({ layout: this.finalPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: this.seed[src].createView() },
      { binding: 1, resource: this.labelTex.createView() },
      { binding: 2, resource: this.sdfTex.createView() },
      { binding: 3, resource: { buffer: this.uni } },
      { binding: 4, resource: { buffer: this.palBuf } },
      { binding: 5, resource: this.attrTex.createView() },
      { binding: 6, resource: { buffer: this.modeBuf } }
    ] });
    const p = enc.beginComputePass();
    p.setPipeline(this.finalPipe);
    p.setBindGroup(0, bf);
    p.dispatchWorkgroups(g[0], g[1], g[2]);
    p.end();
    dev.queue.submit([enc.finish()]);
    if (this.seamSigma() > 0) this.blurStage(this.colBlurPipe, this.seamSigma(), this.sdfTex, this.scratch, region);
    if (this.smoothSigma > 0) this.blurStage(this.fullBlurPipe, this.smoothSigma, this.attrTex, this.scratch, region);
  }
  /** ATTR-ONLY rebake for palette/opacity changes (per-segment visibility): the distance field
   *  doesn't move, so re-run ONLY the finalize (from the last sweep's seed) with its sdf writes
   *  routed to the scratch texture (discarded — the blurred resident sdfTex stays pristine) and
   *  re-blur the attributes. ~4 passes instead of the ~20-pass init+JFA+blur sweep, which is
   *  what makes per-vertebra focus switching real-time. */
  rebakeAttr(blurSeams = false, regionIjk) {
    const dev = this.dev, [dx, dy, dz] = this.dims;
    const region = regionIjk && {
      lo: [Math.max(0, regionIjk.lo[0]), Math.max(0, regionIjk.lo[1]), Math.max(0, regionIjk.lo[2])],
      hi: [Math.min(dx, regionIjk.hi[0]), Math.min(dy, regionIjk.hi[1]), Math.min(dz, regionIjk.hi[2])]
    };
    const [gx, gy, gz] = region ? [Math.ceil((region.hi[0] - region.lo[0]) / 4), Math.ceil((region.hi[1] - region.lo[1]) / 4), Math.ceil((region.hi[2] - region.lo[2]) / 4)] : this.g;
    if (region && (gx <= 0 || gy <= 0 || gz <= 0)) return;
    this.writeUni(0, region ? region.lo : [0, 0, 0]);
    const enc = dev.createCommandEncoder();
    const bf = dev.createBindGroup({ layout: this.finalPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: this.seed[this.lastSeed].createView() },
      { binding: 1, resource: this.labelTex.createView() },
      { binding: 2, resource: this.scratch.createView() },
      // sdf writes discarded
      { binding: 3, resource: { buffer: this.uni } },
      { binding: 4, resource: { buffer: this.palBuf } },
      { binding: 5, resource: this.attrTex.createView() },
      { binding: 6, resource: { buffer: this.modeBuf } }
    ] });
    const p = enc.beginComputePass();
    p.setPipeline(this.finalPipe);
    p.setBindGroup(0, bf);
    p.dispatchWorkgroups(gx, gy, gz);
    p.end();
    dev.queue.submit([enc.finish()]);
    if (this.smoothSigma > 0) this.blurStage(this.fullBlurPipe, this.smoothSigma, this.attrTex, this.scratch, region);
  }
  /** Re-apply the SMOOTHING only: the distance field does not depend on σ, so re-running the JFA
   *  for a smoothing change is both wasteful and WRONG — the fast bake's approximate flood differs
   *  from the refined one by a fraction of a voxel, so the surface visibly shifted back and forth
   *  as the control moved. This re-derives the attributes and the colour from the EXISTING seeds
   *  (so the distance is bit-identical) and re-blurs them at the new σ. */
  resmooth() {
    const dev = this.dev;
    this.writeUni(0, [0, 0, 0]);
    const enc = dev.createCommandEncoder();
    const bf = dev.createBindGroup({ layout: this.finalPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: this.seed[this.lastSeed].createView() },
      { binding: 1, resource: this.labelTex.createView() },
      { binding: 2, resource: this.sdfTex.createView() },
      // re-derive colour + the SHARP distance
      { binding: 3, resource: { buffer: this.uni } },
      { binding: 4, resource: { buffer: this.palBuf } },
      { binding: 5, resource: this.attrTex.createView() },
      { binding: 6, resource: { buffer: this.modeBuf } }
    ] });
    const p = enc.beginComputePass();
    p.setPipeline(this.finalPipe);
    p.setBindGroup(0, bf);
    p.dispatchWorkgroups(this.g[0], this.g[1], this.g[2]);
    p.end();
    dev.queue.submit([enc.finish()]);
    const seam = this.seamSigma();
    if (seam > 0) this.blurStage(this.colBlurPipe, seam, this.sdfTex, this.scratch);
    if (this.smoothSigma > 0) this.blurStage(this.fullBlurPipe, this.smoothSigma, this.attrTex, this.scratch);
  }
  /** Blur the attribute seams of the CURRENT attr texture in place (no re-finalize) — the
   *  cheapest possible settle after a run of rebakeAttr(false) visibility steps. */
  blurAttrOnly() {
    if (this.smoothSigma > 0) this.blurStage(this.fullBlurPipe, this.smoothSigma, this.attrTex, this.scratch);
  }
  /** One full sweep: init → JFA (schedule + extra) → finalize → blur .a → optional blur .rgb. */
  sweep(extraSteps, distSigma, colorSigma) {
    const dev = this.dev, [gx, gy, gz] = this.g;
    this.writeUni(0);
    let enc = dev.createCommandEncoder();
    {
      const b = dev.createBindGroup({ layout: this.initPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.labelTex.createView() },
        { binding: 1, resource: this.seed[0].createView() },
        { binding: 2, resource: { buffer: this.uni } }
      ] });
      const p2 = enc.beginComputePass();
      p2.setPipeline(this.initPipe);
      p2.setBindGroup(0, b);
      p2.dispatchWorkgroups(gx, gy, gz);
      p2.end();
    }
    dev.queue.submit([enc.finish()]);
    let src = 0;
    for (const step of [...this.steps, ...extraSteps]) {
      this.writeUni(step);
      const dst = src ^ 1;
      enc = dev.createCommandEncoder();
      const b = dev.createBindGroup({ layout: this.jfaPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: this.seed[src].createView() },
        { binding: 1, resource: this.seed[dst].createView() },
        { binding: 2, resource: { buffer: this.uni } }
      ] });
      const p2 = enc.beginComputePass();
      p2.setPipeline(this.jfaPipe);
      p2.setBindGroup(0, b);
      p2.dispatchWorkgroups(gx, gy, gz);
      p2.end();
      dev.queue.submit([enc.finish()]);
      src = dst;
    }
    this.lastSeed = src;
    enc = dev.createCommandEncoder();
    const bf = dev.createBindGroup({ layout: this.finalPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: this.seed[src].createView() },
      { binding: 1, resource: this.labelTex.createView() },
      { binding: 2, resource: this.sdfTex.createView() },
      { binding: 3, resource: { buffer: this.uni } },
      { binding: 4, resource: { buffer: this.palBuf } },
      { binding: 5, resource: this.attrTex.createView() },
      { binding: 6, resource: { buffer: this.modeBuf } }
    ] });
    const p = enc.beginComputePass();
    p.setPipeline(this.finalPipe);
    p.setBindGroup(0, bf);
    p.dispatchWorkgroups(gx, gy, gz);
    p.end();
    dev.queue.submit([enc.finish()]);
    if (colorSigma > 0) this.blurStage(this.colBlurPipe, colorSigma, this.sdfTex, this.scratch);
    if (distSigma > 0) this.blurStage(this.fullBlurPipe, distSigma, this.attrTex, this.scratch);
  }
  /** 3 separable Gaussian passes with the given pipeline (which channels it blurs), tex↔scratch,
   *  ending in scratch → copied back to `tex` so its identity stays stable for the renderer. */
  blurStage(pipe, sigma, tex, scratch, region) {
    const dev = this.dev, [dx, dy, dz] = this.dims;
    const { radius, w } = gaussHalfKernel2(sigma);
    const passes = [[tex, scratch, 0], [scratch, tex, 1], [tex, scratch, 2]];
    const enc = dev.createCommandEncoder();
    let passIdx = 0;
    for (const [srcT, dstT, axis] of passes) {
      const expand = region ? (2 - passIdx) * radius : 0;
      const lo = region ? [Math.max(0, region.lo[0] - expand), Math.max(0, region.lo[1] - expand), Math.max(0, region.lo[2] - expand)] : [0, 0, 0];
      const hi = region ? [Math.min(dx, region.hi[0] + expand), Math.min(dy, region.hi[1] + expand), Math.min(dz, region.hi[2] + expand)] : [dx, dy, dz];
      const ab = new ArrayBuffer(112);
      const u32 = new Uint32Array(ab), f32 = new Float32Array(ab), i32 = new Int32Array(ab);
      u32[0] = dx;
      u32[1] = dy;
      u32[2] = dz;
      u32[4] = axis;
      u32[5] = radius;
      f32.set(w, 8);
      i32[24] = lo[0];
      i32[25] = lo[1];
      i32[26] = lo[2];
      const ub = dev.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      dev.queue.writeBuffer(ub, 0, ab);
      const b = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: srcT.createView() },
        { binding: 1, resource: dstT.createView() },
        { binding: 2, resource: { buffer: ub } }
      ] });
      const bp = enc.beginComputePass();
      bp.setPipeline(pipe);
      bp.setBindGroup(0, b);
      bp.dispatchWorkgroups(Math.ceil((hi[0] - lo[0]) / 4), Math.ceil((hi[1] - lo[1]) / 4), Math.ceil((hi[2] - lo[2]) / 4));
      bp.end();
      passIdx++;
    }
    if (region) {
      const sz = [region.hi[0] - region.lo[0], region.hi[1] - region.lo[1], region.hi[2] - region.lo[2]];
      enc.copyTextureToTexture({ texture: scratch, origin: region.lo }, { texture: tex, origin: region.lo }, sz);
    } else {
      enc.copyTextureToTexture({ texture: scratch }, { texture: tex }, this.dims);
    }
    dev.queue.submit([enc.finish()]);
  }
  destroy() {
    this.seed[0].destroy();
    this.seed[1].destroy();
    this.sdfTex.destroy();
    this.attrTex.destroy();
    this.scratch.destroy();
    this.uni.destroy();
    this.palBuf.destroy();
    this.modeBuf.destroy();
  }
};

// render/label-surface-bake.ts
var DEFAULT_LABEL_SURFACE_BAKE = {
  sigmaVoxels: 0.85,
  outer: "twicing",
  keepDeepest: true,
  fillGaps: true,
  thinRule: true
};
var LABEL_SURFACE_BLOCK = 4;
var U_STRUCT = (
  /* wgsl */
  `
struct U {
  ijkToRAS : mat4x4<f32>,   // padded grid -> RAS (column-major)
  dims : vec4<u32>,          // padded grid dims; w = pad
  params : vec4<f32>,        // x = jump-flood step (voxels)
  origin : vec4<i32>,        // dispatch origin (always 0 here)
  ldims : vec4<u32>,         // label grid dims; w = flags (1 keep deepest, 2 thin rule)
  sigma : vec4<f32>,         // xyz = \u03C3 per axis (voxels), w = \u03C3 (mm)
  gap : vec4<f32>,           // xyz = widest gap filled per axis (voxels), w = outer mode (0 twicing, 1 blur, 2 mask, 3 sharp)
  spacing : vec4<f32>,       // xyz = spacing (mm), w = band (mm): distances are clamped to it
};`
);
var U_BYTES = 176;
var LABELS_WGSL = (
  /* wgsl */
  `
fn rawLabel(c : vec3<i32>) -> u32 {
  let lc = c - vec3<i32>(i32(u.dims.w));
  if (any(lc < vec3<i32>(0)) || any(lc >= vec3<i32>(u.ldims.xyz))) { return 0u; }
  return textureLoad(t_label, lc, 0).r;
}
fn shownLabel(c : vec3<i32>) -> u32 {
  let l = rawLabel(c);
  if (l == 0u || l > 255u) { return 0u; }
  return select(0u, l, textureLoad(t_pal, vec2<i32>(i32(l), 0), 0).a > 0.0);
}`
);
var GRID_GUARD = (
  /* wgsl */
  `
  let c = vec3<i32>(gid);
  if (any(c >= vec3<i32>(u.dims.xyz))) { return; }`
);
var LABEL_SURFACE_MAX_DIM = 1024;
var SEED_PACK_WGSL = (
  /* wgsl */
  `
const NO_SEED = 0xffffffffu;
fn seedPack(lo : vec3<i32>, axis : i32) -> u32 {
  let l = vec3<u32>(max(lo, vec3<i32>(0)));
  return l.x | (l.y << 10u) | (l.z << 20u) | (u32(axis) << 30u);
}
// Grid position of a seed: half a voxel along its axis from its lower voxel.
fn seedPos(s : u32) -> vec3<f32> {
  var p = vec3<f32>(f32(s & 1023u), f32((s >> 10u) & 1023u), f32((s >> 20u) & 1023u));
  let a = min(s >> 30u, 2u);
  p[a] = p[a] + 0.5;
  return p;
}
// Squared distance (mm\xB2) from grid voxel c to seed s.
fn seedDist2(c : vec3<i32>, s : u32) -> f32 {
  let d = (u.ijkToRAS * vec4<f32>(seedPos(s) - vec3<f32>(c), 0.0)).xyz;
  return dot(d, d);
}`
);
var SHARE_PACK_WGSL = (
  /* wgsl */
  `
fn sharePack(own : i32, other : i32, share : f32, near : bool) -> u32 {
  return u32(own) | (u32(other) << 8u) | (u32(round(clamp(share, 0.0, 1.0) * 32767.0)) << 16u) | select(0u, 0x80000000u, near);
}
fn shareUnpack(p : u32) -> vec4<f32> {
  return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 32767u) / 32767.0, f32(p >> 31u));
}`
);
var MASK_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_label : texture_3d<u32>;
@group(0) @binding(1) var t_pal : texture_2d<f32>;
@group(0) @binding(2) var t_out : texture_storage_3d<r32uint, write>;
@group(0) @binding(3) var<uniform> u : U;
${LABELS_WGSL}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  var inside = shownLabel(c) != 0u;
  for (var axis = 0; axis < 3; axis = axis + 1) {
    if (inside) { break; }
    let maxGap = i32(u.gap[axis] + 0.5);
    if (maxGap <= 0) { continue; }
    var e = vec3<i32>(0);
    e[axis] = 1;
    var plus = 0;
    var minus = 0;
    for (var i = 1; i <= 8; i = i + 1) {
      if (i > maxGap) { break; }
      if (plus == 0 && shownLabel(c + e * i) != 0u) { plus = i; }
      if (minus == 0 && shownLabel(c - e * i) != 0u) { minus = i; }
    }
    inside = plus > 0 && minus > 0 && plus + minus - 1 <= maxGap;
  }
  textureStore(t_out, c, vec4<u32>(select(0u, 1u, inside), 0u, 0u, 0u));
}`
);
var SEED_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_mask : texture_3d<u32>;
@group(0) @binding(1) var t_seed_out : texture_storage_3d<r32uint, write>;
@group(0) @binding(2) var<uniform> u : U;
${SEED_PACK_WGSL}
fn insideAt(c : vec3<i32>) -> bool {
  if (any(c < vec3<i32>(0)) || any(c >= vec3<i32>(u.dims.xyz))) { return false; }
  return textureLoad(t_mask, c, 0).r != 0u;
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  let inside = insideAt(c);
  var best = 1.0e30;
  var seed = NO_SEED;
  for (var axis = 0; axis < 3; axis = axis + 1) {
    var e = vec3<i32>(0);
    e[axis] = 1;
    let fd = 0.5 * u.spacing[axis];
    let pd = insideAt(c + e) != inside;
    let md = insideAt(c - e) != inside;
    if (fd < best && (pd || md)) {
      best = fd;
      seed = seedPack(select(c - e, c, pd), axis);   // the face to +e is c's; the face to -e is (c - e)'s
    }
  }
  textureStore(t_seed_out, c, vec4<u32>(seed, 0u, 0u, 0u));
}`
);
var JFA_WGSL2 = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_in : texture_3d<u32>;
@group(0) @binding(1) var t_out : texture_storage_3d<r32uint, write>;
@group(0) @binding(2) var<uniform> u : U;
${SEED_PACK_WGSL}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  let step = i32(u.params.x);
  let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
  var best = textureLoad(t_in, c, 0).r;
  var bestD = select(1.0e30, seedDist2(c, best), best != NO_SEED);
  for (var dz = -1; dz <= 1; dz = dz + 1) {
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        if (dx == 0 && dy == 0 && dz == 0) { continue; }
        let sd = textureLoad(t_in, clamp(c + vec3<i32>(dx, dy, dz) * step, vec3<i32>(0), dmax), 0).r;
        if (sd != NO_SEED) {
          let d = seedDist2(c, sd);
          if (d < bestD) { bestD = d; best = sd; }
        }
      }
    }
  }
  textureStore(t_out, c, vec4<u32>(best, 0u, 0u, 0u));
}`
);
var FINAL_WGSL2 = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_seed : texture_3d<u32>;
@group(0) @binding(1) var t_mask : texture_3d<u32>;
@group(0) @binding(2) var t_dist : texture_storage_3d<r32float, write>;
@group(0) @binding(3) var t_ind : texture_storage_3d<r32float, write>;
@group(0) @binding(4) var<uniform> u : U;
${SEED_PACK_WGSL}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  let s = textureLoad(t_seed, c, 0).r;
  let band = u.spacing.w;
  let d = select(band, min(sqrt(seedDist2(c, s)), band), s != NO_SEED);
  let inside = textureLoad(t_mask, c, 0).r != 0u;
  textureStore(t_dist, c, vec4<f32>(select(d, -d, inside), 0.0, 0.0, 0.0));
  textureStore(t_ind, c, vec4<f32>(select(0.0, 1.0, inside), 0.0, 0.0, 0.0));
}`
);
var BLUR_WGSL3 = (
  /* wgsl */
  `
struct BU { dims : vec4<u32>, axis_r : vec4<u32>, w : array<vec4<f32>, 4> };
@group(0) @binding(0) var t_in : texture_3d<f32>;
@group(0) @binding(1) var t_out : texture_storage_3d<r32float, write>;
@group(0) @binding(2) var<uniform> b : BU;
fn wt(i : u32) -> f32 { return b.w[i >> 2u][i & 3u]; }
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let c = vec3<i32>(gid);
  if (any(c >= vec3<i32>(b.dims.xyz))) { return; }
  let dmax = vec3<i32>(b.dims.xyz) - vec3<i32>(1);
  var av = vec3<i32>(0);
  av[b.axis_r.x] = 1;
  var sum = wt(0u) * textureLoad(t_in, c, 0).r;
  let R = i32(b.axis_r.y);
  for (var i = 1; i <= R; i = i + 1) {
    sum = sum + wt(u32(i)) * (textureLoad(t_in, clamp(c + av * i, vec3<i32>(0), dmax), 0).r
                            + textureLoad(t_in, clamp(c - av * i, vec3<i32>(0), dmax), 0).r);
  }
  textureStore(t_out, c, vec4<f32>(sum, 0.0, 0.0, 0.0));
}`
);
var BU_BYTES = 96;
var COMBINE_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_dist : texture_3d<f32>;
@group(0) @binding(1) var t_g1 : texture_3d<f32>;
@group(0) @binding(2) var t_g2 : texture_3d<f32>;
@group(0) @binding(3) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(4) var<uniform> u : U;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  let d = textureLoad(t_dist, c, 0).r;
  let mode = u32(u.gap.w + 0.5);
  var s = d;
  if (mode == 0u) {
    // Twicing: G smooths away the staircase but moves curved surfaces inwards (\u03C3\xB2/2 \xD7 curvature) and
    // removes thin structures; 2\xB7G\xB7f \u2212 G\xB7G\xB7f cancels that to first order.
    s = 2.0 * textureLoad(t_g1, c, 0).r - textureLoad(t_g2, c, 0).r;
  } else if (mode == 1u) {
    s = textureLoad(t_g1, c, 0).r;
  } else if (mode == 2u) {
    // The blurred inside/outside mask, crossing one half on the surface. Scaled to about a distance in
    // mm (the mask's slope across the edge is about 1/(\u03C3\xB7sqrt(2\u03C0))) so normals and the bisection see a
    // field of the same size as the others; only its sign and direction are used.
    let minSp = min(u.spacing.x, min(u.spacing.y, u.spacing.z));
    s = (0.5 - textureLoad(t_g1, c, 0).r) * max(2.5 * u.sigma.w, 1.25 * minSp);
  }
  if (mode <= 1u && (u.ldims.w & 1u) != 0u && d < 0.0 && s > 0.5 * d) {
    // The deepest voxel of a structure (a local minimum of the distance) stays inside, so a structure
    // painted in one thick slice is not smoothed out of existence.
    let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
    var deepest = true;
    for (var dz = -1; dz <= 1; dz = dz + 1) {
      for (var dy = -1; dy <= 1; dy = dy + 1) {
        for (var dx = -1; dx <= 1; dx = dx + 1) {
          if (deepest) {
            let n = clamp(c + vec3<i32>(dx, dy, dz), vec3<i32>(0), dmax);
            deepest = textureLoad(t_dist, n, 0).r >= d - 1.0e-3;
          }
        }
      }
    }
    if (deepest) { s = 0.5 * d; }
  }
  textureStore(t_out, c, vec4<f32>(s, d, 0.0, 0.0));
}`
);
var SEGMENT_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_label : texture_3d<u32>;
@group(0) @binding(1) var t_pal : texture_2d<f32>;
@group(0) @binding(2) var t_out : texture_storage_3d<r32uint, write>;
@group(0) @binding(3) var<uniform> u : U;
@group(0) @binding(4) var t_seed : texture_3d<u32>;
${LABELS_WGSL}
${SEED_PACK_WGSL}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  var l = shownLabel(c);
  if (l == 0u) {
    var nd = 1.0e30;
    for (var dz = -2; dz <= 2; dz = dz + 1) {
      for (var dy = -2; dy <= 2; dy = dy + 1) {
        for (var dx = -2; dx <= 2; dx = dx + 1) {
          let o = vec3<i32>(dx, dy, dz);
          let nl = shownLabel(c + o);
          if (nl != 0u) {
            let dd = length(vec3<f32>(o) * u.spacing.xyz);
            if (dd < nd) { nd = dd; l = nl; }
          }
        }
      }
    }
  }
  if (l == 0u) {
    let sd = textureLoad(t_seed, c, 0).r;
    if (sd != NO_SEED) {
      let lo = vec3<i32>(i32(sd & 1023u), i32((sd >> 10u) & 1023u), i32((sd >> 20u) & 1023u));
      var e = vec3<i32>(0);
      e[min(sd >> 30u, 2u)] = 1;
      l = shownLabel(lo);
      if (l == 0u) { l = shownLabel(lo + e); }
    }
  }
  textureStore(t_out, c, vec4<u32>(l, 0u, 0u, 0u));
}`
);
var INTERFACE_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_seg : texture_3d<u32>;
@group(0) @binding(1) var t_out : texture_storage_3d<r32uint, write>;
@group(0) @binding(2) var<uniform> u : U;
${SHARE_PACK_WGSL}
fn segAt(c : vec3<i32>) -> i32 {
  return i32(textureLoad(t_seg, clamp(c, vec3<i32>(0), vec3<i32>(u.dims.xyz) - vec3<i32>(1)), 0).r);
}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  let own = segAt(c);
  var first = own;
  var near = false;
  for (var dz = -1; dz <= 1; dz = dz + 1) {
    for (var dy = -1; dy <= 1; dy = dy + 1) {
      for (var dx = -1; dx <= 1; dx = dx + 1) {
        let l = segAt(c + vec3<i32>(dx, dy, dz));
        if (l != 0) {
          if (first == 0) { first = l; } else if (l != first) { near = true; }
        }
      }
    }
  }
  if (!near || own == 0) {
    textureStore(t_out, c, vec4<u32>(sharePack(own, 0, 1.0, near), 0u, 0u, 0u));
    return;
  }
  var ownShare = 0.0;
  var ol = array<i32, 4>(0, 0, 0, 0);
  var os = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  let sg = max(min(u.sigma.xyz, vec3<f32>(1.0)), vec3<f32>(1.0e-3));
  for (var dz = -2; dz <= 2; dz = dz + 1) {
    for (var dy = -2; dy <= 2; dy = dy + 1) {
      for (var dx = -2; dx <= 2; dx = dx + 1) {
        let o = vec3<i32>(dx, dy, dz);
        let l = segAt(c + o);
        if (l == 0) { continue; }
        let q = vec3<f32>(o) / sg;
        let w = exp(-0.5 * dot(q, q));
        if (l == own) { ownShare = ownShare + w; continue; }
        for (var k = 0; k < 4; k = k + 1) {
          if (ol[k] == l || ol[k] == 0) { ol[k] = l; os[k] = os[k] + w; break; }
        }
      }
    }
  }
  var other = 0;
  var oshare = -1.0;
  for (var k = 0; k < 4; k = k + 1) {
    if (ol[k] > 0 && os[k] > oshare) { other = ol[k]; oshare = os[k]; }
  }
  let share = ownShare / max(ownShare + max(oshare, 0.0), 1.0e-6);
  textureStore(t_out, c, vec4<u32>(sharePack(own, other, share, true), 0u, 0u, 0u));
}`
);
var THIN_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_label : texture_3d<u32>;
@group(0) @binding(1) var t_pal : texture_2d<f32>;
@group(0) @binding(2) var t_seg : texture_3d<u32>;
@group(0) @binding(3) var t_in : texture_3d<u32>;
@group(0) @binding(4) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(5) var<uniform> u : U;
${LABELS_WGSL}
${SHARE_PACK_WGSL}
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {${GRID_GUARD}
  var v = shareUnpack(textureLoad(t_in, c, 0).r);
  if ((u.ldims.w & 2u) != 0u && v.a > 0.5 && v.b < 0.5) {
    let own = textureLoad(t_seg, c, 0).r;
    if (own != 0u && shownLabel(c) == own) {
      let dmax = vec3<i32>(u.dims.xyz) - vec3<i32>(1);
      var sticks = false;
      for (var dz = -1; dz <= 1; dz = dz + 1) {
        for (var dy = -1; dy <= 1; dy = dy + 1) {
          for (var dx = -1; dx <= 1; dx = dx + 1) {
            if (!sticks) {
              let n = clamp(c + vec3<i32>(dx, dy, dz), vec3<i32>(0), dmax);
              sticks = textureLoad(t_seg, n, 0).r == own && shareUnpack(textureLoad(t_in, n, 0).r).b >= v.b + 0.35;
            }
          }
        }
      }
      if (!sticks) { v.b = 0.75; }
    }
  }
  textureStore(t_out, c, v);
}`
);
var BLOCK_WGSL = (
  /* wgsl */
  `${U_STRUCT}
@group(0) @binding(0) var t_if : texture_3d<f32>;
@group(0) @binding(1) var t_out : texture_storage_3d<r32uint, write>;
@group(0) @binding(2) var<uniform> u : U;
const BS = ${LABEL_SURFACE_BLOCK};
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let b = vec3<i32>(gid);
  let dimsI = vec3<i32>(u.dims.xyz);
  if (any(b >= (dimsI + vec3<i32>(BS - 1)) / BS)) { return; }
  let first = b * BS;
  var found = false;
  for (var dz = -1; dz <= BS; dz = dz + 1) {
    for (var dy = -1; dy <= BS; dy = dy + 1) {
      for (var dx = -1; dx <= BS; dx = dx + 1) {
        let v = first + vec3<i32>(dx, dy, dz);
        if (!found && all(v >= vec3<i32>(0)) && all(v < dimsI)) { found = textureLoad(t_if, v, 0).a > 0.5; }
      }
    }
  }
  textureStore(t_out, b, vec4<u32>(select(0u, 1u, found), 0u, 0u, 0u));
}`
);
var LabelSurfaceBaker = class {
  constructor(dev, labelTex, labelDims, labelIjkToRAS, opts = {}, pad = 3) {
    this.labelTex = labelTex;
    this.dev = dev;
    this.opts = { ...DEFAULT_LABEL_SURFACE_BAKE, ...opts };
    this.pad = pad;
    this.labelDims = [labelDims[0], labelDims[1], labelDims[2]];
    this.dims = [labelDims[0] + 2 * pad, labelDims[1] + 2 * pad, labelDims[2] + 2 * pad];
    const m = labelIjkToRAS.slice();
    for (let r = 0; r < 3; r++) m[r * 4 + 3] -= pad * (m[r * 4] + m[r * 4 + 1] + m[r * 4 + 2]);
    this.ijkToRAS = m;
    const col = (c) => Math.hypot(m[c], m[4 + c], m[8 + c]);
    this.spacing = [col(0), col(1), col(2)];
    this.blockDims = this.dims.map((d) => Math.ceil(d / LABEL_SURFACE_BLOCK));
    if (this.dims.some((d) => d > LABEL_SURFACE_MAX_DIM)) {
      throw new Error(`LabelSurfaceBaker: padded grid ${this.dims.join("\xD7")} exceeds ${LABEL_SURFACE_MAX_DIM} voxels on a side`);
    }
    const S = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
    const mk = (format, label, size = this.dims, extra = 0) => dev.createTexture({ label, size, dimension: "3d", format, usage: S | extra });
    this.mask = mk("r32uint", "lsb mask, then segment");
    this.seed = [mk("r32uint", "lsb seed 0, then raw shares"), mk("r32uint", "lsb seed 1")];
    this.dist = mk("r32float", "lsb distance");
    this.g1 = mk("r32float", "lsb G\xB7f");
    this.g2 = mk("r32float", "lsb indicator, then G\xB7G\xB7f");
    this.scratch = mk("r32float", "lsb blur scratch");
    this.surf = mk("rgba16float", "lsb surface", this.dims, GPUTextureUsage.COPY_SRC);
    this.ifB = mk("rgba16float", "lsb shares", this.dims, GPUTextureUsage.COPY_SRC);
    this.block = mk("r32uint", "lsb wall blocks", this.blockDims);
    this.palTex = dev.createTexture({ label: "lsb palette", size: [256, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const maxDim = Math.max(...this.dims);
    const steps = [];
    for (let s = 1 << Math.floor(Math.log2(maxDim - 1)); s >= 1; s >>= 1) steps.push(s);
    this.steps = [...steps, 2, 1];
    const ub = (size) => dev.createBuffer({ size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.uni = ub(U_BYTES);
    this.jfaUni = this.steps.map(() => ub(U_BYTES));
    this.blurUni = [ub(BU_BYTES), ub(BU_BYTES), ub(BU_BYTES)];
    const pipe = (code, label) => dev.createComputePipeline({ label, layout: "auto", compute: { module: dev.createShaderModule({ label, code }), entryPoint: "main" } });
    this.pipes = {
      mask: pipe(MASK_WGSL, "lsb mask"),
      seed: pipe(SEED_WGSL, "lsb seed"),
      jfa: pipe(JFA_WGSL2, "lsb jfa"),
      final: pipe(FINAL_WGSL2, "lsb final"),
      blur: pipe(BLUR_WGSL3, "lsb blur"),
      combine: pipe(COMBINE_WGSL, "lsb combine"),
      segment: pipe(SEGMENT_WGSL, "lsb segment"),
      interface: pipe(INTERFACE_WGSL, "lsb interface"),
      thin: pipe(THIN_WGSL, "lsb thin"),
      block: pipe(BLOCK_WGSL, "lsb block")
    };
  }
  /** The PADDED grid every texture here lives on, and its voxel → RAS matrix (row-major). */
  dims;
  ijkToRAS;
  pad;
  labelDims;
  spacing;
  dev;
  opts;
  palette = new Uint8Array(256 * 4);
  palTex;
  mask;
  // inside/outside, then (after the distance) the segment of each voxel
  seed;
  // the flood's ping-pong; seed[0] then holds the raw shares
  dist;
  g1;
  g2;
  // the indicator, then G·G·f
  scratch;
  surf;
  ifB;
  block;
  blockDims;
  uni;
  jfaUni;
  blurUni;
  steps;
  pipes;
  /** GPU bytes per padded-grid voxel, counting the r32uint master the EditableSegmentation owns, as
   *  JfaSdfBaker.bytesPerVoxel() does (52), so the two compare directly. */
  static bytesPerVoxel() {
    return 4 + 2 * 4 + 4 * 4 + 8 + 8 + 4;
  }
  options() {
    return { ...this.opts };
  }
  /** Takes effect on the next bake(). */
  setOptions(o) {
    this.opts = { ...this.opts, ...o };
  }
  /** σ in mm (of the largest spacing — of the source image, if resampled — as Slicer's SmoothingFactor is). */
  sigmaMm() {
    return Math.max(0, this.opts.sigmaVoxels) * Math.max(...this.opts.sourceSpacingMm ?? this.spacing);
  }
  /** How far the rendered surface can be from the sharp one — the margin the empty-space skip keeps. */
  skipMarginMm() {
    return Math.max(...this.spacing) + 3.5 * this.sigmaMm();
  }
  /** Palette entry (rgb 0..1, opacity 0..1). Returns true if the label was shown before and not now,
   *  or the other way round — that changes the surface and needs a bake(); a colour or an opacity
   *  change alone needs only flushPalette(). */
  setLabel(id, rgb, opacity) {
    if (id < 1 || id > 255) return false;
    const o = id * 4, wasShown = this.palette[o + 3] > 0;
    if (rgb) for (let i = 0; i < 3; i++) this.palette[o + i] = Math.round(Math.max(0, Math.min(1, rgb[i])) * 255);
    if (opacity !== null) {
      const a = Math.max(0, Math.min(1, opacity));
      this.palette[o + 3] = a > 0 ? Math.max(1, Math.round(a * 255)) : 0;
    }
    return wasShown !== this.palette[o + 3] > 0;
  }
  labelOpacity(id) {
    return this.palette[id * 4 + 3] / 255;
  }
  flushPalette() {
    this.dev.queue.writeTexture({ texture: this.palTex }, this.palette, { bytesPerRow: 256 * 4 }, [256, 1]);
  }
  surfaceTexture() {
    return this.surf;
  }
  sharesTexture() {
    return this.ifB;
  }
  blockTexture() {
    return this.block;
  }
  paletteTexture() {
    return this.palTex;
  }
  writeU(buf, step, mode) {
    const ab = new ArrayBuffer(U_BYTES);
    const f = new Float32Array(ab), u = new Uint32Array(ab);
    f.set(transpose4(this.ijkToRAS), 0);
    u[16] = this.dims[0];
    u[17] = this.dims[1];
    u[18] = this.dims[2];
    u[19] = this.pad;
    f[20] = step;
    u[28] = this.labelDims[0];
    u[29] = this.labelDims[1];
    u[30] = this.labelDims[2];
    u[31] = (this.opts.keepDeepest ? 1 : 0) | (this.opts.thinRule ? 2 : 0);
    const smm = this.sigmaMm();
    const src = this.opts.sourceSpacingMm ?? this.spacing;
    for (let a = 0; a < 3; a++) {
      f[32 + a] = smm / this.spacing[a];
      const gapMm = Math.min(4, Math.floor(smm / src[a] + 1e-6)) * src[a];
      f[36 + a] = this.opts.fillGaps ? Math.min(8, Math.floor(gapMm / this.spacing[a] + 1e-6)) : 0;
      f[40 + a] = this.spacing[a];
    }
    f[35] = smm;
    f[39] = mode;
    f[43] = Math.min(400, 64 * Math.max(...this.spacing));
    this.dev.queue.writeBuffer(buf, 0, ab);
  }
  pass(enc, name, resources, groups) {
    const pipe = this.pipes[name];
    const entries = resources.map((r, i) => r instanceof GPUBuffer ? { binding: i, resource: { buffer: r } } : { binding: i, resource: r.createView() });
    const bg = this.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });
    const p = enc.beginComputePass({ label: `lsb ${name}` });
    p.setPipeline(pipe);
    p.setBindGroup(0, bg);
    p.dispatchWorkgroups(Math.ceil(groups[0] / 4), Math.ceil(groups[1] / 4), Math.ceil(groups[2] / 4));
    p.end();
  }
  /** Separable Gaussian at the current σ (per axis), src -> dst (x), dst -> scratch (y), scratch -> dst (z). */
  blur(enc, src, dst) {
    const chain = [[src, dst], [dst, this.scratch], [this.scratch, dst]];
    chain.forEach(([a, b], axis) => this.pass(enc, "blur", [a, b, this.blurUni[axis]], this.dims));
  }
  writeBlurUniforms() {
    const smm = this.sigmaMm();
    for (let axis = 0; axis < 3; axis++) {
      const { radius, w } = gaussHalfKernel2(Math.max(smm / this.spacing[axis], 1e-3));
      const ab = new ArrayBuffer(BU_BYTES);
      const u = new Uint32Array(ab), f = new Float32Array(ab);
      u[0] = this.dims[0];
      u[1] = this.dims[1];
      u[2] = this.dims[2];
      u[4] = axis;
      u[5] = radius;
      f.set(w, 8);
      this.dev.queue.writeBuffer(this.blurUni[axis], 0, ab);
    }
  }
  /** The whole pipeline: mask → face seeds → jump flood → distance → smoothing → surface →
   *  segments → shares → thin rule → wall blocks. Uploads the palette first. Resolves when the GPU
   *  has finished it.
   *
   *  With `onProgress` the four stages go to the queue as four submits, and each one reports as
   *  the GPU FINISHES it — progress of the work itself, not of its encoding, which is instant. The
   *  message names the stage now running; `frac` is the share of the passes already done. Without
   *  a listener it is one submit, as before. */
  bake(onProgress) {
    this.flushPalette();
    const smm = this.sigmaMm();
    const outer = this.opts.outer;
    const smoothed = smm > 0;
    const mode = outer === "mask" ? 2 : !smoothed ? 3 : outer === "blur" ? 1 : 0;
    this.writeU(this.uni, 0, mode);
    this.steps.forEach((s, i) => this.writeU(this.jfaUni[i], s, mode));
    if (smoothed) this.writeBlurUniforms();
    const blurs = !smoothed ? 0 : outer === "twicing" ? 6 : 3;
    const stagePasses = [2, this.steps.length + 1, blurs + 1, 4];
    const total = stagePasses.reduce((a, b) => a + b, 0);
    const STAGES = ["finding segment boundaries", "measuring distances", smoothed ? "smoothing surfaces" : "shaping surfaces", "separating segments"];
    let enc = this.dev.createCommandEncoder({ label: "label surface bake" });
    let stage = 0, passesDone = 0;
    onProgress?.({ msg: STAGES[0], frac: 0 });
    const endStage = () => {
      if (!onProgress) return;
      this.dev.queue.submit([enc.finish()]);
      passesDone += stagePasses[stage++];
      const p = stage < STAGES.length ? { msg: STAGES[stage], frac: passesDone / total } : { msg: "surfaces ready", frac: 1 };
      this.dev.queue.onSubmittedWorkDone().then(() => onProgress(p));
      enc = this.dev.createCommandEncoder({ label: "label surface bake" });
    };
    const D = this.dims;
    this.pass(enc, "mask", [this.labelTex, this.palTex, this.mask, this.uni], D);
    this.pass(enc, "seed", [this.mask, this.seed[0], this.uni], D);
    endStage();
    let src = 0;
    this.steps.forEach((_, i) => {
      this.pass(enc, "jfa", [this.seed[src], this.seed[src ^ 1], this.jfaUni[i]], D);
      src ^= 1;
    });
    this.pass(enc, "final", [this.seed[src], this.mask, this.dist, this.g2, this.uni], D);
    endStage();
    let g1 = this.dist, g2 = this.dist;
    if (outer === "mask") {
      g1 = this.g2;
      if (smoothed) {
        this.blur(enc, this.g2, this.g1);
        g1 = this.g1;
      }
    } else if (smoothed) {
      this.blur(enc, this.dist, this.g1);
      g1 = this.g1;
      if (outer === "twicing") {
        this.blur(enc, this.g1, this.g2);
        g2 = this.g2;
      }
    }
    this.pass(enc, "combine", [this.dist, g1, g2, this.surf, this.uni], D);
    endStage();
    this.pass(enc, "segment", [this.labelTex, this.palTex, this.mask, this.uni, this.seed[src]], D);
    this.pass(enc, "interface", [this.mask, this.seed[0], this.uni], D);
    this.pass(enc, "thin", [this.labelTex, this.palTex, this.mask, this.seed[0], this.ifB, this.uni], D);
    this.pass(enc, "block", [this.ifB, this.block, this.uni], this.blockDims);
    if (onProgress) endStage();
    else this.dev.queue.submit([enc.finish()]);
    return this.dev.queue.onSubmittedWorkDone();
  }
  /** Read the surface texture back: s = the surface function (negative inside), d = the sharp signed
   *  distance, both mm, x-fastest on the padded grid. For tests. */
  async readSurface() {
    const [dx, dy, dz] = this.dims;
    const bpr = Math.ceil(dx * 8 / 256) * 256, rowU16 = bpr / 2;
    const buf = this.dev.createBuffer({ size: bpr * dy * dz, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.dev.createCommandEncoder();
    enc.copyTextureToBuffer({ texture: this.surf }, { buffer: buf, bytesPerRow: bpr, rowsPerImage: dy }, [dx, dy, dz]);
    this.dev.queue.submit([enc.finish()]);
    await buf.mapAsync(GPUMapMode.READ);
    const h = new Uint16Array(buf.getMappedRange());
    const h2f = (x) => {
      const sg = x & 32768 ? -1 : 1, e = (x & 31744) >> 10, fr = x & 1023;
      if (e === 0) return sg * 2 ** -14 * (fr / 1024);
      if (e === 31) return fr ? NaN : sg * Infinity;
      return sg * 2 ** (e - 15) * (1 + fr / 1024);
    };
    const s = new Float32Array(dx * dy * dz), d = new Float32Array(dx * dy * dz);
    for (let z = 0; z < dz; z++) for (let y = 0; y < dy; y++) for (let x = 0; x < dx; x++) {
      const i = (z * dy + y) * dx + x, j = (z * dy + y) * rowU16 + x * 4;
      s[i] = h2f(h[j]);
      d[i] = h2f(h[j + 1]);
    }
    buf.unmap();
    buf.destroy();
    return { s, d };
  }
  destroy() {
    for (const t of [this.mask, ...this.seed, this.dist, this.g1, this.g2, this.scratch, this.surf, this.ifB, this.block, this.palTex]) t.destroy();
    for (const b of [this.uni, ...this.jfaUni, ...this.blurUni]) b.destroy();
  }
};

// render/label-surface-field.ts
var LabelSurfaceField = class {
  constructor(baker, opts = {}) {
    this.baker = baker;
    this.p2t = patientToTextureFromIjkToRAS(baker.ijkToRAS, baker.dims);
    this.box = volumeAABBFromIjkToRAS(baker.ijkToRAS, baker.dims);
    this.minSp = Math.min(...baker.spacing);
    this.maxSp = Math.max(...baker.spacing);
    this.opacity = opts.opacity ?? 1;
    this.shade = opts.shade ?? [0.2, 0.85, 0.3, 32];
    this.walls = opts.walls ?? true;
    this.bothFaces = opts.bothFaces ?? true;
    this.seamPx = opts.seamPx ?? 1;
    this.clippable = opts.clippable ?? false;
  }
  kind = "lsf";
  bindingCount = 4;
  // surface (3d, linear), shares (3d), wall blocks (3d u32), palette (2d)
  clippable;
  providesSkip = true;
  intervalSampling = true;
  p2t;
  box;
  minSp;
  maxSp;
  opacity;
  shade;
  walls;
  bothFaces;
  seamPx;
  setOpacity(o) {
    this.opacity = Math.max(0, Math.min(1, o));
  }
  setWalls(on) {
    this.walls = on;
  }
  setBothFaces(on) {
    this.bothFaces = on;
  }
  setSeamPx(px) {
    this.seamPx = Math.max(0, px);
  }
  uniformFloats() {
    return 40;
  }
  // p2t(16) + dims(4) + opts(4) + shade(4) + skip(4) + bmin(4) + bmax(4)
  aabb() {
    return this.box;
  }
  // Half a voxel, as SegmentField (the renderer steps at 0.7 of this), so the two cost the same per
  // step. Smoothing can leave a one-voxel sheet a fraction of a voxel thick; the shader probes inside
  // a step that could hold one (sample_field), rather than every step being that fine.
  sampleStep() {
    return 0.5 * this.minSp;
  }
  structMembers(s) {
    return [
      `  lsf${s}_p2t : mat4x4<f32>,`,
      `  lsf${s}_dims : vec4<f32>,`,
      // padded grid dims, min spacing (mm)
      `  lsf${s}_opts : vec4<f32>,`,
      // opacity, walls, both faces, seam px
      `  lsf${s}_shade : vec4<f32>,`,
      // ka, kd, ks, shininess
      `  lsf${s}_skip : vec4<f32>,`,
      // margin (mm), max spacing, block size, min spacing
      `  lsf${s}_bmin : vec4<f32>,`,
      `  lsf${s}_bmax : vec4<f32>,`
    ].join("\n");
  }
  declareBindings(s, base) {
    return [
      `@group(0) @binding(${base}) var t_lsd${s} : texture_3d<f32>;`,
      `@group(0) @binding(${base + 1}) var t_lsl${s} : texture_3d<f32>;`,
      `@group(0) @binding(${base + 2}) var t_lsb${s} : texture_3d<u32>;`,
      `@group(0) @binding(${base + 3}) var t_lsp${s} : texture_2d<f32>;`
    ].join("\n");
  }
  skipWGSL(s) {
    return (
      /* wgsl */
      `
fn skip_lsf${s}(wp : vec3<f32>) -> f32 {
  let t = lsf${s}_tex(wp);
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) {
    // Outside the grid: leap only to its box.
    let cen = (u_material.lsf${s}_bmin.xyz + u_material.lsf${s}_bmax.xyz) * 0.5;
    let ext = (u_material.lsf${s}_bmax.xyz - u_material.lsf${s}_bmin.xyz) * 0.5;
    let q = abs(transform_point_lsf${s}(wp) - cen) - ext;
    return max(0.0, length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0));
  }
  // The SHARP distance (.g): smoothing moves the rendered surface by up to the margin from it.
  let sharp = textureSampleLevel(t_lsd${s}, s_lin, t, 0.0).g;
  if (abs(sharp) > 500.0) { return 0.0; }
  var leap = max(0.0, abs(sharp) - u_material.lsf${s}_skip.x);
  if (sharp < 0.0 && u_material.lsf${s}_opts.y > 0.5 && leap > 0.0) {
    // Inside: the next thing may be a wall. A block that holds no voxel near a wall (in it or one voxel
    // around it) holds no wall, so the ray may leap to the edge of the block it is in.
    let gp = t * u_material.lsf${s}_dims.xyz - vec3<f32>(0.5);
    let nv = clamp(vec3<i32>(floor(gp + vec3<f32>(0.5))), vec3<i32>(0), vec3<i32>(u_material.lsf${s}_dims.xyz) - vec3<i32>(1));
    let b = nv / ${LABEL_SURFACE_BLOCK};
    if (textureLoad(t_lsb${s}, b, 0).r != 0u) { return 0.0; }
    let lo = vec3<f32>(b * ${LABEL_SURFACE_BLOCK}) - vec3<f32>(0.5);
    let dv = min(gp - lo, lo + vec3<f32>(${LABEL_SURFACE_BLOCK}.0) - gp);
    leap = min(leap, max(0.0, min(dv.x, min(dv.y, dv.z))) * u_material.lsf${s}_skip.w);
  }${this.clippable ? `
  if (sharp < 0.0) {
    // Inside, a clip plane is a face too (the cap): do not leap past one.
    let ccount = u32(u_material.clip_count.x);
    for (var ci = 0u; ci < ccount; ci = ci + 1u) {
      let cp = u_material.clip_planes[ci];
      leap = min(leap, abs(dot(wp, cp.xyz) + cp.w));
    }
  }` : ""}
  return leap;
}`
    );
  }
  samplingWGSL(s) {
    const P2 = `lsf${s}`;
    return (
      /* wgsl */
      `
fn ${P2}_tex(wp : vec3<f32>) -> vec3<f32> {
  return (u_material.${P2}_p2t * vec4<f32>(transform_point_${P2}(wp), 1.0)).xyz;
}
fn ${P2}_gp(wp : vec3<f32>) -> vec3<f32> { return ${P2}_tex(wp) * u_material.${P2}_dims.xyz - vec3<f32>(0.5); }
// The surface function (negative inside). Outside the grid: outside the surface.
fn ${P2}_surf(wp : vec3<f32>) -> f32 {
  let t = ${P2}_tex(wp);
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return 1.0e3; }
  return textureSampleLevel(t_lsd${s}, s_lin, t, 0.0).r;
}
// At a texture coordinate, clamped to the grid edge \u2014 for gradient taps (the padded edge is background).
fn ${P2}_surft(t : vec3<f32>) -> f32 {
  return textureSampleLevel(t_lsd${s}, s_lin, clamp(t, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
}
// A gradient taken along the GRID axes (per voxel) to a world direction. Normals are differenced over
// one voxel per axis: on an anisotropic grid (5 mm slices) a tap a fraction of a slice apart reads the
// slope of one trilinear cell, which jumps at every slice plane \u2014 bands across the surface, one per
// slice. A one-voxel span averages that jump out. (On an isotropic grid this is what it always was.)
fn ${P2}_gridToWorld(g : vec3<f32>) -> vec3<f32> {
  let m = u_material.${P2}_p2t;
  let p3 = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
  return transpose(p3) * (u_material.${P2}_dims.xyz * g);
}
fn ${P2}_pal(l : i32) -> vec4<f32> { return textureLoad(t_lsp${s}, vec2<i32>(clamp(l, 0, 255), 0), 0); }

// Up to four segments near a point and their shares (label 0 = empty slot).
struct LsfShares${s} { l : array<i32, 4>, w : array<f32, 4> };
fn ${P2}_add(sh : ptr<function, LsfShares${s}>, l : i32, a : f32) {
  for (var k = 0; k < 4; k = k + 1) {
    if ((*sh).l[k] == l || (*sh).l[k] == 0) { (*sh).l[k] = l; (*sh).w[k] = (*sh).w[k] + a; return; }
  }
}
// The shares of the segments at a grid position: each of the 8 voxels around it gives its trilinear
// weight to its own segment and, near a wall, part of it to the other segment, in proportion of the
// shares baked there. Labels are never interpolated, so there is always a definite segment at a point.
fn ${P2}_shares(gp : vec3<f32>) -> LsfShares${s} {
  var sh : LsfShares${s};
  for (var k = 0; k < 4; k = k + 1) { sh.l[k] = 0; sh.w[k] = 0.0; }
  let dimsI = vec3<i32>(u_material.${P2}_dims.xyz);
  let base = floor(gp);
  let f = gp - base;
  var total = 0.0;
  for (var c = 0; c < 8; c = c + 1) {
    let o = vec3<i32>(c & 1, (c >> 1u) & 1, c >> 2u);
    let v = clamp(vec3<i32>(base) + o, vec3<i32>(0), dimsI - vec3<i32>(1));
    let e = textureLoad(t_lsl${s}, v, 0);
    let own = i32(e.r + 0.5);
    if (own == 0) { continue; }
    let aw = mix(vec3<f32>(1.0) - f, f, vec3<f32>(o));
    let w = max(aw.x * aw.y * aw.z, 1.0e-4);
    total = total + w;
    let other = i32(e.g + 0.5);
    if (other == 0) { ${P2}_add(&sh, own, w); }
    else { ${P2}_add(&sh, own, w * e.b); ${P2}_add(&sh, other, w * (1.0 - e.b)); }
  }
  if (total > 0.0) { for (var k = 0; k < 4; k = k + 1) { sh.w[k] = sh.w[k] / total; } }
  return sh;
}
fn ${P2}_shareOf(sh : LsfShares${s}, l : i32) -> f32 {
  var r = 0.0;
  for (var k = 0; k < 4; k = k + 1) { if (l > 0 && sh.l[k] == l) { r = sh.w[k]; } }
  return r;
}
// The segment with the largest share, not counting one (0 if none).
fn ${P2}_largest(sh : LsfShares${s}, excl : i32) -> i32 {
  var l = 0;
  var w = -1.0;
  for (var k = 0; k < 4; k = k + 1) {
    if (sh.l[k] > 0 && sh.l[k] != excl && sh.w[k] > w) { l = sh.l[k]; w = sh.w[k]; }
  }
  return l;
}
// The segment at a point; in a block with no wall it is that of the nearest voxel (one texel read).
fn ${P2}_label(wp : vec3<f32>) -> i32 {
  let gp = ${P2}_gp(wp);
  let nv = clamp(vec3<i32>(floor(gp + vec3<f32>(0.5))), vec3<i32>(0), vec3<i32>(u_material.${P2}_dims.xyz) - vec3<i32>(1));
  if (textureLoad(t_lsb${s}, nv / ${LABEL_SURFACE_BLOCK}, 0).r == 0u) { return i32(textureLoad(t_lsl${s}, nv, 0).r + 0.5); }
  return ${P2}_largest(${P2}_shares(gp), 0);
}
fn ${P2}_diffG(gp : vec3<f32>, la : i32, lb : i32) -> f32 {
  let sh = ${P2}_shares(gp);
  return ${P2}_shareOf(sh, la) - ${P2}_shareOf(sh, lb);
}
fn ${P2}_diff(wp : vec3<f32>, la : i32, lb : i32) -> f32 { return ${P2}_diffG(${P2}_gp(wp), la, lb); }
fn ${P2}_over(acc : vec4<f32>, c : vec4<f32>) -> vec4<f32> { return acc + (1.0 - acc.a) * c; }
// Lit exactly as SegmentField lights its surfaces, so the two renderers differ only in geometry and colour.
fn ${P2}_lit(col : vec3<f32>, nIn : vec3<f32>, rd : vec3<f32>, a : f32) -> vec4<f32> {
  var n = nIn;
  if (dot(n, -rd) < 0.0) { n = -n; }
  let ka = u_material.${P2}_shade.x; let kd = u_material.${P2}_shade.y;
  let ks = u_material.${P2}_shade.z; let shn = u_material.${P2}_shade.w;
  let ldn = max(dot(-rd, n), 0.0);
  let refl = normalize(2.0 * ldn * n + rd);
  let rdv = max(dot(refl, -rd), 0.0);
  var lit = col * ka + col * (kd * ldn) + vec3<f32>(ks * pow(rdv, max(shn, 1.0)));
  lit = srgb2physical(clamp(lit, vec3<f32>(0.0), vec3<f32>(1.0)));
  return vec4<f32>(lit * a, a);
}
// The colour of a point of the outer surface: its own segment's, turning to the neighbour's across
// about seamPx pixels at the seam (the share difference changes by about one per voxel), weighted by
// the two opacities so a nearly transparent neighbour hardly tints an opaque segment's edge.
fn ${P2}_faceColor(wc : vec3<f32>, l : i32, sh : LsfShares${s}) -> vec3<f32> {
  let pc = ${P2}_pal(l);
  var col = pc.rgb;
  let nb = ${P2}_largest(sh, l);
  if (nb > 0) {
    let diff = ${P2}_shareOf(sh, l) - ${P2}_shareOf(sh, nb);
    let seam = u_material.${P2}_opts.w;
    var wgt = select(0.0, 1.0, diff >= 0.0);
    if (seam > 0.0) {
      let pxVox = distance(u_cam.eye.xyz, wc) / max(u_cam.size.z, 1.0e-6) / max(u_material.${P2}_dims.w, 1.0e-6);
      wgt = clamp(0.5 + 0.5 * diff / max(pxVox * seam, 1.0e-3), 0.0, 1.0);
    }
    let nc = ${P2}_pal(nb);
    let nw = (1.0 - wgt) * nc.a;
    col = mix(col, nc.rgb, nw / max(wgt * pc.a + nw, 1.0e-6));
  }
  return col;
}
// A face of the outer surface at wc, of segment l \u2014 or, given a normal (a clip cap), a face with that normal.
fn ${P2}_surfaceFace(wc : vec3<f32>, rd : vec3<f32>, l : i32, nGiven : vec3<f32>) -> vec4<f32> {
  if (l <= 0) { return vec4<f32>(0.0); }
  let a = ${P2}_pal(l).a * u_material.${P2}_opts.x;
  if (a <= 0.0) { return vec4<f32>(0.0); }
  var n = nGiven;
  if (dot(n, n) < 0.25) {
    // \xB1 half a voxel along each grid axis (one voxel in all; not more: a structure may be one voxel thick).
    let t = ${P2}_tex(wc);
    let hd = vec3<f32>(0.5) / u_material.${P2}_dims.xyz;
    let gi = vec3<f32>(
      ${P2}_surft(t + vec3<f32>(hd.x, 0.0, 0.0)) - ${P2}_surft(t - vec3<f32>(hd.x, 0.0, 0.0)),
      ${P2}_surft(t + vec3<f32>(0.0, hd.y, 0.0)) - ${P2}_surft(t - vec3<f32>(0.0, hd.y, 0.0)),
      ${P2}_surft(t + vec3<f32>(0.0, 0.0, hd.z)) - ${P2}_surft(t - vec3<f32>(0.0, 0.0, hd.z)));
    let g = ${P2}_gridToWorld(gi);
    n = select(-rd, normalize(g), length(g) > 1.0e-6);
  }
  return ${P2}_lit(${P2}_faceColor(wc, l, ${P2}_shares(${P2}_gp(wc))), n, rd, a);
}
// The wall where the ray passes from segment la (at pa) into lb (at pb): where their shares are
// equal. Two faces: la's (the segment the ray leaves), then lb's.
fn ${P2}_wall(pa : vec3<f32>, pb : vec3<f32>, la : i32, lb : i32, rd : vec3<f32>) -> vec4<f32> {
  let ca = ${P2}_pal(la);
  let cb = ${P2}_pal(lb);
  let aA = ca.a * u_material.${P2}_opts.x;
  let aB = cb.a * u_material.${P2}_opts.x;
  let omitA = u_material.${P2}_opts.z < 0.5 && aA < 0.999 && aB >= 0.999;
  if ((aA <= 0.0 || omitA) && aB <= 0.0) { return vec4<f32>(0.0); }
  // Bisect on the share difference (positive at pa, negative at pb), then interpolate the last bracket.
  var a = 0.0;
  var b = 1.0;
  var da = 1.0e-4;
  var db = -1.0e-4;
  for (var i = 0; i < 8; i = i + 1) {
    // i = 0, 1: the two ends; then the bisection.
    let m = select(0.5 * (a + b), f32(i), i < 2);
    let dm = ${P2}_diff(mix(pa, pb, m), la, lb);
    if (i == 0) { da = max(dm, 1.0e-4); } else if (i == 1) { db = min(dm, -1.0e-4); }
    else if (dm > 0.0) { a = m; da = dm; } else { b = m; db = dm; }
  }
  let pw = mix(pa, pb, a + (b - a) * clamp(da / max(da - db, 1.0e-6), 0.0, 1.0));
  // The normal: the gradient of the share difference, from four points at the vertices of a tetrahedron
  // 0.7 voxel out along each grid axis.
  let gpw = ${P2}_gp(pw);
  var tet = array<vec3<f32>, 4>(vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0));
  var gg = vec3<f32>(0.0);
  for (var v = 0; v < 4; v = v + 1) { gg = gg + tet[v] * ${P2}_diffG(gpw + 0.7 * tet[v], lb, la); }
  let g = ${P2}_gridToWorld(gg);
  let n = select(-rd, normalize(g), length(g) > 1.0e-6);
  var acc = vec4<f32>(0.0);
  if (aA > 0.0 && !omitA) { acc = ${P2}_over(acc, ${P2}_lit(ca.rgb, n, rd, aA)); }
  if (aB > 0.0) { acc = ${P2}_over(acc, ${P2}_lit(cb.rgb, n, rd, aB)); }
  return acc;
}
// The outer surface between pa and pb, which are on opposite sides of it: bisect, then interpolate
// the last bracket.
fn ${P2}_cross(pa : vec3<f32>, pb : vec3<f32>, sa0 : f32, sb0 : f32) -> vec3<f32> {
  let inA = sa0 < 0.0;
  var a = 0.0;
  var b = 1.0;
  var sa = sa0;
  var sb = sb0;
  for (var i = 0; i < 6; i = i + 1) {
    let m = 0.5 * (a + b);
    let sm = ${P2}_surf(mix(pa, pb, m));
    if ((sm < 0.0) == inA) { a = m; sa = sm; } else { b = m; sb = sm; }
  }
  let den = sa - sb;
  let fr = select(0.5, clamp(sa / den, 0.0, 1.0), abs(den) > 1.0e-9);
  return mix(pa, pb, a + (b - a) * fr);
}
// What a sample's stretch of ray crosses, in ray order: outer faces (kind 1: at p0, of segment l0),
// walls (kind 2: from p0 in l0 to p1 in l1) and clip caps (kind 3: at p0, of l0, normal p1). Collected first and shaded in ONE loop, so the
// shading code is in the shader once \u2014 inlined at several call sites it was large enough to slow
// every step of the march, not just the ones that hit something.
struct LsfEvents${s} { n : i32, kind : array<i32, 4>, p0 : array<vec3<f32>, 4>, p1 : array<vec3<f32>, 4>, l0 : array<i32, 4>, l1 : array<i32, 4> };
fn ${P2}_push(ev : ptr<function, LsfEvents${s}>, kind : i32, p0 : vec3<f32>, p1 : vec3<f32>, l0 : i32, l1 : i32) {
  let i = (*ev).n;
  if (i < 4) { (*ev).kind[i] = kind; (*ev).p0[i] = p0; (*ev).p1[i] = p1; (*ev).l0[i] = l0; (*ev).l1[i] = l1; (*ev).n = i + 1; }
}
// The events on the stretch pa -> pb, which crosses the outer surface at most once.
fn ${P2}_events(pa : vec3<f32>, pb : vec3<f32>, sa : f32, sb : f32, ev : ptr<function, LsfEvents${s}>) {
  let inA = sa < 0.0;
  let inB = sb < 0.0;
  if (!inA && !inB) { return; }
  let walls = u_material.${P2}_opts.y > 0.5;
  var la = 0;
  var lb = 0;
  if (walls && inA) { la = ${P2}_label(pa); }
  if (walls && inB) { lb = ${P2}_label(pb); }
  if (inA != inB) {
    let wc = ${P2}_cross(pa, pb, sa, sb);
    let lc = ${P2}_label(wc);
    if (inB) {
      // Into the surface, then perhaps through a wall before pb.
      ${P2}_push(ev, 1, wc, wc, lc, 0);
      if (walls && lc > 0 && lb > 0 && lb != lc) { ${P2}_push(ev, 2, wc, pb, lc, lb); }
    } else if (walls && la > 0 && lc > 0 && la != lc) {
      // Through a wall, then out of the segment the ray is in.
      ${P2}_push(ev, 2, pa, wc, la, lc);
      ${P2}_push(ev, 1, wc, wc, lc, 0);
    } else {
      ${P2}_push(ev, 1, wc, wc, select(lc, la, la > 0), 0);
    }
    return;
  }
  // Inside at both ends: a wall if the segment changed \u2014 or two, if a segment thinner than the step
  // lies between (the middle is in another segment).
  if (!walls || la == 0 || lb == 0) { return; }
  if (la != lb) { ${P2}_push(ev, 2, pa, pb, la, lb); return; }
  let pm = 0.5 * (pa + pb);
  let lm = ${P2}_label(pm);
  if (lm != 0 && lm != la) { ${P2}_push(ev, 2, pa, pm, la, lm); ${P2}_push(ev, 2, pm, pb, lm, la); }
}
fn sample_field_${P2}(wp : vec3<f32>, rd : vec3<f32>, ds : f32) -> vec4<f32> {
  if (u_material.${P2}_opts.x <= 0.0) { return vec4<f32>(0.0); }
  var L = max(ds, 1.0e-4);
  var back = wp - rd * L;
  var cap = vec3<f32>(0.0);${this.clippable ? `
  // The stretch may start on the cut-away side of a clip plane (wp is on the kept side, or this would
  // not be called): start it at the plane, and if the plane is inside a segment, that is a face (cap).
  let ccount = u32(u_material.clip_count.x);
  var fc = -1.0;
  for (var ci = 0u; ci < ccount; ci = ci + 1u) {
    let cp = u_material.clip_planes[ci];
    let db = dot(back, cp.xyz) + cp.w;
    if (db < 0.0) {
      let f = -db / max(dot(wp, cp.xyz) + cp.w - db, 1.0e-9);
      if (f > fc) { fc = f; cap = -cp.xyz; }
    }
  }
  if (fc >= 0.0) { let f = min(fc, 1.0); back = mix(back, wp, f); L = max(L * (1.0 - f), 1.0e-4); }` : ""}
  let s1 = ${P2}_surf(wp);
  let s0 = ${P2}_surf(back);
  var pts = array<vec3<f32>, 3>(back, wp, wp);
  var ss = array<f32, 3>(s0, s1, s1);
  var stretches = 1;
  if (s0 >= 0.0 && s1 >= 0.0) {
    // Outside at both ends. A structure thinner than the step can still lie between, but only if the
    // two distances to the surface add up to less than the stretch; then look at three points inside it.
    stretches = 0;
    if (s0 + s1 < 1.5 * L) {
      for (var k = 1; k <= 3; k = k + 1) {
        let pk = back + rd * (L * f32(k) * 0.25);
        let sk = ${P2}_surf(pk);
        if (sk < 0.0) { pts[1] = pk; ss[1] = sk; stretches = 2; break; }
      }
    }
    if (stretches == 0) { return vec4<f32>(0.0); }
  }
  var ev : LsfEvents${s};
  ev.n = 0;${this.clippable ? `
  if (dot(cap, cap) > 0.25 && s0 < 0.0) { ${P2}_push(&ev, 3, back, cap, ${P2}_label(back), 0); }` : ""}
  for (var j = 0; j < stretches; j = j + 1) { ${P2}_events(pts[j], pts[j + 1], ss[j], ss[j + 1], &ev); }
  var acc = vec4<f32>(0.0);
  for (var i = 0; i < ev.n; i = i + 1) {
    var c = vec4<f32>(0.0);
    if (ev.kind[i] == 2) { c = ${P2}_wall(ev.p0[i], ev.p1[i], ev.l0[i], ev.l1[i], rd); }
    else { c = ${P2}_surfaceFace(ev.p0[i], rd, ev.l0[i], select(vec3<f32>(0.0), ev.p1[i], ev.kind[i] == 3)); }
    acc = ${P2}_over(acc, c);
  }
  return acc;
}`
    );
  }
  fillUniforms(out, off) {
    out.set(this.p2t, off);
    const d = this.baker.dims;
    out[off + 16] = d[0];
    out[off + 17] = d[1];
    out[off + 18] = d[2];
    out[off + 19] = this.minSp;
    out[off + 20] = this.opacity;
    out[off + 21] = this.walls ? 1 : 0;
    out[off + 22] = this.bothFaces ? 1 : 0;
    out[off + 23] = this.seamPx;
    out[off + 24] = this.shade[0];
    out[off + 25] = this.shade[1];
    out[off + 26] = this.shade[2];
    out[off + 27] = this.shade[3];
    out[off + 28] = this.baker.skipMarginMm();
    out[off + 29] = this.maxSp;
    out[off + 30] = LABEL_SURFACE_BLOCK;
    out[off + 31] = this.minSp;
    out[off + 32] = this.box[0][0];
    out[off + 33] = this.box[0][1];
    out[off + 34] = this.box[0][2];
    out[off + 36] = this.box[1][0];
    out[off + 37] = this.box[1][1];
    out[off + 38] = this.box[1][2];
  }
  bindEntries(_s, base) {
    return [
      { binding: base, resource: this.baker.surfaceTexture().createView() },
      { binding: base + 1, resource: this.baker.sharesTexture().createView() },
      { binding: base + 2, resource: this.baker.blockTexture().createView() },
      { binding: base + 3, resource: this.baker.paletteTexture().createView() }
    ];
  }
};

// logic/segmentation-logic.ts
function invertAffine(m) {
  const r = [m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]];
  const det = r[0] * (r[4] * r[8] - r[5] * r[7]) - r[1] * (r[3] * r[8] - r[5] * r[6]) + r[2] * (r[3] * r[7] - r[4] * r[6]);
  const i = [
    (r[4] * r[8] - r[5] * r[7]) / det,
    (r[2] * r[7] - r[1] * r[8]) / det,
    (r[1] * r[5] - r[2] * r[4]) / det,
    (r[5] * r[6] - r[3] * r[8]) / det,
    (r[0] * r[8] - r[2] * r[6]) / det,
    (r[2] * r[3] - r[0] * r[5]) / det,
    (r[3] * r[7] - r[4] * r[6]) / det,
    (r[1] * r[6] - r[0] * r[7]) / det,
    (r[0] * r[4] - r[1] * r[3]) / det
  ];
  const t = [m[3], m[7], m[11]];
  return [
    i[0],
    i[1],
    i[2],
    -(i[0] * t[0] + i[1] * t[1] + i[2] * t[2]),
    i[3],
    i[4],
    i[5],
    -(i[3] * t[0] + i[4] * t[1] + i[5] * t[2]),
    i[6],
    i[7],
    i[8],
    -(i[6] * t[0] + i[7] * t[1] + i[8] * t[2]),
    0,
    0,
    0,
    1
  ];
}
var SegmentationLogic = class _SegmentationLogic {
  constructor(device, seg, opts = {}) {
    this.seg = seg;
    this.device = device;
    let mode = opts.renderMode ?? "label";
    if (mode === "label" && seg.dims.some((d) => d + 6 > LABEL_SURFACE_MAX_DIM)) {
      console.warn(`SegmentationLogic: ${seg.dims.join("\xD7")} is too large for the label renderer; using sdf`);
      mode = "sdf";
    }
    this.renderMode = mode;
    this.sigma = opts.sigmaVoxels ?? 1;
    this.bandMm = opts.bandMm;
    this.opacity = opts.opacity ?? 1;
    this.refineDelayMs = opts.refineDelayMs ?? 180;
    this.boundaryMode = opts.boundaryMode ?? "outer";
    this.clippable = opts.clippable ?? false;
    this.regionReflood = opts.regionReflood ?? false;
    this.lsRender = { ...this.lsRender, ...opts.labelRender };
    this.onProgress = opts.onProgress;
    if (this.renderMode === "label") {
      this.lsb = new LabelSurfaceBaker(
        device,
        seg.masterTexture(),
        seg.dims,
        seg.ijkToRAS,
        { ...opts.labelBake, sigmaVoxels: this.sigma, sourceSpacingMm: opts.sourceSpacingMm }
      );
      this.setLabelColor(1, opts.color ?? [0.3, 0.85, 0.55]);
      this.labelsDirty = true;
      this.scheduleLabelBake();
      this.unsubDirty = seg.onDirty(() => {
        this.labelsDirty = true;
        this.scheduleLabelBake();
      });
      return;
    }
    this.setLabelColor(1, opts.color ?? [0.3, 0.85, 0.55]);
    if (this.renderMode === "sdf") {
      this.sdf = new JfaSdfBaker(device, seg.masterTexture(), seg.dims, seg.ijkToRAS, this.sigma, 2, this.boundaryMode);
    } else {
      this.baker = new ColorizeBaker(device, seg.masterTexture(), seg.dims);
      this.presenceTex = this.baker.output();
    }
    this.rebake();
    this.scheduleRefine();
    this.unsubDirty = seg.onDirty(() => {
      this.rebake();
      for (const cb of this.redrawCbs) cb();
      this.scheduleRefine();
    });
  }
  renderMode;
  clippable;
  lsb;
  // label path
  lsf;
  lsRender = { walls: true, bothFaces: true, seamPx: 1 };
  visibilityDirty = false;
  // label: a segment was shown or hidden since the last bake
  labelsDirty = false;
  // label: the labelmap was edited since the last bake
  bakePending = false;
  // label: a bake is queued for the end of this task
  /** label mode: GPU time of the last bake, ms (to queue completion; 0 until the first one lands). */
  lastBakeMs = 0;
  /** label mode: progress of each bake as the GPU works through it (undefined = no reports). */
  onProgress;
  bakeDone = Promise.resolve();
  // GPU completion of the latest bake
  sdf;
  // sdf path
  baker;
  // surface path
  presenceTex;
  sigma;
  bandMm;
  opacity;
  palette = new Float32Array(256 * 4);
  // label id → (r,g,b, opacity); shared by both paths
  modePalette = new Float32Array(256 * 4);
  // label id → (.x = shading mode: 0 surface / 1 volume) — sdf only
  segField;
  device;
  redrawCbs = [];
  unsubDirty;
  refineTimer;
  refineDelayMs;
  // quiescence before the settle-refine (sdf mode; capability-tuned)
  boundaryMode;
  regionReflood;
  notify() {
    for (const cb of this.redrawCbs) cb();
  }
  /** label: bake at the end of this task (coalesces a burst of edits into one bake). */
  scheduleLabelBake() {
    if (this.bakePending) return;
    this.bakePending = true;
    queueMicrotask(() => {
      this.bakePending = false;
      if (this.labelsDirty) {
        this.bakeLabels();
        this.notify();
      }
    });
  }
  /** label: one full bake (palette included), timed to queue completion. */
  bakeLabels() {
    const t0 = performance.now();
    this.bakeDone = this.lsb.bake(this.onProgress);
    this.visibilityDirty = false;
    this.labelsDirty = false;
    this.bakeDone.then(() => {
      this.lastBakeMs = performance.now() - t0;
    });
  }
  /** Resolves when the GPU has finished the latest bake — including one still queued for the end
   *  of this task — i.e. when field() shows the current labelmap. For a loader that wants to say
   *  "ready" when the surfaces are actually there, not when their work was merely submitted. */
  async ready() {
    await Promise.resolve();
    if (!this.lsb) return this.device.queue.onSubmittedWorkDone();
    return this.bakeDone;
  }
  /** Assign a display colour to a label id (0..255). Keeps the current opacity (defaults to 1 =
   *  opaque). Takes effect on the next rebake (label mode: refineNow(), a palette write). */
  setLabelColor(id, rgb) {
    if (id < 1 || id > 255) return;
    if (this.lsb) {
      const first = this.lsb.labelOpacity(id) === 0;
      if (this.lsb.setLabel(id, rgb, first ? 1 : null)) this.visibilityDirty = true;
      return;
    }
    const o = id * 4;
    this.palette[o] = rgb[0];
    this.palette[o + 1] = rgb[1];
    this.palette[o + 2] = rgb[2];
    if (this.palette[o + 3] === 0) this.palette[o + 3] = 1;
  }
  /** Per-segment opacity (0 = hidden, 1 = opaque) — palette alpha. Enables translucent surface-model
   *  rendering (see through outer segments to inner ones). Rebake/refine to apply. */
  setLabelOpacity(id, opacity) {
    if (id < 1 || id > 255) return;
    if (this.lsb) {
      if (this.lsb.setLabel(id, null, opacity)) this.visibilityDirty = true;
      return;
    }
    this.palette[id * 4 + 3] = Math.max(0, Math.min(1, opacity));
  }
  /** Per-segment shading (sdf mode): "surface" = crisp SDF shell (surface model), "volume" = DVR fill
   *  of the interior (translucent cloud). Rebake/refine to apply. The label renderer draws every
   *  segment as a surface and ignores this. */
  setLabelShading(id, shading) {
    if (id < 1 || id > 255) return;
    this.modePalette[id * 4] = shading === "volume" ? 1 : 0;
  }
  /** Re-derive the render texture from the current master + palette (FAST, in place). */
  rebake() {
    if (this.sdf) {
      this.sdf.setPalette(this.palette);
      this.sdf.setModePalette(this.modePalette);
      this.sdf.bake();
    } else this.baker.bakeInto(this.presenceTex, this.palette, this.sigma);
  }
  /** Schedule the settle-refine after quiescence (debounced; sdf mode only). */
  scheduleRefine() {
    if (!this.sdf) return;
    if (this.refineTimer !== void 0) clearTimeout(this.refineTimer);
    this.refineTimer = setTimeout(() => {
      this.refineTimer = void 0;
      this.refineNow();
    }, this.refineDelayMs);
  }
  /** Run the settle-refine now (JFA+2 + tighter distance blur + colour-seam blur), then redraw.
   *  Public so a test — or an app that knows the edit is done — can force the high-quality bake. */
  refineNow() {
    if (this.lsb) {
      if (this.visibilityDirty || this.labelsDirty) this.bakeLabels();
      else this.lsb.flushPalette();
      this.notify();
      return;
    }
    if (this.refineTimer !== void 0) {
      clearTimeout(this.refineTimer);
      this.refineTimer = void 0;
    }
    if (this.sdf) {
      this.sdf.setPalette(this.palette);
      this.sdf.setModePalette(this.modePalette);
      this.sdf.refine();
      for (const cb of this.redrawCbs) cb();
    }
  }
  /** FAST per-segment opacity refresh: attr-only rebake (no JFA re-sweep) — for visibility
   *  toggles where the labelmap and colours are unchanged.
   *
   *  With `regionRAS` (the bbox of the labels whose opacity changed): the finalize AND the
   *  seam blur run region-limited in one shot — full settled quality lands immediately, no
   *  two-phase. Without it: full-volume fast pass + a debounced full-volume seam blur. */
  /** RAS bbox → padded-SDF-grid ijk bbox with an M-voxel HALO.
   *
   *  The halo is not just room for the shell band and the blur radii. A region re-flood reuses the
   *  previous flood's seeds outside the box, and a seed OUTSIDE the box that pointed at a surface
   *  just DELETED inside it is stale — a voxel in the box that taps it inherits a phantom surface
   *  that is no longer there. Re-initialising over a wide halo rebuilds those seeds, so the halo has
   *  to be at least as wide as the spacing to the next real structure (~15-20 mm between vertebrae);
   *  at 8 voxels it was not, and one arrow step left a sliver of the hidden level on screen. The box
   *  is still a few per cent of the grid, so this costs essentially nothing (measured: a level step
   *  stays ~14 ms against ~390 ms for a full rebake). */
  static HALO = 32;
  // voxels of re-initialised ring around a region patch
  /** Largest JFA step a region patch may use: capped so a tap (reach = 2·step - 1) stays inside the
   *  halo this patch re-seeded, and can never read a seed left over from an older bake. */
  static haloMaxStep() {
    return 1 << Math.floor(Math.log2((_SegmentationLogic.HALO + 1) / 2));
  }
  regionToIjk(regionRAS, M = _SegmentationLogic.HALO) {
    const inv = invertAffine(this.sdf.sdfIjkToRAS());
    const lo = [Infinity, Infinity, Infinity];
    const hi = [-Infinity, -Infinity, -Infinity];
    for (const x of [regionRAS.lo[0], regionRAS.hi[0]]) for (const y of [regionRAS.lo[1], regionRAS.hi[1]]) for (const z of [regionRAS.lo[2], regionRAS.hi[2]]) {
      const i = inv[0] * x + inv[1] * y + inv[2] * z + inv[3];
      const j = inv[4] * x + inv[5] * y + inv[6] * z + inv[7];
      const k = inv[8] * x + inv[9] * y + inv[10] * z + inv[11];
      lo[0] = Math.min(lo[0], i);
      lo[1] = Math.min(lo[1], j);
      lo[2] = Math.min(lo[2], k);
      hi[0] = Math.max(hi[0], i);
      hi[1] = Math.max(hi[1], j);
      hi[2] = Math.max(hi[2], k);
    }
    return {
      lo: [Math.floor(lo[0]) - M, Math.floor(lo[1]) - M, Math.floor(lo[2]) - M],
      hi: [Math.ceil(hi[0]) + M, Math.ceil(hi[1]) + M, Math.ceil(hi[2]) + M]
    };
  }
  /** REGION-LIMITED settle-refine after a labelmap edit confined to `regionRAS` (e.g. a
   *  per-vertebra visibility flip written via EditableSegmentation.writeLabelRegion): the full
   *  refine quality — JFA re-flood, finalize, seam blurs — over just the region, immediately.
   *  Small regions bake in ~ms, so stepping through per-label visibility stays real-time. */
  rebakeShellRegion(regionRAS) {
    if (this.lsb) {
      this.bakeLabels();
      this.notify();
      return;
    }
    if (!this.sdf) {
      this.rebake();
      return;
    }
    const region = this.regionToIjk(regionRAS);
    const core = this.regionToIjk(regionRAS, 0);
    const reach = 2 * _SegmentationLogic.haloMaxStep();
    if (!this.regionReflood || [0, 1, 2].some((d) => core.hi[d] - core.lo[d] > reach)) {
      this.refineNow();
      return;
    }
    if (this.refineTimer !== void 0) {
      clearTimeout(this.refineTimer);
      this.refineTimer = void 0;
    }
    this.sdf.setPalette(this.palette);
    this.sdf.setModePalette(this.modePalette);
    this.sdf.refineRegion(region, _SegmentationLogic.haloMaxStep());
    for (const cb of this.redrawCbs) cb();
  }
  refreshOpacity(regionRAS) {
    if (this.lsb) {
      this.refineNow();
      return;
    }
    if (!this.sdf) {
      this.rebake();
      return;
    }
    this.sdf.setPalette(this.palette);
    if (regionRAS) {
      this.sdf.rebakeAttr(true, this.regionToIjk(regionRAS));
      for (const cb of this.redrawCbs) cb();
      return;
    }
    this.sdf.rebakeAttr(true);
    for (const cb of this.redrawCbs) cb();
  }
  /** The field to hand to the SceneRenderer once; edits update its textures in place. label mode: a
   *  LabelSurfaceField; otherwise a SegmentField whose colour comes from the texture (per-label) and
   *  whose uniform supplies the global opacity. */
  field() {
    if (this.lsb) {
      if (!this.lsf) this.lsf = new LabelSurfaceField(this.lsb, { ...this.lsRender, opacity: this.opacity, clippable: this.clippable });
      return this.lsf;
    }
    if (!this.segField) {
      const tex = this.sdf ? this.sdf.sdfTexture() : this.presenceTex;
      const voxelMm = Math.min(...this.seg.spacingMm());
      const interfaceMode = this.renderMode === "sdf" && this.boundaryMode === "all";
      const band = this.bandMm ?? (this.renderMode === "sdf" ? (interfaceMode ? 1.5 : 0.65) * voxelMm : void 0);
      const fdims = this.sdf ? this.sdf.sdfDims() : this.seg.dims;
      const fijk = this.sdf ? this.sdf.sdfIjkToRAS() : this.seg.ijkToRAS;
      this.segField = new SegmentField(tex, fdims, [1, 1, 1], {
        color: [1, 1, 1],
        opacity: this.opacity,
        ijkToRAS: fijk,
        mode: this.renderMode === "sdf" ? "sdf" : "surface",
        colorFromTexture: true,
        bandMm: band,
        clippable: this.clippable,
        attrTexture: this.sdf ? this.sdf.attrTexture() : void 0,
        // per-segment opacity (sdf)
        interfaceMode
      });
      this.segField.setVoxelMode(this.renderMode === "sdf" && this.sigma <= 0);
      this.segField.setSmoothingVox(this.sigma);
    }
    return this.segField;
  }
  /** Live GLOBAL segmentation opacity (0..1) — the field-level multiplier over every segment's own
   *  opacity. Caller does scene.syncUniforms() + redraw. */
  setGlobalOpacity(o) {
    this.opacity = o;
    this.segField?.setOpacity(o);
    this.lsf?.setOpacity(o);
  }
  /** label mode: the bake options (σ, outer surface, deepest voxel, gap fill, thin rule). */
  bakeOptions() {
    return this.lsb?.options();
  }
  /** label mode: change bake options and re-bake. */
  setBakeOptions(o) {
    if (!this.lsb) return;
    if (o.sigmaVoxels !== void 0) this.sigma = Math.max(0, o.sigmaVoxels);
    this.lsb.setOptions(o);
    this.bakeLabels();
    this.notify();
  }
  /** label mode: walls / both faces / seam width (uniforms; the caller syncs the scene on redraw). */
  renderOptions() {
    return { ...this.lsRender };
  }
  setRenderOptions(o) {
    this.lsRender = { ...this.lsRender, ...o };
    if (this.lsf) {
      this.lsf.setWalls(this.lsRender.walls);
      this.lsf.setBothFaces(this.lsRender.bothFaces);
      this.lsf.setSeamPx(this.lsRender.seamPx);
    }
    this.notify();
  }
  /** GPU bytes the render path holds, counting the master labelmap. */
  byteSize() {
    if (this.lsb) {
      const [x2, y2, z2] = this.lsb.dims;
      return x2 * y2 * z2 * LabelSurfaceBaker.bytesPerVoxel();
    }
    if (this.sdf) return this.sdf.byteSize();
    const [x, y, z] = this.seg.dims;
    return x * y * z * (8 + 4);
  }
  /** Surface smoothing, σ in VOXELS (0 = none) — the RECONSTRUCTION WIDTH of the band-limited label
   *  field. In sdf/outer mode the rendered surface is the 0.5 level set of p = G_σ * 1(label != 0):
   *  σ ≈ 0.5 is the grid's Nyquist limit, the most faithful rendition of the labels that is not
   *  aliased; below that it approaches the trilinear (voxel-faceted) reconstruction and at 0 it
   *  switches to literal cubes; above it the surface is deliberately modelled, trading ≈ σ²/2R of
   *  inward motion on convex features for smoothness. In interface ("all") mode σ still only blurs
   *  the shading distance. In surface (Gaussian presence) mode it is the presence-field Gaussian.
   *
   *  Re-bakes immediately (fast path, so a slider stays responsive) and schedules the settle
   *  refine, exactly as an edit does. */
  setSmoothing(sigmaVoxels) {
    if (this.lsb) {
      this.setBakeOptions({ sigmaVoxels });
      return;
    }
    this.sigma = Math.max(0, sigmaVoxels);
    this.sdf?.setSmoothing(this.sigma);
    this.segField?.setSmoothingVox(this.sigma);
    this.segField?.setVoxelMode(this.renderMode === "sdf" && this.sigma <= 0);
    if (this.sdf) this.sdf.resmooth();
    else this.baker.bakeInto(this.presenceTex, this.palette, this.sigma);
    for (const cb of this.redrawCbs) cb();
  }
  smoothing() {
    return this.sigma;
  }
  /** Notified after every edit (post-rebake) so the app can redraw. */
  onRedraw(cb) {
    this.redrawCbs.push(cb);
  }
  destroy() {
    if (this.refineTimer !== void 0) clearTimeout(this.refineTimer);
    this.unsubDirty();
    this.sdf?.destroy();
    this.baker?.destroy();
    this.presenceTex?.destroy();
    this.lsb?.destroy();
  }
};

// render/demos/segroulette-scene.ts
var SDF_MAX_DIM = 256;
var SLICE_OVERLAY_SIGMA = 0;
function modalityLUT(modality, maxAlpha = 0.42) {
  const lut = new Uint8Array(256 * 4);
  const m = (modality ?? "CT").toUpperCase();
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let r, g, b, a;
    if (m === "PET" || m === "PT") {
      r = Math.min(1, t * 3);
      g = Math.min(1, Math.max(0, t * 3 - 1));
      b = Math.min(1, Math.max(0, t * 3 - 2));
      a = Math.max(0, (t - 0.25) / 0.75) * 0.9;
    } else {
      r = g = b = t;
      let aa = Math.max(0, (t - 0.42) / 0.58);
      aa *= aa;
      a = Math.min(maxAlpha, aa);
    }
    lut[i * 4] = Math.round(r * 255);
    lut[i * 4 + 1] = Math.round(g * 255);
    lut[i * 4 + 2] = Math.round(b * 255);
    lut[i * 4 + 3] = Math.round(a * 255);
  }
  return lut;
}
function hueColor(i) {
  const h = i * 0.618033988749895 % 1, s = 0.62, v = 0.95;
  const k = (n) => {
    const x = (n + h * 6) % 6;
    return v - v * s * Math.max(0, Math.min(1, Math.min(x, 4 - x)));
  };
  return [k(5), k(3), k(1)];
}
function buildSegrouletteScene(gpu, format, ct, seg, opts = {}) {
  const dev = gpu.device;
  const dims = ct.dims;
  const data = ct.vol instanceof Float32Array ? ct.vol : Float32Array.from(ct.vol);
  const clim = [ct.lev - ct.win / 2, ct.lev + ct.win / 2];
  const grayLut = modalityLUT(ct.modality);
  const grayClim = [clim[0], clim[1]];
  const grayShade = [0.25, 0.7, 0.45, 20];
  let baseVolLut = grayLut;
  let baseClim = [clim[0], clim[1]];
  let baseShade = [grayShade[0], grayShade[1], grayShade[2], grayShade[3]];
  let volShift = 0;
  const scaledVolLut = (o) => {
    const l = baseVolLut.slice();
    for (let i = 0; i < 256; i++) l[i * 4 + 3] = Math.round(l[i * 4 + 3] * o);
    return l;
  };
  const volumeField = new ImageField(dev, data, dims, [1, 1, 1], baseVolLut, {
    clim,
    ijkToRAS: ct.ijkToRAS,
    shade: baseShade
  });
  const layersOf = (sg) => [sg.lab, ...sg.extra ?? []];
  const mergedLabels = (sg) => {
    const stack = layersOf(sg);
    if (stack.length === 1) return sg.lab;
    const out = new Uint8Array(sg.lab);
    for (let l = 1; l < stack.length; l++) {
      const lay = stack[l];
      for (let i = 0; i < lay.length; i++) if (lay[i]) out[i] = lay[i];
    }
    return out;
  };
  const THUMB = 64;
  const thumbs = /* @__PURE__ */ new Map();
  let thumbsBuilt = false;
  const buildThumbs = () => {
    if (thumbsBuilt || !seg) return;
    thumbsBuilt = true;
    const stack = layersOf(seg);
    const M = ct.ijkToRAS;
    const SS = 4, HR = THUMB * SS;
    const stride = Math.max(1, Math.round(Math.cbrt(dims[0] * dims[1] * dims[2] / 2e7)));
    const at = (i, j, k) => {
      const idx = (k * dims[1] + j) * dims[0] + i;
      for (let l = stack.length - 1; l >= 0; l--) if (stack[l][idx]) return stack[l][idx];
      return 0;
    };
    const bb = /* @__PURE__ */ new Map();
    for (let k = 0; k < dims[2]; k += stride) for (let j = 0; j < dims[1]; j += stride) for (let i = 0; i < dims[0]; i += stride) {
      const v = at(i, j, k);
      if (!v) continue;
      const R = M[0] * i + M[1] * j + M[2] * k + M[3];
      const A = M[4] * i + M[5] * j + M[6] * k + M[7];
      const S = M[8] * i + M[9] * j + M[10] * k + M[11];
      let e = bb.get(v);
      if (!e) {
        e = { lo: [R, A, S], hi: [R, A, S] };
        bb.set(v, e);
        continue;
      }
      if (R < e.lo[0]) e.lo[0] = R;
      if (R > e.hi[0]) e.hi[0] = R;
      if (A < e.lo[1]) e.lo[1] = A;
      if (A > e.hi[1]) e.hi[1] = A;
      if (S < e.lo[2]) e.lo[2] = S;
      if (S > e.hi[2]) e.hi[2] = S;
    }
    const sp0 = spacingFromIjkToRAS(ct.ijkToRAS);
    const rasSpacing = (axis) => {
      let best = 0, mag = -1;
      for (let c = 0; c < 3; c++) {
        const m = Math.abs(ct.ijkToRAS[axis * 4 + c]);
        if (m > mag) {
          mag = m;
          best = c;
        }
      }
      return sp0[best];
    };
    const spR = rasSpacing(0) * stride, spA = rasSpacing(1) * stride, spS = rasSpacing(2) * stride;
    const blockMm = Math.max(spR, spA, spS);
    const PAD = 4 * SS;
    const fit = (wMm, hMm) => {
      const sc = (HR - 2 * PAD) / Math.max(blockMm, wMm, hMm);
      return { sc, ox: PAD + (HR - 2 * PAD - wMm * sc) / 2, oy: PAD + (HR - 2 * PAD - hMm * sc) / 2 };
    };
    const frames = /* @__PURE__ */ new Map();
    const NO = -Infinity;
    const depth = /* @__PURE__ */ new Map();
    for (const [v, e] of bb) {
      frames.set(v, { ap: fit(e.hi[0] - e.lo[0], e.hi[2] - e.lo[2]), lat: fit(e.hi[1] - e.lo[1], e.hi[2] - e.lo[2]) });
      depth.set(v, { ap: new Float32Array(HR * HR).fill(NO), lat: new Float32Array(HR * HR).fill(NO) });
    }
    const splat = (buf, x, y, wRaw, hRaw, z) => {
      const nw = Math.max(1, Math.min(HR, wRaw)), nh = Math.max(1, Math.min(HR, hRaw));
      for (let dy = 0; dy < nh; dy++) {
        const py = y + dy;
        if (py < 0 || py >= HR) continue;
        for (let dx = 0; dx < nw; dx++) {
          const px = x + dx;
          if (px < 0 || px >= HR) continue;
          const o = py * HR + px;
          if (z > buf[o]) buf[o] = z;
        }
      }
    };
    for (let k = 0; k < dims[2]; k += stride) for (let j = 0; j < dims[1]; j += stride) for (let i = 0; i < dims[0]; i += stride) {
      const v = at(i, j, k);
      if (!v) continue;
      const f = frames.get(v), e = bb.get(v), d = depth.get(v);
      if (!f || !e || !d) continue;
      const R = M[0] * i + M[1] * j + M[2] * k + M[3];
      const A = M[4] * i + M[5] * j + M[6] * k + M[7];
      const S = M[8] * i + M[9] * j + M[10] * k + M[11];
      splat(d.ap, Math.round(f.ap.ox + (e.hi[0] - R) * f.ap.sc), Math.round(f.ap.oy + (e.hi[2] - S) * f.ap.sc), Math.ceil(spR * f.ap.sc), Math.ceil(spS * f.ap.sc), A);
      splat(d.lat, Math.round(f.lat.ox + (e.hi[1] - A) * f.lat.sc), Math.round(f.lat.oy + (e.hi[2] - S) * f.lat.sc), Math.ceil(spA * f.lat.sc), Math.ceil(spS * f.lat.sc), R);
    }
    const blurAxis = (src, r, horizontal) => {
      if (r < 1) return src;
      const out = new Float32Array(HR * HR);
      for (let y = 0; y < HR; y++) for (let x = 0; x < HR; x++) {
        const o = y * HR + x;
        if (src[o] === NO) {
          out[o] = NO;
          continue;
        }
        let sum = 0, n = 0;
        for (let t = -r; t <= r; t++) {
          const px = horizontal ? x + t : x, py = horizontal ? y : y + t;
          if (px < 0 || py < 0 || px >= HR || py >= HR) continue;
          const z = src[py * HR + px];
          if (z !== NO) {
            sum += z;
            n++;
          }
        }
        out[o] = n ? sum / n : src[o];
      }
      return out;
    };
    const smooth = (src, rx, ry) => {
      let d = src;
      for (let pass = 0; pass < 2; pass++) {
        d = blurAxis(d, rx, true);
        d = blurAxis(d, ry, false);
      }
      return d;
    };
    const render = (dsrc, out, rgb, mmPerPx, rx, ry) => {
      const d = smooth(dsrc, rx, ry);
      const lum = rgb[0] * 0.3 + rgb[1] * 0.59 + rgb[2] * 0.11;
      const SAT = 1.35;
      const sr = Math.min(1, Math.max(0, lum + (rgb[0] - lum) * SAT));
      const sg = Math.min(1, Math.max(0, lum + (rgb[1] - lum) * SAT));
      const sb = Math.min(1, Math.max(0, lum + (rgb[2] - lum) * SAT));
      const hi = new Float32Array(HR * HR * 4);
      const get = (x, y) => x < 0 || y < 0 || x >= HR || y >= HR ? NO : d[y * HR + x];
      const covered = (x, y) => get(x, y) !== NO;
      const RIM_PX = Math.max(2, Math.round(SS * 0.75));
      for (let y = 0; y < HR; y++) for (let x = 0; x < HR; x++) {
        const o = y * HR + x;
        if (d[o] === NO) continue;
        const l = get(x - 1, y), r = get(x + 1, y), u = get(x, y - 1), dn = get(x, y + 1);
        const dzdx = l !== NO && r !== NO ? (r - l) / 2 : r !== NO ? r - d[o] : l !== NO ? d[o] - l : 0;
        const dzdy = u !== NO && dn !== NO ? (dn - u) / 2 : dn !== NO ? dn - d[o] : u !== NO ? d[o] - u : 0;
        let nx = -dzdx / mmPerPx, ny = -dzdy / mmPerPx, nz = 1;
        const inv = 1 / Math.hypot(nx, ny, nz);
        nx *= inv;
        ny *= inv;
        nz *= inv;
        const LX = -0.42, LY = -0.62, LZ = 0.66;
        const lam = Math.max(0, nx * LX + ny * LY + nz * LZ);
        const hx = LX, hy = LY, hz = LZ + 1, hl = 1 / Math.hypot(hx, hy, hz);
        const spec = Math.pow(Math.max(0, (nx * hx + ny * hy + nz * hz) * hl), 26) * 0.85;
        const fill = Math.max(0, nx * 0.55 + ny * 0.35 + nz * 0.42) * 0.22;
        const rim = Math.pow(Math.max(0, nz), 0.5);
        let k = (0.1 + 1.05 * Math.pow(lam, 0.78) + fill) * (0.2 + 0.8 * rim);
        let edge = false;
        for (let dy = -RIM_PX; dy <= RIM_PX && !edge; dy++) {
          for (let dx = -RIM_PX; dx <= RIM_PX; dx++) {
            if (dx * dx + dy * dy > RIM_PX * RIM_PX) continue;
            if (!covered(x + dx, y + dy)) {
              edge = true;
              break;
            }
          }
        }
        if (edge) k *= 0.22;
        const q = o * 4;
        hi[q] = Math.min(1, sr * k + (edge ? 0 : spec));
        hi[q + 1] = Math.min(1, sg * k + (edge ? 0 : spec));
        hi[q + 2] = Math.min(1, sb * k + (edge ? 0 : spec));
        hi[q + 3] = 1;
      }
      for (let y = 0; y < THUMB; y++) for (let x = 0; x < THUMB; x++) {
        let r = 0, g = 0, b = 0, a = 0, n = 0;
        for (let sy = 0; sy < SS; sy++) for (let sx = 0; sx < SS; sx++) {
          const q = ((y * SS + sy) * HR + (x * SS + sx)) * 4;
          a += hi[q + 3];
          if (hi[q + 3] > 0) {
            r += hi[q];
            g += hi[q + 1];
            b += hi[q + 2];
            n++;
          }
        }
        const o = (y * THUMB + x) * 4;
        if (!n) {
          out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0;
          continue;
        }
        out[o] = Math.round(r / n * 255);
        out[o + 1] = Math.round(g / n * 255);
        out[o + 2] = Math.round(b / n * 255);
        out[o + 3] = Math.round(a / (SS * SS) * 255);
      }
    };
    for (const sg of segments) {
      const d = depth.get(sg.num), f = frames.get(sg.num);
      if (!d || !f) continue;
      const t = { ap: new Uint8ClampedArray(THUMB * THUMB * 4), lat: new Uint8ClampedArray(THUMB * THUMB * 4) };
      const rr = (mm, sc) => Math.max(1, Math.round(mm * sc * 0.5));
      render(d.ap, t.ap, sg.color, 1 / f.ap.sc, rr(spR, f.ap.sc), rr(spS, f.ap.sc));
      render(d.lat, t.lat, sg.color, 1 / f.lat.sc, rr(spA, f.lat.sc), rr(spS, f.lat.sc));
      thumbs.set(sg.num, t);
    }
  };
  const footprintCache = /* @__PURE__ */ new Map();
  const rasToIjk = invert(transpose4(ct.ijkToRAS));
  let stackFor = null;
  const labelAtRas = (sg, ras) => {
    const p = applyMat4(rasToIjk, ras);
    const i = Math.round(p[0]), j = Math.round(p[1]), k = Math.round(p[2]);
    if (i < 0 || j < 0 || k < 0 || i >= dims[0] || j >= dims[1] || k >= dims[2]) return 0;
    const idx = (k * dims[1] + j) * dims[0] + i;
    if (!stackFor || stackFor.sg !== sg) stackFor = { sg, layers: layersOf(sg) };
    const stack = stackFor.layers;
    for (let l = stack.length - 1; l >= 0; l--) if (stack[l][idx]) return stack[l][idx];
    return 0;
  };
  const COVER_FRACTION = 0.5;
  const GRID_FRACTION = 0.98;
  const segments = [];
  const palette = new Float32Array(256 * 4);
  const defaultOpacity = /* @__PURE__ */ new Map();
  const enumerateSegments = (sg) => {
    segments.length = 0;
    palette.fill(0);
    defaultOpacity.clear();
    const total = dims[0] * dims[1] * dims[2];
    const stack = layersOf(sg);
    const counts = new Uint32Array(256);
    for (const lay of stack) for (let i = 0; i < lay.length; i++) counts[lay[i]]++;
    for (const [num2, r, g, b] of sg.colors) {
      if (num2 === 0) continue;
      const n = num2 < 256 ? counts[num2] : 0;
      if (!n) continue;
      let rgb = [r, g, b];
      if (r === 0 && g === 0 && b === 0) rgb = hueColor(segments.length);
      if (num2 < 256) {
        palette[num2 * 4] = rgb[0];
        palette[num2 * 4 + 1] = rgb[1];
        palette[num2 * 4 + 2] = rgb[2];
        palette[num2 * 4 + 3] = 1;
      }
      defaultOpacity.set(num2, n > total * GRID_FRACTION ? 0 : n > total * COVER_FRACTION ? 0.35 : 1);
      segments.push({ num: num2, name: sg.names[num2] ?? `Segment ${num2}`, color: rgb, voxels: n });
    }
  };
  if (seg) enumerateSegments(seg);
  const segOpacity = /* @__PURE__ */ new Map();
  const opacityOf = (num2) => segOpacity.get(num2) ?? defaultOpacity.get(num2) ?? 1;
  const visPalette = () => {
    const p = palette.slice();
    for (const s of segments) if (s.num < 256) p[s.num * 4 + 3] = opacityOf(s.num);
    return p;
  };
  let colorTex;
  let labelTex;
  let paletteTex;
  let labelLayers = 0;
  const writePalette = () => {
    if (!paletteTex) return;
    const p = visPalette();
    const row = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
      row[i * 4] = Math.round(p[i * 4] * 255);
      row[i * 4 + 1] = Math.round(p[i * 4 + 1] * 255);
      row[i * 4 + 2] = Math.round(p[i * 4 + 2] * 255);
      row[i * 4 + 3] = Math.round(p[i * 4 + 3] * 255);
    }
    dev.queue.writeTexture({ texture: paletteTex, origin: [0, 1] }, row, { bytesPerRow: 256 * 4 }, [256, 1]);
  };
  const buildLabelOverlay = (sg) => {
    const stack = layersOf(sg);
    labelLayers = stack.length;
    labelTex?.destroy();
    labelTex = dev.createTexture({
      size: [dims[0], dims[1], dims[2] * labelLayers],
      dimension: "3d",
      format: "r8uint",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
    });
    for (let l = 0; l < stack.length; l++) {
      dev.queue.writeTexture(
        { texture: labelTex, origin: [0, 0, l * dims[2]] },
        stack[l],
        { bytesPerRow: dims[0], rowsPerImage: dims[1] },
        [dims[0], dims[1], dims[2]]
      );
    }
    if (!paletteTex) {
      paletteTex = dev.createTexture({
        size: [256, 2],
        format: "rgba8unorm",
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      });
    }
    writePalette();
  };
  const applyOverlay = () => {
    slice.setTextures(volumeField.volumeTexture(), colorTex);
    slice.setLabelOverlay(labelTex ?? null, paletteTex ?? null, labelLayers);
  };
  const makeOverlay = (sg) => {
    if ((sg.extra?.length ?? 0) > 0) buildLabelOverlay(sg);
    else colorTex = bakeColorizeRGBA(dev, sg.lab, dims, visPalette(), SLICE_OVERLAY_SIGMA);
  };
  if (seg) makeOverlay(seg);
  let mode = "volume";
  let segLogic;
  let editable;
  let segSigma = 1;
  const buildSdf = (sg) => {
    const cap = resampleToFit(mergedLabels(sg), dims, ct.ijkToRAS, opts.sdfMaxDim ?? SDF_MAX_DIM, opts.sdfMaxVoxels);
    if (cap.coarsened) console.warn(`SEGRoulette: SDF grid coarsened to fit the device memory budget (${cap.dims.join("\xD7")}, ${cap.vox.toFixed(2)}mm) \u2014 a remote render server would allow full resolution.`);
    editable = new EditableSegmentation(dev, cap.dims, { ijkToRAS: cap.ijkToRAS });
    const boundaryMode = labelmapHasInternalBoundary(cap.lab, cap.dims) ? "all" : "outer";
    const m = ct.ijkToRAS, sourceSpacingMm = [0, 1, 2].map((c) => Math.hypot(m[c], m[4 + c], m[8 + c]));
    segLogic = new SegmentationLogic(dev, editable, { opacity: 1, boundaryMode, sigmaVoxels: segSigma, sourceSpacingMm, refineDelayMs: opts.refineDelayMs, onProgress: opts.onProgress });
    for (const s of segments) {
      segLogic.setLabelColor(s.num, s.color);
      segLogic.setLabelOpacity(s.num, opacityOf(s.num));
    }
    editable.loadLabelmap(cap.lab);
    segLogic.refineNow();
    segLogic.onProgress = void 0;
    mode = "sdf";
  };
  if (seg && segments.length > 0) buildSdf(seg);
  let hasSeg = !!segLogic;
  const scene = new SceneRenderer(gpu, format);
  const [rasLo, rasHi] = volumeField.aabb();
  const roi = createRoiWidget(rasLo, rasHi, { coverage: 0.35 });
  let volumeOpacity = 1, segLayerOpacity = 1;
  let showVolume = true, showSeg = hasSeg;
  let roiEnabled = false, roiVisible = false;
  const currentSegFields = () => segLogic ? [segLogic.field()] : [];
  let extraFields = [];
  const rebuild = () => {
    const f = [];
    if (showVolume) f.push(volumeField);
    if (showSeg) f.push(...currentSegFields());
    if (roiVisible) {
      f.push(roi.box, roi.handles);
    }
    f.push(...extraFields);
    scene.build(f);
    scene.setBackground(0.05, 0.06, 0.09);
    if (roiEnabled) scene.setClipBox(roi.lo(), roi.hi());
    else scene.clearClip();
  };
  rebuild();
  const rebakeColorized = () => {
    if (!seg) return;
    if (labelTex) {
      writePalette();
      return;
    }
    const nt = bakeColorizeRGBA(dev, seg.lab, dims, visPalette(), SLICE_OVERLAY_SIGMA);
    const old = colorTex;
    colorTex = nt;
    slice.setTextures(volumeField.volumeTexture(), colorTex);
    old?.destroy();
  };
  const slice = new SliceRenderer(gpu, format);
  slice.setVolume(volumeField.patientToTexture(), rasLo, rasHi);
  applyOverlay();
  slice.setWindowLevel(ct.win, ct.lev);
  slice.setOverlayOpacity(seg ? 0.5 : 0);
  const center = [(rasLo[0] + rasHi[0]) / 2, (rasLo[1] + rasHi[1]) / 2, (rasLo[2] + rasHi[2]) / 2];
  const radius = Math.hypot(rasHi[0] - rasLo[0], rasHi[1] - rasLo[1], rasHi[2] - rasLo[2]) / 2;
  return {
    scene,
    slice,
    center,
    radius,
    rasLo,
    rasHi,
    ijkToRAS: ct.ijkToRAS,
    dims,
    win: ct.win,
    lev: ct.lev,
    segments,
    mode,
    hasSeg,
    roi,
    segOverlap: seg?.overlap && seg.overlap.voxels > 0 ? seg.overlap : null,
    segmentThumbnails(num2) {
      if (!seg) return null;
      buildThumbs();
      const t = thumbs.get(num2);
      return t ? { ap: t.ap, lat: t.lat, size: THUMB } : null;
    },
    segmentSliceFootprint(num2, orient, throughRAS) {
      if (!seg) return null;
      const fixed = orient === "axial" ? 2 : orient === "coronal" ? 1 : 0;
      const a = fixed === 0 ? 1 : 0, b = fixed === 2 ? 1 : 2;
      const key = `${num2}|${orient}|${throughRAS[fixed].toFixed(3)}`;
      const cached = footprintCache.get(key);
      if (cached !== void 0) return cached;
      const sp = spacingFromIjkToRAS(ct.ijkToRAS);
      const step = Math.max(0.3, Math.min(sp[0], sp[1], sp[2]));
      const probe = [0, 0, 0];
      probe[fixed] = throughRAS[fixed];
      let n = 0, sa = 0, sb = 0;
      let loA = Infinity, hiA = -Infinity, loB = Infinity, hiB = -Infinity;
      for (let va = rasLo[a]; va <= rasHi[a]; va += step) {
        probe[a] = va;
        for (let vb = rasLo[b]; vb <= rasHi[b]; vb += step) {
          probe[b] = vb;
          if (labelAtRas(seg, probe) !== num2) continue;
          n++;
          sa += va;
          sb += vb;
          if (va < loA) loA = va;
          if (va > hiA) hiA = va;
          if (vb < loB) loB = vb;
          if (vb > hiB) hiB = vb;
        }
      }
      let out = null;
      if (n) {
        const c = [0, 0, 0], lo = [0, 0, 0], hi = [0, 0, 0];
        c[fixed] = lo[fixed] = hi[fixed] = throughRAS[fixed];
        c[a] = sa / n;
        c[b] = sb / n;
        lo[a] = loA;
        hi[a] = hiA;
        lo[b] = loB;
        hi[b] = hiB;
        out = { centroid: c, lo, hi };
      }
      if (footprintCache.size > 256) footprintCache.clear();
      footprintCache.set(key, out);
      return out;
    },
    segmentAlongRay(origin, dir) {
      if (!seg) return null;
      const L = Math.hypot(dir[0], dir[1], dir[2]) || 1;
      const d = [dir[0] / L, dir[1] / L, dir[2] / L];
      let t0 = 0, t1 = Infinity;
      for (let a = 0; a < 3; a++) {
        if (Math.abs(d[a]) < 1e-9) {
          if (origin[a] < rasLo[a] || origin[a] > rasHi[a]) return null;
          continue;
        }
        const ta = (rasLo[a] - origin[a]) / d[a], tb = (rasHi[a] - origin[a]) / d[a];
        t0 = Math.max(t0, Math.min(ta, tb));
        t1 = Math.min(t1, Math.max(ta, tb));
      }
      if (t1 <= t0) return null;
      const sp = spacingFromIjkToRAS(ct.ijkToRAS);
      const step = Math.max(0.25, Math.min(sp[0], sp[1], sp[2]) * 0.5);
      const visible = (num2) => {
        if (!num2) return null;
        const sgm = segments.find((x) => x.num === num2);
        return sgm && opacityOf(num2) > 0 ? sgm : null;
      };
      const march = (tol) => {
        for (let t = t0; t <= t1; t += step) {
          const ras = [origin[0] + d[0] * t, origin[1] + d[1] * t, origin[2] + d[2] * t];
          const sgm = visible(labelAtRas(seg, ras));
          if (sgm) return { num: sgm.num, name: sgm.name, color: sgm.color, ras };
          if (tol <= 0) continue;
          for (let a = 0; a < 6; a++) {
            const o2 = [ras[0], ras[1], ras[2]];
            o2[a >> 1] += a & 1 ? tol : -tol;
            const s2 = visible(labelAtRas(seg, o2));
            if (s2) return { num: s2.num, name: s2.name, color: s2.color, ras: o2 };
          }
        }
        return null;
      };
      return march(0) ?? march(Math.max(sp[0], sp[1], sp[2]) * 1.5);
    },
    segmentAt(ras) {
      if (!seg) return null;
      const num2 = labelAtRas(seg, ras);
      if (!num2) return null;
      const s = segments.find((x) => x.num === num2);
      return s ? { num: s.num, name: s.name, color: s.color } : null;
    },
    writeSlice(k, slice2) {
      volumeField.updateSlab(k, slice2);
    },
    setVolumeWindow(lo, hi) {
      grayClim[0] = lo;
      grayClim[1] = hi;
      if (baseVolLut === grayLut) {
        baseClim = [lo, hi];
        volumeField.setClim(lo, hi);
      }
    },
    attachSegmentation(sg) {
      seg = sg;
      thumbs.clear();
      thumbsBuilt = false;
      footprintCache.clear();
      enumerateSegments(sg);
      if (!segments.length) return;
      colorTex?.destroy();
      colorTex = void 0;
      makeOverlay(sg);
      applyOverlay();
      buildSdf(sg);
      hasSeg = !!segLogic;
      showSeg = hasSeg && segLayerOpacity > 1e-3;
      this.hasSeg = hasSeg;
      this.mode = mode;
      this.segments = segments;
      this.segOverlap = sg.overlap && sg.overlap.voxels > 0 ? sg.overlap : null;
      rebuild();
    },
    setLayers(sv, ss) {
      this.setVolumeOpacity(sv ? 1 : 0);
      this.setSegOpacity(ss ? 1 : 0);
    },
    setVolumeOpacity(o) {
      volumeOpacity = Math.max(0, Math.min(1, o));
      const was = showVolume;
      showVolume = volumeOpacity > 1e-3;
      volumeField.setLUT(scaledVolLut(volumeOpacity));
      if (was !== showVolume) rebuild();
    },
    volumeOpacity: () => volumeOpacity,
    setVolumePreset(bake) {
      if (bake) {
        baseVolLut = bake.lut;
        baseClim = [bake.clim[0], bake.clim[1]];
        baseShade = bake.shade;
      } else {
        baseVolLut = grayLut;
        baseClim = [grayClim[0], grayClim[1]];
        baseShade = grayShade;
      }
      volumeField.setLUT(scaledVolLut(volumeOpacity));
      volumeField.setClim(baseClim[0] + volShift, baseClim[1] + volShift);
      volumeField.setShade(baseShade);
      scene.syncUniforms();
    },
    setVolumeShift(hu) {
      volShift = hu;
      volumeField.setClim(baseClim[0] + volShift, baseClim[1] + volShift);
      scene.syncUniforms();
    },
    volumeShift: () => volShift,
    setSegOpacity(o) {
      segLayerOpacity = Math.max(0, Math.min(1, o));
      const was = showSeg;
      showSeg = hasSeg && segLayerOpacity > 1e-3;
      segLogic?.setGlobalOpacity(segLayerOpacity);
      if (was !== showSeg) rebuild();
      else scene.syncUniforms();
    },
    segOpacity: () => segLayerOpacity,
    setSegSmoothing(sigmaVoxels) {
      segSigma = Math.max(0, sigmaVoxels);
      segLogic?.setSmoothing(segSigma);
      scene.syncUniforms();
    },
    segSmoothing: () => segSigma,
    setSegmentOpacity(num2, opacity) {
      const o = Math.max(0, Math.min(1, opacity));
      if (o >= 1) segOpacity.delete(num2);
      else segOpacity.set(num2, o);
      rebakeColorized();
      segLogic?.setLabelOpacity(num2, o);
      segLogic?.refineNow();
    },
    setSegmentOpacities(entries) {
      for (const [num2, opacity] of entries) {
        const o = Math.max(0, Math.min(1, opacity));
        if (o >= 1) segOpacity.delete(num2);
        else segOpacity.set(num2, o);
        segLogic?.setLabelOpacity(num2, o);
      }
      rebakeColorized();
      segLogic?.refineNow();
    },
    segmentOpacity: (num2) => opacityOf(num2),
    setSegmentVisible(num2, visible) {
      this.setSegmentOpacity(num2, visible ? 1 : 0);
    },
    isSegmentVisible: (num2) => opacityOf(num2) > 0,
    setRoiEnabled(on) {
      roiEnabled = on;
      rebuild();
    },
    setRoiVisible(on) {
      roiVisible = on;
      rebuild();
    },
    roiEnabled: () => roiEnabled,
    roiVisible: () => roiVisible,
    setExtraFields(fields) {
      extraFields = fields;
      rebuild();
    },
    reclip() {
      if (roiEnabled) scene.setClipBox(roi.lo(), roi.hi());
      else scene.clearClip();
      scene.syncUniforms();
    },
    ready() {
      return segLogic?.ready() ?? Promise.resolve();
    },
    destroy() {
      segLogic?.destroy();
      editable?.destroy();
    }
  };
}

// render/demos/crosshair.ts
function createCrosshair(visible = true) {
  const listeners2 = /* @__PURE__ */ new Set();
  const notify = () => {
    for (const cb of listeners2) cb();
  };
  const st = {
    ras: null,
    visible,
    set(ras) {
      this.ras = ras;
      notify();
    },
    toggle(on) {
      this.visible = on ?? !this.visible;
      notify();
    },
    onChange(cb) {
      listeners2.add(cb);
      return () => listeners2.delete(cb);
    }
  };
  return st;
}
function drawCross(ctx, x, y, opts = {}) {
  const size = opts.size ?? 11, gap = opts.gap ?? 3;
  ctx.save();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = opts.color ?? "rgba(120,220,255,0.95)";
  ctx.shadowColor = "rgba(0,0,0,0.8)";
  ctx.shadowBlur = 2;
  ctx.beginPath();
  ctx.moveTo(x - size, y);
  ctx.lineTo(x - gap, y);
  ctx.moveTo(x + gap, y);
  ctx.lineTo(x + size, y);
  ctx.moveTo(x, y - size);
  ctx.lineTo(x, y - gap);
  ctx.moveTo(x, y + gap);
  ctx.lineTo(x, y + size);
  ctx.stroke();
  ctx.restore();
}
function rasToScreen3D(cam, ras, w, h) {
  const vp = multiply(perspectiveZO(cam.viewAngle * Math.PI / 180, w / h, 1, 1e5), lookAt(cam.position, cam.focalPoint, cam.viewUp));
  const cw = vp[3] * ras[0] + vp[7] * ras[1] + vp[11] * ras[2] + vp[15];
  if (cw <= 0) return null;
  return {
    x: (vp[0] * ras[0] + vp[4] * ras[1] + vp[8] * ras[2] + vp[12]) / cw * 0.5 + 0.5,
    y: 1 - ((vp[1] * ras[0] + vp[5] * ras[1] + vp[9] * ras[2] + vp[13]) / cw * 0.5 + 0.5)
  };
}
var uvOf = (canvas, e) => {
  const r = canvas.getBoundingClientRect();
  return { u: (e.clientX - r.left) / r.width, v: (e.clientY - r.top) / r.height, aspect: r.width / r.height };
};
var isShiftHover = (e) => e.shiftKey && e.buttons === 0;
function mountCrosshair(cfg) {
  const state = createCrosshair(cfg.visible ?? true);
  const slices = ["axial", "coronal", "sagittal"];
  const all = [...slices, "threeD"];
  const ctx = {};
  for (const cell of all) {
    const o = document.createElement("canvas");
    o.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;border-radius:6px;background:transparent;";
    cfg.cells[cell].parentElement.appendChild(o);
    ctx[cell] = { c: o, g: o.getContext("2d") };
  }
  const redraw = () => {
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    for (const cell of all) {
      const { c, g } = ctx[cell];
      const w = cfg.cells[cell].clientWidth, h = cfg.cells[cell].clientHeight;
      if (!w || !h) continue;
      if (c.width !== Math.floor(w * dpr)) {
        c.width = Math.floor(w * dpr);
        c.height = Math.floor(h * dpr);
      }
      g.setTransform(c.width / w, 0, 0, c.height / h, 0, 0);
      g.clearRect(0, 0, w, h);
      if (!state.visible || !state.ras) continue;
      if (cell === "threeD") {
        const s = rasToScreen3D(cfg.getCamera(), state.ras, w, h);
        if (s) drawCross(g, s.x * w, s.y * h);
      } else {
        const pr = cfg.getSlice().rasToView(cell, cfg.getOffset(cell), state.ras, w / h);
        if (pr.u >= 0 && pr.u <= 1 && pr.v >= 0 && pr.v <= 1) drawCross(g, pr.u * w, pr.v * h);
      }
    }
  };
  state.onChange(redraw);
  let inFlight = false, queued = null;
  const pick3d = async (u, v) => {
    const seg = cfg.pick3d?.(u, v);
    if (seg) {
      state.set(seg);
      cfg.onJump(seg);
      return;
    }
    inFlight = true;
    const ras = await cfg.getScene().pick(u, v);
    inFlight = false;
    if (ras) {
      state.set(ras);
      cfg.onJump(ras);
    }
    if (queued) {
      const q = queued;
      queued = null;
      pick3d(q.u, q.v);
    }
  };
  cfg.cells.threeD.addEventListener("pointermove", (e) => {
    if (!isShiftHover(e)) return;
    const { u, v } = uvOf(cfg.cells.threeD, e);
    if (inFlight) queued = { u, v };
    else pick3d(u, v);
  });
  for (const cell of slices) {
    cfg.cells[cell].addEventListener("pointermove", (e) => {
      if (!isShiftHover(e)) return;
      const { u, v, aspect } = uvOf(cfg.cells[cell], e);
      const ras = cfg.getSlice().viewToRas(cell, cfg.getOffset(cell), u, v, aspect);
      state.set(ras);
      cfg.onJump(ras);
    });
  }
  return { state, redraw };
}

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
function framedCamera(center, radius, distMul = 2.6) {
  return new VtkCamera(
    [center[0], center[1] + radius * distMul, center[2]],
    [...center],
    [0, 0, 1],
    30
  );
}

// render/demos/slice-control.ts
function attachSliceControls(canvas, cfg) {
  const SCROLL_PX = cfg.scrollPx ?? 7;
  const h = cfg.hooks ?? {};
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
      h.onZoom?.();
      return;
    }
    cfg.step(e.deltaY < 0);
    cfg.redraw();
    h.onScroll?.(e.deltaY < 0);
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
      if (dbl && h.onDoubleClick?.()) {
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
    if (h.onLeftGrab?.(u, v, w, hh)) {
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
      h.onLeftDrag?.(u, v, w, hh);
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
    if (e.buttons === 0 && h.onHover) {
      const { u, v, w, h: hh } = uv(e);
      h.onHover(u, v, w, hh);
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
      h.onLeftDrop?.(m);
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
function attachViewGrid(grid, cells, onResize) {
  let maxed = null;
  const cellDiv = (cell) => grid.querySelector(`.cell[data-cell="${cell}"]`);
  return {
    toggleMax(cell) {
      maxed = maxed === cell ? null : cell;
      for (const n of cells) cellDiv(n).classList.toggle("max", n === maxed);
      grid.classList.toggle("has-max", maxed !== null);
      requestAnimationFrame(onResize);
    },
    isMax(cell) {
      return maxed === cell;
    },
    maxCell: () => maxed
  };
}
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
var sub2 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var dot2 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
function camMatrices(cam, w, h) {
  const view = lookAt(cam.position, cam.focalPoint, cam.viewUp);
  const proj = perspectiveZO(cam.viewAngle * Math.PI / 180, w / h, 1, 1e5);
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
    const ro = near, rd = sub2(far, near);
    const n = sub2(camera.position, camera.focalPoint);
    const denom = dot2(rd, n);
    if (Math.abs(denom) < 1e-9) return [...planePt];
    const t = dot2(sub2(planePt, ro), n) / denom;
    return [ro[0] + rd[0] * t, ro[1] + rd[1] * t, ro[2] + rd[2] * t];
  };
  const pick = (e) => {
    const { x, y, rw, rh } = cursorCss(e);
    const { w, h } = opts.getSize();
    const { vp } = camMatrices(camera, w, h);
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
    const h = pick(e);
    if (!h) return;
    e.stopPropagation();
    e.preventDefault();
    grabbed = h;
    grabbedId = e.pointerId;
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = h.cursor ? h.cursor : "grabbing";
    opts.onDragStart?.(h);
    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
    window.addEventListener("pointercancel", onCancel, true);
  };
  const onMove = (e) => {
    if (!grabbed || e.pointerId !== grabbedId) return;
    e.stopPropagation();
    const { x, y, rw, rh } = cursorCss(e);
    const { w, h } = opts.getSize();
    const { invVp } = camMatrices(camera, w, h);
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
    const h = pick(e);
    if (h !== hovered) {
      hovered = h;
      canvas.style.cursor = h ? h.cursor ?? "grab" : "";
      opts.onHover?.(h);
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
function createMosaic(host, opts = {}) {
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
    const hostPos = getComputedStyle(host).position;
    if (hostPos === "static") host.style.position = "relative";
  }
  host.appendChild(wrap);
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
    thumb(n, w, h, rgba) {
      const aspect = w / h;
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
      tmp.height = h;
      tctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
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
    preview(w, h, rgba) {
      preview_.width = w;
      preview_.height = h;
      preview_.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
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
      const h = document.createElement("div");
      h.textContent = title;
      h.style.cssText = "font:700 14px -apple-system,system-ui,sans-serif;color:#ff6b74;margin-bottom:7px;";
      const d = document.createElement("div");
      d.textContent = detail;
      d.style.cssText = "word-break:break-word;color:#f2dfe1;";
      card.appendChild(h);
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
      if (!wrap.isConnected) host.appendChild(wrap);
    }
  };
}

// render/demos/sl-logo.ts
var SL_LOGO = "data:image/png;base64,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";
var SL_FAVICON = "data:image/png;base64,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";

// render/demos/sl-chrome.ts
var DEFAULT_HELP = [
  { title: "3D view", rows: [
    ["Left-drag", "Rotate"],
    ["Right-drag", "Zoom"],
    ["Middle / Shift+Left-drag", "Pan"],
    ["Wheel / two-finger", "Zoom (dolly)"],
    ["Double-click", "Maximize / restore"],
    ["Shift + move", "Pick \u2192 jump slices to the point"]
  ] },
  { title: "Endovascular flight (fly-inside / endo demo)", rows: [
    ["Up / Down", "Move in / out along the view axis"],
    ["Left / Right", "Yaw"],
    ["Shift + Left/Right", "Pitch"],
    ["Ctrl + Left/Right", "Roll"],
    ["Space", "Toggle forward cruise"],
    ["Shift + Space", "Toggle reverse cruise"],
    ["Escape", "Stop"],
    ["Left-drag", "Look around"],
    ["Shift + click", "Autopilot target"],
    ["Speed slider", "Travel speed in mm/s (live, applies mid-flight)"]
  ] },
  { title: "Slice views", rows: [
    ["Wheel / Left-drag", "Scroll through slices"],
    ["Right-drag / \u2318-wheel", "Zoom this slice"],
    ["Middle / Shift+Left-drag", "Pan"],
    ["Double-click", "Maximize / restore"],
    ["R", "Reset pan/zoom"],
    ["Shift + move", "Jump the other views to the point under the cursor"]
  ] }
];
function glass(el, extra = "") {
  el.style.cssText += ";background:linear-gradient(135deg,rgba(58,64,88,.55),rgba(20,24,38,.66));backdrop-filter:blur(20px) saturate(1.6);-webkit-backdrop-filter:blur(20px) saturate(1.6);border:1px solid rgba(255,255,255,.2);box-shadow:0 18px 50px rgba(0,0,0,.55);" + extra;
}
function installChrome(opts) {
  const controls = opts.controls ?? [];
  const host = opts.container ?? document.body;
  const help = (opts.help === false ? [] : opts.help) ?? DEFAULT_HELP;
  try {
    if (typeof document !== "undefined" && document.head && !document.querySelector('link[rel~="icon"]')) {
      const link = document.createElement("link");
      link.rel = "icon";
      link.href = SL_FAVICON;
      document.head.appendChild(link);
    }
  } catch {
  }
  let helpBtn = null;
  if (opts.help !== false) {
    helpBtn = document.createElement("button");
    helpBtn.textContent = "?";
    helpBtn.title = "Controls & key bindings";
    helpBtn.style.cssText = "position:fixed;top:12px;left:12px;z-index:74;width:32px;height:32px;padding:0;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;border-radius:50%;color:#cfe6ff;font:700 15px -apple-system,system-ui,sans-serif;";
    glass(helpBtn);
    helpBtn.onclick = openHelp;
    host.appendChild(helpBtn);
  }
  let helpEl = null;
  function openHelp() {
    if (helpEl) return;
    helpEl = document.createElement("div");
    helpEl.style.cssText = "position:fixed;inset:0;z-index:96;display:flex;align-items:center;justify-content:center;background:rgba(6,8,14,.55);font:13px/1.5 -apple-system,system-ui,sans-serif;color:#e8eeff;";
    helpEl.addEventListener("mousedown", (e) => {
      if (e.target === helpEl) closeHelp();
    });
    const panel = document.createElement("div");
    panel.style.cssText = "max-width:min(640px,92vw);max-height:86vh;overflow-y:auto;padding:22px 26px;border-radius:16px;color:#eaf0ff;";
    glass(panel);
    panel.innerHTML = `<div style="font:800 20px -apple-system,system-ui,sans-serif;margin-bottom:4px">SlicerLive \u2014 controls</div>`;
    for (const sec of help) {
      const rows2 = sec.rows.map(([k, d]) => `<div style="font:600 12px ui-monospace,Menlo,monospace;color:#fff5d6;white-space:nowrap">${k}</div><div style="color:rgba(232,238,255,.85)">${d}</div>`).join("");
      panel.innerHTML += `<div style="margin-top:14px;padding:12px 14px;border-radius:10px;background:rgba(255,255,255,.04);border:1px solid rgba(255,255,255,.08)"><div style="font:700 11px -apple-system,system-ui,sans-serif;letter-spacing:1.1px;text-transform:uppercase;color:#9fe9ff;margin-bottom:9px">${sec.title}</div><div style="display:grid;grid-template-columns:max-content 1fr;gap:6px 16px;align-items:baseline">${rows2}</div></div>`;
    }
    panel.innerHTML += `<div style="margin-top:16px;font-size:12px;color:rgba(232,238,255,.55)">Press <b style="color:#fff5d6">esc</b> or click outside to dismiss.</div>`;
    helpEl.appendChild(panel);
    host.appendChild(helpEl);
    document.addEventListener("keydown", escClose, true);
  }
  function escClose(e) {
    if (e.key === "Escape") closeHelp();
  }
  function closeHelp() {
    if (helpEl) {
      helpEl.remove();
      helpEl = null;
      document.removeEventListener("keydown", escClose, true);
    }
  }
  const logo = document.createElement("div");
  logo.id = "sl-badge";
  logo.title = "SlicerLive \u2014 visualization";
  logo.style.cssText = "position:fixed;z-index:74;cursor:pointer;user-select:none;display:flex;flex-direction:column;align-items:center;gap:4px;padding:7px 12px 6px;border-radius:14px;background:#121826;border:1px solid rgba(255,255,255,.12);box-shadow:0 10px 30px rgba(0,0,0,.55),inset 0 1px 0 rgba(255,255,255,.06);transition:transform 120ms ease-out;";
  const mark = document.createElement("img");
  mark.src = SL_LOGO;
  mark.alt = "SlicerLive";
  mark.style.cssText = "height:40px;width:auto;display:block;filter:drop-shadow(0 0 5px rgba(255,200,80,.5));";
  const word = document.createElement("div");
  word.innerHTML = 'Slicer<b style="color:#ffd34d">Live</b>';
  word.style.cssText = "font:800 12px/1 -apple-system,system-ui,sans-serif;letter-spacing:.5px;color:#eef7ff;text-shadow:0 0 14px rgba(255,210,90,.4);";
  logo.appendChild(mark);
  logo.appendChild(word);
  host.appendChild(logo);
  const place = () => {
    const a = opts.anchor;
    const r = a && a.getClientRects().length ? a.getBoundingClientRect() : null;
    if (r && r.width > 2 && r.height > 2) {
      logo.style.top = Math.round(r.top + 8) + "px";
      logo.style.right = Math.round(globalThis.innerWidth - r.right + 8) + "px";
    } else {
      logo.style.top = "10px";
      logo.style.right = "12px";
    }
  };
  place();
  requestAnimationFrame(place);
  globalThis.addEventListener("resize", place);
  const anchorRO = opts.anchor && "ResizeObserver" in globalThis ? new ResizeObserver(place) : null;
  anchorRO?.observe(opts.anchor);
  const pop = document.createElement("div");
  pop.id = "sl-popup";
  pop.style.cssText = "position:fixed;z-index:73;min-width:210px;max-width:300px;max-height:84vh;overflow-y:auto;padding:10px 12px;border-radius:12px;color:#eaf0ff;font:13px -apple-system,system-ui,sans-serif;opacity:0;pointer-events:none;transform:translateY(-6px);transition:opacity 120ms ease-out,transform 120ms ease-out;";
  glass(pop);
  host.appendChild(pop);
  const paintSw = (sw, on) => {
    sw.style.background = on ? "linear-gradient(180deg,#9fe9ff,#54c6f0)" : "rgba(255,255,255,.18)";
    sw.innerHTML = `<span style="position:absolute;top:2px;left:${on ? 17 : 2}px;width:15px;height:15px;border-radius:50%;background:#fff;transition:left 120ms;box-shadow:0 1px 3px rgba(0,0,0,.4)"></span>`;
  };
  const afterPaint = (fn) => requestAnimationFrame(() => requestAnimationFrame(fn));
  const paintTri = (box, level, color) => {
    const pct = Math.round(level * 100);
    const c = `rgb(${Math.round(color[0] * 255)},${Math.round(color[1] * 255)},${Math.round(color[2] * 255)})`;
    box.style.opacity = level < 0.02 ? "0.75" : "1";
    box.innerHTML = `<span style="position:absolute;left:0;top:0;bottom:0;width:${pct}%;background:${c};opacity:.9"></span><span style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font:700 10px -apple-system,system-ui,sans-serif;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.75)">${pct}%</span>`;
  };
  const triNext = (v) => v > 0.66 ? 0.5 : v > 0.04 ? 0 : 1;
  const attachOpacity = (box, get, set, color, onChange) => {
    box.style.cursor = "ew-resize";
    box.title = "Click: 100% \u2192 50% \u2192 off \xB7 Drag sideways for a live opacity slider";
    const paint = () => paintTri(box, get(), color);
    paint();
    let startX = 0, startV = 0, dragged = false, id = -1;
    box.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      startX = e.clientX;
      startV = get();
      dragged = false;
      id = e.pointerId;
      try {
        box.setPointerCapture(id);
      } catch {
      }
    });
    box.addEventListener("pointermove", (e) => {
      if (id < 0) return;
      const dx = e.clientX - startX;
      if (Math.abs(dx) > 3) dragged = true;
      if (dragged) {
        set(Math.max(0, Math.min(1, startV + dx / 130)));
        paint();
        onChange();
      }
    });
    const end = () => {
      if (id < 0) return;
      if (!dragged) {
        set(triNext(get()));
        paint();
        onChange();
      }
      try {
        box.releasePointerCapture(id);
      } catch {
      }
      id = -1;
    };
    box.addEventListener("pointerup", end);
    box.addEventListener("pointercancel", end);
    return paint;
  };
  const attachSteps = (box, max, get, set, fmt, color, disabled, onChange) => {
    box.style.cursor = "ew-resize";
    box.title = `Click to step up (wraps past ${max}) \xB7 Drag sideways to set`;
    const c = `rgb(${Math.round(color[0] * 255)},${Math.round(color[1] * 255)},${Math.round(color[2] * 255)})`;
    const paint = () => {
      const v = Math.max(0, Math.min(max, Math.round(get())));
      box.style.opacity = v === 0 ? "0.75" : "1";
      box.innerHTML = `<span style="position:absolute;left:0;top:0;bottom:0;width:${v / max * 100}%;background:${c};opacity:.9"></span><span style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font:700 10px -apple-system,system-ui,sans-serif;color:#fff;text-shadow:0 1px 2px rgba(0,0,0,.75)">${fmt(v)}</span>`;
    };
    paint();
    const clamp = (v) => Math.max(0, Math.min(max, Math.round(v)));
    let startX = 0, startV = 0, dragged = false, id = -1;
    box.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (disabled()) return;
      startX = e.clientX;
      startV = get();
      dragged = false;
      id = e.pointerId;
      try {
        box.setPointerCapture(id);
      } catch {
      }
    });
    box.addEventListener("pointermove", (e) => {
      if (id < 0) return;
      const dx = e.clientX - startX;
      if (Math.abs(dx) > 3) dragged = true;
      if (dragged) {
        const v = clamp(startV + dx / (130 / max));
        if (v !== get()) {
          set(v);
          onChange();
        }
        paint();
      }
    });
    const end = () => {
      if (id < 0) return;
      if (!dragged) {
        set((clamp(get()) + 1) % (max + 1));
        paint();
        onChange();
      }
      try {
        box.releasePointerCapture(id);
      } catch {
      }
      id = -1;
    };
    box.addEventListener("pointerup", end);
    box.addEventListener("pointercancel", end);
    return paint;
  };
  const OPBOX_CSS = "width:44px;height:18px;border-radius:6px;position:relative;overflow:hidden;flex:0 0 auto;background:rgba(255,255,255,.14);box-shadow:inset 0 0 0 1px rgba(255,255,255,.18);touch-action:none;";
  const heading = (text, first) => {
    const h = document.createElement("div");
    h.textContent = text;
    h.style.cssText = "font:700 10px -apple-system,system-ui,sans-serif;letter-spacing:1.1px;text-transform:uppercase;color:#9fe9ff;margin:" + (first ? "0 0 8px" : "12px 0 6px") + ";" + (first ? "" : "border-top:1px solid rgba(255,255,255,.12);padding-top:10px;");
    pop.appendChild(h);
  };
  const selects = opts.selects ?? [];
  const selEls = [];
  let sectionSeen = null;
  let firstHead = true;
  for (const c of selects) {
    const sec = c.section ?? "Visualization";
    if (sec !== sectionSeen) {
      heading(sec, firstHead);
      sectionSeen = sec;
      firstHead = false;
    }
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;padding:5px 0;";
    const lab = document.createElement("span");
    lab.textContent = c.label;
    const sel = document.createElement("select");
    sel.style.cssText = "flex:1 1 auto;max-width:60%;border-radius:7px;padding:4px 6px;cursor:pointer;font:500 12px -apple-system,system-ui,sans-serif;color:#e8eeff;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.20);";
    for (const o of c.options) {
      const op = document.createElement("option");
      op.value = o.value;
      op.textContent = o.label;
      op.style.cssText = "background:#1b2030;color:#e8eeff;";
      sel.appendChild(op);
    }
    sel.value = c.get();
    sel.onclick = (e) => e.stopPropagation();
    sel.onchange = () => {
      c.set(sel.value);
      opts.onChange?.();
      refresh();
    };
    row.appendChild(lab);
    row.appendChild(sel);
    pop.appendChild(row);
    selEls.push({ c, el: sel });
  }
  const rows = [];
  if (controls.length) {
    for (const c of controls) {
      const sec = c.section ?? "Visualization";
      if (sec !== sectionSeen) {
        heading(sec, firstHead);
        sectionSeen = sec;
        firstHead = false;
      }
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:14px;padding:5px 0;";
      if (c.slider) {
        row.style.cssText = "display:flex;flex-direction:column;gap:4px;padding:6px 0;";
        const top = document.createElement("div");
        top.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;";
        const lab2 = document.createElement("span");
        lab2.textContent = c.label;
        const val2 = document.createElement("span");
        val2.style.cssText = "font:600 11px ui-monospace,Menlo,monospace;color:#9fe9ff;font-variant-numeric:tabular-nums;";
        top.appendChild(lab2);
        top.appendChild(val2);
        const inp = document.createElement("input");
        inp.type = "range";
        const num2 = (v, dflt) => v === void 0 ? dflt : typeof v === "function" ? v() : v;
        const setBounds = () => {
          inp.min = String(num2(c.slider.min, 0));
          inp.max = String(num2(c.slider.max, 1));
          inp.step = String(num2(c.slider.step, 1));
        };
        setBounds();
        inp.value = String(c.slider.get());
        inp.style.cssText = "width:100%;accent-color:#54c6f0;cursor:pointer;";
        const fmt = c.slider.format ?? ((v) => String(Math.round(v)));
        const paint = () => {
          val2.textContent = fmt(c.slider.get());
        };
        inp.oninput = () => {
          c.slider.set(parseFloat(inp.value));
          paint();
          opts.onChange?.();
        };
        inp.onpointerdown = (e) => e.stopPropagation();
        paint();
        row.appendChild(top);
        row.appendChild(inp);
        pop.appendChild(row);
        rows.push({ c, row, repaint: () => {
          setBounds();
          inp.value = String(c.slider.get());
          paint();
        } });
        continue;
      }
      const lab = document.createElement("span");
      lab.textContent = c.label;
      row.appendChild(lab);
      if (c.button) {
        const pill = document.createElement("span");
        pill.style.cssText = "max-width:60%;border-radius:7px;padding:4px 10px;cursor:pointer;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;font:600 12px -apple-system,system-ui,sans-serif;color:#eaf0ff;background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.20);";
        pill.textContent = c.button.text();
        pill.onclick = (e) => {
          e.stopPropagation();
          c.button.run();
        };
        pill.onpointerdown = (e) => e.stopPropagation();
        row.appendChild(pill);
        pop.appendChild(row);
        rows.push({ c, row, repaint: () => {
          pill.textContent = c.button.text();
        } });
        continue;
      }
      if (c.steps) {
        const box = document.createElement("span");
        box.style.cssText = OPBOX_CSS;
        row.appendChild(box);
        const paint = attachSteps(
          box,
          c.steps.max,
          c.steps.get,
          (v) => c.steps.set(v),
          c.steps.format ?? ((v) => String(v)),
          c.color ?? [0.62, 0.9, 1],
          () => c.disabled?.() ?? false,
          () => opts.onChange?.()
        );
        rows.push({ c, row, repaint: paint });
        pop.appendChild(row);
        continue;
      }
      if (c.getOpacity && c.setOpacity) {
        const box = document.createElement("span");
        box.style.cssText = OPBOX_CSS;
        row.appendChild(box);
        const paint = attachOpacity(box, c.getOpacity, (o) => c.setOpacity(o), c.color ?? [0.62, 0.9, 1], () => opts.onChange?.());
        rows.push({ c, row, repaint: paint });
      } else {
        row.style.cursor = "pointer";
        const sw = document.createElement("span");
        sw.style.cssText = "width:34px;height:19px;border-radius:999px;position:relative;transition:background 120ms;flex:0 0 auto;";
        row.appendChild(sw);
        row.onclick = () => {
          if (c.disabled?.()) return;
          const next = !c.get();
          paintSw(sw, next);
          afterPaint(() => {
            c.set(next);
            opts.onChange?.();
            refresh();
          });
        };
        rows.push({ c, row, sw });
      }
      pop.appendChild(row);
    }
  } else if (opts.about === false && !opts.segments && !selects.length) {
    pop.textContent = "SlicerLive \u2014 WebGPU renderer";
  }
  const segHost = document.createElement("div");
  pop.appendChild(segHost);
  const segRows = [];
  let segPreviewHook;
  const SEG_FILTER_MIN = 7;
  const segFilterBar = document.createElement("div");
  segFilterBar.style.cssText = "margin-top:6px;border-top:1px solid rgba(255,255,255,.12);padding-top:7px;";
  segFilterBar.hidden = true;
  const segFilter = document.createElement("input");
  segFilter.type = "search";
  segFilter.placeholder = "Filter segments (a, b = either)";
  segFilter.spellcheck = false;
  segFilter.autocomplete = "off";
  segFilter.style.cssText = "box-sizing:border-box;width:100%;padding:5px 8px;border-radius:7px;outline:none;font:500 12.5px -apple-system,system-ui,sans-serif;color:#eaf0ff;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.20);";
  segFilter.onfocus = () => {
    segFilter.style.borderColor = "#54c6f0";
  };
  segFilter.onblur = () => {
    segFilter.style.borderColor = "rgba(255,255,255,.20)";
  };
  const segFilterInfo = document.createElement("div");
  segFilterInfo.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:5px;font:500 11px -apple-system,system-ui,sans-serif;color:rgba(234,240,255,.65);";
  const segCount = document.createElement("span");
  const segActions = document.createElement("span");
  segActions.style.cssText = "display:flex;gap:6px;";
  const actionBtn = (text, title, run) => {
    const b = document.createElement("span");
    b.textContent = text;
    b.title = title;
    b.style.cssText = "cursor:pointer;border-radius:6px;padding:2px 7px;white-space:nowrap;color:#9fe9ff;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.16);";
    b.onpointerdown = (e) => e.stopPropagation();
    b.onclick = (e) => {
      e.stopPropagation();
      run();
    };
    return b;
  };
  const segFilterTerms = () => segFilter.value.toLowerCase().split(/[,|]/).map((t) => t.trim()).filter(Boolean);
  const segMatches = (name, terms) => !terms.length || terms.some((t) => name.toLowerCase().includes(t));
  const setSegOpacities = (entries) => {
    const S = opts.segments;
    if (!S || !entries.length || S.enabled && !S.enabled()) return;
    if (S.setMany) S.setMany(entries);
    else for (const [n, o] of entries) S.set(n, o);
    opts.onChange?.();
    paintSegments();
  };
  const showOnly = actionBtn("Show only", "Show only the matching segments; hide the rest", () => {
    const S = opts.segments;
    const terms = segFilterTerms();
    setSegOpacities(segRows.map((r) => [r.num, segMatches(r.name, terms) ? S.get(r.num) > 0 ? S.get(r.num) : 1 : 0]));
  });
  const hideThese = actionBtn("Hide", "Hide the matching segments", () => {
    const terms = segFilterTerms();
    setSegOpacities(segRows.filter((r) => segMatches(r.name, terms)).map((r) => [r.num, 0]));
  });
  const showAll = actionBtn("Show all", "Show every segment at full opacity", () => {
    setSegOpacities(segRows.map((r) => [r.num, 1]));
  });
  segActions.append(showOnly, hideThese, showAll);
  segFilterInfo.append(segCount, segActions);
  segFilterBar.append(segFilter, segFilterInfo);
  segHost.appendChild(segFilterBar);
  const segListHost = document.createElement("div");
  segHost.appendChild(segListHost);
  function applySegFilter() {
    const terms = segFilterTerms();
    let shown = 0;
    for (const r of segRows) {
      const m = segMatches(r.name, terms);
      r.row.style.display = m ? "flex" : "none";
      if (m) shown++;
    }
    segCount.textContent = terms.length ? `${shown} of ${segRows.length}` : `${segRows.length} segments`;
    showOnly.hidden = hideThese.hidden = !terms.length || !shown;
  }
  segFilter.oninput = applySegFilter;
  segFilter.onkeydown = (e) => {
    e.stopPropagation();
    if (e.key === "Escape") {
      e.preventDefault();
      if (segFilter.value) {
        segFilter.value = "";
        applySegFilter();
      } else segFilter.blur();
    } else if (e.key === "Enter") {
      e.preventDefault();
      showOnly.click();
    }
  };
  segFilter.onpointerdown = (e) => e.stopPropagation();
  function buildSegments() {
    const S = opts.segments;
    segRows.length = 0;
    segListHost.innerHTML = "";
    segFilterBar.hidden = true;
    if (!S) return;
    const list = S.list();
    const noteText = S.note?.();
    if (!list.length && !noteText) return;
    const filtering = list.length >= SEG_FILTER_MIN;
    segFilterBar.hidden = !filtering;
    if (!filtering && segFilter.value) segFilter.value = "";
    const wrap = document.createElement("div");
    wrap.style.cssText = (filtering ? "margin-top:4px;" : "margin-top:6px;border-top:1px solid rgba(255,255,255,.12);") + "padding-top:6px;" + (filtering ? "max-height:210px;overflow-y:auto;" : "");
    for (const s of list) {
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;justify-content:space-between;gap:12px;padding:4px 2px;";
      const left = document.createElement("span");
      left.style.cssText = "display:flex;align-items:center;gap:8px;min-width:0;";
      const swatch = document.createElement("span");
      swatch.style.cssText = `flex:0 0 auto;width:11px;height:11px;border-radius:3px;box-shadow:0 0 0 1px rgba(255,255,255,.25);background:rgb(${Math.round(s.color[0] * 255)},${Math.round(s.color[1] * 255)},${Math.round(s.color[2] * 255)})`;
      const lab = document.createElement("span");
      lab.textContent = s.name;
      lab.style.cssText = "font:500 12.5px -apple-system,system-ui,sans-serif;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;";
      left.appendChild(swatch);
      left.appendChild(lab);
      const box = document.createElement("span");
      box.style.cssText = OPBOX_CSS;
      row.appendChild(left);
      row.appendChild(box);
      const paint = attachOpacity(box, () => S.get(s.num), (o) => {
        if (!(S.enabled && !S.enabled())) S.set(s.num, o);
      }, s.color, () => opts.onChange?.());
      wrap.appendChild(row);
      row.addEventListener("mouseenter", () => segPreviewHook?.(s.num, s.name));
      segRows.push({ num: s.num, name: s.name, box, color: s.color, paint, row });
    }
    let preview, previewName;
    const previewCv = [];
    if (S.thumbs) {
      preview = document.createElement("div");
      preview.style.cssText = "display:none;margin-top:6px;padding-top:6px;border-top:1px solid rgba(255,255,255,.12);";
      const row = document.createElement("div");
      row.style.cssText = "display:flex;align-items:center;gap:10px;";
      for (const label of ["AP", "LAT"]) {
        const wrap2 = document.createElement("div");
        wrap2.style.cssText = "display:flex;flex-direction:column;align-items:center;gap:2px;";
        const cvs = document.createElement("canvas");
        cvs.width = cvs.height = 64;
        cvs.style.cssText = "width:58px;height:58px;border-radius:6px;background:rgba(255,255,255,.05);box-shadow:inset 0 0 0 1px rgba(255,255,255,.10);";
        const cap = document.createElement("span");
        cap.textContent = label;
        cap.style.cssText = "font:600 9px -apple-system,system-ui,sans-serif;color:rgba(234,246,255,.45);letter-spacing:.06em;";
        wrap2.appendChild(cvs);
        wrap2.appendChild(cap);
        row.appendChild(wrap2);
        previewCv.push(cvs);
      }
      previewName = document.createElement("div");
      previewName.style.cssText = "flex:1 1 auto;min-width:0;font:600 12px -apple-system,system-ui,sans-serif;color:#eaf6ff;overflow:hidden;text-overflow:ellipsis;";
      row.appendChild(previewName);
      preview.appendChild(row);
    }
    const showPreview = (num2, name) => {
      if (!preview || !S.thumbs) return;
      const t = num2 == null ? null : S.thumbs(num2);
      if (!t) {
        preview.style.display = "none";
        return;
      }
      preview.style.display = "block";
      if (previewName) previewName.textContent = name ?? "";
      for (const [i, buf] of [t.ap, t.lat].entries()) {
        const g = previewCv[i].getContext("2d");
        if (!g) continue;
        previewCv[i].width = previewCv[i].height = t.size;
        g.clearRect(0, 0, t.size, t.size);
        g.putImageData(new ImageData(buf.slice(), t.size, t.size), 0, 0);
      }
    };
    segPreviewHook = showPreview;
    if (noteText) {
      const n = document.createElement("div");
      n.textContent = noteText;
      n.style.cssText = "margin-top:6px;padding:5px 7px;border-radius:6px;background:rgba(255,196,84,.12);color:#ffc454;font:500 11.5px -apple-system,system-ui,sans-serif;line-height:1.35;";
      wrap.appendChild(n);
    }
    wrap.addEventListener("mouseleave", () => segPreviewHook?.(null));
    segListHost.appendChild(wrap);
    if (preview) segListHost.appendChild(preview);
    applySegFilter();
    paintSegments();
  }
  function paintSegments() {
    const S = opts.segments;
    if (!S) return;
    const list = S.list();
    const changed = list.length !== segRows.length || list.some((s, i) => s.num !== segRows[i].num || s.name !== segRows[i].name);
    if (changed) {
      buildSegments();
      return;
    }
    const dis = S.enabled ? !S.enabled() : false;
    segHost.style.opacity = dis ? "0.4" : "1";
    for (const r of segRows) r.paint();
  }
  if (opts.about !== false) {
    const about = document.createElement("div");
    const aLabel = opts.about?.label ?? "About SlicerLive";
    const aURL = opts.about?.url ?? "https://github.com/pieper/SlicerLive";
    about.textContent = aLabel;
    about.style.cssText = "cursor:pointer;border-radius:9px;padding:9px 8px 3px;margin-top:4px;" + (controls.length || opts.segments ? "border-top:1px solid rgba(255,255,255,.12);" : "") + "font:600 13px -apple-system,system-ui,sans-serif;color:#9fe9ff;";
    about.onmouseenter = () => {
      about.style.background = "rgba(255,255,255,.07)";
    };
    about.onmouseleave = () => {
      about.style.background = "transparent";
    };
    about.onclick = (e) => {
      e.stopPropagation();
      globalThis.open(aURL, "_blank", "noopener");
    };
    pop.appendChild(about);
  }
  function refresh() {
    for (const { c, el } of selEls) {
      const v = c.get();
      if (el.value !== v) el.value = v;
    }
    for (const { c, row, sw, repaint } of rows) {
      const dis = c.disabled?.() ?? false;
      row.style.opacity = dis ? "0.4" : "1";
      if (repaint) {
        repaint();
        continue;
      }
      const on = c.get();
      row.style.cursor = dis ? "default" : "pointer";
      sw.style.background = on ? "linear-gradient(180deg,#9fe9ff,#54c6f0)" : "rgba(255,255,255,.18)";
      sw.innerHTML = `<span style="position:absolute;top:2px;left:${on ? 17 : 2}px;width:15px;height:15px;border-radius:50%;background:#fff;transition:left 120ms;box-shadow:0 1px 3px rgba(0,0,0,.4)"></span>`;
    }
    paintSegments();
  }
  refresh();
  const show = () => {
    buildSegments();
    refresh();
    const b = logo.getBoundingClientRect();
    pop.style.top = Math.round(b.bottom + 6) + "px";
    pop.style.right = Math.round(globalThis.innerWidth - b.right) + "px";
    pop.style.opacity = "1";
    pop.style.pointerEvents = "auto";
    pop.style.transform = "translateY(0)";
  };
  const hide = () => {
    if (document.activeElement === segFilter) segFilter.blur();
    pop.style.opacity = "0";
    pop.style.pointerEvents = "none";
    pop.style.transform = "translateY(-6px)";
  };
  let pinned = false;
  let startOpen = false;
  logo.onmouseenter = () => {
    logo.style.transform = "scale(1.08)";
    show();
  };
  logo.onclick = () => {
    startOpen = false;
    pinned = !pinned;
    pinned ? show() : hide();
  };
  const typing = () => document.activeElement === segFilter;
  logo.onmouseleave = () => {
    logo.style.transform = "scale(1)";
    if (!pinned && !startOpen) setTimeout(() => {
      if (!pop.matches(":hover") && !pinned && !typing()) hide();
    }, 120);
  };
  pop.onmouseleave = () => {
    startOpen = false;
    if (!pinned && !typing()) hide();
  };
  const onDocDown = (e) => {
    const t = e.target;
    if (logo.contains(t) || pop.contains(t)) return;
    if (startOpen) return;
    pinned = false;
    hide();
  };
  document.addEventListener("pointerdown", onDocDown, true);
  if (opts.openOnLoad ?? true) {
    startOpen = true;
    requestAnimationFrame(() => {
      if (startOpen) show();
    });
  }
  const destroy = () => {
    document.removeEventListener("pointerdown", onDocDown, true);
    globalThis.removeEventListener("resize", place);
    anchorRO?.disconnect();
    document.removeEventListener("keydown", escClose, true);
    helpBtn?.remove();
    helpEl?.remove();
    logo.remove();
    pop.remove();
  };
  return { refresh, destroy };
}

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
function ohifViewerURL(studyInstanceUID) {
  return studyInstanceUID ? `https://viewer.imaging.datacommons.cancer.gov/viewer/${studyInstanceUID}` : null;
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
async function loadSegmentation(prefix, bucket, ctLike, handlers = {}, opts) {
  const segKeys = await s3ListKeys(prefix, bucket);
  if (!segKeys.length)
    return null;
  return runSegWorker({
    ctKeys: [],
    segKeys,
    ctBucket: bucket,
    segBucket: bucket,
    modality: "SEG",
    segOnly: { dims: ctLike.dims, ijkToRAS: ctLike.ijkToRAS }
  }, [], handlers, opts);
}
function loadSegmentationFromBuffer(buf, ctLike, handlers = {}, opts) {
  return runSegWorker({
    ctKeys: [],
    segKeys: [],
    modality: "SEG",
    segBuffer: buf,
    segOnly: { dims: ctLike.dims, ijkToRAS: ctLike.ijkToRAS }
  }, [buf], handlers, opts);
}
function runSegWorker(msg, transfer, handlers, opts) {
  return new Promise((resolve, reject) => {
    let w;
    try {
      w = new Worker(resolveWorkerURL(opts));
    } catch (err) {
      return reject(err);
    }
    let seg;
    const done = (fn) => {
      try {
        w.terminate();
      } catch {
      }
      fn();
    };
    w.onmessage = (e) => {
      const m = e.data;
      switch (m.t) {
        case "progress":
          handlers.onProgress?.({ frac: m.frac, msg: m.msg });
          break;
        case "seg":
          handlers.onSegName?.(m.name);
          break;
        case "segerror":
          console.warn("[idc_tools] SEG failed:", m.error);
          handlers.onSegError?.(m.error);
          break;
        case "labelmap":
          seg = { lab: new Uint8Array(m.lab), extra: (m.extra ?? []).map((x) => new Uint8Array(x)), colors: m.colors, names: m.names, terminology: m.terminology, overlap: m.overlap };
          break;
        case "error":
          done(() => reject(new Error(m.error)));
          break;
        case "alldone":
          done(() => resolve(seg ?? null));
          break;
      }
    };
    w.onerror = (ev) => done(() => reject(new Error("idc_tools worker: " + (ev.message || ev))));
    w.postMessage(msg, transfer);
  });
}
async function loadThumbnail(prefix, bucket, modality, opts) {
  const keys = await s3ListKeys(prefix, bucket);
  if (!keys.length)
    return null;
  const mid = keys[Math.floor(keys.length / 2)];
  const mod = { CT: "CT", MR: "MR", PT: "PET" }[modality] || modality;
  return new Promise((resolve) => {
    let w;
    try {
      w = new Worker(resolveWorkerURL(opts));
    } catch {
      return resolve(null);
    }
    let out = null;
    const done = (v) => {
      try {
        w.terminate();
      } catch {
      }
      resolve(v);
    };
    w.onmessage = (e) => {
      const m = e.data;
      if (m.t === "ct")
        out = { vol: new (m.dtype === "float32" ? Float32Array : Int16Array)(m.vol), dims: m.dims, win: m.win, lev: m.lev };
      else if (m.t === "alldone")
        done(out);
      else if (m.t === "error")
        done(null);
    };
    w.onerror = () => done(null);
    w.postMessage({ ctKeys: [mid], segKeys: [], ctBucket: bucket, segBucket: bucket, modality: mod, thumbOnly: true });
  });
}

// render/demos/gcp-source.ts
var GHC_ORIGIN = "https://healthcare.googleapis.com";
var ID = "[A-Za-z0-9._:-]+";
var PATH_RE = new RegExp(
  `^projects/(${ID})/locations/(${ID})/datasets/(${ID})/dicomStores/(${ID})(?:/dicomWeb)?(?:/study/([0-9.]+)(?:/series/([0-9.]+))?)?$`
);
var UID_RE = /^[0-9.]{1,64}$/;
function parseGcpParam(raw) {
  let s = raw.trim().replace(/\/+$/, "");
  let ver = "v1";
  if (/^[a-z][a-z0-9+.-]*:/i.test(s)) {
    let u;
    try {
      u = new URL(s);
    } catch {
      throw new Error(`not a valid URL: ${raw}`);
    }
    if (u.origin !== GHC_ORIGIN) {
      throw new Error(`only Google Cloud Healthcare stores (${GHC_ORIGIN}) are supported, not ${u.origin}`);
    }
    if (u.search || u.hash) throw new Error("a store URL can't carry a query or a fragment");
    const m2 = u.pathname.match(/^\/(v1(?:beta1|alpha2)?)\/(.+)$/);
    if (!m2) throw new Error(`not a Healthcare API path: ${u.pathname}`);
    ver = m2[1];
    s = m2[2].replace(/\/+$/, "");
  }
  s = s.replace(/^\/+/, "");
  const m = s.match(PATH_RE);
  if (!m) {
    throw new Error(
      `not a DICOM store path: ${raw} \u2014 expected projects/<p>/locations/<l>/datasets/<d>/dicomStores/<s>`
    );
  }
  const path = `projects/${m[1]}/locations/${m[2]}/datasets/${m[3]}/dicomStores/${m[4]}`;
  return {
    kind: "gcp",
    path,
    root: `${GHC_ORIGIN}/${ver}/${path}/dicomWeb`,
    label: m[4],
    ...m[5] ? { study: m[5] } : {},
    ...m[6] ? { series: m[6] } : {}
  };
}
var SERVICE_SEGMENT = /^(dicom-?web|rs|wado|wado-?rs|qido-?rs)$/i;
function parseDicomwebParam(raw) {
  const s = raw.trim().replace(/\/+$/, "");
  let u;
  try {
    u = new URL(s);
  } catch {
    throw new Error(`not a valid URL: ${raw}`);
  }
  const local = u.hostname === "localhost" || u.hostname === "127.0.0.1" || u.hostname === "[::1]";
  if (u.protocol !== "https:" && !(u.protocol === "http:" && local)) {
    throw new Error(`a DICOMweb root must be an https:// URL: ${raw}`);
  }
  if (u.origin === GHC_ORIGIN) {
    throw new Error("a Google Cloud Healthcare store needs sign-in \u2014 name it with ?gcp= instead");
  }
  if (u.search || u.hash) throw new Error("a DICOMweb root can't carry a query or a fragment");
  if (u.username || u.password) throw new Error("a DICOMweb root can't carry a user name or password");
  const root = u.origin + u.pathname.replace(/\/+$/, "");
  const segments = u.pathname.split("/").filter(Boolean).map((x) => decodeURIComponent(x));
  while (segments.length && SERVICE_SEGMENT.test(segments[segments.length - 1])) segments.pop();
  return { kind: "dicomweb", path: root, root, label: segments.pop() || u.hostname };
}
function storeParamName(store) {
  return store.kind;
}
function gcpParamValue(store) {
  if (store.kind === "dicomweb") return store.root;
  return store.root === `${GHC_ORIGIN}/v1/${store.path}/dicomWeb` ? store.path : store.root.replace(/\/dicomWeb$/, "");
}
function parseStoreInput(raw) {
  const s = raw.trim();
  if (/^https?:\/\//i.test(s) && !s.toLowerCase().startsWith(GHC_ORIGIN + "/")) return parseDicomwebParam(s);
  return parseGcpParam(s);
}
var QIDO_FIELDS = [
  "00081115",
  // ReferencedSeriesSequence
  "00620001",
  // SegmentationType
  "0008103E",
  // SeriesDescription
  "00200011",
  // SeriesNumber
  "00200013",
  // InstanceNumber
  "00080021",
  // SeriesDate
  "00080031"
  // SeriesTime
];
var val = (o, tag) => o?.[tag]?.Value?.[0];
var str = (o, tag) => {
  const v = val(o, tag);
  return v == null ? "" : String(v).trim();
};
var num = (o, tag) => {
  const n = Number.parseInt(str(o, tag), 10);
  return Number.isFinite(n) ? n : null;
};
function qidoToSegs(rows) {
  const by = /* @__PURE__ */ new Map();
  for (const r of rows) {
    const se = str(r, "0020000E"), sop = str(r, "00080018");
    if (!se || !sop) continue;
    const inst = num(r, "00200013") ?? Number.MAX_SAFE_INTEGER;
    const refs = (r["00081115"]?.Value ?? []).map((it) => str(it, "0020000E")).filter(Boolean);
    const hit = by.get(se);
    if (hit) {
      hit.seg.instances++;
      for (const x of refs) if (!hit.seg.refSeries.includes(x)) hit.seg.refSeries.push(x);
      if (inst < hit.first) {
        hit.first = inst;
        hit.seg.sopUID = sop;
      }
      continue;
    }
    by.set(se, {
      first: inst,
      seg: {
        seriesUID: se,
        sopUID: sop,
        instances: 1,
        seriesNumber: num(r, "00200011"),
        description: str(r, "0008103E"),
        when: str(r, "00080021") + str(r, "00080031"),
        type: str(r, "00620001").toUpperCase(),
        refSeries: [...new Set(refs)]
      }
    });
  }
  return [...by.values()].map((x) => x.seg);
}
function orderSegs(segs) {
  const n = (s) => s.seriesNumber ?? Number.MAX_SAFE_INTEGER;
  return segs.slice().sort(
    (a, b) => n(a) - n(b) || a.when.localeCompare(b.when) || a.seriesUID.localeCompare(b.seriesUID)
  );
}
function chooseSeg(segs, want, idc) {
  if (want.some((u) => idc.segs.has(u))) return null;
  const wantImg = want.find((u) => idc.images.has(u)) ?? null;
  const named = segs.find((s) => want.includes(s.seriesUID));
  if (named) return { seg: named, image: wantImg ?? named.refSeries.find((r) => idc.images.has(r)) ?? null };
  for (const s of orderSegs(segs)) {
    if (!decodable(s)) continue;
    const refs = s.refSeries.filter((r) => idc.images.has(r));
    if (wantImg ? refs.includes(wantImg) : refs.length) return { seg: s, image: wantImg ?? refs[0] };
  }
  return null;
}
var decodable = (s) => !s.type || s.type === "BINARY";
function segAction(seg, current, idcImages) {
  if (!decodable(seg)) return { kind: "none", why: `${seg.type} segmentations are not supported yet` };
  if (!seg.refSeries.length || current && seg.refSeries.includes(current)) return { kind: "swap" };
  const other = seg.refSeries.find((r) => idcImages.has(r));
  if (other) return { kind: "navigate", image: other };
  return { kind: "none", why: "drawn on an image series that isn't in IDC" };
}
function stripSegs(segs, idcSeries) {
  return orderSegs(segs).filter((s) => !idcSeries.has(s.seriesUID));
}
function gcpShareParams(st, sid, sgid, gcp2, param = "gcp") {
  const q = new URLSearchParams();
  q.set("StudyInstanceUIDs", st);
  const sel = [sid, sgid].filter(Boolean).join(",");
  if (sel) q.set("SeriesInstanceUIDs", sel);
  q.set(param, gcp2);
  return q;
}
var NATIVE_TS = /* @__PURE__ */ new Set([
  "1.2.840.10008.1.2",
  // implicit VR little endian
  "1.2.840.10008.1.2.1",
  // explicit VR little endian
  "1.2.840.10008.1.2.1.99",
  // deflated explicit VR little endian
  "1.2.840.10008.1.2.2"
  // explicit VR big endian (retired)
]);
var EXPLICIT_LE = "1.2.840.10008.1.2.1";
function part10TransferSyntax(buf) {
  const b = new Uint8Array(buf);
  if (b.length < 144 || String.fromCharCode(b[128], b[129], b[130], b[131]) !== "DICM") return null;
  const dv = new DataView(buf);
  const LONG = /* @__PURE__ */ new Set(["OB", "OW", "OF", "SQ", "UT", "UN", "OD", "OL", "OV", "UC", "UR"]);
  let o = 132;
  while (o + 8 <= b.length) {
    const group = dv.getUint16(o, true), elem = dv.getUint16(o + 2, true);
    if (group !== 2) return null;
    const vr = String.fromCharCode(b[o + 4], b[o + 5]);
    let len, at;
    if (LONG.has(vr)) {
      len = dv.getUint32(o + 8, true);
      at = o + 12;
    } else {
      len = dv.getUint16(o + 6, true);
      at = o + 8;
    }
    if (at + len > b.length) return null;
    if (elem === 16) {
      return String.fromCharCode(...b.subarray(at, at + len)).replace(/[\0 ]+$/, "");
    }
    o = at + len;
  }
  return null;
}
var publicFetch = (url, init = {}) => fetch(url, { ...init, credentials: "omit" });
async function listSegs(store, studyUID, gfetch) {
  if (!UID_RE.test(studyUID)) throw new Error(`not a DICOM UID: ${studyUID}`);
  const q = new URLSearchParams({ Modality: "SEG", limit: "5000" });
  for (const f of QIDO_FIELDS) q.append("includefield", f);
  const r = await gfetch(`${store.root}/studies/${studyUID}/instances?${q}`, {
    headers: { Accept: "application/dicom+json" }
  });
  if (r.status === 204 || r.status === 404) return [];
  if (!r.ok) throw new Error(await httpError(r, "searching the store", store));
  const rows = await r.json();
  return qidoToSegs(Array.isArray(rows) ? rows : []);
}
async function fetchSegInstance(store, studyUID, seg, gfetch, onProgress) {
  for (const u of [studyUID, seg.seriesUID, seg.sopUID]) {
    if (!UID_RE.test(u)) throw new Error(`not a DICOM UID: ${u}`);
  }
  const url = `${store.root}/studies/${studyUID}/series/${seg.seriesUID}/instances/${seg.sopUID}`;
  const get = async (ts2) => {
    const r = await gfetch(url, { headers: { Accept: `application/dicom; transfer-syntax=${ts2}` } });
    if (!r.ok) throw Object.assign(new Error(await httpError(r, "fetching the segmentation", store)), { status: r.status });
    return await readWithProgress(r, onProgress);
  };
  let buf;
  try {
    buf = await get("*");
  } catch (e) {
    if (e.status !== 406) throw e;
    buf = await get(EXPLICIT_LE);
  }
  const ts = part10TransferSyntax(buf);
  if (ts && !NATIVE_TS.has(ts)) {
    onProgress?.({ msg: `stored as ${ts}; asking the store to decompress it\u2026` });
    buf = await get(EXPLICIT_LE);
  }
  return buf;
}
async function readWithProgress(r, onProgress) {
  const total = Number(r.headers.get("Content-Length")) || 0;
  if (!r.body || !onProgress) return await r.arrayBuffer();
  const reader = r.body.getReader();
  const parts = [];
  let got = 0;
  for (; ; ) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    got += value.byteLength;
    const mb = (got / 1e6).toFixed(1);
    onProgress(total ? { msg: `downloading SEG ${mb} MB`, frac: Math.min(1, got / total) } : { msg: `downloading SEG ${mb} MB` });
  }
  const out = new Uint8Array(got);
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.byteLength;
  }
  return out.buffer;
}
async function httpError(r, what, store) {
  let detail = "";
  try {
    const t = await r.text();
    try {
      detail = JSON.parse(t)?.error?.message ?? t;
    } catch {
      detail = t;
    }
  } catch {
  }
  const google = store.kind === "gcp";
  const hint = r.status === 403 ? google ? " \u2014 your Google account needs read access to this store (roles/healthcare.dicomViewer)" : " \u2014 the DICOMweb service refused access" : r.status === 404 ? google ? " \u2014 check the store path" : " \u2014 check the DICOMweb URL" : "";
  const who = google ? "Google Healthcare" : `DICOMweb (${store.label})`;
  return `${who} ${r.status} ${what}${hint}${detail ? `: ${detail.slice(0, 200)}` : ""}`;
}

// render/demos/gcp-auth.ts
var SCOPE = "https://www.googleapis.com/auth/cloud-healthcare";
var GIS_SRC = "https://accounts.google.com/gsi/client";
var KEY = "slicerrad:gcp-token";
var URL_TOKEN_LIFE = 55 * 6e4;
var MARGIN = 3e4;
var AuthError = class extends Error {
  name = "AuthError";
};
var tok = load();
var listeners = /* @__PURE__ */ new Set();
function load() {
  try {
    const t = JSON.parse(sessionStorage.getItem(KEY) || "null");
    return t && typeof t.access === "string" && typeof t.exp === "number" && t.exp > Date.now() ? t : null;
  } catch {
    return null;
  }
}
function save(t) {
  tok = t;
  try {
    if (t) sessionStorage.setItem(KEY, JSON.stringify(t));
    else sessionStorage.removeItem(KEY);
  } catch {
  }
  for (const f of listeners) f();
}
function clientId() {
  const id = globalThis.__SLICERRAD_CONFIG?.googleClientId;
  return typeof id === "string" ? id.trim() : "";
}
function hasValidToken() {
  return !!tok && tok.exp - MARGIN > Date.now();
}
function tokenInfo() {
  return hasValidToken() ? { source: tok.source, exp: tok.exp } : null;
}
function onAuthChange(f) {
  listeners.add(f);
  return () => listeners.delete(f);
}
function takeUrlToken() {
  const u = new URL(globalThis.location.href);
  const t = u.searchParams.get("token");
  if (t == null) return false;
  u.searchParams.delete("token");
  history.replaceState(history.state, "", u.pathname + u.search + u.hash);
  if (!t.trim()) return false;
  save({ access: t.trim(), exp: Date.now() + URL_TOKEN_LIFE, source: "url" });
  return true;
}
var gisLoad = null;
var client = null;
var pending = null;
function loadGis() {
  const ready = () => globalThis.google?.accounts?.oauth2;
  return gisLoad ??= new Promise((resolve, reject) => {
    if (ready()) return resolve(ready());
    const s = document.createElement("script");
    s.src = GIS_SRC;
    s.async = true;
    s.onload = () => ready() ? resolve(ready()) : reject(new Error("Google sign-in loaded without its OAuth API"));
    s.onerror = () => {
      gisLoad = null;
      reject(new Error("couldn't load Google sign-in \u2014 is accounts.google.com blocked?"));
    };
    document.head.appendChild(s);
  });
}
function settle(err) {
  const p = pending;
  pending = null;
  if (err) p?.reject(err);
  else p?.resolve();
}
async function prepareSignIn() {
  const id = clientId();
  if (!id) throw new Error("Google sign-in isn't configured for this deployment (no OAuth client ID)");
  const oauth2 = await loadGis();
  if (client) return;
  client = oauth2.initTokenClient({
    client_id: id,
    scope: SCOPE,
    prompt: "",
    // deno-lint-ignore no-explicit-any
    callback: (r) => {
      if (r.error) return settle(new Error(`Google sign-in failed: ${r.error_description || r.error}`));
      if (!oauth2.hasGrantedAllScopes(r, SCOPE)) {
        return settle(new Error("Google sign-in didn't grant access to Cloud Healthcare \u2014 tick the box and try again"));
      }
      save({ access: r.access_token, exp: Date.now() + Number(r.expires_in || 3600) * 1e3, source: "google" });
      settle(null);
    },
    // deno-lint-ignore no-explicit-any
    error_callback: (e) => {
      settle(new Error(
        e?.type === "popup_closed" ? "the sign-in window was closed" : e?.type === "popup_failed_to_open" ? "the browser blocked the sign-in popup \u2014 allow popups for this site" : `Google sign-in failed: ${e?.message || e?.type || "unknown error"}`
      ));
    }
  });
}
function signIn() {
  if (!client) return Promise.reject(new Error("Google sign-in isn't ready yet"));
  settle(new Error("superseded by a newer sign-in"));
  const p = new Promise((resolve, reject) => pending = { resolve, reject });
  client.requestAccessToken({ prompt: "" });
  return p;
}
function signOut() {
  const t = tok;
  save(null);
  if (t?.source === "google") globalThis.google?.accounts?.oauth2?.revoke?.(t.access, () => {
  });
}
async function gcpFetch(url, init = {}) {
  if (!url.startsWith(GHC_ORIGIN + "/")) {
    throw new Error(`refusing to send the Google token to ${new URL(url, globalThis.location?.href).origin}`);
  }
  if (!hasValidToken()) throw new AuthError("not signed in to Google");
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${tok.access}`);
  const r = await fetch(url, { ...init, headers, credentials: "omit" });
  if (r.status === 401) {
    save(null);
    throw new AuthError("Google turned the sign-in down (expired or revoked) \u2014 sign in again");
  }
  return r;
}

// render/demos/idc-share.ts
function studyShareURL(src) {
  const u = new URL(globalThis.location.origin + globalThis.location.pathname);
  if (src.gcp && src.st) {
    u.search = gcpShareParams(src.st, src.sid, src.sgid, src.gcp, src.storeParam ?? "gcp").toString();
    return u.toString();
  }
  if (src.st) u.searchParams.set("StudyInstanceUIDs", src.st);
  u.searchParams.set("series", src.c);
  if (src.cb && src.cb !== "idc-open-data") u.searchParams.set("bucket", src.cb);
  if (src.s) u.searchParams.set("seg", src.s);
  if (src.sb && src.sb !== "idc-open-data") u.searchParams.set("segBucket", src.sb);
  if (src.m && src.m !== "CT") u.searchParams.set("modality", src.m);
  const pid = (src.sd.split("\xB7")[0] || "").trim();
  if (pid && pid !== "IDC") u.searchParams.set("patient", pid);
  if (src.col && src.col !== "IDC") u.searchParams.set("collection", src.col);
  return u.toString();
}
var OVERLAY_CSS = "position:fixed;inset:0;z-index:2000;background:rgba(5,6,10,.85);display:flex;align-items:center;justify-content:center;";
var CARD_CSS = "background:#11141d;border:1px solid #33507e;border-radius:10px;padding:20px 24px;width:600px;max-width:92vw;font:13px -apple-system,system-ui,sans-serif;color:#d6e2f2;";
function shareStudy(src) {
  if (document.getElementById("idc-share")) return;
  const here = studyShareURL(src);
  const portal = src.st && ohifViewerURL(src.st) || "";
  const overlay = document.createElement("div");
  overlay.id = "idc-share";
  overlay.style.cssText = OVERLAY_CSS;
  const esc2 = (s) => s.replace(/"/g, "&quot;");
  const row = (label, url, hint) => `
    <div style="margin:0 0 14px;">
      <div style="color:#9fd0b3;font-weight:600;margin-bottom:4px;">${label}</div>
      <div style="display:flex;gap:6px;">
        <input readonly value="${esc2(url)}" style="flex:1;font:12px ui-monospace,monospace;color:#d6e2f2;
          background:#0b0e16;border:1px solid #33507e;border-radius:4px;padding:6px 8px;">
        <button data-copy="${esc2(url)}" style="font:600 12px -apple-system,system-ui,sans-serif;color:#d6e2f2;
          background:#1b2740;border:1px solid #33507e;border-radius:4px;padding:6px 12px;cursor:pointer;">Copy</button>
      </div>
      <div style="color:#5a6b85;font-size:11px;margin-top:3px;">${hint}</div>
    </div>`;
  overlay.innerHTML = `
    <div style="${CARD_CSS}">
      <h3 style="margin:0 0 4px;color:#fff;">Share study</h3>
      <p style="margin:0 0 16px;color:#9fb3d0;">${src.sd}${src.st ? " \xB7 " + src.st : ""}</p>
      ${row("Open in SlicerLive (this viewer)", here, src.gcp ? src.storeParam === "dicomweb" ? "Reopens this study here with the same public DICOMweb segmentation store \u2014 no sign-in needed." : "Reopens this study here with the same segmentation store \u2014 whoever opens it signs in with their own Google account." : "Reopens this study in the SlicerLive BIR reader (OHIF-style + direct-S3 params).")}
      ${portal ? row("Open in IDC OHIF portal", portal, src.gcp ? `The canonical IDC viewer link for the same study. <span style="color:#e0b45a;">It shows only
          the series in IDC \u2014 segmentations from the ${src.storeParam === "dicomweb" ? "DICOMweb" : "Google Cloud"}
          store will not appear there.</span>` : "The canonical IDC viewer link for the same study.") : ""}
      <div style="text-align:right;margin-top:6px;">
        <button id="idc-share-close" style="font:600 12px -apple-system,system-ui,sans-serif;color:#9fb3d0;
          background:none;border:none;cursor:pointer;padding:6px 4px;">Close</button>
      </div>
    </div>`;
  document.body.appendChild(overlay);
  const close = () => overlay.remove();
  overlay.addEventListener("click", (e) => e.target === overlay && close());
  overlay.querySelector("#idc-share-close").addEventListener("click", close);
  for (const b of overlay.querySelectorAll("button[data-copy]")) {
    b.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(b.dataset.copy);
        b.textContent = "Copied \u2713";
        setTimeout(() => b.textContent = "Copy", 1400);
      } catch {
        b.textContent = "Copy failed";
      }
    });
  }
}
var DL_LANES = Math.max(2, Math.min(6, (navigator.hardwareConcurrency || 4) - 1));
var safeName = (s) => s.replace(/[^A-Za-z0-9._-]+/g, "_").slice(0, 80) || "study";
async function downloadStudy(src, seriesList, onProgress, opts) {
  let root;
  if (opts?.root) root = opts.root;
  else {
    const picker = globalThis.showDirectoryPicker;
    if (!picker) throw new Error("File System Access API unavailable \u2014 cannot pick a download folder");
    root = await picker({ mode: "readwrite", id: "slicerlive-idc-download" });
  }
  onProgress(0, 0, 0, "listing series\u2026");
  const studyDir = await root.getDirectoryHandle(
    safeName(`${src.col}_${(src.st || src.c).slice(-12)}`),
    { create: true }
  );
  const tasks = [];
  let total = 0, sn = 0;
  for (const s of seriesList) {
    onProgress(0, total, 0, `listing ${s.modality} ${s.seriesDescription || s.prefix.slice(0, 8) + "\u2026"}\u2026`);
    let keys = await s3ListKeys(s.prefix, s.bucket);
    if (!keys.length) continue;
    if (opts?.maxFilesPerSeries) keys = keys.slice(0, opts.maxFilesPerSeries);
    total += keys.length;
    const dir = await studyDir.getDirectoryHandle(
      safeName(`${s.seriesNumber || ++sn}_${s.modality}_${s.prefix.slice(0, 8)}`),
      { create: true }
    );
    tasks.push({ dir, base: idcS3(s.bucket), keys });
  }
  if (!total) throw new Error("no DICOM objects found to download");
  onProgress(0, total, 0, `downloading ${total} files (${DL_LANES} at a time)\u2026`);
  let done = 0, bytes = 0;
  const errors = [];
  for (const task of tasks) {
    let next = 0;
    const lane = async () => {
      while (next < task.keys.length) {
        const key = task.keys[next++];
        try {
          const resp = await fetchRetry(task.base + key, {});
          const buf = await resp.arrayBuffer();
          const fname = safeName(key.split("/").pop() || `obj-${done}.dcm`);
          const fh = await task.dir.getFileHandle(fname, { create: true });
          const w = await fh.createWritable();
          await w.write(buf);
          await w.close();
          bytes += buf.byteLength;
        } catch (e) {
          errors.push(`${key}: ${e.message}`);
        }
        done++;
        if (done % 5 === 0 || done === total) onProgress(done, total, bytes, `${done}/${total} files`);
      }
    };
    await Promise.all(Array.from({ length: DL_LANES }, lane));
  }
  const mb = (bytes / 1e6).toFixed(0);
  onProgress(
    done,
    total,
    bytes,
    `saved ${done - errors.length}/${total} files (${mb} MB) to \u201C${root.name}/${studyDir.name}\u201D` + (errors.length ? ` \u2014 ${errors.length} failed` : "")
  );
  if (errors.length) console.warn("IDC download errors:", errors.slice(0, 10));
}
async function downloadStudyWithDialog(src, listAll) {
  if (document.getElementById("idc-download")) return;
  const overlay = document.createElement("div");
  overlay.id = "idc-download";
  overlay.style.cssText = OVERLAY_CSS;
  overlay.innerHTML = `
    <div style="${CARD_CSS.replace("width:600px", "width:560px")}">
      <h3 style="margin:0 0 4px;color:#fff;">Downloading study</h3>
      <p style="margin:0 0 6px;color:#9fb3d0;">${src.sd}${src.st ? " \xB7 " + src.st : ""}</p>
      <p style="margin:0 0 14px;color:#5a6b85;font-size:11px;">${src.lic || "NCI Imaging Data Commons \u2014 open data"}${src.gcp ? `<br>IDC's public series only \u2014 segmentations from the ${src.storeParam === "dicomweb" ? "DICOMweb" : "Google Cloud"} store are not included.` : ""}</p>
      <div style="height:8px;background:#0b0e16;border:1px solid #1b2740;border-radius:5px;overflow:hidden;">
        <div id="idc-dl-bar" style="height:100%;width:0%;background:#2b6cb0;transition:width .2s;"></div>
      </div>
      <p id="idc-dl-note" style="margin:10px 0 0;color:#9fb3d0;font-variant-numeric:tabular-nums;">starting\u2026</p>
      <div style="text-align:right;margin-top:12px;">
        <button id="idc-dl-close" style="font:600 12px -apple-system,system-ui,sans-serif;color:#9fb3d0;
          background:none;border:none;cursor:pointer;padding:6px 4px;">Close</button>
      </div>
    </div>`;
  document.body.appendChild(overlay);
  const bar = overlay.querySelector("#idc-dl-bar");
  const note = overlay.querySelector("#idc-dl-note");
  const closeBtn = overlay.querySelector("#idc-dl-close");
  closeBtn.addEventListener("click", () => overlay.remove());
  try {
    const loaded = [{ prefix: src.c, bucket: src.cb, modality: src.m }];
    if (src.s) loaded.push({ prefix: src.s, bucket: src.sb || "idc-open-data", modality: "SEG" });
    const seriesList = listAll ? await listAll().catch(() => loaded) : loaded;
    await downloadStudy(src, seriesList.length ? seriesList : loaded, (done, total, bytes, msg) => {
      bar.style.width = (total ? 100 * done / total : 0).toFixed(1) + "%";
      note.textContent = total ? `${done.toLocaleString("en-US")} / ${total.toLocaleString("en-US")} files \xB7 ${(bytes / 1e6).toFixed(0)} MB \u2014 ${msg}` : msg;
    });
    bar.style.width = "100%";
    closeBtn.textContent = "Done";
  } catch (err) {
    note.textContent = "download failed: " + err.message;
    note.style.color = "#ff6b74";
    closeBtn.textContent = "Close";
  }
}
globalThis.__slicerLiveIdc = {
  studyShareURL,
  shareStudy,
  downloadStudy,
  downloadStudyWithDialog
};

// render/demos/gcp-panel.ts
var RECENT_KEY = "slicerrad:gcp-recent";
var INPUT_HINT = "A Google Cloud store path or its https://healthcare.googleapis.com/\u2026 URL (sign-in), or the https:// root of a public DICOMweb service (no sign-in).";
var MAX_RECENT = 8;
var skipKey = (s) => `slicerrad:gcp-skip:${s.path}`;
function readStoreParam(params) {
  const dicomweb = params.get("dicomweb");
  const gcp2 = params.get("gcp");
  const [raw, parse] = dicomweb?.trim() ? [dicomweb, parseDicomwebParam] : gcp2?.trim() ? [gcp2, parseGcpParam] : [null, null];
  if (raw == null || !parse) return { raw: null, store: null, segs: [] };
  if (dicomweb?.trim() && gcp2?.trim()) console.warn("[gcp] both ?dicomweb= and ?gcp= given; using ?dicomweb=");
  try {
    return { raw, store: parse(raw), segs: [] };
  } catch (e) {
    return { raw, store: null, segs: [], error: e.message };
  }
}
function fetchFor(store) {
  return store.kind === "dicomweb" ? publicFetch : gcpFetch;
}
async function connectGcp(st, studyUID, onStatus) {
  const store = st.store;
  if (!store) return st;
  if (store.kind === "dicomweb") {
    onStatus(`searching ${store.label} for segmentations\u2026`);
    try {
      const segs = await listSegs(store, studyUID, publicFetch);
      remember(store);
      return { ...st, segs };
    } catch (e) {
      console.warn("[dicomweb]", e);
      return { ...st, error: e.message };
    }
  }
  for (let attempt = 0; ; attempt++) {
    if (!hasValidToken()) {
      if (session(skipKey(store))) return { ...st, skipped: true };
      const choice = await gate(store, attempt ? "Google turned that sign-in down \u2014 sign in again." : void 0);
      if (choice === "skip") {
        session(skipKey(store), "1");
        return { ...st, skipped: true };
      }
    }
    onStatus(`searching ${store.label} for segmentations\u2026`);
    try {
      const segs = await listSegs(store, studyUID, gcpFetch);
      remember(store);
      return { ...st, segs };
    } catch (e) {
      if (e instanceof AuthError && attempt === 0) continue;
      console.warn("[gcp]", e);
      return { ...st, error: e.message };
    }
  }
}
function gate(store, note) {
  return new Promise((resolve) => {
    const id = clientId();
    const ov = modal("gcp-gate", `
      <h3>Segmentations from Google Cloud</h3>
      <p>This link adds segmentations from a Google Cloud Healthcare DICOM store:</p>
      <p class="mono">${esc(store.path)}</p>
      <p>Sign in with a Google account that can read it to see them over the IDC images.
        The images themselves are public and open either way.</p>
      ${note ? `<p class="err">${esc(note)}</p>` : ""}
      ${id ? "" : `<p class="dim">Sign-in isn't configured for this deployment (no OAuth client ID).
        For testing, add <code>&amp;token=</code> with the output of
        <code>gcloud auth print-access-token</code> to the URL.</p>`}
      <p class="err" data-err hidden></p>
      <div class="actions">
        <button class="link" data-act="skip">Continue without</button>
        <button class="primary" data-act="signin" disabled>Sign in with Google</button>
      </div>`);
    const btn = ov.querySelector("[data-act=signin]");
    const errEl = ov.querySelector("[data-err]");
    const showErr = (m) => {
      errEl.textContent = m;
      errEl.hidden = false;
    };
    const done = (c) => {
      ov.remove();
      document.removeEventListener("keydown", onKey);
      resolve(c);
    };
    const onKey = (e) => e.key === "Escape" && done("skip");
    document.addEventListener("keydown", onKey);
    ov.querySelector("[data-act=skip]").addEventListener("click", () => done("skip"));
    if (id) {
      btn.textContent = "Loading Google sign-in\u2026";
      prepareSignIn().then(() => {
        btn.disabled = false;
        btn.textContent = "Sign in with Google";
        btn.focus();
      }, (e) => showErr(e.message));
    }
    btn.addEventListener("click", () => {
      btn.disabled = true;
      errEl.hidden = true;
      signIn().then(() => done("signin"), (e) => {
        showErr(e.message);
        btn.disabled = false;
      });
    });
  });
}
function openDataSources(state) {
  if (document.getElementById("gcp-sources")) return;
  const ov = modal("gcp-sources", `
    <h3>Data sources</h3>
    <div class="sec first">
      <div class="lbl">Primary</div>
      <p>NCI Imaging Data Commons \u2014 public, no sign-in. Images and IDC's own segmentations.</p>
    </div>
    <div class="sec">
      <div class="lbl">Secondary \u2014 segmentations from a DICOM store</div>
      <div data-current></div>
      <div class="row" style="margin-top:8px;">
        <input data-input spellcheck="false" autocomplete="off"
          placeholder="projects/\u2026/dicomStores/\u2026  or  https://\u2026 (public DICOMweb)">
        <button class="primary" data-act="apply" disabled>Apply</button>
      </div>
      <p class="dim" data-valid style="margin-top:4px;">${INPUT_HINT}</p>
      <div data-recent></div>
    </div>
    <div class="sec">
      <div class="lbl">Google account</div>
      <div data-auth></div>
    </div>
    <div class="actions"><button class="link" data-act="close">Close</button></div>`);
  const $ = (sel) => ov.querySelector(sel);
  const input = $("[data-input]");
  const applyBtn = $("[data-act=apply]");
  const valid = $("[data-valid]");
  const cur = $("[data-current]");
  if (state.store) {
    const what = state.error ? `<p class="err">${esc(state.error)}</p>` : state.skipped ? `<p class="warn">Not signed in \u2014 its segmentations aren't shown. Sign in below.</p>` : state.store.kind === "dicomweb" ? `<p>Public DICOMweb, no sign-in. ${state.segs.length ? `${state.segs.length} segmentation series for this study.` : "No segmentations for this study."}</p>` : `<p>${state.segs.length ? `${state.segs.length} segmentation series for this study.` : "No segmentations for this study."}</p>`;
    cur.innerHTML = `<p class="mono">${esc(state.store.path)}</p>${what}
      <div class="row"><button data-act="remove">Remove</button></div>`;
    cur.querySelector("[data-act=remove]").addEventListener("click", () => go(null, state));
  } else {
    cur.innerHTML = state.error ? `<p class="err">The link's store couldn't be used: ${esc(state.error)}</p>` : `<p>None.</p>`;
  }
  let parsed = null;
  input.addEventListener("input", () => {
    const v = input.value.trim();
    parsed = null;
    valid.className = "dim";
    if (!v) valid.textContent = INPUT_HINT;
    else {
      try {
        parsed = parseStoreInput(v);
        valid.textContent = parsed.kind === "dicomweb" ? `\u2713 ${parsed.label} (public DICOMweb at ${new URL(parsed.root).host}, no sign-in)` : `\u2713 ${parsed.label} (project ${parsed.path.split("/")[1]})`;
      } catch (e) {
        valid.textContent = e.message;
        valid.className = "err";
      }
    }
    applyBtn.disabled = !parsed || parsed.root === state.store?.root;
  });
  input.addEventListener("keydown", (e) => e.key === "Enter" && !applyBtn.disabled && applyBtn.click());
  applyBtn.addEventListener("click", () => parsed && go(parsed, state));
  const recentEl = $("[data-recent]");
  const drawRecent = () => {
    const list = recent().filter((v) => v !== (state.store && gcpParamValue(state.store)));
    recentEl.innerHTML = list.length ? `<div class="dim" style="margin:8px 0 4px;">Recent</div>` : "";
    for (const v of list) {
      let s;
      try {
        s = parseStoreInput(v);
      } catch {
        continue;
      }
      const where = s.kind === "dicomweb" ? `DICOMweb \xB7 ${new URL(s.root).host}` : `${s.path.split("/")[1]} \xB7 ${s.path.split("/")[5]}`;
      const r = document.createElement("div");
      r.className = "row recent";
      r.innerHTML = `<button class="pick" title="${esc(s.path)}"><b>${esc(s.label)}</b>
        <span class="dim">${esc(where)}</span></button>
        <button class="link" title="Forget this store">\u2715</button>`;
      const [pick, forget] = r.querySelectorAll("button");
      pick.addEventListener("click", () => go(s, state));
      forget.addEventListener("click", () => {
        setRecent(recent().filter((x) => x !== v));
        drawRecent();
      });
      recentEl.appendChild(r);
    }
  };
  drawRecent();
  const authEl = $("[data-auth]");
  const id = clientId();
  if (id) prepareSignIn().then(drawAuth, () => {
  });
  function drawAuth() {
    const t = tokenInfo();
    if (t) {
      const min = Math.max(1, Math.round((t.exp - Date.now()) / 6e4));
      authEl.innerHTML = `<p>${t.source === "google" ? "Signed in with Google" : "Using the access token from the link (?token=)"}
        \u2014 valid for about ${min} more minute${min === 1 ? "" : "s"}.</p>
        <div class="row"><button data-act="signout">Sign out</button></div>`;
      authEl.querySelector("[data-act=signout]").addEventListener("click", () => signOut());
      return;
    }
    authEl.innerHTML = `<p>Not signed in. Public IDC data and public DICOMweb stores need no sign-in;
        a Google Cloud store does.</p>
      ${id ? "" : `<p class="dim">Sign-in isn't configured for this deployment (no OAuth client ID).</p>`}
      <p class="err" data-err hidden></p>
      <div class="row"><button class="primary" data-act="signin" ${id ? "" : "disabled"}>Sign in with Google</button></div>`;
    const b = authEl.querySelector("[data-act=signin]");
    const err = authEl.querySelector("[data-err]");
    b.addEventListener("click", () => {
      b.disabled = true;
      signIn().then(() => {
        if (state.store?.kind === "gcp" && (state.skipped || state.error)) {
          session(skipKey(state.store), null);
          location.reload();
        }
      }, (e) => {
        err.textContent = e.message;
        err.hidden = false;
        b.disabled = false;
      });
    });
  }
  drawAuth();
  const unsub = onAuthChange(drawAuth);
  const close = () => {
    unsub();
    document.removeEventListener("keydown", onKey);
    ov.remove();
  };
  const onKey = (e) => e.key === "Escape" && close();
  document.addEventListener("keydown", onKey);
  ov.addEventListener("click", (e) => e.target === ov && close());
  $("[data-act=close]").addEventListener("click", close);
  input.focus();
}
function go(store, state) {
  const u = new URL(location.href);
  const fromStore = new Set(state.segs.map((s) => s.seriesUID));
  for (const k of ["SeriesInstanceUIDs", "initialSeriesInstanceUID", "seriesUID"]) {
    const keep = (u.searchParams.get(k) ?? "").split(",").map((x) => x.trim()).filter((x) => x && !fromStore.has(x));
    if (keep.length) u.searchParams.set(k, keep.join(","));
    else u.searchParams.delete(k);
  }
  u.searchParams.delete("gcp");
  u.searchParams.delete("dicomweb");
  if (store) {
    session(skipKey(store), null);
    u.searchParams.set(storeParamName(store), gcpParamValue(store));
    if (store.study && !u.searchParams.get("StudyInstanceUIDs")) u.searchParams.set("StudyInstanceUIDs", store.study);
  }
  location.href = u.toString();
}
function storeNotice(text, warn, action) {
  const viewer = document.getElementById("viewer");
  const bar0 = document.getElementById("bir-bar");
  if (!viewer || !bar0 || bar0.parentElement !== viewer) return;
  document.getElementById("gcp-notice")?.remove();
  const bar = document.createElement("div");
  bar.id = "gcp-notice";
  bar.style.cssText = `flex:0 0 auto;display:flex;align-items:center;gap:10px;padding:7px 12px;background:${warn ? "rgba(255,107,116,.12)" : "rgba(110,160,255,.11)"};border-bottom:1px solid ${warn ? "rgba(255,107,116,.35)" : "rgba(110,160,255,.3)"};color:${warn ? "#ff9aa1" : "#9fc0ff"};font:500 12px -apple-system,system-ui,sans-serif;line-height:1.45;`;
  const msg = document.createElement("div");
  msg.style.cssText = "flex:1 1 auto;min-width:0;overflow-wrap:anywhere;";
  msg.textContent = text;
  bar.appendChild(msg);
  if (action) {
    const b = document.createElement("button");
    b.textContent = action.label;
    b.style.cssText = "flex:0 0 auto;font:600 12px -apple-system,system-ui,sans-serif;color:inherit;background:none;border:1px solid currentColor;border-radius:4px;padding:3px 10px;cursor:pointer;";
    b.addEventListener("click", action.run);
    bar.appendChild(b);
  }
  const x = document.createElement("button");
  x.textContent = "\xD7";
  x.title = "Dismiss";
  x.style.cssText = "flex:0 0 auto;background:none;border:0;color:inherit;font:700 16px/1 system-ui;cursor:pointer;opacity:.7;padding:0 2px;";
  const dismiss = () => {
    bar.remove();
    globalThis.dispatchEvent(new Event("resize"));
  };
  x.addEventListener("click", dismiss);
  bar.appendChild(x);
  bar0.insertAdjacentElement("afterend", bar);
  globalThis.dispatchEvent(new Event("resize"));
}
function noticeForState(state, open) {
  if (state.raw == null) return;
  const name = state.store?.label ?? "the segmentation store";
  const dlg = { label: "Data sources\u2026", run: open };
  if (state.error) {
    storeNotice(`Segmentations from ${name} aren't shown \u2014 ${state.error}`, true, dlg);
  } else if (state.skipped) {
    storeNotice(`Not signed in to Google, so the segmentations in ${name} aren't shown.`, false, {
      label: "Sign in\u2026",
      run: open
    });
  } else if (!state.segs.length) {
    storeNotice(`${name} has no segmentations for this study.`, false, dlg);
  }
}
function recent() {
  try {
    const v = JSON.parse(localStorage.getItem(RECENT_KEY) || "[]");
    return Array.isArray(v) ? v.filter((x) => typeof x === "string") : [];
  } catch {
    return [];
  }
}
function setRecent(list) {
  try {
    localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, MAX_RECENT)));
  } catch {
  }
}
function remember(store) {
  const v = gcpParamValue(store);
  setRecent([v, ...recent().filter((x) => x !== v)]);
}
function session(key, val2) {
  try {
    if (val2 === void 0) return sessionStorage.getItem(key);
    if (val2 === null) sessionStorage.removeItem(key);
    else sessionStorage.setItem(key, val2);
  } catch {
  }
  return null;
}
var STYLE = `
.gcp-card h3 { margin:0 0 8px; color:#fff; font-size:15px; }
.gcp-card p { margin:0 0 8px; color:#9fb3d0; line-height:1.45; }
.gcp-card code, .gcp-card .mono { font:12px ui-monospace,Menlo,monospace; color:#d6e2f2; word-break:break-all; }
.gcp-card .err { color:#ff6b74; }
.gcp-card .warn { color:#f0c674; }
.gcp-card .dim { color:#5a6b85; font-size:11px; }
.gcp-card .sec { border-top:1px solid #1b2740; padding-top:10px; margin-top:10px; }
.gcp-card .sec.first { border-top:none; padding-top:0; }
.gcp-card .lbl { color:#9fd0b3; font-weight:600; margin-bottom:4px; }
.gcp-card .row { display:flex; gap:6px; align-items:center; }
.gcp-card .actions { display:flex; gap:8px; justify-content:flex-end; margin-top:14px; }
.gcp-card button { font:600 12px -apple-system,system-ui,sans-serif; color:#d6e2f2; background:#1b2740;
  border:1px solid #33507e; border-radius:4px; padding:6px 12px; cursor:pointer; }
.gcp-card button.primary { background:#2b6cb0; border-color:#2b6cb0; color:#fff; }
.gcp-card button.link { background:none; border:none; color:#9fb3d0; padding:6px 4px; }
.gcp-card button:disabled { opacity:.45; cursor:default; }
.gcp-card input { flex:1; min-width:0; font:12px ui-monospace,Menlo,monospace; color:#d6e2f2;
  background:#0b0e16; border:1px solid #33507e; border-radius:4px; padding:6px 8px; }
.gcp-card .recent { margin-bottom:4px; }
.gcp-card .recent .pick { flex:1; min-width:0; text-align:left; font-weight:400; background:#0b0e16;
  border-color:#1b2740; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.gcp-card .recent .pick:hover { border-color:#33507e; }
`;
function modal(id, html) {
  if (!document.getElementById("gcp-style")) {
    const s = document.createElement("style");
    s.id = "gcp-style";
    s.textContent = STYLE;
    document.head.appendChild(s);
  }
  const ov = document.createElement("div");
  ov.id = id;
  ov.style.cssText = OVERLAY_CSS;
  ov.innerHTML = `<div class="gcp-card" style="${CARD_CSS}">${html}</div>`;
  document.body.appendChild(ov);
  return ov;
}
var esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// render/demos/bir.ts
var PLANE_COLOR = {
  axial: "#f05a5a",
  sagittal: "#f0d24a",
  coronal: "#5ad07a"
};
function displayClass() {
  const sw = globalThis.screen?.width ?? globalThis.innerWidth;
  const sh = globalThis.screen?.height ?? globalThis.innerHeight;
  const devicePx = sw * (globalThis.devicePixelRatio || 1);
  if (Math.min(sw, sh) < 700) return "phone";
  if (devicePx >= 3400) return "large";
  return "desktop";
}
var I = (body) => `<svg viewBox="0 0 24 24" width="25" height="25" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
var ICONS = {
  // Action tools
  patient: I(`<circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 5-6 8-6s6.5 2 8 6"/>`),
  prevStudy: I(`<path d="M3 7h6l2-2h10v14H3z"/><path d="M14 11l-4 3 4 3" fill="currentColor"/>`),
  nextStudy: I(`<path d="M3 7h6l2-2h10v14H3z"/><path d="M11 11l4 3-4 3" fill="currentColor"/>`),
  prevFS: I(`<path d="M12 6l-7 6 7 6M19 6l-7 6 7 6"/>`),
  // «
  nextFS: I(`<path d="M5 6l7 6-7 6M12 6l7 6-7 6"/>`),
  // »
  prevFrame: I(`<path d="M15 5l-8 7 8 7"/>`),
  // ‹
  nextFrame: I(`<path d="M9 5l8 7-8 7"/>`),
  // ›
  layoutIn: I(
    `<rect x="3" y="4" width="14" height="14"/><path d="M10 4v14M3 11h14"/><path d="M19 15l2 3h-4z" fill="currentColor"/>`
  ),
  layoutMulti: I(
    `<rect x="2" y="3" width="8" height="7"/><rect x="12" y="3" width="8" height="7"/><rect x="2" y="12" width="8" height="7"/><path d="M18 16l2 3h-4z" fill="currentColor"/>`
  ),
  invert: I(`<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 010 16z" fill="currentColor"/>`),
  // IEC 5411
  localizer: I(
    `<rect x="3" y="4" width="18" height="16"/><circle cx="12" cy="10" r="2.5"/><path d="M8 14c1-1.5 7-1.5 8 0"/><path d="M3 12h3M8 12h3M13 12h3M18 12h3" stroke-dasharray="2 2"/>`
  ),
  link: I(
    `<rect x="2" y="9" width="6" height="6" rx="3"/><rect x="9" y="9" width="6" height="6" rx="3"/><rect x="16" y="9" width="6" height="6" rx="3"/>`
  ),
  wlMode: I(
    `<circle cx="7" cy="10" r="4.5"/><path d="M7 5.5a4.5 4.5 0 010 9z" fill="currentColor"/><circle cx="17" cy="10" r="1.2" fill="currentColor"/><ellipse cx="17" cy="10" rx="4" ry="1.6"/><path d="M3 19h18"/>`
  ),
  // IEC 5435 + Bohr atom + line
  annotation: I(
    `<path d="M3 4h6M3 7h4M15 4h6M17 7h4M3 17h4M3 20h6M17 17h4M15 20h6"/>`
  ),
  print: I(
    `<rect x="6" y="3" width="12" height="5"/><rect x="3" y="8" width="18" height="8" rx="1"/><rect x="6" y="14" width="12" height="7"/>`
  ),
  reset: I(`<path d="M4 9V4h5"/><path d="M4 4l6 6"/><rect x="8" y="10" width="12" height="10"/>`),
  // IEC 5495
  report: I(`<path d="M4 4h16M4 7h16M4 10h10M4 15h16M4 18h12"/>`),
  rotate: I(`<path d="M19 12a7 7 0 11-2-4.9"/><path d="M17 3v4h4" fill="currentColor"/>`),
  // IEC 5772 one-way
  flip: I(`<path d="M12 3v18" stroke-dasharray="3 2"/><path d="M9 7L4 12l5 5zM15 7l5 5-5 5z" fill="currentColor"/>`),
  // IEC 5408
  cine: I(
    `<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 8h18M6 5v3M10 5v3M14 5v3M18 5v3"/><path d="M10 11l5 3.5-5 3.5z" fill="currentColor"/>`
  ),
  // IEC 1123
  presets: I(
    `<circle cx="10" cy="10" r="5.5"/><path d="M10 4.5a5.5 5.5 0 010 11z" fill="currentColor"/><path d="M17 15l2.5 4h-5z" fill="currentColor"/>`
  ),
  // IEC 5435 + dropdown
  help: I(`<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 114 2c-.9.7-1.5 1.2-1.5 2.3"/><circle cx="12" cy="17" r=".6" fill="currentColor"/>`),
  // IEC 5289
  advanced: I(`<path d="M2 9l10-4 10 4-10 4z" fill="currentColor"/><path d="M6 11v5c2 2.5 10 2.5 12 0v-5"/>`),
  // mortarboard
  // Modal tools
  zoom: I(`<circle cx="10" cy="10" r="6"/><path d="M15 15l6 6"/>`),
  pan: I(
    `<path d="M8 11V5.5a1.4 1.4 0 012.8 0V10m0-5.5V4a1.4 1.4 0 012.8 0v6m0-4.5a1.4 1.4 0 012.8 0V12m0-3a1.4 1.4 0 012.8 0v5c0 4-2.5 7-6.5 7S8.5 19 7 16l-2.4-4.2a1.3 1.3 0 012.2-1.3L8 12.5z"/>`
  ),
  window: I(`<circle cx="12" cy="12" r="8"/><path d="M12 4a8 8 0 010 16z" fill="currentColor"/><path d="M12 4v16" stroke-width="1"/>`),
  // IEC 5435
  scroll: I(
    `<rect x="7" y="3" width="12" height="9"/><rect x="5" y="7" width="12" height="9" fill="#05060a"/><rect x="3" y="11" width="12" height="9" fill="#05060a"/>`
  ),
  // stack of frames
  selectvp: I(`<path d="M5 3l7 16 2.2-6.2L20 10.5z" fill="currentColor"/>`),
  // up-left arrow
  distance: I(`<path d="M4 20L20 4"/><path d="M6 14l2 2M9 11l2 2M12 8l2 2M15 5l2 2"/>`),
  // IEC 5658 ruler
  angle: I(`<path d="M4 20h16L4 6z"/><path d="M10 20a8 8 0 00-2.5-5.5"/><path d="M9 12.5l-1.5 2M10 20l-2.4-.6" stroke-width="1.2"/>`),
  crosshair: I(
    `<circle cx="12" cy="12" r="8"/><path d="M12 4v5M12 15v5M4 12h5M15 12h5" stroke-dasharray="3 2"/>`
  ),
  // Cine controls
  play: I(`<path d="M7 5l12 7-12 7z" fill="currentColor"/>`),
  stop: I(`<rect x="6" y="6" width="12" height="12" fill="currentColor"/>`),
  pause: I(`<rect x="6" y="5" width="4" height="14" fill="currentColor"/><rect x="14" y="5" width="4" height="14" fill="currentColor"/>`),
  toStart: I(`<path d="M6 5v14M19 5l-10 7 10 7z" fill="currentColor"/>`),
  stepFwd: I(`<path d="M5 5l10 7-10 7z" fill="currentColor"/><rect x="17" y="5" width="2.5" height="14" fill="currentColor"/>`),
  // IEC 5471
  toEnd: I(`<path d="M18 5v14M5 5l10 7-10 7z" fill="currentColor"/>`),
  thumbs: I(`<rect x="3" y="3" width="7" height="7"/><rect x="3" y="13" width="7" height="7"/><path d="M13 5h8M13 9h6M13 15h8M13 19h6"/>`),
  // IDC actions
  share: I(`<circle cx="18" cy="5" r="2.6"/><circle cx="6" cy="12" r="2.6"/><circle cx="18" cy="19" r="2.6"/><path d="M8.3 10.8l7.4-4.3M8.3 13.2l7.4 4.3"/>`),
  download: I(`<path d="M12 3v11m0 0l-4-4m4 4l4-4"/><path d="M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"/>`),
  cloud: I(`<path d="M7 18h10.5a4 4 0 00.6-7.95A6 6 0 006.3 9.2 4.4 4.4 0 007 18z"/>`)
};
var STYLE2 = `
#bir-toolbar { display:flex; align-items:center; gap:2px; padding:3px 8px; background:#0b0e16;
  border-bottom:1px solid #1b2740; flex-wrap:wrap; }
#bir-toolbar .sep { width:1px; height:28px; background:#1b2740; margin:0 6px; }
#bir-toolbar button { display:inline-flex; align-items:center; justify-content:center;
  width:38px; height:36px; color:#9fb3d0; background:none; border:1px solid transparent;
  border-radius:5px; cursor:pointer; padding:0; }
#bir-toolbar button:hover { background:#1b2740; color:#d6e2f2; }
#bir-toolbar button.active { background:#2b6cb0; color:#fff; border-color:#33507e; }
#bir-toolbar button:disabled { opacity:.3; cursor:default; background:none; }
#bir-cine-box { display:flex; align-items:center; gap:2px; margin-left:4px; padding:2px 6px;
  background:#11141d; border:1px solid #33507e; border-radius:5px; }
#bir-cine-box input { width:44px; font:600 11px -apple-system,system-ui,sans-serif; color:#d6e2f2;
  background:#0b0e16; border:1px solid #33507e; border-radius:3px; padding:1px 4px; }
#bir-strip { width:158px; overflow-y:auto; background:#0b0e16; border-right:1px solid #1b2740;
  flex:0 0 auto; }
#bir-strip .head { font:700 10px -apple-system,system-ui,sans-serif; letter-spacing:.6px;
  text-transform:uppercase; color:#5a6b85; padding:6px 8px 4px; }
#bir-strip .item { margin:0 6px 8px; border:1px solid #1b2740; border-radius:5px; cursor:pointer;
  overflow:hidden; background:#05060a; }
#bir-strip .item:hover { border-color:#33507e; }
#bir-strip .item.current { border-color:#2b6cb0; box-shadow:0 0 0 1px #2b6cb0; }
/* The displayed OVERLAY (a segmentation drawn over the open series) \u2014 a second kind of
   "showing", so it reads differently from the open series itself. */
#bir-strip .item.overlay { border-color:#54c6f0; box-shadow:inset 3px 0 0 #54c6f0; }
#bir-strip img { width:100%; aspect-ratio:1; object-fit:contain; background:#000; display:block; }
#bir-strip .item.no-thumb img { display:none; }
#bir-strip .cap { font:10px -apple-system,system-ui,sans-serif; color:#9fb3d0; padding:3px 6px;
  line-height:1.35; display:flex; gap:5px; align-items:baseline; }
#bir-strip .item.no-thumb .cap { padding:5px 6px; }
#bir-strip .cap .mod { flex:0 0 auto; font-weight:700; color:#cfe0f5; background:#1b2740;
  border-radius:3px; padding:0 4px; }
#bir-strip .cap .tag { flex:0 0 auto; font-weight:700; color:#0b0e16; background:#9fd0b3;
  border-radius:3px; padding:0 4px; }
#bir-strip .item.disabled { opacity:.45; cursor:not-allowed; }
#bir-strip .item.disabled:hover { border-color:#1b2740; }
#bir-strip .cap .txt { min-width:0; overflow:hidden; text-overflow:ellipsis;
  display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; }
.bir-cell-selected { outline:1px solid #2b6cb0; outline-offset:-1px; }
.srv-grid.ann-none .srv-orient, .srv-grid.ann-none .srv-slice-readout,
.srv-grid.ann-min .srv-slice-readout { display:none; }
`;
function mountBir(cfg) {
  if (!document.getElementById("bir-style")) {
    const st = document.createElement("style");
    st.id = "bir-style";
    st.textContent = STYLE2;
    document.head.appendChild(st);
  }
  let tool = "scroll";
  let selectedPlane = cfg.planes[0];
  let localizerOn = false;
  let inverted = false;
  let clamped = /^(NM|PT)$/i.test(cfg.modality);
  let annState = 0;
  let crossRas = null;
  const measurements = [];
  let pending2 = null;
  let layout = "fourUp";
  const overlays = /* @__PURE__ */ new Map();
  for (const p of cfg.planes) {
    const cell = cfg.cellOf(p);
    if (!cell) continue;
    const c = document.createElement("canvas");
    c.className = "bir-overlay";
    c.style.cssText = "position:absolute;inset:0;width:100%;height:100%;pointer-events:none;";
    cell.appendChild(c);
    overlays.set(p, c);
  }
  const scrollbars = /* @__PURE__ */ new Map();
  const planeAxis = (p) => p === "axial" ? 2 : p === "coronal" ? 1 : 0;
  const sliceCount = (p) => {
    const fromHost = cfg.sliceIndex?.(p).count;
    if (fromHost && fromHost > 1) return fromHost;
    const a = planeAxis(p), sp = cfg.spacing(p);
    return sp > 0 ? Math.max(1, Math.round((cfg.rasHi[a] - cfg.rasLo[a]) / sp)) : 1;
  };
  for (const p of cfg.planes) {
    const cell = cfg.cellOf(p);
    if (!cell) continue;
    const bar = document.createElement("div");
    bar.className = "bir-scrollbar";
    bar.style.cssText = "position:absolute;top:0;right:0;width:11px;height:100%;z-index:3;cursor:ns-resize;touch-action:none;background:linear-gradient(90deg,transparent,rgba(10,14,22,.45));";
    const thumb = document.createElement("div");
    thumb.style.cssText = "position:absolute;left:2px;width:7px;border-radius:4px;background:rgba(190,210,240,.55);box-shadow:0 0 0 1px rgba(0,0,0,.35);transition:background 120ms;";
    bar.appendChild(thumb);
    cell.appendChild(bar);
    const toOffset = (clientY) => {
      const r = bar.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientY - r.top) / Math.max(1, r.height)));
      cfg.setOff01(p, 1 - frac);
      cfg.redraw(p);
      drawOverlay(p);
      syncScrollbar(p);
    };
    let dragging = false;
    bar.addEventListener("pointerdown", (e) => {
      dragging = true;
      thumb.style.background = "rgba(220,235,255,.9)";
      toOffset(e.clientY);
      try {
        bar.setPointerCapture(e.pointerId);
      } catch {
      }
      e.preventDefault();
      e.stopPropagation();
    });
    bar.addEventListener("pointermove", (e) => {
      if (dragging) toOffset(e.clientY);
    });
    const end = (e) => {
      if (!dragging) return;
      dragging = false;
      thumb.style.background = "rgba(190,210,240,.55)";
      try {
        bar.releasePointerCapture(e.pointerId);
      } catch {
      }
    };
    bar.addEventListener("pointerup", end);
    bar.addEventListener("pointercancel", end);
    scrollbars.set(p, { bar, thumb });
  }
  const syncScrollbar = (p) => {
    const sb = scrollbars.get(p);
    if (!sb) return;
    const n = sliceCount(p);
    if (n <= 1) {
      sb.bar.style.display = "none";
      return;
    }
    sb.bar.style.display = "";
    const h = sb.bar.clientHeight || 1;
    const size = Math.max(18, Math.min(h, h / n));
    const frac = 1 - Math.max(0, Math.min(1, cfg.off01(p)));
    sb.thumb.style.height = `${size}px`;
    sb.thumb.style.top = `${frac * (h - size)}px`;
  };
  const resizeOverlays = () => {
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    for (const [, c] of overlays) {
      c.width = Math.max(1, Math.floor(c.clientWidth * dpr));
      c.height = Math.max(1, Math.floor(c.clientHeight * dpr));
    }
    for (const p of cfg.planes) syncScrollbar(p);
  };
  const rasOfClick = (p, u, v, w, h) => cfg.slice().viewToRas(p, cfg.off01(p), u, v, w / h);
  const toPx = (p, ras, w, h) => {
    const r = cfg.slice().rasToView(p, cfg.off01(p), ras, w / h);
    return { x: r.u * w, y: r.v * h };
  };
  const drawOverlay = (p) => {
    syncScrollbar(p);
    const c = overlays.get(p);
    if (!c) return;
    const ctx = c.getContext("2d");
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const w = c.width / dpr, h = c.height / dpr;
    ctx.clearRect(0, 0, w, h);
    if (!w || !h) return;
    if (localizerOn) {
      const nAxis = { sagittal: 0, coronal: 1, axial: 2 };
      const rasOf = (q) => {
        const a = nAxis[q];
        return cfg.rasLo[a] + cfg.off01(q) * (cfg.rasHi[a] - cfg.rasLo[a]);
      };
      for (const q of cfg.planes) {
        if (q === p) continue;
        const free = [0, 1, 2].find((a2) => a2 !== nAxis[p] && a2 !== nAxis[q]);
        const mk = (t) => {
          const r = [0, 0, 0];
          r[nAxis[p]] = rasOf(p);
          r[nAxis[q]] = rasOf(q);
          r[free] = t;
          return r;
        };
        const a = toPx(p, mk(cfg.rasLo[free]), w, h);
        const b = toPx(p, mk(cfg.rasHi[free]), w, h);
        ctx.strokeStyle = PLANE_COLOR[q];
        ctx.globalAlpha = 0.75;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.globalAlpha = 1;
      }
    }
    if (crossRas) {
      const pt = toPx(p, crossRas, w, h);
      if (pt.x >= 0 && pt.x <= w && pt.y >= 0 && pt.y <= h) {
        drawCross(ctx, pt.x, pt.y, { color: "#6cc4ff", size: 14, gap: 5 });
      }
    }
    const near = (m) => m.plane === p && Math.abs(m.mm - cfg.offsetMm(p)) <= cfg.spacing(p) / 2;
    ctx.font = "700 15px -apple-system,system-ui,sans-serif";
    ctx.lineJoin = "round";
    ctx.textBaseline = "alphabetic";
    const label = (text, x, y) => {
      ctx.lineWidth = 4;
      ctx.strokeStyle = "rgba(6,10,16,.92)";
      ctx.strokeText(text, x, y);
      ctx.fillStyle = "#8dffc4";
      ctx.fillText(text, x, y);
    };
    for (const m of [...measurements.filter(near), ...pending2 && pending2.plane === p ? [pending2] : []]) {
      const px = m.pts.map((r) => toPx(p, r, w, h));
      ctx.strokeStyle = "#6ce0a8";
      ctx.fillStyle = "#6ce0a8";
      ctx.lineWidth = 2;
      for (let i = 0; i + 1 < px.length; i += 2) {
        ctx.beginPath();
        ctx.moveTo(px[i].x, px[i].y);
        ctx.lineTo(px[i + 1].x, px[i + 1].y);
        ctx.stroke();
      }
      for (const q of px) {
        ctx.beginPath();
        ctx.arc(q.x, q.y, 3.5, 0, Math.PI * 2);
        ctx.fill();
      }
      if (m.kind === "distance" && m.pts.length === 2) {
        const d = Math.hypot(
          m.pts[0][0] - m.pts[1][0],
          m.pts[0][1] - m.pts[1][1],
          m.pts[0][2] - m.pts[1][2]
        );
        label(`${d.toFixed(1)} mm`, (px[0].x + px[1].x) / 2 + 8, (px[0].y + px[1].y) / 2 - 8);
      } else if (m.kind === "angle" && m.pts.length === 4) {
        const v1 = [m.pts[1][0] - m.pts[0][0], m.pts[1][1] - m.pts[0][1], m.pts[1][2] - m.pts[0][2]];
        const v2 = [m.pts[3][0] - m.pts[2][0], m.pts[3][1] - m.pts[2][1], m.pts[3][2] - m.pts[2][2]];
        const dot4 = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
        const deg = Math.acos(
          Math.min(1, Math.abs(dot4) / (Math.hypot(...v1) * Math.hypot(...v2) || 1))
        ) * 180 / Math.PI;
        label(`${deg.toFixed(1)}\xB0`, px[3].x + 8, px[3].y - 8);
      }
    }
  };
  const redrawOverlays = () => {
    for (const p of cfg.planes) drawOverlay(p);
  };
  const markSelected = () => {
    for (const p of cfg.planes) {
      cfg.cellOf(p)?.classList.toggle("bir-cell-selected", p === selectedPlane);
    }
  };
  for (const p of cfg.planes) {
    cfg.cellOf(p)?.addEventListener("pointerdown", () => {
      if (selectedPlane !== p) {
        selectedPlane = p;
        markSelected();
      }
    });
  }
  markSelected();
  const tb = document.createElement("div");
  tb.id = "bir-toolbar";
  cfg.bar.after(tb);
  const buttons = /* @__PURE__ */ new Map();
  const btn = (id, icon, tip, onClick, opts = {}) => {
    const b = document.createElement("button");
    b.id = "bir-" + id;
    b.innerHTML = ICONS[icon] ?? "?";
    b.title = opts.disabled && opts.disabledTip ? opts.disabledTip : tip;
    b.disabled = !!opts.disabled;
    if (onClick) b.addEventListener("click", onClick);
    tb.appendChild(b);
    buttons.set(id, b);
    return b;
  };
  const sep = () => {
    const s = document.createElement("div");
    s.className = "sep";
    tb.appendChild(s);
  };
  const stepSelected = (forward) => {
    cfg.step(selectedPlane, forward);
    cfg.redraw(selectedPlane);
  };
  if (!cfg.hidePatientBrowser) {
    btn("patient", "patient", "Select Patient \u2014 back to the patient/study/series browser", cfg.close);
  }
  btn("prev-study", "prevStudy", "Previous Study", () => cfg.nav?.prevStudy?.(), {
    disabled: !cfg.nav?.prevStudy,
    disabledTip: "Previous Study \u2014 none earlier"
  });
  btn("next-study", "nextStudy", "Next Study", () => cfg.nav?.nextStudy?.(), {
    disabled: !cfg.nav?.nextStudy,
    disabledTip: "Next Study \u2014 none later"
  });
  btn("prev-fs", "prevFS", "Previous FrameSet (series) \u2014 Page Up", () => cfg.nav?.prevSeries?.(), {
    disabled: !cfg.nav?.prevSeries,
    disabledTip: "Previous FrameSet \u2014 none"
  });
  btn("next-fs", "nextFS", "Next FrameSet (series) \u2014 Page Down", () => cfg.nav?.nextSeries?.(), {
    disabled: !cfg.nav?.nextSeries,
    disabledTip: "Next FrameSet \u2014 none"
  });
  btn("prev-frame", "prevFrame", "Previous Frame \u2014 Left/Up arrow", () => stepSelected(false));
  btn("next-frame", "nextFrame", "Next Frame \u2014 Right/Down arrow", () => stepSelected(true));
  sep();
  const layoutSel = document.createElement("select");
  layoutSel.id = "bir-layout";
  layoutSel.title = "Layout Multiple Viewports \u2014 hanging protocol";
  layoutSel.style.cssText = "font:600 11px -apple-system,system-ui,sans-serif;color:#d6e2f2;background:#11141d;border:1px solid #33507e;border-radius:4px;padding:2px 4px;cursor:pointer;";
  for (const [v, label] of [
    // A stack has nothing to lay out: no reformats, no 3D. Offering the multi-viewport
    // protocols would offer views that would be wrong.
    ...cfg.stackOnly ? [["single", "Single stack viewport"]] : [
      ["fourUp", "Four-Up (MPR + 3D)"],
      ["twoUp", "2 side-by-side"],
      ["single", "Single viewport"]
    ],
    ...cfg.hidePatientBrowser ? [] : [["browser", "Browser (patient/study/series)"]]
  ]) layoutSel.add(new Option(label, v));
  if (cfg.stackOnly) {
    layoutSel.title = "Layout \u2014 this series is an image stack, not a volume: only the stack viewport is available (no reformats or 3D)";
  }
  layoutSel.addEventListener("change", () => {
    if (layoutSel.value === "browser") cfg.close();
    else setLayout(layoutSel.value);
  });
  tb.appendChild(layoutSel);
  btn("layout-in", "layoutIn", "Layout Within Viewport", void 0, {
    disabled: true,
    disabledTip: "Layout Within Viewport \u2014 tiled stack layout not yet available (MPR planes shown instead)"
  });
  sep();
  const CURSORS = {
    zoom: "ns-resize",
    pan: "grab",
    wl: "crosshair",
    distance: "crosshair",
    angle: "crosshair",
    crosshair: "crosshair",
    select: "pointer",
    scroll: "default"
  };
  const setTool = (t) => {
    tool = t;
    pending2 = null;
    for (const [id, tl] of [
      ["tool-scroll", "scroll"],
      ["tool-window", "wl"],
      ["tool-zoom", "zoom"],
      ["tool-pan", "pan"],
      ["tool-select", "select"],
      ["tool-distance", "distance"],
      ["tool-angle", "angle"],
      ["tool-crosshair", "crosshair"]
    ]) buttons.get(id)?.classList.toggle("active", tool === tl);
    for (const p of cfg.planes) cfg.canvases[p].style.cursor = CURSORS[tool] ?? "default";
    cfg.onToolChange?.(tool);
    redrawOverlays();
  };
  btn("tool-scroll", "scroll", "Scroll (stack) \u2014 S", () => setTool("scroll"));
  btn("tool-window", "window", "Window (adjust W/L by dragging) \u2014 W", () => setTool("wl"));
  btn("tool-zoom", "zoom", "Zoom (drag up = out, down = in) \u2014 Z", () => setTool("zoom"));
  btn("tool-pan", "pan", "Pan (translate) \u2014 T", () => setTool("pan"));
  btn("tool-select", "selectvp", "Select Viewport \u2014 V", () => setTool("select"));
  if (!cfg.disableMeasurements) {
    btn("tool-distance", "distance", "Distance measurement (click start, click end) \u2014 D", () => setTool("distance"));
    btn("tool-angle", "angle", "Angle measurement (two segments, four clicks \u2014 Cobb) \u2014 A", () => setTool("angle"));
  }
  btn("tool-crosshair", "crosshair", "Cross-hair (click to localize in all viewports) \u2014 J", () => setTool("crosshair"));
  sep();
  let presetPop = null;
  let presetOrigWL = null;
  let presetEsc = null;
  const closePresetPop = (revertWL) => {
    if (revertWL) cfg.wl.set(revertWL[0], revertWL[1]);
    presetPop?.remove();
    presetPop = null;
    document.removeEventListener("pointerdown", onPresetOutside, true);
    if (presetEsc) document.removeEventListener("keydown", presetEsc, true);
    presetEsc = null;
  };
  const onPresetOutside = (e) => {
    if (presetPop && !presetPop.contains(e.target) && e.target?.id !== "bir-presets") {
      closePresetPop(presetOrigWL ?? void 0);
    }
  };
  const openPresetPop = () => {
    if (presetPop) {
      closePresetPop(presetOrigWL ?? void 0);
      return;
    }
    presetOrigWL = cfg.wl.get();
    const orig = presetOrigWL;
    const anchor = buttons.get("presets").getBoundingClientRect();
    presetPop = document.createElement("div");
    presetPop.id = "bir-preset-pop";
    presetPop.style.cssText = `position:fixed;top:${Math.round(anchor.bottom + 4)}px;left:${Math.round(anchor.left)}px;z-index:1200;min-width:180px;background:#11141d;border:1px solid #33507e;border-radius:8px;padding:5px;box-shadow:0 10px 30px rgba(0,0,0,.6);font:12px -apple-system,system-ui,sans-serif;color:#d6e2f2;`;
    const head = document.createElement("div");
    head.textContent = "Window presets \u2014 hover to preview";
    head.style.cssText = "font-size:10px;color:#5a6b85;padding:3px 8px 5px;text-transform:uppercase;letter-spacing:.5px;";
    presetPop.appendChild(head);
    for (const opt of [...cfg.presetsEl.options].filter((o) => o.value !== "current")) {
      const item = document.createElement("div");
      item.className = "bir-preset-item";
      item.dataset.value = opt.value;
      item.textContent = opt.textContent;
      item.style.cssText = "padding:6px 10px;border-radius:5px;cursor:pointer;white-space:nowrap;";
      item.addEventListener("pointerenter", () => {
        for (const el of presetPop.querySelectorAll(".bir-preset-item")) {
          el.style.background = "transparent";
        }
        item.style.background = "#2b6cb0";
        cfg.presetsEl.value = opt.value;
        cfg.presetsEl.dispatchEvent(new Event("change"));
      });
      item.addEventListener("click", () => closePresetPop());
      presetPop.appendChild(item);
    }
    presetEsc = (e) => {
      if (e.key === "Escape") closePresetPop(orig);
    };
    document.body.appendChild(presetPop);
    setTimeout(() => {
      document.addEventListener("pointerdown", onPresetOutside, true);
      document.addEventListener("keydown", presetEsc, true);
    }, 0);
  };
  btn("presets", "presets", "Window Presets \u2014 hover to preview on the volume, click to keep (CT: Soft Tissue / Lung / Bone / Brain + Auto)", openPresetPop);
  btn("wl-clamp", "wlMode", "Window mode \u2014 Center/Width vs Clamped (lower limit fixed at 0; default for NM/PET)", () => {
    clamped = !clamped;
    buttons.get("wl-clamp").classList.toggle("active", clamped);
    if (clamped) {
      const [w] = cfg.wl.get();
      cfg.wl.set(w, w / 2);
    }
  });
  if (clamped) {
    const [w] = cfg.wl.get();
    cfg.wl.set(w, w / 2);
  }
  buttons.get("wl-clamp").classList.toggle("active", clamped);
  btn("invert", "invert", "Invert grayscale", () => {
    inverted = !inverted;
    buttons.get("invert").classList.toggle("active", inverted);
    for (const p of cfg.planes) cfg.canvases[p].style.filter = inverted ? "invert(1)" : "";
  });
  sep();
  btn("localizer", "localizer", "Localizer lines \u2014 O", () => {
    localizerOn = !localizerOn;
    buttons.get("localizer").classList.toggle("active", localizerOn);
    redrawOverlays();
  });
  btn("linksync", "link", "Link/unlink synchronized scrolling \u2014 L/U", void 0, {
    disabled: true,
    disabledTip: "Link/unlink synchronization \u2014 MPR planes of one series are always linked; enabled with compare viewports"
  });
  btn("annotation", "annotation", "Annotation \u2014 cycle full / minimal / off \u2014 I", () => {
    annState = (annState + 1) % 3;
    cfg.grid.classList.toggle("ann-min", annState === 1);
    cfg.grid.classList.toggle("ann-none", annState === 2);
    buttons.get("annotation").classList.toggle("active", annState !== 0);
  });
  sep();
  let cineBox = null;
  let cineTimer = null;
  const cineStop = () => {
    if (cineTimer !== null) clearInterval(cineTimer);
    cineTimer = null;
  };
  const cineClose = () => {
    cineStop();
    cineBox?.remove();
    cineBox = null;
    buttons.get("cine").classList.remove("active");
  };
  const cinePlay = (fps) => {
    cineStop();
    cineTimer = setInterval(() => {
      const before = cfg.off01(selectedPlane);
      cfg.step(selectedPlane, true);
      if (cfg.off01(selectedPlane) === before) cfg.setOff01(selectedPlane, 0);
      cfg.redraw(selectedPlane);
    }, 1e3 / Math.max(1, fps));
  };
  const cineToggle = () => {
    if (cineBox) {
      cineClose();
      return;
    }
    buttons.get("cine").classList.add("active");
    cineBox = document.createElement("div");
    cineBox.id = "bir-cine-box";
    const fps = document.createElement("input");
    fps.type = "number";
    fps.value = "10";
    fps.title = "Frame rate (frames/second)";
    const cbtn = (icon, tip, fn) => {
      const b = document.createElement("button");
      b.innerHTML = ICONS[icon];
      b.title = tip;
      b.addEventListener("click", fn);
      cineBox.appendChild(b);
      return b;
    };
    cbtn("play", "Cine Play (loop)", () => cinePlay(Number(fps.value) || 10));
    cbtn("pause", "Cine Pause", cineStop);
    cbtn("stop", "Cine Stop (back to first frame)", () => {
      cineStop();
      cfg.setOff01(selectedPlane, 0);
      cfg.redraw(selectedPlane);
    });
    cbtn("toStart", "Go to first frame", () => {
      cfg.setOff01(selectedPlane, 0);
      cfg.redraw(selectedPlane);
    });
    cbtn("stepFwd", "Step one frame", () => stepSelected(true));
    cbtn("toEnd", "Go to last frame", () => {
      cfg.setOff01(selectedPlane, 1);
      cfg.redraw(selectedPlane);
    });
    cineBox.appendChild(fps);
    const close = document.createElement("button");
    close.textContent = "\xD7";
    close.title = "Close cine";
    close.addEventListener("click", cineClose);
    cineBox.appendChild(close);
    tb.appendChild(cineBox);
    fps.addEventListener("change", () => {
      if (cineTimer !== null) cinePlay(Number(fps.value) || 10);
    });
    cinePlay(10);
  };
  btn("cine", "cine", "Cine (play through frames) \u2014 C", cineToggle);
  sep();
  const rotatable = /^(DX|CR)$/i.test(cfg.modality);
  btn("rotate", "rotate", "Rotate 90\xB0 clockwise", void 0, {
    disabled: !rotatable,
    disabledTip: "Rotate 90\xB0 \u2014 only active for DX/CR projection images (safety: BIR 4.16.4.2.2.5.2)"
  });
  btn("flip", "flip", "Flip horizontally", void 0, {
    disabled: !rotatable,
    disabledTip: "Flip \u2014 only active for DX/CR projection images (safety: BIR 4.16.4.2.2.5.2)"
  });
  sep();
  const reset = () => {
    cfg.resetViews();
    cfg.wl.set(...cfg.wl.auto);
    measurements.length = 0;
    pending2 = null;
    if (inverted) buttons.get("invert").click();
    cfg.redrawAll();
    redrawOverlays();
  };
  btn("reset", "reset", "Display Reset (zoom/pan/window/measurements; keeps scroll position) \u2014 Esc", reset);
  btn("print", "print", "Print selected viewport \u2014 P", () => printViewport());
  btn("report", "report", "Show Report \u2014 R", void 0, {
    disabled: true,
    disabledTip: "Show Report \u2014 no reports available for this patient"
  });
  btn("help", "help", "Help \u2014 tool guide and keyboard shortcuts \u2014 H / F1", () => showHelp());
  btn("advanced", "advanced", "Advanced Mode \u2014 toggle BIR basic (single stack) vs MPR Four-Up + 3D \u2014 F10", cfg.stackOnly ? void 0 : () => {
    setLayout(layout === "single" ? "fourUp" : "single");
  }, cfg.stackOnly ? {
    disabled: true,
    disabledTip: "Advanced Mode \u2014 unavailable: this series is an image stack, not a volume (no MPR or 3D)"
  } : void 0);
  if (cfg.extraTools?.length) {
    sep();
    for (const t of cfg.extraTools) btn(t.id, t.icon, t.title, t.run);
  }
  const setLayout = (l) => {
    if (cfg.stackOnly) l = "single";
    layout = l;
    const show = {};
    const names = [...cfg.planes, "threeD"];
    if (l === "single") for (const n of names) show[n] = n === selectedPlane;
    else if (l === "twoUp") for (const n of names) show[n] = n === "axial" || n === "sagittal";
    else for (const n of names) show[n] = true;
    for (const n of names) {
      const cell = cfg.cellOf(n);
      if (cell) cell.style.display = show[n] ? "" : "none";
    }
    cfg.grid.style.gridTemplateColumns = l === "single" ? "1fr" : "1fr 1fr";
    cfg.grid.style.gridTemplateRows = l === "fourUp" ? "1fr 1fr" : "1fr";
    layoutSel.value = l;
    buttons.get("advanced").classList.toggle("active", l === "fourUp");
    globalThis.dispatchEvent(new Event("resize"));
  };
  let strip = null;
  let refreshCurrentThumb = null;
  if (cfg.strip?.length) {
    strip = document.createElement("div");
    strip.id = "bir-strip";
    strip.innerHTML = `<div class="head">Series</div>`;
    let currentItem = null;
    for (const it of cfg.strip) {
      const item = document.createElement("div");
      item.className = "item" + (it.current ? " current" : "") + (it.disabled ? " disabled" : "");
      if (it.current) currentItem = item;
      item.dataset.uid = it.seriesUID;
      item.title = it.lines.join(" \xB7 ") + (it.disabled ? "" : it.overlay ? " \u2014 click to show over the current images" : " \u2014 click to load") + (it.hint ? "\n" + it.hint : "");
      const img = document.createElement("img");
      img.alt = "";
      const loadThumb = () => it.thumb().then((b) => {
        item.classList.toggle("no-thumb", !b);
        if (b) img.src = URL.createObjectURL(b);
      }).catch(() => item.classList.add("no-thumb"));
      loadThumb();
      if (it.current) refreshCurrentThumb = loadThumb;
      const cap = document.createElement("div");
      cap.className = "cap";
      const mod = document.createElement("span");
      mod.className = "mod";
      mod.textContent = it.modality ?? it.lines[0] ?? "";
      const txt = document.createElement("span");
      txt.className = "txt";
      txt.textContent = (it.modality ? it.lines : it.lines.slice(1)).join(" \xB7 ");
      cap.append(mod);
      if (it.tag) {
        const tag = document.createElement("span");
        tag.className = "tag";
        tag.textContent = it.tag;
        cap.append(tag);
      }
      cap.append(txt);
      item.append(img, cap);
      item.addEventListener("click", () => {
        if (!it.current && !it.disabled) it.open();
      });
      strip.appendChild(item);
    }
    requestAnimationFrame(() => currentItem?.scrollIntoView({ block: "nearest" }));
    const row = document.createElement("div");
    row.id = "bir-row";
    row.style.cssText = "flex:1;display:flex;min-height:0;";
    cfg.grid.parentElement.insertBefore(row, cfg.grid);
    row.append(strip, cfg.grid);
  }
  const stripBtn = btn("thumbs", "thumbs", "Show/hide the series thumbnail strip", () => {
    if (!strip) return;
    strip.style.display = strip.style.display === "none" ? "" : "none";
    stripBtn.classList.toggle("active", strip.style.display !== "none");
    globalThis.dispatchEvent(new Event("resize"));
  });
  if (!strip) {
    stripBtn.disabled = true;
    stripBtn.title = "Series thumbnail strip \u2014 no sibling series available";
  } else stripBtn.classList.add("active");
  const dc = displayClass();
  if (dc === "phone") {
    if (strip) strip.style.display = "none";
    stripBtn.classList.remove("active");
    setLayout("single");
  } else {
    setLayout(cfg.initialLayout ?? "fourUp");
  }
  const printViewport = () => {
    const p = selectedPlane;
    cfg.redraw(p);
    requestAnimationFrame(() => {
      setTimeout(() => {
        const src = cfg.canvases[p];
        const ov = overlays.get(p);
        const out = document.createElement("canvas");
        out.width = src.width;
        out.height = src.height;
        const ctx = out.getContext("2d");
        try {
          ctx.drawImage(src, 0, 0);
          if (inverted) {
            ctx.globalCompositeOperation = "difference";
            ctx.fillStyle = "#fff";
            ctx.fillRect(0, 0, out.width, out.height);
            ctx.globalCompositeOperation = "source-over";
          }
          if (ov) ctx.drawImage(ov, 0, 0, out.width, out.height);
        } catch {
        }
        const [win, lev] = cfg.wl.get();
        const w = globalThis.open("", "_blank", "width=900,height=700");
        if (!w) return;
        w.document.write(
          `<title>SlicerRad print \u2014 ${p}</title><p style="font:12px sans-serif">For Investigational Use Only \u2014 Not for Diagnostic Use \xB7 ${p} \xB7 W ${Math.round(win)} / L ${Math.round(lev)}</p><img style="max-width:100%" src="${out.toDataURL("image/png")}">`
        );
        w.document.close();
        w.focus();
        setTimeout(() => w.print(), 200);
      }, 60);
    });
  };
  const showHelp = () => {
    if (document.getElementById("bir-help-overlay")) return;
    const h = document.createElement("div");
    h.id = "bir-help-overlay";
    h.style.cssText = "position:fixed;inset:0;z-index:2000;background:rgba(5,6,10,.85);display:flex;align-items:center;justify-content:center;";
    h.innerHTML = `
      <div style="background:#11141d;border:1px solid #33507e;border-radius:10px;padding:20px 26px;
        max-width:560px;max-height:80vh;overflow:auto;font:13px -apple-system,system-ui,sans-serif;color:#d6e2f2;">
        <h3 style="margin:0 0 10px;color:#fff;">SlicerRad reader \u2014 IHE Basic Image Review tools</h3>
        <table style="border-collapse:collapse;width:100%;">
        ${[
      ["S", "Scroll through slices (default; wheel always scrolls)"],
      ["W", "Window \u2014 drag to adjust window/level"],
      ["Z / T", "Zoom / Pan (translate)"],
      ["V", "Select viewport (click also selects)"],
      ...cfg.disableMeasurements ? [] : [["D / A", "Distance (2 clicks) / Angle (4 clicks, Cobb) measurements"]],
      ["J", "Cross-hair \u2014 click localizes in all viewports"],
      ["O", "Localizer lines on/off"],
      ["I", "Annotations \u2014 full / minimal / off"],
      ["C", "Cine \u2014 plays immediately; controls appear in the toolbar"],
      ["\u2190 \u2191 / \u2192 \u2193", "Previous / next frame"],
      ["PgUp / PgDn", "Previous / next series (FrameSet)"],
      ["Esc", "Display Reset \u2014 zoom/pan/window/measurements (keeps scroll position)"],
      ["P", "Print selected viewport"],
      ["F10", "Advanced Mode \u2014 Four-Up MPR + 3D vs single-stack"],
      ["H / F1", "This help"]
    ].map(
      ([k, d]) => `<tr><td style="padding:3px 14px 3px 0;color:#9fd0b3;white-space:nowrap;font-weight:600;">${k}</td><td style="padding:3px 0;color:#9fb3d0;">${d}</td></tr>`
    ).join("")}
        </table>
        <p style="color:#9fb3d0;margin:14px 0 4px;">This reader implements the IHE Radiology <b>Basic Image Review (BIR)</b> profile \u2014
        its tool set, icons and shortcuts follow the supplement (Rev 1.3 \xA74.16.4.2.2.5.13).</p>
        <p style="margin:0 0 4px;"><a id="bir-docs-link" href="https://profiles.ihe.net/RAD/" target="_blank" rel="noopener"
          style="color:#6cc4ff;">IHE Radiology profiles (Basic Image Review) \u2192</a></p>
        <p style="margin:0;"><a href="https://www.ihe.net/uploadedFiles/Documents/Radiology/IHE_RAD_Suppl_BIR_Rev1.3_TI_2016_09-09.pdf" target="_blank" rel="noopener"
          style="color:#6cc4ff;">BIR Technical Framework Supplement (PDF) \u2192</a></p>
        <button id="bir-help-close" style="margin-top:14px;font:600 12px -apple-system,system-ui,sans-serif;
          color:#d6e2f2;background:#1b2740;border:1px solid #33507e;border-radius:4px;padding:5px 14px;cursor:pointer;">Close</button>
      </div>`;
    document.body.appendChild(h);
    h.querySelector("#bir-help-close").addEventListener("click", () => h.remove());
    h.addEventListener("click", (e) => {
      if (e.target === h) h.remove();
    });
  };
  const onKey = (e) => {
    if (!document.body.contains(cfg.overlay)) return;
    const t = e.target;
    if (/^(INPUT|SELECT|TEXTAREA)$/.test(t?.tagName ?? "")) return;
    const k = e.key.length === 1 ? e.key.toLowerCase() : e.key;
    const map = {
      s: () => setTool("scroll"),
      w: () => setTool("wl"),
      z: () => setTool("zoom"),
      t: () => setTool("pan"),
      v: () => setTool("select"),
      ...cfg.disableMeasurements ? {} : { d: () => setTool("distance"), a: () => setTool("angle") },
      j: () => setTool("crosshair"),
      o: () => buttons.get("localizer").click(),
      i: () => buttons.get("annotation").click(),
      c: () => cineToggle(),
      p: () => printViewport(),
      h: () => showHelp(),
      F1: () => showHelp(),
      F10: () => buttons.get("advanced").click(),
      Escape: () => reset(),
      ArrowLeft: () => stepSelected(false),
      ArrowUp: () => stepSelected(false),
      ArrowRight: () => stepSelected(true),
      ArrowDown: () => stepSelected(true),
      PageUp: () => cfg.nav?.prevSeries?.(),
      PageDown: () => cfg.nav?.nextSeries?.()
    };
    const fn = map[k];
    if (fn) {
      e.preventDefault();
      fn();
    }
  };
  document.addEventListener("keydown", onKey);
  const hooks = (p) => ({
    onLeftGrab: (u, v, w, h) => {
      if (tool === "select") return true;
      if (tool === "crosshair") {
        crossRas = rasOfClick(p, u, v, w, h);
        cfg.jumpAll(crossRas);
        redrawOverlays();
        return true;
      }
      if (tool === "distance" || tool === "angle") {
        const ras = rasOfClick(p, u, v, w, h);
        if (!pending2 || pending2.plane !== p) {
          pending2 = { kind: tool, plane: p, mm: cfg.offsetMm(p), pts: [ras] };
        } else {
          pending2.pts.push(ras);
          const needed = tool === "distance" ? 2 : 4;
          if (pending2.pts.length >= needed) {
            measurements.push(pending2);
            pending2 = null;
          }
        }
        drawOverlay(p);
        return true;
      }
      return false;
    }
  });
  resizeOverlays();
  return {
    tool: () => tool,
    setTool,
    measureCount: () => measurements.length,
    leftMode: () => tool === "wl" || tool === "zoom" || tool === "pan" ? tool : "scroll",
    hooks,
    drawOverlay,
    refreshStrip: () => refreshCurrentThumb?.(),
    markOverlay: (uid) => {
      for (const el of strip?.querySelectorAll(".item") ?? []) {
        el.classList.toggle("overlay", !!uid && el.dataset.uid === uid);
      }
    },
    resize: () => {
      resizeOverlays();
      redrawOverlays();
    },
    selected: () => selectedPlane,
    setLayout,
    reset,
    detachKeys: () => {
      document.removeEventListener("keydown", onKey);
      cineStop();
    }
  };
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
function presetLUT(p) {
  const lo = p.colorTF[0][0];
  const hi = p.colorTF[p.colorTF.length - 1][0];
  const clim = [lo, hi];
  const lut = lutFromTransferFunctions(p.colorTF, p.opacityTF, clim);
  const shade = p.shade ? [p.light[0], p.light[1], p.light[2], p.light[3]] : [1, 0, 0, 1];
  return { lut, clim, shade };
}

// render/demos/vr-preset-menu.ts
function openVrPresetMenu(opts) {
  if (document.getElementById("vr-preset-menu")) return;
  const overlay = document.createElement("div");
  overlay.id = "vr-preset-menu";
  overlay.style.cssText = "position:fixed;inset:0;z-index:2100;background:rgba(5,6,10,.82);display:flex;align-items:center;justify-content:center;";
  const card = document.createElement("div");
  card.style.cssText = "background:#11141d;border:1px solid #33507e;border-radius:12px;padding:18px 20px;max-width:min(720px,94vw);max-height:88vh;overflow-y:auto;font:13px -apple-system,system-ui,sans-serif;color:#d6e2f2;";
  card.innerHTML = `<div style="display:flex;align-items:baseline;justify-content:space-between;margin-bottom:12px;"><h3 style="margin:0;color:#fff;font-size:16px;">Volume rendering preset</h3><span style="color:#5a6b85;font-size:11px;">Slicer CT presets \xB7 thumbnails rendered from this study</span></div>`;
  const grid = document.createElement("div");
  grid.style.cssText = "display:grid;grid-template-columns:repeat(auto-fill,minmax(120px,1fr));gap:10px;";
  card.appendChild(grid);
  const close = () => overlay.remove();
  for (const it of opts.items) {
    const cell = document.createElement("button");
    const sel = it.name === opts.current;
    cell.style.cssText = "display:flex;flex-direction:column;align-items:center;gap:6px;padding:8px 6px 7px;cursor:pointer;background:" + (sel ? "rgba(84,198,240,.18)" : "rgba(255,255,255,.04)") + ";border:1px solid " + (sel ? "#54c6f0" : "rgba(255,255,255,.12)") + ";border-radius:10px;color:#eaf0ff;";
    it.canvas.style.cssText = "width:110px;height:110px;border-radius:7px;background:#05060a;display:block;";
    const lab = document.createElement("div");
    lab.textContent = it.label;
    lab.style.cssText = "font:600 11.5px -apple-system,system-ui,sans-serif;text-align:center;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:110px;" + (sel ? "color:#9fe9ff;" : "");
    cell.appendChild(it.canvas);
    cell.appendChild(lab);
    cell.onclick = () => {
      opts.onPick(it.name);
      close();
    };
    grid.appendChild(cell);
  }
  overlay.appendChild(card);
  overlay.addEventListener("click", (e) => {
    if (e.target === overlay) close();
  });
  const esc2 = (e) => {
    if (e.key === "Escape") {
      close();
      document.removeEventListener("keydown", esc2, true);
    }
  };
  document.addEventListener("keydown", esc2, true);
  document.body.appendChild(overlay);
}

// render/demos/bir-browser.ts
var P = new URLSearchParams(location.search);
var gcp = { raw: null, store: null, segs: [] };
var KITS_DEFAULT = {
  c: "e3e86cde-da96-44b0-9e3b-b0b7bdd5a675",
  cb: "idc-open-data",
  s: "04a800eb-2f06-4e29-a10d-934a6f5c7d47",
  sb: "idc-open-data",
  m: "CT",
  col: "c4kc_kits",
  st: "1.3.6.1.4.1.14519.5.2.1.6919.4624.368281589441706814147998236429",
  sd: "KiTS-00051 \xB7 noncontrast abdomen + kidney/tumour SEG",
  lic: "CC BY 3.0 \xB7 IDC c4kc_kits \xB7 doi:10.7937/tcia.2019.ix49e8nx"
};
var IDC_API_BASE = globalThis.__IDC_API_BASE || P.get("apiBase") || "https://api.imaging.datacommons.cancer.gov/v3";
var splitList = (v) => (v ?? "").split(",").map((x) => x.trim()).filter(Boolean);
var UID_RE2 = /^[0-9a-fA-F.-]{1,64}$/;
var MEMO_V = "idc-rad:v6";
var SLIM_COLS = [
  "StudyInstanceUID",
  "SeriesInstanceUID",
  "crdc_series_uuid",
  "aws_bucket",
  "Modality",
  "instanceCount",
  "SeriesNumber",
  "SeriesDescription",
  "PatientID",
  "collection_id",
  "license_short_name",
  "source_DOI"
];
var GEOM_SELECT = `
  COALESCE(c.Rows, m.Rows, p.Rows) AS g_rows,
  COALESCE(c.Columns, m.Columns, p.Columns) AS g_cols,
  COALESCE(c.PixelSpacing_row_mm, m.PixelSpacing_row_mm, p.PixelSpacing_row_mm) AS g_ps_row,
  COALESCE(c.PixelSpacing_col_mm, m.PixelSpacing_col_mm, p.PixelSpacing_col_mm) AS g_ps_col,
  v.origin_patient AS g_origin,
  v.ImageOrientationPatient AS g_iop,
  v.slice_spacing_mm AS g_slice_mm,
  v.regularly_spaced_3d_volume AS g_regular`;
var GEOM_JOINS = `
  LEFT JOIN ct_index c ON c.SeriesInstanceUID = i.SeriesInstanceUID
  LEFT JOIN mr_index m ON m.SeriesInstanceUID = i.SeriesInstanceUID
  LEFT JOIN pt_index p ON p.SeriesInstanceUID = i.SeriesInstanceUID
  LEFT JOIN volume_geometry_index v ON v.SeriesInstanceUID = i.SeriesInstanceUID`;
function geometryOf(row) {
  if (!row?.g_regular || !row.g_origin || !row.g_iop) return null;
  const origin = row.g_origin.map(Number);
  const iop = row.g_iop.map(Number);
  const psRow = Number(row.g_ps_row), psCol = Number(row.g_ps_col), sliceMm = Number(row.g_slice_mm);
  const nx = Number(row.g_cols), ny = Number(row.g_rows), nz = Number(row.instanceCount);
  if (![psRow, psCol, sliceMm, nx, ny, nz].every((v) => Number.isFinite(v) && v > 0)) return null;
  if (origin.some((v) => !Number.isFinite(v)) || iop.length !== 6) return null;
  const rowDir = iop.slice(0, 3), colDir = iop.slice(3, 6);
  const n = [
    rowDir[1] * colDir[2] - rowDir[2] * colDir[1],
    rowDir[2] * colDir[0] - rowDir[0] * colDir[2],
    rowDir[0] * colDir[1] - rowDir[1] * colDir[0]
  ];
  const ras = (v) => [-v[0], -v[1], v[2]];
  const c0 = ras(rowDir.map((x) => x * psCol));
  const c1 = ras(colDir.map((x) => x * psRow));
  const c2 = ras(n.map((x) => x * sliceMm));
  const o = ras(origin);
  const ijkToRAS = [
    c0[0],
    c1[0],
    c2[0],
    o[0],
    c0[1],
    c1[1],
    c2[1],
    o[1],
    c0[2],
    c1[2],
    c2[2],
    o[2],
    0,
    0,
    0,
    1
  ];
  return { origin, iop, spacing: sliceMm, dims: [nx, ny, nz], ijkToRAS };
}
async function idcSql(sql, values = []) {
  for (const v of values) if (!UID_RE2.test(v)) throw new Error(`not a DICOM UID: ${v}`);
  const resp = await fetch(`${IDC_API_BASE}/sql`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sql, params: values })
  });
  if (!resp.ok) {
    const detail = await resp.text().catch(() => "");
    throw new Error(`IDC API ${resp.status} at ${IDC_API_BASE}/sql \u2014 ${detail.slice(0, 300)}`);
  }
  return (await resp.json()).rows ?? [];
}
async function idcVersion() {
  try {
    const v = await (await fetch(`${IDC_API_BASE}/version`)).json();
    return `${v.idc_version} / idc-index-data ${v.idc_index_data_version}`;
  } catch {
    return "unknown version";
  }
}
var _studyRowsCache = /* @__PURE__ */ new Map();
async function readStudyRows(studyUID, onStatus) {
  const memo = _studyRowsCache.get(studyUID);
  if (memo) return memo;
  onStatus("looking the study up in the IDC index\u2026");
  let rows;
  try {
    rows = await idcSql(
      `SELECT ${SLIM_COLS.map((c) => "i." + c).join(", ")},${GEOM_SELECT} FROM index i${GEOM_JOINS} WHERE i.StudyInstanceUID = ? ORDER BY TRY_CAST(i.SeriesNumber AS INTEGER) NULLS LAST, i.SeriesInstanceUID`,
      [studyUID]
    );
  } catch (e) {
    throw new Error(
      `couldn't reach the IDC index API at ${IDC_API_BASE} (${e.message}).`
    );
  }
  if (!rows.length) {
    throw new Error(
      `StudyInstanceUID not found in the IDC index (${await idcVersion()}): ${studyUID}. It may be a non-radiology study, or newer than the release the API serves.`
    );
  }
  _studyRowsCache.set(studyUID, rows);
  return rows;
}
async function geometryForUuid(uuid) {
  try {
    const rows = await idcSql(
      `SELECT i.instanceCount,${GEOM_SELECT} FROM index i${GEOM_JOINS} WHERE i.crdc_series_uuid = ?`,
      [uuid]
    );
    return (rows.length ? geometryOf(rows[0]) : null) ?? void 0;
  } catch {
    return void 0;
  }
}
async function resolveSource(onStatus) {
  const series = P.get("series");
  if (series) {
    onStatus("looking the series up in the IDC index\u2026");
    return {
      c: series,
      cb: P.get("bucket") || "idc-open-data",
      s: P.get("seg") || void 0,
      sb: P.get("segBucket") || "idc-open-data",
      m: (P.get("modality") || "CT").toUpperCase(),
      col: P.get("collection") || "IDC",
      st: "",
      sd: `${P.get("patient") || "IDC"} \xB7 ${series.slice(0, 8)}\u2026`,
      lic: "NCI Imaging Data Commons",
      geom: await geometryForUuid(series)
    };
  }
  takeUrlToken();
  gcp = readStoreParam(P);
  const studyUIDs = [...splitList(P.get("StudyInstanceUIDs")), ...splitList(P.get("studyUID"))];
  if (!studyUIDs.length && gcp.store?.study) studyUIDs.push(gcp.store.study);
  if (studyUIDs.length) {
    const want = [
      ...splitList(P.get("SeriesInstanceUIDs")),
      ...splitList(P.get("initialSeriesInstanceUID")),
      ...splitList(P.get("seriesUID"))
    ];
    if (!want.length && gcp.store?.series) want.push(gcp.store.series);
    if (gcp.store) {
      const rows = readStudyRows(studyUIDs[0], onStatus);
      rows.catch(() => {
      });
      gcp = await connectGcp(gcp, studyUIDs[0], onStatus);
      const inStudy = await rows;
      const pick = chooseSeg(gcp.segs, want, {
        images: new Set(inStudy.filter((r) => IMG.has(String(r.Modality).toUpperCase())).map((r) => String(r.SeriesInstanceUID))),
        segs: new Set(inStudy.filter((r) => String(r.Modality).toUpperCase() === "SEG").map((r) => String(r.SeriesInstanceUID)))
      });
      if (pick) {
        const src = await resolveFromIndex(studyUIDs[0], pick.image ? [pick.image] : [], onStatus);
        return { ...src, s: void 0, sb: void 0, sgid: pick.seg.seriesUID, gseg: pick.seg };
      }
    }
    return await resolveFromIndex(studyUIDs[0], want, onStatus);
  }
  onStatus("looking the demo case up in the IDC index\u2026");
  return { ...KITS_DEFAULT, geom: await geometryForUuid(KITS_DEFAULT.c) };
}
var IMG = /* @__PURE__ */ new Set(["CT", "MR", "PT", "PET", "NM", "US"]);
async function resolveFromIndex(studyUID, wantSeries, onStatus) {
  const memoKey = `${MEMO_V}:${studyUID}:${wantSeries.join(",")}`;
  try {
    for (let i = localStorage.length - 1; i >= 0; i--) {
      const k = localStorage.key(i);
      if (k && k.startsWith("idc-rad:") && !k.startsWith(`${MEMO_V}:`)) localStorage.removeItem(k);
    }
    const hit = localStorage.getItem(memoKey);
    if (hit) {
      const src2 = JSON.parse(hit);
      if (!wantSeries.length || src2.sid === wantSeries[0]) return src2;
    }
  } catch {
  }
  const inStudy = await readStudyRows(studyUID, onStatus);
  const want = new Set(wantSeries);
  const imgs = inStudy.filter((r) => IMG.has(String(r.Modality).toUpperCase()));
  const segs = inStudy.filter((r) => String(r.Modality).toUpperCase() === "SEG");
  const bySize = (a, b) => Number(b.instanceCount) - Number(a.instanceCount);
  const regular = imgs.filter((r) => r.g_regular).sort(bySize);
  const chosen = imgs.find((r) => want.has(r.SeriesInstanceUID)) ?? regular[0] ?? imgs.slice().sort(bySize)[0];
  if (!chosen) throw new Error("no CT/MR/PET/NM image series found in this study");
  const seg = segs.find((r) => want.has(r.SeriesInstanceUID)) ?? segs[0];
  const mod = String(chosen.Modality).toUpperCase();
  const src = {
    geom: geometryOf(chosen) ?? void 0,
    c: String(chosen.crdc_series_uuid),
    cb: String(chosen.aws_bucket),
    s: seg ? String(seg.crdc_series_uuid) : void 0,
    sb: seg ? String(seg.aws_bucket) : void 0,
    sgid: seg ? String(seg.SeriesInstanceUID) : void 0,
    m: mod === "PET" ? "PT" : mod,
    col: String(chosen.collection_id),
    st: studyUID,
    sid: String(chosen.SeriesInstanceUID),
    sd: `${chosen.PatientID} \xB7 ${chosen.SeriesDescription || mod}`,
    lic: `${chosen.license_short_name || "IDC"} \xB7 ${chosen.collection_id}${chosen.source_DOI ? " \xB7 doi:" + chosen.source_DOI : ""}`
  };
  try {
    localStorage.setItem(memoKey, JSON.stringify(src));
  } catch {
  }
  return src;
}
var _mosaic = null;
var status = (msg, err = false) => {
  const el = document.getElementById("status");
  if (el) {
    el.textContent = msg;
    el.style.color = err ? "#ff6b74" : "#9fb3d0";
    el.classList.toggle("err", err);
  }
};
var cvEl = (id) => document.getElementById(id);
var PLANES = ["axial", "coronal", "sagittal"];
function placeholderVolume(g, modality, voi) {
  const [nx, ny, nz] = g.dims;
  const vol = new Float32Array(nx * ny * nz);
  const dflt = DEFAULT_VOI[modality.toUpperCase()] ?? DEFAULT_VOI.CT;
  const win = voi?.win || dflt[0], lev = voi?.win ? voi.lev : dflt[1];
  const lo = voi ? voi.p33 : lev - win / 4;
  const hi = voi ? voi.p66 : lev + win / 4;
  const M = g.ijkToRAS;
  const CM = 100;
  const BIAS = 32768, inv = 1 / CM;
  for (let k = 0; k < nz; k++) {
    for (let j = 0; j < ny; j++) {
      let x = M[1] * j + M[2] * k + M[3] + BIAS;
      let y = M[5] * j + M[6] * k + M[7] + BIAS;
      let z = M[9] * j + M[10] * k + M[11] + BIAS;
      let o = (k * ny + j) * nx;
      for (let i = 0; i < nx; i++, o++, x += M[0], y += M[4], z += M[8]) {
        vol[o] = (x * inv | 0) + (y * inv | 0) + (z * inv | 0) & 1 ? hi : lo;
      }
    }
  }
  return { vol, dims: g.dims, ijkToRAS: g.ijkToRAS, win, lev, dtype: "float32", modality };
}
function geometryNotice(g, hadSeg) {
  const viewer = document.getElementById("viewer");
  const bar0 = document.getElementById("bir-bar");
  if (!viewer || !bar0 || bar0.parentElement !== viewer) return;
  const bar = document.createElement("div");
  bar.id = "geom-notice";
  const warn = g.stack;
  bar.style.cssText = `flex:0 0 auto;display:flex;align-items:flex-start;gap:10px;padding:7px 12px;background:${warn ? "rgba(255,196,84,.13)" : "rgba(110,160,255,.11)"};border-bottom:1px solid ${warn ? "rgba(255,196,84,.35)" : "rgba(110,160,255,.3)"};color:${warn ? "#ffc454" : "#9fc0ff"};font:500 12px -apple-system,system-ui,sans-serif;line-height:1.45;`;
  const text = document.createElement("div");
  text.style.cssText = "flex:1 1 auto;min-width:0;";
  const why = (warn ? g.reasons : g.notes).map((r) => `<li>${r}</li>`).join("");
  text.innerHTML = warn ? `<b>${g.kept} images shown as a stack \u2014 this series is not a single volume.</b><ul style="margin:3px 0 0;padding-left:18px">${why}</ul><div style="margin-top:3px">The images and their in-plane measurements are real; the reformats, the 3D rendering${hadSeg ? " and the segmentation overlay" : ""} are not shown because this series has no trustworthy third dimension. Other series in the study may be volumes \u2014 pick one from the series strip.</div>` : `<b>Showing ${g.kept} of ${g.total} instances as the volume.</b><ul style="margin:3px 0 0;padding-left:18px">${why}</ul>`;
  const x = document.createElement("button");
  x.textContent = "\xD7";
  x.title = "Dismiss";
  x.style.cssText = "flex:0 0 auto;background:none;border:0;color:inherit;font:700 16px/1 system-ui;cursor:pointer;opacity:.7;padding:0 2px;";
  x.addEventListener("click", () => {
    bar.remove();
    globalThis.dispatchEvent(new Event("resize"));
  });
  bar.appendChild(text);
  bar.appendChild(x);
  bar0.insertAdjacentElement("afterend", bar);
}
var DEFAULT_VOI = {
  CT: [400, 40],
  MR: [1e3, 500],
  PT: [10, 5],
  PET: [10, 5],
  NM: [1e3, 500],
  US: [255, 128]
};
var SEG_FILL = 0.5;
var CT_WL_PRESETS = [
  { name: "Soft Tissue", win: 400, lev: 40 },
  { name: "Lung", win: 1500, lev: -600 },
  { name: "Bone", win: 1800, lev: 400 },
  { name: "Brain", win: 80, lev: 40 },
  { name: "Abdomen", win: 350, lev: 50 }
];
async function main() {
  if (!navigator.gpu) {
    throw new LoadError(
      "This browser can't render the images",
      "The reader draws with WebGPU, which this browser does not expose.",
      "Chrome or Edge 113+, Safari 18+, or Firefox with WebGPU enabled will work."
    );
  }
  status("loading from the NCI Imaging Data Commons\u2026");
  const gpu = await initDevice();
  const preferred = navigator.gpu.getPreferredCanvasFormat();
  const srgb = preferred + "-srgb";
  const names = ["axial", "threeD", "coronal", "sagittal"];
  const cv = {}, cx = {};
  for (const n of names) {
    cv[n] = cvEl("c-" + n);
    cx[n] = cv[n].getContext("webgpu");
    cx[n].configure({ device: gpu.device, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
  }
  let mosaic;
  const setLoad = (m) => {
    status(m);
    mosaic?.status(m);
  };
  status("contacting the NCI Imaging Data Commons\u2026");
  const source = await resolveSource(setLoad);
  let gsegSay = null;
  const gsegBytes = source.gseg && gcp.store ? fetchSegInstance(gcp.store, source.st, source.gseg, fetchFor(gcp.store), (p) => gsegSay?.(p)) : null;
  gsegBytes?.catch(() => {
  });
  const streaming = !!source.geom;
  let volumeLoading = streaming;
  mosaic = createMosaic(document.getElementById("viewer"), { strip: streaming });
  _mosaic = mosaic;
  mosaic.status("contacting the NCI Imaging Data Commons\u2026");
  let firstSlice;
  let onSliceReady = null;
  const earlySlices = [];
  let onLabelmapReady = null;
  let earlySeg = null;
  let streamStats = { placed: 0, expected: 0, dropped: 0, outside: 0 };
  let filledPlanes = null;
  let geomCheck = null;
  const handlers = {
    onProgress: (p) => setLoad(`${p.msg}${p.frac ? ` \u2014 ${Math.round(p.frac * 100)}%` : ""}`),
    onSliceCount: (n) => mosaic.setCount(n),
    onThumb: (n, w, h, rgba) => mosaic.thumb(n, w, h, rgba),
    onPreview: (w, h, rgba) => mosaic.preview(w, h, rgba),
    onSlice: (k, px) => {
      if (onSliceReady) onSliceReady(k, px);
      else earlySlices.push([k, px]);
    },
    onLabelmap: (sg) => {
      if (onLabelmapReady) onLabelmapReady(sg);
      else earlySeg = sg;
    },
    onVolumeDone: (placed, expected, dropped, outside) => {
      streamStats = { placed, expected, dropped, outside };
    },
    onGeomCheck: (g) => geomCheck = g
  };
  let geomResolve = () => {
  };
  const geomReady = new Promise((r) => geomResolve = r);
  const loadDone = streaming ? loadSeries(source, { ...handlers, onGeometry: (g) => {
    firstSlice = g;
    geomResolve(g);
  } }, {
    geometry: source.geom
  }) : loadSeries(source, handlers);
  const res = streaming ? { ct: placeholderVolume(await geomReady, source.m, firstSlice) } : await loadDone;
  const stack = !!geomCheck?.stack;
  const sc = buildSegrouletteScene(gpu, srgb, res.ct, stack ? void 0 : res.seg);
  const kAxis = [sc.ijkToRAS[2], sc.ijkToRAS[6], sc.ijkToRAS[10]].map(Math.abs);
  const stackPlane = kAxis[2] >= kAxis[1] && kAxis[2] >= kAxis[0] ? "axial" : kAxis[1] >= kAxis[0] ? "coronal" : "sagittal";
  const planeOrder = stack ? [stackPlane, ...PLANES.filter((p) => p !== stackPlane)] : PLANES;
  let vmin = Infinity, vmax = -Infinity;
  const sampleRange = (v) => {
    const stride = Math.max(1, Math.floor(v.length / 2e5));
    for (let i = 0; i < v.length; i += stride) {
      const x = v[i];
      if (x < vmin) vmin = x;
      if (x > vmax) vmax = x;
    }
  };
  if (!streaming) sampleRange(res.ct.vol);
  const dataRange = () => [vmin, vmax];
  sc.setVolumeOpacity(0.5);
  sc.setSegOpacity(0.5);
  let midSlice = null;
  let shownSeg = res.seg ?? null;
  let scheduleRedraw = () => {
  };
  let segAttached = false;
  let segRefreshUi = () => {
  };
  if (streaming) filledPlanes = new Uint8Array(sc.dims[2]);
  const takeSlice = (k, px) => {
    if (k === Math.floor(sc.dims[2] / 2)) midSlice = px.slice();
    sc.writeSlice(k, px);
    if (filledPlanes) filledPlanes[k] = 1;
    sampleRange(px);
    scheduleRedraw();
  };
  const takeSeg = (sg) => {
    shownSeg = sg;
    sc.attachSegmentation(sg);
    segAttached = true;
    segRefreshUi();
    scheduleRedraw();
  };
  if (streaming) {
    for (const [k, px] of earlySlices) takeSlice(k, px);
    onSliceReady = takeSlice;
    if (earlySeg) takeSeg(earlySeg);
    onLabelmapReady = takeSeg;
  }
  earlySlices.length = 0;
  earlySeg = null;
  let outlineWidth = 2;
  const applySegOverlay = () => {
    sc.slice.setOverlayOpacity(sc.segOpacity() * SEG_FILL);
    sc.slice.setOutlineOpacity(outlineWidth > 0 ? 1 : 0);
    sc.slice.setOutlineWidth(Math.max(1, outlineWidth));
  };
  let roiEnabled = false, roiVisible = false, roiFirstEnable = true;
  let annOn = true;
  const annEls = {};
  const buildAnnotations = () => {
    for (const p of PLANES) {
      const cell = document.querySelector(`[data-cell="${p}"]`);
      if (!cell) continue;
      for (const old of cell.querySelectorAll(".ann")) old.remove();
      const mk = (cls, html) => {
        const e = document.createElement("div");
        e.className = "ann " + cls;
        e.innerHTML = html;
        e.style.cssText = "position:absolute;z-index:2;font:600 10px ui-monospace,Menlo,monospace;color:#cfe0f5;text-shadow:0 0 3px #000,0 0 3px #000;pointer-events:none;line-height:1.35;max-width:46%;" + (cls === "tl" ? "top:22px;left:7px;" : cls === "tr" ? "top:22px;right:7px;text-align:right;" : "bottom:22px;right:7px;text-align:right;");
        cell.appendChild(e);
        return e;
      };
      const pid = (source.sd.split("\xB7")[0] || "").trim() || source.col;
      mk("tl", `${pid}<br>${source.col} \xB7 ${res.ct.modality}`);
      mk(
        "tr",
        `${res.ct.modality} \xB7 ${sc.dims[2]} ${stack ? "images (stack)" : "slices"}${sc.hasSeg ? " \xB7 SEG" : ""}<br>${sc.dims[0]}\xD7${sc.dims[1]}`
      );
      annEls[p] = { br: mk("br", "") };
    }
    updateAnnWL();
  };
  const updateAnnWL = () => {
    for (const p of PLANES) {
      if (annEls[p]) annEls[p].br.innerHTML = `W ${Math.round(wl.win)} / L ${Math.round(wl.lev)}`;
    }
  };
  const applyAnn = () => {
    for (const e of document.querySelectorAll(".ann")) e.style.display = annOn ? "" : "none";
  };
  const off = {
    axial: slicerDefaultOffset01("axial", sc.dims, sc.ijkToRAS, sc.rasLo, sc.rasHi),
    coronal: slicerDefaultOffset01("coronal", sc.dims, sc.ijkToRAS, sc.rasLo, sc.rasHi),
    sagittal: slicerDefaultOffset01("sagittal", sc.dims, sc.ijkToRAS, sc.rasLo, sc.rasHi)
  };
  const sliceIx = new SliceInteractor({ ijkToRAS: sc.ijkToRAS, rasLo: sc.rasLo, rasHi: sc.rasHi });
  const camera = framedCamera(sc.center, sc.radius);
  const wl = { win: sc.win, lev: sc.lev };
  let bir = null;
  let xhair = null;
  const drawSlice = (p) => {
    bir?.drawOverlay(p);
    if (!cv[p].width) return;
    sc.slice.setPlane(p, off[p]);
    sc.slice.renderToView(cx[p].getCurrentTexture().createView({ format: srgb }), cv[p].width, cv[p].height);
    updateReadout(p);
  };
  const draw3d = () => {
    if (!cv.threeD.width) return;
    sc.scene.setCamera(camera.position, camera.focalPoint, camera.viewUp, camera.viewAngle, cv.threeD.width, cv.threeD.height);
    sc.scene.renderToView(cx.threeD.getCurrentTexture().createView({ format: srgb }), cv.threeD.width, cv.threeD.height);
  };
  const drawAll = () => {
    for (const p of PLANES) drawSlice(p);
    draw3d();
    xhair?.redraw();
  };
  const sliceIndexOf = (p) => {
    const [lo, hi] = sliceIx.bounds(p);
    const sp = sliceIx.spacing(p);
    const mm = offset01ToMm(p, off[p], sc.rasLo, sc.rasHi);
    return { index: Math.round((mm - lo) / sp + 0.5), count: Math.round((hi - lo) / sp), mm };
  };
  const updateReadout = (p) => {
    const el = document.getElementById("sr-" + p);
    if (!el) return;
    const { index, count, mm } = sliceIndexOf(p);
    el.textContent = stack ? `image ${index}/${count}` : `${index}/${count} \xB7 ${mm.toFixed(1)} mm`;
  };
  const resize = () => {
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    for (const n of names) {
      cv[n].width = Math.max(1, Math.round(cv[n].clientWidth * dpr));
      cv[n].height = Math.max(1, Math.round(cv[n].clientHeight * dpr));
    }
    bir?.resize();
    drawAll();
  };
  globalThis.addEventListener("resize", resize);
  for (const n of names) new ResizeObserver(() => resize()).observe(cv[n]);
  const viewGrid = attachViewGrid(document.getElementById("grid"), [...names], resize);
  attachDoubleClick(cv.threeD, () => viewGrid.toggleMax("threeD"));
  let wlUserSet = false;
  const setWL = (win, lev) => {
    wl.win = win;
    wl.lev = lev;
    sc.slice.setWindowLevel(win, lev);
    sc.setVolumeWindow(lev - win / 2, lev + win / 2);
    for (const p of PLANES) drawSlice(p);
    xhair?.redraw();
    syncWl();
    updateAnnWL();
  };
  const presets = document.getElementById("wl-readout");
  const syncWl = () => {
    presets.innerHTML = "";
    presets.add(new Option(`W ${Math.round(wl.win)} / L ${Math.round(wl.lev)}`, "current", true, true));
    presets.add(new Option(`Auto (${Math.round(sc.win)}/${Math.round(sc.lev)})`, "auto"));
    for (const q of CT_WL_PRESETS) presets.add(new Option(`${q.name} (${q.win}/${q.lev})`, q.name));
  };
  presets.addEventListener("change", () => {
    wlUserSet = true;
    if (presets.value === "auto") setWL(sc.win, sc.lev);
    else {
      const q = CT_WL_PRESETS.find((x) => x.name === presets.value);
      if (q) setWL(q.win, q.lev);
    }
  });
  syncWl();
  const nAxisOf = { axial: 2, coronal: 1, sagittal: 0 };
  const jumpAll = (ras) => {
    for (const p of PLANES) {
      const a = nAxisOf[p];
      off[p] = Math.max(0, Math.min(1, (ras[a] - sc.rasLo[a]) / (sc.rasHi[a] - sc.rasLo[a])));
    }
    drawAll();
  };
  const sliceControls = [];
  const listAllStudySeries = source.st ? async () => {
    const rows = await readStudyRows(source.st, () => {
    });
    return rows.map((r) => ({
      prefix: String(r.crdc_series_uuid),
      bucket: String(r.aws_bucket),
      modality: String(r.Modality).toUpperCase(),
      seriesUID: String(r.SeriesInstanceUID),
      seriesDescription: r.SeriesDescription ? String(r.SeriesDescription) : void 0
    }));
  } : void 0;
  const IDC_MODE = !!globalThis.__SLICERRAD_IDC;
  const noMeasure = IDC_MODE || !!globalThis.__BIR_NO_MEASURE || P.get("measure") === "off";
  const IMG_MODS = /* @__PURE__ */ new Set(["CT", "MR", "PT", "PET", "NM", "US", "XA", "CR", "DX", "MG", "RF", "SC", "XC", "OT"]);
  const THUMB = 128;
  let active = 0;
  const waiters = [];
  const acquire = () => active < 3 ? (active++, Promise.resolve()) : new Promise((r) => waiters.push(() => (active++, r())));
  const release = () => {
    active--;
    waiters.shift()?.();
  };
  const sliceToThumb = (t) => {
    const [w, h] = t.dims, lo = t.lev - t.win / 2, inv = 255 / Math.max(1, t.win);
    const px = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i++) {
      let g = (t.vol[i] - lo) * inv;
      g = g < 0 ? 0 : g > 255 ? 255 : g;
      px[i * 4] = px[i * 4 + 1] = px[i * 4 + 2] = g;
      px[i * 4 + 3] = 255;
    }
    const c0 = document.createElement("canvas");
    c0.width = w;
    c0.height = h;
    c0.getContext("2d").putImageData(new ImageData(px, w, h), 0, 0);
    const c = document.createElement("canvas");
    c.width = THUMB;
    c.height = THUMB;
    const cx2 = c.getContext("2d");
    cx2.fillStyle = "#000";
    cx2.fillRect(0, 0, THUMB, THUMB);
    const s = Math.min(THUMB / w, THUMB / h);
    cx2.drawImage(c0, (THUMB - w * s) / 2, (THUMB - h * s) / 2, w * s, h * s);
    return new Promise((res2) => c.toBlob(res2, "image/png"));
  };
  const currentSeriesThumb = () => {
    const { dims, win, lev } = res.ct;
    const [w, h, d] = dims, z = Math.floor(d / 2);
    const mid = midSlice ?? res.ct.vol.subarray(z * w * h, (z + 1) * w * h);
    return sliceToThumb({ vol: mid, dims: [w, h, 1], win, lev });
  };
  let segSwapping = false;
  const showSegmentation = async (seriesUID, label, from) => {
    if (segSwapping) return;
    segSwapping = true;
    const say = (m) => {
      if (!volumeLoading) status(m);
    };
    const onProgress = (p) => say(`${label}: ${p.msg}${p.frac ? ` \u2014 ${Math.round(p.frac * 100)}%` : ""}`);
    const grid = { dims: sc.dims, ijkToRAS: sc.ijkToRAS };
    try {
      say(`loading ${label}\u2026`);
      let sg;
      if ("gseg" in from) {
        gsegSay = onProgress;
        const buf = await (from.bytes ?? fetchSegInstance(gcp.store, source.st, from.gseg, fetchFor(gcp.store), onProgress));
        sg = await loadSegmentationFromBuffer(buf, grid, { onProgress });
        if (!sg) throw new Error("the segmentation decoded to nothing");
        source.gseg = from.gseg;
        source.s = source.sb = void 0;
      } else {
        sg = await loadSegmentation(from.s, from.sb, grid, { onProgress });
        if (!sg) throw new Error("no DICOM under that segmentation series");
        source.s = from.s;
        source.sb = from.sb;
        source.gseg = void 0;
      }
      shownSeg = sg;
      source.sgid = seriesUID;
      sc.attachSegmentation(sg);
      segAttached = true;
      applySegOverlay();
      chrome.refresh();
      buildAnnotations();
      applyAnn();
      drawAll();
      bir?.markOverlay(seriesUID);
      const u = new URL(location.href);
      if (source.st) u.searchParams.set("StudyInstanceUIDs", source.st);
      u.searchParams.set("SeriesInstanceUIDs", [source.sid, seriesUID].filter(Boolean).join(","));
      u.searchParams.delete("initialSeriesInstanceUID");
      u.searchParams.delete("seriesUID");
      history.replaceState(null, "", u.toString());
      if (!volumeLoading) status(READY);
      if ("gseg" in from && from.gseg.instances > 1) {
        storeNotice(`${label} has ${from.gseg.instances} instances; only the first is shown.`, true);
      }
    } catch (e) {
      const msg = e.message;
      if ("gseg" in from) {
        storeNotice(
          `Couldn't load ${label} from ${gcp.store?.kind === "dicomweb" ? "the DICOMweb store" : "the Google Cloud store"}: ${msg}`,
          true,
          e instanceof AuthError ? { label: "Sign in", run: () => openDataSources(gcp) } : void 0
        );
        if (!volumeLoading) status(READY);
      } else {
        status(`Couldn't load ${label}: ${msg}`, true);
        setTimeout(() => {
          if (!volumeLoading) status(READY);
        }, 6e3);
      }
    } finally {
      segSwapping = false;
    }
  };
  const navigateToSeries = (seriesUID) => {
    const u = new URL(location.href);
    u.searchParams.set("StudyInstanceUIDs", source.st);
    u.searchParams.set("SeriesInstanceUIDs", seriesUID);
    for (const k of ["series", "seg", "bucket", "segBucket", "modality", "initialSeriesInstanceUID", "seriesUID"]) u.searchParams.delete(k);
    location.href = u.toString();
  };
  const withStore = () => ({
    ...source,
    gcp: gcp.store ? gcpParamValue(gcp.store) : void 0,
    storeParam: gcp.store ? storeParamName(gcp.store) : void 0
  });
  let seriesStrip;
  if (source.st) {
    try {
      const rows = await readStudyRows(source.st, setLoad);
      const seriesNo = (r) => {
        const n = parseInt(r.SeriesNumber);
        return Number.isFinite(n) ? n : 1e9;
      };
      rows.sort((a, b) => seriesNo(a) - seriesNo(b) || Number(b.instanceCount) - Number(a.instanceCount));
      seriesStrip = rows.map((r) => {
        const mod = String(r.Modality).toUpperCase();
        const isCurrent = String(r.crdc_series_uuid) === source.c;
        const desc = String(r.SeriesDescription ?? "").trim();
        return {
          seriesUID: String(r.SeriesInstanceUID),
          modality: mod,
          overlay: mod === "SEG",
          lines: [...desc ? [desc] : [], `${Number(r.instanceCount) || 0} img`],
          current: isCurrent,
          // null = no picture: the row collapses to its text instead of showing a square that
          // says "SR". Reports, segmentation objects and presentation states are most of a
          // study's series list, and squares of placeholder crowd out the images.
          thumb: async () => {
            if (isCurrent) return currentSeriesThumb();
            if (!IMG_MODS.has(mod) || !r.crdc_series_uuid) return null;
            await acquire();
            try {
              const t = await loadThumbnail(String(r.crdc_series_uuid), String(r.aws_bucket), mod);
              return t ? sliceToThumb(t) : null;
            } catch {
              return null;
            } finally {
              release();
            }
          },
          // A segmentation is an OVERLAY on what is already loaded, not a new thing to open:
          // swapping it in place is the difference between one object and the whole series.
          open: () => mod === "SEG" && r.crdc_series_uuid ? showSegmentation(
            String(r.SeriesInstanceUID),
            desc || "segmentation",
            { s: String(r.crdc_series_uuid), sb: String(r.aws_bucket) }
          ) : navigateToSeries(String(r.SeriesInstanceUID))
        };
      });
      if (gcp.store) {
        const store = gcp.store;
        const imgs = new Set(rows.filter((r) => IMG.has(String(r.Modality).toUpperCase())).map((r) => String(r.SeriesInstanceUID)));
        const gcpRows = stripSegs(gcp.segs, new Set(rows.map((r) => String(r.SeriesInstanceUID)))).map((g) => {
          const act = segAction(g, source.sid, imgs);
          const label = g.description || "segmentation";
          return {
            seriesUID: g.seriesUID,
            modality: "SEG",
            overlay: true,
            tag: store.kind === "dicomweb" ? "WEB" : "GCP",
            hint: (store.kind === "dicomweb" ? `DICOMweb: ${store.root}` : `Google Cloud: ${store.path}`) + (act.kind === "none" ? `
${act.why}` : ""),
            lines: [...g.description ? [g.description] : [], `${g.instances} inst`],
            current: false,
            disabled: act.kind === "none",
            thumb: () => Promise.resolve(null),
            open: () => act.kind === "swap" ? showSegmentation(g.seriesUID, label, { gseg: g }) : act.kind === "navigate" ? navigateToSeries(`${act.image},${g.seriesUID}`) : void 0
          };
        });
        seriesStrip = [...gcpRows, ...seriesStrip];
      }
    } catch {
    }
  }
  bir = mountBir({
    overlay: document.getElementById("viewer"),
    bar: document.getElementById("bir-bar"),
    grid: document.getElementById("grid"),
    planes: planeOrder,
    canvases: cv,
    cellOf: (name) => document.querySelector(`[data-cell="${name}"]`),
    slice: () => sc.slice,
    off01: (p) => off[p],
    setOff01: (p, v) => off[p] = Math.max(0, Math.min(1, v)),
    offsetMm: (p) => offset01ToMm(p, off[p], sc.rasLo, sc.rasHi),
    spacing: (p) => sliceIx.spacing(p),
    sliceIndex: (p) => sliceIndexOf(p),
    step: (p, fwd) => off[p] = sliceIx.wheel(p, off[p], fwd),
    redraw: (p) => {
      drawSlice(p);
      xhair?.redraw();
    },
    redrawAll: drawAll,
    rasLo: sc.rasLo,
    rasHi: sc.rasHi,
    wl: { get: () => [wl.win, wl.lev], set: (w, l) => {
      wlUserSet = true;
      setWL(w, l);
    }, auto: [sc.win, sc.lev] },
    presetsEl: presets,
    resetViews: () => sliceControls.forEach((c) => c.resetView()),
    close: () => status("This is the SlicerLive Basic Image Review demo \u2014 reload to restart."),
    jumpAll,
    modality: res.ct.modality,
    strip: seriesStrip,
    // Study-level IDC deployments (SlicerRAD-IDC) turn off the measurement tools (no annotation
    // persistence yet) and hide the patient/study browser links (nothing to return to — the
    // series strip is the navigation). Set window.__SLICERRAD_IDC / __BIR_NO_MEASURE, or ?measure=off.
    disableMeasurements: noMeasure,
    hidePatientBrowser: IDC_MODE,
    // Not a volume → no reformats and no 3D to lay out: BIR basic, one stack viewport.
    stackOnly: stack,
    initialLayout: stack ? "single" : void 0,
    extraTools: [
      {
        id: "idc-share",
        icon: "share",
        title: "Share \u2014 copy a link that reopens this study here (or in the IDC OHIF portal)",
        run: () => shareStudy(withStore())
      },
      {
        id: "idc-download",
        icon: "download",
        title: "Download this study's DICOM to a local folder (streamed, parallel)",
        run: () => downloadStudyWithDialog(withStore(), listAllStudySeries)
      },
      {
        id: "gcp-sources",
        icon: "cloud",
        title: "Data sources \u2014 add segmentations from a Google Cloud or public DICOMweb store",
        run: () => openDataSources(gcp)
      }
    ]
  });
  globalThis.__birDbg = {
    ready: () => !!bir,
    dims: () => sc.dims,
    tool: () => bir?.tool(),
    cellOrder: () => [...document.querySelectorAll("#grid .cell")].map((c) => c.dataset.cell),
    // test hooks
    setRoi: (en, vis) => {
      roiEnabled = en;
      roiVisible = vis;
      if (en) roiFirstEnable = false;
      sc.setRoiEnabled(en);
      sc.setRoiVisible(vis);
      draw3d();
    },
    roiState: () => ({ visible: sc.roiVisible(), handles: sc.roi.handleList().length }),
    // Segmentation introspection for the harnesses: what decoded, how it was layered, and where
    // a given segment is (so a test can put a view on it).
    rawSeg: () => shownSeg,
    segInfo: () => ({
      layers: 1 + (shownSeg?.extra?.length ?? 0),
      overlap: sc.segOverlap,
      segments: sc.segments.map((x) => ({ num: x.num, name: x.name, voxels: x.voxels }))
    }),
    segCentroid: (num2) => {
      const stack2 = [shownSeg?.lab, ...shownSeg?.extra ?? []].filter(Boolean);
      const [nx, ny] = sc.dims;
      let n = 0, si = 0, sj = 0, sk = 0;
      for (const lay of stack2) {
        for (let o = 0; o < lay.length; o++) {
          if (lay[o] !== num2) continue;
          const k2 = o / (nx * ny) | 0, j2 = (o - k2 * nx * ny) / nx | 0, i2 = o - k2 * nx * ny - j2 * nx;
          si += i2;
          sj += j2;
          sk += k2;
          n++;
        }
      }
      if (!n) return null;
      const M = sc.ijkToRAS, i = si / n, j = sj / n, k = sk / n;
      return [
        M[0] * i + M[1] * j + M[2] * k + M[3],
        M[4] * i + M[5] * j + M[6] * k + M[7],
        M[8] * i + M[9] * j + M[10] * k + M[11]
      ];
    },
    jumpTo: (ras) => jumpAll(ras),
    rasToAxialView: (ras, aspectWH) => sc.slice.rasToView("axial", off.axial, ras, aspectWH),
    ijkToRAS: () => sc.ijkToRAS,
    setSegOpacity: (o) => {
      sc.setSegOpacity(o);
      applySegOverlay();
      drawAll();
    }
  };
  for (const p of PLANES) {
    const hooks = bir.hooks(p);
    sliceControls.push(attachSliceControls(cv[p], {
      orient: p,
      getSlice: () => sc.slice,
      step: (fwd) => off[p] = sliceIx.wheel(p, off[p], fwd),
      redraw: () => {
        drawSlice(p);
        xhair?.redraw();
      },
      wl: {
        enabled: () => bir.tool() === "wl",
        get: () => [wl.win, wl.lev],
        set: (w, l) => {
          wlUserSet = true;
          setWL(w, l);
        },
        range: dataRange,
        reset: () => setWL(sc.win, sc.lev)
      },
      leftMode: () => bir.leftMode(),
      hooks: {
        onLeftGrab: hooks.onLeftGrab,
        onDoubleClick: () => {
          viewGrid.toggleMax(p);
          return true;
        }
      }
    }));
  }
  attachCameraControls(cv.threeD, camera, { onChange: () => {
    draw3d();
    xhair?.redraw();
  } });
  let roiBox0 = null;
  attachWidgetControls(cv.threeD, camera, {
    getHandles: () => sc.roiVisible() ? sc.roi.handleList().map((h) => ({ id: h.id, world: h.world, data: h.data, cursor: h.cursor })) : [],
    getSize: () => ({ w: cv.threeD.width, h: cv.threeD.height }),
    onDragStart: () => {
      roiBox0 = sc.roi.snapshot();
    },
    onDrag: (h, world) => {
      if (!roiBox0) return;
      const d = [world[0] - h.world[0], world[1] - h.world[1], world[2] - h.world[2]];
      sc.roi.applyDrag(h.data, roiBox0, d);
      sc.reclip();
      draw3d();
      xhair?.redraw();
    },
    onHover: (h) => {
      sc.roi.setHover(h ? h.id : null);
      sc.scene.syncUniforms();
      draw3d();
    },
    onChange: () => draw3d()
  });
  xhair = mountCrosshair({
    cells: { axial: cv.axial, coronal: cv.coronal, sagittal: cv.sagittal, threeD: cv.threeD },
    getScene: () => sc.scene,
    getSlice: () => sc.slice,
    getCamera: () => camera,
    getOffset: (o) => off[o],
    onJump: jumpAll
  });
  let vrPreset = null;
  let vrShift = 0;
  const shiftStep = () => {
    const half = (vmax - vmin) / 2;
    return Math.max(1, Math.round((Number.isFinite(half) && half > 200 ? half : 200) / 200));
  };
  const shiftRange = () => {
    const half = (vmax - vmin) / 2;
    const span = Number.isFinite(half) && half > 200 ? half : 200;
    const step = shiftStep();
    return step * Math.round(span / step);
  };
  const bakeOf = (name) => name ? presetLUT(CT_VR_PRESETS.find((p) => p.name === name)) : null;
  const presetLabel = () => vrPreset ? CT_VR_PRESETS.find((p) => p.name === vrPreset)?.label ?? vrPreset : "Default (W/L)";
  const applyVrPreset = (name) => {
    vrPreset = name;
    sc.setVolumePreset(bakeOf(name));
    if (sc.volumeOpacity() <= 0) sc.setVolumeOpacity(1);
    draw3d();
    xhair?.redraw();
  };
  const applyVrShift = (hu) => {
    vrShift = hu;
    sc.setVolumeShift(hu);
    draw3d();
    xhair?.redraw();
  };
  const renderPresetThumbnails = () => {
    const THUMB2 = 116;
    const savedOp = sc.volumeOpacity(), savedShift = sc.volumeShift(), savedSeg = sc.segOpacity();
    sc.setVolumeShift(0);
    if (savedSeg > 0) sc.setSegOpacity(0);
    if (savedOp < 1) sc.setVolumeOpacity(1);
    const entries = [
      { name: null, label: "Default (W/L)" },
      ...CT_VR_PRESETS.map((p) => ({ name: p.name, label: p.label }))
    ];
    const items = [];
    for (const e of entries) {
      const c = document.createElement("canvas");
      c.width = THUMB2;
      c.height = THUMB2;
      const cxt = c.getContext("webgpu");
      cxt.configure({ device: gpu.device, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
      sc.setVolumePreset(bakeOf(e.name));
      sc.scene.setCamera(camera.position, camera.focalPoint, camera.viewUp, camera.viewAngle, THUMB2, THUMB2);
      sc.scene.renderToView(cxt.getCurrentTexture().createView({ format: srgb }), THUMB2, THUMB2);
      items.push({ name: e.name, label: e.label, canvas: c });
    }
    sc.setVolumePreset(bakeOf(vrPreset));
    sc.setVolumeShift(savedShift);
    if (savedSeg > 0) sc.setSegOpacity(savedSeg);
    if (savedOp < 1) sc.setVolumeOpacity(savedOp);
    draw3d();
    return items;
  };
  Object.assign(globalThis.__birDbg, {
    presets: () => CT_VR_PRESETS.map((p) => p.name),
    setPreset: (name) => applyVrPreset(name),
    setShift: (hu) => applyVrShift(hu),
    vrState: () => ({ preset: vrPreset, shift: vrShift, shiftRange: shiftRange(), dataRange: [vmin, vmax] }),
    thumbCount: () => renderPresetThumbnails().length
  });
  const controls = [
    {
      label: "Volume render",
      getOpacity: () => sc.volumeOpacity(),
      setOpacity: (o) => {
        sc.setVolumeOpacity(o);
        draw3d();
        xhair?.redraw();
      },
      color: [0.75, 0.78, 0.85]
    },
    // Slicer's VR "Shift" — a plain slider directly below the opacity control.
    {
      label: "Shift",
      slider: {
        min: () => -shiftRange(),
        max: () => shiftRange(),
        step: () => shiftStep(),
        get: () => vrShift,
        set: (v) => applyVrShift(v),
        format: (v) => (v > 0 ? "+" : "") + Math.round(v)
      },
      disabled: () => sc.volumeOpacity() <= 0
    },
    // Volume-rendering preset — opens the on-the-fly thumbnail menu (Slicer/OHIF CT presets).
    {
      label: "Preset",
      button: { text: () => presetLabel(), run: () => openVrPresetMenu({ items: renderPresetThumbnails(), current: vrPreset, onPick: applyVrPreset }) }
    },
    {
      label: "Segmentation",
      getOpacity: () => sc.segOpacity(),
      setOpacity: (o) => {
        sc.setSegOpacity(o);
        applySegOverlay();
        drawAll();
      },
      disabled: () => !sc.hasSeg,
      color: [0.62, 0.9, 1]
    },
    // Outline width on the MPR planes, 0-4 px: click the chip to step up (4 wraps back to off),
    // or drag it sideways. Independent of the Segmentation opacity above, which is the FILL —
    // so the contours stay crisp over a dialled-down fill, or stand alone at 0%.
    {
      label: "Segmentation outline",
      steps: {
        max: 4,
        get: () => outlineWidth,
        set: (v) => {
          outlineWidth = v;
          applySegOverlay();
          for (const p of PLANES) drawSlice(p);
          xhair?.redraw();
        },
        format: (v) => v ? `${v} px` : "off"
      },
      disabled: () => !sc.hasSeg
    },
    // 3D segmentation surface smoothing. The segmentation is a labelmap, so its surface is a
    // voxel staircase; this is the σ of the blur applied to the distance field, which barely
    // moves the surface but smooths its shading normal. 0 shows the voxels honestly.
    //
    // Capped at 2 voxels, measured rather than guessed: on the KiTS kidneys σ=1.5 is still the
    // whole organ, smoothly shaded, while by σ=2.25 the blur has begun eating thin structure —
    // "barely moves the zero level set" stops being true once σ approaches the thickness of what
    // is being smoothed. A control that can silently shrink a segmentation is worse than one
    // that stops short.
    {
      label: "Segment smoothing (3D)",
      slider: {
        min: 0,
        max: 2,
        step: 0.25,
        get: () => sc.segSmoothing(),
        set: (v) => {
          sc.setSegSmoothing(v);
          draw3d();
          xhair?.redraw();
        },
        format: (v) => v > 0 ? `\u03C3 ${v.toFixed(2)} vox` : "off"
      },
      disabled: () => !sc.hasSeg
    },
    // 3D volume-render crop: enabling it reveals the ROI box the first time (Slicer behaviour).
    {
      label: "Crop volume (3D)",
      get: () => roiEnabled,
      set: (on) => {
        roiEnabled = on;
        if (on && roiFirstEnable) {
          roiVisible = true;
          roiFirstEnable = false;
        }
        sc.setRoiEnabled(roiEnabled);
        sc.setRoiVisible(roiVisible);
        draw3d();
        xhair?.redraw();
      },
      disabled: () => sc.volumeOpacity() <= 0
    },
    {
      label: "Show ROI box",
      get: () => roiVisible,
      set: (on) => {
        roiVisible = on;
        sc.setRoiVisible(on);
        draw3d();
        xhair?.redraw();
      }
    },
    // DICOM corner annotations (IHE BIR) — the "official radiology look".
    {
      label: "Corner annotations",
      get: () => annOn,
      set: (on) => {
        annOn = on;
        applyAnn();
      }
    }
  ];
  const chrome = installChrome({
    // A stack has no 3D view, so the volume-rendering and crop controls would act on nothing:
    // only the annotation toggle (and the segmentation section, which explains its own absence)
    // are meaningful.
    controls: stack ? controls.filter((c) => c.label === "Corner annotations") : controls,
    // The BIR toolbar has its own Help button — suppress sl-chrome's fixed top-left "?" so it
    // doesn't overlap the toolbar (reported obscuring the Select-Patient / nav icons).
    help: false,
    anchor: cv.threeD.parentElement ?? void 0,
    segments: {
      list: () => sc.segments.map((s) => ({ num: s.num, name: s.name, color: s.color })),
      get: (num2) => sc.segmentOpacity(num2),
      set: (num2, o) => {
        sc.setSegmentOpacity(num2, o);
        drawAll();
      },
      setMany: (entries) => {
        sc.setSegmentOpacities(entries);
        drawAll();
      },
      enabled: () => sc.hasSeg,
      // A DICOM SEG may define overlapping segments. They are decoded into separate label
      // layers and composited, so the shared region reads as the blend of its segments and
      // comes out more opaque than either alone — but a reader should still be told that the
      // region belongs to two segments rather than inferring one odd-coloured one.
      note: () => {
        if (stack) {
          return res.seg || source.s || source.gseg ? "\u26A0 Segmentation hidden \u2014 this series is a stack of images, not a volume, so a segmentation drawn on the slice positions cannot be registered to it." : null;
        }
        const ov = sc.segOverlap;
        if (!ov) return null;
        const nameOf = (n) => sc.segments.find((s) => s.num === n)?.name ?? `Segment ${n}`;
        const pairs = ov.pairs.slice(0, 3).map(([a, b]) => `${nameOf(a)} / ${nameOf(b)}`).join(", ");
        const more = ov.pairs.length > 3 ? ` and ${ov.pairs.length - 3} more` : "";
        const crowded = ov.crowded ? ` ${ov.crowded} segment(s) overlap more deeply than the four layers drawn; there the topmost wins.` : "";
        return `\u26A0 Segments overlap \u2014 the shared regions are blended and drawn more opaque. ${ov.voxels.toLocaleString()} voxels are claimed by more than one segment (${pairs}${more}).${crowded}`;
      }
    }
  });
  buildAnnotations();
  applyAnn();
  applySegOverlay();
  if (source.s || source.gseg) {
    if (source.sgid) bir.markOverlay(source.sgid);
  }
  if (geomCheck && (geomCheck.stack || geomCheck.notes.length)) {
    geometryNotice(geomCheck, !!(res.seg || source.s || source.gseg));
  }
  const info = document.getElementById("info");
  if (info) info.textContent = `${source.sd} \xB7 ${res.ct.modality} ${sc.dims.join("\xD7")} \xB7 ${source.lic}`;
  resize();
  const READY = stack ? `${source.sd} \u2014 image stack: scroll to page images, pick a tool from the toolbar` : `${source.sd} \u2014 scroll to page slices, pick a tool from the toolbar, drag 3D to orbit`;
  noticeForState(gcp, () => openDataSources(gcp));
  const gsegShown = source.gseg && !stack ? showSegmentation(source.gseg.seriesUID, source.gseg.description || "segmentation", { gseg: source.gseg, bytes: gsegBytes }) : null;
  if (!streaming) {
    await mosaic.done();
    if (gsegShown) await gsegShown;
    else status(READY);
    return;
  }
  let dirty = false;
  const redrawSoon = () => {
    if (dirty) return;
    dirty = true;
    requestAnimationFrame(() => {
      dirty = false;
      drawAll();
    });
  };
  scheduleRedraw = redrawSoon;
  segRefreshUi = () => {
    applySegOverlay();
    chrome.refresh();
    buildAnnotations();
    applyAnn();
  };
  if (segAttached) segRefreshUi();
  redrawSoon();
  if (firstSlice && !wlUserSet && firstSlice.win > 0) {
    sc.win = firstSlice.win;
    sc.lev = firstSlice.lev;
    setWL(firstSlice.win, firstSlice.lev);
  }
  await loadDone;
  volumeLoading = false;
  if (!streamStats.placed) throw new Error("no image slices could be placed in the volume");
  let unfilled = 0;
  if (filledPlanes) {
    const blank = new Float32Array(sc.dims[0] * sc.dims[1]).fill(vmin);
    for (let k = 0; k < filledPlanes.length; k++) {
      if (!filledPlanes[k]) {
        sc.writeSlice(k, blank);
        unfilled++;
      }
    }
  }
  if (streamStats.dropped) {
    console.info(`[bir] ${streamStats.dropped} instance(s) in this series are not image slices and were skipped`);
  }
  if (streamStats.outside) {
    console.warn(`[bir] ${streamStats.outside} slice(s) fell outside the volume the index describes`);
  }
  if (unfilled) console.warn(`[bir] ${unfilled} plane(s) of ${sc.dims[2]} never received data`);
  bir?.refreshStrip();
  chrome.refresh();
  drawAll();
  await mosaic.done();
  resize();
  status(READY);
}
var LoadError = class extends Error {
  constructor(title, detail, hint) {
    super(`${title} \u2014 ${detail}`);
    this.title = title;
    this.detail = detail;
    this.hint = hint;
  }
};
var DIRECT_FORM = "A series can always be opened without the index: ?series=<crdc_series_uuid>&bucket=idc-open-data";
function classify(e) {
  if (e instanceof LoadError) return e;
  const msg = e?.message ?? String(e);
  if (/not found in the IDC index/i.test(msg)) {
    return new LoadError("This study isn't in the IDC index", msg, DIRECT_FORM);
  }
  if (/couldn't reach the IDC index API|IDC API \d+/i.test(msg)) {
    return new LoadError("Couldn't reach the IDC index", msg, DIRECT_FORM);
  }
  if (/no CT\/MR\/PET\/NM image series/i.test(msg)) {
    return new LoadError(
      "Nothing in this study can be displayed",
      msg,
      "The study resolved, but it holds no image series this reader can reconstruct \u2014 a segmentation or report without its images, for example."
    );
  }
  if (/idc_tools|worker|DICOM|no DICOM under/i.test(msg)) {
    return new LoadError("The images didn't decode", msg, "The series resolved and downloaded, but could not be reconstructed.");
  }
  return new LoadError("Couldn't open this study", msg);
}
main().catch((e) => {
  const err = classify(e);
  status(`${err.title}: ${err.detail}`, true);
  _mosaic?.fail(err.title, err.detail, err.hint);
  console.error(e);
});
