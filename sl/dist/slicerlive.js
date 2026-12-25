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
  const ras2 = ijkToRAS[n * 4 + 0] * ijk[0] + ijkToRAS[n * 4 + 1] * ijk[1] + ijkToRAS[n * 4 + 2] * ijk[2] + ijkToRAS[n * 4 + 3];
  const span = rasHi[n] - rasLo[n];
  return span === 0 ? 0.5 : (ras2 - rasLo[n]) / span;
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
      this.u[58] = 0;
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
  const ras2 = sign * mm;
  const span = rasHi[axis] - rasLo[axis];
  return span === 0 ? 0.5 : (ras2 - rasLo[axis]) / span;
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
struct U { dims : vec4<u32> };
@group(0) @binding(0) var t_label : texture_3d<u32>;
@group(0) @binding(1) var t_out : texture_storage_3d<rgba16float, write>;
@group(0) @binding(2) var<uniform> u_pal : array<vec4<f32>, 256>;
@group(0) @binding(3) var<uniform> u : U;
@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  if (any(gid >= u.dims.xyz)) { return; }
  let label = textureLoad(t_label, vec3<i32>(gid), 0).r;
  let pal = u_pal[label & 255u];
  let present = select(0.0, 1.0, label != 0u);
  textureStore(t_out, vec3<i32>(gid), vec4<f32>(pal.rgb, present * pal.a));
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
  const dimsBuf = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  dev.queue.writeBuffer(dimsBuf, 0, new Uint32Array([dx, dy, dz, 0]));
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
    const ub = dev.createBuffer({ size: 16 + 16 + 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(ub, 0, new Uint32Array([dx, dy, dz, 0, axis, radius, 0, 0]));
    dev.queue.writeBuffer(ub, 32, w);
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
    this.dimsBuf = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.dimsBuf, 0, new Uint32Array([dx, dy, dz, 0]));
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
  /** Allocate an output texture sized/typed for this baker's labelmap (caller owns it). */
  output() {
    return this.dev.createTexture({ size: this.dims, dimension: "3d", format: "rgba16float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING });
  }
  /** (Re)colorize into `out` with `palette` (256*4 f32: rgb + presence*opacity) and Gaussian
   *  `sigmaVoxels` (0 = crisp, for the 2D slice overlay). In place — reuses everything resident. */
  bakeInto(out, palette, sigmaVoxels = 1.5) {
    const dev = this.dev, [gx, gy, gz] = this.g, [dx, dy, dz] = this.dims;
    const palData = new Float32Array(256 * 4);
    palData.set(palette.subarray(0, Math.min(palette.length, 256 * 4)));
    dev.queue.writeBuffer(this.palBuf, 0, palData);
    const enc = dev.createCommandEncoder();
    const smooth = sigmaVoxels > 0;
    if (smooth && !this.scratch) this.scratch = this.output();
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
      p.dispatchWorkgroups(gx, gy, gz);
      p.end();
    }
    if (smooth) {
      const s = this.scratch;
      const { radius, w } = gaussHalfKernel(sigmaVoxels);
      const passes = [[s, out, 0], [out, s, 1], [s, out, 2]];
      for (const [src, dst, axis] of passes) {
        const ub = dev.createBuffer({ size: 16 + 16 + 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        dev.queue.writeBuffer(ub, 0, new Uint32Array([dx, dy, dz, 0, axis, radius, 0, 0]));
        dev.queue.writeBuffer(ub, 32, w);
        const b = dev.createBindGroup({ layout: this.blurPipe.getBindGroupLayout(0), entries: [
          { binding: 0, resource: src.createView() },
          { binding: 1, resource: dst.createView() },
          { binding: 2, resource: { buffer: ub } }
        ] });
        const p = enc.beginComputePass();
        p.setPipeline(this.blurPipe);
        p.setBindGroup(0, b);
        p.dispatchWorkgroups(gx, gy, gz);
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
    const h2f = (h2) => {
      const s = h2 & 32768 ? -1 : 1, e = (h2 & 31744) >> 10, f = h2 & 1023;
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
    const h2 = new Uint16Array(buf.getMappedRange());
    const h2f = (x) => {
      const sg = x & 32768 ? -1 : 1, e = (x & 31744) >> 10, fr = x & 1023;
      if (e === 0) return sg * 2 ** -14 * (fr / 1024);
      if (e === 31) return fr ? NaN : sg * Infinity;
      return sg * 2 ** (e - 15) * (1 + fr / 1024);
    };
    const s = new Float32Array(dx * dy * dz), d = new Float32Array(dx * dy * dz);
    for (let z = 0; z < dz; z++) for (let y = 0; y < dy; y++) for (let x = 0; x < dx; x++) {
      const i = (z * dy + y) * dx + x, j = (z * dy + y) * rowU16 + x * 4;
      s[i] = h2f(h2[j]);
      d[i] = h2f(h2[j + 1]);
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
    const P = `lsf${s}`;
    return (
      /* wgsl */
      `
fn ${P}_tex(wp : vec3<f32>) -> vec3<f32> {
  return (u_material.${P}_p2t * vec4<f32>(transform_point_${P}(wp), 1.0)).xyz;
}
fn ${P}_gp(wp : vec3<f32>) -> vec3<f32> { return ${P}_tex(wp) * u_material.${P}_dims.xyz - vec3<f32>(0.5); }
// The surface function (negative inside). Outside the grid: outside the surface.
fn ${P}_surf(wp : vec3<f32>) -> f32 {
  let t = ${P}_tex(wp);
  if (any(t < vec3<f32>(0.0)) || any(t > vec3<f32>(1.0))) { return 1.0e3; }
  return textureSampleLevel(t_lsd${s}, s_lin, t, 0.0).r;
}
// At a texture coordinate, clamped to the grid edge \u2014 for gradient taps (the padded edge is background).
fn ${P}_surft(t : vec3<f32>) -> f32 {
  return textureSampleLevel(t_lsd${s}, s_lin, clamp(t, vec3<f32>(0.0), vec3<f32>(1.0)), 0.0).r;
}
// A gradient taken along the GRID axes (per voxel) to a world direction. Normals are differenced over
// one voxel per axis: on an anisotropic grid (5 mm slices) a tap a fraction of a slice apart reads the
// slope of one trilinear cell, which jumps at every slice plane \u2014 bands across the surface, one per
// slice. A one-voxel span averages that jump out. (On an isotropic grid this is what it always was.)
fn ${P}_gridToWorld(g : vec3<f32>) -> vec3<f32> {
  let m = u_material.${P}_p2t;
  let p3 = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
  return transpose(p3) * (u_material.${P}_dims.xyz * g);
}
fn ${P}_pal(l : i32) -> vec4<f32> { return textureLoad(t_lsp${s}, vec2<i32>(clamp(l, 0, 255), 0), 0); }

// Up to four segments near a point and their shares (label 0 = empty slot).
struct LsfShares${s} { l : array<i32, 4>, w : array<f32, 4> };
fn ${P}_add(sh : ptr<function, LsfShares${s}>, l : i32, a : f32) {
  for (var k = 0; k < 4; k = k + 1) {
    if ((*sh).l[k] == l || (*sh).l[k] == 0) { (*sh).l[k] = l; (*sh).w[k] = (*sh).w[k] + a; return; }
  }
}
// The shares of the segments at a grid position: each of the 8 voxels around it gives its trilinear
// weight to its own segment and, near a wall, part of it to the other segment, in proportion of the
// shares baked there. Labels are never interpolated, so there is always a definite segment at a point.
fn ${P}_shares(gp : vec3<f32>) -> LsfShares${s} {
  var sh : LsfShares${s};
  for (var k = 0; k < 4; k = k + 1) { sh.l[k] = 0; sh.w[k] = 0.0; }
  let dimsI = vec3<i32>(u_material.${P}_dims.xyz);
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
    if (other == 0) { ${P}_add(&sh, own, w); }
    else { ${P}_add(&sh, own, w * e.b); ${P}_add(&sh, other, w * (1.0 - e.b)); }
  }
  if (total > 0.0) { for (var k = 0; k < 4; k = k + 1) { sh.w[k] = sh.w[k] / total; } }
  return sh;
}
fn ${P}_shareOf(sh : LsfShares${s}, l : i32) -> f32 {
  var r = 0.0;
  for (var k = 0; k < 4; k = k + 1) { if (l > 0 && sh.l[k] == l) { r = sh.w[k]; } }
  return r;
}
// The segment with the largest share, not counting one (0 if none).
fn ${P}_largest(sh : LsfShares${s}, excl : i32) -> i32 {
  var l = 0;
  var w = -1.0;
  for (var k = 0; k < 4; k = k + 1) {
    if (sh.l[k] > 0 && sh.l[k] != excl && sh.w[k] > w) { l = sh.l[k]; w = sh.w[k]; }
  }
  return l;
}
// The segment at a point; in a block with no wall it is that of the nearest voxel (one texel read).
fn ${P}_label(wp : vec3<f32>) -> i32 {
  let gp = ${P}_gp(wp);
  let nv = clamp(vec3<i32>(floor(gp + vec3<f32>(0.5))), vec3<i32>(0), vec3<i32>(u_material.${P}_dims.xyz) - vec3<i32>(1));
  if (textureLoad(t_lsb${s}, nv / ${LABEL_SURFACE_BLOCK}, 0).r == 0u) { return i32(textureLoad(t_lsl${s}, nv, 0).r + 0.5); }
  return ${P}_largest(${P}_shares(gp), 0);
}
fn ${P}_diffG(gp : vec3<f32>, la : i32, lb : i32) -> f32 {
  let sh = ${P}_shares(gp);
  return ${P}_shareOf(sh, la) - ${P}_shareOf(sh, lb);
}
fn ${P}_diff(wp : vec3<f32>, la : i32, lb : i32) -> f32 { return ${P}_diffG(${P}_gp(wp), la, lb); }
fn ${P}_over(acc : vec4<f32>, c : vec4<f32>) -> vec4<f32> { return acc + (1.0 - acc.a) * c; }
// Lit exactly as SegmentField lights its surfaces, so the two renderers differ only in geometry and colour.
fn ${P}_lit(col : vec3<f32>, nIn : vec3<f32>, rd : vec3<f32>, a : f32) -> vec4<f32> {
  var n = nIn;
  if (dot(n, -rd) < 0.0) { n = -n; }
  let ka = u_material.${P}_shade.x; let kd = u_material.${P}_shade.y;
  let ks = u_material.${P}_shade.z; let shn = u_material.${P}_shade.w;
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
fn ${P}_faceColor(wc : vec3<f32>, l : i32, sh : LsfShares${s}) -> vec3<f32> {
  let pc = ${P}_pal(l);
  var col = pc.rgb;
  let nb = ${P}_largest(sh, l);
  if (nb > 0) {
    let diff = ${P}_shareOf(sh, l) - ${P}_shareOf(sh, nb);
    let seam = u_material.${P}_opts.w;
    var wgt = select(0.0, 1.0, diff >= 0.0);
    if (seam > 0.0) {
      let pxVox = distance(u_cam.eye.xyz, wc) / max(u_cam.size.z, 1.0e-6) / max(u_material.${P}_dims.w, 1.0e-6);
      wgt = clamp(0.5 + 0.5 * diff / max(pxVox * seam, 1.0e-3), 0.0, 1.0);
    }
    let nc = ${P}_pal(nb);
    let nw = (1.0 - wgt) * nc.a;
    col = mix(col, nc.rgb, nw / max(wgt * pc.a + nw, 1.0e-6));
  }
  return col;
}
// A face of the outer surface at wc, of segment l \u2014 or, given a normal (a clip cap), a face with that normal.
fn ${P}_surfaceFace(wc : vec3<f32>, rd : vec3<f32>, l : i32, nGiven : vec3<f32>) -> vec4<f32> {
  if (l <= 0) { return vec4<f32>(0.0); }
  let a = ${P}_pal(l).a * u_material.${P}_opts.x;
  if (a <= 0.0) { return vec4<f32>(0.0); }
  var n = nGiven;
  if (dot(n, n) < 0.25) {
    // \xB1 half a voxel along each grid axis (one voxel in all; not more: a structure may be one voxel thick).
    let t = ${P}_tex(wc);
    let hd = vec3<f32>(0.5) / u_material.${P}_dims.xyz;
    let gi = vec3<f32>(
      ${P}_surft(t + vec3<f32>(hd.x, 0.0, 0.0)) - ${P}_surft(t - vec3<f32>(hd.x, 0.0, 0.0)),
      ${P}_surft(t + vec3<f32>(0.0, hd.y, 0.0)) - ${P}_surft(t - vec3<f32>(0.0, hd.y, 0.0)),
      ${P}_surft(t + vec3<f32>(0.0, 0.0, hd.z)) - ${P}_surft(t - vec3<f32>(0.0, 0.0, hd.z)));
    let g = ${P}_gridToWorld(gi);
    n = select(-rd, normalize(g), length(g) > 1.0e-6);
  }
  return ${P}_lit(${P}_faceColor(wc, l, ${P}_shares(${P}_gp(wc))), n, rd, a);
}
// The wall where the ray passes from segment la (at pa) into lb (at pb): where their shares are
// equal. Two faces: la's (the segment the ray leaves), then lb's.
fn ${P}_wall(pa : vec3<f32>, pb : vec3<f32>, la : i32, lb : i32, rd : vec3<f32>) -> vec4<f32> {
  let ca = ${P}_pal(la);
  let cb = ${P}_pal(lb);
  let aA = ca.a * u_material.${P}_opts.x;
  let aB = cb.a * u_material.${P}_opts.x;
  let omitA = u_material.${P}_opts.z < 0.5 && aA < 0.999 && aB >= 0.999;
  if ((aA <= 0.0 || omitA) && aB <= 0.0) { return vec4<f32>(0.0); }
  // Bisect on the share difference (positive at pa, negative at pb), then interpolate the last bracket.
  var a = 0.0;
  var b = 1.0;
  var da = 1.0e-4;
  var db = -1.0e-4;
  for (var i = 0; i < 8; i = i + 1) {
    // i = 0, 1: the two ends; then the bisection.
    let m = select(0.5 * (a + b), f32(i), i < 2);
    let dm = ${P}_diff(mix(pa, pb, m), la, lb);
    if (i == 0) { da = max(dm, 1.0e-4); } else if (i == 1) { db = min(dm, -1.0e-4); }
    else if (dm > 0.0) { a = m; da = dm; } else { b = m; db = dm; }
  }
  let pw = mix(pa, pb, a + (b - a) * clamp(da / max(da - db, 1.0e-6), 0.0, 1.0));
  // The normal: the gradient of the share difference, from four points at the vertices of a tetrahedron
  // 0.7 voxel out along each grid axis.
  let gpw = ${P}_gp(pw);
  var tet = array<vec3<f32>, 4>(vec3<f32>(1.0, -1.0, -1.0), vec3<f32>(-1.0, -1.0, 1.0), vec3<f32>(-1.0, 1.0, -1.0), vec3<f32>(1.0, 1.0, 1.0));
  var gg = vec3<f32>(0.0);
  for (var v = 0; v < 4; v = v + 1) { gg = gg + tet[v] * ${P}_diffG(gpw + 0.7 * tet[v], lb, la); }
  let g = ${P}_gridToWorld(gg);
  let n = select(-rd, normalize(g), length(g) > 1.0e-6);
  var acc = vec4<f32>(0.0);
  if (aA > 0.0 && !omitA) { acc = ${P}_over(acc, ${P}_lit(ca.rgb, n, rd, aA)); }
  if (aB > 0.0) { acc = ${P}_over(acc, ${P}_lit(cb.rgb, n, rd, aB)); }
  return acc;
}
// The outer surface between pa and pb, which are on opposite sides of it: bisect, then interpolate
// the last bracket.
fn ${P}_cross(pa : vec3<f32>, pb : vec3<f32>, sa0 : f32, sb0 : f32) -> vec3<f32> {
  let inA = sa0 < 0.0;
  var a = 0.0;
  var b = 1.0;
  var sa = sa0;
  var sb = sb0;
  for (var i = 0; i < 6; i = i + 1) {
    let m = 0.5 * (a + b);
    let sm = ${P}_surf(mix(pa, pb, m));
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
fn ${P}_push(ev : ptr<function, LsfEvents${s}>, kind : i32, p0 : vec3<f32>, p1 : vec3<f32>, l0 : i32, l1 : i32) {
  let i = (*ev).n;
  if (i < 4) { (*ev).kind[i] = kind; (*ev).p0[i] = p0; (*ev).p1[i] = p1; (*ev).l0[i] = l0; (*ev).l1[i] = l1; (*ev).n = i + 1; }
}
// The events on the stretch pa -> pb, which crosses the outer surface at most once.
fn ${P}_events(pa : vec3<f32>, pb : vec3<f32>, sa : f32, sb : f32, ev : ptr<function, LsfEvents${s}>) {
  let inA = sa < 0.0;
  let inB = sb < 0.0;
  if (!inA && !inB) { return; }
  let walls = u_material.${P}_opts.y > 0.5;
  var la = 0;
  var lb = 0;
  if (walls && inA) { la = ${P}_label(pa); }
  if (walls && inB) { lb = ${P}_label(pb); }
  if (inA != inB) {
    let wc = ${P}_cross(pa, pb, sa, sb);
    let lc = ${P}_label(wc);
    if (inB) {
      // Into the surface, then perhaps through a wall before pb.
      ${P}_push(ev, 1, wc, wc, lc, 0);
      if (walls && lc > 0 && lb > 0 && lb != lc) { ${P}_push(ev, 2, wc, pb, lc, lb); }
    } else if (walls && la > 0 && lc > 0 && la != lc) {
      // Through a wall, then out of the segment the ray is in.
      ${P}_push(ev, 2, pa, wc, la, lc);
      ${P}_push(ev, 1, wc, wc, lc, 0);
    } else {
      ${P}_push(ev, 1, wc, wc, select(lc, la, la > 0), 0);
    }
    return;
  }
  // Inside at both ends: a wall if the segment changed \u2014 or two, if a segment thinner than the step
  // lies between (the middle is in another segment).
  if (!walls || la == 0 || lb == 0) { return; }
  if (la != lb) { ${P}_push(ev, 2, pa, pb, la, lb); return; }
  let pm = 0.5 * (pa + pb);
  let lm = ${P}_label(pm);
  if (lm != 0 && lm != la) { ${P}_push(ev, 2, pa, pm, la, lm); ${P}_push(ev, 2, pm, pb, lm, la); }
}
fn sample_field_${P}(wp : vec3<f32>, rd : vec3<f32>, ds : f32) -> vec4<f32> {
  if (u_material.${P}_opts.x <= 0.0) { return vec4<f32>(0.0); }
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
  let s1 = ${P}_surf(wp);
  let s0 = ${P}_surf(back);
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
        let sk = ${P}_surf(pk);
        if (sk < 0.0) { pts[1] = pk; ss[1] = sk; stretches = 2; break; }
      }
    }
    if (stretches == 0) { return vec4<f32>(0.0); }
  }
  var ev : LsfEvents${s};
  ev.n = 0;${this.clippable ? `
  if (dot(cap, cap) > 0.25 && s0 < 0.0) { ${P}_push(&ev, 3, back, cap, ${P}_label(back), 0); }` : ""}
  for (var j = 0; j < stretches; j = j + 1) { ${P}_events(pts[j], pts[j + 1], ss[j], ss[j + 1], &ev); }
  var acc = vec4<f32>(0.0);
  for (var i = 0; i < ev.n; i = i + 1) {
    var c = vec4<f32>(0.0);
    if (ev.kind[i] == 2) { c = ${P}_wall(ev.p0[i], ev.p1[i], ev.l0[i], ev.l1[i], rd); }
    else { c = ${P}_surfaceFace(ev.p0[i], rd, ev.l0[i], select(vec3<f32>(0.0), ev.p1[i], ev.kind[i] == 3)); }
    acc = ${P}_over(acc, c);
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
  const segments = [];
  const palette = new Float32Array(256 * 4);
  const enumerateSegments = (sg) => {
    segments.length = 0;
    palette.fill(0);
    const total = dims[0] * dims[1] * dims[2];
    const stack = layersOf(sg);
    const counts = new Uint32Array(256);
    for (const lay of stack) for (let i = 0; i < lay.length; i++) counts[lay[i]]++;
    for (const [num2, r, g, b] of sg.colors) {
      if (num2 === 0 || r === 0 && g === 0 && b === 0) continue;
      const n = num2 < 256 ? counts[num2] : 0;
      if (!n || n > total * 0.6) continue;
      if (num2 < 256) {
        palette[num2 * 4] = r;
        palette[num2 * 4 + 1] = g;
        palette[num2 * 4 + 2] = b;
        palette[num2 * 4 + 3] = 1;
      }
      segments.push({ num: num2, name: sg.names[num2] ?? `Segment ${num2}`, color: [r, g, b], voxels: n });
    }
  };
  if (seg) enumerateSegments(seg);
  const segOpacity = /* @__PURE__ */ new Map();
  const opacityOf = (num2) => segOpacity.get(num2) ?? 1;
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

// logic/seg-budget.ts
var SegBudget = class _SegBudget {
  constructor(tier, refineMsAt64) {
    this.tier = tier;
    this.refineMsAt64 = refineMsAt64;
  }
  /** Measure the device by timing an SDF refine at `probeDim`³ (default 64), then classify. Cheap:
   *  one warm bake + a few refines behind a single GPU sync. */
  static async probe(device, probeDim = 64) {
    const D = probeDim;
    const dims = [D, D, D];
    const s = 2;
    const ijkToRAS = [s, 0, 0, -D, 0, s, 0, -D, 0, 0, s, -D, 0, 0, 0, 1];
    const seg = new EditableSegmentation(device, dims, { ijkToRAS });
    const lab = new Uint8Array(D * D * D);
    const c = D / 2, r = D * 0.35;
    for (let z = 0; z < D; z++) for (let y = 0; y < D; y++) for (let x = 0; x < D; x++) {
      const dx = x - c, dy = y - c, dz = z - c;
      if (dx * dx + dy * dy + dz * dz <= r * r) lab[(z * D + y) * D + x] = 1;
    }
    const baker = new JfaSdfBaker(device, seg.masterTexture(), dims, ijkToRAS);
    const pal = new Float32Array(256 * 4);
    pal[4] = 1;
    pal[5] = 1;
    pal[6] = 1;
    pal[7] = 1;
    baker.setPalette(pal);
    const mode = new Float32Array(256 * 4);
    baker.setModePalette(mode);
    let refineMs = 8;
    try {
      device.pushErrorScope?.("validation");
      seg.loadLabelmap(lab);
      baker.bake();
      await device.queue.onSubmittedWorkDone();
      const N = 3, t0 = performance.now();
      for (let i = 0; i < N; i++) baker.refine();
      await device.queue.onSubmittedWorkDone();
      refineMs = (performance.now() - t0) / N;
      await device.popErrorScope?.();
    } catch {
    } finally {
      baker.destroy();
      seg.destroy();
    }
    const tier = refineMs < 3.5 ? "high" : refineMs < 14 ? "mid" : "low";
    return new _SegBudget(tier, refineMs);
  }
  /** A fixed mid-tier budget without probing (SSR/headless/opt-out). */
  static fixed(tier = "mid") {
    return new _SegBudget(tier, tier === "high" ? 2 : tier === "mid" ? 8 : 20);
  }
  /** SDF grid cap per axis for large volumes (SEGRoulette / microCT). */
  sdfMaxDim() {
    return this.tier === "high" ? 384 : this.tier === "mid" ? 256 : 128;
  }
  /** TOTAL SDF voxel budget — the memory ceiling for the isotropic resample (~64 B/voxel across the
   *  JFA seed + sdf/attr/scratch textures, so mid ≈ 256³ ≈ 1.1 GB). Thick-slice anisotropy is upsampled
   *  toward isotropic (no per-slice gaps), and this caps how far, so a weaker device coarsens gracefully
   *  instead of OOMing (the caller can then suggest remote rendering). NOT sdfMaxDim³ — high stays ~2 GB. */
  sdfMaxVoxels() {
    return this.tier === "high" ? 320 ** 3 : this.tier === "mid" ? 256 ** 3 : 128 ** 3;
  }
  /** Debounce before the settle-refine fires (ms). Fast → near-immediate (dynamic); slow → patient. */
  refineDelayMs() {
    return this.tier === "high" ? 40 : this.tier === "mid" ? 150 : 320;
  }
  /** High-end only: refine live during a stroke rather than only on settle. */
  refineDuringStroke() {
    return this.tier === "high";
  }
  /** Reserve the exact-EDT refinement tier (when built) for capable devices. */
  useEdt() {
    return this.tier !== "low";
  }
  summary() {
    return `${this.tier} (${this.refineMsAt64.toFixed(1)} ms/refine@64\xB3 \u2192 sdf\u2264${this.sdfMaxDim()}, refine@${this.refineDelayMs()}ms)`;
  }
};

// render/demos/crosshair.ts
function createCrosshair(visible = true) {
  const listeners = /* @__PURE__ */ new Set();
  const notify = () => {
    for (const cb of listeners) cb();
  };
  const st = {
    ras: null,
    visible,
    set(ras2) {
      this.ras = ras2;
      notify();
    },
    toggle(on) {
      this.visible = on ?? !this.visible;
      notify();
    },
    onChange(cb) {
      listeners.add(cb);
      return () => listeners.delete(cb);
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
function rasToScreen3D(cam, ras2, w, h2) {
  const vp = multiply(perspectiveZO(cam.viewAngle * Math.PI / 180, w / h2, 1, 1e5), lookAt(cam.position, cam.focalPoint, cam.viewUp));
  const cw = vp[3] * ras2[0] + vp[7] * ras2[1] + vp[11] * ras2[2] + vp[15];
  if (cw <= 0) return null;
  return {
    x: (vp[0] * ras2[0] + vp[4] * ras2[1] + vp[8] * ras2[2] + vp[12]) / cw * 0.5 + 0.5,
    y: 1 - ((vp[1] * ras2[0] + vp[5] * ras2[1] + vp[9] * ras2[2] + vp[13]) / cw * 0.5 + 0.5)
  };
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
  worldToDisplay(p, w, h2) {
    const { right, up } = this.basis();
    const dop = this.directionOfProjection;
    const rel = sub(p, this.position);
    const depth = dot(rel, dop);
    const halfH = Math.max(1e-6, depth) * Math.tan(this.viewAngle * Math.PI / 360);
    const aspect = w / h2;
    const ndcx = dot(rel, right) / (halfH * aspect);
    const ndcy = dot(rel, up) / halfH;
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
var sub2 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
var dot2 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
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
    const ro = near, rd = sub2(far, near);
    const n = sub2(camera.position, camera.focalPoint);
    const denom = dot2(rd, n);
    if (Math.abs(denom) < 1e-9) return [...planePt];
    const t = dot2(sub2(planePt, ro), n) / denom;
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
    const sub3 = new Uint8Array(cw * chh);
    for (let y = 0; y < chh; y++) for (let x = 0; x < cw; x++) sub3[y * cw + x] = alpha[(p.cy + y) * atlasW + (p.cx + x)];
    const sdf = sdfFromMask(sub3, cw, chh, spread);
    for (let y = 0; y < chh; y++) for (let x = 0; x < cw; x++) data[(p.cy + y) * atlasW + (p.cx + x)] = sdf[y * cw + x];
    const aw = Math.ceil(p.iw) + spread * 2, ah = Math.ceil(p.ih) + spread * 2;
    glyphs.set(p.ch, { advance: p.advance, ax: p.cx, ay: p.cy, aw: Math.min(aw, cw), ah: Math.min(ah, chh), offX: p.offX, offY: p.offY });
  }
  return { sizePx, spread, atlasW, atlasH, data, glyphs, ascent, descent, lineHeight: ascent + descent };
}

// render/label-layout.ts
var DEFAULTS = {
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
function seedCards(anchorsPx, sizes, standoff = DEFAULTS.standoff) {
  const GA = 2.399963229728653;
  return anchorsPx.map((a, i) => {
    const ang = i * GA;
    return { x: a.x + Math.cos(ang) * standoff, y: a.y + Math.sin(ang) * standoff, vx: 0, vy: 0, w: sizes[i].w, h: sizes[i].h };
  });
}
function layoutStep(cards, anchorsPx, viewport, dtSec, opts = {}) {
  const o = { ...DEFAULTS, ...opts };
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
  let slotRX = 0, slotRY = 0;
  if (o.boundary && n > 8) {
    const bnd = o.boundary, bcx = (bnd.minX + bnd.maxX) / 2, bcy = (bnd.minY + bnd.maxY) / 2;
    slotRX = (bnd.maxX - bnd.minX) / 2 + o.ringGap;
    slotRY = (bnd.maxY - bnd.minY) / 2 + o.ringGap;
    const P = 2 * (2 * slotRX + 2 * slotRY);
    const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => Math.atan2(anchorsPx[i].y - bcy, anchorsPx[i].x - bcx) - Math.atan2(anchorsPx[j].y - bcy, anchorsPx[j].x - bcx));
    const foot = order.map((idx) => Math.max(cards[idx].w, cards[idx].h) + o.gap);
    let total = 0;
    for (const f of foot) total += f;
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
        tx = bcx + rx + nx * halfDiag;
        ty = bcy + ry + ny * halfDiag;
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
      const cw = Math.ceil(headContentW + pad * 2), ch = Math.ceil(headBottom + pad);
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
      let y = headBottom + gap;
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
      return { spec, cw, ch, ew, eh: Math.max(eh, ch), mw, mh, miniHead, head, extra, expanded: false };
    });
    this.seeded = false;
  }
  size(c) {
    if (c.expanded) return { w: c.ew, h: c.eh };
    if (this.compact) return { w: c.mw, h: c.mh };
    return { w: c.cw, h: c.ch };
  }
  hitTest(px, py) {
    for (let i = this.cards.length - 1; i >= 0; i--) {
      if (!this.lastVisible[i]) continue;
      const b = this.bodies[i], c = this.cards[i], sz = this.size(c);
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
  cardCenter(index) {
    const b = this.bodies[index];
    return b ? { x: b.x, y: b.y } : null;
  }
  buttonCenter(index, part) {
    const b = this.bodies[index], c = this.cards[index];
    if (!b || !c) return null;
    const bt = c.extra.buttons.find((x) => x.part === part);
    if (!bt) return null;
    const sz = this.size(c);
    return { x: b.x - sz.w / 2 + bt.x + bt.w / 2, y: b.y - sz.h / 2 + bt.y + bt.h / 2 };
  }
  /** Run the force layout for one frame WITHOUT drawing (the CardField path renders via the ray-march).
   *  Updates card body positions + visibility. Returns true while still moving. */
  layout(camera, vp, dtSec, keepOuts, extra) {
    if (!this.cards.length) return false;
    const anchors = this.cards.map((c) => camera.worldToDisplay(c.spec.anchorRAS, vp.w, vp.h));
    this.lastVisible = anchors.map((a) => a.depth > 0);
    const anchorsPx = anchors.map((a) => ({ x: a.x, y: a.y }));
    const sizes = this.cards.map((c) => this.size(c));
    if (!this.seeded || this.bodies.length !== this.cards.length) {
      this.bodies = seedCards(anchorsPx, sizes);
      this.seeded = true;
    } else for (let i = 0; i < this.bodies.length; i++) {
      this.bodies[i].w = sizes[i].w;
      this.bodies[i].h = sizes[i].h;
    }
    layoutStep(this.bodies, anchorsPx, { w: vp.w, h: vp.h }, dtSec, { keepOuts, boundary: extra?.boundary, reserved: extra?.reserved, ringGap: extra?.ringGap });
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
    const sizes = this.cards.map((c) => this.size(c));
    if (!this.seeded || this.bodies.length !== this.cards.length) {
      this.bodies = seedCards(anchorsPx, sizes);
      this.seeded = true;
    } else for (let i = 0; i < this.bodies.length; i++) {
      this.bodies[i].w = sizes[i].w;
      this.bodies[i].h = sizes[i].h;
    }
    const _t0 = performance.now();
    const active = [];
    for (let i = 0; i < this.cards.length; i++) if (this.lastVisible[i]) active.push(i);
    const ab = active.map((i) => this.bodies[i]), aa = active.map((i) => anchorsPx[i]);
    const ako = keepOuts ? active.map((i) => keepOuts[i]) : void 0;
    layoutStep(ab, aa, { w: vp.w, h: vp.h }, dtSec, { keepOuts: ako, boundary: extra?.boundary, reserved: extra?.reserved, ringGap: extra?.ringGap });
    this.perf.layoutMs = performance.now() - _t0;
    let ms = 0;
    for (const b of ab) ms = Math.max(ms, Math.hypot(b.vx, b.vy));
    this.maxSpeed = ms;
    const _t1 = performance.now();
    const shape = [], text = [];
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
      const c = this.cards[i], b = this.bodies[i], a = anchorsPx[i], sz = this.size(c);
      const hw = sz.w / 2, hh = sz.h / 2, ox = b.x - hw, oy = b.y - hh;
      const edge = boxEdgeToward(b.x, b.y, hw, hh, a.x, a.y);
      line(edge.x, edge.y, a.x, a.y, this.st.leaderPx * this.dpr, this.st.leaderRGBA);
      if (this.compact && !c.expanded) {
        rect(b.x, b.y, hw, hh, this.st.radiusPx * this.dpr, this.st.borderPx * this.dpr, this.st.glassRGBA, this.st.borderRGBA);
        if (c.miniHead.swatch) {
          const w2 = c.miniHead.swatch;
          rect(ox + w2.x + w2.w / 2, oy + w2.y + w2.h / 2, w2.w / 2, w2.h / 2, 2 * this.dpr, 1.25 * this.dpr, w2.color, BLACK);
        }
        glyphs(c.miniHead.runs, ox, oy);
        continue;
      }
      rect(b.x, b.y, hw, hh, this.st.radiusPx * this.dpr, this.st.borderPx * this.dpr, this.st.glassRGBA, this.st.borderRGBA);
      if (c.head.swatch) {
        const w2 = c.head.swatch;
        rect(ox + w2.x + w2.w / 2, oy + w2.y + w2.h / 2, w2.w / 2, w2.h / 2, 2 * this.dpr, 1.5 * this.dpr, w2.color, BLACK);
      }
      glyphs(c.head.runs, ox, oy);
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
    const enc = this.dev.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "load", storeOp: "store" }] });
    if (shapeArr.length) {
      pass.setPipeline(this.shapePipe);
      pass.setBindGroup(0, this.shapeBind);
      pass.setVertexBuffer(0, this.shapeBuf);
      pass.draw(shapeArr.length / 18);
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
    if (buf && (tag === "shape" ? this.shapeCap : this.textCap) >= need) return buf;
    buf?.destroy();
    const nb = this.dev.createBuffer({ size: need, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    if (tag === "shape") this.shapeCap = need;
    else this.textCap = need;
    return nb;
  }
  /** Current card size (device px) for the given index. */
  cardSize(index) {
    const c = this.cards[index];
    return c ? this.size(c) : null;
  }
  /** Bake ONE card's INK (border + swatch + buttons + text; NO glass fill) into an RGBA texture in
   *  card-local coordinates, for use as a CardField's front-face content. Glass transparent (a=0). */
  bakeCard(index, ss = 2) {
    const c = this.cards[index];
    if (!c) return null;
    const sz = this.size(c), w = Math.max(2, Math.ceil(sz.w * ss)), h2 = Math.max(2, Math.ceil(sz.h * ss));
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
  const norm2 = (t) => (t ?? "").trim().toLowerCase();
  const parts = [];
  if (term.type?.meaning && norm2(term.type.meaning) !== norm2(name)) parts.push(term.type.meaning);
  if (term.region?.meaning && norm2(term.region.meaning) !== norm2(name) && norm2(term.region.meaning) !== norm2(term.type?.meaning)) parts.push(term.region.meaning);
  if (!parts.length && term.type) parts.push(`${term.type.scheme} ${term.type.value}`.trim());
  return parts.length ? parts.join(" \xB7 ") : void 0;
}
function build(ct, seg, segments, maxCards) {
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
    specs.push({ anchorRAS: c, id: s.num, title: s.name, subtitle: bodyText(term[s.num], s.name), swatch: s.color, stat: { voxels: e.n, volumeCc: e.n * voxMm3 / 1e3, hu } });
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
      const r = build(ct, seg, segments, cap);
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
      const shown = sv ? geom.map((_, i) => {
        const id = overlay.spec(i)?.id;
        return id == null ? true : sv(id);
      }) : void 0;
      const extra = Number.isFinite(minX) ? { boundary: { minX: Math.max(minX, 0), minY: Math.max(minY, 0), maxX: Math.min(maxX, w), maxY: Math.min(maxY, h2) }, reserved, shown, ringGap: 22 * dpr } : { reserved, shown };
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
    }
  };
}

// render/progress.ts
function subProgress(fn, lo, hi, prefix = "") {
  if (!fn) return void 0;
  return (p) => fn({
    msg: prefix + p.msg,
    frac: p.frac === void 0 ? void 0 : lo + (hi - lo) * Math.max(0, Math.min(1, p.frac))
  });
}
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

// logic/window-level.ts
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
function distance(a, b) {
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
    const d = distance(low, n.toLowerCase());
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

// api/sl.ts
var ORIENTS = ["axial", "coronal", "sagittal"];
var KINDS = ["axial", "coronal", "sagittal", "3d"];
var TOOLS = ["scroll", "windowLevel", "zoom", "pan"];
var EVENTS = ["load", "progress", "change", "scene"];
var AXIS = { axial: 2, coronal: 1, sagittal: 0 };
var LABEL = {
  axial: ["AXIAL", "#f05a5a"],
  coronal: ["CORONAL", "#5ad07a"],
  sagittal: ["SAGITTAL", "#e8c85a"],
  "3d": ["3D", "#9fe9ff"]
};
var DEFAULT_MANIFEST = "https://pieper.github.io/live/legacy/segroulette.json";
var clamp01 = (x) => Math.max(0, Math.min(1, x));
var CSS2 = `
.sl-view { position: relative; min-width: 0; min-height: 0; overflow: hidden; background: #000; }
.sl-view > canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; }
.sl-view > canvas.sl-overlay { pointer-events: none; }
.sl-view > .sl-label { position: absolute; top: 6px; left: 8px; font: 700 11px system-ui, sans-serif; letter-spacing: .3px; pointer-events: none; opacity: .9; }
.sl-has-max > .sl-view:not(.sl-max) { display: none !important; }
.sl-has-max > .sl-view.sl-max { grid-area: 1 / 1 / -1 / -1 !important; }
`;
function createSl() {
  let gpu = null;
  let srgb = "bgra8unorm-srgb";
  let preferred = "bgra8unorm";
  let budget = null;
  let rs = null;
  let data = null;
  let origin = null;
  let info = {};
  let range = [0, 1];
  let sliceIx = null;
  const off = { axial: 0.5, coronal: 0.5, sagittal: 0.5 };
  const camera = framedCamera([0, 0, 0], 100);
  const xhair = createCrosshair(true);
  const views = [];
  let a3d = null;
  let cards = null;
  let cardsOn = false, cardTime = 0;
  let tool = "scroll";
  let fill = 0.5, outline = false, wlPresetVr = null;
  let segHandles = [];
  let manifest = null;
  let loadSeq = 0;
  const listeners = /* @__PURE__ */ new Map();
  const emit = (event, detail) => {
    for (const fn of listeners.get(event) ?? []) {
      try {
        fn(detail);
      } catch (e) {
        console.error(`sl: a "${event}" listener threw`, e);
      }
    }
  };
  let applyingRemote = false;
  const changed = (what) => emit("change", { what, remote: applyingRemote });
  const view3d = () => views.find((v) => v.kind === "3d");
  const drawSlice = (v) => {
    if (!rs || !v.ctx || !v.canvas.width || v.kind === "3d") return;
    rs.slice.setPlane(v.kind, off[v.kind]);
    rs.slice.renderToView(v.ctx.getCurrentTexture().createView({ format: srgb }), v.canvas.width, v.canvas.height);
  };
  const drawOverlays = () => {
    for (const v of views) {
      const w = v.canvas.clientWidth, h2 = v.canvas.clientHeight;
      if (!w || !h2) continue;
      const c = v.overlay, g = c.getContext("2d");
      if (c.width !== v.canvas.width || c.height !== v.canvas.height) {
        c.width = v.canvas.width;
        c.height = v.canvas.height;
      }
      g.setTransform(c.width / w, 0, 0, c.height / h2, 0, 0);
      g.clearRect(0, 0, w, h2);
      if (!rs || !xhair.visible || !xhair.ras) continue;
      const p = toScreen(v, xhair.ras);
      if (p && p.x >= 0 && p.x <= w && p.y >= 0 && p.y <= h2) drawCross(g, p.x, p.y);
    }
  };
  const draw3d = () => a3d?.draw();
  const drawSlices = () => {
    for (const v of views) drawSlice(v);
    drawOverlays();
  };
  const drawAll = () => {
    drawSlices();
    draw3d();
  };
  const toScreen = (v, p) => {
    const w = v.canvas.clientWidth, h2 = v.canvas.clientHeight;
    if (!rs || !w || !h2) return null;
    if (v.kind === "3d") {
      const s2 = rasToScreen3D(camera, p, w, h2);
      return s2 ? { x: s2.x * w, y: s2.y * h2 } : null;
    }
    const s = rs.slice.rasToView(v.kind, off[v.kind], p, w / h2);
    return { x: s.u * w, y: s.v * h2 };
  };
  const resize = (v) => {
    const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
    const w = Math.floor(v.canvas.clientWidth * dpr), h2 = Math.floor(v.canvas.clientHeight * dpr);
    if (v.canvas.width === w && v.canvas.height === h2) return;
    v.canvas.width = w;
    v.canvas.height = h2;
    if (v.kind === "3d") draw3d();
    else drawSlice(v);
    drawOverlays();
  };
  const focus = () => {
    if (!rs) return [0, 0, 0];
    const p = [0, 0, 0];
    for (const o of ORIENTS) {
      const a = AXIS[o];
      p[a] = rs.rasLo[a] + off[o] * (rs.rasHi[a] - rs.rasLo[a]);
    }
    return p;
  };
  const setFocus = (p) => {
    if (!rs) return;
    for (const o of ORIENTS) {
      const a = AXIS[o];
      off[o] = clamp01((p[a] - rs.rasLo[a]) / (rs.rasHi[a] - rs.rasLo[a]));
    }
    drawAll();
  };
  const frame = () => {
    if (!rs) return;
    for (const o of ORIENTS) off[o] = slicerDefaultOffset01(o, rs.dims, rs.ijkToRAS, rs.rasLo, rs.rasHi);
    const f = framedCamera(rs.center, rs.radius);
    camera.position = f.position;
    camera.focalPoint = f.focalPoint;
    camera.viewUp = f.viewUp;
    camera.viewAngle = f.viewAngle;
  };
  const gpuReady = (async () => {
    const nav = navigator;
    if (!nav.gpu) throw new SlError("WebGPU is not available in this browser. Chrome or Edge 113+, or Safari 18+, will work.");
    gpu = await initDevice();
    preferred = nav.gpu.getPreferredCanvasFormat();
    srgb = preferred + "-srgb";
    budget = await SegBudget.probe(gpu.device);
    for (const v of views) configure(v);
  })();
  gpuReady.catch(() => {
  });
  function configure(v) {
    if (!gpu || v.ctx) return;
    v.ctx = v.canvas.getContext("webgpu");
    v.ctx.configure({ device: gpu.device, format: preferred, viewFormats: [srgb], alphaMode: "opaque" });
    if (v.kind === "3d") setup3d(v);
    resize(v);
  }
  const setup3d = (v) => {
    const g = gpu;
    const cv = v.canvas;
    a3d = mountAdaptive3d({
      scene: () => rs?.scene ?? null,
      view: () => v.ctx.getCurrentTexture().createView({ format: srgb }),
      size: () => ({ w: cv.width, h: cv.height }),
      setCamera: (sc, w, h2) => sc.setCamera(camera.position, camera.focalPoint, camera.viewUp, camera.viewAngle, w, h2),
      gpu: g,
      onFrame: () => {
        drawOverlays();
        const now = performance.now(), dt = (now - cardTime) / 1e3;
        cardTime = now;
        if (!cards || !cardsOn) return;
        const dpr = Math.min(2, globalThis.devicePixelRatio || 1);
        if (cards.draw(v.ctx.getCurrentTexture().createView({ format: srgb }), cv.width, cv.height, dpr, dt)) draw3d();
      }
    });
    if (v.opts.segmentLabels) {
      cardsOn = true;
      const font = buildFontAtlas({ sizePx: 44, spread: 6, fontFamily: 'Helvetica, "Helvetica Neue", Arial, sans-serif' });
      cards = mountSegmentCards(g, srgb, font, cv, camera, {
        apply: (id, action) => {
          if (action === "reset") segmentation.showAll();
          else if (action === "hide") segmentation.segment(id).visible = false;
          else segmentation.isolate(id, 0.4);
        },
        redraw: draw3d,
        maxCards: 12,
        // Keep cards off the view's corner label (device pixels, relative to the canvas).
        reserved: () => {
          const lab = v.el.querySelector(".sl-label"), cr = cv.getBoundingClientRect();
          if (!lab || !cr.width) return [];
          const r = lab.getBoundingClientRect(), k = cv.width / cr.width, pad = 6;
          return [{ x: (r.left - cr.left) * k - pad, y: (r.top - cr.top) * k - pad, w: r.width * k + 2 * pad, h: r.height * k + 2 * pad }];
        },
        segVisible: (id) => rs?.isSegmentVisible(id) ?? true
      });
    }
    let box0 = null;
    attachWidgetControls(cv, camera, {
      getHandles: () => rs && rs.roiVisible() ? rs.roi.handleList().map((h2) => ({ id: h2.id, world: h2.world, data: h2.data, cursor: h2.cursor })) : [],
      getSize: () => ({ w: cv.width, h: cv.height }),
      onDragStart: () => {
        box0 = rs.roi.snapshot();
      },
      onDrag: (h2, world) => {
        if (!rs || !box0) return;
        rs.roi.applyDrag(h2.data, box0, [world[0] - h2.world[0], world[1] - h2.world[1], world[2] - h2.world[2]]);
        rs.reclip();
        draw3d();
      },
      onHover: (h2) => {
        rs?.roi.setHover(h2 ? h2.id : null);
        rs?.scene.syncUniforms();
        draw3d();
      },
      onChange: draw3d
    });
    attachCameraControls(cv, camera, { onChange: () => {
      draw3d();
      changed("camera");
    }, enabled: () => !!rs });
    attachDoubleClick(cv, () => {
      v.handle.maximized = !v.handle.maximized;
    });
    let busy = false, queued = null;
    const pick = async (u, w) => {
      if (!rs) return;
      busy = true;
      const p = await rs.scene.pick(u, w);
      busy = false;
      if (p) {
        xhair.set(p);
        setFocus(p);
        changed("focus");
      }
      if (queued) {
        const q = queued;
        queued = null;
        pick(q[0], q[1]);
      }
    };
    cv.addEventListener("pointermove", (e) => {
      if (!e.shiftKey || e.buttons !== 0) return;
      const r = cv.getBoundingClientRect(), u = (e.clientX - r.left) / r.width, w = (e.clientY - r.top) / r.height;
      if (busy) queued = [u, w];
      else pick(u, w);
    });
  };
  const setupSlice = (v) => {
    const o = v.kind;
    v.controls = attachSliceControls(v.canvas, {
      orient: o,
      getSlice: () => rs.slice,
      step: (fwd) => {
        if (sliceIx) off[o] = sliceIx.wheel(o, off[o], fwd);
      },
      redraw: () => {
        for (const x of views) if (x.kind === o) drawSlice(x);
        drawOverlays();
      },
      hooks: {
        onDoubleClick: () => {
          v.handle.maximized = !v.handle.maximized;
          return true;
        },
        onScroll: () => {
          draw3d();
          changed("focus");
        }
      },
      leftMode: () => tool === "windowLevel" ? "wl" : tool,
      wl: {
        enabled: () => tool === "windowLevel",
        get: () => [rs.win, rs.lev],
        set: (w, l) => setWindowLevel(w, l),
        range: () => range,
        reset: () => {
          if (data) setWindowLevel(data.ct.win, data.ct.lev);
        }
      }
    });
    v.canvas.addEventListener("pointermove", (e) => {
      if (!rs || !e.shiftKey || e.buttons !== 0) return;
      const r = v.canvas.getBoundingClientRect();
      const p = rs.slice.viewToRas(o, off[o], (e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height, r.width / r.height);
      xhair.set(p);
      setFocus(p);
      changed("focus");
    });
  };
  const view = (el, kindArg, optsArg) => {
    if (!(el instanceof HTMLElement)) throw new SlError("sl.view(el, kind): el must be an element of the page, e.g. document.getElementById(...).");
    const kind = oneOf(kindArg, KINDS, "A view's kind");
    const opts = options(optsArg, ["label", "segmentLabels"], "sl.view options");
    if (views.some((v) => v.el === el)) throw new SlError("That element already holds a view.");
    if (kind === "3d" && view3d()) throw new SlError("This page already has a 3D view; only one is supported.");
    if (!document.getElementById("sl-style")) {
      const st = document.createElement("style");
      st.id = "sl-style";
      st.textContent = CSS2;
      document.head.prepend(st);
    }
    el.classList.add("sl-view");
    el.dataset.slView = kind;
    const canvas = el.appendChild(document.createElement("canvas"));
    const overlay = el.appendChild(document.createElement("canvas"));
    overlay.className = "sl-overlay";
    if (opts.label !== false) {
      const lab = el.appendChild(document.createElement("span"));
      lab.className = "sl-label";
      lab.textContent = opts.label ?? LABEL[kind][0];
      lab.style.color = LABEL[kind][1];
    }
    canvas.style.cursor = kind === "3d" ? "grab" : "ns-resize";
    canvas.style.pointerEvents = "none";
    const rec = { el, kind, canvas, overlay, ctx: null, opts, handle: null };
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
        if (!rs) throw nothingLoaded("view.toRAS");
        const w = canvas.clientWidth, h2 = canvas.clientHeight;
        return rs.slice.viewToRas(kind, off[kind], num(x, "x") / w, num(y, "y") / h2, w / h2);
      }
    }, "A view");
    views.push(rec);
    if (kind !== "3d") setupSlice(rec);
    new ResizeObserver(() => resize(rec)).observe(el);
    configure(rec);
    return rec.handle;
  };
  const nothingLoaded = (what) => new SlError(`${what} needs data: nothing is loaded yet. Use "await sl.load(...)" first.`);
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
  async function loadFrom(source, onProgress, carried) {
    if (!source || typeof source !== "object") throw new SlError("sl.load(source): source must be { idc: {...} }, { random: true } or { volume: {...} }.");
    const kinds = ["idc", "random", "volume"].filter((k) => k in source);
    if (kinds.length !== 1) {
      throw new SlError(`sl.load(source): source must have exactly one of "idc", "random" or "volume"; this one has ${kinds.length ? kinds.join(" and ") : "none (" + Object.keys(source).join(", ") + ")"}.`);
    }
    await gpuReady;
    const seq = ++loadSeq;
    const progress = (p) => {
      if (seq === loadSeq) {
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
    if (seq !== loadSeq) return;
    const n = res.seg ? res.seg.colors.filter(([id]) => id !== 0).length : 0;
    progress({ msg: n ? `building the 3D view \xB7 ${n} segment${n === 1 ? "" : "s"}\u2026` : "building the view\u2026", frac: 0.96 });
    await nextPaint();
    rs?.destroy();
    rs = buildSegrouletteScene(gpu, srgb, res.ct, res.seg, {
      sdfMaxDim: budget.sdfMaxDim(),
      sdfMaxVoxels: budget.sdfMaxVoxels(),
      refineDelayMs: budget.refineDelayMs(),
      onProgress: subProgress(progress, 0.97, 1, "3D surfaces: ")
    });
    data = { ct: res.ct, seg: res.seg };
    origin = from;
    info = meta;
    sliceIx = new SliceInteractor({ ijkToRAS: rs.ijkToRAS, rasLo: rs.rasLo, rasHi: rs.rasHi });
    range = sampleRange(res.ct.vol);
    fill = res.seg ? 0.5 : 0;
    outline = false;
    wlPresetVr = null;
    xhair.set(null);
    frame();
    segHandles = rs.segments.map((s) => makeSegment(s.num));
    cards?.setScene(res.ct, res.seg ?? null, rs.segments);
    for (const v of views) {
      v.canvas.style.pointerEvents = "";
      v.controls?.resetView();
    }
    drawAll();
    await Promise.race([rs.ready(), new Promise((r) => setTimeout(r, 2e4))]);
    if (seq !== loadSeq) return;
    drawAll();
    emit("progress", { msg: "", frac: 1, done: true });
    emit("load", { volume, segmentation });
    changed("load");
  }
  const sampleRange = (v) => {
    let lo = Infinity, hi = -Infinity;
    const stride = Math.max(1, Math.floor(v.length / 2e5));
    for (let i = 0; i < v.length; i += stride) {
      const x = v[i];
      if (x < lo) lo = x;
      if (x > hi) hi = x;
    }
    return [lo, hi];
  };
  const need = (what) => {
    if (!rs) throw nothingLoaded(what);
    return rs;
  };
  const setWindowLevel = (w, l) => {
    const s = need("Window/level");
    s.win = Math.max(1e-6, w);
    s.lev = l;
    s.slice.setWindowLevel(s.win, s.lev);
    s.setVolumeWindow(s.lev - s.win / 2, s.lev + s.win / 2);
    s.scene.syncUniforms();
    drawAll();
    changed("windowLevel");
  };
  const WL_NAMES = CT_WL_PRESETS.map((p) => p.name);
  const VR_NAMES = CT_VR_PRESETS.map((p) => p.name);
  const rendering = sealed({
    get opacity() {
      return need("sl.volume.rendering").volumeOpacity();
    },
    set opacity(o) {
      need("sl.volume.rendering").setVolumeOpacity(num(o, "rendering.opacity", 0, 1));
      draw3d();
      changed("rendering");
    },
    get preset() {
      return wlPresetVr;
    },
    set preset(name) {
      const s = need("sl.volume.rendering");
      if (name === null) s.setVolumePreset(null);
      else {
        const hit = VR_NAMES.find((n) => n.toLowerCase() === String(name).toLowerCase()) ?? oneOf(name, VR_NAMES, "rendering.preset");
        s.setVolumePreset(presetLUT(CT_VR_PRESETS.find((p) => p.name === hit)));
        name = hit;
      }
      wlPresetVr = name;
      draw3d();
      changed("rendering");
    },
    get shift() {
      return need("sl.volume.rendering").volumeShift();
    },
    set shift(x) {
      need("sl.volume.rendering").setVolumeShift(num(x, "rendering.shift"));
      draw3d();
      changed("rendering");
    },
    get crop() {
      return need("sl.volume.rendering").roiEnabled();
    },
    set crop(on) {
      need("sl.volume.rendering").setRoiEnabled(!!on);
      draw3d();
      changed("rendering");
    },
    get cropBox() {
      return need("sl.volume.rendering").roiVisible();
    },
    set cropBox(on) {
      need("sl.volume.rendering").setRoiVisible(!!on);
      draw3d();
      changed("rendering");
    }
  }, "sl.volume.rendering");
  const volume = sealed({
    get window() {
      return need("sl.volume").win;
    },
    set window(w) {
      setWindowLevel(num(w, "volume.window", 0), need("sl.volume").lev);
    },
    get level() {
      return need("sl.volume").lev;
    },
    set level(l) {
      setWindowLevel(need("sl.volume").win, num(l, "volume.level"));
    },
    applyPreset(name) {
      const low = String(name).toLowerCase();
      const hit = CT_WL_PRESETS.find((p) => p.name.toLowerCase() === low || p.name.toLowerCase() === "ct " + low);
      if (!hit) {
        oneOf(name, WL_NAMES, "A window/level preset");
        return;
      }
      setWindowLevel(hit.window, hit.level);
    },
    get range() {
      need("sl.volume");
      return [range[0], range[1]];
    },
    get dims() {
      return [...need("sl.volume").dims];
    },
    get modality() {
      need("sl.volume");
      return data?.ct.modality ?? "CT";
    },
    get bounds() {
      const s = need("sl.volume");
      return { min: [...s.rasLo], max: [...s.rasHi] };
    },
    get info() {
      need("sl.volume");
      return { ...info };
    },
    rendering
  }, "sl.volume");
  const makeSegment = (id) => {
    const s = () => need("A segment").segments.find((x) => x.num === id);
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
        return need("A segment").segmentOpacity(id);
      },
      set opacity(o) {
        need("A segment").setSegmentOpacity(id, num(o, "segment.opacity", 0, 1));
        drawAll();
        changed("segments");
      },
      get visible() {
        return need("A segment").isSegmentVisible(id);
      },
      set visible(on) {
        need("A segment").setSegmentOpacity(id, on ? 1 : 0);
        drawAll();
        changed("segments");
      }
    }, `Segment ${id}`);
  };
  const setOpacities = (entries) => {
    need("sl.segmentation").setSegmentOpacities(entries);
    drawAll();
    changed("segments");
  };
  const segmentation = sealed({
    get segments() {
      return segHandles;
    },
    get opacity() {
      return rs ? rs.segOpacity() : 1;
    },
    set opacity(o) {
      need("sl.segmentation").setSegOpacity(num(o, "segmentation.opacity", 0, 1));
      draw3d();
      changed("segments");
    },
    get fill() {
      return fill;
    },
    set fill(o) {
      fill = num(o, "segmentation.fill", 0, 1);
      need("sl.segmentation").slice.setOverlayOpacity(fill);
      drawSlices();
      changed("segments");
    },
    get outline() {
      return outline;
    },
    set outline(on) {
      outline = !!on;
      need("sl.segmentation").slice.setOverlayOutline(outline);
      drawSlices();
      changed("segments");
    },
    isolate(id, others = 0) {
      segmentation.segment(id);
      num(others, "isolate(id, others)", 0, 1);
      setOpacities(segHandles.map((s) => [s.id, s.id === id ? 1 : others]));
    },
    showAll() {
      setOpacities(segHandles.map((s) => [s.id, 1]));
    },
    segment(id) {
      const hit = segHandles.find((s) => s.id === id);
      if (!hit) throw new SlError(`There is no segment ${JSON.stringify(id)}. Segment ids: ${segHandles.map((s) => `${s.id} (${s.name})`).join(", ") || "none loaded"}.`);
      return hit;
    }
  }, "sl.segmentation");
  const cam = sealed({
    get position() {
      return [...camera.position];
    },
    set position(p) {
      camera.position = ras(p, "camera.position");
      draw3d();
      changed("camera");
    },
    get focalPoint() {
      return [...camera.focalPoint];
    },
    set focalPoint(p) {
      camera.focalPoint = ras(p, "camera.focalPoint");
      draw3d();
      changed("camera");
    },
    get viewUp() {
      return [...camera.viewUp];
    },
    set viewUp(p) {
      camera.viewUp = ras(p, "camera.viewUp");
      draw3d();
      changed("camera");
    },
    get viewAngle() {
      return camera.viewAngle;
    },
    set viewAngle(a) {
      camera.viewAngle = num(a, "camera.viewAngle", 1, 179);
      draw3d();
      changed("camera");
    }
  }, "sl.camera");
  const toJSON = () => {
    need("sl.scene.toJSON");
    return {
      format: "slicerlive-scene/0",
      source: origin,
      volume: {
        window: volume.window,
        level: volume.level,
        rendering: { opacity: rendering.opacity, preset: rendering.preset, shift: rendering.shift, crop: rendering.crop, cropBox: rendering.cropBox }
      },
      segmentation: {
        opacity: segmentation.opacity,
        fill,
        outline,
        segments: segHandles.map((s) => ({ id: s.id, name: s.name, color: s.color, opacity: s.opacity }))
      },
      focus: focus(),
      camera: { position: cam.position, focalPoint: cam.focalPoint, viewUp: cam.viewUp, viewAngle: cam.viewAngle }
    };
  };
  const checkDoc = (doc, what) => {
    if (!doc || doc.format !== "slicerlive-scene/0") throw new SlError(`${what}: not a scene document (its "format" must be "slicerlive-scene/0"). Make one with sl.scene.toJSON().`);
  };
  const apply = (doc) => {
    checkDoc(doc, "sl.scene.apply(doc)");
    const s = need("sl.scene.apply");
    const was = applyingRemote;
    try {
      const v = doc.volume, r = v?.rendering;
      if (v && (v.window !== s.win || v.level !== s.lev)) setWindowLevel(v.window, v.level);
      if (r) {
        if (r.preset !== rendering.preset) rendering.preset = r.preset;
        if (r.opacity !== rendering.opacity) rendering.opacity = r.opacity;
        if (r.shift !== rendering.shift) rendering.shift = r.shift;
        if (r.crop !== rendering.crop) rendering.crop = r.crop;
        if (r.cropBox !== rendering.cropBox) rendering.cropBox = r.cropBox;
      }
      const g = doc.segmentation;
      if (g && segHandles.length) {
        if (g.opacity !== segmentation.opacity) segmentation.opacity = g.opacity;
        if (g.fill !== fill) segmentation.fill = g.fill;
        if (g.outline !== outline) segmentation.outline = g.outline;
        const want = g.segments.filter((x) => segHandles.some((h2) => h2.id === x.id && h2.opacity !== x.opacity));
        if (want.length) setOpacities(want.map((x) => [x.id, x.opacity]));
      }
      if (doc.camera) {
        camera.position = [...doc.camera.position];
        camera.focalPoint = [...doc.camera.focalPoint];
        camera.viewUp = [...doc.camera.viewUp];
        camera.viewAngle = doc.camera.viewAngle;
      }
      if (doc.focus) setFocus(doc.focus);
      else drawAll();
    } finally {
      applyingRemote = was;
    }
  };
  let channel = null, channelName = null;
  let stateQueued = false;
  const sameImages = (doc) => !!rs && JSON.stringify(doc.source) === JSON.stringify(origin) && doc.segmentation.segments.length === segHandles.length;
  const share = (name = "slicerlive") => {
    if (channelName === name) return;
    channel?.close();
    channelName = String(name);
    channel = new BroadcastChannel("sl-scene:" + channelName);
    channel.onmessage = async (ev) => {
      const m = ev.data;
      try {
        if (m.type === "state") {
          if (!sameImages(m.doc)) return;
          applyingRemote = true;
          try {
            apply(m.doc);
          } finally {
            applyingRemote = false;
          }
        } else if (m.type === "scene") {
          applyingRemote = true;
          try {
            if (m.data) await loadFrom({ volume: m.data.ct, segmentation: m.data.seg }, void 0, { origin: m.doc.source, info: m.info ?? {} });
            else if (m.doc.source) await loadFrom(m.doc.source, void 0);
            apply(m.doc);
          } finally {
            applyingRemote = false;
          }
          emit("scene", { doc: m.doc });
        }
      } catch (e) {
        console.error("sl: could not take a shared scene", e);
      }
    };
  };
  listeners.set("change", /* @__PURE__ */ new Set([(d) => {
    if (!channel || d.remote || stateQueued || !rs) return;
    stateQueued = true;
    requestAnimationFrame(() => {
      stateQueued = false;
      if (channel && rs) channel.postMessage({ type: "state", doc: toJSON() });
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
      need("sl.scene.push");
      if (!channel) share();
      channel.postMessage({ type: "scene", doc: toJSON(), data, info });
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
      return !!rs;
    },
    get volume() {
      need("sl.volume");
      return volume;
    },
    get segmentation() {
      return segmentation;
    },
    get focus() {
      return focus();
    },
    set focus(p) {
      api.jumpTo(p);
    },
    jumpTo(p) {
      const q = ras(p, "sl.jumpTo(ras)");
      need("sl.jumpTo");
      xhair.set(q);
      setFocus(q);
      changed("focus");
    },
    get tool() {
      return tool;
    },
    set tool(t) {
      tool = oneOf(t, TOOLS, "sl.tool");
      changed("tool");
    },
    reset() {
      need("sl.reset");
      frame();
      xhair.set(null);
      for (const v of views) v.controls?.resetView();
      drawAll();
      changed("focus");
    },
    get camera() {
      return cam;
    },
    set camera(c) {
      const o = options(c, ["position", "focalPoint", "viewUp", "viewAngle"], "sl.camera");
      if (o.position) camera.position = ras(o.position, "camera.position");
      if (o.focalPoint) camera.focalPoint = ras(o.focalPoint, "camera.focalPoint");
      if (o.viewUp) camera.viewUp = ras(o.viewUp, "camera.viewUp");
      if (o.viewAngle !== void 0) camera.viewAngle = num(o.viewAngle, "camera.viewAngle", 1, 179);
      draw3d();
      changed("camera");
    },
    segmentList: (el) => mountSegmentList(api, el),
    windowLevel: (el, o) => mountWindowLevel(api, el, o),
    layers: (el) => mountLayers(api, el),
    progress: (el) => mountProgress(api, el),
    on(event, fn) {
      oneOf(event, EVENTS, "An event name");
      if (typeof fn !== "function") throw new SlError("sl.on(event, fn): fn must be a function.");
      if (!listeners.has(event)) listeners.set(event, /* @__PURE__ */ new Set());
      listeners.get(event).add(fn);
      return () => {
        listeners.get(event).delete(fn);
      };
    },
    scene,
    state() {
      if (!rs) return { loaded: false, views: views.map((v) => v.kind), tool };
      const doc = toJSON();
      return {
        loaded: true,
        views: views.map((v) => ({ kind: v.kind, maximized: v.handle.maximized, size: [v.canvas.clientWidth, v.canvas.clientHeight] })),
        tool,
        volume: { ...doc.volume, modality: volume.modality, dims: volume.dims, range: volume.range, bounds: volume.bounds, info },
        segmentation: doc.segmentation,
        focus: doc.focus,
        camera: doc.camera,
        source: doc.source,
        sharing: channelName
      };
    },
    presets: Object.freeze({ windowLevel: WL_NAMES, rendering: VR_NAMES }),
    get gpu() {
      return gpu;
    },
    lib: Object.freeze({
      get scene() {
        return rs;
      },
      // the live SegrouletteScene: SceneRenderer, SliceRenderer, ROI widget
      redraw: drawAll,
      ready: gpuReady,
      buildSegrouletteScene,
      framedCamera,
      SliceInteractor,
      CT_VR_PRESETS,
      CT_WL_PRESETS,
      presetLUT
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
