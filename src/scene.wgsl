// Model and axes, one depth-peeling layer per draw. Placeholders filled in by render.rs per sample count:
// $DEPTH (depth texture type), $SI_ARG (fragment sample_index parameter or nothing), $SI (sample index or mip 0).
// Where depth textures can't be read (wgpu's GL backend), depth is also written bit-packed to an RGBA8 color target
// that the next layer reads instead: $Z_OUT declares that output, $Z_SET writes it, $Z_UNPACK decodes a load.

struct Scene {
    mvp: mat4x4<f32>,
    lab: array<vec4<f32>, 6>, // direction colors in Oklab (xyz), order +X +Y +Z -X -Y -Z
    light: vec3<f32>,
    shadow: f32,              // 0 = flat colors .. 1 = faces turned away from the light go fully black
    viewport: vec2<f32>,      // render target size in pixels
    alpha: f32,
    mesh: f32,                // half the wireframe edge width in target pixels; 0 = off
    axis: f32,                // half the axis width in target pixels
    fade_x: f32,              // opacity of each axis line; 0 = not drawn (scalars: a uniform f32 array needs
    fade_y: f32,              // 16-byte element stride)
    fade_z: f32,
}

@group(0) @binding(0) var<uniform> u: Scene;
@group(0) @binding(1) var prev: $DEPTH; // depth of the previous layer
// 0 for the first layer: nothing to peel against. Only .x is used; uniform buffers must be a multiple of 16 bytes on
// WebGL2 (no DownlevelFlags::BUFFER_BINDINGS_NOT_16_BYTE_ALIGNED), so the flag is padded to a vec4.
@group(0) @binding(2) var<uniform> peel: vec4<u32>;

// Set when the device can't disable depth clipping: the axes are then cut at the far plane instead of clamped.
override CLIP_FAR: bool = false;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) n: vec3<f32>,    // zero = unlit axis line
    @location(1) c: vec3<f32>,    // axis color (gamma-encoded sRGB)
    @location(2) bary: vec3<f32>, // barycentric coordinates for the wireframe
    @location(3) @interpolate(flat) fade: f32, // axis opacity (1 for the model)
    @location(4) t: f32,          // along an axis line: 0 at the origin .. 1 at its tip, fully transparent there
}

@vertex
fn vs_model(@builtin(vertex_index) vi: u32, @location(0) p: vec3<f32>, @location(1) n: vec3<f32>) -> VOut {
    var o: VOut;
    o.pos = u.mvp * vec4(p, 1.0);
    o.n = n;
    o.c = vec3(0.0);
    o.fade = 1.0;
    o.t = 0.0;
    // Triangles are unindexed, so the corner is the vertex index mod 3.
    o.bary = select(vec3(0.0), vec3(1.0), vec3(vi % 3u) == vec3(0u, 1u, 2u));
    return o;
}

// Clip the segment a -> b to the half-space where f(clip) = dot(plane, clip) >= 0. Each end carries its position t
// along the line, which moves with it (clip space is linear in world space, so the same mix applies).
fn clip_segment(a: ptr<function, vec4<f32>>, b: ptr<function, vec4<f32>>, ta: ptr<function, f32>, tb: ptr<function, f32>, plane: vec4<f32>) {
    let fa = dot(plane, *a);
    let fb = dot(plane, *b);
    if fa < 0.0 && fb >= 0.0 {
        let s = fa / (fa - fb);
        *a = mix(*a, *b, s);
        *ta = mix(*ta, *tb, s);
    } else if fb < 0.0 && fa >= 0.0 {
        let s = fb / (fb - fa);
        *b = mix(*b, *a, s);
        *tb = mix(*tb, *ta, s);
    }
}

// Axis lines as screen-space quads (WebGPU has no wide lines): one instance per half-axis (+X -X +Y -Y +Z -Z),
// 6 vertices (two triangles). Each runs from the origin (pa) to its tip (pb) and fades from the color to transparent.
// The segment is clipped to the near plane in clip space before projecting, so ends behind the eye don't flip.
@vertex
fn vs_axis(@builtin(vertex_index) vi: u32, @builtin(instance_index) half: u32, @location(0) pa: vec3<f32>, @location(1) pb: vec3<f32>, @location(2) color: vec3<f32>) -> VOut {
    var a = u.mvp * vec4(pa, 1.0);
    var b = u.mvp * vec4(pb, 1.0);
    var ta = 0.0;
    var tb = 1.0;
    clip_segment(&a, &b, &ta, &tb, vec4(0.0, 0.0, 1.0, 0.0)); // near: z >= 0
    if CLIP_FAR {
        clip_segment(&a, &b, &ta, &tb, vec4(0.0, 0.0, -1.0, 1.0)); // far: z <= w
    }
    var o: VOut;
    o.n = vec3(0.0);
    o.c = color;
    o.bary = vec3(1.0);
    let axis = half / 2u;
    o.fade = select(select(u.fade_z, u.fade_y, axis == 1u), u.fade_x, axis == 0u);
    // Entirely behind the near plane, or faded out (so it takes no peeling layer): degenerate, culled by clipping.
    if o.fade <= 0.0 || (dot(vec4(0.0, 0.0, 1.0, 0.0), a) < 0.0 && dot(vec4(0.0, 0.0, 1.0, 0.0), b) < 0.0) {
        o.pos = vec4(0.0, 0.0, -1.0, 1.0);
        return o;
    }
    let sa = a.xy / a.w * u.viewport;
    let sb = b.xy / b.w * u.viewport;
    let d = sb - sa;
    let dir = select(vec2(1.0, 0.0), normalize(d), dot(d, d) > 1e-12);
    let side = vec2(-dir.y, dir.x);
    // Corners: (end, side) = (a,-) (b,-) (b,+) (a,-) (b,+) (a,+).
    let corner = vi % 6u;
    let end_b = corner == 1u || corner == 2u || corner == 4u;
    let plus = corner == 2u || corner == 4u || corner == 5u;
    let c = select(a, b, end_b);
    o.t = select(ta, tb, end_b); // perspective-correct interpolation keeps t linear along the line in world space
    // Offset in NDC (2 / viewport per pixel), scaled by w so it survives the perspective divide.
    let offset = side * select(-1.0, 1.0, plus) * u.axis * 2.0 / u.viewport;
    o.pos = vec4(c.xy + offset * c.w, c.z, c.w);
    return o;
}

// Depth <-> RGBA8 (one byte of the f32's bits per channel), exact in both directions, so the peel compares the
// very value that was written.
fn pack_depth(z: f32) -> vec4<f32> {
    let b = vec4(bitcast<u32>(z)) >> vec4(0u, 8u, 16u, 24u);
    return vec4<f32>(b & vec4(255u)) / 255.0;
}

fn unpack_depth(c: vec4<f32>) -> f32 {
    let b = vec4<u32>(round(c * 255.0)) << vec4(0u, 8u, 16u, 24u);
    return bitcast<f32>(b.x | b.y | b.z | b.w);
}

struct FOut {
    @location(0) color: vec4<f32>,
    $Z_OUT
    @builtin(frag_depth) depth: f32,
}

// Model faces: blend the direction colors in Oklab by the squared normal components (they sum to 1), shade by
// scaling the Oklab color, then convert Oklab -> linear sRGB -> sRGB, premultiplied by alpha. Zero normal = unlit
// axis line, opaque unless fading out. Mesh: fragments within u.mesh pixels of a triangle edge (distance from the barycentric
// coordinates' screen-space gradient) blend to opaque white, antialiased.
// Peeling: discard everything at or in front of the previous layer's depth. The depth written is exactly the value
// compared (clamped, as depth clamping does to the stored value). With MSAA this runs per sample (sample_index is
// read), so every sample is peeled against its own depth.
@fragment
fn fs_scene(in: VOut $SI_ARG) -> FOut {
    let edge_px = in.bary / fwidth(in.bary); // before the discard: derivatives need uniform control flow
    let z = clamp(in.pos.z, 0.0, 1.0);
    let prev_z = $Z_UNPACK(textureLoad(prev, vec2<i32>(in.pos.xy), $SI));
    if peel.x != 0u && z <= prev_z {
        discard;
    }
    var out: FOut;
    out.depth = z;
    $Z_SET
    if all(in.n == vec3(0.0)) {
        let alpha = in.fade * (1.0 - in.t);
        out.color = vec4(in.c * alpha, alpha); // premultiplied, like the faces
        return out;
    }
    let n = normalize(in.n);
    let w = n * n;
    var lab = w.x * select(u.lab[3].xyz, u.lab[0].xyz, n.x > 0.0)
            + w.y * select(u.lab[4].xyz, u.lab[1].xyz, n.y > 0.0)
            + w.z * select(u.lab[5].xyz, u.lab[2].xyz, n.z > 0.0);
    lab *= mix(1.0, abs(dot(n, u.light)), u.shadow); // shadow = 0 shows the unshaded colors
    let lms = mat3x3(1.0, 1.0, 1.0, 0.3963377774, -0.1055613458, -0.0894841775, 0.2158037573, -0.0638541728, -1.2914855480) * lab;
    var rgb = mat3x3(4.0767416621, -1.2684380046, -0.0041960863, -3.3077115913, 2.6097574011, -0.7034186147, 0.2309699292, -0.3413193965, 1.7076147010) * (lms * lms * lms);
    rgb = clamp(rgb, vec3(0.0), vec3(1.0));
    let srgb = select(rgb * 12.92, 1.055 * pow(rgb, vec3(1.0 / 2.4)) - 0.055, rgb > vec3(0.0031308));
    out.color = vec4(srgb * u.alpha, u.alpha);
    if u.mesh > 0.0 {
        out.color = mix(out.color, vec4(1.0), clamp(u.mesh + 0.5 - min(edge_px.x, min(edge_px.y, edge_px.z)), 0.0, 1.0));
    }
    return out;
}
