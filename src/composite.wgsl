// Placeholders filled in by render.rs per sample count: $COLOR, $SI_ARG, $SI, $SAMPLES.

struct Params {
    origin: vec2<i32>,
    srgb_target: u32,  // the framebuffer encodes sRGB itself: output linear values
    _pad: u32,
}

@group(0) @binding(0) var src: $COLOR;
@group(0) @binding(1) var<uniform> params: Params;

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    return vec4(vec2(f32(vi & 1u), f32(vi >> 1u)) * 4.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_copy(@builtin(position) pos: vec4<f32> $SI_ARG) -> @location(0) vec4<f32> {
    return textureLoad(src, vec2<i32>(pos.xy), $SI);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let texel = vec2<i32>(pos.xy) - params.origin;
    var sum = vec4(0.0);
    for (var s = 0; s < $SAMPLES; s++) {
        sum += textureLoad(src, texel, s);
    }
    var color = sum / f32($SAMPLES);
    if params.srgb_target != 0u && color.a > 0.0 {
        // Un-premultiply, decode sRGB, premultiply again.
        let c = color.rgb / color.a;
        let lin = select(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), c > vec3(0.04045));
        color = vec4(lin * color.a, color.a);
    }
    return color;
}
