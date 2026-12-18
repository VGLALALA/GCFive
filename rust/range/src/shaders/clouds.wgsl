// Fair-weather clouds on a dome around the camera.
#import bevy_pbr::{forward_io::VertexOutput, mesh_view_bindings::{view, globals}}

// Direction to the sun and cloud cover; wind drift and daylight strength.
@group(#{MATERIAL_BIND_GROUP}) @binding(0) var<uniform> sun: vec4<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(1) var<uniform> drift: vec4<f32>;

fn hash(p: vec2<f32>) -> f32 {
    var q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}
fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}
fn density(p: vec2<f32>) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 7; i++) {
        s += a * noise(q);
        q = mat2x2(1.6, 1.2, -1.2, 1.6) * q + 11.3;
        a *= 0.52;
    }
    return smoothstep(1.0 - sun.w, 1.0 - sun.w + 0.32, s);
}

@fragment
fn fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let dir = normalize(in.world_position.xyz - view.world_position);
    if dir.y < 0.015 { discard; }
    // A flat layer 1400 m up, seen in perspective.
    let p = dir.xz / (dir.y + 0.06) * 1.1 + drift.xy * globals.time * 0.0004;
    let here = density(p);
    if here < 0.003 { discard; }
    // Less cloud towards the sun means a brighter edge.
    let toward = normalize(sun.xz + vec2(0.0001)) * 0.10;
    let shade = clamp(0.5 + 1.1 * (here - density(p + toward)), 0.0, 1.0);
    let glow = pow(max(dot(dir, sun.xyz), 0.0), 24.0);
    let warm = mix(vec3(1.0, 0.72, 0.50), vec3(1.0, 0.98, 0.95), smoothstep(0.05, 0.45, sun.y));
    let lit = warm * mix(0.55, 1.15, shade) + warm * glow * 0.6;
    let belly = mix(vec3(0.62, 0.68, 0.78), vec3(1.0), 1.0 - here * 0.55);
    let fade = smoothstep(0.015, 0.16, dir.y);
    return vec4(lit * belly * drift.w, here * 0.92 * fade);
}
