// Turf, greens, sand and distant hills, all from world position.
#import bevy_pbr::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    mesh_view_bindings::view,
}

// Signed distances to [green, sand, fairway] edges: 0.5 is the edge, 1 unit is 8 m.
@group(#{MATERIAL_BIND_GROUP}) @binding(100) var surface_map: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var surface_sampler: sampler;

fn hash(p: vec2<f32>) -> f32 {
    var q = fract(vec3(p.xyx) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var s = 0.0;
    var a = 0.5;
    var q = p;
    for (var i = 0; i < 5; i++) {
        s += a * noise(q);
        q = q * 2.03 + vec2(17.1, 9.2);
        a *= 0.5;
    }
    return s;
}

// Fine relief used to tilt the normal.
fn relief(p: vec2<f32>, fine: f32) -> f32 {
    return 0.010 * noise(p * 9.0) + fine * (0.006 * noise(p * 43.0) + 0.004 * noise(p * 130.0));
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr = pbr_input_from_standard_material(in, is_front);
    let p = in.world_position.xz;
    let d = -p.y;
    let r = p.x;
    // The paved tee line is sunk into this opening.
    if abs(r) < 23.2 && d > -4.68 && d < 1.28 { discard; }
    let px = max(fwidth(d), fwidth(r));

    let uv = vec2((r + 80.0) / 160.0, (d + 20.0) / 360.0);
    var sd = vec3(-4.0);
    if all(uv > vec2(0.0)) && all(uv < vec2(1.0)) {
        sd = (textureSampleLevel(surface_map, surface_sampler, uv, 0.0).xyz - 0.5) * 8.0;
    }
    let soft = 0.05 + px;
    let ragged = 0.12 * (noise(p * 6.0) - 0.5);
    let green = smoothstep(-soft, soft, sd.x);
    let fringe = smoothstep(-soft, soft, sd.x + 1.1 + ragged);
    let sand = smoothstep(-soft, soft, sd.y + ragged * 0.6);
    let fairway = smoothstep(-soft * 2.0, soft * 2.0, sd.z + ragged * 2.0);

    let broad = fbm(p * 0.045);
    let patchy = fbm(p * 0.6 + 40.0);
    let fine_fade = 1.0 - smoothstep(0.004, 0.03, px);
    let blades = mix(0.5, noise(p * vec2(160.0, 90.0)), fine_fade);

    // Linear albedo of real turf: green reflects about twice the red.
    var rough_c = mix(vec3(0.050, 0.085, 0.020), vec3(0.085, 0.110, 0.034), patchy);
    rough_c = mix(rough_c, vec3(0.135, 0.120, 0.050), smoothstep(0.55, 0.8, broad) * 0.45);
    var fair_c = mix(vec3(0.055, 0.115, 0.022), vec3(0.078, 0.142, 0.032), patchy);
    // Mowing bands: blades lean away in one pass and towards the viewer in the next.
    let lane = sin(r * 3.14159 / 5.5);
    let cross_lane = sin(d * 3.14159 / 5.5);
    let aa = 1.0 - smoothstep(1.0, 4.0, px);
    let band = (smoothstep(-0.12, 0.12, lane) - 0.5) * aa;
    let band2 = (smoothstep(-0.12, 0.12, cross_lane) - 0.5) * aa;
    fair_c *= 1.0 + 0.20 * band + 0.07 * band2;
    var green_c = mix(vec3(0.070, 0.150, 0.034), vec3(0.085, 0.168, 0.042), patchy);
    let gband = (smoothstep(-0.2, 0.2, sin((r + d * 0.4) * 3.14159 / 1.6)) - 0.5) * (1.0 - smoothstep(0.3, 1.2, px));
    green_c *= 1.0 + 0.13 * gband;

    var c = mix(rough_c, fair_c, fairway);
    c = mix(c, fair_c * 1.08, fringe);
    c = mix(c, green_c, green);
    c *= mix(1.0, 0.55 + 0.9 * blades, 0.8 * (1.0 - 0.6 * green));
    let grain = mix(0.5, noise(p * 210.0), fine_fade);
    let sand_c = mix(vec3(0.50, 0.42, 0.29), vec3(0.62, 0.54, 0.39), 0.5 * patchy + 0.5 * grain);
    c = mix(c, sand_c, sand);
    // Dark lip of turf around the sand.
    let lip = smoothstep(-0.35, -0.02, sd.y) * (1.0 - sand);
    c *= 1.0 - 0.45 * lip;

    // Wooded hills far away.
    let far = smoothstep(150.0, 420.0, length(vec2(max(abs(r) - 72.0, 0.0), max(d - 335.0, 0.0) + max(-30.0 - d, 0.0))));
    let crowns = mix(0.55, fbm(p * 0.11), 1.0 - smoothstep(3.0, 25.0, px));
    let woods = mix(vec3(0.016, 0.034, 0.011), vec3(0.050, 0.075, 0.024), crowns);
    c = mix(c, woods, far * smoothstep(0.30, 0.45, broad + 0.1));

    let e = max(0.004, px);
    let fine = fine_fade * (1.0 - 0.7 * green);
    let h0 = relief(p, fine);
    let hx = relief(p + vec2(e, 0.0), fine) - h0;
    let hz = relief(p + vec2(0.0, e), fine) - h0;
    var slope = vec2(hx, hz) / e * (1.0 - smoothstep(0.02, 0.2, px)) * mix(0.9, 0.25, green);
    // Raked furrows in the sand and crowns on the hills.
    slope.y += sand * 0.35 * cos(d * 75.0 + 3.0 * noise(p * 1.5)) * fine_fade;
    let cr = far * 0.9 * (1.0 - smoothstep(3.0, 25.0, px));
    let k0 = fbm(p * 0.11);
    slope += cr * 4.0 * vec2(fbm((p + vec2(2.0, 0.0)) * 0.11) - k0, fbm((p + vec2(0.0, 2.0)) * 0.11) - k0);
    pbr.N = normalize(pbr.world_normal - vec3(slope.x, 0.0, slope.y));

    pbr.material.base_color = vec4(c, 1.0);
    pbr.material.perceptual_roughness = mix(0.92, 0.80, green);
    pbr.material.reflectance = vec3(0.25);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
