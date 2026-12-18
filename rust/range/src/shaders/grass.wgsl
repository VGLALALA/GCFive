// Single grass blades around the camera. Each vertex carries its blade's root position; the
// blade is shaped here from the turf type, the wind and the distance.
#import bevy_pbr::{
    mesh_functions,
    forward_io::{Vertex, VertexOutput, FragmentOutput},
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    view_transformations::position_world_to_clip,
    mesh_view_bindings::{view, globals},
}

@group(#{MATERIAL_BIND_GROUP}) @binding(100) var surface_map: texture_2d<f32>;
@group(#{MATERIAL_BIND_GROUP}) @binding(101) var surface_sampler: sampler;
// Wind velocity at blade height (x, z), reach of the blades, unused.
@group(#{MATERIAL_BIND_GROUP}) @binding(102) var<uniform> wind: vec4<f32>;

@vertex
fn vertex(v: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let m = mesh_functions::get_world_from_local(v.instance_index);
    let root = mesh_functions::mesh_position_local_to_world(m, vec4(v.position, 1.0)).xyz;
    let face = mesh_functions::mesh_normal_local_to_world(v.normal, v.instance_index);
    let d = -root.z;
    let r = root.x;
    let uv = vec2((r + 80.0) / 160.0, (d + 20.0) / 360.0);
    var sd = vec3(-4.0);
    if all(uv > vec2(0.0)) && all(uv < vec2(1.0)) {
        sd = (textureSampleLevel(surface_map, surface_sampler, uv, 0.0).xyz - 0.5) * 8.0;
    }
    let fairway = smoothstep(-0.15, 0.15, sd.z);
    let fringe = smoothstep(-0.1, 0.1, sd.x + 1.1);
    let green = smoothstep(-0.05, 0.05, sd.x);
    let sand = smoothstep(-0.10, 0.02, sd.y);
    var tall = mix(0.052, 0.019, fairway);
    tall = mix(tall, 0.012, fringe);
    tall = mix(tall, 0.0045, green);
    tall *= (1.0 - sand) * (0.65 + 0.7 * v.color.r);
    // Paving of the tee line and the banks beyond the level area carry no blades.
    tall *= step(1.35, d) * step(abs(r), 71.0) * step(d, 334.0);
    let dist = distance(view.world_position, root);
    let away = smoothstep(0.45 * wind.z, 0.97 * wind.z, dist);
    tall *= 1.0 - away;

    let t = v.uv.y;
    let side = normalize(vec3(-face.z, 0.0, face.x));
    let width = 0.0011 + dist * 0.00045;
    let gust = 0.6 + 0.4 * sin(globals.time * 1.7 + dot(root.xz, vec2(0.35, 0.22)));
    let flutter = sin(globals.time * 7.0 + root.x * 9.0 + root.z * 7.0 + v.color.g * 6.0);
    let lean = face.xz * (0.25 + 0.5 * v.color.b)
        + wind.xy * 0.09 * gust * (1.0 + 0.25 * flutter);
    var pos = root;
    pos += side * v.uv.x * width * (1.0 - t * 0.85) * smoothstep(0.0010, 0.0030, tall);
    pos += vec3(lean.x, 0.0, lean.y) * tall * t * t;
    pos.y += tall * t * (1.0 - 0.18 * dot(lean, lean));

    let dry = smoothstep(0.86, 0.97, v.color.g);
    // Average colour of the turf drawn by ground.wgsl, which the blades blend into.
    let turf = mix(vec3(0.070, 0.099, 0.028), vec3(0.067, 0.129, 0.027), fairway);
    var tip = turf * 1.55;
    tip = mix(tip, vec3(0.20, 0.17, 0.08), dry * (1.0 - 0.7 * fairway));
    let lane = (smoothstep(-0.12, 0.12, sin(r * 3.14159 / 5.5)) - 0.5) * fairway;
    tip = mix(tip * (0.75 + 0.5 * v.color.r), turf, away) * (1.0 + 0.2 * lane);
    let base = mix(turf * 0.45, turf, away);

    out.world_position = vec4(pos, 1.0);
    out.position = position_world_to_clip(pos);
    // Mostly upright normals, so that blades take the light of the turf they stand on.
    out.world_normal = normalize(vec3(0.0, 1.0, 0.0) + 0.45 * face + 0.25 * side * v.uv.x);
#ifdef VERTEX_UVS_A
    out.uv = v.uv;
#endif
#ifdef VERTEX_COLORS
    out.color = vec4(mix(base, tip, t), 1.0);
#endif
#ifdef VERTEX_OUTPUT_INSTANCE_INDEX
    out.instance_index = v.instance_index;
#endif
    return out;
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var v = in;
#ifdef VERTEX_COLORS
    // On slivers the colour is extrapolated beyond the blade and would turn black or negative.
    v.color = clamp(in.color, vec4(0.028, 0.040, 0.010, 1.0), vec4(0.4, 0.4, 0.2, 1.0));
#endif
    v.world_normal = normalize(vec3(in.world_normal.x, max(in.world_normal.y, 0.3), in.world_normal.z));
    var pbr = pbr_input_from_standard_material(v, true);
    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr);
    out.color = main_pass_post_lighting_processing(pbr, out.color);
    return out;
}
