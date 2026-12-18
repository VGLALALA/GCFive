"""Creates Content/Range: meshes from OBJ files and all materials.

UnrealEditor-Cmd GCFive.uproject -run=pythonscript -script="Tools/build_assets.py <obj folder> <Poly Haven folder>"
"""

import json
import sys

import unreal

OBJ = sys.argv[1]
ROOT = "/Game/Range"
ML = unreal.MaterialEditingLibrary
EA = unreal.EditorAssetLibrary
TOOLS = unreal.AssetToolsHelpers.get_asset_tools()
FLOAT3 = unreal.CustomMaterialOutputType.CMOT_FLOAT3
FLOAT1 = unreal.CustomMaterialOutputType.CMOT_FLOAT1

# Shared by ground and grass so that blades match the soil and turf below them.
# Positions in metres: x downrange, y right. kind weights: fairway, rough, green, wild.
COMMON = r"""
struct Turf
{
    float hash(float2 p) { p = frac(p * float2(0.1031, 0.1030)); p += dot(p, p.yx + 33.33); return frac((p.x + p.y) * p.x * 7.13 + p.y); }
    float noise(float2 p)
    {
        float2 i = floor(p), f = frac(p); f = f * f * (3 - 2 * f);
        i = i - 1024.0 * floor(i / 1024.0);
        return lerp(lerp(hash(i), hash(i + float2(1, 0)), f.x), lerp(hash(i + float2(0, 1)), hash(i + float2(1, 1)), f.x), f.y);
    }
    float fbm(float2 p) { return (noise(p) + 0.5 * noise(p * 2.03 + 17.3) + 0.25 * noise(p * 4.1 - 9.1) + 0.125 * noise(p * 8.3 + 4.7)) / 1.875; }
    float stripe(float x, float w) { return smoothstep(-0.12, 0.12, sin(x * 3.14159265 / w)); }
    float3 fairway(float2 p)
    {
        float3 c = float3(0.056, 0.092, 0.024);
        c *= lerp(0.84, 1.16, stripe(p.y + 0.15 * noise(p * 0.4), 5.5));
        c *= lerp(0.80, 1.20, fbm(p * 0.09));
        float dry = smoothstep(0.50, 0.90, fbm(p * 0.13 + 40));
        return lerp(c, float3(0.105, 0.115, 0.036), dry * 0.28);
    }
    float3 green(float2 p)
    {
        float3 c = float3(0.072, 0.120, 0.034);
        c *= lerp(0.91, 1.09, stripe(p.x * 0.77 + p.y * 0.64, 1.1));
        return c * lerp(0.90, 1.10, fbm(p * 0.35));
    }
    float3 rough(float2 p)
    {
        float3 c = float3(0.044, 0.070, 0.018) * lerp(0.70, 1.30, fbm(p * 0.17));
        return lerp(c, float3(0.090, 0.088, 0.030), smoothstep(0.45, 0.90, fbm(p * 0.19 + 11)) * 0.28);
    }
    float3 wild(float2 p)
    {
        float3 c = lerp(float3(0.040, 0.066, 0.014), float3(0.130, 0.112, 0.044), smoothstep(0.35, 0.70, fbm(p * 0.07 + 5)));
        return c * lerp(0.75, 1.25, fbm(p * 0.6));
    }
};
Turf T;
"""

GROUND = (
    COMMON
    + r"""
float2 p = WP.xy / 100.0;
float g = A.x, s = A.y, f = B.x, w = B.y;   // signed distances in m, positive inside
float ragged = (T.noise(p * 5.0) - 0.5) * 0.22 + (T.noise(p * 23.0) - 0.5) * 0.10;
float near = saturate(1 - Dist / 4500.0);
float3 c = lerp(T.rough(p), T.wild(p), smoothstep(-2.0, 2.5, w + ragged * 6));
c = lerp(c, T.fairway(p), smoothstep(-0.10, 0.10, f + ragged));
float collar = smoothstep(-1.1, -0.9, g + ragged * 0.3);
c = lerp(c, T.fairway(p) * 0.93, collar);
float onGreen = smoothstep(-0.04, 0.04, g + ragged * 0.15);
c = lerp(c, T.green(p), onGreen);
// Blades below pixel size still shade each other, so the lawn gets finer light and dark spots.
float fine = T.noise(p * 55.0) * 0.5 + T.noise(p * 140.0) * 0.5;
float3 turf = c;
c *= lerp(1.0, lerp(0.55, 1.35, fine), near * lerp(0.75, 0.35, onGreen));
// Where real blades stand, the ground itself is shaded thatch and soil.
float blades = smoothstep(-0.2, -0.5, s) * smoothstep(1.5, 0.5, w) * lerp(1.0, 0.45, onGreen);
c = lerp(c, lerp(float3(0.022, 0.034, 0.010), float3(0.046, 0.050, 0.019), fine), blades * 0.80);
// Far away soil and blades share a pixel, so the soil takes the mean shade of the lawn (see GRASS).
float merged = smoothstep(250.0, 1600.0, Dist) * smoothstep(-0.2, -0.5, s) * smoothstep(1.5, 0.5, w);
float low = lerp(1.0, 0.60, smoothstep(1500.0, 9000.0, Dist) * saturate(1.15 - abs(View.z) * 4.0));
c = lerp(c, turf * 1.25 * low, merged);
// Distant hills are wooded.
// Under the trees lies scanned leaf litter, two layers so that the tile does not show.
float second = smoothstep(0.35, 0.65, T.noise(p * 0.45 + 9));
float3 litter = lerp(WoodC, WoodC2, second);
float grey = dot(litter, float3(0.3, 0.6, 0.1));
litter = lerp(grey * float3(1.25, 0.95, 0.62), litter, 0.30) * 0.42 * lerp(0.7, 1.25, T.fbm(p * 0.22));
float under = smoothstep(7.0, 17.0, w + (T.fbm(p * 0.12) - 0.5) * 14.0) * lerp(0.95, 0.55, smoothstep(0.5, 0.75, T.fbm(p * 0.16 + 21)));
c = lerp(c, litter, under);
Rough = lerp(Rough, 0.9, under);
float wood = smoothstep(110.0, 420.0, w);
c = lerp(c, float3(0.021, 0.036, 0.014) * lerp(0.6, 1.45, T.fbm(p * 0.045)), wood * lerp(0.72, 1.0, smoothstep(0.35, 0.6, T.fbm(p * 0.006 + 3))));
Rough = lerp(0.92, 0.80, onGreen);

float sand = smoothstep(-0.03, 0.03, s + ragged * 0.35);
float rake = sin((p.x * 0.35 + p.y + 0.25 * T.fbm(p * 1.3)) * 105.0);
float grain = T.noise(p * 420.0);
// Scanned sand, brought to the pale colour of bunker sand.
float3 sc = float3(0.60, 0.50, 0.345) * lerp(0.86, 1.08, T.fbm(p * 1.1)) * lerp(float3(1, 1, 1), SandC / SandMean, 0.9);
sc *= lerp(1.0, lerp(0.90, 1.06, rake * 0.5 + 0.5) * lerp(0.86, 1.10, grain), near);
// Soil shows on the cut edge of the bunker.
sc = lerp(float3(0.11, 0.075, 0.042), sc, smoothstep(0.02, 0.28, s + ragged * 0.5));
c = lerp(c, sc, sand);
Rough = lerp(Rough, SandR, sand);

float e = 0.012;
float2 q = p * 30.0;
float2 slope = float2(T.noise(q + float2(e * 30, 0)) - T.noise(q - float2(e * 30, 0)), T.noise(q + float2(0, e * 30)) - T.noise(q - float2(0, e * 30)));
slope = lerp(slope * lerp(0.35, 0.12, onGreen), float2(0.35, 1.0) * cos((p.x * 0.35 + p.y + 0.25 * T.fbm(p * 1.3)) * 105.0) * 0.20, sand);
float3 woodN = lerp(WoodN, WoodN2, second);
float2 bump = lerp(float2(0, 0), woodN.xy, under * (1 - wood)) + SandN.xy * sand * 0.8;
N = normalize(float3(-slope * near * (1 - under) * (1 - merged) + bump, 1));
return c;
"""
)

GRASS = (
    COMMON
    + r"""
float2 p = WP.xy / 100.0;
float3 c = Kind < 0.5 ? T.fairway(p) : Kind < 1.5 ? T.rough(p) : Kind < 2.5 ? T.green(p) : T.wild(p);
// The scan gives the detail and its own green, the place on the range gives the shade.
// Kinds: 0 fairway, 1 rough, 2 green, 3 tall wild tufts, 4 low wild grass.
float v = saturate(Z / (Kind > 3.5 ? 7.0 : Kind > 2.5 ? 34.0 : Kind > 0.5 && Kind < 1.5 ? 7.0 : 2.4));
// A blade is 2 mm wide, so a few metres away it is thinner than a pixel. Differences between
// blades then only make noise, and every blade takes the mean of the lawn instead.
float detail = 1.0 - smoothstep(250.0, 1600.0, Dist);
v = lerp(0.60, v, detail);
c *= lerp(float3(1, 1, 1), Scan / Mean, 0.8 * detail) * lerp(0.50, 1.55, v) * lerp(1.0, lerp(0.8, 1.2, T.noise(p * 190.0)), detail);
// One common normal far away; both faces of a blade count as lit from above.
N = normalize(float3(0, 0, 1) + VN * (VN.z < 0 ? -1.0 : 1.0) * 0.6 * detail);
Rough = lerp(0.95, 0.72, detail);
Spec = 0.22 * detail;
// At a low angle far away only the lit tips are seen; real turf still shows its shaded depth.
c *= lerp(1.0, 0.60, smoothstep(1500.0, 9000.0, Dist) * saturate(1.15 - abs(View.z) * 4.0));
Sub = c * float3(1.10, 1.15, 0.50) * 0.7;
return c;
"""
)


def material(name, **props):
    path = f"{ROOT}/{name}"
    if EA.does_asset_exist(path):
        EA.delete_asset(path)
    m = TOOLS.create_asset(name, ROOT, unreal.Material, unreal.MaterialFactoryNew())
    for k, v in props.items():
        m.set_editor_property(k, v)
    return m


def node(m, cls, x=0, y=0, **props):
    n = ML.create_material_expression(m, cls, x, y)
    for k, v in props.items():
        n.set_editor_property(k, v)
    return n


def custom(m, code, inputs, outputs=(), kind=FLOAT3):
    n = node(m, unreal.MaterialExpressionCustom, -400, 0, code=code, output_type=kind)
    pins = []
    for k in inputs:
        i = unreal.CustomInput()
        i.set_editor_property("input_name", k)
        pins.append(i)
    n.set_editor_property("inputs", pins)
    outs = []
    for k, t in outputs:
        o = unreal.CustomOutput()
        o.set_editor_property("output_name", k)
        o.set_editor_property("output_type", t)
        outs.append(o)
    n.set_editor_property("additional_outputs", outs)
    for k, (src, pin) in inputs.items():
        assert ML.connect_material_expressions(src, pin, n, k), k
    return n


def link(src, pin, prop):
    assert ML.connect_material_property(src, pin, prop), (pin, prop)


def finish(m):
    ML.recompile_material(m)
    EA.save_loaded_asset(m)
    print("GCF material", m.get_name())


P = unreal.MaterialProperty
WORLD = unreal.MaterialExpressionWorldPosition


def texture(file, name, normal=False, linear=False):
    t = unreal.AssetImportTask()
    for k, v in dict(
        filename=file,
        destination_path=ROOT,
        destination_name=name,
        automated=True,
        replace_existing=True,
        save=False,
    ).items():
        t.set_editor_property(k, v)
    TOOLS.import_asset_tasks([t])
    x = EA.load_asset(f"{ROOT}/{name}")
    x.set_editor_property("virtual_texture_streaming", False)
    if normal or linear:
        x.set_editor_property("srgb", False)
        x.set_editor_property(
            "compression_settings",
            (
                unreal.TextureCompressionSettings.TC_NORMALMAP
                if normal
                else unreal.TextureCompressionSettings.TC_DEFAULT
            ),
        )
    EA.save_loaded_asset(x)
    return x


SCAN = json.load(open(f"{OBJ}/scan.json"))
PH = sys.argv[2]
GROUND_TEX = {
    (a, part): texture(
        f"{PH}/{a}/{part}.jpg",
        f"T_{a}_{part}",
        normal=part == "nor_dx",
        linear=part == "Rough",
    )
    for a in ("dense_sand", "forest_floor")
    for part in ("Diffuse", "nor_dx", "Rough")
}

m = material("M_Ground")
wp = node(m, WORLD, -900, 0)
uv1 = node(m, unreal.MaterialExpressionTextureCoordinate, -900, 150, coordinate_index=1)
uv2 = node(m, unreal.MaterialExpressionTextureCoordinate, -900, 300, coordinate_index=2)
dist = node(m, unreal.MaterialExpressionPixelDepth, -900, 450)


def ground_scan(asset, size, turn=0.0):
    """Colour, normal and roughness of a scan laid on the ground, size in metres."""
    at = custom(
        m,
        f"float2 p = WP.xy / {size * 100:.1f}; float a = {turn}; return float2(p.x * cos(a) - p.y * sin(a), p.x * sin(a) + p.y * cos(a));",
        {"WP": (wp, "")},
        kind=unreal.CustomMaterialOutputType.CMOT_FLOAT2,
    )
    out = []
    for part, sampler in (
        ("Diffuse", "COLOR"),
        ("nor_dx", "NORMAL"),
        ("Rough", "LINEAR_COLOR"),
    ):
        s = node(
            m,
            unreal.MaterialExpressionTextureSample,
            -700,
            600,
            texture=GROUND_TEX[asset, part],
        )
        s.set_editor_property(
            "sampler_type",
            getattr(unreal.MaterialSamplerType, "SAMPLERTYPE_" + sampler),
        )
        assert ML.connect_material_expressions(
            at, "", s, "UVs"
        ) or ML.connect_material_expressions(at, "", s, "Coordinates")
        out.append((s, "RGB" if part != "Rough" else "R"))
    return out


sand_c, sand_n, sand_r = ground_scan("dense_sand", 1.8)
wood_c, wood_n, _ = ground_scan("forest_floor", 2.14)
wood_c2, wood_n2, _ = ground_scan("forest_floor", 2.9, 0.9)
sand_mean = node(
    m,
    unreal.MaterialExpressionConstant3Vector,
    -900,
    900,
    constant=unreal.LinearColor(*SCAN["sand"], 1),
)
c = custom(
    m,
    GROUND,
    {
        "View": (node(m, unreal.MaterialExpressionCameraVectorWS, -900, 1000), ""),
        "WP": (wp, ""),
        "A": (uv1, ""),
        "B": (uv2, ""),
        "Dist": (dist, ""),
        "SandC": sand_c,
        "SandN": sand_n,
        "SandR": sand_r,
        "SandMean": (sand_mean, ""),
        "WoodC": wood_c,
        "WoodN": wood_n,
        "WoodC2": wood_c2,
        "WoodN2": wood_n2,
    },
    [("Rough", FLOAT1), ("N", FLOAT3)],
)
link(c, "", P.MP_BASE_COLOR)
link(c, "Rough", P.MP_ROUGHNESS)
link(c, "N", P.MP_NORMAL)
spec = node(m, unreal.MaterialExpressionConstant, -300, 500, r=0.18)
link(spec, "", P.MP_SPECULAR)
finish(m)


def grass(name, tex, mean, mask=None):
    """mask: None for solid blades, "black" for a scan on black, or an alpha texture."""
    props = dict(
        shading_model=unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE,
        two_sided=True,
        tangent_space_normal=False,
    )
    if mask:
        props["blend_mode"] = unreal.BlendMode.BLEND_MASKED
    m = material(name, **props)
    ML.set_material_usage(m, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    ML.set_material_usage(m, unreal.MaterialUsage.MATUSAGE_NANITE)
    wp = node(m, WORLD, -900, 0)
    kind = node(
        m, unreal.MaterialExpressionPerInstanceCustomData, -900, 300, data_index=0
    )
    up = node(
        m,
        unreal.MaterialExpressionComponentMask,
        -700,
        450,
        r=False,
        g=False,
        b=True,
        a=False,
    )
    local = node(m, unreal.MaterialExpressionLocalPosition, -900, 450)
    assert ML.connect_material_expressions(local, "", up, "")
    scan = node(m, unreal.MaterialExpressionTextureSample, -900, 600, texture=tex)
    avg = node(
        m,
        unreal.MaterialExpressionConstant3Vector,
        -900,
        850,
        constant=unreal.LinearColor(*mean, 1),
    )
    c = custom(
        m,
        GRASS,
        {
            "WP": (wp, ""),
            "Kind": (kind, ""),
            "Z": (up, ""),
            "Scan": (scan, "RGB"),
            "Mean": (avg, ""),
            "Dist": (node(m, unreal.MaterialExpressionPixelDepth, -900, 1000), ""),
            "View": (node(m, unreal.MaterialExpressionCameraVectorWS, -900, 1100), ""),
            "VN": (node(m, unreal.MaterialExpressionVertexNormalWS, -900, 1200), ""),
        },
        [("Sub", FLOAT3), ("N", FLOAT3), ("Rough", FLOAT1), ("Spec", FLOAT1)],
    )
    link(c, "", P.MP_BASE_COLOR)
    link(c, "Sub", P.MP_SUBSURFACE_COLOR)
    link(c, "N", P.MP_NORMAL)
    link(c, "Rough", P.MP_ROUGHNESS)
    link(c, "Spec", P.MP_SPECULAR)
    if mask == "black":
        o = custom(
            m,
            "return smoothstep(0.004, 0.02, max(C.r, C.g));",
            {"C": (scan, "RGB")},
            kind=FLOAT1,
        )
        link(o, "", P.MP_OPACITY_MASK)
    elif mask:
        o = node(m, unreal.MaterialExpressionTextureSample, -600, 900, texture=mask)
        o.set_editor_property(
            "sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR
        )
        link(o, "R", P.MP_OPACITY_MASK)
    finish(m)


alpha = texture(
    f"{PH}/grass_medium_01/textures/alpha_8bit.png", "T_MeadowAlpha", linear=True
)
grass("M_Grass", texture(f"{OBJ}/blade.png", "T_Blade"), SCAN["blade"])
grass(
    "M_GrassBermuda",
    texture(
        f"{PH}/grass_bermuda_01/textures/grass_bermuda_01_diff_4k.jpg", "T_Bermuda"
    ),
    SCAN["bermuda"],
    "black",
)
grass(
    "M_GrassMeadow",
    texture(f"{PH}/grass_medium_01/textures/grass_medium_01_diff_4k.jpg", "T_Meadow"),
    SCAN["meadow"],
    alpha,
)


def painted(name, color, rough, **props):
    m = material(name, **props)
    ML.set_material_usage(m, unreal.MaterialUsage.MATUSAGE_INSTANCED_STATIC_MESHES)
    ML.set_material_usage(m, unreal.MaterialUsage.MATUSAGE_NANITE)
    p = node(
        m,
        unreal.MaterialExpressionVectorParameter,
        -500,
        0,
        parameter_name="Color",
        default_value=unreal.LinearColor(*color, 1),
    )
    link(p, "", P.MP_BASE_COLOR)
    r = node(
        m,
        unreal.MaterialExpressionScalarParameter,
        -500,
        200,
        parameter_name="Roughness",
        default_value=rough,
    )
    link(r, "", P.MP_ROUGHNESS)
    return m


finish(painted("M_Paint", (0.8, 0.8, 0.8), 0.5))
finish(painted("M_Cloth", (0.7, 0.02, 0.02), 0.85, two_sided=True))

m = painted("M_Ball", (0.84, 0.84, 0.82), 0.22)
uv = node(m, unreal.MaterialExpressionTextureCoordinate, -900, 0)
col = node(
    m,
    unreal.MaterialExpressionVectorParameter,
    -900,
    150,
    parameter_name="Paint",
    default_value=unreal.LinearColor(0.84, 0.84, 0.82, 1),
)
mark = node(
    m,
    unreal.MaterialExpressionScalarParameter,
    -900,
    350,
    parameter_name="Mark",
    default_value=0.0,
)
c = custom(
    m,
    "float band = step(abs(UV.y - 0.5), 0.022) * step(0.12, frac(UV.x * 2.0)) ;\nreturn lerp(C, float3(0.01, 0.03, 0.22), band * Mark);",
    {"UV": (uv, ""), "C": (col, ""), "Mark": (mark, "")},
)
link(c, "", P.MP_BASE_COLOR)
finish(m)

m = material(
    "M_Trace",
    shading_model=unreal.MaterialShadingModel.MSM_UNLIT,
    two_sided=True,
    blend_mode=unreal.BlendMode.BLEND_TRANSLUCENT,
)
p = node(
    m,
    unreal.MaterialExpressionVectorParameter,
    -700,
    0,
    parameter_name="Color",
    default_value=unreal.LinearColor(1, 0.12, 0.02, 1),
)
g = node(
    m,
    unreal.MaterialExpressionScalarParameter,
    -700,
    200,
    parameter_name="Glow",
    default_value=12000.0,
)
uv = node(m, unreal.MaterialExpressionTextureCoordinate, -700, 350)
c = custom(
    m,
    "float a = 1 - abs(UV.y * 2 - 1);\nOpacity = smoothstep(0.0, 0.5, a) * lerp(0.35, 1.0, UV.x);\nreturn lerp(C, float3(1, 1, 1), smoothstep(0.65, 1.0, a) * 0.22) * Glow;",
    {"UV": (uv, ""), "C": (p, ""), "Glow": (g, "")},
    [("Opacity", FLOAT1)],
)
link(c, "", P.MP_EMISSIVE_COLOR)
link(c, "Opacity", P.MP_OPACITY)
finish(m)

MATERIAL = {
    **{f"{k}_{s}": "M_Grass" for k in ("turf", "rough") for s in (100, 50, 25)},
    "wild_tuft": "M_Grass",
    "near_turf": "M_GrassBermuda",
    "near_rough": "M_GrassMeadow",
    "golf_ball": "M_Ball",
    "flag": "M_Cloth",
}
for name, mat in MATERIAL.items():
    t = unreal.AssetImportTask()
    t.set_editor_property("filename", f"{OBJ}/{name}.obj")
    t.set_editor_property("destination_path", ROOT)
    t.set_editor_property("destination_name", name)
    t.set_editor_property("automated", True)
    t.set_editor_property("replace_existing", True)
    t.set_editor_property("save", False)
    TOOLS.import_asset_tasks([t])
    paths = [str(p) for p in t.get_editor_property("imported_object_paths")]
    mesh = next(
        (a for a in map(EA.load_asset, paths) if isinstance(a, unreal.StaticMesh)), None
    )
    assert mesh, (name, paths)
    s = mesh.get_editor_property("nanite_settings")
    s.enabled = name != "flag"
    if mat.startswith("M_Grass"):
        try:
            s.set_editor_property(
                "shape_preservation", unreal.NaniteShapePreservation.PRESERVE_AREA
            )
        except Exception as e:
            print("GCF no shape preservation:", e)
    mesh.set_editor_property("nanite_settings", s)
    mesh.set_material(0, EA.load_asset(f"{ROOT}/{mat}"))
    EA.save_loaded_asset(mesh)
    b = mesh.get_bounding_box()
    print(
        "GCF mesh",
        mesh.get_path_name(),
        b.min.to_tuple(),
        b.max.to_tuple(),
        mesh.get_num_triangles(0),
    )
