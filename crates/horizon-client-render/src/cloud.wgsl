// Dedicated minimal cloud shader: avoids entity.wgsl's lighting, overlay, glint,
// portal, and crumbling paths and uses 3 interpolants instead of 6+.
struct Globals {
    view_proj: mat4x4<f32>,
    fog_color: vec4<f32>,
    fog: vec4<f32>,
    sky_color: vec4<f32>,
    misc: vec4<f32>,
    inverse_view: mat4x4<f32>,
    sunrise: vec4<f32>,
    sun: vec4<f32>,
    // x: sky fog end, y: cloud fog end
    fog_ends: vec4<f32>,
    end_portal_sprites: array<vec4<f32>, 2>,
    time: vec4<f32>,
    crumbling_sprite: vec4<f32>,
    outline_params: vec4<f32>,
    dynamic_lights: array<vec4<f32>, 16>,
    colored_lights: array<vec4<f32>, 32>,
    colored_count: vec4<u32>,
    emissive_layers: array<vec4<u32>, 128>,
    emissive_count: vec4<u32>,
    sunrise_fan: array<vec4<f32>, 32>,
    filtering: vec4<f32>,
    hdr_light: vec4<f32>,
    hdr_settings: vec4<f32>,
    view_origin: vec4<f32>,
    world_view: vec4<f32>,
}
@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var atlas_sampler: sampler;

struct CloudInfo {
    offset: vec4<f32>,
    colors: array<vec4<f32>, 4>,
}
@group(1) @binding(0) var<uniform> cloud: CloudInfo;

struct Out {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) fog_distance: f32,
}

@vertex fn vs_cloud(
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(4) light: vec4<u32>,
) -> Out {
    let pos = position + cloud.offset.xyz;
    var out: Out;
    out.clip = globals.view_proj * vec4(pos, 1.0);
    out.uv = uv;
    out.color = cloud.colors[light.x];
    out.fog_distance = length(pos);
    return out;
}

fn linear_fog(d: f32, start: f32, end: f32) -> f32 {
    if d <= start { return 0.0; }
    if d >= end { return 1.0; }
    return (d - start) / (end - start);
}

@fragment fn fs_cloud(in: Out) -> @location(0) vec4<f32> {
    let color = textureSample(atlas, atlas_sampler, in.uv) * in.color;
    let faded = vec4(color.rgb, color.a * (1.0 - linear_fog(in.fog_distance, 0.0, globals.fog_ends.y)));
    if HDR_WRITE_LIGHT && globals.hdr_light.w != 0.0 {
        return vec4(hdr_written(faded.rgb, 1.0, globals.hdr_settings), faded.a);
    }
    return frame_stored(faded);
}
