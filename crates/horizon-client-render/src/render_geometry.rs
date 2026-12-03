/// An entity, item and effect vertex (the entity pipelines), with a face
/// normal for `entity.wgsl`'s directional light.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
// exhaustive: the game builds it with a literal; mods only read it
pub struct Vertex {
    pub pos: [f32; 3],
    pub uv: [f32; 2],
    pub layer: u32,
    /// RGBA8: tint multiplied by directional shade and ambient occlusion.
    pub color: u32,
    /// Smooth light, 16x fixed point: sky in bits 0..8, block in bits 8..16.
    pub light: u32,
    /// RGBA8_SNORM face normal; w = -127 for two-sided lighting, 0 to keep baked/unlit colour,
    /// `CULL_BACK` to keep it and also drop back-facing pixels.
    pub normal: [i8; 4],
    /// The `GLINT_TEXTURING` atlas UV for a foil item quad; zero elsewhere.
    pub glint_uv: [f32; 2],
}

/// Compact 28-byte instance record for standard camera-facing billboard particles,
/// expanded into 4 quad vertices in `entity.wgsl`'s `vs_particle`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ParticleInstance {
    /// Camera-relative particle center.
    pub center: [f32; 3],
    /// Packed `u0 | (v0 << 16)` as 16-bit unorms.
    pub uv0: u32,
    /// Packed `u1 | (v1 << 16)` as 16-bit unorms.
    pub uv1: u32,
    /// RGBA8 unorm tint & alpha.
    pub color: u32,
    /// Bits 0..16: `size` as IEEE f16; bits 16..24: packed `(sky << 4) | block`;
    /// bits 24..32: HDR tier (`u8`).
    pub size_light_tier: u32,
}

impl ParticleInstance {
    #[inline]
    pub fn pack_uv(u: f32, v: f32) -> u32 {
        let u16_val = (u.clamp(0.0, 1.0) * 65535.0).round() as u32;
        let v16_val = (v.clamp(0.0, 1.0) * 65535.0).round() as u32;
        u16_val | (v16_val << 16)
    }

    #[inline]
    pub fn new(
        center: [f32; 3],
        uv: [f32; 4],
        color: u32,
        size: f32,
        light: u32,
        tier: u8,
    ) -> Self {
        let sky = ((light & 0xff) / 16).min(15);
        let block = (((light >> 8) & 0xff) / 16).min(15);
        let light_byte = (sky << 4) | block;
        let size_bits = u32::from(half::f16::from_f32(size).to_bits());
        Self {
            center,
            uv0: Self::pack_uv(uv[0], uv[1]),
            uv1: Self::pack_uv(uv[2], uv[3]),
            color,
            size_light_tier: size_bits | (light_byte << 16) | (u32::from(tier) << 24),
        }
    }
}
/// Where a run of `Frame::entities` begins, and what it is (slice 7): the run lasts until the
/// next span. Recorded only while a shader pack draws entities, so Horizon's own frames carry
/// none; Horizon itself still draws the whole list at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
// exhaustive: the game builds it with a literal; mods only read it
pub struct EntitySpan {
    /// The first vertex.
    pub start: u32,
    /// The render stage (5.4: `ENTITIES`, `BLOCK_ENTITIES`, `PARTICLES`, `DESTROY`), which picks
    /// the program.
    pub stage: u32,
    /// `entityId` for entities, `blockEntityId` for block entities (5.3), else 0.
    pub id: i32,
    /// An entity part that blends (a name tag, a shadow): `gbuffers_entities_translucent`.
    pub translucent: bool,
    /// Hidden from the camera (Horizon's entity culling, the player in first person): only the
    /// shadow pass draws it.
    pub hidden: bool,
    /// The local player (`shadowPlayer`).
    pub player: bool,
    /// A block entity whose block emits light (`shadowLightBlockEntities`).
    pub emissive: bool,
}
impl EntitySpan {
    /// Marks vertices `start..end` of `spans`' list (one entity) as hidden: the span covering
    /// `start` is split there, the spans inside are hidden, and the geometry after `end` goes
    /// on in the last span's kind. False when no span covers `start`.
    pub fn hide(spans: &mut Vec<EntitySpan>, start: usize, end: usize) -> bool {
        let Some(i) = spans.iter().rposition(|s| s.start as usize <= start) else {
            return false;
        };
        let after = spans[spans.len() - 1];
        if spans[i].start as usize != start {
            let split = EntitySpan {
                start: start as u32,
                ..spans[i]
            };
            spans.insert(i + 1, split);
        }
        for s in spans.iter_mut().skip(i) {
            if s.start as usize >= start {
                s.hidden = true;
            }
        }
        if end > start {
            spans.push(EntitySpan {
                start: end as u32,
                ..after
            });
        }
        true
    }
}
