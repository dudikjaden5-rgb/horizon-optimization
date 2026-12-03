//! Vanilla 26.3 MeshData.SortState / VertexSorting.byDistance.
//! Keep vertex order intact; only the quad indices change as the camera moves.

/// MeshData.decodeQuadCentroids uses the opposite corners, not all four vertices.
pub fn quad_center(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| (a[i] + b[i]) / 2.0)
}

#[derive(Default)]
pub struct Sorter {
    order: Vec<(u32, f32)>,
    indices: Vec<u32>,
}

impl Sorter {
    pub fn sort(&mut self, centers: &[[f32; 3]], camera: [f32; 3]) -> &[u32] {
        self.order.clear();
        self.order.extend(centers.iter().enumerate().map(|(i, c)| {
            let [x, y, z] = std::array::from_fn(|j| camera[j] - c[j]);
            (i as u32, x * x + y * y + z * z)
        }));
        // VertexSorting uses a stable merge sort, preserving mesh order for ties.
        self.order.sort_by(|a, b| b.1.total_cmp(&a.1));
        self.indices.clear();
        for &(quad, _) in &self.order {
            let v = quad * 4;
            self.indices.extend([v, v + 1, v + 2, v + 2, v + 3, v]);
        }
        &self.indices
    }
}

pub struct SortState {
    centers: Vec<[f32; 3]>,
    last: Option<([i32; 3], [i32; 3])>,
}

const NEAR_HYSTERESIS_DIST_SQ: f64 = 32.0 * 32.0;
const FAR_HYSTERESIS_DIST_SQ: f64 = 48.0 * 48.0;

fn section_dist_sq(camera: [f64; 3], origin: [i32; 3], half_extent: f64) -> f64 {
    let dx = camera[0] - (f64::from(origin[0]) + half_extent);
    let dy = camera[1] - (f64::from(origin[1]) + half_extent);
    let dz = camera[2] - (f64::from(origin[2]) + half_extent);
    dx * dx + dy * dy + dz * dz
}

fn max_block_delta(a: [i32; 3], b: [i32; 3]) -> i32 {
    (a[0] - b[0])
        .abs()
        .max((a[1] - b[1]).abs())
        .max((a[2] - b[2]).abs())
}

impl SortState {
    pub fn new(centers: Vec<[f32; 3]>) -> Self {
        Self {
            centers,
            last: None,
        }
    }

    pub fn is_sorted(&self) -> bool {
        self.last.is_some()
    }

    /// Sorted again when next drawn: a frame given up (#13624) dropped the last order's upload.
    pub fn forget(&mut self) {
        self.last = None;
    }

    /// Large tiles cannot use the section viewpoint shortcut: the camera may
    /// cross a quad's plane while remaining on the same side of the first 16³.
    pub fn update_lod<'a>(
        &mut self,
        camera: [f64; 3],
        origin: [i32; 3],
        sorter: &'a mut Sorter,
    ) -> Option<&'a [u32]> {
        let block = camera.map(|v| v.floor() as i32);
        if let Some((last, _)) = self.last {
            if last == block {
                return None;
            }
            let dist_sq = section_dist_sq(camera, origin, 32.0);
            if dist_sq > FAR_HYSTERESIS_DIST_SQ && max_block_delta(block, last) < 8 {
                return None;
            }
        }
        self.last = Some((block, [0; 3]));
        Some(sorter.sort(
            &self.centers,
            std::array::from_fn(|i| (camera[i] - f64::from(origin[i])) as f32),
        ))
    }

    /// TranslucencyPointOfView and ResortTransparencyTask: diagonal views keep
    /// their ordering until the point of view changes; aligned views also
    /// resort on crossing a block boundary. Sub-block movement needs no upload,
    /// and distant sections (past 32/48 blocks) apply 4/8-block camera hysteresis.
    pub fn update<'a>(
        &mut self,
        camera: [f64; 3],
        origin: [i32; 3],
        sorter: &'a mut Sorter,
    ) -> Option<&'a [u32]> {
        let block = camera.map(|v| v.floor() as i32);
        let pov = std::array::from_fn(|i| ((block[i] >> 4) - (origin[i] >> 4)).clamp(-1, 1));
        if let Some((last_block, last_pov)) = self.last
            && last_pov == pov
        {
            if last_block == block || !pov.contains(&0) {
                return None;
            }
            let dist_sq = section_dist_sq(camera, origin, 8.0);
            let hysteresis = if dist_sq > FAR_HYSTERESIS_DIST_SQ {
                8
            } else if dist_sq > NEAR_HYSTERESIS_DIST_SQ {
                4
            } else {
                0
            };
            if hysteresis > 0 && max_block_delta(block, last_block) < hysteresis {
                return None;
            }
        }
        self.last = Some((block, pov));
        Some(sorter.sort(
            &self.centers,
            std::array::from_fn(|i| (camera[i] - f64::from(origin[i])) as f32),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_distances_keep_mesh_order_and_triangle_winding() {
        let mut sorter = Sorter::default();
        assert_eq!(
            sorter.sort(
                &[[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
                [0.0; 3]
            ),
            &[8, 9, 10, 10, 11, 8, 0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4]
        );
        assert!(sorter.sort(&[], [0.0; 3]).is_empty());
    }

    #[test]
    fn movement_reverses_faces_without_moving_vertices() {
        let centers = [[0.5, 0.5, 0.0], [0.5, 0.5, 1.0]];
        let mut sorter = Sorter::default();
        assert_eq!(sorter.sort(&centers, [0.5, 0.5, -2.0])[0], 4);
        assert_eq!(sorter.sort(&centers, [0.5, 0.5, 3.0])[0], 0);
    }

    #[test]
    fn cached_viewpoint_handles_negative_and_large_coordinates() {
        let origin = [-30_000_000, -64, 30_000_000];
        let mut state = SortState::new(vec![[0.5; 3]]);
        let mut sorter = Sorter::default();
        let camera = [-29_999_999.5, -63.5, 30_000_000.5];
        assert!(state.update(camera, origin, &mut sorter).is_some());
        assert!(state.update(camera, origin, &mut sorter).is_none());
        assert!(
            state
                .update([-29_999_999.1, -63.1, 30_000_000.9], origin, &mut sorter)
                .is_none()
        );
        assert!(
            state
                .update([-29_999_998.9, -63.1, 30_000_000.9], origin, &mut sorter)
                .is_some()
        );
    }
    #[test]
    fn large_tiles_resort_inside_the_same_section_viewpoint() {
        let mut state = SortState::new(vec![[32.0, 0.0, 0.0], [96.0, 0.0, 0.0]]);
        let mut sorter = Sorter::default();
        assert_eq!(
            state
                .update_lod([48.0, 20.0, 20.0], [0; 3], &mut sorter)
                .unwrap()[0],
            4
        );
        assert!(
            state
                .update_lod([48.5, 20.0, 20.0], [0; 3], &mut sorter)
                .is_none()
        );
        // Both views have positive x/y/z signs relative to the first section,
        // so the section-sized shortcut would incorrectly keep the old order.
        assert_eq!(
            state
                .update_lod([80.0, 20.0, 20.0], [0; 3], &mut sorter)
                .unwrap()[0],
            0
        );
    }

    #[test]
    fn distance_hysteresis_skips_small_camera_moves_past_32_and_48_blocks() {
        let mut state = SortState::new(vec![[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]);
        let mut sorter = Sorter::default();
        // Initial sort at 40 blocks away (aligned on y=0, z=0 -> pov contains 0).
        assert!(state.update([48.5, 8.5, 8.5], [0, 0, 0], &mut sorter).is_some());
        // 2-block move (< 4 hysteresis) at ~40 blocks away should be skipped.
        assert!(state.update([50.5, 8.5, 8.5], [0, 0, 0], &mut sorter).is_none());
        // 4-block move (>= 4 hysteresis) at ~40 blocks away should resort.
        assert!(state.update([52.5, 8.5, 8.5], [0, 0, 0], &mut sorter).is_some());
        // Past 48 blocks: 6-block move (< 8 hysteresis) should be skipped.
        assert!(state.update([80.5, 8.5, 8.5], [0, 0, 0], &mut sorter).is_some());
        assert!(state.update([86.5, 8.5, 8.5], [0, 0, 0], &mut sorter).is_none());
        // 8-block move (>= 8 hysteresis) past 48 blocks should resort.
        assert!(state.update([88.5, 8.5, 8.5], [0, 0, 0], &mut sorter).is_some());
    }
}
