use awpy::geometry::VisibilityMesh;

use crate::schema::SmokeCloud;

/// Standard CS2 horizontal FOV is 90 degrees (half-FOV = 45 degrees).
pub const DEFAULT_HALF_FOV_DEG: f32 = 45.0;
pub const STANDING_EYE_OFFSET_Z: f32 = 64.0;
pub const CROUCHED_EYE_OFFSET_Z: f32 = 46.0;
pub const CELL_PROBE_OFFSET_Z: f32 = 48.0;

#[inline]
pub fn eye_position(pos: [f32; 3], is_crouched: bool) -> [f32; 3] {
    let dz = if is_crouched {
        CROUCHED_EYE_OFFSET_Z
    } else {
        STANDING_EYE_OFFSET_Z
    };
    [pos[0], pos[1], pos[2] + dz]
}

/// Shortest signed angular difference in degrees wrapped to [-180, 180].
#[inline]
pub fn angle_diff_deg(a: f32, b: f32) -> f32 {
    let mut d = (a - b) % 360.0;
    if d > 180.0 {
        d -= 360.0;
    }
    if d < -180.0 {
        d += 360.0;
    }
    d
}

/// Check whether `target` lies within `half_fov_deg` of `observer_yaw_deg` in XY.
#[inline]
pub fn in_horizontal_fov(
    observer_pos: [f32; 3],
    observer_yaw_deg: f32,
    target_pos: [f32; 3],
    half_fov_deg: f32,
) -> bool {
    let dx = target_pos[0] - observer_pos[0];
    let dy = target_pos[1] - observer_pos[1];
    if dx * dx + dy * dy < 1e-4 {
        return true;
    }
    let bearing_deg = dy.atan2(dx).to_degrees();
    angle_diff_deg(bearing_deg, observer_yaw_deg).abs() <= half_fov_deg
}

/// Exact segment-sphere intersection test in 3D.
pub fn segment_intersects_sphere(a: [f32; 3], b: [f32; 3], center: [f32; 3], radius: f32) -> bool {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let ac = [center[0] - a[0], center[1] - a[1], center[2] - a[2]];
    let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if ab_len_sq < 1e-6 {
        let dist_sq = ac[0] * ac[0] + ac[1] * ac[1] + ac[2] * ac[2];
        return dist_sq <= radius * radius;
    }
    let t = ((ac[0] * ab[0] + ac[1] * ab[1] + ac[2] * ab[2]) / ab_len_sq).clamp(0.0, 1.0);
    let closest = [a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]];
    let dx = closest[0] - center[0];
    let dy = closest[1] - center[1];
    let dz = closest[2] - center[2];
    (dx * dx + dy * dy + dz * dz) <= radius * radius
}

#[inline]
pub fn is_blocked_by_smokes(a: [f32; 3], b: [f32; 3], smokes: &[SmokeCloud]) -> bool {
    smokes
        .iter()
        .any(|s| segment_intersects_sphere(a, b, s.center, s.radius))
}

#[derive(Debug, Clone, Copy)]
pub struct ObserverView {
    pub eye_pos: [f32; 3],
    pub yaw_deg: f32,
    pub is_blinded: bool,
}

/// Returns true if an un-blinded observer sees `target_pos` (checking both chest and head height)
/// within FOV and clear of map geometry & smoke clouds.
pub fn can_observer_see_player(
    obs: &ObserverView,
    target_pos: [f32; 3],
    target_crouched: bool,
    vis_mesh: Option<&VisibilityMesh>,
    smokes: &[SmokeCloud],
    half_fov_deg: f32,
) -> bool {
    if obs.is_blinded {
        return false;
    }
    if !in_horizontal_fov(obs.eye_pos, obs.yaw_deg, target_pos, half_fov_deg) {
        return false;
    }
    let head = eye_position(target_pos, target_crouched);
    let chest = [target_pos[0], target_pos[1], target_pos[2] + 38.0];
    for probe in [head, chest] {
        if is_blocked_by_smokes(obs.eye_pos, probe, smokes) {
            continue;
        }
        let clear = match vis_mesh {
            Some(mesh) => mesh.is_visible(obs.eye_pos, probe),
            None => true,
        };
        if clear {
            return true;
        }
    }
    false
}

/// Computes a boolean mask over discretized map cells indicating whether at least one
/// living, un-blinded friendly observer currently has FOV + clear LOS to the cell centroid.
pub fn compute_visible_cell_mask(
    observers: &[ObserverView],
    cell_centroids: &[[f32; 3]],
    vis_mesh: Option<&VisibilityMesh>,
    smokes: &[SmokeCloud],
    half_fov_deg: f32,
) -> Vec<bool> {
    let mut visible = vec![false; cell_centroids.len()];
    let mut candidate_indices = Vec::new();
    let mut candidate_targets = Vec::new();
    let mut occluded_buf = Vec::new();

    for obs in observers {
        if obs.is_blinded {
            continue;
        }
        candidate_indices.clear();
        candidate_targets.clear();

        for (idx, &centroid) in cell_centroids.iter().enumerate() {
            if visible[idx] {
                continue;
            }
            let probe = [centroid[0], centroid[1], centroid[2] + CELL_PROBE_OFFSET_Z];
            if !in_horizontal_fov(obs.eye_pos, obs.yaw_deg, probe, half_fov_deg) {
                continue;
            }
            if is_blocked_by_smokes(obs.eye_pos, probe, smokes) {
                continue;
            }
            candidate_indices.push(idx);
            candidate_targets.push(probe);
        }

        if candidate_targets.is_empty() {
            continue;
        }

        if let Some(mesh) = vis_mesh {
            occluded_buf.resize(candidate_targets.len(), false);
            mesh.occluded_into(&[obs.eye_pos], &candidate_targets, &mut occluded_buf);
            for (k, &occ) in occluded_buf.iter().enumerate() {
                if !occ {
                    visible[candidate_indices[k]] = true;
                }
            }
        } else {
            for &idx in &candidate_indices {
                visible[idx] = true;
            }
        }
    }

    visible
}
