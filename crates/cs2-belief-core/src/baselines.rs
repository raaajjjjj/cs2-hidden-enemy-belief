use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};

use awpy::nav::Nav;
use serde::{Deserialize, Serialize};

/// Discretized walkable map representation with precomputed all-pairs navmesh distances.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapCells {
    pub map_name: String,
    pub cell_centroids: Vec<[f32; 3]>,
    pub cell_areas: Vec<f32>,
    pub neighbors: Vec<Vec<(usize, f32)>>,
    /// Row-major `n_cells * n_cells` shortest-path distances in Hammer units (`f32::INFINITY` if unreachable).
    pub dist_matrix: Vec<f32>,
    pub area_id_to_cell: HashMap<u32, usize>,
}

#[derive(Copy, Clone, PartialEq)]
struct HeapItem {
    dist: f32,
    node: usize,
}

impl Eq for HeapItem {}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .partial_cmp(&self.dist)
            .unwrap_or(Ordering::Equal)
            .then_with(|| self.node.cmp(&other.node))
    }
}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn dist3(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn dijkstra_from(start: usize, neighbors: &[Vec<(usize, f32)>]) -> Vec<f32> {
    let n = neighbors.len();
    let mut dist = vec![f32::INFINITY; n];
    let mut heap = BinaryHeap::new();
    dist[start] = 0.0;
    heap.push(HeapItem {
        dist: 0.0,
        node: start,
    });

    while let Some(HeapItem { dist: d, node: u }) = heap.pop() {
        if d > dist[u] {
            continue;
        }
        for &(v, w) in &neighbors[u] {
            let nd = d + w;
            if nd < dist[v] {
                dist[v] = nd;
                heap.push(HeapItem { dist: nd, node: v });
            }
        }
    }
    dist
}

impl MapCells {
    pub fn num_cells(&self) -> usize {
        self.cell_centroids.len()
    }

    #[inline]
    pub fn distance(&self, from: usize, to: usize) -> f32 {
        let n = self.num_cells();
        self.dist_matrix[from * n + to]
    }

    /// Look up the cell containing a world position using `Nav::find_area`, falling back to
    /// nearest cell centroid in 3D if the point sits slightly off-mesh.
    pub fn locate_world_pos(&self, nav: Option<&Nav>, pos: [f32; 3]) -> Option<usize> {
        if let Some(n) = nav {
            if let Some(area_id) = n.find_area(pos) {
                if let Some(&cell) = self.area_id_to_cell.get(&area_id) {
                    return Some(cell);
                }
            }
        }
        self.nearest_cell(pos)
    }

    pub fn nearest_cell(&self, pos: [f32; 3]) -> Option<usize> {
        self.cell_centroids
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| {
                dist3(**a, pos)
                    .partial_cmp(&dist3(**b, pos))
                    .unwrap_or(Ordering::Equal)
            })
            .map(|(i, _)| i)
    }

    /// Build a coarse cell graph directly from a CS2 `.nav` file by clustering connected
    /// `NavArea`s within `cluster_radius_units` (e.g., 280.0 Hammer units) into compact cells.
    pub fn from_nav(map_name: impl Into<String>, nav: &Nav, cluster_radius_units: f32) -> Self {
        let mut sorted_areas: Vec<_> = nav
            .areas
            .iter()
            .filter(|a| !a.corners.is_empty())
            .collect();
        // Sort by area_id for deterministic clustering across runs.
        sorted_areas.sort_by_key(|a| a.area_id);

        let mut area_id_to_cell: HashMap<u32, usize> = HashMap::with_capacity(sorted_areas.len());
        let mut cluster_members: Vec<Vec<u32>> = Vec::new();
        let mut cell_centroids: Vec<[f32; 3]> = Vec::new();
        let mut cell_areas: Vec<f32> = Vec::new();

        for area in &sorted_areas {
            if area_id_to_cell.contains_key(&area.area_id) {
                continue;
            }
            let seed_c = area.centroid();
            let cell_idx = cluster_members.len();
            let mut members = vec![area.area_id];
            area_id_to_cell.insert(area.area_id, cell_idx);

            let mut sum_w = area.size().max(1.0);
            let mut sum_pos = [
                seed_c[0] * sum_w,
                seed_c[1] * sum_w,
                seed_c[2] * sum_w,
            ];

            // Expand 1-hop / 2-hop neighbors within cluster_radius_units and small Z delta.
            let mut queue = vec![area.area_id];
            while let Some(cur_id) = queue.pop() {
                for nbr_id in nav.neighbors(cur_id) {
                    if area_id_to_cell.contains_key(&nbr_id) {
                        continue;
                    }
                    if let Some(nbr_area) = nav.area(nbr_id) {
                        if nbr_area.corners.is_empty() {
                            continue;
                        }
                        let nc = nbr_area.centroid();
                        let dz = (nc[2] - seed_c[2]).abs();
                        if dist3(seed_c, nc) <= cluster_radius_units && dz <= 96.0 {
                            area_id_to_cell.insert(nbr_id, cell_idx);
                            members.push(nbr_id);
                            let w = nbr_area.size().max(1.0);
                            sum_w += w;
                            sum_pos[0] += nc[0] * w;
                            sum_pos[1] += nc[1] * w;
                            sum_pos[2] += nc[2] * w;
                            queue.push(nbr_id);
                        }
                    }
                }
            }

            cluster_members.push(members);
            cell_centroids.push([
                sum_pos[0] / sum_w,
                sum_pos[1] / sum_w,
                sum_pos[2] / sum_w,
            ]);
            cell_areas.push(sum_w);
        }

        let n = cell_centroids.len();
        let mut edge_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n];
        for (c_u, members) in cluster_members.iter().enumerate() {
            for &aid in members {
                for nbr_id in nav.neighbors(aid) {
                    if let Some(&c_v) = area_id_to_cell.get(&nbr_id) {
                        if c_u != c_v {
                            edge_sets[c_u].insert(c_v);
                            edge_sets[c_v].insert(c_u);
                        }
                    }
                }
            }
        }

        let neighbors: Vec<Vec<(usize, f32)>> = edge_sets
            .into_iter()
            .enumerate()
            .map(|(u, set)| {
                let mut list: Vec<(usize, f32)> = set
                    .into_iter()
                    .map(|v| (v, dist3(cell_centroids[u], cell_centroids[v]).max(1.0)))
                    .collect();
                list.sort_by_key(|&(v, _)| v);
                list
            })
            .collect();

        Self::from_graph(
            map_name,
            cell_centroids,
            cell_areas,
            neighbors,
            area_id_to_cell,
        )
    }

    /// Build a `MapCells` instance from an explicit cell graph (useful for synthetic unit tests).
    pub fn from_graph(
        map_name: impl Into<String>,
        cell_centroids: Vec<[f32; 3]>,
        cell_areas: Vec<f32>,
        neighbors: Vec<Vec<(usize, f32)>>,
        area_id_to_cell: HashMap<u32, usize>,
    ) -> Self {
        let n = cell_centroids.len();
        let mut dist_matrix = Vec::with_capacity(n * n);
        for i in 0..n {
            dist_matrix.extend(dijkstra_from(i, &neighbors));
        }
        Self {
            map_name: map_name.into(),
            cell_centroids,
            cell_areas,
            neighbors,
            dist_matrix,
            area_id_to_cell,
        }
    }
}

/// Source state for a single unseen enemy used by baseline predictors.
#[derive(Debug, Clone, Copy)]
pub struct EnemyDiffusionSeed {
    /// Last known cell (or enemy spawn cell if `never_seen`).
    pub seed_cell: Option<usize>,
    /// Elapsed seconds since last seen (or `round_elapsed_secs` if `never_seen`).
    pub elapsed_secs: f32,
}

/// Normalize a non-negative score vector into a valid probability simplex, falling back
/// to uniform if total weight is non-positive.
fn normalize_probs(scores: &mut [f32]) {
    let sum: f32 = scores.iter().copied().sum();
    if sum > 0.0 && sum.is_finite() {
        let inv = 1.0 / sum;
        for v in scores.iter_mut() {
            *v *= inv;
        }
    } else if !scores.is_empty() {
        let u = 1.0 / (scores.len() as f32);
        scores.fill(u);
    }
}

/// Baseline 1: Uniform over reachable walkable cells (attenuating currently visible cells).
pub fn uniform_reachable_baseline(
    map: &MapCells,
    visible_mask: &[bool],
    seeds: &[EnemyDiffusionSeed],
    max_run_speed: f32,
    visible_floor: f32,
) -> Vec<f32> {
    let n = map.num_cells();
    if n == 0 {
        return Vec::new();
    }

    let mut out = vec![0.0_f32; n];
    if seeds.is_empty() {
        for c in 0..n {
            out[c] = if visible_mask.get(c).copied().unwrap_or(false) {
                visible_floor
            } else {
                1.0
            };
        }
        normalize_probs(&mut out);
        return out;
    }

    for seed in seeds {
        let mut single = vec![0.0_f32; n];
        let max_dist = (seed.elapsed_secs.max(0.0) * max_run_speed) + 320.0;
        for c in 0..n {
            let reachable = match seed.seed_cell {
                Some(sc) => map.distance(sc, c) <= max_dist,
                None => true,
            };
            if reachable {
                single[c] = if visible_mask.get(c).copied().unwrap_or(false) {
                    visible_floor
                } else {
                    1.0
                };
            } else {
                single[c] = 1e-6;
            }
        }
        normalize_probs(&mut single);
        for c in 0..n {
            out[c] += single[c];
        }
    }
    normalize_probs(&mut out);
    out
}

/// Baseline 2: Last-seen position diffused over the navmesh by elapsed time, with
/// visible-cell attenuation.
pub fn navmesh_diffusion_baseline(
    map: &MapCells,
    visible_mask: &[bool],
    seeds: &[EnemyDiffusionSeed],
    effective_speed: f32,
    base_sigma: f32,
    visible_floor: f32,
) -> Vec<f32> {
    let n = map.num_cells();
    if n == 0 {
        return Vec::new();
    }
    if seeds.is_empty() {
        return uniform_reachable_baseline(map, visible_mask, seeds, effective_speed, visible_floor);
    }

    let mut mixture = vec![0.0_f32; n];
    for seed in seeds {
        let mut single = vec![0.0_f32; n];
        let dt = seed.elapsed_secs.max(0.0);
        let sigma = (base_sigma + effective_speed * dt).max(150.0);
        let max_physical_dist = dt * 260.0 + 350.0;

        for c in 0..n {
            let vis_mult = if visible_mask.get(c).copied().unwrap_or(false) {
                visible_floor
            } else {
                1.0
            };
            let w = match seed.seed_cell {
                Some(sc) => {
                    let d = map.distance(sc, c);
                    if !d.is_finite() {
                        1e-6
                    } else {
                        let g = (-0.5 * (d / sigma).powi(2)).exp();
                        // Soft penalty beyond physical knife/rifle run radius.
                        let cutoff = if d <= max_physical_dist { 1.0 } else { 0.05 };
                        (g * cutoff).max(1e-6)
                    }
                }
                None => 1.0,
            };
            single[c] = w * vis_mult;
        }
        normalize_probs(&mut single);
        for c in 0..n {
            mixture[c] += single[c];
        }
    }
    normalize_probs(&mut mixture);
    mixture
}
