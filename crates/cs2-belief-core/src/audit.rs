use std::collections::{HashMap, HashSet};

use awpy::geometry::VisibilityMesh;
use awpy::nav::Nav;

use crate::baselines::{
    navmesh_diffusion_baseline, uniform_reachable_baseline, EnemyDiffusionSeed, MapCells,
};
use crate::schema::{
    BcActionTarget, BombLegalState, FrameSample, HiddenTarget, KillFeedEntry, LegalObservation,
    ObservedAlly, RawBombState, RawTickTruth, SeenEnemy, Side,
};
use crate::visibility::{
    can_observer_see_player, compute_visible_cell_mask, eye_position, ObserverView,
    DEFAULT_HALF_FOV_DEG,
};

/// Causal round state accumulated strictly from past legal observations (`tick <= current_tick`).
#[derive(Debug, Default, Clone)]
pub struct RoundMemory {
    pub last_seen_enemies: HashMap<u8, SeenEnemy>,
    pub enemy_spawn_cells: Vec<usize>,
}

impl RoundMemory {
    pub fn reset(&mut self) {
        self.last_seen_enemies.clear();
        self.enemy_spawn_cells.clear();
    }
}

/// Converts a single omniscient `RawTickTruth` snapshot into a leakage-free `LegalObservation`
/// paired with `HiddenTarget`, updating `memory` causally.
#[allow(clippy::too_many_arguments)]
pub fn build_legal_sample(
    truth: &RawTickTruth,
    observer_side: Side,
    observer_slot: Option<u8>,
    strict_single_player_los: bool,
    memory: &mut RoundMemory,
    map: &MapCells,
    nav: Option<&Nav>,
    vis_mesh: Option<&VisibilityMesh>,
    bc_action: Option<BcActionTarget>,
) -> FrameSample {
    // Capture enemy spawn cells once at the earliest tick of the round (legal map knowledge:
    // every round begins with opponents in their known team spawn zone).
    if memory.enemy_spawn_cells.is_empty() {
        for p in &truth.players {
            if p.side == observer_side.opponent() && p.alive {
                if let Some(cell) = map.locate_world_pos(nav, p.pos) {
                    memory.enemy_spawn_cells.push(cell);
                }
            }
        }
    }

    // 1. Causal kill feed (strictly tick <= truth.tick).
    let kill_feed: Vec<KillFeedEntry> = truth
        .kill_feed
        .iter()
        .filter(|k| k.tick <= truth.tick)
        .cloned()
        .collect();

    let dead_enemy_slots: HashSet<u8> = kill_feed
        .iter()
        .filter(|k| k.victim_side == observer_side.opponent())
        .map(|k| k.victim_slot)
        .collect();

    // Remove enemies confirmed dead via kill feed from active memory.
    memory
        .last_seen_enemies
        .retain(|slot, _| !dead_enemy_slots.contains(slot));

    // 2. Allies (strictly own team).
    let mut allies = Vec::new();
    let mut los_observers = Vec::new();
    let mut own_team_alive: u8 = 0;
    let mut own_team_equipment_value: i32 = 0;

    for p in &truth.players {
        if p.side != observer_side {
            continue;
        }
        if p.alive {
            own_team_alive += 1;
            own_team_equipment_value += p.equipment_value;
        }
        let cell_idx = if p.alive {
            map.locate_world_pos(nav, p.pos)
        } else {
            None
        };
        allies.push(ObservedAlly {
            slot: p.slot,
            alive: p.alive,
            pos: p.pos,
            vel: p.vel,
            yaw: p.yaw,
            pitch: p.pitch,
            health: p.health,
            armor: p.armor,
            has_defuser: p.has_defuser,
            has_bomb: p.has_bomb,
            equipment_value: p.equipment_value,
            is_crouched: p.is_crouched,
            is_walking: p.is_walking,
            is_defusing: p.is_defusing,
            is_blinded: p.is_blinded,
            cell_idx,
        });

        let include_for_los = p.alive
            && (!strict_single_player_los || observer_slot.map_or(true, |s| s == p.slot));
        if include_for_los {
            los_observers.push(ObserverView {
                eye_pos: eye_position(p.pos, p.is_crouched),
                yaw_deg: p.yaw,
                is_blinded: p.is_blinded,
            });
        }
    }

    // 3. Visible cell mask from living, un-blinded observers.
    let visible_cell_mask = compute_visible_cell_mask(
        &los_observers,
        &map.cell_centroids,
        vis_mesh,
        &truth.smokes,
        DEFAULT_HALF_FOV_DEG,
    );

    // 4. Filter enemies into legally visible vs. unseen targets.
    let mut visible_enemies = Vec::new();
    let mut visible_slots = HashSet::new();
    let mut unseen_enemy_slots = Vec::new();
    let mut unseen_enemy_cells = Vec::new();
    let mut unseen_enemy_positions = Vec::new();
    let mut unseen_time_since_seen_secs = Vec::new();
    let mut enemy_alive: u8 = 0;

    let tick_rate = truth.tick_rate.max(1.0);

    for p in &truth.players {
        if p.side != observer_side.opponent() || !p.alive {
            continue;
        }
        enemy_alive += 1;

        let is_seen_now = los_observers.iter().any(|obs| {
            can_observer_see_player(
                obs,
                p.pos,
                p.is_crouched,
                vis_mesh,
                &truth.smokes,
                DEFAULT_HALF_FOV_DEG,
            )
        });

        let cell_idx = map.locate_world_pos(nav, p.pos);
        if is_seen_now {
            visible_slots.insert(p.slot);
            let seen_rec = SeenEnemy {
                slot: p.slot,
                pos: p.pos,
                vel: p.vel,
                yaw: p.yaw,
                active_weapon: p.active_weapon.clone(),
                cell_idx,
                last_seen_tick: truth.tick,
                time_since_seen_secs: 0.0,
            };
            memory.last_seen_enemies.insert(p.slot, seen_rec.clone());
            visible_enemies.push(seen_rec);
        } else {
            unseen_enemy_slots.push(p.slot);
            if let Some(c) = cell_idx {
                unseen_enemy_cells.push(c);
            }
            unseen_enemy_positions.push(p.pos);
            let dt = memory
                .last_seen_enemies
                .get(&p.slot)
                .map(|prev| ((truth.tick - prev.last_seen_tick).max(0) as f32) / tick_rate);
            unseen_time_since_seen_secs.push(dt);
        }
    }

    // 5. Build historical last_seen_enemies list (alive, not visible right now).
    let mut last_seen_enemies = Vec::new();
    for (&slot, prev) in &memory.last_seen_enemies {
        if !visible_slots.contains(&slot) && unseen_enemy_slots.contains(&slot) {
            let mut rec = prev.clone();
            rec.time_since_seen_secs =
                ((truth.tick - prev.last_seen_tick).max(0) as f32) / tick_rate;
            last_seen_enemies.push(rec);
        }
    }
    last_seen_enemies.sort_by_key(|e| e.slot);

    let enemy_unseen_alive = unseen_enemy_slots.len() as u8;
    let never_seen_enemy_count = unseen_time_since_seen_secs
        .iter()
        .filter(|dt| dt.is_none())
        .count() as u8;

    // 6. Legal bomb state (never leak hidden enemy bomb carrier coordinates).
    let ally_slots: HashSet<u8> = allies.iter().map(|a| a.slot).collect();
    let bomb_state = match truth.bomb {
        RawBombState::Carried { carrier_slot, pos } => {
            if ally_slots.contains(&carrier_slot) {
                BombLegalState::CarriedByAlly { pos }
            } else {
                // Only visible if an observer can see the carrier.
                let carrier_visible = visible_enemies
                    .iter()
                    .find(|e| e.slot == carrier_slot)
                    .map(|e| e.pos);
                match carrier_visible {
                    Some(p) => BombLegalState::DroppedVisible { pos: p },
                    None => BombLegalState::Unknown,
                }
            }
        }
        RawBombState::Dropped { pos } => {
            let any_sees_bomb = los_observers.iter().any(|obs| {
                can_observer_see_player(
                    obs,
                    pos,
                    true,
                    vis_mesh,
                    &truth.smokes,
                    DEFAULT_HALF_FOV_DEG,
                )
            });
            if any_sees_bomb {
                BombLegalState::DroppedVisible { pos }
            } else {
                BombLegalState::Unknown
            }
        }
        RawBombState::Planted { pos, plant_tick } => BombLegalState::Planted {
            pos,
            time_since_plant_secs: ((truth.tick - plant_tick).max(0) as f32) / tick_rate,
        },
        RawBombState::Unknown => BombLegalState::Unknown,
    };

    // 7. Compute both baseline probability distributions over discretized map cells.
    let fallback_spawn = memory.enemy_spawn_cells.first().copied();
    let seeds: Vec<EnemyDiffusionSeed> = unseen_enemy_slots
        .iter()
        .zip(unseen_time_since_seen_secs.iter())
        .map(|(slot, dt_opt)| match dt_opt {
            Some(dt) => EnemyDiffusionSeed {
                seed_cell: memory
                    .last_seen_enemies
                    .get(slot)
                    .and_then(|e| e.cell_idx)
                    .or(fallback_spawn),
                elapsed_secs: *dt,
            },
            None => EnemyDiffusionSeed {
                seed_cell: fallback_spawn,
                elapsed_secs: truth.round_elapsed_secs.max(0.0),
            },
        })
        .collect();

    let uniform_baseline_probs =
        uniform_reachable_baseline(map, &visible_cell_mask, &seeds, 250.0, 1e-4);
    let diffusion_baseline_probs =
        navmesh_diffusion_baseline(map, &visible_cell_mask, &seeds, 140.0, 220.0, 1e-4);

    let obs = LegalObservation {
        match_id: truth.match_id.clone(),
        map_name: truth.map_name.clone(),
        round_num: truth.round_num,
        tick: truth.tick,
        observer_side,
        observer_slot,
        round_elapsed_secs: truth.round_elapsed_secs,
        bomb_state,
        own_team_alive,
        enemy_alive,
        enemy_unseen_alive,
        own_team_equipment_value,
        allies,
        visible_enemies,
        last_seen_enemies,
        never_seen_enemy_count,
        kill_feed,
        visible_cell_mask,
        active_smokes: truth.smokes.clone(),
        active_infernos: truth.infernos.clone(),
    };

    let target = HiddenTarget {
        unseen_enemy_slots,
        unseen_enemy_cells,
        unseen_enemy_positions,
        unseen_time_since_seen_secs,
        uniform_baseline_probs,
        diffusion_baseline_probs,
        bc_action,
    };

    FrameSample { obs, target }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{RawPlayerTruth, SmokeCloud};
    use awpy::geometry::{Mesh, VisibilityMesh};

    fn synthetic_map() -> MapCells {
        // 3 cells along X-axis: x = -200, 0, 200; wall sits at x = 100.
        let centroids = vec![[-200.0, 0.0, 0.0], [0.0, 0.0, 0.0], [200.0, 0.0, 0.0]];
        let areas = vec![1000.0, 1000.0, 1000.0];
        let neighbors = vec![
            vec![(1, 200.0)],
            vec![(0, 200.0), (2, 200.0)],
            vec![(1, 200.0)],
        ];
        MapCells::from_graph(
            "de_synthetic",
            centroids,
            areas,
            neighbors,
            HashMap::new(),
        )
    }

    fn wall_at_x100() -> VisibilityMesh {
        VisibilityMesh::build(Mesh {
            vertices: vec![
                [100.0, -500.0, -50.0],
                [100.0, 500.0, -50.0],
                [100.0, 500.0, 200.0],
                [100.0, -500.0, 200.0],
            ],
            triangles: vec![[0, 1, 2], [0, 2, 3]],
        })
    }

    fn base_truth(enemy_pos: [f32; 3], enemy_health: i32, enemy_money: i32) -> RawTickTruth {
        RawTickTruth {
            match_id: "m1".into(),
            map_name: "de_synthetic".into(),
            round_num: 1,
            tick: 640,
            tick_rate: 64.0,
            freeze_end_tick: 0,
            round_elapsed_secs: 10.0,
            bomb: RawBombState::Carried {
                carrier_slot: 1,
                pos: enemy_pos,
            },
            smokes: vec![],
            infernos: vec![],
            players: vec![
                RawPlayerTruth {
                    slot: 0,
                    steamid: 100,
                    side: Side::Ct,
                    alive: true,
                    pos: [-200.0, 0.0, 0.0],
                    vel: [0.0, 0.0, 0.0],
                    yaw: 0.0, // looking +X
                    pitch: 0.0,
                    health: 100,
                    armor: 100,
                    has_helmet: true,
                    has_defuser: true,
                    has_bomb: false,
                    equipment_value: 4100,
                    money: 1500,
                    active_weapon: Some("M4A1-S".into()),
                    is_crouched: false,
                    is_walking: false,
                    is_jumping: false,
                    is_scoped: false,
                    is_defusing: false,
                    is_blinded: false,
                    flash_duration: 0.0,
                },
                RawPlayerTruth {
                    slot: 1,
                    steamid: 200,
                    side: Side::T,
                    alive: true,
                    pos: enemy_pos,
                    vel: [0.0, 0.0, 0.0],
                    yaw: 180.0,
                    pitch: 0.0,
                    health: enemy_health,
                    armor: 100,
                    has_helmet: true,
                    has_defuser: false,
                    has_bomb: true,
                    equipment_value: 3700,
                    money: enemy_money,
                    active_weapon: Some("AK-47".into()),
                    is_crouched: false,
                    is_walking: false,
                    is_jumping: false,
                    is_scoped: false,
                    is_defusing: false,
                    is_blinded: false,
                    flash_duration: 0.0,
                },
            ],
            kill_feed: vec![],
        }
    }

    #[test]
    fn unseen_enemy_mutation_produces_identical_legal_observation() {
        let map = synthetic_map();
        let vis = wall_at_x100();

        let mut mem_a = RoundMemory::default();
        let t_a = base_truth([200.0, 0.0, 0.0], 100, 16000);
        let s_a = build_legal_sample(
            &t_a,
            Side::Ct,
            Some(0),
            true,
            &mut mem_a,
            &map,
            None,
            Some(&vis),
            None,
        );

        let mut mem_b = RoundMemory::default();
        // Move unseen enemy behind the wall and change health/money dramatically.
        let t_b = base_truth([220.0, 250.0, 0.0], 12, 150);
        let s_b = build_legal_sample(
            &t_b,
            Side::Ct,
            Some(0),
            true,
            &mut mem_b,
            &map,
            None,
            Some(&vis),
            None,
        );

        assert_eq!(s_a.obs, s_b.obs, "LEAKAGE: unseen enemy mutated LegalObservation!");
        assert_eq!(s_a.target.unseen_enemy_cells, vec![2]);
        assert_eq!(s_a.obs.bomb_state, BombLegalState::Unknown);
    }

    #[test]
    fn future_kills_are_never_leaked_before_their_tick() {
        let map = synthetic_map();
        let vis = wall_at_x100();
        let mut mem = RoundMemory::default();

        let mut truth = base_truth([200.0, 0.0, 0.0], 100, 800);
        truth.kill_feed.push(KillFeedEntry {
            tick: 900, // strictly in the future relative to tick 640
            victim_slot: 1,
            victim_side: Side::T,
            attacker_slot: Some(0),
            weapon: "AK-47".into(),
            headshot: true,
        });

        let sample = build_legal_sample(
            &truth,
            Side::Ct,
            Some(0),
            true,
            &mut mem,
            &map,
            None,
            Some(&vis),
            None,
        );
        assert!(sample.obs.kill_feed.is_empty());
    }

    #[test]
    fn smoke_and_flash_block_enemy_visibility() {
        let map = synthetic_map();
        let mut mem = RoundMemory::default();

        // Enemy is at [0, 0, 0] directly in front of observer at [-200, 0, 0] with NO wall,
        // but a smoke sits between them at [-100, 0, 0].
        let mut truth = base_truth([0.0, 0.0, 0.0], 100, 800);
        truth.smokes.push(SmokeCloud {
            center: [-100.0, 0.0, 40.0],
            radius: 144.0,
        });

        let s_smoke = build_legal_sample(
            &truth,
            Side::Ct,
            Some(0),
            true,
            &mut mem,
            &map,
            None,
            None,
            None,
        );
        assert!(s_smoke.obs.visible_enemies.is_empty());
        assert_eq!(s_smoke.target.unseen_enemy_slots, vec![1]);

        // Clear smoke, blind the observer -> still unseen.
        let mut mem2 = RoundMemory::default();
        truth.smokes.clear();
        truth.players[0].is_blinded = true;
        let s_blind = build_legal_sample(
            &truth,
            Side::Ct,
            Some(0),
            true,
            &mut mem2,
            &map,
            None,
            None,
            None,
        );
        assert!(s_blind.obs.visible_enemies.is_empty());
        assert_eq!(s_blind.target.unseen_enemy_slots, vec![1]);
    }

    #[test]
    fn baseline_distributions_sum_to_one_and_penalize_visible_cells() {
        let map = synthetic_map();
        let vis = wall_at_x100();
        let mut mem = RoundMemory::default();
        let truth = base_truth([200.0, 0.0, 0.0], 100, 800);
        let s = build_legal_sample(
            &truth,
            Side::Ct,
            Some(0),
            true,
            &mut mem,
            &map,
            None,
            Some(&vis),
            None,
        );

        let sum_u: f32 = s.target.uniform_baseline_probs.iter().sum();
        let sum_d: f32 = s.target.diffusion_baseline_probs.iter().sum();
        assert!((sum_u - 1.0).abs() < 1e-4);
        assert!((sum_d - 1.0).abs() < 1e-4);
        // Cell 1 is directly visible; cell 2 is occluded behind wall at x=100.
        assert!(s.obs.visible_cell_mask[1]);
        assert!(!s.obs.visible_cell_mask[2]);
        assert!(s.target.diffusion_baseline_probs[2] > s.target.diffusion_baseline_probs[1]);
    }
}
