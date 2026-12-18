use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use awpy::datasets::{EventDatasetSelection, PlayerState};
use awpy::geometry::VisibilityMesh;
use awpy::nav::Nav;
use awpy::Parser;
use clap::{Parser as ClapParser, Subcommand, ValueEnum};
use cs2_belief_core::audit::{build_legal_sample, RoundMemory};
use cs2_belief_core::baselines::MapCells;
use cs2_belief_core::schema::{
    BcActionTarget, InfernoZone, KillFeedEntry, RawBombState, RawPlayerTruth, RawTickTruth, Side,
    SmokeCloud,
};
use cs2_belief_core::visibility::angle_diff_deg;
use rayon::prelude::*;

#[derive(ClapParser)]
#[command(name = "cs2-etl", about = "Parallel CS2 demo ETL & leakage-audited belief shard generator")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect header, rounds, and event counts of a single .dem file.
    Inspect {
        #[arg(long)]
        demo: PathBuf,
    },
    /// Build and export discretized MapCells JSON from a CS2 .nav file.
    BuildMap {
        #[arg(long)]
        map: String,
        #[arg(long)]
        nav: PathBuf,
        #[arg(long, default_value_t = 280.0)]
        cluster_radius: f32,
        #[arg(long)]
        out: PathBuf,
    },
    /// Parse a directory of .dem files in parallel and emit leakage-audited JSONL shards.
    Process {
        #[arg(long)]
        demos_dir: PathBuf,
        /// Directory containing `<map_name>.nav` and `<map_name>.mesh` (or `.tri`) files.
        #[arg(long)]
        assets_dir: PathBuf,
        #[arg(long)]
        out_dir: PathBuf,
        /// Optional map filter (e.g. de_mirage). Only demos on this map are processed.
        #[arg(long)]
        map_filter: Option<String>,
        /// Subsampling stride in ticks (8 = 8 Hz, 16 = 4 Hz on 64-tick demos).
        #[arg(long, default_value_t = 8)]
        stride: i32,
        #[arg(long, default_value_t = 280.0)]
        cluster_radius: f32,
        #[arg(long, value_enum, default_value_t = ObserverSideArg::Both)]
        side: ObserverSideArg,
        /// Restrict line-of-sight to a single observer player rather than shared team radar.
        #[arg(long, default_value_t = false)]
        strict_fpp: bool,
        /// Skip demos whose output JSONL shard already exists in out_dir/shards.
        #[arg(long, default_value_t = false)]
        skip_existing: bool,
    },
}

#[derive(Copy, Clone, ValueEnum)]
enum ObserverSideArg {
    Both,
    T,
    Ct,
}

struct MapAssets {
    nav: Nav,
    vis_mesh: Option<VisibilityMesh>,
    cells: MapCells,
}

fn load_map_assets(
    map_name: &str,
    assets_dir: &Path,
    cluster_radius: f32,
) -> Result<MapAssets> {
    let nav_path = assets_dir.join(format!("{map_name}.nav"));
    let nav = Nav::from_file(&nav_path)
        .with_context(|| format!("failed to load nav file {}", nav_path.display()))?;

    let mesh_path = assets_dir.join(format!("{map_name}.mesh"));
    let vis_mesh = if mesh_path.exists() {
        Some(
            VisibilityMesh::from_file(&mesh_path)
                .with_context(|| format!("failed to load mesh {}", mesh_path.display()))?,
        )
    } else {
        None
    };

    let cells = MapCells::from_nav(map_name, &nav, cluster_radius);
    Ok(MapAssets {
        nav,
        vis_mesh,
        cells,
    })
}

fn cmd_inspect(demo_path: &Path) -> Result<()> {
    let parser = Parser::from_file(demo_path)?;
    let header = parser.file_header()?;
    let tickrate = parser.tickrate();
    let rounds = parser.rounds()?;
    let smokes = parser.smokes()?;
    let fires = parser.fires()?;
    let events = parser.event_datasets_selected(EventDatasetSelection {
        kills: true,
        bomb: true,
        shots: true,
        damages: false,
        blinds: false,
    })?;

    println!("Demo: {}", demo_path.display());
    println!("Map: {:?}", header.map_name);
    println!("Tickrate: {:.2}", tickrate);
    println!(
        "Rounds: {} (non-knife: {})",
        rounds.len(),
        rounds.iter().filter(|r| !r.is_knife_round).count()
    );
    println!(
        "Kills: {}, Bomb events: {}, Shots: {}, Smokes: {}, Fires: {}",
        events.kills.len(),
        events.bomb.len(),
        events.shots.len(),
        smokes.len(),
        fires.len()
    );
    Ok(())
}

fn convert_player(ps: &PlayerState, slot_map: &HashMap<u64, u8>) -> Option<RawPlayerTruth> {
    let steamid = ps.steamid?;
    let slot = *slot_map.get(&steamid)?;
    let side = ps.side.and_then(Side::from_awpy_str)?;
    let pos = [ps.x?, ps.y?, ps.z?];
    let vel = [
        ps.velocity_x.unwrap_or(0.0),
        ps.velocity_y.unwrap_or(0.0),
        ps.velocity_z.unwrap_or(0.0),
    ];
    Some(RawPlayerTruth {
        slot,
        steamid,
        side,
        alive: ps.health > 0,
        pos,
        vel,
        yaw: ps.yaw,
        pitch: ps.pitch,
        health: ps.health,
        armor: ps.armor,
        has_helmet: ps.has_helmet,
        has_defuser: ps.has_defuser,
        has_bomb: ps.has_bomb,
        equipment_value: ps.equipment_value,
        money: ps.money,
        active_weapon: ps.active_weapon.map(|s| s.to_string()),
        is_crouched: ps.is_crouched,
        is_walking: ps.is_walking,
        is_jumping: ps.is_jumping,
        is_scoped: ps.is_scoped,
        is_defusing: ps.is_defusing,
        is_blinded: ps.is_blinded,
        flash_duration: ps.flash_duration,
    })
}

#[allow(clippy::too_many_arguments)]
fn process_single_demo(
    demo_path: &Path,
    assets_by_map: &HashMap<String, MapAssets>,
    out_dir: &Path,
    stride: i32,
    side_arg: ObserverSideArg,
    strict_fpp: bool,
) -> Result<(String, usize)> {
    let match_id = demo_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown")
        .to_string();

    let parser = Parser::from_file(demo_path)?;
    let header = parser.file_header()?;
    let map_name = header.map_name.unwrap_or_default();
    let Some(assets) = assets_by_map.get(&map_name) else {
        anyhow::bail!("no assets loaded for map '{map_name}' ({match_id})");
    };

    let tick_rate = parser.tickrate();
    let rounds = parser.rounds()?;
    let smokes = parser.smokes()?;
    let fires = parser.fires()?;
    let events = parser.event_datasets_selected(EventDatasetSelection {
        kills: true,
        bomb: true,
        shots: true,
        damages: false,
        blinds: false,
    })?;

    // Assign deterministic player slots 0..N sorted by SteamID.
    let roster = parser.players()?;
    let mut steamids: Vec<u64> = roster.iter().filter_map(|p| p.steamid).collect();
    steamids.sort_unstable();
    steamids.dedup();
    let slot_map: HashMap<u64, u8> = steamids
        .into_iter()
        .enumerate()
        .map(|(i, id)| (id, i as u8))
        .collect();

    let mut shot_ticks_by_slot: HashMap<u8, HashSet<i32>> = HashMap::new();
    for s in &events.shots {
        if let Some(slot) = s.steamid.and_then(|id| slot_map.get(&id)).copied() {
            shot_ticks_by_slot.entry(slot).or_default().insert(s.tick);
        }
    }

    let out_path = out_dir.join("shards").join(format!("{match_id}.jsonl"));
    let file = File::create(&out_path)?;
    let mut writer = BufWriter::new(file);
    let mut written = 0usize;

    let sides: Vec<Side> = match side_arg {
        ObserverSideArg::Both => vec![Side::T, Side::Ct],
        ObserverSideArg::T => vec![Side::T],
        ObserverSideArg::Ct => vec![Side::Ct],
    };

    let empty_ticks = HashSet::new();
    for round in &rounds {
        if round.is_knife_round {
            continue;
        }
        let Some(freeze_end) = round.freeze_end_tick else {
            continue;
        };
        if round.end_tick <= freeze_end {
            continue;
        }

        let snapshots =
            parser.snapshots_query(Some(stride), &empty_ticks, freeze_end, round.end_tick)?;
        let mut by_tick: BTreeMap<i32, Vec<RawPlayerTruth>> = BTreeMap::new();
        for ps in &snapshots {
            if let Some(p) = convert_player(ps, &slot_map) {
                by_tick.entry(ps.tick).or_default().push(p);
            }
        }
        if by_tick.is_empty() {
            continue;
        }

        let round_kills: Vec<KillFeedEntry> = events
            .kills
            .iter()
            .filter(|k| k.tick >= freeze_end && k.tick <= round.end_tick)
            .filter_map(|k| {
                let victim_slot = k.victim_steamid.and_then(|id| slot_map.get(&id)).copied()?;
                let victim_side = k.victim_side.as_deref().and_then(Side::from_awpy_str)?;
                let attacker_slot = k
                    .attacker_steamid
                    .and_then(|id| slot_map.get(&id))
                    .copied();
                Some(KillFeedEntry {
                    tick: k.tick,
                    victim_slot,
                    victim_side,
                    attacker_slot,
                    weapon: k.weapon.clone(),
                    headshot: k.headshot,
                })
            })
            .collect();

        let round_bomb_events: Vec<_> = events
            .bomb
            .iter()
            .filter(|b| b.tick >= freeze_end && b.tick <= round.end_tick)
            .collect();

        let tick_list: Vec<(i32, Vec<RawPlayerTruth>)> = by_tick.into_iter().collect();

        for &obs_side in &sides {
            let mut memory = RoundMemory::default();
            for idx in 0..tick_list.len() {
                let (tick, ref players) = tick_list[idx];
                let round_elapsed_secs = ((tick - freeze_end).max(0) as f32) / tick_rate.max(1.0);

                // Reconstruct bomb truth from player flags + BombEvent timeline up to tick.
                let mut bomb_state = RawBombState::Unknown;
                if let Some(carrier) = players.iter().find(|p| p.alive && p.has_bomb) {
                    bomb_state = RawBombState::Carried {
                        carrier_slot: carrier.slot,
                        pos: carrier.pos,
                    };
                } else {
                    for b in round_bomb_events.iter().rev() {
                        if b.tick > tick {
                            continue;
                        }
                        if let (Some(x), Some(y), Some(z)) = (b.x, b.y, b.z) {
                            if b.event == "finish_plant" {
                                bomb_state = RawBombState::Planted {
                                    pos: [x, y, z],
                                    plant_tick: b.tick,
                                };
                                break;
                            } else if b.event == "drop" {
                                bomb_state = RawBombState::Dropped { pos: [x, y, z] };
                                break;
                            }
                        }
                    }
                }

                let active_smokes: Vec<SmokeCloud> = smokes
                    .iter()
                    .filter(|s| tick >= s.start_tick && tick <= s.end_tick)
                    .map(|s| SmokeCloud {
                        center: [s.x, s.y, s.z],
                        radius: 144.0,
                    })
                    .collect();

                let active_infernos: Vec<InfernoZone> = fires
                    .iter()
                    .filter(|f| tick >= f.start_tick && tick <= f.end_tick)
                    .map(|f| InfernoZone {
                        center: [f.x, f.y, f.z],
                        radius: 150.0,
                    })
                    .collect();

                let truth = RawTickTruth {
                    match_id: match_id.clone(),
                    map_name: map_name.clone(),
                    round_num: round.round_num,
                    tick,
                    tick_rate,
                    freeze_end_tick: freeze_end,
                    round_elapsed_secs,
                    bomb: bomb_state,
                    smokes: active_smokes,
                    infernos: active_infernos,
                    players: players.clone(),
                    kill_feed: round_kills.clone(),
                };

                // Choose first living ally as focal BC observer for this frame.
                let focal_ally = players.iter().find(|p| p.side == obs_side && p.alive);
                let observer_slot = focal_ally.map(|p| p.slot);
                let bc_action = focal_ally.and_then(|cur| {
                    let (next_tick, next_players) = tick_list.get(idx + 1)?;
                    let nxt = next_players.iter().find(|p| p.slot == cur.slot && p.alive)?;
                    let fired = shot_ticks_by_slot
                        .get(&cur.slot)
                        .is_some_and(|st| st.iter().any(|&t| t > tick && t <= *next_tick));
                    Some(build_bc_action_target(cur, nxt, fired))
                });

                let sample = build_legal_sample(
                    &truth,
                    obs_side,
                    observer_slot,
                    strict_fpp,
                    &mut memory,
                    &assets.cells,
                    Some(&assets.nav),
                    assets.vis_mesh.as_ref(),
                    bc_action,
                );

                // Only emit frames with at least 1 unseen alive enemy to evaluate.
                if !sample.target.unseen_enemy_cells.is_empty() {
                    serde_json::to_writer(&mut writer, &sample)?;
                    writer.write_all(b"\n")?;
                    written += 1;
                }
            }
        }
    }

    writer.flush()?;
    Ok((match_id, written))
}

fn build_bc_action_target(cur: &RawPlayerTruth, nxt: &RawPlayerTruth, fired: bool) -> BcActionTarget {
    BcActionTarget {
        observer_slot: cur.slot,
        move_vel_xy: [nxt.vel[0], nxt.vel[1]],
        dyaw_deg: angle_diff_deg(nxt.yaw, cur.yaw),
        dpitch_deg: nxt.pitch - cur.pitch,
        fired,
    }
}

fn cmd_process(
    demos_dir: &Path,
    assets_dir: &Path,
    out_dir: &Path,
    map_filter: Option<String>,
    stride: i32,
    cluster_radius: f32,
    side: ObserverSideArg,
    strict_fpp: bool,
    skip_existing: bool,
) -> Result<()> {
    fs::create_dir_all(out_dir.join("shards"))?;
    fs::create_dir_all(out_dir.join("maps"))?;

    let mut demo_paths: Vec<PathBuf> = fs::read_dir(demos_dir)?
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("dem"))
        .collect();
    demo_paths.sort();

    if demo_paths.is_empty() {
        anyhow::bail!("no .dem files found in {}", demos_dir.display());
    }

    // Discover needed maps via cheap header reads first.
    let mut selected_demos = Vec::new();
    let mut map_names = HashSet::new();
    for p in demo_paths {
        let match_id = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if skip_existing && out_dir.join("shards").join(format!("{match_id}.jsonl")).exists() {
            continue;
        }
        let parser = Parser::from_file(&p)?;
        let map_name = parser.file_header()?.map_name.unwrap_or_default();
        if map_filter.as_ref().is_some_and(|f| f != &map_name) {
            continue;
        }
        map_names.insert(map_name);
        selected_demos.push(p);
    }

    let mut assets_by_map = HashMap::new();
    for map_name in map_names {
        let assets = load_map_assets(&map_name, assets_dir, cluster_radius)?;
        let map_json = out_dir.join("maps").join(format!("{map_name}_cells.json"));
        let f = File::create(map_json)?;
        serde_json::to_writer_pretty(f, &assets.cells)?;
        println!(
            "Loaded map {}: {} walkable cells (vis_mesh: {})",
            map_name,
            assets.cells.num_cells(),
            assets.vis_mesh.is_some()
        );
        assets_by_map.insert(map_name, assets);
    }

    let results: Vec<Result<(String, usize)>> = selected_demos
        .par_iter()
        .map(|p| process_single_demo(p, &assets_by_map, out_dir, stride, side, strict_fpp))
        .collect();

    let mut total_frames = 0usize;
    for res in results {
        match res {
            Ok((mid, count)) => {
                println!("Processed {mid}: {count} frames");
                total_frames += count;
            }
            Err(err) => {
                eprintln!("Demo error: {err:#}");
            }
        }
    }
    println!("Done. Total frames exported: {total_frames}");
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { demo } => cmd_inspect(&demo),
        Commands::BuildMap {
            map,
            nav,
            cluster_radius,
            out,
        } => {
            let nav_mesh = Nav::from_file(&nav)?;
            let cells = MapCells::from_nav(&map, &nav_mesh, cluster_radius);
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            serde_json::to_writer_pretty(File::create(&out)?, &cells)?;
            println!(
                "Exported {} with {} cells to {}",
                map,
                cells.num_cells(),
                out.display()
            );
            Ok(())
        }
        Commands::Process {
            demos_dir,
            assets_dir,
            out_dir,
            map_filter,
            stride,
            cluster_radius,
            side,
            strict_fpp,
            skip_existing,
        } => cmd_process(
            &demos_dir,
            &assets_dir,
            &out_dir,
            map_filter,
            stride,
            cluster_radius,
            side,
            strict_fpp,
            skip_existing,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_player(vel: [f32; 3], yaw: f32, pitch: f32) -> RawPlayerTruth {
        RawPlayerTruth {
            slot: 2,
            steamid: 0,
            side: Side::Ct,
            alive: true,
            pos: [0.0, 0.0, 0.0],
            vel,
            yaw,
            pitch,
            health: 100,
            armor: 100,
            has_helmet: true,
            has_defuser: false,
            has_bomb: false,
            equipment_value: 4000,
            money: 4000,
            active_weapon: None,
            is_crouched: false,
            is_walking: false,
            is_jumping: false,
            is_scoped: false,
            is_defusing: false,
            is_blinded: false,
            flash_duration: 0.0,
        }
    }

    #[test]
    fn bc_action_target_uses_next_tick_velocity_and_deltas() {
        let cur = dummy_player([10.0, -20.0, 0.0], 175.0, 2.0);
        let nxt = dummy_player([140.0, 85.0, 0.0], -175.0, -1.5);
        let tgt = build_bc_action_target(&cur, &nxt, true);
        assert_eq!(tgt.observer_slot, 2);
        assert_eq!(tgt.move_vel_xy, [140.0, 85.0]);
        assert!((tgt.dyaw_deg - 10.0).abs() < 1e-4);
        assert!((tgt.dpitch_deg + 3.5).abs() < 1e-4);
        assert!(tgt.fired);
    }
}
