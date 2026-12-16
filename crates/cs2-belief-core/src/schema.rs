use serde::{Deserialize, Serialize};

/// Player team side in CS2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    T,
    Ct,
}

impl Side {
    pub fn from_awpy_str(s: &str) -> Option<Self> {
        match s {
            "terrorist" | "T" => Some(Self::T),
            "counter-terrorist" | "CT" => Some(Self::Ct),
            _ => None,
        }
    }

    pub fn opponent(self) -> Self {
        match self {
            Self::T => Self::Ct,
            Self::Ct => Self::T,
        }
    }
}

/// Active smoke grenade volume used as a visual occluder.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmokeCloud {
    pub center: [f32; 3],
    pub radius: f32,
}

/// Active molotov/incendiary hazard zone.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct InfernoZone {
    pub center: [f32; 3],
    pub radius: f32,
}

/// Public kill-feed event (contains NO coordinates unless legally observed).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KillFeedEntry {
    pub tick: i32,
    pub victim_slot: u8,
    pub victim_side: Side,
    pub attacker_slot: Option<u8>,
    pub weapon: String,
    pub headshot: bool,
}

/// Raw ground-truth state of a single player at a tick.
///
/// SECURITY BOUNDARY: This struct contains omniscient server truth and MUST
/// NEVER be serialized into model inputs. It is only consumed by
/// `build_legal_sample` to derive `LegalObservation` and `HiddenTarget`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawPlayerTruth {
    pub slot: u8,
    pub steamid: u64,
    pub side: Side,
    pub alive: bool,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub health: i32,
    pub armor: i32,
    pub has_helmet: bool,
    pub has_defuser: bool,
    pub has_bomb: bool,
    pub equipment_value: i32,
    pub money: i32,
    pub active_weapon: Option<String>,
    pub is_crouched: bool,
    pub is_walking: bool,
    pub is_jumping: bool,
    pub is_scoped: bool,
    pub is_defusing: bool,
    pub is_blinded: bool,
    pub flash_duration: f32,
}

/// Raw bomb state at a tick (server truth).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RawBombState {
    Carried { carrier_slot: u8, pos: [f32; 3] },
    Dropped { pos: [f32; 3] },
    Planted { pos: [f32; 3], plant_tick: i32 },
    Unknown,
}

/// Complete omniscient tick snapshot before legal observation filtering.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawTickTruth {
    pub match_id: String,
    pub map_name: String,
    pub round_num: i32,
    pub tick: i32,
    pub tick_rate: f32,
    pub freeze_end_tick: i32,
    pub round_elapsed_secs: f32,
    pub bomb: RawBombState,
    pub smokes: Vec<SmokeCloud>,
    pub infernos: Vec<InfernoZone>,
    pub players: Vec<RawPlayerTruth>,
    pub kill_feed: Vec<KillFeedEntry>,
}

/// Legal bomb information available to the observing side.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BombLegalState {
    CarriedByAlly { pos: [f32; 3] },
    DroppedVisible { pos: [f32; 3] },
    Planted { pos: [f32; 3], time_since_plant_secs: f32 },
    Unknown,
}

/// Legally known state of a friendly player.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservedAlly {
    pub slot: u8,
    pub alive: bool,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub health: i32,
    pub armor: i32,
    pub has_defuser: bool,
    pub has_bomb: bool,
    pub equipment_value: i32,
    pub is_crouched: bool,
    pub is_walking: bool,
    pub is_defusing: bool,
    pub is_blinded: bool,
    pub cell_idx: Option<usize>,
}

/// Legally observed (or previously observed) enemy record.
/// Deliberately omits hidden server fields such as exact `health` or `money`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SeenEnemy {
    pub slot: u8,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub yaw: f32,
    pub active_weapon: Option<String>,
    pub cell_idx: Option<usize>,
    pub last_seen_tick: i32,
    pub time_since_seen_secs: f32,
}

/// Strictly legal observations available to `observer_side` up to `tick`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LegalObservation {
    pub match_id: String,
    pub map_name: String,
    pub round_num: i32,
    pub tick: i32,
    pub observer_side: Side,
    pub observer_slot: Option<u8>,
    pub round_elapsed_secs: f32,
    pub bomb_state: BombLegalState,
    pub own_team_alive: u8,
    pub enemy_alive: u8,
    pub enemy_unseen_alive: u8,
    pub own_team_equipment_value: i32,
    pub allies: Vec<ObservedAlly>,
    pub visible_enemies: Vec<SeenEnemy>,
    pub last_seen_enemies: Vec<SeenEnemy>,
    pub never_seen_enemy_count: u8,
    pub kill_feed: Vec<KillFeedEntry>,
    pub visible_cell_mask: Vec<bool>,
    pub active_smokes: Vec<SmokeCloud>,
    pub active_infernos: Vec<InfernoZone>,
}

/// Behavior-cloning target for an observing player at `tick` -> `next_tick`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BcActionTarget {
    pub observer_slot: u8,
    pub move_vel_xy: [f32; 2],
    pub dyaw_deg: f32,
    pub dpitch_deg: f32,
    pub fired: bool,
}

/// Ground-truth supervision target for unseen alive enemies at `tick`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HiddenTarget {
    pub unseen_enemy_slots: Vec<u8>,
    pub unseen_enemy_cells: Vec<usize>,
    pub unseen_enemy_positions: Vec<[f32; 3]>,
    /// `None` if this enemy has never been legally observed earlier in the round.
    pub unseen_time_since_seen_secs: Vec<Option<f32>>,
    pub uniform_baseline_probs: Vec<f32>,
    pub diffusion_baseline_probs: Vec<f32>,
    pub bc_action: Option<BcActionTarget>,
}

/// Single training/evaluation frame produced by the Rust ETL pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameSample {
    pub obs: LegalObservation,
    pub target: HiddenTarget,
}
