from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

POS_SCALE = 3000.0
VEL_SCALE = 260.0
TICK_RATE_DEFAULT = 64.0


@dataclass
class RoundSequence:
    match_id: str
    map_name: str
    round_num: int
    observer_side: str
    round_elapsed_secs: np.ndarray  # (T,)
    is_silent: np.ndarray           # (T,) bool: no visible enemy & >=5s since last kill
    global_feats: np.ndarray        # (T, D_global)
    cell_feats: np.ndarray          # (T, C, 4)
    unseen_cells: list[list[int]]   # length T
    unseen_dts: list[list[float | None]]
    uniform_probs: np.ndarray       # (T, C)
    diffusion_probs: np.ndarray     # (T, C)
    bc_targets: np.ndarray          # (T, 5): [vx, vy, dyaw, dpitch, fired]
    bc_valid_mask: np.ndarray       # (T,) bool


def _encode_bomb_state(bomb_state: dict | str) -> np.ndarray:
    vec = np.zeros(8, dtype=np.float32)
    if isinstance(bomb_state, str):
        vec[3] = 1.0
        return vec
    if "CarriedByAlly" in bomb_state:
        vec[0] = 1.0
        pos = bomb_state["CarriedByAlly"]["pos"]
        vec[4:7] = np.asarray(pos, dtype=np.float32) / POS_SCALE
    elif "DroppedVisible" in bomb_state:
        vec[1] = 1.0
        pos = bomb_state["DroppedVisible"]["pos"]
        vec[4:7] = np.asarray(pos, dtype=np.float32) / POS_SCALE
    elif "Planted" in bomb_state:
        vec[2] = 1.0
        p = bomb_state["Planted"]
        vec[4:7] = np.asarray(p["pos"], dtype=np.float32) / POS_SCALE
        vec[7] = float(p["time_since_plant_secs"]) / 45.0
    else:
        vec[3] = 1.0
    return vec


def encode_frame_features(sample: dict, num_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Encode one FrameSample JSON dict into (global_feat_vec, cell_feat_matrix)."""
    obs = sample["obs"]

    is_t = 1.0 if obs["observer_side"] == "T" else 0.0
    scalars = np.array(
        [
            is_t,
            float(obs["round_elapsed_secs"]) / 115.0,
            float(obs["own_team_alive"]) / 5.0,
            float(obs["enemy_alive"]) / 5.0,
            float(obs["enemy_unseen_alive"]) / 5.0,
            float(obs["never_seen_enemy_count"]) / 5.0,
            float(obs["own_team_equipment_value"]) / 25000.0,
        ],
        dtype=np.float32,
    )
    bomb_vec = _encode_bomb_state(obs["bomb_state"])

    # 5 ally slots x 14 dims (indices [6, 7] inside each slot are cos(yaw), sin(yaw))
    ally_mat = np.zeros((5, 14), dtype=np.float32)
    allies = sorted(obs["allies"], key=lambda a: a["slot"])[:5]
    cell_feats = np.zeros((num_cells, 4), dtype=np.float32)

    vis_mask = np.asarray(obs["visible_cell_mask"], dtype=np.float32)
    if len(vis_mask) == num_cells:
        cell_feats[:, 0] = vis_mask

    for idx, ally in enumerate(allies):
        if not ally["alive"]:
            continue
        yaw_rad = np.deg2rad(float(ally["yaw"]))
        pos = np.asarray(ally["pos"], dtype=np.float32) / POS_SCALE
        vel = np.asarray(ally["vel"], dtype=np.float32) / VEL_SCALE
        ally_mat[idx] = np.array(
            [
                1.0,
                pos[0],
                pos[1],
                pos[2],
                vel[0],
                vel[1],
                np.cos(yaw_rad),
                np.sin(yaw_rad),
                float(ally["health"]) / 100.0,
                float(ally["armor"]) / 100.0,
                1.0 if ally["is_crouched"] else 0.0,
                1.0 if ally["is_walking"] else 0.0,
                1.0 if ally["is_defusing"] else 0.0,
                1.0 if ally["is_blinded"] else 0.0,
            ],
            dtype=np.float32,
        )
        c = ally.get("cell_idx")
        if c is not None and 0 <= c < num_cells:
            cell_feats[c, 1] += 0.2

    enemy_mat = np.zeros((5, 11), dtype=np.float32)
    combined_seen = [(True, e) for e in obs["visible_enemies"]] + [
        (False, e) for e in obs["last_seen_enemies"]
    ]
    combined_seen.sort(key=lambda pair: pair[1]["slot"])
    for idx, (is_vis_now, enemy) in enumerate(combined_seen[:5]):
        yaw_rad = np.deg2rad(float(enemy["yaw"]))
        pos = np.asarray(enemy["pos"], dtype=np.float32) / POS_SCALE
        vel = np.asarray(enemy["vel"], dtype=np.float32) / VEL_SCALE
        dt = float(enemy["time_since_seen_secs"])
        enemy_mat[idx] = np.array(
            [
                1.0 if is_vis_now else 0.0,
                1.0,
                pos[0],
                pos[1],
                pos[2],
                vel[0],
                vel[1],
                np.cos(yaw_rad),
                np.sin(yaw_rad),
                min(dt / 60.0, 2.0),
                float(np.exp(-dt / 5.0)),
            ],
            dtype=np.float32,
        )
        c = enemy.get("cell_idx")
        if c is not None and 0 <= c < num_cells:
            if is_vis_now:
                cell_feats[c, 2] += 0.2
            else:
                cell_feats[c, 3] = max(cell_feats[c, 3], float(np.exp(-dt / 5.0)))

    global_feat = np.concatenate([scalars, bomb_vec, ally_mat.ravel(), enemy_mat.ravel()])
    return global_feat, cell_feats


def zero_ally_angles_in_global_feats(global_feats: np.ndarray) -> np.ndarray:
    """Return a copy of `global_feats` with all 5 ally yaw (cos, sin) features zeroed out."""
    out = global_feats.copy()
    for idx in range(5):
        base = 15 + idx * 14
        out[..., base + 6] = 0.0
        out[..., base + 7] = 0.0
    return out


def ablate_ally_angles_sequences(sequences: Sequence[RoundSequence]) -> list[RoundSequence]:
    """Create a shallow-copied sequence list with teammate yaw angles ablated."""
    out: list[RoundSequence] = []
    for s in sequences:
        out.append(
            RoundSequence(
                match_id=s.match_id,
                map_name=s.map_name,
                round_num=s.round_num,
                observer_side=s.observer_side,
                round_elapsed_secs=s.round_elapsed_secs,
                is_silent=s.is_silent,
                global_feats=zero_ally_angles_in_global_feats(s.global_feats),
                cell_feats=s.cell_feats,
                unseen_cells=s.unseen_cells,
                unseen_dts=s.unseen_dts,
                uniform_probs=s.uniform_probs,
                diffusion_probs=s.diffusion_probs,
                bc_targets=s.bc_targets,
                bc_valid_mask=s.bc_valid_mask,
            )
        )
    return out


def _parse_single_shard(jsonl_path: Path, num_cells: int, cache_dir: Path | None) -> list[RoundSequence]:
    """Parse one match JSONL shard into RoundSequence objects, using per-match cache if fresh."""
    sig = (jsonl_path.name, jsonl_path.stat().st_size, jsonl_path.stat().st_mtime_ns)
    cache_file = (cache_dir / f"{jsonl_path.stem}.pkl") if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        try:
            with open(cache_file, "rb") as f:
                payload = pickle.load(f)
            if payload.get("num_cells") == num_cells and payload.get("signature") == sig:
                return payload["sequences"]
        except Exception:
            pass

    grouped: dict[tuple[str, int, str], list[dict]] = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            obs = row["obs"]
            key = (obs["match_id"], int(obs["round_num"]), obs["observer_side"])
            grouped.setdefault(key, []).append(row)

    sequences: list[RoundSequence] = []
    for (match_id, round_num, side), rows in sorted(grouped.items()):
        rows.sort(key=lambda r: int(r["obs"]["tick"]))
        g_list, c_list = [], []
        elapsed_list, silent_list = [], []
        u_cells, u_dts = [], []
        u_base, d_base = [], []
        bc_t, bc_m = [], []

        for r in rows:
            obs = r["obs"]
            gf, cf = encode_frame_features(r, num_cells=num_cells)
            g_list.append(gf)
            c_list.append(cf)
            elapsed_list.append(float(obs["round_elapsed_secs"]))

            kf = obs.get("kill_feed", [])
            cur_tick = int(obs["tick"])
            last_kill_tick = max((int(k["tick"]) for k in kf), default=None)
            dt_kill = ((cur_tick - last_kill_tick) / TICK_RATE_DEFAULT) if last_kill_tick is not None else 999.0
            is_sil = (len(obs["visible_enemies"]) == 0) and (dt_kill >= 5.0)
            silent_list.append(is_sil)

            tgt = r["target"]
            u_cells.append(list(tgt["unseen_enemy_cells"]))
            u_dts.append(list(tgt["unseen_time_since_seen_secs"]))
            u_base.append(np.asarray(tgt["uniform_baseline_probs"], dtype=np.float32))
            d_base.append(np.asarray(tgt["diffusion_baseline_probs"], dtype=np.float32))
            bc = tgt.get("bc_action")
            if bc is not None:
                bc_t.append(
                    np.array(
                        [
                            bc["move_vel_xy"][0] / VEL_SCALE,
                            bc["move_vel_xy"][1] / VEL_SCALE,
                            bc["dyaw_deg"] / 45.0,
                            bc["dpitch_deg"] / 20.0,
                            1.0 if bc["fired"] else 0.0,
                        ],
                        dtype=np.float32,
                    )
                )
                bc_m.append(True)
            else:
                bc_t.append(np.zeros(5, dtype=np.float32))
                bc_m.append(False)

        sequences.append(
            RoundSequence(
                match_id=match_id,
                map_name=rows[0]["obs"]["map_name"],
                round_num=round_num,
                observer_side=side,
                round_elapsed_secs=np.asarray(elapsed_list, dtype=np.float32),
                is_silent=np.asarray(silent_list, dtype=bool),
                global_feats=np.stack(g_list, axis=0),
                cell_feats=np.stack(c_list, axis=0),
                unseen_cells=u_cells,
                unseen_dts=u_dts,
                uniform_probs=np.stack(u_base, axis=0),
                diffusion_probs=np.stack(d_base, axis=0),
                bc_targets=np.stack(bc_t, axis=0),
                bc_valid_mask=np.asarray(bc_m, dtype=bool),
            )
        )

    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_cache = cache_file.with_suffix(".tmp")
        with open(tmp_cache, "wb") as f:
            pickle.dump({"num_cells": num_cells, "signature": sig, "sequences": sequences}, f)
        tmp_cache.replace(cache_file)

    return sequences


def load_round_sequences_jsonl(
    jsonl_paths: Sequence[str | Path],
    num_cells: int,
    cache_path: str | Path | None = None,
) -> list[RoundSequence]:
    """Load Rust-exported JSONL frame shards grouped into causal round sequences, with per-match caching."""
    from concurrent.futures import ProcessPoolExecutor

    resolved_paths = sorted(Path(p) for p in jsonl_paths)
    if not resolved_paths:
        return []

    cache_dir: Path | None = None
    if cache_path is not None:
        cp = Path(cache_path)
        cache_dir = cp if cp.suffix == "" else cp.parent / "per_match"

    if len(resolved_paths) >= 4:
        with ProcessPoolExecutor(max_workers=min(6, len(resolved_paths))) as pool:
            chunks = list(pool.map(_parse_single_shard, resolved_paths, [num_cells] * len(resolved_paths), [cache_dir] * len(resolved_paths)))
    else:
        chunks = [_parse_single_shard(p, num_cells, cache_dir) for p in resolved_paths]

    sequences: list[RoundSequence] = []
    for chunk in chunks:
        sequences.extend(chunk)
    return sequences


def split_sequences_by_match(
    sequences: Sequence[RoundSequence],
    val_frac: float = 0.15,
    test_frac: float = 0.20,
    seed: int = 42,
) -> tuple[list[RoundSequence], list[RoundSequence], list[RoundSequence]]:
    """Split round sequences strictly by match_id to prevent same-match leakage."""
    matches = sorted({s.match_id for s in sequences})
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(matches))
    n = len(perm)
    n_test = max(1, int(round(n * test_frac))) if n >= 3 else 0
    n_val = max(1, int(round(n * val_frac))) if n >= 4 else 0

    test_ids = set(perm[:n_test])
    val_ids = set(perm[n_test : n_test + n_val])
    train_ids = set(perm[n_test + n_val :])

    train = [s for s in sequences if s.match_id in train_ids]
    val = [s for s in sequences if s.match_id in val_ids]
    test = [s for s in sequences if s.match_id in test_ids]
    return train, val, test


class BeliefSequenceDataset(Dataset):
    """PyTorch Dataset yielding padded round sequences with soft multi-enemy cell targets."""

    def __init__(self, sequences: Sequence[RoundSequence], num_cells: int):
        self.sequences = list(sequences)
        self.num_cells = num_cells

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> dict:
        seq = self.sequences[idx]
        t_len = seq.global_feats.shape[0]
        target_dist = np.zeros((t_len, self.num_cells), dtype=np.float32)
        valid_mask = np.zeros(t_len, dtype=np.float32)

        for t, cells in enumerate(seq.unseen_cells):
            if cells:
                w = 1.0 / len(cells)
                for c in cells:
                    if 0 <= c < self.num_cells:
                        target_dist[t, c] += w
                valid_mask[t] = 1.0

        return {
            "global_feats": torch.from_numpy(seq.global_feats),
            "cell_feats": torch.from_numpy(seq.cell_feats),
            "target_dist": torch.from_numpy(target_dist),
            "valid_mask": torch.from_numpy(valid_mask),
            "bc_targets": torch.from_numpy(seq.bc_targets),
            "bc_valid_mask": torch.from_numpy(seq.bc_valid_mask.astype(np.float32)),
        }


def collate_round_sequences(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Pad variable-length round sequences into a single batch."""
    max_t = max(item["global_feats"].shape[0] for item in batch)
    bsz = len(batch)
    d_global = batch[0]["global_feats"].shape[1]
    n_cells = batch[0]["cell_feats"].shape[1]
    d_cell = batch[0]["cell_feats"].shape[2]

    g_pad = torch.zeros((bsz, max_t, d_global), dtype=torch.float32)
    c_pad = torch.zeros((bsz, max_t, n_cells, d_cell), dtype=torch.float32)
    t_pad = torch.zeros((bsz, max_t, n_cells), dtype=torch.float32)
    m_pad = torch.zeros((bsz, max_t), dtype=torch.float32)
    bc_pad = torch.zeros((bsz, max_t, 5), dtype=torch.float32)
    bcm_pad = torch.zeros((bsz, max_t), dtype=torch.float32)

    for b, item in enumerate(batch):
        t = item["global_feats"].shape[0]
        g_pad[b, :t] = item["global_feats"]
        c_pad[b, :t] = item["cell_feats"]
        t_pad[b, :t] = item["target_dist"]
        m_pad[b, :t] = item["valid_mask"]
        bc_pad[b, :t] = item["bc_targets"]
        bcm_pad[b, :t] = item["bc_valid_mask"]

    return {
        "global_feats": g_pad,
        "cell_feats": c_pad,
        "target_dist": t_pad,
        "valid_mask": m_pad,
        "bc_targets": bc_pad,
        "bc_valid_mask": bcm_pad,
    }
