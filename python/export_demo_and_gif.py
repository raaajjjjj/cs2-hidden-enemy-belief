"""Export held-out OOF Mirage rounds for interactive web demo and render radar-overlaid GIF/PNG."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from cs2_belief.dataset import RoundSequence, encode_frame_features, load_round_sequences_jsonl
from cs2_belief.metrics import apply_temperature_to_logits, apply_visibility_mask, unseen_enemy_nll
from cs2_belief.models import BeliefGRU, EmpiricalSideTimePrior
from run_kfold_gate import make_match_folds

POS_X = -3230.0
POS_Y = 1713.0
RADAR_SCALE = 5.0


def world_to_radar(xy: np.ndarray) -> np.ndarray:
    px = (xy[..., 0] - POS_X) / RADAR_SCALE
    py = (POS_Y - xy[..., 1]) / RADAR_SCALE
    return np.stack([px, py], axis=-1)


def load_raw_round_frames(jsonl_path: Path, round_num: int, side: str) -> list[dict]:
    rows = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            obs = row["obs"]
            if int(obs["round_num"]) == round_num and obs["observer_side"] == side:
                rows.append(row)
    rows.sort(key=lambda r: int(r["obs"]["tick"]))
    return rows


def main() -> None:
    map_meta = json.loads(Path("data/processed/maps/de_mirage_cells.json").read_text(encoding="utf-8"))
    centroids = np.asarray(map_meta["cell_centroids"], dtype=np.float32)
    radar_cells = world_to_radar(centroids)
    num_cells = len(centroids)

    shards = sorted(Path("data/processed/shards").glob("*.jsonl"))
    cache_path = Path("data/processed/cache/per_match")
    sequences = load_round_sequences_jsonl(shards, num_cells=num_cells, cache_path=cache_path)
    folds = make_match_folds(sequences, n_folds=5, seed=42)
    test_ids = set(folds[0])
    train_val_seqs = [s for s in sequences if s.match_id not in test_ids]

    prior = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_val_seqs)
    oof_dir = Path("outputs/gru_30m_oof")
    summary = json.loads((oof_dir / "oof_summary.json").read_text(encoding="utf-8"))
    temps = summary["fold_temperatures"][0]

    # Load 3-seed Fold 0 GRU models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_dim = sequences[0].global_feats.shape[1]
    models = []
    for s_idx in range(len(temps)):
        ckpt = oof_dir / f"fold0_seed{s_idx}_gru_best.pt"
        if not ckpt.exists() and s_idx == 0:
            ckpt = oof_dir / "fold0_gru_best.pt"
        m = BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=128).to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device))
        m.eval()
        models.append(m)

    # Select 3 diverse held-out rounds from Fold 0 with active dynamic tracking
    fold0_seqs = [s for s in sequences if s.match_id in test_ids]
    chosen: list[RoundSequence] = []
    seen_matches = set()
    for s in fold0_seqs:
        if s.match_id in seen_matches:
            continue
        if 180 <= s.global_feats.shape[0] <= 520 and sum(len(dts) for dts in s.unseen_dts if any(dt is not None and dt < 5.0 for dt in dts)) >= 25:
            chosen.append(s)
            seen_matches.add(s.match_id)
        if len(chosen) >= 3:
            break
    if not chosen:
        chosen = fold0_seqs[:3]

    exported_rounds = []
    for seq in chosen:
        g_t = torch.from_numpy(seq.global_feats).unsqueeze(0).to(device)
        c_t = torch.from_numpy(seq.cell_feats).unsqueeze(0).to(device)
        vis_mask = seq.cell_feats[:, :, 0]
        probs_seeds = []
        with torch.no_grad():
            for m, temp in zip(models, temps):
                logits = m.forward_logits(g_t, c_t).squeeze(0).cpu().numpy()
                probs_seeds.append(apply_temperature_to_logits(logits, temp, vis_mask))
        gru_probs = np.mean(probs_seeds, axis=0)
        prior_probs = prior.predict_sequences([seq])
        diff_probs = seq.diffusion_probs

        raw_rows = load_raw_round_frames(Path(f"data/processed/shards/{seq.match_id}.jsonl"), seq.round_num, seq.observer_side)

        # Subsample to 2 Hz (every 4th frame of 8 Hz) for crisp interactive web payload
        frames_out = []
        for t_idx in range(0, len(raw_rows), 4):
            row = raw_rows[t_idx]
            obs = row["obs"]
            tgt = row["target"]
            uc = tgt["unseen_enemy_cells"]
            gru_nll = unseen_enemy_nll(gru_probs[t_idx], uc)
            pri_nll = unseen_enemy_nll(prior_probs[t_idx], uc)
            dif_nll = unseen_enemy_nll(diff_probs[t_idx], uc)

            allies_xy = [
                world_to_radar(np.array(a["pos"][:2])).round(1).tolist()
                for a in obs["allies"] if a["alive"]
            ]
            vis_enemies_xy = [
                world_to_radar(np.array(e["pos"][:2])).round(1).tolist()
                for e in obs["visible_enemies"]
            ]
            unseen_xy = [
                world_to_radar(np.array(pos[:2])).round(1).tolist()
                for pos in tgt["unseen_enemy_positions"]
            ]
            smokes_xy = [
                world_to_radar(np.array(sm["center"][:2])).round(1).tolist()
                for sm in obs["active_smokes"]
            ]
            last_seen_xy = [
                {
                    "xy": world_to_radar(np.array(e["pos"][:2])).round(1).tolist(),
                    "dt": round(float(e["time_since_seen_secs"]), 1),
                }
                for e in obs["last_seen_enemies"]
            ]
            bomb_xy = None
            bomb_status = "Unknown"
            bs = obs["bomb_state"]
            if isinstance(bs, dict):
                if "CarriedByAlly" in bs:
                    bomb_status = "Ally"
                    bomb_xy = world_to_radar(np.array(bs["CarriedByAlly"]["pos"][:2])).round(1).tolist()
                elif "DroppedVisible" in bs:
                    bomb_status = "Dropped"
                    bomb_xy = world_to_radar(np.array(bs["DroppedVisible"]["pos"][:2])).round(1).tolist()
                elif "Planted" in bs:
                    bomb_status = f"Planted ({bs['Planted']['time_since_plant_secs']:.0f}s)"
                    bomb_xy = world_to_radar(np.array(bs["Planted"]["pos"][:2])).round(1).tolist()

            frames_out.append(
                {
                    "t": round(float(obs["round_elapsed_secs"]), 1),
                    "k": len(uc),
                    "gru_nll": None if np.isnan(gru_nll) else round(gru_nll, 3),
                    "prior_nll": None if np.isnan(pri_nll) else round(pri_nll, 3),
                    "diff_nll": None if np.isnan(dif_nll) else round(dif_nll, 3),
                    "gru_p": np.round(gru_probs[t_idx], 4).tolist(),
                    "prior_p": np.round(prior_probs[t_idx], 4).tolist(),
                    "diff_p": np.round(diff_probs[t_idx], 4).tolist(),
                    "vis_mask": [int(v) for v in vis_mask[t_idx]],
                    "allies": allies_xy,
                    "vis_enemies": vis_enemies_xy,
                    "unseen_enemies": unseen_xy,
                    "last_seen": last_seen_xy,
                    "smokes": smokes_xy,
                    "bomb_status": bomb_status,
                    "bomb_xy": bomb_xy,
                }
            )

        exported_rounds.append(
            {
                "id": f"{seq.match_id} · R{seq.round_num} ({seq.observer_side})",
                "match_id": seq.match_id,
                "round_num": seq.round_num,
                "side": seq.observer_side,
                "frames": frames_out,
            }
        )

    demo_payload = {
        "map": "de_mirage",
        "radar_size": 1024,
        "cells": np.round(radar_cells, 1).tolist(),
        "rounds": exported_rounds,
    }
    demo_path = Path("docs/demo/sample_rounds.json")
    demo_path.write_text(json.dumps(demo_payload), encoding="utf-8")
    print(f"Saved {len(exported_rounds)} interactive rounds to {demo_path} ({demo_path.stat().st_size / 1024:.1f} KB)")

    # Render radar-overlaid 4-panel PNG & animated side-by-side GIF from Round 0
    radar_img = np.asarray(Image.open("docs/demo/de_mirage.png"))
    r0 = exported_rounds[0]
    frames = r0["frames"]

    # 1. 4-panel static radar figure
    panel_idxs = np.linspace(int(0.10 * len(frames)), int(0.88 * len(frames)), 4, dtype=int)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.8), sharex=True, sharey=True)
    vmax = 0.14
    cmap = plt.get_cmap("inferno")
    norm = plt.Normalize(vmin=0.0, vmax=vmax)
    for ax, fi in zip(axes, panel_idxs):
        fr = frames[fi]
        ax.imshow(radar_img)
        p = np.asarray(fr["gru_p"])
        rgba = cmap(norm(p))
        rgba[:, 3] = np.where(p < 0.004, 0.0, np.clip(0.18 + 0.72 * (p / vmax) ** 0.65, 0.0, 0.90))
        ax.scatter(radar_cells[:, 0], radar_cells[:, 1], color=rgba, s=110, edgecolors="none")
        if fr["smokes"]:
            sm = np.asarray(fr["smokes"])
            ax.scatter(sm[:, 0], sm[:, 1], s=420, facecolors="lightgray", edgecolors="white", alpha=0.45, label="Smoke")
        if fr["allies"]:
            al = np.asarray(fr["allies"])
            ax.scatter(al[:, 0], al[:, 1], c="cyan", marker="^", s=75, edgecolors="black", label="Allies")
        if fr["unseen_enemies"]:
            ue = np.asarray(fr["unseen_enemies"])
            ax.scatter(ue[:, 0], ue[:, 1], c="#39ff14", marker="x", s=95, linewidths=2.3, label="True unseen")
        ax.set_xlim(90, 960)
        ax.set_ylim(890, 130)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {fr['t']:.1f}s | K={fr['k']} | GRU NLL={fr['gru_nll']:.2f}")

    seen_labels: dict[str, object] = {}
    for ax in axes:
        for h, lbl in zip(*ax.get_legend_handles_labels()):
            if lbl not in seen_labels:
                seen_labels[lbl] = h
    if seen_labels:
        fig.legend(list(seen_labels.values()), list(seen_labels.keys()), loc="upper right", ncol=3)
    sm_cbar = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm_cbar.set_array([])
    fig.colorbar(sm_cbar, ax=axes, shrink=0.82, label="Predicted unseen enemy probability")
    fig.suptitle(f"3-Seed OOF BeliefGRU over Mirage Radar — {r0['id']}", fontsize=12)
    fig.savefig("docs/figures/heatmap_over_time.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Animated GIF comparing BeliefGRU vs Empirical Side x Time Prior
    gif_frames = []
    step = max(1, len(frames) // 48)
    for fi in range(0, len(frames), step):
        fr = frames[fi]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 5.2))
        for ax, probs_key, title_prefix, nll_val in [
            (ax1, "gru_p", "BeliefGRU (Calibrated)", fr["gru_nll"]),
            (ax2, "prior_p", "Empirical Side x Time Prior", fr["prior_nll"]),
        ]:
            ax.imshow(radar_img)
            p = np.asarray(fr[probs_key])
            rgba = cmap(norm(p))
            rgba[:, 3] = np.where(p < 0.004, 0.0, np.clip(0.18 + 0.72 * (p / vmax) ** 0.65, 0.0, 0.90))
            ax.scatter(radar_cells[:, 0], radar_cells[:, 1], color=rgba, s=95, edgecolors="none")
            if fr["smokes"]:
                sm = np.asarray(fr["smokes"])
                ax.scatter(sm[:, 0], sm[:, 1], s=360, facecolors="lightgray", edgecolors="white", alpha=0.45)
            if fr["allies"]:
                al = np.asarray(fr["allies"])
                ax.scatter(al[:, 0], al[:, 1], c="cyan", marker="^", s=65, edgecolors="black")
            if fr["unseen_enemies"]:
                ue = np.asarray(fr["unseen_enemies"])
                ax.scatter(ue[:, 0], ue[:, 1], c="#39ff14", marker="x", s=85, linewidths=2.2)
            ax.set_xlim(90, 960)
            ax.set_ylim(890, 130)
            ax.set_xticks([])
            ax.set_yticks([])
            nll_txt = f"{nll_val:.2f}" if nll_val is not None else "n/a"
            ax.set_title(f"{title_prefix}\nNLL = {nll_txt}", fontsize=10)

        fig.suptitle(f"{r0['id']} | t = {fr['t']:.1f}s | Unseen K = {fr['k']} | Bomb: {fr['bomb_status']}", fontsize=11)
        fig.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        gif_frames.append(Image.fromarray(rgba[..., :3]))
        plt.close(fig)

    gif_path = Path("docs/figures/mirage_belief_round.gif")
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=220,
        loop=0,
        optimize=True,
    )
    print(f"Saved animated GIF ({len(gif_frames)} frames) to {gif_path} ({gif_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
