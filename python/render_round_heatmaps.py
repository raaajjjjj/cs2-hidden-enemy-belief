"""Render a multi-frame heatmap-over-time sequence for a held-out OOF round."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from cs2_belief.dataset import POS_SCALE, load_round_sequences_jsonl
from cs2_belief.metrics import apply_temperature_to_logits
from cs2_belief.models import BeliefGRU
from run_kfold_gate import make_match_folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Slice 1 heatmap-over-time sequence for an OOF round.")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--map-json", type=Path, required=True)
    parser.add_argument("--oof-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--out-path", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-panels", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    centroids = np.asarray(map_meta["cell_centroids"], dtype=np.float32)
    num_cells = len(centroids)

    cache_path = args.cache_path or (args.shards_dir.parent / "cache" / "per_match")
    sequences = load_round_sequences_jsonl(sorted(args.shards_dir.glob("*.jsonl")), num_cells=num_cells, cache_path=cache_path)
    folds = make_match_folds(sequences, n_folds=5, seed=args.seed)
    test_ids = set(folds[args.fold])
    summary = json.loads((args.oof_dir / "oof_summary.json").read_text(encoding="utf-8"))
    temps = summary["fold_temperatures"][args.fold]

    # Pick an active mid-length round from Fold `args.fold` with >= 60 frames and dynamic sightings.
    candidates = [
        s for s in sequences
        if s.match_id in test_ids
        and s.global_feats.shape[0] >= 120
        and any(dt is not None and dt < 10.0 for dts in s.unseen_dts for dt in dts)
    ]
    seq = candidates[0] if candidates else [s for s in sequences if s.match_id in test_ids][0]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_dim = seq.global_feats.shape[1]
    g_t = torch.from_numpy(seq.global_feats).unsqueeze(0).to(device)
    c_t = torch.from_numpy(seq.cell_feats).unsqueeze(0).to(device)

    probs_per_seed = []
    vis_mask = seq.cell_feats[:, :, 0]
    for s_idx, temp in enumerate(temps):
        ckpt = args.oof_dir / f"fold{args.fold}_seed{s_idx}_gru_best.pt"
        if not ckpt.exists() and s_idx == 0:
            ckpt = args.oof_dir / f"fold{args.fold}_gru_best.pt"
        model = BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=128).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()
        with torch.no_grad():
            logits = model.forward_logits(g_t, c_t).squeeze(0).cpu().numpy()
        probs_per_seed.append(apply_temperature_to_logits(logits, temp, vis_mask))

    ens_probs = np.mean(probs_per_seed, axis=0)
    t_len = ens_probs.shape[0]
    indices = np.linspace(int(0.1 * t_len), int(0.85 * t_len), args.n_panels, dtype=int)

    fig, axes = plt.subplots(1, args.n_panels, figsize=(4.5 * args.n_panels, 4.6), sharex=True, sharey=True)
    if args.n_panels == 1:
        axes = [axes]

    vmax = float(np.quantile(ens_probs[indices], 0.995))
    sc = None
    for ax, t_idx in zip(axes, indices):
        p = ens_probs[t_idx]
        sc = ax.scatter(centroids[:, 0], centroids[:, 1], c=p, cmap="inferno", s=42, vmin=0.0, vmax=max(vmax, 0.05), alpha=0.9)

        # Decode ally positions from global_feats (5 slots x 14 dims starting at idx 15)
        ally_xy = []
        gf = seq.global_feats[t_idx]
        for slot in range(5):
            base = 15 + slot * 14
            if gf[base] > 0.5:
                ally_xy.append([gf[base + 1] * POS_SCALE, gf[base + 2] * POS_SCALE])
        if ally_xy:
            arr = np.asarray(ally_xy)
            ax.scatter(arr[:, 0], arr[:, 1], c="cyan", marker="^", s=70, edgecolors="black", label="Allies")

        uc = seq.unseen_cells[t_idx]
        if uc:
            upos = centroids[np.asarray(uc, dtype=np.int64)]
            ax.scatter(upos[:, 0], upos[:, 1], c="lime", marker="x", s=85, linewidths=2.2, label="Unseen enemies")

        elapsed = float(seq.round_elapsed_secs[t_idx])
        ax.set_title(f"t = {elapsed:.1f}s (K={len(uc)})")
        ax.set_aspect("equal")
        ax.set_xlabel("X")

    axes[0].set_ylabel("Y (Hammer units)")
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper right")
    if sc is not None:
        fig.colorbar(sc, ax=axes, shrink=0.82, label="Predicted unseen enemy probability")
    fig.suptitle(f"Mirage OOF Belief Heatmap Over Time — {seq.match_id} (R{seq.round_num}, {seq.observer_side})", fontsize=11)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap sequence to {args.out_path}")


if __name__ == "__main__":
    main()
