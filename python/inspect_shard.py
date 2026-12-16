"""Inspect a processed shard directory and print Uniform vs Navmesh Diffusion baseline metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cs2_belief.dataset import load_round_sequences_jsonl
from cs2_belief.metrics import evaluate_predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize processed shards and baseline metrics.")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--map-json", type=Path, required=True)
    args = parser.parse_args()

    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    num_cells = len(map_meta["cell_centroids"])
    shard_paths = sorted(args.shards_dir.glob("*.jsonl"))
    seqs = load_round_sequences_jsonl(shard_paths, num_cells=num_cells)
    if not seqs:
        raise RuntimeError(f"No sequences found in {args.shards_dir}")

    unif = np.concatenate([s.uniform_probs for s in seqs], axis=0)
    diff = np.concatenate([s.diffusion_probs for s in seqs], axis=0)
    cells = [c for s in seqs for c in s.unseen_cells]
    dts = [d for s in seqs for d in s.unseen_dts]

    u_res = evaluate_predictions(unif, cells, dts)
    d_res = evaluate_predictions(diff, cells, dts)

    print(
        f"Sequences: {len(seqs)} | Frames: {u_res['n_frames']} | "
        f"Cells: {num_cells} | GlobalDim: {seqs[0].global_feats.shape[1]}"
    )
    print(f"Uniform   | NLL={u_res['nll']:.4f} | Brier={u_res['brier']:.5f} | ECE={u_res['ece']:.4f}")
    print(f"Diffusion | NLL={d_res['nll']:.4f} | Brier={d_res['brier']:.5f} | ECE={d_res['ece']:.4f}")
    print("Stratified by time since last seen:")
    for bucket, u_info in u_res["stratified_by_time_since_seen"].items():
        d_info = d_res["stratified_by_time_since_seen"][bucket]
        print(
            f"  {bucket:<10} count={d_info['count']:>6} | "
            f"Uniform NLL={u_info['nll']:.4f} | Diffusion NLL={d_info['nll']:.4f}"
        )


if __name__ == "__main__":
    main()
