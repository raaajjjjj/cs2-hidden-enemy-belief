from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cs2_belief.dataset import (
    BeliefSequenceDataset,
    collate_round_sequences,
    load_round_sequences_jsonl,
    split_sequences_by_match,
)
from cs2_belief.models import BehaviorCloningBaseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Slice 1 Behavior Cloning sanity-check baseline.")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--map-json", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    num_cells = len(map_meta["cell_centroids"])
    sequences = load_round_sequences_jsonl(sorted(args.shards_dir.glob("*.jsonl")), num_cells=num_cells)
    train_seqs, _, test_seqs = split_sequences_by_match(sequences, seed=args.seed)

    train_loader = DataLoader(
        BeliefSequenceDataset(train_seqs, num_cells=num_cells),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_round_sequences,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BehaviorCloningBaseline(global_dim=train_seqs[0].global_feats.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            g = batch["global_feats"].to(device)
            tgt = batch["bc_targets"].to(device)
            mask = batch["bc_valid_mask"].to(device)
            pred_cont, fire_logit = model(g)

            mse = ((pred_cont - tgt[..., :4]) ** 2).mean(dim=-1)
            bce = F.binary_cross_entropy_with_logits(fire_logit, tgt[..., 4], reduction="none")
            loss = ((mse + 0.5 * bce) * mask).sum() / mask.sum().clamp(min=1.0)

            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"BC Epoch {epoch:02d}/{args.epochs:02d} | train_loss={np.mean(losses):.4f}")

    if test_seqs:
        model.eval()
        test_loader = DataLoader(
            BeliefSequenceDataset(test_seqs, num_cells=num_cells),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_round_sequences,
        )
        test_losses = []
        with torch.no_grad():
            for batch in test_loader:
                g = batch["global_feats"].to(device)
                tgt = batch["bc_targets"].to(device)
                mask = batch["bc_valid_mask"].to(device)
                pred_cont, fire_logit = model(g)
                mse = ((pred_cont - tgt[..., :4]) ** 2).mean(dim=-1)
                bce = F.binary_cross_entropy_with_logits(fire_logit, tgt[..., 4], reduction="none")
                test_losses.append(float((((mse + 0.5 * bce) * mask).sum() / mask.sum().clamp(min=1.0)).item()))
        print(f"BC Held-out Test Loss: {np.mean(test_losses):.4f}")


if __name__ == "__main__":
    main()
