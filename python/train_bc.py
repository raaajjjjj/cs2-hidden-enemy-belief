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
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    num_cells = len(map_meta["cell_centroids"])
    cache_path = args.cache_path or (args.shards_dir.parent / "cache" / "per_match")
    sequences = load_round_sequences_jsonl(sorted(args.shards_dir.glob("*.jsonl")), num_cells=num_cells, cache_path=cache_path)
    train_seqs, _, test_seqs = split_sequences_by_match(sequences, seed=args.seed)
    print(f"BC Split -> train rounds: {len(train_seqs)}, test rounds: {len(test_seqs)}", flush=True)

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
        print(f"BC Epoch {epoch:02d}/{args.epochs:02d} | train_loss={np.mean(losses):.4f}", flush=True)

    if test_seqs:
        model.eval()
        test_loader = DataLoader(
            BeliefSequenceDataset(test_seqs, num_cells=num_cells),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_round_sequences,
        )
        valid_total = 0.0
        sum_loss, sum_move, sum_aim, sum_fire = 0.0, 0.0, 0.0, 0.0
        with torch.no_grad():
            for batch in test_loader:
                g = batch["global_feats"].to(device)
                tgt = batch["bc_targets"].to(device)
                mask = batch["bc_valid_mask"].to(device)
                pred_cont, fire_logit = model(g)
                m_cnt = float(mask.sum().item())
                if m_cnt <= 0.0:
                    continue
                valid_total += m_cnt
                move_mse = (((pred_cont[..., :2] - tgt[..., :2]) ** 2).mean(dim=-1) * mask).sum()
                aim_mse = (((pred_cont[..., 2:4] - tgt[..., 2:4]) ** 2).mean(dim=-1) * mask).sum()
                mse = ((pred_cont - tgt[..., :4]) ** 2).mean(dim=-1)
                bce_raw = F.binary_cross_entropy_with_logits(fire_logit, tgt[..., 4], reduction="none")
                sum_move += float(move_mse.item())
                sum_aim += float(aim_mse.item())
                sum_fire += float((bce_raw * mask).sum().item())
                sum_loss += float(((mse + 0.5 * bce_raw) * mask).sum().item())

        denom = max(valid_total, 1.0)
        gru_metrics = {
            "n_valid_frames": int(valid_total),
            "total": round(sum_loss / denom, 6),
            "move_mse": round(sum_move / denom, 6),
            "aim_mse": round(sum_aim / denom, 6),
            "fire_bce": round(sum_fire / denom, 6),
        }
        trivial = compute_bc_trivial_baselines(train_seqs, test_seqs)
        print(
            f"BC Trivial Zero  | total={trivial['zero']['total']:.4f} | "
            f"move_mse={trivial['zero']['move_mse']:.4f} | aim_mse={trivial['zero']['aim_mse']:.4f} | "
            f"fire_bce={trivial['zero']['fire_bce']:.4f}",
            flush=True,
        )
        print(
            f"BC Train-Mean    | total={trivial['train_mean']['total']:.4f} | "
            f"move_mse={trivial['train_mean']['move_mse']:.4f} | aim_mse={trivial['train_mean']['aim_mse']:.4f} | "
            f"fire_bce={trivial['train_mean']['fire_bce']:.4f}",
            flush=True,
        )
        print(
            f"BC Held-out Test | total={gru_metrics['total']:.4f} | "
            f"move_mse={gru_metrics['move_mse']:.4f} | aim_mse={gru_metrics['aim_mse']:.4f} | "
            f"fire_bce={gru_metrics['fire_bce']:.4f}",
            flush=True,
        )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "seed": args.seed,
                "epochs": args.epochs,
                "n_train_rounds": len(train_seqs),
                "n_test_rounds": len(test_seqs),
                "zero": trivial["zero"],
                "train_mean": trivial["train_mean"],
                "gru": gru_metrics,
            }
            args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def compute_bc_trivial_baselines(train_seqs, test_seqs) -> dict[str, dict]:
    """Evaluate zero and train-mean constant predictors under the exact BC frame-weighted objective."""
    train_valid = np.concatenate([s.bc_targets[s.bc_valid_mask] for s in train_seqs], axis=0)
    test_valid = np.concatenate([s.bc_targets[s.bc_valid_mask] for s in test_seqs], axis=0)
    mean_vec = train_valid.mean(axis=0)
    p_fire = float(np.clip(mean_vec[4], 1e-6, 1.0 - 1e-6))
    mean_fire_logit = float(np.log(p_fire / (1.0 - p_fire)))

    def _eval_const(pred_cont_4: np.ndarray, fire_logit: float) -> dict:
        diff_move = ((test_valid[:, :2] - pred_cont_4[:2]) ** 2).mean(axis=-1)
        diff_aim = ((test_valid[:, 2:4] - pred_cont_4[2:4]) ** 2).mean(axis=-1)
        mse = ((test_valid[:, :4] - pred_cont_4[:4]) ** 2).mean(axis=-1)
        # Stable softplus BCE with scalar logit: max(z, 0) - z*y + log(1 + exp(-|z|))
        y = test_valid[:, 4]
        bce = np.maximum(fire_logit, 0.0) - fire_logit * y + np.log1p(np.exp(-abs(fire_logit)))
        total = mse + 0.5 * bce
        return {
            "n_valid_frames": int(len(test_valid)),
            "total": round(float(np.mean(total)), 6),
            "move_mse": round(float(np.mean(diff_move)), 6),
            "aim_mse": round(float(np.mean(diff_aim)), 6),
            "fire_bce": round(float(np.mean(bce)), 6),
        }

    return {
        "zero": _eval_const(np.zeros(4, dtype=np.float64), 0.0),
        "train_mean": _eval_const(mean_vec[:4].astype(np.float64), mean_fire_logit),
    }


if __name__ == "__main__":
    main()
