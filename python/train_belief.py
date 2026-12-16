from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from cs2_belief.dataset import (
    BeliefSequenceDataset,
    collate_round_sequences,
    load_round_sequences_jsonl,
    split_sequences_by_match,
)
from cs2_belief.metrics import (
    apply_temperature_to_logits,
    apply_visibility_mask,
    evaluate_per_match,
    evaluate_predictions,
    fit_temperature_on_logits,
    paired_match_bootstrap,
)
from cs2_belief.models import (
    BeliefGRU,
    BeliefTransformer,
    EmpiricalSideTimePrior,
    belief_cross_entropy_loss,
    predict_belief_sequences,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Slice 1 belief model (GRU or Transformer).")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--map-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--arch", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    num_cells = len(map_meta["cell_centroids"])
    shard_paths = sorted(args.shards_dir.glob("*.jsonl"))
    cache_path = args.cache_path or (args.shards_dir.parent / "cache" / "sequences_cache.pkl")
    sequences = load_round_sequences_jsonl(shard_paths, num_cells=num_cells, cache_path=cache_path)
    if not sequences:
        raise RuntimeError(f"No sequences loaded from {args.shards_dir}")

    train_seqs, val_seqs, test_seqs = split_sequences_by_match(
        sequences, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed
    )
    print(f"Split rounds -> train: {len(train_seqs)}, val: {len(val_seqs)}, test: {len(test_seqs)}", flush=True)

    train_ds = BeliefSequenceDataset(train_seqs, num_cells=num_cells)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_round_sequences,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_dim = train_seqs[0].global_feats.shape[1]
    if args.arch == "gru":
        model = BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=args.hidden_dim)
    else:
        model = BeliefTransformer(global_dim=global_dim, num_cells=num_cells, d_model=args.hidden_dim)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    best_val_nll = float("inf")
    best_path = args.out_dir / f"belief_{args.arch}_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for batch in train_loader:
            opt.zero_grad()
            log_probs = model(
                batch["global_feats"].to(device),
                batch["cell_feats"].to(device),
            )
            loss = belief_cross_entropy_loss(
                log_probs,
                batch["target_dist"].to(device),
                batch["valid_mask"].to(device),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            steps += 1

        val_msg = ""
        if val_seqs:
            val_probs = predict_belief_sequences(model, val_seqs, num_cells=num_cells, device=device)
            val_cells = [c for s in val_seqs for c in s.unseen_cells]
            val_dts = [d for s in val_seqs for d in s.unseen_dts]
            val_eval = evaluate_predictions(val_probs, val_cells, val_dts)
            val_nll = val_eval["nll"]
            val_msg = f" | val_nll={val_nll:.4f} val_nt_ece={val_eval['ece_nontrivial_counts']:.4f}"
            if val_nll < best_val_nll:
                best_val_nll = val_nll
                torch.save(model.state_dict(), best_path)
        else:
            torch.save(model.state_dict(), best_path)

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | train_loss={total_loss / max(steps, 1):.4f}{val_msg}", flush=True)

    if test_seqs and best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        temperature = 1.0
        if val_seqs:
            val_logits = predict_belief_sequences(model, val_seqs, num_cells=num_cells, device=device, return_logits=True)
            val_vis = np.concatenate([s.cell_feats[:, :, 0] for s in val_seqs], axis=0)
            val_cells = [c for s in val_seqs for c in s.unseen_cells]
            temperature = fit_temperature_on_logits(val_logits, val_cells, val_vis)

        test_logits = predict_belief_sequences(model, test_seqs, num_cells=num_cells, device=device, return_logits=True)
        test_vis = np.concatenate([s.cell_feats[:, :, 0] for s in test_seqs], axis=0)
        cal_probs = apply_temperature_to_logits(test_logits, temperature, test_vis)

        prior = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_seqs)
        prior_probs = prior.predict_sequences(test_seqs)
        unif_probs = apply_visibility_mask(np.concatenate([s.uniform_probs for s in test_seqs], axis=0), test_vis)
        diff_probs = apply_visibility_mask(np.concatenate([s.diffusion_probs for s in test_seqs], axis=0), test_vis)

        test_cells = [c for s in test_seqs for c in s.unseen_cells]
        test_dts = [d for s in test_seqs for d in s.unseen_dts]
        test_matches = [s.match_id for s in test_seqs for _ in s.unseen_cells]

        p_res = evaluate_predictions(prior_probs, test_cells, test_dts)
        u_res = evaluate_predictions(unif_probs, test_cells, test_dts)
        d_res = evaluate_predictions(diff_probs, test_cells, test_dts)
        m_res = evaluate_predictions(cal_probs, test_cells, test_dts)

        print(f"\n=== HELD-OUT TEST EVALUATION (Val Temperature T={temperature:.3f}) ===")
        for name, res in [("Uniform", u_res), ("Diffusion", d_res), ("EmpPrior", p_res), ("Model(Cal)", m_res)]:
            s015 = res["stratified_by_time_since_seen"]["0-15s"]["nll"]
            snev = res["stratified_by_time_since_seen"]["never_seen"]["nll"]
            print(
                f"{name:<11} | NLL={res['nll']:.4f} | 0-15s={s015:.4f} | never={snev:.4f} | "
                f"nt_cnt_ECE={res['ece_nontrivial_counts']:.4f}"
            )

        n_test_matches = len(set(test_matches))
        if n_test_matches >= 10:
            boot_p = paired_match_bootstrap(test_matches, m_res["frame_nlls"], p_res["frame_nlls"])
            print(
                f"Bootstrap vs EmpPrior ({n_test_matches} matches): "
                f"{boot_p.mean_diff:+.4f} [{boot_p.ci_low:+.4f}, {boot_p.ci_high:+.4f}] (p={boot_p.p_value:.4f})"
            )
        else:
            print(f"Per-match breakdown (n_matches={n_test_matches} < 10; bootstrap CIs omitted):")
            pm = evaluate_per_match(test_matches, cal_probs, test_cells, test_dts)
            pm_p = evaluate_per_match(test_matches, prior_probs, test_cells, test_dts)
            for mid in pm:
                print(
                    f"  {mid}: Model NLL={pm[mid]['nll']:.4f} (0-15s={pm[mid]['nll_0_15s']:.4f}) | "
                    f"EmpPrior NLL={pm_p[mid]['nll']:.4f} (0-15s={pm_p[mid]['nll_0_15s']:.4f})"
                )


if __name__ == "__main__":
    main()
