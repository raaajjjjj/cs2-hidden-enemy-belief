"""5-fold match-grouped OOF training, calibration, shuffle null, and Go/No-Go gate evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from cs2_belief.dataset import (
    BeliefSequenceDataset,
    RoundSequence,
    ablate_ally_angles_sequences,
    collate_round_sequences,
    load_round_sequences_jsonl,
)
from cs2_belief.metrics import (
    apply_temperature_to_logits,
    apply_visibility_mask,
    elapsed_time_bin,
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
from cs2_belief.visualize import plot_reliability_diagram


def make_match_folds(
    sequences: Sequence[RoundSequence],
    n_folds: int = 5,
    seed: int = 42,
) -> list[list[str]]:
    """Deterministically partition unique match_ids into `n_folds` balanced folds."""
    matches = sorted({s.match_id for s in sequences})
    if len(matches) < n_folds:
        raise ValueError(f"Need at least {n_folds} matches for {n_folds}-fold CV, got {len(matches)}.")
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(matches))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for i, mid in enumerate(perm):
        folds[i % n_folds].append(str(mid))
    return folds


def _sort_by_length_batches(sequences: Sequence[RoundSequence], batch_size: int, rng: np.random.Generator) -> list[list[RoundSequence]]:
    """Group sequences of similar round duration together to minimize padding overhead on CPU."""
    ordered = sorted(sequences, key=lambda s: s.global_feats.shape[0])
    batches = [list(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size)]
    idx_perm = rng.permutation(len(batches))
    return [batches[i] for i in idx_perm]


def _train_single_fold(
    train_seqs: Sequence[RoundSequence],
    val_seqs: Sequence[RoundSequence],
    num_cells: int,
    arch: str,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.nn.Module, float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    global_dim = train_seqs[0].global_feats.shape[1]

    if arch == "gru":
        model = BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=hidden_dim)
    else:
        model = BeliefTransformer(global_dim=global_dim, num_cells=num_cells, d_model=hidden_dim)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    best_val_nll = float("inf")
    best_state = None
    no_improve = 0

    train_items_by_len = sorted(
        list(BeliefSequenceDataset(train_seqs, num_cells=num_cells)),
        key=lambda d: d["global_feats"].shape[0],
    )
    static_batches = [
        collate_round_sequences(train_items_by_len[i : i + batch_size])
        for i in range(0, len(train_items_by_len), batch_size)
    ]

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(static_batches))
        total_loss = 0.0
        for b_idx in order:
            batch = static_batches[b_idx]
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

        val_probs = predict_belief_sequences(model, val_seqs, num_cells=num_cells, device=device, batch_size=batch_size)
        val_cells = [c for s in val_seqs for c in s.unseen_cells]
        val_dts = [d for s in val_seqs for d in s.unseen_dts]
        val_nll = evaluate_predictions(val_probs, val_cells, val_dts)["nll"]
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_loss={total_loss / max(len(static_batches), 1):.4f} | val_nll={val_nll:.4f}",
            flush=True,
        )
        if val_nll < best_val_nll - 1e-4:
            best_val_nll = val_nll
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stop at epoch {epoch:02d} (best val_nll={best_val_nll:.4f})", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    val_logits = predict_belief_sequences(
        model, val_seqs, num_cells=num_cells, device=device, batch_size=batch_size, return_logits=True
    )
    val_vis = np.concatenate([s.cell_feats[:, :, 0] for s in val_seqs], axis=0)
    val_cells = [c for s in val_seqs for c in s.unseen_cells]
    temp = fit_temperature_on_logits(val_logits, val_cells, val_vis)
    return model, temp


def _frame_0_15s_nll(probs_matrix: np.ndarray, unseen_cells: list[list[int]], unseen_dts: list[list[float | None]]) -> np.ndarray:
    """Compute per-frame NLL restricted strictly to 0-15s unseen enemies (NaN if none in frame)."""
    out = np.full(len(unseen_cells), np.nan, dtype=np.float64)
    for i, (cells, dts) in enumerate(zip(unseen_cells, unseen_dts)):
        vals = []
        for c, dt in zip(cells, dts):
            if dt is not None and not np.isnan(dt) and dt < 15.0:
                p = float(np.clip(probs_matrix[i, c], 1e-6, 1.0))
                vals.append(-float(np.log(p)))
        if vals:
            out[i] = float(np.mean(vals))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-fold match-grouped OOF gate evaluation.")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--map-json", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--arch", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    num_cells = len(map_meta["cell_centroids"])
    cache_path = args.cache_path or (args.shards_dir.parent / "cache" / "sequences_cache.pkl")
    sequences = load_round_sequences_jsonl(
        sorted(args.shards_dir.glob("*.jsonl")),
        num_cells=num_cells,
        cache_path=cache_path,
    )

    folds = make_match_folds(sequences, n_folds=args.n_folds, seed=args.seed)
    print(f"Loaded {len(sequences)} rounds across {sum(len(f) for f in folds)} matches ({args.n_folds} folds).", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    oof_seqs: list[RoundSequence] = []
    oof_raw_probs: list[np.ndarray] = []
    oof_cal_probs: list[np.ndarray] = []
    oof_cal_logits: list[np.ndarray] = []
    oof_abl_probs: list[np.ndarray] = []
    oof_prior_probs: list[np.ndarray] = []
    fold_temps: list[float] = []

    for f_idx in range(args.n_folds):
        test_ids = set(folds[f_idx])
        val_ids = set(folds[(f_idx + 1) % args.n_folds])
        train_ids = {m for i, fl in enumerate(folds) if i not in (f_idx, (f_idx + 1) % args.n_folds) for m in fl}

        train_seqs = [s for s in sequences if s.match_id in train_ids]
        val_seqs = [s for s in sequences if s.match_id in val_ids]
        test_seqs = [s for s in sequences if s.match_id in test_ids]

        print(
            f"\n--- Fold {f_idx + 1}/{args.n_folds} "
            f"(train_matches={len(train_ids)}, val_matches={len(val_ids)}, test_matches={len(test_ids)}) ---",
            flush=True,
        )
        model, temp = _train_single_fold(
            train_seqs=train_seqs,
            val_seqs=val_seqs,
            num_cells=num_cells,
            arch=args.arch,
            hidden_dim=args.hidden_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            patience=args.patience,
            seed=args.seed + f_idx,
            device=device,
        )
        fold_temps.append(temp)
        torch.save(model.state_dict(), args.out_dir / f"fold{f_idx}_{args.arch}_best.pt")
        print(f"  Fold {f_idx + 1} val temperature T={temp:.3f}", flush=True)

        test_vis = np.concatenate([s.cell_feats[:, :, 0] for s in test_seqs], axis=0)
        test_logits = predict_belief_sequences(
            model, test_seqs, num_cells=num_cells, device=device, batch_size=args.batch_size, return_logits=True
        )
        oof_raw_probs.append(apply_temperature_to_logits(test_logits, 1.0, test_vis))
        oof_cal_probs.append(apply_temperature_to_logits(test_logits, temp, test_vis))
        # Store temperature-scaled logits for cross-fold shuffle null consistency.
        oof_cal_logits.append(test_logits / max(temp, 1e-3))

        abl_seqs = ablate_ally_angles_sequences(test_seqs)
        abl_logits = predict_belief_sequences(
            model, abl_seqs, num_cells=num_cells, device=device, batch_size=args.batch_size, return_logits=True
        )
        oof_abl_probs.append(apply_temperature_to_logits(abl_logits, temp, test_vis))

        prior = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_seqs + val_seqs)
        oof_prior_probs.append(prior.predict_sequences(test_seqs))
        oof_seqs.extend(test_seqs)

    import gc
    from evaluate import run_shuffle_null, _summarize_eval

    all_cells = [c for s in oof_seqs for c in s.unseen_cells]
    all_dts = [d for s in oof_seqs for d in s.unseen_dts]
    all_silent = np.concatenate([s.is_silent for s in oof_seqs], axis=0)
    all_matches = [s.match_id for s in oof_seqs for _ in s.unseen_cells]
    all_vis = np.concatenate([s.cell_feats[:, :, 0] for s in oof_seqs], axis=0)

    all_unif = apply_visibility_mask(np.concatenate([s.uniform_probs for s in oof_seqs], axis=0), all_vis)
    u_res = evaluate_predictions(all_unif, all_cells, all_dts, silent_mask=all_silent)
    u_summary = _summarize_eval(u_res)
    del all_unif, u_res
    gc.collect()

    all_diff = apply_visibility_mask(np.concatenate([s.diffusion_probs for s in oof_seqs], axis=0), all_vis)
    d_res = evaluate_predictions(all_diff, all_cells, all_dts, silent_mask=all_silent)
    d_summary = _summarize_eval(d_res)
    diff_frame_nlls = d_res["frame_nlls"]
    diff_015_frames = _frame_0_15s_nll(all_diff, all_cells, all_dts)
    del all_diff, d_res
    gc.collect()

    all_prior = np.concatenate(oof_prior_probs, axis=0)
    oof_prior_probs.clear()
    p_res = evaluate_predictions(all_prior, all_cells, all_dts, silent_mask=all_silent)
    p_summary = _summarize_eval(p_res)
    prior_frame_nlls = p_res["frame_nlls"]
    prior_015_frames = _frame_0_15s_nll(all_prior, all_cells, all_dts)
    plot_reliability_diagram(
        p_res["nontrivial_count_bins"],
        "5-Fold OOF Empirical Prior Calibration",
        args.out_dir / "oof_reliability_empprior.png",
    )
    del all_prior, p_res
    gc.collect()

    all_raw = np.concatenate(oof_raw_probs, axis=0)
    oof_raw_probs.clear()
    raw_res = evaluate_predictions(all_raw, all_cells, all_dts, silent_mask=all_silent)
    raw_summary = _summarize_eval(raw_res)
    del all_raw, raw_res
    gc.collect()

    all_abl = np.concatenate(oof_abl_probs, axis=0)
    oof_abl_probs.clear()
    abl_res = evaluate_predictions(all_abl, all_cells, all_dts, silent_mask=all_silent)
    abl_summary = _summarize_eval(abl_res)
    del all_abl, abl_res
    gc.collect()

    all_cal = np.concatenate(oof_cal_probs, axis=0)
    oof_cal_probs.clear()
    cal_res = evaluate_predictions(all_cal, all_cells, all_dts, silent_mask=all_silent)
    cal_summary = _summarize_eval(cal_res)
    cal_frame_nlls = cal_res["frame_nlls"]
    cal_015_frames = _frame_0_15s_nll(all_cal, all_cells, all_dts)
    plot_reliability_diagram(
        cal_res["nontrivial_count_bins"],
        f"5-Fold OOF Belief Model Calibration ({args.arch.upper()})",
        args.out_dir / "oof_reliability_model.png",
    )
    per_match_model = evaluate_per_match(all_matches, all_cal, all_cells, all_dts)
    del all_cal, cal_res, all_vis
    gc.collect()

    all_cal_logits = np.concatenate(oof_cal_logits, axis=0)
    oof_cal_logits.clear()
    shuffle_res = run_shuffle_null(oof_seqs, all_cal_logits, temperature=1.0, n_seeds=5, base_seed=args.seed)
    del all_cal_logits
    gc.collect()

    boot_overall_prior = paired_match_bootstrap(all_matches, cal_frame_nlls, prior_frame_nlls, n_boot=2000, seed=args.seed)
    boot_015_prior = paired_match_bootstrap(all_matches, cal_015_frames, prior_015_frames, n_boot=2000, seed=args.seed)
    boot_overall_diff = paired_match_bootstrap(all_matches, cal_frame_nlls, diff_frame_nlls, n_boot=2000, seed=args.seed)
    boot_015_diff = paired_match_bootstrap(all_matches, cal_015_frames, diff_015_frames, n_boot=2000, seed=args.seed)

    n_matches = len(set(all_matches))
    gate_pass = (
        n_matches >= 10
        and boot_overall_prior.ci_high < 0.0
        and boot_015_prior.ci_high < 0.0
    )

    summary = {
        "n_matches": n_matches,
        "n_folds": args.n_folds,
        "fold_temperatures": [round(t, 4) for t in fold_temps],
        "gate_pass": gate_pass,
        "uniform": u_summary,
        "diffusion": d_summary,
        "empirical_prior": p_summary,
        "model_raw": raw_summary,
        "model_calibrated": cal_summary,
        "model_ally_angle_ablated": abl_summary,
        "shuffle_null": shuffle_res,
        "bootstrap_overall_vs_empirical_prior": vars(boot_overall_prior),
        "bootstrap_0_15s_vs_empirical_prior": vars(boot_015_prior),
        "bootstrap_overall_vs_diffusion": vars(boot_overall_diff),
        "bootstrap_0_15s_vs_diffusion": vars(boot_015_diff),
        "per_match_model": per_match_model,
    }
    (args.out_dir / "oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 5-FOLD OOF SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_match_model"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
