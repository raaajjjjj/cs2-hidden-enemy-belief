"""5-fold match-grouped OOF training, 3-seed ensembling, calibration, shuffle null, and Go/No-Go gate evaluation."""

from __future__ import annotations

import argparse
import gc
import json
import csv
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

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
    evaluate_per_match,
    evaluate_predictions,
    fit_temperature_on_logits,
    paired_match_bootstrap,
    run_shuffle_null,
    summarize_evaluation,
)
from cs2_belief.models import (
    BeliefGRU,
    BeliefMLP,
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


def make_team_component_folds(
    sequences: Sequence[RoundSequence],
    catalog_csv: Path,
    n_folds: int = 5,
    seed: int = 42,
) -> list[list[str]]:
    """Partition matches via connected team components so zero teams cross train/val/test folds."""
    matches = sorted({s.match_id for s in sequences})
    if len(matches) < n_folds:
        raise ValueError(f"Need at least {n_folds} matches for {n_folds}-fold CV, got {len(matches)}.")

    slug_to_teams: dict[str, tuple[str, str]] = {}
    with open(catalog_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            slug = Path(row["file_name"]).stem
            if slug in matches:
                slug_to_teams[slug] = (row["team1"], row["team2"])
    missing = [m for m in matches if m not in slug_to_teams]
    if missing:
        raise ValueError(f"Matches missing from catalog {catalog_csv}: {missing[:3]}")

    adj: dict[str, set[str]] = defaultdict(set)
    for m in matches:
        t1, t2 = slug_to_teams[m]
        adj[t1].add(t2)
        adj[t2].add(t1)

    visited: set[str] = set()
    comps: list[list[str]] = []
    for team in sorted(adj):
        if team in visited:
            continue
        stack = [team]
        comp_teams: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_teams.add(cur)
            stack.extend(adj[cur] - visited)
        comp_matches = sorted(m for m in matches if slug_to_teams[m][0] in comp_teams)
        comps.append(comp_matches)

    if len(comps) < n_folds:
        raise ValueError(f"Only {len(comps)} connected team components across matches; cannot form {n_folds} disjoint folds.")

    rng = np.random.default_rng(seed)
    # Shuffle within equal component sizes, largest components packed first into smallest folds.
    tie_order = {tuple(c): float(rng.random()) for c in comps}
    comps.sort(key=lambda c: (-len(c), tie_order[tuple(c)]))
    folds: list[list[str]] = [[] for _ in range(n_folds)]
    for comp in comps:
        target = min(range(n_folds), key=lambda i: (len(folds[i]), i))
        folds[target].extend(comp)
    return [sorted(fl) for fl in folds]


def _build_model(arch: str, global_dim: int, num_cells: int, hidden_dim: int, side_clock_only: bool = False) -> torch.nn.Module:
    if arch == "gru":
        return BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=hidden_dim, side_clock_only=side_clock_only)
    if side_clock_only:
        raise ValueError("--side-clock-only is only implemented for --arch gru.")
    if arch == "mlp":
        return BeliefMLP(global_dim=global_dim, num_cells=num_cells, hidden_dim=hidden_dim)
    return BeliefTransformer(global_dim=global_dim, num_cells=num_cells, d_model=hidden_dim)


def _train_or_resume_seed_fold(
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
    ckpt_path: Path,
    legacy_ckpt_path: Path | None,
    resume: bool,
    device: torch.device,
    side_clock_only: bool = False,
) -> tuple[torch.nn.Module, float]:
    global_dim = train_seqs[0].global_feats.shape[1]
    model = _build_model(arch, global_dim=global_dim, num_cells=num_cells, hidden_dim=hidden_dim, side_clock_only=side_clock_only).to(device)

    load_path = None
    if resume:
        if ckpt_path.exists():
            load_path = ckpt_path
        elif legacy_ckpt_path is not None and legacy_ckpt_path.exists():
            load_path = legacy_ckpt_path

    if load_path is not None:
        print(f"  [resume] Loading checkpoint {load_path.name}", flush=True)
        model.load_state_dict(torch.load(load_path, map_location=device))
    else:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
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
        val_items_by_len = sorted(
            list(BeliefSequenceDataset(val_seqs, num_cells=num_cells)),
            key=lambda d: d["global_feats"].shape[0],
        )
        val_batches = [
            collate_round_sequences(val_items_by_len[i : i + batch_size])
            for i in range(0, len(val_items_by_len), batch_size)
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

            model.eval()
            val_nll_sum = 0.0
            val_frames = 0.0
            with torch.no_grad():
                for vb in val_batches:
                    lp = model(
                        vb["global_feats"].to(device),
                        vb["cell_feats"].to(device),
                    )
                    lp_clipped = lp.exp().clamp(min=1e-6).log()
                    frame_loss = -(vb["target_dist"].to(device) * lp_clipped).sum(dim=-1)
                    vmask = vb["valid_mask"].to(device)
                    val_nll_sum += float((frame_loss * vmask).sum().item())
                    val_frames += float(vmask.sum().item())
            val_nll = val_nll_sum / max(val_frames, 1.0)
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
        torch.save(model.state_dict(), ckpt_path)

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
    parser.add_argument("--arch", choices=["gru", "transformer", "mlp"], default="gru")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--side-clock-only", action="store_true")
    parser.add_argument("--group-by", choices=["match", "team"], default="match")
    parser.add_argument("--catalog-csv", type=Path, default=Path("data/metadata/mirage_catalog.csv"))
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

    if args.group_by == "team":
        folds = make_team_component_folds(sequences, catalog_csv=args.catalog_csv, n_folds=args.n_folds, seed=args.seed)
    else:
        folds = make_match_folds(sequences, n_folds=args.n_folds, seed=args.seed)
    print(
        f"Loaded {len(sequences)} rounds across {sum(len(f) for f in folds)} matches "
        f"({args.n_folds} folds, {args.n_seeds} seeds/fold).",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    oof_seqs: list[RoundSequence] = []
    oof_raw_probs: list[np.ndarray] = []
    oof_cal_probs: list[np.ndarray] = []
    oof_cal_logits: list[np.ndarray] = []
    oof_abl_probs: list[np.ndarray] = []
    oof_prior_probs: list[np.ndarray] = []
    fold_temps: list[list[float]] = []

    for f_idx in range(args.n_folds):
        test_ids = set(folds[f_idx])
        val_ids = set(folds[(f_idx + 1) % args.n_folds])
        train_ids = {m for i, fl in enumerate(folds) if i not in (f_idx, (f_idx + 1) % args.n_folds) for m in fl}

        train_seqs = [s for s in sequences if s.match_id in train_ids]
        val_seqs = [s for s in sequences if s.match_id in val_ids]
        test_seqs = [s for s in sequences if s.match_id in test_ids]
        test_vis = np.concatenate([s.cell_feats[:, :, 0] for s in test_seqs], axis=0)
        abl_seqs = ablate_ally_angles_sequences(test_seqs)

        print(
            f"\n--- Fold {f_idx + 1}/{args.n_folds} "
            f"(train_matches={len(train_ids)}, val_matches={len(val_ids)}, test_matches={len(test_ids)}) ---",
            flush=True,
        )

        seed_raw_list: list[np.ndarray] = []
        seed_cal_list: list[np.ndarray] = []
        seed_cal_unmasked_list: list[np.ndarray] = []
        seed_abl_list: list[np.ndarray] = []
        seed_temps: list[float] = []

        for s_idx in range(args.n_seeds):
            run_seed = args.seed + s_idx * 100 + f_idx
            ckpt_path = args.out_dir / f"fold{f_idx}_seed{s_idx}_{args.arch}_best.pt"
            legacy_ckpt = (args.out_dir / f"fold{f_idx}_{args.arch}_best.pt") if s_idx == 0 else None
            print(f" [Seed {s_idx + 1}/{args.n_seeds} | seed={run_seed}]", flush=True)
            model, temp = _train_or_resume_seed_fold(
                train_seqs=train_seqs,
                val_seqs=val_seqs,
                num_cells=num_cells,
                arch=args.arch,
                hidden_dim=args.hidden_dim,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                patience=args.patience,
                seed=run_seed,
                ckpt_path=ckpt_path,
                legacy_ckpt_path=legacy_ckpt,
                resume=args.resume,
                device=device,
                side_clock_only=args.side_clock_only,
            )
            seed_temps.append(round(temp, 4))
            print(f"  Fold {f_idx + 1} seed {s_idx + 1} val temperature T={temp:.3f}", flush=True)

            test_logits = predict_belief_sequences(
                model, test_seqs, num_cells=num_cells, device=device, batch_size=args.batch_size, return_logits=True
            )
            seed_raw_list.append(apply_temperature_to_logits(test_logits, 1.0, test_vis))
            seed_cal_list.append(apply_temperature_to_logits(test_logits, temp, test_vis))
            seed_cal_unmasked_list.append(apply_temperature_to_logits(test_logits, temp, None))

            abl_logits = predict_belief_sequences(
                model, abl_seqs, num_cells=num_cells, device=device, batch_size=args.batch_size, return_logits=True
            )
            seed_abl_list.append(apply_temperature_to_logits(abl_logits, temp, test_vis))
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        fold_temps.append(seed_temps)
        mean_raw = np.mean(seed_raw_list, axis=0).astype(np.float32)
        mean_cal = np.mean(seed_cal_list, axis=0).astype(np.float32)
        mean_cal_unmasked = np.mean(seed_cal_unmasked_list, axis=0).astype(np.float32)
        mean_abl = np.mean(seed_abl_list, axis=0).astype(np.float32)

        oof_raw_probs.append(mean_raw)
        oof_cal_probs.append(mean_cal)
        # Use unmasked calibrated log-probabilities so shuffle null does not double-mask donor + target visibility.
        oof_cal_logits.append(np.log(np.clip(mean_cal_unmasked, 1e-8, 1.0)).astype(np.float32))
        oof_abl_probs.append(mean_abl)

        prior = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_seqs + val_seqs)
        oof_prior_probs.append(prior.predict_sequences(test_seqs))
        oof_seqs.extend(test_seqs)

    all_cells = [c for s in oof_seqs for c in s.unseen_cells]
    all_dts = [d for s in oof_seqs for d in s.unseen_dts]
    all_silent = np.concatenate([s.is_silent for s in oof_seqs], axis=0)
    all_matches = [s.match_id for s in oof_seqs for _ in s.unseen_cells]
    all_vis = np.concatenate([s.cell_feats[:, :, 0] for s in oof_seqs], axis=0)

    # Rust ETL baselines (uniform_reachable, navmesh_diffusion) already apply visible_floor = 1e-4 once.
    all_unif = np.concatenate([s.uniform_probs for s in oof_seqs], axis=0)
    u_res = evaluate_predictions(all_unif, all_cells, all_dts, silent_mask=all_silent)
    u_summary = summarize_evaluation(u_res)
    del all_unif, u_res
    gc.collect()

    all_diff = np.concatenate([s.diffusion_probs for s in oof_seqs], axis=0)
    d_res = evaluate_predictions(all_diff, all_cells, all_dts, silent_mask=all_silent)
    d_summary = summarize_evaluation(d_res)
    diff_frame_nlls = d_res["frame_nlls"]
    diff_015_frames = _frame_0_15s_nll(all_diff, all_cells, all_dts)
    del all_diff, d_res
    gc.collect()

    all_prior = np.concatenate(oof_prior_probs, axis=0)
    oof_prior_probs.clear()
    p_res = evaluate_predictions(all_prior, all_cells, all_dts, silent_mask=all_silent)
    p_summary = summarize_evaluation(p_res)
    prior_frame_nlls = p_res["frame_nlls"]
    prior_015_frames = _frame_0_15s_nll(all_prior, all_cells, all_dts)
    plot_reliability_diagram(
        p_res["nontrivial_count_bins"],
        "5-Fold OOF Empirical Prior Equal-Mass Calibration",
        args.out_dir / "oof_reliability_empprior.png",
    )
    del all_prior, p_res
    gc.collect()

    all_raw = np.concatenate(oof_raw_probs, axis=0)
    oof_raw_probs.clear()
    raw_res = evaluate_predictions(all_raw, all_cells, all_dts, silent_mask=all_silent)
    raw_summary = summarize_evaluation(raw_res)
    del all_raw, raw_res
    gc.collect()

    all_abl = np.concatenate(oof_abl_probs, axis=0)
    oof_abl_probs.clear()
    abl_res = evaluate_predictions(all_abl, all_cells, all_dts, silent_mask=all_silent)
    abl_summary = summarize_evaluation(abl_res)
    del all_abl, abl_res
    gc.collect()

    all_cal = np.concatenate(oof_cal_probs, axis=0)
    oof_cal_probs.clear()
    cal_res = evaluate_predictions(all_cal, all_cells, all_dts, silent_mask=all_silent)
    cal_summary = summarize_evaluation(cal_res)
    cal_frame_nlls = cal_res["frame_nlls"]
    cal_015_frames = _frame_0_15s_nll(all_cal, all_cells, all_dts)
    plot_reliability_diagram(
        cal_res["nontrivial_count_bins"],
        f"5-Fold OOF Belief Model Equal-Mass Calibration ({args.arch.upper()}, {args.n_seeds} seeds/fold)",
        args.out_dir / "oof_reliability_model_eqmass.png",
    )
    plot_reliability_diagram(
        cal_res["q_gt_005_bins"],
        f"5-Fold OOF Belief Model Calibration (q > 0.05, {args.arch.upper()})",
        args.out_dir / "oof_reliability_model_q005.png",
        xlabel="Predicted occupancy probability q_c (> 0.05)",
        ylabel="Empirical occupancy frequency",
    )
    per_match_model = evaluate_per_match(all_matches, all_cal, all_cells, all_dts)
    del all_cal, cal_res, all_vis
    gc.collect()

    all_cal_logits = np.concatenate(oof_cal_logits, axis=0)
    oof_cal_logits.clear()
    shuffle_res = run_shuffle_null(oof_seqs, all_cal_logits, temperature=1.0, n_seeds=5, base_seed=args.seed)
    del all_cal_logits
    gc.collect()

    boot_overall_prior = paired_match_bootstrap(all_matches, cal_frame_nlls, prior_frame_nlls, n_boot=20000, seed=args.seed)
    boot_015_prior = paired_match_bootstrap(all_matches, cal_015_frames, prior_015_frames, n_boot=20000, seed=args.seed)
    boot_overall_diff = paired_match_bootstrap(all_matches, cal_frame_nlls, diff_frame_nlls, n_boot=20000, seed=args.seed)
    boot_015_diff = paired_match_bootstrap(all_matches, cal_015_frames, diff_015_frames, n_boot=20000, seed=args.seed)

    n_matches = len(set(all_matches))
    pass_1 = n_matches >= 10 and boot_overall_prior.ci_high < 0.0
    pass_2 = n_matches >= 10 and boot_015_prior.ci_high < 0.0
    pass_3 = shuffle_res["nll_mean"] > cal_summary["nll"] and shuffle_res["nll_0_15s_mean"] > cal_summary["strata"]["0-15s"]["nll"]

    if pass_1 and pass_2 and pass_3:
        verdict = "PASS"
    elif pass_1:
        verdict = "STATIC PRIOR ONLY"
    else:
        verdict = "FAIL - STOP"

    summary = {
        "n_matches": n_matches,
        "n_folds": args.n_folds,
        "n_seeds_per_fold": args.n_seeds,
        "fold_temperatures": fold_temps,
        "gate_criteria": {
            "pass_1_overall_vs_prior": pass_1,
            "pass_2_dynamic_0_15s_vs_prior": pass_2,
            "pass_3_shuffle_null_nonzero": pass_3,
            "verdict": verdict,
        },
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
    np.savez_compressed(
        args.out_dir / "oof_frame_nlls.npz",
        matches=np.asarray(all_matches),
        cal_frame_nlls=cal_frame_nlls,
        cal_015_frames=cal_015_frames,
        prior_frame_nlls=prior_frame_nlls,
        prior_015_frames=prior_015_frames,
    )
    (args.out_dir / "oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 5-FOLD OOF GATE SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_match_model"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
