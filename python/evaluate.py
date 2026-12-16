from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cs2_belief.dataset import (
    ablate_ally_angles_sequences,
    load_round_sequences_jsonl,
    split_sequences_by_match,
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
    predict_belief_sequences,
)
from cs2_belief.visualize import plot_belief_heatmap_frame, plot_reliability_diagram


def run_shuffle_null(
    test_seqs,
    test_logits: np.ndarray,
    temperature: float,
    n_seeds: int = 5,
    base_seed: int = 100,
) -> dict[str, float]:
    """Shuffle observation-derived logits across distinct rounds within the same (side, elapsed_time_bin),
    while applying the target frame's true `visible_cell_mask`."""
    # Flatten frame metadata
    frame_seq_idx = []
    frame_side = []
    frame_tbin = []
    frame_vis = []
    for s_idx, s in enumerate(test_seqs):
        for t in range(s.global_feats.shape[0]):
            frame_seq_idx.append(s_idx)
            frame_side.append(s.observer_side)
            frame_tbin.append(elapsed_time_bin(float(s.round_elapsed_secs[t])))
            frame_vis.append(s.cell_feats[t, :, 0])

    frame_seq_idx = np.asarray(frame_seq_idx)
    frame_vis = np.stack(frame_vis, axis=0)
    buckets: dict[tuple[str, int], np.ndarray] = {}
    for i, (side, tb) in enumerate(zip(frame_side, frame_tbin)):
        buckets.setdefault((side, tb), []).append(i)
    buckets = {k: np.asarray(v) for k, v in buckets.items()}

    test_cells = [c for s in test_seqs for c in s.unseen_cells]
    test_dts = [d for s in test_seqs for d in s.unseen_dts]

    overall_nlls, s015_nlls, s_never_nlls = [], [], []
    for seed_offset in range(n_seeds):
        rng = np.random.default_rng(base_seed + seed_offset)
        shuffled_logits = np.empty_like(test_logits)
        for indices in buckets.values():
            if len(indices) == 1:
                shuffled_logits[indices[0]] = test_logits[indices[0]]
                continue
            perm = rng.permutation(indices)
            # Avoid matching the exact same round sequence where alternatives exist.
            for k, orig_i in enumerate(indices):
                cand = perm[k]
                if frame_seq_idx[cand] == frame_seq_idx[orig_i]:
                    others = indices[frame_seq_idx[indices] != frame_seq_idx[orig_i]]
                    if len(others) > 0:
                        cand = int(rng.choice(others))
                shuffled_logits[orig_i] = test_logits[cand]

        probs = apply_temperature_to_logits(shuffled_logits, temperature, frame_vis)
        frame_nlls = []
        s015 = []
        snev = []
        for i, (cells, dts) in enumerate(zip(test_cells, test_dts)):
            if not cells:
                continue
            vals = [-float(np.log(np.clip(probs[i, c], 1e-6, 1.0))) for c in cells]
            frame_nlls.append(float(np.mean(vals)))
            for v, dt in zip(vals, dts):
                if dt is None or np.isnan(dt):
                    snev.append(v)
                elif dt < 15.0:
                    s015.append(v)
        overall_nlls.append(float(np.mean(frame_nlls)))
        s015_nlls.append(float(np.mean(s015)))
        s_never_nlls.append(float(np.mean(snev)))

    return {
        "n_seeds": n_seeds,
        "nll_mean": float(np.mean(overall_nlls)),
        "nll_std": float(np.std(overall_nlls)),
        "nll_0_15s_mean": float(np.mean(s015_nlls)),
        "nll_0_15s_std": float(np.std(s015_nlls)),
        "nll_never_seen_mean": float(np.mean(s_never_nlls)),
    }


def _summarize_eval(res: dict) -> dict:
    strata = {
        k: {"count": v["count"], "nll": None if np.isnan(v["nll"]) else round(v["nll"], 4)}
        for k, v in res["stratified_by_time_since_seen"].items()
    }
    return {
        "n_frames": res["n_frames"],
        "nll": round(res["nll"], 4),
        "brier": round(res["brier"], 5),
        "ece_equal_mass_all_counts": round(res["ece_equal_mass_all_counts"], 5),
        "ece_nontrivial_counts": round(res["ece_nontrivial_counts"], 5),
        "ece_q_gt_005": round(res["ece_q_gt_005"], 5),
        "silent_nll": None if np.isnan(res["silent_nll"]) else round(res["silent_nll"], 4),
        "active_nll": None if np.isnan(res["active_nll"]) else round(res["active_nll"], 4),
        "strata": strata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained belief model with Step 1 diagnostics.")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--map-json", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--arch", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    centroids = np.asarray(map_meta["cell_centroids"], dtype=np.float32)
    num_cells = len(centroids)

    cache_path = args.cache_path or (args.shards_dir.parent / "cache" / "sequences_cache.pkl")
    sequences = load_round_sequences_jsonl(
        sorted(args.shards_dir.glob("*.jsonl")),
        num_cells=num_cells,
        cache_path=cache_path,
    )
    train_seqs, val_seqs, test_seqs = split_sequences_by_match(
        sequences, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed
    )
    if not test_seqs:
        raise RuntimeError("No held-out test sequences available.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    global_dim = test_seqs[0].global_feats.shape[1]
    if args.arch == "gru":
        model = BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=args.hidden_dim)
    else:
        model = BeliefTransformer(global_dim=global_dim, num_cells=num_cells, d_model=args.hidden_dim)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    # Validation temperature scaling
    val_vis = np.concatenate([s.cell_feats[:, :, 0] for s in val_seqs], axis=0) if val_seqs else None
    temperature = 1.0
    if val_seqs:
        val_logits = predict_belief_sequences(model, val_seqs, num_cells=num_cells, device=device, return_logits=True)
        val_cells = [c for s in val_seqs for c in s.unseen_cells]
        temperature = fit_temperature_on_logits(val_logits, val_cells, val_vis)

    # Held-out test predictors (identical visibility mask applied to all)
    test_vis = np.concatenate([s.cell_feats[:, :, 0] for s in test_seqs], axis=0)
    test_logits = predict_belief_sequences(model, test_seqs, num_cells=num_cells, device=device, return_logits=True)
    raw_probs = apply_temperature_to_logits(test_logits, 1.0, test_vis)
    cal_probs = apply_temperature_to_logits(test_logits, temperature, test_vis)

    # Ablate teammate view angles (yaw cos/sin)
    abl_seqs = ablate_ally_angles_sequences(test_seqs)
    abl_logits = predict_belief_sequences(model, abl_seqs, num_cells=num_cells, device=device, return_logits=True)
    abl_probs = apply_temperature_to_logits(abl_logits, temperature, test_vis)

    # Baselines
    prior = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_seqs)
    prior_probs = prior.predict_sequences(test_seqs)
    unif_probs = apply_visibility_mask(np.concatenate([s.uniform_probs for s in test_seqs], axis=0), test_vis)
    diff_probs = apply_visibility_mask(np.concatenate([s.diffusion_probs for s in test_seqs], axis=0), test_vis)

    test_cells = [c for s in test_seqs for c in s.unseen_cells]
    test_dts = [d for s in test_seqs for d in s.unseen_dts]
    test_silent = np.concatenate([s.is_silent for s in test_seqs], axis=0)
    test_matches = [s.match_id for s in test_seqs for _ in s.unseen_cells]

    u_res = evaluate_predictions(unif_probs, test_cells, test_dts, silent_mask=test_silent)
    d_res = evaluate_predictions(diff_probs, test_cells, test_dts, silent_mask=test_silent)
    p_res = evaluate_predictions(prior_probs, test_cells, test_dts, silent_mask=test_silent)
    raw_res = evaluate_predictions(raw_probs, test_cells, test_dts, silent_mask=test_silent)
    cal_res = evaluate_predictions(cal_probs, test_cells, test_dts, silent_mask=test_silent)
    abl_res = evaluate_predictions(abl_probs, test_cells, test_dts, silent_mask=test_silent)

    shuffle_res = run_shuffle_null(test_seqs, test_logits, temperature, n_seeds=5, base_seed=args.seed)

    # Equal-mass non-trivial expected-count reliability plots
    plot_reliability_diagram(
        cal_res["nontrivial_count_bins"],
        f"Belief Model Equal-Mass Calibration (T={temperature:.2f})",
        args.out_dir / "reliability_model_eqmass.png",
    )
    plot_reliability_diagram(
        p_res["nontrivial_count_bins"],
        "Empirical Side x Time Prior Equal-Mass Calibration",
        args.out_dir / "reliability_empprior_eqmass.png",
    )

    sample_idx = min(10, len(cal_probs) - 1)
    plot_belief_heatmap_frame(
        cell_centroids=centroids,
        probs=cal_probs[sample_idx],
        ally_positions=None,
        unseen_enemy_positions=centroids[np.asarray(test_cells[sample_idx], dtype=np.int64)],
        title=f"Calibrated Belief Heatmap (Frame {sample_idx}, T={temperature:.2f})",
        out_path=args.out_dir / "sample_heatmap_cal.png",
    )

    n_test_matches = len(set(test_matches))
    summary: dict = {
        "temperature": round(temperature, 4),
        "n_test_matches": n_test_matches,
        "uniform": _summarize_eval(u_res),
        "diffusion": _summarize_eval(d_res),
        "empirical_prior": _summarize_eval(p_res),
        "model_raw": _summarize_eval(raw_res),
        "model_calibrated": _summarize_eval(cal_res),
        "model_ally_angle_ablated": _summarize_eval(abl_res),
        "shuffle_null": shuffle_res,
        "per_match": {
            "model_calibrated": evaluate_per_match(test_matches, cal_probs, test_cells, test_dts),
            "empirical_prior": evaluate_per_match(test_matches, prior_probs, test_cells, test_dts),
            "diffusion": evaluate_per_match(test_matches, diff_probs, test_cells, test_dts),
        },
    }
    if n_test_matches >= 10:
        summary["bootstrap_vs_empirical_prior"] = vars(
            paired_match_bootstrap(test_matches, cal_res["frame_nlls"], p_res["frame_nlls"])
        )
        summary["bootstrap_vs_diffusion"] = vars(
            paired_match_bootstrap(test_matches, cal_res["frame_nlls"], d_res["frame_nlls"])
        )

    (args.out_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
