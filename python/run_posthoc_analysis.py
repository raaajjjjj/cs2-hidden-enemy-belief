"""Reproducible post-hoc analysis script for Slice 1 Mirage belief experiments.

Fits and evaluates:
1. Single-masked MixRegimeLogLin (EmpiricalPrior + Navmesh Diffusion log-linear blend)
   under both 5-fold match splits and 5-fold team-component disjoint splits.
2. Exact 8-decimal stratified OOF NLL comparisons (1-seed vs 3-seed, Side+Clock,
   BeliefMLP, BeliefGRU, BeliefTransformer) with 20,000-resample match-clustered
   paired bootstraps.
3. 10,000-resample 2,000-microbin match-clustered ECE bootstrap confidence intervals
   and calibration comparisons.
4. Match-overlap breakdown (18 shared-team vs 12 unseen-team held-out matches).
5. Unmasked-logit shuffle null re-check and leakage-free BC trivial baselines.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from cs2_belief.dataset import load_round_sequences_jsonl, split_sequences_by_match
from cs2_belief.metrics import (
    apply_temperature_to_logits,
    compute_equal_mass_calibration_bins,
    evaluate_predictions,
    run_shuffle_null,
    summarize_evaluation,
)
from cs2_belief.models import (
    BeliefGRU,
    BeliefMLP,
    BeliefTransformer,
    EmpiricalSideTimePrior,
    predict_belief_sequences,
)
from run_kfold_gate import make_match_folds, make_team_component_folds
from train_bc import compute_bc_trivial_baselines


def extract_bucket_frame_nlls(
    probs: np.ndarray,
    cells_list: list[list[int]],
    dts_list: list[list[float | None]],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Compute per-frame NLL arrays and exact means overall and across time strata."""
    n = len(cells_list)
    out = {
        "overall": np.full(n, np.nan, dtype=np.float64),
        "0-15s": np.full(n, np.nan, dtype=np.float64),
        "15s+": np.full(n, np.nan, dtype=np.float64),
        "never_seen": np.full(n, np.nan, dtype=np.float64),
    }
    rows, cols, weights, bkts = [], [], [], []
    for i, (cells, dts) in enumerate(zip(cells_list, dts_list)):
        if not cells:
            continue
        w = 1.0 / len(cells)
        for c, dt in zip(cells, dts):
            rows.append(i)
            cols.append(c)
            weights.append(w)
            if dt is None or np.isnan(dt):
                bkts.append(3)
            elif dt < 15.0:
                bkts.append(1)
            else:
                bkts.append(2)

    rows_a = np.asarray(rows, dtype=np.int64)
    cols_a = np.asarray(cols, dtype=np.int64)
    w_a = np.asarray(weights, dtype=np.float64)
    b_a = np.asarray(bkts, dtype=np.int8)

    nlls = -np.log(np.clip(probs[rows_a, cols_a], 1e-6, 1.0)).astype(np.float64)
    sums_all = np.bincount(rows_a, weights=nlls * w_a, minlength=n)
    cnts_all = np.bincount(rows_a, minlength=n)
    has_all = cnts_all > 0
    out["overall"][has_all] = sums_all[has_all]

    for code, name in ((1, "0-15s"), (2, "15s+"), (3, "never_seen")):
        m = b_a == code
        r_m = rows_a[m]
        cnt = np.bincount(r_m, minlength=n)
        sums = np.bincount(r_m, weights=nlls[m], minlength=n)
        has = cnt > 0
        out[name][has] = sums[has] / cnt[has]

    means = {
        "overall": float(np.nanmean(out["overall"])),
        "0-15s": float(np.mean(nlls[b_a == 1])),
        "15s+": float(np.mean(nlls[b_a == 2])),
        "never_seen": float(np.mean(nlls[b_a == 3])),
    }
    return out, means


def _make_sparse_target_eval(cells_list: list[list[int]]):
    rows, cols, weights = [], [], []
    n_valid = 0
    for i, cells in enumerate(cells_list):
        if not cells:
            continue
        w = 1.0 / len(cells)
        for c in cells:
            rows.append(i)
            cols.append(c)
            weights.append(w)
        n_valid += 1
    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
        n_valid,
    )


def _mean_frame_nll_fast(probs: np.ndarray, sparse_tgt) -> float:
    rows, cols, weights, n_valid = sparse_tgt
    p = np.clip(probs[rows, cols], 1e-6, 1.0)
    return float(-np.sum(weights * np.log(p)) / max(n_valid, 1))


def fast_paired_match_bootstrap(
    match_idx: np.ndarray,
    n_matches: int,
    model_scores: np.ndarray,
    base_scores: np.ndarray,
    n_boot: int = 20000,
    seed: int = 42,
) -> dict:
    """Paired match-clustered bootstrap comparing two frame-score arrays."""
    diffs = model_scores - base_scores
    valid = ~np.isnan(diffs)
    m_v = match_idx[valid]
    d_v = diffs[valid]
    m_sums = np.bincount(m_v, weights=d_v, minlength=n_matches).astype(np.float64)
    m_cnts = np.bincount(m_v, minlength=n_matches).astype(np.float64)
    keep = m_cnts > 0
    m_sums = m_sums[keep]
    m_cnts = m_cnts[keep]
    k = len(m_sums)
    obs = float(np.sum(m_sums) / np.sum(m_cnts))
    wins = int(np.sum(m_sums < 0.0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boots = m_sums[idx].sum(axis=1) / m_cnts[idx].sum(axis=1)
    return {
        "mean_diff": round(obs, 6),
        "ci_low": round(float(np.quantile(boots, 0.025)), 6),
        "ci_high": round(float(np.quantile(boots, 0.975)), 6),
        "p_value": float(np.mean(boots >= 0.0)),
        "wins": wins,
        "n_matches": int(k),
        "n_boot": int(n_boot),
    }


def eval_mix_loglin_oof(sequences, folds, num_cells: int):
    """Fit and evaluate a single-masked log-linear blend of EmpiricalPrior and Diffusion."""
    recency_thresh = float(np.exp(-15.0 / 5.0)) - 1e-6
    grid = np.linspace(0.0, 1.0, 21)
    oof_emp, oof_mix, oof_seqs = [], [], []
    mix_params = []

    for f_idx, test_list in enumerate(folds):
        test_ids = set(test_list)
        val_ids = set(folds[(f_idx + 1) % len(folds)])
        train_ids = {m for i, fl in enumerate(folds) if i not in (f_idx, (f_idx + 1) % len(folds)) for m in fl}

        train_seqs = [s for s in sequences if s.match_id in train_ids]
        val_seqs = [s for s in sequences if s.match_id in val_ids]
        test_seqs = [s for s in sequences if s.match_id in test_ids]
        val_cells = [c for s in val_seqs for c in s.unseen_cells]

        # EmpiricalSideTimePrior.predict_sequences and Rust diffusion_probs each already apply vis_mult = 1e-4 once.
        prior_tr = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_seqs)
        prior_val_p = prior_tr.predict_sequences(val_seqs).astype(np.float64)
        diff_val_p = np.concatenate([s.diffusion_probs for s in val_seqs], axis=0).astype(np.float64)

        val_recent = np.concatenate([np.max(s.cell_feats[:, :, 3], axis=-1) >= recency_thresh for s in val_seqs], axis=0)
        tgt_rec = _make_sparse_target_eval([c if r else [] for c, r in zip(val_cells, val_recent)])
        tgt_oth = _make_sparse_target_eval([c if not r else [] for c, r in zip(val_cells, val_recent)])

        log_pv = np.log(np.clip(prior_val_p, 1e-8, 1.0))
        log_dv = np.log(np.clip(diff_val_p, 1e-8, 1.0))

        best_lr, best_vlr = 0.0, float("inf")
        best_lo, best_vlo = 0.0, float("inf")
        for a in grid:
            # Pass vis_masks=None since both constituent log-distributions already include single 1e-4 visibility attenuation.
            p = apply_temperature_to_logits((1.0 - a) * log_pv + a * log_dv, 1.0, vis_masks=None)
            lr, lo = _mean_frame_nll_fast(p, tgt_rec), _mean_frame_nll_fast(p, tgt_oth)
            if lr < best_vlr:
                best_vlr, best_lr = lr, float(a)
            if lo < best_vlo:
                best_vlo, best_lo = lo, float(a)
        mix_params.append({"fold": f_idx + 1, "w_recent": best_lr, "w_other": best_lo})

        prior_tv = EmpiricalSideTimePrior(num_cells=num_cells).fit(train_seqs + val_seqs)
        prior_test_p = prior_tv.predict_sequences(test_seqs).astype(np.float64)
        diff_test_p = np.concatenate([s.diffusion_probs for s in test_seqs], axis=0).astype(np.float64)
        test_recent = np.concatenate([np.max(s.cell_feats[:, :, 3], axis=-1) >= recency_thresh for s in test_seqs], axis=0)
        wg = np.where(test_recent, best_lr, best_lo)[:, None]
        lg_t = (1.0 - wg) * np.log(np.clip(prior_test_p, 1e-8, 1.0)) + wg * np.log(np.clip(diff_test_p, 1e-8, 1.0))

        oof_emp.append(prior_test_p.astype(np.float32))
        oof_mix.append(apply_temperature_to_logits(lg_t, 1.0, vis_masks=None))
        oof_seqs.extend(test_seqs)

    return (
        np.concatenate(oof_emp, axis=0),
        np.concatenate(oof_mix, axis=0),
        oof_seqs,
        mix_params,
    )


def _build_arch_model(arch: str, global_dim: int, num_cells: int, side_clock_only: bool) -> torch.nn.Module:
    if arch == "gru":
        return BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=128, side_clock_only=side_clock_only)
    if arch == "mlp":
        return BeliefMLP(global_dim=global_dim, num_cells=num_cells, hidden_dim=128)
    if arch == "transformer":
        return BeliefTransformer(global_dim=global_dim, num_cells=num_cells, d_model=128)
    raise ValueError(f"Unsupported architecture: {arch}")


def eval_ckpt_model_oof(
    sequences,
    folds,
    num_cells: int,
    out_dir: Path,
    arch: str,
    summary: dict,
    device: torch.device,
    batch_size: int = 16,
    side_clock_only: bool = False,
    seed0_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate saved fold/seed checkpoints, returning masked OOF probabilities and unmasked calibrated log-probs."""
    global_dim = sequences[0].global_feats.shape[1]
    n_seeds = 1 if seed0_only else int(summary["n_seeds_per_fold"])
    fold_probs = []
    fold_unmasked_logits = []

    for f_idx, test_list in enumerate(folds):
        test_ids = set(test_list)
        test_seqs = [s for s in sequences if s.match_id in test_ids]
        test_vis = np.concatenate([s.cell_feats[:, :, 0] for s in test_seqs], axis=0)
        seed_cal, seed_cal_unmasked = [], []
        for s_idx in range(n_seeds):
            ckpt = out_dir / f"fold{f_idx}_seed{s_idx}_{arch}_best.pt"
            if not ckpt.exists() and s_idx == 0:
                ckpt = out_dir / f"fold{f_idx}_{arch}_best.pt"
            model = _build_arch_model(arch, global_dim, num_cells, side_clock_only).to(device)
            model.load_state_dict(torch.load(ckpt, map_location=device))
            temp = float(summary["fold_temperatures"][f_idx][s_idx])
            logits = predict_belief_sequences(model, test_seqs, num_cells=num_cells, device=device, batch_size=batch_size, return_logits=True)
            seed_cal.append(apply_temperature_to_logits(logits, temp, test_vis))
            seed_cal_unmasked.append(apply_temperature_to_logits(logits, temp, None))
            del model, logits
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        mean_cal = np.mean(seed_cal, axis=0).astype(np.float32)
        mean_unmasked = np.mean(seed_cal_unmasked, axis=0).astype(np.float32)
        fold_probs.append(mean_cal)
        fold_unmasked_logits.append(np.log(np.clip(mean_unmasked, 1e-8, 1.0)).astype(np.float32))
        del seed_cal, seed_cal_unmasked

    return np.concatenate(fold_probs, axis=0), np.concatenate(fold_unmasked_logits, axis=0)


def extract_match_microbins_for_ece(
    probs: np.ndarray,
    all_cells: list[list[int]],
    match_idx_all: np.ndarray,
    n_matches: int,
    n_micro: int = 2000,
    min_expected_count: float = 0.02,
):
    """Aggregate per-match calibration counts into pooled-quantile microbins for cluster bootstrap."""
    valid_mask = np.asarray([len(c) > 0 for c in all_cells], dtype=bool)
    valid_idx = np.flatnonzero(valid_mask)
    m_v = match_idx_all[valid_idx]
    k_v = np.asarray([len(all_cells[i]) for i in valid_idx], dtype=np.float32)[:, None]
    p32 = np.clip(probs[valid_idx], 0.0, 1.0).astype(np.float32, copy=False)

    num_cells = probs.shape[1]
    obs_cnt = np.zeros((len(valid_idx), num_cells), dtype=np.float32)
    rows_l, cols_l = [], []
    for vr, orig_i in enumerate(valid_idx):
        for c in all_cells[orig_i]:
            rows_l.append(vr)
            cols_l.append(c)
    np.add.at(obs_cnt, (np.asarray(rows_l, dtype=np.int64), np.asarray(cols_l, dtype=np.int64)), 1.0)

    pred_flat = (k_v * p32).ravel()
    obs_flat = obs_cnt.ravel()
    match_flat = np.repeat(m_v, num_cells)
    nt = pred_flat >= min_expected_count
    pred_nt = pred_flat[nt].astype(np.float64)
    obs_nt = obs_flat[nt].astype(np.float64)
    match_nt = match_flat[nt]
    del pred_flat, obs_flat, match_flat, nt, obs_cnt, p32, k_v

    exact_bins = compute_equal_mass_calibration_bins(pred_nt, obs_nt, n_bins=10)
    exact_ece = float(exact_bins.ece)

    edges = np.quantile(pred_nt, np.linspace(0.0, 1.0, n_micro + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    bin_id = np.searchsorted(edges[1:-1], pred_nt, side="right")

    cnt_tbl = np.zeros((n_matches, n_micro), dtype=np.float64)
    exp_tbl = np.zeros((n_matches, n_micro), dtype=np.float64)
    obs_tbl = np.zeros((n_matches, n_micro), dtype=np.float64)
    np.add.at(cnt_tbl, (match_nt, bin_id), 1.0)
    np.add.at(exp_tbl, (match_nt, bin_id), pred_nt)
    np.add.at(obs_tbl, (match_nt, bin_id), obs_nt)
    del pred_nt, obs_nt, match_nt, bin_id
    return exact_ece, cnt_tbl, exp_tbl, obs_tbl


def ece_from_tables(cnt_vec: np.ndarray, exp_vec: np.ndarray, obs_vec: np.ndarray, n_bins: int = 10) -> float:
    """Recompute 10-bin equal-mass ECE from pre-aggregated microbin count/expected/observed vectors."""
    total = float(cnt_vec.sum())
    if total <= 0.0:
        return 0.0
    cum = np.cumsum(cnt_vec)
    targets = total * np.linspace(0.0, 1.0, n_bins + 1)[1:]
    prev = 0
    ece = 0.0
    for q_idx in range(n_bins):
        end = int(np.searchsorted(cum, targets[q_idx], side="left")) + 1
        if end > len(cnt_vec) or q_idx == n_bins - 1:
            end = len(cnt_vec)
        c_sum = float(cnt_vec[prev:end].sum())
        if c_sum > 0.0:
            e_sum = float(exp_vec[prev:end].sum())
            o_sum = float(obs_vec[prev:end].sum())
            ece += (c_sum / total) * abs(o_sum - e_sum) / c_sum
        prev = end
    return ece


def bootstrap_ece_pair(
    tbl_a: tuple[np.ndarray, np.ndarray, np.ndarray],
    tbl_b: tuple[np.ndarray, np.ndarray, np.ndarray],
    n_matches: int,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict:
    """Match-clustered bootstrap comparing two predictors' non-trivial equal-mass ECE."""
    cnt_a, exp_a, obs_a = tbl_a
    cnt_b, exp_b, obs_b = tbl_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_matches, size=(n_boot, n_matches))
    mults = np.zeros((n_boot, n_matches), dtype=np.float64)
    np.add.at(mults, (np.repeat(np.arange(n_boot), n_matches), idx.ravel()), 1.0)

    c_a, e_a, o_a = mults @ cnt_a, mults @ exp_a, mults @ obs_a
    c_b, e_b, o_b = mults @ cnt_b, mults @ exp_b, mults @ obs_b

    eces_a = np.array([ece_from_tables(c_a[b], e_a[b], o_a[b]) for b in range(n_boot)], dtype=np.float64)
    eces_b = np.array([ece_from_tables(c_b[b], e_b[b], o_b[b]) for b in range(n_boot)], dtype=np.float64)

    obs_ece_a = ece_from_tables(cnt_a.sum(axis=0), exp_a.sum(axis=0), obs_a.sum(axis=0))
    obs_ece_b = ece_from_tables(cnt_b.sum(axis=0), exp_b.sum(axis=0), obs_b.sum(axis=0))
    diff = eces_a - eces_b
    ratio = eces_b / np.maximum(eces_a, 1e-12)
    return {
        "obs_ece_a": round(obs_ece_a, 6),
        "obs_ece_b": round(obs_ece_b, 6),
        "obs_diff": round(obs_ece_a - obs_ece_b, 6),
        "diff_ci_low": round(float(np.quantile(diff, 0.025)), 6),
        "diff_ci_high": round(float(np.quantile(diff, 0.975)), 6),
        "p_value_a_lt_b": float(np.mean(diff >= 0.0)),
        "obs_ratio_b_over_a": round(obs_ece_b / max(obs_ece_a, 1e-12), 3),
        "ratio_ci_low": round(float(np.quantile(ratio, 0.025)), 3),
        "ratio_ci_high": round(float(np.quantile(ratio, 0.975)), 3),
        "ece_a_ci": [round(float(np.quantile(eces_a, 0.025)), 6), round(float(np.quantile(eces_a, 0.975)), 6)],
        "ece_b_ci": [round(float(np.quantile(eces_b, 0.025)), 6), round(float(np.quantile(eces_b, 0.975)), 6)],
        "n_boot": int(n_boot),
    }


def _compute_team_overlap_breakdown(
    folds_match: list[list[str]],
    catalog_csv: Path,
    unique_matches: list[str],
    match_idx: np.ndarray,
    frame_bkts: dict[str, np.ndarray],
) -> dict:
    slug_teams: dict[str, set[str]] = {}
    with open(catalog_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            slug_teams[Path(row["file_name"]).stem] = {row["team1"], row["team2"]}

    shared_matches = set()
    for f_idx, test_list in enumerate(folds_match):
        train_val_teams = {
            t for i, fl in enumerate(folds_match) if i != f_idx for mid in fl for t in slug_teams[mid]
        }
        for mid in test_list:
            if slug_teams[mid] & train_val_teams:
                shared_matches.add(mid)

    match_arr_str = np.asarray([unique_matches[idx] for idx in match_idx], dtype=object)
    is_shared = np.isin(match_arr_str, sorted(shared_matches))
    return {
        label: {
            b: round(float(np.nanmean(frame_bkts[b][mask_sub])), 4)
            for b in ("overall", "0-15s", "15s+", "never_seen")
        }
        for label, mask_sub in (("shared_team_18", is_shared), ("unseen_team_12", ~is_shared))
    }


def _run_eval_summary(probs: np.ndarray, all_cells, all_dts, all_silent, label: str, t0: float):
    bkts, means = extract_bucket_frame_nlls(probs, all_cells, all_dts)
    res = evaluate_predictions(probs, all_cells, all_dts, silent_mask=all_silent)
    full = summarize_evaluation(res)
    del res
    gc.collect()
    print(
        f"[{time.time()-t0:.1f}s] {label}: overall={means['overall']:.4f} "
        f"0-15s={means['0-15s']:.4f} ece_nt={full['ece_nontrivial_counts']:.5f}",
        flush=True,
    )
    return full, bkts, means


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible Slice 1 post-hoc benchmarks and bootstraps.")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/processed/shards"))
    parser.add_argument("--map-json", type=Path, default=Path("data/processed/maps/de_mirage_cells.json"))
    parser.add_argument("--catalog-csv", type=Path, default=Path("data/metadata/mirage_catalog.csv"))
    parser.add_argument("--cache-path", type=Path, default=Path("data/processed/cache/per_match"))
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/final_paper_metrics.json"))
    parser.add_argument("--n-boot", type=int, default=20000)
    parser.add_argument("--n-ece-boot", type=int, default=10000)
    args = parser.parse_args()

    t0 = time.time()
    map_meta = json.loads(args.map_json.read_text(encoding="utf-8"))
    num_cells = len(map_meta["cell_centroids"])
    shards = sorted(args.shards_dir.glob("*.jsonl"))
    sequences = load_round_sequences_jsonl(shards, num_cells=num_cells, cache_path=args.cache_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    folds_match = make_match_folds(sequences, n_folds=5, seed=42)
    p_emp, p_mix, oof_seqs, mix_params = eval_mix_loglin_oof(sequences, folds_match, num_cells)
    all_cells = [c for s in oof_seqs for c in s.unseen_cells]
    all_dts = [d for s in oof_seqs for d in s.unseen_dts]
    all_silent = np.concatenate([s.is_silent for s in oof_seqs], axis=0)
    unique_matches = sorted({s.match_id for s in oof_seqs})
    match_to_idx = {m: idx for idx, m in enumerate(unique_matches)}
    match_idx = np.asarray([match_to_idx[s.match_id] for s in oof_seqs for _ in s.unseen_cells], dtype=np.int64)
    n_matches = len(unique_matches)

    # Rust already applied visible_floor = 1e-4 once; do not re-mask uniform_probs or diffusion_probs.
    p_unif = np.concatenate([s.uniform_probs for s in oof_seqs], axis=0)
    p_diff = np.concatenate([s.diffusion_probs for s in oof_seqs], axis=0)

    models_full, bkts_map, exact_8dec, ece_tables, exact_eces = {}, {}, {}, {}, {}
    baseline_arrays = (
        ("uniform", p_unif),
        ("diffusion", p_diff),
        ("empirical_prior", p_emp),
        ("mix_regime_loglin", p_mix),
    )
    for name, arr in baseline_arrays:
        models_full[name], bkts_map[name], means_exact = _run_eval_summary(arr, all_cells, all_dts, all_silent, name, t0)
        exact_8dec[name] = {k: round(v, 8) for k, v in means_exact.items()}
        if name in ("empirical_prior", "mix_regime_loglin"):
            ex_ece, c_t, e_t, o_t = extract_match_microbins_for_ece(arr, all_cells, match_idx, n_matches, n_micro=2000)
            approx_ece = ece_from_tables(c_t.sum(axis=0), e_t.sum(axis=0), o_t.sum(axis=0))
            exact_eces[name] = {"exact_ece": round(ex_ece, 8), "microbin_ece": round(approx_ece, 8)}
            ece_tables[name] = (c_t, e_t, o_t)
    del p_unif, p_diff, p_emp, p_mix
    gc.collect()

    model_specs = (
        ("gru_sideclock_3s_cal", "gru_sideclock_oof", "gru", True, False, 32),
        ("mlp_3s_cal", "mlp_30m_oof", "mlp", False, False, 32),
        ("mlp_1s_seed0_cal", "mlp_30m_oof", "mlp", False, True, 32),
        ("gru_3s_cal", "gru_30m_oof", "gru", False, False, 32),
        ("gru_1s_seed0_cal", "gru_30m_oof", "gru", False, True, 32),
        ("trf_3s_cal", "transformer_30m_oof", "transformer", False, False, 16),
        ("trf_1s_seed0_cal", "transformer_30m_oof", "transformer", False, True, 16),
    )

    loaded_summaries = {}
    shuffle_null_recheck = {}
    for name, dir_name, arch, sco, s0, bs in model_specs:
        odir = args.outputs_dir / dir_name
        summ = json.loads((odir / "oof_summary.json").read_text(encoding="utf-8"))
        loaded_summaries[dir_name] = summ
        probs, unmasked_logits = eval_ckpt_model_oof(
            sequences, folds_match, num_cells, odir, arch, summ, device,
            batch_size=bs, side_clock_only=sco, seed0_only=s0,
        )
        models_full[name], bkts_map[name], means_exact = _run_eval_summary(probs, all_cells, all_dts, all_silent, name, t0)
        exact_8dec[name] = {k: round(v, 8) for k, v in means_exact.items()}

        if name != "gru_sideclock_3s_cal":
            ex_ece, c_t, e_t, o_t = extract_match_microbins_for_ece(probs, all_cells, match_idx, n_matches, n_micro=2000)
            approx_ece = ece_from_tables(c_t.sum(axis=0), e_t.sum(axis=0), o_t.sum(axis=0))
            exact_eces[name] = {"exact_ece": round(ex_ece, 8), "microbin_ece": round(approx_ece, 8)}
            ece_tables[name] = (c_t, e_t, o_t)

        if name == "gru_3s_cal":
            models_full["gru_3s_cal_team_overlap_breakdown"] = _compute_team_overlap_breakdown(
                folds_match, args.catalog_csv, unique_matches, match_idx, bkts_map[name]
            )
            shuffle_null_recheck["gru_3s_cal_unmasked_logits"] = run_shuffle_null(
                oof_seqs, unmasked_logits, 1.0, n_seeds=5
            )
        del probs, unmasked_logits
        gc.collect()

    del oof_seqs

    def _boot_all(m_name: str, b_name: str):
        return {
            bkt: fast_paired_match_bootstrap(match_idx, n_matches, bkts_map[m_name][bkt], bkts_map[b_name][bkt], n_boot=args.n_boot, seed=42)
            for bkt in ("overall", "0-15s", "15s+", "never_seen")
        }

    boot_vs_mix = {
        m_name: _boot_all(m_name, "mix_regime_loglin")
        for m_name in ("gru_sideclock_3s_cal", "mlp_3s_cal", "mlp_1s_seed0_cal", "gru_3s_cal", "gru_1s_seed0_cal", "trf_3s_cal", "trf_1s_seed0_cal")
    }
    boot_vs_sideclock = {m: _boot_all(m, "gru_sideclock_3s_cal") for m in ("gru_3s_cal", "trf_3s_cal", "mlp_3s_cal")}
    pairwise = {
        "gru_3s_vs_trf_3s": _boot_all("gru_3s_cal", "trf_3s_cal"),
        "gru_1s_vs_trf_1s": _boot_all("gru_1s_seed0_cal", "trf_1s_seed0_cal"),
        "gru_3s_vs_mlp_3s": _boot_all("gru_3s_cal", "mlp_3s_cal"),
        "trf_3s_vs_mlp_3s": _boot_all("trf_3s_cal", "mlp_3s_cal"),
        "trf_3s_vs_trf_1s": _boot_all("trf_3s_cal", "trf_1s_seed0_cal"),
        "gru_3s_vs_gru_1s": _boot_all("gru_3s_cal", "gru_1s_seed0_cal"),
        "gru_3s_vs_diffusion": _boot_all("gru_3s_cal", "diffusion"),
        "gru_3s_vs_empirical_prior": _boot_all("gru_3s_cal", "empirical_prior"),
        "trf_3s_vs_diffusion": _boot_all("trf_3s_cal", "diffusion"),
        "trf_3s_vs_empirical_prior": _boot_all("trf_3s_cal", "empirical_prior"),
        "sideclock_vs_diffusion": _boot_all("gru_sideclock_3s_cal", "diffusion"),
        "sideclock_vs_empirical_prior": _boot_all("gru_sideclock_3s_cal", "empirical_prior"),
        "mix_vs_diffusion": _boot_all("mix_regime_loglin", "diffusion"),
        "mix_vs_empirical_prior": _boot_all("mix_regime_loglin", "empirical_prior"),
    }

    ece_boots = {
        "gru_3s_vs_empirical_prior": bootstrap_ece_pair(ece_tables["gru_3s_cal"], ece_tables["empirical_prior"], n_matches, n_boot=args.n_ece_boot),
        "gru_3s_vs_mix_loglin": bootstrap_ece_pair(ece_tables["gru_3s_cal"], ece_tables["mix_regime_loglin"], n_matches, n_boot=args.n_ece_boot),
        "gru_3s_vs_mlp_3s": bootstrap_ece_pair(ece_tables["gru_3s_cal"], ece_tables["mlp_3s_cal"], n_matches, n_boot=args.n_ece_boot),
        "gru_3s_vs_trf_3s": bootstrap_ece_pair(ece_tables["gru_3s_cal"], ece_tables["trf_3s_cal"], n_matches, n_boot=args.n_ece_boot),
        "gru_3s_vs_gru_1s": bootstrap_ece_pair(ece_tables["gru_3s_cal"], ece_tables["gru_1s_seed0_cal"], n_matches, n_boot=args.n_ece_boot),
        "trf_3s_vs_trf_1s": bootstrap_ece_pair(ece_tables["trf_3s_cal"], ece_tables["trf_1s_seed0_cal"], n_matches, n_boot=args.n_ece_boot),
    }

    del all_cells, all_dts, all_silent, bkts_map, ece_tables
    gc.collect()

    # Team-component disjoint 5-fold sensitivity analysis
    folds_team = make_team_component_folds(sequences, args.catalog_csv, n_folds=5, seed=42)
    _, p_mix_team, oof_seqs_t, team_mix_params = eval_mix_loglin_oof(sequences, folds_team, num_cells)
    t_cells = [c for s in oof_seqs_t for c in s.unseen_cells]
    t_dts = [d for s in oof_seqs_t for d in s.unseen_dts]
    t_silent = np.concatenate([s.is_silent for s in oof_seqs_t], axis=0)
    t_matches = sorted({s.match_id for s in oof_seqs_t})
    tm_to_idx = {m: idx for idx, m in enumerate(t_matches)}
    t_match_idx = np.asarray([tm_to_idx[s.match_id] for s in oof_seqs_t for _ in s.unseen_cells], dtype=np.int64)
    del oof_seqs_t

    sum_mix_t, bkt_mix_t, _ = _run_eval_summary(p_mix_team, t_cells, t_dts, t_silent, "mix_team_disjoint", t0)
    del p_mix_team
    gc.collect()

    gru_team_sum = json.loads((args.outputs_dir / "gru_team_oof" / "oof_summary.json").read_text(encoding="utf-8"))
    p_gru_team, _ = eval_ckpt_model_oof(
        sequences, folds_team, num_cells, args.outputs_dir / "gru_team_oof", "gru", gru_team_sum, device, batch_size=32
    )
    sum_gru_t, bkt_gru_t, _ = _run_eval_summary(p_gru_team, t_cells, t_dts, t_silent, "gru_team_disjoint", t0)
    del p_gru_team
    gc.collect()

    boot_team_vs_mix = {
        bkt: fast_paired_match_bootstrap(t_match_idx, len(t_matches), bkt_gru_t[bkt], bkt_mix_t[bkt], n_boot=args.n_boot, seed=42)
        for bkt in ("overall", "0-15s", "15s+", "never_seen")
    }

    bc_train, _, bc_test = split_sequences_by_match(sequences, seed=42)
    bc_trivial = compute_bc_trivial_baselines(bc_train, bc_test)
    bc_summary_path = args.outputs_dir / "bc_summary.json"
    bc_section = json.loads(bc_summary_path.read_text(encoding="utf-8")) if bc_summary_path.exists() else bc_trivial

    out = {
        "n_boot": args.n_boot,
        "n_ece_boot": args.n_ece_boot,
        "mix_loglin_val_params_match_folds": mix_params,
        "mix_loglin_val_params_team_folds": team_mix_params,
        "models_match_folds": models_full,
        "exact_target_nlls_8dec": exact_8dec,
        "exact_vs_microbin_ece": exact_eces,
        "shuffle_null_recheck": shuffle_null_recheck,
        "boot20k_vs_mix_loglin": boot_vs_mix,
        "boot20k_vs_gru_sideclock_3s_cal": boot_vs_sideclock,
        "boot20k_pairwise": pairwise,
        "boot10k_ece_nontrivial": ece_boots,
        "team_disjoint": {
            "mix_regime_loglin": sum_mix_t,
            "gru_3s_cal": sum_gru_t,
            "boot20k_vs_mix_loglin": boot_team_vs_mix,
            "raw_and_ablation_from_run": {
                k: gru_team_sum[k]
                for k in ("model_raw", "model_calibrated", "model_ally_angle_ablated", "shuffle_null", "fold_temperatures")
            },
        },
        "raw_and_ablation_summaries": {
            "gru_3s": {
                k: loaded_summaries["gru_30m_oof"][k]
                for k in ("model_raw", "model_calibrated", "model_ally_angle_ablated", "shuffle_null", "fold_temperatures")
            },
            "transformer_3s": {
                k: loaded_summaries["transformer_30m_oof"][k]
                for k in ("model_raw", "model_calibrated", "model_ally_angle_ablated", "shuffle_null", "fold_temperatures")
            },
            "mlp_3s": {
                k: loaded_summaries["mlp_30m_oof"][k]
                for k in ("model_raw", "model_calibrated", "model_ally_angle_ablated", "shuffle_null", "fold_temperatures")
            },
            "gru_sideclock_3s": {
                k: loaded_summaries["gru_sideclock_oof"][k]
                for k in ("model_raw", "model_calibrated", "shuffle_null", "fold_temperatures")
            },
        },
        "bc_sanity_check": bc_section,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[{time.time()-t0:.1f}s] WROTE {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
