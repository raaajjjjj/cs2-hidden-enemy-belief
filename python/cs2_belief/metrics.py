from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

TIME_BUCKETS = ("0-2s", "2-5s", "5-15s", "15s+", "never_seen")
ELAPSED_BIN_EDGES = (0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0, float("inf"))
VIS_MULT_DEFAULT = 1e-4


def elapsed_time_bin(round_elapsed_secs: float) -> int:
    """Assign round clock seconds to a discrete bin for empirical priors & shuffle null."""
    t = max(0.0, float(round_elapsed_secs))
    for i in range(len(ELAPSED_BIN_EDGES) - 1):
        if ELAPSED_BIN_EDGES[i] <= t < ELAPSED_BIN_EDGES[i + 1]:
            return i
    return len(ELAPSED_BIN_EDGES) - 2


def bucket_time_since_seen(dt_secs: float | None) -> str:
    """Assign an unseen enemy's time-since-last-seen into a Slice 1 stratification bucket."""
    if dt_secs is None or np.isnan(dt_secs):
        return "never_seen"
    if dt_secs < 2.0:
        return "0-2s"
    if dt_secs < 5.0:
        return "2-5s"
    if dt_secs < 15.0:
        return "5-15s"
    return "15s+"


def apply_visibility_mask(
    probs: np.ndarray,
    visible_mask: np.ndarray,
    vis_mult: float = VIS_MULT_DEFAULT,
    floor: float = 1e-6,
) -> np.ndarray:
    """Apply identical visible-cell attenuation and simplex renormalization to any predictor."""
    p = np.maximum(np.asarray(probs, dtype=np.float64), floor)
    vis = np.asarray(visible_mask) > 0.5
    p = np.where(vis, p * vis_mult, p)
    p = np.maximum(p, 1e-12)
    p /= np.sum(p, axis=-1, keepdims=True)
    return p.astype(np.float32)


def unseen_enemy_nll(
    probs: np.ndarray,
    unseen_cells: Sequence[int],
    eps: float = 1e-6,
) -> float:
    """Mean negative log-likelihood across the unseen alive enemy cells in one frame."""
    if len(unseen_cells) == 0:
        return float("nan")
    p = np.clip(probs[np.asarray(unseen_cells, dtype=np.int64)], eps, 1.0)
    return float(-np.mean(np.log(p)))


@dataclass
class CalibrationBins:
    bin_edges: np.ndarray
    bin_confs: np.ndarray
    bin_accs: np.ndarray
    bin_counts: np.ndarray
    ece: float


def compute_equal_mass_calibration_bins(
    predicted: np.ndarray,
    observed: np.ndarray,
    n_bins: int = 10,
) -> CalibrationBins:
    """Compute equal-mass (quantile) reliability bins and calibration error.

    Works both for single-enemy probability calibration (`p_c` vs `n_c / K`) and
    expected-count calibration (`K * p_c` vs `n_c`), without independence assumptions.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    obs = np.asarray(observed, dtype=np.float64)
    if len(pred) == 0:
        return CalibrationBins(
            bin_edges=np.array([0.0, 1.0]),
            bin_confs=np.zeros(1),
            bin_accs=np.zeros(1),
            bin_counts=np.zeros(1, dtype=np.int64),
            ece=0.0,
        )

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(pred, quantiles))
    if len(edges) < 2:
        edges = np.array([float(np.min(pred)), float(np.max(pred)) + 1e-9])

    m_bins = len(edges) - 1
    bin_confs = np.zeros(m_bins, dtype=np.float64)
    bin_accs = np.zeros(m_bins, dtype=np.float64)
    bin_counts = np.zeros(m_bins, dtype=np.int64)

    total = len(pred)
    ece = 0.0
    for i in range(m_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (pred >= lo) & (pred <= hi)
        else:
            mask = (pred > lo) & (pred <= hi)
        cnt = int(np.sum(mask))
        bin_counts[i] = cnt
        if cnt > 0:
            bin_confs[i] = float(np.mean(pred[mask]))
            bin_accs[i] = float(np.mean(obs[mask]))
            ece += (cnt / max(total, 1)) * abs(bin_accs[i] - bin_confs[i])

    return CalibrationBins(
        bin_edges=edges,
        bin_confs=bin_confs,
        bin_accs=bin_accs,
        bin_counts=bin_counts,
        ece=float(ece),
    )


def compute_calibration_bins(
    confidences: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> CalibrationBins:
    """Backward-compatible fixed-width bin wrapper."""
    confidences = np.asarray(confidences, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_confs = np.zeros(n_bins, dtype=np.float64)
    bin_accs = np.zeros(n_bins, dtype=np.float64)
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    total = len(confidences)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(np.sum(mask))
        bin_counts[i] = cnt
        if cnt > 0:
            bin_confs[i] = float(np.mean(confidences[mask]))
            bin_accs[i] = float(np.mean(targets[mask]))
            ece += (cnt / max(total, 1)) * abs(bin_accs[i] - bin_confs[i])
    return CalibrationBins(
        bin_edges=edges,
        bin_confs=bin_confs,
        bin_accs=bin_accs,
        bin_counts=bin_counts,
        ece=float(ece),
    )


def expected_calibration_error(
    confidences: np.ndarray,
    targets: np.ndarray,
    n_bins: int = 15,
) -> float:
    return compute_calibration_bins(confidences, targets, n_bins=n_bins).ece


def fit_temperature_on_logits(
    val_logits: np.ndarray,
    val_unseen_cells: Sequence[Sequence[int]],
    val_vis_masks: np.ndarray | None = None,
    vis_mult: float = VIS_MULT_DEFAULT,
) -> float:
    """Fit a single positive scalar temperature T on validation logits minimizing NLL."""
    num_cells = val_logits.shape[-1]
    valid_indices = [i for i, c in enumerate(val_unseen_cells) if len(c) > 0]
    if not valid_indices:
        return 1.0

    logits_t = torch.from_numpy(val_logits[valid_indices]).float()
    targets_t = torch.zeros((len(valid_indices), num_cells), dtype=torch.float32)
    for row_idx, frame_idx in enumerate(valid_indices):
        cells = val_unseen_cells[frame_idx]
        w = 1.0 / len(cells)
        for c in cells:
            targets_t[row_idx, c] += w

    vis_bias = torch.zeros_like(logits_t)
    if val_vis_masks is not None:
        vis_b = torch.from_numpy(val_vis_masks[valid_indices] > 0.5)
        vis_bias = vis_b.float() * float(np.log(vis_mult))

    log_temp = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_temp], lr=0.2, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        scaled = (logits_t / temp) + vis_bias
        log_probs = F.log_softmax(scaled, dim=-1)
        loss = -(targets_t * log_probs).sum(dim=-1).mean()
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(min=0.05, max=20.0).item())


def apply_temperature_to_logits(
    logits: np.ndarray,
    temperature: float,
    vis_masks: np.ndarray | None = None,
    vis_mult: float = VIS_MULT_DEFAULT,
) -> np.ndarray:
    """Convert raw logits + temperature + optional visibility mask into calibrated probabilities."""
    scaled = logits.astype(np.float64) / max(float(temperature), 1e-3)
    if vis_masks is not None:
        scaled = np.where(vis_masks > 0.5, scaled + np.log(vis_mult), scaled)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    probs = np.exp(scaled)
    probs /= np.sum(probs, axis=-1, keepdims=True)
    return probs.astype(np.float32)


@dataclass
class BootstrapResult:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value: float
    n_matches: int


def paired_match_bootstrap(
    match_ids: Sequence[str],
    model_scores: Sequence[float],
    baseline_scores: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapResult:
    """Paired cluster bootstrap over matches for (model_score - baseline_score)."""
    match_arr = np.asarray(match_ids)
    diffs = np.asarray(model_scores, dtype=np.float64) - np.asarray(
        baseline_scores, dtype=np.float64
    )
    valid = ~np.isnan(diffs)
    match_arr = match_arr[valid]
    diffs = diffs[valid]

    unique_matches, inverse = np.unique(match_arr, return_inverse=True)
    n_matches = len(unique_matches)
    if n_matches == 0:
        raise ValueError("No valid samples for bootstrap evaluation.")

    match_sums = np.bincount(inverse, weights=diffs, minlength=n_matches).astype(np.float64)
    match_counts = np.bincount(inverse, minlength=n_matches).astype(np.float64)

    observed_diff = float(np.sum(match_sums) / np.sum(match_counts))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_matches, size=(n_boot, n_matches))
    boot_diffs = np.sum(match_sums[draws], axis=1) / np.sum(match_counts[draws], axis=1)

    return BootstrapResult(
        mean_diff=observed_diff,
        ci_low=float(np.quantile(boot_diffs, alpha / 2.0)),
        ci_high=float(np.quantile(boot_diffs, 1.0 - alpha / 2.0)),
        p_value=float(np.mean(boot_diffs >= 0.0)),
        n_matches=n_matches,
    )


def evaluate_predictions(
    probs_matrix: np.ndarray,
    unseen_cells_per_frame: Sequence[Sequence[int]],
    unseen_dts_per_frame: Sequence[Sequence[float | None]],
    silent_mask: Sequence[bool] | None = None,
    n_bins: int = 10,
    min_expected_count: float = 0.02,
) -> dict:
    """Evaluate NLL (primary, overall & stratified), Brier, and equal-mass / q>0.05 calibration."""
    n_frames, num_cells = probs_matrix.shape
    frame_nlls = np.full(n_frames, np.nan, dtype=np.float64)
    frame_briers = np.full(n_frames, np.nan, dtype=np.float64)

    rows, cols, weights, bkt_ids = [], [], [], []
    k_per_frame = np.zeros(n_frames, dtype=np.int32)
    bkt_code_map = {"0-2s": 0, "2-5s": 1, "5-15s": 2, "15s+": 3, "never_seen": 4}
    for i, (cells, dts) in enumerate(zip(unseen_cells_per_frame, unseen_dts_per_frame)):
        k = len(cells)
        if k == 0:
            continue
        k_per_frame[i] = k
        w = 1.0 / k
        for c, dt in zip(cells, dts):
            rows.append(i)
            cols.append(c)
            weights.append(w)
            bkt_ids.append(bkt_code_map[bucket_time_since_seen(dt)])

    valid_mask = k_per_frame > 0
    if rows:
        rows_a = np.asarray(rows, dtype=np.int64)
        cols_a = np.asarray(cols, dtype=np.int64)
        w_a = np.asarray(weights, dtype=np.float64)
        b_a = np.asarray(bkt_ids, dtype=np.int8)

        probs_tc = np.clip(probs_matrix[rows_a, cols_a].astype(np.float64), 1e-6, 1.0)
        nlls_t = -np.log(probs_tc)

        valid_sums = np.bincount(rows_a, weights=nlls_t * w_a, minlength=n_frames)
        frame_nlls[valid_mask] = valid_sums[valid_mask]

        stratified_summary = {}
        for bkt_name, code in bkt_code_map.items():
            m = b_a == code
            stratified_summary[bkt_name] = {
                "count": int(np.sum(m)),
                "nll": float(np.mean(nlls_t[m])) if np.any(m) else float("nan"),
            }
        m015 = b_a <= 2
        stratified_summary["0-15s"] = {
            "count": int(np.sum(m015)),
            "nll": float(np.mean(nlls_t[m015])) if np.any(m015) else float("nan"),
        }

        if silent_mask is not None:
            sil_arr = np.asarray(silent_mask, dtype=bool)
            sil_vals = frame_nlls[valid_mask & sil_arr]
            act_vals = frame_nlls[valid_mask & (~sil_arr)]
            silent_nll = float(np.mean(sil_vals)) if len(sil_vals) else float("nan")
            active_nll = float(np.mean(act_vals)) if len(act_vals) else float("nan")
            silent_count = int(len(sil_vals))
            active_count = int(len(act_vals))
        else:
            silent_nll = active_nll = float("nan")
            silent_count = active_count = 0

        valid_idx = np.flatnonzero(valid_mask)
        row_to_v = np.empty(n_frames, dtype=np.int64)
        row_to_v[valid_idx] = np.arange(len(valid_idx), dtype=np.int64)
        v_rows = row_to_v[rows_a]

        obs_cnt = np.zeros((len(valid_idx), num_cells), dtype=np.float32)
        np.add.at(obs_cnt, (v_rows, cols_a), 1.0)
        p32 = np.clip(probs_matrix[valid_idx], 0.0, 1.0).astype(np.float32, copy=False)
        k_v = k_per_frame[valid_idx][:, None].astype(np.float32)
        q_occ = (1.0 - np.power(1.0 - p32, k_v)).astype(np.float32, copy=False)
        y_occ = (obs_cnt > 0).astype(np.float32, copy=False)
        frame_briers[valid_idx] = np.mean((q_occ - y_occ) ** 2, axis=1)

        pred_cnt_flat = (k_v * p32).ravel()
        obs_cnt_flat = obs_cnt.ravel()
        eq_all = compute_equal_mass_calibration_bins(pred_cnt_flat, obs_cnt_flat, n_bins=n_bins)
        nt_mask = pred_cnt_flat >= min_expected_count
        eq_nontrivial = (
            compute_equal_mass_calibration_bins(pred_cnt_flat[nt_mask], obs_cnt_flat[nt_mask], n_bins=n_bins)
            if np.any(nt_mask)
            else compute_equal_mass_calibration_bins(np.array([0.0]), np.array([0.0]), n_bins=1)
        )
        del pred_cnt_flat, obs_cnt_flat, nt_mask, obs_cnt, p32, k_v

        occ_q_flat = q_occ.ravel()
        occ_y_flat = y_occ.ravel()
        del q_occ, y_occ
        q_gt_005_mask = occ_q_flat > 0.05
        q_gt_005_bins = (
            compute_equal_mass_calibration_bins(occ_q_flat[q_gt_005_mask], occ_y_flat[q_gt_005_mask], n_bins=n_bins)
            if np.any(q_gt_005_mask)
            else compute_equal_mass_calibration_bins(np.array([0.0]), np.array([0.0]), n_bins=1)
        )
        del occ_q_flat, occ_y_flat, q_gt_005_mask
    else:
        empty = compute_equal_mass_calibration_bins(np.array([0.0]), np.array([0.0]), n_bins=1)
        eq_all = eq_nontrivial = q_gt_005_bins = empty
        stratified_summary = {b: {"count": 0, "nll": float("nan")} for b in TIME_BUCKETS}
        stratified_summary["0-15s"] = {"count": 0, "nll": float("nan")}
        silent_nll = active_nll = float("nan")
        silent_count = active_count = 0

    return {
        "n_frames": int(np.sum(~np.isnan(frame_nlls))),
        "nll": float(np.nanmean(frame_nlls)),
        "brier": float(np.nanmean(frame_briers)),
        "ece_equal_mass_all_counts": eq_all.ece,
        "ece_nontrivial_counts": eq_nontrivial.ece,
        "ece_q_gt_005": q_gt_005_bins.ece,
        "nontrivial_count_bins": eq_nontrivial,
        "q_gt_005_bins": q_gt_005_bins,
        "frame_nlls": frame_nlls,
        "stratified_by_time_since_seen": stratified_summary,
        "silent_nll": silent_nll,
        "active_nll": active_nll,
        "silent_count": silent_count,
        "active_count": active_count,
    }


def summarize_evaluation(res: dict) -> dict:
    """Extract compact JSON-serializable metric summary from `evaluate_predictions` output."""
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


def _extract_sparse_targets(
    unseen_cells: Sequence[Sequence[int]],
    unseen_dts: Sequence[Sequence[float | None]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows, cols, weights, codes = [], [], [], []
    for i, (cells, dts) in enumerate(zip(unseen_cells, unseen_dts)):
        k = len(cells)
        if k == 0:
            continue
        w = 1.0 / k
        for c, dt in zip(cells, dts):
            rows.append(i)
            cols.append(c)
            weights.append(w)
            if dt is None or np.isnan(dt):
                codes.append(3)
            elif dt < 15.0:
                codes.append(1)
            else:
                codes.append(2)
    return (
        np.asarray(rows, dtype=np.int64),
        np.asarray(cols, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
        np.asarray(codes, dtype=np.int8),
        np.asarray([len(c) > 0 for c in unseen_cells], dtype=bool),
    )


def run_shuffle_null(
    test_seqs: Sequence,
    test_logits: np.ndarray,
    temperature: float,
    n_seeds: int = 5,
    base_seed: int = 100,
) -> dict[str, float]:
    """Shuffle observation-derived logits across distinct rounds within the same (side, elapsed_time_bin),
    while applying the target frame's true `visible_cell_mask`."""
    frame_seq_idx = []
    frame_side = []
    frame_tbin = []
    frame_vis = []
    for s_idx, s in enumerate(test_seqs):
        t_len = s.global_feats.shape[0]
        frame_seq_idx.extend([s_idx] * t_len)
        frame_side.extend([s.observer_side] * t_len)
        frame_tbin.extend(elapsed_time_bin(float(t)) for t in s.round_elapsed_secs)
        frame_vis.append(s.cell_feats[:, :, 0])

    frame_seq_idx_arr = np.asarray(frame_seq_idx, dtype=np.int64)
    frame_vis_arr = np.concatenate(frame_vis, axis=0)
    buckets: dict[tuple[str, int], np.ndarray] = {}
    for i, (side, tb) in enumerate(zip(frame_side, frame_tbin)):
        buckets.setdefault((side, tb), []).append(i)
    bucket_data = []
    for indices_list in buckets.values():
        indices = np.asarray(indices_list, dtype=np.int64)
        seqs_in_bkt = frame_seq_idx_arr[indices]
        uniq_seqs = np.unique(seqs_in_bkt)
        seq_others = {
            int(sid): indices[seqs_in_bkt != sid]
            for sid in uniq_seqs
        }
        bucket_data.append((indices, seqs_in_bkt, seq_others))

    test_cells = [c for s in test_seqs for c in s.unseen_cells]
    test_dts = [d for s in test_seqs for d in s.unseen_dts]
    rows_a, cols_a, w_a, codes_a, _ = _extract_sparse_targets(test_cells, test_dts)
    n_valid = int(np.sum(np.bincount(rows_a, minlength=len(test_cells)) > 0)) if len(rows_a) else 0
    m015 = codes_a == 1
    mnev = codes_a == 3

    overall_nlls, s015_nlls, s_never_nlls = [], [], []
    n_total = len(test_cells)
    for seed_offset in range(n_seeds):
        rng = np.random.default_rng(base_seed + seed_offset)
        perm_map = np.arange(n_total, dtype=np.int64)
        for indices, seqs_in_bkt, seq_others in bucket_data:
            if len(indices) == 1:
                continue
            cand = rng.permutation(indices)
            same = frame_seq_idx_arr[cand] == seqs_in_bkt
            if np.any(same):
                bad_pos = np.where(same)[0]
                for pos in bad_pos:
                    others = seq_others[int(seqs_in_bkt[pos])]
                    if len(others) > 0:
                        cand[pos] = int(others[int(rng.integers(0, len(others)))])
            perm_map[indices] = cand

        shuffled_logits = test_logits[perm_map]
        probs = apply_temperature_to_logits(shuffled_logits, temperature, frame_vis_arr)
        target_nlls = -np.log(np.clip(probs[rows_a, cols_a], 1e-6, 1.0))
        overall_nlls.append(float(np.sum(target_nlls * w_a) / max(n_valid, 1)))
        s015_nlls.append(float(np.mean(target_nlls[m015])) if np.any(m015) else float("nan"))
        s_never_nlls.append(float(np.mean(target_nlls[mnev])) if np.any(mnev) else float("nan"))
        del shuffled_logits, probs, target_nlls

    return {
        "n_seeds": n_seeds,
        "nll_mean": float(np.mean(overall_nlls)),
        "nll_std": float(np.std(overall_nlls)),
        "nll_0_15s_mean": float(np.mean(s015_nlls)),
        "nll_0_15s_std": float(np.std(s015_nlls)),
        "nll_never_seen_mean": float(np.mean(s_never_nlls)),
    }


def evaluate_per_match(
    match_ids: Sequence[str],
    probs_matrix: np.ndarray,
    unseen_cells_per_frame: Sequence[Sequence[int]],
    unseen_dts_per_frame: Sequence[Sequence[float | None]],
) -> dict[str, dict]:
    """Compute per-match NLL (overall and 0-15s dynamic stratum) cleanly."""
    rows_a, cols_a, w_a, codes_a, valid_frame = _extract_sparse_targets(
        unseen_cells_per_frame, unseen_dts_per_frame
    )
    target_nlls = -np.log(np.clip(probs_matrix[rows_a, cols_a], 1e-6, 1.0)) if len(rows_a) else np.empty(0)
    frame_nll = np.zeros(len(unseen_cells_per_frame), dtype=np.float64)
    if len(rows_a):
        np.add.at(frame_nll, rows_a, target_nlls * w_a)

    match_arr = np.asarray(match_ids)
    unique_matches, m_inv = np.unique(match_arr, return_inverse=True)
    target_m = m_inv[rows_a] if len(rows_a) else np.empty(0, dtype=np.int64)

    out: dict[str, dict] = {}
    for idx_m, mid in enumerate(unique_matches):
        f_mask = (m_inv == idx_m) & valid_frame
        t_mask_m = target_m == idx_m
        m015 = t_mask_m & (codes_a == 1)
        mnev = t_mask_m & (codes_a == 3)
        out[str(mid)] = {
            "n_frames": int(np.sum(f_mask)),
            "nll": float(np.mean(frame_nll[f_mask])) if np.any(f_mask) else float("nan"),
            "nll_0_15s": float(np.mean(target_nlls[m015])) if np.any(m015) else float("nan"),
            "nll_never_seen": float(np.mean(target_nlls[mnev])) if np.any(mnev) else float("nan"),
        }
    return out
