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

    unique_matches = np.unique(match_arr)
    n_matches = len(unique_matches)
    if n_matches == 0:
        raise ValueError("No valid samples for bootstrap evaluation.")

    match_sums = np.zeros(n_matches, dtype=np.float64)
    match_counts = np.zeros(n_matches, dtype=np.float64)
    for idx, mid in enumerate(unique_matches):
        m = match_arr == mid
        match_sums[idx] = float(np.sum(diffs[m]))
        match_counts[idx] = float(np.sum(m))

    observed_diff = float(np.sum(match_sums) / np.sum(match_counts))
    rng = np.random.default_rng(seed)
    boot_diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_matches, size=n_matches)
        boot_diffs[b] = np.sum(match_sums[draw]) / np.sum(match_counts[draw])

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
    n_frames = len(unseen_cells_per_frame)
    frame_nlls = np.full(n_frames, np.nan, dtype=np.float64)
    frame_briers = np.full(n_frames, np.nan, dtype=np.float64)

    all_pred_counts: list[np.ndarray] = []
    all_obs_counts: list[np.ndarray] = []
    all_occ_q: list[np.ndarray] = []
    all_occ_y: list[np.ndarray] = []

    strat_nlls: dict[str, list[float]] = {b: [] for b in TIME_BUCKETS}
    dyn_0_15_nlls: list[float] = []
    silent_nlls: list[float] = []
    active_nlls: list[float] = []

    for i in range(n_frames):
        cells = unseen_cells_per_frame[i]
        dts = unseen_dts_per_frame[i]
        k = len(cells)
        if k == 0:
            continue

        p = probs_matrix[i]
        fnll = unseen_enemy_nll(p, cells)
        frame_nlls[i] = fnll

        if silent_mask is not None:
            if silent_mask[i]:
                silent_nlls.append(fnll)
            else:
                active_nlls.append(fnll)

        obs_counts = np.zeros(len(p), dtype=np.float32)
        for c in cells:
            obs_counts[c] += 1.0

        p32 = np.clip(p, 0.0, 1.0).astype(np.float32, copy=False)
        q_occ = (1.0 - np.power(1.0 - p32, k)).astype(np.float32, copy=False)
        y_occ = (obs_counts > 0).astype(np.float32, copy=False)
        frame_briers[i] = float(np.mean((q_occ - y_occ) ** 2))

        all_pred_counts.append((k * p32).astype(np.float32, copy=False))
        all_obs_counts.append(obs_counts)
        all_occ_q.append(q_occ)
        all_occ_y.append(y_occ)

        for cell_idx, dt in zip(cells, dts):
            bucket = bucket_time_since_seen(dt)
            p_c = float(np.clip(p[cell_idx], 1e-6, 1.0))
            nll_c = -float(np.log(p_c))
            strat_nlls[bucket].append(nll_c)
            if bucket in ("0-2s", "2-5s", "5-15s"):
                dyn_0_15_nlls.append(nll_c)

    if all_pred_counts:
        pred_cnt = np.concatenate(all_pred_counts).astype(np.float32, copy=False)
        obs_cnt = np.concatenate(all_obs_counts).astype(np.float32, copy=False)
        del all_pred_counts, all_obs_counts

        eq_all = compute_equal_mass_calibration_bins(pred_cnt, obs_cnt, n_bins=n_bins)
        nt_mask = pred_cnt >= min_expected_count
        eq_nontrivial = (
            compute_equal_mass_calibration_bins(pred_cnt[nt_mask], obs_cnt[nt_mask], n_bins=n_bins)
            if np.any(nt_mask)
            else compute_equal_mass_calibration_bins(np.array([0.0]), np.array([0.0]), n_bins=1)
        )
        del pred_cnt, obs_cnt, nt_mask

        occ_q = np.concatenate(all_occ_q).astype(np.float32, copy=False)
        occ_y = np.concatenate(all_occ_y).astype(np.float32, copy=False)
        del all_occ_q, all_occ_y
        q_gt_005_mask = occ_q > 0.05
        q_gt_005_bins = (
            compute_equal_mass_calibration_bins(occ_q[q_gt_005_mask], occ_y[q_gt_005_mask], n_bins=n_bins)
            if np.any(q_gt_005_mask)
            else compute_equal_mass_calibration_bins(np.array([0.0]), np.array([0.0]), n_bins=1)
        )
        del occ_q, occ_y, q_gt_005_mask
    else:
        empty = compute_equal_mass_calibration_bins(np.array([0.0]), np.array([0.0]), n_bins=1)
        eq_all = eq_nontrivial = q_gt_005_bins = empty

    stratified_summary = {
        b: {
            "count": len(vals),
            "nll": float(np.mean(vals)) if vals else float("nan"),
        }
        for b, vals in strat_nlls.items()
    }
    stratified_summary["0-15s"] = {
        "count": len(dyn_0_15_nlls),
        "nll": float(np.mean(dyn_0_15_nlls)) if dyn_0_15_nlls else float("nan"),
    }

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
        "silent_nll": float(np.mean(silent_nlls)) if silent_nlls else float("nan"),
        "active_nll": float(np.mean(active_nlls)) if active_nlls else float("nan"),
        "silent_count": len(silent_nlls),
        "active_count": len(active_nlls),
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
        for t in range(s.global_feats.shape[0]):
            frame_seq_idx.append(s_idx)
            frame_side.append(s.observer_side)
            frame_tbin.append(elapsed_time_bin(float(s.round_elapsed_secs[t])))
            frame_vis.append(s.cell_feats[t, :, 0])

    frame_seq_idx_arr = np.asarray(frame_seq_idx)
    frame_vis_arr = np.stack(frame_vis, axis=0)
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
            for k, orig_i in enumerate(indices):
                cand = perm[k]
                if frame_seq_idx_arr[cand] == frame_seq_idx_arr[orig_i]:
                    others = indices[frame_seq_idx_arr[indices] != frame_seq_idx_arr[orig_i]]
                    if len(others) > 0:
                        cand = int(rng.choice(others))
                shuffled_logits[orig_i] = test_logits[cand]

        probs = apply_temperature_to_logits(shuffled_logits, temperature, frame_vis_arr)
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


def evaluate_per_match(
    match_ids: Sequence[str],
    probs_matrix: np.ndarray,
    unseen_cells_per_frame: Sequence[Sequence[int]],
    unseen_dts_per_frame: Sequence[Sequence[float | None]],
) -> dict[str, dict]:
    """Compute per-match NLL (overall and 0-15s dynamic stratum) cleanly."""
    match_arr = np.asarray(match_ids)
    out: dict[str, dict] = {}
    for mid in sorted(set(match_ids)):
        idx = np.where(match_arr == mid)[0]
        sub_probs = probs_matrix[idx]
        sub_cells = [unseen_cells_per_frame[i] for i in idx]
        sub_dts = [unseen_dts_per_frame[i] for i in idx]
        res = evaluate_predictions(sub_probs, sub_cells, sub_dts)
        out[mid] = {
            "n_frames": res["n_frames"],
            "nll": res["nll"],
            "nll_0_15s": res["stratified_by_time_since_seen"]["0-15s"]["nll"],
            "nll_never_seen": res["stratified_by_time_since_seen"]["never_seen"]["nll"],
        }
    return out
