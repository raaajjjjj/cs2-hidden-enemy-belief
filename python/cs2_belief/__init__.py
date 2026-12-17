"""Calibrated belief-state modeling for hidden enemy positions in CS2 demos (Slice 1)."""

from cs2_belief.metrics import (
    TIME_BUCKETS,
    apply_temperature_to_logits,
    apply_visibility_mask,
    bucket_time_since_seen,
    compute_calibration_bins,
    compute_equal_mass_calibration_bins,
    elapsed_time_bin,
    evaluate_per_match,
    evaluate_predictions,
    expected_calibration_error,
    fit_temperature_on_logits,
    paired_match_bootstrap,
    run_shuffle_null,
    summarize_evaluation,
)

__all__ = [
    "TIME_BUCKETS",
    "apply_temperature_to_logits",
    "apply_visibility_mask",
    "bucket_time_since_seen",
    "compute_calibration_bins",
    "compute_equal_mass_calibration_bins",
    "elapsed_time_bin",
    "evaluate_per_match",
    "evaluate_predictions",
    "expected_calibration_error",
    "fit_temperature_on_logits",
    "paired_match_bootstrap",
    "run_shuffle_null",
    "summarize_evaluation",
]
