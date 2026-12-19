# Changelog

All notable methodological, baseline, and reproducibility fixes for this project are documented here.

## `v1.0-slice1` — 2026-12-19 (Camera-Ready Paper & Release Metadata)
- **Hypothesis wording:** Qualified the `BeliefMLP` vs. `BeliefGRU` `0–2 s` explanation in `paper/main.tex` and `README.md` as *"we hypothesize"* because no `BeliefGRU`-with-skip-connection ablation has been run.
- **Code & Data Availability:** Added a `Code and Data Availability` section in `paper/main.tex` citing commit `46d068e` (the code/results commit that produced all reported metrics) and release tag `v1.0-slice1` (the commit containing the final compiled PDF).
- **Offline-analysis scope:** Added an explicit disclaimer in `README.md` and `paper/main.tex` confirming this repository is strictly offline `.dem` replay analysis with no live-game access, memory reading, or overlays.
- **Reference verification:** Confirmed exact titles, authors, and venues for references `[7]` (Synnaeve et al., *NeurIPS* 2018), `[12]` (Durst et al., *SCA* 2024), `[13]` (Wang et al., *WSC* 2025), and `[14]` (Wang et al., *arXiv:2510.19150*, 2025).

## `46d068e` — 2026-12-18 (Baseline Correctness & Reproducibility Fixes)
- **Fixed double visibility masking on non-neural baselines:** `crates/cs2-belief-core` (`uniform_reachable_baseline`, `navmesh_diffusion_baseline`) already applied `visible_floor = 1e-4` once. Removed duplicate `apply_visibility_mask(..., vis_mult=1e-4)` calls in `python/run_kfold_gate.py`, `python/run_posthoc_analysis.py`, and `python/export_demo_and_gif.py`, and applied `softmax` without re-masking in `MixRegimeLogLin`.
  - `Uniform`: `4.7825` → **`4.7512`** overall; `4.4907` → **`4.3667`** in `0–15 s`
  - `Navmesh Diffusion`: `4.6557` → **`4.6200`** overall; `4.2642` → **`4.1235`** in `0–15 s`
  - `MixRegimeLogLin`: `4.1722` → **`4.1350`** overall; `4.2428` → **`4.1151`** in `0–15 s`
  - `BeliefGRU` (3-seed Cal.) vs. `MixRegimeLogLin`: `-0.4734` overall, `-1.0104` frame-weighted in `0–15 s` (`30/30` matches, `p < 5e-5`)
- **Fixed Behavior Cloning target leakage (`nxt.vel`):** Updated `crates/cs2-etl/src/main.rs` (`build_bc_action_target`) to record next-tick velocity `[nxt.vel[0], nxt.vel[1]]` instead of echoing current-tick `cur.vel`, added Rust unit test `bc_action_target_uses_next_tick_velocity_and_deltas`, regenerated all 30 Mirage `.jsonl` shards (`789,331` frames), and re-ran `python/train_bc.py` with exact frame-weighted `Zero` and `Train-Mean` baselines:
  - `BC GRU`: `0.1225` → **`0.1257`** total loss (`move_mse`: `0.0889` → **`0.0981`** vs. `Train-Mean` `0.1562`; `fire_bce`: **`0.1062`** vs. `0.1307`; `aim_mse`: **`0.0471`** vs. `0.0469`)
- **Fixed donor visibility-mask leakage in shuffle null:** Passed unmasked calibrated log-probabilities (`vis_masks=None`) into `run_shuffle_null` in `python/run_kfold_gate.py`. Shuffled `BeliefGRU` NLL moved `4.9099` → **`7.8914`** overall (`8.6308` in `0–15 s`) because removing donor masks exposes unconstrained visible-cell raw logits under `mask_and_log_softmax`. Added `test_unmasked_shuffle_null_avoids_donor_visibility_leak` and `test_single_masked_mix_and_microbin_ece`.
- **Reproducibility & polish:** Committed `python/run_posthoc_analysis.py` and `data/metadata/mirage_catalog.csv` (whitelisted in `.gitignore`), made `scripts/fetch_hf_demos.py` cross-platform (`curl` / `urllib` fallback), fixed `docs/demo/sample_rounds.json` subsampling to true 2 Hz, added the `Smoke` legend marker to `docs/figures/heatmap_over_time.png`, clarified that smokes/infernos/kill-feed act through the Rust filter rather than direct neural channels, and updated `paper/main.pdf`, `README.md`, `docs/slice1_final_report.md`, and `docs/index.html`.

## `998be01` — 2026-12-17 (Post-Hoc Controls & Review Revisions)
- Tightened abstract, added `Side+Clock Only` continuous static baseline, `BeliefMLP` memoryless ablation, 3-seed `BeliefTransformer`, connected-component team-disjoint CV for `BeliefGRU`, `n_boot = 10,000` ECE bootstrap CIs, explicit post-hoc labeling, and `Gate.md` provenance disclosure.
