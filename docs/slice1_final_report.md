# Slice 1 Final Report: Calibrated Belief About Hidden Enemy Positions from CS2 Demos

**Repository:** `cs2-hidden-enemy-belief` (`Gate.md` pre-registered at commit `ae302e7`)  
**Dataset:** 30 pro CS2 `de_mirage` matches (`patch 14141`, `blanchon/opencs2_dataset_demo`, `rounds >= 16`), 8 Hz sampling (`789,331` frames, `3,031,910` unseen-enemy targets across `1,280` observer-side round sequences, `155` walkable cells)  
**Verdict:** **`PASS`** (all 3 pre-registered criteria in `Gate.md` satisfied under 5-fold match-grouped OOF × 3 seeds/fold)

---

## 1. Executive Summary & Gate Verdict

Slice 1 tested whether a sequence model restricted strictly to **legal player/team observations** up to tick $t$ can predict **calibrated spatial probabilities** over unseen alive enemy positions on `de_mirage`—specifically beating a non-parametric **empirical `side × elapsed_time` prior** in both overall NLL and the dynamic **`0–15 s` recently-seen strata** where static round-clock priors fail.

Evaluated out-of-fold across **30 unique pro matches** (`5 folds`, `18 train / 6 val / 6 test` matches per fold, `3 seeds/fold = 15` trained models, validation temperature scaling $T \in [1.018, 1.066]$), `BeliefGRU` passed every pre-registered requirement in `Gate.md`:

| Gate Criterion (`Gate.md`) | Threshold | Observed Result (30 Matches, OOF) | Status |
| :--- | :--- | :--- | :---: |
| **1. Overall NLL vs. Empirical Prior** | 95% match-bootstrap CI `< 0` | `3.6616` vs. `4.3210` (**`-0.6595`**, 95% CI `[-0.6932, -0.6261]`, `p = 0.0000`) | **PASS** |
| **2. Dynamic `0–15 s` NLL vs. Empirical Prior** | 95% match-bootstrap CI `< 0` | `3.1386` vs. `4.8318` (**`-1.7109`**, 95% CI `[-1.7688, -1.6486]`, `p = 0.0000`) | **PASS** |
| **3. Within-`(side, time)` Shuffle Null** | Raises NLL by nonzero margin | Overall `+1.2483` nats (`4.9099 ± 0.0006`); `0–15 s` `+2.3110` nats (`5.4496 ± 0.0020`) | **PASS** |

---

## 2. System Architecture & Zero-Leakage Audit

1. **Rust ETL & Geometric Visibility (`crates/cs2-belief-core`, `crates/cs2-etl`, `awpy 3.7.0` + `rayon`):**
   - Reconstructs rounds, player states (`8 Hz`, `stride = 8`), kill feed, bomb actions, active smokes, and infernos directly from `.dem` binaries.
   - Clusters `de_mirage.nav` into $C = 155$ connected walkable cells (`cluster_radius = 280` Hammer units) with precomputed all-pairs navmesh Dijkstra distances (`MapCells`).
   - Enforces a type-level security boundary (`RawTickTruth` $\to$ `LegalObservation` + `HiddenTarget`): enemy sightings require $\pm 45^\circ$ horizontal FOV, BVH ray-occlusion clearance (`VisibilityMesh` over `de_mirage.mesh`), no intersecting active smoke sphere (`r = 144`), and un-blinded observer status. Hidden enemy health, money, future kills, and unseen bomb carrier positions are stripped.
   - **Audit checks:** `cargo test --workspace` (`4/4` leakage & baseline tests pass); `pytest` (`4/4` split, prior, calibration, and causal-mask tests pass); full scan of `128,994` pilot frames verified `0` NaNs and `0` invalid simplex sums (`2.11%` centroid-vs-body partial-cover mismatch and `24.06%` multi-enemy cell co-occupancy documented).
2. **Uniform Output Visibility Masking:**
   - Every predictor (`Uniform`, `Navmesh Diffusion`, `EmpiricalSideTimePrior`, and `BeliefGRU`) receives the identical `visible_cell_mask` attenuation (`vis_mult = 1e-4`, renormalized) at inference.

---

## 3. Quantitative Results (30-Match 5-Fold × 3-Seed OOF)

### A. Overall, Stratified NLL & Calibration (`789,331` frames)

| Predictor | Overall NLL ↓ | **`0–15s`** ↓ | `0–2s` ↓ | `2–5s` ↓ | `5–15s` ↓ | `15s+` ↓ | `never_seen` ↓ | Brier ↓ | Equal-Mass ECE (`K·p≥0.02`) ↓ | `q > 0.05` ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform (masked) | `4.7825` | `4.4907` | `4.1065` | `4.2666` | `4.8405` | `5.1242` | `4.7230` | `0.02122` | `0.00128` | `0.01148` |
| Navmesh Diffusion | `4.6557` | `4.2642` | `3.9040` | `4.0252` | `4.6081` | `5.0459` | `4.6087` | `0.02116` | `0.00591` | `0.01665` |
| Empirical Side×Time Prior | `4.3210` | `4.8318` | `5.3483` | `4.7315` | `4.5835` | `4.5903` | `3.9818` | `0.02039` | `0.00199` | `0.00941` |
| `BeliefGRU` (Raw) | `3.6618` | `3.1119` | `2.1322` | `3.1121` | `3.6876` | `4.1801` | `3.6576` | `0.01864` | `0.00324` | `0.00211` |
| **`BeliefGRU` (Val Temp-Calibrated)** | **`3.6616`** | `3.1386` | `2.2029` | `3.1360` | `3.6901` | **`4.1669`** | **`3.6533`** | `0.01865` | **`0.00072`** | `0.00232` |
| `BeliefGRU` (Ally Yaw Ablated) | `3.6882` | `3.1278` | `2.1663` | `3.1246` | `3.6949` | `4.1984` | `3.6816` | `0.01870` | `0.00130` | **`0.00197`** |
| `BeliefTransformer` (1 seed, Raw) | `3.7341` | `3.2161` | `2.1468` | `3.2558` | `3.8227` | `4.2633` | `3.7046` | `0.01880` | `0.00827` | `0.00685` |
| `BeliefTransformer` (1 seed, Val Temp-Cal.) | `3.7281` | `3.2433` | `2.2335` | `3.2781` | `3.8176` | `4.2391` | `3.6947` | `0.01878` | `0.00459` | `0.00334` |
| `BeliefTransformer` (Ally Yaw Ablated) | `3.7736` | `3.2361` | `2.1730` | `3.2658` | `3.8447` | `4.3063` | `3.7431` | `0.01888` | `0.00681` | `0.00582` |
| Shuffle Null (GRU 5 seeds) | `4.9099` | `5.4496` | — | — | — | — | `4.5541` | — | — | — |
| Shuffle Null (Transformer 5 seeds) | `4.9667` | `5.4869` | — | — | — | — | `4.6392` | — | — | — |

- **Match-clustered paired bootstrap (`n_matches = 30`, 2,000 resamples):**
  - `BeliefGRU (Cal)` vs. `Empirical Prior`: overall **`-0.6595`** `[-0.6932, -0.6261]`, `0–15s` **`-1.7109`** `[-1.7688, -1.6486]` (`p = 0.0000`).
  - `BeliefGRU (Cal)` vs. `Navmesh Diffusion`: overall **`-0.9941`** `[-1.0227, -0.9632]`, `0–15s` **`-1.1810`** `[-1.2328, -1.1265]` (`p = 0.0000`).
  - `BeliefTransformer (1 seed, Cal)` vs. `Empirical Prior`: overall **`-0.5930`** `[-0.6277, -0.5603]`, `0–15s` **`-1.6000`** `[-1.6592, -1.5358]` (`p = 0.0000`) — also clears all 3 `Gate.md` criteria independently.
  - `BeliefGRU (3 seeds, Cal)` vs. `BeliefTransformer (1 seed, Cal)`: `BeliefGRU` wins **`30/30`** matches overall (**`-0.0665`** nats, 95% CI `[-0.0738, -0.0594]`, `p = 0.0000`), **`30/30`** in `0–15s` (`-0.1047` pooled), **`29/30`** in `never_seen`, and cuts non-trivial count ECE by `6.4×` (`0.00072` vs. `0.00459`), noting GRU ensembles 3 seeds vs. 1 Transformer seed (`T ∈ [1.041, 1.065]`).
- **Silent vs. active combat windows (`silent` = no visible enemies and $\ge 5$ s since last kill):**
  - `Empirical Prior`: `4.1866` (silent) vs. `4.6771` (active).
  - `BeliefGRU (Cal)`: **`3.6952`** (silent) vs. **`3.5724`** (active).
- **Behavior-Cloning sanity check (`train_bc.py`, 852 train / 266 held-out test rounds, 10 epochs):**
  - Train loss `0.1902 -> 0.1122`; Held-out test loss `0.1225` (`move_mse = 0.0889`, `aim_mse = 0.0470`, `fire_bce = 0.1090`), confirming the legal observations encode usable tactical signal.

### B. Calibration & Heatmap-Over-Time Visualizations

![5-Fold OOF BeliefGRU Equal-Mass Calibration](figures/oof_reliability_model_eqmass.png)

![5-Fold OOF BeliefGRU q > 0.05 Calibration](figures/oof_reliability_model_q005.png)

![5-Fold OOF Empirical Prior Equal-Mass Calibration](figures/oof_reliability_empprior.png)

![OOF Belief Heatmap Over Time](figures/heatmap_over_time.png)

---

## 4. Claims Table

| Claim | Evidence | Status |
| :--- | :--- | :--- |
| Legal observations leak zero hidden server truth or future kills | Type boundary (`RawTickTruth -> LegalObservation`) + `4/4` Rust audit tests + `128,994`-frame shard scan (`0` NaNs, `0` invalid sums) | **Verified** |
| `BeliefGRU` outperforms static `side × time` priors both overall and in dynamic `0–15 s` tracking | `30`-match OOF: `-0.6595` nats overall, `-1.7109` nats in `0–15 s` (`95%` bootstrap CIs strictly `< 0`, `p = 0.0000`) | **Verified** |
| `BeliefGRU` conditions on round observation history rather than clock priors alone | Same-`(side, time)` shuffle null degrades NLL by `+1.2483` overall and `+2.3110` in `0–15 s` | **Verified** |
| Dynamic `0–15 s` performance does not rely on audio-driven teammate view-angle leaks | Zeroing all teammate `(cos yaw, sin yaw)` features shifts overall NLL by `+0.0266` and leaves `0–15 s` intact (`3.1386 -> 3.1278`) | **Verified** |
| Expected unseen-enemy cell counts $K \cdot p_c$ are well-calibrated | Val temperature ($T \approx 1.02\text{–}1.07$) achieves `0.00072` equal-mass count ECE (`K·p ≥ 0.02`) and `0.00232` `q > 0.05` ECE | **Verified** |

---

## 5. Negative Results, Limitations & Domain Gap

1. **Static clock priors account for most `never_seen` baseline gains:** `EmpiricalSideTimePrior` reaches `3.9818` in `never_seen` (`74.9%` of all `3,031,910` enemy targets), beating `Navmesh Diffusion` (`4.6087`) by `0.63` nats without any spatial tracking—showing why unstratified comparisons against diffusion inflate perceived tracking skill.
2. **Single-validation-match temperature tuning failed in the 6-match pilot:** Fitting $T$ on 1 validation match (`44` rounds) selected $T = 0.956 < 1$ and *worsened* test NLL (`4.0047 -> 4.0188`) and count ECE (`0.01175 -> 0.01530`). Scaling validation folds to 6 matches stabilized $T \in [1.018, 1.066]$ and cut non-trivial count ECE by `4.5×` (`0.00324 -> 0.00072`).
3. **`BeliefGRU` outperforms `BeliefTransformer` (1 seed/fold) on `30/30` matches:** Both architectures independently clear all `Gate.md` criteria (`p = 0.0000`), confirming causal tracking is not architecture-specific; however, the 3-seed `BeliefGRU` beats 1-seed `BeliefTransformer` (`d_model=128, 4 heads, max_seq_len=1536`) across all 30 matches (`3.6616` vs. `3.7281` overall, `3.1386` vs. `3.2433` in `0–15s`, `0.00072` vs. `0.00459` ECE) while training `~4×` faster on CPU. Note the `3`-seed vs. `1`-seed budget asymmetry caused by quadratic attention cost over 1,000+ tick rounds.
4. **Perfect-callout assumption:** Team-wide legal observations union all living allies' sightlines instantaneously; single-POV (`--strict-fpp`) inference without full radar callouts will yield higher uncertainty.
5. **Centroid-vs.-body occlusion (`2.11%`) and co-occupancy (`24.06%`):** Cell-centroid visibility mislabels partial-cover corners in `2.11%` of targets (mitigated by soft `1e-4` masking), and `Brier` assumes independent draws while teammates co-occupy cells in `24.06%` of frames.
6. **Pro-only bias & CS2 $\to$ Valorant domain gap:** All 30 demos come from pro HLTV matches on `de_mirage` (`patch 14141`), omitting ranked matchmaking variance, audio cues, and Valorant-specific mechanics (recon abilities, teleports, spike/economy differences, and agent movement speeds).
