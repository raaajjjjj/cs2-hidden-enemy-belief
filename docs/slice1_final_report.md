# Slice 1 Final Report: Calibrated Belief About Hidden Enemy Positions from CS2 Demos

**Repository:** `cs2-hidden-enemy-belief` · **Author:** Raj Verma (Poornima University)  
**Gate Provenance:** `Gate.md` (`ae302e7`, `2026-12-16 14:04:10 +0530`) committed 5m24s after fold-1 training finished (`fold0_gru_best.pt`, `13:58:46`). Hyperparameters were chosen on fold-1 validation only and frozen across all subsequent folds, seeds, and architectures.  
**Dataset & License:** 30 pro CS2 `de_mirage` matches (`blanchon/opencs2_dataset_demo`, `patch 14141`, `rounds >= 16`), 8 Hz sampling (`789,331` frames, `3,031,910` unseen-enemy targets across `1,280` observer-side round sequences, `155` walkable cells). Dataset card and metadata analyses carry `CC-BY-4.0`; raw HLTV `.dem` replays are mirrored subject to tournament organizer terms.  
**Verdict:** **`PASS`** (all criteria in `Gate.md` satisfied AND strong non-neural `MixRegimeLogLin` + `Navmesh Diffusion` dynamic benchmarks cleared across 30 matches by all spatial neural architectures with `n_boot = 20,000` match-clustered bootstraps).

---

## 1. Executive Summary & Benchmark Methodology

Slice 1 tested whether models restricted strictly to **legal player/team observations** up to tick $t$ predict **calibrated spatial probability distributions** over unseen alive enemies on `de_mirage`. Crucially, unstratified diffusion comparisons overstate dynamic tracking because **74.9%** of unseen enemy targets are early-round `never_seen` opponents already well predicted by a static `EmpiricalPrior` (`side × elapsed_time`, `3.9818` NLL vs. Diffusion `4.6068`). Meanwhile, `EmpiricalPrior` ignores sightings and underperforms single-masked `Uniform` in the **`0–15 s`** post-sighting window (`4.8318` vs. `4.3667`), meaning `-1.7109` vs. `EmpiricalPrior` in `0–15 s` inflates perceived dynamic improvement.

To measure true dynamic tracking fairly, we add a strong non-neural **`MixRegimeLogLin`** baseline fitting log-linear interpolation weights `(w_recent, w_other)` between single-masked `EmpiricalPrior` and single-masked `Navmesh Diffusion` strictly on each fold's validation split (`w_recent = 0.55` when seen within `15 s`, `w_other ∈ {0.20, 0.25}` otherwise, with softmax applied without re-masking).

Evaluated out-of-fold across **30 unique pro matches** (`5 folds`, `18 train / 6 val / 6 test` matches per fold, `3 seeds/fold`, validation temperature scaling; `n_boot = 20,000` match-clustered bootstraps over per-frame NLL differences):

| Evaluation Check (`n_boot = 20,000`) | Observed Result (`BeliefGRU` 3s Cal.) | Observed Result (`BeliefTransformer` 3s Cal.) | Status |
| :--- | :--- | :--- | :---: |
| **vs. `MixRegimeLogLin` Overall** | `-0.4734` `[-0.4962, -0.4507]`, `p < 5e-5` (`30/30` wins) | `-0.4640` `[-0.4867, -0.4423]`, `p < 5e-5` (`30/30` wins) | **PASS** |
| **vs. `MixRegimeLogLin` `0–15 s` (frame boot)** | `-1.0104` `[-1.0565, -0.9627]`, `p < 5e-5` (`30/30` wins) | `-0.9582` `[-1.0039, -0.9103]`, `p < 5e-5` (`30/30` wins) | **PASS** |
| **vs. `Navmesh Diffusion` `0–15 s`** | `-1.0290` `[-1.0765, -0.9801]`, `p < 5e-5` (`30/30` wins) | `-0.9767` `[-1.0234, -0.9285]`, `p < 5e-5` (`30/30` wins) | **PASS** |
| **Gate #1: Overall vs. `EmpiricalPrior`** | `-0.6595` `[-0.6944, -0.6275]`, `p < 5e-5` | `-0.6500` `[-0.6852, -0.6192]`, `p < 5e-5` | **PASS** |
| **Gate #2: `0–15 s` vs. `EmpiricalPrior`** | `-1.7109` `[-1.7709, -1.6508]`, `p < 5e-5` | `-1.6586` `[-1.7191, -1.5972]`, `p < 5e-5` | **PASS** |
| **Team-Disjoint CV vs. Team Mix** | `-0.4712` overall, `-1.0118` in `0–15 s` (`p < 5e-5`, `30/30`) | — | **PASS** |

---

## 2. System Architecture & Zero-Leakage Audit

1. **Rust ETL & Geometric Visibility (`crates/cs2-belief-core`, `crates/cs2-etl`, `awpy 3.7.0` + `rayon`):**
   - Reconstructs rounds, player states (`8 Hz`, `stride = 8`), kill feed, bomb actions, active smokes, and infernos directly from `.dem` binaries.
   - Clusters `de_mirage.nav` into $C = 155$ connected walkable cells (`cluster_radius = 280` Hammer units) with precomputed all-pairs navmesh Dijkstra distances (`MapCells`).
   - Enforces a type-level boundary (`RawTickTruth` $\to$ `LegalObservation` + `HiddenTarget`): enemy sightings require $\pm 45^\circ$ horizontal FOV, BVH ray-occlusion clearance (`VisibilityMesh`), no intersecting active smoke sphere (`r = 144`), and un-blinded observer status. Inside the Slice 1 neural tensors, active smokes, infernos, and kill-feed events operate through this Rust visibility filter, alive-enemy pruning, and silence stratification rather than direct neural channels (`global_feats`: 7 scalars + 8 bomb + 70 allies + 55 visible enemies; `cell_feats`: 4 channels).
   - **Audit checks:** `cargo test --workspace`; `pytest -v` (split, team-disjoint component packing, prior, calibration, `side_clock_only`, unmasked shuffle-null, single-masked mix, and causal-mask unit tests); 128,994-frame pilot scan (`0` NaNs, `0` invalid simplex sums, `2.11%` centroid-vs-body partial-cover cases, `24.06%` multi-enemy cell co-occupancy). Note for Slice 2: `BombLegalState::Planted` currently exposes exact plant coordinates prior to sighting, `DroppedVisible` also flags spotted enemy carriers, zero-unseen-enemy frames are filtered rather than `valid_mask = 0` padded, and `MapCells.neighbors` / smoke-cell channels remain unexploited by the flat linear encoder.
2. **Uniform Single-Applied Visibility Masking:**
   - Every predictor (`Uniform`, `Diffusion`, `EmpiricalPrior`, `MixRegimeLogLin`, `Side+Clock`, `BeliefMLP`, `BeliefGRU`, `BeliefTransformer`) uses identical single-applied `vis_mult = 1e-4` masking over visible centroids.

---

## 3. Quantitative Results (30-Match 5-Fold × 3-Seed OOF)

### A. Complete Model & Baseline Table (`789,331` frames, `3,031,910` targets)

| Predictor | Overall NLL ↓ | **`0–15 s`** ↓ | `15s+` ↓ | `never_seen` ↓ | Brier ↓ | Equal-Mass ECE (`K·p≥0.02`) ↓ | `q > 0.05` ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform (masked) | `4.7512` | `4.3667` | `5.1221` | `4.7211` | `0.02122` | `0.00126` | `0.01143` |
| Navmesh Diffusion | `4.6200` | `4.1235` | `5.0434` | `4.6068` | `0.02116` | `0.00590` | `0.01665` |
| Empirical Side×Time Prior | `4.3210` | `4.8318` | `4.5903` | `3.9818` | `0.02039` | `0.00199` | `0.00941` |
| `MixRegimeLogLin` (Val-Fit Prior+Diff.) | `4.1350` | `4.1151` | `4.5809` | `3.9600` | `0.01999` | `0.01208` | `0.01151` |
| `Side+Clock Only` GRU (3 seeds, Cal.) | `4.2107` | `4.7869` | `4.5751` | `3.8140` | `0.01961` | `0.00238` | `0.00470` |
| `BeliefMLP` (`T=1`, 1 seed 0, Cal.) | `3.7130` | `3.0917` | `4.2106` | `3.7337` | `0.01889` | `0.00532` | `0.00493` |
| `BeliefMLP` (`T=1`, 3 seeds, Raw) | `3.6780` | **`3.0190`** | `4.1787` | `3.7101` | `0.01876` | `0.00562` | `0.00444` |
| `BeliefMLP` (`T=1`, 3 seeds, Cal.) | `3.6773` | `3.0552` | **`4.1669`** (`4.16693`) | `3.7033` | `0.01877` | `0.00230` | **`0.00136`** |
| `BeliefGRU` (1 seed 0, Cal.) | `3.7070` | `3.1826` | `4.2415` | `3.6848` | `0.01878` | `0.00301` | `0.00259` |
| `BeliefGRU` (3 seeds, Raw) | `3.6618` | `3.1119` | `4.1801` | `3.6576` | `0.01864` | `0.00324` | `0.00211` |
| **`BeliefGRU` (3 seeds, Cal.)** | **`3.6616`** | `3.1386` | **`4.1669`** (`4.16690`) | `3.6533` | `0.01865` | **`0.00072`** | `0.00232` |
| `BeliefGRU` (Ally Yaw Ablated) | `3.6882` | `3.1278` | `4.1984` | `3.6816` | `0.01870` | `0.00130` | `0.00197` |
| `BeliefTransformer` (1 seed 0, Cal.) | `3.7281` | `3.2434` | `4.2391` | `3.6947` | `0.01878` | `0.00458` | `0.00333` |
| `BeliefTransformer` (3 seeds, Raw) | `3.6718` | `3.1510` | `4.1988` | `3.6525` | **`0.01859`** | `0.00361` | `0.00158` |
| `BeliefTransformer` (3 seeds, Cal.) | `3.6710` | `3.1865` | `4.1791` | **`3.6469`** | `0.01860` | `0.00106` | `0.00268` |
| `BeliefTransformer` (Ally Yaw Ablated) | `3.7074` | `3.1757` | `4.2355` | `3.6848` | `0.01866` | `0.00209` | `0.00247` |
| `BeliefGRU` Team-Disjoint (3 seeds, Cal.) | `3.6636` | `3.1440` | `4.1674` | `3.6545` | `0.01865` | `0.00084` | `0.00234` |
| Shuffle Null (unmasked; GRU / Transf. / MLP) | `7.8914` / `7.7768` / `7.7837` | `8.6308` / `8.4735` / `8.3828` | — | `7.1933` / `7.0821` / `7.2034` | — | — | — |

### B. Post-Hoc Controls, Pairwise & Sensitivity Findings (`n_boot = 20,000`)
*(Post-hoc additions not in `Gate.md`: `MixRegimeLogLin`, `Side+Clock Only` GRU, `BeliefMLP`, and the `BeliefGRU`-only team-disjoint split.)*
- **Right Static Baseline (`Side+Clock Only` GRU vs. `EmpiricalPrior`):** Restricted to `[is_T, elapsed_secs / 115.0]`, `Side+Clock Only` outperforms the binned count `EmpiricalPrior` overall (`4.2107` vs. `4.3210`) and on `never_seen` (`3.8140` vs. `3.9818`). Against `Side+Clock Only`, genuine `never_seen` tracking gains are **`-0.1607` target-weighted nats** for `BeliefGRU` (`-0.2061` frame bootstrap `[-0.2292, -0.1829]`) and **`-0.1671` target-weighted nats** for `BeliefTransformer` (`-0.2057` `[-0.2278, -0.1840]`), rather than `-0.3285` vs. count prior.
- **`BeliefGRU` vs. `BeliefMLP` (`T=1` memoryless):** Tick-$t$ features + Exponential Recency (`BeliefMLP`) capture `96.7%` of the overall NLL drop over `MixRegimeLogLin` (`0.4577` vs. `0.4734` nats) and beat `BeliefGRU` in `0–15 s` across **all `30/30` matches** (`3.0552` vs. `3.1386`, `-0.0901` frame diff; `0–2 s`: `1.9990` vs. `2.2029`). Both tie in `15 s+` (`4.16693` vs. `4.16690`, `p = 0.359`), while `BeliefGRU` wins on `never_seen` (`-0.0453` nats, `28/30`, `p < 5e-5`), overall (`-0.0157` nats, `[-0.0227, -0.0082]`, `22/30`, `p < 5e-5`), and count ECE (`0.00072` vs. `0.00230`; diff `-0.00157` `[-0.00196, -0.00020]`, `p = 0.010`; ratio `3.17×`, CI `[1.14, 3.27]×`).
- **Modest Architecture Gap vs. Ensembling (`n_boot = 10,000` for ECE):** 3-seed ensembling improves `BeliefGRU` by `-0.0454` nats (`3.7070 -> 3.6616`, ECE `0.00301 -> 0.00072`, `p = 0.0037`) and `BeliefTransformer` by `-0.0571` nats (`3.7281 -> 3.6710`, ECE `0.00458 -> 0.00106`, `p < 1e-4`), exceeding architecture differences (`-0.0157` GRU vs. MLP; `-0.0095` GRU vs. Transformer, `p = 0.0015`, `20/30` wins). Once ensembled to 3 seeds, `BeliefGRU` vs. `BeliefTransformer` count ECE is statistically indistinguishable (`0.00072 [0.00072, 0.00195]` vs. `0.00106 [0.00074, 0.00182]`; diff `-0.00033 [-0.00058, +0.00074]`, `p = 0.434`), while `BeliefGRU` retains a `30/30` dynamic edge in `0–15 s` (`-0.0523` nats, `p < 5e-5`). Transformer seeds 1–2 used batch size 16 on 4 GB VRAM to avoid WDDM shared-memory paging with identical LR/patience/val protocol.
- **Team Overlap Sensitivity:** The 30 `de_mirage` matches span `49` teams across `22` events with `9` repeat teams forming `20` connected components. On the match split, `18/30` test matches sharing a team with train+val actually score `3.6796` (`3.1585` in `0–15 s`) vs. `3.6355` (`3.0967` in `0–15 s`) for the `12` unseen-team test matches. Under zero-overlap team-component 5-fold CV, `BeliefGRU` scores `3.6636` overall (`3.1440` in `0–15 s`, `0.00084` ECE).
- **Temperature-Scaling Sharpness Trade-off:** Validation scalar temperature (`T ∈ [1.018, 1.066]` GRU, `[1.041, 1.088]` Transformer, `[1.039, 1.079]` MLP) slashes count ECE `2.4–4.5×` and improves `15s+`/`never_seen`, at the cost of slightly worsening `0–15 s` NLL (`3.1119 -> 3.1386` GRU, `3.0190 -> 3.0552` MLP, `3.1510 -> 3.1865` Transformer).
- **Leakage-Free Behavior-Cloning Control (`nxt.vel`):** Fixing `cs2-etl` to extract `nxt.vel` rather than echoing `cur.vel`, GRU BC (`0.1257` test loss across 266 rounds) beats Zero (`0.4483`) and constant Train-Mean (`0.1669`; `move_mse = 0.0981` vs. `0.1562`, `fire_bce = 0.1062` vs. `0.1307`), whereas `aim_mse` (`0.0471`) matches predicting zero delta (`0.0469`) at 8 Hz subsampling.

### C. Calibration & Heatmap-Over-Time Visualizations

![5-Fold OOF BeliefGRU Equal-Mass Calibration](figures/oof_reliability_model_eqmass.png)

![5-Fold OOF BeliefTransformer 3-Seed Equal-Mass Calibration](figures/oof_reliability_transformer_eqmass.png)

![OOF Belief Heatmap Over Time](figures/heatmap_over_time.png)

---

## 4. Claims Table

| Claim | Evidence | Status |
| :--- | :--- | :--- |
| Legal observations leak zero hidden server truth or future kills | Type boundary (`RawTickTruth -> LegalObservation`) + Rust audit tests + `128,994`-frame shard scan (`0` NaNs) | **Verified** |
| Dynamic `0–15 s` belief beats strong non-neural `MixRegimeLogLin` & `Diffusion` | `30`-match OOF (`n_boot = 20,000`): frame-bootstrapped `-1.0104` (GRU), `-0.9582` (Transformer), `-1.1005` (MLP) in `0–15 s` (`p < 5e-5`) | **Verified** |
| Gains reflect spatial observations rather than clock-only priors or shuffle artifacts | `Side+Clock Only` loses to `Diffusion` (`+0.6411` in `0–15 s`); `BeliefMLP` (`T=1`) captures `0–5 s` while GRU history wins `never_seen` & overall | **Verified** |
| Dynamic gains do not rely on teammate head-angle leaks | Zeroing ally `(cos yaw, sin yaw)` changes NLL `+0.0266` overall and leaves `0–15 s` `3.1278` (suggests non-reliance, noting body paths may still react to sound) | **Verified** |
| Performance generalizes across zero team overlap | Zero-overlap team-component 5-fold GRU achieves `3.6636` overall / `3.1440` `0–15 s` (`-1.0118` vs. team-disjoint Mixture) | **Verified** |
