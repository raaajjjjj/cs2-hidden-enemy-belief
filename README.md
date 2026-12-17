# Calibrated Belief About Hidden Enemy Positions from CS2 Demos

[![Gate.md PASS](https://img.shields.io/badge/Slice%201%20Gate-PASS%20(30%20Matches%20OOF)-2ea44f)](#30-match-5-fold-gate-results-de_mirage)
[![Rust](https://img.shields.io/badge/ETL-Rust%20%2B%20awpy%203.7-orange)](#repository-structure)
[![PyTorch](https://img.shields.io/badge/Modeling-PyTorch-ee4c2c)](#repository-structure)

> **Interactive Mirage Radar Explorer:** [docs/index.html](https://raaajjjjj.github.io/cs2-hidden-enemy-belief/) *(enable GitHub Pages on `main` / `/docs`)* · **Hugging Face Space App:** [spaces/app.py](spaces/app.py) · **Paper:** [paper/main.tex](paper/main.tex) ([PDF](paper/main.pdf)) · **Author:** Raj Verma (Poornima University)

Given only what a team can legitimately see up to tick $t$ ($\pm 45^\circ$ FOV, BVH map raycasts, smoke-sphere occlusion, flash-blindness checks, causal kill-feed, bomb state, and round clock), can causal models predict **calibrated spatial probabilities** over unseen enemy positions?

![BeliefGRU vs Empirical Clock Prior over Mirage Radar](docs/figures/mirage_belief_round.gif)

---

## 30-Match 5-Fold Gate Results (`de_mirage`)

Evaluated out-of-fold across **30 unique HLTV matches** (`blanchon/opencs2_dataset_demo`, patch `14141`, `789,331` frames at 8 Hz, `3,031,910` unseen-enemy targets across `1,280` round sequences; `5 folds × 3 seeds/fold` with per-fold validation temperature scaling). Dataset metadata and analyses in `blanchon/opencs2_dataset_demo` carry a `CC-BY-4.0` license; raw HLTV `.dem` replays are mirrored subject to tournament organizer terms.

**Gate provenance:** `Gate.md` (commit `ae302e7`, `2026-12-16 14:04:10 +0530`) was committed 5m24s after fold 1 finished training (`fold0_gru_best.pt`, `13:58:46`); **Gate committed after fold 1; hyperparameters were chosen on fold-1 validation only** and frozen across all remaining folds, seeds, and architectures. All 95% CIs below use `n_boot = 20,000` match-clustered bootstraps over per-frame NLL differences ($p < 5 \times 10^{-5}$ when zero resamples favor the baseline).

| Predictor | Overall NLL ↓ (95% CI vs. Mix) | **`0–15 s` NLL** ↓ (95% CI vs. Mix) | `15s+` ↓ | `never_seen` ↓ | Brier ↓ | Equal-Mass ECE (`K·p ≥ 0.02`) ↓ | `q > 0.05` ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform (masked) | `4.7825` | `4.4907` | `5.1242` | `4.7230` | `0.02122` | `0.00128` | `0.01148` |
| Navmesh Diffusion | `4.6557` | `4.2642` | `5.0459` | `4.6087` | `0.02116` | `0.00591` | `0.01665` |
| Empirical Side×Time Prior | `4.3210` | `4.8318` | `4.5903` | `3.9818` | `0.02039` | `0.00199` | `0.00941` |
| `MixRegimeLogLin` (Val-Fit Prior+Diff.) | `4.1722` | `4.2428` | `4.5880` | `3.9650` | `0.01999` | `0.01198` | `0.01142` |
| `Side+Clock Only` GRU (3 seeds, Cal.) | `4.2107` `[+0.027, +0.050]` | `4.7869` `[+0.498, +0.546]` | `4.5751` | `3.8140` | `0.01961` | `0.00238` | `0.00470` |
| `BeliefMLP` (`T=1`, 1 seed 0, Cal.) | `3.7130` `[-0.486, -0.434]` | `3.0917` `[-1.254, -1.148]` | `4.2106` | `3.7337` | `0.01889` | `0.00532` | `0.00493` |
| `BeliefMLP` (`T=1`, 3 seeds, Raw) | `3.6780` | **`3.0190`** | `4.1787` | `3.7101` | `0.01876` | `0.00562` | `0.00444` |
| `BeliefMLP` (`T=1`, 3 seeds, Cal.) | `3.6773` `[-0.521, -0.470]` | `3.0552` `[-1.289, -1.183]` | **`4.1669`** | `3.7033` | `0.01877` | `0.00230` | **`0.00136`** |
| `BeliefGRU` (1 seed 0, Cal.) | `3.7070` `[-0.492, -0.439]` | `3.1826` `[-1.151, -1.049]` | `4.2415` | `3.6848` | `0.01878` | `0.00301` | `0.00259` |
| `BeliefGRU` (3 seeds, Raw) | `3.6618` | `3.1119` | `4.1801` | `3.6576` | `0.01864` | `0.00324` | `0.00211` |
| **`BeliefGRU` (3 seeds, Cal.)** | **`3.6616`** `[-0.536, -0.486]` | `3.1386` `[-1.198, -1.094]` | **`4.1669`** | `3.6533` | `0.01865` | **`0.00072`** | `0.00232` |
| `BeliefGRU` (Ally Yaw Ablated) | `3.6882` | `3.1278` | `4.1984` | `3.6816` | `0.01870` | `0.00130` | `0.00197` |
| `BeliefTransformer` (1 seed 0, Cal.) | `3.7281` `[-0.470, -0.419]` | `3.2433` `[-1.087, -0.983]` | `4.2391` | `3.6947` | `0.01878` | `0.00459` | `0.00334` |
| `BeliefTransformer` (3 seeds, Raw) | `3.6718` | `3.1510` | `4.1988` | `3.6525` | **`0.01859`** | `0.00361` | `0.00158` |
| `BeliefTransformer` (3 seeds, Cal.) | `3.6710` `[-0.526, -0.477]` | `3.1865` `[-1.146, -1.041]` | `4.1791` | **`3.6469`** | `0.01860` | `0.00106` | `0.00268` |
| `BeliefTransformer` (Ally Yaw Ablated) | `3.7074` | `3.1757` | `4.2355` | `3.6848` | `0.01866` | `0.00209` | `0.00247` |
| `BeliefGRU` Team-Disjoint (3 seeds, Cal.) | `3.6636` `[-0.532, -0.484]` | `3.1440` `[-1.196, -1.095]` | `4.1674` | `3.6545` | `0.01865` | `0.00084` | `0.00234` |
| Shuffle Null (GRU 5s / Transf. 5s / MLP 5s) | `4.9099` / `4.8989` / `4.9635` | `5.4496` / `5.4008` / `5.4856` | — | `4.5541` / `4.5853` / `4.6314` | — | — | — |

*(Note: `BeliefGRU Team-Disjoint` CIs are evaluated against Team-Disjoint `MixRegimeLogLin` (`4.1714` overall, `4.2466` in `0–15 s`). Validation temperature scaling slightly worsens `0–15 s` NLL across all architectures—e.g., `3.1119 -> 3.1386` for `BeliefGRU`—while cutting expected-count ECE by `3.4–4.5×`.)*

### Key Takeaways (`n_boot = 20,000` Match-Clustered Bootstraps)
1. **Fair Dynamic Benchmark (`MixRegimeLogLin` & `Diffusion`):** Because `EmpiricalPrior` ignores sightings and underperforms `Uniform` in `0–15 s` (`4.8318` vs. `4.4907`), headlining `-1.7109` vs. `EmpiricalPrior` overstates dynamic tracking. Compared against our validation-tuned mixture **`MixRegimeLogLin`**, 3-seed calibrated `BeliefGRU`, `BeliefTransformer`, and `BeliefMLP` lower NLL by **`-0.5107`**, **`-0.5012`**, and **`-0.4949`** nats overall, and **`-1.1473`**, **`-1.0950`**, and **`-1.2374`** nats in `0–15 s` (`30/30` matches, all $p < 5 \times 10^{-5}$). Both `BeliefGRU` and `BeliefTransformer` also satisfy every `Gate.md` threshold vs. `EmpiricalPrior` (`-0.6595` and `-0.6500` overall; `-1.7109` and `-1.6586` in `0–15 s`).
2. **Isolating History (`Side+Clock Only` GRU & `BeliefMLP`):** Restricted to `(side, clock)`, `Side+Clock Only` loses to `Diffusion` by `+0.4891` nats in `0–15 s` (`0/30` wins). Comparing memoryless `BeliefMLP` (`T=1`) against `BeliefGRU` reveals that tick-$t$ coordinates and decayed `last_seen` features capture `96.9%` of the NLL drop over `MixRegimeLogLin` and win `30/30` matches in `0–15 s` (`3.0552` vs. `3.1386`), whereas `BeliefGRU` recurrence wins `28/30` in `never_seen` (`-0.0453` nats) and `22/30` overall (`-0.0157` nats, $p < 5\times 10^{-5}$) with `3.2×` lower ECE (`0.00072` vs. `0.00230`).
3. **Equal 3-Seed Architecture Comparison & Ensembling:** Under equal 3-seed ensembles, `BeliefTransformer` improves `-0.0571` nats over seed 0 (cutting count ECE `4.3×`: `0.00459 -> 0.00106`) and trails `BeliefGRU` by only `-0.0095` nats overall (`p = 0.0015`, `20/30` wins), while slightly leading on target-weighted `never_seen` (`3.6469`) and Brier (`0.01860`); `BeliefGRU` keeps a clear `30/30`-match dynamic edge in `0–15 s` (`-0.0523` nats, $p < 5\times 10^{-5}$). *(Transformer seeds 1--2 trained with batch size 16 on 4 GB VRAM to avoid host-memory paging, matching seed 0 LR, patience, and validation protocol.)*
4. **Team-Disjoint Generalization & Ablations:** Although `18/30` match-split test matches share a team with train+val, those shared-team matches actually score *higher* NLL than strictly unseen-team matches (`3.6796` vs. `3.6355`), and a zero-overlap **connected-component team-disjoint 5-fold split** reaches `3.6636` overall (`3.1440` in `0–15 s`). Zeroing allies' `(cos yaw, sin yaw)` channels increases overall NLL by `+0.0266` (`3.6882`) with `3.1278` in `0–15 s`, suggesting gains do not depend on teammate yaw angles (though body movement may still reflect sound). GRU behavior cloning (`0.1225`) beats the Train-Mean baseline (`0.1669`) on move MSE (`0.0889` vs. `0.1561`) and fire BCE (`0.1090` vs. `0.1307`), while `aim_mse` (`0.0470`) matches predicting zero delta (`0.0469`).

| Radar Heatmap Trajectory (Held-out OOF Round) | 30-Match Expected-Count Calibration |
| :---: | :---: |
| ![Radar Heatmap Sequence](docs/figures/heatmap_over_time.png) | ![Equal-Mass Calibration](docs/figures/oof_reliability_model_eqmass.png) |

---

## Repository Structure
```text
├── Gate.md                      # Go/No-Go gate (committed after fold 1; hyperparams frozen on fold-1 val)
├── crates/
│   ├── cs2-belief-core/         # Schema, BVH/smoke visibility, MapCells, baselines, leakage audit tests
│   └── cs2-etl/                 # Parallel .dem parser CLI (`awpy 3.7.0` + `rayon`) -> JSONL shards
├── python/
│   ├── cs2_belief/              # Per-match cache, GRU/Transformer/MLP, EmpiricalPrior, calibration, bootstrap
│   ├── run_kfold_gate.py        # 5-fold match- and team-grouped OOF trainer & Gate evaluator
│   ├── export_demo_and_gif.py   # Exports held-out OOF rounds + renders radar-overlaid GIF/PNG
│   └── train_bc.py              # Behavioral cloning observational sanity check
├── docs/
│   ├── index.html               # GitHub Pages interactive Mirage radar explorer
│   ├── slice1_final_report.md   # Full 30-match technical report, claims table & sensitivity analyses
│   └── figures/                 # Calibration diagrams, static trajectory & animated GIF
├── scripts/                     # Data download & catalog preparation utilities
├── spaces/                      # Ready-to-deploy Streamlit Hugging Face Space
├── tests/                       # Split, team-fold, causal-mask, calibration & shuffle-null unit tests
└── paper/                       # IEEEtran LaTeX source & compiled paper (main.pdf)
```

---

## Quickstart & Reproduction
```powershell
# 1. Rust leakage audits & release binary
cargo test --workspace
cargo build --release -p cs2-etl

# 2. Fetch 30 pro de_mirage demos (blanchon/opencs2_dataset_demo, patch 14141)
python scripts/fetch_hf_demos.py --catalog data/metadata/mirage_catalog.csv --min-rounds 16 --limit 30 --out-dir data/demos

# 3. Parse all demos in parallel with Rust
./target/release/cs2-etl.exe process --demos-dir data/demos --assets-dir data/assets --out-dir data/processed --map-filter de_mirage --stride 8 --skip-existing

# 4. Run 5-fold × 3-seed OOF evaluations (BeliefGRU, BeliefMLP, Side+Clock GRU, Team-Disjoint GRU, BeliefTransformer)
$env:PYTHONPATH = "python"
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/gru_30m_oof --cache-path data/processed/cache/per_match --arch gru --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 32 --hidden-dim 128 --lr 1e-3 --seed 42 --resume
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/mlp_30m_oof --cache-path data/processed/cache/per_match --arch mlp --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 32 --hidden-dim 128 --lr 1e-3 --seed 42 --resume
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/gru_sideclock_oof --cache-path data/processed/cache/per_match --arch gru --side-clock-only --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 32 --hidden-dim 128 --lr 1e-3 --seed 42 --resume
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/gru_team_oof --cache-path data/processed/cache/per_match --arch gru --group-by team --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 32 --hidden-dim 128 --lr 1e-3 --seed 42 --resume
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/transformer_30m_oof --cache-path data/processed/cache/per_match --arch transformer --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 16 --hidden-dim 128 --lr 5e-4 --seed 42 --resume

# 5. Render interactive demo payload + animated radar GIF, and run BC check
python python/export_demo_and_gif.py
python python/train_bc.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --cache-path data/processed/cache/per_match --epochs 10 --batch-size 32 --seed 42

# 6. Run Python unit tests
pytest -v
```
