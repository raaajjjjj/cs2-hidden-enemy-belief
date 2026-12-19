# Calibrated Belief About Hidden Enemy Positions from CS2 Demos

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25404680.svg)](https://doi.org/10.5281/zenodo.25404680)
[![Gate.md PASS](https://img.shields.io/badge/Slice%201%20Gate-PASS%20(30%20Matches%20OOF)-2ea44f)](#30-match-5-fold-gate-results-de_mirage)
[![Rust](https://img.shields.io/badge/ETL-Rust%20%2B%20awpy%203.7-orange)](#repository-structure)
[![PyTorch](https://img.shields.io/badge/Modeling-PyTorch-ee4c2c)](#repository-structure)

> **Interactive Mirage Radar Explorer:** [docs/index.html](https://raaajjjjj.github.io/cs2-hidden-enemy-belief/) *(enable GitHub Pages on `main` / `/docs`)* · **Hugging Face Space App:** [spaces/app.py](spaces/app.py) · **Paper:** [paper/main.tex](paper/main.tex) ([PDF](paper/main.pdf) · [Zenodo Preprint](https://doi.org/10.5281/zenodo.25404680)) · **Changelog:** [CHANGELOG.md](CHANGELOG.md) · **Author:** Raj Verma (Poornima University)

> **Offline Replay Analysis Only:** This repository performs strictly **offline `.dem` replay analysis** for research and evaluation. It contains **no live-game access, no process/memory reading, no network interception, and no in-game overlays or anti-cheat interaction**.

Given only what a team can legitimately see up to tick $t$ ($\pm 45^\circ$ FOV, BVH map raycasts, smoke-sphere occlusion, flash-blindness checks, causal kill-feed, bomb state, and round clock), can causal models predict **calibrated spatial probabilities** over unseen enemy positions?

![BeliefGRU vs Empirical Clock Prior over Mirage Radar](docs/figures/mirage_belief_round.gif)

---

## 30-Match 5-Fold Gate Results (`de_mirage`)

Evaluated out-of-fold across **30 unique HLTV matches** (`blanchon/opencs2_dataset_demo`, patch `14141`, `789,331` frames at 8 Hz, `3,031,910` unseen-enemy targets across `1,280` round sequences; `5 folds × 3 seeds/fold` with per-fold validation temperature scaling). Dataset metadata and analyses in `blanchon/opencs2_dataset_demo` carry a `CC-BY-4.0` license; raw HLTV `.dem` replays are mirrored subject to tournament organizer terms.

**Gate provenance:** `Gate.md` (commit `ae302e7`, `2026-12-16 14:04:10 +0530`) was committed 5m24s after fold 1 finished training (`fold0_gru_best.pt`, `13:58:46`); **Gate committed after fold 1; hyperparameters were chosen on fold-1 validation only** and frozen across all remaining folds, seeds, and architectures. All 95% CIs below use `n_boot = 20,000` match-clustered bootstraps over per-frame NLL differences ($p < 5 \times 10^{-5}$ when zero resamples favor the baseline).

| Predictor | Overall NLL ↓ (95% CI vs. Mix) | **`0–15 s` NLL** ↓ (95% CI vs. Mix) | `15s+` ↓ | `never_seen` ↓ | Brier ↓ | Equal-Mass ECE (`K·p ≥ 0.02`) ↓ | `q > 0.05` ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform (masked) | `4.7512` | `4.3667` | `5.1221` | `4.7211` | `0.02122` | `0.00126` | `0.01143` |
| Navmesh Diffusion | `4.6200` | `4.1235` | `5.0434` | `4.6068` | `0.02116` | `0.00590` | `0.01665` |
| Empirical Side×Time Prior | `4.3210` | `4.8318` | `4.5903` | `3.9818` | `0.02039` | `0.00199` | `0.00941` |
| `MixRegimeLogLin` (Val-Fit Prior+Diff.) | `4.1350` | `4.1151` | `4.5809` | `3.9600` | `0.01999` | `0.01208` | `0.01151` |
| `Side+Clock Only` GRU (3 seeds, Cal.) | `4.2107` `[+0.063, +0.090]` | `4.7869` `[+0.630, +0.689]` | `4.5751` | `3.8140` | `0.01961` | `0.00238` | `0.00470` |
| `BeliefMLP` (`T=1`, 1 seed 0, Cal.) | `3.7130` `[-0.446, -0.399]` | `3.0917` `[-1.112, -1.017]` | `4.2106` | `3.7337` | `0.01889` | `0.00532` | `0.00493` |
| `BeliefMLP` (`T=1`, 3 seeds, Raw) | `3.6780` | **`3.0190`** | `4.1787` | `3.7101` | `0.01876` | `0.00562` | `0.00444` |
| `BeliefMLP` (`T=1`, 3 seeds, Cal.) | `3.6773` `[-0.482, -0.435]` | `3.0552` `[-1.147, -1.052]` | **`4.1669`** (`4.16693`) | `3.7033` | `0.01877` | `0.00230` | **`0.00136`** |
| `BeliefGRU` (1 seed 0, Cal.) | `3.7070` `[-0.452, -0.404]` | `3.1826` `[-1.010, -0.917]` | `4.2415` | `3.6848` | `0.01878` | `0.00301` | `0.00259` |
| `BeliefGRU` (3 seeds, Raw) | `3.6618` | `3.1119` | `4.1801` | `3.6576` | `0.01864` | `0.00324` | `0.00211` |
| **`BeliefGRU` (3 seeds, Cal.)** | **`3.6616`** `[-0.496, -0.451]` | `3.1386` `[-1.056, -0.963]` | **`4.1669`** (`4.16690`) | `3.6533` | `0.01865` | **`0.00072`** | `0.00232` |
| `BeliefGRU` (Ally Yaw Ablated) | `3.6882` | `3.1278` | `4.1984` | `3.6816` | `0.01870` | `0.00130` | `0.00197` |
| `BeliefTransformer` (1 seed 0, Cal.) | `3.7281` `[-0.430, -0.384]` | `3.2434` `[-0.945, -0.852]` | `4.2391` | `3.6947` | `0.01878` | `0.00458` | `0.00333` |
| `BeliefTransformer` (3 seeds, Raw) | `3.6718` | `3.1510` | `4.1988` | `3.6525` | **`0.01859`** | `0.00361` | `0.00158` |
| `BeliefTransformer` (3 seeds, Cal.) | `3.6710` `[-0.487, -0.442]` | `3.1865` `[-1.004, -0.910]` | `4.1791` | **`3.6469`** | `0.01860` | `0.00106` | `0.00268` |
| `BeliefTransformer` (Ally Yaw Ablated) | `3.7074` | `3.1757` | `4.2355` | `3.6848` | `0.01866` | `0.00209` | `0.00247` |
| `BeliefGRU` Team-Disjoint (3 seeds, Cal.) | `3.6636` `[-0.493, -0.450]` | `3.1440` `[-1.057, -0.965]` | `4.1674` | `3.6545` | `0.01865` | `0.00084` | `0.00234` |
| Shuffle Null (unmasked; GRU / Transf. / MLP) | `7.8914` / `7.7768` / `7.7837` | `8.6308` / `8.4735` / `8.3828` | — | `7.1933` / `7.0821` / `7.2034` | — | — | — |

*(Note: All baselines and neural models use single-applied `vis_mult = 1e-4` masking over visible cells. `BeliefGRU Team-Disjoint` CIs are evaluated against Team-Disjoint `MixRegimeLogLin` (`4.1348` overall, `4.1210` in `0–15 s`). Validation temperature scaling slightly worsens `0–15 s` NLL across all architectures—e.g., `3.1119 -> 3.1386` for `BeliefGRU`—while cutting expected-count ECE by `2.4–4.5×`. In Slice 1, active smokes, infernos, and kill-feed events act via the Rust visibility filter, alive-enemy pruning, and silence stratification rather than direct neural tensor channels.)*

### Key Takeaways (Post-Hoc Controls & `n_boot = 20,000` Bootstraps)
*(Note: `Gate.md` planned `BeliefGRU` and `BeliefTransformer` vs. `EmpiricalPrior`, `Diffusion`, and shuffle null; `MixRegimeLogLin`, `Side+Clock Only` GRU, memoryless `BeliefMLP`, and the `BeliefGRU`-only team-disjoint split were added post hoc.)*
1. **Fair Dynamic Benchmark (`MixRegimeLogLin` & `Diffusion`):** Because `EmpiricalPrior` ignores sightings and underperforms `Uniform` in `0–15 s` (`4.8318` vs. `4.3667`), headlining `-1.7109` vs. `EmpiricalPrior` overstates dynamic tracking. Compared against our single-masked validation-tuned mixture **`MixRegimeLogLin`**, 3-seed calibrated `BeliefGRU`, `BeliefTransformer`, and `BeliefMLP` lower frame-bootstrapped NLL by **`-0.4734`**, **`-0.4640`**, and **`-0.4577`** nats overall, and **`-1.0104`**, **`-0.9582`**, and **`-1.1005`** nats in `0–15 s` (`30/30` matches, all $p < 5 \times 10^{-5}$; Table I target-weighted `0–15 s` gaps are `-0.9765`, `-0.9286`, and `-1.0599`). Both `BeliefGRU` and `BeliefTransformer` also satisfy every `Gate.md` threshold vs. `EmpiricalPrior` (`-0.6595` and `-0.6500` overall; `-1.7109` and `-1.6586` in `0–15 s`).
2. **Right Static Baseline (`Side+Clock Only` GRU) & `BeliefMLP` Surprising Edge:** Restricted to `[is_T, elapsed_secs / 115.0]`, `Side+Clock Only` GRU beats the discrete-binned `EmpiricalPrior` overall (`4.2107` vs. `4.3210`) and on `never_seen` (`3.8140` vs. `3.9818`), making the genuine spatial gain on `never_seen` **`-0.1607` target-weighted nats** (`-0.2061` frame bootstrap `[-0.2292, -0.1829]`) rather than `-0.3285`. Surprisingly, memoryless **`BeliefMLP` (`T=1`) beats `BeliefGRU` in `0–15 s` across all `30/30` matches** (`3.0552` vs. `3.1386`, `-0.0901` frame diff; we hypothesize this reflects `BeliefMLP`'s direct residual block on tick-$t$ features avoiding recurrent bottleneck smoothing in `BeliefGRU`, though a skip-connection GRU ablation has not been run), whereas `BeliefGRU` wins on `never_seen` (`-0.0453` nats, `28/30`) and overall (`-0.0157` nats, `22/30`, $p < 5\times 10^{-5}$) with lower count ECE (`0.00072` vs. `0.00230`; diff `-0.00157` `[-0.00196, -0.00020]`, $p = 0.010$; ratio `3.17×`, CI `[1.14, 3.27]×`). Both are tied in `15 s+` (`4.16690` vs. `4.16693`, `p = 0.359`).
3. **Modest Architecture Gap vs. Ensembling (`3–6×` Larger):** Ensembling 3 seeds (`-0.0454` GRU, `-0.0571` Transformer, `-0.0357` MLP) outweighs architecture choice (`-0.0157` GRU vs. MLP; `-0.0095` GRU vs. Transformer, `p = 0.0015`, `20/30` wins). Once ensembled to 3 seeds, `BeliefGRU` and `BeliefTransformer` have statistically indistinguishable ECE (`0.00072` vs. `0.00106`; diff CI `[-0.00058, +0.00074]`, `p = 0.434`), while `BeliefGRU` retains a `30/30`-match dynamic edge in `0–15 s` (`-0.0523` nats, $p < 5\times 10^{-5}$). *(Transformer seeds 1--2 trained with batch size 16 on 4 GB VRAM to avoid host-memory paging, matching seed 0 LR, patience, and validation protocol.)*
4. **Team-Disjoint Generalization (`BeliefGRU`) & Ablations:** Although `18/30` match-split test matches share a team with train+val, those shared-team matches score higher NLL than strictly unseen-team matches (`3.6796` vs. `3.6355`), and for `BeliefGRU`, a zero-overlap **connected-component team-disjoint 5-fold split** stays close (`3.6636` overall, `3.1440` in `0–15 s`, `0.00084` ECE). Zeroing allies' `(cos yaw, sin yaw)` channels increases overall NLL by `+0.0266` (`3.6882`) with `3.1278` in `0–15 s`, suggesting gains do not depend on teammate yaw angles (though body movement may still reflect sound). Passing unmasked calibrated logits to shuffle null eliminates donor visibility holes and exposes unconstrained visible-cell logits under `mask_and_log_softmax`, raising shuffled NLL to `7.8914`. Leakage-free GRU behavior cloning predicting next-tick `nxt.vel` (`0.1257` total loss) beats Zero (`0.4483`) and Train-Mean (`0.1669`) on move MSE (`0.0981` vs. `0.1562`) and fire BCE (`0.1062` vs. `0.1307`), while `aim_mse` (`0.0471`) matches predicting zero delta (`0.0469`).

| Radar Heatmap Trajectory (Held-out OOF Round) | 30-Match Expected-Count Calibration |
| :---: | :---: |
| ![Radar Heatmap Sequence](docs/figures/heatmap_over_time.png) | ![Equal-Mass Calibration](docs/figures/oof_reliability_model_eqmass.png) |

---

## Repository Structure
```text
├── Gate.md                      # Go/No-Go gate (committed after fold 1; hyperparams frozen on fold-1 val)
├── CHANGELOG.md                 # Audit & baseline fix history (visibility masking, BC nxt.vel, shuffle null)
├── crates/
│   ├── cs2-belief-core/         # Schema, BVH/smoke visibility, MapCells, baselines, leakage audit tests
│   └── cs2-etl/                 # Parallel .dem parser CLI (`awpy 3.7.0` + `rayon`) -> JSONL shards
├── python/
│   ├── cs2_belief/              # Per-match cache, GRU/Transformer/MLP, EmpiricalPrior, calibration, bootstrap
│   ├── run_kfold_gate.py        # 5-fold match- and team-grouped OOF trainer & Gate evaluator
│   ├── run_posthoc_analysis.py  # MixRegimeLogLin, 20k NLL & 10k ECE bootstraps, overlap & BC checks
│   ├── export_demo_and_gif.py   # Exports held-out OOF rounds + renders radar-overlaid GIF/PNG
│   └── train_bc.py              # Leakage-free (nxt.vel) BC baseline with Zero/Train-Mean controls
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

# 5. Reproduce post-hoc MixRegimeLogLin, 20k NLL & 10k ECE bootstraps, and team-overlap breakdown
python python/run_posthoc_analysis.py --out-json outputs/final_paper_metrics.json

# 6. Render interactive demo payload + animated radar GIF, and run leakage-free BC check
python python/export_demo_and_gif.py
python python/train_bc.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --cache-path data/processed/cache/per_match --epochs 10 --batch-size 32 --seed 42 --out-json outputs/bc_summary.json

# 7. Run Python unit tests
pytest -v
```

---

## Citation

If you use this repository or preprint, please cite it using [CITATION.cff](CITATION.cff) or the Zenodo DOI ([`10.5281/zenodo.25404680`](https://doi.org/10.5281/zenodo.25404680)):

```bibtex
@misc{verma2026cs2belief,
  author       = {Verma, Raj},
  title        = {Calibrated Belief-State Estimation Under Partial Observability in Counter-Strike 2},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0-slice1},
  doi          = {10.5281/zenodo.25404680},
  url          = {https://doi.org/10.5281/zenodo.25404680},
  note         = {Preprint (CC-BY-4.0); code available at https://github.com/raaajjjjj/cs2-hidden-enemy-belief}
}
```
