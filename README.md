# Calibrated Belief About Hidden Enemy Positions from CS2 Demos

[![Gate.md PASS](https://img.shields.io/badge/Slice%201%20Gate-PASS%20(30%20Matches%20OOF)-2ea44f)](#pre-registered-gate-results-30-pro-de_mirage-matches)
[![Rust](https://img.shields.io/badge/ETL-Rust%20%2B%20awpy%203.7-orange)](#architecture-hybrid-rust-etl--pytorch-modeling)
[![PyTorch](https://img.shields.io/badge/Modeling-PyTorch-ee4c2c)](#architecture-hybrid-rust-etl--pytorch-modeling)

> **Interactive Mirage Radar Explorer:** [docs/index.html](https://raaajjjjj.github.io/cs2-hidden-enemy-belief/) *(enable GitHub Pages on `main` / `/docs`)* · **Hugging Face Space App:** [spaces/app.py](spaces/app.py) · **Paper Draft:** [paper/main.tex](paper/main.tex)

Given only what a team can legitimately see up to tick $t$ ($\pm 45^\circ$ FOV, BVH map raycasts, smoke-sphere occlusion, flash-blindness checks, causal kill-feed, bomb state, and round clock), can a causal sequence model predict **calibrated spatial probabilities** over unseen enemy positions?

![BeliefGRU vs Empirical Clock Prior over Mirage Radar](docs/figures/mirage_belief_round.gif)

---

## Pre-Registered Gate Results (30 Pro `de_mirage` Matches)

Evaluated out-of-fold across **30 unique HLTV matches** (`patch 14141`, `789,331` frames at 8 Hz, `3,031,910` unseen-enemy targets across `1,280` round sequences; `5 folds × 3 seeds/fold` with per-fold validation temperature scaling $T \in [1.018, 1.066]$) against our pre-registered [Gate.md](Gate.md):

| Predictor | Overall NLL ↓ | **`0–15 s` NLL** ↓ | `15s+` ↓ | `never_seen` ↓ | Brier ↓ | Equal-Mass ECE (`K·p ≥ 0.02`) ↓ | `q > 0.05` ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Uniform (masked) | `4.7825` | `4.4907` | `5.1242` | `4.7230` | `0.02122` | `0.00128` | `0.01148` |
| Navmesh Diffusion | `4.6557` | `4.2642` | `5.0459` | `4.6087` | `0.02116` | `0.00591` | `0.01665` |
| Empirical Side×Time Prior | `4.3210` | `4.8318` | `4.5903` | `3.9818` | `0.02039` | `0.00199` | `0.00941` |
| **`BeliefGRU` (3 seeds/fold, Cal.)** | **`3.6616`** | `3.1386` | **`4.1669`** | **`3.6533`** | **`0.01865`** | **`0.00072`** | `0.00232` |
| `BeliefGRU` (Ally Yaw Ablated) | `3.6882` | `3.1278` | `4.1984` | `3.6816` | `0.01870` | `0.00130` | `0.00197` |
| `BeliefTransformer` (1 seed/fold, Cal.) | `3.7281` | `3.2433` | `4.2391` | `3.6947` | `0.01878` | `0.00459` | `0.00334` |
| `BeliefTransformer` (Ally Yaw Ablated) | `3.7736` | `3.2361` | `4.3063` | `3.7431` | `0.01888` | `0.00681` | `0.00582` |
| Shuffle Null (GRU 5 seeds / Transformer 5 seeds) | `4.9099` / `4.9667` | `5.4496` / `5.4869` | — | `4.5541` / `4.6392` | — | — | — |

### `Gate.md` Verdict: **PASS** (Both `BeliefGRU` and `BeliefTransformer`)
1. **Overall NLL vs. Empirical Prior:** `BeliefGRU` **`-0.6595`** nats (`95% CI [-0.6932, -0.6261]`, `p = 0.0000`); `BeliefTransformer` **`-0.5930`** nats (`[-0.6277, -0.5603]`, `p = 0.0000`) — **PASS**
2. **Dynamic `0–15 s` NLL vs. Empirical Prior:** `BeliefGRU` **`-1.7109`** nats (`95% CI [-1.7688, -1.6486]`, `p = 0.0000`); `BeliefTransformer` **`-1.6000`** nats (`[-1.6592, -1.5358]`, `p = 0.0000`) — **PASS**
3. **Within-`(side, time)` Shuffle Null:** `BeliefGRU` degrades **`+1.2483`** overall (`+2.3110` in `0–15 s`); `BeliefTransformer` degrades **`+1.2386`** overall (`+2.2436` in `0–15 s`) — **PASS**
4. **Architecture Comparison:** `BeliefGRU` (3 seeds/fold) outperforms `BeliefTransformer` (1 seed/fold) on **`30/30`** matches overall (`-0.0665` nats, `95% CI [-0.0738, -0.0594]`) and **`30/30`** in `0–15 s` (`-0.1047` nats) with `6.4×` lower equal-mass count ECE (`0.00072` vs. `0.00459`).

| Radar Heatmap Trajectory (Held-out OOF Round) | 30-Match Expected-Count Calibration |
| :---: | :---: |
| ![Radar Heatmap Sequence](docs/figures/heatmap_over_time.png) | ![Equal-Mass Calibration](docs/figures/oof_reliability_model_eqmass.png) |

---

## Key Methodological Contributions
* **Zero-Leakage Boundary (`crates/cs2-belief-core`):** Type-level separation (`RawTickTruth -> LegalObservation + HiddenTarget`), BVH raycasting (`de_mirage.mesh`), smoke-sphere occlusion ($r=144$), flash checks, causal kill-feed filtering, and automated mutation-invariance tests (`cargo test`: 4/4).
* **Exposing the `never_seen` Clock Trap:** Demonstrated that 74.9% of targets (`never_seen`) are already well predicted by a static `(side, elapsed_time)` lookup (`3.9818` vs. Diffusion `4.6087`), making **`0–15 s` post-sighting NLL + same-clock shuffle null** the true test of dynamic tracking.
* **Co-Occupancy-Safe Calibration:** Pro players occupy the same cell in `24.06%` of frames, breaking $1 - (1 - p_c)^K$ independence. Comparing expected unseen count $K \cdot p_c$ directly to observed count $n_c$ in equal-mass quantile bins ($K \cdot p_c \ge 0.02$) with per-fold validation temperature scaling gives `0.00072` ECE.

---

## Repository Structure
```text
├── Gate.md                      # Pre-registered Go/No-Go gate (committed before 30-match test runs)
├── crates/
│   ├── cs2-belief-core/         # Schema, BVH/smoke visibility, MapCells, baselines, leakage audit tests
│   └── cs2-etl/                 # Parallel .dem parser CLI (`awpy 3.7.0` + `rayon`) -> JSONL shards
├── python/
│   ├── cs2_belief/              # Per-match cache, GRU/Transformer, EmpiricalPrior, calibration, bootstrap
│   ├── run_kfold_gate.py        # 5-fold match-grouped OOF trainer & Gate evaluator
│   ├── export_demo_and_gif.py   # Exports held-out OOF rounds + renders radar-overlaid GIF/PNG
│   └── train_bc.py              # Behavioral cloning observational sanity check
├── docs/
│   ├── index.html               # GitHub Pages interactive Mirage radar explorer
│   ├── slice1_final_report.md   # Full 30-match technical report, claims table & negative results
│   └── figures/                 # Calibration diagrams, static trajectory & animated GIF
├── spaces/                      # Ready-to-deploy Streamlit Hugging Face Space
├── tests/                       # Split, causal-mask, calibration & shuffle-null unit tests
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

# 4. Run 5-fold × 3-seed OOF Gate evaluation (BeliefGRU)
$env:PYTHONPATH = "python"
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/gru_30m_oof --cache-path data/processed/cache/per_match --arch gru --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 32 --hidden-dim 128 --seed 42 --resume

# 5. Render interactive demo payload + animated radar GIF, and run BC sanity check
python python/export_demo_and_gif.py
python python/train_bc.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --cache-path data/processed/cache/per_match --epochs 10 --batch-size 32 --seed 42

# 6. Run Python unit tests
pytest -v
```
