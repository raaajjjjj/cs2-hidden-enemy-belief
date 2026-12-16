# Slice 1: Calibrated Belief About Hidden Enemy Positions from CS2 Demos

## Verdict (`Gate.md`): **PASS** (30 Pro `de_mirage` Matches, 5-Fold × 3-Seed OOF)

| Metric / Criterion | Empirical Side×Time Prior | Navmesh Diffusion | **`BeliefGRU` (Calibrated, 3 seeds/fold)** |
| :--- | :---: | :---: | :---: |
| **Overall NLL ↓** (`789,331` frames) | `4.3210` | `4.6557` | **`3.6616`** (`-0.6595 [-0.6932, -0.6261]`, `p=0.0000`) |
| **Dynamic `0–15 s` NLL ↓** (`440,639` targets) | `4.8318` | `4.2642` | **`3.1386`** (`-1.7109 [-1.7688, -1.6486]`, `p=0.0000`) |
| **`never_seen` NLL ↓** | `3.9818` | `4.6087` | **`3.6533`** |
| **Equal-Mass Count ECE (`K·p ≥ 0.02`) ↓** | `0.00199` | `0.00591` | **`0.00072`** |
| **`q > 0.05` ECE ↓** | `0.00941` | `0.01665` | **`0.00232`** |
| **Same-`(side, time)` Shuffle Null NLL** | — | — | `4.9099` overall (`+1.2483`), `5.4496` `0–15 s` (`+2.3110`) |

Full design, audit, negative results, and figures: [docs/slice1_final_report.md](docs/slice1_final_report.md) and [Gate.md](Gate.md).

## Architecture (Hybrid Rust ETL + PyTorch Modeling)
1. **Rust Engine (`crates/cs2-belief-core`, `crates/cs2-etl`):**
   - Uses `awpy 3.7.0` (`pbdems2`, `.nav` parser, BVH `VisibilityMesh`) and `rayon` for multi-core `.dem` parsing (`8 Hz`, `stride = 8`).
   - Enforces a zero-leakage type boundary (`RawTickTruth` $\to$ `LegalObservation` + `HiddenTarget`) with FOV, BVH wall occlusion, smoke occlusion, flash-blindness filtering, and causal kill-feed filtering.
   - Clusters `.nav` areas into `155` walkable `de_mirage` cells (`MapCells`) with precomputed all-pairs navmesh distances for `Uniform` and `Navmesh Diffusion` baselines.
2. **Python / PyTorch (`python/cs2_belief/`):**
   - Per-match sequence caching (`data/processed/cache/per_match/`), `EmpiricalSideTimePrior`, factored `_CellConditionedHead`, validation temperature scaling, equal-mass expected-count calibration, shuffle null, ally-angle ablation, and match-clustered bootstrap evaluation.

## Quickstart & Reproduction
```powershell
# 1. Run Rust leakage audits & unit tests
cargo test --workspace
cargo build --release -p cs2-etl

# 2. Fetch 30 pro de_mirage demos (blanchon/opencs2_dataset_demo, patch 14141)
python scripts/fetch_hf_demos.py --catalog data/metadata/mirage_catalog.csv --min-rounds 16 --limit 30 --out-dir data/demos

# 3. Parse all demos in parallel with Rust
./target/release/cs2-etl.exe process --demos-dir data/demos --assets-dir data/assets --out-dir data/processed --map-filter de_mirage --stride 8 --skip-existing

# 4. Run 5-fold × 3-seed OOF Gate evaluation
$env:PYTHONPATH = "python"
python python/run_kfold_gate.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --out-dir outputs/gru_30m_oof --cache-path data/processed/cache/per_match --arch gru --n-folds 5 --n-seeds 3 --epochs 16 --patience 4 --batch-size 32 --hidden-dim 128 --seed 42 --resume

# 5. Render OOF heatmap-over-time visualization & run Behavior Cloning sanity check
python python/render_round_heatmaps.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --oof-dir outputs/gru_30m_oof --cache-path data/processed/cache/per_match --out-path outputs/gru_30m_oof/heatmap_over_time.png --fold 0 --n-panels 4
python python/train_bc.py --shards-dir data/processed/shards --map-json data/processed/maps/de_mirage_cells.json --cache-path data/processed/cache/per_match --epochs 10 --batch-size 32 --seed 42

# 6. Run Python unit tests
pytest -v
```
