# Slice 1: Calibrated Belief About Hidden Enemy Positions from CS2 Demos

## Research Question
Given only what a player or team can legitimately observe up to tick $t$, how accurately can a sequence model predict where unseen alive enemies are located on a CS2 map, and are those probabilities calibrated?

## Architecture (Hybrid Rust ETL + PyTorch Modeling)
1. **Rust Engine (`crates/cs2-belief-core`, `crates/cs2-etl`)**:
   - Uses `awpy` (`pbdems2`, `.nav` parser, BVH `VisibilityMesh`) and `rayon` for multi-core `.dem` parsing.
   - Subsamples live rounds to 4–8 Hz (`every = 8` or `16` ticks at 64-tick).
   - Enforces a strict security boundary (`RawTickTruth` $\to$ `LegalObservation` + `HiddenTarget`) with FOV, BVH wall occlusion, smoke sphere occlusion, flash-blindness checks, and causal kill-feed filtering.
   - Clusters `.nav` areas into compact walkable cells (`MapCells`) and precomputes all-pairs navmesh distances for:
     - **Uniform-over-reachable baseline**
     - **Navmesh-diffusion baseline** (elapsed time since last seen + visible-cell attenuation)
2. **Python / PyTorch (`python/cs2_belief/`)**:
   - Consumes Rust-exported JSONL/shard datasets split strictly by **match** and **map**.
   - Trains a **Behavioral Cloning baseline** (next movement, crosshair delta, fire) as an observation sanity check.
   - Trains **GRU** and **causal Transformer** belief models over discretized map cells.
   - Evaluates **NLL**, **Brier score**, and **ECE + reliability diagrams** stratified by time since last seen, with **paired bootstrap confidence intervals resampled over matches**.

## Repository Layout
```text
.
├── Cargo.toml
├── pyproject.toml
├── docs/
│   └── slice1_design.md
├── crates/
│   ├── cs2-belief-core/   # Schema, BVH/smoke visibility, MapCells, baselines, leakage audit tests
│   └── cs2-etl/           # Parallel .dem parser CLI -> dataset shards
├── python/
│   ├── cs2_belief/        # Dataset, PyTorch models, proper scoring rules, visualizations
│   ├── train_bc.py
│   ├── train_belief.py
│   └── evaluate.py
└── tests/
    └── test_metrics_and_models.py
```

## Quickstart
```powershell
# 1. Run Rust unit tests & leakage audits
cargo test

# 2. Build release ETL binary
cargo build --release -p cs2-etl

# 3. Inspect a single CS2 .dem file
cargo run --release -p cs2-etl -- inspect --demo path\to\match.dem

# 4. Run Python evaluation/model unit tests
pytest
```
