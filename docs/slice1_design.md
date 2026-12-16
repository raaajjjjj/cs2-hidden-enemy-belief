# Slice 1 Design Specification & Committed Gate

## 1. Committed Go / No-Go Gate (Locked Before Scaling)
> **Gate:** Beat the **empirical side × time prior** on **NLL** in the **`0–15 s` strata and overall**, with a **paired cluster bootstrap over 10+ held-out matches** (or 5-fold match-grouped out-of-fold evaluation across ~30 matches), **or stop and publish the negative result.**

## 2. Scope & Target Map
- **Map:** **`de_mirage` only** (pending verification of $\ge 25$ clean Mirage matches in `metadata-*.parquet`; per-map embeddings cannot transfer across maps).
- **Sampling rate:** Live-round ticks (`freeze_end_tick < tick <= end_tick`, excluding knife rounds) subsampled to **8 Hz** (`stride = 8` on 64-tick demos).
- **Data license / terms:** `blanchon/opencs2_dataset_demo` metadata/archive layout is CC-BY-4.0; `.dem` files are mirrored from HLTV public endpoints for research/analytics/ML use and remain subject to tournament organizer / Valve terms.

## 3. Zero-Leakage Legal Observation Contract & Caveats
All raw server fields live exclusively inside `RawTickTruth` and are never serialized to training shards. `build_legal_sample` produces `LegalObservation`:
- **Own team (`allies`)**: positions, velocities, yaw/pitch, health, armor, defuser/bomb possession, equipment value, crouch/walk/defuse/blind flags.
- **Enemy visibility**: an alive enemy is included in `visible_enemies` **if and only if** at least one living, un-blinded observer has:
  1. Target within $\pm 45^\circ$ horizontal FOV (`90°` total FOV),
  2. Clear line of sight (head or chest probe) through `VisibilityMesh` BVH, and
  3. No intersecting active `SmokeCloud` sphere (`radius ≈ 144` Hammer units).
- **Hidden fields omitted**: enemy health, money, exact armor, and coordinates while unseen are stripped.
- **Temporal causality**: `kill_feed` contains only `k.tick <= current_tick`; `last_seen_enemies` stores only prior sightings of currently alive, currently unseen enemies.
- **Explicit observational assumptions & ablations:**
  1. **Perfect callouts:** Team-wide observation unions all living teammates' sightlines, assuming instant lossless teammate callouts.
  2. **Indirect audio leakage via teammate view angles:** Pro teammates react to footsteps/utility cues out of the focal observer's direct view; teammate view angles/positions can indirectly encode unseen audio triggers. Evaluate alongside an **ally-angle ablation** and **silent vs. active-window stratification**.

## 4. Discretization, Uniform Visibility Masking & Scoring
- `.nav` polygons are clustered greedily along navmesh connections within `cluster_radius_units = 280` Hammer units into $C = 155$ walkable cells on `de_mirage` (`MapCells`).
- **Uniform output visibility masking:** Every baseline and learned model applies the exact same `visible_cell_mask` attenuation (`p[vis] *= 1e-4` / `visible_floor`, then renormalized to $\sum_c p_c = 1$) so no model gains or loses from inconsistent masking.
- **Primary metric — Mean unseen-enemy NLL:**
  - Model outputs $p \in \Delta^{C-1}$, the marginal spatial probability of a randomly drawn unseen alive enemy occupying cell $c$.
  - For unseen enemies $\mathcal{U}_t = \{c_1, \dots, c_K\}$:
    $$\text{NLL}(p, \mathcal{U}_t) = -\frac{1}{K} \sum_{k=1}^{K} \log \max(p_{c_k}, \epsilon)$$
  - Stratified by `time_since_last_seen`: `0–2s`, `2–5s`, `5–15s` (combined `0–15s` dynamic gate), `15s+`, and `never_seen`.
- **Calibration (No independence assumption):**
  - Compare expected unseen enemy count $K \cdot p_c$ against observed enemy count $n_c \in \{0, \dots, K\}$ per cell (and single-enemy marginal $p_c$ vs. $n_c / K$).
  - Report **equal-mass (quantile) reliability bins** and **non-trivial-cell ECE** (`K * p_c >= 0.02`), avoiding near-zero cell dilution.
  - Fit scalar temperature $T > 0$ on validation logits (`val_nll`), then evaluate on held-out test matches.
- **Dynamic Belief Verification (Shuffle Null):**
  - Replace each test frame's observation sequence with another round's sequence from the same `(observer_side, elapsed_time_bin)`, while keeping the true current `visible_cell_mask`. A model that genuinely tracks dynamic belief must lose substantial NLL under the shuffle null—especially in `0–15 s`.
