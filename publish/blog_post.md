# How a Static Clock Prior Fooled Our FPS Belief Model — and How a Shuffle Null Proved Real Dynamic Tracking

Tactical shooters like Counter-Strike 2 and Valorant are partially observable multi-agent games. If you want an AI macro commander to decide when to rotate, fake, or save without cheating, it has to maintain a **belief state** over where unseen opponents are hiding behind walls and smoke grenades.

Before building a full reinforcement learning simulator, we isolated that single riskiest assumption into a tightly scoped experiment (**Slice 1**):

> *Given only what a team can legitimately see up to tick $t$, can a sequence model output calibrated probabilities over unseen enemy positions on `de_mirage`?*

Here is what worked, the subtle evaluation trap that almost fooled us, and how a pre-registered 30-match gate settled the question.

---

## 1. Zero-Leakage Data From Real CS2 Demos (Rust + BVH Raycasting)

CS2 `.dem` replays record exact server coordinates for all 10 players—which means hidden enemy positions are normally hidden from the agent but present as ground truth for supervised training.

To process 30 pro `de_mirage` matches (`789,331` frames at 8 Hz) quickly on a CPU machine, we built a hybrid **Rust ETL (`awpy 3.7.0` + `rayon`) + PyTorch** pipeline:
- **Strict type boundary:** `RawTickTruth` is never serialized into features. `build_legal_sample` produces `LegalObservation` containing only living allies, causal kill-feed events (`tick <= t`), bomb status (hidden when carried by an unseen opponent), active smoke spheres, and enemies visible within a $\pm 45^\circ$ FOV, clear of the `de_mirage` BVH collision mesh, unblocked by smokes, and seen by un-blinded players.
- **Automated invariance tests:** Unit tests assert that mutating an unseen enemy's coordinates, health, or money leaves `LegalObservation` byte-identical.
- **Map discretization:** Greedy clustering along the CS2 `.nav` graph condenses `de_mirage` into `155` walkable cells with precomputed all-pairs Dijkstra shortest paths.

---

## 2. The Trap: Why Beating Navmesh Diffusion Wasn't Enough

On our initial 6-match pilot, a causal `BeliefGRU` crushed both a Uniform baseline and a physical Navmesh Diffusion baseline (`4.22` vs. `4.64` NLL). That looked like a clean win—until we stratified by `time_since_last_seen` and checked the numbers closely.

Roughly **71–75%** of all unseen-enemy targets fall in the **`never_seen`** stratum (mostly early-round opponents before first contact). And early-round positions are tightly coupled to the **round clock alone** (T-spawn / A-ramp / Mid timing).

So we built a non-parametric **`Empirical Side × Time Prior`**—simply counting where enemies stand on `de_mirage` given `(observer_side, round_elapsed_bin)` and applying the exact same visibility mask. Sure enough, on `never_seen`, the dumb clock table scored `3.98` NLL vs. Diffusion's `4.61`!

That crystallized our pre-registered **`Gate.md`** rule before looking at 30-match test folds:
1. Beat the `Empirical Side × Time Prior` **overall** (paired 30-match cluster bootstrap 95% CI `< 0`).
2. Beat it on the **`0–15 s` recently-seen strata pooled** (where clock averages fail and real dynamic tracking is tested).
3. Suffer a nonzero NLL drop under a **within-`(side, time)` shuffle null** (swapping observation histories across rounds at the same side and elapsed time while keeping the current visibility mask).

---

## 3. Fixing Calibration Without Broken Independence Math

Most multi-enemy occupancy evaluations convert a single-enemy spatial distribution $p_c$ into cell presence via $q_c = 1 - (1 - p_c)^K$. Auditing our shards revealed **24.06%** of frames have 2+ unseen enemies standing in the *same* 280-unit cell—violating independence—while near-zero cells (`p < 0.01`) diluted unweighted ECE so badly that uncalibrated baselines looked better calibrated than the neural model.

Instead, because $p \in \Delta^{C-1}$ is the marginal over a randomly drawn unseen enemy, $K \cdot p_c$ is the exact **expected unseen enemy count in cell $c$**. Evaluating **$K \cdot p_c$ against observed enemy count $n_c$** in equal-mass quantile bins restricted to non-trivial cells ($K \cdot p_c \ge 0.02$), with validation-fold temperature scaling ($T \in [1.018, 1.066]$), snapped the calibration curve directly onto the diagonal (`ECE = 0.00072`).

---

## 4. 30-Match 5-Fold × 3-Seed Out-of-Fold Results

| Predictor | Overall NLL ↓ | **`0–15 s` NLL** ↓ | `never_seen` ↓ | Count ECE (`K·p ≥ 0.02`) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Uniform (masked) | `4.7825` | `4.4907` | `4.7230` | `0.00128` |
| Navmesh Diffusion | `4.6557` | `4.2642` | `4.6087` | `0.00591` |
| Empirical Side × Time Prior | `4.3210` | `4.8318` | `3.9818` | `0.00199` |
| **`BeliefGRU` (3 seeds/fold, Cal.)** | **`3.6616`** | **`3.1386`** | **`3.6533`** | **`0.00072`** |
| `BeliefTransformer` (1 seed/fold, Cal.) | `3.7281` | `3.2433` | `3.6947` | `0.00459` |
| Shuffle Null (GRU 5 seeds) | `4.9099` | `5.4496` | `4.5541` | — |

- **Gate Criterion 1 (Overall vs. EmpPrior):** `-0.6595` nats (`95% CI [-0.6932, -0.6261]`, `p < 1e-4`) — **PASS** (`BeliefTransformer`: `-0.5930` nats, **PASS**).
- **Gate Criterion 2 (`0–15 s` vs. EmpPrior):** `-1.7109` nats (`95% CI [-1.7688, -1.6486]`, `p < 1e-4`) — **PASS** (`BeliefTransformer`: `-1.6000` nats, **PASS**).
- **Gate Criterion 3 (Shuffle Null):** `+1.25` nats overall, **`+2.31` nats in `0–15 s`** — **PASS** (`BeliefTransformer`: `+1.24` / `+2.24`).
- **Audio-leakage & Architecture checks:** Zeroing out all teammate view angles `(cos yaw, sin yaw)` barely changed overall NLL (`+0.027`) and left `0–15 s` intact (`3.1386 -> 3.1278`). Meanwhile, 3-seed `BeliefGRU` outperformed 1-seed `BeliefTransformer` on `30/30` matches (`-0.0665` overall, `-0.1047` in `0–15 s`) with `6.4×` lower calibration error while running `~4×` faster on CPU.

Full code, Rust leakage tests, interactive radar explorer, and raw metrics: [github.com/raaajjjjj/cs2-hidden-enemy-belief](https://github.com/raaajjjjj/cs2-hidden-enemy-belief).
