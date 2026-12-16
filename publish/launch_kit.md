# Launch, Recognition & Job-Outreach Kit

*(Note: Fill `[LIVE_DEMO_URL]` after enabling GitHub Pages from `Settings -> Pages -> Deploy from branch: main / docs`.)*

---

## 1. One-Time Hosting Setup (Takes 2 Minutes)
1. **GitHub Pages (Live Interactive Radar Demo):**
   - Go to `https://github.com/raaajjjjj/cs2-hidden-enemy-belief/settings/pages`
   - Source: **Deploy from a branch** $\to$ Branch: **`main`**, Folder: **`/docs`** $\to$ **Save**.
   - Your interactive demo will go live at: `https://raaajjjjj.github.io/cs2-hidden-enemy-belief/`
2. **Hugging Face Space (Streamlit):**
   - Create a new Streamlit Space on Hugging Face (`cs2-hidden-enemy-belief`), copy `spaces/app.py`, `spaces/requirements.txt`, `spaces/README.md`, and `docs/demo/` (`sample_rounds.json`, `de_mirage.png`) into it, and push!
3. **GitHub Repo Polish:**
   - Add topics on GitHub: `counter-strike-2`, `machine-learning`, `pomdp`, `rust`, `pytorch`, `calibration`, `game-ai`, `esports-analytics`.

---

## 2. Hacker News (`Show HN`) Draft
**Title:** `Show HN: Zero-leakage Rust + PyTorch belief estimator for hidden enemies in CS2`

**Body / First Comment:**
Hi HN — I built a Rust + PyTorch pipeline that predicts calibrated spatial probability heatmaps over *unseen* enemy positions in CS2 pro replays (`de_mirage`, 30 matches / 789K 8 Hz frames), strictly from legal team observations (90° FOV, BVH wall raycasts, smoke-sphere occlusion, flash-blindness, and causal kill-feed).

Interactive radar demo: `[LIVE_DEMO_URL]`  
Repo & pre-registered `Gate.md`: https://github.com/raaajjjjj/cs2-hidden-enemy-belief

Three things stood out during evaluation:
1. **The `never_seen` clock trap:** ~75% of unseen targets occur before first sighting, where a simple `(side, elapsed_time)` lookup table beats physical navmesh diffusion (`3.98` vs `4.61` NLL). Real dynamic belief tracking only shows up in the `0–15 s` post-sighting window—where the clock prior degrades to `4.83` NLL while a calibrated GRU drops to `3.14` (`-1.71` nats, 30-match cluster bootstrap `p < 1e-4`), and collapses to `5.45` under a same-`(side, time)` shuffle null.
2. **Calibration under co-occupancy:** Pro players occupy the same cell in `24.1%` of frames, breaking the standard $1 - (1-p_c)^K$ independence formula. Switching to expected-count calibration ($K \cdot p_c$ vs. observed count $n_c$) in equal-mass bins (`K·p >= 0.02`) plus out-of-fold validation temperature scaling gave `0.00072` ECE.
3. **Architecture check:** A 1-seed causal `BeliefTransformer` also passes every gate criterion (`3.2433` in `0–15 s`, `p < 1e-4`), while the 3-seed `BeliefGRU` beats it across all `30/30` matches (`-0.0665` overall, `6.4×` lower ECE) and trains `~4×` faster on CPU.

Feedback on the visibility checks, calibration framing, or next-stage macro policy design is very welcome!

---

## 3. X / Twitter & LinkedIn Post Draft (Attach `docs/figures/mirage_belief_round.gif`)
Can an AI predict where unseen enemies are hiding in CS2—using *zero* hidden game state, just legal line-of-sight, smokes, kill feed, and clock?

I built a Rust (`awpy` + BVH raycasts) + PyTorch POMDP pipeline across 30 pro `de_mirage` matches (`789K` frames) and tested it against a pre-registered GitHub gate (`Gate.md`):

- **Trap caught:** A dumb `(side, clock)` lookup beats navmesh diffusion on early-round unseen players (`3.98` vs `4.61` NLL).
- **Dynamic tracking (`0–15s` post-sighting):** `BeliefGRU` achieves **`3.14` NLL** vs **`4.83`** for the clock prior (`-1.71` nats, `p < 1e-4` across 30 matches) and collapses to `5.45` if observations are shuffled across rounds at the same clock time.
- **Calibration:** Validation temperature scaling + expected-count equal-mass bins hits **`0.00072` ECE**.

Interactive Mirage radar explorer + full code: https://github.com/raaajjjjj/cs2-hidden-enemy-belief

---

## 4. Tailored Resume Bullets

### Variant A — Game AI / Simulation / Anti-Cheat
- **POMDP Hidden-State Estimation in CS2 (Rust, PyTorch):** Engineered a parallel Rust (`rayon`, BVH raycasting, `.nav` Dijkstra graphs) + PyTorch belief estimator over 30 HLTV pro `de_mirage` matches (`789K` 8 Hz frames), cutting unseen-enemy spatial NLL by `-0.66` overall and `-1.71` nats in dynamic `0–15 s` windows (`p < 1e-4`, 30-match cluster bootstrap) over an empirical clock prior.
- **Zero-Leakage & Calibration Auditing:** Enforced type-level omniscient/legal separation with automated invariance tests (`cargo test`), ally-yaw audio-leakage ablations, a within-`(side, time)` shuffle null (`+2.31` nats), and equal-mass expected-count calibration (`0.00072` ECE).

### Variant B — Autonomy / Occupancy Forecasting / ML Systems
- **Real-Time Occluded Occupancy Forecasting (Rust, PyTorch):** Built a BVH ray-occluded multi-agent occupancy predictor across `155` clustered spatial cells (`280`-unit resolution) handling dynamic visual occluders (`64.3%` active smoke frames) and factored bilinear scoring (`4x` CPU speedup), reducing calibration error to `0.00072` ECE under `24.1%` co-occupancy without independence assumptions.

### Variant C — Quantitative Research / Empirical Forecasting
- **Pre-Registered Spatial Forecasting & Leakage Control:** Pre-committed `Gate.md` criteria prior to 30-match 5-fold OOF evaluation (`15` trained models); uncovered and neutralized a static-clock prior confound and ECE bin dilution via match-clustered bootstrap CIs (`n = 30`), validation temperature scaling, and temporal shuffle nulls.

---

## 5. Cold-Outreach Email / LinkedIn DM Template
> **Subject:** Rust + PyTorch POMDP belief estimation over 30 pro CS2 demos (zero-leakage + `0.0007` ECE)
>
> Hi [Name],
>
> I'm an ML Systems / Game AI engineer working on calibrated state estimation under partial observability. I recently built and pre-registered a Rust (BVH raycast + navmesh) and PyTorch belief model over 789K frames from 30 pro CS2 replays—catching a static-clock confound in `never_seen` positions and proving dynamic `0–15 s` tracking (`-1.71` nats over empirical priors, `p < 1e-4`) with a same-clock shuffle null and `0.00072` expected-count ECE.
>
> Interactive 30-second radar demo: `[LIVE_DEMO_URL]` | Code, `Gate.md` & IEEEtran paper (`paper/main.pdf`): https://github.com/raaajjjjj/cs2-hidden-enemy-belief
>
> I noticed [Team/Company]'s work on [specific project—e.g. Valorant anti-cheat / Waymo occupancy prediction / Embark RL simulation] and would love to connect or share notes if you're hiring for ML Systems / Applied Research roles.
