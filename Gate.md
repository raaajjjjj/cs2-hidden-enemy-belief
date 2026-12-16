# Go / No-Go Gate (Slice 1)

Primary metric: held-out NLL per unseen enemy, pooled out-of-fold
over all 30 matches (5-fold, grouped by match).

PASS requires ALL of:
1. BeliefGRU beats the empirical side x time prior overall,
   with the paired match-clustered bootstrap 95% CI for
   (model NLL - prior NLL) entirely below 0.
2. Same result on the dynamic strata pooled (seen within the
   last 15 s).
3. Shuffle null (observations shuffled across rounds at the same
   side and elapsed time) raises NLL by a nonzero margin.

If 1 passes but 2 or 3 fails: report "static prior only".
If 1 fails: stop and write up the negative result.

Fixed in advance: hyperparameters frozen after fold-1 validation;
temperature fit on each fold's validation matches only; 3 seeds
per fold; no changes after test results are seen.
Reported, not gating: ECE (equal-mass and q > 0.05), Brier,
per-stratum NLL, never_seen and 15s+ strata.
