import json
from pathlib import Path

import numpy as np
import torch

from cs2_belief.dataset import (
    BeliefSequenceDataset,
    RoundSequence,
    ablate_ally_angles_sequences,
    collate_round_sequences,
    load_round_sequences_jsonl,
    split_sequences_by_match,
)
from cs2_belief.metrics import (
    apply_temperature_to_logits,
    apply_visibility_mask,
    bucket_time_since_seen,
    evaluate_predictions,
    fit_temperature_on_logits,
    paired_match_bootstrap,
    run_shuffle_null,
    summarize_evaluation,
)
from cs2_belief.models import (
    BeliefGRU,
    BeliefMLP,
    BeliefTransformer,
    EmpiricalSideTimePrior,
    belief_cross_entropy_loss,
)


def test_time_since_seen_buckets():
    assert bucket_time_since_seen(None) == "never_seen"
    assert bucket_time_since_seen(0.5) == "0-2s"
    assert bucket_time_since_seen(3.2) == "2-5s"
    assert bucket_time_since_seen(10.0) == "5-15s"
    assert bucket_time_since_seen(22.0) == "15s+"


def test_paired_match_bootstrap_detects_improvement():
    matches = ["m1"] * 20 + ["m2"] * 20 + ["m3"] * 20 + ["m4"] * 20
    baseline = np.full(80, 3.0)
    model = np.full(80, 2.2)
    res = paired_match_bootstrap(matches, model, baseline, n_boot=300, seed=0)
    assert res.n_matches == 4
    assert res.mean_diff < -0.7
    assert res.ci_high < 0.0
    assert res.p_value == 0.0


def test_models_prior_calibration_and_ablation(tmp_path: Path):
    num_cells = 12
    global_dim = 140
    t_len = 6
    seqs = []
    for m_idx in range(4):
        p_unif = np.full((t_len, num_cells), 1.0 / num_cells, dtype=np.float32)
        c_feats = np.random.rand(t_len, num_cells, 4).astype(np.float32)
        c_feats[:, :, 0] = 0.0
        c_feats[:, 0, 0] = 1.0  # cell 0 visible
        seqs.append(
            RoundSequence(
                match_id=f"match_{m_idx}",
                map_name="de_mirage",
                round_num=1,
                observer_side="Ct",
                round_elapsed_secs=np.arange(t_len, dtype=np.float32) * 5.0,
                is_silent=np.ones(t_len, dtype=bool),
                global_feats=np.random.randn(t_len, global_dim).astype(np.float32),
                cell_feats=c_feats,
                unseen_cells=[[1, 4] for _ in range(t_len)],
                unseen_dts=[[1.0, None] for _ in range(t_len)],
                uniform_probs=apply_visibility_mask(p_unif, c_feats[:, :, 0]),
                diffusion_probs=apply_visibility_mask(p_unif, c_feats[:, :, 0]),
                bc_targets=np.zeros((t_len, 5), dtype=np.float32),
                bc_valid_mask=np.ones(t_len, dtype=bool),
            )
        )

    train, val, test = split_sequences_by_match(seqs, seed=1)
    assert {s.match_id for s in train}.isdisjoint({s.match_id for s in test})

    prior = EmpiricalSideTimePrior(num_cells=num_cells).fit(train)
    prior_probs = prior.predict_sequences(test)
    assert prior_probs.shape == (t_len, num_cells)
    assert np.allclose(prior_probs.sum(axis=-1), 1.0, atol=1e-5)
    # Visible cell 0 must be strongly attenuated relative to unseen cell 1.
    assert np.all(prior_probs[:, 0] < prior_probs[:, 1])

    ds = BeliefSequenceDataset(seqs, num_cells=num_cells)
    batch = collate_round_sequences([ds[0], ds[1]])

    for model in [
        BeliefGRU(global_dim=global_dim, num_cells=num_cells, hidden_dim=32),
        BeliefMLP(global_dim=global_dim, num_cells=num_cells, hidden_dim=32),
        BeliefTransformer(global_dim=global_dim, num_cells=num_cells, d_model=32, nhead=4),
    ]:
        log_probs = model(batch["global_feats"], batch["cell_feats"])
        assert log_probs.shape == (2, t_len, num_cells)
        probs = torch.exp(log_probs).detach().numpy()
        assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-5)

        loss = belief_cross_entropy_loss(log_probs, batch["target_dist"], batch["valid_mask"])
        assert torch.isfinite(loss)

        logits = model.forward_logits(batch["global_feats"], batch["cell_feats"]).detach().numpy()
        temp = fit_temperature_on_logits(logits[0], seqs[0].unseen_cells, seqs[0].cell_feats[:, :, 0])
        assert 0.05 <= temp <= 20.0
        cal_probs = apply_temperature_to_logits(logits[0], temp, seqs[0].cell_feats[:, :, 0])
        res = evaluate_predictions(cal_probs, seqs[0].unseen_cells, seqs[0].unseen_dts, silent_mask=seqs[0].is_silent)
        assert res["n_frames"] == t_len
        assert res["stratified_by_time_since_seen"]["0-15s"]["count"] == t_len
        assert res["stratified_by_time_since_seen"]["never_seen"]["count"] == t_len
        summary = summarize_evaluation(res)
        assert summary["n_frames"] == t_len
        shuf = run_shuffle_null(seqs[:2], np.concatenate([logits[0], logits[1]], axis=0), temp, n_seeds=2)
        assert np.isfinite(shuf["nll_mean"]) and np.isfinite(shuf["nll_0_15s_mean"])

    ablated = ablate_ally_angles_sequences(seqs[:1])
    assert np.allclose(ablated[0].global_feats[:, 15 + 6], 0.0)
    assert np.allclose(ablated[0].global_feats[:, 15 + 7], 0.0)


def test_make_match_folds_disjoint():
    from run_kfold_gate import make_match_folds

    seqs = [
        RoundSequence(
            match_id=f"m{i}",
            map_name="de_mirage",
            round_num=1,
            observer_side="T",
            round_elapsed_secs=np.zeros(2, dtype=np.float32),
            is_silent=np.ones(2, dtype=bool),
            global_feats=np.zeros((2, 140), dtype=np.float32),
            cell_feats=np.zeros((2, 4, 4), dtype=np.float32),
            unseen_cells=[[0], [1]],
            unseen_dts=[[1.0], [2.0]],
            uniform_probs=np.full((2, 4), 0.25, dtype=np.float32),
            diffusion_probs=np.full((2, 4), 0.25, dtype=np.float32),
            bc_targets=np.zeros((2, 5), dtype=np.float32),
            bc_valid_mask=np.ones(2, dtype=bool),
        )
        for i in range(10)
    ]
    folds = make_match_folds(seqs, n_folds=5, seed=42)
    assert len(folds) == 5
    flat = [m for f in folds for m in f]
    assert len(flat) == 10 and len(set(flat)) == 10


def test_side_clock_only_ignores_spatial_and_ally_features():
    model = BeliefGRU(global_dim=140, num_cells=8, hidden_dim=16, side_clock_only=True)
    model.eval()
    g1 = torch.randn(1, 5, 140)
    g2 = torch.randn(1, 5, 140)
    g2[:, :, :2] = g1[:, :, :2]
    c1 = torch.rand(1, 5, 8, 4)
    c2 = torch.rand(1, 5, 8, 4)
    l1 = model.forward_logits(g1, c1)
    l2 = model.forward_logits(g2, c2)
    assert torch.allclose(l1, l2, atol=1e-6)


def test_make_team_component_folds_disjoint(tmp_path: Path):
    from run_kfold_gate import make_team_component_folds

    csv_path = tmp_path / "catalog.csv"
    rows = [
        ("demos/s/1/m0.dem", "A", "B"),
        ("demos/s/2/m1.dem", "B", "C"),
        ("demos/s/3/m2.dem", "D", "E"),
        ("demos/s/4/m3.dem", "F", "G"),
        ("demos/s/5/m4.dem", "H", "I"),
        ("demos/s/6/m5.dem", "J", "K"),
        ("demos/s/7/m6.dem", "L", "M"),
        ("demos/s/8/m7.dem", "N", "O"),
    ]
    lines = ["file_name,team1,team2"] + [f"{f},{t1},{t2}" for f, t1, t2 in rows]
    csv_path.write_text("\n".join(lines), encoding="utf-8")

    seqs = [
        RoundSequence(
            match_id=f"m{i}",
            map_name="de_mirage",
            round_num=1,
            observer_side="T",
            round_elapsed_secs=np.zeros(2, dtype=np.float32),
            is_silent=np.ones(2, dtype=bool),
            global_feats=np.zeros((2, 140), dtype=np.float32),
            cell_feats=np.zeros((2, 4, 4), dtype=np.float32),
            unseen_cells=[[0], [1]],
            unseen_dts=[[1.0], [2.0]],
            uniform_probs=np.full((2, 4), 0.25, dtype=np.float32),
            diffusion_probs=np.full((2, 4), 0.25, dtype=np.float32),
            bc_targets=np.zeros((2, 5), dtype=np.float32),
            bc_valid_mask=np.ones(2, dtype=bool),
        )
        for i in range(8)
    ]
    folds = make_team_component_folds(seqs, catalog_csv=csv_path, n_folds=4, seed=42)
    assert len(folds) == 4
    slug_teams = {f"m{i}": (rows[i][1], rows[i][2]) for i in range(8)}
    for idx, fl in enumerate(folds):
        fl_teams = {t for m in fl for t in slug_teams[m]}
        other_teams = {t for j, o in enumerate(folds) if j != idx for m in o for t in slug_teams[m]}
        assert fl_teams.isdisjoint(other_teams)

