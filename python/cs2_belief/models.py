from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs2_belief.dataset import RoundSequence
from cs2_belief.metrics import ELAPSED_BIN_EDGES, VIS_MULT_DEFAULT, apply_visibility_mask, elapsed_time_bin


class _CellConditionedHead(nn.Module):
    """Fast factored cell scoring head without (B, T, C, H) allocations."""

    def __init__(self, hidden_dim: int, num_cells: int, cell_feat_dim: int = 4):
        super().__init__()
        self.cell_keys = nn.Parameter(torch.randn(num_cells, hidden_dim) * (hidden_dim ** -0.5))
        self.dyn_proj = nn.Linear(hidden_dim, cell_feat_dim)
        self.bias = nn.Parameter(torch.zeros(num_cells))

    def forward_logits(self, h: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (B, T, H) sequence hidden state
            cell_feats: (B, T, C, D_cell) per-cell features
        Returns:
            logits: (B, T, C) unnormalized scores
        """
        static_part = torch.einsum("bth,ch->btc", h, self.cell_keys)
        dyn_weights = self.dyn_proj(h)  # (B, T, D_cell)
        dyn_part = torch.einsum("btd,btcd->btc", dyn_weights, cell_feats)
        return static_part + dyn_part + self.bias.view(1, 1, -1)


def mask_and_log_softmax(
    logits: torch.Tensor,
    cell_feats: torch.Tensor,
    vis_mult: float = VIS_MULT_DEFAULT,
) -> torch.Tensor:
    """Apply uniform visible-cell attenuation in log-space before log_softmax."""
    vis_mask = cell_feats[..., 0] > 0.5
    masked_logits = logits + vis_mask.float() * math.log(vis_mult)
    return F.log_softmax(masked_logits, dim=-1)


class BeliefGRU(nn.Module):
    """Causal GRU belief model over legal observation sequences."""

    def __init__(
        self,
        global_dim: int,
        num_cells: int,
        cell_feat_dim: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        side_clock_only: bool = False,
    ):
        super().__init__()
        self.side_clock_only = side_clock_only
        self.input_proj = nn.Sequential(
            nn.Linear(global_dim + num_cells * cell_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = _CellConditionedHead(hidden_dim, num_cells, cell_feat_dim)

    def forward_logits(self, global_feats: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        bsz, t_len, num_cells, d_cell = cell_feats.shape
        if self.side_clock_only:
            # Keep only [is_t, round_elapsed_secs / 115.0]; hide all spatial, ally, enemy, smoke & vis features.
            g_in = torch.zeros_like(global_feats)
            g_in[..., :2] = global_feats[..., :2]
            c_in = torch.zeros_like(cell_feats)
        else:
            g_in = global_feats
            c_in = cell_feats
        flat_cells = c_in.view(bsz, t_len, num_cells * d_cell)
        x = self.input_proj(torch.cat([g_in, flat_cells], dim=-1))
        h, _ = self.gru(x)
        return self.head.forward_logits(h, c_in)

    def forward(self, global_feats: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(global_feats, cell_feats)
        return mask_and_log_softmax(logits, cell_feats)


class BeliefMLP(nn.Module):
    """Memoryless single-frame Markov belief baseline using tick-t features only (zero temporal recurrence)."""

    def __init__(
        self,
        global_dim: int,
        num_cells: int,
        cell_feat_dim: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(global_dim + num_cells * cell_feat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = _CellConditionedHead(hidden_dim, num_cells, cell_feat_dim)

    def forward_logits(self, global_feats: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        bsz, t_len, num_cells, d_cell = cell_feats.shape
        flat_cells = cell_feats.view(bsz, t_len, num_cells * d_cell)
        h = self.input_proj(torch.cat([global_feats, flat_cells], dim=-1))
        h = h + self.res_block(h)
        return self.head.forward_logits(h, cell_feats)

    def forward(self, global_feats: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(global_feats, cell_feats)
        return mask_and_log_softmax(logits, cell_feats)


class BeliefTransformer(nn.Module):
    """Causal Transformer encoder belief model over legal observation sequences."""

    def __init__(
        self,
        global_dim: int,
        num_cells: int,
        cell_feat_dim: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        max_seq_len: int = 1536,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(global_dim + num_cells * cell_feat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = _CellConditionedHead(d_model, num_cells, cell_feat_dim)

    def forward_logits(self, global_feats: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        bsz, t_len, num_cells, d_cell = cell_feats.shape
        flat_cells = cell_feats.view(bsz, t_len, num_cells * d_cell)
        x = self.input_proj(torch.cat([global_feats, flat_cells], dim=-1))
        positions = torch.arange(t_len, device=x.device).clamp(max=self.pos_emb.num_embeddings - 1)
        x = x + self.pos_emb(positions).unsqueeze(0)
        causal_mask = torch.triu(
            torch.ones((t_len, t_len), device=x.device, dtype=torch.bool), diagonal=1
        )
        h = self.encoder(x, mask=causal_mask, is_causal=True)
        return self.head.forward_logits(h, cell_feats)

    def forward(self, global_feats: torch.Tensor, cell_feats: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(global_feats, cell_feats)
        return mask_and_log_softmax(logits, cell_feats)


class BehaviorCloningBaseline(nn.Module):
    """Predicts next movement (vx, vy), crosshair delta (dyaw, dpitch), and fire logit."""

    def __init__(self, global_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(global_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.cont_head = nn.Linear(hidden_dim, 4)
        self.fire_head = nn.Linear(hidden_dim, 1)

    def forward(self, global_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.encoder(global_feats)
        h, _ = self.gru(x)
        return self.cont_head(h), self.fire_head(h).squeeze(-1)


class EmpiricalSideTimePrior:
    """Non-parametric empirical occupancy prior conditioned strictly on (observer_side, elapsed_time_bin)."""

    def __init__(self, num_cells: int, alpha: float = 0.5):
        self.num_cells = num_cells
        self.alpha = alpha
        self.n_time_bins = len(ELAPSED_BIN_EDGES) - 1
        self.priors: dict[tuple[str, int], np.ndarray] = {}

    def fit(self, train_sequences: Sequence[RoundSequence]) -> "EmpiricalSideTimePrior":
        counts: dict[tuple[str, int], np.ndarray] = {}
        for side in ("T", "Ct"):
            for tb in range(self.n_time_bins):
                counts[(side, tb)] = np.full(self.num_cells, self.alpha, dtype=np.float64)

        for seq in train_sequences:
            side = seq.observer_side
            for t, cells in enumerate(seq.unseen_cells):
                if not cells:
                    continue
                tb = elapsed_time_bin(float(seq.round_elapsed_secs[t]))
                w = 1.0 / len(cells)
                for c in cells:
                    counts[(side, tb)][c] += w

        for key, vec in counts.items():
            self.priors[key] = (vec / np.sum(vec)).astype(np.float32)
        return self

    def predict_sequences(self, sequences: Sequence[RoundSequence]) -> np.ndarray:
        """Predict probabilities with the uniform visibility mask applied."""
        rows = []
        for seq in sequences:
            t_len = seq.global_feats.shape[0]
            raw = np.empty((t_len, self.num_cells), dtype=np.float32)
            for t in range(t_len):
                tb = elapsed_time_bin(float(seq.round_elapsed_secs[t]))
                raw[t] = self.priors[(seq.observer_side, tb)]
            masked = apply_visibility_mask(raw, seq.cell_feats[:, :, 0])
            rows.append(masked)
        return np.concatenate(rows, axis=0)


def belief_cross_entropy_loss(
    log_probs: torch.Tensor,
    target_dist: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Masked cross-entropy loss matching mean unseen-enemy NLL."""
    per_step_loss = -(target_dist * log_probs).sum(dim=-1)
    denom = valid_mask.sum().clamp(min=1.0)
    return (per_step_loss * valid_mask).sum() / denom


@torch.no_grad()
def predict_belief_sequences(
    model: nn.Module,
    sequences: Sequence[RoundSequence],
    num_cells: int,
    device: torch.device,
    batch_size: int = 16,
    return_logits: bool = False,
) -> np.ndarray:
    """Run causal inference over RoundSequence objects, returning probs or raw logits."""
    from torch.utils.data import DataLoader
    from cs2_belief.dataset import BeliefSequenceDataset, collate_round_sequences

    model.eval()
    ds = BeliefSequenceDataset(sequences, num_cells=num_cells)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_round_sequences)
    outputs: list[np.ndarray] = []
    seq_idx = 0
    for batch in loader:
        g = batch["global_feats"].to(device)
        c = batch["cell_feats"].to(device)
        if return_logits:
            arr = model.forward_logits(g, c).cpu().numpy()
        else:
            arr = torch.exp(model(g, c)).cpu().numpy()
        for b in range(arr.shape[0]):
            t_len = sequences[seq_idx].global_feats.shape[0]
            outputs.append(arr[b, :t_len])
            seq_idx += 1
    return np.concatenate(outputs, axis=0)
