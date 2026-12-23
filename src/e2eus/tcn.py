"""Phase 3: Dilated Causal TCN + Static Feature Fusion (strictly causal, zero 2018+ data)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from e2eus.signals import FEATURE_SETS

TCN_SEQ_LEN = 60
TCN_DILATIONS: tuple[int, ...] = (1, 2, 4, 8, 16)
TCN_KERNEL_SIZE = 3
TCN_HIDDEN_DIM = 32

# Exact receptive field = 1 + (k - 1) * sum(dilations) = 63 >= 60
TCN_RECEPTIVE_FIELD = 1 + (TCN_KERNEL_SIZE - 1) * sum(TCN_DILATIONS)
assert TCN_RECEPTIVE_FIELD >= TCN_SEQ_LEN

TCN_SEQ_COLS: tuple[str, ...] = (
    "gr_ret_1d",
    "gr_ind_rel_1d",
    "gr_vol_5d",
    "gr_parkinson_20d",
    "gr_rel_vol",
    "gr_clv",
    "gr_amihud_20d",
    "gr_cs_spread",
)

TCN_STATIC_COLS: tuple[str, ...] = tuple(
    c for c in FEATURE_SETS["ohlcv_comp_si"] if c not in TCN_SEQ_COLS
)

assert len(TCN_SEQ_COLS) == 8
assert len(TCN_STATIC_COLS) == 39
assert "has_shortint" not in TCN_SEQ_COLS and "has_shortint" not in TCN_STATIC_COLS


class CausalSequenceStore:
    """Memory-lean, strictly causal per-stock rolling sequence store.

    Panel rows are sorted by ``(permno, dlycaldt)``. Each row ``i`` knows its 0-indexed
    position ``pos_in_stock[i]`` within its own ``permno`` history. Gathering the window
    of length ``L`` reads strictly indices ``i - [L-1, ..., 0]`` within the same ``permno``
    and left-pads with ``0.0`` where ``k > pos_in_stock[i]`` — mathematically preventing any
    cross-stock or future-date leakage.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        seq_cols: tuple[str, ...] = TCN_SEQ_COLS,
        seq_len: int = TCN_SEQ_LEN,
    ) -> None:
        for c in seq_cols:
            if c == "has_shortint":
                raise ValueError("has_shortint is forbidden in TCN sequence features")
        self.seq_cols = seq_cols
        self.seq_len = int(seq_len)

        ordered = df.sort(["permno", "dlycaldt"])
        n = len(ordered)
        c_dim = len(seq_cols)

        # Store raw row metadata needed to map back to caller indices
        self.permno = ordered["permno"].to_numpy().astype(np.int32)
        self.dlycaldt = ordered["dlycaldt"].cast(pl.Date).to_numpy()
        self.can_open = (
            ordered["can_open"].fill_null(False).to_numpy().astype(bool)
            if "can_open" in ordered.columns
            else np.ones(n, dtype=bool)
        )

        # Compute 0-indexed position inside each permno's sorted timeline
        pos = np.zeros(n, dtype=np.int32)
        if n > 1:
            same_p = self.permno[1:] == self.permno[:-1]
            # Vectorized segmented cumsum using group starts
            starts = np.flatnonzero(~same_p) + 1
            seg_starts = np.zeros(n, dtype=np.int32)
            if len(starts) > 0:
                seg_id = np.cumsum(np.concatenate([[0], (~same_p).astype(np.int32)]))
                first_idx = np.concatenate([[0], starts]).astype(np.int32)
                seg_starts = first_idx[seg_id]
            pos = np.arange(n, dtype=np.int32) - seg_starts
        self.pos_in_stock = pos

        # Prepend 1 dummy zero row so padded offsets safely gather index 0
        vals = np.empty((n + 1, c_dim), dtype=np.float32)
        vals[0, :] = 0.0
        for j, c in enumerate(seq_cols):
            arr = np.array(ordered[c].cast(pl.Float32).to_numpy(), dtype=np.float32, copy=True)
            arr[~np.isfinite(arr)] = 0.0
            vals[1:, j] = arr
        self._vals_padded = vals
        self._offsets = np.arange(-(self.seq_len - 1), 1, dtype=np.int32)  # [-59..0]

    def __len__(self) -> int:
        return len(self.permno)

    def gather_sequences(self, row_indices: np.ndarray) -> np.ndarray:
        """Return strictly causal ``(M, C_seq, seq_len)`` float32 tensor for given store row indices."""
        idx = np.asarray(row_indices, dtype=np.int32)
        if idx.size == 0:
            return np.empty((0, len(self.seq_cols), self.seq_len), dtype=np.float32)
        pos = self.pos_in_stock[idx][:, None]  # (M, 1)
        off = self._offsets[None, :]  # (1, L)
        valid = (pos + off) >= 0  # (M, L)
        # Shift by +1 for dummy zero row at index 0
        gather_idx = np.where(valid, idx[:, None] + off + 1, 0)  # (M, L)
        # Gather -> (M, L, C) then transpose -> (M, C, L)
        seq = self._vals_padded[gather_idx]
        return np.transpose(seq, (0, 2, 1)).astype(np.float32, copy=False)


class DilatedCausalTCNBlock(nn.Module):
    """Single left-padded dilated causal residual block (Conv1d + LayerNorm + SiLU + Dropout)."""

    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.left_pad, 0))
        h = self.conv(h)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        h = self.drop(self.act(h))
        return x + h


class DilatedCausalTCNFusion(nn.Module):
    """5-block Dilated Causal TCN (RF=63) + static feature MLP fusion head."""

    def __init__(
        self,
        c_seq: int = len(TCN_SEQ_COLS),
        c_static: int = len(TCN_STATIC_COLS),
        hidden_dim: int = TCN_HIDDEN_DIM,
        kernel_size: int = TCN_KERNEL_SIZE,
        dilations: tuple[int, ...] = TCN_DILATIONS,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Conv1d(c_seq, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList(
            [DilatedCausalTCNBlock(hidden_dim, kernel_size, d, dropout) for d in dilations]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + c_static, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_sequence_all_steps(self, x_seq: torch.Tensor) -> torch.Tensor:
        """Encode full sequence returning ``(B, hidden_dim, L)`` causal embeddings (for causality tests)."""
        h = self.in_proj(x_seq)
        for blk in self.blocks:
            h = blk(h)
        return h

    def forward(self, x_seq: torch.Tensor, x_static: torch.Tensor) -> torch.Tensor:
        h_all = self.encode_sequence_all_steps(x_seq)
        h_t = h_all[:, :, -1]
        z = self.head(torch.cat([h_t, x_static], dim=-1)).squeeze(-1)
        return z


def cross_sectional_ic_loss(
    z_pred: torch.Tensor,
    y_true: torch.Tensor,
    slices: list[tuple[int, int]],
    eps: float = 1e-8,
) -> torch.Tensor:
    """Dense negative mean cross-sectional Pearson correlation loss: ``-mean_t Corr(z_t, y_t)``."""
    corrs: list[torch.Tensor] = []
    for s, e in slices:
        if e - s < 2:
            continue
        zp = z_pred[s:e]
        yt = y_true[s:e]
        zc = zp - zp.mean()
        yc = yt - yt.mean()
        denom = torch.sqrt(torch.sum(zc * zc) * torch.sum(yc * yc) + eps)
        corrs.append(torch.sum(zc * yc) / denom)
    if not corrs:
        return z_pred.sum() * 0.0
    return -torch.stack(corrs).mean()


@dataclass
class StaticScaler:
    """Train-only winsorization ([0.5%, 99.5%]) + z-score scaler + [-10, 10] clip."""

    lo: np.ndarray
    hi: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "StaticScaler":
        lo = np.percentile(x, 0.5, axis=0)
        hi = np.percentile(x, 99.5, axis=0)
        lo = np.where(np.isfinite(lo), lo, 0.0)
        hi = np.where(np.isfinite(hi), hi, 0.0)
        xc = np.clip(x, lo, hi)
        mean = np.mean(xc, axis=0)
        std = np.std(xc, axis=0)
        std = np.where(std > 1e-8, std, 1.0)
        return cls(
            lo=lo.astype(np.float32),
            hi=hi.astype(np.float32),
            mean=mean.astype(np.float32),
            std=std.astype(np.float32),
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        xc = np.clip(x.astype(np.float32, copy=False), self.lo, self.hi)
        z = (xc - self.mean) / self.std
        return np.clip(z, -10.0, 10.0).astype(np.float32, copy=False)


def standardize_np_by_slices(preds: np.ndarray, slices: list[tuple[int, int]]) -> np.ndarray:
    """Cross-sectionally standardize predictions to mean 0, std 1 per date slice."""
    out = np.zeros_like(preds, dtype=np.float64)
    for s, e in slices:
        if e - s < 2:
            continue
        v = preds[s:e]
        m = np.isfinite(v)
        if np.sum(m) < 2:
            continue
        mu = float(np.mean(v[m]))
        sd = float(np.std(v[m]))
        if sd > 1e-12:
            out[s:e] = np.where(m, (v - mu) / sd, 0.0)
    return out
