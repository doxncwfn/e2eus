"""Unit & leakage tests for Phase 3 Dilated Causal TCN + Static Fusion."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from e2eus.tcn import (
    TCN_RECEPTIVE_FIELD,
    TCN_SEQ_COLS,
    TCN_SEQ_LEN,
    TCN_STATIC_COLS,
    CausalSequenceStore,
    DilatedCausalTCNFusion,
    cross_sectional_ic_loss,
)


def test_tcn_strict_causality() -> None:
    """Perturbing sequence inputs at timesteps > t must produce exact 0.0 change in output at <= t."""
    torch.manual_seed(0)
    assert TCN_RECEPTIVE_FIELD == 63 and TCN_RECEPTIVE_FIELD >= TCN_SEQ_LEN
    model = DilatedCausalTCNFusion(c_seq=8, c_static=39, hidden_dim=32, dropout=0.15)
    model.eval()

    x_seq = torch.randn(16, 8, 60)
    x_seq_pert = x_seq.clone()
    cutoff = 35
    x_seq_pert[:, :, cutoff + 1 :] += torch.randn_like(x_seq_pert[:, :, cutoff + 1 :]) * 100.0

    with torch.no_grad():
        h1 = model.encode_sequence_all_steps(x_seq)
        h2 = model.encode_sequence_all_steps(x_seq_pert)

    max_diff_past = float((h1[:, :, : cutoff + 1] - h2[:, :, : cutoff + 1]).abs().max().item())
    max_diff_future = float((h1[:, :, cutoff + 1 :] - h2[:, :, cutoff + 1 :]).abs().max().item())
    assert max_diff_past == 0.0, f"Future leaked into past TCN output: {max_diff_past}"
    assert max_diff_future > 1e-3, "Sanity check: future perturbation should change future outputs"

    # Also verify full forward with static head produces exact 0.0 diff when perturbing only t+1
    # for a sequence ending at t (shifted test)
    x_a = torch.randn(8, 8, 60)
    x_b = x_a.clone()
    x_b[:, :, 10:] += 50.0
    xs = torch.randn(8, 39)
    with torch.no_grad():
        z1 = model(x_a[:, :, :10], xs)
        z2 = model(x_b[:, :, :10], xs)
    assert float((z1 - z2).abs().max().item()) == 0.0


def test_sequence_store_prefix_invariance() -> None:
    """Truncating raw panel at t* and rebuilding CausalSequenceStore matches full panel bit-for-bit."""
    rng = np.random.default_rng(123)
    start = date(2004, 1, 2)
    dates = [start + timedelta(days=i) for i in range(120) if (start + timedelta(days=i)).weekday() < 5]
    rows = []
    for p in (101, 102, 103, 104):
        for dt in dates:
            r = {"permno": p, "dlycaldt": dt, "can_open": True}
            for c in TCN_SEQ_COLS:
                r[c] = float(rng.normal())
            rows.append(r)
    # Shuffle input order to test sorting robustness
    rng.shuffle(rows)
    df_full = pl.DataFrame(rows)
    t_star = dates[45]
    df_trunc = df_full.filter(pl.col("dlycaldt") <= t_star)

    store_full = CausalSequenceStore(df_full, seq_cols=TCN_SEQ_COLS, seq_len=60)
    store_trunc = CausalSequenceStore(df_trunc, seq_cols=TCN_SEQ_COLS, seq_len=60)

    idx_full = np.flatnonzero(store_full.dlycaldt <= np.datetime64(t_star))
    idx_trunc = np.arange(len(store_trunc))

    seq_full = store_full.gather_sequences(idx_full)
    seq_trunc = store_trunc.gather_sequences(idx_trunc)
    assert seq_full.shape == seq_trunc.shape
    np.testing.assert_array_equal(seq_full, seq_trunc)

    # Confirm left zero-padding works for very first day of each stock (pos == 0)
    first_idx = np.flatnonzero(store_full.pos_in_stock == 0)
    first_seq = store_full.gather_sequences(first_idx)
    assert np.all(first_seq[:, :, :-1] == 0.0)
    assert not np.all(first_seq[:, :, -1] == 0.0)


def test_tcn_excludes_has_shortint_and_ic_loss_decreases() -> None:
    assert "has_shortint" not in TCN_SEQ_COLS
    assert "has_shortint" not in TCN_STATIC_COLS
    assert len(set(TCN_SEQ_COLS) & set(TCN_STATIC_COLS)) == 0
    assert len(TCN_SEQ_COLS) + len(TCN_STATIC_COLS) == 47

    df_bad = pl.DataFrame({"permno": [1], "dlycaldt": [date(2005, 1, 3)], "has_shortint": [1.0]})
    with pytest.raises(ValueError, match="has_shortint"):
        CausalSequenceStore(df_bad, seq_cols=("has_shortint",))

    torch.manual_seed(42)
    model = DilatedCausalTCNFusion(c_seq=8, c_static=39, hidden_dim=32, dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    xs = torch.randn(100, 8, 60)
    xst = torch.randn(100, 39)
    y = 0.7 * xs[:, 0, -1] - 0.5 * xst[:, 0] + 0.1 * torch.randn(100)
    slices = [(0, 50), (50, 100)]

    loss_init = float(cross_sectional_ic_loss(model(xs, xst), y, slices).item())
    for _ in range(40):
        opt.zero_grad()
        loss = cross_sectional_ic_loss(model(xs, xst), y, slices)
        loss.backward()
        opt.step()
    loss_final = float(cross_sectional_ic_loss(model(xs, xst), y, slices).item())
    assert loss_final < loss_init - 0.3, f"Expected IC loss drop, got {loss_init:.4f} -> {loss_final:.4f}"
