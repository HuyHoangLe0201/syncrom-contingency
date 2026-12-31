"""Tests for quotient scale invariance, harmonic minimax rate, and weak-form identification."""
from __future__ import annotations

import numpy as np

from syncrom import (
    QuotientClosureModel,
    harmonic_minimax_rate,
    identify_swing_single,
    sim_qaxis_2s,
)


def test_harmonic_minimax_rate_exact():
    mu0, t_do0 = harmonic_minimax_rate(3.0, 12.0)
    assert np.isclose(t_do0, 4.8)
    assert np.isclose(mu0, 1.0 / 4.8)
    assert np.isclose(abs(1.0 / 3.0 - mu0), abs(1.0 / 12.0 - mu0))


def test_quotient_scaling_invariance_short_horizon():
    dt = 0.01
    t = np.arange(100) * dt
    d_vt = -0.05 * np.exp(-0.5 * t)
    d_id = 0.03 * np.sin(3.0 * t)
    y1 = sim_qaxis_2s(6.0, 0.30, 30.0, 0.4, dt, d_vt, d_id)
    y2 = sim_qaxis_2s(12.0, 0.60, 60.0, 0.4, dt, d_vt, d_id)
    rel = np.linalg.norm(y1 - y2) / np.linalg.norm(y1)
    assert rel < 0.05


def test_identify_swing_single_recovers_inertia_and_damping():
    dt = 0.01
    t = np.arange(400) * dt
    m_true, d_true = 8.0, 2.0
    pm0 = 0.5
    pe = pm0 + 0.25 * np.sin(2.5 * t) * np.exp(-0.2 * t)
    w = np.zeros_like(t)
    for k in range(len(t) - 1):
        a = (pm0 - pe[k] - d_true * w[k]) / m_true
        w_pred = w[k] + dt * a
        a2 = (pm0 - pe[k + 1] - d_true * w_pred) / m_true
        w[k + 1] = w[k] + 0.5 * dt * (a + a2)
    a_hat, b_hat = identify_swing_single(t, w, pe, pm0, t0=0.05, t1=3.95, widths=(0.4, 0.8), nsh=12)
    assert abs(a_hat - 1.0 / m_true) < 0.02
    assert abs(b_hat - (-d_true / m_true)) < 0.08


def test_quotient_closure_model_map_and_soft_map():
    dt = 0.01
    t = np.arange(250) * dt
    d_vt = -0.06 * np.exp(-0.7 * t)[:, None]
    d_id = 0.04 * np.cos(2.0 * t)[:, None]
    d_eq = sim_qaxis_2s(7.0, 0.35, 38.0, 0.45, dt, d_vt[:, 0], d_id[:, 0])[:, None]
    for mode in ("map", "soft_map", "unreg"):
        model = QuotientClosureModel(t_do_fixed=4.8, mode=mode).fit([(dt, d_vt, d_id, d_eq)])
        pred = model.predict(dt, d_vt[:, 0], d_id[:, 0], machine_idx=0)
        nrmse = np.linalg.norm(pred - d_eq[:, 0]) / np.linalg.norm(d_eq[:, 0])
        assert nrmse < 0.08
