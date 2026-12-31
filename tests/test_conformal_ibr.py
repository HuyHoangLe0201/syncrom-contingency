"""Tests for conformal transfer, scale invariance, online ACI, and IBR fault primitives."""
from __future__ import annotations

import numpy as np

from syncrom import (
    adaptive_conformal_inference,
    conformal_quantile,
    fault_envelope,
    frt_forward,
    identify_frt,
    reconstruct_emf,
    split_conformal_stats,
    universal_fault_current,
    weighted_conformal_transfer,
    zero_shot_transfer,
)


def test_conformal_quantile_and_scale_invariance():
    rng = np.random.default_rng(0)
    s_src = rng.uniform(0.3, 1.5, size=50)
    s_tgt = 3.0 * rng.uniform(0.3, 1.5, size=40)
    e_src = rng.uniform(0.1, 1.0, size=50) * s_src
    e_tgt = rng.uniform(0.1, 1.0, size=40) * s_tgt

    r1 = zero_shot_transfer(e_src, s_src, e_tgt, s_tgt, alpha=0.10)
    r2 = zero_shot_transfer(e_src, 7.5 * s_src, e_tgt, 7.5 * s_tgt, alpha=0.10)
    assert np.isclose(r1["coverage_pct"], r2["coverage_pct"])
    assert np.isclose(r1["median_width"], r2["median_width"])
    assert r1["coverage_pct"] >= 80.0
    assert conformal_quantile(np.array([1.0, 2.0]), alpha=0.10) == float("inf")


def test_split_weighted_and_aci_conformal():
    rng = np.random.default_rng(9)
    scores = rng.uniform(0.0, 1.0, size=60)
    stats = split_conformal_stats(scores, alpha=0.10, n_splits=30, seed=1)
    assert 80.0 <= stats["split_cov_mean_pct"] <= 100.0

    x_src = rng.normal(0.0, 1.0, size=(40, 2))
    x_tgt = rng.normal(0.4, 1.0, size=(20, 2))
    q_w, ess_ratio, med_w = weighted_conformal_transfer(scores[:40], x_src, x_tgt, alpha=0.10)
    assert q_w.shape == (20,)
    assert 0.0 < ess_ratio <= 1.0
    assert med_w > 0.0

    aci = adaptive_conformal_inference(scores[20:], scores[:20], alpha=0.10, gamma_aci=0.05)
    assert 75.0 <= aci["coverage_pct"] <= 100.0


def test_ibr_gfl_frt_and_gfm_reactive_priority_limiter():
    v_set = np.array([0.85, 0.70, 0.55, 0.40])
    iq_set = 20.0 * (1.0 - v_set - 0.02)
    kqv, db = identify_frt(v_set, iq_set, Vref0=1.0)
    assert abs(kqv - 20.0) < 1e-9
    assert abs(db - 0.02) < 1e-9

    t = np.linspace(0.0, 0.2, 201)
    v_wave = np.where((t >= 0.02) & (t <= 0.12), 0.4, 1.0)
    iq_clip = frt_forward(v_wave, t, Kqv=20.0, deadband=0.02, Vref0=1.0, Trv=0.02, Iqmax=2.0)
    assert np.max(np.abs(iq_clip)) <= 2.0 + 1e-12

    e_emf = reconstruct_emf(0.35, 0.0, 0.0, -1.2, xf=0.20, ra=0.0)
    v_term = 0.35 + 0.0j
    i_lim = universal_fault_current(e_emf, v_term, xf=0.20, Imax=1.2, reactive_priority=True)
    assert np.isclose(abs(i_lim), 1.2)
    assert fault_envelope(v_term, xf=0.20, Imax=1.2, Emax=1.3)[1] == 1.2
