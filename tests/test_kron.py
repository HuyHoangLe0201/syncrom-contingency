"""Tests for Kron reduction, salient-pole coupling, COI metrics, and topology gating."""
from __future__ import annotations

import numpy as np

from syncrom import (
    build_kron,
    coi_metrics,
    coi_ref,
    differential_topology_residual,
    event_max_error_rad,
    kron_eval,
    kron_eval_salient,
)


def _sample_network():
    rng = np.random.default_rng(12)
    n = 4
    y_red = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    y_red = y_red + 4.0 * np.eye(n)
    mrec = np.eye(n, dtype=complex)
    delta = rng.uniform(-0.4, 0.4, size=n)
    eq = rng.uniform(0.95, 1.15, size=n)
    ed = rng.uniform(-0.15, 0.15, size=n)
    return y_red, mrec, delta, eq, ed


def test_coi_ref_and_metrics_shift_invariance():
    m = np.array([6.0, 8.0, 10.0])
    d_true = np.array([[0.1, 0.2, 0.3], [0.2, 0.1, 0.4], [0.25, 0.15, 0.35]])
    d_shifted = d_true + 1.5
    assert np.allclose(coi_ref(d_true, m), coi_ref(d_shifted, m))
    metrics = coi_metrics(d_shifted, d_true, m)
    assert metrics["nrmse_pct"] < 1e-12
    assert event_max_error_rad(d_shifted, d_true, m) < 1e-12


def test_salient_kron_reduces_to_isotropic_and_matches_reluctance_torque():
    y_red, mrec, delta, eq, ed = _sample_network()
    pe_i, vt_i, id_i, iq_i = kron_eval(y_red, mrec, delta, eq, ed)
    pe_s0, vt_s0, id_s0, iq_s0 = kron_eval_salient(y_red, mrec, delta, eq, ed, np.zeros(4))
    assert np.allclose(pe_i, pe_s0)
    assert np.allclose(vt_i, vt_s0)
    assert np.allclose(id_i, id_s0)
    assert np.allclose(iq_i, iq_s0)

    dx = np.array([0.09, 0.04, 0.07, 0.05])
    pe_s, _, id_s, iq_s = kron_eval_salient(y_red, mrec, delta, eq, ed, dx)
    assert np.allclose(pe_s, ed * id_s + eq * iq_s + dx * id_s * iq_s)


def test_differential_topology_gate_detects_wrong_post_fault_admittance():
    n = 3
    y_pre = np.array(
        [[1.0 - 6.0j, -0.5 + 3.0j, -0.5 + 3.0j],
         [-0.5 + 3.0j, 1.0 - 6.0j, -0.5 + 3.0j],
         [-0.5 + 3.0j, -0.5 + 3.0j, 1.0 - 6.0j]],
        dtype=complex,
    )
    y_post_true = y_pre.copy()
    y_post_true[0, 1] = y_post_true[1, 0] = 0.0
    y_post_true[0, 0] += -0.5 + 3.0j
    y_post_true[1, 1] += -0.5 + 3.0j
    xd = np.array([0.2, 0.25, 0.22])
    vm, va = np.ones(n), np.zeros(n)
    pd, qd = np.zeros(n), np.zeros(n)
    gb = np.array([0, 1, 2])
    delta = np.array([0.15, -0.05, -0.10])
    eq = np.array([1.08, 1.04, 1.02])
    ed = np.zeros(n)

    def _term(y_mat):
        yr, mr = build_kron(y_mat, vm, va, pd, qd, gb, xd)
        _, _, id_v, iq_v = kron_eval(yr, mr, delta, eq, ed)
        vd = ed - xd * (-iq_v)  # vd = Ed + Xd' * Iq
        vq = eq - xd * id_v
        return vd, vq, id_v, iq_v

    vd0, vq0, id0, iq0 = _term(y_pre)
    vd1, vq1, id1, iq1 = _term(y_post_true)
    ev = {
        "n_gen": n,
        "Vm": vm,
        "Va": va,
        "Pd": pd,
        "Qd": qd,
        "gb": gb,
        "delta": np.array([delta, delta]),
        "vd": np.array([vd0, vd1]),
        "vq": np.array([vq0, vq1]),
        "Id": np.array([id0, id1]),
        "Iq": np.array([iq0, iq1]),
    }
    _, l2_true, _, _ = differential_topology_residual(ev, y_pre, y_post_true, xd, sigma_v=0.0, i_pre=0, i_post=1)
    _, l2_wrong, _, _ = differential_topology_residual(ev, y_pre, y_pre, xd, sigma_v=0.0, i_pre=0, i_post=1)
    assert l2_true < 1e-10
    assert l2_wrong > 1e-2
