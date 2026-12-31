"""Tests for exact discrete Wirtinger adjoint parity, Hutch++, and convex minimax OED."""
from __future__ import annotations

import numpy as np

from syncrom import (
    adjoint_hutchinson_heun,
    adjoint_hutchpp_heun,
    jvp_heun_on_tape,
    kron_eval_salient,
    posterior_covariance,
    solve_convex_minimax_oed,
)


def _setup_case():
    n = 3
    y_red = np.array(
        [
            [1.6 - 5.2j, -0.7 + 2.4j, -0.5 + 1.9j],
            [-0.7 + 2.4j, 1.5 - 4.9j, -0.6 + 2.1j],
            [-0.5 + 1.9j, -0.6 + 2.1j, 1.4 - 4.6j],
        ],
        dtype=complex,
    )
    dx_sal = np.array([0.08, 0.04, 0.06])
    d0 = np.array([0.10, -0.04, -0.06])
    eq0 = np.array([1.06, 1.03, 1.02])
    ed0 = np.array([0.02, -0.01, 0.01])
    pe0, vt0, id0, iq0 = kron_eval_salient(y_red, np.eye(n, dtype=complex), d0, eq0, ed0, dx_sal)
    y_post = y_red.copy()
    y_post[0, 1] *= 0.7
    y_post[1, 0] *= 0.7
    h_inert = np.array([4.5, 4.0, 5.0])
    p_q = np.array([[6.0, 0.35, 35.0, 0.45], [5.0, 0.30, 30.0, 0.40], [7.0, 0.40, 40.0, 0.50]])
    return {
        "n": n,
        "y_post": y_post,
        "mrec": np.eye(n, dtype=complex),
        "dx_sal": dx_sal,
        "d0": d0,
        "eq0": eq0,
        "ed0": ed0,
        "pm0": pe0,
        "vt0": vt0,
        "id0": id0,
        "iq0": iq0,
        "m_w": 2.0 * h_inert,
        "a": 1.0 / (2.0 * h_inert),
        "b": -np.array([1.5, 1.2, 1.6]) / (2.0 * h_inert),
        "cd": np.zeros((n, 2)),
        "kg": np.array([10.0, 8.0, 12.0]),
        "tg": np.array([2.0, 2.0, 2.0]),
        "p_q": p_q,
    }


def test_salient_jvp_vjp_dot_product_parity():
    c = _setup_case()
    rng = np.random.default_rng(3)
    _, _, gx, gk, gT, _, _, _, (tape, save_map, save_idx) = adjoint_hutchinson_heun(
        c["y_post"], c["mrec"], c["d0"], c["eq0"], c["ed0"], np.zeros(0),
        c["pm0"], c["vt0"], c["id0"], c["iq0"],
        c["a"], c["b"], c["cd"], c["kg"], c["tg"],
        c["p_q"], c["m_w"], R_p=4, seed=1, H=1.0,
        dt=0.01, save_every=2, t0=0.2, return_tape=True, dx_sal=c["dx_sal"],
    )
    # Reconstruct the exact same Rademacher probe Z_0 used inside adjoint_hutchinson_heun
    rng_z = np.random.default_rng(1)
    n_t = save_idx
    z = rng_z.choice([-1.0, 1.0], size=(n_t, 4, c["n"])) / np.sqrt(n_t * c["n"])
    z[0] = 0.0

    u_ax = rng.normal(size=(1, c["n"]))
    u_ak = rng.normal(size=(1, c["n"]))
    u_ta = rng.normal(size=(1, c["n"]))
    _, jvp_traj = jvp_heun_on_tape(
        tape, save_map, save_idx,
        c["eq0"], c["ed0"], np.zeros(0),
        c["a"], c["b"], c["cd"], c["kg"], c["tg"],
        c["p_q"], c["m_w"], u_ax, u_ak, u_ta,
        return_traj=True, dx_sal=c["dx_sal"],
    )
    # Check VJP-JVP directional parity on the first probe
    vjp_dot = float(np.sum(gx[0] * u_ax[0] + gk[0] * u_ak[0] + gT[0] * u_ta[0]))
    jvp_dot = float(np.sum(z[:, 0, :] * jvp_traj[:, 0, :]))
    rel_err = abs(vjp_dot - jvp_dot) / max(abs(vjp_dot), abs(jvp_dot), 1e-12)
    assert rel_err < 1e-11


def test_hutchpp_returns_positive_forecastability():
    c = _setup_case()
    rng = np.random.default_rng(5)
    p_list = [posterior_covariance(rng.normal(size=(30, 3)), sigma_obs=3e-3) for _ in range(c["n"])]
    total_var, info = adjoint_hutchpp_heun(
        c["y_post"], c["mrec"], c["d0"], c["eq0"], c["ed0"], np.zeros(0),
        c["pm0"], c["vt0"], c["id0"], c["iq0"],
        c["a"], c["b"], c["cd"], c["kg"], c["tg"],
        c["p_q"], p_list, c["m_w"], R_p=8, seed=2, H=1.0,
        dt=0.01, save_every=2, t0=0.2, dx_sal=c["dx_sal"],
    )
    assert total_var > 0.0
    assert np.isclose(total_var, info["total_var"])
    assert 0.0 <= info["low_rank_frac"] <= 1.0


def test_convex_minimax_oed_dual_bound_is_valid():
    rng = np.random.default_rng(11)
    n_gen, m_cand, n_eval = 2, 6, 4
    h_cand = [[(a := rng.normal(size=(5, 3))).T @ a for _ in range(n_gen)] for _ in range(m_cand)]
    m_eval = [[(b := rng.normal(size=(4, 3))).T @ b for _ in range(n_gen)] for _ in range(n_eval)]
    oed = solve_convex_minimax_oed(h_cand, m_eval, n_gen_r=n_gen, k_values=[2, 3], fw_iters=150)
    for k in (2, 3):
        entry = oed[k]
        assert entry["lb_rms_deg"] <= entry["rel_rms_deg"] + 1e-4
        assert entry["lb_rms_deg"] <= entry["exch_rms_deg"] + 1e-4
        assert len(entry["sel_exch"]) == k
        assert len(set(entry["sel_exch"])) == k
