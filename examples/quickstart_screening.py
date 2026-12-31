"""Self-contained synthetic 3-machine demonstration of the syncrom library."""
from __future__ import annotations

import numpy as np

from syncrom import (
    QuotientClosureModel,
    adaptive_conformal_inference,
    adjoint_hutchpp_heun,
    coi_metrics,
    harmonic_minimax_rate,
    kron_eval_salient,
    posterior_covariance,
    rollout_batch,
    sim_qaxis_2s,
    solve_convex_minimax_oed,
    zero_shot_transfer,
)


def make_synthetic_grid() -> dict:
    """Build a well-conditioned 3-machine network with nonzero d/q transient saliency."""
    n = 3
    y_red = np.array(
        [
            [1.6 - 5.2j, -0.7 + 2.4j, -0.5 + 1.9j],
            [-0.7 + 2.4j, 1.5 - 4.9j, -0.6 + 2.1j],
            [-0.5 + 1.9j, -0.6 + 2.1j, 1.4 - 4.6j],
        ],
        dtype=complex,
    )
    dx_sal = np.array([0.08, 0.05, 0.06])
    d0 = np.array([0.12, -0.05, -0.07])
    eq0 = np.array([1.08, 1.04, 1.02])
    ed0 = np.array([0.02, -0.01, 0.01])
    pe0, vt0, id0, iq0 = kron_eval_salient(y_red, np.eye(n, dtype=complex), d0, eq0, ed0, dx_sal)
    h_inert = np.array([4.5, 3.8, 5.2])
    return {
        "n": n,
        "Yred": y_red,
        "Mrec_g": np.eye(n, dtype=complex),
        "dx_sal": dx_sal,
        "d0": d0,
        "Eq0": eq0,
        "Ed0": ed0,
        "Pm0": pe0,
        "Vt0": vt0,
        "Id0": id0,
        "Iq0": iq0,
        "M": 2.0 * h_inert,
        "a": 1.0 / (2.0 * h_inert),
        "b": -np.array([1.5, 1.2, 1.8]) / (2.0 * h_inert),
        "Cd": np.zeros((n, 2)),
        "Kg": np.array([10.0, 8.0, 12.0]),
        "Tg": np.array([2.0, 2.0, 2.0]),
    }


def main() -> None:
    rng = np.random.default_rng(7)
    grid = make_synthetic_grid()
    n = grid["n"]
    dt = 0.01

    # 1. Minimax harmonic decay rate on [3, 12] s
    mu0, t_do0 = harmonic_minimax_rate(3.0, 12.0)
    print(f"1. Minimax harmonic rate: mu0={mu0:.4f} s^-1 (T'_do,0={t_do0:.2f} s)")

    # 2. Fit canonical quotient q-axis MAP closure from synthetic disturbance traces
    n_steps = 300
    t_grid = np.arange(n_steps) * dt
    d_vt = -0.08 * np.exp(-0.8 * t_grid)[:, None] * np.array([1.0, 0.7, 0.5])[None, :]
    d_id = 0.05 * np.sin(2.5 * t_grid)[:, None] * np.array([1.0, 0.8, 0.6])[None, :]
    true_params = np.array([[8.5, 0.42, 42.0, 0.45], [5.2, 0.31, 35.0, 0.38], [10.1, 0.50, 50.0, 0.60]])
    d_eq = np.column_stack([
        sim_qaxis_2s(*true_params[i], dt, d_vt[:, i], d_id[:, i]) + rng.normal(0.0, 1e-3, n_steps)
        for i in range(n)
    ])
    model = QuotientClosureModel(t_do_fixed=t_do0, mode="map", sigma_obs=3e-3, sigma_log_prior=0.7)
    model.fit([(dt, d_vt, d_id, d_eq)])
    assert model.params_ is not None
    print(f"2. Fitted quotient MAP shape: {model.params_.shape}")

    # 3. Salient-pole Heun rollout under a synthetic line-trip admittance shift
    y_post = grid["Yred"].copy()
    y_post[0, 1] *= 0.65
    y_post[1, 0] *= 0.65
    _, d_true_b = rollout_batch(
        y_post, grid["Mrec_g"], grid["d0"], grid["Eq0"], grid["Ed0"], np.zeros(0),
        grid["Pm0"], grid["Vt0"], grid["Id0"], grid["Iq0"],
        grid["a"][None, :], grid["b"][None, :], grid["Cd"], grid["Kg"], grid["Tg"],
        "2state", np.zeros((n, 2)), true_params[None, :, :], H=2.0, dt=dt, save_every=2, t0=0.2,
        dx_sal=grid["dx_sal"],
    )
    _, d_pred_b = rollout_batch(
        y_post, grid["Mrec_g"], grid["d0"], grid["Eq0"], grid["Ed0"], np.zeros(0),
        grid["Pm0"], grid["Vt0"], grid["Id0"], grid["Iq0"],
        grid["a"][None, :], grid["b"][None, :], grid["Cd"], grid["Kg"], grid["Tg"],
        "2state", np.zeros((n, 2)), model.params_[None, :, :], H=2.0, dt=dt, save_every=2, t0=0.2,
        dx_sal=grid["dx_sal"],
    )
    metrics = coi_metrics(d_pred_b[:, 0, :], d_true_b[:, 0, :], grid["M"])
    print(f"3. Salient-pole rollout NRMSE: {metrics['nrmse_pct']:.3f}% | peak: {metrics['max_deg']:.3f} deg")

    # 4. Exact discrete adjoint + deflated Hutch++ posterior forecastability
    p_post = [posterior_covariance(rng.normal(size=(40, 3)), sigma_obs=3e-3) for _ in range(n)]
    total_var, info = adjoint_hutchpp_heun(
        y_post, grid["Mrec_g"], grid["d0"], grid["Eq0"], grid["Ed0"], np.zeros(0),
        grid["Pm0"], grid["Vt0"], grid["Id0"], grid["Iq0"],
        grid["a"], grid["b"], grid["Cd"], grid["Kg"], grid["Tg"],
        model.params_, p_post, grid["M"], R_p=8, seed=0, H=2.0,
        dt=dt, save_every=2, t0=0.2, dx_sal=grid["dx_sal"],
    )
    gamma_deg = float(np.degrees(np.sqrt(total_var)))
    print(
        f"4. Adjoint Hutch++ gamma_post: {gamma_deg:.4f} deg "
        f"(low-rank energy share: {info['low_rank_frac'] * 100.0:.1f}%)"
    )

    # 5. Convex minimax OED with certified Frank-Wolfe dual lower bound
    h_cand = [[(a := rng.normal(size=(6, 3))).T @ a for _ in range(n)] for _ in range(6)]
    m_eval = [[(b := rng.normal(size=(4, 3))).T @ b for _ in range(n)] for _ in range(4)]
    oed = solve_convex_minimax_oed(h_cand, m_eval, n_gen_r=n, k_values=[2, 3], fw_iters=120)
    print(f"5. Convex OED k=2 selected={oed[2]['sel_exch']} | dual gap={oed[2]['gap_exch_pct']:.2f}%")

    # 6. Zero-shot conformal transfer + online ACI
    s_src = rng.uniform(0.2, 1.0, size=40)
    s_tgt = 2.5 * rng.uniform(0.2, 1.0, size=30)
    err_src = rng.uniform(0.1, 1.2, size=40) * s_src
    err_tgt = rng.uniform(0.1, 1.2, size=30) * s_tgt
    tr = zero_shot_transfer(err_src, s_src, err_tgt, s_tgt, alpha=0.10)
    aci = adaptive_conformal_inference(err_tgt / s_tgt, err_src / s_src, alpha=0.10, gamma_aci=0.05)
    print(f"6. Zero-shot conformal cov={tr['coverage_pct']:.1f}% | online ACI cov={aci['coverage_pct']:.1f}%")


if __name__ == "__main__":
    main()
