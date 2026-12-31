#!/usr/bin/env python3
"""Upgraded Forecastability, Exact Discrete Adjoint Benchmark, and Convex Minimax OED.

Upgrades over initial Option A:
  1. Adjoint Verification & Scaling Benchmark (Prop. 2):
     - Exact reverse-mode discrete Wirtinger adjoint vs. FD on IEEE 39 (line_trip + bus_fault) & NPCC.
     - Vectorized Hutchinson Rademacher trace estimator (R in {4, 8, 16}) accuracy & speedup vs. FD.
  2. Coupled Full-Network Total Posterior Forecastability gamma_{c,post} (Theorem 2 Upgrade):
     - Exact posterior covariance P_i = sigma_obs^2 (J_{y,i}^T J_{y,i} + Lambda_phi)^-1
       eliminating false zero risk on unexcited generators.
     - Evaluated on ALL 109 IEEE 39 held-out events (plus joint swing/quotient/mu decomposition)
       and ALL expanded NPCC held-out events (clean + 5-seed noisy average on IEEE 39).
  3. Convex Minimax Relaxation + Combinatorial Optimality Certificates (Prop. 3):
     - Frank-Wolfe dual lower bound LB <= Phi_rel^* <= Phi_comb^* over capped simplex P_k.
     - Greedy + 1-swap Fedorov Exchange vs. D-optimal vs. Random, evaluated with multi-seed
       noisy PMU rollouts on ALL held-out evaluation contingencies for BOTH IEEE 39 and NPCC!
  4. Retains NPCC M12 per-direction noise gains on all 3 canonical folds.

Saves:
  repro/results_forecastability.json
  repro/cache_forecastability.npz  (for fig4.pdf & run_conformal.py)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_rom import (
    _mod_blocks,
    add_pmu_noise,
    adjoint_grad_heun,
    adjoint_hutchinson_heun,
    adjoint_hutchpp_heun,
    build_kron,
    coi_metrics,
    coi_ref,
    fit_pe_droop,
    fit_pm_governor,
    identify_device_weak,
    identify_qaxis_quotient,
    identify_qaxis_quotient_map,
    identify_qaxis_raw,
    prep_closure_blocks,
    rollout_batch,
    sim_qaxis_2s,
)
from run_synchronous_suite import (
    gtR_of_npcc,
    make_ieee39_equilib,
    make_npcc_equilib,
    rollout_ieee39_event,
)

SIG_OBS_MAP = 3e-3
SIG_PRIOR_LOG = 0.7
LAM_PRIOR = (SIG_OBS_MAP / SIG_PRIOR_LOG) ** 2  # exact MAP prior precision in log-quotient space


def jac_y_3param(blocks: list, P_quo: np.ndarray, Tdo_fixed: float = 6.0, h: float = 2e-3) -> list[np.ndarray]:
    """Per-machine identification Jacobian Jy wrt log(alpha_x, alpha_k, Ta)."""
    n = P_quo.shape[0]
    J_list = []
    for i in range(n):
        lx = np.log([P_quo[i, 1] / Tdo_fixed, P_quo[i, 2] / Tdo_fixed, P_quo[i, 3]])

        def y3(r):
            e = np.exp(r)
            return np.concatenate([
                sim_qaxis_2s(Tdo_fixed, e[0] * Tdo_fixed, e[1] * Tdo_fixed, e[2], dt, dVt[:, i], dId[:, i])
                for dt, dVt, dId, _ in blocks
            ])

        Ji = np.column_stack([(y3(lx + h * np.eye(3)[j]) - y3(lx - h * np.eye(3)[j])) / (2.0 * h) for j in range(3)])
        J_list.append(Ji)
    return J_list


def jac_y_4param(blocks: list, P_raw: np.ndarray, h: float = 2e-3) -> list[np.ndarray]:
    """Per-machine identification Jacobian Jy wrt log(T'do, dXd, Ka, Ta)."""
    n = P_raw.shape[0]
    J_list = []
    for i in range(n):
        lx = np.log(P_raw[i])

        def y4(r):
            e = np.exp(r)
            return np.concatenate([
                sim_qaxis_2s(e[0], e[1], e[2], e[3], dt, dVt[:, i], dId[:, i])
                for dt, dVt, dId, _ in blocks
            ])

        Ji = np.column_stack([(y4(lx + h * np.eye(4)[j]) - y4(lx - h * np.eye(4)[j])) / (2.0 * h) for j in range(4)])
        J_list.append(Ji)
    return J_list


def gamma_from_jacs(JF_list: list[np.ndarray], Jy_list: list[np.ndarray], lam: float = 1e-4) -> dict:
    """Compute regularized aligned gain gamma_c = ||JF G_lam||_2, RMS gain ||JF G_lam||_F,
    exact unregularized ||JF Jy+||_2, naive ||JF||_2/s_min, and FIM condition number."""
    n = len(JF_list)
    g2_list, gf_list, naive_list, cond_list, gk_all = [], [], [], [], []
    for i in range(n):
        JF, Jy = JF_list[i], Jy_list[i]
        H = Jy.T @ Jy + lam * np.eye(Jy.shape[1])
        G = np.linalg.solve(H, Jy.T)
        JG = JF @ G
        g2_list.append(float(np.linalg.norm(JG, 2)))
        gf_list.append(float(np.linalg.norm(JG, "fro")))
        _, sy, Vt = np.linalg.svd(Jy, full_matrices=False)
        sF = np.array([np.linalg.norm(JF @ Vt[k], 2) for k in range(len(sy))])
        gk_all.append(sF / np.maximum(sy, 1e-30))
        naive_list.append(float(np.linalg.norm(JF, 2) / max(sy[-1], 1e-30)))
        cond_list.append(float((sy[0] / max(sy[-1], 1e-30)) ** 2))
    return {
        "gamma_2_deg": float(np.degrees(np.max(g2_list))),
        "gamma_F_deg": float(np.degrees(np.sqrt(np.sum(np.square(gf_list))))),
        "gamma_med_deg": float(np.degrees(np.median(g2_list))),
        "naive_med_deg": float(np.degrees(np.median(naive_list))),
        "fim_cond_med": float(np.median(cond_list)),
        "gk_med": np.median(np.array(gk_all), axis=0),
    }


def solve_convex_minimax_oed(
    H_cand: list[list[np.ndarray]],
    M_eval: list[list[np.ndarray]],
    n_gen_r: int,
    k_values: list[int],
    lam_prior: float = LAM_PRIOR,
    fw_iters: int = 300,
) -> dict:
    """Solve convex minimax posterior OED relaxation via Frank-Wolfe + Greedy + 1-swap Fedorov."""
    m_cand = len(H_cand)
    n_eval = len(M_eval)

    def eval_risk_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        P_list = [
            np.linalg.inv(sum(w[e] * H_cand[e][i] for e in range(m_cand)) + lam_prior * np.eye(3))
            for i in range(n_gen_r)
        ]
        risks = np.zeros(n_eval)
        for c in range(n_eval):
            risks[c] = sum(float(np.trace(M_eval[c][i] @ P_list[i])) for i in range(n_gen_r))
        c_max = int(np.argmax(risks))
        grad = np.zeros(m_cand)
        for i in range(n_gen_r):
            A = P_list[i] @ M_eval[c_max][i] @ P_list[i]
            for e in range(m_cand):
                grad[e] -= float(np.sum(A * H_cand[e][i]))
        return float(risks[c_max]), grad

    def eval_dopt(sel: list[int]) -> float:
        return sum(
            float(np.linalg.slogdet(sum(H_cand[e][i] for e in sel) + lam_prior * np.eye(3))[1])
            for i in range(n_gen_r)
        )

    out = {}
    for k in k_values:
        # 1) Convex relaxation via Frank-Wolfe -> certified dual lower bound LB <= Phi_rel^* <= Phi_comb^*
        w = np.full(m_cand, k / m_cand)
        best_lb = -1e18
        best_val = eval_risk_and_grad(w)[0]
        for it in range(1, fw_iters + 1):
            val, g = eval_risk_and_grad(w)
            idx_k = np.argsort(g)[:k]
            u = np.zeros(m_cand)
            u[idx_k] = 1.0
            lb = val + float(np.dot(g, u - w))
            if lb > best_lb:
                best_lb = lb
            if val < best_val:
                best_val = val
            step = 2.0 / (it + 2.0)
            w = (1.0 - step) * w + step * u

        # 2) Greedy selection
        sel_g: list[int] = []
        for _ in range(k):
            rem = [e for e in range(m_cand) if e not in sel_g]
            best_e = min(rem, key=lambda e: eval_risk_and_grad(np.eye(m_cand)[sel_g + [e]].sum(axis=0))[0])
            sel_g.append(best_e)
        val_g = eval_risk_and_grad(np.eye(m_cand)[sel_g].sum(axis=0))[0]

        # 3) 1-swap Fedorov exchange refinement
        sel_ex = list(sel_g)
        val_ex = val_g
        improved = True
        while improved:
            improved = False
            for pos in range(k):
                for cand in range(m_cand):
                    if cand in sel_ex:
                        continue
                    trial = list(sel_ex)
                    trial[pos] = cand
                    vt = eval_risk_and_grad(np.eye(m_cand)[trial].sum(axis=0))[0]
                    if vt < val_ex - 1e-10:
                        val_ex = vt
                        sel_ex = trial
                        improved = True

        # 4) D-optimal greedy
        sel_d: list[int] = []
        for _ in range(k):
            rem = [e for e in range(m_cand) if e not in sel_d]
            sel_d.append(max(rem, key=lambda e: eval_dopt(sel_d + [e])))
        val_d = eval_risk_and_grad(np.eye(m_cand)[sel_d].sum(axis=0))[0]

        lb_s = float(np.sqrt(max(best_lb, 1e-18)))
        gap_g = 100.0 * (np.sqrt(val_g) - lb_s) / lb_s
        gap_ex = 100.0 * (np.sqrt(val_ex) - lb_s) / lb_s
        out[k] = {
            "sel_greedy": sel_g,
            "sel_exch": sel_ex,
            "sel_dopt": sel_d,
            "lb_rms_deg": round(float(np.degrees(lb_s) * SIG_OBS_MAP), 4),
            "rel_rms_deg": round(float(np.degrees(np.sqrt(best_val)) * SIG_OBS_MAP), 4),
            "greedy_rms_deg": round(float(np.degrees(np.sqrt(val_g)) * SIG_OBS_MAP), 4),
            "exch_rms_deg": round(float(np.degrees(np.sqrt(val_ex)) * SIG_OBS_MAP), 4),
            "dopt_rms_deg": round(float(np.degrees(np.sqrt(val_d)) * SIG_OBS_MAP), 4),
            "gap_greedy_pct": round(float(gap_g), 2),
            "gap_exch_pct": round(float(gap_ex), 2),
        }
    return out


def build_npcc_fault_kron(ev: dict) -> tuple[np.ndarray, np.ndarray]:
    Yf = ev["Ypost"].copy()
    fb = int(ev["fault_bus_idx"])
    Yf[fb, fb] += 1.0 / (1j * float(ev["fault_xf"]))
    gb = np.concatenate([ev["gbR"], ev["gbC"]])
    xp = np.concatenate([ev["R"]["xd1"], ev["C"]["xd1"]])
    return build_kron(Yf, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], gb, xp)


def main() -> None:
    t0 = time.time()
    d39 = pickle.load(open(os.path.join(SCRIPT_DIR, "cache_ieee39.pkl"), "rb"))
    dn = pickle.load(open(os.path.join(SCRIPT_DIR, "cache_npcc.pkl"), "rb"))
    ev39 = d39["events"]
    evn = dn["events"]
    ev39_map = {e["id"]: e for e in ev39}
    evn_map = {e["id"]: e for e in evn}

    # --- Setup IEEE 39 MAP-regularized quotient ---
    train39_ids = ["L_16_17", "L_26_29"]
    train39 = [ev39_map[k] for k in train39_ids]
    test39 = [e for e in ev39 if e["id"] not in set(train39_ids)]
    eq39 = {e["id"]: make_ieee39_equilib(e, use_recon_eq=False) for e in ev39}
    Pm0_tr39 = [eq39[e["id"]]["Pm0"] for e in train39]
    n39 = ev39[0]["n_gen"]

    dev39_cl = identify_device_weak(train39, use_recon_eq=False)
    bl39_cl = prep_closure_blocks(train39, use_recon_eq=False)
    pq39_cl = identify_qaxis_quotient_map(bl39_cl, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG)
    kg39_cl, tg39_cl = fit_pm_governor(train39, Pm0_tr39)

    # Pre-fit 5 noisy Monte Carlo models for expected noisy rollout error
    noisy_models_39 = []
    for s in range(5):
        tr_ns = [add_pmu_noise(e, 1e-3, seed=100 * s + k) for k, e in enumerate(train39)]
        dv_s = identify_device_weak(tr_ns, use_recon_eq=True)
        pq_s = identify_qaxis_quotient_map(prep_closure_blocks(tr_ns, use_recon_eq=True), 6.0, SIG_OBS_MAP, SIG_PRIOR_LOG)
        noisy_models_39.append((dv_s, pq_s))

    Jy39_q = jac_y_3param(bl39_cl, pq39_cl, Tdo_fixed=6.0)
    P39_post = [(SIG_OBS_MAP ** 2) * np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy39_q]

    # Weak-form swing Jacobians for joint coupled sensitivity decomposition
    Jy39_sw = []
    for i in range(n39):
        rows = []
        for ev in train39:
            m = ev["t"] >= 1.0
            tt = ev["t"][m] - 1.0
            A_b, _ = _mod_blocks(tt, ev["omega"][m, i], [float(ev["Pe"][0, i]) - ev["Pe"][m, i], ev["omega"][m, i]],
                                 widths=(0.12, 0.22, 0.35), nsh=14, t0=0.02, t1=0.85)
            rows.append(A_b)
        Jy39_sw.append(np.vstack(rows))
    Q39_sw = [np.linalg.inv(J.T @ J + 1e-4 * np.eye(2)) for J in Jy39_sw]

    # ======================================================================
    # 1) Adjoint Verification & Vectorized Hutchinson Scaling Benchmark
    # ======================================================================
    print("=== 1) Exact Discrete Adjoint Verification & Hutchinson Benchmark ===", flush=True)
    adj_bench = {}
    # IEEE 39 line_trip + bus_fault exact gradient parity
    for ev_id in ("L_3_4", "F_10_xf10_d60"):
        ev_chk = ev39_map[ev_id]
        eq_chk = eq39[ev_id]
        fd_dur = float(ev_chk["fault_dur"]) if ev_chk["kind"] == "bus_fault" else 0.0
        gx, gk, gT, _, _ = adjoint_grad_heun(
            eq_chk["Yred_post"], eq_chk["Mrec_post"], eq_chk["d0"], eq_chk["Eq0"], eq_chk["Ed0"], None,
            eq_chk["Pm0"], eq_chk["Vt0"], eq_chk["Id0"], eq_chk["Iq0"],
            1.0 / ev_chk["M"], dev39_cl["b"], dev39_cl["Cd"], kg39_cl, tg39_cl, pq39_cl, ev_chk["M"],
            m_star=0, t_star_step=500, H=4.0, dt=3e-3,
            Yred_fault=eq_chk.get("Yred_fault"), Mrec_fault=eq_chk.get("Mrec_fault"), fault_dur=fd_dur,
        )
        h_fd = 1e-5
        Pb = np.tile(pq39_cl[None], (n39 * 6, 1, 1))
        for i in range(n39):
            lx = np.log([pq39_cl[i, 1] / 6.0, pq39_cl[i, 2] / 6.0, pq39_cl[i, 3]])
            for j in range(3):
                lp = lx.copy(); lm = lx.copy(); lp[j] += h_fd; lm[j] -= h_fd
                ep, em = np.exp(lp), np.exp(lm)
                Pb[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
                Pb[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
        # Match step count exactly: save_every=10 -> index depends on fault step
        rt_fd, rd_b = rollout_batch(
            eq_chk["Yred_post"], eq_chk["Mrec_post"], eq_chk["d0"], eq_chk["Eq0"], eq_chk["Ed0"], None,
            eq_chk["Pm0"], eq_chk["Vt0"], eq_chk["Id0"], eq_chk["Iq0"],
            1.0 / ev_chk["M"], dev39_cl["b"], dev39_cl["Cd"], kg39_cl, tg39_cl,
            mode="2state", P_batch=Pb, H=4.0, dt=3e-3, save_every=10, t0=1.0,
            Yred_fault=eq_chk.get("Yred_fault"), Mrec_fault=eq_chk.get("Mrec_fault"), fault_dur=fd_dur,
        )
        idx_t = 51 if fd_dur > 0 else 50
        cb = coi_ref(rd_b, ev_chk["M"])[idx_t]
        fd_x = np.array([(cb[i * 6 + 0, 0] - cb[i * 6 + 1, 0]) / (2.0 * h_fd) for i in range(n39)])
        fd_k = np.array([(cb[i * 6 + 2, 0] - cb[i * 6 + 3, 0]) / (2.0 * h_fd) for i in range(n39)])
        fd_T = np.array([(cb[i * 6 + 4, 0] - cb[i * 6 + 5, 0]) / (2.0 * h_fd) for i in range(n39)])
        adj_bench[f"ieee39_{ev_id}_exact_rel_err"] = {
            "alpha_x": float(f"{np.linalg.norm(gx - fd_x) / np.linalg.norm(fd_x):.2e}"),
            "alpha_k": float(f"{np.linalg.norm(gk - fd_k) / np.linalg.norm(fd_k):.2e}"),
            "Ta": float(f"{np.linalg.norm(gT - fd_T) / np.linalg.norm(fd_T):.2e}"),
        }
        print(f"  IEEE39 {ev_id} exact rel err: {adj_bench[f'ieee39_{ev_id}_exact_rel_err']}", flush=True)

    # NPCC Hutchinson R={4,8,16} vs exact batched FD
    tr_n_ids = ["L_1_2", "L_5_6"]
    tr_n = [evn_map[k] for k in tr_n_ids]
    te_n = [e for e in evn if e["id"] not in set(tr_n_ids)]
    eq_n = {e["id"]: make_npcc_equilib(e, use_recon_eq=False) for e in evn}
    gt_rn = [gtR_of_npcc(e) for e in tr_n]
    dv_n_cl = identify_device_weak(gt_rn, use_recon_eq=False)
    bl_n_cl = prep_closure_blocks(gt_rn, use_recon_eq=False)
    pq_n_cl = identify_qaxis_quotient_map(bl_n_cl, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG)
    kg_n_cl, tg_n_cl = fit_pm_governor(tr_n, [eq_n[e["id"]]["Pm0"] for e in tr_n])
    Jy_n_q = jac_y_3param(bl_n_cl, pq_n_cl, Tdo_fixed=6.0)
    Pn_post = [(SIG_OBS_MAP ** 2) * np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy_n_q]
    nR_n = eq_n["L_2_33"]["nR"]

    ev_bn = evn_map["L_2_33"]
    eq_bn = eq_n["L_2_33"]
    h_fd = 2e-3
    Pbn = np.tile(pq_n_cl[None], (nR_n * 6, 1, 1))
    for i in range(nR_n):
        lx = np.log([pq_n_cl[i, 1] / 6.0, pq_n_cl[i, 2] / 6.0, pq_n_cl[i, 3]])
        for j in range(3):
            lp = lx.copy(); lm = lx.copy(); lp[j] += h_fd; lm[j] -= h_fd
            ep, em = np.exp(lp), np.exp(lm)
            Pbn[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
            Pbn[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
    t_s = time.perf_counter()
    rt_bn, rd_bn = rollout_batch(
        eq_bn["Yred_post"], eq_bn["Mrec_post"], eq_bn["d0"], eq_bn["EqR0"], eq_bn["EdR0"], eq_bn["Emag"],
        eq_bn["Pm0"], eq_bn["Vt0R"], eq_bn["Id0R"], eq_bn["Iq0R"],
        1.0 / eq_bn["M"], np.concatenate([dv_n_cl["b"], eq_bn["bC"]]),
        dv_n_cl["Cd"], kg_n_cl, tg_n_cl, mode="2state", P_batch=Pbn, H=4.0, dt=2e-3, save_every=10,
    )
    t_fd_npcc = (time.perf_counter() - t_s) * 1000.0
    cb_bn = coi_ref(rd_bn, eq_bn["M"])
    T_bn, _, n_all_n = cb_bn.shape
    exact_v = 0.0
    for i in range(nR_n):
        cols = []
        for j in range(3):
            dc = (cb_bn[:, i * 6 + 2 * j, :] - cb_bn[:, i * 6 + 2 * j + 1, :]) / (2.0 * h_fd)
            dc[0, :] = 0.0
            cols.append(dc.ravel())
        Ji = np.column_stack(cols)
        exact_v += float(np.trace(Ji.T @ Ji @ Pn_post[i])) / float(T_bn * n_all_n)
    exact_gam_npcc = float(np.degrees(np.sqrt(exact_v)))
    npcc_hutch = {"exact_fd_gamma_post_deg": round(exact_gam_npcc, 5), "fd_ms": round(t_fd_npcc, 1), "n_seeds": 5, "probes": {}}
    for R_p in (4, 8, 16):
        errs_r, ests_r, times_r = [], [], []
        for sd in range(5):
            t_s = time.perf_counter()
            _, _, gx, gk, gT, _, _, _ = adjoint_hutchinson_heun(
                eq_bn["Yred_post"], eq_bn["Mrec_post"], eq_bn["d0"], eq_bn["EqR0"], eq_bn["EdR0"], eq_bn["Emag"],
                eq_bn["Pm0"], eq_bn["Vt0R"], eq_bn["Id0R"], eq_bn["Iq0R"],
                1.0 / eq_bn["M"], np.concatenate([dv_n_cl["b"], eq_bn["bC"]]),
                dv_n_cl["Cd"], kg_n_cl, tg_n_cl, pq_n_cl, eq_bn["M"],
                R_p=R_p, seed=42 + sd, H=4.0, dt=2e-3, save_every=10,
            )
            times_r.append((time.perf_counter() - t_s) * 1000.0)
            est_v = sum(float(np.mean(np.einsum("ra,ab,rb->r", np.stack([gx[:, i], gk[:, i], gT[:, i]], -1), Pn_post[i],
                                                np.stack([gx[:, i], gk[:, i], gT[:, i]], -1)))) for i in range(nR_n))
            est_g = float(np.degrees(np.sqrt(est_v)))
            ests_r.append(est_g)
            errs_r.append(100.0 * abs(est_g - exact_gam_npcc) / max(exact_gam_npcc, 1e-12))
        t_med = float(np.median(times_r))
        npcc_hutch["probes"][f"R_{R_p}"] = {
            "est_mean_deg": round(float(np.mean(ests_r)), 5),
            "mean_rel_err_pct": round(float(np.mean(errs_r)), 2),
            "max_rel_err_pct": round(float(np.max(errs_r)), 2),
            "median_time_ms": round(t_med, 1),
            "speedup_x": round(t_fd_npcc / max(t_med, 1e-6), 2),
        }
        print(f"  NPCC Hutchinson R={R_p:2d}: mean_err={np.mean(errs_r):.1f}% (max {np.max(errs_r):.1f}%) | "
              f"{t_med:.0f}ms vs {t_fd_npcc:.0f}ms ({t_fd_npcc/t_med:.1f}x)", flush=True)
    adj_bench["npcc_hutchinson"] = npcc_hutch

    # Hutch++ variance-reduced exact-JVP adjoint estimator (Meyer et al. 2021)
    from common_rom import jvp_heun_on_tape
    def _jvp_vjp_parity(Yr, Mr, d0, EqR0, EdR0, Emag, Pm0, Vt0R, Id0R, Iq0R, a_, b_, CdR, Kg_, Tg_, Pq_, Mw_, Yrf=None, Mrf=None, fd=0.0):
        R_chk = 4
        nR_c = len(EqR0)
        n_c = len(a_)
        _, _, gx_c, gk_c, gT_c, _, _, _, (tape_c, smap_c, sidx_c) = adjoint_hutchinson_heun(
            Yr, Mr, d0, EqR0, EdR0, Emag, Pm0, Vt0R, Id0R, Iq0R, a_, b_, CdR, Kg_, Tg_, Pq_, Mw_,
            R_p=R_chk, seed=42, H=4.0, dt=4e-3, save_every=5,
            Yred_fault=Yrf, Mrec_fault=Mrf, fault_dur=fd, return_tape=True,
        )
        rng_z = np.random.default_rng(42)
        Z_c = rng_z.choice([-1.0, 1.0], size=(sidx_c, R_chk, n_c)) / np.sqrt(sidx_c * n_c)
        Z_c[0] = 0.0
        rng_u = np.random.default_rng(123)
        u_ax, u_ak, u_Ta = rng_u.normal(size=(R_chk, nR_c)), rng_u.normal(size=(R_chk, nR_c)), rng_u.normal(size=(R_chk, nR_c))
        _, tr_c = jvp_heun_on_tape(tape_c, smap_c, sidx_c, EqR0, EdR0, Emag, a_, b_, CdR, Kg_, Tg_, Pq_, Mw_,
                                   u_ax, u_ak, u_Ta, return_traj=True)
        lhs = np.sum(Z_c * tr_c, axis=(0, 2))
        rhs = np.sum(gx_c * u_ax + gk_c * u_ak + gT_c * u_Ta, axis=1)
        return float(np.linalg.norm(lhs - rhs) / max(np.linalg.norm(lhs), 1e-30))

    adj_bench["jvp_vjp_dot_parity"] = {
        "ieee39_L_3_4": float(f"{_jvp_vjp_parity(eq39['L_3_4']['Yred_post'], eq39['L_3_4']['Mrec_post'], eq39['L_3_4']['d0'], eq39['L_3_4']['Eq0'], eq39['L_3_4']['Ed0'], None, eq39['L_3_4']['Pm0'], eq39['L_3_4']['Vt0'], eq39['L_3_4']['Id0'], eq39['L_3_4']['Iq0'], 1.0 / ev39_map['L_3_4']['M'], dev39_cl['b'], dev39_cl['Cd'], kg39_cl, tg39_cl, pq39_cl, ev39_map['L_3_4']['M']):.3e}"),
        "ieee39_F_10_xf10_d60": float(f"{_jvp_vjp_parity(eq39['F_10_xf10_d60']['Yred_post'], eq39['F_10_xf10_d60']['Mrec_post'], eq39['F_10_xf10_d60']['d0'], eq39['F_10_xf10_d60']['Eq0'], eq39['F_10_xf10_d60']['Ed0'], None, eq39['F_10_xf10_d60']['Pm0'], eq39['F_10_xf10_d60']['Vt0'], eq39['F_10_xf10_d60']['Id0'], eq39['F_10_xf10_d60']['Iq0'], 1.0 / ev39_map['F_10_xf10_d60']['M'], dev39_cl['b'], dev39_cl['Cd'], kg39_cl, tg39_cl, pq39_cl, ev39_map['F_10_xf10_d60']['M'], eq39['F_10_xf10_d60'].get('Yred_fault'), eq39['F_10_xf10_d60'].get('Mrec_fault'), float(ev39_map['F_10_xf10_d60']['fault_dur'])):.3e}"),
        "npcc_L_2_33": float(f"{_jvp_vjp_parity(eq_bn['Yred_post'], eq_bn['Mrec_post'], eq_bn['d0'], eq_bn['EqR0'], eq_bn['EdR0'], eq_bn['Emag'], eq_bn['Pm0'], eq_bn['Vt0R'], eq_bn['Id0R'], eq_bn['Iq0R'], 1.0 / eq_bn['M'], np.concatenate([dv_n_cl['b'], eq_bn['bC']]), dv_n_cl['Cd'], kg_n_cl, tg_n_cl, pq_n_cl, eq_bn['M']):.3e}"),
    }
    npcc_hutchpp = {"exact_fd_gamma_post_deg": round(exact_gam_npcc, 5), "fd_ms": round(t_fd_npcc, 1), "n_seeds": 5, "method": "exact_jvp_hutchpp", "probes": {}}
    for R_p in (4, 8, 16):
        errs_r, ests_r, times_r, lr_fracs = [], [], [], []
        for sd in range(5):
            t_s = time.perf_counter()
            est_v, dg = adjoint_hutchpp_heun(
                eq_bn["Yred_post"], eq_bn["Mrec_post"], eq_bn["d0"], eq_bn["EqR0"], eq_bn["EdR0"], eq_bn["Emag"],
                eq_bn["Pm0"], eq_bn["Vt0R"], eq_bn["Id0R"], eq_bn["Iq0R"],
                1.0 / eq_bn["M"], np.concatenate([dv_n_cl["b"], eq_bn["bC"]]),
                dv_n_cl["Cd"], kg_n_cl, tg_n_cl, pq_n_cl, Pn_post, eq_bn["M"],
                R_p=R_p, seed=42 + sd, H=4.0, dt=2e-3, save_every=10,
            )
            times_r.append((time.perf_counter() - t_s) * 1000.0)
            est_g = float(np.degrees(np.sqrt(max(est_v, 0.0))))
            ests_r.append(est_g)
            errs_r.append(100.0 * abs(est_g - exact_gam_npcc) / max(exact_gam_npcc, 1e-12))
            lr_fracs.append(dg["low_rank_frac"])
        t_med = float(np.median(times_r))
        npcc_hutchpp["probes"][f"R_{R_p}"] = {
            "est_mean_deg": round(float(np.mean(ests_r)), 5),
            "mean_rel_err_pct": round(float(np.mean(errs_r)), 2),
            "max_rel_err_pct": round(float(np.max(errs_r)), 2),
            "low_rank_frac_pct": round(float(np.mean(lr_fracs) * 100.0), 1),
            "median_time_ms": round(t_med, 1),
            "speedup_x": round(t_fd_npcc / max(t_med, 1e-6), 2),
        }
        print(f"  NPCC JVP-Hutch++ R={R_p:2d}: mean_err={np.mean(errs_r):.2f}% (max {np.max(errs_r):.2f}%) | "
              f"LR={np.mean(lr_fracs)*100:.1f}% | {t_med:.0f}ms vs {t_fd_npcc:.0f}ms ({t_fd_npcc/t_med:.1f}x)", flush=True)
    adj_bench["npcc_hutchpp"] = npcc_hutchpp

    # Switched NPCC bus-fault Exact-JVP Hutch++ benchmark
    n_flt_id = next(e["id"] for e in evn if e["kind"] == "bus_fault")
    ev_fn = evn_map[n_flt_id]
    eq_fn = eq_n[n_flt_id]
    Yrf_n, Mrf_n = build_npcc_fault_kron(ev_fn)
    fd_fn = float(ev_fn["fault_dur"])
    adj_bench["jvp_vjp_dot_parity"][f"npcc_{n_flt_id}"] = float(f"{_jvp_vjp_parity(eq_fn['Yred_post'], eq_fn['Mrec_post'], eq_fn['d0'], eq_fn['EqR0'], eq_fn['EdR0'], eq_fn['Emag'], eq_fn['Pm0'], eq_fn['Vt0R'], eq_fn['Id0R'], eq_fn['Iq0R'], 1.0 / eq_fn['M'], np.concatenate([dv_n_cl['b'], eq_fn['bC']]), dv_n_cl['Cd'], kg_n_cl, tg_n_cl, pq_n_cl, eq_fn['M'], Yrf_n, Mrf_n, fd_fn):.3e}")
    t_s = time.perf_counter()
    _, rd_fn = rollout_batch(
        eq_fn["Yred_post"], eq_fn["Mrec_post"], eq_fn["d0"], eq_fn["EqR0"], eq_fn["EdR0"], eq_fn["Emag"],
        eq_fn["Pm0"], eq_fn["Vt0R"], eq_fn["Id0R"], eq_fn["Iq0R"],
        1.0 / eq_fn["M"], np.concatenate([dv_n_cl["b"], eq_fn["bC"]]),
        dv_n_cl["Cd"], kg_n_cl, tg_n_cl, mode="2state", P_batch=Pbn, H=4.0, dt=2e-3, save_every=10,
        Yred_fault=Yrf_n, Mrec_fault=Mrf_n, fault_dur=fd_fn,
    )
    t_fd_fn = (time.perf_counter() - t_s) * 1000.0
    cb_fn = coi_ref(rd_fn, eq_fn["M"])
    T_fn, _, n_all_fn = cb_fn.shape
    exact_vf = 0.0
    for i in range(nR_n):
        cols = []
        for j in range(3):
            dc = (cb_fn[:, i * 6 + 2 * j, :] - cb_fn[:, i * 6 + 2 * j + 1, :]) / (2.0 * h_fd)
            dc[0, :] = 0.0
            cols.append(dc.ravel())
        Ji = np.column_stack(cols)
        exact_vf += float(np.trace(Ji.T @ Ji @ Pn_post[i])) / float(T_fn * n_all_fn)
    exact_gam_fn = float(np.degrees(np.sqrt(exact_vf)))
    npcc_fault_hutchpp = {"event_id": n_flt_id, "exact_fd_gamma_post_deg": round(exact_gam_fn, 5),
                          "fd_ms": round(t_fd_fn, 1), "n_seeds": 5, "method": "exact_jvp_hutchpp", "probes": {}}
    npcc_fault_hutch = {"event_id": n_flt_id, "exact_fd_gamma_post_deg": round(exact_gam_fn, 5),
                        "fd_ms": round(t_fd_fn, 1), "n_seeds": 5, "probes": {}}
    for R_p in (4, 8, 16):
        errs_h, times_h = [], []
        errs_p, times_p, lr_p, ests_p = [], [], [], []
        for sd in range(5):
            t_s = time.perf_counter()
            _, _, gx, gk, gT, _, _, _ = adjoint_hutchinson_heun(
                eq_fn["Yred_post"], eq_fn["Mrec_post"], eq_fn["d0"], eq_fn["EqR0"], eq_fn["EdR0"], eq_fn["Emag"],
                eq_fn["Pm0"], eq_fn["Vt0R"], eq_fn["Id0R"], eq_fn["Iq0R"],
                1.0 / eq_fn["M"], np.concatenate([dv_n_cl["b"], eq_fn["bC"]]),
                dv_n_cl["Cd"], kg_n_cl, tg_n_cl, pq_n_cl, eq_fn["M"],
                R_p=R_p, seed=42 + sd, H=4.0, dt=2e-3, save_every=10,
                Yred_fault=Yrf_n, Mrec_fault=Mrf_n, fault_dur=fd_fn,
            )
            times_h.append((time.perf_counter() - t_s) * 1000.0)
            ev_h = sum(float(np.mean(np.einsum("ra,ab,rb->r", np.stack([gx[:, i], gk[:, i], gT[:, i]], -1), Pn_post[i],
                                               np.stack([gx[:, i], gk[:, i], gT[:, i]], -1)))) for i in range(nR_n))
            errs_h.append(100.0 * abs(float(np.degrees(np.sqrt(ev_h))) - exact_gam_fn) / max(exact_gam_fn, 1e-12))

            t_s = time.perf_counter()
            est_vp, dg = adjoint_hutchpp_heun(
                eq_fn["Yred_post"], eq_fn["Mrec_post"], eq_fn["d0"], eq_fn["EqR0"], eq_fn["EdR0"], eq_fn["Emag"],
                eq_fn["Pm0"], eq_fn["Vt0R"], eq_fn["Id0R"], eq_fn["Iq0R"],
                1.0 / eq_fn["M"], np.concatenate([dv_n_cl["b"], eq_fn["bC"]]),
                dv_n_cl["Cd"], kg_n_cl, tg_n_cl, pq_n_cl, Pn_post, eq_fn["M"],
                R_p=R_p, seed=42 + sd, H=4.0, dt=2e-3, save_every=10,
                Yred_fault=Yrf_n, Mrec_fault=Mrf_n, fault_dur=fd_fn,
            )
            times_p.append((time.perf_counter() - t_s) * 1000.0)
            eg_p = float(np.degrees(np.sqrt(max(est_vp, 0.0))))
            ests_p.append(eg_p)
            errs_p.append(100.0 * abs(eg_p - exact_gam_fn) / max(exact_gam_fn, 1e-12))
            lr_p.append(dg["low_rank_frac"])
        th_m = float(np.median(times_h)); tp_m = float(np.median(times_p))
        npcc_fault_hutch["probes"][f"R_{R_p}"] = {
            "mean_rel_err_pct": round(float(np.mean(errs_h)), 2),
            "max_rel_err_pct": round(float(np.max(errs_h)), 2),
            "median_time_ms": round(th_m, 1),
            "speedup_x": round(t_fd_fn / max(th_m, 1e-6), 2),
        }
        npcc_fault_hutchpp["probes"][f"R_{R_p}"] = {
            "est_mean_deg": round(float(np.mean(ests_p)), 5),
            "mean_rel_err_pct": round(float(np.mean(errs_p)), 2),
            "max_rel_err_pct": round(float(np.max(errs_p)), 2),
            "low_rank_frac_pct": round(float(np.mean(lr_p) * 100.0), 1),
            "median_time_ms": round(tp_m, 1),
            "speedup_x": round(t_fd_fn / max(tp_m, 1e-6), 2),
        }
        print(f"  NPCC Fault {n_flt_id} R={R_p:2d}: Hutch={np.mean(errs_h):.1f}% ({t_fd_fn/th_m:.1f}x) | "
              f"JVP-Hutch++={np.mean(errs_p):.2f}% max={np.max(errs_p):.2f}% LR={np.mean(lr_p)*100:.1f}% ({t_fd_fn/tp_m:.1f}x)", flush=True)
    adj_bench["npcc_fault_hutchinson"] = npcc_fault_hutch
    adj_bench["npcc_fault_hutchpp"] = npcc_fault_hutchpp
    print("  JVP-VJP parity:", adj_bench["jvp_vjp_dot_parity"], flush=True)

    # --- Single-target NPCC O(1)-in-Ng speedup ---
    t_s = time.perf_counter()
    adjoint_grad_heun(
        eq_bn["Yred_post"], eq_bn["Mrec_post"], eq_bn["d0"], eq_bn["EqR0"], eq_bn["EdR0"], eq_bn["Emag"],
        eq_bn["Pm0"], eq_bn["Vt0R"], eq_bn["Id0R"], eq_bn["Iq0R"],
        1.0 / eq_bn["M"], np.concatenate([dv_n_cl["b"], eq_bn["bC"]]),
        dv_n_cl["Cd"], kg_n_cl, tg_n_cl, pq_n_cl, eq_bn["M"],
        m_star=0, t_star_step=1000, H=4.0, dt=2e-3,
    )
    t_1adj = (time.perf_counter() - t_s) * 1000.0
    adj_bench["npcc_single_target_adj_ms"] = round(t_1adj, 1)
    adj_bench["npcc_single_target_speedup_x"] = round(t_fd_npcc / max(t_1adj, 1e-6), 2)

    # ======================================================================
    # 2) IEEE 39 Coupled Total Posterior Forecastability + Joint Decomposition
    # ======================================================================
    print(f"\n=== 2) IEEE 39 Coupled Forecastability (n={len(test39)} held-out events) ===", flush=True)
    rows_39 = []
    M_eval_39_all = {}
    h = 2e-3
    Q39_q_unit = [np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy39_q]
    for idx, ev in enumerate(test39):
        eq = eq39[ev["id"]]
        fd_dur = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
        keep = [i for i in range(n39) if i != ev["tripped_gen_pos"]] if ev["kind"] == "gen_trip" else list(range(n39))
        rt_n, rd_n = rollout_ieee39_event(ev, eq, dev39_cl, pq39_cl, kg39_cl, tg39_cl, mode="2state", dt=3e-3)
        dt_t = np.column_stack([np.interp(rt_n, ev["t"], ev["delta"][:, i]) for i in range(n39)])
        met_cl = coi_metrics(rd_n[:, keep], dt_t[:, keep], ev["M"][keep])
        ens_l = []
        for dv_s, pq_s in noisy_models_39:
            _, rd_s = rollout_ieee39_event(ev, eq, dv_s, pq_s, kg39_cl, tg39_cl, mode="2state", dt=3e-3)
            ens_l.append(coi_metrics(rd_s[:, keep], dt_t[:, keep], ev["M"][keep])["max_deg"])

        # Coupled 12*n batch: 3 quotient + 1 sloppy mu + 2 swing
        K = n39 * 12
        Pb = np.tile(pq39_cl[None], (K, 1, 1))
        a_b = np.tile((1.0 / ev["M"])[None], (K, 1))
        b_b = np.tile(dev39_cl["b"][None], (K, 1))
        mu0 = 1.0 / 6.0; dmu = 1e-2
        for i in range(n39):
            base = i * 12
            lx = np.log([pq39_cl[i, 1] / 6.0, pq39_cl[i, 2] / 6.0, pq39_cl[i, 3]])
            for j in range(3):
                lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
                ep, em = np.exp(lp), np.exp(lm)
                Pb[base + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
                Pb[base + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
            for sgn, off in [(+1, 6), (-1, 7)]:
                Tn = 1.0 / (mu0 + sgn * dmu)
                Pb[base + off, i] = [Tn, (pq39_cl[i, 1] / 6.0) * Tn, (pq39_cl[i, 2] / 6.0) * Tn, pq39_cl[i, 3]]
            ha = 1e-3 * a_b[0, i]; hb = 1e-3 * max(abs(b_b[0, i]), 0.1)
            a_b[base + 8, i] += ha; a_b[base + 9, i] -= ha
            b_b[base + 10, i] += hb; b_b[base + 11, i] -= hb

        _, rd_b = rollout_batch(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            a_b, b_b, dev39_cl["Cd"], kg39_cl, tg39_cl, mode="2state", P_batch=Pb,
            H=4.0, dt=3e-3, save_every=10, t0=1.0,
            Yred_fault=eq.get("Yred_fault"), Mrec_fault=eq.get("Mrec_fault"), fault_dur=fd_dur,
        )
        cb = coi_ref(rd_b[:, :, keep], ev["M"][keep])
        T_len, _, nk = cb.shape
        v_q_post = 0.0; v_sw_F = 0.0; v_mu_F = 0.0
        v_q_unit = 0.0; v_nv = []
        Mc_list = []
        for i in range(n39):
            base = i * 12
            Jq = np.column_stack([((cb[:, base + 2 * j, :] - cb[:, base + 2 * j + 1, :]) / (2.0 * h)).ravel() for j in range(3)])
            Mc = Jq.T @ Jq
            Mc_list.append(Mc)
            v_q_post += float(np.trace(Mc @ P39_post[i])) / float(T_len * nk)
            v_q_unit += float(np.trace(Mc @ Q39_q_unit[i])) / float(T_len * nk)
            _, sy_i, _ = np.linalg.svd(Jy39_q[i], full_matrices=False)
            v_nv.append(float(np.linalg.norm(Jq, 2) / max(sy_i[-1], 1e-30)))
            Jmu = ((cb[:, base + 6, :] - cb[:, base + 7, :]) / (2.0 * dmu)).ravel()
            v_mu_F += float(np.dot(Jmu, Jmu)) / float(T_len * nk)
            ha = 1e-3 * (1.0 / ev["M"][i]); hb = 1e-3 * max(abs(dev39_cl["b"][i]), 0.1)
            Jsw = np.column_stack([
                ((cb[:, base + 8, :] - cb[:, base + 9, :]) / (2.0 * ha)).ravel(),
                ((cb[:, base + 10, :] - cb[:, base + 11, :]) / (2.0 * hb)).ravel(),
            ])
            v_sw_F += float(np.trace(Jsw.T @ Jsw @ Q39_sw[i])) / float(T_len * nk)
        M_eval_39_all[ev["id"]] = Mc_list
        rows_39.append({
            "id": ev["id"], "kind": ev["kind"],
            "err_clean_deg": round(met_cl["max_deg"], 4),
            "err_noisy_deg": round(float(np.mean(ens_l)), 4),
            "a_pred_deg": round(met_cl["a_pred_deg"], 4),
            "gamma_post_deg": round(float(np.degrees(np.sqrt(v_q_post))), 6),
            "gamma_F_unit_deg": round(float(np.degrees(np.sqrt(v_q_unit))), 4),
            "gamma_sw_F_deg": round(float(np.degrees(np.sqrt(v_sw_F))), 4),
            "gamma_mu_F_deg": round(float(np.degrees(np.sqrt(v_mu_F))), 4),
            "naive_med_deg": round(float(np.degrees(np.median(v_nv))), 2),
        })
        if (idx + 1) % 30 == 0 or idx + 1 == len(test39):
            print(f"  IEEE39 {idx+1}/{len(test39)} [{time.time()-t0:.1f}s]", flush=True)

    arr_ec39 = np.array([r["err_clean_deg"] for r in rows_39])
    arr_en39 = np.array([r["err_noisy_deg"] for r in rows_39])
    arr_ap39 = np.array([r["a_pred_deg"] for r in rows_39])
    arr_gp39 = np.array([r["gamma_post_deg"] for r in rows_39])
    arr_sw39 = np.array([r["gamma_sw_F_deg"] for r in rows_39])
    arr_mu39 = np.array([r["gamma_mu_F_deg"] for r in rows_39])
    arr_k39 = np.array([r["kind"] for r in rows_39])
    beta_pre_39 = float(np.median(arr_ap39) / max(np.median(arr_gp39), 1e-12))
    arr_w39 = np.sqrt(arr_ap39 ** 2 + (beta_pre_39 * arr_gp39) ** 2)

    corrs_39 = {
        "n_events": len(rows_39),
        "beta_pre": round(beta_pre_39, 3),
        "all_clean": {
            "A_pred": round(float(spearmanr(arr_ec39, arr_ap39).statistic), 3),
            "gamma_post": round(float(spearmanr(arr_ec39, arr_gp39).statistic), 3),
            "gamma_sw_F": round(float(spearmanr(arr_ec39, arr_sw39).statistic), 3),
            "gamma_mu_F": round(float(spearmanr(arr_ec39, arr_mu39).statistic), 3),
            "composite_w": round(float(spearmanr(arr_ec39, arr_w39).statistic), 3),
        },
        "all_noisy5": {
            "A_pred": round(float(spearmanr(arr_en39, arr_ap39).statistic), 3),
            "gamma_post": round(float(spearmanr(arr_en39, arr_gp39).statistic), 3),
            "gamma_sw_F": round(float(spearmanr(arr_en39, arr_sw39).statistic), 3),
            "gamma_mu_F": round(float(spearmanr(arr_en39, arr_mu39).statistic), 3),
            "composite_w": round(float(spearmanr(arr_en39, arr_w39).statistic), 3),
        },
        "by_class": {},
    }
    for cls in ("line_trip", "bus_fault"):
        m = arr_k39 == cls
        corrs_39["by_class"][cls] = {
            "n": int(np.sum(m)),
            "clean": {
                "A_pred": round(float(spearmanr(arr_ec39[m], arr_ap39[m]).statistic), 3),
                "gamma_post": round(float(spearmanr(arr_ec39[m], arr_gp39[m]).statistic), 3),
                "gamma_sw_F": round(float(spearmanr(arr_ec39[m], arr_sw39[m]).statistic), 3),
                "gamma_mu_F": round(float(spearmanr(arr_ec39[m], arr_mu39[m]).statistic), 3),
            },
            "noisy5": {
                "A_pred": round(float(spearmanr(arr_en39[m], arr_ap39[m]).statistic), 3),
                "gamma_post": round(float(spearmanr(arr_en39[m], arr_gp39[m]).statistic), 3),
                "gamma_sw_F": round(float(spearmanr(arr_en39[m], arr_sw39[m]).statistic), 3),
                "gamma_mu_F": round(float(spearmanr(arr_en39[m], arr_mu39[m]).statistic), 3),
            },
        }
    print("  IEEE39 corrs:", corrs_39["all_clean"], "| noisy5:", corrs_39["all_noisy5"], flush=True)
    print("  IEEE39 bus_fault:", corrs_39["by_class"]["bus_fault"], flush=True)

    # Go/No-Go curve IEEE 39
    fracs = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    gonogo_39 = {"fractions": fracs, "clean_by_gpost_p95": [], "clean_by_Apred_p95": [], "clean_by_w_p95": [],
                 "noisy_by_gpost_p95": [], "noisy_by_Apred_p95": [], "noisy_by_w_p95": []}
    for f in fracs:
        ka = max(3, int(round(f * len(rows_39))))
        for key, sc, er in [
            ("clean_by_gpost_p95", arr_gp39, arr_ec39), ("clean_by_Apred_p95", arr_ap39, arr_ec39), ("clean_by_w_p95", arr_w39, arr_ec39),
            ("noisy_by_gpost_p95", arr_gp39, arr_en39), ("noisy_by_Apred_p95", arr_ap39, arr_en39), ("noisy_by_w_p95", arr_w39, arr_en39),
        ]:
            gonogo_39[key].append(round(float(np.percentile(er[np.argsort(sc)[:ka]], 95)), 3))

    # ======================================================================
    # 3) Expanded NPCC Total Posterior Forecastability (via Hutchinson Adjoint!)
    # ======================================================================
    print(f"\n=== 3) Expanded NPCC Forecastability via Hutchinson Adjoint (n={len(te_n)}, R=8) ===", flush=True)
    rows_n = []
    npcc_fault_kron = {}
    for idx, ev in enumerate(te_n):
        eq = eq_n[ev["id"]]
        Yrf, Mrf, fd = None, None, 0.0
        if ev["kind"] == "bus_fault":
            Yrf, Mrf = build_npcc_fault_kron(ev)
            npcc_fault_kron[ev["id"]] = (Yrf, Mrf)
            fd = float(ev["fault_dur"])
        rt, rd, gx, gk, gT, _, _, _ = adjoint_hutchinson_heun(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["EqR0"], eq["EdR0"], eq["Emag"],
            eq["Pm0"], eq["Vt0R"], eq["Id0R"], eq["Iq0R"],
            1.0 / eq["M"], np.concatenate([dv_n_cl["b"], eq["bC"]]), dv_n_cl["Cd"],
            kg_n_cl, tg_n_cl, pq_n_cl, eq["M"],
            R_p=8, seed=42, H=4.0, dt=4e-3, save_every=5,
            Yred_fault=Yrf, Mrec_fault=Mrf, fault_dur=fd,
        )
        d_gt = np.concatenate([ev["R"]["delta"], ev["C"]["delta"]], axis=1)
        dt_t = np.column_stack([np.interp(rt, ev["t"], d_gt[:, i]) for i in range(eq["nR"] + eq["nC"])])
        mt = coi_metrics(rd, dt_t, eq["M"])
        vp = sum(float(np.mean(np.einsum("ra,ab,rb->r", np.stack([gx[:, i], gk[:, i], gT[:, i]], -1), Pn_post[i],
                                         np.stack([gx[:, i], gk[:, i], gT[:, i]], -1)))) for i in range(nR_n))
        rows_n.append({
            "id": ev["id"], "kind": ev["kind"],
            "err_clean_deg": round(mt["max_deg"], 4),
            "nrmse_clean_pct": round(mt["nrmse_pct"], 4),
            "a_pred_deg": round(mt["a_pred_deg"], 4),
            "gamma_post_deg": round(float(np.degrees(np.sqrt(vp))), 6),
        })
        if (idx + 1) % 25 == 0 or idx + 1 == len(te_n):
            print(f"  NPCC {idx+1}/{len(te_n)} [{time.time()-t0:.1f}s]", flush=True)

    arr_en_p = np.array([r["err_clean_deg"] for r in rows_n])
    arr_ap_n = np.array([r["a_pred_deg"] for r in rows_n])
    arr_gp_n = np.array([r["gamma_post_deg"] for r in rows_n])
    arr_kn = np.array([r["kind"] for r in rows_n])
    beta_pre_n = float(np.median(arr_ap_n) / max(np.median(arr_gp_n), 1e-12))
    arr_wn = np.sqrt(arr_ap_n ** 2 + (beta_pre_n * arr_gp_n) ** 2)
    corrs_n = {
        "n_events": len(rows_n),
        "beta_pre": round(beta_pre_n, 3),
        "all_clean": {
            "A_pred": round(float(spearmanr(arr_en_p, arr_ap_n).statistic), 3),
            "gamma_post": round(float(spearmanr(arr_en_p, arr_gp_n).statistic), 3),
            "composite_w": round(float(spearmanr(arr_en_p, arr_wn).statistic), 3),
        },
        "by_class": {
            cls: {
                "n": int(np.sum(arr_kn == cls)),
                "A_pred": round(float(spearmanr(arr_en_p[arr_kn == cls], arr_ap_n[arr_kn == cls]).statistic), 3),
                "gamma_post": round(float(spearmanr(arr_en_p[arr_kn == cls], arr_gp_n[arr_kn == cls]).statistic), 3),
            }
            for cls in ("line_trip", "bus_fault") if np.sum(arr_kn == cls) >= 5
        },
    }
    print("  NPCC corrs:", corrs_n, flush=True)
    gonogo_n = {"fractions": fracs, "clean_by_gpost_p95": [], "clean_by_Apred_p95": [], "clean_by_w_p95": []}
    for f in fracs:
        ka = max(3, int(round(f * len(rows_n))))
        for key, sc in [("clean_by_gpost_p95", arr_gp_n), ("clean_by_Apred_p95", arr_ap_n), ("clean_by_w_p95", arr_wn)]:
            gonogo_n[key].append(round(float(np.percentile(arr_en_p[np.argsort(sc)[:ka]], 95)), 3))

    # ======================================================================
    # 4) Convex Minimax OED + Optimality Certificates (IEEE 39 & NPCC!)
    # ======================================================================
    print("\n=== 4a) IEEE 39 Convex Minimax OED (k=1..5, 10 noise seeds, ALL eval events) ===", flush=True)
    all_lines_39 = [e for e in ev39 if e["kind"] == "line_trip"]
    cand39_evs = all_lines_39[::2][:18]
    cand39_ids = [e["id"] for e in cand39_evs]
    cand39_set = set(cand39_ids)
    eval39_evs = [e for e in test39 if e["id"] not in cand39_set and e["id"] in M_eval_39_all]
    H_cand39 = [[J.T @ J for J in jac_y_3param(prep_closure_blocks([ev], False), pq39_cl, 6.0)] for ev in cand39_evs]
    M_eval39_list = [M_eval_39_all[e["id"]] for e in eval39_evs]
    cert39 = solve_convex_minimax_oed(H_cand39, M_eval39_list, n39, [1, 2, 3, 4, 5], lam_prior=LAM_PRIOR, fw_iters=300)

    def eval_oed_39_models(models_list: list[tuple[dict, np.ndarray]]) -> np.ndarray:
        """Evaluate K fitted models simultaneously across ALL eval39_evs via batched rollout_batch.
        Returns shape (K,) mean peak COI error (deg) per model."""
        K = len(models_list)
        b_b = np.stack([dv["b"] for dv, _ in models_list], axis=0)
        Cd_b = np.stack([dv["Cd"] for dv, _ in models_list], axis=0)
        P_b = np.stack([pq for _, pq in models_list], axis=0)
        err_acc = np.zeros((K, len(eval39_evs)))
        for e_i, ev in enumerate(eval39_evs):
            eq = eq39[ev["id"]]
            fd_dur = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
            rt, rd_b = rollout_batch(
                eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
                eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
                1.0 / ev["M"], b_b, Cd_b, kg39_cl, tg39_cl,
                mode="2state", P_batch=P_b, H=4.0, dt=4e-3, save_every=10, t0=1.0,
                Yred_fault=eq.get("Yred_fault"), Mrec_fault=eq.get("Mrec_fault"), fault_dur=fd_dur,
            )
            dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n39)])
            kp = [i for i in range(n39) if i != ev["tripped_gen_pos"]] if ev["kind"] == "gen_trip" else list(range(n39))
            cp_b = coi_ref(rd_b[:, :, kp], ev["M"][kp])
            ct = coi_ref(dt_t[:, kp], ev["M"][kp])
            err_acc[:, e_i] = np.degrees(np.max(np.abs(cp_b - ct[:, None, :]), axis=(0, 2)))
        return np.mean(err_acc, axis=1)

    def fit_oed_39(sel_idx: list[int], n_seeds: int = 10, seed_base: int = 0) -> list[tuple[dict, np.ndarray]]:
        sel_ids = [cand39_ids[i] for i in sel_idx]
        mods = []
        for s in range(n_seeds):
            tr_e = [add_pmu_noise(ev39_map[cid], 1e-3, seed=seed_base + 50 * s + j) for j, cid in enumerate(sel_ids)]
            dv = identify_device_weak(tr_e, use_recon_eq=True)
            pq = identify_qaxis_quotient_map(prep_closure_blocks(tr_e, True), 6.0, SIG_OBS_MAP, SIG_PRIOR_LOG,
                                             ftol=1e-9, gtol=1e-5, maxiter=80)
            mods.append((dv, pq))
        return mods

    oed39_res = {
        "n_cand": len(cand39_evs), "n_eval": len(eval39_evs), "n_seeds": 10,
        "k_values": [1, 2, 3, 4, 5],
        "goal_greedy_deg": [], "goal_exch_deg": [], "d_optimal_deg": [], "random_mean_deg": [], "random_iqr_deg": [],
        "certificates": {},
    }
    rng = np.random.default_rng(7)
    for k in (1, 2, 3, 4, 5):
        ck = cert39[k]
        oed39_res["certificates"][str(k)] = ck
        eg = float(np.mean(eval_oed_39_models(fit_oed_39(ck["sel_greedy"], n_seeds=10, seed_base=1000 * k))))
        ex_ = eg if sorted(ck["sel_exch"]) == sorted(ck["sel_greedy"]) else float(
            np.mean(eval_oed_39_models(fit_oed_39(ck["sel_exch"], n_seeds=10, seed_base=1000 * k)))
        )
        ed = eg if sorted(ck["sel_dopt"]) == sorted(ck["sel_greedy"]) else (
            ex_ if sorted(ck["sel_dopt"]) == sorted(ck["sel_exch"]) else float(
                np.mean(eval_oed_39_models(fit_oed_39(ck["sel_dopt"], n_seeds=10, seed_base=1000 * k)))
            )
        )
        rand_mods = []
        for rs in range(10):
            sel_r = list(rng.choice(len(cand39_evs), size=k, replace=False))
            rand_mods.extend(fit_oed_39(sel_r, n_seeds=1, seed_base=5000 * k + 100 * rs))
        rm = eval_oed_39_models(rand_mods)
        oed39_res["goal_greedy_deg"].append(round(eg, 3))
        oed39_res["goal_exch_deg"].append(round(ex_, 3))
        oed39_res["d_optimal_deg"].append(round(ed, 3))
        oed39_res["random_mean_deg"].append(round(float(np.mean(rm)), 3))
        oed39_res["random_iqr_deg"].append([round(float(np.percentile(rm, 25)), 3), round(float(np.percentile(rm, 75)), 3)])
        print(f"  IEEE39 k={k} [{time.time()-t0:.1f}s]: gap<={ck['gap_exch_pct']:.1f}% | exch={ex_:.3f}d | dopt={ed:.3f}d | rand={np.mean(rm):.3f}d", flush=True)

    # --- 4b) NPCC Convex Minimax OED (spatially dispersed vs local corner L_1_2, L_5_6!) ---
    print("\n=== 4b) NPCC Convex Minimax OED (k=2, 3, 4 vs local corner L_1_2+L_5_6) ===", flush=True)
    all_lines_n = [e for e in evn if e["kind"] == "line_trip"]
    candn_evs = all_lines_n[::max(1, len(all_lines_n) // 16)][:16]
    candn_ids = [e["id"] for e in candn_evs]
    candn_set = set(candn_ids)
    # Target evaluation set: 24 diverse non-candidate NPCC events (lines + faults)
    evaln_pool = [e for e in te_n if e["id"] not in candn_set]
    evaln_evs = evaln_pool[::max(1, len(evaln_pool) // 24)][:24]
    H_candn = [[J.T @ J for J in jac_y_3param(prep_closure_blocks([gtR_of_npcc(ev)], False), pq_n_cl, 6.0)] for ev in candn_evs]
    M_evaln = []
    t_fd_npcc_meval0 = time.perf_counter()
    for ev in evaln_evs:
        eq = eq_n[ev["id"]]
        fk = npcc_fault_kron.get(ev["id"])
        Pbn_c = np.tile(pq_n_cl[None], (nR_n * 6, 1, 1))
        for i in range(nR_n):
            lx = np.log([pq_n_cl[i, 1] / 6.0, pq_n_cl[i, 2] / 6.0, pq_n_cl[i, 3]])
            for j in range(3):
                lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
                ep, em = np.exp(lp), np.exp(lm)
                Pbn_c[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
                Pbn_c[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
        _, rd_bn = rollout_batch(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["EqR0"], eq["EdR0"], eq["Emag"],
            eq["Pm0"], eq["Vt0R"], eq["Id0R"], eq["Iq0R"],
            1.0 / eq["M"], np.concatenate([dv_n_cl["b"], eq["bC"]]),
            dv_n_cl["Cd"], kg_n_cl, tg_n_cl, mode="2state", P_batch=Pbn_c, H=4.0, dt=4e-3, save_every=10,
            Yred_fault=(fk[0] if fk is not None else None),
            Mrec_fault=(fk[1] if fk is not None else None),
            fault_dur=(float(ev["fault_dur"]) if fk is not None else 0.0),
        )
        cb = coi_ref(rd_bn, eq["M"])
        Mc = [np.column_stack([((cb[:, i * 6 + 2 * j, :] - cb[:, i * 6 + 2 * j + 1, :]) / (2.0 * h)).ravel() for j in range(3)]) for i in range(nR_n)]
        M_evaln.append([J.T @ J for J in Mc])
    t_fd_npcc_meval_s = time.perf_counter() - t_fd_npcc_meval0

    certn = solve_convex_minimax_oed(H_candn, M_evaln, nR_n, [2, 3, 4], lam_prior=LAM_PRIOR, fw_iters=300)

    # End-to-End O(1)-in-Ng Adjoint-Sketched OED (R=16) on NPCC
    t_sk_npcc0 = time.perf_counter()
    M_evaln_sk = []
    for ev in evaln_evs:
        eq = eq_n[ev["id"]]
        fk = npcc_fault_kron.get(ev["id"])
        _, _, gx, gk, gT, _, _, _ = adjoint_hutchinson_heun(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["EqR0"], eq["EdR0"], eq["Emag"],
            eq["Pm0"], eq["Vt0R"], eq["Id0R"], eq["Iq0R"],
            1.0 / eq["M"], np.concatenate([dv_n_cl["b"], eq["bC"]]),
            dv_n_cl["Cd"], kg_n_cl, tg_n_cl, pq_n_cl, eq["M"],
            R_p=16, seed=42, H=4.0, dt=4e-3, save_every=10,
            Yred_fault=(fk[0] if fk is not None else None),
            Mrec_fault=(fk[1] if fk is not None else None),
            fault_dur=(float(ev["fault_dur"]) if fk is not None else 0.0),
        )
        M_evaln_sk.append([(np.stack([gx[:, i], gk[:, i], gT[:, i]], axis=-1).T @
                            np.stack([gx[:, i], gk[:, i], gT[:, i]], axis=-1)) / 16.0 for i in range(nR_n)])
    t_sk_npcc_s = time.perf_counter() - t_sk_npcc0
    certn_sk = solve_convex_minimax_oed(H_candn, M_evaln_sk, nR_n, [2, 3, 4], lam_prior=LAM_PRIOR, fw_iters=300)
    npcc_oed_sk_out = {
        "R_probes": 16,
        "n_eval": len(evaln_evs),
        "fd_meval_s": round(t_fd_npcc_meval_s, 2),
        "sketched_meval_s": round(t_sk_npcc_s, 2),
        "speedup_x": round(t_fd_npcc_meval_s / max(t_sk_npcc_s, 1e-6), 2),
        "by_k": {
            str(k): {
                "sel_fd": [candn_ids[i] for i in certn[k]["sel_exch"]],
                "sel_sketched": [candn_ids[i] for i in certn_sk[k]["sel_exch"]],
                "exact_match": bool(sorted(certn[k]["sel_exch"]) == sorted(certn_sk[k]["sel_exch"])),
                "gap_fd_pct": certn[k]["gap_exch_pct"],
                "gap_sketched_pct": certn_sk[k]["gap_exch_pct"],
            }
            for k in (2, 3, 4)
        },
    }
    print(f"  NPCC Sketched OED (R=16): {t_sk_npcc_s:.2f}s vs FD {t_fd_npcc_meval_s:.2f}s ({npcc_oed_sk_out['speedup_x']}x) | "
          f"{npcc_oed_sk_out['by_k']}", flush=True)

    def eval_oed_npcc(sel_ids: list[str], n_seeds: int = 5, seed_base: int = 0) -> float:
        mods = []
        for s in range(n_seeds):
            tr_gt = []
            for j, cid in enumerate(sel_ids):
                ev_raw = evn_map[cid]
                gt_r = gtR_of_npcc(ev_raw)
                gt_r["n_gen"] = nR_n
                tr_gt.append(add_pmu_noise(gt_r, 1e-3, seed=seed_base + 50 * s + j))
            dv = identify_device_weak(tr_gt, use_recon_eq=True)
            pq = identify_qaxis_quotient_map(prep_closure_blocks(tr_gt, True), 6.0, SIG_OBS_MAP, SIG_PRIOR_LOG,
                                             ftol=1e-9, gtol=1e-5, maxiter=80)
            mods.append((dv, pq))
        K = len(mods)
        b_b = np.stack([np.concatenate([dv["b"], eq_n["L_1_2"]["bC"]]) for dv, _ in mods], axis=0)
        Cd_b = np.stack([dv["Cd"] for dv, _ in mods], axis=0)
        P_b = np.stack([pq for _, pq in mods], axis=0)
        err_acc = np.zeros((K, len(evaln_evs)))
        for e_i, ev in enumerate(evaln_evs):
            eq = eq_n[ev["id"]]
            fk = npcc_fault_kron.get(ev["id"])
            rt, rd_b = rollout_batch(
                eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["EqR0"], eq["EdR0"], eq["Emag"],
                eq["Pm0"], eq["Vt0R"], eq["Id0R"], eq["Iq0R"],
                1.0 / eq["M"], b_b, Cd_b, kg_n_cl, tg_n_cl,
                mode="2state", P_batch=P_b, H=4.0, dt=4e-3, save_every=10,
                Yred_fault=(fk[0] if fk is not None else None),
                Mrec_fault=(fk[1] if fk is not None else None),
                fault_dur=(float(ev["fault_dur"]) if fk is not None else 0.0),
            )
            dg = np.concatenate([ev["R"]["delta"], ev["C"]["delta"]], axis=1)
            dt_t = np.column_stack([np.interp(rt, ev["t"], dg[:, i]) for i in range(eq["nR"] + eq["nC"])])
            cp_b = coi_ref(rd_b, eq["M"])
            ct = coi_ref(dt_t, eq["M"])
            err_acc[:, e_i] = np.degrees(np.max(np.abs(cp_b - ct[:, None, :]), axis=(0, 2)))
        return float(np.mean(err_acc))

    local_corner_err = eval_oed_npcc(["L_1_2", "L_5_6"], n_seeds=5, seed_base=9000)
    oed_n_res = {
        "n_cand": len(candn_evs), "n_eval": len(evaln_evs), "n_seeds": 5,
        "cand_ids": candn_ids,
        "local_corner_L12_L56_deg": round(local_corner_err, 3),
        "k_values": [2, 3, 4],
        "goal_exch_deg": [], "d_optimal_deg": [], "certificates": {},
        "sketched_r16": npcc_oed_sk_out,
    }
    for k in (2, 3, 4):
        ck = certn[k]
        oed_n_res["certificates"][str(k)] = ck
        ex_ = eval_oed_npcc([candn_ids[i] for i in ck["sel_exch"]], n_seeds=5, seed_base=2000 * k)
        ed = ex_ if sorted(ck["sel_dopt"]) == sorted(ck["sel_exch"]) else eval_oed_npcc([candn_ids[i] for i in ck["sel_dopt"]], n_seeds=5, seed_base=2000 * k)
        oed_n_res["goal_exch_deg"].append(round(ex_, 3))
        oed_n_res["d_optimal_deg"].append(round(ed, 3))
        print(f"  NPCC k={k} [{time.time()-t0:.1f}s]: gap<={ck['gap_exch_pct']:.1f}% | exch={ex_:.3f}d | dopt={ed:.3f}d | local_k2={local_corner_err:.3f}d", flush=True)

    # ======================================================================
    # 5) NPCC M12 Per-Direction Gains (canonical 3-fold LOO)
    # ======================================================================
    print("\n=== 5) NPCC M12 Per-Direction Noise Gains (all 27 GENROU, 3 folds) ===", flush=True)
    canon_n = ["L_1_2", "L_2_33", "L_5_6"]
    npcc_m12 = {}
    for tid in canon_n:
        tr_evs = [evn_map[e] for e in canon_n if e != tid]
        gt_raw = [gtR_of_npcc(e) for e in tr_evs]
        bl_n = prep_closure_blocks(gt_raw, use_recon_eq=False)
        dv_n = identify_device_weak(gt_raw, use_recon_eq=False)
        pq_r = identify_qaxis_raw(bl_n)
        pq_q = identify_qaxis_quotient(bl_n, Tdo_fixed=6.0)
        Pm0_n = [eq_n[e["id"]]["Pm0"] for e in tr_evs]
        kg_n, tg_n = fit_pm_governor(tr_evs, Pm0_n)
        eq_te = eq_n[tid]
        row_t = {}
        for pmode, pq_cur, pdim in [("raw_4param", pq_r, 4), ("quotient_3param", pq_q, 3)]:
            Jy_l = jac_y_4param(bl_n, pq_cur) if pdim == 4 else jac_y_3param(bl_n, pq_cur, 6.0)
            Pb = np.tile(pq_cur[None], (nR_n * 2 * pdim, 1, 1))
            for i in range(nR_n):
                if pdim == 4:
                    lx = np.log(pq_cur[i])
                    for j in range(4):
                        lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
                        Pb[i * 8 + 2 * j, i] = np.exp(lp); Pb[i * 8 + 2 * j + 1, i] = np.exp(lm)
                else:
                    lx = np.log([pq_cur[i, 1] / 6.0, pq_cur[i, 2] / 6.0, pq_cur[i, 3]])
                    for j in range(3):
                        lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
                        ep, em = np.exp(lp), np.exp(lm)
                        Pb[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
                        Pb[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
            _, rd_b = rollout_batch(
                eq_te["Yred_post"], eq_te["Mrec_post"], eq_te["d0"], eq_te["EqR0"], eq_te["EdR0"], eq_te["Emag"],
                eq_te["Pm0"], eq_te["Vt0R"], eq_te["Id0R"], eq_te["Iq0R"],
                1.0 / eq_te["M"], np.concatenate([dv_n["b"], eq_te["bC"]]),
                dv_n["Cd"], kg_n, tg_n, mode="2state", P_batch=Pb, H=4.0, dt=2e-3, save_every=10,
            )
            cb = coi_ref(rd_b, eq_te["M"])
            JF_l = [np.column_stack([(cb[:, i * 2 * pdim + 2 * j, i] - cb[:, i * 2 * pdim + 2 * j + 1, i]) / (2.0 * h) for j in range(pdim)]) for i in range(nR_n)]
            gm = gamma_from_jacs(JF_l, Jy_l, lam=0.0)
            row_t[pmode] = {
                "fim_cond_med": float(f"{gm['fim_cond_med']:.2e}"),
                "g_k_med_deg": [round(float(np.degrees(x)), 2) for x in gm["gk_med"]],
                "ratio_last_over_first": round(float(gm["gk_med"][-1] / max(gm["gk_med"][0], 1e-12)), 2),
                "gamma_2_med_deg": round(gm["gamma_med_deg"], 2),
                "naive_med_deg": round(gm["naive_med_deg"], 1),
                "tightness_x": round(float(gm["naive_med_deg"] / max(gm["gamma_med_deg"], 1e-9)), 1),
            }
        npcc_m12[tid] = row_t
        print(f"  {tid}: {row_t}", flush=True)

    # ======================================================================
    # 3b) Closed-Loop NPCC OED k=2 Forecastability via Exact-JVP Hutch++ (R=16)
    # ======================================================================
    tr_n_oed_ids = ["L_17_20", "L_53_55"]
    print(f"\n=== 3b) Closed-Loop NPCC OED k=2 ({tr_n_oed_ids}) Forecastability via JVP-Hutch++ (R=16) ===", flush=True)
    tr_n_oed = [evn_map[k] for k in tr_n_oed_ids]
    te_n_oed = [e for e in evn if e["id"] not in set(tr_n_oed_ids)]
    gt_rn_oed = [gtR_of_npcc(e) for e in tr_n_oed]
    dv_n_oed = identify_device_weak(gt_rn_oed, use_recon_eq=False)
    bl_n_oed = prep_closure_blocks(gt_rn_oed, use_recon_eq=False)
    pq_n_oed = identify_qaxis_quotient_map(bl_n_oed, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG)
    kg_n_oed, tg_n_oed = fit_pm_governor(tr_n_oed, [eq_n[e["id"]]["Pm0"] for e in tr_n_oed])
    Jy_n_oed = jac_y_3param(bl_n_oed, pq_n_oed, Tdo_fixed=6.0)
    Pn_post_oed = [(SIG_OBS_MAP ** 2) * np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy_n_oed]

    rows_n_oed = []
    for idx, ev in enumerate(te_n_oed):
        eq = eq_n[ev["id"]]
        Yrf, Mrf, fd = None, None, 0.0
        if ev["kind"] == "bus_fault":
            if ev["id"] not in npcc_fault_kron:
                npcc_fault_kron[ev["id"]] = build_npcc_fault_kron(ev)
            Yrf, Mrf = npcc_fault_kron[ev["id"]]
            fd = float(ev["fault_dur"])
        rt, rd = rollout_batch(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["EqR0"], eq["EdR0"], eq["Emag"],
            eq["Pm0"], eq["Vt0R"], eq["Id0R"], eq["Iq0R"],
            1.0 / eq["M"], np.concatenate([dv_n_oed["b"], eq["bC"]]), dv_n_oed["Cd"],
            kg_n_oed, tg_n_oed, mode="2state", P_batch=pq_n_oed[None], H=4.0, dt=4e-3, save_every=5,
            Yred_fault=Yrf, Mrec_fault=Mrf, fault_dur=fd,
        )
        d_gt = np.concatenate([ev["R"]["delta"], ev["C"]["delta"]], axis=1)
        dt_t = np.column_stack([np.interp(rt, ev["t"], d_gt[:, i]) for i in range(eq["nR"] + eq["nC"])])
        mt = coi_metrics(rd[:, 0, :], dt_t, eq["M"])
        vp, _ = adjoint_hutchpp_heun(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["EqR0"], eq["EdR0"], eq["Emag"],
            eq["Pm0"], eq["Vt0R"], eq["Id0R"], eq["Iq0R"],
            1.0 / eq["M"], np.concatenate([dv_n_oed["b"], eq["bC"]]), dv_n_oed["Cd"],
            kg_n_oed, tg_n_oed, pq_n_oed, Pn_post_oed, eq["M"],
            R_p=16, seed=42, H=4.0, dt=4e-3, save_every=5,
            Yred_fault=Yrf, Mrec_fault=Mrf, fault_dur=fd,
        )
        rows_n_oed.append({
            "id": ev["id"], "kind": ev["kind"],
            "err_clean_deg": round(mt["max_deg"], 4),
            "nrmse_clean_pct": round(mt["nrmse_pct"], 4),
            "a_pred_deg": round(mt["a_pred_deg"], 4),
            "gamma_post_deg": round(float(np.degrees(np.sqrt(max(vp, 0.0)))), 6),
        })
    arr_ec_no = np.array([r["err_clean_deg"] for r in rows_n_oed])
    arr_ap_no = np.array([r["a_pred_deg"] for r in rows_n_oed])
    arr_gp_no = np.array([r["gamma_post_deg"] for r in rows_n_oed])
    arr_k_no = np.array([r["kind"] for r in rows_n_oed])
    beta_pre_no = float(np.median(arr_ap_no) / max(np.median(arr_gp_no), 1e-12))
    arr_w_no = np.sqrt(arr_ap_no ** 2 + (beta_pre_no * arr_gp_no) ** 2)
    corrs_n_oed = {
        "train_ids": tr_n_oed_ids,
        "n_events": len(rows_n_oed),
        "beta_pre": round(beta_pre_no, 3),
        "med_gpost_deg": round(float(np.median(arr_gp_no)), 5),
        "med_err_deg": round(float(np.median(arr_ec_no)), 3),
        "all_clean": {
            "A_pred": round(float(spearmanr(arr_ec_no, arr_ap_no).statistic), 3),
            "gamma_post": round(float(spearmanr(arr_ec_no, arr_gp_no).statistic), 3),
            "composite_w": round(float(spearmanr(arr_ec_no, arr_w_no).statistic), 3),
        },
        "by_class": {
            cls: {
                "n": int(np.sum(arr_k_no == cls)),
                "A_pred": round(float(spearmanr(arr_ec_no[arr_k_no == cls], arr_ap_no[arr_k_no == cls]).statistic), 3),
                "gamma_post": round(float(spearmanr(arr_ec_no[arr_k_no == cls], arr_gp_no[arr_k_no == cls]).statistic), 3),
            }
            for cls in ("line_trip", "bus_fault") if np.sum(arr_k_no == cls) >= 5
        },
    }
    print(f"  NPCC OED k=2 corrs: med_gpost={corrs_n_oed['med_gpost_deg']:.5f}d (vs corner {float(np.median(arr_gp_n)):.5f}d) | {corrs_n_oed['all_clean']}", flush=True)

    # Save JSON + NPZ cache for conformal transfer & figures
    np.savez(
        os.path.join(SCRIPT_DIR, "cache_forecastability.npz"),
        ids_39=np.array([r["id"] for r in rows_39]),
        kinds_39=np.array([r["kind"] for r in rows_39]),
        err_clean_39=arr_ec39, err_noisy_39=arr_en39,
        a_pred_39=arr_ap39, gamma_post_39=arr_gp39,
        ids_npcc=np.array([r["id"] for r in rows_n]),
        kinds_npcc=np.array([r["kind"] for r in rows_n]),
        err_clean_npcc=arr_en_p, a_pred_npcc=arr_ap_n, gamma_post_npcc=arr_gp_n,
        ids_npcc_oed=np.array([r["id"] for r in rows_n_oed]),
        kinds_npcc_oed=arr_k_no,
        err_clean_npcc_oed=arr_ec_no, a_pred_npcc_oed=arr_ap_no, gamma_post_npcc_oed=arr_gp_no,
    )
    out = {
        "map_hyperparams": {"sigma_obs": SIG_OBS_MAP, "sigma_log_prior": SIG_PRIOR_LOG, "lam_prior": round(LAM_PRIOR, 8)},
        "adjoint_benchmark": adj_bench,
        "ieee39_correlations": corrs_39,
        "ieee39_gonogo": gonogo_39,
        "npcc_correlations": corrs_n,
        "npcc_oed_correlations": corrs_n_oed,
        "npcc_gonogo": gonogo_n,
        "ieee39_goal_oriented_oed": oed39_res,
        "npcc_goal_oriented_oed": oed_n_res,
        "npcc_m12_gains": npcc_m12,
        "ieee39_events_table": rows_39,
        "npcc_events_table": rows_n,
    }
    p_out = os.path.join(SCRIPT_DIR, "results_forecastability.json")
    with open(p_out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {p_out} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
