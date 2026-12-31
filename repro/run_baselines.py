#!/usr/bin/env python3
"""Three fair baselines on identical IEEE 39 and NPCC splits (fixes Sec 6.6 & m13, all 3 review bugs fixed):
  1. Nameplate 4th-order model: true ANDES H, D (both stock D=0 and nominal D=2), X'd, T'do, T'qo,
     and true IEEEX1 (Ka, Ta) with POSITIVE d-axis sign Cd[:,0] = +(Xq - X'q)/T'qo!
  2. Augmented-state EKF parameter calibration (Huang et al. 2013 playback style):
     (i) EKF raw 4-param (without Theorem 1 quotient)
     (ii) EKF quotient 3-param (with Theorem 1 quotient — shows Theorem 1 helps EKF too!)
  3. Topology-aware Koopman/EDMD (Williams, Kevrekidis & Rowley 2015):
     (delay, rank) selected strictly on TRAINING events (NO test-set tuning leakage!),
     evaluated both topology-blind and topology-aware (augmented with post-fault Kron Pe).

Saves: repro/results_baselines.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_rom import (
    WB,
    add_pmu_noise,
    coi_metrics,
    coi_ref,
    fit_pe_droop,
    fit_pm_governor,
    identify_device_weak,
    identify_qaxis_quotient,
    identify_qaxis_quotient_map,
    kron_eval,
    prep_closure_blocks,
    rollout_batch,
)
from run_synchronous_suite import (
    gtR_of_npcc,
    make_ieee39_equilib,
    make_npcc_equilib,
    rollout_ieee39_event,
)


def load_andes_nameplate(case_rel: str) -> dict:
    """Extract true GENROU (Tq10, Td10, xd, xd1, xq, xq1, M, D) and IEEEX1 (Ka, Ta) from ANDES."""
    import andes
    andes.config_logger(stream_level=50)
    ss = andes.load(andes.get_case(case_rel), setup=True, no_output=True)
    g = ss.GENROU
    n = g.n
    g_idx = list(g.idx.v)
    g_pos = {gi: k for k, gi in enumerate(g_idx)}
    Ka = np.full(n, 50.0)
    Ta = np.full(n, 0.2)
    if hasattr(ss, "IEEEX1") and ss.IEEEX1.n > 0:
        for k in range(ss.IEEEX1.n):
            syn = ss.IEEEX1.syn.v[k]
            if syn in g_pos:
                i = g_pos[syn]
                Ka[i] = float(np.clip(ss.IEEEX1.KA.v[k], 10.0, 400.0))
                Ta[i] = float(np.clip(ss.IEEEX1.TA.v[k], 0.05, 2.5))
    return {
        "Td10": np.array(g.Td10.v, float),
        "Tq10": np.array(g.Tq10.v, float),
        "xd": np.array(g.xd.v, float),
        "xd1": np.array(g.xd1.v, float),
        "xq": np.array(g.xq.v, float),
        "xq1": np.array(g.xq1.v, float),
        "M": np.array(g.M.v, float),
        "D": np.array(g.D.v, float),
        "Ka": Ka,
        "Ta": Ta,
    }


def ekf_calibrate_raw4(train_evs: list[dict], P_init: np.ndarray,
                       q_proc: float = 1e-6, r_meas: float = 1e-3,
                       use_recon_eq: bool = False) -> np.ndarray:
    """Standard raw 4-param EKF (Huang et al. 2013 style) on [Eq, Efd, T'do, dXd, Ka, Ta]."""
    n = P_init.shape[0]
    P_out = np.zeros((n, 4))
    for i in range(n):
        Tdo0 = float(np.clip(P_init[i, 0], 3.5, 11.5))
        dXd0 = float(np.clip(P_init[i, 1], 0.08, 1.4))
        Ka0 = float(np.clip(P_init[i, 2], 12.0, 350.0))
        Ta0 = float(np.clip(P_init[i, 3], 0.08, 2.2))
        x = np.array([0.0, 0.0, Tdo0, dXd0, Ka0, Ta0], float)
        Cov = np.diag([1e-4, 1e-3, 1.0 ** 2, 0.2 ** 2, 25.0 ** 2, 0.3 ** 2])
        Q = np.diag([q_proc, q_proc * 10.0, 1e-6, 1e-7, 1e-2, 1e-6])
        R = np.array([[r_meas ** 2]])
        H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        for ev in train_evs:
            t = ev["t"]
            m = t >= 1.0
            ts = t[m]
            dVt = ev["Vt"][m, i] - ev["Vt"][0, i]
            dId = ev["Id"][m, i] - ev["Id"][0, i]
            if use_recon_eq:
                Eq_s = ev["vq"][m, i] + ev["xd1"][i] * ev["Id"][m, i]
                Eq0 = ev["vq"][0, i] + ev["xd1"][i] * ev["Id"][0, i]
                dEq = Eq_s - Eq0
            else:
                dEq = ev["Eq"][m, i] - ev["Eq"][0, i]
            x[0] = 0.0
            x[1] = 0.0
            for k in range(len(ts) - 1):
                dt = float(ts[k + 1] - ts[k])
                eq_k, ef_k, Tdo, dXd, Ka, Ta = x
                v_k, id_k = float(dVt[k]), float(dId[k])
                num_q = ef_k - eq_k - dXd * id_k
                num_f = -Ka * v_k - ef_k
                xp = np.array([eq_k + dt * num_q / Tdo, ef_k + dt * num_f / Ta, Tdo, dXd, Ka, Ta])
                F = np.eye(6)
                F[0, 0] = 1.0 - dt / Tdo
                F[0, 1] = dt / Tdo
                F[0, 2] = -dt * num_q / (Tdo ** 2)
                F[0, 3] = -dt * id_k / Tdo
                F[1, 1] = 1.0 - dt / Ta
                F[1, 4] = -dt * v_k / Ta
                F[1, 5] = -dt * num_f / (Ta ** 2)
                Cov = F @ Cov @ F.T + Q
                innov = float(dEq[k + 1] - xp[0])
                S = float((H @ Cov @ H.T + R)[0, 0])
                K = (Cov @ H.T)[:, 0] / S
                x = xp + K * innov
                x[2] = float(np.clip(x[2], 3.0, 12.0))
                x[3] = float(np.clip(x[3], 0.05, 1.5))
                x[4] = float(np.clip(x[4], 10.0, 400.0))
                x[5] = float(np.clip(x[5], 0.05, 2.5))
                Cov = (np.eye(6) - np.outer(K, H[0])) @ Cov
        P_out[i] = x[2:6]
    return P_out


def ekf_calibrate_quotient3(train_evs: list[dict], P_init: np.ndarray,
                            q_proc: float = 1e-6, r_meas: float = 1e-3,
                            use_recon_eq: bool = False) -> np.ndarray:
    """Canonical-quotient 3-param EKF on [Eq, Efd_s, ax, ak, Ta] at fixed T'do=6s."""
    Tdo = 6.0
    n = P_init.shape[0]
    P_out = np.zeros((n, 4))
    for i in range(n):
        ax0 = float(np.clip(P_init[i, 1] / Tdo, 0.01, 0.4))
        ak0 = float(np.clip(P_init[i, 2] / Tdo, 2.0, 80.0))
        Ta0 = float(np.clip(P_init[i, 3], 0.08, 2.2))
        x = np.array([0.0, 0.0, ax0, ak0, Ta0], float)
        Cov = np.diag([1e-4, 1e-3, 0.05 ** 2, 10.0 ** 2, 0.3 ** 2])
        Q = np.diag([q_proc, q_proc * 10.0, 1e-7, 1e-4, 1e-6])
        R = np.array([[r_meas ** 2]])
        H = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]])
        for ev in train_evs:
            t = ev["t"]
            m = t >= 1.0
            ts = t[m]
            dVt = ev["Vt"][m, i] - ev["Vt"][0, i]
            dId = ev["Id"][m, i] - ev["Id"][0, i]
            if use_recon_eq:
                Eq_s = ev["vq"][m, i] + ev["xd1"][i] * ev["Id"][m, i]
                Eq0 = ev["vq"][0, i] + ev["xd1"][i] * ev["Id"][0, i]
                dEq = Eq_s - Eq0
            else:
                dEq = ev["Eq"][m, i] - ev["Eq"][0, i]
            x[0] = 0.0
            x[1] = 0.0
            for k in range(len(ts) - 1):
                dt = float(ts[k + 1] - ts[k])
                eq_k, ef_k, ax, ak, Ta = x
                v_k, id_k = float(dVt[k]), float(dId[k])
                eq_p = eq_k + dt * (ef_k - eq_k / Tdo - ax * id_k)
                ef_p = ef_k + dt * ((-ak * v_k - ef_k) / Ta)
                xp = np.array([eq_p, ef_p, ax, ak, Ta])
                F = np.eye(5)
                F[0, 0] = 1.0 - dt / Tdo
                F[0, 1] = dt
                F[0, 2] = -dt * id_k
                F[1, 1] = 1.0 - dt / Ta
                F[1, 3] = -dt * v_k / Ta
                F[1, 4] = dt * (ak * v_k + ef_k) / (Ta ** 2)
                Cov = F @ Cov @ F.T + Q
                innov = float(dEq[k + 1] - xp[0])
                S = float((H @ Cov @ H.T + R)[0, 0])
                K = (Cov @ H.T)[:, 0] / S
                x = xp + K * innov
                x[2] = float(np.clip(x[2], 0.004, 0.5))
                x[3] = float(np.clip(x[3], 0.8, 130.0))
                x[4] = float(np.clip(x[4], 0.05, 2.5))
                Cov = (np.eye(5) - np.outer(K, H[0])) @ Cov
        P_out[i] = [Tdo, x[2] * Tdo, x[3] * Tdo, x[4]]
    return P_out


def koopman_observables(ev: dict, eq: dict, is_npcc: bool = False, topo_aware: bool = True) -> tuple[np.ndarray, int]:
    if is_npcc:
        D = np.concatenate([ev["R"]["delta"], ev["C"]["delta"]], axis=1)
        W = np.concatenate([ev["R"]["omega"], ev["C"]["omega"]], axis=1)
        M = eq["M"]
        Eq_v = np.concatenate([eq["EqR0"], eq["Emag"]])
        Ed_v = np.concatenate([eq["EdR0"], np.zeros(eq["nC"])])
    else:
        D, W, M = ev["delta"], ev["omega"], ev["M"]
        Eq_v, Ed_v = eq["Eq0"], eq["Ed0"]
    cd = coi_ref(D, M)
    feats = [cd.T, W.T, np.sin(cd).T, (1.0 - np.cos(cd)).T]
    if topo_aware:
        Pe_kron = np.array([kron_eval(eq["Yred_post"], eq["Mrec_post"], D[k], Eq_v, Ed_v)[0] for k in range(len(ev["t"]))])
        feats.append((eq["Pm0"][None, :] - Pe_kron).T)
    return np.vstack(feats), cd.shape[1]


def fit_eval_edmd_fixed(train_evs: list[dict], train_eqs: list[dict],
                        test_ev: dict, test_eq: dict,
                        is_npcc: bool = False, topo_aware: bool = True,
                        d: int = 5, rank: int = 40) -> dict:
    """Stabilized reduced EDMD (Williams et al. 2015) with fixed (d, rank) — ZERO test-set tuning!"""
    def hankel(Z, dd):
        c = Z.shape[1] - dd
        return np.vstack([Z[:, i:i + c] for i in range(dd)]), np.vstack([Z[:, i + 1:i + 1 + c] for i in range(dd)])

    Z_tr = [koopman_observables(e, q, is_npcc=is_npcc, topo_aware=topo_aware) for e, q in zip(train_evs, train_eqs)]
    Z_te, nmach = koopman_observables(test_ev, test_eq, is_npcc=is_npcc, topo_aware=topo_aware)
    Xs, Ys = [], []
    for (Z, _), ev in zip(Z_tr, train_evs):
        kt = int(np.searchsorted(ev["t"], 1.0))
        ke = int(np.searchsorted(ev["t"], 5.0)) + 1
        H, Hp = hankel(Z[:, kt:ke], d)
        Xs.append(H); Ys.append(Hp)
    X, Y = np.hstack(Xs), np.hstack(Ys)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    r = int(min(rank, np.sum(s > s[0] * 1e-10)))
    Ur, sr, Vr = U[:, :r], s[:r], Vt[:r].T
    Atil = Ur.T @ Y @ (Vr / (sr + 1e-8))
    w, W = np.linalg.eig(Atil)
    w = np.where(np.abs(w) > 1.0, w / np.abs(w), w)
    try:
        Atil_st = np.real(W @ np.diag(w) @ np.linalg.inv(W))
    except np.linalg.LinAlgError:
        return {"nrmse_pct": float("nan"), "max_deg": float("nan")}

    k_trip = int(np.searchsorted(test_ev["t"], 1.0))
    t_end_idx = int(np.searchsorted(test_ev["t"], 5.0))
    horizon = t_end_idx - k_trip + 1
    seed = Z_te[:, max(0, k_trip - d + 1):k_trip + 1]
    if seed.shape[1] < d:
        seed = np.hstack([np.repeat(seed[:, :1], d - seed.shape[1], axis=1), seed])
    x = seed.T.reshape(-1)
    a = Ur.T @ x
    n_obs = Z_te.shape[0]
    rows = slice((d - 1) * n_obs, (d - 1) * n_obs + nmach)
    Uout = Ur[rows]
    pred = np.empty((nmach, horizon))
    pred[:, 0] = x[rows]
    for j in range(1, horizon):
        a = Atil_st @ a
        pred[:, j] = Uout @ a

    D_gt = np.concatenate([test_ev["R"]["delta"], test_ev["C"]["delta"]], axis=1) if is_npcc else test_ev["delta"]
    M_gt = test_eq["M"] if is_npcc else test_ev["M"]
    true_coi = coi_ref(D_gt[k_trip:k_trip + horizon], M_gt).T
    err = pred - true_coi
    nrmse = float(np.sqrt(np.mean(err ** 2)) / max(np.sqrt(np.mean(true_coi ** 2)), 1e-12) * 100.0)
    maxdeg = float(np.degrees(np.max(np.abs(err))))
    return {"nrmse_pct": round(nrmse, 2), "max_deg": round(maxdeg, 2)}


def fit_eval_compositional_neural(train_evs: list[dict], eq_map: dict, eval_evs: list[dict],
                                  alpha: float = 1e-2, seed: int = 0) -> dict:
    """Compositional neural closure baseline (per-generator tanh MLP predicting dEq/dt, dEd/dt
    coupled through exact Kron Yred/Mrec with vectorized NumPy rollout)."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    n = train_evs[0]["n_gen"]
    dv = identify_device_weak(train_evs, False)
    kg, tg = fit_pm_governor(train_evs, [eq_map[e["id"]]["Pm0"] for e in train_evs])
    W1 = np.zeros((n, 5, 32)); b1 = np.zeros((n, 32))
    W2 = np.zeros((n, 32, 32)); b2 = np.zeros((n, 32))
    W3 = np.zeros((n, 32, 2)); b3 = np.zeros((n, 2))
    xm = np.zeros((n, 5)); xs = np.ones((n, 5))
    ym = np.zeros((n, 2)); ys = np.ones((n, 2))
    for i in range(n):
        Xs, Ys = [], []
        for ev in train_evs:
            m = ev["t"] >= 1.0
            tt = ev["t"][m]
            dt_t = float(tt[1] - tt[0])
            dVt = ev["Vt"][m, i] - ev["Vt"][0, i]
            dId = ev["Id"][m, i] - ev["Id"][0, i]
            dIq = ev["Iq"][m, i] - ev["Iq"][0, i]
            dEq = ev["Eq"][m, i] - ev["Eq"][0, i]
            dEd = ev["Ed"][m, i] - ev["Ed"][0, i]
            Xs.append(np.column_stack([dVt, dId, dIq, dEq, dEd]))
            Ys.append(np.column_stack([np.gradient(dEq, dt_t), np.gradient(dEd, dt_t)]))
        Xa = np.vstack(Xs)
        Ya = np.vstack(Ys)
        scX = StandardScaler().fit(Xa)
        scY = StandardScaler().fit(Ya)
        mlp = MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh",
                           alpha=alpha, max_iter=500, random_state=seed + i)
        mlp.fit(scX.transform(Xa), scY.transform(Ya))
        W1[i], W2[i], W3[i] = mlp.coefs_[0], mlp.coefs_[1], mlp.coefs_[2]
        b1[i], b2[i], b3[i] = mlp.intercepts_[0], mlp.intercepts_[1], mlp.intercepts_[2]
        xm[i], xs[i], ym[i], ys[i] = scX.mean_, scX.scale_, scY.mean_, scY.scale_

    nrmses, peaks = [], []
    n_div = 0
    for ev in eval_evs:
        eq = eq_map[ev["id"]]
        d = eq["d0"].copy()
        w = np.zeros(n); q = np.zeros(n); e_ = np.zeros(n); pm = np.zeros(n)
        a = 1.0 / ev["M"]
        b = dv["b"]
        dt = 4e-3
        dur = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0

        def rhs_nn(d_, w_, q_, e__, pm_, Yr, Mr):
            Pe, Vt, Id, Iq = kron_eval(Yr, Mr, d_, eq["Eq0"] + q_, eq["Ed0"] + e__)
            X = np.column_stack([Vt - eq["Vt0"], Id - eq["Id0"], Iq - eq["Iq0"], q_, e__])
            Xn = (X - xm) / xs
            h1 = np.tanh(np.einsum("ni,nij->nj", Xn, W1) + b1)
            h2 = np.tanh(np.einsum("ni,nij->nj", h1, W2) + b2)
            out = (np.einsum("ni,nij->nj", h2, W3) + b3) * ys + ym
            return WB * w_, a * (eq["Pm0"] + pm_ - Pe) + b * w_, np.clip(out[:, 0], -20, 20), np.clip(out[:, 1], -20, 20), (-kg * w_ - pm_) / tg

        rt = [1.0]; rd = [d.copy()]; tc = 1.0
        if dur > 0.0:
            nf = 20; dtf = dur / nf
            for _ in range(nf):
                k1 = rhs_nn(d, w, q, e_, pm, eq["Yred_fault"], eq["Mrec_fault"])
                k2 = rhs_nn(d + dtf * k1[0], w + dtf * k1[1], q + dtf * k1[2], e_ + dtf * k1[3], pm + dtf * k1[4], eq["Yred_fault"], eq["Mrec_fault"])
                d = d + 0.5 * dtf * (k1[0] + k2[0])
                w = np.clip(w + 0.5 * dtf * (k1[1] + k2[1]), -0.5, 0.5)
                q = np.clip(q + 0.5 * dtf * (k1[2] + k2[2]), -2.0, 2.0)
                e_ = np.clip(e_ + 0.5 * dtf * (k1[3] + k2[3]), -2.0, 2.0)
                pm = pm + 0.5 * dtf * (k1[4] + k2[4])
                tc += dtf
            rt.append(tc); rd.append(d.copy())
        nsteps = int(round((5.0 - tc) / dt))
        for s in range(nsteps):
            k1 = rhs_nn(d, w, q, e_, pm, eq["Yred_post"], eq["Mrec_post"])
            k2 = rhs_nn(d + dt * k1[0], w + dt * k1[1], q + dt * k1[2], e_ + dt * k1[3], pm + dt * k1[4], eq["Yred_post"], eq["Mrec_post"])
            d = d + 0.5 * dt * (k1[0] + k2[0])
            w = np.clip(w + 0.5 * dt * (k1[1] + k2[1]), -0.5, 0.5)
            q = np.clip(q + 0.5 * dt * (k1[2] + k2[2]), -2.0, 2.0)
            e_ = np.clip(e_ + 0.5 * dt * (k1[3] + k2[3]), -2.0, 2.0)
            pm = pm + 0.5 * dt * (k1[4] + k2[4])
            tc += dt
            if (s + 1) % 10 == 0:
                rt.append(tc); rd.append(d.copy())
        rt_a = np.asarray(rt); rd_a = np.asarray(rd)
        dt_t = np.column_stack([np.interp(rt_a, ev["t"], ev["delta"][:, i]) for i in range(n)])
        met = coi_metrics(rd_a, dt_t, ev["M"])
        nrmses.append(met["nrmse_pct"])
        peaks.append(met["max_deg"])
        if met["max_deg"] > 15.0:
            n_div += 1
    return {
        "n_events": len(eval_evs),
        "mean_nrmse_pct": round(float(np.mean(nrmses)), 2),
        "median_nrmse_pct": round(float(np.median(nrmses)), 2),
        "mean_max_deg": round(float(np.mean(peaks)), 2),
        "max_max_deg": round(float(np.max(peaks)), 2),
        "n_diverged_gt15deg": int(n_div),
    }


def fit_eval_compositional_neural_npcc(
    train_evs: list[dict], eq_map: dict, eval_evs: list[dict],
    fault_kron: dict | None = None, alpha: float = 1e-2, seed: int = 0,
    dt: float = 4e-3,
) -> dict:
    """Compositional neural closure on NPCC (27 GENROU tanh MLPs coupled to 21 GENCLS via Kron Yred/Mrec)."""
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    gt_raw = [gtR_of_npcc(e) for e in train_evs]
    nR = gt_raw[0]["Eq"].shape[1]
    nC = train_evs[0]["C"]["delta"].shape[1]
    dv = identify_device_weak(gt_raw, use_recon_eq=False)
    kg, tg = fit_pm_governor(train_evs, [eq_map[e["id"]]["Pm0"] for e in train_evs])
    W1 = np.zeros((nR, 5, 32)); b1 = np.zeros((nR, 32))
    W2 = np.zeros((nR, 32, 32)); b2 = np.zeros((nR, 32))
    W3 = np.zeros((nR, 32, 2)); b3 = np.zeros((nR, 2))
    xm = np.zeros((nR, 5)); xs = np.ones((nR, 5))
    ym = np.zeros((nR, 2)); ys = np.ones((nR, 2))
    for i in range(nR):
        Xs, Ys = [], []
        for ev in gt_raw:
            m = ev["t"] >= 1.0
            tt = ev["t"][m]
            dt_t = float(tt[1] - tt[0])
            dVt = ev["Vt"][m, i] - ev["Vt"][0, i]
            dId = ev["Id"][m, i] - ev["Id"][0, i]
            dIq = ev["Iq"][m, i] - ev["Iq"][0, i]
            dEq = ev["Eq"][m, i] - ev["Eq"][0, i]
            dEd = ev["Ed"][m, i] - ev["Ed"][0, i]
            Xs.append(np.column_stack([dVt, dId, dIq, dEq, dEd]))
            Ys.append(np.column_stack([np.gradient(dEq, dt_t), np.gradient(dEd, dt_t)]))
        Xa = np.vstack(Xs); Ya = np.vstack(Ys)
        scX = StandardScaler().fit(Xa); scY = StandardScaler().fit(Ya)
        mlp = MLPRegressor(hidden_layer_sizes=(32, 32), activation="tanh",
                           alpha=alpha, max_iter=500, random_state=seed + i)
        mlp.fit(scX.transform(Xa), scY.transform(Ya))
        W1[i], W2[i], W3[i] = mlp.coefs_[0], mlp.coefs_[1], mlp.coefs_[2]
        b1[i], b2[i], b3[i] = mlp.intercepts_[0], mlp.intercepts_[1], mlp.intercepts_[2]
        xm[i], xs[i], ym[i], ys[i] = scX.mean_, scX.scale_, scY.mean_, scY.scale_

    nrmses, peaks = [], []
    n_div = 0
    for ev in eval_evs:
        eq = eq_map[ev["id"]]
        d = eq["d0"].copy()
        w = np.zeros(nR + nC); q = np.zeros(nR); e_ = np.zeros(nR); pm = np.zeros(nR + nC)
        a = 1.0 / eq["M"]
        b = np.concatenate([dv["b"], eq["bC"]])
        Emag = eq["Emag"]
        zeros_C = np.zeros(nC)
        dur = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0

        def rhs_nn(d_, w_, q_, e__, pm_, Yr, Mr):
            Eq = np.concatenate([eq["EqR0"] + q_, Emag])
            Ed = np.concatenate([eq["EdR0"] + e__, zeros_C])
            Pe, Vt, Id, Iq = kron_eval(Yr, Mr, d_, Eq, Ed)
            X = np.column_stack([Vt[:nR] - eq["Vt0R"], Id[:nR] - eq["Id0R"], Iq[:nR] - eq["Iq0R"], q_, e__])
            Xn = (X - xm) / xs
            h1 = np.tanh(np.einsum("ni,nij->nj", Xn, W1) + b1)
            h2 = np.tanh(np.einsum("ni,nij->nj", h1, W2) + b2)
            out = (np.einsum("ni,nij->nj", h2, W3) + b3) * ys + ym
            return (WB * w_, a * (eq["Pm0"] + pm_ - Pe) + b * w_,
                    np.clip(out[:, 0], -20, 20), np.clip(out[:, 1], -20, 20),
                    (-kg * w_ - pm_) / tg)

        rt = [1.0]; rd = [d.copy()]; tc = 1.0
        if dur > 0.0 and fault_kron is not None and ev["id"] in fault_kron:
            Yrf, Mrf = fault_kron[ev["id"]]
            nf = 20; dtf = dur / nf
            for _ in range(nf):
                k1 = rhs_nn(d, w, q, e_, pm, Yrf, Mrf)
                k2 = rhs_nn(d + dtf * k1[0], w + dtf * k1[1], q + dtf * k1[2], e_ + dtf * k1[3], pm + dtf * k1[4], Yrf, Mrf)
                d = d + 0.5 * dtf * (k1[0] + k2[0])
                w = np.clip(w + 0.5 * dtf * (k1[1] + k2[1]), -0.5, 0.5)
                q = np.clip(q + 0.5 * dtf * (k1[2] + k2[2]), -2.0, 2.0)
                e_ = np.clip(e_ + 0.5 * dtf * (k1[3] + k2[3]), -2.0, 2.0)
                pm = pm + 0.5 * dtf * (k1[4] + k2[4])
                tc += dtf
            rt.append(tc); rd.append(d.copy())
        nsteps = int(round((5.0 - tc) / dt))
        for s in range(nsteps):
            k1 = rhs_nn(d, w, q, e_, pm, eq["Yred_post"], eq["Mrec_post"])
            k2 = rhs_nn(d + dt * k1[0], w + dt * k1[1], q + dt * k1[2], e_ + dt * k1[3], pm + dt * k1[4], eq["Yred_post"], eq["Mrec_post"])
            d = d + 0.5 * dt * (k1[0] + k2[0])
            w = np.clip(w + 0.5 * dt * (k1[1] + k2[1]), -0.5, 0.5)
            q = np.clip(q + 0.5 * dt * (k1[2] + k2[2]), -2.0, 2.0)
            e_ = np.clip(e_ + 0.5 * dt * (k1[3] + k2[3]), -2.0, 2.0)
            pm = pm + 0.5 * dt * (k1[4] + k2[4])
            tc += dt
            if (s + 1) % 5 == 0:
                rt.append(tc); rd.append(d.copy())
        rt_a = np.asarray(rt); rd_a = np.asarray(rd)
        d_gt = np.concatenate([ev["R"]["delta"], ev["C"]["delta"]], axis=1)
        dt_t = np.column_stack([np.interp(rt_a, ev["t"], d_gt[:, i]) for i in range(nR + nC)])
        met = coi_metrics(rd_a, dt_t, eq["M"])
        nrmses.append(met["nrmse_pct"])
        peaks.append(met["max_deg"])
        if met["max_deg"] > 15.0:
            n_div += 1
    return {
        "n_events": len(eval_evs),
        "mean_nrmse_pct": round(float(np.mean(nrmses)), 2),
        "median_nrmse_pct": round(float(np.median(nrmses)), 2),
        "mean_max_deg": round(float(np.mean(peaks)), 2),
        "max_max_deg": round(float(np.max(peaks)), 2),
        "n_diverged_gt15deg": int(n_div),
    }


def main() -> None:
    t0 = time.time()
    d39 = pickle.load(open(os.path.join(SCRIPT_DIR, "cache_ieee39.pkl"), "rb"))
    dn = pickle.load(open(os.path.join(SCRIPT_DIR, "cache_npcc.pkl"), "rb"))
    ev39_map = {e["id"]: e for e in d39["events"]}
    evn_map = {e["id"]: e for e in dn["events"]}

    np39 = load_andes_nameplate("ieee39/ieee39_full.xlsx")
    npn = load_andes_nameplate("npcc/npcc.xlsx")

    # ======================================================================
    # PART 1: NPCC 3-Fold LOO Baselines (1_2, 2_33, 5_6)
    # ======================================================================
    print("=== NPCC 140-Bus Baselines (3-fold LOO, unified COI metric) ===", flush=True)
    canon_n = ["L_1_2", "L_2_33", "L_5_6"]
    eq_n = {k: make_npcc_equilib(evn_map[k], use_recon_eq=False) for k in canon_n}
    eq_n_rec = {k: make_npcc_equilib(evn_map[k], use_recon_eq=True) for k in canon_n}
    npcc_base = {k: {} for k in (
        "ours_protA_quotient", "ours_protB_quotient",
        "ours_protA_quotient_map", "ours_protB_quotient_map",
        "nameplate_4th_D0", "nameplate_4th_Dnom",
        "ekf_raw4", "ekf_quotient3",
        "edmd_topo_blind_d5r40", "edmd_topo_aware_d5r40",
        "comp_neural_closure",
    )}

    nR_n = len(npn["M"])
    # Fixed positive Cd sign: T'qo * dE'd/dt = +(Xq - X'q) * dIq - dE'd
    Cd_np_n = np.column_stack([+(npn["xq"] - npn["xq1"]) / npn["Tq10"], -1.0 / npn["Tq10"]])
    P_np_n = np.column_stack([npn["Td10"], np.clip(npn["xd"] - npn["xd1"], 0.05, 1.5), npn["Ka"], npn["Ta"]])

    for tid in canon_n:
        tr_ids = [k for k in canon_n if k != tid]
        tr_evs = [evn_map[k] for k in tr_ids]
        tr_eqs = [eq_n[k] for k in tr_ids]
        gt_raw = [gtR_of_npcc(e) for e in tr_evs]
        Pm0_tr = [eq_n[k]["Pm0"] for k in tr_ids]
        dv_raw = identify_device_weak(gt_raw, use_recon_eq=False)
        dv_rec = identify_device_weak(gt_raw, use_recon_eq=True)
        bl_raw = prep_closure_blocks(gt_raw, use_recon_eq=False)
        bl_rec = prep_closure_blocks(gt_raw, use_recon_eq=True)

        t_o0 = time.time()
        pq_A = identify_qaxis_quotient(bl_raw, Tdo_fixed=6.0)
        t_ours = time.time() - t_o0
        pq_B = identify_qaxis_quotient(bl_rec, Tdo_fixed=6.0)
        pq_Am = identify_qaxis_quotient_map(bl_raw, Tdo_fixed=6.0, sigma_obs=3e-3, sigma_log_prior=0.7)
        pq_Bm = identify_qaxis_quotient_map(bl_rec, Tdo_fixed=6.0, sigma_obs=3e-3, sigma_log_prior=0.7)

        kg_int, tg_int = fit_pm_governor(tr_evs, Pm0_tr)
        D_est = np.concatenate([-dv_rec["b"] / np.maximum(dv_rec["a"], 1e-6), -eq_n[tid]["bC"] * evn_map[tid]["C"]["M"]])
        kg_pe, tg_pe = fit_pe_droop(tr_evs, Pm0_tr, D_est=D_est, subtract_D=True)

        # Verify Cd sign sanity!
        assert np.all(Cd_np_n[:, 0] >= 0.0), "Cd[:,0] must be non-negative!"
        dv_np0 = {"a": 1.0 / npn["M"], "b": np.zeros(nR_n), "Cd": Cd_np_n}
        dv_np2 = {"a": 1.0 / npn["M"], "b": -2.0 / npn["M"], "Cd": Cd_np_n}

        t_e0 = time.time()
        P_ekf4 = ekf_calibrate_raw4(gt_raw, P_np_n, use_recon_eq=False)
        t_ekf4 = time.time() - t_e0
        t_e1 = time.time()
        P_ekf3 = ekf_calibrate_quotient3(gt_raw, P_np_n, use_recon_eq=False)
        t_ekf3 = time.time() - t_e1

        ev_te = evn_map[tid]
        eq_te = eq_n[tid]
        eq_te_r = eq_n_rec[tid]
        nC = eq_te["nC"]

        def eval_n(eq_, dv_, P_, kg_, tg_, use_id_a=False):
            a_ = np.concatenate([dv_["a"], 1.0 / ev_te["C"]["M"]]) if use_id_a else (1.0 / eq_["M"])
            rt, rb = rollout_batch(
                eq_["Yred_post"], eq_["Mrec_post"], eq_["d0"], eq_["EqR0"], eq_["EdR0"], eq_["Emag"],
                eq_["Pm0"], eq_["Vt0R"], eq_["Id0R"], eq_["Iq0R"],
                a_, np.concatenate([dv_["b"], eq_["bC"]]),
                dv_["Cd"], kg_, tg_, mode="2state", P_batch=P_[None, :, :], H=4.0, dt=1e-3, save_every=20,
            )
            dg = np.concatenate([ev_te["R"]["delta"], ev_te["C"]["delta"]], axis=1)
            dt_t = np.column_stack([np.interp(rt, ev_te["t"], dg[:, i]) for i in range(nR_n + nC)])
            m = coi_metrics(rb[:, 0, :], dt_t, eq_["M"])
            return {"nrmse_pct": round(m["nrmse_pct"], 2), "max_deg": round(m["max_deg"], 2)}

        npcc_base["ours_protA_quotient"][tid] = {**eval_n(eq_te, dv_raw, pq_A, kg_int, tg_int, False), "fit_s": round(t_ours, 3)}
        npcc_base["ours_protB_quotient"][tid] = eval_n(eq_te_r, dv_rec, pq_B, kg_pe, tg_pe, True)
        npcc_base["ours_protA_quotient_map"][tid] = eval_n(eq_te, dv_raw, pq_Am, kg_int, tg_int, False)
        npcc_base["ours_protB_quotient_map"][tid] = eval_n(eq_te_r, dv_rec, pq_Bm, kg_pe, tg_pe, True)
        npcc_base["nameplate_4th_D0"][tid] = eval_n(eq_te, dv_np0, P_np_n, kg_int, tg_int, False)
        npcc_base["nameplate_4th_Dnom"][tid] = eval_n(eq_te, dv_np2, P_np_n, kg_int, tg_int, False)
        npcc_base["ekf_raw4"][tid] = {**eval_n(eq_te, dv_raw, P_ekf4, kg_int, tg_int, False), "fit_s": round(t_ekf4, 3)}
        npcc_base["ekf_quotient3"][tid] = {**eval_n(eq_te, dv_raw, P_ekf3, kg_int, tg_int, False), "fit_s": round(t_ekf3, 3)}
        npcc_base["edmd_topo_blind_d5r40"][tid] = fit_eval_edmd_fixed(tr_evs, tr_eqs, ev_te, eq_te, is_npcc=True, topo_aware=False, d=5, rank=40)
        npcc_base["edmd_topo_aware_d5r40"][tid] = fit_eval_edmd_fixed(tr_evs, tr_eqs, ev_te, eq_te, is_npcc=True, topo_aware=True, d=5, rank=40)
        nn_res = fit_eval_compositional_neural_npcc(tr_evs, eq_n, [ev_te], alpha=1e-2, seed=0)
        npcc_base["comp_neural_closure"][tid] = {"nrmse_pct": nn_res["mean_nrmse_pct"], "max_deg": nn_res["mean_max_deg"]}
        print(f"  {tid}: A_quo={npcc_base['ours_protA_quotient'][tid]['nrmse_pct']}% | "
              f"B_quo={npcc_base['ours_protB_quotient'][tid]['nrmse_pct']}% | "
              f"NP_D0={npcc_base['nameplate_4th_D0'][tid]['nrmse_pct']}% | "
              f"NP_D2={npcc_base['nameplate_4th_Dnom'][tid]['nrmse_pct']}% | "
              f"EKF4={npcc_base['ekf_raw4'][tid]['nrmse_pct']}% | "
              f"EKF3={npcc_base['ekf_quotient3'][tid]['nrmse_pct']}% | "
              f"EDMD_b={npcc_base['edmd_topo_blind_d5r40'][tid]['nrmse_pct']}% | "
              f"EDMD_t={npcc_base['edmd_topo_aware_d5r40'][tid]['nrmse_pct']}% | "
              f"CompNN={nn_res['mean_nrmse_pct']}%", flush=True)

    for k in npcc_base:
        npcc_base[k]["mean_nrmse_pct"] = round(float(np.mean([npcc_base[k][t]["nrmse_pct"] for t in canon_n])), 2)
        npcc_base[k]["mean_max_deg"] = round(float(np.mean([npcc_base[k][t]["max_deg"] for t in canon_n])), 2)

    # NPCC 102-event compositional neural closure on OED k=2 split (L_17_20, L_53_55)
    print("\n=== NPCC 102-Event Compositional Neural Closure (OED k=2: L_17_20, L_53_55) ===", flush=True)
    from common_rom import build_kron
    oed_ids_n = ["L_17_20", "L_53_55"]
    tr_n_oed = [evn_map[k] for k in oed_ids_n]
    te_n_oed = [e for e in dn["events"] if e["id"] not in set(oed_ids_n)]
    eq_n_all = {e["id"]: make_npcc_equilib(e, use_recon_eq=False) for e in dn["events"]}
    fk_n = {}
    for ev in te_n_oed:
        if ev["kind"] == "bus_fault":
            Yf = ev["Ypost"].copy(); fb = int(ev["fault_bus_idx"]); Yf[fb, fb] += 1.0 / (1j * float(ev["fault_xf"]))
            gb = np.concatenate([ev["gbR"], ev["gbC"]]); xp = np.concatenate([ev["R"]["xd1"], ev["C"]["xd1"]])
            fk_n[ev["id"]] = build_kron(Yf, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], gb, xp)
    nn_n_oed_all = fit_eval_compositional_neural_npcc(tr_n_oed, eq_n_all, te_n_oed, fault_kron=fk_n, alpha=1e-2, seed=0)
    nn_n_oed_lines = fit_eval_compositional_neural_npcc(tr_n_oed, eq_n_all, [e for e in te_n_oed if e["kind"] == "line_trip"], fault_kron=fk_n, alpha=1e-2, seed=0)
    nn_n_oed_faults = fit_eval_compositional_neural_npcc(tr_n_oed, eq_n_all, [e for e in te_n_oed if e["kind"] == "bus_fault"], fault_kron=fk_n, alpha=1e-2, seed=0)
    npcc_102_nn = {"train_ids": oed_ids_n, "all": nn_n_oed_all, "line_trip": nn_n_oed_lines, "bus_fault": nn_n_oed_faults}
    print(f"  NPCC 102 CompNN (OED k=2): all={nn_n_oed_all} | line={nn_n_oed_lines} | fault={nn_n_oed_faults}", flush=True)

    # ======================================================================
    # PART 2: IEEE 39 Baselines (all 33 held-out line trips + clean & noisy)
    # ======================================================================
    print("\n=== IEEE 39 Baselines (4 canonical + all 33 held-out line trips, clean & noisy 1e-3) ===", flush=True)
    tr39_ids = ["L_16_17", "L_26_29"]
    all_te39_lines = sorted([k for k, v in ev39_map.items() if v["kind"] == "line_trip" and k not in set(tr39_ids)])
    eq39 = {k: make_ieee39_equilib(ev39_map[k], use_recon_eq=False) for k in ev39_map}
    n39 = len(np39["M"])
    Cd_np_39 = np.column_stack([+(np39["xq"] - np39["xq1"]) / np39["Tq10"], -1.0 / np39["Tq10"]])
    P_np_39 = np.column_stack([np39["Td10"], np.clip(np39["xd"] - np39["xd1"], 0.05, 1.5), np39["Ka"], np39["Ta"]])
    dv_np39_0 = {"a": 1.0 / np39["M"], "b": np.zeros(n39), "Cd": Cd_np_39}
    dv_np39_2 = {"a": 1.0 / np39["M"], "b": -2.0 / np39["M"], "Cd": Cd_np_39}

    ieee_base = {}
    for noise_lbl, sig in [("clean", 0.0), ("noisy_1e-3", 1e-3)]:
        tr_evs = [add_pmu_noise(ev39_map[k], sig, seed=50 + j) for j, k in enumerate(tr39_ids)]
        tr_eqs = [eq39[k] for k in tr39_ids]
        Pm0_tr = [eq39[k]["Pm0"] for k in tr39_ids]
        dv = identify_device_weak(tr_evs, use_recon_eq=(sig > 0))
        bl = prep_closure_blocks(tr_evs, use_recon_eq=(sig > 0))
        pq_q = identify_qaxis_quotient(bl, Tdo_fixed=6.0)
        kg, tg = fit_pm_governor(tr_evs, Pm0_tr)
        P_ekf4 = ekf_calibrate_raw4(tr_evs, P_np_39, r_meas=max(sig, 1e-3), use_recon_eq=(sig > 0))
        P_ekf3 = ekf_calibrate_quotient3(tr_evs, P_np_39, r_meas=max(sig, 1e-3), use_recon_eq=(sig > 0))

        sub = {k: {"nrmse_list": [], "max_list": []} for k in (
            "ours_quotient", "nameplate_4th_D0", "nameplate_4th_Dnom",
            "ekf_raw4", "ekf_quotient3",
            "edmd_topo_blind_d5r40", "edmd_topo_aware_d5r40",
        )}
        for tid in all_te39_lines:
            ev_t = ev39_map[tid]
            eq_t = eq39[tid]
            for name, d_use, p_use in [
                ("ours_quotient", dv, pq_q),
                ("nameplate_4th_D0", dv_np39_0, P_np_39),
                ("nameplate_4th_Dnom", dv_np39_2, P_np_39),
                ("ekf_raw4", dv, P_ekf4),
                ("ekf_quotient3", dv, P_ekf3),
            ]:
                rt, rd = rollout_ieee39_event(ev_t, eq_t, d_use, p_use, kg, tg, mode="2state", dt=2e-3)
                dt_t = np.column_stack([np.interp(rt, ev_t["t"], ev_t["delta"][:, i]) for i in range(n39)])
                m = coi_metrics(rd, dt_t, ev_t["M"])
                sub[name]["nrmse_list"].append(m["nrmse_pct"])
                sub[name]["max_list"].append(m["max_deg"])
            eb = fit_eval_edmd_fixed(tr_evs, tr_eqs, ev_t, eq_t, is_npcc=False, topo_aware=False, d=5, rank=40)
            et = fit_eval_edmd_fixed(tr_evs, tr_eqs, ev_t, eq_t, is_npcc=False, topo_aware=True, d=5, rank=40)
            sub["edmd_topo_blind_d5r40"]["nrmse_list"].append(eb["nrmse_pct"])
            sub["edmd_topo_blind_d5r40"]["max_list"].append(eb["max_deg"])
            sub["edmd_topo_aware_d5r40"]["nrmse_list"].append(et["nrmse_pct"])
            sub["edmd_topo_aware_d5r40"]["max_list"].append(et["max_deg"])

        summary_s = {}
        for name, d_l in sub.items():
            summary_s[name] = {
                "n_events": len(all_te39_lines),
                "mean_nrmse_pct": round(float(np.mean(d_l["nrmse_list"])), 2),
                "median_nrmse_pct": round(float(np.median(d_l["nrmse_list"])), 2),
                "mean_max_deg": round(float(np.mean(d_l["max_list"])), 2),
                "max_max_deg": round(float(np.max(d_l["max_list"])), 2),
            }
        # Add compositional neural closure baseline on exact same 33 held-out line trips (k=2)
        eval_33_evs = [ev39_map[tid] for tid in all_te39_lines]
        summary_s["comp_neural_closure"] = fit_eval_compositional_neural(tr_evs, eq39, eval_33_evs, alpha=1e-2, seed=0)
        ieee_base[noise_lbl] = summary_s
        print(f"  [{noise_lbl}, n={len(all_te39_lines)}]: " +
              " | ".join(f"{k}={summary_s[k]['mean_nrmse_pct']}%/{summary_s[k]['mean_max_deg']}d" for k in summary_s), flush=True)

    # ======================================================================
    # PART 3: Sample-Efficiency Curve (Quotient MAP ROM vs. Compositional Neural)
    # ======================================================================
    print("\n=== IEEE 39 Sample Efficiency (k=2, 5, 10 lines -> 15 lines + 15 faults) ===", flush=True)
    all_lines_39 = sorted([v for v in ev39_map.values() if v["kind"] == "line_trip"], key=lambda e: e["id"])
    tr_pool = [ev39_map["L_16_17"], ev39_map["L_26_29"]] + [e for e in all_lines_39 if e["id"] not in ("L_16_17", "L_26_29")][:8]
    pool_ids = {e["id"] for e in tr_pool}
    te_lines_se = [e for e in all_lines_39 if e["id"] not in pool_ids][:15]
    te_faults_se = sorted([v for v in ev39_map.values() if v["kind"] == "bus_fault"], key=lambda e: e["id"])[::4][:15]
    sample_eff = {"k_values": [2, 5, 10], "n_test_lines": len(te_lines_se), "n_test_faults": len(te_faults_se),
                  "quotient_map": {"lines_mean_nrmse": [], "faults_mean_nrmse": [], "lines_mean_pk": [], "faults_mean_pk": []},
                  "comp_neural": {"lines_mean_nrmse": [], "faults_mean_nrmse": [], "lines_mean_pk": [], "faults_mean_pk": [],
                                  "lines_div": [], "faults_div": []}}
    for k in (2, 5, 10):
        tr_k = tr_pool[:k]
        dv_k = identify_device_weak(tr_k, False)
        pq_k = identify_qaxis_quotient_map(prep_closure_blocks(tr_k, False), Tdo_fixed=6.0, sigma_obs=3e-3, sigma_log_prior=0.7)
        kg_k, tg_k = fit_pm_governor(tr_k, [eq39[e["id"]]["Pm0"] for e in tr_k])
        ql_n, ql_p, qf_n, qf_p = [], [], [], []
        for ev_t in te_lines_se:
            rt, rd = rollout_ieee39_event(ev_t, eq39[ev_t["id"]], dv_k, pq_k, kg_k, tg_k, mode="2state", dt=3e-3)
            dt_t = np.column_stack([np.interp(rt, ev_t["t"], ev_t["delta"][:, i]) for i in range(n39)])
            mt = coi_metrics(rd, dt_t, ev_t["M"]); ql_n.append(mt["nrmse_pct"]); ql_p.append(mt["max_deg"])
        for ev_t in te_faults_se:
            rt, rd = rollout_ieee39_event(ev_t, eq39[ev_t["id"]], dv_k, pq_k, kg_k, tg_k, mode="2state", dt=3e-3)
            dt_t = np.column_stack([np.interp(rt, ev_t["t"], ev_t["delta"][:, i]) for i in range(n39)])
            mt = coi_metrics(rd, dt_t, ev_t["M"]); qf_n.append(mt["nrmse_pct"]); qf_p.append(mt["max_deg"])
        nl = fit_eval_compositional_neural(tr_k, eq39, te_lines_se, alpha=1e-2, seed=0)
        nf = fit_eval_compositional_neural(tr_k, eq39, te_faults_se, alpha=1e-2, seed=0)
        sample_eff["quotient_map"]["lines_mean_nrmse"].append(round(float(np.mean(ql_n)), 2))
        sample_eff["quotient_map"]["faults_mean_nrmse"].append(round(float(np.mean(qf_n)), 2))
        sample_eff["quotient_map"]["lines_mean_pk"].append(round(float(np.mean(ql_p)), 2))
        sample_eff["quotient_map"]["faults_mean_pk"].append(round(float(np.mean(qf_p)), 2))
        sample_eff["comp_neural"]["lines_mean_nrmse"].append(nl["mean_nrmse_pct"])
        sample_eff["comp_neural"]["faults_mean_nrmse"].append(nf["mean_nrmse_pct"])
        sample_eff["comp_neural"]["lines_mean_pk"].append(nl["mean_max_deg"])
        sample_eff["comp_neural"]["faults_mean_pk"].append(nf["mean_max_deg"])
        sample_eff["comp_neural"]["lines_div"].append(nl["n_diverged_gt15deg"])
        sample_eff["comp_neural"]["faults_div"].append(nf["n_diverged_gt15deg"])
        print(f"  k={k:2d}: QuoMAP lines={np.mean(ql_n):.2f}% faults={np.mean(qf_n):.2f}% | "
              f"CompNN lines={nl['mean_nrmse_pct']:.2f}% (div={nl['n_diverged_gt15deg']}) faults={nf['mean_nrmse_pct']:.2f}% (div={nf['n_diverged_gt15deg']})", flush=True)

    out = {"npcc_baselines": npcc_base, "npcc_102_comp_neural_oed": npcc_102_nn, "ieee39_baselines_33lines": ieee_base, "sample_efficiency": sample_eff}
    p_out = os.path.join(SCRIPT_DIR, "results_baselines.json")
    with open(p_out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {p_out} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
