#!/usr/bin/env python3
"""Shared reduced-order modeling, identification, simulation, and metric library.

Enforces a single unified error metric across the entire EPSR revision:
  - COI-referenced rotor angle delta_coi(t) = delta(t) - (delta @ M) / sum(M)
  - System NRMSE (%): 100 * ||hat(delta_coi) - delta_coi||_F / ||delta_coi||_F
  - Peak COI angle error (deg): max_{m,k} |hat(delta_coi)_{k,m} - delta_coi_{k,m}|
Evaluated over t in [t_eval0, t_eval0 + T_f] (T_f = 4.0 s post-disturbance).
"""
from __future__ import annotations

import os
import time
import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.signal import butter, filtfilt, firwin, lfilter, savgol_filter

warnings.filterwarnings("ignore")

WB = 2.0 * np.pi * 60.0  # synchronous angular speed (rad/s) for 60 Hz base


# ---------------------------------------------------------------------------
# Unified metric
# ---------------------------------------------------------------------------
def coi_ref(delta: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Return COI-referenced rotor angles for shape (T, n) or (T, K, n)."""
    M = np.asarray(M, float)
    w = M / np.sum(M)
    if delta.ndim == 2:
        return delta - (delta @ w)[:, None]
    if delta.ndim == 3:
        return delta - (delta @ w)[:, :, None]
    raise ValueError(f"Unexpected delta ndim={delta.ndim}")


def coi_metrics(delta_pred: np.ndarray, delta_true: np.ndarray, M: np.ndarray) -> dict[str, float]:
    """Compute unified COI rotor-angle metrics on matched time grids (T, n)."""
    cp = coi_ref(delta_pred, M)
    ct = coi_ref(delta_true, M)
    err = cp - ct
    denom = float(np.sqrt(np.mean(ct ** 2)))
    nrmse_pct = float(np.sqrt(np.mean(err ** 2)) / max(denom, 1e-12) * 100.0)
    max_deg = float(np.degrees(np.max(np.abs(err))))
    mean_deg = float(np.degrees(np.mean(np.abs(err))))
    amp_true_mach = np.degrees(np.max(ct, axis=0) - np.min(ct, axis=0))
    amp_pred_mach = np.degrees(np.max(cp, axis=0) - np.min(cp, axis=0))
    return {
        "nrmse_pct": nrmse_pct,
        "max_deg": max_deg,
        "mean_deg": mean_deg,
        "a_true_deg": float(np.max(amp_true_mach)),
        "a_pred_deg": float(np.max(amp_pred_mach)),
    }


def event_max_error_rad(delta_pred: np.ndarray, delta_true: np.ndarray, M: np.ndarray) -> float:
    """Single event-level max absolute COI error (radians) across all machines and times."""
    cp = coi_ref(delta_pred, M)
    ct = coi_ref(delta_true, M)
    return float(np.max(np.abs(cp - ct)))


# ---------------------------------------------------------------------------
# ANDES network & Kron reduction helpers
# ---------------------------------------------------------------------------
def build_ybus(ss, bmap: dict, drop_line_idx: int | None = None) -> np.ndarray:
    """Construct full bus admittance matrix Y_bus matching ANDES Line + Shunt models."""
    nb = ss.Bus.n
    Y = np.zeros((nb, nb), dtype=complex)
    L = ss.Line
    for k in range(L.n):
        if L.u.v[k] == 0 or k == drop_line_idx:
            continue
        f = bmap[L.bus1.v[k]]
        t = bmap[L.bus2.v[k]]
        r = float(L.r.v[k])
        x = float(L.x.v[k])
        b = float(L.b.v[k])
        tap = float(L.tap.v[k]) if L.tap.v[k] else 1.0
        phi = float(L.phi.v[k]) if hasattr(L, "phi") else 0.0
        ys = 1.0 / (r + 1j * x)
        tapc = tap * np.exp(1j * np.radians(phi))
        Y[f, f] += ys / (tap ** 2) + 1j * b / 2.0
        Y[t, t] += ys + 1j * b / 2.0
        Y[f, t] += -ys / np.conj(tapc)
        Y[t, f] += -ys / tapc
    if hasattr(ss, "Shunt") and ss.Shunt.n > 0:
        for k in range(ss.Shunt.n):
            if hasattr(ss.Shunt, "u") and ss.Shunt.u.v[k] == 0:
                continue
            i = bmap[ss.Shunt.bus.v[k]]
            Y[i, i] += float(ss.Shunt.g.v[k]) + 1j * float(ss.Shunt.b.v[k])
    return Y


def build_kron(
    Y: np.ndarray,
    Vm: np.ndarray,
    Va: np.ndarray,
    Pd: np.ndarray,
    Qd: np.ndarray,
    gb: np.ndarray,
    xp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (Yred, Mrec_g) for internal nodes behind j*xp with constant-impedance loads."""
    nb = Y.shape[0]
    ng = len(gb)
    Sl = Pd + 1j * Qd
    Ya = np.zeros((nb + ng, nb + ng), dtype=complex)
    Ya[:nb, :nb] = Y.copy()
    for i in range(nb):
        if Vm[i] > 0.01 and abs(Sl[i]) > 1e-12:
            Ya[i, i] += np.conj(Sl[i]) / (Vm[i] ** 2)
    for g in range(ng):
        bi = int(gb[g])
        gi = nb + g
        yg = 1.0 / (1j * float(xp[g]))
        Ya[gi, gi] += yg
        Ya[bi, bi] += yg
        Ya[gi, bi] -= yg
        Ya[bi, gi] -= yg
    Ynn = Ya[:nb, :nb]
    Yns = Ya[:nb, nb:]
    sol = np.linalg.solve(Ynn, Yns)
    Yred = Ya[nb:, nb:] - Ya[nb:, :nb] @ sol
    Mrec_g = -sol[gb, :]
    return Yred, Mrec_g


def kron_eval(Yred: np.ndarray, Mrec_g: np.ndarray, delta: np.ndarray, Eq: np.ndarray, Ed: np.ndarray):
    """Evaluate single-step Kron network: E = (Eq - j Ed) e^{j delta}."""
    ejd = np.exp(1j * delta)
    E = (Eq - 1j * Ed) * ejd
    I = Yred @ E
    rot = I * np.conj(ejd)
    Pe = np.real(E * np.conj(I))
    Vt = np.abs(Mrec_g @ E)
    Id = -np.imag(rot)
    Iq = np.real(rot)
    return Pe, Vt, Id, Iq


def _expand_dx_sal(dx_sal: np.ndarray | None, n: int) -> np.ndarray | None:
    """Zero-pad dx_sal = X'_q - X'_d to length n, or return None if isotropic."""
    if dx_sal is None:
        return None
    dx = np.asarray(dx_sal, float)
    if dx.size == 0 or float(np.max(np.abs(dx))) < 1e-12:
        return None
    if len(dx) == n:
        return dx
    out = np.zeros(n, dtype=float)
    out[:len(dx)] = dx
    return out


def kron_eval_salient(
    Yred: np.ndarray,
    Mrec_g: np.ndarray,
    delta: np.ndarray,
    Eq: np.ndarray,
    Ed: np.ndarray,
    dx_sal: np.ndarray | None = None,
):
    """Exact salient-pole Kron coupling behind j*X'_d with dx_sal = X'_q - X'_d.

    Solves S(delta) Iq = Iq_iso where S(delta) = I - Im(diag(e^{-j delta}) Yred diag(e^{j delta})) diag(dx_sal),
    yielding E_eff = (Eq - j (Ed + dx_sal * Iq)) e^{j delta}. Reduces identically to kron_eval when dx_sal = 0.
    """
    dx_full = _expand_dx_sal(dx_sal, len(delta))
    if dx_full is None:
        return kron_eval(Yred, Mrec_g, delta, Eq, Ed)
    ejd = np.exp(1j * delta)
    E_iso = (Eq - 1j * Ed) * ejd
    I_iso = Yred @ E_iso
    Iq_iso = np.real(I_iso * np.conj(ejd))
    M_rot = (np.conj(ejd)[:, None] * Yred) * ejd[None, :]
    S = np.eye(len(delta)) - np.imag(M_rot) * dx_full[None, :]
    Iq = np.linalg.solve(S, Iq_iso)
    E_eff = (Eq - 1j * (Ed + dx_full * Iq)) * ejd
    I = Yred @ E_eff
    rot = I * np.conj(ejd)
    Pe = np.real(E_eff * np.conj(I))
    Vt = np.abs(Mrec_g @ E_eff)
    Id = -np.imag(rot)
    Iq_out = np.real(rot)
    return Pe, Vt, Id, Iq_out


# ---------------------------------------------------------------------------
# PMU noise injection & bus-voltage frequency proxy (M18)
# ---------------------------------------------------------------------------
def add_pmu_noise(ev: dict, sigma_v: float, seed: int = 0, use_bus_freq: bool = False) -> dict:
    """Return a shallow-copied event dict with noisy terminal phasors and optional bus freq."""
    if sigma_v <= 0.0 and not use_bus_freq:
        return ev
    rng = np.random.default_rng(seed)
    out = dict(ev)
    t = ev["t"]
    for grp_key in (["R"] if "R" in ev else [None]):
        src = ev["R"] if grp_key == "R" else ev
        dst = dict(src)
        if sigma_v > 0.0:
            n = src["vd"].shape
            vd = src["vd"] + rng.normal(0.0, sigma_v, n)
            vq = src["vq"] + rng.normal(0.0, sigma_v, n)
            Id = src["Id"] + rng.normal(0.0, sigma_v, n)
            Iq = src["Iq"] + rng.normal(0.0, sigma_v, n)
            Vt = np.sqrt(vd ** 2 + vq ** 2)
            # Consistent Pe from noisy V, I: Pe = vd*Id + vq*Iq (neglecting r)
            Pe = vd * Id + vq * Iq
            # Consistent omega noise scaled to PMU frequency noise (~5e-5 pu at sigma_v=1e-3)
            sig_w = max(5e-2 * sigma_v, 0.0)
            omega = src["omega"] + rng.normal(0.0, sig_w, n)
            dst.update(vd=vd, vq=vq, Id=Id, Iq=Iq, Vt=Vt, Pe=Pe, omega=omega)
        if use_bus_freq:
            # Terminal voltage angle in network frame (available directly from PMU!)
            # theta_V = unwrap(angle(vq - j vd) + delta)
            V_net = (dst["vq"] - 1j * dst["vd"]) * np.exp(1j * src["delta"])
            th = np.unwrap(np.angle(V_net), axis=0)
            dt_med = float(np.median(np.diff(t)))
            win = max(5, int(round(0.20 / max(dt_med, 1e-4))) | 1)
            win = min(win, th.shape[0] - (1 if th.shape[0] % 2 == 0 else 0))
            if win >= 5:
                dth = savgol_filter(th, window_length=win, polyorder=2, deriv=1, delta=dt_med, axis=0)
            else:
                dth = np.gradient(th, t, axis=0)
            # Bus frequency deviation in p.u. of WB
            dst["omega"] = dth / WB
            # Also handle classical units if present
        if grp_key == "R":
            out["R"] = dst
            if "C" in ev and sigma_v > 0.0:
                c = dict(ev["C"])
                nc = c["vd"].shape
                vd = c["vd"] + rng.normal(0.0, sigma_v, nc)
                vq = c["vq"] + rng.normal(0.0, sigma_v, nc)
                Id = c["Id"] + rng.normal(0.0, sigma_v, nc)
                Iq = c["Iq"] + rng.normal(0.0, sigma_v, nc)
                c.update(vd=vd, vq=vq, Id=Id, Iq=Iq, Pe=vd * Id + vq * Iq,
                         omega=c["omega"] + rng.normal(0.0, max(5e-2 * sigma_v, 0.0), nc))
                out["C"] = c
        else:
            out = dst
    return out


# ---------------------------------------------------------------------------
# Weak-form modulating-function identification
# ---------------------------------------------------------------------------
def hann(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * s)), np.pi * np.sin(2.0 * np.pi * s)


def _mod_blocks(t: np.ndarray, y: np.ndarray, regs: list[np.ndarray],
                widths=(0.2, 0.35, 0.5), nsh: int = 12, t0: float = 0.03, t1: float = 1.3):
    A, L = [], []
    for wd in widths:
        if t1 - wd <= t0:
            continue
        for st in np.linspace(t0, t1 - wd, nsh):
            idx = np.where((t >= st) & (t <= st + wd))[0]
            if len(idx) < 5:
                continue
            tau = t[idx]
            s = (tau - st) / wd
            phi, dphi = hann(s)
            L.append(-np.trapezoid(y[idx] * (dphi / wd), tau))
            A.append([np.trapezoid(r[idx] * phi, tau) for r in regs])
    return np.asarray(A, float), np.asarray(L, float)


def _ridge(A: np.ndarray, L: np.ndarray, lam: float = 1e-2) -> np.ndarray:
    sc = np.linalg.norm(A, axis=0)
    sc[sc == 0] = 1.0
    An = A / sc
    c = np.linalg.solve(An.T @ An + lam * np.eye(An.shape[1]), An.T @ L)
    return c / sc


def identify_swing_single(t: np.ndarray, w: np.ndarray, Pe: np.ndarray, Pm0: float,
                          t0: float = 0.02, t1: float = 0.55, widths=(0.12, 0.22, 0.35), nsh: int = 14):
    """Weak-form regression: dot(w) = a*(Pm0 - Pe) + b*w."""
    A, L = _mod_blocks(t, w, [Pm0 - Pe, w], widths=widths, nsh=nsh, t0=t0, t1=t1)
    if len(L) < 4:
        return -1.0, -0.1
    ab = _ridge(A, L, lam=1e-4)
    return float(ab[0]), float(ab[1])


def identify_device_weak(gt_list: list[dict], use_recon_eq: bool = False,
                         t_start: float = 1.0, reg_lam: float = 1e-2,
                         use_salient_ed: bool = False) -> dict:
    """Identify (a, b, Cq, Cd) pooled across training contingencies via Hann weak form."""
    n = gt_list[0]["delta"].shape[1]
    a = np.zeros(n)
    b = np.zeros(n)
    Cq = np.zeros((n, 3))
    Cd = np.zeros((n, 2))
    for i in range(n):
        avs, bvs, Aq, Lq, Ad, Ld = [], [], [], [], [], []
        for gt in gt_list:
            m = gt["t"] >= t_start
            tt = gt["t"][m] - t_start
            t_max = float(tt[-1])
            t1_sw = min(0.85, max(0.35, t_max - 0.05))
            ai, bi = identify_swing_single(tt, gt["omega"][m, i], gt["Pe"][m, i],
                                           float(gt["Pe"][0, i]), t0=0.02, t1=t1_sw)
            if 1e-4 < ai < 2.0:
                avs.append(ai)
            if -5.0 < bi < 0.0:
                bvs.append(bi)
            if use_recon_eq:
                xq_i = float(gt["xq1"][i]) if (use_salient_ed and "xq1" in gt) else float(gt["xd1"][i])
                Eq_tr = gt["vq"][m, i] + float(gt["xd1"][i]) * gt["Id"][m, i]
                Ed_tr = gt["vd"][m, i] - xq_i * gt["Iq"][m, i]
                Eq0 = float(gt["vq"][0, i] + gt["xd1"][i] * gt["Id"][0, i])
                Ed0 = float(gt["vd"][0, i] - xq_i * gt["Iq"][0, i])
            else:
                Eq_tr = gt["Eq"][m, i]
                Ed_tr = gt["Ed"][m, i]
                Eq0 = float(gt["Eq"][0, i])
                Ed0 = float(gt["Ed"][0, i])
            dEq = Eq_tr - Eq0
            dEd = Ed_tr - Ed0
            dVt = gt["Vt"][m, i] - float(gt["Vt"][0, i])
            dId = gt["Id"][m, i] - float(gt["Id"][0, i])
            dIq = gt["Iq"][m, i] - float(gt["Iq"][0, i])
            t1_fl = min(1.3, max(0.55, t_max - 0.05))
            Aq_, Lq_ = _mod_blocks(tt, dEq, [dVt, dId, dEq], t0=0.03, t1=t1_fl)
            Ad_, Ld_ = _mod_blocks(tt, dEd, [dIq, dEd], t0=0.03, t1=t1_fl)
            if len(Lq_):
                Aq.append(Aq_)
                Lq.append(Lq_)
            if len(Ld_):
                Ad.append(Ad_)
                Ld.append(Ld_)
        a[i] = float(np.median(avs)) if avs else float(1.0 / gt_list[0]["M"][i])
        b[i] = float(np.median(bvs)) if bvs else -0.1
        cq = _ridge(np.vstack(Aq), np.concatenate(Lq), lam=reg_lam)
        cd = _ridge(np.vstack(Ad), np.concatenate(Ld), lam=reg_lam)
        cq[2] = np.clip(cq[2], -4.0, -0.15)
        cd[1] = np.clip(cd[1], -8.0, -0.25)
        Cq[i] = cq
        Cd[i] = cd
    return {"a": a, "b": b, "Cq": Cq, "Cd": Cd}


# ---------------------------------------------------------------------------
# Fast lfilter-based q-axis closures: 2-state raw, 2-state canonical quotient,
# and strictly nested 6-state subtransient cascade (M4 fix!)
# ---------------------------------------------------------------------------
def prep_closure_blocks(gt_list: list[dict], use_recon_eq: bool = False,
                        t_start: float = 1.0, max_t: float | None = None, dt: float = 0.01):
    """Resample (dVt, dId, dEq) onto a uniform grid for fast exact lfilter simulation."""
    blocks = []
    for gt in gt_list:
        t = gt["t"]
        m = (t >= t_start) if max_t is None else ((t >= t_start) & (t <= t_start + max_t))
        ts = t[m]
        if len(ts) < 5:
            continue
        tg = np.arange(t_start, float(ts[-1]) + 1e-9, dt)
        n = gt["Vt"].shape[1]
        dVt = np.column_stack([np.interp(tg, ts, gt["Vt"][m, i] - gt["Vt"][0, i]) for i in range(n)])
        dId = np.column_stack([np.interp(tg, ts, gt["Id"][m, i] - gt["Id"][0, i]) for i in range(n)])
        if use_recon_eq:
            Eq_src = gt["vq"] + gt["xd1"][None, :] * gt["Id"]
            Eq0 = gt["vq"][0] + gt["xd1"] * gt["Id"][0]
        else:
            Eq_src = gt["Eq"]
            Eq0 = gt["Eq"][0]
        dEq = np.column_stack([np.interp(tg, ts, Eq_src[m, i] - Eq0[i]) for i in range(n)])
        blocks.append((dt, dVt, dId, dEq))
    return blocks


def sim_qaxis_2s(Tdo: float, dXd: float, Ka: float, Ta: float,
                 dt: float, dVt: np.ndarray, dId: np.ndarray) -> np.ndarray:
    """Exact discrete-Euler simulation of 2-state latent AVR closure via lfilter."""
    a1 = 1.0 - dt / Ta
    b1 = -(dt * Ka / Ta)
    Efd = lfilter([0.0, b1], [1.0, -a1], dVt)
    a2 = 1.0 - dt / Tdo
    return lfilter([0.0, 1.0], [1.0, -a2], (dt / Tdo) * Efd - (dt * dXd / Tdo) * dId)


def sim_qaxis_nested6(Tdo: float, dXd: float, Ka: float, Ta: float,
                      T2: float, k_v2: float, k_i2: float,
                      dt: float, dVt: np.ndarray, dId: np.ndarray) -> np.ndarray:
    """2-state latent AVR closure PLUS nested fast subtransient damper state.

    When (k_v2, k_i2) = (0, 0), reduces EXACTLY to sim_qaxis_2s so training MSE
    is guaranteed <= 2-state training MSE.
    """
    eq2 = sim_qaxis_2s(Tdo, dXd, Ka, Ta, dt, dVt, dId)
    if k_v2 == 0.0 and k_i2 == 0.0:
        return eq2
    a3 = np.clip(1.0 - dt / T2, -0.95, 0.999)
    # Fast subtransient deviation driven by dVt and dId
    u3 = (dt / T2) * (k_v2 * dVt + k_i2 * dId)
    return eq2 + lfilter([0.0, 1.0], [1.0, -a3], u3)


def identify_qaxis_raw(blocks: list, bounds=((3.0, 12.0), (0.05, 1.5), (10.0, 400.0), (0.05, 2.5))) -> np.ndarray:
    """Fit unconstrained 4-parameter latent AVR closure (T'do, dXd, Ka, Ta)."""
    n = blocks[0][1].shape[1]
    P = np.zeros((n, 4))
    inits = [[6.0, 0.3, 50.0, 0.5], [8.0, 0.6, 150.0, 1.2], [5.0, 0.2, 250.0, 0.3]]
    for i in range(n):
        def obj(p):
            return sum(np.mean((sim_qaxis_2s(p[0], p[1], p[2], p[3], dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                       for dt, dVt, dId, dEq in blocks)
        best = None
        for x0 in inits:
            r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        P[i] = best.x
    return P


def identify_qaxis_quotient(blocks: list, Tdo_fixed: float = 6.0) -> np.ndarray:
    """Fit 3-parameter canonical quotient (alpha_x=dXd/T'do, alpha_k=Ka/T'do, Ta)."""
    n = blocks[0][1].shape[1]
    P = np.zeros((n, 4))
    bounds = ((0.004, 0.5), (0.8, 130.0), (0.05, 2.5))
    inits = [[0.05, 10.0, 0.5], [0.10, 25.0, 1.2], [0.03, 40.0, 0.3]]
    for i in range(n):
        def obj(r):
            ax, ak, Ta = r
            return sum(np.mean((sim_qaxis_2s(Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta, dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                       for dt, dVt, dId, dEq in blocks)
        best = None
        for x0 in inits:
            res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        ax, ak, Ta = best.x
        P[i] = [Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta]
    return P


def identify_qaxis_nested6(blocks: list, P_base: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Fit strictly nested subtransient augmentation initialized at embedded 2-state solution.

    Returns (P6 [n, 7], mean_mse_2s, mean_mse_6s) guaranteeing mse_6s <= mse_2s per machine.
    """
    n = blocks[0][1].shape[1]
    P6 = np.zeros((n, 7))
    mse2_list, mse6_list = [], []
    bounds7 = ((3.0, 12.0), (0.05, 1.5), (10.0, 400.0), (0.05, 2.5),
               (0.025, 0.35), (-3.0, 3.0), (-3.0, 3.0))
    for i in range(n):
        pb = P_base[i]
        m2 = sum(np.mean((sim_qaxis_2s(pb[0], pb[1], pb[2], pb[3], dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                 for dt, dVt, dId, dEq in blocks) / len(blocks)
        mse2_list.append(m2)

        def obj(p):
            return sum(np.mean((sim_qaxis_nested6(p[0], p[1], p[2], p[3], p[4], p[5], p[6], dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                       for dt, dVt, dId, dEq in blocks) / len(blocks)

        best_x = np.array([pb[0], pb[1], pb[2], pb[3], 0.05, 0.0, 0.0])
        best_f = m2
        for T2_0, kv0, ki0 in [(0.04, 0.0, 0.0), (0.08, 0.05, -0.05), (0.15, -0.05, 0.05)]:
            x0 = [np.clip(pb[0], 3.01, 11.99), np.clip(pb[1], 0.051, 1.49),
                  np.clip(pb[2], 10.1, 399.0), np.clip(pb[3], 0.051, 2.49),
                  T2_0, kv0, ki0]
            res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds7)
            if res.fun < best_f:
                best_f = float(res.fun)
                best_x = res.x.copy()
        P6[i] = best_x
        mse6_list.append(best_f)
    return P6, float(np.mean(mse2_list)), float(np.mean(mse6_list))


# ---------------------------------------------------------------------------
# Governor droop fitting (M6 fix: subtract D from Pe-omega steady slope!)
# ---------------------------------------------------------------------------
def fit_pm_governor(train_events: list[dict], Pm0_list: list[np.ndarray], t_start: float = 1.0):
    """Protocol A governor fit against internal Pm(t) (with fast lfilter)."""
    Ks, Ts = [], []
    dt_u = 0.02
    for ev, Pm0 in zip(train_events, Pm0_list):
        if "R" in ev:
            Pm_all = np.concatenate([ev["R"]["Pm"], ev["C"]["Pm"]], axis=1)
            om_all = np.concatenate([ev["R"]["omega"], ev["C"]["omega"]], axis=1)
        else:
            Pm_all, om_all = ev["Pm"], ev["omega"]
        t = ev["t"]
        m = t >= t_start
        ts = t[m]
        tg = np.arange(t_start, float(ts[-1]) + 1e-9, dt_u)
        n = Pm_all.shape[1]
        P_ev, T_ev = np.zeros(n), np.zeros(n)
        for i in range(n):
            om_i = np.interp(tg, ts, om_all[m, i])
            dpm_i = np.interp(tg, ts, Pm_all[m, i] - Pm0[i])
            def obj(p):
                Kg, Tg = p
                a = 1.0 - dt_u / Tg
                b = -(dt_u * Kg / Tg)
                pred = lfilter([0.0, b], [1.0, -a], om_i)
                return float(np.mean((pred - dpm_i) ** 2))
            r = minimize(obj, [40.0, 2.0], method="L-BFGS-B", bounds=[(0.0, 2000.0), (0.08, 15.0)])
            P_ev[i], T_ev[i] = r.x
        Ks.append(P_ev)
        Ts.append(T_ev)
    return np.mean(Ks, axis=0), np.mean(Ts, axis=0)


def fit_pe_droop(train_events: list[dict], Pm0_list: list[np.ndarray],
                 D_est: np.ndarray | None = None, subtract_D: bool = True,
                 Tg_fixed: float = 2.0):
    """Terminal-only steady-state droop: Kg = -dPe_ss/domega_ss - D (M6 fix)."""
    Ks = []
    for ev, Pm0 in zip(train_events, Pm0_list):
        if "R" in ev:
            Pe_all = np.concatenate([ev["R"]["Pe"], ev["C"]["Pe"]], axis=1)
            om_all = np.concatenate([ev["R"]["omega"], ev["C"]["omega"]], axis=1)
        else:
            Pe_all, om_all = ev["Pe"], ev["omega"]
        t = ev["t"]
        m = t >= float(t[-1]) - 0.5
        om_m = om_all[m].mean(axis=0)
        om_m = np.where(np.abs(om_m) < 1e-6, 1e-6, om_m)
        K_raw = -(Pe_all[m] - Pm0).mean(axis=0) / om_m
        if subtract_D and D_est is not None:
            K_raw = K_raw - D_est
        Ks.append(np.clip(K_raw, 0.0, 500.0))
    return np.median(Ks, axis=0), np.full(len(Ks[0]), Tg_fixed)


# ---------------------------------------------------------------------------
# Vectorized batched Heun rollout (supports 1-state, 2-state, and 6-state nested)
# ---------------------------------------------------------------------------
def rollout_batch(
    Yred: np.ndarray,
    Mrec_g: np.ndarray,
    d0: np.ndarray,
    EqR0: np.ndarray,
    EdR0: np.ndarray,
    Emag_C: np.ndarray | None,
    Pm0: np.ndarray,
    Vt0R: np.ndarray,
    Id0R: np.ndarray,
    Iq0R: np.ndarray,
    a_batch: np.ndarray,       # (K, n) or (n,)
    b_batch: np.ndarray,       # (K, n) or (n,)
    CdR: np.ndarray,           # (nR, 2)
    Kg: np.ndarray,            # (n,)
    Tg: np.ndarray,            # (n,)
    mode: str = "2state",      # "1state" | "2state" | "6state"
    CqR: np.ndarray | None = None,
    P_batch: np.ndarray | None = None,   # (K, nR, 4) or (K, nR, 7)
    H: float = 4.0,
    dt: float = 2e-3,
    save_every: int = 10,
    t0: float = 1.0,
    n_batch: int = 1,
    Yred_fault: np.ndarray | None = None,
    Mrec_fault: np.ndarray | None = None,
    fault_dur: float = 0.0,
    dx_sal: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Batched open-loop Heun rollout (supports fault switching and exact salient-pole Kron).
    Returns (t_grid [T], delta [T, K, n])."""
    n = Yred.shape[0]
    nR = len(EqR0)
    nC = n - nR
    if P_batch is not None:
        K = P_batch.shape[0]
    elif a_batch.ndim == 2:
        K = a_batch.shape[0]
    else:
        K = n_batch

    a_b = np.broadcast_to(np.atleast_2d(a_batch), (K, n))
    b_b = np.broadcast_to(np.atleast_2d(b_batch), (K, n))
    YredT = Yred.T
    MrecT = Mrec_g[:, :].T
    dx_full = _expand_dx_sal(dx_sal, n)
    eye_n = np.eye(n)[None, :, :] if dx_full is not None else None

    d = np.tile(d0, (K, 1))
    w = np.zeros((K, n))
    q = np.zeros((K, nR))
    e = np.zeros((K, nR))
    ef = np.zeros((K, nR))
    e2 = np.zeros((K, nR))
    pm = np.zeros((K, n))

    EqR0_b = EqR0[None, :]
    EdR0_b = EdR0[None, :]
    Pm0_b = Pm0[None, :]
    Vt0R_b = Vt0R[None, :]
    Id0R_b = Id0R[None, :]
    Iq0R_b = Iq0R[None, :]
    Kg_b = Kg[None, :]
    Tg_b = Tg[None, :]
    Cd0 = CdR[:, :, 0] if CdR.ndim == 3 else CdR[:, 0][None, :]
    Cd1 = CdR[:, :, 1] if CdR.ndim == 3 else CdR[:, 1][None, :]

    if nC > 0:
        Emag_b = np.broadcast_to(Emag_C[None, :], (K, nC))
        zeros_C = np.zeros((K, nC))

    if mode == "1state":
        Cq0 = CqR[:, 0][None, :]
        Cq1 = CqR[:, 1][None, :]
        Cq2 = CqR[:, 2][None, :]
    elif mode in ("2state", "6state"):
        Tdo = P_batch[:, :, 0]
        dXd = P_batch[:, :, 1]
        Ka = P_batch[:, :, 2]
        Ta = P_batch[:, :, 3]
        if mode == "6state":
            T2 = P_batch[:, :, 4]
            kv2 = P_batch[:, :, 5]
            ki2 = P_batch[:, :, 6]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    rt = [t0]
    rd = [d.copy()]

    def rhs_mat(d_, w_, q_, e_, ef_, e2_, pm_, YrT, MrT):
        if nC > 0:
            Eq = np.concatenate([EqR0_b + q_ + (e2_ if mode == "6state" else 0.0), Emag_b], axis=1)
            Ed = np.concatenate([EdR0_b + e_, zeros_C], axis=1)
        else:
            Eq = EqR0_b + q_ + (e2_ if mode == "6state" else 0.0)
            Ed = EdR0_b + e_
        ejd = np.exp(1j * d_)
        E_iso = (Eq - 1j * Ed) * ejd
        I_iso = E_iso @ YrT
        if dx_full is not None:
            Iq_iso = np.real(I_iso * np.conj(ejd))
            # Yr = YrT.T; M_rot[k, i, j] = conj(ejd[k, i]) * Yr[i, j] * ejd[k, j]
            Yr_orig = YrT.T
            M_rot = (np.conj(ejd)[:, :, None] * Yr_orig[None, :, :]) * ejd[:, None, :]
            S_b = eye_n - np.imag(M_rot) * dx_full[None, None, :]
            Iq_s = np.linalg.solve(S_b, Iq_iso[:, :, None])[:, :, 0]
            E = (Eq - 1j * (Ed + dx_full[None, :] * Iq_s)) * ejd
            I = E @ YrT
        else:
            E = E_iso
            I = I_iso
        Vt_R = np.abs(E @ MrT[:, :nR])
        Pe = np.real(E * np.conj(I))
        rot = I[:, :nR] * np.conj(ejd[:, :nR])
        Id_R = -np.imag(rot)
        Iq_R = np.real(rot)

        dVt = Vt_R - Vt0R_b
        dId = Id_R - Id0R_b
        dIq = Iq_R - Iq0R_b
        dw = a_b * (Pm0_b + pm_ - Pe) + b_b * w_
        de = Cd0 * dIq + Cd1 * e_
        dpm = (-Kg_b * w_ - pm_) / Tg_b
        if mode == "1state":
            dq = Cq0 * dVt + Cq1 * dId + Cq2 * q_
            defd = 0.0
            de2 = 0.0
        else:
            dq = (ef_ - q_ - dXd * dId) / Tdo
            defd = (-Ka * dVt - ef_) / Ta
            de2 = ((kv2 * dVt + ki2 * dId - e2_) / T2) if mode == "6state" else 0.0
        return WB * w_, dw, dq, de, defd, de2, dpm

    def step_heun(d_, w_, q_, e_, ef_, e2_, pm_, dt_s, YrT, MrT):
        k1 = rhs_mat(d_, w_, q_, e_, ef_, e2_, pm_, YrT, MrT)
        k2 = rhs_mat(
            d_ + dt_s * k1[0],
            w_ + dt_s * k1[1],
            q_ + dt_s * k1[2],
            e_ + dt_s * k1[3],
            ef_ + dt_s * k1[4],
            (e2_ + dt_s * k1[5]) if mode == "6state" else e2_,
            pm_ + dt_s * k1[6],
            YrT, MrT,
        )
        d_ = d_ + 0.5 * dt_s * (k1[0] + k2[0])
        w_ = np.clip(w_ + 0.5 * dt_s * (k1[1] + k2[1]), -0.5, 0.5)
        q_ = np.clip(q_ + 0.5 * dt_s * (k1[2] + k2[2]), -2.0, 2.0)
        e_ = np.clip(e_ + 0.5 * dt_s * (k1[3] + k2[3]), -2.0, 2.0)
        if mode in ("2state", "6state"):
            ef_ = np.clip(ef_ + 0.5 * dt_s * (k1[4] + k2[4]), -3.0, 3.0)
        if mode == "6state":
            e2_ = np.clip(e2_ + 0.5 * dt_s * (k1[5] + k2[5]), -1.0, 1.0)
        pm_ = pm_ + 0.5 * dt_s * (k1[6] + k2[6])
        return d_, w_, q_, e_, ef_, e2_, pm_

    t_cur = t0
    if Yred_fault is not None and Mrec_fault is not None and fault_dur > 0.0:
        YfT = Yred_fault.T
        MfT = Mrec_fault.T
        n_f = max(20, int(round(fault_dur / min(dt, 2e-3))))
        dt_f = fault_dur / n_f
        for _ in range(n_f):
            d, w, q, e, ef, e2, pm = step_heun(d, w, q, e, ef, e2, pm, dt_f, YfT, MfT)
            t_cur += dt_f
        rt.append(t_cur)
        rd.append(d.copy())

    nsteps = int(round((t0 + H - t_cur) / dt))
    for s in range(nsteps):
        d, w, q, e, ef, e2, pm = step_heun(d, w, q, e, ef, e2, pm, dt, YredT, MrecT)
        t_cur += dt
        if (s + 1) % save_every == 0:
            rt.append(t_cur)
            rd.append(d.copy())

    return np.asarray(rt, float), np.asarray(rd, float)


# ---------------------------------------------------------------------------
# MAP-regularized canonical quotient & soft-quotient MAP closures (Prop. 1)
# ---------------------------------------------------------------------------
def identify_qaxis_quotient_map(
    blocks: list,
    Tdo_fixed: float = 6.0,
    sigma_obs: float = 3e-3,
    sigma_log_prior: float = 0.7,
    ftol: float = 1e-10,
    gtol: float = 1e-6,
    maxiter: int = 120,
) -> np.ndarray:
    """Fit MAP-regularized 3-parameter canonical quotient in log(alpha_x, alpha_k, Ta).

    Gaussian prior centered at typical synchronous unit (T'do=6 s -> alpha_x=0.05,
    alpha_k=8.333, Ta=0.5 s) stabilizes weakly excited remote generators on large grids.
    """
    n = blocks[0][1].shape[1]
    P = np.zeros((n, 4))
    log_p0 = np.log([0.05, 8.333, 0.5])
    bounds = (
        (np.log(0.005), np.log(0.4)),
        (np.log(1.0), np.log(100.0)),
        (np.log(0.05), np.log(2.5)),
    )
    inits = [log_p0, np.log([0.10, 20.0, 1.0]), np.log([0.03, 5.0, 0.25])]
    inv_s2 = 1.0 / (sigma_obs ** 2)
    inv_p2 = 1.0 / (sigma_log_prior ** 2)
    for i in range(n):
        def obj(lp):
            ax, ak, Ta = np.exp(lp)
            data_loss = sum(
                np.sum((sim_qaxis_2s(Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta, dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                for dt, dVt, dId, dEq in blocks
            )
            prior_loss = np.sum((lp - log_p0) ** 2)
            return 0.5 * inv_s2 * data_loss + 0.5 * inv_p2 * prior_loss

        best = None
        for x0 in inits:
            r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds,
                         options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter})
            if best is None or r.fun < best.fun:
                best = r
        ax, ak, Ta = np.exp(best.x)
        P[i] = [Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta]
    return P


def identify_qaxis_soft_quotient_map(
    blocks: list,
    Tdo0: float = 6.0,
    sigma_mu: float = 0.05,
    sigma_obs: float = 2e-3,
    sigma_log_prior: float = 0.7,
) -> np.ndarray:
    """Fit soft-quotient MAP closure in 4D canonical (alpha_x, alpha_k, Ta, mu) coordinates.

    Applies Gaussian prior mu ~ N(1/Tdo0, sigma_mu^2) on the sloppy decay rate and
    weak log-normal prior on (alpha_x, alpha_k, Ta) to prevent horizon drift for t ~ T'do.
    """
    n = blocks[0][1].shape[1]
    P = np.zeros((n, 4))
    mu0 = 1.0 / Tdo0
    log_p0 = np.log([0.05, 8.333, 0.5])
    bounds = (
        (np.log(0.004), np.log(0.5)),
        (np.log(0.8), np.log(130.0)),
        (np.log(0.05), np.log(2.5)),
        (1.0 / 12.0, 1.0 / 3.0),
    )
    inits = [
        [log_p0[0], log_p0[1], log_p0[2], mu0],
        [np.log(0.10), np.log(20.0), np.log(1.0), mu0],
    ]
    inv_s2 = 1.0 / (sigma_obs ** 2)
    inv_mu2 = 1.0 / (sigma_mu ** 2)
    inv_p2 = 1.0 / (sigma_log_prior ** 2)
    for i in range(n):
        def obj(r):
            ax, ak, Ta = np.exp(r[:3])
            mu = float(r[3])
            Td = 1.0 / mu
            dl = sum(
                np.sum((sim_qaxis_2s(Td, ax * Td, ak * Td, Ta, dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                for dt, dVt, dId, dEq in blocks
            )
            pl = inv_mu2 * ((mu - mu0) ** 2) + inv_p2 * float(np.sum((r[:3] - log_p0) ** 2))
            return 0.5 * inv_s2 * dl + 0.5 * pl

        best = None
        for x0 in inits:
            r = minimize(obj, x0, method="L-BFGS-B", bounds=bounds, options={"ftol": 1e-12, "gtol": 1e-8})
            if best is None or r.fun < best.fun:
                best = r
        ax, ak, Ta = np.exp(best.x[:3])
        Td = 1.0 / float(best.x[3])
        P[i] = [Td, ax * Td, ak * Td, Ta]
    return P


def identify_qaxis_quotient_eb(
    blocks: list,
    Tdo_fixed: float = 6.0,
    sigma_obs: float = 3e-3,
    kappa: float = 4.0,
    std_bounds: tuple[float, float] = (0.35, 1.5),
    ftol: float = 1e-10,
    gtol: float = 1e-6,
    maxiter: int = 120,
    return_prior: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Empirical-Bayes canonical quotient MAP estimator in log(alpha_x, alpha_k, Ta).

    Step 1 fits unregularized quotients and computes each machine's whitened 3x3 Gauss-Newton
    information matrix H_i = (1/sigma_obs^2) J_{y,i}^T J_{y,i}.
    Step 2 weights machines by excitation reliability w_i = lambda_min(H_i) / (lambda_min(H_i) + kappa)
    to estimate grid-specific center mu_eb and clipped diagonal variance var_eb from training data only.
    Step 3 re-solves per-machine MAP with prior N(mu_eb, diag(var_eb)), shrinking unexcited units
    toward the grid's excited population without biasing well-excited generators.
    """
    n = blocks[0][1].shape[1]
    P_unreg = identify_qaxis_quotient(blocks, Tdo_fixed=Tdo_fixed)
    log_nom = np.log([0.05, 8.333, 0.5])
    log_phis = np.column_stack([
        np.log(np.maximum(P_unreg[:, 1] / Tdo_fixed, 1e-6)),
        np.log(np.maximum(P_unreg[:, 2] / Tdo_fixed, 1e-6)),
        np.log(np.maximum(P_unreg[:, 3], 1e-6)),
    ])
    h_fd = 2e-3
    inv_s2 = 1.0 / (sigma_obs ** 2)
    s_mins = np.zeros(n)
    weights = np.zeros(n)
    for i in range(n):
        lx = log_phis[i]

        def y3(lp):
            ax, ak, Ta = np.exp(lp)
            return np.concatenate([
                sim_qaxis_2s(Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta, dt, dVt[:, i], dId[:, i])
                for dt, dVt, dId, _ in blocks
            ])

        Ji = np.column_stack([(y3(lx + h_fd * np.eye(3)[j]) - y3(lx - h_fd * np.eye(3)[j])) / (2.0 * h_fd) for j in range(3)])
        Hi = inv_s2 * (Ji.T @ Ji)
        smin = max(0.0, float(np.linalg.eigvalsh(Hi)[0]))
        s_mins[i] = smin
        weights[i] = smin / (smin + kappa)

    w_sum = float(np.sum(weights))
    if w_sum < 1e-6:
        mu_eb = log_nom.copy()
        var_eb = np.full(3, 0.7 ** 2)
    else:
        wn = weights / w_sum
        mu_eb = wn @ log_phis
        raw_var = wn @ ((log_phis - mu_eb[None, :]) ** 2)
        var_eb = np.clip(raw_var, std_bounds[0] ** 2, std_bounds[1] ** 2)

    inv_p2 = 1.0 / var_eb
    bounds = (
        (np.log(0.005), np.log(0.4)),
        (np.log(1.0), np.log(100.0)),
        (np.log(0.05), np.log(2.5)),
    )
    inits = [mu_eb, log_nom, np.log([0.10, 20.0, 1.0])]
    P = np.zeros((n, 4))
    for i in range(n):
        def obj(lp):
            ax, ak, Ta = np.exp(lp)
            data_loss = sum(
                np.sum((sim_qaxis_2s(Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta, dt, dVt[:, i], dId[:, i]) - dEq[:, i]) ** 2)
                for dt, dVt, dId, dEq in blocks
            )
            prior_loss = float(np.sum(inv_p2 * ((lp - mu_eb) ** 2)))
            return 0.5 * inv_s2 * data_loss + 0.5 * prior_loss

        best = None
        for x0 in inits:
            x0c = np.array([np.clip(x0[j], bounds[j][0] + 1e-4, bounds[j][1] - 1e-4) for j in range(3)])
            r = minimize(obj, x0c, method="L-BFGS-B", bounds=bounds,
                         options={"ftol": ftol, "gtol": gtol, "maxiter": maxiter})
            if best is None or r.fun < best.fun:
                best = r
        ax, ak, Ta = np.exp(best.x)
        P[i] = [Tdo_fixed, ax * Tdo_fixed, ak * Tdo_fixed, Ta]

    if return_prior:
        info = {
            "mu_eb": [round(float(x), 4) for x in mu_eb],
            "std_eb": [round(float(np.sqrt(v)), 4) for v in var_eb],
            "phi_eb": [round(float(np.exp(x)), 4) for x in mu_eb],
            "w_sum": round(w_sum, 3),
            "n_excited_w_gt_05": int(np.sum(weights > 0.5)),
            "s_min_median": round(float(np.median(s_mins)), 2),
        }
        return P, info
    return P


# ---------------------------------------------------------------------------
# Exact reverse-mode discrete Wirtinger adjoint + Hutchinson trace (Prop. 2)
# ---------------------------------------------------------------------------
def adjoint_grad_heun(
    Yred: np.ndarray,
    Mrec_g: np.ndarray,
    d0: np.ndarray,
    EqR0: np.ndarray,
    EdR0: np.ndarray,
    Emag_C: np.ndarray | None,
    Pm0: np.ndarray,
    Vt0R: np.ndarray,
    Id0R: np.ndarray,
    Iq0R: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    CdR: np.ndarray,
    Kg: np.ndarray,
    Tg: np.ndarray,
    P_q: np.ndarray,
    M_weights: np.ndarray,
    m_star: int,
    t_star_step: int,
    H: float = 4.0,
    dt: float = 2e-3,
    Yred_fault: np.ndarray | None = None,
    Mrec_fault: np.ndarray | None = None,
    fault_dur: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact reverse-mode discrete adjoint of Heun rollout for scalar COI angle delta(t*, m*).

    Returns (g_log_ax, g_log_ak, g_log_Ta, g_a, g_b) for all generators in O(1) backward pass.
    """
    n = Yred.shape[0]
    nR = len(EqR0)
    nC = n - nR
    Tdo, dXd, Ka, Ta = P_q[:, 0], P_q[:, 1], P_q[:, 2], P_q[:, 3]
    Cd0, Cd1 = CdR[:, 0], CdR[:, 1]

    def rhs(d, w, q, e, ef, pm, Yr, Mr):
        Eq = np.concatenate([EqR0 + q, Emag_C]) if nC > 0 else (EqR0 + q)
        Ed = np.concatenate([EdR0 + e, np.zeros(nC)]) if nC > 0 else (EdR0 + e)
        ejd = np.exp(1j * d)
        E = (Eq - 1j * Ed) * ejd
        I = Yr @ E
        V_R = Mr[:nR, :] @ E
        Vt_R = np.abs(V_R)
        Pe = np.real(E * np.conj(I))
        rot = I[:nR] * np.conj(ejd[:nR])
        Id_R = -np.imag(rot)
        Iq_R = np.real(rot)
        dVt = Vt_R - Vt0R
        dId = Id_R - Id0R
        dIq = Iq_R - Iq0R
        return (
            WB * w,
            a * (Pm0 + pm - Pe) + b * w,
            (ef - q - dXd * dId) / Tdo,
            Cd0 * dIq + Cd1 * e,
            (-Ka * dVt - ef) / Ta,
            (-Kg * w - pm) / Tg,
        ), (E, I, V_R, Vt_R, ejd, rot, dVt, dId, dIq, Pe)

    def vjp_rhs(ld, lw, lq, le, lef, lpm, state, aux, Yr, Mr):
        _, w, _, _, ef, pm = state
        E, I, V_R, Vt_R, ejd, rot, dVt, dId, _, Pe = aux
        lPe = -a * lw
        lpm_out = a * lw - lpm / Tg
        lw_out = WB * ld + b * lw - (Kg / Tg) * lpm
        lq_out = -lq / Tdo
        lef_out = lq / Tdo - lef / Ta
        ldId = -(dXd / Tdo) * lq
        le_out = Cd1 * le
        ldIq = Cd0 * le
        ldVt = -(Ka / Ta) * lef

        bar_V_R = (ldVt / np.maximum(Vt_R, 1e-12)) * V_R
        bar_rot = ldIq - 1j * ldId
        bar_I = np.zeros(n, dtype=complex)
        bar_I[:nR] = bar_rot * ejd[:nR]
        ld_out = np.zeros(n)
        ld_out[:nR] += np.real(bar_rot * np.conj(-1j * rot))

        bar_E = lPe * I + Yr.conj().T @ (bar_I + lPe * E) + Mr[:nR, :].conj().T @ bar_V_R
        ld_out += np.real(bar_E * np.conj(1j * E))
        bar_EqEd = bar_E[:nR] * np.conj(ejd[:nR])
        lq_out += np.real(bar_EqEd)
        le_out += np.real(bar_EqEd * np.conj(-1j))

        g_log_ax = lq * (-dXd * dId / Tdo)
        g_log_ak = lef * (-Ka * dVt / Ta)
        g_log_Ta = lef * (-((-Ka * dVt - ef) / Ta))
        g_a = lw * (Pm0 + pm - Pe)
        g_b = lw * w
        return (ld_out, lw_out, lq_out, le_out, lef_out, lpm_out), (g_log_ax, g_log_ak, g_log_Ta, g_a, g_b)

    d = d0.copy()
    w = np.zeros(n)
    q = np.zeros(nR)
    e = np.zeros(nR)
    ef = np.zeros(nR)
    pm = np.zeros(n)
    steps = []
    if Yred_fault is not None and Mrec_fault is not None and fault_dur > 0.0:
        n_f = max(20, int(round(fault_dur / min(dt, 2e-3))))
        dt_f = fault_dur / n_f
        for _ in range(n_f):
            steps.append((dt_f, Yred_fault, Mrec_fault))
        t_rem = H - fault_dur
    else:
        t_rem = H
    n_p = int(round(t_rem / dt))
    for _ in range(min(t_star_step, n_p)):
        steps.append((dt, Yred, Mrec_g))

    tape = []
    for dt_s, Yr, Mr in steps:
        st0 = (d.copy(), w.copy(), q.copy(), e.copy(), ef.copy(), pm.copy())
        k1, aux1 = rhs(*st0, Yr, Mr)
        st1 = tuple(st0[j] + dt_s * k1[j] for j in range(6))
        k2, aux2 = rhs(*st1, Yr, Mr)
        tape.append((st0, aux1, st1, aux2, Yr, Mr, dt_s))
        d, w, q, e, ef, pm = (st0[j] + 0.5 * dt_s * (k1[j] + k2[j]) for j in range(6))

    ld = -M_weights / np.sum(M_weights)
    ld[m_star] += 1.0
    lw = np.zeros(n)
    lq = np.zeros(nR)
    le = np.zeros(nR)
    lef = np.zeros(nR)
    lpm = np.zeros(n)
    ga_x = np.zeros(nR)
    ga_k = np.zeros(nR)
    ga_T = np.zeros(nR)
    g_a = np.zeros(n)
    g_b = np.zeros(n)

    for st0, aux1, st1, aux2, Yr, Mr, dt_s in reversed(tape):
        bar2 = tuple(0.5 * dt_s * x for x in (ld, lw, lq, le, lef, lpm))
        v2, gp2 = vjp_rhs(*bar2, st1, aux2, Yr, Mr)
        bar1 = tuple(0.5 * dt_s * x + dt_s * v for x, v in zip((ld, lw, lq, le, lef, lpm), v2))
        v1, gp1 = vjp_rhs(*bar1, st0, aux1, Yr, Mr)
        ld, lw, lq, le, lef, lpm = (x + v2j + v1j for x, v2j, v1j in zip((ld, lw, lq, le, lef, lpm), v2, v1))
        ga_x += gp2[0] + gp1[0]
        ga_k += gp2[1] + gp1[1]
        ga_T += gp2[2] + gp1[2]
        g_a += gp2[3] + gp1[3]
        g_b += gp2[4] + gp1[4]
    return ga_x, ga_k, ga_T, g_a, g_b


def adjoint_hutchinson_heun(
    Yred: np.ndarray,
    Mrec_g: np.ndarray,
    d0: np.ndarray,
    EqR0: np.ndarray,
    EdR0: np.ndarray,
    Emag_C: np.ndarray | None,
    Pm0: np.ndarray,
    Vt0R: np.ndarray,
    Id0R: np.ndarray,
    Iq0R: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    CdR: np.ndarray,
    Kg: np.ndarray,
    Tg: np.ndarray,
    P_q: np.ndarray,
    M_weights: np.ndarray,
    R_p: int = 8,
    seed: int = 42,
    H: float = 4.0,
    dt: float = 4e-3,
    save_every: int = 5,
    t0: float = 1.0,
    Yred_fault: np.ndarray | None = None,
    Mrec_fault: np.ndarray | None = None,
    fault_dur: float = 0.0,
    keep_idx: np.ndarray | None = None,
    return_tape: bool = False,
    dx_sal: np.ndarray | None = None,
):
    """Vectorized R-probe Rademacher adjoint estimator for RMS-normalized posterior trace.

    Supports exact implicit differentiation of salient-pole Kron coupling (dx_sal = X'_q - X'_d).
    Uses Z in {+/-1}^{T x R x n_keep} / sqrt(T * n_keep) with Z[0] = 0 so
    E[||J_F^T Z_r||_P^2] = (1 / (T * n_keep)) * tr(J_F P J_F^T) identically.
    Returns (rt, rd, g_log_ax, g_log_ak, g_log_Ta, g_mu, g_a, g_b).
    """
    n = Yred.shape[0]
    nR = len(EqR0)
    nC = n - nR
    Tdo, dXd, Ka, Ta = P_q[:, 0], P_q[:, 1], P_q[:, 2], P_q[:, 3]
    Cd0, Cd1 = CdR[:, 0], CdR[:, 1]
    if keep_idx is None:
        keep_idx = np.arange(n)
    else:
        keep_idx = np.asarray(keep_idx, dtype=int)
    n_keep = len(keep_idx)
    Mw_keep = M_weights[keep_idx] / np.sum(M_weights[keep_idx])
    dx_full = _expand_dx_sal(dx_sal, n)
    eye_n = np.eye(n) if dx_full is not None else None

    def rhs_f(d, w, q, e, ef, pm, Yr, Mr):
        Eq = np.concatenate([EqR0 + q, Emag_C]) if nC > 0 else (EqR0 + q)
        Ed = np.concatenate([EdR0 + e, np.zeros(nC)]) if nC > 0 else (EdR0 + e)
        ejd = np.exp(1j * d)
        E_iso = (Eq - 1j * Ed) * ejd
        I_iso = Yr @ E_iso
        if dx_full is not None:
            Iq_iso = np.real(I_iso * np.conj(ejd))
            M_rot = (np.conj(ejd)[:, None] * Yr) * ejd[None, :]
            S_mat = eye_n - np.imag(M_rot) * dx_full[None, :]
            Iq_s = np.linalg.solve(S_mat, Iq_iso)
            E = (Eq - 1j * (Ed + dx_full * Iq_s)) * ejd
            I = Yr @ E
        else:
            S_mat = None
            E = E_iso
            I = I_iso
        V_R = Mr[:nR, :] @ E
        Vt_R = np.abs(V_R)
        Pe = np.real(E * np.conj(I))
        rot_all = I * np.conj(ejd)
        rot = rot_all[:nR]
        Id_all = -np.imag(rot_all)
        Id_R = Id_all[:nR]
        Iq_R = np.real(rot)
        dVt = Vt_R - Vt0R
        dId = Id_R - Id0R
        dIq = Iq_R - Iq0R
        return (
            WB * w,
            a * (Pm0 + pm - Pe) + b * w,
            (ef - q - dXd * dId) / Tdo,
            Cd0 * dIq + Cd1 * e,
            (-Ka * dVt - ef) / Ta,
            (-Kg * w - pm) / Tg,
        ), (E, I, V_R, Vt_R, ejd, rot, dVt, dId, dIq, Pe, S_mat, Id_all)

    def vjp_batch(ld, lw, lq, le, lef, lpm, state, aux, Yr, Mr):
        _, w, q, _, ef, pm = state
        E, I, V_R, Vt_R, ejd, rot, dVt, dId, _, Pe, S_mat, Id_all = aux
        lPe = -lw * a[None, :]
        lpm_o = lw * a[None, :] - lpm / Tg[None, :]
        lw_o = WB * ld + lw * b[None, :] - lpm * (Kg / Tg)[None, :]
        lq_o = -lq / Tdo[None, :]
        lef_o = lq / Tdo[None, :] - lef / Ta[None, :]
        ldId = -lq * (dXd / Tdo)[None, :]
        le_o = le * Cd1[None, :]
        ldIq = le * Cd0[None, :]
        ldVt = -lef * (Ka / Ta)[None, :]
        bVR = (ldVt / np.maximum(Vt_R, 1e-12)[None, :]) * V_R[None, :]
        brot = ldIq - 1j * ldId
        bI = np.zeros((R_p, n), dtype=complex)
        bI[:, :nR] = brot * ejd[None, :nR]
        ld_o = np.zeros((R_p, n))
        ld_o[:, :nR] += np.real(brot * np.conj(-1j * rot)[None, :])
        bE_eff = lPe * I[None, :] + (bI + lPe * E[None, :]) @ Yr.conj() + bVR @ Mr[:nR, :].conj()
        if dx_full is not None:
            bIq_s = -dx_full[None, :] * np.imag(bE_eff * np.conj(ejd[None, :]))
            b_r = np.linalg.solve(S_mat.T, bIq_s.T).T
            bE = bE_eff + (b_r * ejd[None, :]) @ Yr.conj()
            ld_o -= Id_all[None, :] * b_r
        else:
            bE = bE_eff
        ld_o += np.real(bE * np.conj(1j * E)[None, :])
        bQ = bE[:, :nR] * np.conj(ejd[None, :nR])
        lq_o += np.real(bQ)
        le_o += np.real(bQ * np.conj(-1j))
        g_ax = lq * (-(dXd * dId / Tdo)[None, :])
        g_ak = lef * (-(Ka * dVt / Ta)[None, :])
        g_Ta = lef * (-((-Ka * dVt - ef) / Ta)[None, :])
        g_mu = lq * (-q[None, :])
        g_a = lw * (Pm0 + pm - Pe)[None, :]
        g_b = lw * w[None, :]
        return (ld_o, lw_o, lq_o, le_o, lef_o, lpm_o), (g_ax, g_ak, g_Ta, g_mu, g_a, g_b)

    d = d0.copy()
    w = np.zeros(n)
    q = np.zeros(nR)
    e = np.zeros(nR)
    ef = np.zeros(nR)
    pm = np.zeros(n)
    tape = []
    save_map = {0: 0}
    step_idx = 0
    save_idx = 1
    rd = [d.copy()]
    rt = [t0]
    tc = t0
    if Yred_fault is not None and Mrec_fault is not None and fault_dur > 0.0:
        n_f = max(20, int(round(fault_dur / min(dt, 2e-3))))
        dt_f = fault_dur / n_f
        for _ in range(n_f):
            st0 = (d.copy(), w.copy(), q.copy(), e.copy(), ef.copy(), pm.copy())
            k1, aux1 = rhs_f(*st0, Yred_fault, Mrec_fault)
            st1 = tuple(st0[j] + dt_f * k1[j] for j in range(6))
            k2, aux2 = rhs_f(*st1, Yred_fault, Mrec_fault)
            tape.append((st0, aux1, st1, aux2, Yred_fault, Mrec_fault, dt_f))
            d, w, q, e, ef, pm = (st0[j] + 0.5 * dt_f * (k1[j] + k2[j]) for j in range(6))
            step_idx += 1
            tc += dt_f
        save_map[step_idx] = save_idx
        save_idx += 1
        rd.append(d.copy())
        rt.append(tc)
        t_rem = H - fault_dur
    else:
        t_rem = H

    nsteps = int(round(t_rem / dt))
    for s in range(nsteps):
        st0 = (d.copy(), w.copy(), q.copy(), e.copy(), ef.copy(), pm.copy())
        k1, aux1 = rhs_f(*st0, Yred, Mrec_g)
        st1 = tuple(st0[j] + dt * k1[j] for j in range(6))
        k2, aux2 = rhs_f(*st1, Yred, Mrec_g)
        tape.append((st0, aux1, st1, aux2, Yred, Mrec_g, dt))
        d, w, q, e, ef, pm = (st0[j] + 0.5 * dt * (k1[j] + k2[j]) for j in range(6))
        step_idx += 1
        tc += dt
        if (s + 1) % save_every == 0:
            save_map[step_idx] = save_idx
            save_idx += 1
            rd.append(d.copy())
            rt.append(tc)

    rng = np.random.default_rng(seed)
    Z = rng.choice([-1.0, 1.0], size=(save_idx, R_p, n_keep)) / np.sqrt(save_idx * n_keep)
    Z[0] = 0.0

    ld = np.zeros((R_p, n))
    lw = np.zeros((R_p, n))
    lq = np.zeros((R_p, nR))
    le = np.zeros((R_p, nR))
    lef = np.zeros((R_p, nR))
    lpm = np.zeros((R_p, n))
    gx = np.zeros((R_p, nR))
    gk = np.zeros((R_p, nR))
    gT = np.zeros((R_p, nR))
    gmu = np.zeros((R_p, nR))
    g_a = np.zeros((R_p, n))
    g_b = np.zeros((R_p, n))

    for k in range(len(tape), 0, -1):
        if k in save_map:
            z = Z[save_map[k]]
            z_coi = z - np.sum(z, axis=1, keepdims=True) * Mw_keep[None, :]
            ld[:, keep_idx] += z_coi
        st0, aux1, st1, aux2, Yr, Mr, dt_s = tape[k - 1]
        bar2 = tuple(0.5 * dt_s * x for x in (ld, lw, lq, le, lef, lpm))
        v2, gp2 = vjp_batch(*bar2, st1, aux2, Yr, Mr)
        bar1 = tuple(0.5 * dt_s * x + dt_s * v for x, v in zip((ld, lw, lq, le, lef, lpm), v2))
        v1, gp1 = vjp_batch(*bar1, st0, aux1, Yr, Mr)
        ld, lw, lq, le, lef, lpm = (x + v2j + v1j for x, v2j, v1j in zip((ld, lw, lq, le, lef, lpm), v2, v1))
        gx += gp2[0] + gp1[0]
        gk += gp2[1] + gp1[1]
        gT += gp2[2] + gp1[2]
        gmu += gp2[3] + gp1[3]
        g_a += gp2[4] + gp1[4]
        g_b += gp2[5] + gp1[5]
    if return_tape:
        return np.asarray(rt, float), np.asarray(rd, float), gx, gk, gT, gmu, g_a, g_b, (tape, save_map, save_idx)
    return np.asarray(rt, float), np.asarray(rd, float), gx, gk, gT, gmu, g_a, g_b


def jvp_heun_on_tape(
    tape: list,
    save_map: dict,
    save_idx: int,
    EqR0: np.ndarray,
    EdR0: np.ndarray,
    Emag_C: np.ndarray | None,
    a: np.ndarray,
    b: np.ndarray,
    CdR: np.ndarray,
    Kg: np.ndarray,
    Tg: np.ndarray,
    P_q: np.ndarray,
    M_weights: np.ndarray,
    u_ax: np.ndarray,
    u_ak: np.ndarray,
    u_Ta: np.ndarray,
    keep_idx: np.ndarray | None = None,
    return_traj: bool = False,
    dx_sal: np.ndarray | None = None,
):
    """Exact vectorized forward-mode discrete tangent (JVP) propagation on saved Heun tape.

    Given m perturbation directions (u_ax, u_ak, u_Ta) of shape (m, nR) in log(alpha_x, alpha_k, Ta),
    computes ||A Q||_F^2 exactly with zero finite-difference truncation error, where
    A = (save_idx * n_keep)^{-1/2} D_post J_F. Supports exact salient-pole implicit tangents.
    """
    n = len(a)
    nR = len(EqR0)
    nC = n - nR
    m = u_ax.shape[0]
    Tdo, dXd, Ka, Ta = P_q[:, 0], P_q[:, 1], P_q[:, 2], P_q[:, 3]
    Cd0, Cd1 = CdR[:, 0], CdR[:, 1]
    if keep_idx is None:
        keep_idx = np.arange(n)
    else:
        keep_idx = np.asarray(keep_idx, dtype=int)
    n_keep = len(keep_idx)
    Mw_keep = M_weights[keep_idx] / np.sum(M_weights[keep_idx])
    zeros_C = np.zeros((m, nC)) if nC > 0 else None
    dx_full = _expand_dx_sal(dx_sal, n)

    def jvp_rhs(dd, dw, dq, de, defd, dpm, state, aux, Yr, Mr):
        _, _, _, _, ef, _ = state
        E, I, V_R, Vt_R, ejd, rot, dVt, dId, _, _, S_mat, Id_all = aux
        if nC > 0:
            dEq = np.concatenate([dq, zeros_C], axis=1)
            dEd = np.concatenate([de, zeros_C], axis=1)
        else:
            dEq = dq
            dEd = de
        dE_base = (dEq - 1j * dEd) * ejd[None, :] + 1j * E[None, :] * dd
        if dx_full is not None:
            rhs_iq = np.real((dE_base @ Yr.T) * np.conj(ejd[None, :])) - Id_all[None, :] * dd
            dIq_s = np.linalg.solve(S_mat, rhs_iq.T).T
            dE = dE_base - 1j * (dx_full[None, :] * dIq_s) * ejd[None, :]
        else:
            dE = dE_base
        dI = dE @ Yr.T
        dV_R = dE @ Mr[:nR, :].T
        dVt_R = np.real(np.conj(V_R[None, :]) * dV_R) / np.maximum(Vt_R[None, :], 1e-12)
        dPe = np.real(dE * np.conj(I[None, :]) + E[None, :] * np.conj(dI))
        drot = dI[:, :nR] * np.conj(ejd[None, :nR]) - 1j * rot[None, :] * dd[:, :nR]
        dId_R = -np.imag(drot)
        dIq_R = np.real(drot)
        return (
            WB * dw,
            a[None, :] * (dpm - dPe) + b[None, :] * dw,
            (defd - dq - dXd[None, :] * dId_R) / Tdo[None, :] - (dXd * dId / Tdo)[None, :] * u_ax,
            Cd0[None, :] * dIq_R + Cd1[None, :] * de,
            (-Ka[None, :] * dVt_R - defd) / Ta[None, :]
            - (Ka * dVt / Ta)[None, :] * u_ak
            - ((-Ka * dVt - ef) / Ta)[None, :] * u_Ta,
            (-Kg[None, :] * dw - dpm) / Tg[None, :],
        )

    dd = np.zeros((m, n))
    dw = np.zeros((m, n))
    dq = np.zeros((m, nR))
    de = np.zeros((m, nR))
    defd = np.zeros((m, nR))
    dpm = np.zeros((m, n))
    low_rank_var = 0.0
    traj = [np.zeros((m, n_keep))] if return_traj else None
    denom = float(save_idx * n_keep)

    for k, (st0, aux1, st1, aux2, Yr, Mr, dt_s) in enumerate(tape, start=1):
        k1 = jvp_rhs(dd, dw, dq, de, defd, dpm, st0, aux1, Yr, Mr)
        t1 = (
            dd + dt_s * k1[0],
            dw + dt_s * k1[1],
            dq + dt_s * k1[2],
            de + dt_s * k1[3],
            defd + dt_s * k1[4],
            dpm + dt_s * k1[5],
        )
        k2 = jvp_rhs(*t1, st1, aux2, Yr, Mr)
        dd = dd + 0.5 * dt_s * (k1[0] + k2[0])
        dw = dw + 0.5 * dt_s * (k1[1] + k2[1])
        dq = dq + 0.5 * dt_s * (k1[2] + k2[2])
        de = de + 0.5 * dt_s * (k1[3] + k2[3])
        defd = defd + 0.5 * dt_s * (k1[4] + k2[4])
        dpm = dpm + 0.5 * dt_s * (k1[5] + k2[5])
        if k in save_map:
            dk = dd[:, keep_idx]
            dc = dk - (dk @ Mw_keep)[:, None]
            low_rank_var += float(np.sum(dc ** 2)) / denom
            if return_traj:
                traj.append(dc.copy())

    if return_traj:
        return low_rank_var, np.asarray(traj, float)
    return low_rank_var


def adjoint_hutchpp_heun(
    Yred: np.ndarray,
    Mrec_g: np.ndarray,
    d0: np.ndarray,
    EqR0: np.ndarray,
    EdR0: np.ndarray,
    Emag_C: np.ndarray | None,
    Pm0: np.ndarray,
    Vt0R: np.ndarray,
    Id0R: np.ndarray,
    Iq0R: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    CdR: np.ndarray,
    Kg: np.ndarray,
    Tg: np.ndarray,
    P_q: np.ndarray,
    P_post_list: list[np.ndarray],
    M_weights: np.ndarray,
    R_p: int = 8,
    seed: int = 42,
    H: float = 4.0,
    dt: float = 4e-3,
    save_every: int = 5,
    t0: float = 1.0,
    Yred_fault: np.ndarray | None = None,
    Mrec_fault: np.ndarray | None = None,
    fault_dur: float = 0.0,
    keep_idx: np.ndarray | None = None,
    dx_sal: np.ndarray | None = None,
) -> tuple[float, dict]:
    """Unbiased exact-JVP Hutch++ variance-reduced posterior variance estimator (Meyer et al. 2021).

    Splits R_p adjoint probes into m = max(2, R_p // 2) sketching probes and R2 = R_p - m
    independent residual probes for A = (N_t N_keep)^{-1/2} D_mask J_F P^{1/2}.
    Computes the low-rank projection ||A Q||_F^2 via m exact vectorized forward-mode discrete
    tangent (JVP) passes along the saved primal Heun tape (zero step-size truncation error),
    plus unbiased residual (1/R2) sum ||(I - Q Q^T) A^T z_r||_2^2.
    Returns (gamma_post_sq_rad2, diag_dict).
    """
    n = Yred.shape[0]
    nR = len(EqR0)
    if keep_idx is None:
        keep_idx = np.arange(n)
    else:
        keep_idx = np.asarray(keep_idx, dtype=int)
    n_keep = len(keep_idx)

    m = max(1, R_p // 2) if R_p < 4 else max(2, R_p // 2)
    R2 = max(1, R_p - m)
    total_probes = m + R2

    rt, rd, gx, gk, gT, _, _, _, tape_pack = adjoint_hutchinson_heun(
        Yred, Mrec_g, d0, EqR0, EdR0, Emag_C,
        Pm0, Vt0R, Id0R, Iq0R, a, b, CdR, Kg, Tg, P_q, M_weights,
        R_p=total_probes, seed=seed, H=H, dt=dt, save_every=save_every, t0=t0,
        Yred_fault=Yred_fault, Mrec_fault=Mrec_fault, fault_dur=fault_dur,
        keep_idx=keep_idx, return_tape=True, dx_sal=dx_sal,
    )
    tape, save_map, save_idx = tape_pack

    P_sqrt = []
    for i in range(nR):
        evals, evecs = np.linalg.eigh(0.5 * (P_post_list[i] + P_post_list[i].T))
        evals = np.maximum(evals, 0.0)
        P_sqrt.append((evecs * np.sqrt(evals)[None, :]) @ evecs.T)

    # Apply P^{1/2} block-diagonally to adjoint probes g_r = J_F^T z_r
    W = np.zeros((total_probes, nR * 3))
    for i in range(nR):
        gi = np.stack([gx[:, i], gk[:, i], gT[:, i]], axis=-1)  # (total_probes, 3)
        W[:, i * 3:(i + 1) * 3] = gi @ P_sqrt[i]

    S = W[:m].T  # (3*nR, m)
    Q, _ = np.linalg.qr(S, mode="reduced")
    m_eff = Q.shape[1]

    # Map orthonormal columns Q through P^{1/2} into log(alpha_x, alpha_k, Ta)
    u_ax = np.zeros((m_eff, nR))
    u_ak = np.zeros((m_eff, nR))
    u_Ta = np.zeros((m_eff, nR))
    for i in range(nR):
        vi = Q[i * 3:(i + 1) * 3, :].T @ P_sqrt[i]  # (m_eff, 3)
        u_ax[:, i] = vi[:, 0]
        u_ak[:, i] = vi[:, 1]
        u_Ta[:, i] = vi[:, 2]

    low_rank_var = jvp_heun_on_tape(
        tape, save_map, save_idx, EqR0, EdR0, Emag_C,
        a, b, CdR, Kg, Tg, P_q, M_weights,
        u_ax, u_ak, u_Ta, keep_idx=keep_idx, return_traj=False, dx_sal=dx_sal,
    )

    # Unbiased residual trace term on independent probes W[m:]
    G_res = W[m:].T  # (3*nR, R2)
    G_perp = G_res - Q @ (Q.T @ G_res)
    res_var = float(np.mean(np.sum(G_perp ** 2, axis=0)))
    total_var = low_rank_var + res_var
    return total_var, {
        "low_rank_var": low_rank_var,
        "res_var": res_var,
        "total_var": total_var,
        "low_rank_frac": low_rank_var / max(total_var, 1e-30),
        "m_sketch": int(m_eff),
        "r_res": int(R2),
        "n_steps_t": int(save_idx),
    }


# ---------------------------------------------------------------------------
# Causal vs. zero-phase complementary angle filter (white & colored PMU noise)
# ---------------------------------------------------------------------------
def eval_angle_filter_event(
    ev: dict,
    causal: bool = True,
    sigma_v: float = 1e-3,
    colored_rho: float = 0.0,
    fc_hz: float = 0.25,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Evaluate complementary rotor-angle estimator and propagated transient flux error.

    Returns (rms_angle_err_deg, max_angle_err_deg, eq_flux_nrmse_pct) on post-disturbance t >= 1.0 s.
    """
    rng = np.random.default_rng(seed)
    t = ev["t"]
    dt = float(t[1] - t[0])
    fs = 1.0 / dt
    n = ev["n_gen"]
    ejd = np.exp(1j * ev["delta"])
    V_true = (ev["vq"] - 1j * ev["vd"]) * ejd
    I_true = (ev["Iq"] - 1j * ev["Id"]) * ejd

    def gen_noise(shape, sig):
        z = rng.normal(0.0, sig / np.sqrt(2.0), shape) + 1j * rng.normal(0.0, sig / np.sqrt(2.0), shape)
        if colored_rho <= 0.0:
            return z
        out = np.zeros_like(z)
        s_in = np.sqrt(1.0 - colored_rho ** 2)
        out[0] = z[0]
        for k in range(1, shape[0]):
            out[k] = colored_rho * out[k - 1] + s_in * z[k]
        return out

    V_obs = V_true + gen_noise(V_true.shape, sigma_v)
    I_obs = I_true + gen_noise(I_true.shape, sigma_v)
    X_eff = np.zeros(n)
    for i in range(n):
        v0 = V_true[0, i] * np.exp(-1j * ev["delta"][0, i])
        i0 = I_true[0, i] * np.exp(-1j * ev["delta"][0, i])
        X_eff[i] = -np.imag(v0) / max(np.real(i0), 1e-6)
    ang_alg = np.unwrap(np.angle(V_obs + 1j * X_eff[None, :] * I_obs), axis=0)
    ang_alg += np.round((ev["delta"][0:1, :] - ang_alg[0:1, :]) / (2.0 * np.pi)) * 2.0 * np.pi
    th_v = np.unwrap(np.angle(V_obs), axis=0)
    b_lp, a_lp = butter(2, min(fc_hz / (0.5 * fs), 0.95), btype="low")
    b_dv, a_dv = butter(2, min(8.0 / (0.5 * fs), 0.95), btype="low")
    if causal:
        th_f = lfilter(b_dv, a_dv, th_v - th_v[0:1], axis=0) + th_v[0:1]
        om_bus = np.vstack([np.zeros((1, n)), np.diff(th_f, axis=0) / (dt * WB)])
        ang_int = ev["delta"][0:1, :] + np.cumsum(WB * om_bus * dt, axis=0)
        diff = ang_alg - ang_int
        hat_d = ang_int + lfilter(b_lp, a_lp, diff - diff[0:1], axis=0) + diff[0:1]
    else:
        th_f = filtfilt(b_dv, a_dv, th_v, axis=0)
        om_bus = np.gradient(th_f, dt, axis=0) / WB
        ang_int = ev["delta"][0:1, :] + np.cumsum(WB * om_bus * dt, axis=0)
        diff = ang_alg - ang_int
        hat_d = ang_int + filtfilt(b_lp, a_lp, diff, axis=0)
    err_deg = np.degrees(np.abs(hat_d[100:] - ev["delta"][100:]))
    rot_hat = np.exp(-1j * hat_d)
    V_dq_h = V_obs * rot_hat
    I_dq_h = I_obs * rot_hat
    Eq_hat = np.real(V_dq_h) + ev["xd1"][None, :] * (-np.imag(I_dq_h))
    Eq_ref = ev["vq"] + ev["xd1"][None, :] * ev["Id"]
    flux_nrmse = 100.0 * np.sqrt(np.mean((Eq_hat[100:] - Eq_ref[100:]) ** 2)) / np.sqrt(np.mean(Eq_ref[100:] ** 2))
    return float(np.sqrt(np.mean(err_deg ** 2))), float(np.max(err_deg)), float(flux_nrmse)


# ---------------------------------------------------------------------------
# IEEE C37.118.1a M-class FIR dynamic phasor filter & angle estimator
# ---------------------------------------------------------------------------
def apply_mclass_pmu_filter(
    ev: dict,
    sigma_v: float = 1e-3,
    fc_hz: float = 8.19,
    n_taps: int = 17,
    align_timestamp: bool = True,
    seed: int = 0,
) -> dict:
    """Filter complex terminal phasors with an IEEE C37.118.1a M-class-like FIR filter.

    At fs = 100 Hz reporting cadence, a 17-tap Hamming-windowed low-pass FIR with cutoff
    fc_hz = 8.19 Hz (matching Annex C M-class 60 fps passband) yields a 160 ms aperture and
    80 ms group delay. Steady-state pre-padding prevents startup transients.
    """
    rng = np.random.default_rng(seed)
    t = ev["t"]
    dt = float(t[1] - t[0])
    fs = 1.0 / dt
    h_fir = firwin(n_taps, fc_hz / (0.5 * fs), window="hamming")
    delay = (n_taps - 1) // 2
    ejd = np.exp(1j * ev["delta"])
    V_net = (ev["vq"] - 1j * ev["vd"]) * ejd
    I_net = (ev["Iq"] - 1j * ev["Id"]) * ejd

    def _filt(X: np.ndarray) -> np.ndarray:
        Xp = np.vstack([np.repeat(X[0:1, :], n_taps - 1, axis=0), X])
        Xf = lfilter(h_fir, 1.0, Xp, axis=0)[n_taps - 1:]
        if align_timestamp and delay > 0:
            Xf = np.vstack([Xf[delay:], np.repeat(Xf[-1:], delay, axis=0)])
        if sigma_v > 0.0:
            Xf = Xf + rng.normal(0.0, sigma_v / np.sqrt(2.0), Xf.shape) + 1j * rng.normal(
                0.0, sigma_v / np.sqrt(2.0), Xf.shape
            )
        return Xf

    Vf = _filt(V_net)
    If = _filt(I_net)
    out = dict(ev)
    V_dq = Vf * np.conj(ejd)
    I_dq = If * np.conj(ejd)
    out["vq"] = np.real(V_dq)
    out["vd"] = -np.imag(V_dq)
    out["Iq"] = np.real(I_dq)
    out["Id"] = -np.imag(I_dq)
    out["Vt"] = np.abs(Vf)
    out["Pe"] = np.real(Vf * np.conj(If))
    return out


def eval_angle_filter_mclass(
    ev: dict,
    sigma_v: float = 1e-3,
    fc_hz: float = 8.19,
    n_taps: int = 17,
    align_timestamp: bool = True,
    fc_lp: float = 0.25,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Evaluate causal complementary rotor-angle estimator under M-class FIR phasor filtering.

    Returns (rms_angle_err_deg, max_angle_err_deg, eq_flux_nrmse_pct) for t >= 1.0 s.
    """
    rng = np.random.default_rng(seed)
    t = ev["t"]
    dt = float(t[1] - t[0])
    fs = 1.0 / dt
    n = ev["n_gen"]
    h_fir = firwin(n_taps, fc_hz / (0.5 * fs), window="hamming")
    delay = (n_taps - 1) // 2
    ejd = np.exp(1j * ev["delta"])
    V_true = (ev["vq"] - 1j * ev["vd"]) * ejd
    I_true = (ev["Iq"] - 1j * ev["Id"]) * ejd

    def _filt(X: np.ndarray) -> np.ndarray:
        Xp = np.vstack([np.repeat(X[0:1, :], n_taps - 1, axis=0), X])
        Xf = lfilter(h_fir, 1.0, Xp, axis=0)[n_taps - 1:]
        if align_timestamp and delay > 0:
            Xf = np.vstack([Xf[delay:], np.repeat(Xf[-1:], delay, axis=0)])
        if sigma_v > 0.0:
            Xf = Xf + rng.normal(0.0, sigma_v / np.sqrt(2.0), Xf.shape) + 1j * rng.normal(
                0.0, sigma_v / np.sqrt(2.0), Xf.shape
            )
        return Xf

    V_obs = _filt(V_true)
    I_obs = _filt(I_true)
    X_eff = np.zeros(n)
    for i in range(n):
        v0 = V_true[0, i] * np.exp(-1j * ev["delta"][0, i])
        i0 = I_true[0, i] * np.exp(-1j * ev["delta"][0, i])
        X_eff[i] = -np.imag(v0) / max(np.real(i0), 1e-6)
    ang_alg = np.unwrap(np.angle(V_obs + 1j * X_eff[None, :] * I_obs), axis=0)
    ang_alg += np.round((ev["delta"][0:1, :] - ang_alg[0:1, :]) / (2.0 * np.pi)) * 2.0 * np.pi
    th_v = np.unwrap(np.angle(V_obs), axis=0)
    b_lp, a_lp = butter(2, min(fc_lp / (0.5 * fs), 0.95), btype="low")
    b_dv, a_dv = butter(2, min(8.0 / (0.5 * fs), 0.95), btype="low")
    th_f = lfilter(b_dv, a_dv, th_v - th_v[0:1], axis=0) + th_v[0:1]
    om_bus = np.vstack([np.zeros((1, n)), np.diff(th_f, axis=0) / (dt * WB)])
    ang_int = ev["delta"][0:1, :] + np.cumsum(WB * om_bus * dt, axis=0)
    diff = ang_alg - ang_int
    hat_d = ang_int + lfilter(b_lp, a_lp, diff - diff[0:1], axis=0) + diff[0:1]
    err_deg = np.degrees(np.abs(hat_d[100:] - ev["delta"][100:]))
    rot_hat = np.exp(-1j * hat_d)
    V_dq_h = V_obs * rot_hat
    I_dq_h = I_obs * rot_hat
    Eq_hat = np.real(V_dq_h) + ev["xd1"][None, :] * (-np.imag(I_dq_h))
    Eq_ref = ev["vq"] + ev["xd1"][None, :] * ev["Id"]
    flux_nrmse = 100.0 * np.sqrt(np.mean((Eq_hat[100:] - Eq_ref[100:]) ** 2)) / np.sqrt(np.mean(Eq_ref[100:] ** 2))
    return float(np.sqrt(np.mean(err_deg ** 2))), float(np.max(err_deg)), float(flux_nrmse)


# ---------------------------------------------------------------------------
# Sub-millisecond differential post-fault topology-consistency gate
# ---------------------------------------------------------------------------
def differential_topology_residual(
    ev: dict,
    Ypre_a: np.ndarray,
    Ypost_a: np.ndarray,
    xd_a: np.ndarray,
    sigma_v: float = 1e-3,
    seed: int = 0,
    i_pre: int = 99,
    i_post: int = 101,
) -> tuple[float, float, float, float]:
    """Check Kron-vs-PMU power residual jump across a contingency to flag topology errors.

    Differencing post-fault (i_post) against pre-fault (i_pre) cancels static Y_bus/X'_d biases.
    Returns (max_abs_dP, l2_dP, max_abs_dV, latency_ms).
    """
    rng = np.random.default_rng(seed)
    n = ev["n_gen"]
    nv_pre = rng.normal(0.0, sigma_v, (4, n)) if sigma_v > 0.0 else np.zeros((4, n))
    nv_post = rng.normal(0.0, sigma_v, (4, n)) if sigma_v > 0.0 else np.zeros((4, n))
    t_s = time.perf_counter()
    Yp_r, Mp_r = build_kron(Ypre_a, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], xd_a)
    Yq_r, Mq_r = build_kron(Ypost_a, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], xd_a)

    def _res(Yr: np.ndarray, Mr: np.ndarray, idx: int, nv: np.ndarray):
        vd = ev["vd"][idx] + nv[0]
        vq = ev["vq"][idx] + nv[1]
        Id = ev["Id"][idx] + nv[2]
        Iq = ev["Iq"][idx] + nv[3]
        Eq = vq + xd_a * Id
        Ed = vd - xd_a * Iq
        Pe_m = vd * Id + vq * Iq
        Vt_m = np.sqrt(vd ** 2 + vq ** 2)
        Pe_k, Vt_k, _, _ = kron_eval(Yr, Mr, ev["delta"][idx], Eq, Ed)
        return Pe_k - Pe_m, Vt_k - Vt_m

    rP0, rV0 = _res(Yp_r, Mp_r, i_pre, nv_pre)
    rP1, rV1 = _res(Yq_r, Mq_r, i_post, nv_post)
    latency_ms = (time.perf_counter() - t_s) * 1000.0
    dP = rP1 - rP0
    dV = rV1 - rV0
    return float(np.max(np.abs(dP))), float(np.linalg.norm(dP)), float(np.max(np.abs(dV))), float(latency_ms)
