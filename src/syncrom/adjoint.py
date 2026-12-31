"""Exact discrete Wirtinger reverse-mode adjoints, forward JVPs, Hutchinson, and deflated Hutch++."""
from __future__ import annotations

import time
import numpy as np

from .kron import _expand_dx_sal, kron_eval, kron_eval_salient

WB = 2.0 * np.pi * 60.0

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
