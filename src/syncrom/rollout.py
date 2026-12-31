"""Vectorized Heun time-domain simulator for isotropic and salient-pole Kron-reduced synchronous grids."""
from __future__ import annotations

import numpy as np

from .kron import _expand_dx_sal, kron_eval, kron_eval_salient

WB = 2.0 * np.pi * 60.0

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
