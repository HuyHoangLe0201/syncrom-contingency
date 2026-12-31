"""Weak-form swing identification, canonical quotient q-axis closures, and governor droop fitting."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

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


def harmonic_minimax_rate(t_min: float, t_max: float) -> tuple[float, float]:
    """Return the unique minimax harmonic decay rate mu_0* and time constant T'_do,0 on [t_min, t_max]."""
    if not (0.0 < t_min < t_max):
        raise ValueError("Require 0 < t_min < t_max.")
    mu0 = 0.5 * (1.0 / t_min + 1.0 / t_max)
    return float(mu0), float(1.0 / mu0)


@dataclass
class QuotientClosureModel:
    """High-level wrapper for canonical quotient q-axis identification and simulation.

    Supports hard-quotient MAP (``mode="map"``), soft-quotient MAP (``mode="soft_map"``),
    empirical Bayes (``mode="eb"``), and unregularized quotient least squares (``mode="unreg"``).
    """

    t_do_fixed: float = 4.8
    mode: str = "map"
    sigma_obs: float = 3e-3
    sigma_log_prior: float = 0.7
    sigma_mu: float = 0.05
    params_: np.ndarray | None = field(default=None, init=False, repr=False)

    def fit(self, blocks: list) -> "QuotientClosureModel":
        """Fit per-machine q-axis closure parameters from ``prep_closure_blocks`` output."""
        if self.mode == "map":
            self.params_ = identify_qaxis_quotient_map(
                blocks,
                Tdo_fixed=self.t_do_fixed,
                sigma_obs=self.sigma_obs,
                sigma_log_prior=self.sigma_log_prior,
            )
        elif self.mode == "soft_map":
            self.params_ = identify_qaxis_soft_quotient_map(
                blocks,
                Tdo0=self.t_do_fixed,
                sigma_mu=self.sigma_mu,
                sigma_obs=self.sigma_obs,
                sigma_log_prior=self.sigma_log_prior,
            )
        elif self.mode == "eb":
            self.params_ = identify_qaxis_quotient_eb(
                blocks,
                Tdo_fixed=self.t_do_fixed,
                sigma_obs=self.sigma_obs,
            )
        elif self.mode == "unreg":
            self.params_ = identify_qaxis_quotient(blocks, Tdo_fixed=self.t_do_fixed)
        else:
            raise ValueError(f"Unknown mode: {self.mode!r}")
        return self

    def predict(self, dt: float, d_vt: np.ndarray, d_id: np.ndarray, machine_idx: int = 0) -> np.ndarray:
        """Simulate deviation trajectory dE'_q(t) for one fitted machine."""
        if self.params_ is None:
            raise RuntimeError("Call fit() before predict().")
        t_do, d_xd, k_a, t_a = self.params_[machine_idx]
        return sim_qaxis_2s(float(t_do), float(d_xd), float(k_a), float(t_a), dt, d_vt, d_id)
