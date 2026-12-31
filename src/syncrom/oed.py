"""Posterior forecastability indices and convex minimax optimal experimental design (Frank-Wolfe + Fedorov)."""
from __future__ import annotations

import numpy as np

from .identification import sim_qaxis_2s

SIG_OBS_MAP = 3e-3
SIG_PRIOR_LOG = 0.7
LAM_PRIOR = (SIG_OBS_MAP / SIG_PRIOR_LOG) ** 2


def posterior_covariance(
    j_y: np.ndarray,
    sigma_obs: float = SIG_OBS_MAP,
    lam: np.ndarray | float = SIG_PRIOR_LOG ** (-2),
) -> np.ndarray:
    """Compute exact linearized MAP posterior covariance P = sigma_obs^2 (J_y^T J_y + sigma_obs^2 Lambda)^-1."""
    p = j_y.shape[1]
    lam_mat = lam * np.eye(p) if np.ndim(lam) == 0 else np.asarray(lam, dtype=float)
    prec = j_y.T @ j_y + (sigma_obs ** 2) * lam_mat
    return (sigma_obs ** 2) * np.linalg.inv(prec)


def jac_y_3param(blocks: list, P_quo: np.ndarray, Tdo_fixed: float = 4.8, h: float = 2e-3) -> list[np.ndarray]:
    """Per-machine identification Jacobian Jy wrt log(alpha_x, alpha_k, Ta)."""
    n = P_quo.shape[0]
    j_list: list[np.ndarray] = []
    for i in range(n):
        lx = np.log([P_quo[i, 1] / Tdo_fixed, P_quo[i, 2] / Tdo_fixed, P_quo[i, 3]])

        def y3(r: np.ndarray) -> np.ndarray:
            e = np.exp(r)
            return np.concatenate([
                sim_qaxis_2s(Tdo_fixed, float(e[0] * Tdo_fixed), float(e[1] * Tdo_fixed), float(e[2]), dt, dVt[:, i], dId[:, i])
                for dt, dVt, dId, _ in blocks
            ])

        ji = np.column_stack([(y3(lx + h * np.eye(3)[j]) - y3(lx - h * np.eye(3)[j])) / (2.0 * h) for j in range(3)])
        j_list.append(ji)
    return j_list


def jac_y_4param(blocks: list, P_raw: np.ndarray, h: float = 2e-3) -> list[np.ndarray]:
    """Per-machine identification Jacobian Jy wrt log(T'do, dXd, Ka, Ta)."""
    n = P_raw.shape[0]
    j_list: list[np.ndarray] = []
    for i in range(n):
        lx = np.log(P_raw[i])

        def y4(r: np.ndarray) -> np.ndarray:
            e = np.exp(r)
            return np.concatenate([
                sim_qaxis_2s(float(e[0]), float(e[1]), float(e[2]), float(e[3]), dt, dVt[:, i], dId[:, i])
                for dt, dVt, dId, _ in blocks
            ])

        ji = np.column_stack([(y4(lx + h * np.eye(4)[j]) - y4(lx - h * np.eye(4)[j])) / (2.0 * h) for j in range(4)])
        j_list.append(ji)
    return j_list


def gamma_from_jacs(JF_list: list[np.ndarray], Jy_list: list[np.ndarray], lam: float = 1e-4) -> dict:
    """Compute regularized aligned gain, RMS forecastability, naive bound, and FIM condition numbers."""
    g2_list, gf_list, naive_list, cond_list, gk_all = [], [], [], [], []
    for jf, jy in zip(JF_list, Jy_list):
        h_mat = jy.T @ jy + lam * np.eye(jy.shape[1])
        g_mat = np.linalg.solve(h_mat, jy.T)
        jg = jf @ g_mat
        g2_list.append(float(np.linalg.norm(jg, 2)))
        gf_list.append(float(np.linalg.norm(jg, "fro")))
        _, sy, vt = np.linalg.svd(jy, full_matrices=False)
        sf = np.array([np.linalg.norm(jf @ vt[k], 2) for k in range(len(sy))])
        gk_all.append(sf / np.maximum(sy, 1e-30))
        naive_list.append(float(np.linalg.norm(jf, 2) / max(sy[-1], 1e-30)))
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
    sigma_obs: float = SIG_OBS_MAP,
) -> dict:
    """Solve convex minimax posterior OED relaxation via Frank-Wolfe, greedy, and 1-swap Fedorov exchange."""
    m_cand = len(H_cand)
    n_eval = len(M_eval)
    dim = H_cand[0][0].shape[0]
    eye_d = np.eye(dim)

    def eval_risk_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        p_list = [
            np.linalg.inv(sum(w[e] * H_cand[e][i] for e in range(m_cand)) + lam_prior * eye_d)
            for i in range(n_gen_r)
        ]
        risks = np.zeros(n_eval)
        for c in range(n_eval):
            risks[c] = sum(float(np.trace(M_eval[c][i] @ p_list[i])) for i in range(n_gen_r))
        c_max = int(np.argmax(risks))
        grad = np.zeros(m_cand)
        for i in range(n_gen_r):
            a_mat = p_list[i] @ M_eval[c_max][i] @ p_list[i]
            for e in range(m_cand):
                grad[e] -= float(np.sum(a_mat * H_cand[e][i]))
        return float(risks[c_max]), grad

    def eval_dopt(sel: list[int]) -> float:
        return sum(
            float(np.linalg.slogdet(sum(H_cand[e][i] for e in sel) + lam_prior * eye_d)[1])
            for i in range(n_gen_r)
        )

    out: dict = {}
    for k in k_values:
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

        sel_g: list[int] = []
        for _ in range(k):
            rem = [e for e in range(m_cand) if e not in sel_g]
            best_e = min(rem, key=lambda e: eval_risk_and_grad(np.eye(m_cand)[sel_g + [e]].sum(axis=0))[0])
            sel_g.append(best_e)
        val_g = eval_risk_and_grad(np.eye(m_cand)[sel_g].sum(axis=0))[0]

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
            "lb_rms_deg": round(float(np.degrees(lb_s) * sigma_obs), 4),
            "rel_rms_deg": round(float(np.degrees(np.sqrt(best_val)) * sigma_obs), 4),
            "greedy_rms_deg": round(float(np.degrees(np.sqrt(val_g)) * sigma_obs), 4),
            "exch_rms_deg": round(float(np.degrees(np.sqrt(val_ex)) * sigma_obs), 4),
            "dopt_rms_deg": round(float(np.degrees(np.sqrt(val_d)) * sigma_obs), 4),
            "gap_greedy_pct": round(float(gap_g), 2),
            "gap_exch_pct": round(float(gap_ex), 2),
        }
    return out
