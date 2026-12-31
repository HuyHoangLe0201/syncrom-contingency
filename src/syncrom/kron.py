"""Network admittance reduction, isotropic/salient-pole Kron coupling, and topology gating."""
from __future__ import annotations

import time
import numpy as np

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
