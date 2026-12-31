"""PMU noise injection, causal complementary angle filtering, and IEEE C37.118.1a M-class FIR."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, firwin, lfilter, savgol_filter

WB = 2.0 * np.pi * 60.0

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
