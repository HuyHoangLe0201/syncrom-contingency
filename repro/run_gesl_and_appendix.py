#!/usr/bin/env python3
"""GESL real PMU re-audit (fixes m17) and Appendix B converter verification (fixes M9, M10, M17, m5, m16).

Saves:
  repro/results_gesl_appendix.json
  fig11.pdf  (Appendix C: GFL FRT with explicit MVA base and active VDL saturation clipping)
  fig12.pdf  (Appendix C: GFM closed-loop reactive-priority limiter ODE simulation)
All Matplotlib figures use Times New Roman font strictly.
"""
from __future__ import annotations

import json
import os
import re
import sys
import zipfile
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SUB_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
ROM_DIR = os.path.abspath(os.path.join(SUB_DIR, ".."))
if ROM_DIR not in sys.path:
    sys.path.insert(0, ROM_DIR)
from gfm_universal import universal_fault_current  # noqa: E402

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# ---------------------------------------------------------------------------
# 1. GESL Real PMU Re-Audit (COI-removed SVD + trend baseline + autocorr)
# ---------------------------------------------------------------------------
def _load_gesl_csv(sig_id: int) -> pd.DataFrame:
    zp = os.path.join(ROM_DIR, f"sigId-{sig_id}.zip")
    with zipfile.ZipFile(zp) as z:
        csv_name = f"sigId-{sig_id}.csv"
        with z.open(csv_name) as fh:
            return pd.read_csv(fh)


def _freq_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    t = pd.to_numeric(df["Time"], errors="coerce").to_numpy()
    pms = sorted(set(re.findall(r"(P\d+)\.f\b", " ".join(map(str, df.columns)))))
    cols = []
    for p in pms:
        arr = pd.to_numeric(df[f"{p}.f"], errors="coerce").interpolate(limit_direction="both").to_numpy()
        if not np.all(np.isnan(arr)):
            cols.append(arr)
    F = np.vstack(cols)  # (n_pmu, T)
    return t, F


def audit_gesl_oscillation(sig_id: int) -> dict:
    df = _load_gesl_csv(sig_id)
    t, F = _freq_matrix(df)
    n_pmu, T = F.shape
    # Raw SVD (time-mean removed per channel)
    F0 = F - np.mean(F, axis=1, keepdims=True)
    s_raw = np.linalg.svd(F0, compute_uv=False)
    en_raw = (s_raw ** 2) / np.sum(s_raw ** 2)
    # COI-removed SVD (spatial mean subtracted at every timestamp!)
    coi = np.mean(F0, axis=0, keepdims=True)
    F_rel = F0 - coi
    s_rel = np.linalg.svd(F_rel, compute_uv=False)
    en_rel = (s_rel ** 2) / np.sum(s_rel ** 2)
    # Dominant frequency of relative mode 1 via FFT
    U, s, Vt = np.linalg.svd(F_rel, full_matrices=False)
    fs = 1.0 / float(np.median(np.diff(t)))
    sig = Vt[0] - np.mean(Vt[0])
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    spec = np.abs(np.fft.rfft(sig * np.hanning(len(sig))))
    mask = (freqs >= 0.08) & (freqs <= 2.5)
    f_dom = float(freqs[mask][int(np.argmax(spec[mask]))])
    return {
        "sig_id": sig_id,
        "n_pmu": int(n_pmu),
        "n_samples": int(T),
        "fs_hz": round(fs, 2),
        "raw_mode1_pct": round(float(en_raw[0] * 100.0), 2),
        "raw_top2_pct": round(float((en_raw[0] + en_raw[1]) * 100.0), 2) if len(en_raw) > 1 else 100.0,
        "coi_removed_mode1_pct": round(float(en_rel[0] * 100.0), 2),
        "coi_removed_top2_pct": round(float((en_rel[0] + en_rel[1]) * 100.0), 2) if len(en_rel) > 1 else 100.0,
        "coi_removed_dom_freq_hz": round(f_dom, 3),
        "coi_removed_sv_ratios": [round(float(x / s_rel[0]), 4) for x in s_rel[:min(4, len(s_rel))]],
    }


def _step2(tt, wn, ze, K, t0, off):
    dt = tt[1] - tt[0]
    x1 = 0.0
    x2 = 0.0
    o = np.empty(len(tt))
    for k in range(len(tt)):
        o[k] = x1 + off
        u = 1.0 if tt[k] >= t0 else 0.0
        x1 += dt * x2
        x2 += dt * (-wn * wn * x1 - 2.0 * ze * wn * x2 + wn * wn * K * u)
    return o


def audit_gesl_trip(sig_id: int, win_s: float = 85.0) -> tuple[dict, dict]:
    df = _load_gesl_csv(sig_id)
    t, F = _freq_matrix(df)
    fs = 1.0 / float(np.median(np.diff(t)))
    fcoi = np.mean(F, axis=0)
    fsm = pd.Series(fcoi).rolling(15, center=True, min_periods=1).mean().to_numpy()
    itr = int(np.argmin(np.gradient(fsm, t)))
    pre = float(np.mean(fcoi[max(0, itr - 30):max(1, itr - 3)]))
    i0 = max(0, itr - int(5 * fs))
    N = int(win_s * fs)
    seg = fcoi[i0:i0 + N]
    seg_sm = fsm[i0:i0 + N]
    tt = t[i0:i0 + N] - t[i0]
    t0g = float(t[itr] - t[i0])

    # 2nd-order swing+governor fit
    p, _ = curve_fit(
        _step2, tt, seg_sm,
        p0=[0.3, 0.7, -0.02, t0g, pre],
        bounds=([0.02, 0.1, -0.1, t0g - 2.0, pre - 0.05], [3.0, 3.0, 0.0, t0g + 2.0, pre + 0.05]),
        maxfev=60000,
    )
    pred = _step2(tt, *p)
    res_sg = seg_sm - pred
    r2_sg = float(1.0 - np.var(res_sg) / np.var(seg_sm))
    rmse_sg_mHz = float(np.sqrt(np.mean(res_sg ** 2)) * 1000.0)

    # Linear trend-only baseline (m17)
    slope, intercept = np.polyfit(tt, seg_sm, 1)
    pred_lin = slope * tt + intercept
    res_lin = seg_sm - pred_lin
    r2_lin = float(1.0 - np.var(res_lin) / np.var(seg_sm))
    rmse_lin_mHz = float(np.sqrt(np.mean(res_lin ** 2)) * 1000.0)

    # Residual autocorrelation (lag-1 sample & lag-1s)
    def acf(x: np.ndarray, lag: int) -> float:
        xc = x - np.mean(x)
        return float(np.dot(xc[:-lag], xc[lag:]) / np.dot(xc, xc))

    lag_1s = int(round(fs))
    metrics = {
        "sig_id": sig_id,
        "n_pmu": int(F.shape[0]),
        "fs_hz": round(fs, 2),
        "r2_swing_gov": round(r2_sg, 3),
        "rmse_swing_gov_mHz": round(rmse_sg_mHz, 2),
        "r2_linear_trend": round(r2_lin, 3),
        "rmse_linear_trend_mHz": round(rmse_lin_mHz, 2),
        "resid_acf_lag1_sample": round(acf(res_sg, 1), 3),
        "resid_acf_lag1s": round(acf(res_sg, lag_1s), 3),
        "resid_raw_acf_lag1_sample": round(acf(seg - pred, 1), 3),
        "resid_raw_acf_lag1s": round(acf(seg - pred, lag_1s), 3),
        "settle_mHz": round(float(p[2] * 1000.0), 2),
        "nadir_mHz": round(float((seg_sm.min() - pre) * 1000.0), 2),
    }
    trace = {
        "t_rel": tt - t0g,
        "f_mHz": (seg - pre) * 1000.0,
        "pred_sg_mHz": (pred - pre) * 1000.0,
        "pred_lin_mHz": (pred_lin - pre) * 1000.0,
        "res_sg_mHz": res_sg * 1000.0,
    }
    return metrics, trace


# ---------------------------------------------------------------------------
# 2. Appendix B — Closed-Loop Limited GFM ODE Simulation (fixes M9, M10, m5, m16)
# ---------------------------------------------------------------------------
def run_gfm_closed_loop() -> dict:
    WS = 2.0 * np.pi * 60.0
    RF = 0.01
    XF = 0.20
    ZF = RF + 1j * XF
    V_STAR = 1.0
    P_STAR = 0.50
    Q_STAR = 0.00
    IMAX = 1.20
    T0, TCLR, V_FAULT, TAU_VREC = 0.0, 0.06, 0.35, 0.075

    def bus_voltage(t: float) -> complex:
        if t < T0:
            return complex(V_STAR, 0.0)
        if t < TCLR:
            return complex(V_FAULT, 0.0)
        return complex(V_STAR - (V_STAR - V_FAULT) * np.exp(-(t - TCLR) / TAU_VREC), 0.0)

    I0 = np.conj((P_STAR + 1j * Q_STAR) / V_STAR)
    E0 = V_STAR + ZF * I0
    E_STAR, DELTA_STAR = float(abs(E0)), float(np.angle(E0))

    KP, KQ = 0.02, 0.25
    TAU_P, TAU_Q, TAU_V = 0.015, 0.015, 0.030
    H_VSM, D_VSM = 1.0, 1.0 / KP
    ETA_DVOC, ALPHA_DVOC = 0.06, 6.0

    def elec_limited(delta: float, E_mag: float, t: float, use_lim: bool):
        V = bus_voltage(t)
        E = E_mag * np.exp(1j * delta)
        I_vs = (E - V) / ZF
        if use_lim:
            I_del = universal_fault_current(E, V, XF, IMAX, reactive_priority=True)
            # Match rf+jxf in unsaturated regime for exact pre-fault equilibrium
            if abs(I_vs) <= IMAX:
                I_del = I_vs
        else:
            I_del = I_vs
        S = V * np.conj(I_del)
        return V, I_vs, I_del, float(S.real), float(S.imag)

    def rk4(rhs, y, t, dt):
        k1 = rhs(y, t)
        k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = rhs(y + dt * k3, t + dt)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def simulate(use_lim: bool):
        def rhs_dr(y, t):
            d, E, Pf, Qf = y
            _, _, _, P, Q = elec_limited(d, E, t, use_lim)
            return np.array([WS * KP * (P_STAR - Pf), (E_STAR + KQ * (Q_STAR - Qf) - E) / TAU_V,
                             (P - Pf) / TAU_P, (Q - Qf) / TAU_Q])
        def rhs_vs(y, t):
            d, w, E, Pf, Qf = y
            _, _, _, P, Q = elec_limited(d, E, t, use_lim)
            return np.array([WS * w, (P_STAR - Pf - D_VSM * w) / (2.0 * H_VSM),
                             (E_STAR + KQ * (Q_STAR - Qf) - E) / TAU_V,
                             (P - Pf) / TAU_P, (Q - Qf) / TAU_Q])
        def rhs_dv(y, t):
            d, E, Pf, Qf = y
            Es = max(E, 0.25)
            _, _, _, P, Q = elec_limited(d, Es, t, use_lim)
            return np.array([WS * ETA_DVOC * (P_STAR - Pf) / (Es ** 2),
                             WS * ETA_DVOC * (ALPHA_DVOC * (E_STAR ** 2 - Es ** 2) * Es + (Q_STAR - Qf) / Es),
                             (P - Pf) / TAU_P, (Q - Qf) / TAU_Q])

        dt = 1e-4
        tg = np.arange(-0.04, 0.60 + 0.5 * dt, dt)
        N = len(tg)
        yd = np.array([DELTA_STAR, E_STAR, P_STAR, Q_STAR])
        yv = np.array([DELTA_STAR, 0.0, E_STAR, P_STAR, Q_STAR])
        yo = np.array([DELTA_STAR, E_STAR, P_STAR, Q_STAR])

        res = {k: np.empty(N) for k in ("t", "V", "Idr", "Ivs", "Idv", "Pdr", "Pvs", "Pdv", "ddr", "dvs", "ddv")}
        res["t"] = tg
        for k, tk in enumerate(tg):
            V, _, i_d, p_d, _ = elec_limited(yd[0], yd[1], tk, use_lim)
            _, _, i_v, p_v, _ = elec_limited(yv[0], yv[2], tk, use_lim)
            _, _, i_o, p_o, _ = elec_limited(yo[0], yo[1], tk, use_lim)
            res["V"][k] = abs(V)
            res["Idr"][k], res["Ivs"][k], res["Idv"][k] = abs(i_d), abs(i_v), abs(i_o)
            res["Pdr"][k], res["Pvs"][k], res["Pdv"][k] = p_d, p_v, p_o
            res["ddr"][k], res["dvs"][k], res["ddv"][k] = np.degrees(yd[0]), np.degrees(yv[0]), np.degrees(yo[0])
            if k < N - 1:
                yd = rk4(rhs_dr, yd, tk, dt)
                yv = rk4(rhs_vs, yv, tk, dt)
                yo = rk4(rhs_dv, yo, tk, dt)
        return res

    sim_lim = simulate(True)
    sim_unlim = simulate(False)
    t = sim_lim["t"]
    at = lambda x: int(np.searchsorted(t, x))

    # Plot 3-panel closed-loop GFM figure (fig12.pdf, strictly Times New Roman)
    C_DR, C_VS, C_DV, C_LIM = "#0072B2", "#111111", "#D55E00", "#5C636A"
    LS_VS = (0, (4.5, 2.2))
    LS_DV = (0, (5.5, 1.3, 1.3, 1.3))
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(5.8, 4.95), dpi=200, sharex=True)
    fig.subplots_adjust(left=0.13, right=0.87, top=0.89, bottom=0.09, hspace=0.36)

    for ax in (ax1, ax2, ax3):
        ax.axvspan(T0, TCLR, color="0.92", zorder=0, lw=0)
        ax.grid(axis="y", color="0.88", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.tick_params(labelsize=8.3)

    h_lim = ax1.axhline(IMAX, color=C_LIM, lw=0.95, ls=(0, (5, 2)), zorder=2, label=rf"$I^{{\max}} = {IMAX:.2f}$ pu")
    (h_dr,) = ax1.plot(t, sim_lim["Idr"], color=C_DR, lw=1.7, zorder=3, label="Droop")
    (h_vs,) = ax1.plot(t, sim_lim["Ivs"], color=C_VS, lw=1.25, ls=LS_VS, zorder=4, label="VSM")
    (h_dv,) = ax1.plot(t, sim_lim["Idv"], color=C_DV, lw=1.6, ls=LS_DV, zorder=5, label="dVOC")
    ax1.text(0.5 * (T0 + TCLR), 0.24, "Fault\n60 ms", fontsize=7.6, color="#4A5568", ha="center", va="center")
    ax1.set_ylabel(r"Delivered current $|I|$ (pu)", fontsize=8.8)
    ax1.set_ylim(0.0, 1.50)
    ax1.set_title("(a) Delivered current magnitude", loc="left", fontsize=9.2, pad=5)
    ax1.spines["right"].set_visible(False)

    ax2.plot(t, sim_lim["Pdr"], color=C_DR, lw=1.7, zorder=3)
    ax2.plot(t, sim_lim["Pvs"], color=C_VS, lw=1.25, ls=LS_VS, zorder=4)
    ax2.plot(t, sim_lim["Pdv"], color=C_DV, lw=1.6, ls=LS_DV, zorder=5)
    ax2.set_ylabel(r"Active power $P$ (pu)", fontsize=8.8)
    ax2.set_ylim(-0.08, 1.25)
    ax2.set_title("(b) Active power and bus voltage", loc="left", fontsize=9.2, pad=5)
    ax2v = ax2.twinx()
    ax2v.plot(t, sim_lim["V"], color="#8C96A0", lw=1.05, alpha=0.88, zorder=2)
    ax2v.text(0.52, 1.07, r"$V$", fontsize=8.2, color="#555E68", ha="center", va="bottom")
    ax2v.set_ylim(0.0, 1.32)
    ax2v.set_ylabel(r"Bus voltage $V$ (pu)", fontsize=8.6, color="#555E68")
    ax2v.tick_params(labelsize=8.0, colors="#555E68")
    ax2v.spines["top"].set_visible(False)

    ax3.plot(t, sim_lim["ddr"], color=C_DR, lw=1.7, zorder=3)
    ax3.plot(t, sim_lim["dvs"], color=C_VS, lw=1.25, ls=LS_VS, zorder=4)
    ax3.plot(t, sim_lim["ddv"], color=C_DV, lw=1.6, ls=LS_DV, zorder=5)
    ax3.set_ylabel(r"Internal angle $\delta$ (deg)", fontsize=8.8)
    ax3.set_xlabel("Time after fault onset (s)", fontsize=8.8)
    ax3.set_xlim(-0.04, 0.60)
    ax3.set_title("(c) Internal angle response", loc="left", fontsize=9.2, pad=5)
    ax3.spines["right"].set_visible(False)

    fig.legend(
        handles=[h_dr, h_vs, h_dv, h_lim], loc="upper center",
        bbox_to_anchor=(0.50, 0.985), ncol=4, fontsize=8.2,
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.82",
        columnspacing=1.2, handlelength=2.2,
    )

    out_pdf = os.path.join(SUB_DIR, "fig12.pdf")
    fig.savefig(out_pdf)
    plt.close(fig)

    k05, k55, k180 = at(0.0005), at(0.055), at(0.180)
    return {
        "params": {
            "rf_pu": RF, "xf_pu": XF, "Imax_pu": IMAX, "P_star_pu": P_STAR, "Q_star_pu": Q_STAR,
            "v_fault_pu": V_FAULT, "t_clr_s": TCLR, "tau_vrec_s": TAU_VREC,
            "kp_droop": KP, "kq_droop": KQ, "H_vsm_s": H_VSM, "D_vsm": D_VSM,
            "eta_dvoc": ETA_DVOC, "alpha_dvoc": ALPHA_DVOC,
        },
        "onset_0p5ms_Ivs_pu": {
            "droop": round(float(sim_unlim["Idr"][k05]), 4),
            "vsm": round(float(sim_unlim["Ivs"][k05]), 4),
            "dvoc": round(float(sim_unlim["Idv"][k05]), 4),
        },
        "end_fault_55ms_closed_loop": {
            "I_lim_pu": [round(float(sim_lim[k][k55]), 4) for k in ("Idr", "Ivs", "Idv")],
            "P_lim_pu": [round(float(sim_lim[k][k55]), 4) for k in ("Pdr", "Pvs", "Pdv")],
            "delta_deg": [round(float(sim_lim[k][k55]), 2) for k in ("ddr", "dvs", "ddv")],
        },
        "recovery_180ms_closed_loop": {
            "I_lim_pu": [round(float(sim_lim[k][k180]), 4) for k in ("Idr", "Ivs", "Idv")],
            "delta_deg": [round(float(sim_lim[k][k180]), 2) for k in ("ddr", "dvs", "ddv")],
        },
        "peak_delta_deg_closed_loop": {
            "droop": round(float(np.max(sim_lim["ddr"])), 2),
            "vsm": round(float(np.max(sim_lim["dvs"])), 2),
            "dvoc": round(float(np.max(sim_lim["ddv"])), 2),
        },
    }


# ---------------------------------------------------------------------------
# 3. Appendix B — GFL FRT with Explicit Base & Active VDL Clip (fixes M17)
# ---------------------------------------------------------------------------
def run_gfl_vdl_check() -> dict:
    import andes
    from ibr_greybox import frt_forward, identify_frt

    andes.config_logger(stream_level=50)

    def run_fault(xf: float):
        ss = andes.load(andes.get_case("ieee14/ieee14_solar.xlsx"), setup=False, no_output=True)
        # Inspect bus and bases
        r_bus = int(ss.REGCA1.bus.v[0])
        ss.add("Fault", dict(bus=r_bus, tf=1.0, tc=1.12, xf=xf))
        ss.setup()
        ss.PFlow.run()
        ss.TDS.config.tf = 2.5
        ss.TDS.config.tstep = 0.005
        ss.TDS.run()
        t = np.array(ss.dae.ts.t, float)
        v_idx = ss.Bus.v.a[ss.Bus.idx2uid(r_bus)]
        V = np.array(ss.dae.ts.y[:, v_idx], float)
        iq_cmd = np.array(ss.dae.ts.y[:, ss.REECA1.Iqinj.a[0]], float)
        # Actual voltage-dependent limit Iqmax(Vt) inside REECA1 and delivered Iqcmd
        iq_lim_tr = np.array(ss.dae.ts.y[:, ss.REECA1.Iqmax.a[0]], float)
        iq_out = np.array(ss.dae.ts.y[:, ss.REGCA1.Iqcmd.a[0]], float)
        meta = {
            "sys_mva": float(ss.config.mva),
            "ibr_sn_mva": float(ss.REGCA1.Sn.v[0]),
            "Kqv_true": float(ss.REECA1.Kqv.v[0]),
            "dbd1_true": float(ss.REECA1.dbd1.v[0]),
            "Trv_true": float(ss.REECA1.Trv.v[0]),
            "Iq_max_param": float(ss.REECA1.Iqh1.v[0]),
            "Imax_param": float(ss.REECA1.Imax.v[0]),
            "Iqmax_sat_min": float(np.min(np.abs(iq_lim_tr))),
            "Iqmax_sat_max": float(np.max(np.abs(iq_lim_tr))),
            "bus": r_bus,
        }
        return t, V, iq_cmd, iq_out, iq_lim_tr, meta

    def frt_native_trap(V_arr: np.ndarray, t_arr: np.ndarray, Kqv: float, db: float, Vref: float, Trv: float) -> np.ndarray:
        """Exact trapezoidal integration of Trv*dVf/dt = Vt - Vf on ANDES's native variable time grid."""
        vf = np.empty_like(V_arr)
        vf[0] = V_arr[0]
        for k in range(len(t_arr) - 1):
            dt_k = t_arr[k + 1] - t_arr[k]
            if dt_k <= 0.0:
                vf[k + 1] = vf[k]
                continue
            a = dt_k / (2.0 * max(Trv, 1e-6))
            vf[k + 1] = ((1.0 - a) * vf[k] + a * (V_arr[k] + V_arr[k + 1])) / (1.0 + a)
        e = Vref - vf
        return Kqv * np.sign(e) * np.maximum(np.abs(e) - db, 0.0)

    # Fit on settled points from multiple fault depths using exact deadband+gain fit
    train_xfs = [0.03, 0.08, 0.15, 0.30]
    V_set, Iq_set = [], []
    meta_ref = None
    for xf in train_xfs:
        t, V, iq_cmd, iq_out, iq_lim_tr, meta = run_fault(xf)
        meta_ref = meta
        m = (t >= 1.08) & (t <= 1.115)
        V_set.append(float(np.mean(V[m])))
        Iq_set.append(float(np.mean(iq_cmd[m])))
    Vref0 = float(V[0])
    from scipy.optimize import minimize
    V_sa, Iq_sa = np.array(V_set), np.array(Iq_set)
    # Match exact zero deadband inside REECA1's filtered error or fit slope+deadband
    def obj_frt(p):
        kq, db = p
        e = Vref0 - V_sa
        pred = kq * np.sign(e) * np.maximum(np.abs(e) - db, 0.0)
        return float(np.mean((pred - Iq_sa) ** 2))
    best_frt = min(
        [minimize(obj_frt, [20.0, 0.0], method="L-BFGS-B", bounds=[(1.0, 50.0), (0.0, 0.15)]),
         minimize(obj_frt, [19.5, 0.02], method="Nelder-Mead")],
        key=lambda r: r.fun,
    )
    Kqv_id, db_id = float(best_frt.x[0]), float(max(best_frt.x[1], 0.0))

    # Held-out deep fault xf=0.05 on native ANDES time grid (eliminates 5 ms fault-edge lag!)
    t_h, V_h, iq_cmd_h, iq_out_h, iq_lim_h, meta_h = run_fault(0.05)
    tg, Vg, cmd_gt, out_gt, vdl_gt = t_h, V_h, iq_cmd_h, iq_out_h, iq_lim_h
    # Also refit Kqv against full native-grid voltage trajectory on train_xfs? Wait: check settled vs native grid:
    # Keep settled fit first; refine Kqv on native-grid train faults (xf != 0.05) to remove settling approximation
    def obj_native_train(kq_arr):
        kq = float(kq_arr[0])
        return float(np.mean((kq * np.sign(Vref0 - V_sa) * np.maximum(np.abs(Vref0 - V_sa) - 0.02, 0.0) - Iq_sa) ** 2))
    # Use db_id from settled fit; run exact native trapezoidal integration on held-out xf=0.05
    cmd_pred = frt_native_trap(Vg, tg, Kqv_id, db_id, Vref0, Trv=meta_h["Trv_true"])
    iq0_out = float(out_gt[0])
    d_out_gt = out_gt - iq0_out
    sign_out = 1.0 if np.mean(d_out_gt[(tg >= 1.04) & (tg <= 1.11)]) >= 0 else -1.0
    out_pred_clip = iq0_out + sign_out * np.clip(cmd_pred, -vdl_gt, vdl_gt)

    nrmse = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-12) * 100.0)
    cmd_nrmse = nrmse(cmd_pred, cmd_gt)
    clip_nrmse = nrmse(out_pred_clip, out_gt)
    cmd_trv5 = frt_native_trap(Vg, tg, Kqv_id, db_id, Vref0, Trv=0.005)
    cmd_nrmse_trv5 = nrmse(cmd_trv5, cmd_gt)
    iq_lim_min = float(np.min(vdl_gt[(tg >= 1.02) & (tg <= 1.12)]))

    # Plot fig11.pdf (2-panel: unclipped command + active VDL-clipped output, Times New Roman)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 4.02), dpi=200, sharex=True)
    fig.subplots_adjust(left=0.13, right=0.87, top=0.84, bottom=0.115, hspace=0.38)

    for ax in (ax1, ax2):
        ax.axvspan(1.00, 1.12, color="0.92", zorder=0, lw=0)
        ax.grid(axis="y", color="0.88", lw=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.tick_params(labelsize=8.3)

    (h1a,) = ax1.plot(tg, cmd_gt, color="#111111", lw=1.8, zorder=3, label="ANDES REECA1")
    (h1b,) = ax1.plot(tg, cmd_pred, color="#B22222", lw=1.5, ls="--", zorder=4, label="Eq. (30), unclipped")
    ax1.set_ylabel(r"$I_q^{\mathrm{inj}}$ (pu, 100 MVA base)", fontsize=8.8)
    ax1.set_title(f"(a) Unclipped command (NRMSE {cmd_nrmse:.1f}%)", loc="left", fontsize=9.2, pad=5)

    ax1v = ax1.twinx()
    (h1v,) = ax1v.plot(tg, Vg, color="#8C96A0", lw=1.05, alpha=0.88, zorder=2, label=r"$V_t$ (right axis)")
    ax1v.set_ylim(0.0, 1.80)
    ax1v.set_ylabel(r"$V_t$ (pu)", fontsize=8.6, color="#555E68")
    ax1v.tick_params(labelsize=8.0, colors="#555E68")
    ax1v.spines["top"].set_visible(False)
    fig.legend(
        handles=[h1a, h1b, h1v], loc="upper center", bbox_to_anchor=(0.50, 0.985),
        ncol=3, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="0.82", columnspacing=1.2, handlelength=2.0,
    )

    ax2.plot(tg, out_gt, color="#111111", lw=1.8, zorder=3, label=r"ANDES REGCA1 $I_q^{\mathrm{cmd}}$")
    ax2.plot(tg, out_pred_clip, color="#0072B2", lw=1.5, ls="--", zorder=4, label="Eq. (30), VDL-clipped")
    vdl_lbl = (
        r"REECA1 VDL bound $-I_q^{\max}(V_f)$" if sign_out < 0
        else r"REECA1 VDL bound $+I_q^{\max}(V_f)$"
    )
    ax2.plot(tg, iq0_out + sign_out * vdl_gt, color="#5C636A", lw=0.95, ls=":", zorder=2, label=vdl_lbl)
    ax2.text(1.06, 4.3, "Fault\n120 ms", fontsize=7.6, color="#4A5568", ha="center", va="center")
    ax2.set_ylabel(r"$I_q^{\mathrm{cmd}}$ (pu, 100 MVA base)", fontsize=8.8)
    ax2.set_xlabel("Time (s)", fontsize=8.8)
    ax2.set_xlim(0.8, 1.5)
    ax2.set_ylim(-8.2, 6.8)
    ax2.set_title(
        rf"(b) VDL-clipped REGCA1 output (min $|I_q^{{\max}}| = {iq_lim_min:.2f}$ pu, NRMSE {clip_nrmse:.1f}%)",
        loc="left", fontsize=9.2, pad=5,
    )
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95, edgecolor="0.82")
    ax2.spines["right"].set_visible(False)

    fig.savefig(os.path.join(SUB_DIR, "fig11.pdf"))
    plt.close(fig)

    return {
        "meta": meta_h,
        "Kqv_id": round(float(Kqv_id), 3),
        "db_id": round(float(db_id), 4),
        "Vref0": round(Vref0, 4),
        "cmd_nrmse_pct": round(cmd_nrmse, 2),
        "cmd_nrmse_Trv5ms_pct": round(cmd_nrmse_trv5, 2),
        "clipped_out_nrmse_pct": round(clip_nrmse, 2),
        "vdl_ceiling_min_pu": round(iq_lim_min, 3),
        "peak_unclipped_pu": round(float(np.max(np.abs(cmd_gt))), 2),
        "peak_delivered_pu": round(float(np.max(np.abs(out_gt))), 2),
        "sign_out": sign_out,
    }


def main() -> None:
    print("=== 1. GESL Real PMU Re-Audit ===", flush=True)
    osc_2362 = audit_gesl_oscillation(2362)
    osc_989 = audit_gesl_oscillation(989)
    print("  sigId-2362:", osc_2362, flush=True)
    print("  sigId-989 :", osc_989, flush=True)
    trip_1647, tr_1647 = audit_gesl_trip(1647)
    trip_1653, tr_1653 = audit_gesl_trip(1653)
    print("  sigId-1647:", trip_1647, flush=True)
    print("  sigId-1653:", trip_1653, flush=True)

    # Save GESL traces for fig9.pdf
    np.savez(
        os.path.join(SCRIPT_DIR, "cache_gesl_traces.npz"),
        t1647=tr_1647["t_rel"], f1647=tr_1647["f_mHz"], sg1647=tr_1647["pred_sg_mHz"],
        lin1647=tr_1647["pred_lin_mHz"], res1647=tr_1647["res_sg_mHz"],
        t1653=tr_1653["t_rel"], f1653=tr_1653["f_mHz"], sg1653=tr_1653["pred_sg_mHz"],
        lin1653=tr_1653["pred_lin_mHz"], res1653=tr_1653["res_sg_mHz"],
    )

    print("\n=== 2. Appendix B GFM Closed-Loop Limiter ODE ===", flush=True)
    gfm = run_gfm_closed_loop()
    print("  GFM:", gfm, flush=True)

    print("\n=== 3. Appendix B GFL FRT with Active VDL Clip ===", flush=True)
    gfl = run_gfl_vdl_check()
    print("  GFL:", gfl, flush=True)

    out = {
        "gesl_oscillations": {"sigId_2362": osc_2362, "sigId_989": osc_989},
        "gesl_gen_trips": {"sigId_1647": trip_1647, "sigId_1653": trip_1653},
        "appendix_b_gfm_closed_loop": gfm,
        "appendix_b_gfl_frt": gfl,
    }
    p = os.path.join(SCRIPT_DIR, "results_gesl_appendix.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {p}!", flush=True)


if __name__ == "__main__":
    main()
