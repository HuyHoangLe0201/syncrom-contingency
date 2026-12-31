#!/usr/bin/env python3
"""Generate Figure 4 (fig4.pdf): genuine nonlinear positive-sequence ODE
simulation of three canonical grid-forming (GFM) outer control laws
(droop, VSM, dVOC) coupled behind an identical filter impedance (rf + j*xf)
to a faulted bus, with and without IEEE-2800 reactive-priority circular
current limiting.

Replaces the older synthetic plotting script completely. Uses RK4
integration (dt = 1e-4 s) over t in [-0.05, 0.60] s and reuses the exact
reactive-priority limiter formula from ROM/gfm_universal.py.
"""
from __future__ import annotations

import os
import sys
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

# Import exact limiter formula from ROM/gfm_universal.py
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROM_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if ROM_DIR not in sys.path:
    sys.path.insert(0, ROM_DIR)
from gfm_universal import universal_fault_current  # noqa: E402

# -----------------------------------------------------------------------------
# Style (clean vector PDF, editable fonts, colorblind-safe Okabe-Ito palette)
# -----------------------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.75,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_DROOP = "#0072B2"   # blue
C_VSM = "#111111"     # black dashed
C_DVOC = "#D55E00"    # vermilion
C_LIM = "#5C636A"     # dark grey
C_VOLT = "#8C96A0"    # light grey

# -----------------------------------------------------------------------------
# Physical & control parameters (identical interface & pre-fault setpoint)
# -----------------------------------------------------------------------------
WS = 2.0 * np.pi * 60.0       # synchronous angular frequency (rad/s)
RF = 0.01                     # filter resistance (pu)
XF = 0.20                     # filter reactance (pu)
ZF = RF + 1j * XF
V_STAR = 1.0                  # nominal bus voltage (pu)
P_STAR = 0.50                 # active power setpoint (pu)
Q_STAR = 0.00                 # reactive power setpoint (pu)
IMAX = 1.20                   # hardware current limit (pu)

# Fault voltage profile: sag to 0.35 pu on [0, 0.06] s, 75 ms recovery
T0 = 0.0
TCLR = 0.06
V_FAULT = 0.35
TAU_VREC = 0.075


def bus_voltage(t: float) -> complex:
    if t < T0:
        return complex(V_STAR, 0.0)
    if t < TCLR:
        return complex(V_FAULT, 0.0)
    mag = V_STAR - (V_STAR - V_FAULT) * np.exp(-(t - TCLR) / TAU_VREC)
    return complex(mag, 0.0)


def pre_fault_equilibrium() -> tuple[float, float]:
    """Solve for (E_star, delta_star) giving P = P_STAR, Q = Q_STAR at V = V_STAR."""
    # S = V * conj((E*exp(j*delta) - V) / Zf)
    # => E*exp(j*delta) = V + Zf * conj(S / V)
    I0 = np.conj((P_STAR + 1j * Q_STAR) / V_STAR)
    E0 = V_STAR + ZF * I0
    return float(abs(E0)), float(np.angle(E0))


E_STAR, DELTA_STAR = pre_fault_equilibrium()

# Shared droop/VSM voltage loop & power filter parameters
KP = 0.02          # P-f droop (pu freq / pu power)
KQ = 0.25          # Q-V droop (pu volt / pu reactive power)
TAU_P = 0.015      # power measurement filter time constant (s)
TAU_Q = 0.015      # reactive power measurement filter time constant (s)
TAU_V = 0.030      # outer voltage loop time constant (s)

# VSM virtual swing parameters (small H_v keeps dynamics realistic over 0.6 s)
H_VSM = 1.0        # virtual inertia constant (s)
D_VSM = 1.0 / KP   # equivalent steady-state droop damping (50 pu/pu)

# dVOC (Andronov-Hopf polar oscillator) parameters
ETA_DVOC = 0.06    # oscillator coupling gain (pu/s scaling)
ALPHA_DVOC = 6.0   # amplitude restoration gain

# Common power/voltage computation at a given (delta, E, t)
def electrical_quantities(delta: float, E_mag: float, t: float) -> tuple[complex, complex, float, float]:
    V = bus_voltage(t)
    E = E_mag * np.exp(1j * delta)
    I_vs = (E - V) / ZF
    S = V * np.conj(I_vs)
    return V, I_vs, float(S.real), float(S.imag)


def rk4_step(rhs, y: np.ndarray, t: float, dt: float) -> np.ndarray:
    k1 = rhs(y, t)
    k2 = rhs(y + 0.5 * dt * k1, t + 0.5 * dt)
    k3 = rhs(y + 0.5 * dt * k2, t + 0.5 * dt)
    k4 = rhs(y + dt * k3, t + dt)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def rhs_droop(y: np.ndarray, t: float) -> np.ndarray:
    delta, E, Pf, Qf = y
    _, _, P, Q = electrical_quantities(delta, E, t)
    ddelta = WS * KP * (P_STAR - Pf)
    dE = (E_STAR + KQ * (Q_STAR - Qf) - E) / TAU_V
    dPf = (P - Pf) / TAU_P
    dQf = (Q - Qf) / TAU_Q
    return np.array([ddelta, dE, dPf, dQf], dtype=float)


def rhs_vsm(y: np.ndarray, t: float) -> np.ndarray:
    delta, omega, E, Pf, Qf = y
    _, _, P, Q = electrical_quantities(delta, E, t)
    ddelta = WS * omega
    domega = (P_STAR - Pf - D_VSM * omega) / (2.0 * H_VSM)
    dE = (E_STAR + KQ * (Q_STAR - Qf) - E) / TAU_V
    dPf = (P - Pf) / TAU_P
    dQf = (Q - Qf) / TAU_Q
    return np.array([ddelta, domega, dE, dPf, dQf], dtype=float)


def rhs_dvoc(y: np.ndarray, t: float) -> np.ndarray:
    delta, E, Pf, Qf = y
    E_safe = max(E, 0.25)
    _, _, P, Q = electrical_quantities(delta, E_safe, t)
    # Polar Andronov-Hopf / dVOC equations (normalized to E_STAR)
    ddelta = WS * ETA_DVOC * (P_STAR - Pf) / (E_safe ** 2)
    dE = WS * ETA_DVOC * (
        ALPHA_DVOC * (E_STAR ** 2 - E_safe ** 2) * E_safe + (Q_STAR - Qf) / E_safe
    )
    dPf = (P - Pf) / TAU_P
    dQf = (Q - Qf) / TAU_Q
    return np.array([ddelta, dE, dPf, dQf], dtype=float)


def simulate() -> dict[str, np.ndarray]:
    dt = 1e-4
    t_grid = np.arange(-0.05, 0.60 + 0.5 * dt, dt)
    N = t_grid.size

    y_dr = np.array([DELTA_STAR, E_STAR, P_STAR, Q_STAR], dtype=float)
    y_vs = np.array([DELTA_STAR, 0.0, E_STAR, P_STAR, Q_STAR], dtype=float)
    y_dv = np.array([DELTA_STAR, E_STAR, P_STAR, Q_STAR], dtype=float)

    V_arr = np.empty(N, dtype=float)
    Ivs_dr = np.empty(N, dtype=complex)
    Ivs_vs = np.empty(N, dtype=complex)
    Ivs_dv = np.empty(N, dtype=complex)
    Ilim_dr = np.empty(N, dtype=complex)
    Ilim_vs = np.empty(N, dtype=complex)
    Ilim_dv = np.empty(N, dtype=complex)
    E_dr = np.empty(N, dtype=float)
    E_vs = np.empty(N, dtype=float)
    E_dv = np.empty(N, dtype=float)

    for k, tk in enumerate(t_grid):
        V = bus_voltage(tk)
        V_arr[k] = abs(V)
        E_dr[k], E_vs[k], E_dv[k] = y_dr[1], y_vs[2], y_dv[1]

        _, i_dr, _, _ = electrical_quantities(y_dr[0], y_dr[1], tk)
        _, i_vs, _, _ = electrical_quantities(y_vs[0], y_vs[2], tk)
        _, i_dv, _, _ = electrical_quantities(y_dv[0], y_dv[1], tk)

        Ivs_dr[k], Ivs_vs[k], Ivs_dv[k] = i_dr, i_vs, i_dv
        Ilim_dr[k] = universal_fault_current(y_dr[1] * np.exp(1j * y_dr[0]), V, XF, IMAX, reactive_priority=True)
        Ilim_vs[k] = universal_fault_current(y_vs[2] * np.exp(1j * y_vs[0]), V, XF, IMAX, reactive_priority=True)
        Ilim_dv[k] = universal_fault_current(y_dv[1] * np.exp(1j * y_dv[0]), V, XF, IMAX, reactive_priority=True)

        if k < N - 1:
            y_dr = rk4_step(rhs_droop, y_dr, tk, dt)
            y_vs = rk4_step(rhs_vsm, y_vs, tk, dt)
            y_dv = rk4_step(rhs_dvoc, y_dv, tk, dt)

    return dict(
        t=t_grid, V=V_arr,
        Ivs_dr=Ivs_dr, Ivs_vs=Ivs_vs, Ivs_dv=Ivs_dv,
        Ilim_dr=Ilim_dr, Ilim_vs=Ilim_vs, Ilim_dv=Ilim_dv,
        E_dr=E_dr, E_vs=E_vs, E_dv=E_dv,
    )


def main() -> None:
    sim = simulate()
    t = sim["t"]
    at = lambda x: int(np.searchsorted(t, x))

    # Diagnostics
    m_dr = np.abs(sim["Ivs_dr"])
    m_vs = np.abs(sim["Ivs_vs"])
    m_dv = np.abs(sim["Ivs_dv"])
    ml_dr = np.abs(sim["Ilim_dr"])
    ml_vs = np.abs(sim["Ilim_vs"])
    ml_dv = np.abs(sim["Ilim_dv"])

    k_on = at(0.0005)
    onset_spread = max(abs(m_dr[k_on] - m_vs[k_on]), abs(m_dr[k_on] - m_dv[k_on]))
    k_sus = at(0.055)
    k_rec = at(0.18)
    print(f"Pre-fault equilibrium: E* = {E_STAR:.4f} pu, delta* = {np.degrees(DELTA_STAR):.2f} deg")
    print(f"Onset (t=0.5 ms) |I_vs|: droop={m_dr[k_on]:.4f}, VSM={m_vs[k_on]:.4f}, dVOC={m_dv[k_on]:.4f} (max spread {onset_spread:.2e} pu)")
    print(f"End of fault (t=55 ms) |I_vs|: droop={m_dr[k_sus]:.4f}, VSM={m_vs[k_sus]:.4f}, dVOC={m_dv[k_sus]:.4f}")
    print(f"Recovery (t=180 ms) |I_vs|: droop={m_dr[k_rec]:.4f}, VSM={m_vs[k_rec]:.4f}, dVOC={m_dv[k_rec]:.4f}")
    print(f"Peak |I_vs| over horizon: droop={m_dr.max():.3f}, VSM={m_vs.max():.3f}, dVOC={m_dv.max():.3f}")

    # Check exact saturation clamping during fault
    fault_mask = (t >= T0) & (t < TCLR)
    sat_err = max(
        float(np.max(np.abs(ml_dr[fault_mask] - IMAX))),
        float(np.max(np.abs(ml_vs[fault_mask] - IMAX))),
        float(np.max(np.abs(ml_dv[fault_mask] - IMAX))),
    )
    print(f"Fault-window clamping error max||I| - Imax| across all 3 laws: {sat_err:.2e} pu")

    # ------------------------------------------------------------------ Plot
    fig, (axA, axB) = plt.subplots(
        2, 1, figsize=(5.8, 3.9), dpi=200, sharex=True,
        gridspec_kw=dict(height_ratios=[1.22, 1.0], hspace=0.20),
    )
    fig.subplots_adjust(left=0.11, right=0.88, top=0.95, bottom=0.11)

    # Panel (a): unsaturated voltage-source current |I_vs|
    axA.axvspan(T0, TCLR, color="0.91", zorder=0, lw=0)
    ymax_a = max(m_dr.max(), m_vs.max(), m_dv.max()) * 1.24
    axA.text(TCLR / 2.0, 0.14, "fault", ha="center", va="bottom", fontsize=7.2, color="0.40")

    axA.plot(t, m_dr, color=C_DROOP, lw=1.9, label="Droop", zorder=3)
    axA.plot(t, m_vs, color=C_VSM, lw=1.2, ls=(0, (4, 2.4)), label="VSM", zorder=4)
    axA.plot(t, m_dv, color=C_DVOC, lw=1.7, label="dVOC", zorder=3)

    axAv = axA.twinx()
    axAv.plot(t, sim["V"], color=C_VOLT, lw=1.1, ls="-", zorder=1)
    axAv.set_ylim(0.0, 1.55)
    axAv.set_yticks([0.4, 0.8, 1.2])
    axAv.set_ylabel(r"bus voltage $V$ (pu)", color="0.45", fontsize=8.5, labelpad=3)
    axAv.tick_params(axis="y", colors="0.45", labelsize=7.8)
    axAv.spines["top"].set_visible(False)
    axAv.spines["right"].set_color(C_VOLT)

    axA.annotate(
        "dVOC departs\nin fault",
        xy=(t[at(0.055)], m_dv[at(0.055)]),
        xytext=(0.15, 3.05),
        fontsize=7.6,
        color=C_DVOC,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_DVOC, lw=0.8, connectionstyle="arc3,rad=-0.12"),
    )

    axA.set_ylim(0.0, ymax_a)
    axA.set_ylabel(r"command $|I_{\mathrm{vs}}|$ (pu)", fontsize=9.0, labelpad=4)
    axA.tick_params(axis="both", labelsize=8.0)
    axA.spines["top"].set_visible(False)
    axA.text(0.015, 0.94, "(a) Unsaturated voltage-source current (ODE)", transform=axA.transAxes,
             fontsize=8.2, va="top", ha="left", color="0.2")

    leg = axA.legend(loc="upper right", fontsize=7.8, frameon=True, ncol=3,
                     handlelength=1.8, columnspacing=1.1, borderpad=0.35)
    leg.get_frame().set_edgecolor("0.82")
    leg.get_frame().set_linewidth(0.6)

    # Panel (b): delivered current with reactive-priority limiter
    axB.axvspan(T0, TCLR, color="0.91", zorder=0, lw=0)
    axB.axhline(IMAX, color=C_LIM, lw=0.9, ls=(0, (5, 2)), zorder=2)
    axB.text(0.606, IMAX, r"$I^{\max}$", color=C_LIM, fontsize=8.0, va="center", ha="left")

    sat = (ml_dr >= IMAX - 1e-6) & (ml_vs >= IMAX - 1e-6) & (ml_dv >= IMAX - 1e-6)
    axB.plot(t[sat], np.full(sat.sum(), IMAX), color=C_LIM, lw=3.8, alpha=0.65,
             solid_capstyle="butt", zorder=2)
    axB.plot(t, ml_dr, color=C_DROOP, lw=1.8, label="Droop", zorder=3)
    axB.plot(t, ml_vs, color=C_VSM, lw=1.2, ls=(0, (4, 2.4)), label="VSM", zorder=4)
    axB.plot(t, ml_dv, color=C_DVOC, lw=1.6, label="dVOC", zorder=3)

    axB.annotate(
        r"all three clamped at $I^{\max}$",
        xy=(0.04, IMAX),
        xytext=(0.25, 0.92),
        fontsize=7.6,
        color="0.30",
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", color=C_LIM, lw=0.8, connectionstyle="arc3,rad=-0.12"),
    )
    axB.text(TCLR / 2.0, 0.08, "fault", ha="center", va="bottom", fontsize=7.2, color="0.40")

    axB.set_ylim(0.0, 1.56)
    axB.set_yticks([0.0, 0.5, 1.0, 1.5])
    axB.set_ylabel(r"delivered $|I|$ (pu)", fontsize=9.0, labelpad=4)
    axB.set_xlabel("time after fault onset (s)", fontsize=9.0, labelpad=3)
    axB.set_xlim(-0.05, 0.60)
    axB.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    axB.tick_params(axis="both", labelsize=8.0)
    axB.spines["top"].set_visible(False)
    axB.spines["right"].set_visible(False)
    axB.text(0.015, 0.92, "(b) Delivered current with reactive-priority limiter", transform=axB.transAxes,
             fontsize=8.2, va="top", ha="left", color="0.2")

    out_pdf = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "fig4.pdf"))
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"Saved genuine ODE GFM figure to: {out_pdf}")


if __name__ == "__main__":
    main()
