#!/usr/bin/env python3
"""Generate clean IEEE TPWRS vector PDFs (fig4.pdf, fig5.pdf, fig9.pdf).

Pure, unadorned IEEE Transactions plotting style (Kim, Dvorkin, Kim 2025):
  - 4-sided black boxed axes with inward ticks on all four sides
  - White plot backgrounds with light major gridlines
  - Standard IEEE palette (#D62728 red, #1F77B4 blue, #2CA02C green, #000000 black)
  - Translucent interval/spread bands where multiple events or bounds exist
  - No callout arrows, floating commentary boxes, tinted slogans, or "(prop.)" badges
  - Sharp black-framed legends; Times New Roman / STIX (pdf.fonttype=42)
  - Math-bearing labels kept >= 7.25 pt so STIX subscripts stay >= 5.0 pt
"""
from __future__ import annotations

import json
import os
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SUB_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "axes.linewidth": 0.75,
    "axes.edgecolor": "black",
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 1.6,
    "ytick.minor.size": 1.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "grid.color": "0.84",
    "grid.linestyle": "-",
    "grid.linewidth": 0.45,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "black",
    "legend.facecolor": "white",
    "legend.frameon": True,
})

BLACK = "#000000"
RED = "#D62728"
BLUE = "#1F77B4"
GREEN = "#2CA02C"
GRAY = "#555555"
LGRAY = "#999999"


def style_ieee_ax(ax: plt.Axes, grid: str | None = "both") -> None:
    """Apply crisp 4-sided black IEEE TPWRS box, inward ticks, and light major grid."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("black")
        sp.set_linewidth(0.75)
    ax.tick_params(which="major", direction="in", top=True, right=True, length=3.0, width=0.6, color="black")
    ax.tick_params(which="minor", direction="in", top=True, right=True, length=1.6, width=0.45, color="black")
    if grid is not None:
        ax.grid(True, axis=grid, which="major", ls="-", lw=0.45, color="0.84", zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def ieee_legend(ax: plt.Axes, **kwargs):
    """Sharp black-framed IEEE legend (lw=0.6)."""
    leg = ax.legend(**kwargs)
    frame = leg.get_frame()
    frame.set_edgecolor("black")
    frame.set_facecolor("white")
    frame.set_linewidth(0.6)
    frame.set_alpha(1.0)
    return leg


def make_fig3(sync: dict, wecc: dict | None = None) -> None:
    """fig4.pdf: Window alignment (a), horizon scaling (b), and noise/bus-freq NRMSE (c)."""
    fig = plt.figure(figsize=(7.55, 2.85), dpi=200)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.05, 1.03, 1.12],
        left=0.068, right=0.985, top=0.87, bottom=0.195, wspace=0.33,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel (a): Sloppy-axis alignment vs window length (pure data + thin 0.95 guide)
    ax1.axhline(0.95, color=GRAY, ls="--", lw=0.75, zorder=1)

    series = [
        ("NPCC (27)", sync["npcc_sloppy_alignment"], BLUE, "-", 1.35, "o", 4.4, BLUE, 3),
        ("IEEE 39 (10)", sync["ieee39_sloppy_alignment"], RED, "-", 1.60, "s", 4.4, RED, 4),
    ]
    if wecc is not None and "sloppy_alignment_exciter_21" in wecc:
        series.insert(1, ("WECC 179 (21)", wecc["sloppy_alignment_exciter_21"], GREEN, "--", 1.25, "^", 4.5, "white", 2))

    for lbl, rows, col, ls, lw, mk, ms, mfc, zo in series:
        ws = np.array([float(r["window_s"]) for r in rows])
        med = np.array([float(r["cos_median"]) for r in rows])
        lo = np.array([float(r["cos_iqr"][0]) for r in rows])
        hi = np.array([float(r["cos_iqr"][1]) for r in rows])
        ax1.fill_between(ws, lo, hi, color=col, alpha=0.14, lw=0, zorder=zo - 1)
        ax1.plot(ws, med, color=col, ls=ls, lw=lw, marker=mk, ms=ms, mfc=mfc, mec=col, mew=0.95,
                 zorder=zo, label=lbl)

    style_ieee_ax(ax1, grid="both")
    ax1.set_xticks([0.5, 1, 2, 4])
    ax1.set_xticklabels(["0.5", "1", "2", "4"], fontsize=7.5)
    ax1.set_xlim(0.32, 4.18)
    ax1.set_ylim(0.50, 1.035)
    ax1.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax1.set_xlabel("Window length (s)", fontsize=8.1)
    ax1.set_ylabel(r"Alignment $|\cos(v_4, u_{\mathrm{sloppy}})|$", fontsize=8.0)
    ax1.tick_params(axis="y", labelsize=7.5)
    ieee_legend(ax1, loc="lower right", fontsize=7.25, handlelength=1.55, borderpad=0.25, labelspacing=0.19)
    ax1.set_title("(a) Sloppy-axis alignment", fontsize=8.5, pad=6)

    # Panel (b): Horizon scaling with translucent hard-quotient band
    hs = sync["ieee39_horizon_scaling"]
    ts = hs["horizons_s"]
    xp = np.arange(len(ts))
    raw4 = np.array([float(v) for v in hs["models"]["raw4"]["mean_nrmse_pct"]])
    q35 = np.array([float(v) for v in hs["models"]["quo_3p5"]["mean_nrmse_pct"]])
    q48 = np.array([float(v) for v in hs["models"]["quo_4p8"]["mean_nrmse_pct"]])
    q60 = np.array([float(v) for v in hs["models"]["quo_6p0"]["mean_nrmse_pct"]])
    smap = np.array([float(v) for v in hs["models"]["soft_quotient_map"]["mean_nrmse_pct"]])
    hard_lo = np.minimum.reduce([q35, q48, q60])
    hard_hi = np.maximum.reduce([q35, q48, q60])

    ax2.fill_between(
        xp, hard_lo, hard_hi, color=BLUE, alpha=0.16, lw=0.4, edgecolor=BLUE,
        zorder=1, label=r"Hard (3.5–6.0 s)",
    )
    ax2.axvline(2.0, color=BLACK, ls="--", lw=0.8, zorder=2)

    ax2.plot(xp, raw4, color=GREEN, ls="--", lw=1.25, marker="s", ms=4.2, mfc="white", mec=GREEN, mew=1.0,
             zorder=3, label="Raw 4-param")
    ax2.plot(xp, q48, color=BLUE, ls="-.", lw=1.15, marker="^", ms=4.3, mfc="white", mec=BLUE, mew=0.95,
             zorder=3, label="Hard (4.8 s)")
    ax2.plot(xp, smap, color=RED, ls="-", lw=1.70, marker="o", ms=4.6, mfc=RED, mec=RED,
             zorder=4, label="Soft MAP")

    style_ieee_ax(ax2, grid="both")
    ax2.set_xticks(xp)
    ax2.set_xticklabels([f"{int(t)}" for t in ts], fontsize=7.5)
    ax2.set_xlim(-0.25, len(ts) - 0.75)
    ax2.set_ylim(0.12, 0.96)
    ax2.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax2.set_xlabel(r"Forecast horizon $T_f$ (s)", fontsize=8.1)
    ax2.set_ylabel("Mean NRMSE (%)", fontsize=8.0)
    ax2.tick_params(labelsize=7.5)
    ieee_legend(ax2, loc="upper left", fontsize=7.25, handlelength=1.45, borderpad=0.25, labelspacing=0.18,
                handletextpad=0.40)
    ax2.set_title("(b) Horizon scaling (IEEE 39)", fontsize=8.5, pad=6)

    # Panel (c): Noise and bus-frequency NRMSE
    ns = sync["ieee39_noise_busfreq_sweep"]
    col_lbls_c = ["0", r"$10^{-4}$", r"$10^{-3}$", r"$3{\times}10^{-3}$", "0", r"$10^{-3}$"]
    keys_x = ["noiseless_rotor", "sig_1e-4_rotor", "sig_1e-3_rotor", "sig_3e-3_rotor",
              "noiseless_busfreq", "sig_1e-3_busfreq"]
    model_specs = [
        ("6-state (nest.)", "6state_nested", GREEN, ":", 1.30, "d", 4.5, "white", 3),
        ("1-state", "1state", GRAY, "-.", 1.15, "^", 4.3, "white", 3),
        ("2-state (raw)", "2state_raw", BLUE, "--", 1.25, "s", 4.1, "white", 4),
        ("2-state (quot.)", "2state_quotient", RED, "-", 1.70, "o", 4.5, RED, 5),
    ]

    ax3.axvline(3.5, color=BLACK, ls="--", lw=0.85, zorder=2)
    ax3.text(1.5, 4.35, "Rotor speed", ha="center", va="center", fontsize=6.9, color=BLACK,
             bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none"), zorder=4)
    ax3.text(4.5, 4.35, "Bus freq.", ha="center", va="center", fontsize=6.9, color=BLACK,
             bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none"), zorder=4)

    for lbl, mk, col, ls, lw, ms_mk, ms, mfc, zo in model_specs:
        yv = np.array([float(ns[kx][mk]["mean_nrmse_pct"]) for kx in keys_x])
        ax3.plot([0, 1, 2, 3], yv[:4], color=col, ls=ls, lw=lw, marker=ms_mk, ms=ms,
                 mfc=mfc, mec=col, mew=0.95, zorder=zo, label=lbl)
        ax3.plot([4, 5], yv[4:], color=col, ls=ls, lw=lw, marker=ms_mk, ms=ms,
                 mfc=mfc, mec=col, mew=0.95, zorder=zo)

    style_ieee_ax(ax3, grid="y")
    ax3.set_xticks(np.arange(len(col_lbls_c)))
    ax3.set_xticklabels(col_lbls_c, fontsize=7.25)
    ax3.set_xlim(-0.42, 5.42)
    ax3.set_ylim(0.45, 4.66)
    ax3.set_yticks([1, 2, 3, 4])
    ax3.set_xlabel(r"PMU noise $\sigma_V$ (pu)", fontsize=8.1)
    ax3.set_ylabel("Mean NRMSE (%)", fontsize=8.0)
    ax3.tick_params(axis="y", labelsize=7.5)
    ieee_legend(
        ax3, loc="upper right", bbox_to_anchor=(0.985, 0.875),
        fontsize=7.25, handlelength=1.40, borderpad=0.23, labelspacing=0.17, handletextpad=0.35,
    )
    ax3.set_title("(c) Noise and bus-frequency NRMSE", fontsize=8.5, pad=6)

    fig.savefig(os.path.join(SUB_DIR, "fig4.pdf"))
    plt.close(fig)


def make_fig4(fc: dict) -> None:
    """fig5.pdf: Directional gain bands (a), Go/No-Go screening (b), minimax OED with inset (c)."""
    fig = plt.figure(figsize=(7.55, 2.92), dpi=200)
    gs = fig.add_gridspec(
        1, 3, width_ratios=[1.04, 1.06, 1.08],
        left=0.068, right=0.985, top=0.86, bottom=0.19, wspace=0.33,
    )
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    # Panel (a): Aggregated 3-trip range bands + L 2-33 curves
    trips = ["L_2_33", "L_1_2", "L_5_6"]
    raw_all = np.array([fc["npcc_m12_gains"][t]["raw_4param"]["g_k_med_deg"] for t in trips])
    quo_all = np.array([fc["npcc_m12_gains"][t]["quotient_3param"]["g_k_med_deg"] for t in trips])
    xs4 = np.array([1, 2, 3, 4])
    xs3 = np.array([1, 2, 3])

    ax1.fill_between(xs4, raw_all.min(axis=0), raw_all.max(axis=0), color=BLUE, alpha=0.16, lw=0, zorder=1)
    ax1.fill_between(xs3, quo_all.min(axis=0), quo_all.max(axis=0), color=RED, alpha=0.18, lw=0, zorder=2)

    ax1.axvline(3.5, color=RED, ls="--", lw=0.85, zorder=2)
    ax1.plot(xs4, raw_all[0], color=BLUE, ls="--", lw=1.40, marker="s", ms=4.3, mfc="white", mec=BLUE, mew=1.0,
             zorder=3)
    ax1.scatter([4], [raw_all[0, 3]], marker="x", s=42, color=RED, lw=1.55, zorder=5)
    ax1.plot(xs3, quo_all[0], color=RED, ls="-", lw=1.70, marker="o", ms=4.6, mfc=RED, mec=RED, zorder=4)

    leg_a = [
        Line2D([0], [0], color=BLUE, ls="--", lw=1.4, marker="s", mfc="white", mec=BLUE, ms=4.3, label="Raw 4-param"),
        Line2D([0], [0], color=RED, ls="-", lw=1.7, marker="o", mfc=RED, mec=RED, ms=4.4, label="Quotient 3-param"),
        Patch(facecolor="0.65", alpha=0.28, edgecolor="none", label="3-trip range"),
    ]
    ieee_legend(ax1, handles=leg_a, loc="upper left", fontsize=7.25, handlelength=1.45,
                borderpad=0.24, labelspacing=0.18, handletextpad=0.38)

    style_ieee_ax(ax1, grid="y")
    ax1.set_xticks([1, 2, 3, 4])
    ax1.set_xticklabels([r"$\tilde{v}_1$", r"$\tilde{v}_2$", r"$\tilde{v}_3$", r"$\tilde{v}_4$"], fontsize=8.0)
    ax1.set_xlim(0.70, 4.35)
    ax1.set_ylim(0.0, 108.0)
    ax1.set_xlabel("Singular direction (stiff to weak)", fontsize=8.0)
    ax1.set_ylabel(r"Directional gain $g_k$ (deg/pu)", fontsize=8.0)
    ax1.tick_params(axis="y", labelsize=7.5)
    ax1.set_title("(a) Directional noise gain (NPCC)", fontsize=8.5, pad=6)

    # Panel (b): Clean Go/No-Go tail-error screening curves (IEEE 39)
    gn = fc["ieee39_gonogo"]
    pct_acc = np.array(gn["fractions"]) * 100.0
    p95_ap = np.array(gn["noisy_by_Apred_p95"])
    p95_gp = np.array(gn["noisy_by_gpost_p95"])
    p95_wc = np.array(gn["noisy_by_w_p95"])
    base_100 = float(p95_wc[-1])

    ax2.axhline(base_100, color=BLACK, ls=":", lw=0.9, zorder=1, label="Unscreened (100%)")
    ax2.axvline(80.0, color=GRAY, ls="--", lw=0.85, zorder=2)

    ax2.plot(pct_acc, p95_ap, color=GREEN, ls="-.", lw=1.25, marker="^", ms=4.3, mfc="white", mec=GREEN, mew=0.95,
             zorder=3, label=r"Amplitude $A_{\mathrm{pred}}$")
    ax2.plot(pct_acc, p95_gp, color=BLUE, ls="--", lw=1.25, marker="s", ms=4.0, mfc="white", mec=BLUE, mew=0.95,
             zorder=3, label=r"Posterior $\gamma_{\mathrm{post}}$")
    ax2.plot(pct_acc, p95_wc, color=RED, ls="-", lw=1.70, marker="o", ms=4.5, mfc=RED, mec=RED,
             zorder=4, label=r"Composite $w_c$")

    style_ieee_ax(ax2, grid="both")
    ax2.set_xticks([20, 40, 60, 80, 100])
    ax2.set_xlim(15.0, 105.0)
    ax2.set_ylim(0.58, 2.86)
    ax2.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax2.set_xlabel("Accepted events (%)", fontsize=8.0)
    ax2.set_ylabel("Noisy 95th-pct error (deg)", fontsize=8.0)
    ax2.tick_params(labelsize=7.5)
    ieee_legend(ax2, loc="upper left", fontsize=7.25, handlelength=1.40, borderpad=0.22, labelspacing=0.16,
                handletextpad=0.35)
    ax2.set_title("(b) Go/No-Go screening (IEEE 39)", fontsize=8.5, pad=6)

    # Panel (c): Minimax OED primal-dual curves with zoomed inset for k = 3..5 (no floating % labels)
    oed = fc["ieee39_goal_oriented_oed"]
    ks = np.array(oed["k_values"])
    certs = oed["certificates"]
    lb = np.array([float(certs[str(k)]["lb_rms_deg"]) for k in ks])
    primal = np.array([float(certs[str(k)]["exch_rms_deg"]) for k in ks])
    dopt = np.array([float(certs[str(k)]["dopt_rms_deg"]) for k in ks])

    ax3.fill_between(ks, lb, primal, color=RED, alpha=0.15, lw=0, zorder=1)
    ax3.plot(ks, primal, color=RED, ls="-", marker="o", ms=4.3, mfc=RED, mec=RED, lw=1.60, zorder=4,
             label="Minimax primal")
    ax3.plot(ks, lb, color=BLACK, ls="--", marker="^", ms=3.9, mfc="white", mec=BLACK, mew=0.9, lw=1.20, zorder=3,
             label=r"Dual bound $\Phi_{\mathrm{LB}}^{1/2}$")
    ax3.plot(ks, dopt, color=GREEN, ls="-.", marker="s", ms=4.0, mfc="white", mec=GREEN, mew=0.95, lw=1.20, zorder=5,
             label="D-optimal")

    zbox = Rectangle((2.82, 0.78), 2.34, 0.34, fill=False, edgecolor="0.45", ls="--", lw=0.7, zorder=2)
    ax3.add_patch(zbox)

    axins = ax3.inset_axes([0.45, 0.32, 0.515, 0.335])
    axins.fill_between(ks[2:], lb[2:], primal[2:], color=RED, alpha=0.16, lw=0, zorder=1)
    axins.plot(ks[2:], primal[2:], color=RED, ls="-", marker="o", ms=3.8, mfc=RED, mec=RED, lw=1.45, zorder=4)
    axins.plot(ks[2:], lb[2:], color=BLACK, ls="--", marker="^", ms=3.5, mfc="white", mec=BLACK, mew=0.85, lw=1.1, zorder=3)
    axins.plot(ks[2:], dopt[2:], color=GREEN, ls="-.", marker="s", ms=3.5, mfc="white", mec=GREEN, mew=0.9, lw=1.1, zorder=5)

    axins.set_xlim(2.74, 5.18)
    axins.set_ylim(0.75, 1.12)
    axins.set_xticks([3, 4, 5])
    axins.set_yticks([0.8, 0.9, 1.0, 1.1])
    axins.tick_params(direction="in", top=True, right=True, length=2.2, width=0.55, labelsize=6.3, pad=1.8)
    for sp in axins.spines.values():
        sp.set_visible(True)
        sp.set_color("black")
        sp.set_linewidth(0.65)
    axins.grid(True, axis="y", ls="-", lw=0.4, color="0.86", zorder=0)
    axins.set_axisbelow(True)

    ax3.plot([2.82, 2.77], [1.12, 1.444], color="0.45", ls=":", lw=0.65, zorder=2)
    ax3.plot([5.16, 5.14], [1.12, 1.444], color="0.45", ls=":", lw=0.65, zorder=2)

    style_ieee_ax(ax3, grid="y")
    ax3.set_xticks(ks)
    ax3.set_xlim(0.70, 5.30)
    ax3.set_ylim(0.50, 3.45)
    ax3.set_xlabel("Calibration events $k$", fontsize=8.0)
    ax3.set_ylabel(r"Minimax objective $\Phi^{1/2}$ (deg)", fontsize=8.0)
    ax3.tick_params(labelsize=7.5)
    ieee_legend(ax3, loc="upper right", fontsize=7.25, handlelength=1.40, borderpad=0.22, labelspacing=0.16,
                handletextpad=0.35)
    ax3.set_title("(c) Minimax OED (IEEE 39)", fontsize=8.5, pad=6)

    fig.savefig(os.path.join(SUB_DIR, "fig5.pdf"))
    plt.close(fig)


def make_fig6(gesl: dict) -> None:
    """fig9.pdf: Clean COI-removed SVD spectrum (a) and GESL trip fits (b)-(c)."""
    tr = np.load(os.path.join(SCRIPT_DIR, "cache_gesl_traces.npz"))
    fig = plt.figure(figsize=(7.45, 3.15), dpi=200)
    gs = fig.add_gridspec(
        2, 3, height_ratios=[3.2, 1.15], width_ratios=[1.10, 1.12, 1.12],
        left=0.078, right=0.985, top=0.88, bottom=0.15, hspace=0.16, wspace=0.33,
    )

    # Panel (a): Pure white stem-and-line COI-removed SVD spectrum
    ax_s = fig.add_subplot(gs[:, 0])
    o2362 = gesl["gesl_oscillations"]["sigId_2362"]
    o989 = gesl["gesl_oscillations"]["sigId_989"]

    idx = np.arange(1, 5)
    s2362 = o2362["coi_removed_sv_ratios"]
    s989 = o989["coi_removed_sv_ratios"]
    off = 0.08
    for xv, yv in zip(idx - off, s2362):
        ax_s.plot([xv, xv], [0.0, yv], color=RED, lw=1.0, zorder=2)
    for xv, yv in zip(idx + off, s989):
        ax_s.plot([xv, xv], [0.0, yv], color=BLUE, lw=1.0, zorder=2)
    ax_s.plot(idx - off, s2362, color=RED, ls="-", lw=1.55, marker="o", ms=4.5, mfc=RED, mec=RED,
              zorder=4, label=f"sigId-2362 ({o2362['coi_removed_dom_freq_hz']:.2f} Hz)")
    ax_s.plot(idx + off, s989, color=BLUE, ls="--", lw=1.30, marker="s", ms=4.2, mfc="white", mec=BLUE, mew=1.0,
              zorder=3, label=f"sigId-989 ({o989['coi_removed_dom_freq_hz']:.2f} Hz)")
    ax_s.axhline(0.0, color=BLACK, lw=0.65, zorder=1)

    style_ieee_ax(ax_s, grid="both")
    ax_s.set_xticks(idx)
    ax_s.set_xlim(0.58, 4.42)
    ax_s.set_ylim(-0.07, 1.15)
    ax_s.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_s.set_xlabel("Relative mode index $k$", fontsize=8.0)
    ax_s.set_ylabel(r"Singular value ratio $\sigma_k/\sigma_1$", fontsize=8.0)
    ax_s.tick_params(labelsize=7.5)
    ieee_legend(ax_s, loc="upper right", fontsize=7.25, handlelength=1.40, borderpad=0.23, labelspacing=0.18)
    ax_s.set_title("(a) COI-removed SVD spectrum", fontsize=8.5, pad=6)

    # Panels (b) and (c): Generator-trip fits and clean unshaded residuals
    for col_idx, sid, key_p, title_lbl in [
        (1, "1647", "sigId_1647", "(b) sigId-1647"),
        (2, "1653", "sigId_1653", "(c) sigId-1653"),
    ]:
        m = gesl["gesl_gen_trips"][key_p]
        tt = tr[f"t{sid}"]
        ff = tr[f"f{sid}"]
        sg = tr[f"sg{sid}"]
        ln = tr[f"lin{sid}"]
        rs = tr[f"res{sid}"]

        ax = fig.add_subplot(gs[0, col_idx])
        ax.axvline(0.0, color=GRAY, ls=":", lw=0.8, zorder=1)
        ax.plot(tt, ff, color=LGRAY, lw=0.75, zorder=2, label="PMU COI (30 Hz)")
        ax.plot(tt, sg, color=RED, ls="-", lw=1.60, zorder=4, label=rf"2nd-order ($R^2={m['r2_swing_gov']:.2f}$)")
        ax.plot(tt, ln, color=BLUE, ls="--", lw=1.25, zorder=3, label=rf"Linear ($R^2={m['r2_linear_trend']:.2f}$)")
        style_ieee_ax(ax, grid="both")
        ax.set_title(title_lbl, fontsize=8.5, pad=6)
        ax.set_ylabel("COI freq. deviation (mHz)" if col_idx == 1 else "", fontsize=8.0)
        ax.tick_params(labelbottom=False, labelsize=7.5)
        ieee_legend(ax, loc="upper right", fontsize=7.25, borderpad=0.22, labelspacing=0.17, handlelength=1.35)

        axr = fig.add_subplot(gs[1, col_idx], sharex=ax)
        axr.axvline(0.0, color=GRAY, ls=":", lw=0.8, zorder=1)
        axr.axhline(0.0, color=BLACK, lw=0.65, zorder=1)
        axr.plot(tt, rs, color=RED, lw=0.85, zorder=3)
        style_ieee_ax(axr, grid="both")
        axr.set_ylim(-7.5, 8.5)
        axr.set_yticks([-5, 0, 5])
        axr.set_xlabel("Time after trip (s)", fontsize=8.0)
        axr.set_ylabel("Residual (mHz)" if col_idx == 1 else "", fontsize=7.8)
        axr.tick_params(labelsize=7.5)

    fig.savefig(os.path.join(SUB_DIR, "fig9.pdf"))
    plt.close(fig)


def main() -> None:
    sync = json.load(open(os.path.join(SCRIPT_DIR, "results_sync.json"), encoding="utf-8"))
    fc = json.load(open(os.path.join(SCRIPT_DIR, "results_forecastability.json"), encoding="utf-8"))
    gesl = json.load(open(os.path.join(SCRIPT_DIR, "results_gesl_appendix.json"), encoding="utf-8"))
    p_wecc = os.path.join(SCRIPT_DIR, "results_wecc.json")
    wecc = json.load(open(p_wecc, encoding="utf-8")) if os.path.exists(p_wecc) else None
    make_fig3(sync, wecc)
    make_fig4(fc)
    make_fig6(gesl)
    print("Generated clean de-AI IEEE TPWRS fig4.pdf, fig5.pdf, fig9.pdf!")


if __name__ == "__main__":
    main()
