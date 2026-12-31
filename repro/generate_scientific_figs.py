#!/usr/bin/env python3
"""Generate 6 deepened scientific figures directly in EPSR_submission/ (Times New Roman / STIX).

Outputs:
  fig3.pdf   Sec. 3.1  Theorem 1 sloppy valley with real G1 FIM eigenvectors & fixed harmonic rate
  fig6.pdf   Sec. 5.2  IEEE 39 spatial map of convex minimax OED & log10(lambda_min(H_i))
  fig7.pdf   Sec. 5.3  Event-level conformal waveforms (gamma_post vs A_pred vs pooled)
  fig8.pdf   Sec. 5.3  Three-grid zero-shot transfer graph (coverage % & median width deg)
  fig10.pdf  Sec. 6.2  Topology-gate differential residual & IEEE 39 spatial map
  fig13.pdf  App. C    GFM (I_P, I_Q) reactive-priority circle & saturation-exit locus

Reads only cached .pkl/.npz and hash-locked results_*.json files; never modifies them.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.cm as cm
import matplotlib.colors as mcolors

REPRO_DIR = os.path.dirname(os.path.abspath(__file__))
SUB_DIR = os.path.abspath(os.path.join(REPRO_DIR, ".."))
sys.path.insert(0, REPRO_DIR)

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
    "legend.fancybox": False,
    "legend.framealpha": 1.0,
    "legend.edgecolor": "0.55",
})

INK = "#111111"
BLUE = "#1F4E79"
CRIMSON = "#9E2A2B"
GRAY = "#595959"
LGRAY = "#B8B8B8"
SIG_OBS_MAP = 3e-3
SIG_PRIOR_LOG = 0.7


def ieee39_layout():
    """Authentic orthogonal IEEE 39-bus geometry synced with repro/generate_grid_fig.py."""
    buses = {
        39: (14.5, 16.5, "H", 3.4), 1: (14.5, 56.5, "H", 2.8), 9: (24.0, 16.5, "V", 2.6),
        8: (30.5, 23.0, "H", 3.8), 7: (38.0, 16.5, "V", 2.6), 5: (30.5, 36.0, "H", 3.6),
        6: (40.5, 29.0, "H", 4.6), 31: (44.0, 16.5, "H", 2.4),
        2: (24.5, 68.0, "H", 4.8), 30: (24.5, 76.0, "H", 2.2), 25: (43.5, 70.5, "H", 4.0),
        37: (43.5, 77.6, "H", 2.2), 26: (62.5, 70.5, "H", 4.8), 28: (76.0, 79.0, "H", 3.0),
        29: (88.0, 70.5, "H", 4.0), 38: (99.0, 70.5, "V", 2.2), 27: (62.5, 59.5, "H", 2.8),
        3: (32.5, 57.5, "H", 4.2), 18: (47.5, 57.5, "V", 2.8), 17: (62.5, 49.5, "H", 4.0),
        4: (32.5, 45.0, "H", 3.8), 14: (55.0, 45.0, "H", 4.2), 15: (67.2, 38.8, "H", 3.0),
        11: (49.5, 29.0, "H", 2.8), 12: (54.0, 36.5, "H", 2.8), 13: (61.0, 29.0, "H", 3.4),
        10: (55.2, 21.0, "H", 3.6), 32: (55.2, 13.0, "V", 2.2),
        16: (75.5, 44.5, "V", 5.8), 19: (82.2, 58.0, "H", 4.0), 33: (92.5, 60.5, "V", 2.2),
        20: (91.5, 49.0, "H", 3.2), 34: (101.2, 49.0, "V", 2.2), 21: (84.0, 35.5, "V", 2.8),
        22: (90.5, 27.5, "H", 3.8), 35: (101.2, 27.5, "V", 2.2), 23: (84.0, 17.5, "H", 4.0),
        36: (95.5, 12.8, "V", 2.2), 24: (75.5, 24.5, "V", 2.8),
    }
    routes = {
        (1, 39): [(14.5, 56.5), (14.5, 16.5)],
        (1, 2): [(14.5, 56.5), (14.5, 68.0), (19.7, 68.0)],
        (9, 39): [(24.0, 16.5), (17.9, 16.5)],
        (8, 9): [(28.0, 23.0), (28.0, 16.5), (24.0, 16.5)],
        (7, 8): [(38.0, 16.5), (33.0, 16.5), (33.0, 23.0)],
        (5, 8): [(30.5, 36.0), (30.5, 23.0)],
        (4, 5): [(30.5, 45.0), (30.5, 36.0)],
        (5, 6): [(33.0, 36.0), (37.2, 36.0), (37.2, 29.0)],
        (6, 7): [(39.6, 29.0), (39.6, 16.5), (38.0, 16.5)],
        (6, 31): [(44.0, 29.0), (44.0, 16.5)],
        (6, 11): [(45.1, 29.0), (46.7, 29.0)],
        (2, 30): [(24.5, 68.0), (24.5, 76.0)],
        (2, 3): [(27.5, 68.0), (27.5, 61.5), (30.5, 61.5), (30.5, 57.5)],
        (2, 25): [(29.3, 68.0), (29.3, 70.5), (39.5, 70.5)],
        (25, 37): [(43.5, 70.5), (43.5, 77.6)],
        (25, 26): [(47.5, 70.5), (57.7, 70.5)],
        (26, 27): [(62.5, 70.5), (62.5, 59.5)],
        (26, 28): [(65.5, 70.5), (65.5, 79.0), (73.0, 79.0)],
        (26, 29): [(67.3, 70.5), (84.0, 70.5)],
        (28, 29): [(79.0, 79.0), (88.0, 79.0), (88.0, 70.5)],
        (29, 38): [(92.0, 70.5), (99.0, 70.5)],
        (17, 27): [(62.5, 49.5), (62.5, 59.5)],
        (3, 4): [(32.5, 57.5), (32.5, 45.0)],
        (3, 18): [(36.7, 57.5), (47.5, 57.5)],
        (17, 18): [(60.0, 49.5), (60.0, 57.5), (47.5, 57.5)],
        (4, 14): [(36.3, 45.0), (50.8, 45.0)],
        (14, 15): [(59.2, 45.0), (67.2, 45.0), (67.2, 38.8)],
        (15, 16): [(70.2, 38.8), (72.2, 38.8), (72.2, 41.2), (75.5, 41.2)],
        (16, 17): [(75.5, 48.0), (66.5, 48.0), (66.5, 49.5)],
        (10, 11): [(52.5, 21.0), (49.5, 21.0), (49.5, 29.0)],
        (10, 13): [(58.0, 21.0), (61.0, 21.0), (61.0, 29.0)],
        (10, 32): [(55.2, 21.0), (55.2, 13.0)],
        (11, 12): [(49.5, 29.0), (49.5, 36.5), (51.2, 36.5)],
        (12, 13): [(56.8, 36.5), (59.2, 36.5), (59.2, 29.0)],
        (13, 14): [(62.2, 29.0), (62.2, 42.2), (55.5, 42.2), (55.5, 45.0)],
        (16, 19): [(75.5, 49.5), (79.5, 49.5), (79.5, 58.0)],
        (19, 33): [(82.8, 58.0), (82.8, 60.5), (92.5, 60.5)],
        (19, 20): [(85.6, 58.0), (85.6, 49.0), (88.3, 49.0)],
        (20, 34): [(94.7, 49.0), (101.2, 49.0)],
        (16, 21): [(75.5, 43.2), (84.0, 43.2), (84.0, 35.5)],
        (21, 22): [(84.0, 35.5), (90.5, 35.5), (90.5, 27.5)],
        (22, 35): [(94.3, 27.5), (101.2, 27.5)],
        (22, 23): [(87.2, 27.5), (87.2, 17.5)],
        (23, 36): [(84.0, 17.5), (84.0, 12.8), (95.5, 12.8)],
        (23, 24): [(80.0, 17.5), (80.0, 24.5), (75.5, 24.5)],
        (16, 24): [(75.5, 38.7), (75.5, 27.3)],
    }
    gen_specs = {
        30: (24.5, 80.7, "G1", (24.5, 76.0), (28.2, 80.7, "left")),
        31: (44.0, 11.7, "G2", (44.0, 16.5), (40.3, 11.7, "right")),
        32: (60.0, 13.0, "G3", (55.2, 13.0), (63.7, 13.0, "left")),
        33: (97.3, 60.5, "G4", (92.5, 60.5), (100.8, 60.5, "left")),
        34: (106.0, 49.0, "G5", (101.2, 49.0), (106.0, 52.8, "center")),
        35: (106.0, 27.5, "G6", (101.2, 27.5), (106.0, 31.3, "center")),
        36: (100.3, 12.8, "G7", (95.5, 12.8), (100.3, 16.6, "center")),
        37: (43.5, 82.3, "G8", (43.5, 77.6), (47.2, 82.3, "left")),
        38: (103.8, 70.5, "G9", (99.0, 70.5), (103.8, 74.3, "center")),
        39: (14.5, 11.7, "G10", (14.5, 16.5), (10.8, 11.7, "right")),
    }
    return buses, routes, gen_specs


def draw_polyline_badge(ax, pts, text, facecolor, edgecolor="white", textcolor="white", r=2.0, offset=(0.0, 0.0), fs=7.0):
    lens = [math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]) for i in range(len(pts) - 1)]
    idx = int(np.argmax(lens))
    mx = 0.5 * (pts[idx][0] + pts[idx + 1][0]) + offset[0]
    my = 0.5 * (pts[idx][1] + pts[idx + 1][1]) + offset[1]
    circ = Circle((mx, my), radius=r, facecolor=facecolor, edgecolor=edgecolor, lw=0.85, zorder=7)
    ax.add_patch(circ)
    ax.text(mx, my, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=textcolor, zorder=8)


def make_fig3_sloppy_contour(d39: dict, d39_long: dict) -> None:
    """fig3.pdf: Theorem 1 sloppy valley using exact sim_qaxis_2s & real IEEE 39 G1 parameters."""
    from common_rom import prep_closure_blocks, identify_qaxis_quotient_map, sim_qaxis_2s

    ev_map = {e["id"]: e for e in d39["events"]}
    tr = [ev_map["L_16_17"], ev_map["L_26_29"]]
    bl_tr = prep_closure_blocks(tr, use_recon_eq=False)
    pq = identify_qaxis_quotient_map(bl_tr, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG, maxiter=40)

    ev_long = [e for e in d39_long["events"] if e["kind"] == "line_trip"][0]
    bl_long = prep_closure_blocks([ev_long], use_recon_eq=False)
    dt, dVt, dId, _ = bl_long[0]
    t_rel = np.arange(len(dVt)) * dt

    gi = 0  # G1 (real T'do = 10.20 s)
    Tdo_f, dXd_f, Ka_f, Ta_f = pq[gi]
    ax_f, ak_f = dXd_f / Tdo_f, Ka_f / Tdo_f
    Tdo_true = float(ev_long["Td10"][gi])  # 10.20 s
    td_har = float(len(ev_long["Td10"]) / np.sum(1.0 / ev_long["Td10"]))  # 6.245 s
    u_har = math.log(td_har / Tdo_true)

    def sim_uv(u: float, v: float) -> np.ndarray:
        T = Tdo_true * math.exp(u)
        dX = (ax_f * Tdo_true) * math.exp(v)
        K = ak_f * T  # alpha_k held fixed
        return sim_qaxis_2s(T, dX, K, Ta_f, dt, dVt[:, gi], dId[:, gi])

    y_nom = sim_uv(0.0, 0.0)
    eps = 1e-4
    ju = (sim_uv(eps, 0.0) - sim_uv(-eps, 0.0)) / (2.0 * eps)
    jv = (sim_uv(0.0, eps) - sim_uv(0.0, -eps)) / (2.0 * eps)
    y_har = sim_uv(u_har, u_har)

    us = np.linspace(-0.75, 0.75, 55)
    vs = np.linspace(-0.75, 0.75, 55)
    U, V = np.meshgrid(us, vs)
    Y_grid = [[sim_uv(float(us[ix]), float(vs[iy])) for ix in range(len(us))] for iy in range(len(vs))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.68), dpi=200, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.865, top=0.715, bottom=0.145, wspace=0.13)

    u_diag = np.array([1.0, 1.0]) / math.sqrt(2.0)
    for ax, T_hor, ttl in [(ax1, 4.0, r"(a) Short window ($T_f = 4$ s)"), (ax2, 12.0, r"(b) Long window ($T_f = 12$ s)")]:
        mk = t_rel <= T_hor
        denom = max(float(np.sqrt(np.mean(y_nom[mk] ** 2))), 1e-6)
        Z = np.empty_like(U)
        for iy in range(len(vs)):
            for ix in range(len(us)):
                Z[iy, ix] = float(np.sqrt(np.mean((Y_grid[iy][ix][mk] - y_nom[mk]) ** 2))) / denom

        # Exact 2x2 local FIM at (0, 0)
        J = np.column_stack([ju[mk], jv[mk]])
        H = J.T @ J
        ev_h, evec_h = np.linalg.eigh(H)  # ascending: index 0 sloppy, 1 stiff
        v_sloppy = evec_h[:, 0]
        if v_sloppy[0] + v_sloppy[1] < 0:
            v_sloppy = -v_sloppy
        v_stiff = evec_h[:, 1]
        if v_stiff[1] < 0:
            v_stiff = -v_stiff
        kappa = float(ev_h[1] / max(ev_h[0], 1e-30))
        ang_deg = math.degrees(math.acos(min(1.0, abs(float(np.dot(v_sloppy, u_diag))))))
        err_har_pct = 100.0 * float(np.sqrt(np.mean((y_har[mk] - y_nom[mk]) ** 2))) / denom

        Z_clip = np.clip(Z, 0.005, 1.0)
        cf = ax.contourf(U, V, np.log10(Z_clip), levels=np.linspace(np.log10(0.005), 0.0, 28),
                         cmap="PuBu", extend="both")
        cs_lo = ax.contour(U, V, Z, levels=[0.02, 0.05, 0.10], colors="#222222", linewidths=0.58, alpha=0.78)
        ax.clabel(cs_lo, fmt=lambda x: f"{int(round(x * 100))}%", fontsize=6.4, inline=True, inline_spacing=3)
        cs_hi = ax.contour(U, V, Z, levels=[0.25, 0.50], colors="white", linewidths=0.62, alpha=0.90)
        ax.clabel(cs_hi, fmt=lambda x: f"{int(round(x * 100))}%", fontsize=6.4, inline=True, inline_spacing=3)

        # Quotient diagonal axis
        ax.plot([-0.72, 0.72], [-0.72, 0.72], color=INK, ls="--", lw=1.15, zorder=4)
        # FIM eigenvectors at (0, 0)
        L_sl, L_st = 0.40, 0.22
        ax.annotate("", xy=(v_sloppy[0] * L_sl, v_sloppy[1] * L_sl), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.22", color=BLUE, lw=1.5), zorder=6)
        ax.annotate("", xy=(v_stiff[0] * L_st, v_stiff[1] * L_st), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=CRIMSON, lw=1.5), zorder=6)
        ax.text(v_sloppy[0] * (L_sl + 0.06) + 0.03, v_sloppy[1] * (L_sl + 0.06) - 0.03, r"$v_2$",
                fontsize=7.3, color=BLUE, ha="left", va="top",
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="0.55", lw=0.5), zorder=7)
        ax.text(v_stiff[0] * (L_st + 0.06) - 0.02, v_stiff[1] * (L_st + 0.06) + 0.02, r"$v_1$",
                fontsize=7.3, color=CRIMSON, ha="right", va="bottom",
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="0.55", lw=0.5), zorder=7)

        # Truth (0,0) and fixed harmonic rate (u_har, u_har)
        ax.scatter([0.0], [0.0], color=CRIMSON, edgecolor="white", s=42, lw=0.85, zorder=7)
        ax.scatter([u_har], [u_har], marker="D", color="white", edgecolor=INK, s=34, lw=0.95, zorder=7)
        ax.annotate(f"$T'_{{do,0}}$\n({err_har_pct:.1f}%)", xy=(u_har, u_har), xytext=(-0.10, -0.54),
                    fontsize=7.25, color=INK, ha="center", va="center",
                    bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="0.50", lw=0.55),
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.65), zorder=8)

        # Exact FIM box
        ax.text(0.97, 0.04, f"$\\kappa(H) = {kappa:.0f}$\n$\\angle(v_2, u_{{\\mathrm{{sloppy}}}}) = {ang_deg:.1f}^\\circ$",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3, color=INK,
                bbox=dict(boxstyle="square,pad=0.24", facecolor="white", edgecolor="0.45", lw=0.55),
                zorder=8)

        ax.set_xlabel(r"$\ln(T'_{do}/T'_{do,0})$", fontsize=8.6)
        ax.set_title(ttl, fontsize=9.1, pad=6)
        ax.tick_params(labelsize=7.9)

    ax1.set_ylabel(r"$\ln(\Delta X_d / \Delta X_{d,0})$", fontsize=8.6)
    cax = fig.add_axes([0.884, 0.145, 0.021, 0.57])
    cb = fig.colorbar(cf, cax=cax, ticks=np.log10([0.005, 0.02, 0.05, 0.15, 0.50, 1.0]))
    cb.ax.set_yticklabels(["0.5%", "2%", "5%", "15%", "50%", "100%"], fontsize=7.5)
    cb.set_label(r"Relative $\Delta E'_q$ mismatch", fontsize=8.3)

    handles = [
        Line2D([0], [0], color=INK, ls="--", lw=1.25, label=r"Quotient axis $u_{\mathrm{sloppy}}$"),
        Line2D([0], [0], color=BLUE, lw=1.6, label=r"Sloppy FIM $v_2$"),
        Line2D([0], [0], color=CRIMSON, lw=1.6, label=r"Stiff FIM $v_1$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=CRIMSON, markeredgecolor="white", markersize=6.2, label=r"G1 truth ($10.2$ s)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=INK, markersize=5.2, label=r"Fixed $T'_{do,0}$ ($6.2$ s)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.48, 0.922), ncol=3,
               fontsize=7.3, frameon=True, facecolor="white", edgecolor="0.55", columnspacing=1.1, handlelength=1.9)
    fig.suptitle(r"IEEE 39 G1 relative $\Delta E'_q$ mismatch ($\alpha_k = 1.30\,\mathrm{s}^{-1}$, $T_a = 1.51$ s; Eqs. (3)–(4))", fontsize=9.2, y=0.985)
    fig.savefig(os.path.join(SUB_DIR, "fig3.pdf"))
    plt.close(fig)


def make_fig6_oed_grid(d39: dict, fc: dict) -> None:
    """fig6.pdf: IEEE 39 spatial map of convex minimax OED with log10(lambda_min(H_i))."""
    from common_rom import prep_closure_blocks, identify_qaxis_quotient_map
    from run_forecastability_oed import jac_y_3param

    all_lines = [e for e in d39["events"] if e["kind"] == "line_trip"]
    cand_evs = all_lines[::2][:18]
    cert5 = fc["ieee39_goal_oriented_oed"]["certificates"]["5"]
    sel_exch = cert5["sel_exch"]
    sel_dopt = cert5["sel_dopt"]
    exch_edges = {tuple(sorted(cand_evs[i]["meta"]["ends"])): rank + 1 for rank, i in enumerate(sel_exch)}
    dopt_only_edges = {tuple(sorted(cand_evs[i]["meta"]["ends"])) for i in (set(sel_dopt) - set(sel_exch))}
    exch_only_edges = {tuple(sorted(cand_evs[i]["meta"]["ends"])) for i in (set(sel_exch) - set(sel_dopt))}

    ev_map = {e["id"]: e for e in d39["events"]}
    tr_base = [ev_map["L_16_17"], ev_map["L_26_29"]]
    tr_oed = [cand_evs[i] for i in sel_exch]

    def per_gen_lmin(evs):
        bl = prep_closure_blocks(evs, use_recon_eq=False)
        pq = identify_qaxis_quotient_map(bl, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG, maxiter=40)
        Jy = jac_y_3param(bl, pq, Tdo_fixed=6.0)
        out = []
        for J in Jy:
            H = (J.T @ J) / (SIG_OBS_MAP ** 2)
            out.append(float(np.log10(max(np.linalg.eigvalsh(H)[0], 1e-12))))
        return out

    lmin_base = per_gen_lmin(tr_base)
    lmin_oed = per_gen_lmin(tr_oed)
    gen_bus_order = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
    val_map = {gen_bus_order[i]: lmin_oed[i] for i in range(10)}

    buses, routes, gen_specs = ieee39_layout()
    fig, ax = plt.subplots(figsize=(6.9, 4.65), dpi=200)
    fig.subplots_adjust(left=0.02, right=0.865, top=0.815, bottom=0.04)
    ax.set_xlim(4, 114)
    ax.set_ylim(3, 96)
    ax.set_aspect("equal")
    ax.axis("off")

    cand_edges = {tuple(sorted(e["meta"]["ends"])) for e in cand_evs}
    for pair, pts in routes.items():
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        key = tuple(sorted(pair))
        if key in exch_edges:
            col = BLUE if key not in exch_only_edges else INK
            ax.plot(xs, ys, color=col, lw=2.8, solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
        elif key in dopt_only_edges:
            ax.plot(xs, ys, color=CRIMSON, lw=2.4, ls=(0, (3.2, 2.0)), solid_capstyle="butt", zorder=3)
        elif key in cand_edges:
            ax.plot(xs, ys, color=LGRAY, lw=1.05, zorder=1)
        else:
            ax.plot(xs, ys, color="#D0D0D0", lw=0.80, zorder=1)

    for b, (cx, cy, ori, hl) in buses.items():
        if ori == "H":
            ax.plot([cx - hl, cx + hl], [cy, cy], color=INK, lw=2.0, solid_capstyle="butt", zorder=4)
        else:
            ax.plot([cx, cx], [cy - hl, cy + hl], color=INK, lw=2.0, solid_capstyle="butt", zorder=4)

    # Key bus numbers for selected/compared lines (no overlaps)
    bus_lbls = {
        9: (24.0, 12.6, "center", "top"),
        39: (10.5, 18.2, "right", "bottom"),
        15: (67.2, 36.2, "center", "top"),
        16: (76.8, 46.8, "left", "bottom"),
        17: (62.5, 47.0, "center", "top"),
        18: (46.2, 59.0, "right", "bottom"),
        21: (85.6, 37.3, "left", "bottom"),
        22: (90.5, 25.0, "center", "top"),
        26: (59.5, 72.5, "right", "bottom"),
        27: (66.1, 59.5, "left", "center"),
        29: (88.0, 68.0, "center", "top"),
    }
    for b, (tx, ty, ha, va) in bus_lbls.items():
        ax.text(tx, ty, str(b), fontsize=6.4, color=INK, ha=ha, va=va, zorder=6)

    badge_offsets = {
        (21, 22): (0.0, 0.0),
        (15, 16): (0.2, -3.2),
        (26, 27): (-2.8, 0.0),
        (17, 18): (0.0, 2.4),
        (9, 39): (0.0, -3.0),
    }
    for key, rank in exch_edges.items():
        fc_b = INK if key in exch_only_edges else BLUE
        draw_polyline_badge(ax, routes[key], str(rank), fc_b, offset=badge_offsets.get(key, (0, 0)), r=2.15, fs=7.3)
    for key in dopt_only_edges:
        draw_polyline_badge(ax, routes[key], "D", CRIMSON, offset=(0.0, 2.7), r=2.05, fs=6.8)

    cmap = mpl.colormaps["PuBu"]
    norm = mcolors.Normalize(vmin=0.5, vmax=3.35)
    for b, (cx, cy, name, stub, (lx, ly, ha)) in gen_specs.items():
        ax.plot([stub[0], cx], [stub[1], cy], color=INK, lw=0.95, zorder=3)
        val = val_map[b]
        fcol = cmap(norm(val))
        c = Circle((cx, cy), radius=2.75, facecolor=fcol, edgecolor=INK, lw=0.9, zorder=5)
        ax.add_patch(c)
        tcol = "white" if norm(val) > 0.56 else INK
        ax.text(cx, cy, f"{val:.1f}", ha="center", va="center", fontsize=6.5, color=tcol, zorder=6)
        ax.text(lx, ly, name, ha=ha, va="center", fontsize=7.5, color=INK, zorder=6)

    # Boundary-unit jump callouts vs 2-event baseline (G10 and G9)
    b10 = f"{lmin_base[9]:.1f}".replace("-", "\u2212")
    ax.text(14.5, 7.1, f"Base {b10} \u2192 {lmin_oed[9]:.1f}", ha="center", va="top",
            fontsize=6.3, color=INK,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="0.55", lw=0.5))
    ax.text(103.8, 78.2, f"Base {lmin_base[8]:.1f} \u2192 {lmin_oed[8]:.1f}", ha="center", va="bottom",
            fontsize=6.3, color=INK,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="0.55", lw=0.5))

    # Top-left compact metrics box placed completely above G1/G8 (y=94.5)
    g5_oed = fc["ieee39_goal_oriented_oed"]["goal_exch_deg"][4]
    g5_rnd = fc["ieee39_goal_oriented_oed"]["random_mean_deg"][4]
    gap5 = cert5["gap_exch_pct"]
    ax.text(5.2, 94.5,
            f"$k = 5$ dual gap: {gap5:.1f}%  |  Mean peak: {g5_oed:.2f}\u00b0 (rnd. {g5_rnd:.2f}\u00b0)",
            ha="left", va="top", fontsize=7.25, color=INK,
            bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="0.55", lw=0.55),
            zorder=8)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.878, 0.19, 0.021, 0.56])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label(r"$\log_{10} \lambda_{\min}(H_i)$ ($k = 5$ OED)", fontsize=8.4)
    cb.ax.tick_params(labelsize=7.7)

    handles = [
        Line2D([0], [0], color=BLUE, lw=2.6, label="Shared OED lines (1–3, 5)"),
        Line2D([0], [0], color=INK, lw=2.6, label="Minimax-only: (17, 18) [4]"),
        Line2D([0], [0], color=CRIMSON, lw=2.2, ls="--", label="D-opt.-only: (26, 29) [D]"),
        Line2D([0], [0], color=LGRAY, lw=1.1, label="Other candidates (12)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.46, 0.938), ncol=2,
               fontsize=7.6, frameon=True, facecolor="white", edgecolor="0.55", columnspacing=1.3, handlelength=2.1)
    fig.suptitle(r"IEEE 39 convex minimax OED selection ($k = 5$)", fontsize=9.5, y=0.985)
    fig.savefig(os.path.join(SUB_DIR, "fig6.pdf"))
    plt.close(fig)


def make_fig7_conformal_waves(d39: dict, fc: dict, conf: dict) -> None:
    """fig7.pdf: Real COI angle waveforms with gamma_post, A_pred, and pooled 90% conformal tubes."""
    from common_rom import (
        identify_device_weak, prep_closure_blocks,
        identify_qaxis_quotient_map, fit_pm_governor, coi_ref,
    )
    from run_synchronous_suite import make_ieee39_equilib, rollout_ieee39_event

    npz = np.load(os.path.join(REPRO_DIR, "cache_conformal.npz"), allow_pickle=True)
    q_ap = float(conf["ieee39_conformal"]["all_events_Apred"]["q_90_full"])
    q_gp = float(conf["ieee39_conformal"]["all_events_gpost"]["q_90_full"])
    q_pool = float(npz["q_pooled_90"][0])
    ev_tab = {r["id"]: r for r in fc["ieee39_events_table"]}

    ev_map = {e["id"]: e for e in d39["events"]}
    tr = [ev_map["L_16_17"], ev_map["L_26_29"]]
    eqs_tr = [make_ieee39_equilib(e, use_recon_eq=False) for e in tr]
    dev = identify_device_weak(tr, use_recon_eq=False)
    bl = prep_closure_blocks(tr, use_recon_eq=False)
    pq = identify_qaxis_quotient_map(bl, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG, maxiter=40)
    kg, tg = fit_pm_governor(tr, [q["Pm0"] for q in eqs_tr])

    picks = [
        ("L_25_26", "(a) Line trip (25–26)"),
        ("G_10", "(b) N−1 generator trip (G10)"),
        ("F_12_xf5_d60", "(c) Bus 12 fault (0.05 pu, 60 ms)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.55, 3.25), dpi=200)
    fig.subplots_adjust(left=0.066, right=0.985, top=0.73, bottom=0.175, wspace=0.27)

    for ax, (eid, ttl) in zip(axes, picks):
        ev = ev_map[eid]
        eq = make_ieee39_equilib(ev, use_recon_eq=False)
        rt, rd = rollout_ieee39_event(ev, eq, dev, pq, kg, tg, mode="2state", dt=3e-3)
        n = ev["n_gen"]
        keep = [i for i in range(n) if i != ev["tripped_gen_pos"]] if ev["tripped_gen_pos"] is not None else list(range(n))
        dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n)])
        coi_true = coi_ref(dt_t[:, keep], ev["M"][keep])
        coi_pred = coi_ref(rd[:, keep], ev["M"][keep])

        err_mat = np.abs(coi_pred - coi_true)
        t_idx, local_star = np.unravel_index(np.argmax(err_mat), err_mat.shape)
        g_star = keep[int(local_star)]
        t_p = rt - 1.0
        y_true = np.degrees(coi_true[:, local_star])
        y_pred = np.degrees(coi_pred[:, local_star])
        t_star = float(t_p[t_idx])

        # Exact locked per-event widths from results_forecastability.json & results_conformal.json
        row = ev_tab[eid]
        w_gp = q_gp * float(row["gamma_post_deg"])
        w_ap = q_ap * float(row["a_pred_deg"])
        w_pl = q_pool * float(row["a_pred_deg"])
        peak_err = float(row["err_clean_deg"])

        # Layer order: gamma_post muted blue shade, pooled gray shade, A_pred charcoal dashed, traces
        ax.fill_between(t_p, y_pred - w_gp, y_pred + w_gp, color=BLUE, alpha=0.14, zorder=1,
                        label=r"Event $\gamma_{c,\mathrm{post}}$")
        ax.plot(t_p, y_pred - w_gp, color=BLUE, lw=0.80, zorder=2)
        ax.plot(t_p, y_pred + w_gp, color=BLUE, lw=0.80, zorder=2)
        ax.fill_between(t_p, y_pred - w_pl, y_pred + w_pl, color="#999999", alpha=0.24, zorder=2,
                        label=r"Pooled $A_{\mathrm{pred}}$")
        ax.plot(t_p, y_pred - w_pl, color="#555555", lw=0.70, ls=":", zorder=3)
        ax.plot(t_p, y_pred + w_pl, color="#555555", lw=0.70, ls=":", zorder=3)
        ax.plot(t_p, y_pred - w_ap, color="#404040", lw=0.95, ls="--", zorder=3,
                label=r"Event $A_{\mathrm{pred}}$")
        ax.plot(t_p, y_pred + w_ap, color="#404040", lw=0.95, ls="--", zorder=3)
        ax.plot(t_p, y_pred, color=CRIMSON, lw=1.18, ls=(0, (4.0, 1.8)), zorder=4, label="ROM forecast")
        ax.plot(t_p, y_true, color=INK, lw=1.25, zorder=5, label="ANDES truth")

        # Expand bottom margin so numeric readout sits cleanly below conformal envelopes
        ylo, yhi = ax.get_ylim()
        span = max(yhi - ylo, 1e-6)
        ax.set_ylim(ylo - 0.38 * span, yhi + 0.15 * span)

        # Mark peak-error instant t*
        ax.plot([t_star, t_star], [y_true[t_idx], y_pred[t_idx]], color=INK, lw=1.35, zorder=6)
        ax.scatter([t_star], [y_true[t_idx]], color=INK, edgecolor="white", s=16, lw=0.5, zorder=7)
        if eid == "G_10":
            ax.text(t_star - 0.14, 0.5 * (y_true[t_idx] + (y_pred[t_idx] - w_ap)),
                    r"$t^*$", ha="right", va="center", fontsize=7.3, color=INK, zorder=7)
        else:
            y_env_top = y_pred[t_idx] + max(w_gp, w_ap, w_pl)
            ax.annotate(r"$t^*$", xy=(t_star, max(y_true[t_idx], y_pred[t_idx])),
                        xytext=(t_star + (0.28 if eid == "F_12_xf5_d60" else 0.0), y_env_top + 0.035 * span),
                        ha="center", va="bottom", fontsize=7.3, color=INK,
                        arrowprops=dict(arrowstyle="-", color="0.45", lw=0.55, ls=":"), zorder=7)

        box_txt = (f"$\\max |e|$ = {peak_err:.2f}° ($t^*$ = {t_star:.2f} s)\n"
                   f"$\\gamma_{{\\mathrm{{post}}}}$ {w_gp:.2f}° | $A_{{\\mathrm{{pred}}}}$ {w_ap:.2f}° | Pool {w_pl:.2f}°")
        ax.text(0.50, 0.03, box_txt, transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7.25, color=INK, linespacing=1.22,
                bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="0.55", lw=0.55), zorder=8)

        ax.set_xlabel("Time after event (s)", fontsize=8.3)
        ax.set_ylabel(f"COI angle G{g_star + 1} (deg)", fontsize=8.1)
        ax.set_title(ttl, fontsize=8.6, pad=6)
        ax.grid(axis="y", color="0.88", lw=0.45)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.7)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.98), ncol=5,
               fontsize=7.2, frameon=True, facecolor="white", edgecolor="0.55", columnspacing=0.95, handlelength=1.8)
    fig.savefig(os.path.join(SUB_DIR, "fig7.pdf"))
    plt.close(fig)


def make_fig8_transfer_graph(conf: dict) -> None:
    """fig8.pdf: Side-by-side 3-node directed transfer graphs with coverage % and median width (deg)."""
    tg = conf["three_grid_zero_shot"]["directed_pairs"]
    nodes = {
        "IEEE39": (0.0, 0.94, "IEEE 39\n(10 GENROU)"),
        "NPCC": (-1.02, -0.68, "NPCC 140\n(27 GENROU)"),
        "WECC": (1.02, -0.68, "WECC 179\n(29 GENROU)"),
    }

    def cov_style(val: float):
        if val < 50.0:
            return CRIMSON, 2.1, "-"
        if val <= 94.5:
            return BLUE, 1.9, "-"
        return GRAY, 1.4, (0, (4.0, 2.0))

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.60), dpi=200)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.84, bottom=0.14, wspace=0.06)

    pairs = [
        ("IEEE39", "NPCC"), ("NPCC", "IEEE39"),
        ("IEEE39", "WECC"), ("WECC", "IEEE39"),
        ("NPCC", "WECC"), ("WECC", "NPCC"),
    ]
    pill_pos = {
        ("IEEE39", "NPCC"): (-0.95, 0.27),
        ("NPCC", "IEEE39"): (-0.21, 0.03),
        ("IEEE39", "WECC"): (0.21, 0.03),
        ("WECC", "IEEE39"): (0.95, 0.27),
        ("NPCC", "WECC"): (0.0, -1.04),
        ("WECC", "NPCC"): (0.0, -0.30),
    }

    for ax, key, title in [
        (axes[0], "A_pred", r"(a) Amplitude scaling ($A_{\mathrm{pred}}$)"),
        (axes[1], "gamma_post", r"(b) Posterior scaling ($\gamma_{c,\mathrm{post}}$)"),
    ]:
        ax.set_xlim(-1.58, 1.58)
        ax.set_ylim(-1.28, 1.36)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9.4, pad=4)

        for s, t in pairs:
            rec = tg[f"{s}_to_{t}"][key]
            val = float(rec["cov_all_pct"])
            wid = float(rec["med_width_deg"])
            col, lw, ls = cov_style(val)
            x1, y1, _ = nodes[s]
            x2, y2, _ = nodes[t]
            dx, dy = x2 - x1, y2 - y1
            dist = math.hypot(dx, dy)
            ux, uy = dx / dist, dy / dist
            r_trim = 0.37
            sx, sy = x1 + ux * r_trim, y1 + uy * r_trim
            ex, ey = x2 - ux * r_trim, y2 - uy * r_trim
            arr = FancyArrowPatch(
                (sx, sy), (ex, ey),
                connectionstyle="arc3,rad=0.25",
                arrowstyle="-|>,head_length=5.2,head_width=3.0",
                color=col, lw=lw, linestyle=ls, zorder=2,
            )
            ax.add_patch(arr)
            lx, ly = pill_pos[(s, t)]
            lbl = f"{val:.0f}%\n({wid:.1f}°)"
            ax.text(
                lx, ly, lbl, ha="center", va="center", fontsize=7.0, linespacing=1.12,
                color=col, fontweight="bold" if val < 50.0 else "normal",
                bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor=col, lw=0.65),
                zorder=5,
            )

        for _, (nx_, ny_, nlbl) in nodes.items():
            box = FancyBboxPatch(
                (nx_ - 0.38, ny_ - 0.21), 0.76, 0.42,
                boxstyle="square,pad=0.04",
                facecolor="white", edgecolor=INK, lw=1.0, zorder=4,
            )
            ax.add_patch(box)
            ax.text(nx_, ny_, nlbl, ha="center", va="center", fontsize=7.5, color=INK, zorder=5, linespacing=1.18)

    handles = [
        Line2D([0], [0], color=CRIMSON, lw=2.1, label="Under-covered (< 50%)"),
        Line2D([0], [0], color=BLUE, lw=1.9, label="Calibrated (88–94%, target 90%)"),
        Line2D([0], [0], color=GRAY, lw=1.4, ls=(0, (4.0, 2.0)), label="Conservative (> 95%)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.025), ncol=3,
               fontsize=7.6, frameon=True, facecolor="white", edgecolor="0.55", columnspacing=1.2, handlelength=2.0,
               title="Edge label: coverage % (median half-width deg)", title_fontsize=7.2)
    fig.savefig(os.path.join(SUB_DIR, "fig8.pdf"))
    plt.close(fig)


def make_fig10_drp_gate(d39: dict, stress: dict) -> None:
    """fig10.pdf: Per-generator |Delta r_P,i| with gate threshold, L2 norms, and spatial heatmap."""
    import andes
    from common_rom import build_kron, kron_eval, build_ybus
    from run_stress_tests import _find_line_pos

    andes.config_logger(stream_level=50)
    ss = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=True, no_output=True)
    bmap = {b: i for i, b in enumerate(list(ss.Bus.idx.v))}
    pos1516 = _find_line_pos(ss, 15, 16)
    Y_drop1516 = build_ybus(ss, bmap, drop_line_idx=pos1516)

    ev = [e for e in d39["events"] if e["id"] == "L_3_4"][0]
    i_pre = int(np.argmin(np.abs(ev["t"] - 0.99)))
    i_post = int(np.argmin(np.abs(ev["t"] - 1.01)))
    d_pre, eq_pre, ed_pre = ev["delta"][i_pre], ev["Eq"][i_pre], ev["Ed"][i_pre]
    d_post, eq_post, ed_post = ev["delta"][i_post], ev["Eq"][i_post], ev["Ed"][i_post]
    rng = np.random.default_rng(7)
    xd_pert = ev["xd1"] * (1.0 + rng.normal(0.0, 0.10, ev["n_gen"]))

    def per_gen_drp(Yp, Yq, xd_use):
        Yrp, Mrp = build_kron(Yp, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], xd_use)
        Yrq, Mrq = build_kron(Yq, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], xd_use)
        Pe_pre_m, _, _, _ = kron_eval(Yrp, Mrp, d_pre, eq_pre, ed_pre)
        Pe_post_m, _, _, _ = kron_eval(Yrq, Mrq, d_post, eq_post, ed_post)
        return np.abs((Pe_post_m - ev["Pe"][i_post]) - (Pe_pre_m - ev["Pe"][i_pre]))

    dr_nom = per_gen_drp(ev["Ypre"], ev["Ypost"], ev["xd1"])
    dr_xd = per_gen_drp(ev["Ypre"], ev["Ypost"], xd_pert)
    dr_wl = per_gen_drp(ev["Ypre"], ev["Ypost"] + (Y_drop1516 - ev["Ypre"]), ev["xd1"])

    gate = stress["stress_4b_topology_gate"]
    thr_p95 = float(gate["thr_pooled_p95"])
    auroc_w = float(gate["auroc_vs_pooled_10pct"]["wrong_15_16"])
    lat_ms = float(gate["median_latency_ms"])

    l2_nom = float(np.linalg.norm(dr_nom))
    l2_xd = float(np.linalg.norm(dr_xd))
    l2_wl = float(np.linalg.norm(dr_wl))

    fig = plt.figure(figsize=(7.25, 3.18), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], left=0.075, right=0.895, top=0.83, bottom=0.175, wspace=0.08)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    xs = np.arange(1, 11)
    w = 0.27
    ax1.bar(xs - w, dr_nom, width=w, color="#D9D9D9", edgecolor=INK, lw=0.35, label="Nominal (true trip 3–4)")
    ax1.bar(xs, dr_xd, width=w, color="#7A8B99", edgecolor=INK, lw=0.35, label=r"$10\%$ $X'_d$ perturbation")
    ax1.bar(xs + w, dr_wl, width=w, color=CRIMSON, edgecolor=INK, lw=0.35, label="Misreported breaker (15–16)")
    ax1.axhline(thr_p95, color=INK, ls="--", lw=1.0, label=f"Pooled p95 norm thr. ({thr_p95:.2f} pu)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"G{i}" for i in range(1, 11)], fontsize=7.7)
    ax1.set_ylim(0.0, 0.80)
    ax1.set_ylabel(r"Differential residual $|\Delta r_{P,i}|$ (pu)", fontsize=8.4)
    ax1.set_xlabel("Generator index", fontsize=8.4)
    ax1.set_title(r"(a) Per-generator gate residual (trip 3–4)", fontsize=9.1, pad=6)
    ax1.grid(axis="y", color="0.88", lw=0.45); ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.25, frameon=True, facecolor="white", edgecolor="0.55", ncol=1)

    # Compact factual L2 norm + AUROC summary box on right of panel (a)
    ax1.text(0.985, 0.97,
             f"$\\|\\Delta r_P\\|_2$ (pu)\n"
             f"Nom: {l2_nom:.2f} | $X'_d$: {l2_xd:.2f}\n"
             f"Wrong: {l2_wl:.2f}\n"
             f"AUROC = {auroc_w:.3f}, {lat_ms:.2f} ms",
             transform=ax1.transAxes, ha="right", va="top", fontsize=7.25, color=INK, linespacing=1.20,
             bbox=dict(boxstyle="square,pad=0.22", facecolor="white", edgecolor="0.55", lw=0.55))

    buses, routes, gen_specs = ieee39_layout()
    ax2.set_xlim(4, 114); ax2.set_ylim(5, 89)
    ax2.set_aspect("equal"); ax2.axis("off")
    for pair, pts in routes.items():
        xs_ = [p[0] for p in pts]; ys_ = [p[1] for p in pts]
        key = tuple(sorted(pair))
        if key == (15, 16):
            ax2.plot(xs_, ys_, color=CRIMSON, lw=2.8, zorder=4)
        elif key == (3, 4):
            ax2.plot(xs_, ys_, color=BLUE, lw=2.2, ls="--", zorder=3)
        else:
            ax2.plot(xs_, ys_, color="#CFCFCF", lw=0.80, zorder=1)
    for b, (cx, cy, ori, hl) in buses.items():
        if ori == "H":
            ax2.plot([cx - hl, cx + hl], [cy, cy], color=INK, lw=1.5, zorder=2)
        else:
            ax2.plot([cx, cx], [cy - hl, cy + hl], color=INK, lw=1.5, zorder=2)

    cmap = mpl.colormaps["Greys"]
    norm = mcolors.Normalize(vmin=0.0, vmax=max(float(np.max(dr_wl)) * 1.08, 0.1))
    gen_bus_order = [30, 31, 32, 33, 34, 35, 36, 37, 38, 39]
    for idx_g, b in enumerate(gen_bus_order):
        cx, cy, name, stub, (lx, ly, ha) = gen_specs[b]
        ax2.plot([stub[0], cx], [stub[1], cy], color=INK, lw=0.85, zorder=3)
        val = float(dr_wl[idx_g])
        c = Circle((cx, cy), radius=2.7, facecolor=cmap(norm(val)), edgecolor=INK, lw=0.85, zorder=5)
        ax2.add_patch(c)
        ax2.text(lx, ly, name, ha=ha, va="center", fontsize=6.7, color=INK, zorder=6)

    # Bus numbers for 3, 4, 15, 16
    ax2.text(36.8, 59.5, "3", fontsize=6.3, color=BLUE, ha="left", va="bottom")
    ax2.text(36.8, 43.2, "4", fontsize=6.3, color=BLUE, ha="left", va="top")
    ax2.text(63.4, 36.2, "15", fontsize=6.3, color=CRIMSON, ha="right", va="top")
    ax2.text(77.2, 47.0, "16", fontsize=6.3, color=CRIMSON, ha="left", va="bottom")

    leg_b = [
        Line2D([0], [0], color=BLUE, lw=2.0, ls="--", label="True trip (3–4)"),
        Line2D([0], [0], color=CRIMSON, lw=2.4, label="Misreported (15–16)"),
    ]
    ax2.legend(handles=leg_b, loc="lower center", bbox_to_anchor=(0.50, -0.14), ncol=2,
               fontsize=7.1, frameon=True, facecolor="white", edgecolor="0.55",
               columnspacing=0.9, handlelength=1.7)
    ax2.set_title(r"(b) Spatial residual under misreported (15–16)", fontsize=9.1, pad=6)

    sm = cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cax = fig.add_axes([0.912, 0.21, 0.017, 0.58])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=7.2)
    cb.set_label(r"$|\Delta r_{P,i}|$ (pu)", fontsize=7.8)

    fig.savefig(os.path.join(SUB_DIR, "fig10.pdf"))
    plt.close(fig)


def make_fig13_gfm_circle() -> None:
    """fig13.pdf: GFM (I_P, I_Q) reactive-priority projection & exact saturation-exit locus."""
    WS = 2.0 * np.pi * 60.0
    RC, XC, IMAX = 0.01, 0.20, 1.20
    Z_F = RC + 1j * XC
    P_STAR, Q_STAR = 0.50, 0.05
    V_INF, V_FAULT = 1.0, 0.35
    T0, TCLR, TAU_VREC = 0.0, 0.06, 0.075
    KP, H_VSM, D_VSM = 0.02, 1.0, 50.0
    ETA_DVOC, ALPHA_DVOC, TAU_P, TAU_Q = 0.06, 6.0, 0.005, 0.005
    I0 = complex(P_STAR, -Q_STAR) / V_INF
    E0 = V_INF + Z_F * I0
    E_STAR, DELTA_STAR = abs(E0), np.angle(E0)

    def v_bus(t):
        return V_INF if t < T0 else (V_FAULT if t < TCLR else V_INF - (V_INF - V_FAULT) * np.exp(-(t - TCLR) / TAU_VREC))

    def elec(d, E, t):
        V = v_bus(t) + 0j
        Ec = E * np.exp(1j * d)
        ivs = (Ec - V) / Z_F
        sat = abs(ivs) > IMAX
        if not sat:
            ip, iq = ivs.real, ivs.imag
            ivs_ind = (Ec - V) / (1j * XC)
            ip_u, iq_u = ivs_ind.real, ivs_ind.imag
            idel = ivs
        else:
            ivs_ind = (Ec - V) / (1j * XC)
            ip_u, iq_u = ivs_ind.real, ivs_ind.imag
            iq = np.sign(iq_u) * min(abs(iq_u), IMAX)
            ip = np.sign(ip_u) * math.sqrt(max(0.0, IMAX ** 2 - iq ** 2))
            idel = complex(ip, iq)
        S = V * np.conj(idel)
        return ip, iq, ip_u, iq_u, S.real, S.imag, sat

    def rk4(f, y, t, dt):
        k1 = f(y, t); k2 = f(y + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = f(y + 0.5 * dt * k2, t + 0.5 * dt); k4 = f(y + dt * k3, t + dt)
        return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def rhs_dr(y, t):
        d, E, Pf, Qf = y; _, _, _, _, P, Q, _ = elec(d, E, t)
        return np.array([WS * KP * (P_STAR - Pf), 0.0, (P - Pf) / TAU_P, (Q - Qf) / TAU_Q])

    def rhs_vs(y, t):
        d, w, E, Pf, Qf = y; _, _, _, _, P, Q, _ = elec(d, E, t)
        return np.array([WS * w, (P_STAR - Pf - D_VSM * w) / (2.0 * H_VSM), 0.0, (P - Pf) / TAU_P, (Q - Qf) / TAU_Q])

    def rhs_dv(y, t):
        d, E, Pf, Qf = y; Es = max(E, 0.25); _, _, _, _, P, Q, _ = elec(d, Es, t)
        return np.array([WS * ETA_DVOC * (P_STAR - Pf) / (Es ** 2),
                         WS * ETA_DVOC * (ALPHA_DVOC * (E_STAR ** 2 - Es ** 2) * Es + (Q_STAR - Qf) / Es),
                         (P - Pf) / TAU_P, (Q - Qf) / TAU_Q])

    dt = 1e-4
    tg = np.arange(-0.02, 0.60 + 0.5 * dt, dt)
    yd = np.array([DELTA_STAR, E_STAR, P_STAR, Q_STAR])
    yv = np.array([DELTA_STAR, 0.0, E_STAR, P_STAR, Q_STAR])
    yo = np.array([DELTA_STAR, E_STAR, P_STAR, Q_STAR])
    data = {k: np.empty((len(tg), 4)) for k in ("dr", "vs", "dv")}
    sats = {k: np.zeros(len(tg), dtype=bool) for k in ("dr", "vs", "dv")}
    for k, tk in enumerate(tg):
        for name, st in (("dr", (yd[0], yd[1])), ("vs", (yv[0], yv[2])), ("dv", (yo[0], yo[1]))):
            ip, iq, ipu, iqu, _, _, s = elec(st[0], st[1], tk)
            data[name][k] = [ip, iq, ipu, iqu]
            sats[name][k] = s
        if k < len(tg) - 1:
            yd = rk4(rhs_dr, yd, tk, dt)
            yv = rk4(rhs_vs, yv, tk, dt)
            yo = rk4(rhs_dv, yo, tk, dt)

    k55 = int(np.searchsorted(tg, 0.055))
    exit_idx = {k: int(np.where(sats[k])[0][-1]) for k in ("dr", "vs", "dv")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.05, 3.55), dpi=200)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.80, bottom=0.145, wspace=0.27)
    th = np.linspace(0, 2 * np.pi, 400)
    styles = [("dr", "Droop", BLUE, "-"), ("vs", "VSM", INK, (0, (4.5, 2.2))), ("dv", "dVOC", CRIMSON, (0, (5.5, 1.3, 1.3, 1.3)))]

    # Panel (a): Snapshot at t = 55 ms with horizontal clamp line & direct marker labels
    ax1.plot(IMAX * np.cos(th), IMAX * np.sin(th), color=GRAY, ls="--", lw=1.0)
    ax1.axhline(-IMAX, color=GRAY, ls=":", lw=0.9)
    ax1.axhline(0.0, color="0.82", lw=0.7); ax1.axvline(0.0, color="0.82", lw=0.7)
    ax1.scatter([0.50], [-0.05], color=INK, marker="D", s=24, zorder=6)
    ax1.annotate("Pre-fault", (0.50, -0.05), xytext=(0.82, 0.27), fontsize=6.8, color=INK,
                 arrowprops=dict(arrowstyle="-", color="0.50", lw=0.55))

    ipu_all = [data[k][k55, 2] for k in ("dr", "vs", "dv")]
    iqu_all = [data[k][k55, 3] for k in ("dr", "vs", "dv")]
    for key, lbl, col, _ in styles:
        ip, iq, ipu, iqu = data[key][k55]
        ax1.annotate("", xy=(ipu, iqu), xytext=(0, 0),
                     arrowprops=dict(arrowstyle="->", color=col, lw=1.05, ls=":", alpha=0.78))
        ax1.plot([ipu, ip], [iqu, iq], color=col, lw=0.95, ls="--", alpha=0.78)
        ax1.scatter([ipu], [iqu], facecolor="white", edgecolor=col, s=30, lw=1.15, zorder=5)
        ax1.scatter([ip], [iq], facecolor=col, edgecolor="white", s=42, lw=0.7, zorder=6)

    # Non-overlapping labels for unsaturated vectors
    lbl_offsets = {"dv": (0.05, 0.52), "dr": (0.38, -0.16), "vs": (0.36, 0.36)}
    for key, lbl, col, _ in styles:
        ipu, iqu = data[key][k55, 2], data[key][k55, 3]
        ox, oy = lbl_offsets[key]
        ax1.annotate(lbl, xy=(ipu, iqu), xytext=(ipu + ox, iqu + oy), fontsize=6.7, color=col,
                     ha="center", va="center",
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.95),
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.55))

    ax1.text(3.58, -1.12, r"$I_Q = -I^{\max}$", fontsize=7.25, color=GRAY, ha="right", va="bottom")
    ax1.annotate("Clamp\n(0, −1.20)", xy=(0.0, -IMAX), xytext=(-0.42, -1.78),
                 ha="center", va="top", fontsize=6.6, color=INK,
                 arrowprops=dict(arrowstyle="-", color="0.45", lw=0.55), zorder=7)
    ax1.set_xlim(-0.85, max(ipu_all) + 0.62)
    ax1.set_ylim(min(iqu_all) - 0.50, 0.68)
    ax1.set_xlabel(r"Active current $I_P$ (pu)", fontsize=8.5)
    ax1.set_ylabel(r"Reactive current $I_Q$ (pu)", fontsize=8.5)
    ax1.set_title(r"(a) Projection at $t = 55$ ms", fontsize=9.2, pad=6)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.grid(color="0.90", lw=0.45); ax1.set_axisbelow(True)

    # Panel (b): Full closed-loop trajectory with exact saturation-exit markers
    ax2.plot(IMAX * np.cos(th), IMAX * np.sin(th), color=GRAY, ls="--", lw=1.0)
    ax2.axhline(0.0, color="0.82", lw=0.7); ax2.axvline(0.0, color="0.82", lw=0.7)
    # Place all three exit labels cleanly outside the right-hand |I|=1.20 arc
    exit_lbls = {
        "dv": (1.28, -0.86, "center", "top"),
        "dr": (1.26, -0.56, "left", "center"),
        "vs": (1.36, 0.04, "left", "center"),
    }
    for key, lbl, col, ls in styles:
        ax2.plot(data[key][:, 0], data[key][:, 1], color=col, lw=1.50, ls=ls, zorder=4)
        ke = exit_idx[key]
        ex_x, ex_y = float(data[key][ke, 0]), float(data[key][ke, 1])
        ax2.scatter([ex_x], [ex_y], facecolor=col, edgecolor="white", s=40, lw=0.75, zorder=6)
        tx, ty, ha, va = exit_lbls[key]
        ax2.annotate(f"{lbl}: {tg[ke] * 1e3:.0f} ms", xy=(ex_x, ex_y), xytext=(tx, ty),
                     fontsize=6.5, color=col, ha=ha, va=va,
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.92),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color=col, lw=0.65))
        # Direction arrow on recovery return (midway between exit and settle)
        km = min(ke + 550, len(tg) - 100)
        ax2.annotate("", xy=(data[key][km + 30, 0], data[key][km + 30, 1]),
                     xytext=(data[key][km, 0], data[key][km, 1]),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=col, lw=0.85))

    ax2.scatter([0.50], [-0.05], color=INK, marker="D", s=24, zorder=7)
    ax2.text(0.68, -1.28, r"Saturation exit $t_{\mathrm{exit}}$ on $|I|=I^{\max}$",
             fontsize=7.25, color=GRAY, ha="center", va="top")
    ax2.set_xlim(-0.22, 1.88); ax2.set_ylim(-1.46, 0.36)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"Active current $I_P$ (pu)", fontsize=8.5)
    ax2.set_ylabel(r"Reactive current $I_Q$ (pu)", fontsize=8.5)
    ax2.set_title(r"(b) Closed-loop $(I_P, I_Q)$ locus", fontsize=9.2, pad=6)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.grid(color="0.90", lw=0.45); ax2.set_axisbelow(True)

    handles = [
        Line2D([0], [0], color=BLUE, lw=1.7, label="Droop"),
        Line2D([0], [0], color=INK, lw=1.4, ls=(0, (4.5, 2.2)), label="VSM"),
        Line2D([0], [0], color=CRIMSON, lw=1.6, ls=(0, (5.5, 1.3, 1.3, 1.3)), label="dVOC"),
        Line2D([0], [0], color=GRAY, lw=1.0, ls="--", label=r"$I^{\max}=1.20$ pu"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="w", markeredgecolor=GRAY, markersize=5.4, label=r"Unsat. $I_{\mathrm{vs}}^{\mathrm{ind}}$"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.985), ncol=5,
               fontsize=7.4, frameon=True, facecolor="white", edgecolor="0.55", columnspacing=0.95, handlelength=1.8)
    fig.savefig(os.path.join(SUB_DIR, "fig13.pdf"))
    plt.close(fig)


def main() -> None:
    print("Loading caches & locked results...", flush=True)
    d39 = pickle.load(open(os.path.join(REPRO_DIR, "cache_ieee39.pkl"), "rb"))
    d39_long = pickle.load(open(os.path.join(REPRO_DIR, "cache_ieee39_long.pkl"), "rb"))
    fc = json.load(open(os.path.join(REPRO_DIR, "results_forecastability.json"), encoding="utf-8"))
    conf = json.load(open(os.path.join(REPRO_DIR, "results_conformal.json"), encoding="utf-8"))
    stress = json.load(open(os.path.join(REPRO_DIR, "results_stress.json"), encoding="utf-8"))

    print("1/6 fig3.pdf (Theorem 1 sloppy valley)", flush=True)
    make_fig3_sloppy_contour(d39, d39_long)
    print("2/6 fig6.pdf (IEEE 39 OED spatial map)", flush=True)
    make_fig6_oed_grid(d39, fc)
    print("3/6 fig7.pdf (Conformal waveform tubes)", flush=True)
    make_fig7_conformal_waves(d39, fc, conf)
    print("4/6 fig8.pdf (3-grid zero-shot transfer graph)", flush=True)
    make_fig8_transfer_graph(conf)
    print("5/6 fig10.pdf (Topology-gate residual & spatial spike)", flush=True)
    make_fig10_drp_gate(d39, stress)
    print("6/6 fig13.pdf (GFM I_P-I_Q circle & exit locus)", flush=True)
    make_fig13_gfm_circle()
    print("ALL 6 DEEPENED SCIENTIFIC FIGURES GENERATED!", flush=True)


if __name__ == "__main__":
    main()
