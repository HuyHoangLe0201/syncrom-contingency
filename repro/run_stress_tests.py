#!/usr/bin/env python3
"""Physical realism stress-test suite on IEEE 39 (does NOT alter locked caches).

Evaluates three explicit assumption violations from Table 7 (sec:limits):
  1. Non-constant-impedance loads (ZIP and pure constant-power P) via ANDES PQ.config
  2. Near-CCT severe faults & IEEEX1 exciter ceiling saturation (VRMAX/VRMIN)
  3. Salient-pole transient reactance mismatch (X'_q = ratio * X'_d, ratio in {1.0, 1.3, 1.6})

Saves:
  repro/results_stress.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
import numpy as np

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_rom import (
    apply_mclass_pmu_filter,
    build_kron,
    build_ybus,
    coi_metrics,
    coi_ref,
    differential_topology_residual,
    eval_angle_filter_mclass,
    fit_pm_governor,
    identify_device_weak,
    identify_qaxis_quotient_map,
    kron_eval_salient,
    prep_closure_blocks,
    rollout_batch,
)
from run_synchronous_suite import make_ieee39_equilib, rollout_ieee39_event

T_DIST = 1.0
T_END = 5.05
T_GRID = np.arange(0.0, 5.001, 0.01)
SIG_OBS_MAP = 3e-3
SIG_PRIOR_LOG = 0.7
LAM_PRIOR = (SIG_OBS_MAP / SIG_PRIOR_LOG) ** 2


def _resamp(t_raw: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(T_GRID, t_raw, mat[:, i]) for i in range(mat.shape[1])]).astype(np.float64)


def _find_line_pos(ss, b1: int, b2: int) -> int:
    for pos in range(ss.Line.n):
        u1 = int(ss.Line.bus1.v[pos])
        u2 = int(ss.Line.bus2.v[pos])
        if (u1 == b1 and u2 == b2) or (u1 == b2 and u2 == b1):
            return pos
    raise KeyError(f"Line ({b1}, {b2}) not found")


def sim_ieee39_custom(
    spec: dict,
    pq_weights: tuple[float, float, float] = (1.0, 0.0, 0.0),
    xq1_ratio: float = 1.0,
) -> dict | None:
    """Run one IEEE 39 ANDES simulation with configurable ZIP fractions and xq1/xd1 ratio."""
    import andes
    andes.config_logger(stream_level=50)
    z_w, i_w, p_w = pq_weights
    try:
        ss = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=False, no_output=True)
        for k in range(ss.Toggle.n):
            ss.Toggle.u.v[k] = 0
        # Configure load model
        if z_w == 1.0 and i_w == 0.0 and p_w == 0.0:
            ss.PQ.config.pq2z = 1
            ss.PQ.config.p2z, ss.PQ.config.p2i, ss.PQ.config.p2p = 1.0, 0.0, 0.0
            ss.PQ.config.q2z, ss.PQ.config.q2i, ss.PQ.config.q2q = 1.0, 0.0, 0.0
        else:
            ss.PQ.config.pq2z = 0
            ss.PQ.config.p2z, ss.PQ.config.p2i, ss.PQ.config.p2p = float(z_w), float(i_w), float(p_w)
            ss.PQ.config.q2z, ss.PQ.config.q2i, ss.PQ.config.q2q = float(z_w), float(i_w), float(p_w)
        # Configure saliency
        if xq1_ratio != 1.0:
            ss.GENROU.xq1.v = np.asarray(ss.GENROU.xd1.v, float) * float(xq1_ratio)

        kind = spec["kind"]
        line_pos = None
        if kind == "line_trip":
            line_pos = _find_line_pos(ss, spec["b1"], spec["b2"])
            lidx = ss.Line.idx.v[line_pos]
            ss.add("Toggle", dict(model="Line", dev=lidx, t=T_DIST))
        elif kind == "bus_fault":
            ss.add("Fault", dict(bus=spec["bus_id"], tf=T_DIST, tc=T_DIST + spec["dur"], xf=spec["xf"]))

        ss.setup()
        ss.PFlow.run()
        if not ss.PFlow.converged:
            return None

        busidx = list(ss.Bus.idx.v)
        bmap = {b: i for i, b in enumerate(busidx)}
        Vm = np.array(ss.Bus.v.v, float)
        Va = np.array(ss.Bus.a.v, float)
        Pd = np.zeros(ss.Bus.n)
        Qd = np.zeros(ss.Bus.n)
        for k in range(ss.PQ.n):
            idx = bmap[ss.PQ.bus.v[k]]
            Pd[idx] += float(ss.PQ.Ppf.v[k])
            Qd[idx] += float(ss.PQ.Qpf.v[k])

        g = ss.GENROU
        gb = np.array([bmap[ss.StaticGen.get(src="bus", idx=gi, attr="v")] for gi in g.gen.v], int)
        Ypre = build_ybus(ss, bmap)
        Ypost = build_ybus(ss, bmap, drop_line_idx=line_pos if kind == "line_trip" else None)

        ss.TDS.config.tf = T_END
        ss.TDS.config.tstep = 0.005
        ss.TDS.config.criteria = 0
        ss.TDS.run()
        t_raw = np.array(ss.dae.ts.t, float)
        if len(t_raw) < 10 or t_raw[-1] < 4.99 or ss.exit_code != 0:
            return {"id": spec["id"], "status": "nonconverged"}

        delta_raw = np.array(ss.dae.ts.x[:, g.delta.a], float)
        M = np.array(g.M.v, float)
        dc = delta_raw - (delta_raw @ M / M.sum())[:, None]
        if np.max(np.abs(dc)) > np.radians(150.0):
            return {"id": spec["id"], "status": "unstable", "max_coi_deg": round(float(np.degrees(np.max(np.abs(dc)))), 2)}

        # Measure IEEEX1 exciter ceiling hit fraction on t >= 1.0 s
        exc_sat_frac = 0.0
        exc_sat_units = 0
        max_la_pu = 0.0
        if hasattr(ss, "IEEEX1") and ss.IEEEX1.n > 0:
            vout_raw = np.array(ss.dae.ts.y[:, ss.IEEEX1.vout.a], float)
            m_post = t_raw >= T_DIST
            vp = vout_raw[m_post]
            vrmax = np.asarray(ss.IEEEX1.VRMAX.v, float)
            vrmin = np.asarray(ss.IEEEX1.VRMIN.v, float)
            # Check ceiling on IEEEX1 differential regulator state LA_y (fallback to vout)
            if hasattr(ss.IEEEX1, "LA_y"):
                la_raw = np.array(ss.dae.ts.x[:, ss.IEEEX1.LA_y.a], float)[m_post]
                max_la_pu = float(np.max(la_raw))
                hits = (la_raw >= vrmax[None, :] - 0.02) | (la_raw <= vrmin[None, :] + 0.02)
            else:
                max_la_pu = float(np.max(vp))
                hits = (vp >= vrmax[None, :] - 0.02) | (vp <= vrmin[None, :] + 0.02)
            exc_sat_frac = float(np.mean(hits))
            exc_sat_units = int(np.sum(np.any(hits, axis=0)))

        delta = _resamp(t_raw, delta_raw)
        dc_g = coi_ref(delta[100:], M)
        true_p2p_deg = float(np.degrees(np.max(np.max(dc_g, axis=0) - np.min(dc_g, axis=0))))

        return {
            "id": spec["id"],
            "status": "ok",
            "kind": kind,
            "t": T_GRID.copy(),
            "t_trip": T_DIST,
            "delta": delta,
            "omega": _resamp(t_raw, np.array(ss.dae.ts.x[:, g.omega.a], float) - 1.0),
            "Eq": _resamp(t_raw, np.array(ss.dae.ts.x[:, g.e1q.a], float)),
            "Ed": _resamp(t_raw, np.array(ss.dae.ts.x[:, g.e1d.a], float)),
            "Pe": _resamp(t_raw, np.array(ss.dae.ts.y[:, g.Pe.a], float)),
            "Pm": _resamp(t_raw, np.array(ss.dae.ts.y[:, g.tm.a], float)),
            "vd": _resamp(t_raw, np.array(ss.dae.ts.y[:, g.vd.a], float)),
            "vq": _resamp(t_raw, np.array(ss.dae.ts.y[:, g.vq.a], float)),
            "Id": _resamp(t_raw, np.array(ss.dae.ts.y[:, g.Id.a], float)),
            "Iq": _resamp(t_raw, np.array(ss.dae.ts.y[:, g.Iq.a], float)),
            "Vt": np.sqrt(_resamp(t_raw, np.array(ss.dae.ts.y[:, g.vd.a], float)) ** 2 +
                          _resamp(t_raw, np.array(ss.dae.ts.y[:, g.vq.a], float)) ** 2),
            "M": M,
            "D": np.array(g.D.v, float),
            "xd1": np.array(g.xd1.v, float),
            "xq1": np.array(g.xq1.v, float),
            "gb": gb,
            "Vm": Vm,
            "Va": Va,
            "Pd": Pd,
            "Qd": Qd,
            "Ypre": Ypre,
            "Ypost": Ypost,
            "fault_bus_idx": int(bmap[spec["bus_id"]]) if kind == "bus_fault" else None,
            "fault_xf": float(spec["xf"]) if kind == "bus_fault" else None,
            "fault_dur": float(spec["dur"]) if kind == "bus_fault" else None,
            "tripped_gen_pos": None,
            "n_gen": int(g.n),
            "n_bus": int(ss.Bus.n),
            "exc_sat_frac": exc_sat_frac,
            "exc_sat_units": exc_sat_units,
            "max_la_pu": max_la_pu,
            "true_p2p_deg": true_p2p_deg,
        }
    except Exception as exc:
        return {"id": spec["id"], "status": "error", "error": str(exc)[:120]}


def fit_model(train_evs: list[dict]) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    eqs = [make_ieee39_equilib(e, use_recon_eq=False) for e in train_evs]
    dev = identify_device_weak(train_evs, use_recon_eq=False)
    bl = prep_closure_blocks(train_evs, use_recon_eq=False)
    pq = identify_qaxis_quotient_map(bl, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG)
    kg, tg = fit_pm_governor(train_evs, [e["Pm0"] for e in eqs])
    # Posterior covariance P_i for gamma_post computation
    from run_forecastability_oed import jac_y_3param
    Jy = jac_y_3param(bl, pq, Tdo_fixed=6.0)
    P_post = [(SIG_OBS_MAP ** 2) * np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy]
    return dev, pq, kg, tg, P_post


def eval_with_gamma(ev: dict, dev: dict, pq: np.ndarray, kg: np.ndarray, tg: np.ndarray,
                    P_post: list[np.ndarray]) -> dict:
    eq = make_ieee39_equilib(ev, use_recon_eq=False)
    rt, rd = rollout_ieee39_event(ev, eq, dev, pq, kg, tg, mode="2state", dt=3e-3)
    n = ev["n_gen"]
    dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n)])
    m = coi_metrics(rd, dt_t, ev["M"])
    # Exact gamma_post via rollout_batch FD
    h = 2e-3
    Pb = np.tile(pq[None], (n * 6, 1, 1))
    for i in range(n):
        lx = np.log([pq[i, 1] / 6.0, pq[i, 2] / 6.0, pq[i, 3]])
        for j in range(3):
            lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
            ep, em = np.exp(lp), np.exp(lm)
            Pb[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
            Pb[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
    fd_dur = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
    _, rd_b = rollout_batch(
        eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
        eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
        1.0 / ev["M"], dev["b"], dev["Cd"], kg, tg,
        mode="2state", P_batch=Pb, H=4.0, dt=3e-3, save_every=10, t0=1.0,
        Yred_fault=eq.get("Yred_fault"), Mrec_fault=eq.get("Mrec_fault"), fault_dur=fd_dur,
    )
    cb = coi_ref(rd_b, ev["M"])
    T_len = cb.shape[0]
    gp_v = 0.0
    for i in range(n):
        Ji = np.column_stack([((cb[:, i * 6 + 2 * j, :] - cb[:, i * 6 + 2 * j + 1, :]) / (2.0 * h)).ravel() for j in range(3)])
        gp_v += float(np.trace(Ji.T @ Ji @ P_post[i])) / float(T_len * n)
    gp_deg = float(np.degrees(np.sqrt(gp_v)))
    return {
        "nrmse_pct": round(float(m["nrmse_pct"]), 3),
        "peak_deg": round(float(m["max_deg"]), 3),
        "a_pred_deg": round(float(m["a_pred_deg"]), 4),
        "gamma_post_deg": round(gp_deg, 5),
        "exc_sat_pct": round(100.0 * float(ev.get("exc_sat_frac", 0.0)), 2),
        "exc_sat_units": int(ev.get("exc_sat_units", 0)),
        "max_la_pu": round(float(ev.get("max_la_pu", 0.0)), 2),
        "true_p2p_deg": round(float(ev.get("true_p2p_deg", 0.0)), 2),
    }


def eval_salient_kron(ev: dict, dev: dict, pq: np.ndarray, kg: np.ndarray, tg: np.ndarray) -> dict:
    """Evaluate one IEEE 39 event with exact salient-pole Kron coupling (dx_sal = X'_q - X'_d)."""
    i0 = int(np.argmin(np.abs(ev["t"] - 0.99)))
    dx_sal = ev["xq1"] - ev["xd1"]
    Yp, Mp = build_kron(ev["Ypre"], ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], ev["xd1"])
    Yq, Mq = build_kron(ev["Ypost"], ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], ev["xd1"])
    d0 = ev["delta"][i0]
    Eq0 = ev["Eq"][i0]
    Ed0 = ev["Ed"][i0]
    Pm0, Vt0, Id0, Iq0 = kron_eval_salient(Yp, Mp, d0, Eq0, Ed0, dx_sal)
    Yf, Mf = None, None
    fd_dur = 0.0
    if ev["kind"] == "bus_fault":
        Yff = ev["Ypost"].copy()
        fb = int(ev["fault_bus_idx"])
        Yff[fb, fb] += 1.0 / (1j * float(ev["fault_xf"]))
        Yf, Mf = build_kron(Yff, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], ev["xd1"])
        fd_dur = float(ev["fault_dur"])
    rt, rd = rollout_batch(
        Yq, Mq, d0, Eq0, Ed0, None, Pm0, Vt0, Id0, Iq0,
        1.0 / ev["M"], dev["b"], dev["Cd"], kg, tg,
        mode="2state", P_batch=pq[None], H=4.0, dt=3e-3, save_every=10, t0=1.0,
        Yred_fault=Yf, Mrec_fault=Mf, fault_dur=fd_dur, dx_sal=dx_sal,
    )
    dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(ev["n_gen"])])
    m = coi_metrics(rd[:, 0, :], dt_t, ev["M"])
    return {
        "nrmse_pct": round(float(m["nrmse_pct"]), 3),
        "peak_deg": round(float(m["max_deg"]), 3),
        "a_pred_deg": round(float(m["a_pred_deg"]), 4),
    }


def main() -> None:
    t0 = time.time()
    train_specs = [
        {"id": "L_16_17", "kind": "line_trip", "b1": 16, "b2": 17},
        {"id": "L_26_29", "kind": "line_trip", "b1": 26, "b2": 29},
    ]
    test_zip_specs = [
        {"id": "L_3_4", "kind": "line_trip", "b1": 3, "b2": 4},
        {"id": "L_14_15", "kind": "line_trip", "b1": 14, "b2": 15},
        {"id": "L_1_2", "kind": "line_trip", "b1": 1, "b2": 2},
        {"id": "L_6_7", "kind": "line_trip", "b1": 6, "b2": 7},
        {"id": "F_4", "kind": "bus_fault", "bus_id": 4, "xf": 0.08, "dur": 0.08},
        {"id": "F_14", "kind": "bus_fault", "bus_id": 14, "xf": 0.08, "dur": 0.08},
        {"id": "F_16", "kind": "bus_fault", "bus_id": 16, "xf": 0.08, "dur": 0.08},
        {"id": "F_26", "kind": "bus_fault", "bus_id": 26, "xf": 0.08, "dur": 0.08},
    ]
    test_sal_specs = test_zip_specs[:4] + [test_zip_specs[4], test_zip_specs[6]]  # 4 lines + 2 faults

    # Load source conformal quantile q90 for gamma_post from locked results_conformal.json
    conf_j = json.load(open(os.path.join(SCRIPT_DIR, "results_conformal.json")))
    q_gp_src = float(conf_j["npcc_conformal"]["zero_shot_transfer"]["methods"]["gpost_unweighted"]["q_90_src"])

    # Baseline Z model
    print("=== Fitting baseline Z (1,0,0) model ===", flush=True)
    tr_z = [sim_ieee39_custom(s, (1.0, 0.0, 0.0), 1.0) for s in train_specs]
    assert all(e is not None and e["status"] == "ok" for e in tr_z)
    base_dev, base_pq, base_kg, base_tg, base_P = fit_model(tr_z)

    # ---- STRESS 1: ZIP & Constant-Power Loads ----
    print("\n=== Stress 1: ZIP & Constant-Power Loads ===", flush=True)
    zip_out = {"q90_gpost_src": q_gp_src, "models": {}}
    for lbl, weights in [
        ("Z_100", (1.0, 0.0, 0.0)),
        ("ZIP_34_33_33", (0.34, 0.33, 0.33)),
        ("P_100", (0.0, 0.0, 1.0)),
    ]:
        tr_evs = tr_z if lbl == "Z_100" else [sim_ieee39_custom(s, weights, 1.0) for s in train_specs]
        te_evs = [sim_ieee39_custom(s, weights, 1.0) for s in test_zip_specs]
        ok_te = [e for e in te_evs if e is not None and e.get("status") == "ok"]
        retrained = None
        if all(e is not None and e.get("status") == "ok" for e in tr_evs):
            retrained = fit_model(tr_evs)
        rows_unret = [eval_with_gamma(e, base_dev, base_pq, base_kg, base_tg, base_P) for e in ok_te]
        rows_ret = [eval_with_gamma(e, *retrained) for e in ok_te] if retrained is not None else []
        cov_unret = float(np.mean([r["peak_deg"] <= q_gp_src * r["gamma_post_deg"] for r in rows_unret]) * 100.0) if rows_unret else 0.0
        cov_ret = float(np.mean([r["peak_deg"] <= q_gp_src * r["gamma_post_deg"] for r in rows_ret]) * 100.0) if rows_ret else 0.0
        zip_out["models"][lbl] = {
            "weights_zip": list(weights),
            "n_ok": len(ok_te),
            "n_total": len(test_zip_specs),
            "unretrained": {
                "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in rows_unret])), 3) if rows_unret else None,
                "mean_peak_deg": round(float(np.mean([r["peak_deg"] for r in rows_unret])), 3) if rows_unret else None,
                "max_peak_deg": round(float(np.max([r["peak_deg"] for r in rows_unret])), 3) if rows_unret else None,
                "gpost_cov_pct": round(cov_unret, 1),
            },
            "retrained": {
                "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in rows_ret])), 3) if rows_ret else None,
                "mean_peak_deg": round(float(np.mean([r["peak_deg"] for r in rows_ret])), 3) if rows_ret else None,
                "max_peak_deg": round(float(np.max([r["peak_deg"] for r in rows_ret])), 3) if rows_ret else None,
                "gpost_cov_pct": round(cov_ret, 1),
            },
            "events": [{ "id": e["id"], "unret": ru, "ret": rr } for e, ru, rr in zip(ok_te, rows_unret, rows_ret)],
        }
        print(f"  {lbl:<14} ({len(ok_te)}/{len(test_zip_specs)} ok): "
              f"unret={zip_out['models'][lbl]['unretrained']} | ret={zip_out['models'][lbl]['retrained']}", flush=True)

    # ---- STRESS 2: Near-CCT Severe Faults & Exciter Saturation ----
    print("\n=== Stress 2: Near-CCT Severe Faults & Exciter Ceiling Saturation ===", flush=True)
    cct_rows = []
    for bus_id in (4, 16, 26):
        for dur in (0.06, 0.10, 0.14, 0.18, 0.22):
            spec = {"id": f"F_{bus_id}_d{int(round(dur*1000))}", "kind": "bus_fault", "bus_id": bus_id, "xf": 0.05, "dur": dur}
            ev = sim_ieee39_custom(spec, (1.0, 0.0, 0.0), 1.0)
            if ev is None or ev.get("status") != "ok":
                row = {"id": spec["id"], "bus_id": bus_id, "dur_s": dur, "status": (ev.get("status") if ev else "none")}
            else:
                ev_m = eval_with_gamma(ev, base_dev, base_pq, base_kg, base_tg, base_P)
                row = {"id": spec["id"], "bus_id": bus_id, "dur_s": dur, "status": "ok", **ev_m}
                row["covered_by_src_gpost"] = bool(ev_m["peak_deg"] <= q_gp_src * ev_m["gamma_post_deg"])
            cct_rows.append(row)
            print(f"  {row}", flush=True)

    # Summary by duration
    cct_by_dur = {}
    for dur in (0.06, 0.10, 0.14, 0.18, 0.22):
        sub = [r for r in cct_rows if r["dur_s"] == dur and r["status"] == "ok"]
        if sub:
            cct_by_dur[str(dur)] = {
                "n_stable": len(sub),
                "mean_p2p_deg": round(float(np.mean([r["true_p2p_deg"] for r in sub])), 2),
                "mean_exc_sat_pct": round(float(np.mean([r["exc_sat_pct"] for r in sub])), 2),
                "max_exc_sat_pct": round(float(np.max([r["exc_sat_pct"] for r in sub])), 2),
                "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in sub])), 3),
                "mean_peak_deg": round(float(np.mean([r["peak_deg"] for r in sub])), 3),
                "mean_gamma_post_deg": round(float(np.mean([r["gamma_post_deg"] for r in sub])), 5),
                "cov_pct": round(100.0 * float(np.mean([r["covered_by_src_gpost"] for r in sub])), 1),
            }

    # ---- STRESS 3: Salient-Pole Mismatch X'_q != X'_d ----
    print("\n=== Stress 3: Salient-Pole Mismatch X'_q = ratio * X'_d ===", flush=True)
    sal_out = {}
    for ratio in (1.0, 1.3, 1.6):
        tr_evs = tr_z if ratio == 1.0 else [sim_ieee39_custom(s, (1.0, 0.0, 0.0), ratio) for s in train_specs]
        te_evs = [sim_ieee39_custom(s, (1.0, 0.0, 0.0), ratio) for s in test_sal_specs]
        ok_te = [e for e in te_evs if e is not None and e.get("status") == "ok"]
        retrained = fit_model(tr_evs) if all(e is not None and e.get("status") == "ok" for e in tr_evs) else None
        rows_u = [eval_with_gamma(e, base_dev, base_pq, base_kg, base_tg, base_P) for e in ok_te]
        rows_r = [eval_with_gamma(e, *retrained) for e in ok_te] if retrained is not None else []
        rows_sal = [eval_salient_kron(e, *retrained[:4]) for e in ok_te] if retrained is not None else []
        sal_out[f"ratio_{ratio:.1f}"] = {
            "ratio": ratio,
            "n_ok": len(ok_te),
            "n_total": len(test_sal_specs),
            "unretrained": {
                "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in rows_u])), 3) if rows_u else None,
                "mean_peak_deg": round(float(np.mean([r["peak_deg"] for r in rows_u])), 3) if rows_u else None,
                "max_peak_deg": round(float(np.max([r["peak_deg"] for r in rows_u])), 3) if rows_u else None,
            },
            "retrained": {
                "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in rows_r])), 3) if rows_r else None,
                "mean_peak_deg": round(float(np.mean([r["peak_deg"] for r in rows_r])), 3) if rows_r else None,
                "max_peak_deg": round(float(np.max([r["peak_deg"] for r in rows_r])), 3) if rows_r else None,
            },
            "salient_kron": {
                "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in rows_sal])), 3) if rows_sal else None,
                "mean_peak_deg": round(float(np.mean([r["peak_deg"] for r in rows_sal])), 3) if rows_sal else None,
                "max_peak_deg": round(float(np.max([r["peak_deg"] for r in rows_sal])), 3) if rows_sal else None,
            },
        }
        print(f"  ratio={ratio:.1f} ({len(ok_te)}/{len(test_sal_specs)} ok): "
              f"unret={sal_out[f'ratio_{ratio:.1f}']['unretrained']} | ret={sal_out[f'ratio_{ratio:.1f}']['retrained']} | "
              f"salient_kron={sal_out[f'ratio_{ratio:.1f}']['salient_kron']}", flush=True)

    # ---- STRESS 2b: Bolted Faults (xf=0.005) & Real IEEEX1 Ceiling Saturation / CCT ----
    print("\n=== Stress 2b: Bolted Faults (xf=0.005) & Real IEEEX1 Saturation / CCT ===", flush=True)
    bolted_rows = []
    for bus_id in (4, 16):
        for dur in (0.06, 0.10, 0.14, 0.18, 0.20, 0.24):
            spec = {"id": f"FB_{bus_id}_d{int(round(dur*1000))}", "kind": "bus_fault", "bus_id": bus_id, "xf": 0.005, "dur": dur}
            ev = sim_ieee39_custom(spec, (1.0, 0.0, 0.0), 1.0)
            if ev is None or ev.get("status") != "ok":
                row = {"id": spec["id"], "bus_id": bus_id, "dur_s": dur, "status": (ev.get("status") if ev else "none")}
                if ev and "max_coi_deg" in ev:
                    row["max_coi_deg"] = ev["max_coi_deg"]
            else:
                ev_m = eval_with_gamma(ev, base_dev, base_pq, base_kg, base_tg, base_P)
                row = {"id": spec["id"], "bus_id": bus_id, "dur_s": dur, "status": "ok", **ev_m}
                row["covered_by_src_gpost"] = bool(ev_m["peak_deg"] <= q_gp_src * ev_m["gamma_post_deg"])
            bolted_rows.append(row)
            print(f"  {row}", flush=True)
    bolted_ok = [r for r in bolted_rows if r["status"] == "ok"]
    bolted_summary = {
        "n_stable": len(bolted_ok),
        "n_total": len(bolted_rows),
        "n_with_sat": sum(1 for r in bolted_ok if r["exc_sat_units"] > 0),
        "max_sat_units": max((r["exc_sat_units"] for r in bolted_ok), default=0),
        "max_sat_pct": max((r["exc_sat_pct"] for r in bolted_ok), default=0.0),
        "max_la_pu": max((r["max_la_pu"] for r in bolted_ok), default=0.0),
        "max_p2p_deg": max((r["true_p2p_deg"] for r in bolted_ok), default=0.0),
        "nrmse_min_pct": min((r["nrmse_pct"] for r in bolted_ok), default=0.0),
        "nrmse_max_pct": max((r["nrmse_pct"] for r in bolted_ok), default=0.0),
        "mean_nrmse_pct": round(float(np.mean([r["nrmse_pct"] for r in bolted_ok])), 3) if bolted_ok else 0.0,
        "cov_pct": round(100.0 * float(np.mean([r["covered_by_src_gpost"] for r in bolted_ok])), 1) if bolted_ok else 0.0,
        "sat_only_cov_pct": round(100.0 * float(np.mean([r["covered_by_src_gpost"] for r in bolted_ok if r["exc_sat_units"] > 0])), 1)
                            if any(r["exc_sat_units"] > 0 for r in bolted_ok) else None,
        "unstable_ids": [r["id"] for r in bolted_rows if r["status"] != "ok"],
    }
    print(f"  Bolted summary: {bolted_summary}", flush=True)

    # ---- STRESS 4: Known-Network Prior Perturbations (X'_d, Y_bus, Misreported Line) ----
    print("\n=== Stress 4: Known-Network Prior Perturbations (X'_d, Y_bus, Misreported Line) ===", flush=True)
    d39 = pickle.load(open(os.path.join(SCRIPT_DIR, "cache_ieee39.pkl"), "rb"))
    ev39_map = {e["id"]: e for e in d39["events"]}
    tr_p_base = [ev39_map[s["id"]] for s in train_specs]
    te_p_ids = ["L_3_4", "L_14_15", "L_1_2", "L_6_7"] + [e["id"] for e in d39["events"] if e["kind"] == "bus_fault"][::18][:4]
    te_p_base = [ev39_map[k] for k in te_p_ids]
    n39 = tr_p_base[0]["n_gen"]
    nb39 = tr_p_base[0]["Ypre"].shape[0]

    def _run_prior_perturb(xd1_std: float = 0.0, ybus_std: float = 0.0, wrong_line: tuple[int, int] | None = None, seed: int = 0) -> dict:
        rng = np.random.default_rng(seed)
        xd_mult = 1.0 + rng.normal(0.0, xd1_std, n39) if xd1_std > 0 else np.ones(n39)
        if ybus_std > 0:
            Mn = rng.normal(0.0, ybus_std, (nb39, nb39))
            Mn = 0.5 * (Mn + Mn.T)
        else:
            Mn = None

        def _pert_y(Y):
            if Mn is None:
                return Y
            Yp = Y.copy()
            off = Yp.copy()
            np.fill_diagonal(off, 0.0)
            dOff = off * Mn
            Yp += dOff
            for ii in range(nb39):
                Yp[ii, ii] -= np.sum(dOff[ii, :])
            return Yp

        tr_p = []
        for e in tr_p_base:
            ep = dict(e)
            ep["xd1"] = e["xd1"] * xd_mult
            tr_p.append(ep)
        dev_p = identify_device_weak(tr_p, use_recon_eq=True)
        bl_p = prep_closure_blocks(tr_p, use_recon_eq=True)
        pq_p = identify_qaxis_quotient_map(bl_p, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG, maxiter=60)
        eqs_tr_p = [make_ieee39_equilib(ep, use_recon_eq=True) for ep in tr_p]
        kg_p, tg_p = fit_pm_governor(tr_p, [q["Pm0"] for q in eqs_tr_p])
        from run_forecastability_oed import jac_y_3param
        Jy_p = jac_y_3param(bl_p, pq_p, Tdo_fixed=6.0)
        P_p = [(SIG_OBS_MAP ** 2) * np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy_p]

        # Optional misreported line status (drop line wrong_line from Ypost during rollout only)
        wrong_y_drop = None
        if wrong_line is not None:
            import andes
            andes.config_logger(stream_level=50)
            ss_tmp = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=True, no_output=True)
            bmap_t = {b: i for i, b in enumerate(list(ss_tmp.Bus.idx.v))}
            wrong_pos = _find_line_pos(ss_tmp, wrong_line[0], wrong_line[1])
            wrong_y_drop = build_ybus(ss_tmp, bmap_t, drop_line_idx=wrong_pos)

        nrmses, peaks, covs = [], [], []
        for e in te_p_base:
            ep = dict(e)
            ep["xd1"] = e["xd1"] * xd_mult
            if wrong_y_drop is not None and e["kind"] == "bus_fault":
                ep["Ypost"] = wrong_y_drop.copy()
            elif wrong_y_drop is not None and e["kind"] == "line_trip":
                # Also drop wrong line on top of tripped line by subtracting its delta from e["Ypost"]
                ep["Ypost"] = e["Ypost"] + (wrong_y_drop - e["Ypre"])
            else:
                ep["Ypre"] = _pert_y(e["Ypre"])
                ep["Ypost"] = _pert_y(e["Ypost"])
            ev_m = eval_with_gamma(ep, dev_p, pq_p, kg_p, tg_p, P_p)
            nrmses.append(ev_m["nrmse_pct"])
            peaks.append(ev_m["peak_deg"])
            covs.append(float(ev_m["peak_deg"] <= q_gp_src * ev_m["gamma_post_deg"]))
        return {
            "mean_nrmse_pct": float(np.mean(nrmses)),
            "mean_peak_deg": float(np.mean(peaks)),
            "max_peak_deg": float(np.max(peaks)),
            "cov_pct": 100.0 * float(np.mean(covs)),
        }

    prior_out = {"n_events": len(te_p_base), "test_ids": te_p_ids, "n_seeds": 3, "cases": {}}
    base_pr = _run_prior_perturb(0.0, 0.0, None, 0)
    prior_out["cases"]["baseline_0pct"] = {k: round(v, 3) for k, v in base_pr.items()}
    print(f"  baseline_0pct : {prior_out['cases']['baseline_0pct']}", flush=True)
    for lbl, xs, ys in [
        ("xd1_5pct", 0.05, 0.0), ("xd1_10pct", 0.10, 0.0), ("xd1_20pct", 0.20, 0.0),
        ("ybus_5pct", 0.0, 0.05), ("ybus_10pct", 0.0, 0.10), ("ybus_20pct", 0.0, 0.20),
    ]:
        runs = [_run_prior_perturb(xs, ys, None, seed=100 + k) for k in range(3)]
        prior_out["cases"][lbl] = {
            "mean_nrmse_pct": round(float(np.mean([r["mean_nrmse_pct"] for r in runs])), 3),
            "mean_peak_deg": round(float(np.mean([r["mean_peak_deg"] for r in runs])), 3),
            "max_peak_deg": round(float(np.max([r["max_peak_deg"] for r in runs])), 3),
            "cov_pct": round(float(np.mean([r["cov_pct"] for r in runs])), 1),
        }
        print(f"  {lbl:<14}: {prior_out['cases'][lbl]}", flush=True)
    wl_res = _run_prior_perturb(0.0, 0.0, (15, 16), seed=0)
    prior_out["cases"]["wrong_line_15_16"] = {k: round(v, 3) for k, v in wl_res.items()}
    print(f"  wrong_15_16   : {prior_out['cases']['wrong_line_15_16']}", flush=True)

    # ---- STRESS 4b: Sub-Millisecond Differential Topology-Consistency Gate ----
    print("\n=== Stress 4b: Differential Post-Fault Topology-Consistency Gate ===", flush=True)
    from sklearn.metrics import roc_auc_score
    import andes
    andes.config_logger(stream_level=50)
    ss_gate = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=True, no_output=True)
    bmap_g = {b: i for i, b in enumerate(list(ss_gate.Bus.idx.v))}
    pos1516 = _find_line_pos(ss_gate, 15, 16)
    Y_drop1516 = build_ybus(ss_gate, bmap_g, drop_line_idx=pos1516)
    line39 = [e for e in d39["events"] if e["kind"] == "line_trip"]

    def _pert_y_sym(Y, std, rng_obj):
        if std <= 0.0:
            return Y
        M = rng_obj.normal(0.0, std, (nb39, nb39))
        M = 0.5 * (M + M.T)
        Yp = Y.copy()
        off = Yp.copy()
        np.fill_diagonal(off, 0.0)
        dOff = off * M
        Yp += dOff
        for ii in range(nb39):
            Yp[ii, ii] -= np.sum(dOff[ii, :])
        return Yp

    cats = {k: [] for k in ("nom_1e-3", "xd_10pct", "ybus_10pct", "ybus_20pct", "missed_trip", "wrong_15_16")}
    lat_ms = []
    for idx, ev in enumerate(line39):
        xm = 1.0 + np.random.default_rng(100 + idx).normal(0.0, 0.10, ev["n_gen"])
        dY10 = _pert_y_sym(ev["Ypre"], 0.10, np.random.default_rng(200 + idx)) - ev["Ypre"]
        dY20 = _pert_y_sym(ev["Ypre"], 0.20, np.random.default_rng(300 + idx)) - ev["Ypre"]
        for cname, Yp_a, Yq_a, xa in [
            ("nom_1e-3", ev["Ypre"], ev["Ypost"], ev["xd1"]),
            ("xd_10pct", ev["Ypre"], ev["Ypost"], ev["xd1"] * xm),
            ("ybus_10pct", ev["Ypre"] + dY10, ev["Ypost"] + dY10, ev["xd1"]),
            ("ybus_20pct", ev["Ypre"] + dY20, ev["Ypost"] + dY20, ev["xd1"]),
            ("missed_trip", ev["Ypre"], ev["Ypre"], ev["xd1"]),
            ("wrong_15_16", ev["Ypre"], ev["Ypost"] + (Y_drop1516 - ev["Ypre"]), ev["xd1"]),
        ]:
            mp, np2, mv, ms = differential_topology_residual(ev, Yp_a, Yq_a, xa, sigma_v=1e-3, seed=500 + idx)
            cats[cname].append((mp, np2, mv))
            lat_ms.append(ms)

    neg_pooled = np.concatenate([np.asarray(cats[k])[:, 1] for k in ("nom_1e-3", "xd_10pct", "ybus_10pct")])
    neg_nom_xd = np.concatenate([np.asarray(cats[k])[:, 1] for k in ("nom_1e-3", "xd_10pct")])
    pos_miss = np.asarray(cats["missed_trip"])[:, 1]
    pos_1516 = np.asarray(cats["wrong_15_16"])[:, 1]
    thr_5 = float(np.percentile(neg_pooled, 95))
    thr_1 = float(np.percentile(neg_pooled, 99))
    thr_nom_99 = float(np.percentile(neg_nom_xd, 99))

    # Test gate directly on the 8 Stress-4 wrong_line_15_16 test events (line trips at i=101, bus faults post-clearing)
    s4_flagged_p95, s4_flagged_nom99 = 0, 0
    s4_stats = []
    for idx, ev in enumerate(te_p_base):
        if ev["kind"] == "bus_fault":
            Yq_w = Y_drop1516.copy()
            i_post = int(np.argmin(np.abs(ev["t"] - (1.0 + float(ev["fault_dur"]) + 0.02))))
        else:
            Yq_w = ev["Ypost"] + (Y_drop1516 - ev["Ypre"])
            i_post = 101
        _, l2_w, _, _ = differential_topology_residual(ev, ev["Ypre"], Yq_w, ev["xd1"], sigma_v=1e-3, seed=800 + idx, i_pre=99, i_post=i_post)
        s4_stats.append(round(l2_w, 4))
        if l2_w > thr_5:
            s4_flagged_p95 += 1
        if l2_w > thr_nom_99:
            s4_flagged_nom99 += 1

    topo_gate_out = {
        "n_line_trips": len(line39),
        "median_latency_ms": round(float(np.median(lat_ms)), 3),
        "stats_by_case": {
            cn_: {
                "max_ddPe_med": round(float(np.median(np.asarray(arr)[:, 0])), 4),
                "l2_ddPe_med": round(float(np.median(np.asarray(arr)[:, 1])), 4),
                "l2_ddPe_p10": round(float(np.percentile(np.asarray(arr)[:, 1], 10)), 4),
                "l2_ddPe_p90": round(float(np.percentile(np.asarray(arr)[:, 1], 90)), 4),
            }
            for cn_, arr in cats.items()
        },
        "thr_pooled_p95": round(thr_5, 4),
        "thr_pooled_p99": round(thr_1, 4),
        "thr_nom_xd_p99": round(thr_nom_99, 4),
        "auroc_vs_pooled_10pct": {
            "missed_trip": round(float(roc_auc_score(np.concatenate([np.zeros(len(neg_pooled)), np.ones(len(pos_miss))]), np.concatenate([neg_pooled, pos_miss]))), 4),
            "wrong_15_16": round(float(roc_auc_score(np.concatenate([np.zeros(len(neg_pooled)), np.ones(len(pos_1516))]), np.concatenate([neg_pooled, pos_1516]))), 4),
        },
        "auroc_vs_nom_xd": {
            "missed_trip": round(float(roc_auc_score(np.concatenate([np.zeros(len(neg_nom_xd)), np.ones(len(pos_miss))]), np.concatenate([neg_nom_xd, pos_miss]))), 4),
            "wrong_15_16": round(float(roc_auc_score(np.concatenate([np.zeros(len(neg_nom_xd)), np.ones(len(pos_1516))]), np.concatenate([neg_nom_xd, pos_1516]))), 4),
        },
        "tpr_at_5pct_fpr_pooled": {
            "missed_trip_pct": round(100.0 * float(np.mean(pos_miss > thr_5)), 1),
            "wrong_15_16_pct": round(100.0 * float(np.mean(pos_1516 > thr_5)), 1),
        },
        "tpr_at_1pct_fpr_pooled": {
            "missed_trip_pct": round(100.0 * float(np.mean(pos_miss > thr_1)), 1),
            "wrong_15_16_pct": round(100.0 * float(np.mean(pos_1516 > thr_1)), 1),
        },
        "stress4_8events_wrong_15_16": {
            "l2_ddPe": s4_stats,
            "flagged_at_pooled_p95": f"{s4_flagged_p95}/{len(te_p_base)}",
            "flagged_at_nom_xd_p99": f"{s4_flagged_nom99}/{len(te_p_base)}",
        },
    }
    print(f"  Gate latency={topo_gate_out['median_latency_ms']} ms | AUROC(pooled)={topo_gate_out['auroc_vs_pooled_10pct']} | "
          f"AUROC(nom+Xd)={topo_gate_out['auroc_vs_nom_xd']} | Stress4={topo_gate_out['stress4_8events_wrong_15_16']}", flush=True)

    # ---- STRESS 5: IEEE C37.118.1a M-Class Dynamic Phasor Filter ----
    print("\n=== Stress 5: IEEE C37.118.1a M-Class Dynamic Phasor Filter (60 fps, fc=8.19 Hz) ===", flush=True)
    te39_lines = [e for e in d39["events"] if e["kind"] == "line_trip" and e["id"] not in {s["id"] for s in train_specs}]
    eq39_all = {e["id"]: make_ieee39_equilib(e, use_recon_eq=False) for e in d39["events"]}
    kg39_mc, tg39_mc = fit_pm_governor(tr_p_base, [eq39_all[e["id"]]["Pm0"] for e in tr_p_base])
    mclass_id = {}
    for align in (True, False):
        seed_nrms, seed_meds, seed_pks = [], [], []
        for sd in range(5):
            tr_mc = [apply_mclass_pmu_filter(e, sigma_v=1e-3, align_timestamp=align, seed=100 * sd + k) for k, e in enumerate(tr_p_base)]
            dv_mc = identify_device_weak(tr_mc, use_recon_eq=True)
            pq_mc = identify_qaxis_quotient_map(prep_closure_blocks(tr_mc, True), 6.0, SIG_OBS_MAP, SIG_PRIOR_LOG)
            nrms_s, pks_s = [], []
            for ev in te39_lines:
                rt, rd = rollout_ieee39_event(ev, eq39_all[ev["id"]], dv_mc, pq_mc, kg39_mc, tg39_mc, mode="2state", dt=3e-3)
                dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(ev["n_gen"])])
                mt = coi_metrics(rd, dt_t, ev["M"])
                nrms_s.append(mt["nrmse_pct"])
                pks_s.append(mt["max_deg"])
            seed_nrms.append(float(np.mean(nrms_s)))
            seed_meds.append(float(np.median(nrms_s)))
            seed_pks.append(float(np.max(pks_s)))
        lbl = "timestamp_aligned" if align else "unaligned_80ms_lag"
        mclass_id[lbl] = {
            "n_seeds": 5, "n_test_lines": len(te39_lines),
            "mean_nrmse_pct": round(float(np.mean(seed_nrms)), 3),
            "std_nrmse_pct": round(float(np.std(seed_nrms)), 3),
            "median_nrmse_pct": round(float(np.mean(seed_meds)), 3),
            "max_peak_deg": round(float(np.mean(seed_pks)), 2),
        }
        print(f"  ID {lbl:<20}: {mclass_id[lbl]}", flush=True)

    mclass_ang = {}
    for eid in ("L_3_4", "F_10_xf10_d60"):
        ev_a = ev39_map[eid]
        mclass_ang[eid] = {}
        for align in (True, False):
            rs = [eval_angle_filter_mclass(ev_a, sigma_v=1e-3, align_timestamp=align, seed=200 + s) for s in range(5)]
            lbl = "timestamp_aligned" if align else "unaligned_80ms_lag"
            mclass_ang[eid][lbl] = {
                "rms_deg": round(float(np.mean([x[0] for x in rs])), 3),
                "max_deg": round(float(np.mean([x[1] for x in rs])), 2),
                "flux_nrmse_pct": round(float(np.mean([x[2] for x in rs])), 3),
            }
            print(f"  Angle {eid} {lbl:<18}: {mclass_ang[eid][lbl]}", flush=True)

    mclass_out = {
        "filter_spec": "17-tap Hamming FIR at 100 Hz, fc=8.19 Hz, 160 ms aperture, 80 ms delay, sigma_v=1e-3 pu",
        "identification_33_lines": mclass_id,
        "causal_angle_filter": mclass_ang,
    }

    out = {
        "stress_1_zip_loads": zip_out,
        "stress_2_near_cct_exciter_sat": {"rows": cct_rows, "by_duration": cct_by_dur},
        "stress_2b_bolted_faults_sat": {"rows": bolted_rows, "summary": bolted_summary},
        "stress_3_saliency": sal_out,
        "stress_4_prior_perturbations": prior_out,
        "stress_4b_topology_gate": topo_gate_out,
        "stress_5_mclass_pmu": mclass_out,
    }
    p_out = os.path.join(SCRIPT_DIR, "results_stress.json")
    with open(p_out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {p_out} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
