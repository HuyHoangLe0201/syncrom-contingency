#!/usr/bin/env python3
"""Third heterogeneous bulk-grid validation: WECC 179-bus (29 GENROU, ESST3A/EXST1, IEEEG1).

Tests cross-exciter, cross-governor, all-GENROU, and real-saliency (max|X'_d - X'_q| = 0.093 pu)
generalization using the EXACT global MAP hyperparameters (sigma_obs=3e-3, sigma_log_prior=0.7)
without per-grid tuning:
  1. Parallel ANDES dataset generation (36 non-radial line trips + 24 bus faults across 8 buses x 3 severities)
  2. Cross-exciter sloppy-direction alignment (Theorem 1) on ESST3A/EXST1 units
  3. Convex minimax OED k=2 vs. local pair across held-out WECC line trips and bus faults
  4. Exact-JVP Hutch++ adjoint benchmark on 179-bus WECC (29 GENROU) vs. exact batched FD
  5. Full held-out gamma_{c,post} via Exact-JVP Hutch++ (R=16) for three-grid zero-shot conformal transfer

Saves:
  repro/cache_wecc.pkl
  repro/cache_wecc_fc.npz
  repro/results_wecc.json
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_rom import (
    adjoint_hutchinson_heun,
    adjoint_hutchpp_heun,
    build_kron,
    build_ybus,
    coi_metrics,
    coi_ref,
    fit_pm_governor,
    identify_device_weak,
    identify_qaxis_quotient,
    identify_qaxis_quotient_eb,
    identify_qaxis_quotient_map,
    identify_qaxis_raw,
    jvp_heun_on_tape,
    kron_eval,
    kron_eval_salient,
    prep_closure_blocks,
    rollout_batch,
)
from run_forecastability_oed import jac_y_3param, jac_y_4param, solve_convex_minimax_oed

T_DIST = 1.0
T_END = 5.05
T_GRID = np.arange(0.0, 5.001, 0.01)
SIG_OBS_MAP = 3e-3
SIG_PRIOR_LOG = 0.7
LAM_PRIOR = (SIG_OBS_MAP / SIG_PRIOR_LOG) ** 2


def _resample_mat(t_raw: np.ndarray, mat: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(T_GRID, t_raw, mat[:, i]) for i in range(mat.shape[1])]).astype(np.float64)


def _run_wecc_job(job: dict) -> dict:
    import andes
    warnings.filterwarnings("ignore")
    andes.config_logger(stream_level=50)
    kind = job["kind"]
    try:
        ss = andes.load(andes.get_case("wecc/wecc_full.xlsx"), setup=False, no_output=True)
        for k in range(ss.Toggle.n):
            ss.Toggle.u.v[k] = 0
        if hasattr(ss, "Fault"):
            for k in range(ss.Fault.n):
                ss.Fault.u.v[k] = 0
        if kind == "line_trip":
            lidx = ss.Line.idx.v[job["line_pos"]]
            ss.add("Toggle", dict(model="Line", dev=lidx, t=T_DIST))
        elif kind == "bus_fault":
            ss.add("Fault", dict(bus=job["bus_id"], tf=T_DIST, tc=T_DIST + job["dur"], xf=job["xf"]))
        ss.setup()
        ss.PFlow.run()
        if not ss.PFlow.converged:
            return {"id": job["id"], "kind": kind, "status": "pf_nonconv"}

        busidx = list(ss.Bus.idx.v)
        bmap = {b: i for i, b in enumerate(busidx)}
        Vm = np.array(ss.Bus.v.v, float)
        Va = np.array(ss.Bus.a.v, float)
        Pd = np.zeros(ss.Bus.n)
        Qd = np.zeros(ss.Bus.n)
        for k in range(ss.PQ.n):
            ii = bmap[ss.PQ.bus.v[k]]
            Pd[ii] += float(ss.PQ.Ppf.v[k])
            Qd[ii] += float(ss.PQ.Qpf.v[k])

        g = ss.GENROU
        gb = np.array([bmap[ss.StaticGen.get(src="bus", idx=gi, attr="v")] for gi in g.gen.v], int)
        g_pos = {gi: k for k, gi in enumerate(list(g.idx.v))}
        has_exciter = np.zeros(g.n, dtype=bool)
        for ex_name in ("ESST3A", "EXST1"):
            if hasattr(ss, ex_name) and getattr(ss, ex_name).n > 0:
                ex = getattr(ss, ex_name)
                for syn in ex.syn.v:
                    if syn in g_pos:
                        has_exciter[g_pos[syn]] = True

        Ypre = build_ybus(ss, bmap)
        Ypost = build_ybus(ss, bmap, drop_line_idx=job["line_pos"] if kind == "line_trip" else None)

        ss.TDS.config.tf = T_END
        ss.TDS.config.tstep = 0.005
        ss.TDS.config.criteria = 0
        ss.TDS.run()
        t_raw = np.array(ss.dae.ts.t, float)
        if len(t_raw) < 10 or t_raw[-1] < 4.99 or ss.exit_code != 0:
            return {"id": job["id"], "kind": kind, "status": "tds_nonconv"}

        delta_raw = np.array(ss.dae.ts.x[:, g.delta.a], float)
        M = np.array(g.M.v, float)
        dc = delta_raw - (delta_raw @ M / M.sum())[:, None]
        if np.max(np.abs(dc)) > np.radians(150.0):
            return {"id": job["id"], "kind": kind, "status": "unstable"}

        vd = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.vd.a], float))
        vq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.vq.a], float))
        Id = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Id.a], float))
        Iq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Iq.a], float))
        Pe = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Pe.a], float))
        Pm = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.tm.a], float))
        omega = _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.omega.a], float) - 1.0)
        delta = _resample_mat(t_raw, delta_raw)
        Eq = _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.e1q.a], float))
        Ed = _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.e1d.a], float))
        Vt = np.sqrt(vd ** 2 + vq ** 2)

        return {
            "status": "ok",
            "id": job["id"],
            "kind": kind,
            "t": T_GRID.copy(),
            "t_trip": T_DIST,
            "delta": delta,
            "omega": omega,
            "Eq": Eq,
            "Ed": Ed,
            "Pe": Pe,
            "Pm": Pm,
            "vd": vd,
            "vq": vq,
            "Id": Id,
            "Iq": Iq,
            "Vt": Vt,
            "M": M,
            "D": np.array(g.D.v, float),
            "xd1": np.array(g.xd1.v, float),
            "xq1": np.array(g.xq1.v, float),
            "Td10": np.array(g.Td10.v, float),
            "has_exciter": has_exciter,
            "gb": gb,
            "Vm": Vm,
            "Va": Va,
            "Pd": Pd,
            "Qd": Qd,
            "Ypre": Ypre,
            "Ypost": Ypost,
            "fault_bus_idx": int(bmap[job["bus_id"]]) if kind == "bus_fault" else None,
            "fault_xf": float(job["xf"]) if kind == "bus_fault" else None,
            "fault_dur": float(job["dur"]) if kind == "bus_fault" else None,
            "n_gen": int(g.n),
            "n_bus": int(ss.Bus.n),
        }
    except Exception as exc:
        return {"id": job["id"], "kind": kind, "status": "error", "error": str(exc)[:100]}


def generate_wecc_cache(cache_path: str) -> dict:
    import andes
    andes.config_logger(stream_level=50)
    ss = andes.load(andes.get_case("wecc/wecc_full.xlsx"), setup=True, no_output=True)
    b1 = list(ss.Line.bus1.v)
    b2 = list(ss.Line.bus2.v)
    deg = {}
    for u, v in zip(b1, b2):
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    cand_lines = [k for k, (u, v) in enumerate(zip(b1, b2))
                  if deg[u] >= 2 and deg[v] >= 2 and ss.Line.u.v[k] == 1]
    # Deduplicate parallel corridors so jobs are distinct
    seen_pairs = set()
    uniq_lines = []
    for k in cand_lines:
        pair = (min(int(b1[k]), int(b2[k])), max(int(b1[k]), int(b2[k])))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            uniq_lines.append((k, pair[0], pair[1]))
    pick_idx = np.linspace(0, len(uniq_lines) - 1, min(36, len(uniq_lines)), dtype=int)
    jobs = []
    for ii in pick_idx:
        k, u, v = uniq_lines[int(ii)]
        jobs.append({"id": f"L_{u}_{v}", "kind": "line_trip", "line_pos": int(k), "b1": int(u), "b2": int(v)})

    gen_buses = set(ss.StaticGen.get(src="bus", idx=gi, attr="v") for gi in ss.GENROU.gen.v)
    non_gen_buses = [int(b) for b in ss.Bus.idx.v if b not in gen_buses]
    f_idx = np.linspace(0, len(non_gen_buses) - 1, 8, dtype=int)
    sevs = [(0.05, 0.06), (0.10, 0.06), (0.08, 0.10)]
    for ii in f_idx:
        bid = non_gen_buses[int(ii)]
        for xf, dur in sevs:
            jobs.append({"id": f"F_{bid}_xf{int(xf*100)}_d{int(dur*1000)}", "kind": "bus_fault",
                         "bus_id": int(bid), "xf": float(xf), "dur": float(dur)})

    print(f"=== Generating WECC 179-bus cache ({len(jobs)} jobs, 6 workers) ===", flush=True)
    t0 = time.time()
    kept = []
    excluded = {"line_trip": {}, "bus_fault": {}}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_run_wecc_job, j): j for j in jobs}
        done = 0
        for f in as_completed(futs):
            done += 1
            res = f.result()
            st = res["status"]
            if st == "ok":
                kept.append(res)
            else:
                k = res["kind"]
                excluded[k][st] = excluded[k].get(st, 0) + 1
            if done % 15 == 0 or done == len(jobs):
                print(f"  WECC sim {done}/{len(jobs)} kept={len(kept)} [{time.time()-t0:.1f}s]", flush=True)

    kept.sort(key=lambda e: e["id"])
    # Check exciter metadata from ss
    meta = {
        "n_bus": int(ss.Bus.n),
        "n_line": int(ss.Line.n),
        "n_genrou": int(ss.GENROU.n),
        "n_esst3a": int(ss.ESST3A.n) if hasattr(ss, "ESST3A") else 0,
        "n_exst1": int(ss.EXST1.n) if hasattr(ss, "EXST1") else 0,
        "n_ieeeg1": int(ss.IEEEG1.n) if hasattr(ss, "IEEEG1") else 0,
        "n_ieeest": int(ss.IEEEST.n) if hasattr(ss, "IEEEST") else 0,
        "max_saliency_pu": round(float(np.max(np.abs(ss.GENROU.xd1.v - ss.GENROU.xq1.v))), 4),
        "med_saliency_pu": round(float(np.median(np.abs(ss.GENROU.xd1.v - ss.GENROU.xq1.v))), 4),
        "tdo_min_max_s": [round(float(np.min(ss.GENROU.Td10.v)), 2), round(float(np.max(ss.GENROU.Td10.v)), 2)],
        "n_simulated": len(jobs),
        "n_kept": len(kept),
        "n_line_kept": sum(1 for e in kept if e["kind"] == "line_trip"),
        "n_fault_kept": sum(1 for e in kept if e["kind"] == "bus_fault"),
        "n_line_simulated": sum(1 for j in jobs if j["kind"] == "line_trip"),
        "n_fault_simulated": sum(1 for j in jobs if j["kind"] == "bus_fault"),
        "excluded": excluded,
    }
    data = {"events": kept, "meta": meta}
    with open(cache_path, "wb") as fh:
        pickle.dump(data, fh)
    print(f"Saved {cache_path}: {meta}", flush=True)
    return data


def make_wecc_equilib(ev: dict, use_recon_eq: bool = True, use_salient: bool = False) -> dict:
    """Build Kron network(s) and exact equilibrium behind j*X'_d for WECC.

    When use_salient=True, reconstructs Ed0 = vd - X'_q * Iq (or uses internal e1d) and applies
    kron_eval_salient with dx_sal = X'_q - X'_d.
    """
    i0 = int(np.argmin(np.abs(ev["t"] - 0.99)))
    Yred_pre, Mrec_pre = build_kron(ev["Ypre"], ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], ev["xd1"])
    Yred_post, Mrec_post = build_kron(ev["Ypost"], ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], ev["xd1"])
    d0 = ev["delta"][i0].copy()
    dx_sal = (ev["xq1"] - ev["xd1"]) if use_salient else None
    if use_recon_eq:
        xq_use = ev["xq1"] if use_salient else ev["xd1"]
        Eq0 = ev["vq"][i0] + ev["xd1"] * ev["Id"][i0]
        Ed0 = ev["vd"][i0] - xq_use * ev["Iq"][i0]
    else:
        Eq0 = ev["Eq"][i0].copy()
        Ed0 = ev["Ed"][i0].copy()
    Pm0, Vt0, Id0, Iq0 = kron_eval_salient(Yred_pre, Mrec_pre, d0, Eq0, Ed0, dx_sal)
    Yred_fault, Mrec_fault = None, None
    if ev["kind"] == "bus_fault":
        Yf = ev["Ypost"].copy()
        fb = int(ev["fault_bus_idx"])
        Yf[fb, fb] += 1.0 / (1j * float(ev["fault_xf"]))
        Yred_fault, Mrec_fault = build_kron(Yf, ev["Vm"], ev["Va"], ev["Pd"], ev["Qd"], ev["gb"], ev["xd1"])
    return {
        "Yred_post": Yred_post, "Mrec_post": Mrec_post,
        "Yred_fault": Yred_fault, "Mrec_fault": Mrec_fault,
        "d0": d0, "Eq0": Eq0, "Ed0": Ed0, "Pm0": Pm0,
        "Vt0": Vt0, "Id0": Id0, "Iq0": Iq0,
        "dx_sal": dx_sal,
        "pre_pe_err_max": float(np.max(np.abs(Pm0 - ev["Pe"][i0]))),
        "pre_vt_err_max": float(np.max(np.abs(Vt0 - ev["Vt"][i0]))),
    }


def compute_sloppy_align_subset(blocks: list, P_raw: np.ndarray, unit_idx: np.ndarray, windows=(0.5, 1.0, 2.0, None)) -> list[dict]:
    u_sloppy = np.array([1.0, 1.0, 1.0, 0.0]) / np.sqrt(3.0)
    out = []
    for w in windows:
        sub_bl = []
        for dt, dVt, dId, dEq in blocks:
            if w is None:
                sub_bl.append((dt, dVt, dId, dEq))
            else:
                k = max(5, int(round(w / dt)))
                sub_bl.append((dt, dVt[:k], dId[:k], dEq[:k]))
        J_all = jac_y_4param(sub_bl, P_raw)
        coss, conds = [], []
        for i in unit_idx:
            _, s, Vt = np.linalg.svd(J_all[i], full_matrices=False)
            coss.append(float(abs(np.dot(Vt[-1], u_sloppy))))
            conds.append(float((s[0] / max(s[-1], 1e-30)) ** 2))
        out.append({
            "window_s": 4.0 if w is None else float(w),
            "n_units": int(len(unit_idx)),
            "cos_median": round(float(np.median(coss)), 4),
            "cos_iqr": [round(float(np.percentile(coss, 25)), 4), round(float(np.percentile(coss, 75)), 4)],
            "fim_cond_median": float(f"{np.median(conds):.2e}"),
        })
    return out


def main() -> None:
    t0 = time.time()
    cache_path = os.path.join(SCRIPT_DIR, "cache_wecc.pkl")
    if os.path.exists(cache_path):
        data = pickle.load(open(cache_path, "rb"))
        print(f"Loaded {cache_path}: {data['meta']}", flush=True)
    else:
        data = generate_wecc_cache(cache_path)

    evs = data["events"]
    meta = data["meta"]
    ev_map = {e["id"]: e for e in evs}
    n_g = evs[0]["n_gen"]
    has_ex = evs[0]["has_exciter"]
    ex_idx = np.where(has_ex)[0]

    # Check equilibrium Pe/Vt mismatch (isotropic vs salient-pole Kron)
    eq_rec = {e["id"]: make_wecc_equilib(e, use_recon_eq=True, use_salient=False) for e in evs}
    eq_int0 = make_wecc_equilib(evs[0], use_recon_eq=False, use_salient=False)
    eq_sal_rec = {e["id"]: make_wecc_equilib(e, use_recon_eq=True, use_salient=True) for e in evs}
    eq_sal_int0 = make_wecc_equilib(evs[0], use_recon_eq=False, use_salient=True)
    i0_chk = int(np.argmin(np.abs(evs[0]["t"] - 0.99)))
    ed_rec_iso_err = float(np.max(np.abs((evs[0]["vd"][i0_chk] - evs[0]["xd1"] * evs[0]["Iq"][i0_chk]) - evs[0]["Ed"][i0_chk])))
    ed_rec_sal_err = float(np.max(np.abs((evs[0]["vd"][i0_chk] - evs[0]["xq1"] * evs[0]["Iq"][i0_chk]) - evs[0]["Ed"][i0_chk])))
    pe_err_rec = max(q["pre_pe_err_max"] for q in eq_rec.values())
    pe_err_int = eq_int0["pre_pe_err_max"]
    pe_err_sal_rec = max(q["pre_pe_err_max"] for q in eq_sal_rec.values())
    pe_err_sal_int = eq_sal_int0["pre_pe_err_max"]
    print(f"Equilibrium max|Pe_kron - Pe_andes|: iso_recon={pe_err_rec:.3e} | iso_int={pe_err_int:.3e} | "
          f"sal_recon={pe_err_sal_rec:.3e} | sal_int={pe_err_sal_int:.3e} | "
          f"Ed_rec err: iso={ed_rec_iso_err:.3e}, sal={ed_rec_sal_err:.3e}", flush=True)

    # Candidate lines for WECC OED k=2 vs local pair
    line_evs = [e for e in evs if e["kind"] == "line_trip"]
    assert len(line_evs) >= 12, f"Too few WECC line trips kept: {len(line_evs)}"
    # Choose initial pair with decent swing amplitude just to compute local sensitivities for OED
    amps = [float(np.degrees(np.max(np.max(coi_ref(e["delta"][100:], e["M"]), 0) - np.min(coi_ref(e["delta"][100:], e["M"]), 0)))) for e in line_evs]
    top2_idx = np.argsort(amps)[-2:]
    init_tr = [line_evs[int(top2_idx[0])], line_evs[int(top2_idx[1])]]
    bl_init = prep_closure_blocks(init_tr, use_recon_eq=True)
    dv_init = identify_device_weak(init_tr, use_recon_eq=True)
    pq_init_raw = identify_qaxis_raw(bl_init)
    pq_init_map = identify_qaxis_quotient_map(bl_init, 6.0, SIG_OBS_MAP, SIG_PRIOR_LOG)
    kg_init, tg_init = fit_pm_governor(init_tr, [eq_rec[e["id"]]["Pm0"] for e in init_tr])

    # 1) Cross-exciter sloppy-direction alignment (Theorem 1) on WECC ESST3A/EXST1
    print("\n=== 1) WECC Cross-Exciter Sloppy Alignment (Theorem 1) ===", flush=True)
    sloppy_ex = compute_sloppy_align_subset(bl_init, pq_init_raw, ex_idx)
    sloppy_all = compute_sloppy_align_subset(bl_init, pq_init_raw, np.arange(n_g))
    print("  Exciter units (n=21):", sloppy_ex, flush=True)
    print("  All GENROU    (n=29):", sloppy_all, flush=True)

    # 2) Select OED k=2 from up to 12 candidate WECC lines (using exact global MAP)
    print("\n=== 2) WECC Convex Minimax OED k=2 Selection ===", flush=True)
    c_idx = np.linspace(0, len(line_evs) - 1, min(12, len(line_evs)), dtype=int)
    cand_evs = [line_evs[int(i)] for i in c_idx]
    cand_ids = [e["id"] for e in cand_evs]
    eval_pool = [e for e in evs if e["id"] not in set(cand_ids)]
    eval_sub = eval_pool[::max(1, len(eval_pool) // 16)][:16]
    H_cand = [[J.T @ J for J in jac_y_3param(prep_closure_blocks([ev], True), pq_init_map, 6.0)] for ev in cand_evs]
    h = 2e-3
    M_eval = []
    t_fd_meval0 = time.perf_counter()
    for ev in eval_sub:
        eq = eq_rec[ev["id"]]
        fd = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
        Pb = np.tile(pq_init_map[None], (n_g * 6, 1, 1))
        for i in range(n_g):
            lx = np.log([pq_init_map[i, 1] / 6.0, pq_init_map[i, 2] / 6.0, pq_init_map[i, 3]])
            for j in range(3):
                lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
                ep, em = np.exp(lp), np.exp(lm)
                Pb[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
                Pb[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
        _, rd_b = rollout_batch(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            1.0 / ev["M"], dv_init["b"], dv_init["Cd"], kg_init, tg_init,
            mode="2state", P_batch=Pb, H=4.0, dt=4e-3, save_every=10,
            Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
        )
        cb = coi_ref(rd_b, ev["M"])
        Mc = []
        for i in range(n_g):
            Ji = np.column_stack([((cb[:, i * 6 + 2 * j, :] - cb[:, i * 6 + 2 * j + 1, :]) / (2.0 * h)).ravel() for j in range(3)])
            Mc.append(Ji.T @ Ji)
        M_eval.append(Mc)
    t_fd_meval_s = time.perf_counter() - t_fd_meval0

    cert_w = solve_convex_minimax_oed(H_cand, M_eval, n_g, [2], lam_prior=LAM_PRIOR, fw_iters=300)
    oed_ids = [cand_ids[i] for i in cert_w[2]["sel_exch"]]
    local_ids = [line_evs[0]["id"], line_evs[1]["id"]]
    if sorted(local_ids) == sorted(oed_ids):
        local_ids = [line_evs[-2]["id"], line_evs[-1]["id"]]
    print(f"  WECC OED k=2={oed_ids} (gap={cert_w[2]['gap_exch_pct']}%, FD_meval={t_fd_meval_s:.2f}s) | local_pair={local_ids}", flush=True)

    # 2b) End-to-End O(1)-in-Ng Adjoint-Sketched OED (R=16) on WECC
    t_sk0 = time.perf_counter()
    M_eval_sk = []
    for ev in eval_sub:
        eq = eq_rec[ev["id"]]
        fd = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
        _, _, gx, gk, gT, _, _, _ = adjoint_hutchinson_heun(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            1.0 / ev["M"], dv_init["b"], dv_init["Cd"], kg_init, tg_init, pq_init_map, ev["M"],
            R_p=16, seed=42, H=4.0, dt=4e-3, save_every=10,
            Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
        )
        Mc_sk = []
        for i in range(n_g):
            Gi = np.stack([gx[:, i], gk[:, i], gT[:, i]], axis=-1)
            Mc_sk.append((Gi.T @ Gi) / 16.0)
        M_eval_sk.append(Mc_sk)
    t_sk_meval_s = time.perf_counter() - t_sk0
    cert_w_sk = solve_convex_minimax_oed(H_cand, M_eval_sk, n_g, [2], lam_prior=LAM_PRIOR, fw_iters=300)
    oed_sk_ids = [cand_ids[i] for i in cert_w_sk[2]["sel_exch"]]
    oed_sk_out = {
        "R_probes": 16,
        "n_eval": len(eval_sub),
        "fd_meval_s": round(t_fd_meval_s, 2),
        "sketched_meval_s": round(t_sk_meval_s, 2),
        "speedup_x": round(t_fd_meval_s / max(t_sk_meval_s, 1e-6), 2),
        "sel_fd": oed_ids,
        "sel_sketched": oed_sk_ids,
        "exact_match": bool(sorted(oed_ids) == sorted(oed_sk_ids)),
        "gap_fd_pct": cert_w[2]["gap_exch_pct"],
        "gap_sketched_pct": cert_w_sk[2]["gap_exch_pct"],
    }
    print(f"  WECC Sketched OED (R=16): {oed_sk_ids} (match={oed_sk_out['exact_match']}, gap={oed_sk_out['gap_sketched_pct']}%, "
          f"{t_sk_meval_s:.2f}s vs {t_fd_meval_s:.2f}s, {oed_sk_out['speedup_x']}x)", flush=True)

    # 3) Full WECC Held-Out Closure Study (OED k=2, exact global MAP hyperparameters)
    print("\n=== 3) WECC Held-Out Closure Study (OED k=2, Prot B recon) ===", flush=True)
    tr_evs = [ev_map[k] for k in oed_ids]
    te_evs = [e for e in evs if e["id"] not in set(oed_ids)]
    dv_w = identify_device_weak(tr_evs, use_recon_eq=True)
    bl_w = prep_closure_blocks(tr_evs, use_recon_eq=True)
    pq_raw_w = identify_qaxis_raw(bl_w)
    pq_quo_w = identify_qaxis_quotient(bl_w, Tdo_fixed=6.0)
    pq_map_w = identify_qaxis_quotient_map(bl_w, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, sigma_log_prior=SIG_PRIOR_LOG)
    pq_eb_w, eb_info_w = identify_qaxis_quotient_eb(bl_w, Tdo_fixed=6.0, sigma_obs=SIG_OBS_MAP, return_prior=True)
    kg_w, tg_w = fit_pm_governor(tr_evs, [eq_rec[e["id"]]["Pm0"] for e in tr_evs])
    Jy_w = jac_y_3param(bl_w, pq_map_w, Tdo_fixed=6.0)
    Pw_post = [(SIG_OBS_MAP ** 2) * np.linalg.inv(J.T @ J + LAM_PRIOR * np.eye(3)) for J in Jy_w]

    closure_res = {"train_ids": oed_ids, "n_test": len(te_evs), "eb_prior_info": eb_info_w, "models": {}}
    for mname, mode, pq_use in [
        ("1state", "1state", None),
        ("2state_raw", "2state", pq_raw_w),
        ("2state_quotient_unreg", "2state", pq_quo_w),
        ("2state_quotient_map", "2state", pq_map_w),
        ("2state_quotient_eb", "2state", pq_eb_w),
    ]:
        buckets = {"line_trip": [], "bus_fault": []}
        for ev in te_evs:
            eq = eq_rec[ev["id"]]
            fd = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
            rt, rb = rollout_batch(
                eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
                eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
                1.0 / ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w,
                mode=mode,
                CqR=(dv_w["Cq"] if mode == "1state" else None),
                P_batch=(pq_use[None] if pq_use is not None else None),
                H=4.0, dt=3e-3, save_every=10,
                Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
            )
            dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n_g)])
            mt = coi_metrics(rb[:, 0, :], dt_t, ev["M"])
            buckets[ev["kind"]].append((mt["nrmse_pct"], mt["max_deg"]))
        arr_all = np.asarray(buckets["line_trip"] + buckets["bus_fault"], float)
        entry = {
            "all": {
                "count": int(len(arr_all)),
                "mean_nrmse_pct": round(float(np.mean(arr_all[:, 0])), 2),
                "median_nrmse_pct": round(float(np.median(arr_all[:, 0])), 2),
                "mean_peak_deg": round(float(np.mean(arr_all[:, 1])), 2),
                "median_peak_deg": round(float(np.median(arr_all[:, 1])), 2),
                "max_peak_deg": round(float(np.max(arr_all[:, 1])), 2),
            }
        }
        for ck in ("line_trip", "bus_fault"):
            if buckets[ck]:
                ac = np.asarray(buckets[ck], float)
                entry[ck] = {
                    "count": int(len(ac)),
                    "mean_nrmse_pct": round(float(np.mean(ac[:, 0])), 2),
                    "median_nrmse_pct": round(float(np.median(ac[:, 0])), 2),
                    "max_peak_deg": round(float(np.max(ac[:, 1])), 2),
                }
        closure_res["models"][mname] = entry
        print(f"  WECC {mname:<22}: all={entry['all']['mean_nrmse_pct']:5.2f}% (med {entry['all']['median_nrmse_pct']:.2f}%, max {entry['all']['max_peak_deg']:5.2f}d)", flush=True)

    # 4) Exact-JVP Hutch++ Adjoint Benchmark on WECC 179-bus (29 GENROU)
    print("\n=== 4) WECC 179-Bus Exact-JVP Hutch++ Adjoint Benchmark ===", flush=True)
    bench_ev = next(e for e in te_evs if e["kind"] == "line_trip")
    bench_eq = eq_rec[bench_ev["id"]]
    # JVP-VJP parity check
    _, _, gx_c, gk_c, gT_c, _, _, _, (tape_c, smap_c, sidx_c) = adjoint_hutchinson_heun(
        bench_eq["Yred_post"], bench_eq["Mrec_post"], bench_eq["d0"], bench_eq["Eq0"], bench_eq["Ed0"], None,
        bench_eq["Pm0"], bench_eq["Vt0"], bench_eq["Id0"], bench_eq["Iq0"],
        1.0 / bench_ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w, pq_map_w, bench_ev["M"],
        R_p=4, seed=42, H=4.0, dt=4e-3, save_every=5, return_tape=True,
    )
    rng_z = np.random.default_rng(42)
    Z_c = rng_z.choice([-1.0, 1.0], size=(sidx_c, 4, n_g)) / np.sqrt(sidx_c * n_g)
    Z_c[0] = 0.0
    rng_u = np.random.default_rng(123)
    ua, uk, uT = rng_u.normal(size=(4, n_g)), rng_u.normal(size=(4, n_g)), rng_u.normal(size=(4, n_g))
    _, tr_c = jvp_heun_on_tape(tape_c, smap_c, sidx_c, bench_eq["Eq0"], bench_eq["Ed0"], None,
                               1.0 / bench_ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w, pq_map_w, bench_ev["M"],
                               ua, uk, uT, return_traj=True)
    lhs = np.sum(Z_c * tr_c, axis=(0, 2))
    rhs = np.sum(gx_c * ua + gk_c * uk + gT_c * uT, axis=1)
    parity_w = float(np.linalg.norm(lhs - rhs) / max(np.linalg.norm(lhs), 1e-30))

    # Exact batched FD reference on bench_ev
    Pb_w = np.tile(pq_map_w[None], (n_g * 6, 1, 1))
    for i in range(n_g):
        lx = np.log([pq_map_w[i, 1] / 6.0, pq_map_w[i, 2] / 6.0, pq_map_w[i, 3]])
        for j in range(3):
            lp = lx.copy(); lm = lx.copy(); lp[j] += h; lm[j] -= h
            ep, em = np.exp(lp), np.exp(lm)
            Pb_w[i * 6 + 2 * j, i] = [6.0, ep[0] * 6.0, ep[1] * 6.0, ep[2]]
            Pb_w[i * 6 + 2 * j + 1, i] = [6.0, em[0] * 6.0, em[1] * 6.0, em[2]]
    ts = time.perf_counter()
    _, rd_fw = rollout_batch(
        bench_eq["Yred_post"], bench_eq["Mrec_post"], bench_eq["d0"], bench_eq["Eq0"], bench_eq["Ed0"], None,
        bench_eq["Pm0"], bench_eq["Vt0"], bench_eq["Id0"], bench_eq["Iq0"],
        1.0 / bench_ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w,
        mode="2state", P_batch=Pb_w, H=4.0, dt=3e-3, save_every=10,
    )
    t_fd_w = (time.perf_counter() - ts) * 1000.0
    cb_w = coi_ref(rd_fw, bench_ev["M"])
    T_w = cb_w.shape[0]
    ev_exact = 0.0
    for i in range(n_g):
        cols = []
        for j in range(3):
            dc = (cb_w[:, i * 6 + 2 * j, :] - cb_w[:, i * 6 + 2 * j + 1, :]) / (2.0 * h)
            dc[0, :] = 0.0
            cols.append(dc.ravel())
        Ji = np.column_stack(cols)
        ev_exact += float(np.trace(Ji.T @ Ji @ Pw_post[i])) / float(T_w * n_g)
    gam_exact_w = float(np.degrees(np.sqrt(ev_exact)))

    wecc_bench = {"event_id": bench_ev["id"], "jvp_vjp_parity": float(f"{parity_w:.3e}"),
                  "exact_fd_gamma_post_deg": round(gam_exact_w, 5), "fd_ms": round(t_fd_w, 1), "probes": {}}
    for R_p in (4, 8, 16):
        ep, tp, lrp = [], [], []
        for sd in range(5):
            ts = time.perf_counter()
            vv, dg = adjoint_hutchpp_heun(
                bench_eq["Yred_post"], bench_eq["Mrec_post"], bench_eq["d0"], bench_eq["Eq0"], bench_eq["Ed0"], None,
                bench_eq["Pm0"], bench_eq["Vt0"], bench_eq["Id0"], bench_eq["Iq0"],
                1.0 / bench_ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w, pq_map_w, Pw_post, bench_ev["M"],
                R_p=R_p, seed=42 + sd, H=4.0, dt=3e-3, save_every=10,
            )
            tp.append((time.perf_counter() - ts) * 1000.0)
            ep.append(100.0 * abs(float(np.degrees(np.sqrt(max(vv, 0.0)))) - gam_exact_w) / max(gam_exact_w, 1e-12))
            lrp.append(dg["low_rank_frac"])
        tm = float(np.median(tp))
        wecc_bench["probes"][f"R_{R_p}"] = {
            "mean_rel_err_pct": round(float(np.mean(ep)), 2),
            "max_rel_err_pct": round(float(np.max(ep)), 2),
            "low_rank_frac_pct": round(float(np.mean(lrp) * 100.0), 1),
            "median_time_ms": round(tm, 1),
            "speedup_x": round(t_fd_w / max(tm, 1e-6), 2),
        }
        print(f"  WECC JVP-Hutch++ R={R_p:2d}: err={np.mean(ep):.2f}% (max {np.max(ep):.2f}%) | LR={np.mean(lrp)*100:.1f}% | {tm:.0f}ms vs {t_fd_w:.0f}ms ({t_fd_w/tm:.1f}x)", flush=True)

    # 5) Full WECC Held-Out gamma_post via Exact-JVP Hutch++ (R=16)
    print(f"\n=== 5) WECC Held-Out gamma_post (n={len(te_evs)}, JVP-Hutch++ R=16) ===", flush=True)
    rows_w = []
    for ev in te_evs:
        eq = eq_rec[ev["id"]]
        fd = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
        rt, rb = rollout_batch(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            1.0 / ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w,
            mode="2state", P_batch=pq_map_w[None], H=4.0, dt=4e-3, save_every=5,
            Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
        )
        dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n_g)])
        mt = coi_metrics(rb[:, 0, :], dt_t, ev["M"])
        vp, _ = adjoint_hutchpp_heun(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            1.0 / ev["M"], dv_w["b"], dv_w["Cd"], kg_w, tg_w, pq_map_w, Pw_post, ev["M"],
            R_p=16, seed=42, H=4.0, dt=4e-3, save_every=5,
            Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
        )
        rows_w.append({
            "id": ev["id"], "kind": ev["kind"],
            "err_clean_deg": round(mt["max_deg"], 4),
            "nrmse_clean_pct": round(mt["nrmse_pct"], 4),
            "a_pred_deg": round(mt["a_pred_deg"], 4),
            "gamma_post_deg": round(float(np.degrees(np.sqrt(max(vp, 0.0)))), 6),
        })
    arr_ew = np.array([r["err_clean_deg"] for r in rows_w])
    arr_aw = np.array([r["a_pred_deg"] for r in rows_w])
    arr_gw = np.array([r["gamma_post_deg"] for r in rows_w])
    arr_kw = np.array([r["kind"] for r in rows_w])
    beta_w = float(np.median(arr_aw) / max(np.median(arr_gw), 1e-12))
    arr_ww = np.sqrt(arr_aw ** 2 + (beta_w * arr_gw) ** 2)
    corrs_w = {
        "n_events": len(rows_w),
        "beta_pre": round(beta_w, 3),
        "med_gpost_deg": round(float(np.median(arr_gw)), 5),
        "med_Apred_deg": round(float(np.median(arr_aw)), 3),
        "all_clean": {
            "A_pred": round(float(spearmanr(arr_ew, arr_aw).statistic), 3),
            "gamma_post": round(float(spearmanr(arr_ew, arr_gw).statistic), 3),
            "composite_w": round(float(spearmanr(arr_ew, arr_ww).statistic), 3),
        },
        "by_class": {
            ck: {
                "n": int(np.sum(arr_kw == ck)),
                "A_pred": round(float(spearmanr(arr_ew[arr_kw == ck], arr_aw[arr_kw == ck]).statistic), 3),
                "gamma_post": round(float(spearmanr(arr_ew[arr_kw == ck], arr_gw[arr_kw == ck]).statistic), 3),
            }
            for ck in ("line_trip", "bus_fault") if np.sum(arr_kw == ck) >= 5
        },
    }
    print(f"  WECC corrs (iso): {corrs_w}", flush=True)

    # 6) Exact Salient-Pole Kron Closure, Adjoint Benchmark & 57-Event gamma_post (Round-4!)
    print("\n=== 6) WECC Salient-Pole Kron Closure Study (OED k=2, dx_sal = X'_q - X'_d) ===", flush=True)
    dv_ws = identify_device_weak(tr_evs, use_recon_eq=True, use_salient_ed=True)
    kg_ws, tg_ws = fit_pm_governor(tr_evs, [eq_sal_rec[e["id"]]["Pm0"] for e in tr_evs])
    closure_sal = {"train_ids": oed_ids, "n_test": len(te_evs), "models": {}}
    for mname, pq_use in [
        ("2state_raw", pq_raw_w),
        ("2state_quotient_unreg", pq_quo_w),
        ("2state_quotient_map", pq_map_w),
        ("2state_quotient_eb", pq_eb_w),
    ]:
        buckets = {"line_trip": [], "bus_fault": []}
        for ev in te_evs:
            eq = eq_sal_rec[ev["id"]]
            fd = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
            rt, rb = rollout_batch(
                eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
                eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
                1.0 / ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws,
                mode="2state", P_batch=pq_use[None], H=4.0, dt=3e-3, save_every=10,
                Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
                dx_sal=eq["dx_sal"],
            )
            dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n_g)])
            mt = coi_metrics(rb[:, 0, :], dt_t, ev["M"])
            buckets[ev["kind"]].append((mt["nrmse_pct"], mt["max_deg"]))
        arr_all = np.asarray(buckets["line_trip"] + buckets["bus_fault"], float)
        entry = {
            "all": {
                "count": int(len(arr_all)),
                "mean_nrmse_pct": round(float(np.mean(arr_all[:, 0])), 2),
                "median_nrmse_pct": round(float(np.median(arr_all[:, 0])), 2),
                "mean_peak_deg": round(float(np.mean(arr_all[:, 1])), 2),
                "median_peak_deg": round(float(np.median(arr_all[:, 1])), 2),
                "max_peak_deg": round(float(np.max(arr_all[:, 1])), 2),
            }
        }
        for ck in ("line_trip", "bus_fault"):
            if buckets[ck]:
                ac = np.asarray(buckets[ck], float)
                entry[ck] = {
                    "count": int(len(ac)),
                    "mean_nrmse_pct": round(float(np.mean(ac[:, 0])), 2),
                    "median_nrmse_pct": round(float(np.median(ac[:, 0])), 2),
                    "max_peak_deg": round(float(np.max(ac[:, 1])), 2),
                }
        closure_sal["models"][mname] = entry
        print(f"  WECC-SAL {mname:<22}: all={entry['all']['mean_nrmse_pct']:5.2f}% (med {entry['all']['median_nrmse_pct']:.2f}%, max {entry['all']['max_peak_deg']:5.2f}d)", flush=True)

    # 6b) Salient-Pole JVP-VJP Parity (line + switched fault) & Hutch++ Benchmark
    bench_flt_w = next(e for e in te_evs if e["kind"] == "bus_fault")
    sal_parity = {}
    for b_ev in (bench_ev, bench_flt_w):
        beq = eq_sal_rec[b_ev["id"]]
        fd_b = float(b_ev["fault_dur"]) if b_ev["kind"] == "bus_fault" else 0.0
        _, _, gx_s, gk_s, gT_s, _, _, _, (tp_s, sm_s, si_s) = adjoint_hutchinson_heun(
            beq["Yred_post"], beq["Mrec_post"], beq["d0"], beq["Eq0"], beq["Ed0"], None,
            beq["Pm0"], beq["Vt0"], beq["Id0"], beq["Iq0"],
            1.0 / b_ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws, pq_map_w, b_ev["M"],
            R_p=4, seed=42, H=4.0, dt=4e-3, save_every=5,
            Yred_fault=beq["Yred_fault"], Mrec_fault=beq["Mrec_fault"], fault_dur=fd_b,
            return_tape=True, dx_sal=beq["dx_sal"],
        )
        rng_z = np.random.default_rng(42)
        Z_s = rng_z.choice([-1.0, 1.0], size=(si_s, 4, n_g)) / np.sqrt(si_s * n_g)
        Z_s[0] = 0.0
        rng_u = np.random.default_rng(123)
        ua_s, uk_s, uT_s = rng_u.normal(size=(4, n_g)), rng_u.normal(size=(4, n_g)), rng_u.normal(size=(4, n_g))
        _, tr_s = jvp_heun_on_tape(
            tp_s, sm_s, si_s, beq["Eq0"], beq["Ed0"], None,
            1.0 / b_ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws, pq_map_w, b_ev["M"],
            ua_s, uk_s, uT_s, return_traj=True, dx_sal=beq["dx_sal"],
        )
        lh = np.sum(Z_s * tr_s, axis=(0, 2))
        rh = np.sum(gx_s * ua_s + gk_s * uk_s + gT_s * uT_s, axis=1)
        sal_parity[b_ev["id"]] = float(f"{np.linalg.norm(lh - rh) / max(np.linalg.norm(lh), 1e-30):.3e}")
    print(f"  Salient JVP-VJP parity: {sal_parity}", flush=True)

    # Exact salient batched FD reference on bench_ev
    beq_l = eq_sal_rec[bench_ev["id"]]
    ts = time.perf_counter()
    _, rd_fws = rollout_batch(
        beq_l["Yred_post"], beq_l["Mrec_post"], beq_l["d0"], beq_l["Eq0"], beq_l["Ed0"], None,
        beq_l["Pm0"], beq_l["Vt0"], beq_l["Id0"], beq_l["Iq0"],
        1.0 / bench_ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws,
        mode="2state", P_batch=Pb_w, H=4.0, dt=3e-3, save_every=10, dx_sal=beq_l["dx_sal"],
    )
    t_fd_ws = (time.perf_counter() - ts) * 1000.0
    cb_ws = coi_ref(rd_fws, bench_ev["M"])
    ev_exact_s = 0.0
    for i in range(n_g):
        cols = []
        for j in range(3):
            dc = (cb_ws[:, i * 6 + 2 * j, :] - cb_ws[:, i * 6 + 2 * j + 1, :]) / (2.0 * h)
            dc[0, :] = 0.0
            cols.append(dc.ravel())
        Ji = np.column_stack(cols)
        ev_exact_s += float(np.trace(Ji.T @ Ji @ Pw_post[i])) / float(cb_ws.shape[0] * n_g)
    gam_exact_ws = float(np.degrees(np.sqrt(ev_exact_s)))
    wecc_sal_bench = {
        "event_id": bench_ev["id"],
        "jvp_vjp_parity": sal_parity,
        "exact_fd_gamma_post_deg": round(gam_exact_ws, 5),
        "fd_ms": round(t_fd_ws, 1),
        "probes": {},
    }
    for R_p in (4, 8, 16):
        ep, tp, lrp = [], [], []
        for sd in range(5):
            ts = time.perf_counter()
            vv, dg = adjoint_hutchpp_heun(
                beq_l["Yred_post"], beq_l["Mrec_post"], beq_l["d0"], beq_l["Eq0"], beq_l["Ed0"], None,
                beq_l["Pm0"], beq_l["Vt0"], beq_l["Id0"], beq_l["Iq0"],
                1.0 / bench_ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws, pq_map_w, Pw_post, bench_ev["M"],
                R_p=R_p, seed=42 + sd, H=4.0, dt=3e-3, save_every=10, dx_sal=beq_l["dx_sal"],
            )
            tp.append((time.perf_counter() - ts) * 1000.0)
            ep.append(100.0 * abs(float(np.degrees(np.sqrt(max(vv, 0.0)))) - gam_exact_ws) / max(gam_exact_ws, 1e-12))
            lrp.append(dg["low_rank_frac"])
        tm = float(np.median(tp))
        wecc_sal_bench["probes"][f"R_{R_p}"] = {
            "mean_rel_err_pct": round(float(np.mean(ep)), 2),
            "max_rel_err_pct": round(float(np.max(ep)), 2),
            "low_rank_frac_pct": round(float(np.mean(lrp) * 100.0), 1),
            "median_time_ms": round(tm, 1),
            "speedup_x": round(t_fd_ws / max(tm, 1e-6), 2),
        }
        print(f"  WECC-SAL JVP-Hutch++ R={R_p:2d}: err={np.mean(ep):.2f}% (max {np.max(ep):.2f}%) | "
              f"LR={np.mean(lrp)*100:.1f}% | {tm:.0f}ms vs {t_fd_ws:.0f}ms ({t_fd_ws/tm:.1f}x)", flush=True)

    # 6c) Full 57-event WECC Salient-Pole gamma_post via Exact-JVP Hutch++ (R=16)
    print(f"\n=== 6c) WECC Salient-Pole Held-Out gamma_post (n={len(te_evs)}, JVP-Hutch++ R=16) ===", flush=True)
    rows_ws = []
    for ev in te_evs:
        eq = eq_sal_rec[ev["id"]]
        fd = float(ev["fault_dur"]) if ev["kind"] == "bus_fault" else 0.0
        rt, rb = rollout_batch(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            1.0 / ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws,
            mode="2state", P_batch=pq_map_w[None], H=4.0, dt=4e-3, save_every=5,
            Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
            dx_sal=eq["dx_sal"],
        )
        dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n_g)])
        mt = coi_metrics(rb[:, 0, :], dt_t, ev["M"])
        vp, _ = adjoint_hutchpp_heun(
            eq["Yred_post"], eq["Mrec_post"], eq["d0"], eq["Eq0"], eq["Ed0"], None,
            eq["Pm0"], eq["Vt0"], eq["Id0"], eq["Iq0"],
            1.0 / ev["M"], dv_ws["b"], dv_ws["Cd"], kg_ws, tg_ws, pq_map_w, Pw_post, ev["M"],
            R_p=16, seed=42, H=4.0, dt=4e-3, save_every=5,
            Yred_fault=eq["Yred_fault"], Mrec_fault=eq["Mrec_fault"], fault_dur=fd,
            dx_sal=eq["dx_sal"],
        )
        rows_ws.append({
            "id": ev["id"], "kind": ev["kind"],
            "err_clean_deg": round(mt["max_deg"], 4),
            "nrmse_clean_pct": round(mt["nrmse_pct"], 4),
            "a_pred_deg": round(mt["a_pred_deg"], 4),
            "gamma_post_deg": round(float(np.degrees(np.sqrt(max(vp, 0.0)))), 6),
        })
    arr_ews = np.array([r["err_clean_deg"] for r in rows_ws])
    arr_aws = np.array([r["a_pred_deg"] for r in rows_ws])
    arr_gws = np.array([r["gamma_post_deg"] for r in rows_ws])
    arr_kws = np.array([r["kind"] for r in rows_ws])
    beta_ws = float(np.median(arr_aws) / max(np.median(arr_gws), 1e-12))
    arr_wws = np.sqrt(arr_aws ** 2 + (beta_ws * arr_gws) ** 2)
    corrs_ws = {
        "n_events": len(rows_ws),
        "beta_pre": round(beta_ws, 3),
        "med_err_deg": round(float(np.median(arr_ews)), 3),
        "med_gpost_deg": round(float(np.median(arr_gws)), 5),
        "med_Apred_deg": round(float(np.median(arr_aws)), 3),
        "all_clean": {
            "A_pred": round(float(spearmanr(arr_ews, arr_aws).statistic), 3),
            "gamma_post": round(float(spearmanr(arr_ews, arr_gws).statistic), 3),
            "composite_w": round(float(spearmanr(arr_ews, arr_wws).statistic), 3),
        },
        "by_class": {
            ck: {
                "n": int(np.sum(arr_kws == ck)),
                "A_pred": round(float(spearmanr(arr_ews[arr_kws == ck], arr_aws[arr_kws == ck]).statistic), 3),
                "gamma_post": round(float(spearmanr(arr_ews[arr_kws == ck], arr_gws[arr_kws == ck]).statistic), 3),
            }
            for ck in ("line_trip", "bus_fault") if np.sum(arr_kws == ck) >= 5
        },
    }
    print(f"  WECC-SAL corrs: {corrs_ws}", flush=True)

    np.savez(
        os.path.join(SCRIPT_DIR, "cache_wecc_fc.npz"),
        ids_wecc=np.array([r["id"] for r in rows_w]),
        kinds_wecc=arr_kw,
        err_clean_wecc=arr_ew,
        a_pred_wecc=arr_aw,
        gamma_post_wecc=arr_gw,
        ids_wecc_sal=np.array([r["id"] for r in rows_ws]),
        kinds_wecc_sal=arr_kws,
        err_clean_wecc_sal=arr_ews,
        a_pred_wecc_sal=arr_aws,
        gamma_post_wecc_sal=arr_gws,
    )
    out = {
        "meta": meta,
        "equilib_pe_err_max_pu": {
            "recon_behind_xd1": pe_err_rec,
            "internal_e1q_e1d": pe_err_int,
            "salient_recon": pe_err_sal_rec,
            "salient_internal": pe_err_sal_int,
            "salient_internal_vt_err": eq_sal_int0["pre_vt_err_max"],
            "ed_recon_err_iso": ed_rec_iso_err,
            "ed_recon_err_sal": ed_rec_sal_err,
        },
        "sloppy_alignment_exciter_21": sloppy_ex,
        "sloppy_alignment_all_29": sloppy_all,
        "oed_k2_cert": cert_w[2],
        "oed_train_ids": oed_ids,
        "oed_sketched_r16": oed_sk_out,
        "closure_study_oed_k2": closure_res,
        "closure_study_oed_k2_salient": closure_sal,
        "adjoint_benchmark_wecc": wecc_bench,
        "adjoint_benchmark_wecc_salient": wecc_sal_bench,
        "correlations_wecc": corrs_w,
        "correlations_wecc_salient": corrs_ws,
        "events_table": rows_w,
        "events_table_salient": rows_ws,
    }
    p_out = os.path.join(SCRIPT_DIR, "results_wecc.json")
    with open(p_out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {p_out} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
