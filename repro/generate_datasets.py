#!/usr/bin/env python3
"""Generate cached ANDES ground-truth contingency datasets for IEEE 39 and NPCC 140.

Event classes on IEEE 39 (tf = 5.05 s, disturbance at t0 = 1.0 s):
  - line_trip: all 35 non-islanding branch outages
  - gen_trip : N-1 trips of individual GENROU units (converged stable runs kept)
  - bus_fault: 3-phase shunt faults across transmission/load buses with varied (xf, tc)

Event classes on NPCC 140 (tf = 5.05 s, disturbance at t0 = 1.0 s):
  - line_trip: canonical (1,2), (2,33), (5,6) + 37 additional non-islanding branch trips

Outputs:
  repro/cache_ieee39.pkl
  repro/cache_npcc.pkl
"""
from __future__ import annotations

import os
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_rom import build_ybus

T_DIST = 1.0
T_END = 5.05
T_EVAL_GRID = np.arange(0.0, 5.001, 0.01)  # 100 Hz uniform grid (501 pts) -> tiny cache!


def _resample_mat(t_raw: np.ndarray, mat: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    return np.column_stack([np.interp(t_grid, t_raw, mat[:, i]) for i in range(mat.shape[1])]).astype(np.float64)


def _run_ieee39_job(job: dict) -> dict | None:
    import andes
    warnings.filterwarnings("ignore")
    andes.config_logger(stream_level=50)
    kind = job["kind"]
    try:
        ss = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=False, no_output=True)
        for k in range(ss.Toggle.n):
            ss.Toggle.u.v[k] = 0
        if kind == "line_trip":
            lidx = ss.Line.idx.v[job["line_pos"]]
            ss.add("Toggle", dict(model="Line", dev=lidx, t=T_DIST))
        elif kind == "gen_trip":
            gidx = ss.GENROU.idx.v[job["gen_pos"]]
            ss.add("Toggle", dict(model="GENROU", dev=gidx, t=T_DIST))
        elif kind == "bus_fault":
            ss.add("Fault", dict(bus=job["bus_id"], tf=T_DIST, tc=T_DIST + job["dur"], xf=job["xf"]))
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
            i = bmap[ss.PQ.bus.v[k]]
            Pd[i] += float(ss.PQ.Ppf.v[k])
            Qd[i] += float(ss.PQ.Qpf.v[k])
        g = ss.GENROU
        gb = np.array([bmap[ss.StaticGen.get(src="bus", idx=gi, attr="v")] for gi in g.gen.v], int)
        Ypre = build_ybus(ss, bmap)
        Ypost = build_ybus(ss, bmap, drop_line_idx=job["line_pos"] if kind == "line_trip" else None)

        ss.TDS.config.tf = T_END
        ss.TDS.config.tstep = 0.005
        ss.TDS.config.criteria = 0
        ss.TDS.run()
        t_raw = np.array(ss.dae.ts.t, float)
        if t_raw[-1] < 4.99 or ss.exit_code != 0:
            return None

        delta_raw = np.array(ss.dae.ts.x[:, g.delta.a], float)
        M = np.array(g.M.v, float)
        dc = delta_raw - (delta_raw @ M / M.sum())[:, None]
        if np.max(np.abs(dc)) > np.radians(150.0):
            return None  # transiently unstable / loss of synchronism

        vd = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.vd.a], float), T_EVAL_GRID)
        vq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.vq.a], float), T_EVAL_GRID)
        Id = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Id.a], float), T_EVAL_GRID)
        Iq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Iq.a], float), T_EVAL_GRID)
        Pe = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Pe.a], float), T_EVAL_GRID)
        Pm = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.tm.a], float), T_EVAL_GRID)
        omega = _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.omega.a], float) - 1.0, T_EVAL_GRID)
        delta = _resample_mat(t_raw, delta_raw, T_EVAL_GRID)
        Eq = _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.e1q.a], float), T_EVAL_GRID)
        Ed = _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.e1d.a], float), T_EVAL_GRID)
        psi2d = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.psi2d.a], float), T_EVAL_GRID)
        psi2q = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.psi2q.a], float), T_EVAL_GRID)
        Vt = np.sqrt(vd ** 2 + vq ** 2)

        return {
            "id": job["id"],
            "kind": kind,
            "meta": job,
            "t": T_EVAL_GRID.copy(),
            "t_trip": T_DIST,
            "delta": delta,
            "omega": omega,
            "Eq": Eq,
            "Ed": Ed,
            "psi2d": psi2d,
            "psi2q": psi2q,
            "Pe": Pe,
            "Pm": Pm,
            "vd": vd,
            "vq": vq,
            "Id": Id,
            "Iq": Iq,
            "Vt": Vt,
            "M": M,
            "D": np.array(g.D.v, float),
            "xd": np.array(g.xd.v, float),
            "xd1": np.array(g.xd1.v, float),
            "xq1": np.array(g.xq1.v, float),
            "xd2": np.array(g.xd2.v, float),
            "xq2": np.array(g.xq2.v, float),
            "xq": np.array(g.xq.v, float),
            "Td10": np.array(g.Td10.v, float),
            "Tq10": np.array(g.Tq10.v, float),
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
            "tripped_gen_pos": int(job["gen_pos"]) if kind == "gen_trip" else None,
            "n_gen": int(g.n),
            "n_bus": int(ss.Bus.n),
        }
    except Exception:
        return None


def _run_npcc_job(job: dict) -> dict | None:
    import andes
    warnings.filterwarnings("ignore")
    andes.config_logger(stream_level=50)
    try:
        ss = andes.load(andes.get_case("npcc/npcc.xlsx"), setup=False, no_output=True)
        for k in range(ss.Toggle.n):
            ss.Toggle.u.v[k] = 0
        kind = job["kind"]
        if kind == "line_trip":
            lidx = ss.Line.idx.v[job["line_pos"]]
            ss.add("Toggle", dict(model="Line", dev=lidx, t=T_DIST))
        elif kind == "bus_fault":
            ss.add("Fault", dict(bus=job["bus_id"], tf=T_DIST, tc=T_DIST + job["dur"], xf=job["xf"]))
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
            i = bmap[ss.PQ.bus.v[k]]
            Pd[i] += float(ss.PQ.Ppf.v[k])
            Qd[i] += float(ss.PQ.Qpf.v[k])
        R = ss.GENROU
        C = ss.GENCLS
        gbR = np.array([bmap[ss.StaticGen.get(src="bus", idx=gi, attr="v")] for gi in R.gen.v], int)
        gbC = np.array([bmap[ss.StaticGen.get(src="bus", idx=gi, attr="v")] for gi in C.gen.v], int)
        Ypre = build_ybus(ss, bmap)
        Ypost = build_ybus(ss, bmap, drop_line_idx=job["line_pos"] if kind == "line_trip" else None)

        ss.TDS.config.tf = T_END
        ss.TDS.config.tstep = 0.005
        ss.TDS.config.criteria = 0
        ss.TDS.run()
        t_raw = np.array(ss.dae.ts.t, float)
        if t_raw[-1] < 4.99 or ss.exit_code != 0:
            return None

        M_all = np.concatenate([np.array(R.M.v, float), np.array(C.M.v, float)])
        dR_raw = np.array(ss.dae.ts.x[:, R.delta.a], float)
        dC_raw = np.array(ss.dae.ts.x[:, C.delta.a], float)
        d_all = np.concatenate([dR_raw, dC_raw], axis=1)
        dc = d_all - (d_all @ M_all / M_all.sum())[:, None]
        if np.max(np.abs(dc)) > np.radians(150.0):
            return None

        def pack_gen(G, is_rou: bool) -> dict:
            vd = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, G.vd.a], float), T_EVAL_GRID)
            vq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, G.vq.a], float), T_EVAL_GRID)
            Id = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, G.Id.a], float), T_EVAL_GRID)
            Iq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, G.Iq.a], float), T_EVAL_GRID)
            out = {
                "delta": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, G.delta.a], float), T_EVAL_GRID),
                "omega": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, G.omega.a], float) - 1.0, T_EVAL_GRID),
                "Pe": _resample_mat(t_raw, np.array(ss.dae.ts.y[:, G.Pe.a], float), T_EVAL_GRID),
                "Pm": _resample_mat(t_raw, np.array(ss.dae.ts.y[:, G.tm.a], float), T_EVAL_GRID),
                "vd": vd, "vq": vq, "Id": Id, "Iq": Iq, "Vt": np.sqrt(vd ** 2 + vq ** 2),
                "M": np.array(G.M.v, float),
                "D": np.array(G.D.v, float),
                "xd1": np.array(G.xd1.v, float),
            }
            if is_rou:
                out.update({
                    "Eq": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, G.e1q.a], float), T_EVAL_GRID),
                    "Ed": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, G.e1d.a], float), T_EVAL_GRID),
                    "xq": np.array(G.xq.v, float),
                    "xq1": np.array(G.xq1.v, float),
                    "xd2": np.array(G.xd2.v, float),
                    "Td10": np.array(G.Td10.v, float),
                })
            return out

        return {
            "id": job["id"],
            "kind": kind,
            "meta": job,
            "t": T_EVAL_GRID.copy(),
            "t_trip": T_DIST,
            "R": pack_gen(R, True),
            "C": pack_gen(C, False),
            "gbR": gbR, "gbC": gbC,
            "Vm": Vm, "Va": Va, "Pd": Pd, "Qd": Qd,
            "Ypre": Ypre, "Ypost": Ypost,
            "fault_bus_idx": int(bmap[job["bus_id"]]) if kind == "bus_fault" else None,
            "fault_xf": float(job["xf"]) if kind == "bus_fault" else None,
            "fault_dur": float(job["dur"]) if kind == "bus_fault" else None,
            "n_bus": int(ss.Bus.n),
        }
    except Exception:
        return None


def _non_islanding_lines(ss) -> list[tuple[int, int, int]]:
    b1 = [int(x) for x in ss.Line.bus1.v]
    b2 = [int(x) for x in ss.Line.bus2.v]
    bus_ids = set(int(x) for x in ss.Bus.idx.v)
    root = next(iter(bus_ids))
    out = []
    for skip in range(len(b1)):
        adj: dict[int, list[int]] = {}
        for k in range(len(b1)):
            if k == skip or ss.Line.u.v[k] == 0:
                continue
            adj.setdefault(b1[k], []).append(b2[k])
            adj.setdefault(b2[k], []).append(b1[k])
        seen = {root}
        st = [root]
        while st:
            x = st.pop()
            for y in adj.get(x, []):
                if y not in seen:
                    seen.add(y)
                    st.append(y)
        if len(seen) == len(bus_ids):
            out.append((skip, b1[skip], b2[skip]))
    return out


def main() -> None:
    import andes
    andes.config_logger(stream_level=50)
    t0 = time.time()
    workers = 6
    skip_ieee39 = "--skip-ieee39" in sys.argv
    print(f"Using {workers} worker processes (skip_ieee39={skip_ieee39}).", flush=True)

    # --- 1) IEEE 39 Jobs ---
    ss39 = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=False, no_output=True)
    if not skip_ieee39:
        ni39 = _non_islanding_lines(ss39)
        jobs39 = []
        for pos, u, v in ni39:
            jobs39.append({"id": f"L_{u}_{v}", "kind": "line_trip", "line_pos": pos, "ends": (u, v)})
        for gpos in range(ss39.GENROU.n):
            jobs39.append({"id": f"G_{gpos+1}", "kind": "gen_trip", "gen_pos": gpos})
        bus_ids_39 = [int(b) for b in ss39.Bus.idx.v]
        gen_buses_39 = set(int(ss39.StaticGen.get(src="bus", idx=gi, attr="v")) for gi in ss39.GENROU.gen.v)
        fault_buses_39 = [b for b in bus_ids_39 if b not in gen_buses_39][:24]
        fault_cfgs = [(0.05, 0.06), (0.10, 0.06), (0.08, 0.10)]
        for bid in fault_buses_39:
            for xf, dur in fault_cfgs:
                jobs39.append({
                    "id": f"F_{bid}_xf{int(xf*100)}_d{int(dur*1000)}",
                    "kind": "bus_fault",
                    "bus_id": bid,
                    "xf": xf,
                    "dur": dur,
                })

        print(f"Running {len(jobs39)} IEEE 39 jobs ({len(ni39)} lines, {ss39.GENROU.n} gens, {len(fault_buses_39)*len(fault_cfgs)} faults)...", flush=True)
        ev39 = []
        excluded39 = {"line_trip": 0, "gen_trip": 0, "bus_fault": 0}
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_ieee39_job, j): j for j in jobs39}
            for k, fut in enumerate(as_completed(futs), 1):
                j = futs[fut]
                res = fut.result()
                if res is None:
                    excluded39[j["kind"]] += 1
                else:
                    ev39.append(res)
                if k % 25 == 0 or k == len(jobs39):
                    print(f"  IEEE39 progress {k}/{len(jobs39)} (kept={len(ev39)}, excluded={excluded39}) [{time.time()-t0:.1f}s]", flush=True)

        ev39.sort(key=lambda e: (e["kind"], e["id"]))
        p39 = os.path.join(SCRIPT_DIR, "cache_ieee39.pkl")
        with open(p39, "wb") as fh:
            pickle.dump({"events": ev39, "excluded": excluded39, "total_jobs": len(jobs39)}, fh)
        counts39 = {k: sum(1 for e in ev39 if e["kind"] == k) for k in ("line_trip", "gen_trip", "bus_fault")}
        print(f"Saved {p39}: kept={counts39}, excluded={excluded39}", flush=True)

    # --- 2) NPCC Jobs (expanded: 63 lines + 42 faults across 3 severities) ---
    ssn = andes.load(andes.get_case("npcc/npcc.xlsx"), setup=False, no_output=True)
    nin = _non_islanding_lines(ssn)
    canon = {(1, 2), (2, 33), (5, 6)}
    canon_jobs = []
    other_lines = []
    for pos, u, v in nin:
        key = (min(u, v), max(u, v))
        if key in canon:
            canon_jobs.append({"id": f"L_{key[0]}_{key[1]}", "kind": "line_trip", "line_pos": pos, "ends": key})
        else:
            other_lines.append((pos, key[0], key[1]))
    # Pick 60 evenly spaced extra non-islanding lines (63 lines total including canonical triad)
    idxs = np.linspace(0, len(other_lines) - 1, min(60, len(other_lines)), dtype=int)
    seen_pos = set()
    jobsn = list(canon_jobs)
    for k_i in idxs:
        pos, u, v = other_lines[int(k_i)]
        if pos not in seen_pos:
            seen_pos.add(pos)
            jobsn.append({"id": f"L_{u}_{v}", "kind": "line_trip", "line_pos": pos, "ends": (u, v)})
    # Add 42 three-phase bus faults: 14 evenly spaced non-gen buses x 3 severities matching IEEE 39
    gen_buses_n = set(int(ssn.StaticGen.get(src="bus", idx=gi, attr="v")) for gi in ssn.GENROU.gen.v)
    gen_buses_n |= set(int(ssn.StaticGen.get(src="bus", idx=gi, attr="v")) for gi in ssn.GENCLS.gen.v)
    nb_cand = [int(b) for b in ssn.Bus.idx.v if int(b) not in gen_buses_n]
    b_idxs = np.linspace(0, len(nb_cand) - 1, min(14, len(nb_cand)), dtype=int)
    fault_cfgs_n = [(0.05, 0.06), (0.10, 0.06), (0.08, 0.10)]
    n_fault_jobs = 0
    for bi in b_idxs:
        bid = nb_cand[int(bi)]
        for xf, dur in fault_cfgs_n:
            jobsn.append({
                "id": f"F_{bid}_xf{int(xf*100)}_d{int(dur*1000)}",
                "kind": "bus_fault",
                "bus_id": bid,
                "xf": xf,
                "dur": dur,
            })
            n_fault_jobs += 1

    print(f"Running {len(jobsn)} NPCC jobs ({len(jobsn)-n_fault_jobs} lines, {n_fault_jobs} faults)...", flush=True)
    evn = []
    excludedn = {"line_trip": 0, "bus_fault": 0}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_npcc_job, j): j for j in jobsn}
        for k, fut in enumerate(as_completed(futs), 1):
            j = futs[fut]
            res = fut.result()
            if res is None:
                excludedn[j["kind"]] += 1
            else:
                evn.append(res)
            if k % 20 == 0 or k == len(jobsn):
                print(f"  NPCC progress {k}/{len(jobsn)} (kept={len(evn)}, excluded={excludedn}) [{time.time()-t0:.1f}s]", flush=True)

    evn.sort(key=lambda e: (e["kind"], e["id"]))
    pn = os.path.join(SCRIPT_DIR, "cache_npcc.pkl")
    with open(pn, "wb") as fh:
        pickle.dump({"events": evn, "excluded": excludedn, "total_jobs": len(jobsn)}, fh)
    countsn = {k: sum(1 for e in evn if e["kind"] == k) for k in ("line_trip", "bus_fault")}
    print(f"Saved {pn}: kept={countsn}, excluded={excludedn}", flush=True)

    # --- 3) IEEE 39 Long-Horizon Cache (tf = 13.05 s for Theorem 1 horizon phase transition) ---
    pairs39 = {(int(ss39.Line.bus1.v[k]), int(ss39.Line.bus2.v[k])): k for k in range(ss39.Line.n)}
    long_specs = [(16, 17), (26, 29), (3, 4), (14, 15)]
    t_grid_long = np.arange(0.0, 13.001, 0.01)
    ev39_long = []
    print(f"Running {len(long_specs)} IEEE 39 long-horizon (13 s) jobs...", flush=True)
    for u, v in long_specs:
        lpos = pairs39.get((u, v), pairs39.get((v, u)))
        if lpos is None:
            continue
        ss = andes.load(andes.get_case("ieee39/ieee39_full.xlsx"), setup=False, no_output=True)
        for k in range(ss.Toggle.n):
            ss.Toggle.u.v[k] = 0
        ss.add("Toggle", dict(model="Line", dev=ss.Line.idx.v[lpos], t=T_DIST))
        ss.setup()
        ss.PFlow.run()
        bmap = {b: i for i, b in enumerate(ss.Bus.idx.v)}
        Vm = np.array(ss.Bus.v.v, float)
        Va = np.array(ss.Bus.a.v, float)
        Pd = np.zeros(ss.Bus.n)
        Qd = np.zeros(ss.Bus.n)
        for k in range(ss.PQ.n):
            i = bmap[ss.PQ.bus.v[k]]
            Pd[i] += float(ss.PQ.Ppf.v[k])
            Qd[i] += float(ss.PQ.Qpf.v[k])
        g = ss.GENROU
        gb = np.array([bmap[ss.StaticGen.get(src="bus", idx=gi, attr="v")] for gi in g.gen.v], int)
        Ypre = build_ybus(ss, bmap)
        Ypost = build_ybus(ss, bmap, drop_line_idx=lpos)
        ss.TDS.config.tf = 13.05
        ss.TDS.config.tstep = 0.005
        ss.TDS.config.criteria = 0
        ss.TDS.run()
        t_raw = np.array(ss.dae.ts.t, float)
        vd = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.vd.a], float), t_grid_long)
        vq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.vq.a], float), t_grid_long)
        Id = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Id.a], float), t_grid_long)
        Iq = _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Iq.a], float), t_grid_long)
        ev39_long.append({
            "id": f"L_{u}_{v}",
            "kind": "line_trip",
            "t": t_grid_long.copy(),
            "t_trip": T_DIST,
            "delta": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.delta.a], float), t_grid_long),
            "omega": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.omega.a], float) - 1.0, t_grid_long),
            "Eq": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.e1q.a], float), t_grid_long),
            "Ed": _resample_mat(t_raw, np.array(ss.dae.ts.x[:, g.e1d.a], float), t_grid_long),
            "Pe": _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.Pe.a], float), t_grid_long),
            "Pm": _resample_mat(t_raw, np.array(ss.dae.ts.y[:, g.tm.a], float), t_grid_long),
            "vd": vd, "vq": vq, "Id": Id, "Iq": Iq, "Vt": np.sqrt(vd ** 2 + vq ** 2),
            "M": np.array(g.M.v, float),
            "D": np.array(g.D.v, float),
            "xd": np.array(g.xd.v, float),
            "xd1": np.array(g.xd1.v, float),
            "xq1": np.array(g.xq1.v, float),
            "Td10": np.array(g.Td10.v, float),
            "Tq10": np.array(g.Tq10.v, float),
            "gb": gb, "Vm": Vm, "Va": Va, "Pd": Pd, "Qd": Qd,
            "Ypre": Ypre, "Ypost": Ypost,
            "n_gen": int(g.n), "n_bus": int(ss.Bus.n),
        })
    plong = os.path.join(SCRIPT_DIR, "cache_ieee39_long.pkl")
    with open(plong, "wb") as fh:
        pickle.dump({"events": ev39_long}, fh)
    print(f"Saved {plong}: {len(ev39_long)} events | Total time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
