#!/usr/bin/env python3
"""Valid Event-Level Conformal Prediction, Zero-Shot gamma_post Transfer, and Few-Shot Recalibration.

Loads exact posterior forecastability indices gamma_{c,post} from cache_forecastability.npz
(strictly produced by run_forecastability_oed.py with MAP-regularized quotient ROM).

Contrasts:
  1. Pooled-point vs. event-level failure diagnostic on IEEE 39 (n_e = 109, alpha = 0.10)
  2. Event-level split/LOO conformal on IEEE 39 (A_pred, gamma_post, cal-fold composite w_c)
  3. ZERO-SHOT cross-grid transfer IEEE 39 -> expanded NPCC (ZERO NPCC labels!):
     - A_pred only (collapses under excitation deficit!)
     - gamma_post only (rescues coverage automatically!)
     - Source-calibrated composite w_c (beta_src fit strictly on IEEE 39)
     - Covariate-shift weighted conformal (Tibshirani et al. 2019; density ratio in log(A_pred, gamma_post))
  4. Local recalibration on expanded NPCC (all + by class) & few-shot learning curve (n_cal = 9..50)

Saves:
  repro/results_conformal.json
  repro/cache_conformal.npz
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from common_rom import (
    coi_ref,
    fit_pm_governor,
    identify_device_weak,
    identify_qaxis_quotient_map,
    prep_closure_blocks,
)
from run_synchronous_suite import make_ieee39_equilib, rollout_ieee39_event


def split_conformal_stats(scores: np.ndarray, alpha: float = 0.10, n_splits: int = 100, seed: int = 0) -> dict:
    """Repeated random 50/50 split-conformal coverage & quantile statistics."""
    n = len(scores)
    if n < 6:
        return {"n": int(n), "status": "too_small"}
    rng = np.random.default_rng(seed)
    n_cal = n // 2
    covs = []
    k_rank = int(np.ceil((1.0 - alpha) * (n_cal + 1)))
    for _ in range(n_splits):
        perm = rng.permutation(n)
        cal = np.sort(scores[perm[:n_cal]])
        tst = scores[perm[n_cal:]]
        q = float(cal[min(k_rank - 1, n_cal - 1)])
        covs.append(float(np.mean(tst <= q)))
    s_sorted = np.sort(scores)
    k_all = int(np.ceil((1.0 - alpha) * (n + 1)))
    q_full = float(s_sorted[min(k_all - 1, n - 1)])
    loo_hits = []
    for i in range(n):
        sc_loo = np.sort(np.delete(scores, i))
        kl = int(np.ceil((1.0 - alpha) * n))
        ql = float(sc_loo[min(kl - 1, len(sc_loo) - 1)])
        loo_hits.append(float(scores[i] <= ql))
    return {
        "n": int(n),
        "n_cal_split": int(n_cal),
        "q_90_full": round(q_full, 4),
        "split_cov_mean_pct": round(float(np.mean(covs) * 100.0), 2),
        "split_cov_std_pct": round(float(np.std(covs) * 100.0), 2),
        "split_cov_iqr_pct": [round(float(np.percentile(covs, 25) * 100.0), 2),
                              round(float(np.percentile(covs, 75) * 100.0), 2)],
        "loo_cov_pct": round(float(np.mean(loo_hits) * 100.0), 2),
    }


def split_conformal_cal_beta(
    errs: np.ndarray, a_preds: np.ndarray, gammas: np.ndarray,
    alpha: float = 0.10, n_splits: int = 100, seed: int = 0
) -> dict:
    """Split-conformal with equal-median beta fit STRICTLY inside each calibration/LOO fold."""
    n = len(errs)
    if n < 6:
        return {"n": int(n), "status": "too_small"}
    rng = np.random.default_rng(seed)
    n_cal = n // 2
    covs = []
    k_rank = int(np.ceil((1.0 - alpha) * (n_cal + 1)))
    for _ in range(n_splits):
        perm = rng.permutation(n)
        cal, tst = perm[:n_cal], perm[n_cal:]
        b = float(np.median(a_preds[cal]) / max(np.median(gammas[cal]), 1e-12))
        w_cal = np.sqrt(a_preds[cal] ** 2 + (b * gammas[cal]) ** 2)
        w_tst = np.sqrt(a_preds[tst] ** 2 + (b * gammas[tst]) ** 2)
        sc_cal = np.sort(errs[cal] / np.maximum(w_cal, 1e-12))
        q = float(sc_cal[min(k_rank - 1, n_cal - 1)])
        covs.append(float(np.mean(errs[tst] <= q * w_tst)))
    loo_hits = 0
    k_loo = int(np.ceil((1.0 - alpha) * n))
    for i in range(n):
        m = np.arange(n) != i
        b = float(np.median(a_preds[m]) / max(np.median(gammas[m]), 1e-12))
        w_m = np.sqrt(a_preds[m] ** 2 + (b * gammas[m]) ** 2)
        sc_m = np.sort(errs[m] / np.maximum(w_m, 1e-12))
        q = float(sc_m[min(k_loo - 1, n - 2)])
        wi = float(np.sqrt(a_preds[i] ** 2 + (b * gammas[i]) ** 2))
        if errs[i] <= q * wi:
            loo_hits += 1
    b_full = float(np.median(a_preds) / max(np.median(gammas), 1e-12))
    w_full = np.sqrt(a_preds ** 2 + (b_full * gammas) ** 2)
    sc_full = np.sort(errs / np.maximum(w_full, 1e-12))
    q_full = float(sc_full[min(int(np.ceil((1.0 - alpha) * (n + 1))) - 1, n - 1)])
    return {
        "n": int(n),
        "n_cal_split": int(n_cal),
        "beta_full": round(b_full, 3),
        "q_90_full": round(q_full, 4),
        "med_width_deg": round(float(np.median(q_full * w_full)), 3),
        "split_cov_mean_pct": round(float(np.mean(covs) * 100.0), 2),
        "split_cov_std_pct": round(float(np.std(covs) * 100.0), 2),
        "split_cov_iqr_pct": [round(float(np.percentile(covs, 25) * 100.0), 2),
                              round(float(np.percentile(covs, 75) * 100.0), 2)],
        "loo_cov_pct": round(float(100.0 * loo_hits / n), 2),
    }


def weighted_conformal_transfer(
    s_src: np.ndarray,
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    alpha: float = 0.10,
    clip_w: float = 20.0,
) -> tuple[np.ndarray, float, float]:
    """Covariate-shift weighted conformal quantile (Tibshirani et al., NeurIPS 2019).

    Estimates density ratio w(x) = p_tgt(x)/p_src(x) strictly from unlabeled covariates X_src, X_tgt
    via L2-regularized logistic regression. Returns (q_tgt_per_event, ess_ratio, med_weight).
    """
    X_all = np.vstack([X_src, X_tgt])
    y_all = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    sc = StandardScaler().fit(X_all)
    clf = LogisticRegression(C=0.5, max_iter=500).fit(sc.transform(X_all), y_all)
    p_src = np.clip(clf.predict_proba(sc.transform(X_src))[:, 1], 1e-3, 1.0 - 1e-3)
    p_tgt = np.clip(clf.predict_proba(sc.transform(X_tgt))[:, 1], 1e-3, 1.0 - 1e-3)
    prior_ratio = len(X_src) / float(len(X_tgt))
    w_src = np.clip(prior_ratio * (p_src / (1.0 - p_src)), 1e-2, clip_w)
    w_tgt = np.clip(prior_ratio * (p_tgt / (1.0 - p_tgt)), 1e-2, clip_w)
    ess = float((np.sum(w_src) ** 2) / max(np.sum(w_src ** 2), 1e-12))
    order = np.argsort(s_src)
    s_ord = s_src[order]
    w_ord = w_src[order]
    w_sum = float(np.sum(w_ord))
    q_out = np.zeros(len(X_tgt))
    for j in range(len(X_tgt)):
        probs = w_ord / (w_sum + w_tgt[j])
        cdf = np.cumsum(probs)
        idx = int(np.searchsorted(cdf, 1.0 - alpha))
        q_out[j] = float(s_ord[min(idx, len(s_ord) - 1)])
    return q_out, ess / float(len(X_src)), float(np.median(w_tgt))


def main() -> None:
    t0 = time.time()
    d39 = pickle.load(open(os.path.join(SCRIPT_DIR, "cache_ieee39.pkl"), "rb"))
    fc = np.load(os.path.join(SCRIPT_DIR, "cache_forecastability.npz"), allow_pickle=True)

    # Load exact matched event arrays produced by run_forecastability_oed.py (MAP quotient!)
    classes_39 = fc["kinds_39"].astype(str)
    max_errs_39 = fc["err_clean_39"].astype(float)
    a_preds_39 = np.maximum(fc["a_pred_39"].astype(float), 1e-3)
    gp_39 = np.maximum(fc["gamma_post_39"].astype(float), 1e-5)

    classes_n = fc["kinds_npcc"].astype(str)
    max_errs_n = fc["err_clean_npcc"].astype(float)
    a_preds_n = np.maximum(fc["a_pred_npcc"].astype(float), 1e-3)
    gp_n = np.maximum(fc["gamma_post_npcc"].astype(float), 1e-5)

    # --- 1) Naive pooled-point vs event-level failure diagnostic on IEEE 39 ---
    ev39 = d39["events"]
    ev39_map = {e["id"]: e for e in ev39}
    train39_ids = ["L_16_17", "L_26_29"]
    train39 = [ev39_map[k] for k in train39_ids]
    test39 = [e for e in ev39 if e["id"] not in set(train39_ids)]
    eq39 = {e["id"]: make_ieee39_equilib(e, use_recon_eq=False) for e in ev39}
    dev39 = identify_device_weak(train39, use_recon_eq=False)
    pq39 = identify_qaxis_quotient_map(prep_closure_blocks(train39, False), 6.0, 3e-3, 0.7)
    kg39, tg39 = fit_pm_governor(train39, [eq39[e["id"]]["Pm0"] for e in train39])

    event_point_scores = []
    for ev in test39:
        rt, rd = rollout_ieee39_event(ev, eq39[ev["id"]], dev39, pq39, kg39, tg39, mode="2state", dt=3e-3)
        n = ev["n_gen"]
        dt_t = np.column_stack([np.interp(rt, ev["t"], ev["delta"][:, i]) for i in range(n)])
        keep = [i for i in range(n) if i != ev["tripped_gen_pos"]] if ev["kind"] == "gen_trip" else list(range(n))
        cp = coi_ref(rd[:, keep], ev["M"][keep])
        ct = coi_ref(dt_t[:, keep], ev["M"][keep])
        err_deg = np.degrees(np.abs(cp - ct))
        amp_deg = max(float(np.degrees(np.max(np.max(cp, axis=0) - np.min(cp, axis=0)))), 1e-3)
        event_point_scores.append((err_deg / amp_deg).ravel())
    all_pts = np.concatenate(event_point_scores)
    q_pooled_90 = float(np.quantile(all_pts, 0.90))
    pooled_point_cov_pct = float(np.mean(all_pts <= q_pooled_90) * 100.0)
    pooled_event_cov_pct = float(np.mean([np.all(sc <= q_pooled_90) for sc in event_point_scores]) * 100.0)

    # --- 2) IEEE 39 Event-Level Conformal ---
    s_ap_39 = max_errs_39 / a_preds_39
    s_gp_39 = max_errs_39 / gp_39
    st_ap_all = split_conformal_stats(s_ap_39, alpha=0.10)
    st_ap_all["med_width_deg"] = round(float(np.median(st_ap_all["q_90_full"] * a_preds_39)), 3)
    st_gp_all = split_conformal_stats(s_gp_39, alpha=0.10)
    st_gp_all["med_width_deg"] = round(float(np.median(st_gp_all["q_90_full"] * gp_39)), 3)
    st_wc_all = split_conformal_cal_beta(max_errs_39, a_preds_39, gp_39, alpha=0.10)

    ieee39_conf = {
        "pooled_point_vs_event_diagnostic": {
            "naive_q90_pooled_points": round(q_pooled_90, 4),
            "pointwise_coverage_pct": round(pooled_point_cov_pct, 2),
            "actual_event_level_coverage_pct": round(pooled_event_cov_pct, 2),
            "n_events_covered": int(np.sum([np.all(sc <= q_pooled_90) for sc in event_point_scores])),
            "n_events_total": int(len(event_point_scores)),
        },
        "all_events_Apred": st_ap_all,
        "all_events_gpost": st_gp_all,
        "all_events_composite_w": st_wc_all,
        "by_class_Apred": {},
        "by_class_gpost": {},
        "by_class_composite_w": {},
    }
    for cls in ("line_trip", "gen_trip", "bus_fault"):
        m = classes_39 == cls
        st_ca = split_conformal_stats(s_ap_39[m], alpha=0.10)
        if "q_90_full" in st_ca:
            st_ca["med_width_deg"] = round(float(np.median(st_ca["q_90_full"] * a_preds_39[m])), 3)
        st_cg = split_conformal_stats(s_gp_39[m], alpha=0.10)
        if "q_90_full" in st_cg:
            st_cg["med_width_deg"] = round(float(np.median(st_cg["q_90_full"] * gp_39[m])), 3)
        ieee39_conf["by_class_Apred"][cls] = st_ca
        ieee39_conf["by_class_gpost"][cls] = st_cg
        ieee39_conf["by_class_composite_w"][cls] = split_conformal_cal_beta(max_errs_39[m], a_preds_39[m], gp_39[m], alpha=0.10)

    print("=== IEEE 39 Event-Level Conformal (n=109, alpha=0.10) ===", flush=True)
    print("  Naive pooled:", ieee39_conf["pooled_point_vs_event_diagnostic"], flush=True)
    print("  A_pred all  :", ieee39_conf["all_events_Apred"], flush=True)
    print("  g_post all  :", ieee39_conf["all_events_gpost"], flush=True)
    print("  comp_w all  :", ieee39_conf["all_events_composite_w"], flush=True)

    # --- 3) ZERO-SHOT Cross-Grid Transfer (IEEE 39 -> expanded NPCC, ZERO NPCC labels!) ---
    # Strictly exclude IEEE 39 gen_trips when transferring to NPCC (lines + faults) for matched classes
    m39_lf = (classes_39 == "line_trip") | (classes_39 == "bus_fault")
    m_nl = classes_n == "line_trip"
    m_nf = classes_n == "bus_fault"

    def q90_exact(sc: np.ndarray) -> float:
        s_ord = np.sort(sc)
        return float(s_ord[min(int(np.ceil(0.90 * (len(sc) + 1))) - 1, len(sc) - 1)])

    # Source quantiles from IEEE 39 (lines + faults, ZERO NPCC labels)
    q_ap_src = q90_exact(s_ap_39[m39_lf])
    q_gp_src = q90_exact(s_gp_39[m39_lf])
    beta_src = float(np.median(a_preds_39[m39_lf]) / max(np.median(gp_39[m39_lf]), 1e-12))
    w_src_39 = np.sqrt(a_preds_39[m39_lf] ** 2 + (beta_src * gp_39[m39_lf]) ** 2)
    w_src_n = np.sqrt(a_preds_n ** 2 + (beta_src * gp_n) ** 2)
    q_wc_src = q90_exact(max_errs_39[m39_lf] / w_src_39)

    # Also test class-matched line-only zero-shot transfer
    q_ap_src_l = q90_exact(s_ap_39[classes_39 == "line_trip"])
    q_gp_src_l = q90_exact(s_gp_39[classes_39 == "line_trip"])

    # Covariate-shift weighted conformal (Tibshirani et al. 2019) using ONLY unlabeled (log A_pred, log g_post)
    X_src = np.column_stack([np.log(a_preds_39[m39_lf]), np.log(gp_39[m39_lf])])
    X_tgt = np.column_stack([np.log(a_preds_n), np.log(gp_n)])
    q_wcp_ap, ess_ratio_wcp, med_wt = weighted_conformal_transfer(s_ap_39[m39_lf], X_src, X_tgt, alpha=0.10)
    q_wcp_gp, _, _ = weighted_conformal_transfer(s_gp_39[m39_lf], X_src, X_tgt, alpha=0.10)

    def summarize_zs(errs: np.ndarray, widths: np.ndarray, name: str) -> dict:
        return {
            "method": name,
            "cov_all_pct": round(float(np.mean(errs <= widths) * 100.0), 2),
            "cov_line_pct": round(float(np.mean(errs[m_nl] <= widths[m_nl]) * 100.0), 2) if np.any(m_nl) else None,
            "cov_fault_pct": round(float(np.mean(errs[m_nf] <= widths[m_nf]) * 100.0), 2) if np.any(m_nf) else None,
            "med_width_deg": round(float(np.median(widths)), 3),
            "p90_width_deg": round(float(np.percentile(widths, 90)), 3),
        }

    zs_transfer = {
        "n_src_ieee39_lf": int(np.sum(m39_lf)),
        "beta_src_eq_med": round(beta_src, 3),
        "med_gpost_ieee39_deg": round(float(np.median(gp_39[m39_lf])), 5),
        "med_gpost_npcc_deg": round(float(np.median(gp_n)), 5),
        "med_Apred_ieee39_deg": round(float(np.median(a_preds_39[m39_lf])), 3),
        "med_Apred_npcc_deg": round(float(np.median(a_preds_n)), 3),
        "wcp_ess_ratio": round(ess_ratio_wcp, 4),
        "methods": {
            "Apred_unweighted": {**summarize_zs(max_errs_n, q_ap_src * a_preds_n, "A_pred"), "q_90_src": round(q_ap_src, 4)},
            "gpost_unweighted": {**summarize_zs(max_errs_n, q_gp_src * gp_n, "gamma_post"), "q_90_src": round(q_gp_src, 3)},
            "composite_w_src": {**summarize_zs(max_errs_n, q_wc_src * w_src_n, "composite_w_src"), "q_90_src": round(q_wc_src, 4)},
            "wcp_Apred": summarize_zs(max_errs_n, q_wcp_ap * a_preds_n, "WCP (A_pred)"),
            "wcp_gpost": summarize_zs(max_errs_n, q_wcp_gp * gp_n, "WCP (gamma_post)"),
        },
        "line_only_Apred_cov_pct": round(float(np.mean(max_errs_n[m_nl] <= q_ap_src_l * a_preds_n[m_nl]) * 100.0), 2),
        "line_only_gpost_cov_pct": round(float(np.mean(max_errs_n[m_nl] <= q_gp_src_l * gp_n[m_nl]) * 100.0), 2),
    }

    # --- 4) Local Recalibration on Expanded NPCC + Few-Shot Learning Curve ---
    s_ap_n = max_errs_n / a_preds_n
    s_gp_n = max_errs_n / gp_n
    recal_all_ap = split_conformal_stats(s_ap_n, alpha=0.10)
    recal_all_ap["med_width_deg"] = round(float(np.median(recal_all_ap["q_90_full"] * a_preds_n)), 3)
    recal_all_gp = split_conformal_stats(s_gp_n, alpha=0.10)
    recal_all_gp["med_width_deg"] = round(float(np.median(recal_all_gp["q_90_full"] * gp_n)), 3)
    recal_line_ap = split_conformal_stats(s_ap_n[m_nl], alpha=0.10)
    recal_line_ap["med_width_deg"] = round(float(np.median(recal_line_ap["q_90_full"] * a_preds_n[m_nl])), 3)
    recal_fault_ap = split_conformal_stats(s_ap_n[m_nf], alpha=0.10)
    recal_fault_ap["med_width_deg"] = round(float(np.median(recal_fault_ap["q_90_full"] * a_preds_n[m_nf])), 3)

    # Few-shot recalibration curve (200 random splits)
    rng = np.random.default_rng(0)
    fewshot_n = {"n_cal_values": [], "cov_mean_pct": [], "cov_std_pct": [], "prob_cov_ge85_pct": [], "med_width_deg": [],
                 "gpost_cov_mean_pct": [], "gpost_med_width_deg": []}
    for ncal in [9, 10, 15, 20, 30, 50]:
        if ncal >= len(s_ap_n) - 10:
            continue
        k_rank = int(np.ceil(0.90 * (ncal + 1)))
        c_ap, w_ap, c_gp, w_gp = [], [], [], []
        for _ in range(200):
            perm = rng.permutation(len(s_ap_n))
            cal, tst = perm[:ncal], perm[ncal:]
            qa = float(np.sort(s_ap_n[cal])[min(k_rank - 1, ncal - 1)])
            qg = float(np.sort(s_gp_n[cal])[min(k_rank - 1, ncal - 1)])
            c_ap.append(float(np.mean(s_ap_n[tst] <= qa)))
            w_ap.append(float(np.median(qa * a_preds_n[tst])))
            c_gp.append(float(np.mean(s_gp_n[tst] <= qg)))
            w_gp.append(float(np.median(qg * gp_n[tst])))
        fewshot_n["n_cal_values"].append(ncal)
        fewshot_n["cov_mean_pct"].append(round(float(np.mean(c_ap) * 100.0), 2))
        fewshot_n["cov_std_pct"].append(round(float(np.std(c_ap) * 100.0), 2))
        fewshot_n["prob_cov_ge85_pct"].append(round(float(np.mean(np.array(c_ap) >= 0.85) * 100.0), 1))
        fewshot_n["med_width_deg"].append(round(float(np.median(w_ap)), 3))
        fewshot_n["gpost_cov_mean_pct"].append(round(float(np.mean(c_gp) * 100.0), 2))
        fewshot_n["gpost_med_width_deg"].append(round(float(np.median(w_gp)), 3))

    npcc_conf = {
        "n_events": int(len(max_errs_n)),
        "n_line_trip": int(np.sum(m_nl)),
        "n_bus_fault": int(np.sum(m_nf)),
        "zero_shot_transfer": zs_transfer,
        "recalibrated_all_Apred": recal_all_ap,
        "recalibrated_all_gpost": recal_all_gp,
        "recalibrated_line_Apred": recal_line_ap,
        "recalibrated_fault_Apred": recal_fault_ap,
        "few_shot_recalibration": fewshot_n,
        "npcc_max_err_median_deg": round(float(np.median(max_errs_n)), 3),
        "npcc_max_err_max_deg": round(float(np.max(max_errs_n)), 3),
        "npcc_line_err_max_deg": round(float(np.max(max_errs_n[m_nl])), 3),
        "npcc_fault_err_max_deg": round(float(np.max(max_errs_n[m_nf])), 3),
    }

    # --- 5) Reverse Zero-Shot Transfer (NPCC -> IEEE 39, ZERO IEEE 39 labels!) ---
    m39_l = classes_39 == "line_trip"
    m39_f = classes_39 == "bus_fault"
    e39_lf = max_errs_39[m39_lf]
    ap39_lf = a_preds_39[m39_lf]
    gp39_lf = gp_39[m39_lf]
    l39_lf = classes_39[m39_lf] == "line_trip"
    f39_lf = classes_39[m39_lf] == "bus_fault"

    q_ap_n_src = q90_exact(s_ap_n)
    q_gp_n_src = q90_exact(s_gp_n)
    beta_n_src = float(np.median(a_preds_n) / max(np.median(gp_n), 1e-12))
    w_n_src_n = np.sqrt(a_preds_n ** 2 + (beta_n_src * gp_n) ** 2)
    w_n_src_39 = np.sqrt(ap39_lf ** 2 + (beta_n_src * gp39_lf) ** 2)
    q_wc_n_src = q90_exact(max_errs_n / w_n_src_n)

    X_n_src = np.column_stack([np.log(a_preds_n), np.log(gp_n)])
    X_39_tgt = np.column_stack([np.log(ap39_lf), np.log(gp39_lf)])
    q_rwcp_ap, ess_rwcp, _ = weighted_conformal_transfer(s_ap_n, X_n_src, X_39_tgt, alpha=0.10)
    q_rwcp_gp, _, _ = weighted_conformal_transfer(s_gp_n, X_n_src, X_39_tgt, alpha=0.10)

    def summarize_rev(errs: np.ndarray, widths: np.ndarray, name: str) -> dict:
        return {
            "method": name,
            "cov_all_pct": round(float(np.mean(errs <= widths) * 100.0), 2),
            "cov_line_pct": round(float(np.mean(errs[l39_lf] <= widths[l39_lf]) * 100.0), 2),
            "cov_fault_pct": round(float(np.mean(errs[f39_lf] <= widths[f39_lf]) * 100.0), 2),
            "med_width_deg": round(float(np.median(widths)), 3),
            "p90_width_deg": round(float(np.percentile(widths, 90)), 3),
        }

    reverse_zs = {
        "n_src_npcc": int(len(max_errs_n)),
        "n_tgt_ieee39_lf": int(len(e39_lf)),
        "beta_src_eq_med": round(beta_n_src, 3),
        "wcp_ess_ratio": round(ess_rwcp, 4),
        "methods": {
            "Apred_unweighted": {**summarize_rev(e39_lf, q_ap_n_src * ap39_lf, "A_pred"), "q_90_src": round(q_ap_n_src, 4)},
            "gpost_unweighted": {**summarize_rev(e39_lf, q_gp_n_src * gp39_lf, "gamma_post"), "q_90_src": round(q_gp_n_src, 3)},
            "composite_w_src": {**summarize_rev(e39_lf, q_wc_n_src * w_n_src_39, "composite_w_src"), "q_90_src": round(q_wc_n_src, 4)},
            "wcp_Apred": summarize_rev(e39_lf, q_rwcp_ap * ap39_lf, "WCP (A_pred)"),
            "wcp_gpost": summarize_rev(e39_lf, q_rwcp_gp * gp39_lf, "WCP (gamma_post)"),
        },
    }

    # --- 6) Online Adaptive Conformal Inference (ACI, Gibbs & Candes 2021) ---
    # Sequential deployment on NPCC starting strictly from IEEE 39 source calibration scores
    def run_aci_seq(
        s_init: np.ndarray,
        s_stream: np.ndarray,
        scales_stream: np.ndarray,
        alpha: float = 0.10,
        gamma_aci: float = 0.05,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        alpha_t = alpha
        hist = list(s_init)
        hits = np.zeros(len(s_stream), dtype=float)
        widths = np.zeros(len(s_stream), dtype=float)
        alphas = np.zeros(len(s_stream), dtype=float)
        for t in range(len(s_stream)):
            alphas[t] = alpha_t
            level = 1.0 - np.clip(alpha_t, 0.0, 1.0)
            if alpha_t <= 0.0:
                q_t = float(np.max(hist)) * 1.5
            elif alpha_t >= 1.0:
                q_t = 0.0
            else:
                hs = np.sort(hist)
                k = int(np.ceil(level * (len(hs) + 1)))
                q_t = float(hs[min(max(k - 1, 0), len(hs) - 1)])
            widths[t] = q_t * scales_stream[t]
            err_t = 1.0 if s_stream[t] > q_t else 0.0
            hits[t] = 1.0 - err_t
            alpha_t = alpha_t + gamma_aci * (alpha - err_t)
            hist.append(float(s_stream[t]))
        return hits, widths, alphas

    rng_aci = np.random.default_rng(123)
    gamma_aci = 0.05
    aci_rand = {"A_pred": {"cov": [], "width": []}, "gamma_post": {"cov": [], "width": []}}
    for _ in range(200):
        perm = rng_aci.permutation(len(s_ap_n))
        ha, wa, _ = run_aci_seq(s_ap_39[m39_lf], s_ap_n[perm], a_preds_n[perm], alpha=0.10, gamma_aci=gamma_aci)
        hg, wg, _ = run_aci_seq(s_gp_39[m39_lf], s_gp_n[perm], gp_n[perm], alpha=0.10, gamma_aci=gamma_aci)
        aci_rand["A_pred"]["cov"].append(float(np.mean(ha) * 100.0))
        aci_rand["A_pred"]["width"].append(float(np.median(wa)))
        aci_rand["gamma_post"]["cov"].append(float(np.mean(hg) * 100.0))
        aci_rand["gamma_post"]["width"].append(float(np.median(wg)))

    # Regime-drift ordering: all 60 line trips first, then all 42 bus faults
    drift_order = np.concatenate([np.where(m_nl)[0], np.where(m_nf)[0]])
    n_l = int(np.sum(m_nl))
    ha_d, wa_d, _ = run_aci_seq(s_ap_39[m39_lf], s_ap_n[drift_order], a_preds_n[drift_order], alpha=0.10, gamma_aci=gamma_aci)
    hg_d, wg_d, _ = run_aci_seq(s_gp_39[m39_lf], s_gp_n[drift_order], gp_n[drift_order], alpha=0.10, gamma_aci=gamma_aci)
    aci_out = {
        "gamma_aci": gamma_aci,
        "alpha": 0.10,
        "n_random_orders": 200,
        "random_order": {
            "A_pred": {
                "cov_mean_pct": round(float(np.mean(aci_rand["A_pred"]["cov"])), 2),
                "cov_std_pct": round(float(np.std(aci_rand["A_pred"]["cov"])), 2),
                "med_width_deg": round(float(np.median(aci_rand["A_pred"]["width"])), 3),
            },
            "gamma_post": {
                "cov_mean_pct": round(float(np.mean(aci_rand["gamma_post"]["cov"])), 2),
                "cov_std_pct": round(float(np.std(aci_rand["gamma_post"]["cov"])), 2),
                "med_width_deg": round(float(np.median(aci_rand["gamma_post"]["width"])), 3),
            },
        },
        "regime_drift_lines_then_faults": {
            "A_pred": {
                "cov_all_pct": round(float(np.mean(ha_d) * 100.0), 2),
                "cov_line_block_pct": round(float(np.mean(ha_d[:n_l]) * 100.0), 2),
                "cov_fault_block_pct": round(float(np.mean(ha_d[n_l:]) * 100.0), 2),
                "med_width_deg": round(float(np.median(wa_d)), 3),
            },
            "gamma_post": {
                "cov_all_pct": round(float(np.mean(hg_d) * 100.0), 2),
                "cov_line_block_pct": round(float(np.mean(hg_d[:n_l]) * 100.0), 2),
                "cov_fault_block_pct": round(float(np.mean(hg_d[n_l:]) * 100.0), 2),
                "med_width_deg": round(float(np.median(wg_d)), 3),
            },
        },
    }

    print("\n=== NPCC Expanded Event-Level Conformal & Zero-Shot Transfer ===", flush=True)
    for k, v in zs_transfer["methods"].items():
        print(f"  ZS {k:<18}: all={v['cov_all_pct']:5.1f}% line={v['cov_line_pct']:5.1f}% fault={v['cov_fault_pct']:5.1f}% width={v['med_width_deg']:.2f}d", flush=True)
    print("  Local recal (A_pred):", recal_all_ap, flush=True)
    print("  Few-shot curve:", fewshot_n, flush=True)
    print("\n=== Reverse Zero-Shot Transfer (NPCC -> IEEE 39, n=105) ===", flush=True)
    for k, v in reverse_zs["methods"].items():
        print(f"  RZS {k:<18}: all={v['cov_all_pct']:5.1f}% line={v['cov_line_pct']:5.1f}% fault={v['cov_fault_pct']:5.1f}% width={v['med_width_deg']:.2f}d", flush=True)
    print("\n=== Online ACI (IEEE 39 -> NPCC, gamma=0.05) ===", flush=True)
    print("  Random order :", aci_out["random_order"], flush=True)
    print("  Regime drift :", aci_out["regime_drift_lines_then_faults"], flush=True)

    np.savez(
        os.path.join(SCRIPT_DIR, "cache_conformal.npz"),
        classes_39=classes_39, max_errs_39=max_errs_39, a_preds_39=a_preds_39, gpost_39=gp_39,
        s_ap_39=s_ap_39, s_gp_39=s_gp_39, q_pooled_90=np.array([q_pooled_90]),
        classes_npcc=classes_n, max_errs_npcc=max_errs_n, a_preds_npcc=a_preds_n, gpost_npcc=gp_n,
        s_ap_npcc=s_ap_n, s_gp_npcc=s_gp_n,
    )
    out = {
        "ieee39_conformal": ieee39_conf,
        "npcc_conformal": npcc_conf,
        "reverse_zero_shot_npcc_to_ieee39": reverse_zs,
        "online_aci_ieee39_to_npcc": aci_out,
    }

    # --- 7) Closed-Loop NPCC OED k=2 Zero-Shot Transfer (IEEE 39 -> NPCC-OED) ---
    if "err_clean_npcc_oed" in fc.files:
        k_no = fc["kinds_npcc_oed"].astype(str)
        e_no = fc["err_clean_npcc_oed"].astype(float)
        a_no = np.maximum(fc["a_pred_npcc_oed"].astype(float), 1e-3)
        g_no = np.maximum(fc["gamma_post_npcc_oed"].astype(float), 1e-5)
        ml_no = k_no == "line_trip"
        mf_no = k_no == "bus_fault"
        s_ap_no = e_no / a_no
        s_gp_no = e_no / g_no
        oracle_gp_no = split_conformal_stats(s_gp_no, alpha=0.10)
        oracle_gp_no["med_width_deg"] = round(float(np.median(oracle_gp_no["q_90_full"] * g_no)), 3)
        out["npcc_oed_k2_zero_shot"] = {
            "n_events": int(len(e_no)),
            "med_gpost_deg": round(float(np.median(g_no)), 5),
            "med_err_deg": round(float(np.median(e_no)), 3),
            "Apred_unweighted": {
                "cov_all_pct": round(float(np.mean(e_no <= q_ap_src * a_no) * 100.0), 2),
                "cov_line_pct": round(float(np.mean(e_no[ml_no] <= q_ap_src * a_no[ml_no]) * 100.0), 2),
                "cov_fault_pct": round(float(np.mean(e_no[mf_no] <= q_ap_src * a_no[mf_no]) * 100.0), 2),
                "med_width_deg": round(float(np.median(q_ap_src * a_no)), 3),
            },
            "gpost_unweighted": {
                "cov_all_pct": round(float(np.mean(e_no <= q_gp_src * g_no) * 100.0), 2),
                "cov_line_pct": round(float(np.mean(e_no[ml_no] <= q_gp_src * g_no[ml_no]) * 100.0), 2),
                "cov_fault_pct": round(float(np.mean(e_no[mf_no] <= q_gp_src * g_no[mf_no]) * 100.0), 2),
                "med_width_deg": round(float(np.median(q_gp_src * g_no)), 3),
            },
            "local_oracle_gpost": oracle_gp_no,
        }
        print("\n=== Closed-Loop NPCC OED k=2 Zero-Shot Transfer ===", flush=True)
        print(" ", out["npcc_oed_k2_zero_shot"], flush=True)

    # --- 8) Parametric-vs-Structural Mismatch Floor Pareto Diagnostic ---
    from scipy.stats import ks_2samp
    p_stress = os.path.join(SCRIPT_DIR, "results_stress.json")
    s2_rows = json.load(open(p_stress, "r", encoding="utf-8"))["stress_2_near_cct_exciter_sat"]["rows"] if os.path.exists(p_stress) else []
    r0_src = float(np.median(gp_39[m39_lf]) / np.median(a_preds_39[m39_lf]))
    pareto_rows = []
    for frac in (0.0, 0.25, 0.35, 0.50, 0.70, 1.0):
        c_m = frac * r0_src
        w39_m = np.sqrt(gp_39[m39_lf] ** 2 + (c_m * a_preds_39[m39_lf]) ** 2)
        wn_m = np.sqrt(gp_n ** 2 + (c_m * a_preds_n) ** 2)
        qf = q90_exact(max_errs_39[m39_lf] / w39_m)
        qr = q90_exact(max_errs_n / wn_m)
        s2_ok = sum(1 for r in s2_rows if r.get("status") == "ok" and
                    r["peak_deg"] <= qf * np.sqrt(r["gamma_post_deg"] ** 2 + (c_m * r["a_pred_deg"]) ** 2))
        b26_ok = sum(1 for r in s2_rows if r.get("status") == "ok" and r["bus_id"] == 26 and
                     r["peak_deg"] <= qf * np.sqrt(r["gamma_post_deg"] ** 2 + (c_m * r["a_pred_deg"]) ** 2))
        pareto_rows.append({
            "frac": frac,
            "c_mis": round(c_m, 6),
            "fwd_all_pct": round(float(np.mean(max_errs_n <= qf * wn_m) * 100.0), 1),
            "fwd_line_pct": round(float(np.mean(max_errs_n[m_nl] <= qf * wn_m[m_nl]) * 100.0), 1),
            "fwd_fault_pct": round(float(np.mean(max_errs_n[m_nf] <= qf * wn_m[m_nf]) * 100.0), 1),
            "fwd_med_w_deg": round(float(np.median(qf * wn_m)), 2),
            "rev_all_pct": round(float(np.mean(max_errs_39[m39_lf] <= qr * w39_m) * 100.0), 1),
            "rev_line_pct": round(float(np.mean(e39_lf[l39_lf] <= qr * w39_m[l39_lf]) * 100.0), 1),
            "rev_fault_pct": round(float(np.mean(e39_lf[f39_lf] <= qr * w39_m[f39_lf]) * 100.0), 1),
            "rev_med_w_deg": round(float(np.median(qr * w39_m)), 2),
            "stress2_ok": int(s2_ok),
            "bus26_ok": int(b26_ok),
            "ks_dist": round(float(ks_2samp(max_errs_39[m39_lf] / w39_m, max_errs_n / wn_m).statistic), 3),
        })
    out["mismatch_floor_pareto"] = {"r0_src": round(r0_src, 6), "rows": pareto_rows}

    # --- 9) Full Three-Grid Zero-Shot Conformal Transfer Matrix (6 Directed Pairs) ---
    p_wfc = os.path.join(SCRIPT_DIR, "cache_wecc_fc.npz")
    if os.path.exists(p_wfc):
        wfc = np.load(p_wfc, allow_pickle=True)

        def _eval_three_grid(wecc_tuple):
            grids_ = {
                "IEEE39": (classes_39[m39_lf], e39_lf, ap39_lf, gp39_lf),
                "NPCC": (classes_n, max_errs_n, a_preds_n, gp_n),
                "WECC": wecc_tuple,
            }
            tg = {"grids": {}, "directed_pairs": {}}
            for gn, (kc, ec, ac, gc) in grids_.items():
                or_a = split_conformal_stats(ec / ac, alpha=0.10)
                or_g = split_conformal_stats(ec / gc, alpha=0.10)
                tg["grids"][gn] = {
                    "n_events": int(len(ec)),
                    "n_line": int(np.sum(kc == "line_trip")),
                    "n_fault": int(np.sum(kc == "bus_fault")),
                    "med_Apred_deg": round(float(np.median(ac)), 3),
                    "med_gpost_deg": round(float(np.median(gc)), 5),
                    "oracle_Apred_w_deg": round(float(np.median(or_a["q_90_full"] * ac)), 3),
                    "oracle_gpost_w_deg": round(float(np.median(or_g["q_90_full"] * gc)), 3),
                }
            for sname, (ks_, es_, as_, gs_) in grids_.items():
                qa_s = q90_exact(es_ / as_)
                qg_s = q90_exact(es_ / gs_)
                for tname, (kt_, et_, at_, gt_) in grids_.items():
                    if sname == tname:
                        continue
                    ml_t = kt_ == "line_trip"
                    mf_t = kt_ == "bus_fault"
                    ks_a = float(ks_2samp(es_ / as_, et_ / at_).statistic)
                    ks_g = float(ks_2samp(es_ / gs_, et_ / gt_).statistic)
                    pair_key = f"{sname}_to_{tname}"
                    tg["directed_pairs"][pair_key] = {
                        "src": sname, "tgt": tname,
                        "A_pred": {
                            "cov_all_pct": round(float(np.mean(et_ <= qa_s * at_) * 100.0), 1),
                            "cov_line_pct": round(float(np.mean(et_[ml_t] <= qa_s * at_[ml_t]) * 100.0), 1) if np.any(ml_t) else None,
                            "cov_fault_pct": round(float(np.mean(et_[mf_t] <= qa_s * at_[mf_t]) * 100.0), 1) if np.any(mf_t) else None,
                            "med_width_deg": round(float(np.median(qa_s * at_)), 2),
                            "ks_dist": round(ks_a, 3),
                        },
                        "gamma_post": {
                            "cov_all_pct": round(float(np.mean(et_ <= qg_s * gt_) * 100.0), 1),
                            "cov_line_pct": round(float(np.mean(et_[ml_t] <= qg_s * gt_[ml_t]) * 100.0), 1) if np.any(ml_t) else None,
                            "cov_fault_pct": round(float(np.mean(et_[mf_t] <= qg_s * gt_[mf_t]) * 100.0), 1) if np.any(mf_t) else None,
                            "med_width_deg": round(float(np.median(qg_s * gt_)), 2),
                            "ks_dist": round(ks_g, 3),
                        },
                    }
            # Online ACI IEEE 39 -> WECC
            _, ew_, aw_, gw_ = wecc_tuple
            s_ap_w = ew_ / aw_
            s_gp_w = ew_ / gw_
            aci_w_a, aci_w_wa, aci_w_g, aci_w_wg = [], [], [], []
            rng_aw = np.random.default_rng(456)
            for _ in range(200):
                perm = rng_aw.permutation(len(ew_))
                ha, wa, _ = run_aci_seq(s_ap_39[m39_lf], s_ap_w[perm], aw_[perm], alpha=0.10, gamma_aci=0.05)
                hg, wg, _ = run_aci_seq(s_gp_39[m39_lf], s_gp_w[perm], gw_[perm], alpha=0.10, gamma_aci=0.05)
                aci_w_a.append(float(np.mean(ha) * 100.0)); aci_w_wa.append(float(np.median(wa)))
                aci_w_g.append(float(np.mean(hg) * 100.0)); aci_w_wg.append(float(np.median(wg)))
            tg["online_aci_ieee39_to_wecc"] = {
                "A_pred": {"cov_mean_pct": round(float(np.mean(aci_w_a)), 2), "cov_std_pct": round(float(np.std(aci_w_a)), 2),
                           "med_width_deg": round(float(np.median(aci_w_wa)), 2)},
                "gamma_post": {"cov_mean_pct": round(float(np.mean(aci_w_g)), 2), "cov_std_pct": round(float(np.std(aci_w_g)), 2),
                               "med_width_deg": round(float(np.median(aci_w_wg)), 2)},
            }
            return tg

        wecc_iso_tup = (
            wfc["kinds_wecc"].astype(str), wfc["err_clean_wecc"].astype(float),
            np.maximum(wfc["a_pred_wecc"].astype(float), 1e-3),
            np.maximum(wfc["gamma_post_wecc"].astype(float), 1e-5),
        )
        tg_iso = _eval_three_grid(wecc_iso_tup)
        if "err_clean_wecc_sal" in wfc.files:
            wecc_sal_tup = (
                wfc["kinds_wecc_sal"].astype(str), wfc["err_clean_wecc_sal"].astype(float),
                np.maximum(wfc["a_pred_wecc_sal"].astype(float), 1e-3),
                np.maximum(wfc["gamma_post_wecc_sal"].astype(float), 1e-5),
            )
            three_grid = _eval_three_grid(wecc_sal_tup)
            three_grid["wecc_mode"] = "salient_pole"
            three_grid["directed_pairs_isotropic_wecc"] = tg_iso["directed_pairs"]
            three_grid["online_aci_ieee39_to_wecc_iso"] = tg_iso["online_aci_ieee39_to_wecc"]
            three_grid["grids_isotropic_wecc"] = tg_iso["grids"]["WECC"]
        else:
            three_grid = tg_iso
            three_grid["wecc_mode"] = "isotropic"
        out["three_grid_zero_shot"] = three_grid
        print(f"\n=== Three-Grid Zero-Shot Conformal Transfer (mode={three_grid['wecc_mode']}) ===", flush=True)
        for pk, pv in three_grid["directed_pairs"].items():
            print(f"  {pk:<18}: A={pv['A_pred']['cov_all_pct']:5.1f}% ({pv['A_pred']['med_width_deg']:.2f}d KS={pv['A_pred']['ks_dist']:.2f}) | "
                  f"gpost={pv['gamma_post']['cov_all_pct']:5.1f}% ({pv['gamma_post']['med_width_deg']:.2f}d KS={pv['gamma_post']['ks_dist']:.2f})", flush=True)
        print("  ACI 39->WECC:", three_grid["online_aci_ieee39_to_wecc"], flush=True)
    p_out = os.path.join(SCRIPT_DIR, "results_conformal.json")
    with open(p_out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nSaved {p_out} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
