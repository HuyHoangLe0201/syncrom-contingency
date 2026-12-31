"""Event-level conformal prediction, zero-shot posterior transfer, covariate weighting, and online ACI."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split-conformal quantile at miscoverage level ``alpha``."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    if n == 0:
        raise ValueError("scores must be non-empty.")
    k_rank = int(np.ceil((1.0 - alpha) * (n + 1)))
    if k_rank > n:
        return float("inf")
    return float(s[k_rank - 1])


def split_conformal_stats(scores: np.ndarray, alpha: float = 0.10, n_splits: int = 100, seed: int = 0) -> dict:
    """Repeated random 50/50 split-conformal and leave-one-out coverage statistics."""
    n = len(scores)
    if n < 6:
        return {"n": int(n), "status": "too_small"}
    rng = np.random.default_rng(seed)
    n_cal = n // 2
    covs = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        q = conformal_quantile(scores[perm[:n_cal]], alpha=alpha)
        covs.append(float(np.mean(scores[perm[n_cal:]] <= q)))
    q_full = conformal_quantile(scores, alpha=alpha)
    loo_hits = []
    for i in range(n):
        ql = conformal_quantile(np.delete(scores, i), alpha=alpha)
        loo_hits.append(float(scores[i] <= ql))
    return {
        "n": int(n),
        "n_cal_split": int(n_cal),
        "q_90_full": round(q_full, 4),
        "split_cov_mean_pct": round(float(np.mean(covs) * 100.0), 2),
        "split_cov_std_pct": round(float(np.std(covs) * 100.0), 2),
        "split_cov_iqr_pct": [
            round(float(np.percentile(covs, 25) * 100.0), 2),
            round(float(np.percentile(covs, 75) * 100.0), 2),
        ],
        "loo_cov_pct": round(float(np.mean(loo_hits) * 100.0), 2),
    }


def split_conformal_cal_beta(
    errs: np.ndarray,
    a_preds: np.ndarray,
    gammas: np.ndarray,
    alpha: float = 0.10,
    n_splits: int = 100,
    seed: int = 0,
) -> dict:
    """Split-conformal prediction with composite weight balance fit strictly inside each fold."""
    n = len(errs)
    if n < 6:
        return {"n": int(n), "status": "too_small"}
    rng = np.random.default_rng(seed)
    n_cal = n // 2
    covs = []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        cal, tst = perm[:n_cal], perm[n_cal:]
        b = float(np.median(a_preds[cal]) / max(np.median(gammas[cal]), 1e-12))
        w_cal = np.sqrt(a_preds[cal] ** 2 + (b * gammas[cal]) ** 2)
        w_tst = np.sqrt(a_preds[tst] ** 2 + (b * gammas[tst]) ** 2)
        q = conformal_quantile(errs[cal] / np.maximum(w_cal, 1e-12), alpha=alpha)
        covs.append(float(np.mean(errs[tst] <= q * w_tst)))
    loo_hits = 0
    for i in range(n):
        m = np.arange(n) != i
        b = float(np.median(a_preds[m]) / max(np.median(gammas[m]), 1e-12))
        w_m = np.sqrt(a_preds[m] ** 2 + (b * gammas[m]) ** 2)
        q = conformal_quantile(errs[m] / np.maximum(w_m, 1e-12), alpha=alpha)
        wi = float(np.sqrt(a_preds[i] ** 2 + (b * gammas[i]) ** 2))
        if errs[i] <= q * wi:
            loo_hits += 1
    b_full = float(np.median(a_preds) / max(np.median(gammas), 1e-12))
    w_full = np.sqrt(a_preds ** 2 + (b_full * gammas) ** 2)
    q_full = conformal_quantile(errs / np.maximum(w_full, 1e-12), alpha=alpha)
    return {
        "n": int(n),
        "n_cal_split": int(n_cal),
        "beta_full": round(b_full, 3),
        "q_90_full": round(q_full, 4),
        "med_width_deg": round(float(np.median(q_full * w_full)), 3),
        "split_cov_mean_pct": round(float(np.mean(covs) * 100.0), 2),
        "split_cov_std_pct": round(float(np.std(covs) * 100.0), 2),
        "split_cov_iqr_pct": [
            round(float(np.percentile(covs, 25) * 100.0), 2),
            round(float(np.percentile(covs, 75) * 100.0), 2),
        ],
        "loo_cov_pct": round(float(100.0 * loo_hits / n), 2),
    }


def zero_shot_transfer(
    err_src: np.ndarray,
    scale_src: np.ndarray,
    err_tgt: np.ndarray,
    scale_tgt: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, float]:
    """Transfer a source-calibrated normalized conformal band zero-shot to a target grid."""
    s_src = np.asarray(err_src, float) / np.maximum(np.asarray(scale_src, float), 1e-12)
    s_tgt = np.asarray(err_tgt, float) / np.maximum(np.asarray(scale_tgt, float), 1e-12)
    q_src = conformal_quantile(s_src, alpha=alpha)
    widths = q_src * np.asarray(scale_tgt, float)
    cov = float(np.mean(np.asarray(err_tgt, float) <= widths))
    return {
        "q_src": float(q_src),
        "coverage_pct": float(100.0 * cov),
        "median_width": float(np.median(widths)),
        "mean_width": float(np.mean(widths)),
        "src_score_median": float(np.median(s_src)),
        "tgt_score_median": float(np.median(s_tgt)),
    }


def _fit_logistic_l2(x_std: np.ndarray, y: np.ndarray, reg_c: float = 0.5) -> tuple[np.ndarray, float]:
    """L2-regularized logistic regression solved with L-BFGS-B (pure SciPy)."""
    n_feat = x_std.shape[1]
    lam = 1.0 / reg_c

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[:n_feat], theta[n_feat]
        z = np.clip(x_std @ w + b, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * lam * np.dot(w, w))
        diff = p - y
        grad_w = x_std.T @ diff + lam * w
        grad_b = float(np.sum(diff))
        return loss, np.concatenate([grad_w, [grad_b]])

    res = minimize(nll_and_grad, np.zeros(n_feat + 1), jac=True, method="L-BFGS-B")
    return res.x[:n_feat], float(res.x[n_feat])


def weighted_conformal_transfer(
    s_src: np.ndarray,
    X_src: np.ndarray,
    X_tgt: np.ndarray,
    alpha: float = 0.10,
    clip_w: float = 20.0,
    reg_c: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    """Covariate-shift weighted conformal quantile using pure NumPy/SciPy logistic density ratio."""
    x_all = np.vstack([X_src, X_tgt]).astype(float)
    mu = np.mean(x_all, axis=0)
    sd = np.where(np.std(x_all, axis=0) > 1e-12, np.std(x_all, axis=0), 1.0)
    x_src_s = (X_src - mu) / sd
    x_tgt_s = (X_tgt - mu) / sd
    y_all = np.concatenate([np.zeros(len(X_src)), np.ones(len(X_tgt))])
    w_clf, b_clf = _fit_logistic_l2(np.vstack([x_src_s, x_tgt_s]), y_all, reg_c=reg_c)
    p_src = np.clip(1.0 / (1.0 + np.exp(-np.clip(x_src_s @ w_clf + b_clf, -40.0, 40.0))), 1e-3, 1.0 - 1e-3)
    p_tgt = np.clip(1.0 / (1.0 + np.exp(-np.clip(x_tgt_s @ w_clf + b_clf, -40.0, 40.0))), 1e-3, 1.0 - 1e-3)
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
        cdf = np.cumsum(w_ord / (w_sum + w_tgt[j]))
        idx = int(np.searchsorted(cdf, 1.0 - alpha))
        q_out[j] = float(s_ord[min(idx, len(s_ord) - 1)])
    return q_out, ess / float(len(X_src)), float(np.median(w_tgt))


def adaptive_conformal_inference(
    scores: np.ndarray,
    init_scores: np.ndarray,
    alpha: float = 0.10,
    gamma_aci: float = 0.05,
) -> dict[str, np.ndarray | float]:
    """Run online Adaptive Conformal Inference (Gibbs & Candes, 2021) over sequential event scores."""
    history = list(np.asarray(init_scores, dtype=float))
    stream = np.asarray(scores, dtype=float)
    alpha_t = float(alpha)
    covered = np.zeros(len(stream), dtype=bool)
    quantiles = np.zeros(len(stream), dtype=float)
    alphas = np.zeros(len(stream), dtype=float)
    for t, st in enumerate(stream):
        alphas[t] = alpha_t
        eff_alpha = float(np.clip(alpha_t, 0.0, 1.0))
        q_t = conformal_quantile(np.asarray(history), alpha=eff_alpha)
        quantiles[t] = q_t
        hit = bool(st <= q_t)
        covered[t] = hit
        err_t = 0.0 if hit else 1.0
        alpha_t = alpha_t + gamma_aci * (alpha - err_t)
        history.append(float(st))
    return {
        "coverage_pct": float(100.0 * np.mean(covered)),
        "covered": covered,
        "quantiles": quantiles,
        "alpha_trace": alphas,
    }
