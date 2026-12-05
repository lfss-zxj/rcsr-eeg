"""Ranking diagnostics: within-seed vs cross-view rank-set distances (Spearman,
Kendall, sign-flip, top-k Jaccard) with permutation p + FDR; the sign-flip
credible-transfer control (SCFR); and the per-target source-by-view interaction
F-test (Supplementary Table S1).
"""


from __future__ import annotations
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from saa import parse_file_3d, delta_from_A
from saa import parse_file_3d, delta_from_A, mu_from_delta, ppos_from_delta
import warnings
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats


# -------------------------
# basic utils
# -------------------------
def ensure_dir(p: str):
    if p and not os.path.exists(p):
        os.makedirs(p, exist_ok=True)


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks for ties."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            avg = 0.5 * (ranks[order[i]] + ranks[order[j]])
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return ranks


def _pearsonr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size < 2:
        return np.nan
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    da = np.sqrt(np.sum(a0 * a0))
    db = np.sqrt(np.sum(b0 * b0))
    if da == 0 or db == 0:
        return np.nan
    return float(np.sum(a0 * b0) / (da * db))


def spearmanr_safe(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if x.size < 2:
        return np.nan
    return _pearsonr(_rankdata(x), _rankdata(y))


def kendall_tau_b_safe(x: np.ndarray, y: np.ndarray) -> float:
    """Kendall tau-b with tie handling (O(n^2), n is small)."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    n = x.size
    if n < 2:
        return np.nan
    C = D = Tx = Ty = Txy = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                Txy += 1
                continue
            if dx == 0:
                Tx += 1
                continue
            if dy == 0:
                Ty += 1
                continue
            s = dx * dy
            if s > 0:
                C += 1
            elif s < 0:
                D += 1
    denom = np.sqrt((C + D + Tx) * (C + D + Ty))
    if denom == 0:
        return np.nan
    return float((C - D) / denom)


def bh_fdr(pvals: np.ndarray, alpha: float = 0.05):
    """Benjamini-Hochberg FDR. Returns (reject_mask, qvalues)."""
    pvals = np.asarray(pvals, dtype=float)
    m = pvals.size
    order = np.argsort(pvals)
    ranked = pvals[order]
    qvals = np.empty_like(ranked)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        q = ranked[i] * m / rank
        prev = min(prev, q)
        qvals[i] = prev
    qvals_full = np.empty_like(qvals)
    qvals_full[order] = qvals
    thresh = alpha * (np.arange(1, m + 1) / m)
    reject_ranked = ranked <= thresh
    reject = np.zeros(m, dtype=bool)
    if np.any(reject_ranked):
        kmax = np.max(np.where(reject_ranked)[0])
        reject[order[:kmax + 1]] = True
    return reject, qvals_full


# -------------------------
# build vectors: m_t^(v, k)
# -------------------------
def get_vec(D: np.ndarray, t: int, k: int) -> np.ndarray:
    """Vector over sources s != t for target t, seed k (NaN at t)."""
    v = D[t, :, k].copy()
    v[t] = np.nan
    return v


def compact_pair(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


# -------------------------
# distance definitions
# -------------------------
def dist_spearman(x: np.ndarray, y: np.ndarray) -> float:
    r = spearmanr_safe(x, y)
    return float(1.0 - r) if np.isfinite(r) else np.nan


def dist_kendall(x: np.ndarray, y: np.ndarray) -> float:
    r = kendall_tau_b_safe(x, y)
    return float(1.0 - r) if np.isfinite(r) else np.nan


def dist_sign_flip(x: np.ndarray, y: np.ndarray, eps: float = 0.0) -> float:
    """Sign-flip ratio; |val| < eps dimensions are dropped."""
    x, y = compact_pair(x, y)
    if x.size < 1:
        return np.nan
    if eps > 0:
        m = (np.abs(x) >= eps) & (np.abs(y) >= eps)
        x, y = x[m], y[m]
    if x.size < 1:
        return np.nan
    flips = (np.sign(x) != np.sign(y)).astype(float)
    return float(np.mean(flips))


def topk_set(x: np.ndarray, k: int, mode: str):
    """Indices of top-k largest (pos) or most negative (neg) finite values."""
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return set()
    kk = min(k, x.size)
    if kk <= 0:
        return set()
    if mode == "pos":
        idx = np.argsort(-x, kind="mergesort")[:kk]
    elif mode == "neg":
        idx = np.argsort(x, kind="mergesort")[:kk]
    else:
        raise ValueError("mode must be 'pos' or 'neg'")
    return set(map(int, idx))


def dist_topk_jaccard(x: np.ndarray, y: np.ndarray, k: int, mode: str) -> float:
    """1 - Jaccard(top-k set)."""
    x, y = compact_pair(x, y)
    A = topk_set(x, k=k, mode=mode)
    B = topk_set(y, k=k, mode=mode)
    if len(A) == 0 and len(B) == 0:
        return np.nan
    uni = len(A | B)
    if uni == 0:
        return np.nan
    return float(1.0 - len(A & B) / uni)


# -------------------------
# effect sizes + permutation test
# -------------------------
def common_language_P(d_view: np.ndarray, d_seed: np.ndarray) -> float:
    """P = Pr(d_view > d_seed), empirical over all pairs."""
    dv = np.asarray(d_view, dtype=float)
    ds = np.asarray(d_seed, dtype=float)
    dv = dv[np.isfinite(dv)]
    ds = ds[np.isfinite(ds)]
    if dv.size == 0 or ds.size == 0:
        return np.nan
    cnt = tot = 0
    for a in dv:
        for b in ds:
            tot += 1
            if a > b:
                cnt += 1
    return float(cnt / tot)


def perm_pvalue_median_view(vec_zs_list, vec_ea_list, dist_func,
                           dist_kwargs=None, alternative="greater"):
    """
    Exact permutation test: over each seed k, swap the (ZS_k, EA_k) identity.
    Statistic: median_k d(ZS_k, EA_k). Returns (obs_stat, p).
    """
    if dist_kwargs is None:
        dist_kwargs = {}
    K = len(vec_zs_list)
    if K == 0 or K != len(vec_ea_list):
        return np.nan, np.nan

    obs = []
    for k in range(K):
        d = dist_func(vec_zs_list[k], vec_ea_list[k], **dist_kwargs)
        if np.isfinite(d):
            obs.append(d)
    if not obs:
        return np.nan, np.nan
    obs_stat = float(np.median(obs))

    stats = []
    for mask in range(1 << K):
        ds = []
        for k in range(K):
            swap = (mask >> k) & 1
            a = vec_ea_list[k] if swap else vec_zs_list[k]
            b = vec_zs_list[k] if swap else vec_ea_list[k]
            d = dist_func(a, b, **dist_kwargs)
            if np.isfinite(d):
                ds.append(d)
        if ds:
            stats.append(float(np.median(ds)))
    stats = np.asarray(stats, dtype=float)
    if stats.size == 0:
        return obs_stat, np.nan

    if alternative == "greater":
        p = float((np.sum(stats >= obs_stat) + 1) / (stats.size + 1))
    elif alternative == "less":
        p = float((np.sum(stats <= obs_stat) + 1) / (stats.size + 1))
    else:
        center = np.median(stats)
        dev = abs(obs_stat - center)
        p = float((np.sum(np.abs(stats - center) >= dev) + 1) / (stats.size + 1))
    return obs_stat, p


# -------------------------
# plotting
# -------------------------
def plot_box_seed_vs_view(tag, metric_name, seed_dist_list, view_dist_list,
                          reject, out_png):
    T = len(seed_dist_list)
    positions = []
    data = []
    pos = 1
    mids = []
    for t in range(T):
        data.append(np.asarray(seed_dist_list[t], dtype=float))
        positions.append(pos)
        pos += 1
        data.append(np.asarray(view_dist_list[t], dtype=float))
        positions.append(pos)
        mids.append(0.5 * (positions[-2] + positions[-1]))
        pos += 2

    plt.figure(figsize=(max(10, T * 0.8), 4))
    plt.boxplot(data, positions=positions, widths=0.6)
    xt, xl = [], []
    for t in range(T):
        xt.append(mids[t])
        xl.append(str(t + 1))
        if reject[t]:
            top = np.nanmax(np.concatenate([data[2 * t], data[2 * t + 1]])
                            if data[2 * t].size and data[2 * t + 1].size else [0])
            plt.text(mids[t], top, "*", ha="center", va="bottom")
    plt.xticks(xt, xl)
    plt.xlabel("Target subject t")
    plt.ylabel(f"Distance: {metric_name}")
    plt.title(f"{tag}: seed(union) vs view(paired) distance (FDR*)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


# -------------------------
# main runner
# -------------------------
def run_all_metrics(
    tag: str,
    log_zs: str,
    log_ea: str,
    N: int,
    out_dir: str,
    K=None,
    alpha_fdr: float = 0.05,
    sign_eps: float = 0.0,
    topk_list=(1, 2, 3),
):
    """Run every registered distance metric and write per-target summaries + plots."""
    ensure_dir(out_dir)

    A_zs = parse_file_3d(log_zs, N=N, K=K, relative=False)
    A_ea = parse_file_3d(log_ea, N=N, K=K, relative=False)
    D_zs = delta_from_A(A_zs, exclude_diagonal=True, already_delta=False)
    D_ea = delta_from_A(A_ea, exclude_diagonal=True, already_delta=False)

    N1, _, Kz = np.asarray(D_zs).shape
    N2, _, Ke = np.asarray(D_ea).shape
    if N1 != N or N2 != N:
        raise ValueError("N mismatch between logs and config.")
    if Kz != Ke:
        raise ValueError(f"Seed mismatch: ZS K={Kz}, EA K={Ke}.")
    K = Kz

    metrics = [
        ("d_spearman", dist_spearman, {}, "greater"),
        ("d_kendall", dist_kendall, {}, "greater"),
        ("d_sign", dist_sign_flip, {"eps": sign_eps}, "greater"),
    ]
    for kk in topk_list:
        metrics.append((f"d_top{kk}_pos", dist_topk_jaccard,
                        {"k": kk, "mode": "pos"}, "greater"))
        metrics.append((f"d_top{kk}_neg", dist_topk_jaccard,
                        {"k": kk, "mode": "neg"}, "greater"))

    for metric_name, dist_func, dist_kwargs, alt in metrics:
        seed_union, view_paired = [], []
        seed_med = np.full(N, np.nan, float)
        view_med = np.full(N, np.nan, float)
        R = np.full(N, np.nan, float)
        P = np.full(N, np.nan, float)
        p_perm = np.full(N, np.nan, float)
        q_fdr = np.full(N, np.nan, float)
        reject = np.zeros(N, dtype=bool)

        for t in range(N):
            zs_vecs = [get_vec(D_zs, t, k) for k in range(K)]
            ea_vecs = [get_vec(D_ea, t, k) for k in range(K)]

            dv = [d for d in (dist_func(zs_vecs[k], ea_vecs[k], **dist_kwargs)
                              for k in range(K)) if np.isfinite(d)]
            dv = np.asarray(dv, dtype=float)

            ds = []
            for k1 in range(K):
                for k2 in range(k1 + 1, K):
                    for a, b in ((zs_vecs[k1], zs_vecs[k2]),
                                 (ea_vecs[k1], ea_vecs[k2])):
                        d = dist_func(a, b, **dist_kwargs)
                        if np.isfinite(d):
                            ds.append(d)
            ds = np.asarray(ds, dtype=float)

            seed_union.append(ds)
            view_paired.append(dv)
            if ds.size > 0:
                seed_med[t] = float(np.median(ds))
            if dv.size > 0:
                view_med[t] = float(np.median(dv))
            if np.isfinite(seed_med[t]) and seed_med[t] > 0 and np.isfinite(view_med[t]):
                R[t] = float(view_med[t] / seed_med[t])
            P[t] = common_language_P(dv, ds)
            _, p = perm_pvalue_median_view(zs_vecs, ea_vecs,
                                           dist_func=dist_func, dist_kwargs=dist_kwargs,
                                           alternative=alt)
            p_perm[t] = p

        finite = np.isfinite(p_perm)
        if np.any(finite):
            rej_sub, q_sub = bh_fdr(p_perm[finite], alpha=alpha_fdr)
            reject[finite] = rej_sub
            q_fdr[finite] = q_sub

        out_txt = os.path.join(out_dir, f"{tag}_{metric_name}_summary.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(f"tag={tag}\nmetric={metric_name}\nN={N}\nK={K}\n")
            f.write(f"alpha(FDR)={alpha_fdr}\nsign_eps={sign_eps}\n"
                    f"topk_list={list(topk_list)}\n\n")
            f.write("t\tseed_med\tview_med\tR=view/seed\tP=Pr(view>seed)\t"
                    "p_perm\tq_fdr\treject\n")
            for t in range(N):
                f.write(f"{t + 1}\t{seed_med[t]:.6g}\t{view_med[t]:.6g}\t{R[t]:.6g}\t"
                        f"{P[t]:.6g}\t{p_perm[t]:.6g}\t{q_fdr[t]:.6g}\t{int(reject[t])}\n")

        out_png = os.path.join(out_dir, f"{tag}_{metric_name}_box.png")
        plot_box_seed_vs_view(tag, metric_name, seed_union, view_paired, reject, out_png)
        print("[OK]", metric_name, "->", out_txt)


# ====================== scfr  ================================================

def analyze_credible_transfer_and_fp_control(file_zs, file_ea, N, dataset_name,
                                             n_perms=1000):
    """Credible-identification + false-positive (sign-flip) control.

    Reads the ZS / EA SAA logs and returns, per threshold, the credible counts
    plus the permutation flip rate (p, CI) under the null.
    """
    a_zs = parse_file_3d(file_zs, N=N, relative=False)
    a_ea = parse_file_3d(file_ea, N=N, relative=False)

    d_zs = delta_from_A(a_zs, exclude_diagonal=True)
    d_ea = delta_from_A(a_ea, exclude_diagonal=True)

    mu_zs, mu_ea = mu_from_delta(d_zs), mu_from_delta(d_ea)
    p_zs, p_ea = ppos_from_delta(d_zs), ppos_from_delta(d_ea)

    valid_mask = ~np.isnan(mu_zs) & ~np.isnan(mu_ea)
    total_valid = int(np.sum(valid_mask))

    # Permutation null: within each pair, shuffle the view labels across seeds.
    d_pooled = np.concatenate([d_zs, d_ea], axis=2)
    K = d_zs.shape[2]
    null_p_z, null_mu_z, null_p_e, null_mu_e = [], [], [], []

    np.random.seed(42)
    for _ in range(n_perms):
        idx = np.random.rand(*d_pooled.shape).argsort(axis=2)
        d_z_null = np.take_along_axis(d_pooled, idx[:, :, :K], axis=2)
        d_e_null = np.take_along_axis(d_pooled, idx[:, :, K:], axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            null_mu_z.append(np.nanmean(d_z_null, axis=2))
            null_mu_e.append(np.nanmean(d_e_null, axis=2))
            vz = np.isfinite(d_z_null)
            null_p_z.append(np.sum((d_z_null > 0) & vz, axis=2) / np.sum(vz, axis=2))
            ve = np.isfinite(d_e_null)
            null_p_e.append(np.sum((d_e_null > 0) & ve, axis=2) / np.sum(ve, axis=2))

    print(f"========== {dataset_name}: credible transfer & FP control ==========")
    print(f"valid pairs (off-diagonal): {total_valid}\n")

    def get_credible_category(p, mu):
        cat = np.zeros_like(p)
        cat[(p > thr - 1e-5) & (mu > 0)] = 1     # credible positive transfer
        cat[(p < (1.0 - thr) + 1e-5) & (mu < 0)] = -1  # credible negative transfer
        return cat

    results = {}
    for thr in [0.6, 0.8, 1.0]:
        cat_zs = get_credible_category(p_zs, mu_zs)
        cat_ea = get_credible_category(p_ea, mu_ea)

        credible_pos = int(np.sum((cat_zs == 1) & (cat_ea == 1) & valid_mask))
        credible_neg = int(np.sum((cat_zs == -1) & (cat_ea == -1) & valid_mask))
        credible_flip = int(np.sum((cat_zs * cat_ea == -1) & valid_mask))
        fp_risk_zone = int(np.sum(((cat_zs == 0) | (cat_ea == 0)) & valid_mask))
        actual_flip_rate = credible_flip / total_valid

        null_flip_counts = []
        for i in range(n_perms):
            c_z = get_credible_category(null_p_z[i], null_mu_z[i])
            c_e = get_credible_category(null_p_e[i], null_mu_e[i])
            null_flip_counts.append(int(np.sum((c_z * c_e == -1) & valid_mask)))
        null_flip_counts = np.array(null_flip_counts)
        null_mean_rate = float(np.mean(null_flip_counts) / total_valid)
        p_value = float(np.sum(null_flip_counts >= credible_flip) / n_perms)
        ci_95 = float(np.percentile(null_flip_counts, 95) / total_valid * 100)

        print(f"> threshold = {thr:.1f} (at least {int(thr * 5)}/5 seeds same sign)")
        print(f"  credible pos: {credible_pos} ({credible_pos / total_valid * 100:.1f}%)")
        print(f"  credible neg: {credible_neg} ({credible_neg / total_valid * 100:.1f}%)")
        print(f"  credible flip: {credible_flip} ({actual_flip_rate * 100:.1f}%)")
        print(f"  FP-risk zone: {fp_risk_zone} ({fp_risk_zone / total_valid * 100:.1f}%)")
        print(f"  [null] expected flip: {null_mean_rate * 100:.2f}% "
              f"(95% CI upper: {ci_95:.2f}%) | p = {p_value:.4f}")
        verdict = "significant" if p_value < 0.05 else "not significant"
        print(f"  [verdict] {verdict}\n" + "-" * 75)

        results[thr] = dict(credible_pos=credible_pos, credible_neg=credible_neg,
                            credible_flip=credible_flip, fp_risk_zone=fp_risk_zone,
                            flip_rate=actual_flip_rate, null_mean_rate=null_mean_rate,
                            p_value=p_value, ci_95=ci_95)
    print("\n")
    return results


# ====================== interaction  =========================================

warnings.filterwarnings("ignore")


def _bh(pvals):
    """Benjamini-Hochberg adjusted p-values (monotone, within one dataset)."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty_like(adj)
    out[order] = adj
    return out


def _fit(md):
    for meth in ["lbfgs", "bfgs"]:
        try:
            return md.fit(reml=True, method=meth, maxiter=2000, disp=False), meth
        except Exception:
            continue
    return None, None


def run_interaction_test(mat_A, mat_B, name_A="ZS", name_B="EA"):
    """Per-target source-by-view interaction F-test (Supplementary S1).

    Inputs are (N, N, K) contribution matrices (diagonal = FULL accuracy); A is
    the reference level. Returns one row per target: n_inter, F, df1, df2, p,
    fit_method.
    """
    N, _, K = mat_A.shape
    # The interaction is coded with the SAME Method reference (name_A) as the
    # main effect, giving exactly M-1 terms (one per non-reference removed
    # source): the valid rank of the pure-interaction constraint
    # H0: delta_1 = ... = delta_M (view effect uniform across removed sources).
    # A mismatched Method coding would give M terms / df1=M.
    formula = (f"Acc_excl ~ C(Method, Treatment(reference='{name_A}')) "
               f"+ Acc_full + C(Removed) "
               f"+ C(Method, Treatment(reference='{name_A}')):C(Removed)")

    records = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            for k in range(K):
                for name, mat in [(name_A, mat_A), (name_B, mat_B)]:
                    records.append({
                        "Method": name, "Target": i + 1, "Removed": j + 1,
                        "Seed": k, "Group_ID": f"{name}_{k}",
                        "Acc_excl": mat[i, j, k], "Acc_full": mat[i, i, k],
                    })
    df = pd.DataFrame(records)

    rows = []
    for t in range(1, N + 1):
        sub = df[df["Target"] == t]
        md = smf.mixedlm(formula, sub, groups=sub["Group_ID"])
        m, meth = _fit(md)
        row = {"Target": t, "n_inter": np.nan, "F": np.nan,
               "df1": np.nan, "df2": np.nan, "p": np.nan, "fit_method": meth or "err"}
        if m is None:
            rows.append(row)
            continue
        pidx = list(m.params.index)
        inter = [p for p in pidx if "C(Method" in p and "C(Removed)" in p]
        row["n_inter"] = len(inter)
        if inter:
            idx = [pidx.index(p) for p in inter]
            b = m.params.values[idx]
            V = m.cov_params().values[np.ix_(idx, idx)]
            try:
                Vinv = np.linalg.inv(V)
            except np.linalg.LinAlgError:
                Vinv = np.linalg.pinv(V)  # rank-deficient interaction block
            F = float(b @ Vinv @ b) / len(inter)
            df1 = len(inter)
            df2 = int(m.df_resid)
            p = 1.0 - stats.f.cdf(F, df1, df2)
            row.update({"F": F, "df1": df1, "df2": df2, "p": p})
        rows.append(row)

    out = pd.DataFrame(rows)

    print("=" * 90)
    print(f"Source-by-view interaction F-test ({name_B} vs {name_A}) | "
          f"df1 = M-1 = N-2 = {N - 2} (M = N-1 sources)")
    print("-" * 90)
    print(f"{'Target':<7} | {'n_inter':<8} | {'F':<8} | {'df':<12} | {'p':<12} | method")
    print("-" * 90)
    for r in out.itertuples(index=False):
        df_str = f"{int(r.df1)},{int(r.df2)}" if np.isfinite(r.df1) else "n/f"
        p_str = f"{r.p:.4f}" if np.isfinite(r.p) else "-"
        f_str = f"{r.F:.3f}" if np.isfinite(r.F) else "-"
        print(f"{r.Target:<7} | {int(r.n_inter) if np.isfinite(r.n_inter) else '-':<8} | "
              f"{f_str:<8} | {df_str:<12} | {p_str:<12} | {r.fit_method}")
    print("-" * 90)

    valid = out[np.isfinite(out["p"])].copy()
    n_fitted, n_notfitted = len(valid), N - len(valid)
    if n_fitted:
        valid["q_bh"] = _bh(valid["p"].to_numpy())
        n_sig_raw = int((valid["p"] < 0.05).sum())
        n_sig_bh = int((valid["q_bh"] < 0.05).sum())
        valid["Sig"] = np.where(valid["p"] < 0.05, "Yes", "No")
        out.loc[valid.index, "q_bh"] = valid["q_bh"].to_numpy()
        out.loc[valid.index, "Sig"] = valid["Sig"].to_numpy()
        print(f"fitted targets        = {n_fitted}/{N}   (not fitted = {n_notfitted})")
        print(f"significant p<0.05    = {n_sig_raw}/{n_fitted}")
        print(f"significant BH q<0.05 = {n_sig_bh}/{n_fitted}   "
              f"(unchanged after correction: {n_sig_bh == n_sig_raw})")
    print("=" * 90)
    return out
