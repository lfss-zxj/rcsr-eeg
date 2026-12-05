"""Per-target mixed-effects view effect (S5/S6) + the matched factor-control
table with TOST (main-text control table, Supplementary Table S6).
"""


from __future__ import annotations
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from saa import parse_file_3d, delta_from_A
from data_loader import DATASET_N
import saa, regret
import warnings
import sys
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


# -------------------------
# helpers on delta tensors
# -------------------------
def _mu(D):
    return np.nanmean(D, axis=2)


def _sources(t, N):
    return [s for s in range(N) if s != t]


def _topk(mu_row, k):
    s = np.argsort(-mu_row, kind="mergesort")[:k]
    return set(int(i) for i in s)


def rho_vs(D_a, D_b):
    """
    Mean per-seed paired Spearman of the contribution vectors (A vs B),
    averaged over seeds and targets. (Matches the paper's cross-view rho.)
    """
    N, _, K = D_a.shape
    rhos = []
    for t in range(N):
        s = _sources(t, N)
        per_seed = []
        for k in range(K):
            a, b = D_a[t, s, k], D_b[t, s, k]
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() >= 3:
                r, _ = spearmanr(a[m], b[m])
                if np.isfinite(r):
                    per_seed.append(float(r))
        if per_seed:
            rhos.append(float(np.mean(per_seed)))
    return float(np.mean(rhos)) if rhos else np.nan


def jaccard_overlap_vs(D_a, D_b, kk=1):
    """
    Mean per-seed top-kk source-set overlap fraction (A vs B), over seeds and
    targets. With kk=1 this is the fraction of (target, seed) for which the
    single most-contributing source is the same across the two views.
    """
    N, _, K = D_a.shape
    over = []
    for t in range(N):
        s = _sources(t, N)
        per_seed = []
        for k in range(K):
            A = _topk(D_a[t, s, k], kk)
            B = _topk(D_b[t, s, k], kk)
            if len(A | B) > 0:
                per_seed.append(len(A & B) / len(A | B))
        if per_seed:
            over.append(float(np.mean(per_seed)))
    return float(np.mean(over)) if over else np.nan


def rho_within_seed(D, k):
    """Within-seed ranking reliability: mean Spearman over seed pairs & targets."""
    N, _, K = D.shape
    rhos = []
    for t in range(N):
        s = _sources(t, N)
        pair = []
        for k1 in range(K):
            for k2 in range(k1 + 1, K):
                a, b = D[t, s, k1], D[t, s, k2]
                m = np.isfinite(a) & np.isfinite(b)
                if m.sum() >= 3:
                    r, _ = spearmanr(a[m], b[m])
                    if np.isfinite(r):
                        pair.append(float(r))
        if pair:
            rhos.append(float(np.mean(pair)))
    return float(np.mean(rhos)) if rhos else np.nan


def jaccard_within_seed(D, kk=1):
    """Within-seed top-kk overlap: mean over seed pairs & targets (kk=1 default)."""
    N, _, K = D.shape
    over = []
    for t in range(N):
        s = _sources(t, N)
        pair = []
        for k1 in range(K):
            for k2 in range(k1 + 1, K):
                A = _topk(D[t, s, k1], kk)
                B = _topk(D[t, s, k2], kk)
                if len(A | B) > 0:
                    pair.append(len(A & B) / len(A | B))
        if pair:
            over.append(float(np.mean(pair)))
    return float(np.mean(over)) if over else np.nan


def ve_count(mat_vs, mat_ref, ref_name, vs_name):
    """# targets where the per-target LMM view effect (vs ref) is FDR-significant."""
    df = run_robust_lmm_analysis(mat_ref, mat_vs,
                                     name_A=ref_name, name_B=vs_name)
    return int((df["Sig"] == "Yes").sum())


def regret_crossview(datas, labels, name, ea_topk, v_topk, chans, samples,
                     nb_classes, base_seed, k_seeds, num_epochs, batch_size, lr,
                     print_every, last_w, max_targets=None):
    """
    Regret(V -> EA) = mean_t [ Acc(EA, EA_topk[t]) - Acc(EA, V_topk[t]) ].
    Both trained under EA; only the source set (the row's ranking) differs.
    """
    from data_loader import apply_view
    P = datas.shape[0]
    datas_ea = apply_view(datas, "ea")
    targets = range(P) if max_targets is None else range(min(max_targets, P))
    vals = []
    for t in targets:
        acc_own = regret._run_one_condition(
            "ea", datas_ea, labels, t, ea_topk[t], "EA_topk@EA",
            chans, samples, nb_classes, base_seed, k_seeds, num_epochs,
            batch_size, lr, print_every, last_w)["mean_lastW"]
        acc_v = regret._run_one_condition(
            "ea", datas_ea, labels, t, v_topk[t], "V_topk@EA",
            chans, samples, nb_classes, base_seed, k_seeds, num_epochs,
            batch_size, lr, print_every, last_w)["mean_lastW"]
        vals.append(acc_own - acc_v)
    return float(np.mean(vals)) if vals else np.nan


# -------------------------
# TOST (white-vs-ZS vs EA-vs-ZS equivalence)
# -------------------------
def tost_white_vs_ea(D_white, D_ea, D_zs, delta: float = 0.05) -> dict:
    """
    TOST on the per-target Spearman difference
    rho(white vs ZS) - rho(EA vs ZS), seed-averaged per target.
    Two one-sided tests at alpha = 0.05 with margin +-delta; reports the
    95% CI of the mean difference and p_tost = max(p1, p2).
    """
    from scipy import stats
    N, _, K = D_white.shape
    diffs = []
    for t in range(N):
        s = _sources(t, N)
        rw, re = [], []
        for k in range(K):
            z = D_zs[t, s, k]
            m = np.isfinite(D_white[t, s, k]) & np.isfinite(z)
            if m.sum() >= 3:
                r, _ = spearmanr(D_white[t, s, k][m], z[m])
                if np.isfinite(r):
                    rw.append(float(r))
            m = np.isfinite(D_ea[t, s, k]) & np.isfinite(z)
            if m.sum() >= 3:
                r, _ = spearmanr(D_ea[t, s, k][m], z[m])
                if np.isfinite(r):
                    re.append(float(r))
        if rw and re:
            diffs.append(float(np.mean(rw) - np.mean(re)))
    d = np.asarray(diffs)
    n = int(d.size)
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(n))
    tc = float(stats.t.ppf(0.975, n - 1))
    lo, hi = m - tc * se, m + tc * se
    p1 = float(1.0 - stats.t.cdf((m + delta) / se, n - 1))
    p2 = float(stats.t.cdf((m - delta) / se, n - 1))
    return {
        "n_targets": n, "mean_diff": m, "se": se,
        "ci95_lo": lo, "ci95_hi": hi,
        "p1_mu_gt_neg_delta": p1, "p2_mu_lt_pos_delta": p2,
        "p_tost": max(p1, p2), "delta": delta,
        "equivalent": bool(lo > -delta and hi < delta),
    }


# -------------------------
# table assembly
# -------------------------
def factor_table(
    dataset: str,
    log_dir: str,
    out_csv: str,
    k_top: int = 4,
    base_seed: int = 42,
    k_seeds: int = 5,
    num_epochs: int = 300,
    batch_size: int = 72,
    lr: float = 1e-3,
    print_every: int = 30,
    last_w: int = 30,
    max_simple: int | None = None,
    max_targets: int = None,
    jaccard_k: int | None = None,
):
    """Assemble the matched factor-control table for one dataset.

    Expects SAA logs ``{name}_zs.txt`` / ``{name}_{view}.txt`` in ``log_dir``
    (produce with ``run.py saa``). Rank agreement is vs ZS under
    matched seeds; the Jaccard column uses ``jaccard_k = floor((N-1)/4)`` by
    default (2/3/3 for the three datasets, matching Table 1). Regret is
    evaluated under EA: each row's top-``k_top`` set is retrained under EA and
    compared with the EA-ranked set (paper budget K_sel=4).
    """
    from data_loader import load_dataset, DATASET_MODEL

    name = dataset.upper()
    P = DATASET_N[name]
    chans = DATASET_MODEL[name]["chans"]
    samples = DATASET_MODEL[name]["samples"]
    nb_classes = DATASET_MODEL[name]["nb_classes"]
    log = lambda v: os.path.join(log_dir, f"{name.lower()}_{v}.txt")

    A = {v: np.array(parse_file_3d(log(v), N=P, relative=False), dtype=float)
         for v in ["zs", "centering", "rescale", "whitendecorr", "white", "ea"]}
    D = {v: delta_from_A(A[v], exclude_diagonal=True) for v in A}
    K = D["zs"].shape[2]
    kk = (P - 1) // 4 if jaccard_k is None else jaccard_k  # Table 1 budget

    datas, labels = load_dataset(name, max_simple=max_simple, base_seed=base_seed)
    saa.set_device()
    ea_topk, _ = regret.topk_sources_from_log(log("ea"), N=P, K_top=k_top)
    topk = {v: regret.topk_sources_from_log(log(v), N=P, K_top=k_top)[0]
            for v in ["zs", "centering", "rescale", "whitendecorr", "white"]}

    n_targets = P if max_targets is None else min(max_targets, P)

    rows = []
    # seed-ref (pooled ZS+EA within-seed reference, matching Table 1 baseline)
    rows.append({
        "row": "seed-ref",
        "rho_vs_ZS": rho_within_seed(D["zs"], K),
        "jaccard_vs_ZS": (jaccard_within_seed(D["zs"], kk)
                          + jaccard_within_seed(D["ea"], kk)) / 2,
        "view_effect": "0/" + str(n_targets),
        "regret_to_EA": 0.0,
    })

    for v in ["centering", "rescale", "whitendecorr", "white"]:
        rows.append({
            "row": v,
            "rho_vs_ZS": rho_vs(D[v], D["zs"]),
            "jaccard_vs_ZS": jaccard_overlap_vs(D[v], D["zs"], kk),
            "view_effect": f"{ve_count(A[v], A['zs'], 'ZS', v)}/{n_targets}",
            "regret_to_EA": regret_crossview(
                datas, labels, name, ea_topk, topk[v], chans, samples, nb_classes,
                base_seed, k_seeds, num_epochs, batch_size, lr, print_every, last_w,
                max_targets=max_targets),
        })

    # EA full-contrast row (its regret is the full ZS -> EA contrast)
    rows.append({
        "row": "EA",
        "rho_vs_ZS": rho_vs(D["ea"], D["zs"]),
        "jaccard_vs_ZS": jaccard_overlap_vs(D["ea"], D["zs"], kk),
        "view_effect": f"{ve_count(A['ea'], A['zs'], 'ZS', 'EA')}/{n_targets}",
        "regret_to_EA": regret_crossview(
            datas, labels, name, ea_topk, topk["zs"], chans, samples, nb_classes,
            base_seed, k_seeds, num_epochs, batch_size, lr, print_every, last_w,
            max_targets=max_targets),
    })

    df = pd.DataFrame(rows)
    tost = tost_white_vs_ea(D["white"], D["ea"], D["zs"])
    print("\n" + "=" * 78)
    print(f"Matched factor-control table | dataset={name} | "
          f"k_top={k_top} | jaccard_k={kk}")
    print("-" * 78)
    print(f"TOST (white-vs-ZS vs EA-vs-ZS, margin +/-%.2f): "
          % tost["delta"], end="")
    print(f"mean_diff={tost['mean_diff']:.4f}  95% CI [{tost['ci95_lo']:.4f}, "
          f"{tost['ci95_hi']:.4f}]  p_tost={tost['p_tost']:.4f}  "
          f"equivalent={tost['equivalent']}")
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        print(df.to_string(index=False))
    print("=" * 78)

    out_dir = os.path.dirname(os.path.abspath(out_csv))
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {os.path.abspath(out_csv)}")
    pd.DataFrame([tost]).to_csv(
        os.path.splitext(out_csv)[0] + "_tost.csv", index=False,
        encoding="utf-8-sig")
    return df


# ====================== lmm  =================================================

warnings.filterwarnings("ignore")


def run_robust_lmm_analysis(mat_A, mat_B, name_A="ZS", name_B="EA"):
    """Per-target LMM view-effect analysis.

    Inputs are (N, N, K) contribution matrices (diagonal = FULL accuracy); A is
    the reference level. Returns one row per target: beta_view, CI, SE, Raw_p,
    FDR_q, Sig.
    """
    N, _, K = mat_A.shape

    records = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            for k in range(K):
                records.append({
                    "Method": name_A, "Target": i + 1, "Removed": j + 1,
                    "Seed": k, "Group_ID": f"{name_A}_{k}",
                    "Acc_excl": mat_A[i, j, k], "Acc_full": mat_A[i, i, k],
                })
                records.append({
                    "Method": name_B, "Target": i + 1, "Removed": j + 1,
                    "Seed": k, "Group_ID": f"{name_B}_{k}",
                    "Acc_excl": mat_B[i, j, k], "Acc_full": mat_B[i, i, k],
                })
    df = pd.DataFrame(records)

    formula = f"Acc_excl ~ C(Method, Treatment(reference='{name_A}')) + Acc_full + C(Removed)"
    exact_method_key = f"C(Method, Treatment(reference='{name_A}'))[T.{name_B}]"

    print("=" * 105)
    print("LMM view-effect analysis (per target) + FDR")
    print(f"formula: {formula}")
    print("random effect: Intercept | Group_ID (Method x Seed nested)")
    print("-" * 105)

    lmm_results = []
    for target_id in range(1, N + 1):
        sub_df = df[df["Target"] == target_id]
        try:
            md = smf.mixedlm(formula, sub_df, groups=sub_df["Group_ID"])
            try:
                mdf = md.fit(reml=True, method="lbfgs", maxiter=2000, disp=False)
            except Exception:
                mdf = md.fit(reml=True, method="bfgs", maxiter=2000, disp=False)

            if exact_method_key not in mdf.params:
                raise KeyError(f"Fixed-effect key not found: '{exact_method_key}'")

            beta = mdf.params[exact_method_key]
            se = mdf.bse[exact_method_key]
            pval = mdf.pvalues[exact_method_key]
            ci_l = mdf.conf_int().loc[exact_method_key, 0]
            ci_u = mdf.conf_int().loc[exact_method_key, 1]
            lmm_results.append({
                "Target": target_id, "Beta": beta, "SE": se,
                "CI_lower": ci_l, "CI_upper": ci_u, "Raw_p": pval,
            })
        except Exception as e:
            print(f"[warn] Target {target_id} LMM fit failed: "
                  f"{type(e).__name__}: {e}", file=sys.stderr)
            lmm_results.append({
                "Target": target_id, "Beta": np.nan, "SE": np.nan,
                "CI_lower": np.nan, "CI_upper": np.nan, "Raw_p": np.nan,
            })

    valid_pvals = [r["Raw_p"] for r in lmm_results if not np.isnan(r["Raw_p"])]
    if valid_pvals:
        reject_lmm, lmm_fdr_pvals, _, _ = multipletests(
            valid_pvals, alpha=0.05, method="fdr_bh")
    else:
        reject_lmm, lmm_fdr_pvals = [], []

    print(f"{'Target':<7} | {'beta_view':<12} | {'95% CI':<24} | {'SE':<8} | "
          f"{'Raw p':<10} | {'FDR q':<10} | Sig(q<0.05)")
    print("-" * 105)

    final_table = []
    valid_idx = 0
    for res in lmm_results:
        target = res["Target"]
        raw_p = res["Raw_p"]
        if np.isnan(raw_p):
            print(f"{target:<7} | {'Error':<12} | {'-':<24} | {'-':<8} | {'-':<10} | {'-':<10} | -")
            final_table.append({"Target": target, "beta_view": np.nan,
                                "CI_lower": np.nan, "CI_upper": np.nan,
                                "SE": np.nan, "Raw_p": np.nan, "FDR_q": np.nan, "Sig": "-"})
        else:
            fdr_q = lmm_fdr_pvals[valid_idx]
            sig = "Yes" if reject_lmm[valid_idx] else "No"
            print(f"{target:<7} | {res['Beta']:<12.5f} | "
                  f"[{res['CI_lower']:8.5f}, {res['CI_upper']:8.5f}] | "
                  f"{res['SE']:<8.5f} | {raw_p:<10.3e} | {fdr_q:<10.3e} | {sig}")
            final_table.append({"Target": target, "beta_view": res["Beta"],
                                "CI_lower": res["CI_lower"], "CI_upper": res["CI_upper"],
                                "SE": res["SE"], "Raw_p": raw_p, "FDR_q": fdr_q, "Sig": sig})
            valid_idx += 1
    print("=" * 105)

    return pd.DataFrame(final_table)
