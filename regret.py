# -*- coding: utf-8 -*-
"""
Cross-view top-k regret.

From the SAA logs of a reference view (ZS) and a comparison view (EA), each
target's top-K most-contributing sources are identified per view (by the seed-
mean delta ``mu[t, s]``). Sources are then used to train under (a) their own
view (within-view) and (b) the other view (cross-view). The regret of a
cross-view transfer is the accuracy gap versus training under the same view
with that view's own top-K.

This isolates how much of the view effect is due to *which* sources a view
ranks highest, versus the view transform itself.
"""

from __future__ import annotations

import csv
import os

import numpy as np
import pandas as pd

from data_loader import load_dataset, DATASET_MODEL, DATASET_N
from data_loader import apply_view
from saa import parse_file_3d, delta_from_A
import saa


def train_test_from_sources(datas, labels, target_i: int, src_list: list):
    """Build (train, test) from an explicit source list (0-based, excludes target)."""
    p, r, *oth = datas.shape
    assert target_i not in src_list, "src_list must not include target"
    assert len(src_list) >= 1, "need at least 1 source"
    train_data = datas[src_list].reshape(len(src_list) * r, *oth)
    train_label = labels[src_list].reshape(len(src_list) * r)
    return train_data, datas[target_i], train_label, labels[target_i]


def topk_sources_from_log(log_path: str, N: int, K_top: int):
    """
    log -> A (N, N, K) -> D = FULL - OUT_s -> MU = mean_k D.
    Returns (topk, MU): topk[t] = top-K source indices (0-based) for target t.
    """
    A = np.array(parse_file_3d(log_path, N=N, relative=False), dtype=float)
    D = delta_from_A(A, exclude_diagonal=True, already_delta=False)
    MU = np.nanmean(D, axis=2)
    topk = {}
    for t in range(N):
        cand = []
        for s in range(N):
            if s == t:
                continue
            val = MU[t, s]
            if np.isfinite(val):
                cand.append((s, float(val)))
        cand.sort(key=lambda x: x[1], reverse=True)
        topk[t] = [s for s, _ in cand[:K_top]]
    return topk, MU


def full_from_log(log_path: str, N: int):
    """Diagonal (FULL) seed-mean accuracy per target (1-based keys)."""
    A = np.array(parse_file_3d(log_path, N=N, relative=False), dtype=float)
    full_mu = np.nanmean(A, axis=2)
    return {t + 1: float(full_mu[t, t]) for t in range(N)}


def _run_one_condition(view_name, datas_view, labels, target_i, src_list, tag,
                       chans, samples, nb_classes, base_seed, k_seeds,
                       num_epochs, batch_size, lr, print_every, last_w):
    tr_d, te_d, tr_y, te_y = train_test_from_sources(datas_view, labels, target_i, src_list)
    mean_acc, std_acc, _, _, seeds = saa.eval_k_seeds(
        tr_d, tr_y, te_d, te_y, chans, samples, nb_classes,
        base_seed=base_seed, k=k_seeds, num_epochs=num_epochs,
        batch_size=batch_size, lr=lr, print_every=print_every, last_w=last_w,
    )
    return {
        "view_train": view_name,
        "target": target_i + 1,
        "tag": tag,
        "n_src": len(src_list),
        "src_list_1based": ",".join(str(s + 1) for s in src_list),
        "mean_lastW": float(mean_acc),
        "std_lastW": float(std_acc),
        "seed_list": ",".join(str(x) for x in seeds),
    }


def _saa_topk(view_data, labels, roster, rank_d, rank_y, k_top, chans, samples,
              nb_classes, base_seed, k_seeds, num_epochs, batch_size, lr,
              print_every, last_w):
    """
    On-the-fly source-ablation ranking: FULL + leave-one-SUBJECT-out, evaluated
    on the target's ``rank_d`` trials. Returns (topk_rows, topk_ids).
    ``roster`` is a list of (subject_id, rows) for the source subjects.
    """
    C, T = view_data.shape[2], view_data.shape[3]

    def _acc(rows):
        tr_d = view_data[rows].reshape(-1, C, T)
        tr_y = labels[rows].reshape(-1)
        return saa.eval_k_seeds(
            tr_d, tr_y, rank_d, rank_y, chans, samples, nb_classes,
            base_seed, k_seeds, num_epochs, batch_size, lr, print_every, last_w,
        )[0]

    all_rows = [r for _, rows in roster for r in rows]
    full_acc = _acc(all_rows)
    deltas = {}
    for subj_id, rows in roster:
        out_rows = [r for r in all_rows if r not in rows]
        deltas[subj_id] = full_acc - _acc(out_rows)
    topk_ids = sorted(deltas, key=deltas.get, reverse=True)[:k_top]
    topk_rows = [r for sid, rows in roster if sid in topk_ids for r in rows]
    return topk_rows, topk_ids


def _topk_acc(view_data, labels, topk_rows, eval_d, eval_y, chans, samples,
              nb_classes, base_seed, k_seeds, num_epochs, batch_size, lr,
              print_every, last_w):
    """Train on the selected source rows; evaluate on the held-out target trials."""
    C, T = view_data.shape[2], view_data.shape[3]
    tr_d = view_data[topk_rows].reshape(-1, C, T)
    tr_y = labels[topk_rows].reshape(-1)
    return saa.eval_k_seeds(
        tr_d, tr_y, eval_d, eval_y, chans, samples, nb_classes,
        base_seed, k_seeds, num_epochs, batch_size, lr, print_every, last_w,
    )[0]


def _build_target_specs(name, datas, labels, protocol):
    """Per-target spec: source roster + the target's ranking / evaluation trials."""
    P, R = datas.shape[0], datas.shape[1]
    specs = []
    if name == "SEED" and protocol == "session":
        # datas is the full 3-session cache (45 rows = 15 subjects x 3 days);
        # rank on day-1, evaluate on days 2-3.
        for i in range(15):
            rows = [3 * i, 3 * i + 1, 3 * i + 2]
            roster = [(j, [3 * j, 3 * j + 1, 3 * j + 2]) for j in range(15) if j != i]
            eval_d = np.concatenate([datas[3 * i + 1], datas[3 * i + 2]], axis=0)
            eval_y = np.concatenate([labels[3 * i + 1], labels[3 * i + 2]], axis=0)
            specs.append(dict(id=i + 1, roster=roster,
                              rank_d=datas[3 * i], rank_y=labels[3 * i],
                              eval_d=eval_d, eval_y=eval_y))
        return specs

    if protocol == "full-sample":
        rank_idx = eval_idx = None
    elif protocol == "split-half":
        h = R // 2
        rank_idx, eval_idx = np.arange(h), np.arange(h, R)
    elif protocol == "session":
        # BCICIV-2a: data is session-concatenated -> session 1 -> session 2.
        h = R // 2
        rank_idx, eval_idx = np.arange(h), np.arange(h, R)
    else:
        raise ValueError(f"protocol '{protocol}' not supported for {name}")

    for t in range(P):
        rd = datas[t] if rank_idx is None else datas[t][rank_idx]
        ry = labels[t] if rank_idx is None else labels[t][rank_idx]
        ed = datas[t] if eval_idx is None else datas[t][eval_idx]
        ey = labels[t] if eval_idx is None else labels[t][eval_idx]
        roster = [(s, [s]) for s in range(P) if s != t]
        specs.append(dict(id=t + 1, roster=roster, rank_d=rd, rank_y=ry,
                          eval_d=ed, eval_y=ey))
    return specs


def _summarize_regret(df, protocol, name):
    print("=" * 78)
    print(f"top-{df.attrs['k_top']} regret | {name} | protocol={protocol} | "
          f"K_sel={df.attrs['k_top']}")
    for col in ["regret_ZS->EA", "regret_EA->ZS"]:
        vals = df[col].to_numpy()
        print(f"  {col:14s}: mean={vals.mean():.4f}  "
              f"(#positive={int((vals > 0).sum())}/{len(vals)})")
    print("=" * 78)


def run_topk_regret(
    dataset: str,
    k_top: int,
    out_csv: str,
    protocol: str = "full-sample",
    zs_log: str = None,
    ea_log: str = None,
    base_seed: int = 42,
    k_seeds: int = 5,
    num_epochs: int = 300,
    batch_size: int = 72,
    lr: float = 1e-3,
    print_every: int = 30,
    last_w: int = 30,
    max_simple: int | None = None,
    max_targets: int = None,
):
    """
    Cross-view top-K source-selection regret.

    Regret^{ZS->EA} = Acc^{EA->EA} - Acc^{ZS->EA} (and the EA->ZS mirror), i.e.
    the accuracy gap of deploying one view's top-``k_top`` ranking under the
    other view, versus that view's own ranking, at budget ``K_sel``.

    ``protocol`` controls how each target's trials are split (temporal order):
      - ``full-sample``   (main Table 2 reference): rank and evaluate on all trials.
      - ``split-half``    (primary, Table:split_half_regret): rank on the first
        half, evaluate the selected subset on the disjoint second half.
      - ``session``       (Supplementary S2): rank on session/day 1, evaluate on
        the held-out session(s) (BCICIV-2a session 1->2; SEED day 1->2-3).

    ``k_top`` is the paper's budget ``K_sel`` (main 4; sensitivity 2/6).
    ``max_simple=None`` keeps the full per-subject trial count. For
    ``full-sample`` you may pass pre-computed SAA logs (``zs_log``/``ea_log``)
    to reuse an existing ranking instead of recomputing it.
    """
    name = dataset.upper()
    chans = DATASET_MODEL[name]["chans"]
    samples = DATASET_MODEL[name]["samples"]
    nb_classes = DATASET_MODEL[name]["nb_classes"]

    saa.set_device()
    if name == "SEED" and protocol == "session":
        # need all 3 sessions for the day-1 -> day-2/3 split
        from data_loader import get_seed
        datas, labels = get_seed()
    else:
        datas, labels = load_dataset(name, max_simple=max_simple, base_seed=base_seed)

    datas_zs = apply_view(datas, "zs")
    datas_ea = apply_view(datas, "ea")
    specs = _build_target_specs(name, datas, labels, protocol)
    if max_targets is not None:
        specs = specs[:max_targets]

    rows = []
    for spec in specs:
        print(f"[{protocol}] target {spec['id']}  K_TOP={k_top}  K_SEEDS={k_seeds}")
        zs_rows, zs_ids = _saa_topk(
            datas_zs, labels, spec["roster"], spec["rank_d"], spec["rank_y"], k_top,
            chans, samples, nb_classes, base_seed, k_seeds, num_epochs, batch_size,
            lr, print_every, last_w)
        ea_rows, ea_ids = _saa_topk(
            datas_ea, labels, spec["roster"], spec["rank_d"], spec["rank_y"], k_top,
            chans, samples, nb_classes, base_seed, k_seeds, num_epochs, batch_size,
            lr, print_every, last_w)
        a = {
            "ZS@ZS": _topk_acc(datas_zs, labels, zs_rows, spec["eval_d"], spec["eval_y"],
                               chans, samples, nb_classes, base_seed, k_seeds,
                               num_epochs, batch_size, lr, print_every, last_w),
            "EA@EA": _topk_acc(datas_ea, labels, ea_rows, spec["eval_d"], spec["eval_y"],
                               chans, samples, nb_classes, base_seed, k_seeds,
                               num_epochs, batch_size, lr, print_every, last_w),
            "ZS@EA": _topk_acc(datas_ea, labels, zs_rows, spec["eval_d"], spec["eval_y"],
                               chans, samples, nb_classes, base_seed, k_seeds,
                               num_epochs, batch_size, lr, print_every, last_w),
            "EA@ZS": _topk_acc(datas_zs, labels, ea_rows, spec["eval_d"], spec["eval_y"],
                               chans, samples, nb_classes, base_seed, k_seeds,
                               num_epochs, batch_size, lr, print_every, last_w),
        }
        rows.append({
            "protocol": protocol, "target": spec["id"],
            "src_zs": ",".join(str(i + 1) for i in sorted(zs_ids)),
            "src_ea": ",".join(str(i + 1) for i in sorted(ea_ids)),
            "acc_ZS@ZS": a["ZS@ZS"], "acc_EA@EA": a["EA@EA"],
            "acc_ZS@EA": a["ZS@EA"], "acc_EA@ZS": a["EA@ZS"],
            "regret_ZS->EA": a["EA@EA"] - a["ZS@EA"],
            "regret_EA->ZS": a["ZS@ZS"] - a["EA@ZS"],
        })

    df = pd.DataFrame(rows)
    df.attrs["k_top"] = k_top
    _summarize_regret(df, protocol, name)
    out_dir = os.path.dirname(os.path.abspath(out_csv))
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {os.path.abspath(out_csv)}")
    return df


def ksweep_gap_to_full(
    dataset: str,
    k_values,
    out_csv: str,
    ea_log: str,
    base_seed: int = 42,
    k_seeds: int = 5,
    num_epochs: int = 300,
    batch_size: int = 72,
    lr: float = 1e-3,
    print_every: int = 30,
    last_w: int = 30,
    max_simple: int | None = None,
    max_targets: int = None,
):
    """
    K-sweep: how much accuracy is lost by restricting to the top-K sources
    (by the EA seed-mean ranking) versus the FULL model, under EA, in-sample.

    gap(K) = Acc(EA, FULL) - Acc(EA, top-K). The FULL reference and the ranking
    are reused from the EA SAA log (``ea_log``) -- only the top-K subset models
    are (re)trained. As K -> N-1 (full pool) the top-K set becomes the full
    model, so gap -> 0: this is the "larger subset recovers full-source
    accuracy" curve. The full-K row is gap=0 by construction (no training).
    """
    name = dataset.upper()
    N = DATASET_N[name]
    full_K = N - 1
    chans = DATASET_MODEL[name]["chans"]
    samples = DATASET_MODEL[name]["samples"]
    nb_classes = DATASET_MODEL[name]["nb_classes"]

    saa.set_device()
    datas, labels = load_dataset(name, max_simple=max_simple, base_seed=base_seed)
    datas_ea = apply_view(datas, "ea")

    A = np.array(parse_file_3d(ea_log, N=N, relative=False), dtype=float)
    full_acc = {t: float(np.nanmean(A[t, t])) for t in range(N)}  # FULL diag
    D = delta_from_A(A, exclude_diagonal=True)
    MU = np.nanmean(D, axis=2)
    ranking = {}
    for t in range(N):
        cand = [(s, float(MU[t, s])) for s in range(N)
                if s != t and np.isfinite(MU[t, s])]
        cand.sort(key=lambda x: x[1], reverse=True)
        ranking[t] = [s for s, _ in cand]

    n_targets = N if max_targets is None else min(max_targets, N)
    targets = list(range(n_targets))
    k_values = sorted({k for k in k_values if 1 <= k < full_K})

    out_dir = os.path.dirname(os.path.abspath(out_csv))
    os.makedirs(out_dir, exist_ok=True)
    summary_csv = os.path.join(out_dir, os.path.basename(out_csv) + ".summary.csv")

    print("=" * 72)
    print("K-sweep gap-to-full | %s | full_K=%d | k_seeds=%d | epochs=%d"
          % (name, full_K, k_seeds, num_epochs))

    # incremental per-(K,target) records: a crash loses only the in-flight target
    accs = {}
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["K", "target", "acc_topK", "full_acc", "gap"])
        f.flush()
        for K in k_values:
            accs[K] = {}
            for t in targets:
                topk = ranking[t][:K]
                r = _run_one_condition(
                    "ea", datas_ea, labels, t, topk, "top%d@EA" % K,
                    chans, samples, nb_classes, base_seed, k_seeds, num_epochs,
                    batch_size, lr, print_every, last_w)
                acc = float(r["mean_lastW"])
                gap = float(full_acc[t] - acc)
                accs[K][t] = acc
                w.writerow([K, int(t) + 1, "%.4f" % acc, "%.4f" % full_acc[t], "%.4f" % gap])
                f.flush()
                print("  [k=%d t=%d] acc=%.4f full=%.4f gap=%.4f"
                      % (K, int(t) + 1, acc, full_acc[t], gap), flush=True)

    rows = []
    for K in list(k_values) + [full_K]:
        gaps = [0.0] * len(targets) if K == full_K \
            else [full_acc[t] - accs[K][t] for t in targets]
        rows.append({"K": K, "mean_gap": float(np.mean(gaps)),
                     "median_gap": float(np.median(gaps)),
                     "n_targets": len(targets),
                     "gaps": ",".join("%.4f" % g for g in gaps)})
    df = pd.DataFrame(rows)
    df.attrs["dataset"] = name
    df.attrs["full_K"] = full_K
    df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    for r in rows:
        print("  K=%2d  mean_gap=%.4f  median_gap=%.4f"
              % (r["K"], r["mean_gap"], r["median_gap"]))
    print("=" * 72)
    print("[OK] records: %s | summary: %s"
          % (os.path.abspath(out_csv), os.path.abspath(summary_csv)))
    return df
