# -*- coding: utf-8 -*-
"""CSP + LDA source-ablation (the decoder check in the paper).

One-vs-rest MNE ``CSP`` + sklearn ``LinearDiscriminantAnalysis``, as a second
classical decoder to check the view effect is not an EEGNet artifact. Same
leave-one-source-out structure as :mod:`saa` and the same SAA log format,
so the downstream ranking code applies unchanged.

CSP+LDA is deterministic for fixed data; the seed loop only aligns log format
(all seeds report the same accuracy).
"""

from __future__ import annotations

import os
import time

import numpy as np
import mne
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from mne.decoding import CSP

mne.set_log_level("ERROR")

from data_loader import (  # noqa: E402
    get_bciciv2a, get_highgamma, get_seed, balanced_random_sample_per_subject,
)
from data_loader import apply_view


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def Leave_One_Subject_Out(datas, labels, target_i):
    p, r, *oth = datas.shape
    src = [s for s in range(p) if s != target_i]
    train_data = datas[src].reshape((p - 1) * r, *oth)
    train_label = labels[src].reshape((p - 1) * r)
    return train_data, datas[target_i], train_label, labels[target_i]


def Leave_One_Source_Out(datas, labels, target_i, leave_s):
    p, r, *oth = datas.shape
    assert leave_s != target_i, "leave_s cannot be target"
    src = [s for s in range(p) if (s != target_i) and (s != leave_s)]
    train_data = datas[src].reshape((p - 2) * r, *oth)
    train_label = labels[src].reshape((p - 2) * r)
    return train_data, datas[target_i], train_label, labels[target_i]


def load_dataset_for_csp(dataset: str, *, use_train_only: bool,
                         max_simple: int, seed: int):
    """
    Load a dataset for the CSP check.

    Note: SEED uses session 1 only (``[::3]``) then balanced subsampling, which
    yields a reduced subject count for the secondary check.
    """
    key = str(dataset).strip().upper()
    if key in ["BCICIV-2A", "2A", "BCI2A"]:
        tr_d, tr_l, te_d, te_l = get_bciciv2a()
        if use_train_only:
            datas, labels = tr_d, tr_l
        else:
            datas = np.concatenate([tr_d, te_d], axis=1)
            labels = np.concatenate([tr_l, te_l], axis=1)
        name = "BCICIV-2a"
    elif key in ["HGD", "HIGHGAMMA", "HIGH-GAMMA"]:
        tr_d, tr_l, te_d, te_l = get_highgamma()
        if use_train_only:
            datas, labels = tr_d, tr_l
        else:
            datas = np.concatenate([tr_d, te_d], axis=1)
            labels = np.concatenate([tr_l, te_l], axis=1)
        name = "HGD"
    elif key == "SEED":
        datas, labels = get_seed()
        datas, labels = datas[::3], labels[::3]  # session 1 only
        datas, labels = balanced_random_sample_per_subject(
            datas, labels, max_simple=max_simple, seed=seed)
        name = "SEED"
    else:
        raise ValueError(f"Unsupported dataset={dataset}. Use BCICIV-2a, HGD, or SEED.")

    datas = np.asarray(datas, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    return name, datas, labels


class OvrCSPFeatures(BaseEstimator, TransformerMixin):
    """One-vs-rest CSP: per-class CSP features concatenated."""

    def __init__(self, n_components: int = 6, reg=None, cov_est="concat",
                 norm_trace=False, csp_kwargs=None):
        self.n_components = int(n_components)
        self.reg = reg
        self.cov_est = cov_est
        self.norm_trace = norm_trace
        self.csp_kwargs = csp_kwargs or {}

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.csps_ = []
        for c in self.classes_:
            y_bin = (y == c).astype(int)
            csp = CSP(n_components=self.n_components, reg=self.reg, log=True,
                      cov_est=self.cov_est, norm_trace=self.norm_trace,
                      **self.csp_kwargs)
            csp.fit(X, y_bin)
            self.csps_.append(csp)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        feats = [csp.transform(X) for csp in self.csps_]
        return np.concatenate(feats, axis=1)


def csp_lda_one_run(train_data, train_label, test_data, test_label,
                    seed: int, n_components: int = 6, reg=None) -> float:
    set_seed(seed)
    clf = Pipeline([
        ("csp_ovr", OvrCSPFeatures(n_components=n_components, reg=reg)),
        ("lda", LinearDiscriminantAnalysis(solver="svd")),
    ])
    clf.fit(np.asarray(train_data, dtype=np.float32),
            np.asarray(train_label).astype(int))
    return float(clf.score(np.asarray(test_data, dtype=np.float32),
                           np.asarray(test_label).astype(int)))


def eval_k_seeds_csp(train_data, train_label, test_data, test_label,
                     base_seed: int, k: int, n_components: int, reg):
    """Deterministic CSP+LDA; ``k`` seeds only align the log format."""
    acc = csp_lda_one_run(train_data, train_label, test_data, test_label,
                          base_seed, n_components, reg)
    mean_last_list = [acc] * k
    best_list = [acc] * k
    seeds = [base_seed + i for i in range(k)]
    return float(np.mean(mean_last_list)), float(np.std(mean_last_list)), \
        mean_last_list, best_list, seeds


def run_csp_ablation(dataset: str, view: str, out_log: str,
                     n_components: int = 6, reg="ledoit_wolf",
                     k: int = 1, base_seed: int = 42, max_simple: int = 1000,
                     max_targets: int = None):
    """
    Run the CSP+LDA leave-one-source-out ablation and write a standard SAA log
    (identical line format to :func:`saa.run_ablation`).
    """
    name, datas, labels = load_dataset_for_csp(
        dataset, use_train_only=False, max_simple=max_simple, seed=base_seed)
    datas = apply_view(datas, view).astype(np.float32)
    P = datas.shape[0]
    targets = range(P) if max_targets is None else range(min(max_targets, P))

    log = open(out_log, "w", encoding="utf-8")
    out_dir = os.path.dirname(os.path.abspath(out_log))
    os.makedirs(out_dir, exist_ok=True)
    try:
        log.write(f"[SAA] dataset={name} view={view} decoder=CSP+LDA P={P} "
                  f"n_comp={n_components} reg={reg}\n")
        for target_i in targets:
            log.write("=" * 100 + "\n")
            log.write(f"[Target {target_i + 1}/{P}]  decoder=CSP+LDA  "
                      f"n_comp={n_components}  reg={reg}\n")
            log.write("=" * 100 + "\n")

            target_res = {}
            tr_d, te_d, tr_y, te_y = Leave_One_Subject_Out(datas, labels, target_i)
            m, s, mll, bl, seeds = eval_k_seeds_csp(
                tr_d, tr_y, te_d, te_y, base_seed, k, n_components, reg)
            target_res["FULL"] = dict(mean=m, std=s, mean_last_list=mll,
                                      best_list=bl, seeds=seeds)
            full_mean = m

            for leave_s in [s0 for s0 in range(P) if s0 != target_i]:
                tr_d, te_d, tr_y, te_y = Leave_One_Source_Out(datas, labels, target_i, leave_s)
                m, s, mll, bl, seeds = eval_k_seeds_csp(
                    tr_d, tr_y, te_d, te_y, base_seed, k, n_components, reg)
                target_res[f"OUT_s{leave_s + 1}"] = dict(
                    mean=m, std=s, mean_last_list=mll, best_list=bl, seeds=seeds)

            log.write("-" * 100 + "\n")
            log.write(f"[Summary] Target={target_i + 1}  "
                      f"Metric=mean(acc) over k seeds\n")
            log.write("-" * 100 + "\n")

            def _sort_key(nm):
                return (-1, 0) if nm == "FULL" else (0, int(nm.split("s")[1]))

            for nm in sorted(target_res.keys(), key=_sort_key):
                m = target_res[nm]["mean"]
                s = target_res[nm]["std"]
                delta = m - full_mean
                ml = target_res[nm]["mean_last_list"]
                bl = target_res[nm]["best_list"]
                label = f"FULL({P - 1}src)" if nm == "FULL" else nm
                log.write(f"{label:12s}  mean_last1={m:.4f}  std={s:.4f}  "
                          f"\u0394(vsFULL)={delta:+.4f}  "
                          f"mean_last_list={['%.4f' % x for x in ml]}  "
                          f"best_list={['%.4f' % x for x in bl]}\n")
                print(f"  target {target_i + 1} {label}: acc={m:.4f}")
            log.write("-" * 100 + "\n")

        log.write(f"[SAA] done. dataset={name} view={view} decoder=CSP+LDA\n")
    finally:
        log.close()
    print(f"[OK] CSP SAA log written to {os.path.abspath(out_log)}")
