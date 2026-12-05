# -*- coding: utf-8 -*-
"""
Single entry point for all RCSR analyses -- one subcommand per analysis.

    python run.py saa         train the leave-one-source-out matrix (GPU)
    python run.py csp         CSP+LDA decoder check (GPU, same log format)
    python run.py ranking     within-seed vs cross-view ranking diagnostics
    python run.py scfr        sign-flip / credible-transfer control
    python run.py lmm         per-target LMM view effect + FDR
    python run.py interaction source-by-view interaction F-test (S1)
    python run.py factor      factor-control table + TOST (S6)
    python run.py regret      cross-view top-k regret (S2/S3)
    python run.py ksweep      K-sweep gap-to-full (S5)

The SAA log (written by `saa` / `csp`) is the exchange format between the GPU
training and the CPU statistics below; see README.md for the table -> command
map.

Example
-------
    python run.py saa --dataset BCICIV-2A --view ea \
        --out logs/bciciv2a_ea.txt
    python run.py interaction --log-zs logs/bciciv2a_zs.txt \
        --log-ea logs/bciciv2a_ea.txt --n 9 --out-csv out/S1_bciciv2a.csv
"""
import argparse
import os
import numpy as np  # noqa: E402

import saa, ranking, factor, regret, csp_lda  # noqa: E402
from saa import parse_file_3d  # noqa: E402


def _save_csv(df, path):
    out_dir = os.path.dirname(os.path.abspath(path))
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[OK] Saved: {os.path.abspath(path)}")


# ---------------------------------------------------------------- training

def cmd_saa(a):
    if a.quick:  # smoke test only, not the paper settings
        a.max_targets, a.k, a.epochs = 1, 1, 3
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    saa.set_device()
    saa.run_ablation(
        dataset=a.dataset, view=a.view, k=a.k, base_seed=a.base_seed,
        num_epochs=a.epochs, batch_size=a.batch, lr=a.lr,
        last_w=a.last_w, max_simple=(a.max_simple or None),
        print_every=a.print_every, out_log=a.out, max_targets=a.max_targets,
    )


def cmd_csp(a):
    reg = None if a.reg.lower() == "none" else a.reg
    csp_lda.run_csp_ablation(
        dataset=a.dataset, view=a.view, out_log=a.out,
        n_components=a.n_comp, reg=reg, k=a.k, base_seed=a.base_seed,
        max_simple=a.max_simple, max_targets=a.max_targets,
    )


def cmd_regret(a):
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    regret.run_topk_regret(
        dataset=a.dataset, k_top=a.k_top, out_csv=a.out, protocol=a.protocol,
        zs_log=a.zs_log, ea_log=a.ea_log, base_seed=a.base_seed,
        k_seeds=a.k_seeds, num_epochs=a.epochs, batch_size=a.batch, lr=a.lr,
        print_every=a.print_every, last_w=a.last_w,
        max_simple=(a.max_simple or None), max_targets=a.max_targets,
    )


def cmd_ksweep(a):
    out_dir = os.path.dirname(os.path.abspath(a.out))
    os.makedirs(out_dir, exist_ok=True)
    regret.ksweep_gap_to_full(
        dataset=a.dataset, k_values=a.k_values, out_csv=a.out,
        ea_log=a.ea_log, base_seed=a.base_seed, k_seeds=a.k_seeds,
        num_epochs=a.epochs, batch_size=a.batch, lr=a.lr,
        print_every=a.print_every, last_w=a.last_w,
        max_simple=(a.max_simple or None), max_targets=a.max_targets,
    )


def cmd_factor(a):
    # NOTE: needs the six SAA logs for the control views first (`run.py saa`)
    factor.factor_table(
        dataset=a.dataset, log_dir=a.log_dir, out_csv=a.out,
        k_top=a.k_top, jaccard_k=a.jaccard_k, base_seed=a.base_seed,
        k_seeds=a.k_seeds, num_epochs=a.epochs, batch_size=a.batch,
        lr=a.lr, print_every=a.print_every, last_w=a.last_w,
        max_simple=(a.max_simple or None), max_targets=a.max_targets,
    )


# ------------------------------------------------------------- statistics

def cmd_ranking(a):
    topk_list = tuple(int(x) for x in a.topk.split(",") if x.strip())
    ranking.run_all_metrics(
        tag=a.tag, log_zs=a.log_zs, log_ea=a.log_ea, N=a.n,
        out_dir=a.out, sign_eps=a.sign_eps, topk_list=topk_list,
        alpha_fdr=a.alpha,
    )


def cmd_scfr(a):
    ranking.analyze_credible_transfer_and_fp_control(
        file_zs=a.log_zs, file_ea=a.log_ea, N=a.n,
        dataset_name=a.name, n_perms=a.n_perms,
    )


def _pair_matrices(log_zs, log_ea, n):
    mat_a = np.array(parse_file_3d(log_zs, N=n, relative=False), dtype=float)
    mat_b = np.array(parse_file_3d(log_ea, N=n, relative=False), dtype=float)
    return mat_a, mat_b


def cmd_lmm(a):
    mat_a, mat_b = _pair_matrices(a.log_zs, a.log_ea, a.n)
    df = factor.run_robust_lmm_analysis(mat_a, mat_b, name_A=a.name_a, name_B=a.name_b)
    if a.out_csv:
        _save_csv(df, a.out_csv)


def cmd_interaction(a):
    mat_a, mat_b = _pair_matrices(a.log_zs, a.log_ea, a.n)
    df = ranking.run_interaction_test(mat_a, mat_b, name_A=a.name_a, name_B=a.name_b)
    if a.out_csv:
        _save_csv(df, a.out_csv)


# ------------------------------------------------------------------ wiring

def _add_common_log_args(p, n_help="number of subjects"):
    p.add_argument("--log-zs", required=True, help="reference-view SAA log (e.g. ZS)")
    p.add_argument("--log-ea", required=True, help="comparison-view SAA log (e.g. EA)")
    p.add_argument("--n", type=int, required=True, help=n_help)


def build_parser():
    p = argparse.ArgumentParser(
        description="RCSR analyses (one subcommand per analysis; see module docstring)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("saa", help="SAA leave-one-source-out ablation (GPU)")
    sp.add_argument("--dataset", required=True, choices=["BCICIV-2A", "HGD", "SEED"])
    sp.add_argument("--view", required=True,
                    choices=["zs", "ea", "centering", "rescale", "white", "whitendecorr"])
    sp.add_argument("--out", required=True, help="output SAA log path")
    sp.add_argument("--k", type=int, default=5, help="seeds per condition")
    sp.add_argument("--base-seed", type=int, default=42)
    sp.add_argument("--epochs", type=int, default=300)
    sp.add_argument("--batch", type=int, default=72)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--last-w", type=int, default=30, help="last-W epochs for the metric")
    sp.add_argument("--max-simple", type=int, default=0,
                    help="per-subject trial cap (0 = full trials, the paper default)")
    sp.add_argument("--print-every", type=int, default=30)
    sp.add_argument("--max-targets", type=int, default=None,
                    help="run only the first N targets (quick check)")
    sp.add_argument("--quick", action="store_true",
                    help="1 target, 1 seed, few epochs: pipeline smoke test only")
    sp.set_defaults(func=cmd_saa)

    sp = sub.add_parser("csp", help="CSP+LDA ablation log (decoder check)")
    sp.add_argument("--dataset", required=True, choices=["BCICIV-2A", "HGD", "SEED"])
    sp.add_argument("--view", required=True, choices=["zs", "ea"])
    sp.add_argument("--out", required=True, help="output SAA log path")
    sp.add_argument("--n-comp", type=int, default=6, help="CSP components per class")
    sp.add_argument("--reg", default="ledoit_wolf",
                    help="CSP regularization: ledoit_wolf / 0.1 / none")
    sp.add_argument("--k", type=int, default=1, help="seeds (log-format alignment)")
    sp.add_argument("--base-seed", type=int, default=42)
    sp.add_argument("--max-simple", type=int, default=1000, help="SEED trial cap")
    sp.add_argument("--max-targets", type=int, default=None)
    sp.set_defaults(func=cmd_csp)

    sp = sub.add_parser("regret", help="cross-view top-k source-selection regret")
    sp.add_argument("--dataset", required=True, choices=["BCICIV-2A", "HGD", "SEED"])
    sp.add_argument("--protocol", default="full-sample",
                    choices=["full-sample", "split-half", "session"],
                    help="trial split: full-sample (S3), split-half (primary), session (S2)")
    sp.add_argument("--out", required=True, help="output CSV path")
    sp.add_argument("--k-top", type=int, default=4,
                    help="source budget K_sel (paper main value 4; sensitivity 2/6)")
    sp.add_argument("--zs-log", default=None,
                    help="optional ZS SAA log (full-sample: reuse an existing ranking)")
    sp.add_argument("--ea-log", default=None,
                    help="optional EA SAA log (full-sample: reuse an existing ranking)")
    sp.add_argument("--base-seed", type=int, default=42)
    sp.add_argument("--k-seeds", type=int, default=5)
    sp.add_argument("--epochs", type=int, default=300)
    sp.add_argument("--batch", type=int, default=72)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--last-w", type=int, default=30)
    sp.add_argument("--max-simple", type=int, default=0)
    sp.add_argument("--print-every", type=int, default=30)
    sp.add_argument("--max-targets", type=int, default=None)
    sp.set_defaults(func=cmd_regret)

    sp = sub.add_parser("ksweep", help="K-sweep gap-to-full (Supplementary S5)")
    sp.add_argument("--dataset", required=True, choices=["BCICIV-2A", "HGD", "SEED"])
    sp.add_argument("--ea-log", required=True,
                    help="EA SAA log (gives the FULL reference + source ranking)")
    sp.add_argument("--k-values", type=int, nargs="+", required=True,
                    help="K grid, e.g. 4 6 8 10 12 (must be < N-1; full K is gap=0)")
    sp.add_argument("--out", required=True, help="output CSV path")
    sp.add_argument("--base-seed", type=int, default=42)
    sp.add_argument("--k-seeds", type=int, default=5)
    sp.add_argument("--epochs", type=int, default=300)
    sp.add_argument("--batch", type=int, default=72)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--last-w", type=int, default=30)
    sp.add_argument("--max-simple", type=int, default=0)
    sp.add_argument("--print-every", type=int, default=30)
    sp.add_argument("--max-targets", type=int, default=None)
    sp.set_defaults(func=cmd_ksweep)

    sp = sub.add_parser("factor", help="matched factor-control table + TOST (S6)")
    sp.add_argument("--dataset", required=True, choices=["BCICIV-2A", "HGD", "SEED"])
    sp.add_argument("--log-dir", required=True,
                    help="dir containing {name}_zs.txt / {name}_{view}.txt")
    sp.add_argument("--out", required=True, help="output CSV path")
    sp.add_argument("--k-top", type=int, default=4,
                    help="regret-column source budget K_sel (paper main value 4)")
    sp.add_argument("--jaccard-k", type=int, default=None,
                    help="top-k for the Jaccard column (default = pool-proportional "
                         "floor((N-1)/4) = 2/3/3, matching Table 1)")
    sp.add_argument("--base-seed", type=int, default=42)
    sp.add_argument("--k-seeds", type=int, default=5)
    sp.add_argument("--epochs", type=int, default=300)
    sp.add_argument("--batch", type=int, default=72)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--last-w", type=int, default=30)
    sp.add_argument("--max-simple", type=int, default=0)
    sp.add_argument("--print-every", type=int, default=30)
    sp.add_argument("--max-targets", type=int, default=None)
    sp.set_defaults(func=cmd_factor)

    sp = sub.add_parser("ranking", help="within-seed vs cross-view ranking diagnostics")
    sp.add_argument("--tag", required=True, help="label for output files")
    _add_common_log_args(sp)
    sp.add_argument("--out", required=True, help="output directory")
    sp.add_argument("--sign-eps", type=float, default=0.0)
    sp.add_argument("--topk", default="1,2,3", help="comma-separated top-k list")
    sp.add_argument("--alpha", type=float, default=0.05, help="FDR alpha")
    sp.set_defaults(func=cmd_ranking)

    sp = sub.add_parser("scfr", help="credible transfer / sign-flip control")
    _add_common_log_args(sp)
    sp.add_argument("--name", required=True, help="dataset label for printing")
    sp.add_argument("--n-perms", type=int, default=1000)
    sp.set_defaults(func=cmd_scfr)

    sp = sub.add_parser("lmm", help="per-target LMM view effect + FDR")
    _add_common_log_args(sp)
    sp.add_argument("--name-a", default="ZS", help="reference view name")
    sp.add_argument("--name-b", default="EA", help="comparison view name")
    sp.add_argument("--out-csv", default=None, help="optional CSV output path")
    sp.set_defaults(func=cmd_lmm)

    sp = sub.add_parser("interaction", help="source-by-view interaction F-test (S1)")
    _add_common_log_args(sp)
    sp.add_argument("--name-a", default="ZS", help="reference view name")
    sp.add_argument("--name-b", default="EA", help="comparison view name")
    sp.add_argument("--out-csv", default=None, help="optional CSV output path")
    sp.set_defaults(func=cmd_interaction)

    return p


def main():
    a = build_parser().parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
