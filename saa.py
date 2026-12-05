"""Source-ablation analysis (SAA): train the leave-one-source-out matrix,
write/parse the SAA log.

The log is the exchange format between training (GPU) and the downstream
statistics (CPU): one line per (target, excluded source) with the per-seed
accuracy lists.
"""


from __future__ import annotations
import os
import time
import random
import numpy as np
import torch
from torch import nn
from data_loader import DATASET_MODEL
from model import EEGNetV4
import re
import ast


# ---------------------------------------------------------------------------
# Device (module-level, set once by the entry script)
# ---------------------------------------------------------------------------
device = torch.device("cpu")


def set_device(dev=None) -> torch.device:
    """Set the global training device (auto CUDA if available when dev is None)."""
    global device
    if dev is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = dev
    return device


def check_pause(tag_file: str = "PAUSE.tag", check_interval: int = 5):
    """Pause (block) while ``tag_file`` exists; delete it to resume."""
    if os.path.exists(tag_file):
        print("PAUSE")
    while os.path.exists(tag_file):
        time.sleep(check_interval)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def Leave_One_Subject_Out(datas, labels, target_i):
    """All subjects except ``target_i`` -> train; ``target_i`` -> test."""
    p, r, *oth = datas.shape
    src = [s for s in range(p) if s != target_i]
    train_data = datas[src].reshape((p - 1) * r, *oth)
    train_label = labels[src].reshape((p - 1) * r)
    return train_data, datas[target_i], train_label, labels[target_i]


def Leave_One_Source_Out(datas, labels, target_i, leave_s):
    """All subjects except ``target_i`` and ``leave_s`` -> train; target -> test."""
    p, r, *oth = datas.shape
    assert leave_s != target_i, "leave_s cannot be target"
    src = [s for s in range(p) if (s != target_i) and (s != leave_s)]
    train_data = datas[src].reshape((p - 2) * r, *oth)
    train_label = labels[src].reshape((p - 2) * r)
    return train_data, datas[target_i], train_label, labels[target_i]


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------
@torch.no_grad()
def batch_acc(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = torch.argmax(logits, dim=1)
    return (pred == y).float().mean().item()


def _forward_logits(model: nn.Module, xb: torch.Tensor) -> torch.Tensor:
    out = model(xb)
    if isinstance(out, tuple):
        return out[0]
    return out


# ---------------------------------------------------------------------------
# One training run
# ---------------------------------------------------------------------------
def train_one_run(
    train_data: np.ndarray,
    train_label: np.ndarray,
    test_data: np.ndarray,
    test_label: np.ndarray,
    chans: int,
    samples: int,
    nb_classes: int,
    seed: int,
    num_epochs: int = 300,
    batch_size: int = 72,
    lr: float = 1e-3,
    print_every: int = 100,
    last_w: int = 30,
    log=None,
) -> tuple:
    """Train one model for one (train, test) split; return (mean_lastW, best_acc)."""
    set_seed(seed)

    x_tr = torch.from_numpy(np.expand_dims(train_data, axis=1)).float()
    y_tr = torch.from_numpy(train_label).long()
    x_te = torch.from_numpy(np.expand_dims(test_data, axis=1)).float()
    y_te = torch.from_numpy(test_label).long()

    x_tr, y_tr = x_tr.to(device), y_tr.to(device)
    x_te, y_te = x_te.to(device), y_te.to(device)

    tr_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_tr, y_tr),
        batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        drop_last=False, pin_memory=False,
    )
    te_loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_te, y_te),
        batch_size=batch_size, shuffle=False,
        drop_last=False, pin_memory=False,
    )

    model = EEGNetV4(chans=chans, samples=samples, nb_classes=nb_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.5, 0.999))
    crit = nn.CrossEntropyLoss().to(device)

    best_te_acc = -1.0
    te_hist = []

    for epoch in range(1, num_epochs + 1):
        if epoch % 10 == 0:
            check_pause("PAUSE.tag")
        t0 = time.time()
        model.train()
        tr_loss, tr_acc_sum, tr_batches = 0.0, 0.0, 0
        for xb, yb in tr_loader:
            logits = _forward_logits(model, xb)
            loss = crit(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += float(loss.detach().cpu().item())
            tr_acc_sum += batch_acc(logits.detach(), yb.detach())
            tr_batches += 1

        model.eval()
        te_acc_sum, te_batches = 0.0, 0
        with torch.no_grad():
            for xb, yb in te_loader:
                te_acc_sum += batch_acc(_forward_logits(model, xb), yb)
                te_batches += 1
        te_acc = te_acc_sum / max(te_batches, 1)
        te_hist.append(float(te_acc))
        best_te_acc = max(best_te_acc, float(te_acc))

        if (epoch == 1) or (epoch == num_epochs) or (print_every and epoch % print_every == 0):
            dt = time.time() - t0
            tr_acc = tr_acc_sum / max(tr_batches, 1)
            w = min(last_w, len(te_hist))
            mean_last = float(np.mean(te_hist[-w:]))
            _emit(log,
                  f"  seed={seed} | epoch={epoch:4d} | tr_loss={tr_loss:.4f} | "
                  f"tr_acc={tr_acc:.4f} | te_acc={te_acc:.4f} | "
                  f"mean_last{w}={mean_last:.4f} | best={best_te_acc:.4f} | {dt:.2f}s")

    w = min(last_w, len(te_hist))
    mean_lastW = float(np.mean(te_hist[-w:]))
    return mean_lastW, float(best_te_acc)


# ---------------------------------------------------------------------------
# k-seed evaluation
# ---------------------------------------------------------------------------
def eval_k_seeds(
    train_data, train_label, test_data, test_label,
    chans, samples, nb_classes,
    base_seed: int,
    k: int,
    num_epochs: int,
    batch_size: int,
    lr: float,
    print_every: int,
    last_w: int,
    log=None,
):
    """Run ``k`` seeds (base_seed..base_seed+k-1); return (mean, std, lists, seeds)."""
    seeds = [base_seed + i for i in range(k)]
    mean_last_list, best_list = [], []
    for sd in seeds:
        mean_lastW, best_acc = train_one_run(
            train_data, train_label, test_data, test_label,
            chans=chans, samples=samples, nb_classes=nb_classes,
            seed=sd,
            num_epochs=num_epochs, batch_size=batch_size, lr=lr,
            print_every=print_every, last_w=last_w, log=log,
        )
        mean_last_list.append(mean_lastW)
        best_list.append(best_acc)

    mean_last_arr = np.array(mean_last_list, dtype=np.float32)
    return (
        float(mean_last_arr.mean()),
        float(mean_last_arr.std()),
        mean_last_list,
        best_list,
        seeds,
    )


def _emit(log, msg: str):
    print(msg)
    if log is not None:
        log.write(msg + "\n")
        log.flush()


# ---------------------------------------------------------------------------
# Full SAA run: FULL + leave-one-source-out, k seeds, for every target
# ---------------------------------------------------------------------------
def run_ablation(
    dataset: str,
    view: str,
    k: int = 5,
    base_seed: int = 42,
    num_epochs: int = 300,
    batch_size: int = 72,
    lr: float = 1e-3,
    print_every: int = 30,
    last_w: int = 30,
    max_simple: int | None = None,
    out_log: str = None,
    max_targets: int = None,
):
    """Run the leave-one-source-out ablation and write an SAA log.

    Per target t the log records the FULL (P-1 sources) and each OUT_s
    condition as `mean_last<W>=... mean_last_list=[...] best_list=[...]` lines;
    ``parse_file_3d`` is the matching reader. ``max_targets`` runs only the
    first N targets (sanity check).
    """
    from data_loader import load_dataset
    from data_loader import apply_view

    name = dataset.upper()
    chans, samples, nb_classes = DATASET_MODEL[name]["chans"], \
        DATASET_MODEL[name]["samples"], DATASET_MODEL[name]["nb_classes"]

    datas, labels = load_dataset(name, max_simple=max_simple, base_seed=base_seed)
    datas = apply_view(datas, view)
    P = datas.shape[0]
    n_targets = P if max_targets is None else min(max_targets, P)

    log = open(out_log, "w", encoding="utf-8") if out_log else None
    try:
        _emit(log, f"[SAA] dataset={name} view={view} P={P} k={k} epochs={num_epochs} "
                   f"batch={batch_size} lr={lr} W={last_w} targets={n_targets}")
        for target_i in range(n_targets):
            _emit(log, "=" * 100)
            _emit(log, f"[Target {target_i + 1}/{P}]  k={k}  epochs={num_epochs} "
                       f"batch={batch_size}  lr={lr}  metric=mean_last{last_w}")
            _emit(log, "=" * 100)

            target_res = {}

            # FULL: the reference ranking for this target (all other subjects as sources)
            tr_d, te_d, tr_y, te_y = Leave_One_Subject_Out(datas, labels, target_i)
            mean_acc, std_acc, mll, bl, seeds = eval_k_seeds(
                tr_d, tr_y, te_d, te_y, chans, samples, nb_classes,
                base_seed, k, num_epochs, batch_size, lr, print_every, last_w, log=log,
            )
            target_res["FULL"] = dict(mean=mean_acc, std=std_acc,
                                      mean_last_list=mll, best_list=bl, seeds=seeds)
            full_mean = mean_acc

            # OUT each source
            for leave_s in [s for s in range(P) if s != target_i]:
                tr_d, te_d, tr_y, te_y = Leave_One_Source_Out(datas, labels, target_i, leave_s)
                mean_acc, std_acc, mll, bl, seeds = eval_k_seeds(
                    tr_d, tr_y, te_d, te_y, chans, samples, nb_classes,
                    base_seed, k, num_epochs, batch_size, lr, print_every, last_w, log=log,
                )
                target_res[f"OUT_s{leave_s + 1}"] = dict(
                    mean=mean_acc, std=std_acc, mean_last_list=mll, best_list=bl, seeds=seeds)

            # summary block (the format parse_file_3d reads)
            _emit(log, "-" * 100)
            _emit(log, f"[Summary] Target={target_i + 1}  "
                       f"Metric=mean(mean_last{last_w}) over k seeds")
            _emit(log, "-" * 100)

            def _sort_key(nm):
                if nm == "FULL":
                    return (-1, 0)
                return (0, int(nm.split("s")[1]))

            for nm in sorted(target_res.keys(), key=_sort_key):
                m = target_res[nm]["mean"]
                s = target_res[nm]["std"]
                delta = m - full_mean
                ml = target_res[nm]["mean_last_list"]
                bl = target_res[nm]["best_list"]
                label = f"FULL({P - 1}src)" if nm == "FULL" else nm
                _emit(log,
                      f"{label:12s}  mean_last{last_w}={m:.4f}  std={s:.4f}  "
                      f"\u0394(vsFULL)={delta:+.4f}  "
                      f"mean_last_list={['%.4f' % x for x in ml]}  "
                      f"best_list={['%.4f' % x for x in bl]}")
            _emit(log, "-" * 100)

        _emit(log, f"[SAA] done. dataset={name} view={view}")
    finally:
        if log is not None:
            log.close()

    if out_log:
        print(f"[OK] SAA log written to {os.path.abspath(out_log)}")


# ====================== parse  ===============================================

# -------------------------
# regex: Target / FULL / OUT
# -------------------------
re_target = re.compile(r'\[Summary\]\s*Target\s*=\s*(\d+)')

# FULL(8src) ... mean_last_list=['0.6550', '0.6520', '0.6427']
re_full = re.compile(r'FULL\(.*?\).*?mean_last_list=(\[[^\]]*\])')

# OUT_s2 ... mean_last_list=['0.6399', '0.6416', '0.6227']
re_out = re.compile(r'OUT_s(\d+).*?mean_last_list=(\[[^\]]*\])')


def _parse_list_str(list_str):
    """Convert "['0.6550', ...]" -> [0.6550, ...] (ast-safe)."""
    vals = ast.literal_eval(list_str)
    return [float(x) for x in vals]


def parse_file_3d(filename, N=9, K=None, fill_diag_from_full=True,
                  fill_value=np.nan, relative=False, differ=False):
    """Parse an SAA log into A[t-1, s-1, k] (Target=t, OUT_s=s, seed k).

    Diagonal holds FULL accuracy (``fill_diag_from_full``); missing cells are
    ``fill_value``. K is inferred from the first ``mean_last_list`` if not
    given. ``relative=True`` applies ``delta_from_A`` (A[t,t,k] - A[t,s,k]).
    """
    a = None

    target_id = None
    out_seedvals = {}   # sid -> [v_k]
    full_seedvals = None

    def _ensure_a(K_):
        nonlocal a
        if a is None:
            a = np.full((N, N, K_), fill_value, dtype=float)

    def flush_one_target(tid, out_seedvals_, full_seedvals_):
        if tid is None:
            return
        ti = tid - 1
        for sid, vals in out_seedvals_.items():
            sj = sid - 1
            for k in range(a.shape[2]):
                if k < len(vals):
                    a[ti, sj, k] = vals[k]
        if fill_diag_from_full and full_seedvals_ is not None:
            for k in range(a.shape[2]):
                if k < len(full_seedvals_):
                    a[ti, ti, k] = full_seedvals_[k]

    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            mt = re_target.search(line)
            if mt:
                if a is not None:
                    flush_one_target(target_id, out_seedvals, full_seedvals)
                target_id = int(mt.group(1))
                out_seedvals = {}
                full_seedvals = None
                continue

            mf = re_full.search(line)
            if mf and target_id is not None:
                vals = _parse_list_str(mf.group(1))
                if K is None:
                    K = len(vals)
                _ensure_a(K)
                full_seedvals = vals
                continue

            mo = re_out.search(line)
            if mo and target_id is not None:
                sid = int(mo.group(1))
                vals = _parse_list_str(mo.group(2))
                if K is None:
                    K = len(vals)
                _ensure_a(K)
                out_seedvals[sid] = vals
                continue

        if a is None:
            return np.full((N, N, 0), fill_value, dtype=float)
        flush_one_target(target_id, out_seedvals, full_seedvals)

    a = [[[float(z) for z in y] for y in x] for i, x in enumerate(a)]
    if relative:
        a = [[[z - x[i][k] for k, z in enumerate(y)] for j, y in enumerate(x)]
             for i, x in enumerate(a)]
    return a


def delta_from_A(A, exclude_diagonal=False, already_delta=False):
    """
    D(x, y, s) = A[x, x, s] - A[x, y, s].

    A : (N, N, K) with ``A[x, y]`` = accuracy (source y removed) and
         diagonal ``A[x, x]`` = FULL accuracy.
    already_delta : True if A is already a delta tensor (e.g. ``parse_file_3d``
                    with ``relative=True``); then A is returned as-is.
    Returns : (N, N, K).
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 3:
        raise ValueError(f"A must be 3D (N, N, K). Got {A.shape}")
    N, M, K = A.shape
    if N != M:
        raise ValueError(f"Expected square first two dims. Got {N} vs {M}")
    if K < 1:
        raise ValueError("Need at least 1 seed.")

    if already_delta:
        D = A.copy()
    else:
        baseline = A[np.arange(N), np.arange(N), :]      # (N, K)
        D = baseline[:, None, :] - A                     # (N, N, K)

    if exclude_diagonal:
        D[np.arange(N), np.arange(N), :] = np.nan
    return D


def mu_from_delta(D):
    """mu(x, y) = mean_s D(x, y, s)  (NaN/inf ignored). D: (N, N, K) -> (N, N)."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 3:
        raise ValueError(f"D must be 3D (N, N, K). Got {D.shape}")
    return np.nanmean(D, axis=2)


def sd_from_delta(D, ddof=1):
    """
    SD(x, y) = std_s D(x, y, s) (NaN/inf ignored).
    Pairs with fewer than 2 valid seeds are set to NaN.
    """
    D = np.asarray(D, dtype=float)
    if D.ndim != 3:
        raise ValueError(f"D must be 3D (N, N, K). Got {D.shape}")
    valid = np.isfinite(D)
    n = valid.sum(axis=2)
    SD = np.nanstd(D, axis=2, ddof=ddof)
    SD[n < 2] = np.nan
    return SD


def ppos_from_delta(D):
    """p(x, y) = Pr_s(D > 0) over finite seeds. NaN if no finite seeds."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 3:
        raise ValueError(f"D must be 3D (N, N, K). Got {D.shape}")
    valid = np.isfinite(D)
    pos = (D > 0) & valid
    n = valid.sum(axis=2)
    P = np.full(D.shape[:2], np.nan, dtype=float)
    mask = n > 0
    P[mask] = pos.sum(axis=2)[mask] / n[mask]
    return P


def mu_abs_delta_global(D, percent=False):
    """mu_|delta|^v = mean_{t!=s} |mean_k D(t, s, k)| (off-diagonal, finite only)."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 3:
        raise ValueError(f"D must be 3D (N, N, K). Got {D.shape}")
    MU = np.nanmean(D, axis=2)
    mask = np.isfinite(MU)
    vals = np.abs(MU[mask])
    if vals.size == 0:
        return np.nan
    out = float(np.mean(vals))
    return out * 100.0 if percent else out


def rneg_global(D):
    """R_neg^v = fraction of off-diagonal pairs with mean_k D(t, s, k) < 0."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 3:
        raise ValueError(f"D must be 3D (N, N, K). Got {D.shape}")
    MU = np.nanmean(D, axis=2)
    mask = np.isfinite(MU)
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(MU[mask] < 0))


def sigma_delta_global(D, percent=True, ddof=0):
    """sigma_delta^v = std over off-diagonal cells of mean_k D(t, s, k)."""
    D = np.asarray(D, dtype=float)
    if D.ndim != 3:
        raise ValueError(f"D must be 3D (N, N, K). Got {D.shape}")
    MU = np.nanmean(D, axis=2)
    mask = np.isfinite(MU)
    vals = MU[mask]
    if vals.size == 0:
        return np.nan
    out = float(np.std(vals, ddof=ddof))
    return out * 100.0 if percent else out
