"""Dataset loaders (unified [P, R, C, T] layout) + view transforms (ZS/EA + controls).

The loaders read data/raw/mymat_*.mat and build the
processed/*.npz caches. Views are subject-wise transforms; see the paper S3.
"""


from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import scipy.io
from typing import Callable, Dict
from numpy.linalg import eigh


# ---------------------------------------------------------------------------
# Paths (override with RCSR_DATA)
# ---------------------------------------------------------------------------
_DATA_ROOT = Path(os.environ.get(
    "RCSR_DATA",
    str(Path(__file__).resolve().parent / "data"),
))
PATH_RAW = _DATA_ROOT / "raw"
PATH_PROCESSED = _DATA_ROOT / "processed"


def _processed(name: str) -> str:
    return os.path.join(str(PATH_PROCESSED), name)


# ---------------------------------------------------------------------------
# Per-dataset model / protocol config (kept here as the single source of truth)
# ---------------------------------------------------------------------------
DATASET_N = {
    "BCICIV-2A": 9,
    "HGD": 14,
    "SEED": 15,
}

# (chans, samples, nb_classes) for EEGNetV4
DATASET_MODEL = {
    "BCICIV-2A": dict(chans=22, samples=1000, nb_classes=4),
    "HGD": dict(chans=44, samples=1000, nb_classes=4),
    "SEED": dict(chans=62, samples=200, nb_classes=3),
}


# ---------------------------------------------------------------------------
# SEED (15 subjects, 3 classes, 62 channels, 200 Hz)
# ---------------------------------------------------------------------------
def get_seed():
    """Return (datas [15,R,62,200], labels [15,R]) for the SEED dataset."""
    path = _processed("seed.npz")
    if not os.path.exists(path):
        import mne  # only needed when rebuilding from raw .mat

        # 15 trials/videos with labels in {-1, 0, 1} -> map to {0, 1, 2}.
        label_id = [1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1]
        label_map = {-1: 0, 0: 1, 1: 2}

        sfreq_raw = 200
        l_freq, h_freq = 4.0, 47.0
        win_sec = 1.0  # 1 s non-overlapping windows

        eeg_dir = Path(os.path.join(str(PATH_RAW), "SEED/SEED/SEED/Preprocessed_EEG"))
        mat_files = sorted(
            [p for p in eeg_dir.glob("*.mat") if "label" not in p.name.lower()],
            key=lambda x: int(x.stem.split("_")[0]),
        )
        win_len = int(round(win_sec * sfreq_raw))

        datas_all, labels_all = [], []
        for file in mat_files:
            mat = scipy.io.loadmat(file)
            trial_keys = [k for k in mat.keys() if not k.startswith("__")]

            def _key_sort(x: str):
                digits = "".join(ch for ch in x if ch.isdigit())
                return (0, int(digits)) if digits else (1, x)

            trial_keys = sorted(trial_keys, key=_key_sort)[:15]

            XX, YY = [], []
            for i, key in enumerate(trial_keys):
                d = mat[key]
                if d.ndim != 2:
                    raise ValueError(f"{file.name}:{key} expected 2D, got {d.shape}")
                if d.shape[0] not in (62, 64) and d.shape[1] in (62, 64):
                    d = d.T
                d = np.asarray(d, dtype=np.float64)
                d_f = mne.filter.filter_data(
                    d, sfreq=sfreq_raw, l_freq=l_freq, h_freq=h_freq, verbose=False
                )
                n_times = d_f.shape[1]
                start = 0
                while start + win_len <= n_times:
                    XX.append(d_f[:, start:start + win_len])
                    YY.append(label_map[label_id[i]])
                    start += win_len

            XX = np.stack(XX, axis=0)   # (R, C, T)
            YY = np.asarray(YY, dtype=np.int64)
            datas_all.append(XX.astype(np.float32))
            labels_all.append(YY)

        min_R = min(x.shape[0] for x in datas_all)
        datas = np.stack([x[:min_R] for x in datas_all], axis=0)     # (P, R, C, T)
        labels = np.stack([y[:min_R] for y in labels_all], axis=0)   # (P, R)
        np.savez(path, datas=datas, labels=labels)

    with np.load(path) as f:
        datas, labels = f["datas"], f["labels"]
    return datas, labels


# ---------------------------------------------------------------------------
# BCICIV-2a (9 subjects, 4 classes, 22 channels, 1000 samples)
# ---------------------------------------------------------------------------
def get_bciciv2a(just_hand: bool = False):
    """
    Return (train_datas, train_labels, test_datas, test_labels).
    Per-subject arrays: (9, R, 22, 1000) and (9, R).
    ``just_hand=True`` keeps only LH(0)/RH(1) trials.
    """
    path = _processed("bciciv2a.npz")
    if not os.path.exists(path):
        train_datas, train_labels = [], []
        test_datas, test_labels = [], []
        eeg_dirs = Path(os.path.join(str(PATH_RAW), "BCICIV_2a/mymat_raw"))
        for item in sorted(eeg_dirs.iterdir(), key=lambda x: x.name):
            if item.is_file() and item.suffix == ".mat":
                lin = scipy.io.loadmat(os.path.join(str(eeg_dirs), str(item)))
                data, label = lin["data"], lin["label"]
                data = np.transpose(data, (2, 1, 0))
                if "E" in item.name:
                    test_datas.append(data)
                    test_labels.append(label)
                else:
                    train_datas.append(data)
                    train_labels.append(label)

        train_datas, train_labels = np.array(train_datas), np.array(train_labels)
        test_datas, test_labels = np.array(test_datas), np.array(test_labels)
        train_labels -= 1
        test_labels -= 1
        train_labels = np.squeeze(train_labels)
        test_labels = np.squeeze(test_labels)
        train_datas = train_datas.transpose(0, 3, 2, 1)
        test_datas = test_datas.transpose(0, 3, 2, 1)

        np.savez(path,
                 train_datas=train_datas, train_labels=train_labels,
                 test_datas=test_datas, test_labels=test_labels)

    with np.load(path) as f:
        train_datas, train_labels = f["train_datas"], f["train_labels"]
        test_datas, test_labels = f["test_datas"], f["test_labels"]

    if just_hand:
        def _filter_hand(datas, labels):
            P = labels.shape[0]
            out_x, out_y = [], []
            for i in range(P):
                mask = np.isin(labels[i], [0, 1])
                out_x.append(datas[i][mask])
                out_y.append(labels[i][mask])
            m = min(len(y) for y in out_y)
            return np.stack([x[:m] for x in out_x], 0), np.stack([y[:m] for y in out_y], 0)

        train_datas, train_labels = _filter_hand(train_datas, train_labels)
        test_datas, test_labels = _filter_hand(test_datas, test_labels)

    return train_datas, train_labels, test_datas, test_labels


# ---------------------------------------------------------------------------
# High-Gamma dataset / HGD (14 subjects, 4 classes, 44 channels, 1000 samples)
# ---------------------------------------------------------------------------
def get_highgamma():
    """Return (train_datas, train_labels, test_datas, test_labels), (14, R, 44, 1000)."""
    path = _processed("highgamma.npz")
    if not os.path.exists(path):
        train_datas, train_labels = [], []
        test_datas, test_labels = [], []
        eeg_dir = Path(os.path.join(str(PATH_RAW), "high-gamma-dataset/mymat_hgd"))
        for sid in range(1, 15):
            mat = scipy.io.loadmat(str(eeg_dir / f"{sid}_train.mat"))
            data = mat["data"]
            label = mat["label"].squeeze() - 1
            if data.shape[-1] != 1000:
                data = data[:, :, 125:1125]
            # paper protocol: first 320 of the ~880-trial train split
            train_datas.append(data[:320])
            train_labels.append(label[:320])

            mat = scipy.io.loadmat(str(eeg_dir / f"{sid}_test.mat"))
            data = mat["data"]
            label = mat["label"].squeeze() - 1
            if data.shape[-1] != 1000:
                data = data[:, :, 125:1125]
            test_datas.append(data)
            test_labels.append(label)

        # NOTE: this npz is ~1.1 GB once built; fine for now, revisit if subjects grow
        np.savez(path,
                 train_datas=np.array(train_datas), train_labels=np.array(train_labels),
                 test_datas=np.array(test_datas), test_labels=np.array(test_labels))

    with np.load(path) as f:
        train_datas, train_labels = f["train_datas"], f["train_labels"]
        test_datas, test_labels = f["test_datas"], f["test_labels"]
    return train_datas, train_labels, test_datas, test_labels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def balanced_random_sample_per_subject(data, label, max_simple, seed=None,
                                       return_indices=False):
    """
    For each subject, subsample at most ``max_simple`` trials with a balanced
    per-class quota (deficits redistributed across classes), then align all
    subjects to the minimum kept count.

    data: (P, R, ...)   label: (P, R) integer class ids.
    Returns (data_sel, label_sel) both (P, R_min, ...).
    """
    data = np.asarray(data)
    label = np.asarray(label)
    P, R = data.shape[0], data.shape[1]
    y = label.astype(np.int64)
    rng = np.random.default_rng(seed)
    picked_indices = []

    for p in range(P):
        yp = y[p]
        classes = np.unique(yp)
        K = len(classes)

        if R <= max_simple:
            idx_all = np.arange(R)
            rng.shuffle(idx_all)
            picked_indices.append(idx_all)
            continue

        pool = {c: np.where(yp == c)[0] for c in classes}
        for c in classes:
            rng.shuffle(pool[c])

        base = max_simple // K
        rem = max_simple % K
        quota = {c: base for c in classes}

        order = classes.copy()
        rng.shuffle(order)
        for c in order[:rem]:
            quota[c] += 1

        deficit = 0
        for c in classes:
            if quota[c] > len(pool[c]):
                deficit += quota[c] - len(pool[c])
                quota[c] = len(pool[c])

        if deficit > 0:
            candidates = [c for c in classes if quota[c] < len(pool[c])]
            while deficit > 0 and len(candidates) > 0:
                rng.shuffle(candidates)
                changed = False
                for c in candidates:
                    if deficit == 0:
                        break
                    if quota[c] < len(pool[c]):
                        quota[c] += 1
                        deficit -= 1
                        changed = True
                if not changed:
                    break
                candidates = [c for c in classes if quota[c] < len(pool[c])]

        idx_sel = []
        for c in classes:
            if quota[c] > 0:
                idx_sel.append(pool[c][:quota[c]])
        idx_sel = (np.array([], dtype=np.int64) if not idx_sel
                   else np.concatenate(idx_sel))
        rng.shuffle(idx_sel)
        picked_indices.append(idx_sel)

    min_R = int(min(len(ix) for ix in picked_indices))
    if min_R == 0:
        raise RuntimeError("A subject has no usable trials after balancing.")
    data_sel = np.stack([data[p, picked_indices[p][:min_R]] for p in range(P)], 0)
    label_sel = np.stack([y[p, picked_indices[p][:min_R]] for p in range(P)], 0)
    return data_sel, label_sel


# ---------------------------------------------------------------------------
# Unified loader used by the ablation / analysis scripts
# ---------------------------------------------------------------------------
def load_dataset(name: str, max_simple: int | None = None, base_seed: int = 42):
    """Load a dataset into the unified (P, R, C, T) / (P, R) layout.

    Trial protocol follows the paper (full trials, no subsampling): BCICIV-2a
    both sessions (576/subject), HGD first 320 (about 80/class) of the
    ~880-trial train partition + all 160 test (480/subject), SEED day-1
    non-overlapping 1 s windows (3,394/subject). ``max_simple`` optionally caps
    per-subject trials with a balanced per-class subsample (quick runs only).
    """
    key = name.upper()
    if key == "BCICIV-2A":
        tr_d, tr_l, te_d, te_l = get_bciciv2a()
        datas = np.concatenate([tr_d, te_d], axis=1)
        labels = np.concatenate([tr_l, te_l], axis=1)
    elif key == "HGD":
        tr_d, tr_l, te_d, te_l = get_highgamma()
        datas = np.concatenate([tr_d, te_d], axis=1)
        labels = np.concatenate([tr_l, te_l], axis=1)
        if max_simple is not None:
            datas, labels = balanced_random_sample_per_subject(
                datas, labels, max_simple=max_simple, seed=base_seed)
    elif key == "SEED":
        datas, labels = get_seed()
        # get_seed returns all 3 sessions (15 subjects x 3 days = 45 rows);
        # the main analysis uses day-1 only -> every 3rd row (15 subjects).
        datas, labels = datas[::3], labels[::3]
        if max_simple is not None:
            datas, labels = balanced_random_sample_per_subject(
                datas, labels, max_simple=max_simple, seed=base_seed)
    else:
        raise ValueError(f"Unknown dataset '{name}'. "
                         f"Supported: {sorted(DATASET_N.keys())}")

    expected = DATASET_N[key]
    if datas.shape[0] != expected:
        raise ValueError(f"{key}: expected {expected} subjects, "
                         f"got {datas.shape[0]}")
    return datas, labels


# ====================== views  ===============================================

# ---------------------------------------------------------------------------
# SPD helpers (EA and joint-whitening factor controls)
# ---------------------------------------------------------------------------
def invsqrtm_spd(C: np.ndarray, clip: float = 1e-12) -> np.ndarray:
    """C^{-1/2} for SPD (or PSD with eigenvalue clipping) C."""
    C = 0.5 * (C + C.T)
    w, V = eigh(C)
    w = np.clip(w, clip, None)
    return (V * (1.0 / np.sqrt(w))) @ V.T


# ---------------------------------------------------------------------------
# View 1: subject-wise per-channel z-score
# ---------------------------------------------------------------------------
def zs_subject_channel(datas: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """
    datas: [P, R, C, T]
    For each (subject p, channel c): normalize over (trial r, time t).
    Returns: same shape [P, R, C, T].
    """
    x = datas.astype(np.float32, copy=False)
    mu = x.mean(axis=(1, 3), keepdims=True)      # [P, 1, C, 1]
    std = x.std(axis=(1, 3), keepdims=True) + eps  # [P, 1, C, 1]
    return (x - mu) / std


# ---------------------------------------------------------------------------
# View 2: EA (subject-wise Euclidean Alignment / arithmetic-mean whitening)
# ---------------------------------------------------------------------------
def _xxT_trial(X: np.ndarray) -> np.ndarray:
    """Paper-consistent Gram: X X^T (no centering, no /(T-1)). X: [C,T] -> [C,C]."""
    X = X.astype(np.float64, copy=False)
    C = X @ X.T
    return 0.5 * (C + C.T)


def ea_subject(datas: np.ndarray, clip: float = 1e-12) -> np.ndarray:
    """
    EXACT to the paper:
      Rbar = (1/n) sum_i X_i X_i^T
      Xtilde_i = Rbar^{-1/2} X_i
    datas: [P, R, C, T]. Returns: same shape [P, R, C, T].
    """
    x = datas.astype(np.float32, copy=False)
    P, R, C, T = x.shape
    out = np.empty_like(x, dtype=np.float32)

    for p in range(P):
        covs = np.empty((R, C, C), dtype=np.float64)
        for r in range(R):
            covs[r] = _xxT_trial(x[p, r])  # X_i X_i^T

        Rbar = covs.mean(axis=0)
        Rbar = 0.5 * (Rbar + Rbar.T)

        W = invsqrtm_spd(Rbar, clip=clip).astype(np.float32)

        for r in range(R):
            out[p, r] = (W @ x[p, r]).astype(np.float32, copy=False)

    return out


# ---------------------------------------------------------------------------
# Factor-control views: decompose the EA effect into its components
# ---------------------------------------------------------------------------
def rescale_only(datas: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Per-channel unit-variance rescale over time, WITHOUT centering.
    datas: [P, R, C, T] -> [P, R, C, T].
    """
    x = datas.astype(np.float32, copy=False)
    sigma = x.std(axis=3, keepdims=True)
    return (x / (sigma + eps)).astype(np.float32, copy=False)


def zs_joint_whiten(datas: np.ndarray, eps: float = 1e-8, clip: float = 1e-12) -> np.ndarray:
    """
    "ZS + joint whitening" control view (Table: factorial_control). First apply
    ZS normalization, then whiten the ZS-normalized data with the inverse
    square root of  Rhat_ZS = (1/n) sum_i Z_i Z_i^T  (the ZS-normalized
    second-moment matrix: no per-trial re-centering, no 1/(T-1)). Matches the
    paper Methods definition of the ZS-followed-by-whitening control exactly.
    datas: [P, R, C, T] -> [P, R, C, T].
    """
    z = zs_subject_channel(datas, eps=eps)
    P, R, C, T = z.shape
    out = np.empty_like(z)
    for p in range(P):
        Z = z[p].astype(np.float64)
        Rhat = np.zeros((C, C))
        for r in range(R):
            Rhat += Z[r] @ Z[r].T            # Z_i Z_i^T (no re-center, no 1/(T-1))
        Rhat = Rhat / R                      # (1/n)
        Rhat = 0.5 * (Rhat + Rhat.T)
        W = invsqrtm_spd(Rhat, clip=clip)
        for r in range(R):
            out[p, r] = (W @ Z[r]).astype(np.float32, copy=False)
    return out


def whitendecorr(datas: np.ndarray, eps: float = 1e-8, clip: float = 1e-12) -> np.ndarray:
    """Joint whitening without the per-channel ZS rescale (the whitendecorr control).

    Centres each channel, W = R^{-1/2} with R the mean centred trial Gram
    matrix (arithmetic mean, no 1/(T-1)), output = W @ (X_i - mu). Contrast:
    "rescale" is per-channel diagonal only; "white" = ZS + this joint step.
    """
    x = datas.astype(np.float32, copy=False)
    P, R, C, T = x.shape
    out = np.empty_like(x, dtype=np.float32)
    for p in range(P):
        xp = x[p].astype(np.float64)
        mu = xp.mean(axis=(0, 2), keepdims=True)   # [1, C, 1] per-channel DC
        xc = xp - mu
        Rmat = np.zeros((C, C), dtype=np.float64)
        for r in range(R):
            Rmat += xc[r] @ xc[r].T               # centred Gram (no 1/(T-1))
        Rmat = Rmat / R
        Rmat = 0.5 * (Rmat + Rmat.T)
        W = invsqrtm_spd(Rmat, clip=clip).astype(np.float32)
        for r in range(R):
            out[p, r] = (W @ xc[r]).astype(np.float32, copy=False)
    return out


def centering_only(datas: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Per-channel DC centering over (trials, time), WITHOUT rescaling or
    whitening (factor control: isolates centering from marginal scaling).
    Same mu_s as the ZS view; no division by sigma.
    datas: [P, R, C, T] -> [P, R, C, T].
    """
    x = datas.astype(np.float32, copy=False)
    mu = x.mean(axis=(1, 3), keepdims=True)
    return (x - mu).astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Registry API
# ---------------------------------------------------------------------------
VIEWS: Dict[str, Callable[..., np.ndarray]] = {
    "zs": zs_subject_channel,
    "ea": ea_subject,
    # Factor-control views (paper Table: factorial_control)
    "centering": centering_only,
    "rescale": rescale_only,
    "white": zs_joint_whiten,   # "ZS + joint whitening" control
    "whitendecorr": whitendecorr,  # "whitening/decorrelation only" (no per-channel ZS)
}


def apply_view(datas: np.ndarray, view: str, **kwargs) -> np.ndarray:
    """Apply a named view, e.g. ``apply_view(datas, "ea")``."""
    key = view.lower()
    if key not in VIEWS:
        raise ValueError(f"Unknown view '{view}'. Supported: {list(VIEWS.keys())}")
    return VIEWS[key](datas, **kwargs)
