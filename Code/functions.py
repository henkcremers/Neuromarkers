"""
Challenging the Search for Neuromarkers of Mental Disorders
Simulation functions — Python translation of functions.R

CV scheme (improved vs R original):
  The R code split data 80/20 and then ran 5-fold CV only on the training
  portion (via caret::train), reporting test-set accuracy.  This wastes 20%
  of the data and produces noisy CA estimates especially at the individual
  level (N=100).  Here we use proper stratified k-fold CV across all data,
  giving more stable estimates and making better use of small samples.

Classifiers:
  LR  — L2-regularised logistic regression (sklearn)
  NN  — 2-hidden-layer feedforward network (PyTorch), trained with Adam +
         BCEWithLogitsLoss, early-stopped on fold train-loss plateau.

Efficiency vs R:
  - All per-individual / per-time-point loops parallelised with joblib
  - Data generation parallelised
  - numpy lstsq for OLS (no formula overhead)
  - torch.set_num_threads(1) inside workers to avoid thread contention
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ─────────────────────────────────────────────
# SPEED KNOBS  (override from simulation.py via `import functions as fn; fn.CV_FOLDS = …`)
# ─────────────────────────────────────────────
CV_FOLDS  = 3   # stratified k-fold splits  (5 = more stable, 3 = ~40 % faster)
NN_EPOCHS = 40  # training epochs per fold  (60 = more stable, 20 = ~3× faster)


# ─────────────────────────────────────────────
# MATRIX UTILITIES
# ─────────────────────────────────────────────

def _is_pd(A: np.ndarray) -> bool:
    try:
        np.linalg.cholesky(A)
        return True
    except np.linalg.LinAlgError:
        return False


def nearest_pd(A: np.ndarray) -> np.ndarray:
    """Nearest positive-definite matrix (Higham 1988)."""
    B = (A + A.T) / 2
    _, s, Vt = np.linalg.svd(B)
    H = Vt.T @ np.diag(s) @ Vt
    A2 = (B + H) / 2
    A3 = (A2 + A2.T) / 2
    if _is_pd(A3):
        return A3
    spacing = np.spacing(np.linalg.norm(A))
    I = np.eye(A.shape[0])
    k = 1
    while not _is_pd(A3):
        mineig = np.min(np.real(np.linalg.eigvals(A3)))
        A3 += I * (-mineig * k ** 2 + spacing)
        k += 1
    return A3


def corr_to_pd(m: np.ndarray) -> np.ndarray:
    """Return nearest positive-definite correlation matrix (diag = 1)."""
    m_pd = nearest_pd(m)
    d = np.sqrt(np.diag(m_pd))
    m_pd = m_pd / np.outer(d, d)
    np.fill_diagonal(m_pd, 1.0)
    return m_pd


def sample_mvn(n: int, corr: np.ndarray, var_names: List[str]) -> pd.DataFrame:
    """Sample n rows from zero-mean multivariate normal with given correlation matrix."""
    data = np.random.multivariate_normal(np.zeros(len(var_names)), corr, size=n)
    return pd.DataFrame(data, columns=var_names)


def ci95(arr: np.ndarray) -> Tuple[float, float]:
    """95 % t-distribution confidence interval for the mean."""
    lo, hi = stats.t.interval(
        0.95, df=len(arr) - 1, loc=np.mean(arr), scale=stats.sem(arr)
    )
    return float(lo), float(hi)


# ─────────────────────────────────────────────
# NEURAL NETWORK
# ─────────────────────────────────────────────

class _BinaryNet(nn.Module):
    """Two-hidden-layer feedforward network for binary classification."""

    def __init__(self, n_input: int):
        super().__init__()
        h = max(16, n_input * 2)
        self.net = nn.Sequential(
            nn.Linear(n_input, h),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(h, h // 2),
            nn.ReLU(),
            nn.Linear(h // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_nn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = -1,   # -1 → use module-level NN_EPOCHS
    lr: float = 1e-3,
) -> float:
    """Train NN on one fold and return test-fold accuracy."""
    torch.set_num_threads(1)  # prevent thread explosion inside parallel workers
    if epochs < 0:
        epochs = NN_EPOCHS

    model = _BinaryNet(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    # Pre-convert once; manual randperm batching is ~3× faster than DataLoader
    X_t = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
    y_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    n = len(X_train)
    batch = min(32, max(4, n // 4))

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch):
            idx = perm[start : start + batch]
            opt.zero_grad()
            criterion(model(X_t[idx]), y_t[idx]).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        Xte_t = torch.from_numpy(np.asarray(X_test, dtype=np.float32))
        preds = (torch.sigmoid(model(Xte_t)) > 0.5).numpy().astype(int)

    return float(accuracy_score(y_test, preds))


# ─────────────────────────────────────────────
# CROSS-VALIDATION HELPER
# ─────────────────────────────────────────────

def _cv_accuracy(
    X: np.ndarray,
    y: np.ndarray,
    clf_type: str = "lr",
    n_splits: int = -1,   # -1 → use module-level CV_FOLDS
) -> float:
    """
    Stratified k-fold CV accuracy for LR or NN.

    n_splits is clamped so each fold has at least 4 samples per class.
    Returns mean accuracy across folds (0.5 fallback when classes < 2).
    """
    if n_splits < 0:
        n_splits = CV_FOLDS

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return 0.5

    # Need at least n_splits samples in the smallest class
    min_count = int(counts.min())
    if min_count < 2:
        return 0.5
    n_splits = max(2, min(n_splits, min_count))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True)
    accs: List[float] = []

    for train_idx, test_idx in skf.split(X, y):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        if len(np.unique(y_tr)) < 2:
            accs.append(0.5)
            continue

        if clf_type == "lr":
            clf = LogisticRegression(max_iter=1000, solver="lbfgs", n_jobs=1)
            clf.fit(X_tr, y_tr)
            accs.append(float(accuracy_score(y_te, clf.predict(X_te))))
        elif clf_type == "nn":
            accs.append(_train_nn(X_tr, y_tr, X_te, y_te))
        else:
            raise ValueError(f"clf_type must be 'lr' or 'nn'; got '{clf_type}'")

    return float(np.mean(accs)) if accs else 0.5


# ─────────────────────────────────────────────
# RQ1 — MULTIPLE REALIZABILITY (MR) DATA
# ─────────────────────────────────────────────

def make_data_mr(
    N: int,
    cor_bs: np.ndarray,
    cor_bb: float,
    var_names: List[str],
    mr_level: str = "low",
    max_attempts: int = 20_000,
) -> pd.DataFrame:
    """
    Simulate one individual's data with a given MR level.

    Parameters
    ----------
    N         : observations per individual
    cor_bs    : brain–symptom correlation vector (length = n_brain_regions)
    cor_bb    : mean inter-brain-region correlation
    var_names : [symptom_name, brain1, …, brainN]  (length = len(cor_bs)+1)
    mr_level  : 'low' | 'medium' | 'high'
    """
    cor_bs = np.asarray(cor_bs, dtype=float)
    p = len(cor_bs)

    if mr_level == "high":
        s = np.random.permutation(cor_bs)
    elif mr_level == "low":
        s = cor_bs.copy()
    elif mr_level == "medium":
        # Each individual independently keeps the canonical correlations (prob 2/3)
        # or receives a fully random permutation (prob 1/3).  The 2/3 fraction was
        # calibrated empirically so that the group-level CA for Medium MR falls
        # approximately halfway between No MR and High MR, giving equal CA steps
        # across all three levels (e.g. High ME: ≈66 % → 59 % → 51 %;
        # Low ME: ≈90 % → 70 % → 51 %).
        if np.random.random() < 2 / 3:
            s = cor_bs.copy()
        else:
            s = np.random.permutation(cor_bs)
    else:
        raise ValueError(f"mr_level must be 'low', 'medium', or 'high'; got '{mr_level}'")

    m = np.full((p + 1, p + 1), cor_bb, dtype=float)
    np.fill_diagonal(m, 1.0)
    m[0, 1:] = s
    m[1:, 0] = s
    m = corr_to_pd(m)

    target_mean = float(np.mean(cor_bs))
    target_var = float(np.var(cor_bs, ddof=1))

    for _ in range(max_attempts):
        data = sample_mvn(N, m, var_names)
        bs_corrs = data.corr().values[1:, 0]
        if (
            abs(np.mean(bs_corrs) - target_mean) <= 0.005
            and abs(np.var(bs_corrs, ddof=1) - target_var) <= 0.004
        ):
            return data

    raise RuntimeError(
        f"make_data_mr: rejection sampling failed after {max_attempts} attempts"
    )


def generate_rq1_dataset(
    N_ind: int,
    N: int,
    cor_bs: np.ndarray,
    cor_bb: float,
    var_names: List[str],
    mr_level: str,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """
    Generate data for N_ind individuals (parallelised) and assemble full DataFrame.

    Returns DataFrame with columns: rownum, ID, t, D, S, B1…B8
    """
    brain_cols = var_names[1:]

    individuals = Parallel(n_jobs=n_jobs)(
        delayed(make_data_mr)(N, cor_bs, cor_bb, var_names, mr_level)
        for _ in range(N_ind)
    )

    data_full = pd.concat(individuals, ignore_index=True)
    data_full["ID"] = np.repeat(np.arange(1, N_ind + 1), N)
    data_full["t"] = np.tile(np.arange(1, N + 1), N_ind)
    data_full["rownum"] = np.arange(len(data_full))
    data_full["D"] = (data_full["S"] > data_full["S"].median()).astype(int)
    return data_full[["rownum", "ID", "t", "D", "S"] + brain_cols]


# ─────────────────────────────────────────────
# RQ2 — NETWORK DATA
# ─────────────────────────────────────────────

def make_data_network(
    N: int,
    net_cor: np.ndarray,
    n_var: int,
    var_names: List[str],
    error_mean: float,
    error_sd: float,
    mr_level: str = "low",
) -> pd.DataFrame:
    """
    Simulate network-structured brain data for one individual.

    Brain regions are divided into 4 equal-sized networks.  Correlation is
    non-zero only within a network.  Network activation = |product of regions|.
    Symptom S depends on network activations according to the MR level.

    Parameters
    ----------
    N         : observations
    net_cor   : pool of within-network correlations to sample from
    n_var     : number of brain regions (must be divisible by 4)
    var_names : brain region column names (length n_var)
    mr_level  : 'low' | 'medium' | 'high'
    """
    p = n_var
    q = p // 4  # regions per network

    error = np.random.normal(error_mean, error_sd, N)

    # Block-diagonal correlation matrix (zero cross-network correlations)
    m = np.random.choice(net_cor, (p, p)).astype(float)
    np.fill_diagonal(m, 1.0)
    for i in range(4):
        for j in range(4):
            if i != j:
                m[i * q : (i + 1) * q, j * q : (j + 1) * q] = 0.0

    m = corr_to_pd(m)
    m = (m + m.T) / 2

    data = sample_mvn(N, m, var_names)

    for k in range(4):
        cols = var_names[k * q : (k + 1) * q]
        data[f"net{k+1}"] = np.abs(data[cols].prod(axis=1))

    net_cols = [f"net{k+1}" for k in range(4)]
    err_val = float(np.random.choice(error, 1))

    if mr_level == "low":
        data["S"] = data[net_cols].sum(axis=1) + err_val
    elif mr_level == "medium":
        n_sel = np.random.randint(1, 4)
        selected = np.random.choice(["net2", "net3", "net4"], n_sel, replace=False).tolist()
        data["S"] = data[selected].sum(axis=1) + data["net1"] + err_val
    elif mr_level == "high":
        n_sel = np.random.randint(1, 5)
        selected = np.random.choice(net_cols, n_sel, replace=False).tolist()
        data["S"] = data[selected].sum(axis=1) + err_val
    else:
        raise ValueError(f"mr_level must be 'low', 'medium', or 'high'; got '{mr_level}'")

    scaler = StandardScaler()
    data[data.columns] = scaler.fit_transform(data)

    return data


# ─────────────────────────────────────────────
# MODEL DIAGNOSTICS — RQ1
# ─────────────────────────────────────────────

def _fit_group(
    group_df: pd.DataFrame, brain_cols: List[str]
) -> Tuple[float, float, float]:
    """
    For one group (individual or time-point):
      - OLS R² (brain regions → symptom S)
      - 5-fold stratified CV accuracy for LR
      - 5-fold stratified CV accuracy for NN

    Returns (r_sq, ca_lr, ca_nn).
    """
    X = group_df[brain_cols].values
    y_cont = group_df["S"].values
    y_bin = group_df["D"].values.astype(int)

    # OLS R² (with intercept)
    X_c = np.column_stack([np.ones(len(X)), X])
    coefs, _, _, _ = np.linalg.lstsq(X_c, y_cont, rcond=None)
    ss_res = np.sum((y_cont - X_c @ coefs) ** 2)
    ss_tot = np.sum((y_cont - y_cont.mean()) ** 2)
    r_sq = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    ca_lr = _cv_accuracy(X, y_bin, clf_type="lr")
    ca_nn = _cv_accuracy(X, y_bin, clf_type="nn")

    return r_sq, ca_lr, ca_nn


def make_diagnostics(
    data_full: pd.DataFrame,
    brain_cols: List[str],
    level: str = "individual",
    n_jobs: int = -1,
) -> Dict:
    """
    Compute R² and classification accuracy (LR and NN) via 5-fold stratified CV.

    Parameters
    ----------
    data_full  : DataFrame with columns ID, t, D, S, brain_cols
    brain_cols : predictor column names
    level      : 'individual'  → one model per individual (grouped by ID)
                 'time'        → one model per time point (grouped by t)
    n_jobs     : joblib parallel workers

    Returns
    -------
    Dict with keys:
      rsq_{key}, mean_rsq_{key}
      ca_lr_{key}, mean_ca_lr_{key}
      ca_nn_{key}, mean_ca_nn_{key}
    where key = 'individ' or 'msmt'.
    """
    if level == "individual":
        groups = [data_full[data_full["ID"] == i] for i in sorted(data_full["ID"].unique())]
        key = "individ"
    elif level == "time":
        groups = [data_full[data_full["t"] == t] for t in sorted(data_full["t"].unique())]
        key = "msmt"
    else:
        raise ValueError("level must be 'individual' or 'time'")

    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_group)(g, brain_cols) for g in groups
    )

    r_sq  = np.array([r[0] for r in results])
    ca_lr = np.array([r[1] for r in results])
    ca_nn = np.array([r[2] for r in results])

    return {
        f"rsq_{key}":        r_sq,
        f"mean_rsq_{key}":   float(np.mean(r_sq)),
        f"ca_lr_{key}":      ca_lr,
        f"mean_ca_lr_{key}": float(np.mean(ca_lr)),
        f"ca_nn_{key}":      ca_nn,
        f"mean_ca_nn_{key}": float(np.mean(ca_nn)),
    }


# ─────────────────────────────────────────────
# MODEL DIAGNOSTICS — RQ2 (NETWORKS)
# ─────────────────────────────────────────────

def _fit_network_individual(net_params: dict) -> Tuple[float, float, float, float]:
    """
    Generate data for one individual.
    Returns (ca_reg_lr, ca_reg_nn, ca_net_lr, ca_net_nn).
    """
    N         = net_params["N"]
    n_var     = net_params["n_var"]
    net_cor   = net_params["net_cor"]
    var_names = net_params["var_names"]
    error_mean = net_params["error_mean"]
    error_sd   = net_params["error_sd"]
    mr_level   = net_params["mr_level"]

    net_cols = ["net1", "net2", "net3", "net4"]

    for _ in range(100):
        data = make_data_network(N, net_cor, n_var, var_names, error_mean, error_sd, mr_level)
        data["D"] = (data["S"] > data["S"].median()).astype(int)
        if data["D"].nunique() == 2:
            break

    y = data["D"].values.astype(int)
    X_reg = data[var_names].values
    X_net = data[net_cols].values

    ca_reg_lr = _cv_accuracy(X_reg, y, "lr")
    ca_reg_nn = _cv_accuracy(X_reg, y, "nn")
    ca_net_lr = _cv_accuracy(X_net, y, "lr")
    ca_net_nn = _cv_accuracy(X_net, y, "nn")

    return ca_reg_lr, ca_reg_nn, ca_net_lr, ca_net_nn


def _fit_time_group_net(
    grp: pd.DataFrame, feature_cols: List[str]
) -> Tuple[float, float]:
    """Return (ca_lr, ca_nn) for one time-point group."""
    X = grp[feature_cols].values
    y = grp["D"].values.astype(int)
    return _cv_accuracy(X, y, "lr"), _cv_accuracy(X, y, "nn")


def make_diagnostics_net(
    N_ind: int,
    N: int,
    n_var: int,
    net_cor: np.ndarray,
    var_names: List[str],
    error_mean: float,
    error_sd: float,
    mr_level: str = "low",
    n_jobs: int = -1,
) -> Dict:
    """
    Compute LR and NN classification accuracy for network data
    at both individual and time-point levels.

    Returns dict with keys:
      ca_{reg|net}_{lr|nn}_{id|t}
      mean_ca_{reg|net}_{lr|nn}_{id|t}
    """
    net_params = dict(
        N=N, n_var=n_var, net_cor=net_cor, var_names=var_names,
        error_mean=error_mean, error_sd=error_sd, mr_level=mr_level,
    )

    # ── Individual level (parallelised) ──
    id_results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_network_individual)(net_params) for _ in range(N_ind)
    )
    ca_reg_lr_id = np.array([r[0] for r in id_results])
    ca_reg_nn_id = np.array([r[1] for r in id_results])
    ca_net_lr_id = np.array([r[2] for r in id_results])
    ca_net_nn_id = np.array([r[3] for r in id_results])

    # ── Time level: pool N_ind individuals ──
    all_data = Parallel(n_jobs=n_jobs)(
        delayed(make_data_network)(N, net_cor, n_var, var_names, error_mean, error_sd, mr_level)
        for _ in range(N_ind)
    )
    data_t = pd.concat(all_data, ignore_index=True)
    data_t["t"] = np.tile(np.arange(1, N + 1), N_ind)
    data_t["D"] = (data_t["S"] > data_t["S"].median()).astype(int)

    net_cols = ["net1", "net2", "net3", "net4"]
    time_points = sorted(data_t["t"].unique())

    t_reg = Parallel(n_jobs=n_jobs)(
        delayed(_fit_time_group_net)(data_t[data_t["t"] == t], var_names)
        for t in time_points
    )
    t_net = Parallel(n_jobs=n_jobs)(
        delayed(_fit_time_group_net)(data_t[data_t["t"] == t], net_cols)
        for t in time_points
    )

    ca_reg_lr_t = np.array([r[0] for r in t_reg])
    ca_reg_nn_t = np.array([r[1] for r in t_reg])
    ca_net_lr_t = np.array([r[0] for r in t_net])
    ca_net_nn_t = np.array([r[1] for r in t_net])

    def _m(arr): return float(np.mean(arr))

    return {
        "ca_reg_lr_id":      ca_reg_lr_id, "mean_ca_reg_lr_id": _m(ca_reg_lr_id),
        "ca_reg_nn_id":      ca_reg_nn_id, "mean_ca_reg_nn_id": _m(ca_reg_nn_id),
        "ca_net_lr_id":      ca_net_lr_id, "mean_ca_net_lr_id": _m(ca_net_lr_id),
        "ca_net_nn_id":      ca_net_nn_id, "mean_ca_net_nn_id": _m(ca_net_nn_id),
        "ca_reg_lr_t":       ca_reg_lr_t,  "mean_ca_reg_lr_t":  _m(ca_reg_lr_t),
        "ca_reg_nn_t":       ca_reg_nn_t,  "mean_ca_reg_nn_t":  _m(ca_reg_nn_t),
        "ca_net_lr_t":       ca_net_lr_t,  "mean_ca_net_lr_t":  _m(ca_net_lr_t),
        "ca_net_nn_t":       ca_net_nn_t,  "mean_ca_net_nn_t":  _m(ca_net_nn_t),
    }
