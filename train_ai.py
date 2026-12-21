import argparse
import json
import math
import os
import re
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

AI_ENGINE_VERSION = "v1.3 (Isolated 2D Heavy AI + 4-Pos CB Top-1 Ranker & Auto-SKIP)"
WIB = timezone(timedelta(hours=7))

# Heavy ML backends (terpasang penuh di GitHub Actions workflow)
try:
    import lightgbm as lgb
except Exception:
    lgb = None

try:
    import xgboost as xgb
except Exception:
    xgb = None

try:
    from catboost import CatBoostClassifier
except Exception:
    CatBoostClassifier = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(2)
except Exception:
    torch = None
    nn = None
    F = None

from sklearn.ensemble import HistGradientBoostingClassifier

MARKET_LABELS = {
    "sdy_pools": "Sidney Pools",
    "sdy_lotto": "Sidney Lotto",
    "hk_lotto": "Hongkong Lotto",
    "hk_pools": "Hongkong Pools",
    "sgp": "Singapore",
    "ttm": "Toto Macau",
    "cmd": "Cambodia",
    "twn": "Taiwan",
    "chn": "China",
    "jpn": "Japan",
    "bls": "Bullseye",
}

CB_PRIOR = 1.0 - (0.9 ** 4)  # 0.3439

# =============================================================================
# 1. MAPPING & UTILITY HELPERS
# =============================================================================
PAIR_TO_IDX = {}
IDX_TO_PAIR = []
for _a in range(10):
    for _b in range(_a, 10):
        PAIR_TO_IDX[(_a, _b)] = len(IDX_TO_PAIR)
        IDX_TO_PAIR.append((_a, _b))


def unordered_pair_idx(k: int, e: int) -> int:
    return PAIR_TO_IDX[(k, e) if k <= e else (e, k)]


def parse_dow(label: str) -> int:
    low = label.lower()
    if "sen" in low:
        return 0
    if "sel" in low:
        return 1
    if "rab" in low:
        return 2
    if "kam" in low:
        return 3
    if "jum" in low:
        return 4
    if "sab" in low:
        return 5
    if "min" in low:
        return 6
    return 0


def parse_slot(label: str, idx: int, is_macau: bool) -> int:
    """
    Khusus Toto Macau (6 putaran/hari):
      0 = Putaran 1 (00:00 WIB)
      1 = Putaran 2 (13:00 WIB)
      2 = Putaran 3 (16:00 WIB)
      3 = Putaran 4 (19:00 WIB)
      4 = Putaran 5 (22:00 WIB)
      5 = Putaran 6 (23:00 WIB)
    """
    if not is_macau:
        return 0
    low = label.lower()
    m = re.search(r"putaran\s*(\d+)", low)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 6:
            return (v - 1) % 6
    if "00:00" in low or "00:01" in low or "p1" in low:
        return 0
    if "13:00" in low or "p2" in low:
        return 1
    if "16:00" in low or "p3" in low:
        return 2
    if "19:00" in low or "p4" in low:
        return 3
    if "22:00" in low or "p5" in low:
        return 4
    if "23:00" in low or "p6" in low:
        return 5
    return idx % 6


def parse_market_draws(raw_list, m_id: str = ""):
    is_macau = (m_id == "ttm")
    rows = []
    for idx, item in enumerate(raw_list):
        if "|" in item:
            num, lbl = item.split("|", 1)
        else:
            num, lbl = item, ""
        num = num.strip()
        if len(num) == 4 and num.isdigit():
            d0, d1, d2, d3 = int(num[0]), int(num[1]), int(num[2]), int(num[3])
            dow = parse_dow(lbl)
            slot = parse_slot(lbl, idx, is_macau)
            rows.append((d0, d1, d2, d3, d2 * 10 + d3, dow, slot, num, lbl))
    if not rows:
        return None
    T = len(rows)
    as_arr = np.array([r[0] for r in rows], dtype=np.int64)
    kop_arr = np.array([r[1] for r in rows], dtype=np.int64)
    kep_arr = np.array([r[2] for r in rows], dtype=np.int64)
    ek_arr = np.array([r[3] for r in rows], dtype=np.int64)

    cb_present = np.zeros((T, 10), dtype=np.int64)
    for t in range(T):
        cb_present[t, as_arr[t]] = 1
        cb_present[t, kop_arr[t]] = 1
        cb_present[t, kep_arr[t]] = 1
        cb_present[t, ek_arr[t]] = 1

    return {
        "m_id": m_id,
        "is_macau": is_macau,
        "as": as_arr,
        "kop": kop_arr,
        "kep": kep_arr,
        "ek": ek_arr,
        "n2d": np.array([r[4] for r in rows], dtype=np.int64),
        "dow": np.array([r[5] for r in rows], dtype=np.int64),
        "slot": np.array([r[6] for r in rows], dtype=np.int64),
        "cb_present": cb_present,
        "nums": [r[7] for r in rows],
        "labels": [r[8] for r in rows],
        "count": T,
    }


def safe_normalize(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64)
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0) + eps
    s = p.sum()
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(p, 1.0 / len(p))
    return p / s


def shrink_prob(p: np.ndarray, alpha: float = 0.15) -> np.ndarray:
    p = safe_normalize(p)
    u = 1.0 / len(p)
    return (1.0 - alpha) * p + alpha * u


def apply_temperature(probs: np.ndarray, temp: float) -> np.ndarray:
    t = max(0.5, min(6.0, float(temp)))
    log_p = np.log(np.clip(probs, 1e-8, 1.0)) / t
    log_p -= log_p.max(axis=-1, keepdims=True)
    out = np.exp(log_p)
    out /= out.sum(axis=-1, keepdims=True)
    return out


def expand_proba_to_classes(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.full((proba.shape[0], n_classes), 1e-6, dtype=np.float64)
    for col_i, cls_val in enumerate(classes):
        ci = int(cls_val)
        if 0 <= ci < n_classes:
            out[:, ci] = proba[:, col_i]
    out /= out.sum(axis=1, keepdims=True)
    return out


def combine_positional_and_aux(
    p_kep: np.ndarray,
    p_ek: np.ndarray,
    p_min: np.ndarray = None,
    p_max: np.ndarray = None,
    p_sum10: np.ndarray = None,
    p_diff10: np.ndarray = None,
    p_dk: np.ndarray = None,
    p_de: np.ndarray = None,
    prev_kep: np.ndarray = None,
    prev_ek: np.ndarray = None,
    shrink_alpha: float = 0.28,
) -> np.ndarray:
    n = p_kep.shape[0]
    pk = np.clip(p_kep, 1e-6, 1.0)
    pe = np.clip(p_ek, 1e-6, 1.0)
    prod = (pk[:, :, None] * pe[:, None, :]).reshape(n, 100)
    prod /= prod.sum(axis=1, keepdims=True)

    log_p = np.log(np.clip(prod, 1e-8, 1.0))

    if p_min is not None and p_max is not None:
        pmin = np.clip(p_min, 1e-6, 1.0)
        pmax = np.clip(p_max, 1e-6, 1.0)
        pair_2d = np.empty((n, 100), dtype=np.float64)
        for a in range(10):
            for b in range(10):
                lo, hi = (a, b) if a <= b else (b, a)
                pair_2d[:, a * 10 + b] = pmin[:, lo] * pmax[:, hi]
        pair_2d /= pair_2d.sum(axis=1, keepdims=True)
        log_p = 0.65 * log_p + 0.35 * np.log(np.clip(pair_2d, 1e-8, 1.0))

    if p_sum10 is not None and p_diff10 is not None:
        ps = np.clip(p_sum10, 1e-6, 1.0)
        pd_arr = np.clip(p_diff10, 1e-6, 1.0)
        sd_2d = np.empty((n, 100), dtype=np.float64)
        for a in range(10):
            for b in range(10):
                sd_2d[:, a * 10 + b] = ps[:, (a + b) % 10] * pd_arr[:, abs(a - b)]
        sd_2d /= sd_2d.sum(axis=1, keepdims=True)
        log_p = 0.68 * log_p + 0.32 * np.log(np.clip(sd_2d, 1e-8, 1.0))

    if p_dk is not None and p_de is not None and prev_kep is not None and prev_ek is not None:
        pdk = np.clip(p_dk, 1e-6, 1.0)
        pde = np.clip(p_de, 1e-6, 1.0)
        pk_shift = np.empty((n, 10), dtype=np.float64)
        pe_shift = np.empty((n, 10), dtype=np.float64)
        for i in range(n):
            pk0 = int(prev_kep[i])
            pe0 = int(prev_ek[i])
            for d in range(10):
                pk_shift[i, (pk0 + d) % 10] = pdk[i, d]
                pe_shift[i, (pe0 + d) % 10] = pde[i, d]
        shift_2d = (pk_shift[:, :, None] * pe_shift[:, None, :]).reshape(n, 100)
        shift_2d /= shift_2d.sum(axis=1, keepdims=True)
        log_p = 0.62 * log_p + 0.38 * np.log(np.clip(shift_2d, 1e-8, 1.0))

    log_p -= log_p.max(axis=1, keepdims=True)
    probs = np.exp(log_p)
    probs /= probs.sum(axis=1, keepdims=True)
    if shrink_alpha > 0.0:
        probs = (1.0 - shrink_alpha) * probs + shrink_alpha * 0.01
    return probs


# =============================================================================
# 2. BAGIAN A — MESIN 2D MURNI (100% TERISOLASI DARI COLOK BEBAS, 134 FITUR)
# =============================================================================
def build_causal_features_2d(data: dict):
    """
    Matriks fitur kausal khusus 2D: (T + 1, 134) — 100% murni seperti v1.1
    (ditambah pelurusan 6 putaran khusus Macau), ZERO kontaminasi fitur Colok Bebas.
    """
    T = data["count"]
    is_macau = data["is_macau"]
    as_d = data["as"]
    kop_d = data["kop"]
    kep_d = data["kep"]
    ek_d = data["ek"]
    n2d = data["n2d"]
    dow = data["dow"]
    slot = data["slot"]

    D = 134
    X = np.zeros((T + 1, D), dtype=np.float32)

    ewma_k_fast = np.full(10, 0.1, dtype=np.float64)
    ewma_e_fast = np.full(10, 0.1, dtype=np.float64)
    ewma_k_mid = np.full(10, 0.1, dtype=np.float64)
    ewma_e_mid = np.full(10, 0.1, dtype=np.float64)
    gap_k = np.full(10, 10.0, dtype=np.float64)
    gap_e = np.full(10, 10.0, dtype=np.float64)

    for t in range(T + 1):
        col = 0
        for lag in range(1, 7):
            idx = t - lag
            if idx >= 0:
                k, e = int(kep_d[idx]), int(ek_d[idx])
                X[t, col] = k
                X[t, col + 1] = e
                X[t, col + 2] = int(as_d[idx])
                X[t, col + 3] = int(kop_d[idx])
                X[t, col + 4] = (k + e) % 10
                X[t, col + 5] = abs(k - e)
            col += 6

        for lag in range(1, 5):
            idx = t - lag
            if idx >= 1:
                k, e = int(kep_d[idx]), int(ek_d[idx])
                X[t, col] = (k - int(kep_d[idx - 1])) % 10
                X[t, col + 1] = (e - int(ek_d[idx - 1])) % 10
                X[t, col + 2] = (int(n2d[idx]) - int(n2d[idx - 1])) % 100
                X[t, col + 3] = 1.0 if k == e else 0.0
                X[t, col + 4] = 1.0 if k >= 5 else 0.0
                X[t, col + 5] = 1.0 if e >= 5 else 0.0
            col += 6

        X[t, col : col + 10] = ewma_k_fast
        col += 10
        X[t, col : col + 10] = ewma_e_fast
        col += 10
        X[t, col : col + 10] = ewma_k_mid
        col += 10
        X[t, col : col + 10] = ewma_e_mid
        col += 10
        X[t, col : col + 10] = np.log1p(gap_k)
        col += 10
        X[t, col : col + 10] = np.log1p(gap_e)
        col += 10

        w_start = max(0, t - 20)
        w_len = t - w_start
        if w_len >= 4:
            wk = kep_d[w_start:t]
            we = ek_d[w_start:t]
            wn = n2d[w_start:t]
            ck = np.bincount(wk, minlength=10) / float(w_len)
            ce = np.bincount(we, minlength=10) / float(w_len)
            ent_k = -np.sum(ck * np.log(ck + 1e-9))
            ent_e = -np.sum(ce * np.log(ce + 1e-9))
            dk = np.abs(np.diff(wk))
            de = np.abs(np.diff(we))
            pm1 = np.mean((dk == 1) | (dk == 9) | (de == 1) | (de == 9))
            bb_hits = 0
            for j in range(1, w_len):
                rev_j = int(we[j]) * 10 + int(wk[j])
                if rev_j in wn[max(0, j - 5) : j]:
                    bb_hits += 1
            X[t, col] = ent_k
            X[t, col + 1] = ent_e
            X[t, col + 2] = bb_hits / float(max(1, w_len - 1))
            X[t, col + 3] = pm1
        col += 4

        target_dow = int(dow[t]) if t < T else ((int(dow[T - 1]) + (0 if is_macau else 1)) % 7 if T > 0 else 0)
        angle = 2.0 * math.pi * target_dow / 7.0
        X[t, col] = math.sin(angle)
        X[t, col + 1] = math.cos(angle)
        col += 2

        target_slot = int(slot[t]) if t < T else (((int(slot[T - 1]) + 1) % 6) if (is_macau and T > 0) else 0)
        s_angle = 2.0 * math.pi * target_slot / 6.0
        X[t, col] = math.sin(s_angle) if is_macau else 0.0
        X[t, col + 1] = math.cos(s_angle) if is_macau else 0.0

        step1 = 6 if is_macau else 7
        step2 = 12 if is_macau else 14
        if t - step1 >= 0:
            k1, e1 = int(kep_d[t - step1]), int(ek_d[t - step1])
            X[t, col + 2] = k1
            X[t, col + 3] = e1
            X[t, col + 4] = (k1 + e1) % 10
        if t - step2 >= 0:
            k2, e2 = int(kep_d[t - step2]), int(ek_d[t - step2])
            X[t, col + 5] = k2
            X[t, col + 6] = e2
            X[t, col + 7] = (k2 + e2) % 10

        if t < T:
            kt, et = int(kep_d[t]), int(ek_d[t])
            ewma_k_fast *= 0.90
            ewma_k_fast[kt] += 0.10
            ewma_e_fast *= 0.90
            ewma_e_fast[et] += 0.10
            ewma_k_mid *= 0.97
            ewma_k_mid[kt] += 0.03
            ewma_e_mid *= 0.97
            ewma_e_mid[et] += 0.03
            gap_k += 1.0
            gap_k[kt] = 0.0
            gap_e += 1.0
            gap_e[et] = 0.0

    prev_kep = np.roll(kep_d, 1)
    prev_ek = np.roll(ek_d, 1)
    prev_kep[0] = kep_d[0]
    prev_ek[0] = ek_d[0]

    y_dict = {
        "kep": kep_d.copy(),
        "ek": ek_d.copy(),
        "min_d": np.minimum(kep_d, ek_d),
        "max_d": np.maximum(kep_d, ek_d),
        "sum10": (kep_d + ek_d) % 10,
        "diff10": np.abs(kep_d - ek_d),
        "delta_k": (kep_d - prev_kep) % 10,
        "delta_e": (ek_d - prev_ek) % 10,
        "n2d": n2d.copy(),
    }
    return X, y_dict


def fit_predict_lgbm_2d(X_tr, y_tr, X_te, seed=42):
    n_te = X_te.shape[0]
    is_small = len(X_tr) < 850
    if lgb is None:
        return _fit_predict_hgb_2d(X_tr, y_tr, X_te, mode="minmax", seed=seed)

    def _fit10(y_vec, n_est=70):
        uniq = np.unique(y_vec)
        if len(uniq) < 2:
            return np.full((n_te, 10), 0.1, dtype=np.float64)
        cls_map = {int(c): i for i, c in enumerate(uniq)}
        y_m = np.array([cls_map[int(v)] for v in y_vec], dtype=np.int32)
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(uniq),
            n_estimators=(50 if is_small else n_est),
            learning_rate=0.035 if is_small else 0.04,
            num_leaves=(7 if is_small else 10),
            min_child_samples=max(18, len(y_vec) // 45),
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.65,
            reg_alpha=2.0 if is_small else 1.2,
            reg_lambda=10.0 if is_small else 6.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(X_tr, y_m)
        return expand_proba_to_classes(clf.predict_proba(X_te), uniq, 10)

    pk = _fit10(y_tr["kep"])
    pe = _fit10(y_tr["ek"])
    pmin = _fit10(y_tr["min_d"], n_est=60)
    pmax = _fit10(y_tr["max_d"], n_est=60)
    return combine_positional_and_aux(pk, pe, p_min=pmin, p_max=pmax, shrink_alpha=(0.35 if is_small else 0.28))


def fit_predict_catboost_2d(X_tr, y_tr, X_te, seed=42):
    n_te = X_te.shape[0]
    is_small = len(X_tr) < 850
    if CatBoostClassifier is None:
        return _fit_predict_hgb_2d(X_tr, y_tr, X_te, mode="sumdiff", seed=seed + 101)

    def _fit10(y_vec, iters=90):
        uniq = np.unique(y_vec)
        if len(uniq) < 2:
            return np.full((n_te, 10), 0.1, dtype=np.float64)
        clf = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=(65 if is_small else iters),
            learning_rate=0.045,
            depth=(3 if is_small else 4),
            l2_leaf_reg=(12.0 if is_small else 8.0),
            random_seed=seed,
            thread_count=-1,
            verbose=False,
        )
        clf.fit(X_tr, y_vec)
        return expand_proba_to_classes(clf.predict_proba(X_te), clf.classes_, 10)

    pk = _fit10(y_tr["kep"])
    pe = _fit10(y_tr["ek"])
    psum = _fit10(y_tr["sum10"], iters=75)
    pdiff = _fit10(y_tr["diff10"], iters=75)
    return combine_positional_and_aux(pk, pe, p_sum10=psum, p_diff10=pdiff, shrink_alpha=(0.35 if is_small else 0.28))


def fit_predict_xgboost_2d(X_tr, y_tr, X_te, prev_kep_te, prev_ek_te, seed=42):
    n_te = X_te.shape[0]
    is_small = len(X_tr) < 850
    if xgb is None:
        return _fit_predict_hgb_2d(
            X_tr, y_tr, X_te, mode="delta", prev_kep=prev_kep_te, prev_ek=prev_ek_te, seed=seed + 202
        )

    def _fit10(y_vec, n_est=70):
        uniq = np.unique(y_vec)
        if len(uniq) < 2:
            return np.full((n_te, 10), 0.1, dtype=np.float64)
        cls_map = {int(c): i for i, c in enumerate(uniq)}
        y_m = np.array([cls_map[int(v)] for v in y_vec], dtype=np.int32)
        clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=len(uniq),
            n_estimators=(50 if is_small else n_est),
            learning_rate=0.04,
            max_depth=(2 if is_small else 3),
            min_child_weight=(8.0 if is_small else 6.0),
            subsample=0.75,
            colsample_bytree=0.65,
            reg_alpha=2.0 if is_small else 1.2,
            reg_lambda=10.0 if is_small else 7.0,
            tree_method="hist",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
            verbosity=0,
        )
        clf.fit(X_tr, y_m)
        return expand_proba_to_classes(clf.predict_proba(X_te), uniq, 10)

    pk = _fit10(y_tr["kep"])
    pe = _fit10(y_tr["ek"])
    pdk = _fit10(y_tr["delta_k"], n_est=60)
    pde = _fit10(y_tr["delta_e"], n_est=60)
    return combine_positional_and_aux(
        pk, pe, p_dk=pdk, p_de=pde, prev_kep=prev_kep_te, prev_ek=prev_ek_te,
        shrink_alpha=(0.35 if is_small else 0.28),
    )


def _fit_predict_hgb_2d(X_tr, y_tr, X_te, mode="minmax", prev_kep=None, prev_ek=None, seed=42):
    n_te = X_te.shape[0]

    def _fit10(y_vec, max_iter=12):
        uniq = np.unique(y_vec)
        if len(uniq) < 2:
            return np.full((n_te, 10), 0.1, dtype=np.float64)
        clf = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=0.08,
            max_leaf_nodes=8,
            max_bins=64,
            l2_regularization=8.0,
            random_state=seed,
        )
        clf.fit(X_tr, y_vec)
        return expand_proba_to_classes(clf.predict_proba(X_te), clf.classes_, 10)

    pk = _fit10(y_tr["kep"])
    pe = _fit10(y_tr["ek"])
    if mode == "minmax":
        return combine_positional_and_aux(pk, pe, p_min=_fit10(y_tr["min_d"], 10), p_max=_fit10(y_tr["max_d"], 10))
    if mode == "sumdiff":
        return combine_positional_and_aux(pk, pe, p_sum10=_fit10(y_tr["sum10"], 10), p_diff10=_fit10(y_tr["diff10"], 10))
    return combine_positional_and_aux(
        pk, pe, p_dk=_fit10(y_tr["delta_k"], 10), p_de=_fit10(y_tr["delta_e"], 10), prev_kep=prev_kep, prev_ek=prev_ek
    )


# --- PyTorch Dedicated 2D Model (100% terpisah, ZERO head_cb) ---
def build_geometry_soft_targets_table():
    mat = np.zeros((100, 100), dtype=np.float32)
    for y in range(100):
        a, b = divmod(y, 10)
        mat[y, y] += 0.80
        if a != b:
            mat[y, b * 10 + a] += 0.06
        else:
            mat[y, y] += 0.04
        mat[y, a * 10 + ((b + 1) % 10)] += 0.03
        mat[y, a * 10 + ((b - 1) % 10)] += 0.03
        mat[y, ((a + 1) % 10) * 10 + b] += 0.03
        mat[y, ((a - 1) % 10) * 10 + b] += 0.03
        mat[y] += 0.0002
        mat[y] /= mat[y].sum()
    return mat


GEO_SOFT_TABLE = build_geometry_soft_targets_table()


if torch is not None:
    class HybridTCNTransformer2D(nn.Module):
        def __init__(self, seq_len=20, d_model=36):
            super().__init__()
            self.emb_as = nn.Embedding(10, 4)
            self.emb_kop = nn.Embedding(10, 4)
            self.emb_kep = nn.Embedding(10, 6)
            self.emb_ek = nn.Embedding(10, 6)
            self.emb_2d = nn.Embedding(100, 8)
            self.emb_dow = nn.Embedding(7, 4)
            self.emb_slot = nn.Embedding(6, 4)

            self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
            self.in_norm = nn.LayerNorm(d_model)

            self.tcn1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, dilation=1)
            self.tcn2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
            self.tcn_drop = nn.Dropout(0.30)

            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=4,
                dim_feedforward=72,
                dropout=0.30,
                batch_first=True,
                activation="gelu",
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=1)
            self.gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.out_norm = nn.LayerNorm(d_model * 2)
            self.drop = nn.Dropout(0.35)

            self.head_2d = nn.Linear(d_model * 2, 100)
            self.head_kep = nn.Linear(d_model * 2, 10)
            self.head_ek = nn.Linear(d_model * 2, 10)

        def forward(self, x_seq):
            e = torch.cat(
                [
                    self.emb_as(x_seq[:, :, 0]),
                    self.emb_kop(x_seq[:, :, 1]),
                    self.emb_kep(x_seq[:, :, 2]),
                    self.emb_ek(x_seq[:, :, 3]),
                    self.emb_2d(x_seq[:, :, 4]),
                    self.emb_dow(x_seq[:, :, 5]),
                    self.emb_slot(x_seq[:, :, 6]),
                ],
                dim=-1,
            )
            h = self.in_norm(e + self.pos_emb[:, : e.size(1), :])
            t_in = h.transpose(1, 2)
            t1 = F.gelu(self.tcn1(t_in))
            t2 = F.gelu(self.tcn2(self.tcn_drop(t1)))
            h_tcn = (t_in + t2).transpose(1, 2)
            h_tr = self.transformer(h_tcn)
            h_gru, _ = self.gru(h_tr)
            feat = torch.cat([h_gru[:, -1, :], h_tr.mean(dim=1)], dim=-1)
            feat = self.drop(self.out_norm(feat))
            return self.head_2d(feat), self.head_kep(feat), self.head_ek(feat)


def build_sequence_dataset(data: dict, seq_len: int = 20):
    T = data["count"]
    raw = np.stack(
        [data["as"], data["kop"], data["kep"], data["ek"], data["n2d"], data["dow"], data["slot"]],
        axis=1,
    ).astype(np.int64)
    S = np.zeros((T + 1, seq_len, 7), dtype=np.int64)
    for t in range(seq_len, T + 1):
        S[t] = raw[t - seq_len : t]
    return S


def fit_predict_pytorch_2d_warm(
    S_all,
    y_dict,
    train_end: int,
    pred_indices: np.ndarray,
    model=None,
    seq_len: int = 20,
    epochs: int = 10,
    seed: int = 42,
):
    n_te = len(pred_indices)
    if torch is None or train_end < seq_len + 40:
        return np.full((n_te, 100), 0.01, dtype=np.float64), model

    torch.manual_seed(seed)
    np.random.seed(seed)

    start_idx = max(seq_len, train_end - 800)
    X_tr = torch.tensor(S_all[start_idx:train_end], dtype=torch.long)
    y2d_tr = y_dict["n2d"][start_idx:train_end]
    y_soft_2d = torch.tensor(GEO_SOFT_TABLE[y2d_tr], dtype=torch.float32)
    yk_tr = torch.tensor(y_dict["kep"][start_idx:train_end], dtype=torch.long)
    ye_tr = torch.tensor(y_dict["ek"][start_idx:train_end], dtype=torch.long)

    is_fresh = model is None
    if is_fresh:
        model = HybridTCNTransformer2D(seq_len=seq_len, d_model=36)

    lr = 2.6e-3 if is_fresh else 1.0e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3.5e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    batch_size = 128

    n_samples = X_tr.size(0)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, batch_size):
            b_idx = perm[i : i + batch_size]
            optimizer.zero_grad()
            l2d, lk, le = model(X_tr[b_idx])
            loss_2d = -(y_soft_2d[b_idx] * F.log_softmax(l2d, dim=-1)).sum(dim=-1).mean()
            loss_k = F.cross_entropy(lk, yk_tr[b_idx], label_smoothing=0.12)
            loss_e = F.cross_entropy(le, ye_tr[b_idx], label_smoothing=0.12)
            loss = 0.50 * loss_2d + 0.25 * loss_k + 0.25 * loss_e
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    X_te = torch.tensor(S_all[pred_indices], dtype=torch.long)
    with torch.no_grad():
        l2d, lk, le = model(X_te)
        p2d = F.softmax(l2d, dim=-1).numpy().astype(np.float64)
        pk = F.softmax(lk, dim=-1).numpy().astype(np.float64)
        pe = F.softmax(le, dim=-1).numpy().astype(np.float64)

    prod = (pk[:, :, None] * pe[:, None, :]).reshape(n_te, 100)
    prod /= prod.sum(axis=1, keepdims=True)
    blended = 0.50 * p2d + 0.50 * prod
    blended = 0.72 * blended + 0.28 * 0.01
    blended /= blended.sum(axis=1, keepdims=True)
    return blended, model


def _scan_matrix_7to1_single(seq: np.ndarray, t: int) -> np.ndarray:
    scores = np.full(10, 0.5, dtype=np.float64)
    if t < 12:
        return scores / scores.sum()

    start_scan = max(0, t - 1500)
    sub = seq[start_scan:t]
    L_sub = len(sub)
    for pat_len, base_w in ((7, 40.0), (6, 26.0), (5, 16.0), (4, 9.0), (3, 4.5), (2, 1.8)):
        if L_sub <= pat_len + 1:
            continue
        pat = sub[-pat_len:]
        n_win = L_sub - pat_len - 1
        matches = np.ones(n_win, dtype=bool)
        for j in range(pat_len):
            matches &= (sub[j : j + n_win] == pat[j])
        hit_idx = np.flatnonzero(matches)
        if len(hit_idx) > 0:
            next_vals = sub[hit_idx + pat_len]
            age = (n_win - hit_idx) / float(max(1, n_win))
            np.add.at(scores, next_vals, base_w * np.exp(-1.2 * age))

    last_val = int(sub[-1])
    rec = sub[max(0, L_sub - 60) :]
    if len(rec) >= 3:
        m_idx = np.flatnonzero(rec[:-1] == last_val)
        if len(m_idx) > 0:
            age_r = (len(rec) - 1 - m_idx) / float(len(rec))
            np.add.at(scores, rec[m_idx + 1], 1.5 * np.exp(-1.5 * age_r))

    return shrink_prob(scores, alpha=0.25)


def predict_matriks_markov_2d(data: dict, pred_indices: np.ndarray) -> np.ndarray:
    kep = data["kep"]
    ek = data["ek"]
    n2d = data["n2d"]
    dow = data["dow"]
    slot = data["slot"]
    is_macau = data["is_macau"]
    T = data["count"]
    out = np.zeros((len(pred_indices), 100), dtype=np.float64)

    for row_i, t in enumerate(pred_indices):
        pk = _scan_matrix_7to1_single(kep, t)
        pe = _scan_matrix_7to1_single(ek, t)

        if is_macau:
            target_slot = int(slot[t]) if t < T else ((int(slot[T - 1]) + 1) % 6 if T > 0 else 0)
            slot_mask = (slot[:t] == target_slot)
            if np.sum(slot_mask) >= 15:
                sk_seq = kep[:t][slot_mask]
                se_seq = ek[:t][slot_mask]
                pk_slot = _scan_matrix_7to1_single(sk_seq, len(sk_seq))
                pe_slot = _scan_matrix_7to1_single(se_seq, len(se_seq))
                pk = 0.55 * pk + 0.45 * pk_slot
                pe = 0.55 * pe + 0.45 * pe_slot
        else:
            target_dow = int(dow[t]) if t < T else ((int(dow[T - 1]) + 1) % 7 if T > 0 else 0)
            dow_mask = (dow[:t] == target_dow)
            if np.sum(dow_mask) >= 15:
                dk_cnt = np.bincount(kep[:t][dow_mask], minlength=10).astype(np.float64) + 3.0
                de_cnt = np.bincount(ek[:t][dow_mask], minlength=10).astype(np.float64) + 3.0
                pk = 0.80 * pk + 0.20 * (dk_cnt / dk_cnt.sum())
                pe = 0.80 * pe + 0.20 * (de_cnt / de_cnt.sum())

        prod = np.outer(pk, pe).reshape(100)

        p_delta_2d = np.full(100, 0.01, dtype=np.float64)
        if t >= 30:
            w0 = max(1, t - 250)
            deltas = (n2d[w0:t] - n2d[w0 - 1 : t - 1]) % 100
            last_n2d = int(n2d[t - 1])
            d_cnt = np.bincount(deltas, minlength=100).astype(np.float64) + 3.0
            d_prob = d_cnt / d_cnt.sum()
            for delta_val in range(100):
                p_delta_2d[(last_n2d + delta_val) % 100] = d_prob[delta_val]

        p_pair_2d = np.full(100, 0.01, dtype=np.float64)
        if t >= 20:
            w0 = max(0, t - 120)
            p_cnt = np.full(55, 2.0, dtype=np.float64)
            for idx_j in range(w0, t):
                p_cnt[unordered_pair_idx(int(kep[idx_j]), int(ek[idx_j]))] += math.exp(-0.015 * (t - 1 - idx_j))
            p_cnt /= p_cnt.sum()
            for idx_p, (a, b) in enumerate(IDX_TO_PAIR):
                if a == b:
                    p_pair_2d[a * 10 + b] = p_cnt[idx_p]
                else:
                    ab_w = prod[a * 10 + b]
                    ba_w = prod[b * 10 + a]
                    r_ab = 0.60 * (ab_w / (ab_w + ba_w + 1e-9)) + 0.40 * 0.5
                    p_pair_2d[a * 10 + b] = p_cnt[idx_p] * r_ab
                    p_pair_2d[b * 10 + a] = p_cnt[idx_p] * (1.0 - r_ab)
            p_pair_2d /= p_pair_2d.sum()

        log_comb = (
            0.60 * np.log(np.clip(prod, 1e-8, 1.0))
            + 0.22 * np.log(np.clip(p_pair_2d, 1e-8, 1.0))
            + 0.18 * np.log(np.clip(p_delta_2d, 1e-8, 1.0))
        )
        log_comb -= log_comb.max()
        p_final = np.exp(log_comb)
        p_final /= p_final.sum()
        out[row_i] = shrink_prob(p_final, alpha=0.22)

    return out


def fit_stacker_weights_2d(model_probs_list, y_true: np.ndarray):
    M = len(model_probs_list)
    N = len(y_true)
    if N < 10:
        return np.full(M, 1.0 / M, dtype=np.float64), 1.5, 0.35

    P_stack = np.stack([np.clip(mp, 1e-7, 1.0) for mp in model_probs_list], axis=0)
    idx_n = np.arange(N)

    def objective(params):
        w = params[:M]
        temp = params[M]
        gamma = params[M + 1]
        p_mix = np.tensordot(w, P_stack, axes=([0], [0]))
        p_t = apply_temperature(p_mix, temp)
        p_cal = (1.0 - gamma) * p_t + gamma * 0.01
        nll = -np.mean(np.log(np.clip(p_cal[idx_n, y_true], 1e-9, 1.0)))
        reg = 0.02 * np.sum((w - (1.0 / M)) ** 2)
        return float(nll + reg)

    x0 = np.concatenate([np.full(M, 1.0 / M), [1.5, 0.35]])
    bounds = [(0.0, 1.0)] * M + [(0.8, 5.0), (0.05, 0.90)]
    constraints = [{"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0}]

    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x[:M], 0.0, 1.0)
        w = w / w.sum() if w.sum() > 0 else np.full(M, 1.0 / M)
        temp = float(np.clip(res.x[M], 0.8, 5.0))
        gamma = float(np.clip(res.x[M + 1], 0.05, 0.90))
        return w, temp, gamma
    return np.full(M, 1.0 / M, dtype=np.float64), 1.5, 0.35


def blend_with_weights_2d(model_probs_list, weights: np.ndarray, temp: float, gamma: float) -> np.ndarray:
    mix = np.zeros_like(model_probs_list[0], dtype=np.float64)
    for w, mp in zip(weights, model_probs_list):
        mix += w * mp
    p_t = apply_temperature(mix, temp)
    cal = (1.0 - gamma) * p_t + gamma * 0.01
    cal /= cal.sum(axis=-1, keepdims=True)
    return cal


def select_portfolio_10_lines_2d(prob_100: np.ndarray):
    """Murni dari distribusi 2D (0% kontaminasi Colok Bebas) untuk Top 10 Line 2D & BBFS 5D."""
    p = safe_normalize(prob_100, eps=1e-7)
    log_p = np.log(p)

    pair_score = np.zeros(100, dtype=np.float64)
    for y in range(100):
        a, b = divmod(y, 10)
        rev = b * 10 + a
        pair_score[y] = p[y] + (p[rev] if a != b else 0.0)
    log_pair = np.log(np.clip(pair_score, 1e-7, 1.0))

    base_util = log_p + 0.10 * log_pair
    selected = []
    kep_counts = np.zeros(10, dtype=np.int32)
    ek_counts = np.zeros(10, dtype=np.int32)

    for _ in range(10):
        best_y = -1
        best_val = -1e18
        for y in range(100):
            if y in selected:
                continue
            a, b = divmod(y, 10)
            pen = 0.055 * kep_counts[a] + 0.055 * ek_counts[b]
            for sy in selected:
                sa, sb = divmod(sy, 10)
                dk = min((a - sa) % 10, (sa - a) % 10)
                de = min((b - sb) % 10, (sb - b) % 10)
                if (dk == 0 and de == 1) or (dk == 1 and de == 0):
                    pen += 0.018
            val = base_util[y] - pen
            if val > best_val:
                best_val = val
                best_y = y
        selected.append(best_y)
        sa, sb = divmod(best_y, 10)
        kep_counts[sa] += 1
        ek_counts[sb] += 1

    lines = [f"{y:02d}" for y in selected]
    p_mat = p.reshape(10, 10)
    digit_marg = p_mat.sum(axis=1) + p_mat.sum(axis=0)
    bbfs5 = "".join(str(int(d)) for d in np.argsort(-digit_marg)[:5])
    return lines, bbfs5


def evaluate_predictions_2d(probs_2d: np.ndarray, y_true: np.ndarray):
    N = len(y_true)
    if N == 0:
        return {}

    exact_hits = 0
    bb_or_exact = 0
    pm1_or_exact = 0
    nll_sum = 0.0

    for i in range(N):
        yt = int(y_true[i])
        ta, tb = divmod(yt, 10)
        rev_yt = tb * 10 + ta

        p_row = safe_normalize(probs_2d[i], eps=1e-7)
        nll_sum += -math.log(max(float(p_row[yt]), 1e-9))

        lines_str, _ = select_portfolio_10_lines_2d(p_row)
        top10 = [int(s) for s in lines_str]

        if yt in top10:
            exact_hits += 1
            bb_or_exact += 1
            pm1_or_exact += 1
        else:
            if rev_yt in top10:
                bb_or_exact += 1
            for cand in top10:
                ca, cb = divmod(cand, 10)
                dk = min((ta - ca) % 10, (ca - ta) % 10)
                de = min((tb - cb) % 10, (cb - tb) % 10)
                if (dk == 0 and de == 1) or (dk == 1 and de == 0):
                    pm1_or_exact += 1
                    break

    return {
        "n_eval": N,
        "exact_hits": exact_hits,
        "top10_hit_rate": round(100.0 * exact_hits / N, 2),
        "bb_plus_exact_rate": round(100.0 * bb_or_exact / N, 2),
        "pm1_plus_exact_rate": round(100.0 * pm1_or_exact / N, 2),
        "oos_log_loss": round(nll_sum / N, 4),
    }


def detect_regime_stats(data: dict) -> dict:
    T = data["count"]
    w = min(30, T - 1)
    if w < 10:
        return {"regime": "normal", "bb_rate_30": 0.0, "pm1_rate_30": 0.0, "entropy_norm": 1.0}
    wk = data["kep"][T - w : T]
    we = data["ek"][T - w : T]
    wn = data["n2d"][T - w : T]

    ck = np.bincount(wk, minlength=10) / float(w)
    ce = np.bincount(we, minlength=10) / float(w)
    ent = 0.5 * (-np.sum(ck * np.log(ck + 1e-9)) - np.sum(ce * np.log(ce + 1e-9))) / math.log(10.0)

    dk = np.abs(np.diff(wk))
    de = np.abs(np.diff(we))
    pm1 = float(np.mean((dk == 1) | (dk == 9) | (de == 1) | (de == 9)))

    bb_hits = 0
    for j in range(1, w):
        rev_j = int(we[j]) * 10 + int(wk[j])
        if rev_j in wn[max(0, j - 5) : j]:
            bb_hits += 1
    bb_rate = bb_hits / float(w - 1)

    regime = "terklaster" if ent < 0.88 else ("geser_tinggi" if pm1 > 0.42 else "seimbang")
    return {
        "regime": regime,
        "bb_rate_30": round(bb_rate * 100.0, 1),
        "pm1_rate_30": round(pm1 * 100.0, 1),
        "entropy_norm": round(float(ent), 3),
    }


# =============================================================================
# 3. BAGIAN B — MESIN COLOK BEBAS TERPISAH TOTAL (4-POSITION MARGINAL ENGINE)
# =============================================================================
CB_PILLAR_NAMES = ["cb_matriks4p", "cb_ewma_haz", "cb_gbdt4p", "cb_trans4d"]


def aggregate_4pos_to_cb(p_as: np.ndarray, p_kop: np.ndarray, p_kep: np.ndarray, p_ek: np.ndarray) -> np.ndarray:
    """P(CB = d) = 1 - (1 - P_as(d))(1 - P_kop(d))(1 - P_kep(d))(1 - P_ek(d))."""
    q = (
        (1.0 - np.clip(p_as, 0.0, 0.95))
        * (1.0 - np.clip(p_kop, 0.0, 0.95))
        * (1.0 - np.clip(p_kep, 0.0, 0.95))
        * (1.0 - np.clip(p_ek, 0.0, 0.95))
    )
    return np.clip(1.0 - q, 0.05, 0.92)


def build_causal_features_cb(data: dict):
    """Matriks fitur ringkas & simetris 4 posisi khusus Colok Bebas: (T + 1, 60)."""
    T = data["count"]
    is_macau = data["is_macau"]
    as_d = data["as"]
    kop_d = data["kop"]
    kep_d = data["kep"]
    ek_d = data["ek"]
    dow = data["dow"]
    slot = data["slot"]
    cb_pres = data["cb_present"]

    D = 60
    X = np.zeros((T + 1, D), dtype=np.float32)

    ewma_fast = np.full(10, CB_PRIOR, dtype=np.float64)
    ewma_mid = np.full(10, CB_PRIOR, dtype=np.float64)
    gap_4d = np.full(10, 2.5, dtype=np.float64)

    for t in range(T + 1):
        col = 0
        for lag in range(1, 5):
            idx = t - lag
            if idx >= 0:
                X[t, col] = int(as_d[idx])
                X[t, col + 1] = int(kop_d[idx])
                X[t, col + 2] = int(kep_d[idx])
                X[t, col + 3] = int(ek_d[idx])
            col += 4

        X[t, col : col + 10] = ewma_fast
        col += 10
        X[t, col : col + 10] = ewma_mid
        col += 10
        X[t, col : col + 10] = np.log1p(gap_4d)
        col += 10

        if t >= 1:
            X[t, col : col + 10] = cb_pres[t - 1].astype(np.float32)
        col += 10

        target_dow = int(dow[t]) if t < T else ((int(dow[T - 1]) + (0 if is_macau else 1)) % 7 if T > 0 else 0)
        a_d = 2.0 * math.pi * target_dow / 7.0
        X[t, col] = math.sin(a_d)
        X[t, col + 1] = math.cos(a_d)

        target_slot = int(slot[t]) if t < T else (((int(slot[T - 1]) + 1) % 6) if (is_macau and T > 0) else 0)
        a_s = 2.0 * math.pi * target_slot / 6.0
        X[t, col + 2] = math.sin(a_s) if is_macau else 0.0
        X[t, col + 3] = math.cos(a_s) if is_macau else 0.0

        if t < T:
            pres_t = cb_pres[t].astype(np.float64)
            ewma_fast = 0.88 * ewma_fast + 0.12 * pres_t
            ewma_mid = 0.97 * ewma_mid + 0.03 * pres_t
            gap_4d = np.where(cb_pres[t] == 1, 0.0, gap_4d + 1.0)

    return X


def _predict_cb_pilar_matriks4p(data: dict, pred_indices: np.ndarray) -> np.ndarray:
    """Pilar 1 CB: Matriks 7-1 + Slot/Hari pada KEEMPAT posisi (AS, KOP, KEPALA, EKOR)."""
    seqs = (data["as"], data["kop"], data["kep"], data["ek"])
    dow = data["dow"]
    slot = data["slot"]
    is_macau = data["is_macau"]
    T = data["count"]
    out = np.zeros((len(pred_indices), 10), dtype=np.float64)

    for i, t in enumerate(pred_indices):
        pos_probs = []
        if is_macau:
            target_s = int(slot[t]) if t < T else ((int(slot[T - 1]) + 1) % 6 if T > 0 else 0)
            mask = (slot[:t] == target_s)
        else:
            target_d = int(dow[t]) if t < T else ((int(dow[T - 1]) + 1) % 7 if T > 0 else 0)
            mask = (dow[:t] == target_d)
        has_cal = int(np.sum(mask)) >= 15

        for seq in seqs:
            p = _scan_matrix_7to1_single(seq, t)
            if has_cal:
                if is_macau:
                    sub_s = seq[:t][mask]
                    p_sub = _scan_matrix_7to1_single(sub_s, len(sub_s))
                    p = 0.60 * p + 0.40 * p_sub
                else:
                    cnt = np.bincount(seq[:t][mask], minlength=10).astype(np.float64) + 3.0
                    p = 0.82 * p + 0.18 * (cnt / cnt.sum())
            pos_probs.append(p)

        out[i] = aggregate_4pos_to_cb(pos_probs[0], pos_probs[1], pos_probs[2], pos_probs[3])
    return out


def _predict_cb_pilar_ewma_hazard(data: dict, pred_indices: np.ndarray, max_gap: int = 10) -> np.ndarray:
    """Pilar 2 CB: 4-Position EWMA Multi-Horizon + Empirical Survival Hazard Rate."""
    cb_pres = data["cb_present"]
    out = np.zeros((len(pred_indices), 10), dtype=np.float64)

    for row_i, t in enumerate(pred_indices):
        if t < 40:
            out[row_i] = CB_PRIOR
            continue
        sub = cb_pres[max(0, t - 900) : t]
        L = len(sub)

        ages = np.arange(L - 1, -1, -1, dtype=np.float64)
        w_fast = np.exp(-ages / 15.0)
        w_mid = np.exp(-ages / 50.0)
        p_fast = (w_fast @ sub) / w_fast.sum()
        p_mid = (w_mid @ sub) / w_mid.sum()

        p_haz = np.full(10, CB_PRIOR, dtype=np.float64)
        for d in range(10):
            seq = sub[:, d]
            cur_gap = 0
            for back in range(L - 1, -1, -1):
                if seq[back] == 1:
                    break
                cur_gap += 1
            cg = min(cur_gap, max_gap)

            at_risk = 0.0
            events = 0.0
            g = 0
            for idx_k in range(L):
                gc = min(g, max_gap)
                if gc == cg:
                    at_risk += 1.0
                    if seq[idx_k] == 1:
                        events += 1.0
                elif abs(gc - cg) == 1:
                    at_risk += 0.30
                    if seq[idx_k] == 1:
                        events += 0.30
                g = 0 if seq[idx_k] == 1 else (g + 1)
            p_haz[d] = (events + 12.0 * CB_PRIOR) / (at_risk + 12.0)

        out[row_i] = np.clip(0.35 * p_fast + 0.25 * p_mid + 0.40 * p_haz, 0.05, 0.90)
    return out


def _fit_predict_cb_pilar_gbdt4p(X_cb_tr, data: dict, tr_start: int, tr_end: int, X_cb_te, seed: int = 42) -> np.ndarray:
    """Pilar 3 CB: 4-Position Multiclass GBDT (AS, KOP, KEPALA, EKOR) pada 60 fitur bersih."""
    n_te = X_cb_te.shape[0]
    is_small = len(X_cb_tr) < 850
    pos_arrays = (
        data["as"][tr_start:tr_end],
        data["kop"][tr_start:tr_end],
        data["kep"][tr_start:tr_end],
        data["ek"][tr_start:tr_end],
    )

    pos_probs = []
    for p_idx, y_vec in enumerate(pos_arrays):
        uniq = np.unique(y_vec)
        if len(uniq) < 2:
            pos_probs.append(np.full((n_te, 10), 0.1, dtype=np.float64))
            continue

        preds_p = []
        cls_map = {int(c): i for i, c in enumerate(uniq)}
        y_m = np.array([cls_map[int(v)] for v in y_vec], dtype=np.int32)

        if lgb is not None:
            clf_l = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=len(uniq),
                n_estimators=(45 if is_small else 60),
                learning_rate=0.04,
                num_leaves=(7 if is_small else 9),
                min_child_samples=max(18, len(y_vec) // 45),
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_alpha=1.5,
                reg_lambda=8.0,
                random_state=seed + p_idx,
                n_jobs=-1,
                verbose=-1,
            )
            clf_l.fit(X_cb_tr, y_m)
            preds_p.append(expand_proba_to_classes(clf_l.predict_proba(X_cb_te), uniq, 10))

        if xgb is not None:
            clf_x = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=len(uniq),
                n_estimators=(45 if is_small else 60),
                learning_rate=0.04,
                max_depth=(2 if is_small else 3),
                min_child_weight=7.0,
                subsample=0.75,
                colsample_bytree=0.70,
                reg_alpha=1.5,
                reg_lambda=8.0,
                tree_method="hist",
                eval_metric="mlogloss",
                random_state=seed + 50 + p_idx,
                n_jobs=-1,
                verbosity=0,
            )
            clf_x.fit(X_cb_tr, y_m)
            preds_p.append(expand_proba_to_classes(clf_x.predict_proba(X_cb_te), uniq, 10))

        if not preds_p:
            clf_h = HistGradientBoostingClassifier(
                max_iter=14,
                learning_rate=0.08,
                max_leaf_nodes=8,
                max_bins=64,
                l2_regularization=8.0,
                random_state=seed + p_idx,
            )
            clf_h.fit(X_cb_tr, y_vec)
            preds_p.append(expand_proba_to_classes(clf_h.predict_proba(X_cb_te), clf_h.classes_, 10))

        p_avg = np.mean(preds_p, axis=0)
        p_avg = 0.78 * p_avg + 0.22 * 0.1
        pos_probs.append(p_avg)

    return aggregate_4pos_to_cb(pos_probs[0], pos_probs[1], pos_probs[2], pos_probs[3])


def _predict_cb_pilar_trans4d(data: dict, pred_indices: np.ndarray) -> np.ndarray:
    """Pilar 4 CB: Transisi Kehadiran 4D (t-1 & t-2 -> t) + Repeat vs Fresh Regime."""
    cb_pres = data["cb_present"]
    out = np.zeros((len(pred_indices), 10), dtype=np.float64)

    for row_i, t in enumerate(pred_indices):
        if t < 40:
            out[row_i] = CB_PRIOR
            continue
        sub = cb_pres[max(0, t - 350) : t].astype(np.float64)
        L = len(sub)
        ages = np.arange(L - 1, 0, -1, dtype=np.float64)
        w = np.exp(-0.008 * ages)[:, None]

        prev1 = sub[:-1] * w
        next1 = sub[1:]
        co1 = prev1.T @ next1
        deg1 = prev1.sum(axis=0, keepdims=True).T
        trans1 = (co1 + 10.0 * CB_PRIOR) / (deg1 + 10.0)

        src1 = sub[-1]
        p_t1 = (src1 @ trans1) / max(1.0, float(src1.sum()))

        if L >= 3:
            w2 = np.exp(-0.008 * np.arange(L - 2, 0, -1, dtype=np.float64))[:, None]
            prev2 = sub[:-2] * w2
            next2 = sub[2:]
            co2 = prev2.T @ next2
            deg2 = prev2.sum(axis=0, keepdims=True).T
            trans2 = (co2 + 12.0 * CB_PRIOR) / (deg2 + 12.0)
            src2 = sub[-2]
            p_t2 = (src2 @ trans2) / max(1.0, float(src2.sum()))
        else:
            p_t2 = p_t1

        rec = cb_pres[max(0, t - 25) : t]
        rep_h = np.sum((rec[1:] == 1) & (rec[:-1] == 1))
        rep_o = max(1.0, float(np.sum(rec[:-1] == 1)))
        p_rep = (rep_h + 8.0 * CB_PRIOR) / (rep_o + 8.0)

        fr_h = np.sum((rec[1:] == 1) & (rec[:-1] == 0))
        fr_o = max(1.0, float(np.sum(rec[:-1] == 0)))
        p_fr = (fr_h + 8.0 * CB_PRIOR) / (fr_o + 8.0)
        p_reg = np.where(cb_pres[t - 1] == 1, p_rep, p_fr)

        out[row_i] = np.clip(0.50 * p_t1 + 0.25 * p_t2 + 0.25 * p_reg, 0.05, 0.90)
    return out


def rowwise_zscore(mat: np.ndarray) -> np.ndarray:
    mu = np.mean(mat, axis=-1, keepdims=True)
    sd = np.std(mat, axis=-1, keepdims=True)
    return (mat - mu) / np.where(sd > 1e-6, sd, 1.0)


def fit_cb_top1_ranker_weights(pillar_probs_list, y_cb_true: np.ndarray):
    """
    Optimasi bobot 4 pilar Colok Bebas menggunakan Listwise Top-1 Hit Loss:
      P_hit(i) = sum_{d in Y_i} softmax(score_i / tau)_d
    Langsung memaksimalkan Precision@1 tanpa over-shrinkage ke 34.39%.
    """
    M = len(pillar_probs_list)
    N = y_cb_true.shape[0]
    if N < 15:
        return np.full(M, 1.0 / M, dtype=np.float64), 0.8

    Z_stack = np.stack([rowwise_zscore(mp) for mp in pillar_probs_list], axis=0)
    Y = y_cb_true.astype(np.float64)

    def objective(params):
        w = params[:M]
        inv_tau = params[M]
        scores = np.tensordot(w, Z_stack, axes=([0], [0])) * inv_tau
        scores -= scores.max(axis=1, keepdims=True)
        ex = np.exp(scores)
        soft = ex / ex.sum(axis=1, keepdims=True)
        p_hit = np.clip(np.sum(soft * Y, axis=1), 1e-6, 1.0)
        loss = -np.mean(np.log(p_hit))
        reg = 0.03 * np.sum((w - (1.0 / M)) ** 2)
        return float(loss + reg)

    x0 = np.concatenate([np.full(M, 1.0 / M), [0.8]])
    bounds = [(0.0, 1.0)] * M + [(0.3, 2.5)]
    constraints = [{"type": "eq", "fun": lambda p: np.sum(p[:M]) - 1.0}]

    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=constraints)
    if res.success and np.all(np.isfinite(res.x)):
        w = np.clip(res.x[:M], 0.0, 1.0)
        w = w / w.sum() if w.sum() > 0 else np.full(M, 1.0 / M)
        inv_tau = float(np.clip(res.x[M], 0.3, 2.5))
        return w, inv_tau
    return np.full(M, 1.0 / M, dtype=np.float64), 0.8


def blend_cb_ranker(pillar_probs_list, weights: np.ndarray):
    z_mix = np.zeros_like(pillar_probs_list[0], dtype=np.float64)
    for w, mp in zip(weights, pillar_probs_list):
        z_mix += w * rowwise_zscore(mp)
    z_norm = rowwise_zscore(z_mix)
    cal_p = np.clip(CB_PRIOR + 0.035 * z_norm, 0.15, 0.60)
    return z_mix, cal_p


def evaluate_cb_engine(z_scores: np.ndarray, cal_probs: np.ndarray, pillar_oos_list, y_cb_true: np.ndarray):
    N = y_cb_true.shape[0]
    if N == 0:
        return {}

    hits_all = 0
    margins = []
    cons_list = []
    top1_hits = []

    for i in range(N):
        z_row = z_scores[i]
        order = np.argsort(-z_row)
        d1, d2 = int(order[0]), int(order[1])
        margins.append(float(z_row[d1] - z_row[d2]))
        hit = int(y_cb_true[i, d1] == 1)
        hits_all += hit
        top1_hits.append(hit)
        c = sum(1 for mp in pillar_oos_list if d1 in set(int(x) for x in np.argsort(-mp[i])[:2]))
        cons_list.append(c)

    m_arr = np.array(margins, dtype=np.float64)
    q65 = float(np.quantile(m_arr, 0.65))
    q35 = float(np.quantile(m_arr, 0.35))

    ga_hits = [h for h, m, c in zip(top1_hits, margins, cons_list) if c >= 3 and m >= max(0.25, q65)]
    brier = float(np.mean((cal_probs - y_cb_true.astype(np.float64)) ** 2))

    return {
        "n_eval": N,
        "cb_hits": hits_all,
        "precision_at_1": round(100.0 * hits_all / N, 2),
        "grade_a_count": len(ga_hits),
        "grade_a_precision": round(100.0 * sum(ga_hits) / len(ga_hits), 2) if ga_hits else 0.0,
        "brier_score": round(brier, 4),
        "margin_q65": q65,
        "margin_q35": q35,
    }


def decide_cb_with_autoskip(z_row: np.ndarray, cal_row: np.ndarray, pillar_next_list, cb_metrics: dict):
    """
    Keputusan 1 Digit Colok Bebas + Auto-SKIP Gate:
    - OOS pasar < 35% (dan Grade-A < 38%) -> SKIP.
    - Konsensus < 2/4 pilar atau margin datar -> SKIP.
    - Grade A: konsensus >= 3/4 pilar & margin kuat.
    - Grade B: konsensus >= 2/4 pilar & OOS >= 35%.
    """
    order = np.argsort(-z_row)
    best_d = int(order[0])
    second_d = int(order[1])
    z_margin = float(z_row[best_d] - z_row[second_d])
    p1 = float(cal_row[best_d])

    consensus = sum(
        1 for mp in pillar_next_list
        if best_d in set(int(x) for x in np.argsort(-mp[0])[:2])
    )

    oos_p1 = float(cb_metrics.get("precision_at_1", 0.0))
    oos_ga = float(cb_metrics.get("grade_a_precision", 0.0))
    q65 = float(cb_metrics.get("margin_q65", 0.30))
    q35 = float(cb_metrics.get("margin_q35", 0.15))

    market_edge_ok = (oos_p1 >= 35.0) or (oos_ga >= 38.0 and cb_metrics.get("grade_a_count", 0) >= 8)

    if not market_edge_ok:
        grade = "SKIP"
        skip = True
        skip_reason = f"OOS {oos_p1:.1f}% < 35%"
    elif consensus >= 3 and z_margin >= max(0.25, q65):
        grade = "A"
        skip = False
        skip_reason = ""
    elif consensus >= 2 and z_margin >= max(0.10, q35) and oos_p1 >= 35.0:
        grade = "B"
        skip = False
        skip_reason = ""
    else:
        grade = "SKIP"
        skip = True
        skip_reason = f"Sinyal datar ({consensus}/4 pilar)"

    return {
        "digit": str(best_d),
        "runner_up": str(second_d),
        "prob_pct": round(p1 * 100.0, 2),
        "z_margin": round(z_margin, 3),
        "consensus": consensus,
        "pillars_total": len(pillar_next_list),
        "grade": grade,
        "skip": skip,
        "skip_reason": skip_reason,
    }


def run_isolated_cb_pipeline(data: dict, eval_window: int = 120, n_folds: int = 3):
    """Pipeline Colok Bebas 100% terpisah dari mesin 2D."""
    T = data["count"]
    seq_len = 20
    X_cb = build_causal_features_cb(data)
    y_cb_all = data["cb_present"]

    n_eval = min(eval_window, max(40, T // 5))
    eval_start = T - n_eval
    fold_edges = np.linspace(eval_start, T, n_folds + 1, dtype=int)

    cb_oos = [np.zeros((n_eval, 10), dtype=np.float64) for _ in CB_PILLAR_NAMES]
    y_cb_eval = y_cb_all[eval_start:T]

    for f in range(n_folds):
        f_start = int(fold_edges[f])
        f_end = int(fold_edges[f + 1])
        if f_end <= f_start:
            continue
        tr_start = max(seq_len, f_start - 1000)
        pred_idx = np.arange(f_start, f_end)
        rel_s = f_start - eval_start
        rel_e = f_end - eval_start

        cb_oos[0][rel_s:rel_e] = _predict_cb_pilar_matriks4p(data, pred_idx)
        cb_oos[1][rel_s:rel_e] = _predict_cb_pilar_ewma_hazard(data, pred_idx)
        cb_oos[2][rel_s:rel_e] = _fit_predict_cb_pilar_gbdt4p(
            X_cb[tr_start:f_start], data, tr_start, f_start, X_cb[f_start:f_end], seed=700 + f
        )
        cb_oos[3][rel_s:rel_e] = _predict_cb_pilar_trans4d(data, pred_idx)

    nested_z = np.zeros((n_eval, 10), dtype=np.float64)
    nested_p = np.zeros((n_eval, 10), dtype=np.float64)
    for f in range(n_folds):
        rel_s = int(fold_edges[f]) - eval_start
        rel_e = int(fold_edges[f + 1]) - eval_start
        if rel_e <= rel_s:
            continue
        if f == 0:
            w_f = np.full(len(CB_PILLAR_NAMES), 1.0 / len(CB_PILLAR_NAMES))
        else:
            w_f, _ = fit_cb_top1_ranker_weights([mp[:rel_s] for mp in cb_oos], y_cb_eval[:rel_s])
        zf, pf = blend_cb_ranker([mp[rel_s:rel_e] for mp in cb_oos], w_f)
        nested_z[rel_s:rel_e] = zf
        nested_p[rel_s:rel_e] = pf

    cb_metrics = evaluate_cb_engine(nested_z, nested_p, cb_oos, y_cb_eval)
    final_cb_w, _ = fit_cb_top1_ranker_weights(cb_oos, y_cb_eval)

    tr_start_full = max(seq_len, T - 1100)
    next_idx = np.array([T], dtype=np.int64)
    next_cb_pillars = [
        _predict_cb_pilar_matriks4p(data, next_idx),
        _predict_cb_pilar_ewma_hazard(data, next_idx),
        _fit_predict_cb_pilar_gbdt4p(X_cb[tr_start_full:T], data, tr_start_full, T, X_cb[T : T + 1], seed=950),
        _predict_cb_pilar_trans4d(data, next_idx),
    ]
    z_next, p_next = blend_cb_ranker(next_cb_pillars, final_cb_w)
    cb_decision = decide_cb_with_autoskip(z_next[0], p_next[0], next_cb_pillars, cb_metrics)

    cb_metrics_clean = {k: v for k, v in cb_metrics.items() if not k.startswith("margin_q")}
    cb_weights_pct = {name: round(float(w) * 100.0, 1) for name, w in zip(CB_PILLAR_NAMES, final_cb_w)}
    cb_probs_pct = {str(d): round(float(p_next[0, d]) * 100.0, 2) for d in range(10)}
    return cb_decision, cb_probs_pct, cb_weights_pct, cb_metrics_clean


# =============================================================================
# 4. PIPELINE UTAMA PER PASARAN (2D TERISOLASI + CB TERPISAH TOTAL)
# =============================================================================
MODEL_NAMES_2D = ["lgbm", "catboost", "xgboost", "pytorch_tcn_transformer", "matriks_7to1"]


def train_and_evaluate_market(m_id: str, raw_list: list, eval_window: int = 120, n_folds: int = 3, run_cb: bool = True):
    t0 = time.time()
    full_data = parse_market_draws(raw_list, m_id=m_id)
    if full_data is None or full_data["count"] < 120:
        return None

    data = parse_market_draws(raw_list[-1500:], m_id=m_id) if full_data["count"] > 1500 else full_data
    T = data["count"]
    seq_len = 20

    # --- PIPELINE 1: MESIN 2D MURNI (100% ISOLATED) ---
    X_2d, y_2d = build_causal_features_2d(data)
    S_all = build_sequence_dataset(data, seq_len=seq_len)

    n_eval = min(eval_window, max(40, T // 5))
    eval_start = T - n_eval
    fold_edges = np.linspace(eval_start, T, n_folds + 1, dtype=int)

    oos_probs = [np.zeros((n_eval, 100), dtype=np.float64) for _ in MODEL_NAMES_2D]
    y_eval_true = y_2d["n2d"][eval_start:T]
    pt_model = None

    for f in range(n_folds):
        f_start = int(fold_edges[f])
        f_end = int(fold_edges[f + 1])
        if f_end <= f_start:
            continue

        tr_start = max(seq_len, f_start - 1000)
        X_tr = X_2d[tr_start:f_start]
        y_tr = {k: v[tr_start:f_start] for k, v in y_2d.items()}
        X_te = X_2d[f_start:f_end]
        pred_idx = np.arange(f_start, f_end)
        prev_kep_te = data["kep"][pred_idx - 1]
        prev_ek_te = data["ek"][pred_idx - 1]

        rel_s = f_start - eval_start
        rel_e = f_end - eval_start

        oos_probs[0][rel_s:rel_e] = fit_predict_lgbm_2d(X_tr, y_tr, X_te, seed=42 + f)
        oos_probs[1][rel_s:rel_e] = fit_predict_catboost_2d(X_tr, y_tr, X_te, seed=142 + f)
        oos_probs[2][rel_s:rel_e] = fit_predict_xgboost_2d(X_tr, y_tr, X_te, prev_kep_te, prev_ek_te, seed=242 + f)
        pt_ep = 10 if f == 0 else 4
        oos_probs[3][rel_s:rel_e], pt_model = fit_predict_pytorch_2d_warm(
            S_all, y_2d, f_start, pred_idx, model=pt_model, seq_len=seq_len, epochs=pt_ep, seed=342 + f
        )
        oos_probs[4][rel_s:rel_e] = predict_matriks_markov_2d(data, pred_idx)

    nested_stack_probs = np.zeros((n_eval, 100), dtype=np.float64)
    for f in range(n_folds):
        rel_s = int(fold_edges[f]) - eval_start
        rel_e = int(fold_edges[f + 1]) - eval_start
        if rel_e <= rel_s:
            continue
        if f == 0:
            w_f = np.full(len(MODEL_NAMES_2D), 1.0 / len(MODEL_NAMES_2D))
            t_f, g_f = 1.6, 0.40
        else:
            w_f, t_f, g_f = fit_stacker_weights_2d([mp[:rel_s] for mp in oos_probs], y_eval_true[:rel_s])
        nested_stack_probs[rel_s:rel_e] = blend_with_weights_2d([mp[rel_s:rel_e] for mp in oos_probs], w_f, t_f, g_f)

    per_model_metrics = {
        m_name: evaluate_predictions_2d(mp, y_eval_true)
        for m_name, mp in zip(MODEL_NAMES_2D, oos_probs)
    }
    ensemble_metrics = evaluate_predictions_2d(nested_stack_probs, y_eval_true)
    final_w, final_temp, final_gamma = fit_stacker_weights_2d(oos_probs, y_eval_true)

    tr_start_full = max(seq_len, T - 1100)
    X_tr_full = X_2d[tr_start_full:T]
    y_tr_full = {k: v[tr_start_full:T] for k, v in y_2d.items()}
    X_next = X_2d[T : T + 1]
    next_idx = np.array([T], dtype=np.int64)
    prev_k_next = np.array([data["kep"][T - 1]], dtype=np.int64)
    prev_e_next = np.array([data["ek"][T - 1]], dtype=np.int64)

    pt_next_2d, _ = fit_predict_pytorch_2d_warm(
        S_all, y_2d, T, next_idx, model=pt_model, seq_len=seq_len, epochs=4, seed=903
    )

    next_probs_2d = [
        fit_predict_lgbm_2d(X_tr_full, y_tr_full, X_next, seed=900),
        fit_predict_catboost_2d(X_tr_full, y_tr_full, X_next, seed=901),
        fit_predict_xgboost_2d(X_tr_full, y_tr_full, X_next, prev_k_next, prev_e_next, seed=902),
        pt_next_2d,
        predict_matriks_markov_2d(data, next_idx),
    ]

    final_next_prob_2d = blend_with_weights_2d(next_probs_2d, final_w, final_temp, final_gamma)[0]
    top10_lines, bbfs5 = select_portfolio_10_lines_2d(final_next_prob_2d)

    top10_scores = {
        line: round(float(final_next_prob_2d[int(line)]) * 100.0, 2)
        for line in top10_lines
    }

    p_mat = final_next_prob_2d.reshape(10, 10)
    kep_top4 = [int(d) for d in np.argsort(-p_mat.sum(axis=1))[:4]]
    ek_top4 = [int(d) for d in np.argsort(-p_mat.sum(axis=0))[:4]]

    # --- PIPELINE 2: MESIN COLOK BEBAS TERPISAH (SETELAH 2D SELESAI) ---
    if run_cb:
        cb_decision, cb_probs_pct, cb_weights_pct, cb_metrics = run_isolated_cb_pipeline(
            data, eval_window=eval_window, n_folds=n_folds
        )
    else:
        cb_decision = {"digit": "-", "grade": "SKIP", "skip": True, "consensus": 0, "pillars_total": 4, "prob_pct": 0.0}
        cb_probs_pct, cb_weights_pct, cb_metrics = {}, {}, {}

    elapsed = round(time.time() - t0, 1)
    return {
        "market_id": m_id,
        "market_name": MARKET_LABELS.get(m_id, m_id),
        "based_on_count": full_data["count"],
        "based_on_latest": full_data["nums"][-1],
        "based_on_label": full_data["labels"][-1],
        "top10_2d": top10_lines,
        "top10_prob_pct": top10_scores,
        "bbfs5": bbfs5,
        "colok_bebas": cb_decision,
        "cb_probs_pct": cb_probs_pct,
        "cb_weights_pct": cb_weights_pct,
        "kepala_top4": kep_top4,
        "ekor_top4": ek_top4,
        "weights_pct": {
            name: round(float(w) * 100.0, 1)
            for name, w in zip(MODEL_NAMES_2D, final_w)
        },
        "temperature": round(final_temp, 3),
        "shrinkage_gamma": round(final_gamma, 3),
        "regime": detect_regime_stats(data),
        "backtest_ensemble": ensemble_metrics,
        "backtest_cb": cb_metrics,
        "backtest_models": per_model_metrics,
        "train_seconds": elapsed,
        "trained_at_wib": datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB"),
    }


# =============================================================================
# 5. AUTO-GENERATE RINGKASAN_PREDIKSI.md
# =============================================================================
def write_markdown_dashboard(md_path: str, payload: dict):
    summary = payload.get("summary", {})
    markets = payload.get("markets", {})
    updated = payload.get("updated_at_wib", "-")

    lines = [
        "# Ringkasan Prediksi Heavy AI 2D (Terisolasi) & Colok Bebas 4-Pos",
        "",
        f"> **Pembaruan Terakhir:** `{updated}`  ",
        f"> **Mesin:** `{payload.get('engine_version', AI_ENGINE_VERSION)}`  ",
        f"> **OOS 2D Murni (120 periode):** Exact Top-10 **`{summary.get('avg_top10_hit_rate', 0):.2f}%`** (Acak `10.00%`) | Exact+BB **`{summary.get('avg_bb_plus_exact_rate', 0):.2f}%`** | Log-Loss **`{summary.get('avg_oos_log_loss', 4.6052):.4f}`**  ",
        f"> **OOS Colok Bebas 4-Pos (Terpisah):** Precision@1 **`{summary.get('avg_cb_precision_at_1', 0):.2f}%`** (Acak `34.39%`) | Grade-A **`{summary.get('avg_cb_grade_a_precision', 0):.2f}%`**",
        "",
        "| Pasaran | Result Terakhir | Top 10 Line 2D | BBFS 5D | Colok Bebas (4-Pos) | OOS 2D / CB |",
        "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ]

    for m_id, entry in markets.items():
        name = entry.get("market_name", MARKET_LABELS.get(m_id, m_id))
        last4 = entry.get("based_on_latest", "-")
        lbl = entry.get("based_on_label", "-")
        top10 = "*".join(entry.get("top10_2d", []))
        bbfs5 = entry.get("bbfs5", "-")
        cb = entry.get("colok_bebas", {})
        if cb.get("skip"):
            cb_str = f"⏸ SKIP (cand `{cb.get('digit', '-')}`)"
        else:
            cb_str = f"`{cb.get('digit', '-')}` (Grade {cb.get('grade', '-')}, {cb.get('consensus', 0)}/4)"
        bm = entry.get("backtest_ensemble", {})
        bc = entry.get("backtest_cb", {})
        oos_str = f"{bm.get('top10_hit_rate', 0):.1f}% / {bc.get('precision_at_1', 0):.1f}%"
        lines.append(f"| **{name}** | `{last4}` ({lbl}) | `{top10}` | `{bbfs5}` | {cb_str} | {oos_str} |")

    lines.extend([
        "",
        "---",
        "*Mesin 2D dan mesin Colok Bebas 4-Posisi berjalan terpisah total. Colok Bebas otomatis menampilkan `SKIP` jika OOS < 35% atau sinyal datar.*",
        "",
    ])

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# =============================================================================
# 6. MAIN ENTRYPOINT (EVENT-DRIVEN INCREMENTAL TRAINING)
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Cahyo-Data Isolated 2D + 4-Pos CB Engine v1.3")
    parser.add_argument("--data", default="data.json", help="Path ke data.json")
    parser.add_argument("--out", default="predictions.json", help="Path output predictions.json")
    parser.add_argument("--md", default="RINGKASAN_PREDIKSI.md", help="Path output tabel ringkasan Markdown")
    parser.add_argument("--force", action="store_true", help="Paksa latih ulang semua 11 pasaran")
    parser.add_argument("--eval-window", type=int, default=120, help="Jumlah periode Walk-Forward Backtest")
    parser.add_argument("--folds", type=int, default=3, help="Jumlah fold Walk-Forward")
    parser.add_argument("--markets", default="", help="Filter pasaran tertentu, pisahkan koma (opsional)")
    args = parser.parse_args()

    print(f"=== CAHYO-AI ENGINE {AI_ENGINE_VERSION} ===")
    print(
        f"Backends aktif -> PyTorch: {'OK' if torch else 'OFF'} | "
        f"LightGBM: {'OK' if lgb else 'HGB-fallback'} | "
        f"CatBoost: {'OK' if CatBoostClassifier else 'HGB-fallback'} | "
        f"XGBoost: {'OK' if xgb else 'HGB-fallback'}"
    )

    if not os.path.exists(args.data):
        print(f"[ERROR] File {args.data} tidak ditemukan.")
        sys.exit(1)

    with open(args.data, "r", encoding="utf-8") as f:
        data_payload = json.load(f)

    markets_raw = data_payload.get("markets", {})
    existing_preds = {}
    if os.path.exists(args.out) and not args.force:
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                old_p = json.load(f)
            if old_p.get("engine_version") == AI_ENGINE_VERSION:
                existing_preds = old_p.get("markets", {})
        except Exception:
            existing_preds = {}

    filter_ids = {s.strip() for s in args.markets.split(",") if s.strip()} if args.markets else None

    out_markets = dict(existing_preds)
    retrained_count = 0
    total_t0 = time.time()

    sep_line = "-" * 138
    print(sep_line)
    print(
        f"{'PASARAN':<10} | {'STATUS':<7} | {'LAST 4D (LABEL)':<22} | {'EX10':>6} | {'CB@1':>6} | "
        f"{'CB (GRD)':<11} | {'BBFS5':<5} | {'TOP 10 LINE 2D':<29} | {'WAKTU':>5}"
    )
    print(sep_line)

    for m_id, raw_list in markets_raw.items():
        if filter_ids and m_id not in filter_ids:
            continue
        if not raw_list:
            continue

        parts_last = raw_list[-1].split("|", 1)
        latest_num = parts_last[0].strip()
        latest_lbl = parts_last[1].strip() if len(parts_last) > 1 else ""
        last_info = f"{latest_num} ({latest_lbl})"[:22]

        prev_entry = existing_preds.get(m_id)
        unchanged = (
            not args.force
            and prev_entry is not None
            and prev_entry.get("based_on_count") == len(raw_list)
            and prev_entry.get("based_on_latest") == latest_num
        )

        if unchanged:
            bm = prev_entry.get("backtest_ensemble", {})
            bc = prev_entry.get("backtest_cb", {})
            cb = prev_entry.get("colok_bebas", {})
            lines_s = "*".join(prev_entry.get("top10_2d", []))
            cb_s = "SKIP" if cb.get("skip") else f"{cb.get('digit', '-')} ({cb.get('grade', '-')}/{cb.get('consensus', 0)})"
            print(
                f"{m_id:<10} | {'CACHE':<7} | {last_info:<22} | {bm.get('top10_hit_rate', 0):>5.1f}% | "
                f"{bc.get('precision_at_1', 0):>5.1f}% | {cb_s:<11} | {prev_entry.get('bbfs5', '-'):<5} | "
                f"{lines_s:<29} | {'0.0s':>5}"
            )
            continue

        res = train_and_evaluate_market(
            m_id,
            raw_list,
            eval_window=args.eval_window,
            n_folds=args.folds,
        )
        if res is None:
            print(f"{m_id:<10} | {'SKIP':<7} | {last_info:<22} | Data terlalu sedikit (<120 periode)")
            continue

        out_markets[m_id] = res
        retrained_count += 1
        bm = res["backtest_ensemble"]
        bc = res["backtest_cb"]
        cb = res["colok_bebas"]
        lines_s = "*".join(res["top10_2d"])
        cb_s = f"SKIP({cb['digit']})" if cb["skip"] else f"{cb['digit']} ({cb['grade']}/{cb['consensus']})"
        print(
            f"{m_id:<10} | {'TRAINED':<7} | {last_info:<22} | {bm['top10_hit_rate']:>5.1f}% | "
            f"{bc['precision_at_1']:>5.1f}% | {cb_s:<11} | {res['bbfs5']:<5} | "
            f"{lines_s:<29} | {res['train_seconds']:>4.1f}s"
        )

    print(sep_line)

    all_exact, all_bb, all_pm1, all_ll = [], [], [], []
    all_cb_p1, all_cb_ga, all_cb_br = [], [], []
    for m_id, entry in out_markets.items():
        bm = entry.get("backtest_ensemble", {})
        if bm.get("n_eval", 0) > 0:
            all_exact.append(bm["top10_hit_rate"])
            all_bb.append(bm["bb_plus_exact_rate"])
            all_pm1.append(bm["pm1_plus_exact_rate"])
            all_ll.append(bm["oos_log_loss"])
        bc = entry.get("backtest_cb", {})
        if bc.get("n_eval", 0) > 0:
            all_cb_p1.append(bc["precision_at_1"])
            all_cb_br.append(bc["brier_score"])
            if bc.get("grade_a_count", 0) > 0:
                all_cb_ga.append(bc["grade_a_precision"])

    summary = {
        "markets_total": len(out_markets),
        "markets_retrained": retrained_count,
        "avg_top10_hit_rate": round(float(np.mean(all_exact)), 2) if all_exact else 0.0,
        "avg_bb_plus_exact_rate": round(float(np.mean(all_bb)), 2) if all_bb else 0.0,
        "avg_pm1_plus_exact_rate": round(float(np.mean(all_pm1)), 2) if all_pm1 else 0.0,
        "avg_oos_log_loss": round(float(np.mean(all_ll)), 4) if all_ll else 4.6052,
        "avg_cb_precision_at_1": round(float(np.mean(all_cb_p1)), 2) if all_cb_p1 else 0.0,
        "avg_cb_grade_a_precision": round(float(np.mean(all_cb_ga)), 2) if all_cb_ga else 0.0,
        "avg_cb_brier": round(float(np.mean(all_cb_br)), 4) if all_cb_br else 0.2256,
        "baseline_random_hit_rate": 10.0,
        "baseline_random_log_loss": 4.6052,
        "baseline_random_cb_rate": 34.39,
        "baseline_random_cb_brier": 0.2256,
        "total_runtime_seconds": round(time.time() - total_t0, 1),
    }

    print(
        f"RINGKASAN OOS ({summary['markets_total']} pasaran | dilatih ulang: {retrained_count} | "
        f"waktu: {summary['total_runtime_seconds']}s):"
    )
    print(
        f"  2D Murni       : Exact {summary['avg_top10_hit_rate']:.2f}% (Acak 10.00%) | "
        f"BB+Ex {summary['avg_bb_plus_exact_rate']:.2f}% | Log-Loss {summary['avg_oos_log_loss']:.4f}"
    )
    print(
        f"  CB 4-Pos (Pisah): Precision@1 {summary['avg_cb_precision_at_1']:.2f}% (Acak 34.39%) | "
        f"Grade-A {summary['avg_cb_grade_a_precision']:.2f}% | Brier {summary['avg_cb_brier']:.4f}"
    )

    if retrained_count == 0 and os.path.exists(args.out) and os.path.exists(args.md):
        print("Semua pasaran sudah up-to-date. Melewati penulisan file.")
        return

    now_wib = datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")
    payload = {
        "version": 3,
        "engine_version": AI_ENGINE_VERSION,
        "updated_at_wib": now_wib,
        "updated_ts": int(time.time()),
        "summary": summary,
        "markets": out_markets,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    write_markdown_dashboard(args.md, payload)
    print(f"{args.out} ({os.path.getsize(args.out) // 1024} KB) & {args.md} berhasil disimpan pada {now_wib}")


if __name__ == "__main__":
    main()
