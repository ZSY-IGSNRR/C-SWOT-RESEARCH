# -*- coding: utf-8 -*-
"""
Step 5: WSE-stratified fivefold cross-validation, network-wide & individual-gauge
metrics, and fivefold isotonic PAVA stage-discharge rating benchmark.
"""
import numpy as np
import pandas as pd
from .geometry import pava


def make_wse_stratified_5fold(df_st, h_col="H_kal", n_folds=5):
    """Assign each station's observations to WSE-stratified folds (rank modulo n_folds)."""
    order = np.argsort(df_st[h_col].values)
    folds = np.zeros(len(df_st), dtype=int)
    for rank, pos in enumerate(order):
        folds[pos] = rank % n_folds
    return folds


def calc_all_tested(df, col, obs_col="Qobs", fold_col="fold_id", min_n=20):
    """Compute per-fold median and complete out-of-fold network-wide metrics."""
    folds = []
    for f in sorted(df[fold_col].dropna().unique()):
        g = df[
            (df[fold_col] == f)
            & np.isfinite(df[obs_col])
            & np.isfinite(df[col])
            & (df[obs_col] > 0)
            & (df[col] > 0)
        ]
        y, q = g[obs_col].values, g[col].values
        if len(y) < min_n or y.max() <= y.min():
            continue
        r_ = np.corrcoef(y, q)[0, 1]
        al = q.std() / y.std()
        be = q.mean() / y.mean()
        rmse = np.sqrt(np.mean((q - y) ** 2))
        folds.append(
            dict(
                fold=int(f),
                n=len(y),
                NSE=1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2),
                KGE=1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2),
                r=r_,
                alpha=al,
                beta=be,
                RMSE=rmse,
                bias=100.0 * (be - 1.0),
                NRMSE_mean=100.0 * rmse / y.mean(),
            )
        )
    F = pd.DataFrame(folds)
    g = df[np.isfinite(df[obs_col]) & np.isfinite(df[col]) & (df[obs_col] > 0) & (df[col] > 0)]
    y, q = g[obs_col].values, g[col].values
    r_ = np.corrcoef(y, q)[0, 1]
    al = q.std() / y.std()
    be = q.mean() / y.mean()
    rmse_m = np.sqrt(np.mean((q - y) ** 2))
    nse_m = 1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2)
    kge_m = 1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2)
    summary = dict(
        folds=len(F),
        n_per_fold=int(F["n"].median()) if len(F) else 0,
        n_total=len(y),
        NSE_fold_med=F["NSE"].median() if len(F) else np.nan,
        KGE_fold_med=F["KGE"].median() if len(F) else np.nan,
        RMSE_fold_med=F["RMSE"].median() if len(F) else np.nan,
        bias_fold_med=F["bias"].median() if len(F) else np.nan,
        NRMSE_mean_fold_med=F["NRMSE_mean"].median() if len(F) else np.nan,
        NSE_merged=nse_m,
        KGE_merged=kge_m,
        RMSE_merged=rmse_m,
        bias_merged=100.0 * (be - 1.0),
        NRMSE_mean_merged=100.0 * rmse_m / y.mean(),
    )
    return summary, F


def calc_individual_gauges(df, col, obs_col="Qobs", min_pairs=5):
    """Compute complete out-of-fold individual-gauge metrics."""
    rows = []
    for sid, g in df.groupby("station_id"):
        y = g[obs_col].values.astype(float)
        q = g[col].values.astype(float)
        k = np.isfinite(y) & np.isfinite(q) & (y > 0) & (q > 0)
        y, q = y[k], q[k]
        if len(y) < min_pairs or y.max() <= y.min():
            continue
        nse = 1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2)
        rmse = np.sqrt(np.mean((q - y) ** 2))
        be = q.mean() / y.mean()
        if q.max() > q.min():
            r_ = np.corrcoef(y, q)[0, 1]
            al = q.std() / y.std()
            kge = 1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2)
        else:
            r_, al, kge = 0.0, 0.0, 1.0 - np.sqrt(2.0 + (be - 1.0) ** 2)
        ipk = int(np.argmax(y))
        pk_rel = (q[ipk] - y[ipk]) / y[ipk]
        rows.append(
            dict(
                station_id=sid,
                n=len(y),
                NSE=nse,
                NSE_clip=max(nse, -1.0),
                KGE=kge,
                r=r_,
                alpha=al,
                beta=be,
                bias=100.0 * (be - 1.0),
                absbias=abs(100.0 * (be - 1.0)),
                RMSE=rmse,
                NRMSE_range=rmse / (y.max() - y.min()),
                NRMSE_mean=100.0 * rmse / y.mean(),
                NRMSE_sd=rmse / max(y.std(), 1e-12),
                abs_log=float(np.median(np.abs(np.log(q / y)))),
                pk_obs=float(y[ipk]),
                pk_est=float(q[ipk]),
                pk_rel=float(pk_rel),
                Q_mean=float(y.mean()),
                Q_med=float(np.median(y)),
            )
        )
    return pd.DataFrame(rows)


def isotonic_rating_5fold(df, h_col, obs_col="Qobs", fold_col="fold_id", min_cal=5):
    """Fivefold cross-validated monotonic (PAVA) stage-discharge rating benchmark."""
    preds = np.full(len(df), np.nan, dtype=float)
    for _, g_st in df.groupby("station_id"):
        for f in sorted(g_st[fold_col].unique()):
            val_idx = g_st.index[g_st[fold_col] == f].values
            cal = g_st[
                (g_st[fold_col] != f)
                & np.isfinite(g_st[h_col])
                & np.isfinite(g_st[obs_col])
                & (g_st[obs_col] > 0)
            ]
            val = g_st.loc[val_idx]
            if len(cal) < min_cal:
                continue
            hc = cal[h_col].values.astype(float)
            lqc = np.log(cal[obs_col].values.astype(float))
            order = np.argsort(hc)
            hc, lqc = hc[order], lqc[order]
            tmp = (
                pd.DataFrame({"h": hc, "lq": lqc})
                .groupby("h")
                .agg(lq=("lq", "median"), w=("lq", "size"))
                .reset_index()
                .sort_values("h")
            )
            x = tmp["h"].values
            y = pava(tmp["lq"].values, tmp["w"].values)
            hv = val[h_col].values.astype(float)
            ok = np.isfinite(hv)
            if ok.any():
                if len(x) >= 2:
                    preds[val_idx[ok]] = np.exp(np.interp(hv[ok], x, y))
                else:
                    preds[val_idx[ok]] = np.exp(y[0])
    return preds
