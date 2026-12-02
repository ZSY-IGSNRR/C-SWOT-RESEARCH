# -*- coding: utf-8 -*-
"""
Step 1: Satellite-only node-level WSE reconstruction, pass-offset empirical Bayes
shrinkage, ice/quality screening, and heteroscedastic adaptive RTS WSE filtering.

All operations in this module use satellite observables only (zero in situ stage
or discharge information).
"""
import numpy as np
import pandas as pd

EPS = 1e-12


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters between WGS84 coordinates."""
    R = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def estimate_node_fe_offsets(nd_df, dom_node):
    """
    Estimate constant inter-node WSE offsets relative to the dominant SWORD node
    using multi-year contemporaneous overpasses (satellite-only).
    """
    nodes = nd_df["node_id"].dropna().unique()
    offsets = {dom_node: 0.0}
    if len(nodes) <= 1:
        return offsets

    piv = nd_df.pivot_table(
        index=["utc_day", "pass_id"], columns="node_id", values="wse", aggfunc="median"
    )
    pwse_med = nd_df.groupby("node_id")["p_wse"].median().to_dict() if "p_wse" in nd_df.columns else {}
    wse_med = nd_df.groupby("node_id")["wse"].median().to_dict()
    dom_pwse = pwse_med.get(dom_node, np.nan)
    dom_wse = wse_med.get(dom_node, np.nan)

    if dom_node in piv.columns:
        base_col = piv[dom_node]
        for nid in nodes:
            if nid == dom_node:
                continue
            if nid in piv.columns:
                diff = (piv[nid] - base_col).dropna()
                if len(diff) >= 3:
                    offsets[nid] = float(np.median(diff.values))
                    continue
            # 1-hop bridge via an already-aligned node
            found = False
            if nid in piv.columns:
                for mid, mid_off in list(offsets.items()):
                    if mid in piv.columns:
                        diff = (piv[nid] - piv[mid]).dropna()
                        if len(diff) >= 3:
                            offsets[nid] = float(mid_off + np.median(diff.values))
                            found = True
                            break
            if not found:
                if np.isfinite(pwse_med.get(nid, np.nan)) and np.isfinite(dom_pwse):
                    offsets[nid] = float(pwse_med[nid] - dom_pwse)
                elif np.isfinite(wse_med.get(nid, np.nan)) and np.isfinite(dom_wse):
                    offsets[nid] = float(wse_med[nid] - dom_wse)
                else:
                    offsets[nid] = 0.0
    else:
        for nid in nodes:
            if nid == dom_node:
                continue
            if np.isfinite(pwse_med.get(nid, np.nan)) and np.isfinite(dom_pwse):
                offsets[nid] = float(pwse_med[nid] - dom_pwse)
            else:
                offsets[nid] = 0.0
    return offsets


def fit_pass_offsets_noZ(df_st, h_col, K=2, lam=0.3, tau=0.15):
    """
    Satellite-only cross-pass WSE offset estimation using seasonal Fourier
    harmonics (order K) plus pass fixed effects with empirical Bayes shrinkage
    toward zero (prior SD tau, default 0.15 m).
    """
    g = df_st.dropna(subset=["pass_id", h_col, "t"])
    if len(g) < 12:
        return {}
    cnt = g.groupby("pass_id").size()
    passes = cnt[cnt >= 4].index.tolist()
    if len(passes) < 2:
        return {}
    gg = g[g["pass_id"].isin(passes)]
    if len(gg) < 12:
        return {}

    doy = gg["t"].dt.dayofyear.values * 2.0 * np.pi / 365.25
    cols = [np.ones(len(gg))]
    pen = [0.0]
    for kk in range(1, K + 1):
        cols.extend([np.sin(kk * doy), np.cos(kk * doy)])
        pen.extend([lam, lam])
    for p in passes[1:]:
        cols.append((gg["pass_id"].values == p).astype(float))
        pen.append(0.0)

    X = np.column_stack(cols)
    y = gg[h_col].values.astype(float)
    P = np.diag(pen)
    try:
        beta = np.linalg.solve(X.T @ X + P, X.T @ y)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(X.T @ X + P, X.T @ y, rcond=None)[0]

    resid = y - X @ beta
    sig2 = float(resid @ resid / max(len(y) - X.shape[1], 1))
    cov = sig2 * np.linalg.pinv(X.T @ X + P)

    np_ = np.array([(gg["pass_id"].values == p).sum() for p in passes], dtype=float)
    eff = np.zeros(len(passes))
    eff[0] = beta[0]
    for i in range(1, len(passes)):
        eff[i] = beta[0] + beta[1 + 2 * K + i - 1]
    w = np_ / np_.sum()
    eff = eff - (w @ eff)

    se = np.zeros(len(passes))
    se[0] = np.sqrt(max(cov[0, 0], 1e-12))
    for i in range(1, len(passes)):
        se[i] = np.sqrt(
            max(cov[0, 0], 0.0)
            + max(cov[1 + 2 * K + i - 1, 1 + 2 * K + i - 1], 0.0)
        )
    eb = eff * (tau ** 2 / (tau ** 2 + se ** 2))

    out = {}
    for p, n_p, d_eb in zip(passes, np_, eb):
        if n_p >= 5 and abs(d_eb) >= 0.03:
            out[int(p)] = float(d_eb)
    return out


def rts_hetero_adaptive(t_days, y, r_arr, q_base, width_arr=None):
    """
    Irregular-time 1D heteroscedastic Rauch-Tung-Striebel (RTS) Kalman smoother
    for multi-year satellite-only WSE series.

    Includes:
      1. Isolated-spike downweighting (inflates observation SD r_i when a point
         deviates from both global median and immediate neighbors).
      2. Width-coupled flood-peak preservation (relaxes step process noise when
         WSE and river width jump coherently in the same direction).
    """
    n = len(y)
    if n < 3:
        return np.asarray(y, dtype=float).copy()
    y = np.asarray(y, dtype=float)
    t_days = np.asarray(t_days, dtype=float)
    r = np.asarray(r_arr, dtype=float).copy()

    # 1. Isolated outlier spike protection (satellite-only)
    med_y = np.median(y)
    mad = max(np.median(np.abs(y - med_y)) * 1.4826, 0.25)
    for i in range(n):
        nbrs = []
        if i > 0:
            nbrs.append(y[i - 1])
        if i < n - 1:
            nbrs.append(y[i + 1])
        nbr_med = float(np.median(nbrs)) if nbrs else med_y
        if abs(y[i] - med_y) > max(2.5, 4.5 * mad) and abs(y[i] - nbr_med) > max(2.0, 3.5 * mad):
            r[i] = max(r[i], abs(y[i] - nbr_med) * 3.0)

    # 2. Width-coupled flood-peak preservation
    q_mult = np.ones(n, dtype=float)
    if width_arr is not None:
        w = np.asarray(width_arr, dtype=float)
        w_ok = np.isfinite(w) & (w > 2.0)
        if w_ok.sum() >= 5:
            w_med = np.median(w[w_ok])
            w_mad = max(np.median(np.abs(w[w_ok] - w_med)) * 1.4826, 0.1 * w_med)
            for i in range(1, n):
                dh = y[i] - y[i - 1]
                if w_ok[i] and w_ok[i - 1]:
                    dw = w[i] - w[i - 1]
                    if dh > 1.2 * mad and dw > 0.8 * w_mad:
                        q_mult[i] = 2.5
                    elif dh < -1.2 * mad and dw < -0.8 * w_mad:
                        q_mult[i] = 2.0

    # 3. Forward Kalman filter
    xf = np.zeros(n)
    Pf = np.zeros(n)
    xf[0] = y[0]
    Pf[0] = r[0] ** 2
    Q_steps = np.zeros(n)
    for i in range(1, n):
        dt = max(float(t_days[i] - t_days[i - 1]), 0.5)
        Qv = (q_base * q_mult[i]) ** 2 * dt
        Q_steps[i] = Qv
        xp = xf[i - 1]
        Pp = Pf[i - 1] + Qv
        R2 = r[i] ** 2
        K = Pp / (Pp + R2)
        xf[i] = xp + K * (y[i] - xp)
        Pf[i] = (1.0 - K) * Pp

    # 4. Backward RTS smoother
    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        Qv = Q_steps[i + 1]
        C = Pf[i] / max(Pf[i] + Qv, EPS)
        xs[i] = xf[i] + C * (xs[i + 1] - xf[i])
    return xs


def screen_satellite_overpasses(df, h_col="H_casc", w_col="W_clean"):
    """Boolean quality-control mask for satellite-only SWOT river overpasses."""
    ice = df["ice_flag"].fillna(False).astype(bool) if "ice_flag" in df.columns else pd.Series(False, index=df.index)
    dark = df["dark_frac"].fillna(0.0) if "dark_frac" in df.columns else pd.Series(0.0, index=df.index)
    ngood = df["n_good_pix"].fillna(5.0) if "n_good_pix" in df.columns else pd.Series(5.0, index=df.index)
    xtrk = df["xtrk_dist"].abs().fillna(0.0) if "xtrk_dist" in df.columns else pd.Series(0.0, index=df.index)
    wse_u = df["wse_u"].fillna(0.2) if "wse_u" in df.columns else pd.Series(0.2, index=df.index)
    return (
        (~ice)
        & np.isfinite(df[h_col])
        & (df[w_col] > 2.0)
        & (df[w_col] < 10000.0)
        & (dark <= 0.45)
        & (ngood >= 2.0)
        & (xtrk <= 60000.0)
        & (wse_u <= 0.8)
    )
