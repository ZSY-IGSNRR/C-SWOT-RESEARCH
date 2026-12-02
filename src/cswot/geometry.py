# -*- coding: utf-8 -*-
"""
Step 2: Satellite-only monotonic width-elevation curve W(H) built with the
Pool-Adjacent-Violators Algorithm (PAVA) and exact trapezoidal integration for
cross-sectional area change Delta A(H).
"""
import numpy as np
import pandas as pd

EPS = 1e-12
WIDTH_FLOOR = 1.0


def pava(y, w):
    """Weighted Pool-Adjacent-Violators Algorithm (non-decreasing isotonic regression)."""
    blocks = [[float(y[0]), float(w[0]), 1]]
    for val, wt in zip(y[1:], w[1:]):
        blocks.append([float(val), float(wt), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a = blocks.pop()
            b = blocks.pop()
            tot = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / max(tot, EPS), tot, a[2] + b[2]])
    out = []
    for val, _, nn in blocks:
        out.extend([val] * nn)
    return np.array(out, dtype=float)


def build_wh_curve(h_arr, w_arr, nonsat_top=True):
    """
    Construct a monotonic smooth W(H) curve on a station's multi-year satellite
    observations in the same elevation datum as H.

    When nonsat_top=True, estimates a physically bounded upper bank slope s_top
    so high-stage area growth does not artificially saturate.
    """
    h = np.asarray(h_arr, dtype=float)
    w = np.asarray(w_arr, dtype=float)
    ok = np.isfinite(h) & np.isfinite(w) & (w > 2.0) & (w < 10000.0)
    h, w = h[ok], w[ok]
    if len(h) < 6:
        return None

    # Robust outlier trimming in WSE and width before binning
    hmed = np.median(h)
    hmad = max(np.median(np.abs(h - hmed)) * 1.4826, 0.2)
    keep = np.abs(h - hmed) <= max(4.0, 6.0 * hmad)
    if keep.sum() >= 6:
        h, w = h[keep], w[keep]

    wmed = np.median(w)
    keep_w = (w >= 0.15 * wmed) & (w <= 5.0 * wmed)
    if keep_w.sum() >= 6:
        h, w = h[keep_w], w[keep_w]

    binw = 0.05
    hb = np.round(h / binw) * binw
    df = (
        pd.DataFrame({"h": hb, "w": w})
        .groupby("h")
        .agg(wmed=("w", "median"), n=("w", "size"))
        .reset_index()
        .sort_values("h")
    )
    x = df["h"].values.astype(float)
    y = df["wmed"].values.astype(float)
    cnts = df["n"].values.astype(float)

    if len(x) < 2:
        return dict(
            x=np.array([float(np.min(h)), float(np.max(h)) + 0.1]),
            width=np.array([wmed, wmed]),
            integral=np.array([0.0, wmed * (float(np.max(h) - np.min(h)) + 0.1)]),
            Href=float(np.quantile(h, 0.10)),
            Wref=float(wmed),
            Iref=0.0,
            s_top=0.0,
            h_min=float(np.min(h)),
            h_max=float(np.max(h)),
        )

    # 3-point log-space smoothing followed by weighted PAVA
    ly = np.log(np.maximum(y, 1.0))
    sm = ly.copy()
    for i in range(1, len(ly) - 1):
        sm[i] = 0.25 * ly[i - 1] + 0.50 * ly[i] + 0.25 * ly[i + 1]
    y_iso = np.maximum(pava(np.exp(sm), cnts), WIDTH_FLOOR)
    for j in range(1, len(x)):
        grad_cap = min(50.0, 1.5 * y_iso[j - 1])
        y_iso[j] = min(y_iso[j], y_iso[j - 1] + grad_cap * (x[j] - x[j - 1]))

    # Physically bounded upper bank slope s_top (m/m)
    s_top = 0.0
    if nonsat_top and len(h) >= 10:
        hi_thr = np.quantile(h, 0.50)
        m_hi = h >= hi_thr
        if m_hi.sum() >= 5 and np.ptp(h[m_hi]) > 0.15:
            b_hi = float(np.polyfit(h[m_hi], w[m_hi], 1)[0])
            s_top = float(np.clip(b_hi, 0.0, min(25.0, 0.4 * float(y_iso[-1]))))
        if s_top > 0.2 and len(x) >= 6:
            top_k = max(2, int(0.25 * len(x)))
            x0 = x[-top_k]
            w0 = y_iso[-top_k]
            for j in range(len(x) - top_k + 1, len(x)):
                y_lin = w0 + 0.5 * s_top * (x[j] - x0)
                if y_lin > y_iso[j]:
                    y_iso[j] = min(y_lin, y_iso[j - 1] + min(25.0, 0.5 * y_iso[j - 1]) * (x[j] - x[j - 1]))

    integral = np.r_[0.0, np.cumsum(np.maximum(np.diff(x), 0.0) * (y_iso[:-1] + y_iso[1:]) * 0.5)]
    cum = np.cumsum(cnts)
    thr = 0.10 * cum[-1]
    ri = int(np.flatnonzero((cum >= thr) | np.isclose(cum, thr, rtol=1e-12, atol=0.0))[0])

    return dict(
        x=x,
        width=y_iso,
        integral=integral,
        Href=float(x[ri]),
        Wref=float(y_iso[ri]),
        Iref=float(integral[ri]),
        s_top=float(s_top) if nonsat_top else 0.0,
        h_min=float(x[0]),
        h_max=float(x[-1]),
    )


def eval_curve_W_and_deltaA(H, curve):
    """Evaluate monotonic width W(H) and cross-sectional area increment Delta A(H)."""
    H = np.asarray(H, dtype=float)
    x = np.asarray(curve["x"], dtype=float)
    w = np.asarray(curve["width"], dtype=float)
    integ = np.asarray(curve["integral"], dtype=float)
    s_top = float(curve["s_top"])

    idx = np.clip(np.searchsorted(x, H, side="right") - 1, 0, len(x) - 2)
    dh = H - x[idx]
    dx = np.maximum(x[idx + 1] - x[idx], EPS)
    grad = (w[idx + 1] - w[idx]) / dx
    I_val = integ[idx] + w[idx] * dh + 0.5 * grad * dh * dh
    W_val = w[idx] + grad * dh

    # Low-stage extrapolation
    lo = H < x[0]
    if lo.any():
        dlo = H[lo] - x[0]
        W_val[lo] = w[0]
        I_val[lo] = integ[0] + w[0] * dlo

    # High-stage extrapolation with physically bounded bank slope s_top
    hi = H >= x[-1]
    if hi.any():
        dhi = H[hi] - x[-1]
        w_ext = np.minimum(w[-1] + s_top * dhi, 3.0 * w[-1])
        W_val[hi] = w_ext
        I_val[hi] = integ[-1] + 0.5 * (w[-1] + w_ext) * dhi

    delta = I_val - float(curve["Iref"])
    return np.maximum(W_val, WIDTH_FLOOR), delta
