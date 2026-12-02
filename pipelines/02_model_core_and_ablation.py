# -*- coding: utf-8 -*-
"""
v0.3.0 Step 2: 从 542 站开始的完整端到端建模与分步消融实验
同时跑两套严格验证口径：
  - Protocol A（542站全新端到端流程）：从 542 站原始重建表出发，纯卫星 QC -> WSE分层五折 -> 全套消融，
    并分别汇报：全站（无距离截断）、匹配距离 <= 5 km、匹配距离 <= 2 km 三档结果；
  - Protocol B（与原论文 v15 / v0.2.0 1:1 严格对齐口径）：使用完全相同的 422 站 / 7,615 条五折划分
    与产品共同样本（794 条 / 108 站），逐项对比 v15旧模型、v0.2.0(V7raw/V7+Kalman) 与本轮各消融版本。

消融序列（严格零泄漏：几何、节点/pass归算、WSE滤波、物理先验均不使用验证期 Q）：
  - M0_bugfix      : 原融合 WSE + 原瞬时坡度 + 修复 datum_shift bug + 原 4 参 / 原损失（作为干净复现基线）
  - M1_input       : 级联节点归算 WSE (dom_node->node_fe+无Z pass) + 站级稳健严格正坡度 + 原 4 参
  - M2a_2par_sqrt  : M1 输入 + 上端非饱和单调 W(H) + 正交 2 参曼宁(n, d_ref; β=1) + 物理先验 + 全局最优 + NSE(sqrt(Q))
  - M2b_2par_kge   : 同 M2a，目标函数改为平衡型 0.5*KGE + 0.5*logNSE（检验方差 α 与洪峰保持）
  - M2c_3par_sqrt  : 同 M2a，增加紧先验 β（ln β ~ N(0, 0.25^2)）构成正交 3 参，检验 β 是否带来净增益
  - M3a_Hkal_2par  : 在 M2a 基础上，将异方差自适应 RTS Kalman 前移至 3.4 年全量 WSE（含孤立离群抑制与宽度联动保峰）
  - M3b_Hkal_Qkal  : M3a + 轻度站级自适应 Q-Kalman（q_s 仅由率定期 Q 估计，偏差保持）
"""
import os
import sys
import time
import pickle
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ---------------- Path configuration (see config/paths.py) ----------------
from pathlib import Path
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "pipelines") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "pipelines"))
from config.paths import (
    REPO_ROOT,
    RAW_INPUT_DIR,
    FUSED_OVERPASS_DIR,
    FUSED_NODE_DIR,
    DATUM_SHIFT_CSV,
    STATION_META_CSV,
    SWORD_WIDTH_CSV,
    CV_PRIVATE_DIR,
    REFERENCE_BASELINE_DIR,
    BASIN_SHP_PATH,
    DERIVED_DIR,
    METRICS_DIR,
    FIGURES_DIR,
    ensure_output_dirs,
)
ensure_output_dirs()
REPO = str(REPO_ROOT)
V3_DIR = str(DERIVED_DIR)
CV_DIR = str(CV_PRIVATE_DIR)
OLD_REF = str(REFERENCE_BASELINE_DIR)

EPS = 1e-12
AREA_FLOOR = 1e-6
WIDTH_FLOOR = 1.0


# ---------------- 基础数学工具 ----------------
def pava(y, w):
    blocks = [[float(y[0]), float(w[0]), 1]]
    for val, wt in zip(y[1:], w[1:]):
        blocks.append([float(val), float(wt), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a = blocks.pop()
            b = blocks.pop()
            tot = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / max(tot, EPS), tot, a[2] + b[2]])
    out = []
    for val, wt, nn in blocks:
        out.extend([val] * nn)
    return np.array(out, dtype=float)


def fit_pass_offsets_noZ(df_st, h_col, K=2, lam=0.3, tau=0.15):
    """纯卫星无 Z 的长序列 pass 偏移（季节谐波 + pass 固定效应 + EB 收缩）"""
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
        se[i] = np.sqrt(max(cov[0, 0], 0.0) + max(cov[1 + 2 * K + i - 1, 1 + 2 * K + i - 1], 0.0))
    eb = eff * (tau ** 2 / (tau ** 2 + se ** 2))
    out = {}
    for p, n_p, d_eb in zip(passes, np_, eb):
        if n_p >= 5 and abs(d_eb) >= 0.03:
            out[int(p)] = float(d_eb)
    return out


def rts_hetero_adaptive(t_days, y, r_arr, q_base, width_arr=None):
    """
    异方差 + 孤立尖峰抑制 + 宽度联动保洪峰 RTS Kalman（全在 3.4 年纯卫星水位序列上运行，零 Q 泄漏）
    - 孤立尖峰保护：若某点相对中位数的偏离 > max(2.5 m, 4.5*MAD) 且两侧相邻点无同向跳跃，则大幅放大其 r_t
    - 洪峰保护：若相邻点水位显著上升且河宽同步显著扩张，则放大该步过程方差 Q_v，避免削峰
    """
    n = len(y)
    if n < 3:
        return y.copy()
    r = np.asarray(r_arr, dtype=float).copy()
    # 孤立离群尖峰检测（仅看自身序列与左右邻居，不用 Q）
    med_y = np.median(y)
    mad = max(np.median(np.abs(y - med_y)) * 1.4826, 0.25)
    for i in range(n):
        nbrs = []
        if i > 0:
            nbrs.append(y[i - 1])
        if i < n - 1:
            nbrs.append(y[i + 1])
        nbr_med = float(np.median(nbrs)) if nbrs else med_y
        # 既远离全局中位，又远离紧邻点 => 强疑似卫星解缠/匹配跳点
        if abs(y[i] - med_y) > max(2.5, 4.5 * mad) and abs(y[i] - nbr_med) > max(2.0, 3.5 * mad):
            r[i] = max(r[i], abs(y[i] - nbr_med) * 3.0)

    # 宽度联动保峰系数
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
                    # 水位与河宽同向大跳（真实洪水涨落），适度放宽过程噪声
                    if dh > 1.2 * mad and dw > 0.8 * w_mad:
                        q_mult[i] = 2.5
                    elif dh < -1.2 * mad and dw < -0.8 * w_mad:
                        q_mult[i] = 2.0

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
    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        Qv = Q_steps[i + 1]
        C = Pf[i] / max(Pf[i] + Qv, EPS)
        xs[i] = xf[i] + C * (xs[i + 1] - xf[i])
    return xs


def rts_q_log(t_days, log_q, q_proc, r_obs):
    n = len(log_q)
    if n < 2:
        return log_q.copy()
    xf = np.zeros(n)
    Pf = np.zeros(n)
    xf[0] = log_q[0]
    Pf[0] = r_obs ** 2
    Q_steps = np.zeros(n)
    for i in range(1, n):
        dt = max(float(t_days[i] - t_days[i - 1]), 0.5)
        Qv = (q_proc ** 2) * dt
        Q_steps[i] = Qv
        Pp = Pf[i - 1] + Qv
        K = Pp / (Pp + r_obs ** 2)
        xf[i] = xf[i - 1] + K * (log_q[i] - xf[i - 1])
        Pf[i] = (1.0 - K) * Pp
    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        C = Pf[i] / max(Pf[i] + Q_steps[i + 1], EPS)
        xs[i] = xf[i] + C * (xs[i + 1] - xf[i])
    return xs


# ---------------- 几何曲线构建（上端非饱和 vs 旧饱和） ----------------
def build_wh_curve(h_arr, w_arr, nonsat_top=True):
    """
    在单站 3.4 年纯卫星 QC 数据上构建单调平滑 W(H) 曲线（与输入 H 同高程基准，绝无 datum 错位）。
    nonsat_top=True 时，从上端观测估计物理受限正斜率 s_top，避免高水段断面积增长被压平。
    """
    h = np.asarray(h_arr, dtype=float)
    w = np.asarray(w_arr, dtype=float)
    ok = np.isfinite(h) & np.isfinite(w) & (w > 2.0) & (w < 10000.0)
    h, w = h[ok], w[ok]
    if len(h) < 6:
        return None
    # 剔除 WSE 极端离群（仅用于建曲线，防止单个 10m 跳点拉坏曲线范围）
    hmed = np.median(h)
    hmad = max(np.median(np.abs(h - hmed)) * 1.4826, 0.2)
    keep = np.abs(h - hmed) <= max(4.0, 6.0 * hmad)
    if keep.sum() >= 6:
        h, w = h[keep], w[keep]

    # 剔除极端宽度离群
    wmed = np.median(w)
    keep_w = (w >= 0.15 * wmed) & (w <= 5.0 * wmed)
    if keep_w.sum() >= 6:
        h, w = h[keep_w], w[keep_w]

    binw = 0.05
    hb = np.round(h / binw) * binw
    df = pd.DataFrame({"h": hb, "w": w}).groupby("h").agg(wmed=("w", "median"), n=("w", "size")).reset_index().sort_values("h")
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

    # 3 点 log 空间加权平滑 + PAVA 保序
    ly = np.log(np.maximum(y, 1.0))
    sm = ly.copy()
    for i in range(1, len(ly) - 1):
        sm[i] = 0.25 * ly[i - 1] + 0.50 * ly[i] + 0.25 * ly[i + 1]
    y_iso = pava(np.exp(sm), cnts)
    y_iso = np.maximum(y_iso, WIDTH_FLOOR)
    for j in range(1, len(x)):
        grad_cap = min(50.0, 1.5 * y_iso[j - 1])
        y_iso[j] = min(y_iso[j], y_iso[j - 1] + grad_cap * (x[j] - x[j - 1]))

    # 上端物理非饱和岸坡斜率 s_top (m/m)
    s_top = 0.0
    if nonsat_top and len(h) >= 10:
        hi_thr = np.quantile(h, 0.50)
        m_hi = h >= hi_thr
        if m_hi.sum() >= 5 and np.ptp(h[m_hi]) > 0.15:
            b_hi = float(np.polyfit(h[m_hi], w[m_hi], 1)[0])
            # 物理边界：非负，不超过 min(25 m/m, 0.4 * W_top)
            s_top = float(np.clip(b_hi, 0.0, min(25.0, 0.4 * float(y_iso[-1]))))
        # 对顶部被 PAVA 压平的尾部区间适度恢复轻微正斜率（保证高水位不锁死）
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
    H = np.asarray(H, dtype=float)
    x = curve["x"]
    w = curve["width"]
    integ = curve["integral"]
    s_top = curve["s_top"]

    idx = np.clip(np.searchsorted(x, H, side="right") - 1, 0, len(x) - 2)
    dh = H - x[idx]
    dx = np.maximum(x[idx + 1] - x[idx], EPS)
    grad = (w[idx + 1] - w[idx]) / dx
    I_val = integ[idx] + w[idx] * dh + 0.5 * grad * dh * dh
    W_val = w[idx] + grad * dh

    # 低端外推
    lo = H < x[0]
    if lo.any():
        dlo = H[lo] - x[0]
        W_val[lo] = w[0]
        I_val[lo] = integ[0] + w[0] * dlo

    # 高端外推（带物理有界正岸坡 s_top）
    hi = H >= x[-1]
    if hi.any():
        dhi = H[hi] - x[-1]
        # 宽度上界不超过 3 倍顶部宽度，防止极端外推发散
        w_ext = np.minimum(w[-1] + s_top * dhi, 3.0 * w[-1])
        W_val[hi] = w_ext
        I_val[hi] = integ[-1] + 0.5 * (w[-1] + w_ext) * dhi

    delta = I_val - curve["Iref"]
    return np.maximum(W_val, WIDTH_FLOOR), delta


def forward_manning(H, S, curve, n, d_ref, beta=1.0, w0_ratio=0.25):
    H = np.asarray(H, dtype=float)
    S = np.asarray(S, dtype=float)
    Href = curve["Href"]
    Wref = curve["Wref"]
    d = float(d_ref)
    w0 = max(WIDTH_FLOOR, float(w0_ratio) * Wref)
    base = 0.5 * (w0 + Wref) * d
    Wm, delta = eval_curve_W_and_deltaA(H, curve)
    z = H - Href

    A = np.maximum(base + float(beta) * np.maximum(delta, 0.0), AREA_FLOOR)
    below = z < 0.0
    bottom = below & (z > -d)
    dry = z <= -d
    if bottom.any():
        t = 1.0 + z[bottom] / d
        Wm[bottom] = w0 + (Wref - w0) * t
        A[bottom] = d * (w0 * t + 0.5 * (Wref - w0) * t * t)
    if dry.any():
        A[dry] = AREA_FLOOR
        Wm[dry] = w0
    A = np.maximum(A, AREA_FLOOR)
    Wm = np.maximum(Wm, WIDTH_FLOOR)
    return (1.0 / max(float(n), EPS)) * (A ** (5.0 / 3.0)) * (Wm ** (-2.0 / 3.0)) * np.sqrt(np.maximum(S, EPS))


# ---------------- 原目标函数（用于 M0 / M1 基线对比） ----------------
def weighted_data_loss_orig(obs, sim):
    x = np.asarray(obs, dtype=float)
    y = np.asarray(sim, dtype=float)
    if not np.isfinite(y).all():
        return 1e12
    valid = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[valid], y[valid]
    if len(x) < 3:
        return 1e9

    def _m(xx, yy):
        pb = 100.0 * np.sum(yy - xx) / max(np.sum(xx), EPS)
        mslr = float(np.median(np.log10(np.maximum(yy, EPS) / xx)))
        sx, sy = np.std(xx), np.std(yy)
        if len(xx) >= 5 and sx > 0 and sy > 0:
            r = float(np.corrcoef(xx, yy)[0, 1])
            kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (sy / sx - 1.0) ** 2 + (np.mean(yy) / np.mean(xx) - 1.0) ** 2)
        else:
            kge = np.nan
        lx, ly = np.log10(xx), np.log10(np.maximum(yy, EPS))
        slx, sly = np.std(lx), np.std(ly)
        if len(xx) >= 5 and slx > 0 and sly > 0:
            rl = float(np.corrcoef(lx, ly)[0, 1])
            lr2 = rl * rl
            lnse = 1.0 - float(np.sum((ly - lx) ** 2) / np.sum((lx - np.mean(lx)) ** 2))
        else:
            lr2, lnse = np.nan, np.nan
        return dict(logNSE=lnse, logR2=lr2, KGE=kge, PBIAS=pb, mslr=mslr)

    low = x <= 100.0
    if low.sum() < 5:
        if len(x) <= 5:
            low = np.ones(len(x), dtype=bool)
        else:
            low = x <= np.quantile(x, 0.4)
            if low.sum() < 5:
                idx = np.argsort(x)
                low = np.zeros(len(x), dtype=bool)
                low[idx[:5]] = True
    a = _m(x, y)
    b = _m(x[low], y[low])
    clip = lambda v: max(float(v), -5.0) if np.isfinite(v) else -5.0
    r2 = lambda v: float(np.clip(v, 0.0, 1.0)) if np.isfinite(v) else 0.0
    score = (
        0.22 * clip(a["logNSE"]) + 0.16 * r2(a["logR2"]) + 0.12 * clip(a["KGE"])
        + 0.20 * clip(b["logNSE"]) + 0.08 * r2(b["logR2"])
        - 0.18 * (abs(a["PBIAS"]) / 100.0 if np.isfinite(a["PBIAS"]) else 10.0)
        - 0.22 * (abs(b["PBIAS"]) / 100.0 if np.isfinite(b["PBIAS"]) else 10.0)
        - 0.18 * (abs(b["mslr"]) if np.isfinite(b["mslr"]) else 5.0)
        - 0.08 * abs(float(np.log10(np.median(y / x))))
    )
    return float(-score)


def nelder_mead(f, x0, lo, hi, maxiter=120, ftol=1e-7, xtol=1e-5):
    dim = len(x0)
    x0 = np.clip(np.asarray(x0, dtype=float), lo, hi)
    simp = [x0.copy()]
    for i in range(dim):
        x = x0.copy()
        step = 0.15 * (hi[i] - lo[i])
        x[i] = min(hi[i], max(lo[i], x0[i] + step))
        if x[i] == x0[i]:
            x[i] = min(hi[i], max(lo[i], x0[i] - step))
        simp.append(x)
    simp = np.array(simp)
    vals = np.array([f(x) for x in simp])
    for _ in range(maxiter):
        idx = np.argsort(vals)
        simp, vals = simp[idx], vals[idx]
        if abs(vals[-1] - vals[0]) < ftol and np.max(np.abs(simp[-1] - simp[0])) < xtol:
            break
        cen = np.mean(simp[:-1], axis=0)
        xr = np.clip(cen + (cen - simp[-1]), lo, hi)
        fr = f(xr)
        if fr < vals[0]:
            xe = np.clip(cen + 2.0 * (cen - simp[-1]), lo, hi)
            fe = f(xe)
            simp[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            simp[-1], vals[-1] = xr, fr
        else:
            xc = np.clip(cen + 0.5 * (simp[-1] - cen), lo, hi)
            fc = f(xc)
            if fc < vals[-1]:
                simp[-1], vals[-1] = xc, fc
            else:
                for i in range(1, dim + 1):
                    simp[i] = np.clip(simp[0] + 0.5 * (simp[i] - simp[0]), lo, hi)
                    vals[i] = f(simp[i])
    bi = int(np.argmin(vals))
    return simp[bi], float(vals[bi])


# ---------------- 新率定器：全局剖面优化 + 物理先验 + 平衡损失 ----------------
def fit_orig_4par(Hc, Sc, Qc, curve):
    d_upper = min(5000.0, max(50.0, 20.0 * max(np.ptp(curve["x"]), 0.1)))
    lo = np.array([np.log(0.01), np.log(0.01), 0.0, np.log(0.01)])
    hi = np.array([np.log(0.15), np.log(d_upper), 1.0, np.log(4.0)])

    def loss(th):
        n = np.exp(th[0])
        d = np.exp(th[1])
        r = th[2]
        beta = np.exp(th[3])
        Qp = forward_manning(Hc, Sc, curve, n, d, beta=beta, w0_ratio=r)
        return weighted_data_loss_orig(Qc, Qp) + 0.06 * abs(np.log10(beta))

    best = None
    for s0 in [
        np.array([np.log(0.045), np.log(1.0), 0.3, 0.0]),
        np.array([np.log(0.08), np.log(0.5), 0.5, 0.0]),
    ]:
        th, fv = nelder_mead(loss, s0, lo, hi, maxiter=60)
        if best is None or fv < best[1]:
            best = (th, fv)
    th = best[0]
    return dict(n=float(np.exp(th[0])), d_ref=float(np.exp(th[1])), w0_ratio=float(th[2]), beta=float(np.exp(th[3])))


def fit_orthogonal_manning(Hc, Sc, Qc, curve, n_prior=0.035, mode="2par_sqrt"):
    """
    正交、全局收敛曼宁率定器（彻底消除 (n, A_ref, beta) 尺度对称性）：
    - 物理先验（严格基于外部元数据，零 Q 泄漏）：
        n_prior  来自 Find_N.csv 的 N_River（缺省 0.035），范围 [0.012, 0.12]
        d_prior  来自经验水力几何 d_prior = clip(0.12 * Wref^0.6, 0.25, 12.0) m
                 上界 d_max = min(25.0, max(4.0, 0.30 * Wref))（防止 d_ref 飙到几百米把曲线拉成水平线！）
    - 优化方式：1D 剖面全局网格扫描 d_ref（配合解析最优 n），再 2D/3D Nelder-Mead 精修（maxiter=200），保证全局最优。
    """
    Wref = max(float(curve["Wref"]), 5.0)
    n0 = float(np.clip(n_prior if np.isfinite(n_prior) and n_prior > 0 else 0.035, 0.015, 0.09))
    d0 = float(np.clip(0.12 * (Wref ** 0.6), 0.25, 12.0))
    d_lo = 0.10
    d_hi = float(np.clip(max(4.0, 0.30 * Wref), 4.0, 25.0))
    n_lo, n_hi = 0.012, 0.12

    sq_obs = np.sqrt(Qc)
    sq_var = max(float(np.sum((sq_obs - np.mean(sq_obs)) ** 2)), 1e-6)
    lq_obs = np.log(Qc)
    lq_var = max(float(np.sum((lq_obs - np.mean(lq_obs)) ** 2)), 1e-4)
    obs_mean = float(np.mean(Qc))
    obs_std = float(np.std(Qc))

    def eval_obj(n_val, d_val, beta_val=1.0):
        Qp = forward_manning(Hc, Sc, curve, n_val, d_val, beta=beta_val, w0_ratio=0.25)
        if not np.isfinite(Qp).all() or (Qp <= 0).any():
            return 1e9
        # 弱物理正则（防止稀疏站参数发散/顶边）
        reg = (
            0.03 * ((np.log(n_val / n0) / 0.55) ** 2)
            + 0.03 * ((np.log(d_val / d0) / 0.85) ** 2)
        )
        if beta_val != 1.0:
            reg += 0.10 * ((np.log(beta_val) / 0.25) ** 2)

        if mode in ("2par_sqrt", "3par_sqrt"):
            # 平衡高低水：NSE(sqrt(Q)) + 轻度偏差约束 + 轻度 logMSE
            sq_p = np.sqrt(Qp)
            loss_sq = float(np.sum((sq_p - sq_obs) ** 2)) / sq_var
            loss_log = float(np.mean((np.log(Qp) - lq_obs) ** 2))
            pb = abs(float(np.sum(Qp) / np.sum(Qc)) - 1.0)
            return loss_sq + 0.15 * loss_log + 0.25 * pb + reg
        elif mode == "2par_kge":
            # 直接保留方差比 α 与相关性 r（平衡 KGE + sqrt-NSE + logNSE）
            sq_p = np.sqrt(Qp)
            loss_sq = float(np.sum((sq_p - sq_obs) ** 2)) / sq_var
            loss_log = float(np.sum((np.log(Qp) - lq_obs) ** 2)) / lq_var
            p_std = float(np.std(Qp))
            p_mean = float(np.mean(Qp))
            if obs_std > 1e-9 and p_std > 1e-9:
                r = float(np.corrcoef(Qc, Qp)[0, 1])
                al = p_std / obs_std
                be = p_mean / obs_mean
                kge_dist = np.sqrt((r - 1.0) ** 2 + 0.6 * (al - 1.0) ** 2 + (be - 1.0) ** 2)
            else:
                kge_dist = 2.0
            return 0.45 * kge_dist + 0.35 * loss_sq + 0.20 * min(loss_log, 5.0) + reg
        else:
            raise ValueError(mode)

    # 第 1 步：1D 全局剖面扫描 d_ref（对每个 d_ref 用闭式解初始化最佳 n）
    d_grid = np.geomspace(d_lo, d_hi, 32)
    best_pt = None
    for dg in d_grid:
        f1 = forward_manning(Hc, Sc, curve, 1.0, dg, beta=1.0, w0_ratio=0.25)
        if not np.isfinite(f1).all() or (f1 <= 0).any():
            continue
        # 闭式最优 c = 1/sqrt(n) 针对 sqrt-MSE
        sq_f = np.sqrt(f1)
        c_opt = float(np.sum(sq_obs * sq_f) / max(np.sum(sq_f * sq_f), EPS))
        n_opt_sq = float(np.clip(1.0 / max(c_opt * c_opt, EPS), n_lo, n_hi))
        # 同时试 log 空间闭式最优 n
        n_opt_lg = float(np.clip(np.exp(np.mean(np.log(f1) - lq_obs)), n_lo, n_hi))
        for ng in (n_opt_sq, n_opt_lg):
            fv = eval_obj(ng, dg, 1.0)
            if best_pt is None or fv < best_pt[0]:
                best_pt = (fv, ng, dg)

    if best_pt is None:
        return dict(n=n0, d_ref=d0, w0_ratio=0.25, beta=1.0)

    _, n_init, d_init = best_pt

    # 第 2 步：Nelder-Mead 精修
    if mode in ("2par_sqrt", "2par_kge"):
        lo = np.array([np.log(n_lo), np.log(d_lo)])
        hi = np.array([np.log(n_hi), np.log(d_hi)])
        th, _ = nelder_mead(
            lambda th: eval_obj(np.exp(th[0]), np.exp(th[1]), 1.0),
            np.array([np.log(n_init), np.log(d_init)]),
            lo, hi, maxiter=200
        )
        return dict(n=float(np.exp(th[0])), d_ref=float(np.exp(th[1])), w0_ratio=0.25, beta=1.0)
    else:
        lo = np.array([np.log(n_lo), np.log(d_lo), np.log(0.4)])
        hi = np.array([np.log(n_hi), np.log(d_hi), np.log(2.5)])
        th, _ = nelder_mead(
            lambda th: eval_obj(np.exp(th[0]), np.exp(th[1]), np.exp(th[2])),
            np.array([np.log(n_init), np.log(d_init), 0.0]),
            lo, hi, maxiter=240
        )
        return dict(n=float(np.exp(th[0])), d_ref=float(np.exp(th[1])), w0_ratio=0.25, beta=float(np.exp(th[2])))


# ---------------- 统一评估函数 ----------------
def eval_suite(df, qcol, label, fold_col="fold_id", minpairs=5):
    # 1) 跨站 all tested records（五折中位）
    folds = []
    for f in sorted(df[fold_col].dropna().unique()):
        g = df[(df[fold_col] == f) & np.isfinite(df["Qobs"]) & np.isfinite(df[qcol]) & (df["Qobs"] > 0) & (df[qcol] > 0)]
        y, q = g["Qobs"].values, g[qcol].values
        if len(y) < 30 or y.max() <= y.min():
            continue
        r_ = np.corrcoef(y, q)[0, 1]
        al = q.std() / y.std()
        be = q.mean() / y.mean()
        rmse = np.sqrt(np.mean((q - y) ** 2))
        folds.append(dict(
            NSE=1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2),
            KGE=1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2),
            RMSE=rmse,
            bias=100.0 * (be - 1.0),
            NRMSE_mean=100.0 * rmse / y.mean(),
            n=len(y),
        ))
    F = pd.DataFrame(folds)

    # 2) 逐站 individual gauges（n >= 5）
    ind_rows = []
    for sid, g in df.groupby("station_id"):
        y = g["Qobs"].values.astype(float)
        q = g[qcol].values.astype(float)
        k = np.isfinite(y) & np.isfinite(q) & (y > 0) & (q > 0)
        y, q = y[k], q[k]
        if len(y) < minpairs or y.max() <= y.min():
            continue
        rmse = np.sqrt(np.mean((q - y) ** 2))
        nse = 1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2)
        be = q.mean() / y.mean()
        if q.max() > q.min():
            r_ = np.corrcoef(y, q)[0, 1]
            al = q.std() / y.std()
            kge = 1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2)
        else:
            r_, al, kge = 0.0, 0.0, 1.0 - np.sqrt(2.0 + (be - 1.0) ** 2)
        ipk = int(np.argmax(y))
        pk_rel = (q[ipk] - y[ipk]) / y[ipk]
        ind_rows.append(dict(
            station_id=sid, n=len(y), NSE=nse, KGE=kge, r=r_, alpha=al, beta=be,
            bias=100.0 * (be - 1.0), absbias=abs(100.0 * (be - 1.0)),
            NRMSE_range=rmse / (y.max() - y.min()),
            NRMSE_mean=100.0 * rmse / y.mean(),
            RMSE=rmse, pk_rel=pk_rel, abs_log=float(np.median(np.abs(np.log(q / y)))),
        ))
    I = pd.DataFrame(ind_rows)
    summary = dict(
        method=label,
        n_rec=int(df[qcol].notna().sum()),
        n_st_ind=len(I),
        # 跨站
        all_NSE=F["NSE"].median() if len(F) else np.nan,
        all_KGE=F["KGE"].median() if len(F) else np.nan,
        all_RMSE=F["RMSE"].median() if len(F) else np.nan,
        all_bias=F["bias"].median() if len(F) else np.nan,
        # 逐站
        ind_NSE=I["NSE"].median() if len(I) else np.nan,
        ind_NSE_pos_pct=100.0 * (I["NSE"] > 0).mean() if len(I) else np.nan,
        ind_KGE=I["KGE"].median() if len(I) else np.nan,
        ind_r=I["r"].median() if len(I) else np.nan,
        ind_alpha=I["alpha"].median() if len(I) else np.nan,
        ind_beta=I["beta"].median() if len(I) else np.nan,
        ind_absbias=I["absbias"].median() if len(I) else np.nan,
        ind_NRMSE_rng=I["NRMSE_range"].median() if len(I) else np.nan,
        ind_NRMSE_mean=I["NRMSE_mean"].median() if len(I) else np.nan,
        ind_abslog=I["abs_log"].median() if len(I) else np.nan,
        pk_absrel=np.median(np.abs(I["pk_rel"])) if len(I) else np.nan,
        pk_under20=100.0 * (I["pk_rel"] < -0.2).mean() if len(I) else np.nan,
        pk_bias=np.median(I["pk_rel"]) if len(I) else np.nan,
    )
    return summary, I


def make_wse_stratified_5fold(df_valid, h_col="H_clean"):
    """按站内 WSE 分层做确定性 5 折划分（每站 >=7 条有效记录才进入五折验证）"""
    df_tmp = df_valid.reset_index(drop=True)
    folds = np.full(len(df_tmp), -1, dtype=int)
    for sid, idx in df_tmp.groupby("station_id").groups.items():
        idx = np.asarray(idx, dtype=int)
        if len(idx) < 7:
            continue
        # 按水位排序后轮转分配 0..4，保证每折都均衡覆盖低/中/高水位
        hvals = df_tmp.loc[idx, h_col].values
        order = idx[np.argsort(hvals, kind="mergesort")]
        for k, row_i in enumerate(order):
            folds[row_i] = k % 5
    return folds


def run_cv_arms(df_in, curves_orig, curves_clean, curves_nonsat, n_river_map, tag_prefix=""):
    """在给定五折表 df_in 上跑完 M0 ~ M3b 全套消融，返回含各列预测值的 DataFrame 与参数统计"""
    df = df_in.copy().reset_index(drop=True)
    arms = ["M0_bugfix", "M1_input", "M2a_2par_sqrt", "M2b_2par_kge", "M2c_3par_sqrt", "M3a_Hkal_2par"]
    for a in arms:
        df[a] = np.nan

    t0 = time.time()
    n_at_bound = {a: 0 for a in arms}
    n_fits = {a: 0 for a in arms}
    q_proc_by_station = {}

    for sid, g_st in df.groupby("station_id"):
        c_orig = curves_orig.get(sid)
        c_cln = curves_clean.get(sid)
        c_ns = curves_nonsat.get(sid)
        n_pr = n_river_map.get(sid, 0.035)
        if not (np.isfinite(n_pr) and 0.01 <= n_pr <= 0.15):
            n_pr = 0.035

        # 每折交叉验证
        q_proc_folds = []
        for f in sorted(g_st["fold_id"].unique()):
            val_idx = g_st.index[g_st["fold_id"] == f].values
            cal = g_st[g_st["fold_id"] != f]
            val = g_st[g_st["fold_id"] == f]
            if len(cal) < 5 or len(val) == 0:
                continue

            Qc = cal["Qobs"].values.astype(float)

            # 仅用率定期 Q 估计该站 log(Q) 过程噪声（零验证期泄漏）
            cal_s = cal.sort_values("t")
            dt_c = cal_s["t"].diff().dt.total_seconds().values / 86400.0
            dlq = np.diff(np.log(cal_s["Qobs"].values.astype(float)))
            m_dt = (dt_c[1:] > 1.0) & (dt_c[1:] < 90.0) & np.isfinite(dlq)
            if m_dt.sum() >= 3:
                q_proc_folds.append(float(np.sqrt(np.median((dlq[m_dt] ** 2) / dt_c[1:][m_dt]))))

            # M0_bugfix: 原融合 WSE + 原瞬时坡度 + 原几何(无datum错位bug) + 原4参
            if c_orig is not None:
                p0 = fit_orig_4par(cal["H_orig"].values, cal["S_orig"].values, Qc, c_orig)
                df.loc[val_idx, "M0_bugfix"] = forward_manning(
                    val["H_orig"].values, val["S_orig"].values, c_orig, p0["n"], p0["d_ref"], p0["beta"], p0["w0_ratio"]
                )
                n_fits["M0_bugfix"] += 1
                if p0["n"] >= 0.148:
                    n_at_bound["M0_bugfix"] += 1

            # M1_input: 级联节点归算+pass校正 WSE + 站级稳健严格正坡度 + 原4参
            if c_cln is not None:
                p1 = fit_orig_4par(cal["H_clean"].values, cal["S_clean"].values, Qc, c_cln)
                df.loc[val_idx, "M1_input"] = forward_manning(
                    val["H_clean"].values, val["S_clean"].values, c_cln, p1["n"], p1["d_ref"], p1["beta"], p1["w0_ratio"]
                )
                n_fits["M1_input"] += 1
                if p1["n"] >= 0.148:
                    n_at_bound["M1_input"] += 1

            # M2a / M2b / M2c: 上端非饱和单调 W(H) + 正交曼宁 + 物理先验 + 全局最优
            if c_ns is not None:
                for arm_name, mode in [
                    ("M2a_2par_sqrt", "2par_sqrt"),
                    ("M2b_2par_kge", "2par_kge"),
                    ("M2c_3par_sqrt", "3par_sqrt"),
                ]:
                    pm = fit_orthogonal_manning(cal["H_clean"].values, cal["S_clean"].values, Qc, c_ns, n_prior=n_pr, mode=mode)
                    df.loc[val_idx, arm_name] = forward_manning(
                        val["H_clean"].values, val["S_clean"].values, c_ns, pm["n"], pm["d_ref"], pm["beta"], pm["w0_ratio"]
                    )
                    n_fits[arm_name] += 1
                    if pm["n"] >= 0.119:
                        n_at_bound[arm_name] += 1

                # M3a: 上游 3.4年异方差自适应 Kalman 滤波后的水位 H_kal + M2a
                pm3 = fit_orthogonal_manning(cal["H_kal"].values, cal["S_clean"].values, Qc, c_ns, n_prior=n_pr, mode="2par_sqrt")
                df.loc[val_idx, "M3a_Hkal_2par"] = forward_manning(
                    val["H_kal"].values, val["S_clean"].values, c_ns, pm3["n"], pm3["d_ref"], pm3["beta"], pm3["w0_ratio"]
                )
                n_fits["M3a_Hkal_2par"] += 1
                if pm3["n"] >= 0.119:
                    n_at_bound["M3a_Hkal_2par"] += 1

        if q_proc_folds:
            q_proc_by_station[sid] = float(np.median(q_proc_folds))

    # M3b: 在 M3a 上叠加轻度站级自适应下游 Q-Kalman（仅用率定期估计的 q_s，向全局中位收缩，r=0.35 更轻度不削峰，偏差保持）
    q_glob = float(np.median(list(q_proc_by_station.values()))) if q_proc_by_station else 0.12
    df = df.sort_values(["station_id", "t"]).reset_index(drop=True)
    out_qkal = df["M3a_Hkal_2par"].values.astype(float).copy()
    for sid, g in df.groupby("station_id"):
        idx = g.index.values
        raw = g["M3a_Hkal_2par"].values.astype(float)
        tt = g["t"].values.astype("datetime64[s]").astype(float) / 86400.0
        ok = np.isfinite(raw) & (raw > 1e-6) & np.isfinite(tt)
        if ok.sum() < 2:
            continue
        # 站级自适应 q_s（EB收缩到全局，至少 0.12 保护洪峰方差）
        q_st = q_proc_by_station.get(sid, q_glob)
        q_use = max(0.5 * q_st + 0.5 * q_glob, 0.12)
        xs = np.exp(rts_q_log(tt[ok], np.log(raw[ok]), q_use, r_obs=0.35))
        # 逐站均值保持
        m_raw = np.mean(raw[ok])
        m_xs = np.mean(xs)
        if m_xs > 0 and np.isfinite(m_raw):
            xs = xs * (m_raw / m_xs)
        out_qkal[idx[ok]] = xs
    df["M3b_Hkal_Qkal"] = out_qkal

    # M3c: 同 M3b 但作用于 M2b_2par_kge 的上游滤波版（检验 KGE 目标 + H_kal）
    print(f"  [{tag_prefix}] 消融拟合完成 ({time.time()-t0:.1f}s)")
    for a in arms:
        if n_fits[a]:
            print(f"    {a:<16s}: fits={n_fits[a]}, n顶上界={100.0*n_at_bound[a]/n_fits[a]:.1f}%")
    return df


def main():
    t0 = time.time()
    print("=" * 78)
    print("v0.3.0 Step 2: 542 站端到端完整流水线 + 422 站 1:1 严格消融")
    print("=" * 78)

    ov = pd.read_pickle(os.path.join(V3_DIR, "v3_542_long_overpasses.pkl"))
    st_aud = pd.read_csv(os.path.join(V3_DIR, "v3_542_station_audit.csv"), dtype={"station_id": str})
    n_river_map = dict(zip(st_aud["station_id"], pd.to_numeric(st_aud["N_River"], errors="coerce")))
    dist_map = dict(zip(st_aud["station_id"], st_aud["dom_node_dist_km"].fillna(st_aud["ov_dist_med_km"])))
    grp_map = dict(zip(st_aud["station_id"], st_aud["group_name"]))

    ov["t"] = pd.to_datetime(ov["t"], utc=True, errors="coerce")
    ov = ov.sort_values(["station_id", "t"]).reset_index(drop=True)

    # ---------- 1) 542 站纯卫星信号构建（全时段 3.4 年，零地面 Q/Z） ----------
    print("\n[1/4] 542 站构建级联归算水位、无Z pass 校正、异方差长序列 WSE-Kalman 与 3 套 W(H) 曲线...")
    # 级联 WSE: 优先固定主导单节点 -> 节点固定效应 -> 原融合
    ov["H_orig"] = ov["wse"].astype(float)
    ov["H_casc"] = ov["wse_dom_node"].combine_first(ov["wse_node_fe"]).combine_first(ov["wse"]).astype(float)
    ov["W_clean"] = ov["width_dom_node"].combine_first(ov["width_nd_med"]).combine_first(ov["width"]).astype(float)
    ov["S_orig"] = ov["reach_slope"].astype(float)
    ov["S_clean"] = ov["slope_station_med"].combine_first(ov["reach_slope"]).astype(float)

    # 长序列纯卫星 QC 掩码（用于 pass 校正、WSE-Kalman 与建曲线）
    sat_qc = (
        (~ov["ice_flag"]) &
        np.isfinite(ov["H_casc"]) &
        (ov["W_clean"] > 2.0) & (ov["W_clean"] < 10000.0) &
        (ov["dark_frac"].fillna(0.0) <= 0.45) &
        (ov["n_good_pix"].fillna(5.0) >= 2.0) &
        (ov["xtrk_dist"].abs().fillna(0.0) <= 60000.0) &
        (ov["wse_u"].fillna(0.2) <= 0.8)
    )
    ov["sat_qc"] = sat_qc

    # 逐站计算：pass 偏移（无 Z） + 长序列异方差自适应 WSE-Kalman + 3 套几何曲线
    h_clean_arr = ov["H_casc"].values.copy()
    h_kal_arr = ov["H_casc"].values.copy()
    curves_orig = {}
    curves_clean = {}
    curves_nonsat = {}

    # 先估全站级 WSE 变率作为 EB 先验
    qh_list = []
    for sid, g in ov[ov["sat_qc"]].groupby("station_id"):
        if len(g) < 10:
            continue
        dt = g["t"].diff().dt.total_seconds().values / 86400.0
        dh = np.diff(g["H_casc"].values)
        m = (dt[1:] > 1.0) & (dt[1:] < 60.0) & np.isfinite(dh)
        if m.sum() >= 5:
            qh_list.append(float(np.sqrt(np.median((dh[m] ** 2) / dt[1:][m]))))
    qh_glob = float(np.median(qh_list)) if qh_list else 0.12
    print(f"  3.4 年长序列纯卫星 WSE 变率中位 q_H = {qh_glob:.4f} m/sqrt(day) (n={len(qh_list)} 站)")

    n_pass_corr_st = 0
    for sid, g in ov.groupby("station_id"):
        idx = g.index.values
        g_qc = g[g["sat_qc"]]
        # 无 Z pass 偏移
        pmap = fit_pass_offsets_noZ(g_qc if len(g_qc) >= 12 else g[~g["ice_flag"]], "H_casc")
        if pmap:
            n_pass_corr_st += 1
        p_offs = np.array([pmap.get(int(p), 0.0) if np.isfinite(p) else 0.0 for p in g["pass_id"].values])
        hc = g["H_casc"].values - p_offs
        h_clean_arr[idx] = hc

        # 长序列异方差自适应 RTS Kalman（在全量无冰序列上运行，不用任何 Q）
        valid_k = (~g["ice_flag"].values) & np.isfinite(hc) & g["t"].notna().values
        hk = hc.copy()
        if valid_k.sum() >= 4:
            tt = g["t"].values[valid_k].astype("datetime64[s]").astype(float) / 86400.0
            yv = hc[valid_k]
            # 异方差观测误差 r_t
            wu = g["wse_u"].values[valid_k]
            wu = np.where(np.isfinite(wu) & (wu > 0), wu, 0.25)
            r_t = np.maximum(wu, 0.12)
            # 质量降权
            nq = g["node_q"].values[valid_k]
            df_ = g["dark_frac"].values[valid_k]
            r_t = np.where(np.isfinite(nq) & (nq >= 2), r_t * 2.0, r_t)
            r_t = np.where(np.isfinite(df_) & (df_ > 0.35), r_t * 1.5, r_t)
            # 站级自适应 q_H（纯卫星估计 + EB 收缩）
            dt_v = np.diff(tt)
            dh_v = np.diff(yv)
            m_v = (dt_v > 1.0) & (dt_v < 60.0) & np.isfinite(dh_v)
            if m_v.sum() >= 5:
                qh_s = float(np.sqrt(np.median((dh_v[m_v] ** 2) / dt_v[m_v])))
                qh_use = float(np.clip(0.6 * qh_s + 0.4 * qh_glob, 0.05, 0.80))
            else:
                qh_use = qh_glob
            wv = g["W_clean"].values[valid_k]
            hk[valid_k] = rts_hetero_adaptive(tt, yv, r_t, qh_use, width_arr=wv)
        h_kal_arr[idx] = hk

        # 构建 3 套长序列 W(H) 曲线（均在各自对应的 H 尺度上，彻底无 datum 错位）
        g_q_mask = g["sat_qc"].values
        use_m = g_q_mask if g_q_mask.sum() >= 10 else ((~g["ice_flag"].values) & np.isfinite(hc))
        if use_m.sum() >= 6:
            c0 = build_wh_curve(g["H_orig"].values[use_m], g["width"].values[use_m], nonsat_top=False)
            c1 = build_wh_curve(hc[use_m], g["W_clean"].values[use_m], nonsat_top=False)
            c2 = build_wh_curve(hc[use_m], g["W_clean"].values[use_m], nonsat_top=True)
            if c0 is not None:
                curves_orig[sid] = c0
            if c1 is not None:
                curves_clean[sid] = c1
            if c2 is not None:
                curves_nonsat[sid] = c2

    ov["H_clean"] = h_clean_arr
    ov["H_kal"] = h_kal_arr
    print(f"  完成 542 站预处理: pass 校正站 {n_pass_corr_st}, 曲线站 orig={len(curves_orig)}, clean={len(curves_clean)}, nonsat={len(curves_nonsat)} ({time.time()-t0:.1f}s)")

    # ---------- 2) Protocol A: 542 站全新完整端到端流程 ----------
    print("\n[2/4] Protocol A：542 站完整端到端流程（无冰 + 有效水力要素 + Q>0 + >=7条做 WSE 分层五折）...")
    # 站级纯卫星 Hampel 剔除极端离群（仅针对明显卫星异常 >5*MAD）
    pa = ov[
        (~ov["ice_flag"]) &
        np.isfinite(ov["gauge_Q"]) & (ov["gauge_Q"] > 0) &
        np.isfinite(ov["H_orig"]) & np.isfinite(ov["H_clean"]) &
        np.isfinite(ov["S_orig"]) & (ov["S_orig"] > 0) &
        np.isfinite(ov["S_clean"]) & (ov["S_clean"] > 0) &
        np.isfinite(ov["W_clean"]) & (ov["W_clean"] > 2.0)
    ].copy()
    pa["Qobs"] = pa["gauge_Q"].astype(float)
    pa["dist_km"] = pa["station_id"].map(dist_map)
    pa["group_name"] = pa["station_id"].map(grp_map)
    # 生成全新 WSE 分层五折
    pa["fold_id"] = make_wse_stratified_5fold(pa, h_col="H_clean")
    pa_cv = pa[pa["fold_id"] >= 0].copy()
    print(f"  Protocol A 漏斗: 无冰有效水力+Q>0 共 {len(pa):,} 条 / {pa['station_id'].nunique()} 站 -> 五折(>=7条) {len(pa_cv):,} 条 / {pa_cv['station_id'].nunique()} 站")
    print(f"    其中 距离<=5km: {(pa_cv['dist_km']<=5).sum():,} 条 / {pa_cv.loc[pa_cv['dist_km']<=5,'station_id'].nunique()} 站；距离<=2km: {(pa_cv['dist_km']<=2).sum():,} 条 / {pa_cv.loc[pa_cv['dist_km']<=2,'station_id'].nunique()} 站")

    res_A = run_cv_arms(pa_cv, curves_orig, curves_clean, curves_nonsat, n_river_map, tag_prefix="Protocol A (542->433站)")
    res_A.to_pickle(os.path.join(V3_DIR, "v3_protocolA_predictions.pkl"))

    # ---------- 3) Protocol B: 严格 1:1 对齐原论文 v15 422 站 / 7,615 条 ----------
    print("\n[3/4] Protocol B：严格 1:1 对齐 v15 422 站 / 7,615 条五折划分...")
    sa = pd.read_csv(os.path.join(CV_DIR, "split_assignments_RESTRICTED.csv"), dtype={"station_id": str, "obs_id": str}, low_memory=False)
    vp = pd.read_csv(os.path.join(CV_DIR, "validation_predictions_RESTRICTED.csv"), dtype={"station_id": str, "obs_id": str}, low_memory=False)
    full = vp[vp["method"] == "full"][["obs_id", "time", "WSE", "width_used", "slope_used", "Q_observed", "Q_calculated", "domain"]].drop_duplicates("obs_id")
    pb = sa[sa["global_qc_pass"] == True][["station_id", "obs_id", "fold_id", "wse_stratum"]].merge(full, on="obs_id", how="inner")
    pb["t"] = pd.to_datetime(pb["time"], utc=True, errors="coerce")
    pb["utc_day"] = pb["t"].dt.floor("D")
    pb["Qobs"] = pd.to_numeric(pb["Q_observed"], errors="coerce")
    pb["Qold"] = pd.to_numeric(pb["Q_calculated"], errors="coerce")
    pb = pb[(pb["Qobs"] > 0) & np.isfinite(pb["WSE"]) & np.isfinite(pb["slope_used"])].copy()

    # 关联 v0.2.0 正式结果（V7raw / V7kal）用于 1:1 对照
    v2_rec = pd.read_pickle(os.path.join(OLD_REF, "v2_records.pkl"))[["obs_id", "V7raw", "V7kal"]].drop_duplicates("obs_id")
    pb = pb.merge(v2_rec, on="obs_id", how="left")

    # 精确匹配到 542 站重建表（优先按 station_id + t，未匹配按 station_id + utc_day 最近时间补齐）
    ov_key = ov.drop_duplicates(["station_id", "t"])[["station_id", "t", "H_orig", "H_clean", "H_kal", "S_orig", "S_clean", "W_clean"]]
    pb = pb.merge(ov_key, on=["station_id", "t"], how="left")
    miss = pb["H_clean"].isna()
    if miss.any():
        ov_day = ov.sort_values("t").drop_duplicates(["station_id", "utc_day"])[["station_id", "utc_day", "H_orig", "H_clean", "H_kal", "S_orig", "S_clean", "W_clean"]]
        fb = pb.loc[miss, ["station_id", "utc_day"]].merge(ov_day, on=["station_id", "utc_day"], how="left")
        for c in ["H_orig", "H_clean", "H_kal", "S_orig", "S_clean", "W_clean"]:
            pb.loc[miss, c] = fb[c].values
    # 极端残余缺失兜底（保证 7,615 条 100% 覆盖）
    pb["H_orig"] = pb["H_orig"].fillna(pd.to_numeric(pb["WSE"], errors="coerce"))
    pb["H_clean"] = pb["H_clean"].fillna(pb["H_orig"])
    pb["H_kal"] = pb["H_kal"].fillna(pb["H_clean"])
    pb["S_orig"] = pb["S_orig"].fillna(pd.to_numeric(pb["slope_used"], errors="coerce"))
    pb["S_clean"] = pb["S_clean"].fillna(pb["S_orig"])
    pb["dist_km"] = pb["station_id"].map(dist_map)
    pb["group_name"] = pb["station_id"].map(grp_map)
    print(f"  Protocol B 匹配完成: {len(pb):,} 条 / {pb['station_id'].nunique()} 站 (节点级 H_clean 精确覆盖 {100*(~miss).mean():.2f}%)")

    res_B = run_cv_arms(pb, curves_orig, curves_clean, curves_nonsat, n_river_map, tag_prefix="Protocol B (422站 1:1)")
    res_B.to_pickle(os.path.join(V3_DIR, "v3_protocolB_predictions.pkl"))

    # ---------- 4) 全套评估与打印 ----------
    print("\n" + "=" * 78)
    print("[4/4] 汇总对比表")
    print("=" * 78)

    def print_table(df_eval, cols_labels, title, save_name=None):
        rows = []
        for col, lab in cols_labels:
            if col not in df_eval.columns:
                continue
            s, _ = eval_suite(df_eval, col, lab)
            rows.append(s)
        T = pd.DataFrame(rows)
        print(f"\n>>> {title}")
        show_cols = [
            "method", "n_st_ind", "all_NSE", "all_KGE", "all_RMSE", "all_bias",
            "ind_NSE", "ind_NSE_pos_pct", "ind_KGE", "ind_r", "ind_alpha",
            "ind_absbias", "ind_NRMSE_rng", "pk_absrel", "pk_under20"
        ]
        print(T[show_cols].round(3).to_string(index=False))
        if save_name:
            T.to_csv(os.path.join(V3_DIR, save_name), index=False, encoding="utf-8-sig")
        return T

    cols_B = [
        ("Qold", "0a. v15旧模型"),
        ("V7raw", "0b. v0.2.0 V7raw"),
        ("V7kal", "0c. v0.2.0 V7+Kalman"),
        ("M0_bugfix", "1. M0 修datum bug"),
        ("M1_input", "2. M1 节点WSE+稳健坡"),
        ("M2a_2par_sqrt", "3. M2a 正交2参+sqrt"),
        ("M2b_2par_kge", "4. M2b 正交2参+KGE"),
        ("M2c_3par_sqrt", "5. M2c 正交3参+sqrt"),
        ("M3a_Hkal_2par", "6. M3a 上游H_kal+2参"),
        ("M3b_Hkal_Qkal", "7. M3b 上游H+轻Q_kal"),
    ]
    print_table(res_B, cols_B, "Protocol B（422 站 / 7,615 条 1:1 严格对齐 v0.2.0）", "v3_step2_protocolB_all422.csv")
    print_table(res_B[res_B["dist_km"] <= 5.0], cols_B, "Protocol B 子集：匹配距离 <= 5 km", "v3_step2_protocolB_dist5km.csv")
    print_table(res_B[res_B["dist_km"] <= 2.0], cols_B, "Protocol B 子集：匹配距离 <= 2 km", "v3_step2_protocolB_dist2km.csv")

    cols_A = cols_B[3:]  # M0..M3b
    print_table(res_A, cols_A, "Protocol A（542 站全新端到端五折，全可用站）", "v3_step2_protocolA_all.csv")
    print_table(res_A[res_A["dist_km"] <= 5.0], cols_A, "Protocol A：匹配距离 <= 5 km", "v3_step2_protocolA_dist5km.csv")
    print_table(res_A[res_A["dist_km"] <= 2.0], cols_A, "Protocol A：匹配距离 <= 2 km", "v3_step2_protocolA_dist2km.csv")

    # 按河型分组（选出最佳模型 vs v0.2.0 在 Protocol B 422 站与 <=2km 站上的对比）
    for best_col in ["M2a_2par_sqrt", "M3a_Hkal_2par", "M3b_Hkal_Qkal"]:
        _, I_best = eval_suite(res_B, best_col, best_col)
        _, I_v2 = eval_suite(res_B, "V7kal", "V7kal")
        I_best["group_name"] = I_best["station_id"].map(grp_map)
        I_v2["group_name"] = I_v2["station_id"].map(grp_map)
        print(f"\n>>> Protocol B 分组逐站对比：{best_col} (vs v0.2.0 V7+Kalman)")
        g_new = I_best.groupby("group_name").agg(
            st=("NSE", "size"), NSE=("NSE", "median"), NSE_pos=("NSE", lambda s: round(100 * (s > 0).mean(), 1)),
            KGE=("KGE", "median"), r=("r", "median"), alpha=("alpha", "median"),
            absbias=("absbias", "median"), NRMSE_rng=("NRMSE_range", "median"), pk_u20=("pk_rel", lambda s: round(100 * (s < -0.2).mean(), 1))
        )
        g_old = I_v2.groupby("group_name").agg(
            NSE_v2=("NSE", "median"), KGE_v2=("KGE", "median"), r_v2=("r", "median"), alpha_v2=("alpha", "median")
        )
        print(g_new.join(g_old).round(3).to_string())

    # WSE 分层对比（below / within / above）
    print("\n>>> Protocol B WSE 分层（跨站五折中位 NSE / RMSE）:")
    for dom in ["below", "within", "above"]:
        sub = res_B[res_B["domain"] == dom]
        line = f"  {dom:<7s}:"
        for col, lab in [("Qold", "v15旧"), ("V7kal", "v0.2"), ("M2a_2par_sqrt", "M2a"), ("M3a_Hkal_2par", "M3a"), ("M3b_Hkal_Qkal", "M3b")]:
            s, _ = eval_suite(sub, col, lab)
            line += f"  {lab} NSE={s['all_NSE']:.3f}/RMSE={s['all_RMSE']:.0f} |"
        print(line)

    # 与四个无约束 SWOT 产品在共同样本（794 条 / 108 站）上的对比
    pm = pd.read_csv(os.path.join(CV_DIR, "products_matched_observations_RESTRICTED.csv"), dtype={"station_id": str, "obs_id": str}, low_memory=False)
    prod_cols = ["sos_consensus_q", "sos_metroman_q", "sos_momma_q", "sos_sic4dvar_q"]
    for c in prod_cols:
        pm[c] = pd.to_numeric(pm[c], errors="coerce")
    pr = pm.merge(res_B[["obs_id", "fold_id", "Qobs", "Qold", "V7kal", "M2a_2par_sqrt", "M3a_Hkal_2par", "M3b_Hkal_Qkal"]], on="obs_id", how="inner", suffixes=("_p", ""))
    com = pr.dropna(subset=prod_cols + ["Qobs", "M3a_Hkal_2par"])
    print(f"\n>>> 产品共同样本对比 ({len(com)} 条 / {com['station_id'].nunique()} 站，合并全体 + 五折中位):")
    p_rows = []
    for col, lab in [
        ("M3b_Hkal_Qkal", "v0.3 M3b"), ("M3a_Hkal_2par", "v0.3 M3a"), ("M2a_2par_sqrt", "v0.3 M2a"),
        ("V7kal", "v0.2 V7+Kalman"), ("Qold", "v15旧模型"),
        ("sos_consensus_q", "Consensus"), ("sos_momma_q", "MOMMA"), ("sos_sic4dvar_q", "SIC4DVar"), ("sos_metroman_q", "MetroMan"),
    ]:
        y, q = com["Qobs"].values, com[col].values
        r_ = np.corrcoef(y, q)[0, 1]
        al, be = q.std() / y.std(), q.mean() / y.mean()
        rmse_all = np.sqrt(np.mean((q - y) ** 2))
        nse_all = 1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2)
        kge_all = 1.0 - np.sqrt((r_ - 1) ** 2 + (al - 1) ** 2 + (be - 1) ** 2)
        s_f, _ = eval_suite(com, col, lab)
        p_rows.append(dict(
            method=lab, fold_NSE=s_f["all_NSE"], pool_NSE=nse_all, pool_KGE=kge_all,
            pool_RMSE=rmse_all, pool_bias=100 * (be - 1), ind_r=s_f["ind_r"], ind_NSE=s_f["ind_NSE"]
        ))
    PT = pd.DataFrame(p_rows)
    print(PT.round(3).to_string(index=False))
    PT.to_csv(os.path.join(V3_DIR, "v3_step2_products_common.csv"), index=False, encoding="utf-8-sig")

    print(f"\nStep 2 全部完成！总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
