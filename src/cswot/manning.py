# -*- coding: utf-8 -*-
"""
Step 3: Two-parameter modified Gauckler-Manning-Strickler discharge model
and balanced profile-scan + Nelder-Mead local hydraulic calibration.
"""
import numpy as np
from .geometry import eval_curve_W_and_deltaA

EPS = 1e-12
AREA_FLOOR = 1e-6
WIDTH_FLOOR = 1.0


def forward_manning(H, S, curve, n, d_ref, beta=1.0, w0_ratio=0.25):
    """
    Forward two-parameter modified Manning discharge equation:
        Q(t) = (1 / n_eff) * A(t)^(5/3) * W(t)^(-2/3) * S^(1/2)
    with trapezoidal submerged base area A_0 = 0.5 * (w_0 + W_ref) * d_eff
    and monotonic satellite width-elevation integral Delta A(H).
    """
    H = np.asarray(H, dtype=float)
    S = np.asarray(S, dtype=float)
    Href = float(curve["Href"])
    Wref = float(curve["Wref"])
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


def nelder_mead(f, x0, lo, hi, maxiter=150, ftol=1e-7, xtol=1e-5):
    """Box-constrained Nelder-Mead simplex optimizer (pure NumPy)."""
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
        order = np.argsort(vals)
        simp = simp[order]
        vals = vals[order]
        if vals[-1] - vals[0] < ftol and np.max(np.abs(simp - simp[0])) < xtol:
            break
        centroid = np.mean(simp[:-1], axis=0)
        xr = np.clip(centroid + (centroid - simp[-1]), lo, hi)
        fr = f(xr)
        if vals[0] <= fr < vals[-2]:
            simp[-1], vals[-1] = xr, fr
        elif fr < vals[0]:
            xe = np.clip(centroid + 2.0 * (xr - centroid), lo, hi)
            fe = f(xe)
            if fe < fr:
                simp[-1], vals[-1] = xe, fe
            else:
                simp[-1], vals[-1] = xr, fr
        else:
            xc = np.clip(centroid + 0.5 * (simp[-1] - centroid), lo, hi)
            fc = f(xc)
            if fc < vals[-1]:
                simp[-1], vals[-1] = xc, fc
            else:
                for i in range(1, dim + 1):
                    simp[i] = np.clip(simp[0] + 0.5 * (simp[i] - simp[0]), lo, hi)
                    vals[i] = f(simp[i])

    order = np.argsort(vals)
    return simp[order[0]], float(vals[order[0]])


def fit_1pt_manning(Hc, Sc, Qc, curve):
    """
    Single-observation calibration fallback (N_cal = 1): fixes effective depth
    d_eff at a neutral hydraulic-geometry default and solves exactly for n_eff.
    """
    Wref = max(float(curve["Wref"]), 5.0)
    d0 = float(np.clip(0.12 * (Wref ** 0.6), 0.25, 10.0))
    f1 = forward_manning(Hc, Sc, curve, n=1.0, d_ref=d0, beta=1.0, w0_ratio=0.25)
    n_hat = float(np.clip(np.sum(f1) / max(float(np.sum(Qc)), EPS), 0.002, 80.0))
    return dict(n=n_hat, d_ref=d0)


def fit_balanced_2par(Hc, Sc, Qc, curve, d_cap_mode="phys20", loss_mode="kge_sq"):
    """
    Official two-parameter modified Manning calibration (B3: d_cap_mode='phys20',
    loss_mode='kge_sq') with global log-spaced profile scan over d_eff followed
    by bounded Nelder-Mead refinement.
    """
    Hc = np.asarray(Hc, dtype=float)
    Sc = np.asarray(Sc, dtype=float)
    Qc = np.asarray(Qc, dtype=float)
    if len(Qc) < 2:
        return fit_1pt_manning(Hc, Sc, Qc, curve)

    Wref = max(float(curve["Wref"]), 5.0)
    d0 = float(np.clip(0.12 * (Wref ** 0.6), 0.25, 10.0))
    n_lo, n_hi = 0.002, 80.0
    d_lo = 0.08
    if d_cap_mode == "phys12":
        d_hi = float(np.clip(max(2.5, 0.15 * Wref), 2.5, 12.0))
        reg_d = 0.04
    elif d_cap_mode == "phys20":
        d_hi = float(np.clip(max(3.5, 0.22 * Wref), 3.5, 20.0))
        reg_d = 0.03
    elif d_cap_mode == "phys35":
        d_hi = float(np.clip(max(5.0, 0.30 * Wref), 5.0, 35.0))
        reg_d = 0.02
    else:
        raise ValueError(f"Unknown d_cap_mode: {d_cap_mode}")

    sq_obs = np.sqrt(Qc)
    sq_var = max(float(np.sum((sq_obs - np.mean(sq_obs)) ** 2)), 1e-6)
    lq_obs = np.log(Qc)
    q_sum = float(np.sum(Qc))
    q_mean = float(np.mean(Qc))
    q_std = float(np.std(Qc))

    Wm, delta = eval_curve_W_and_deltaA(Hc, curve)
    Href = float(curve["Href"])
    z = Hc - Href
    w0 = max(WIDTH_FLOOR, 0.25 * Wref)
    sqrtS_W = np.sqrt(np.maximum(Sc, EPS)) * (Wm ** (-2.0 / 3.0))
    pos_delta = np.maximum(delta, 0.0)
    below = z < 0.0

    def fast_f1(d_val):
        base = 0.5 * (w0 + Wref) * d_val
        A = np.maximum(base + pos_delta, AREA_FLOOR)
        if below.any():
            W_use = Wm.copy()
            bottom = below & (z > -d_val)
            dry = z <= -d_val
            if bottom.any():
                t = 1.0 + z[bottom] / d_val
                W_use[bottom] = w0 + (Wref - w0) * t
                A[bottom] = np.maximum(d_val * (w0 * t + 0.5 * (Wref - w0) * t * t), AREA_FLOOR)
            if dry.any():
                A[dry] = AREA_FLOOR
                W_use[dry] = w0
            return (A ** (5.0 / 3.0)) * (np.maximum(W_use, WIDTH_FLOOR) ** (-2.0 / 3.0)) * np.sqrt(np.maximum(Sc, EPS))
        return (A ** (5.0 / 3.0)) * sqrtS_W

    def eval_obj(n_val, d_val):
        Qp = fast_f1(d_val) / max(n_val, EPS)
        if not np.isfinite(Qp).all() or (Qp <= 0).any():
            return 1e9
        reg = reg_d * ((np.log(d_val / d0) / 0.85) ** 2)
        sq_p = np.sqrt(Qp)
        l_sq = float(np.sum((sq_p - sq_obs) ** 2)) / sq_var
        l_lg = float(np.mean((np.log(Qp) - lq_obs) ** 2))
        pb = abs(float(np.sum(Qp)) / q_sum - 1.0)
        if loss_mode == "sqrt_log":
            return l_sq + 0.12 * l_lg + 0.25 * pb + reg
        elif loss_mode == "kge_sq":
            p_std = float(np.std(Qp))
            p_mean = float(np.mean(Qp))
            if q_std > 1e-9 and p_std > 1e-9:
                r = float(np.corrcoef(Qc, Qp)[0, 1])
                al = p_std / q_std
                be = p_mean / q_mean
                kge_d = np.sqrt((r - 1.0) ** 2 + 0.55 * (al - 1.0) ** 2 + (be - 1.0) ** 2)
            else:
                kge_d = 2.0
            return 0.45 * kge_d + 0.40 * l_sq + 0.10 * l_lg + 0.15 * pb + reg
        else:
            raise ValueError(f"Unknown loss_mode: {loss_mode}")

    d_grid = np.geomspace(d_lo, d_hi, 30)
    best_pt = None
    for dg in d_grid:
        f1 = fast_f1(dg)
        if not np.isfinite(f1).all() or (f1 <= 0).any():
            continue
        n_mean = float(np.clip(np.sum(f1) / q_sum, n_lo, n_hi))
        sq_f = np.sqrt(f1)
        c_sq = float(np.sum(sq_obs * sq_f) / max(np.sum(sq_f * sq_f), EPS))
        n_sq = float(np.clip(1.0 / max(c_sq * c_sq, EPS), n_lo, n_hi))
        for ng in (n_sq, n_mean):
            fv = eval_obj(ng, dg)
            if best_pt is None or fv < best_pt[0]:
                best_pt = (fv, ng, dg)

    if best_pt is None:
        return dict(n=0.05, d_ref=d0)

    _, n_init, d_init = best_pt
    lo = np.array([np.log(n_lo), np.log(d_lo)])
    hi = np.array([np.log(n_hi), np.log(d_hi)])
    th, _ = nelder_mead(
        lambda th: eval_obj(np.exp(th[0]), np.exp(th[1])),
        np.array([np.log(n_init), np.log(d_init)]),
        lo,
        hi,
        maxiter=150,
    )
    return dict(n=float(np.exp(th[0])), d_ref=float(np.exp(th[1])))
