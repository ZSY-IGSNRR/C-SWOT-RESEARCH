# -*- coding: utf-8 -*-
"""
Step 4: Irregular-time log-space Rauch-Tung-Striebel (RTS) discharge smoother
with training-only process-noise estimation and bias-preserving multiplicative
rescaling to compensate for Jensen's inequality.
"""
import numpy as np

EPS = 1e-12


def rts_q_log(t_days, log_q, q_proc, r_obs=0.50):
    """
    Irregular-time 1D random-walk RTS smoother in log-discharge space:
        x_k = x_{k-1} + w_k,   Var(w_k) = q_proc^2 * max(dt_k, 0.5)
        y_k = x_k + v_k,       Var(v_k) = r_obs^2
    """
    t_days = np.asarray(t_days, dtype=float)
    log_q = np.asarray(log_q, dtype=float)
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


def estimate_log_q_process_noise(t_days, q_obs, min_dt=1.0, max_dt=90.0):
    """
    Estimate station log-discharge diffusion scale q_s (day^-0.5) strictly from
    training/calibration discharge pairs:
        q_s = sqrt( median( (Delta ln Q)^2 / Delta t ) )
    """
    t_days = np.asarray(t_days, dtype=float)
    q_obs = np.asarray(q_obs, dtype=float)
    ok = np.isfinite(t_days) & np.isfinite(q_obs) & (q_obs > 0)
    if ok.sum() < 4:
        return np.nan
    order = np.argsort(t_days[ok])
    tt = t_days[ok][order]
    lq = np.log(q_obs[ok][order])
    dt = np.diff(tt)
    dlq = np.diff(lq)
    mask = (dt > min_dt) & (dt < max_dt) & np.isfinite(dlq)
    if mask.sum() < 3:
        return np.nan
    return float(np.sqrt(np.median((dlq[mask] ** 2) / dt[mask])))


def apply_bias_preserving_q_rts(t_days, q_raw, q_proc, r_obs=0.50, q_global=0.10, q_floor=0.09):
    """
    Apply log-space RTS smoothing and multiplicative mean-preserving rescaling
    so long-term water volume matches the unsmoothed hydraulic estimate.
    """
    t_days = np.asarray(t_days, dtype=float)
    q_raw = np.asarray(q_raw, dtype=float)
    out = q_raw.copy()
    ok = np.isfinite(q_raw) & (q_raw > 1e-6) & np.isfinite(t_days)
    if ok.sum() < 2:
        return out

    order = np.argsort(t_days[ok])
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))

    tt = t_days[ok][order]
    raw_s = q_raw[ok][order]
    q_st = q_proc if np.isfinite(q_proc) else q_global
    q_use = max(0.5 * q_st + 0.5 * q_global, q_floor)
    xs = np.exp(rts_q_log(tt, np.log(raw_s), q_use, r_obs=r_obs))
    m_raw, m_xs = float(np.mean(raw_s)), float(np.mean(xs))
    if m_xs > 0 and np.isfinite(m_raw):
        xs = xs * (m_raw / m_xs)
    out[ok] = xs[inv]
    return out
