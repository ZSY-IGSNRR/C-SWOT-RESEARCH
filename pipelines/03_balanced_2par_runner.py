# -*- coding: utf-8 -*-
"""
v0.3.0 Step 2d: 终极平衡验证 ——
保留 n_eff 宽松上界 [0.002, 50.0]（保证跨站 all_NSE ~ 0.94+, all_KGE ~ 0.96, 零偏差），
同时约束 d_eff 物理上界（防止噪声站 d_eff 飙到 500 m 把 Q(H) 压成折均值常数而引发留一折负相关、砸低 r 和 KGE）！
快速在 Protocol B (422站 1:1) 和 Protocol A (542->429站) 上对比 4 组配置 (~45s)。
"""
import os
import sys
import time
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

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
import importlib
s2 = importlib.import_module("02_model_core_and_ablation")
REPO = str(REPO_ROOT)
V3_DIR = str(DERIVED_DIR)
CV_DIR = str(CV_PRIVATE_DIR)


def fit_balanced_2par(Hc, Sc, Qc, curve, d_cap_mode="phys20", loss_mode="sqrt_log"):
    """
    正交 2 参等效曼宁（n_eff 不人为截断，d_eff 保持物理合理范围防止曲线退化为常数）：
      n_eff in [0.002, 80.0]
      d_eff in [0.08, d_hi], 其中 d_hi 随河宽自适应并封顶（不让 d_eff 飙到几百米压平 Q(H)）
    """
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
        raise ValueError(d_cap_mode)

    sq_obs = np.sqrt(Qc)
    sq_var = max(float(np.sum((sq_obs - np.mean(sq_obs)) ** 2)), 1e-6)
    lq_obs = np.log(Qc)
    q_sum = float(np.sum(Qc))
    q_mean = float(np.mean(Qc))
    q_std = float(np.std(Qc))

    Wm, delta = s2.eval_curve_W_and_deltaA(Hc, curve)
    Href = curve["Href"]
    z = Hc - Href
    w0 = max(s2.WIDTH_FLOOR, 0.25 * Wref)
    sqrtS_W = np.sqrt(np.maximum(Sc, s2.EPS)) * (Wm ** (-2.0 / 3.0))
    pos_delta = np.maximum(delta, 0.0)
    below = z < 0.0

    def fast_f1(d_val):
        base = 0.5 * (w0 + Wref) * d_val
        A = np.maximum(base + pos_delta, s2.AREA_FLOOR)
        if below.any():
            W_use = Wm.copy()
            bottom = below & (z > -d_val)
            dry = z <= -d_val
            if bottom.any():
                t = 1.0 + z[bottom] / d_val
                W_use[bottom] = w0 + (Wref - w0) * t
                A[bottom] = np.maximum(d_val * (w0 * t + 0.5 * (Wref - w0) * t * t), s2.AREA_FLOOR)
            if dry.any():
                A[dry] = s2.AREA_FLOOR
                W_use[dry] = w0
            return (A ** (5.0 / 3.0)) * (np.maximum(W_use, s2.WIDTH_FLOOR) ** (-2.0 / 3.0)) * np.sqrt(np.maximum(Sc, s2.EPS))
        return (A ** (5.0 / 3.0)) * sqrtS_W

    def eval_obj(n_val, d_val):
        Qp = fast_f1(d_val) / max(n_val, s2.EPS)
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
            raise ValueError(loss_mode)

    d_grid = np.geomspace(d_lo, d_hi, 30)
    best_pt = None
    for dg in d_grid:
        f1 = fast_f1(dg)
        if not np.isfinite(f1).all() or (f1 <= 0).any():
            continue
        n_mean = float(np.clip(np.sum(f1) / q_sum, n_lo, n_hi))
        sq_f = np.sqrt(f1)
        c_sq = float(np.sum(sq_obs * sq_f) / max(np.sum(sq_f * sq_f), s2.EPS))
        n_sq = float(np.clip(1.0 / max(c_sq * c_sq, s2.EPS), n_lo, n_hi))
        for ng in (n_sq, n_mean):
            fv = eval_obj(ng, dg)
            if best_pt is None or fv < best_pt[0]:
                best_pt = (fv, ng, dg)
    if best_pt is None:
        return dict(n=0.05, d_ref=d0)
    _, n_init, d_init = best_pt
    lo = np.array([np.log(n_lo), np.log(d_lo)])
    hi = np.array([np.log(n_hi), np.log(d_hi)])
    th, _ = s2.nelder_mead(
        lambda th: eval_obj(np.exp(th[0]), np.exp(th[1])),
        np.array([np.log(n_init), np.log(d_init)]),
        lo, hi, maxiter=150
    )
    return dict(n=float(np.exp(th[0])), d_ref=float(np.exp(th[1])))


def run_balanced(df_in, curves_sat, tag=""):
    df = df_in.copy().reset_index(drop=True)
    cfgs = [
        ("B1_d12_sq", "phys12", "sqrt_log"),
        ("B2_d20_sq", "phys20", "sqrt_log"),
        ("B3_d20_kge", "phys20", "kge_sq"),
        ("B4_d35_sq", "phys35", "sqrt_log"),
    ]
    for name, _, _ in cfgs:
        df[name] = np.nan

    t0 = time.time()
    q_proc_by_st = {}
    for sid, g_st in df.groupby("station_id"):
        cc = curves_sat.get(sid)
        if cc is None:
            continue
        q_proc_folds = []
        for f in sorted(g_st["fold_id"].unique()):
            val_idx = g_st.index[g_st["fold_id"] == f].values
            cal = g_st[g_st["fold_id"] != f]
            val = g_st[g_st["fold_id"] == f]
            if len(cal) < 5 or len(val) == 0:
                continue
            Qc = cal["Qobs"].values.astype(float)
            Hc = cal["H_kal"].values.astype(float)
            Hv = val["H_kal"].values.astype(float)
            Sc_c = cal["S_clean"].values.astype(float)
            Sc_v = val["S_clean"].values.astype(float)

            cal_s = cal.sort_values("t")
            dt_c = cal_s["t"].diff().dt.total_seconds().values / 86400.0
            dlq = np.diff(np.log(cal_s["Qobs"].values.astype(float)))
            m_dt = (dt_c[1:] > 1.0) & (dt_c[1:] < 90.0) & np.isfinite(dlq)
            if m_dt.sum() >= 3:
                q_proc_folds.append(float(np.sqrt(np.median((dlq[m_dt] ** 2) / dt_c[1:][m_dt]))))

            for name, dcap, lmode in cfgs:
                p = fit_balanced_2par(Hc, Sc_c, Qc, cc, d_cap_mode=dcap, loss_mode=lmode)
                df.loc[val_idx, name] = s2.forward_manning(Hv, Sc_v, cc, p["n"], p["d_ref"], beta=1.0, w0_ratio=0.25)

        if q_proc_folds:
            q_proc_by_st[sid] = float(np.median(q_proc_folds))

    # 轻度 / 标准站级自适应下游 Q-Kalman
    q_glob = float(np.median(list(q_proc_by_st.values()))) if q_proc_by_st else 0.10
    df = df.sort_values(["station_id", "t"]).reset_index(drop=True)
    for src, dst, r_obs in [
        ("B1_d12_sq", "B1_Q35", 0.35),
        ("B1_d12_sq", "B1_Q50", 0.50),
        ("B2_d20_sq", "B2_Q35", 0.35),
        ("B2_d20_sq", "B2_Q50", 0.50),
        ("B3_d20_kge", "B3_Q35", 0.35),
        ("B3_d20_kge", "B3_Q50", 0.50),
    ]:
        out = df[src].values.astype(float).copy()
        for sid, g in df.groupby("station_id"):
            idx = g.index.values
            raw = g[src].values.astype(float)
            tt = g["t"].values.astype("datetime64[s]").astype(float) / 86400.0
            ok = np.isfinite(raw) & (raw > 1e-6) & np.isfinite(tt)
            if ok.sum() < 2:
                continue
            q_st = q_proc_by_st.get(sid, q_glob)
            q_use = max(0.5 * q_st + 0.5 * q_glob, 0.09)
            xs = np.exp(s2.rts_q_log(tt[ok], np.log(raw[ok]), q_use, r_obs=r_obs))
            m_raw, m_xs = np.mean(raw[ok]), np.mean(xs)
            if m_xs > 0 and np.isfinite(m_raw):
                xs = xs * (m_raw / m_xs)
            out[idx[ok]] = xs
        df[dst] = out

    print(f"  [{tag}] 完成 ({time.time()-t0:.1f}s)")
    return df


def print_table(df_eval, cols_labels, title, save_name=None):
    rows = []
    for col, lab in cols_labels:
        if col not in df_eval.columns:
            continue
        s_, _ = s2.eval_suite(df_eval, col, lab)
        rows.append(s_)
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


def main():
    t0 = time.time()
    ov = pd.read_pickle(os.path.join(V3_DIR, "v3_542_long_overpasses.pkl"))
    st_aud = pd.read_csv(os.path.join(V3_DIR, "v3_542_station_audit.csv"), dtype={"station_id": str})
    grp_map = dict(zip(st_aud["station_id"], st_aud["group_name"]))

    ov["t"] = pd.to_datetime(ov["t"], utc=True, errors="coerce")
    ov = ov.sort_values(["station_id", "t"]).reset_index(drop=True)
    ov["H_casc"] = ov["wse_dom_node"].combine_first(ov["wse_node_fe"]).combine_first(ov["wse"]).astype(float)
    ov["W_clean"] = ov["width_dom_node"].combine_first(ov["width_nd_med"]).combine_first(ov["width"]).astype(float)
    ov["sat_qc"] = (
        (~ov["ice_flag"]) & np.isfinite(ov["H_casc"]) &
        (ov["W_clean"] > 2.0) & (ov["W_clean"] < 10000.0) &
        (ov["dark_frac"].fillna(0.0) <= 0.45) & (ov["n_good_pix"].fillna(5.0) >= 2.0) &
        (ov["xtrk_dist"].abs().fillna(0.0) <= 60000.0) & (ov["wse_u"].fillna(0.2) <= 0.8)
    )
    curves_sat = {}
    for sid, g in ov.groupby("station_id"):
        g_qc = g[g["sat_qc"]]
        pmap = s2.fit_pass_offsets_noZ(g_qc if len(g_qc) >= 12 else g[~g["ice_flag"]], "H_casc")
        p_offs = np.array([pmap.get(int(p), 0.0) if np.isfinite(p) else 0.0 for p in g["pass_id"].values])
        hc = g["H_casc"].values - p_offs
        use_m = g["sat_qc"].values
        if use_m.sum() < 10:
            use_m = (~g["ice_flag"].values) & np.isfinite(hc)
        if use_m.sum() >= 6:
            c1 = s2.build_wh_curve(hc[use_m], g["W_clean"].values[use_m], nonsat_top=False)
            if c1:
                curves_sat[sid] = c1

    res_A = pd.read_pickle(os.path.join(V3_DIR, "v3_protocolA_predictions.pkl"))
    res_B = pd.read_pickle(os.path.join(V3_DIR, "v3_protocolB_predictions.pkl"))

    res_A = run_balanced(res_A, curves_sat, tag="Protocol A")
    res_B = run_balanced(res_B, curves_sat, tag="Protocol B")
    res_A.to_pickle(os.path.join(V3_DIR, "v3_protocolA_predictions.pkl"))
    res_B.to_pickle(os.path.join(V3_DIR, "v3_protocolB_predictions.pkl"))

    cols = [
        ("Qold", "0. v15旧模型"),
        ("E4_Qkal50", "ref. E4+Q50(d<=500)"),
        ("B1_d12_sq", "1. B1(d<=12,sq)"),
        ("B2_d20_sq", "2. B2(d<=20,sq)"),
        ("B3_d20_kge", "3. B3(d<=20,kge)"),
        ("B4_d35_sq", "4. B4(d<=35,sq)"),
        ("B1_Q35", "5. B1+Q35(d<=12)"),
        ("B1_Q50", "6. B1+Q50(d<=12)"),
        ("B2_Q35", "7. B2+Q35(d<=20)"),
        ("B2_Q50", "8. B2+Q50(d<=20)"),
        ("B3_Q35", "9. B3+Q35(kge)"),
        ("B3_Q50", "10. B3+Q50(kge)"),
    ]
    print_table(res_B, cols, "Protocol B（422 站 / 7,615 条 1:1；对照 v0.2.0: all_NSE=0.913/KGE=0.902/RMSE=312/bias=-8.9% | ind_NSE=-0.070/NSE>0=41%/KGE=-0.084/r=0.234/α=0.323/|bias|=7.9%/NRMSE=0.303/pk_u20=91%）", "v3_step2d_protocolB_all422.csv")
    print_table(res_B[res_B["dist_km"] <= 2.0], cols, "Protocol B 子集：匹配距离 <= 2 km (328 站)", "v3_step2d_protocolB_dist2km.csv")
    print_table(res_A, cols[1:], "Protocol A（542->429 站端到端全新五折）", "v3_step2d_protocolA_all.csv")
    print_table(res_A[res_A["dist_km"] <= 2.0], cols[1:], "Protocol A：匹配距离 <= 2 km (342 站)", "v3_step2d_protocolA_dist2km.csv")

    # 干流/支流分组 (B2_Q35 & B2_Q50 & B1_Q50)
    for scope_lab, sub_df in [("Protocol B 全422站", res_B), ("Protocol B <=2km(328站)", res_B[res_B["dist_km"] <= 2.0])]:
        for c_ in ["B1_Q50", "B2_Q35", "B2_Q50"]:
            _, I_ = s2.eval_suite(sub_df, c_, c_)
            I_["group_name"] = I_["station_id"].map(grp_map)
            print(f"\n>>> {scope_lab} 分组：{c_}")
            g_ = I_.groupby("group_name").agg(
                st=("NSE", "size"), NSE=("NSE", "median"), NSE_pos_pct=("NSE", lambda s: round(100 * (s > 0).mean(), 1)),
                KGE=("KGE", "median"), r=("r", "median"), alpha=("alpha", "median"),
                absbias=("absbias", "median"), NRMSE_rng=("NRMSE_range", "median"), pk_u20=("pk_rel", lambda s: round(100 * (s < -0.2).mean(), 1))
            )
            print(g_.round(3).to_string())

    print("\n>>> Protocol B WSE 分层（对照 v0.2.0: below 0.896/310 | within 0.934/230 | above 0.927/485）:")
    for dom in ["below", "within", "above"]:
        sub = res_B[res_B["domain"] == dom]
        line = f"  {dom:<7s}:"
        for col, lab in [("B1_Q35", "B1+Q35"), ("B1_Q50", "B1+Q50"), ("B2_Q35", "B2+Q35"), ("B2_Q50", "B2+Q50"), ("B3_Q35", "B3+Q35")]:
            s_, _ = s2.eval_suite(sub, col, lab)
            line += f"  {lab} {s_['all_NSE']:.3f}/{s_['all_RMSE']:.0f} |"
        print(line)

    print(f"\nStep 2d 完成！总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
