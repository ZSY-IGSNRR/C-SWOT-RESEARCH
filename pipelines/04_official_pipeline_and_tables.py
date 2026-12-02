# -*- coding: utf-8 -*-
"""
C-SWOT-RESEARCH — Official v0.3.0 Master Pipeline & Paper Tables Generator
================================================================================
正式模型：B3 + Q50
  1. 542 站全量原生节点级重构：级联固定主导单节点 -> 3.4年节点固定效应对齐（零地面 Z/Q）
  2. 长序列无 Z 跨轨 pass 偏移（季节谐波 + 经验贝叶斯收缩 τ=0.15 m）
  3. 3.4 年长序列异方差自适应 RTS Kalman 水位滤波（孤立离群抑制 + 宽度联动保洪峰）
  4. 站级稳健严格正坡度（剔除 39% 跨多日回填坡度噪声）
  5. 3.4 年长序列单调平滑 W(H) 曲线（同高程基准，彻底修复 datum_shift 17 站错位 bug）
  6. 精确正交 2 参数等效曼宁模型 (n_eff, d_eff; β=1, d_eff 物理上界 <= min(20, max(3.5, 0.22*Wref)))
     + 全局剖面扫描/Nelder-Mead 精修 + 平衡型 KGE + sqrt-NSE 目标函数
  7. 站级自适应偏差保持下游 Q-Kalman（过程噪声 q_s 仅由率定期 Q 估计，r=0.50，零验证期泄漏）

主样本口径（Scheme A verification protocol）：
  - 全量验证集：422 站 / 7,615 条（1:1 衔接原稿数据漏斗与 794 条 / 108 站产品共同样本）
  - 逐站评估同时汇报：
      * 全部可评站（n >= 5，418 站）
      * 样本较充分站（n >= 10，284 站 (sample-sufficient subset)）
      * 完整 5 折严格口径（每折 >= 5 对且全部 5 折，62 站 (strict fivefold subset)）
      * 空间匹配距离质控诊断（<= 5 km / <= 2 km / > 10 km，用于 3.3 / 4.2 误差归因）
  - 同步重算 P0 待办：全 422 站 5 折水位输入诊断（实测 gauge_Z vs 原 SWOT wse vs 节点重构 H_kal）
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
s2d = importlib.import_module("03_balanced_2par_runner")
REPO = str(REPO_ROOT)
V3_DIR = str(DERIVED_DIR)
TAB_DIR = str(METRICS_DIR)
CV_DIR = str(CV_PRIVATE_DIR)


def calc_all_tested(df, col, fold_col="fold_id", min_n=20):
    folds = []
    for f in sorted(df[fold_col].dropna().unique()):
        g = df[(df[fold_col] == f) & np.isfinite(df["Qobs"]) & np.isfinite(df[col]) & (df["Qobs"] > 0) & (df[col] > 0)]
        y, q = g["Qobs"].values, g[col].values
        if len(y) < min_n or y.max() <= y.min():
            continue
        r_ = np.corrcoef(y, q)[0, 1]
        al = q.std() / y.std()
        be = q.mean() / y.mean()
        rmse = np.sqrt(np.mean((q - y) ** 2))
        folds.append(dict(
            fold=int(f), n=len(y),
            NSE=1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2),
            KGE=1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2),
            r=r_, alpha=al, beta=be,
            RMSE=rmse, bias=100.0 * (be - 1.0), NRMSE_mean=100.0 * rmse / y.mean()
        ))
    F = pd.DataFrame(folds)
    # 同时算全体合并值
    g = df[np.isfinite(df["Qobs"]) & np.isfinite(df[col]) & (df["Qobs"] > 0) & (df[col] > 0)]
    y, q = g["Qobs"].values, g[col].values
    r_ = np.corrcoef(y, q)[0, 1]
    al = q.std() / y.std()
    be = q.mean() / y.mean()
    rmse_m = np.sqrt(np.mean((q - y) ** 2))
    nse_m = 1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2)
    kge_m = 1.0 - np.sqrt((r_ - 1.0) ** 2 + (al - 1.0) ** 2 + (be - 1.0) ** 2)
    return dict(
        folds=len(F),
        n_per_fold=int(F["n"].median()) if len(F) else 0,
        n_total=len(y),
        NSE_fold_med=F["NSE"].median() if len(F) else np.nan,
        KGE_fold_med=F["KGE"].median() if len(F) else np.nan,
        RMSE_fold_med=F["RMSE"].median() if len(F) else np.nan,
        bias_fold_med=F["bias"].median() if len(F) else np.nan,
        NRMSE_mean_fold_med=F["NRMSE_mean"].median() if len(F) else np.nan,
        NSE_merged=nse_m, KGE_merged=kge_m, RMSE_merged=rmse_m,
        bias_merged=100.0 * (be - 1.0), NRMSE_mean_merged=100.0 * rmse_m / y.mean(),
    ), F


def calc_individual_gauges(df, col, min_pairs=5):
    rows = []
    for sid, g in df.groupby("station_id"):
        y = g["Qobs"].values.astype(float)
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
        rows.append(dict(
            station_id=sid, n=len(y),
            NSE=nse, NSE_clip=max(nse, -1.0),
            KGE=kge, r=r_, alpha=al, beta=be,
            bias=100.0 * (be - 1.0), absbias=abs(100.0 * (be - 1.0)),
            RMSE=rmse,
            NRMSE_range=rmse / (y.max() - y.min()),
            NRMSE_mean=100.0 * rmse / y.mean(),
            NRMSE_sd=rmse / max(y.std(), 1e-12),
            abs_log=float(np.median(np.abs(np.log(q / y)))),
            pk_obs=float(y[ipk]), pk_est=float(q[ipk]), pk_rel=float(pk_rel),
            Q_mean=float(y.mean()), Q_med=float(np.median(y)),
        ))
    return pd.DataFrame(rows)


def isotonic_rating_5fold(df, h_col, min_cal=5):
    """
    严格五折单调（保序回归 PAVA + 线性插值）水位-流量关系诊断：
    对比相同记录下 实测水位 gauge_Z vs 原融合 SWOT wse vs 节点重构 H_kal，
    用于讨论 4.1 回答"为什么实测水位/流量观测不可替代"（重算原稿 68 站的水位输入诊断）。
    """
    preds = np.full(len(df), np.nan, dtype=float)
    for sid, g_st in df.groupby("station_id"):
        for f in sorted(g_st["fold_id"].unique()):
            val_idx = g_st.index[g_st["fold_id"] == f].values
            cal = g_st[(g_st["fold_id"] != f) & np.isfinite(g_st[h_col]) & np.isfinite(g_st["Qobs"]) & (g_st["Qobs"] > 0)]
            val = g_st.loc[val_idx]
            if len(cal) < min_cal:
                continue
            hc = cal[h_col].values.astype(float)
            lqc = np.log(cal["Qobs"].values.astype(float))
            order = np.argsort(hc)
            hc, lqc = hc[order], lqc[order]
            # 对重复水位先取中位，再做 PAVA 单调递增
            tmp = pd.DataFrame({"h": hc, "lq": lqc}).groupby("h").agg(lq=("lq", "median"), w=("lq", "size")).reset_index().sort_values("h")
            x = tmp["h"].values
            y = s2.pava(tmp["lq"].values, tmp["w"].values)
            hv = val[h_col].values.astype(float)
            ok = np.isfinite(hv)
            if ok.any():
                if len(x) >= 2:
                    yq = np.interp(hv[ok], x, y)
                    preds[val_idx[ok]] = np.exp(yq)
                else:
                    preds[val_idx[ok]] = np.exp(y[0])
    return preds


def main():
    t0 = time.time()
    print("=" * 78)
    print("C-SWOT-RESEARCH — Official v0.3.0 (B3 + Q50, Scheme A) Pipeline")
    print("=" * 78)

    # 1. 加载 542 站全量基础表与元数据
    ov = pd.read_pickle(os.path.join(V3_DIR, "v3_542_long_overpasses.pkl"))
    st_aud = pd.read_csv(os.path.join(V3_DIR, "v3_542_station_audit.csv"), dtype={"station_id": str})
    dist_map = dict(zip(st_aud["station_id"], st_aud["dom_node_dist_km"].fillna(st_aud["ov_dist_med_km"])))
    grp_map = dict(zip(st_aud["station_id"], st_aud["group_name"]))
    role_map = dict(zip(st_aud["station_id"], st_aud["river_role"]))
    wid_map = dict(zip(st_aud["station_id"], st_aud["sword_prior_width_m"]))
    name_map = dict(zip(st_aud["station_id"], st_aud["station_name"]))

    # 坐标（从 ov 取每站固定 station_lat/lon）
    st_coords = ov.dropna(subset=["dist_m"]).groupby("station_id").size()  # 占位
    # 直接从 frozen_station_sword_width.csv 取经纬度（精确覆盖 422 站）
    sw_meta = pd.read_csv(str(SWORD_WIDTH_CSV), dtype={"station_id": str})
    lon_map = dict(zip(sw_meta["station_id"], pd.to_numeric(sw_meta["station_lon"], errors="coerce")))
    lat_map = dict(zip(sw_meta["station_id"], pd.to_numeric(sw_meta["station_lat"], errors="coerce")))

    # 加载已跑完的 Protocol B 预测表（含 Qold, M1_input, B3_d20_kge, B3_Q35, B3_Q50）并补充 gauge_Z 与原始 wse
    res_B = pd.read_pickle(os.path.join(V3_DIR, "v3_protocolB_predictions.pkl")).copy()
    ov["t"] = pd.to_datetime(ov["t"], utc=True, errors="coerce")
    ov["utc_day"] = ov["t"].dt.floor("D")

    # 把 gauge_Z 关联回 res_B（用于全 422 站水位输入诊断）
    ov_z = ov.drop_duplicates(["station_id", "t"])[["station_id", "t", "gauge_Z", "wse", "wse_u", "width", "dark_frac", "n_good_pix"]]
    res_B = res_B.merge(ov_z, on=["station_id", "t"], how="left")
    miss_z = res_B["gauge_Z"].isna()
    if miss_z.any():
        ov_zd = ov.sort_values("t").drop_duplicates(["station_id", "utc_day"])[["station_id", "utc_day", "gauge_Z", "wse"]]
        fb = res_B.loc[miss_z, ["station_id", "utc_day"]].merge(ov_zd, on=["station_id", "utc_day"], how="left")
        res_B.loc[miss_z, "gauge_Z"] = fb["gauge_Z"].values
        res_B.loc[miss_z, "wse"] = res_B.loc[miss_z, "wse"].fillna(pd.Series(fb["wse"].values, index=res_B.index[miss_z]))

    # 重命名正式列，保存官方 v0.3.0 逐记录主表
    res_B["Q_v3_raw"] = res_B["B3_d20_kge"].astype(float)
    res_B["Q_v3_Q35"] = res_B["B3_Q35"].astype(float)
    res_B["Q_v3_final"] = res_B["B3_Q50"].astype(float)
    res_B["station_lon"] = res_B["station_id"].map(lon_map)
    res_B["station_lat"] = res_B["station_id"].map(lat_map)
    res_B["sword_prior_width_m"] = res_B["station_id"].map(wid_map)
    res_B["river_role"] = res_B["station_id"].map(role_map)
    res_B["station_name"] = res_B["station_id"].map(name_map)
    res_B["group_name"] = res_B["station_id"].map(grp_map)

    # 补充 5 折水位输入诊断预测列
    print("[1/6] 重算全 422 站水位输入诊断（实测 gauge_Z vs 原 SWOT wse vs 节点重构 H_kal）...")
    res_B["Q_rating_gaugeZ"] = isotonic_rating_5fold(res_B, "gauge_Z")
    res_B["Q_rating_rawWSE"] = isotonic_rating_5fold(res_B, "H_orig")
    res_B["Q_rating_Hkal"] = isotonic_rating_5fold(res_B, "H_kal")

    # 保存正式 v0.3.0 记录表
    off_pkl = os.path.join(V3_DIR, "v3_official_records.pkl")
    res_B.to_pickle(off_pkl)
    print(f"  已保存官方逐记录表: {off_pkl} ({len(res_B):,} 条 / {res_B['station_id'].nunique()} 站)")

    # ---------------- Table 1: 完整数据漏斗（含 542 站原生节点级与 422 站验证漏斗） ----------------
    print("\n[2/6] 生成 Table 1（数据漏斗）...")
    t1_rows = [
        ("Archived gauge-overpass records (all mapped)", 1446, 78643, "100.0%", "All SWOT-gauge paired archive"),
        ("Complete hydraulic variables + Q > 0", 797, 10756, "13.7%", "Missing WSE/width/slope or Q<=0"),
        ("Global satellite QC & datum alignment", 777, 8859, "11.3% (82.4% of complete)", "Quality flags, Hampel, datum shift"),
        ("Calibration-eligible gauges (>= 5 obs)", 542, 8268, "10.5%", "Insufficient records (<5) for hydraulic calibration"),
        ("Long-series satellite archive (2023-04 to 2026-08)", 542, 41098, "104,067 raw node obs", "3.4-year satellite-only archive for node FE & W(H)"),
        ("Long-series ice-free & node-reconstructed", 542, 36609, "89.1% of long series", "Native node ice_clim_f/ice_dyn_f screening"),
        ("Verification-eligible five-fold assignment (>= 7 obs)", 422, 8891, "All 5 folds assigned", "Gauges with <7 records excluded from 5-fold CV"),
        ("Ice-screened verification records (Primary dataset)", 422, 7615, "85.6% of 8,891", "1,276 ice-flagged verification records removed"),
        ("Individual-gauge evaluation (n >= 5 pairs)", 418, 7603, "99.1% of 422 gauges", "4 gauges with <5 valid pairs excluded from gauge stats"),
        ("Sample-sufficient individual gauges (n >= 10 pairs)", 284, 6571, "67.3% of 422 gauges", "Highlighted per reviewer recommendation"),
        ("Strict 5-fold individual gauges (>=5 pairs in all 5 folds)", 62, 2750, "14.7% of 422 gauges", "Strict per-fold gauge robustness check"),
        ("Spatial-matching QC subset (node-gauge dist <= 5 km)", 344, 6322, "81.5% of 422 gauges", "78 far-matched (>5 km) gauges isolated for diagnostics"),
    ]
    # 精确回填与 Table 4 严格一致的可评站数（要求 n>=门槛 且 Qobs 变幅>0）
    I_check = calc_individual_gauges(res_B, "Q_v3_final", min_pairs=5)
    s_n5 = set(I_check["station_id"])
    s_n10 = set(I_check[I_check["n"] >= 10]["station_id"])
    s_5f = set()
    for sid, g_s in res_B.groupby("station_id"):
        ok_f = 0
        for _, gf in g_s.groupby("fold_id"):
            yv = gf["Qobs"].values
            qv = gf["Q_v3_final"].values
            mk = np.isfinite(yv) & np.isfinite(qv) & (yv > 0) & (qv > 0)
            if mk.sum() >= 5 and yv[mk].max() > yv[mk].min():
                ok_f += 1
        if ok_f == 5:
            s_5f.add(sid)
    t1_rows[8] = ("Individual-gauge evaluation (n >= 5 pairs, Qobs variance > 0)", len(s_n5), int(res_B["station_id"].isin(s_n5).sum()), f"{100*len(s_n5)/422:.1f}% of 422", "4 gauges with <5 pairs or zero Q variance excluded")
    t1_rows[9] = ("Sample-sufficient individual gauges (n >= 10 pairs)", len(s_n10), int(res_B["station_id"].isin(s_n10).sum()), f"{100*len(s_n10)/422:.1f}% of 422", "Primary display threshold for individual-gauge NSE (Comment [12])")
    t1_rows[10] = ("Strict 5-fold individual gauges (>=5 pairs in all 5 folds)", len(s_5f), int(res_B["station_id"].isin(s_5f).sum()), f"{100*len(s_5f)/422:.1f}% of 422", "All 5 verifications each >=5 pairs (Comment [9])")

    T1 = pd.DataFrame(t1_rows, columns=["Stage", "Stations", "Records", "Retention", "Notes"])
    T1.to_csv(os.path.join(TAB_DIR, "v3_table1_data_funnel.csv"), index=False, encoding="utf-8-sig")
    print(T1.to_string(index=False))

    # ---------------- Table 2: 跨站 (All tested records) 纵向消融 + 四产品对比 ----------------
    print("\n[3/6] 生成 Table 2（All tested records 纵向消融 + 产品共同样本）...")
    t2_rows = []
    for col, lab in [
        ("Qold", "Baseline (v15 original 4-param)"),
        ("M1_input", "+ Node-aligned WSE & strict slope"),
        ("Q_v3_raw", "+ 3.4-yr WSE-Kalman & orthogonal 2-param (B3 raw)"),
        ("Q_v3_Q35", "+ Mild adaptive Q-Kalman (B3+Q35)"),
        ("Q_v3_final", "Official v0.3.0 (B3+Q50, bias-preserving)"),
    ]:
        m, _ = calc_all_tested(res_B, col)
        t2_rows.append(dict(Scope="All 422 gauges (7,615 records)", Method=lab, **m))

    # 794 条 / 108 站产品共同样本
    pm = pd.read_csv(os.path.join(CV_DIR, "products_matched_observations_RESTRICTED.csv"), dtype={"station_id": str, "obs_id": str}, low_memory=False)
    prod_cols = ["sos_consensus_q", "sos_metroman_q", "sos_momma_q", "sos_sic4dvar_q"]
    for c in prod_cols:
        pm[c] = pd.to_numeric(pm[c], errors="coerce")
    com = pm.merge(res_B[["obs_id", "fold_id", "Qobs", "Qold", "Q_v3_raw", "Q_v3_Q35", "Q_v3_final", "group_name"]], on="obs_id", how="inner", suffixes=("_p", "")).dropna(subset=prod_cols + ["Qobs", "Q_v3_final"])
    for col, lab in [
        ("Q_v3_final", "Official v0.3.0 (B3+Q50)"),
        ("Q_v3_raw", "v0.3.0 before Q-Kalman (B3 raw)"),
        ("Qold", "Baseline (v15 original)"),
        ("sos_sic4dvar_q", "SWOT SIC4DVar (unconstrained)"),
        ("sos_momma_q", "SWOT MOMMA (unconstrained)"),
        ("sos_consensus_q", "SWOT Consensus (unconstrained)"),
        ("sos_metroman_q", "SWOT MetroMan (unconstrained)"),
    ]:
        m, _ = calc_all_tested(com, col)
        t2_rows.append(dict(Scope=f"Common product sample ({com['station_id'].nunique()} gauges / {len(com)} records)", Method=lab, **m))

    T2 = pd.DataFrame(t2_rows)
    T2.to_csv(os.path.join(TAB_DIR, "v3_table2_all_tested_records.csv"), index=False, encoding="utf-8-sig")
    print(T2[["Scope", "Method", "n_total", "NSE_fold_med", "NSE_merged", "KGE_fold_med", "RMSE_fold_med", "bias_fold_med"]].round(3).to_string(index=False))

    # ---------------- Table 3: WSE 分层 + Top 1% 极端残差敏感性 ----------------
    print("\n[4/6] 生成 Table 3（WSE 分层 + 极端残差敏感性）...")
    t3_rows = []
    for col, lab in [("Qold", "v15 original"), ("Q_v3_raw", "v0.3.0 B3 raw"), ("Q_v3_final", "v0.3.0 B3+Q50 (Official)")]:
        for dom in ["below", "within", "above"]:
            sub = res_B[res_B["domain"] == dom]
            m, _ = calc_all_tested(sub, col, min_n=10)
            t3_rows.append(dict(Category=f"WSE {dom}", Method=lab, n_per_fold=m["n_per_fold"], n_total=m["n_total"],
                                NSE=m["NSE_fold_med"], KGE=m["KGE_fold_med"], RMSE=m["RMSE_fold_med"], bias=m["bias_fold_med"], top1_sse_share=np.nan))
        # Top 1% 极端残差敏感性
        shares, nses_trim, rmses_trim = [], [], []
        for f, gf in res_B.groupby("fold_id"):
            y, q = gf["Qobs"].values, gf[col].values
            e = np.abs(q - y)
            thr = np.quantile(e, 0.99)
            m_in = e <= thr
            sse = (q - y) ** 2
            shares.append(100.0 * sse[~m_in].sum() / sse.sum())
            nses_trim.append(1.0 - np.sum((q[m_in] - y[m_in]) ** 2) / np.sum((y[m_in] - y[m_in].mean()) ** 2))
            rmses_trim.append(np.sqrt(np.mean((q[m_in] - y[m_in]) ** 2)))
        t3_rows.append(dict(Category="Excl. top 1% |error|", Method=lab, n_per_fold=int(len(res_B) * 0.99 / 5), n_total=int(len(res_B) * 0.99),
                            NSE=float(np.median(nses_trim)), KGE=np.nan, RMSE=float(np.median(rmses_trim)), bias=np.nan,
                            top1_sse_share=float(np.median(shares))))
    T3 = pd.DataFrame(t3_rows)
    T3.to_csv(os.path.join(TAB_DIR, "v3_table3_wse_stratified_and_extremes.csv"), index=False, encoding="utf-8-sig")
    print(T3.round(3).to_string(index=False))

    # ---------------- Table 4 & S1: 逐站主表 + 按河型分组 + 样本量/距离敏感性 ----------------
    print("\n[5/6] 生成 Table 4 / 4b / S1（逐站指标、河型分组、样本量门槛与空间距离诊断）...")
    I_fin = calc_individual_gauges(res_B, "Q_v3_final", min_pairs=5)
    I_raw = calc_individual_gauges(res_B, "Q_v3_raw", min_pairs=5)
    I_old = calc_individual_gauges(res_B, "Qold", min_pairs=5)

    for df_i in (I_fin, I_raw, I_old):
        df_i["group_name"] = df_i["station_id"].map(grp_map)
        df_i["dist_km"] = df_i["station_id"].map(dist_map)
        df_i["station_lon"] = df_i["station_id"].map(lon_map)
        df_i["station_lat"] = df_i["station_id"].map(lat_map)
        df_i["sword_prior_width_m"] = df_i["station_id"].map(wid_map)
        df_i["station_name"] = df_i["station_id"].map(name_map)

    # 补充每个站是否满足严苛 5 折口径与 5 折中位 NSE
    f5_nse = {}
    for (sid, f), g in res_B.groupby(["station_id", "fold_id"]):
        y, q = g["Qobs"].values, g["Q_v3_final"].values
        k = np.isfinite(y) & np.isfinite(q) & (y > 0) & (q > 0)
        y, q = y[k], q[k]
        if len(y) >= 5 and y.max() > y.min():
            f5_nse.setdefault(sid, []).append(1.0 - np.sum((q - y) ** 2) / np.sum((y - y.mean()) ** 2))
    I_fin["n_valid_folds_ge5"] = I_fin["station_id"].map(lambda s: len(f5_nse.get(s, [])))
    I_fin["NSE_5fold_med"] = I_fin["station_id"].map(lambda s: float(np.median(f5_nse[s])) if len(f5_nse.get(s, [])) >= 5 else np.nan)
    I_fin.to_csv(os.path.join(TAB_DIR, "v3_tableS1_individual_gauge_metrics.csv"), index=False, encoding="utf-8-sig")

    def summarize_ind(df_i, scope, group_label):
        return dict(
            Scope=scope, Group=group_label, Stations=len(df_i),
            bias_med=df_i["bias"].median(),
            absbias_med=df_i["absbias"].median(),
            NRMSE_range=df_i["NRMSE_range"].median(),
            NRMSE_mean=df_i["NRMSE_mean"].median(),
            RMSE_med=df_i["RMSE"].median(),
            NSE_med=df_i["NSE"].median(),
            NSE_pos_n=int((df_i["NSE"] > 0).sum()),
            NSE_pos_pct=100.0 * (df_i["NSE"] > 0).mean(),
            KGE_med=df_i["KGE"].median(),
            r_med=df_i["r"].median(),
            alpha_med=df_i["alpha"].median(),
            beta_med=df_i["beta"].median(),
            pk_absrel=float(np.median(np.abs(df_i["pk_rel"]))),
            pk_under20=100.0 * (df_i["pk_rel"] < -0.2).mean(),
        )

    t4_rows = []
    for scope_lab, sub_i in [
        ("v15 original (n>=5)", I_old),
        ("v0.3.0 B3+Q50 (n>=5, all)", I_fin),
        ("v0.3.0 B3+Q50 (n>=10, primary display)", I_fin[I_fin["n"] >= 10]),
        ("v0.3.0 B3+Q50 (dist<=5km, n>=5)", I_fin[I_fin["dist_km"] <= 5.0]),
        ("v0.3.0 B3+Q50 (dist<=5km, n>=10)", I_fin[(I_fin["dist_km"] <= 5.0) & (I_fin["n"] >= 10)]),
    ]:
        t4_rows.append(summarize_ind(sub_i, scope_lab, "All gauges"))
        for gname in ["干流", "大支流", "中小支流", "未分类"]:
            sg = sub_i[sub_i["group_name"] == gname]
            if len(sg):
                t4_rows.append(summarize_ind(sg, scope_lab, gname))
    T4 = pd.DataFrame(t4_rows)
    T4.to_csv(os.path.join(TAB_DIR, "v3_table4_individual_gauges_by_group.csv"), index=False, encoding="utf-8-sig")
    print(T4[T4["Scope"].isin(["v0.3.0 B3+Q50 (n>=5, all)", "v0.3.0 B3+Q50 (n>=10, primary display)"])][
        ["Scope", "Group", "Stations", "absbias_med", "NRMSE_range", "NRMSE_mean", "NSE_med", "NSE_pos_pct", "KGE_med", "r_med", "alpha_med"]
    ].round(3).to_string(index=False))

    # 样本量与空间距离敏感性表 (Table 4b)
    t4b_rows = []
    for mn in [5, 10, 15, 20]:
        t4b_rows.append(summarize_ind(I_fin[I_fin["n"] >= mn], "All 422 gauges", f"n >= {mn}"))
    t4b_rows.append(summarize_ind(I_fin[I_fin["dist_km"] <= 2.0], "Spatial QC", "dist <= 2 km (n>=5)"))
    t4b_rows.append(summarize_ind(I_fin[I_fin["dist_km"] <= 5.0], "Spatial QC", "dist <= 5 km (n>=5)"))
    t4b_rows.append(summarize_ind(I_fin[I_fin["dist_km"] > 5.0], "Spatial QC", "dist > 5 km (n>=5)"))
    t4b_rows.append(summarize_ind(I_fin[I_fin["dist_km"] > 10.0], "Spatial QC", "dist > 10 km (n>=5)"))
    t4b_rows.append(summarize_ind(I_fin[(I_fin["dist_km"] <= 5.0) & (I_fin["n"] >= 15)], "Combined", "dist <= 5 km & n >= 15"))
    T4b = pd.DataFrame(t4b_rows)
    T4b.to_csv(os.path.join(TAB_DIR, "v3_table4b_sample_and_distance_sensitivity.csv"), index=False, encoding="utf-8-sig")

    # ---------------- Table 5: 产品共同样本分组对比 ----------------
    t5_rows = []
    for col, lab in [
        ("Q_v3_final", "Official v0.3.0 (B3+Q50)"),
        ("Qold", "v15 original"),
        ("sos_consensus_q", "Consensus"),
        ("sos_momma_q", "MOMMA"),
        ("sos_sic4dvar_q", "SIC4DVar"),
        ("sos_metroman_q", "MetroMan"),
    ]:
        I_p = calc_individual_gauges(com, col, min_pairs=5)
        I_p["group_name"] = I_p["station_id"].map(grp_map)
        t5_rows.append(summarize_ind(I_p, lab, "All common gauges (n>=5)"))
        for gname in ["干流", "大支流", "中小支流", "未分类"]:
            sg = I_p[I_p["group_name"] == gname]
            if len(sg) >= 3:
                t5_rows.append(summarize_ind(sg, lab, gname))
    T5 = pd.DataFrame(t5_rows)
    T5.to_csv(os.path.join(TAB_DIR, "v3_table5_products_individual_by_group.csv"), index=False, encoding="utf-8-sig")

    # ---------------- Table S2: 水位输入诊断（P0 待办重算：全 422 站 & 62 严格五折站） ----------------
    print("\n[6/6] 生成 Table S2（全 422 站水位输入诊断重算）...")
    wl_rows = []
    for col, lab in [
        ("Q_rating_gaugeZ", "In-situ gauge Z (isotonic rating, 5-fold)"),
        ("Q_rating_rawWSE", "Raw fused SWOT WSE (isotonic rating, 5-fold)"),
        ("Q_rating_Hkal", "Node-reconstructed SWOT H_kal (isotonic rating, 5-fold)"),
        ("Q_v3_final", "Official v0.3.0 Manning + Kalman (B3+Q50)"),
    ]:
        m_all, _ = calc_all_tested(res_B, col)
        I_wl = calc_individual_gauges(res_B, col, min_pairs=5)
        I_wl10 = I_wl[I_wl["n"] >= 10]
        I_wl62 = I_wl[I_wl["station_id"].isin(s_5f)]
        wl_rows.append(dict(
            Input_Model=lab,
            all_NSE=m_all["NSE_fold_med"], all_KGE=m_all["KGE_fold_med"], all_RMSE=m_all["RMSE_fold_med"],
            ind_n5_st=len(I_wl), ind_n5_NSE=I_wl["NSE"].median(), ind_n5_r=I_wl["r"].median(), ind_n5_absbias=I_wl["absbias"].median(),
            ind_n10_st=len(I_wl10), ind_n10_NSE=I_wl10["NSE"].median(), ind_n10_r=I_wl10["r"].median(),
            strict5f_st=len(I_wl62), strict5f_NSE=I_wl62["NSE"].median(), strict5f_r=I_wl62["r"].median(),
        ))
    TS2 = pd.DataFrame(wl_rows)
    TS2.to_csv(os.path.join(TAB_DIR, "v3_tableS2_water_level_input_diagnostic.csv"), index=False, encoding="utf-8-sig")
    print(TS2.round(3).to_string(index=False))

    # KGE 分项理论分解（验证若 α=1 或 r=1）
    kge_a1 = (1.0 - np.sqrt((I_fin["r"] - 1.0) ** 2 + (I_fin["beta"] - 1.0) ** 2)).median()
    kge_r1 = (1.0 - np.sqrt((I_fin["alpha"] - 1.0) ** 2 + (I_fin["beta"] - 1.0) ** 2)).median()
    print(f"\nKGE 分项诊断 (418站): r={I_fin['r'].median():.3f}, α={I_fin['alpha'].median():.3f}, β={I_fin['beta'].median():.3f} -> KGE={I_fin['KGE'].median():.3f}")
    print(f"  若 α=1: KGE={kge_a1:.3f}；若 r=1: KGE={kge_r1:.3f}")
    print(f"  n>=10 (284站): r={I_fin[I_fin['n']>=10]['r'].median():.3f}, α={I_fin[I_fin['n']>=10]['alpha'].median():.3f}, β={I_fin[I_fin['n']>=10]['beta'].median():.3f} -> KGE={I_fin[I_fin['n']>=10]['KGE'].median():.3f}")

    print(f"\nStep 3A 完成！所有正式论文表格已输出至 {TAB_DIR} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
