# -*- coding: utf-8 -*-
"""
v0.3.0 Step 1: 从最开始的 542 站完整原始融合数据出发
- 读取只读原始源：all_stations (542站) + station_node_records + station_overpasses_datum_adjusted
  + datum_shift + Find_N + river_role/sword_width
- 构建 6 种纯卫星（无地面Z/Q参与）WSE 聚合口径：
    1) wse_orig         : 原融合表 wse（跨节点直接取中位数）
    2) wse_detrend_pwse : 节点级扣减 SWORD p_wse 纵比降归算后聚合
    3) wse_node_fe      : 节点级 3.4 年实测同过境/全时段节点固定效应归算
    4) wse_dom_node     : 固定主导/最近单节点
    5) wse_sm_detrend   : SWOT 官方贝叶斯空间重构 wse_sm（扣 p_wse 归算）
    6) reach_wse        : SWOT 官方河段尺度 reach_wse
- 全面审计：完整 542 站漏斗、datum_shift 未应用 bug、空间匹配距离异常、坡度回填噪声
- 严格定量对比 6 种 WSE 与实测 gauge_Z、log(gauge_Q) 的相关性及 WSE-Z 残差 SD（按干流/大支流/中小支流分层）
- 保存干净的 542 站基础表至 data/derived/v3/，供 Step 2/3 完整建模直接复用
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
OUT_DIR = str(DERIVED_DIR)
EIV_ROOT = str(RAW_INPUT_DIR)
FUSED_OV = str(FUSED_OVERPASS_DIR)
FUSED_ND = str(FUSED_NODE_DIR)
DATUM_CSV = str(DATUM_SHIFT_CSV)
FIND_N_CSV = str(STATION_META_CSV)
CV_DIR = str(CV_PRIVATE_DIR)


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def pearson_r(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    xx, yy = x[m], y[m]
    if np.std(xx) <= 1e-12 or np.std(yy) <= 1e-12:
        return np.nan
    return float(np.corrcoef(xx, yy)[0, 1])


def spearman_r(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    rx = pd.Series(x[m]).rank().values
    ry = pd.Series(y[m]).rank().values
    if np.std(rx) <= 1e-12 or np.std(ry) <= 1e-12:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def robust_resid_sd(h, z):
    m = np.isfinite(h) & np.isfinite(z)
    if m.sum() < 5:
        return np.nan
    d = z[m] - h[m]
    d = d - np.median(d)
    return float(np.std(d, ddof=1))


def estimate_node_fe_offsets(nd_df, dom_node):
    """
    纯卫星、零地面信息：利用同一站点 3.4 年内同一过境（同 cycle/pass/utc_day）
    同时观测到的多 node 配对差值，估计每个 node 相对主导 node 的高程常偏移 offset_i = median(wse_i - wse_dom)。
    若某 node 与 dom_node 无同过境重叠，则回退到 p_wse 差值（或全局中位差）。
    """
    nodes = nd_df["node_id"].dropna().unique()
    offsets = {dom_node: 0.0}
    if len(nodes) <= 1:
        return offsets

    # 构建过境键：按 UTC 日 + pass_id（同一次过境的多个 node）
    piv = nd_df.pivot_table(
        index=["utc_day", "pass_id"], columns="node_id", values="wse", aggfunc="median"
    )
    pwse_med = nd_df.groupby("node_id")["p_wse"].median().to_dict()
    wse_med = nd_df.groupby("node_id")["wse"].median().to_dict()
    dom_pwse = pwse_med.get(dom_node, np.nan)
    dom_wse = wse_med.get(dom_node, np.nan)

    # 先直接与 dom_node 配对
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
            # 尝试通过已定偏移的中间节点传递（1跳）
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
                # 回退：优先 p_wse 差值，其次全时段中位差
                if np.isfinite(pwse_med.get(nid, np.nan)) and np.isfinite(dom_pwse):
                    offsets[nid] = float(pwse_med[nid] - dom_pwse)
                elif np.isfinite(wse_med.get(nid, np.nan)) and np.isfinite(dom_wse):
                    offsets[nid] = float(wse_med[nid] - dom_wse)
                else:
                    offsets[nid] = 0.0
    else:
        for nid in nodes:
            offsets[nid] = 0.0
    return offsets


def main():
    t0 = time.time()
    print("=" * 72)
    print("v0.3.0 Step 1: 542 站全量原始数据重建 + 完整漏斗与信号审计")
    print("=" * 72)

    # 1. 加载名册与元数据
    roster = pd.read_csv(os.path.join(EIV_ROOT, "selection", "all_stations.csv"), dtype={"station_id": str})
    sids = roster["station_id"].astype(str).tolist()
    print(f"名册站数: {len(sids)} (verification_eligible={roster['verification_eligible'].sum()})")

    # datum_shift 审计
    dshift = pd.read_csv(DATUM_CSV, dtype={"station_id": str})
    dshift_542 = dshift[dshift["station_id"].isin(sids)].copy()
    print("\n--- [审计 1] datum_shift.csv 在 542 站中的状态分布 ---")
    print(dshift_542["status"].value_counts(dropna=False).to_string())
    bug_df = dshift_542[(dshift_542["status"] != "applied") & np.isfinite(pd.to_numeric(dshift_542["shift_m"], errors="coerce"))]
    print(f"!!! v2_run.py Bug 受影响站数（status != applied 但 shift_m 非空）: {len(bug_df)} 站")
    if len(bug_df):
        sh_abs = pd.to_numeric(bug_df["shift_m"], errors="coerce").abs()
        print(f"    这些站被错误平移的 |shift_m|: 中位 {sh_abs.median():.3f} m, q75 {sh_abs.quantile(0.75):.3f} m, max {sh_abs.max():.3f} m")
    dshift_map = {}
    for r in dshift_542.itertuples():
        applied = (str(r.status).strip() == "applied")
        val = float(r.shift_m) if (applied and pd.notna(r.shift_m) and np.isfinite(float(r.shift_m))) else 0.0
        dshift_map[str(r.station_id)] = (val, applied, str(r.status))

    # Find_N & 河型分组
    find_n = pd.read_csv(FIND_N_CSV, dtype={"ID": str})
    find_n["ID"] = find_n["ID"].astype(str).str.strip()
    n_river_map = dict(zip(find_n["ID"], pd.to_numeric(find_n["N_River"], errors="coerce")))

    role_df = pd.read_csv(os.path.join(EIV_ROOT, "inputs", "frozen_mainstem_classification.csv"), dtype={"station_id": str})
    wid_df = pd.read_csv(os.path.join(EIV_ROOT, "inputs", "frozen_station_sword_width.csv"), dtype={"station_id": str})
    meta = roster[["station_id", "station_name", "QC_retained_n", "verification_eligible"]].merge(
        role_df[["station_id", "river_role", "mapping_distance_km", "basin_family", "unknown_reason"]],
        on="station_id", how="left"
    ).merge(
        wid_df[["station_id", "sword_prior_width_m", "width_bin"]],
        on="station_id", how="left"
    )
    meta["sword_prior_width_m"] = pd.to_numeric(meta["sword_prior_width_m"], errors="coerce")
    meta["mapping_distance_km"] = pd.to_numeric(meta["mapping_distance_km"], errors="coerce")
    meta["N_River"] = meta["station_id"].map(n_river_map)
    meta["group_name"] = np.where(
        meta["river_role"] == "mainstem", "干流",
        np.where(
            (meta["river_role"] == "tributary") & (meta["sword_prior_width_m"].fillna(1e9) < 200), "中小支流",
            np.where(meta["river_role"] == "tributary", "大支流", "未分类")
        )
    )

    # 2. 逐站读取 overpass 与 node 原始记录（542 站全量）
    ov_use = [
        "swot_date", "time_utc", "cycle_id", "pass_id", "reach_id_x", "node_id",
        "lat", "lon", "station_lat", "station_lon",
        "wse", "wse_u", "wse_r_u", "wse_sm", "wse_sm_u", "wse_sm_q",
        "width", "width_u", "p_wse", "p_width", "p_dist_out",
        "dark_frac", "n_good_pix", "ice_clim_f", "ice_dyn_f", "xtrk_dist", "node_q", "xovr_cal_q",
        "reach_wse", "reach_wse_u", "reach_width", "reach_width_u",
        "reach_slope", "reach_slope_u", "reach_slope2", "reach_slope_strict",
        "reach_slope_fallback_used", "reach_slope_match_delta_seconds",
        "reach_d_x_area", "reach_d_x_area_u", "reach_p_width", "reach_p_maf",
        "reach_obs_frac_n", "reach_reach_q", "reach_dark_frac",
        "node_record_count", "unique_node_count",
        "gauge_Z", "gauge_Q", "gauge_match_delta_days",
        "wse_datum_shift_m", "wse_datum_adjusted", "wse_datum_shift_applied"
    ]
    nd_use = [
        "time_utc", "cycle_id", "pass_id", "reach_id_x", "node_id",
        "lat", "lon", "station_lat", "station_lon",
        "wse", "wse_u", "wse_sm", "wse_sm_u", "wse_sm_q",
        "width", "width_u", "p_wse", "p_width", "p_dist_out",
        "dark_frac", "n_good_pix", "ice_clim_f", "ice_dyn_f", "xtrk_dist", "node_q"
    ]

    all_ov_rows = []
    st_audit_rows = []

    n_ov_files = 0
    n_nd_files = 0
    total_raw_ov = 0
    total_raw_nd = 0

    for idx_s, sid in enumerate(sids):
        p_ov = os.path.join(FUSED_OV, f"{sid}.csv")
        p_nd = os.path.join(FUSED_ND, f"{sid}.csv")
        if not os.path.exists(p_ov):
            continue
        n_ov_files += 1

        # 读取 overpass 表（仅存在的列）
        hdr = pd.read_csv(p_ov, nrows=0).columns.tolist()
        cols_ov = [c for c in ov_use if c in hdr]
        df_ov = pd.read_csv(p_ov, usecols=cols_ov, low_memory=False)
        total_raw_ov += len(df_ov)
        if len(df_ov) == 0:
            continue

        df_ov["station_id"] = sid
        df_ov["t"] = pd.to_datetime(df_ov["time_utc"], utc=True, errors="coerce")
        df_ov["utc_day"] = df_ov["t"].dt.floor("D")
        for c in cols_ov:
            if c not in ("swot_date", "time_utc", "wse_datum_shift_applied", "reach_slope_fallback_used"):
                df_ov[c] = pd.to_numeric(df_ov[c], errors="coerce")

        # 布尔列标准化
        if "reach_slope_fallback_used" in df_ov.columns:
            df_ov["slope_fb"] = df_ov["reach_slope_fallback_used"].astype(str).str.lower().isin(["true", "1", "1.0"])
        else:
            df_ov["slope_fb"] = False
        if "wse_datum_shift_applied" in df_ov.columns:
            df_ov["datum_applied"] = df_ov["wse_datum_shift_applied"].astype(str).str.lower().isin(["true", "1", "1.0"])
        else:
            df_ov["datum_applied"] = False

        # 计算该站 node 到站距离
        if {"lat", "lon", "station_lat", "station_lon"}.issubset(df_ov.columns):
            df_ov["dist_m"] = haversine_m(df_ov["lat"].values, df_ov["lon"].values,
                                          df_ov["station_lat"].values, df_ov["station_lon"].values)
        else:
            df_ov["dist_m"] = np.nan

        # 读取 node 级记录并构建干净的纵比降归算 / 节点固定效应 / 主导节点 / 空间平滑 WSE
        has_nd = os.path.exists(p_nd)
        n_nodes_raw = 0
        dom_node = np.nan
        med_node_dist_km = np.nan
        ice_any_map = {}

        if has_nd:
            n_nd_files += 1
            hdr_nd = pd.read_csv(p_nd, nrows=0).columns.tolist()
            cols_nd = [c for c in nd_use if c in hdr_nd]
            nd = pd.read_csv(p_nd, usecols=cols_nd, low_memory=False)
            total_raw_nd += len(nd)
            nd["t"] = pd.to_datetime(nd["time_utc"], utc=True, errors="coerce")
            nd["utc_day"] = nd["t"].dt.floor("D")
            for c in cols_nd:
                if c != "time_utc":
                    nd[c] = pd.to_numeric(nd[c], errors="coerce")
            nd["dist_m"] = haversine_m(nd["lat"].values, nd["lon"].values,
                                       nd["station_lat"].values, nd["station_lon"].values)
            nd = nd.dropna(subset=["utc_day", "pass_id", "wse"])

            # 原生节点级冰风险标记（任一贡献节点 ice_clim_f>=1 或 ice_dyn_f>=1 即标冰）
            nd["is_ice"] = (nd["ice_clim_f"].fillna(0) >= 1) | (nd["ice_dyn_f"].fillna(0) >= 1)
            ice_any = nd.groupby(["utc_day", "pass_id"])["is_ice"].any()
            ice_any_map = ice_any.to_dict()

            # 节点级基础卫星 QC（纯卫星）
            nd_qc = nd[
                (nd["width"] > 2) & (nd["width"] < 10000) &
                (~nd["is_ice"]) &
                (nd["dark_frac"].fillna(0) <= 0.5) &
                (nd["n_good_pix"].fillna(5) >= 2) &
                (nd["xtrk_dist"].abs().fillna(0) <= 60000) &
                (nd["wse_u"].fillna(0) <= 1.0)
            ].copy()
            if len(nd_qc) < 5:
                nd_qc = nd[~nd["is_ice"]].copy()

            n_nodes_raw = int(nd_qc["node_id"].nunique()) if len(nd_qc) else 0
            if len(nd_qc) > 0:
                # 选主导节点：在观测次数 >= 50% 最大次数的节点中选离站最近的
                ncnt = nd_qc.groupby("node_id").agg(n=("wse", "size"), dmed=("dist_m", "median"))
                cand = ncnt[ncnt["n"] >= max(3, 0.5 * ncnt["n"].max())]
                dom_node = cand["dmed"].idxmin() if len(cand) else ncnt["n"].idxmax()
                med_node_dist_km = float(ncnt.loc[dom_node, "dmed"]) / 1000.0
                dom_pwse = float(nd_qc.loc[nd_qc["node_id"] == dom_node, "p_wse"].median())
                if not np.isfinite(dom_pwse):
                    dom_pwse = float(nd_qc["p_wse"].median())

                # 节点固定效应偏移（纯卫星）
                fe_map = estimate_node_fe_offsets(nd_qc, dom_node)
                nd_qc["fe_off"] = nd_qc["node_id"].map(fe_map).fillna(0.0)
                nd_qc["wse_fe"] = nd_qc["wse"] - nd_qc["fe_off"]

                # SWORD p_wse 纵比降归算
                nd_qc["wse_pwse"] = nd_qc["wse"] - nd_qc["p_wse"] + dom_pwse
                nd_qc["wse_sm_pwse"] = nd_qc["wse_sm"] - nd_qc["p_wse"] + dom_pwse

                # 按 (utc_day, pass_id) 聚合（加权或中位数）
                # 1) 逆方差加权 (1 / max(wse_u, 0.05)^2) 用于 wse_fe，同时保留中位数
                nd_qc["wt_wse"] = 1.0 / np.maximum(nd_qc["wse_u"].fillna(0.25), 0.05) ** 2
                nd_qc["wt_wse_fe"] = nd_qc["wt_wse"] * nd_qc["wse_fe"]

                agg_nd = nd_qc.groupby(["utc_day", "pass_id"]).agg(
                    wse_detrend_pwse=("wse_pwse", "median"),
                    wse_node_fe=("wse_fe", "median"),
                    wt_sum=("wt_wse", "sum"),
                    wt_fe_sum=("wt_wse_fe", "sum"),
                    wse_sm_detrend=("wse_sm_pwse", "median"),
                    width_nd_med=("width", "median"),
                    n_nd_qc=("node_id", "nunique"),
                    nd_dist_min=("dist_m", "min"),
                ).reset_index()
                agg_nd["wse_node_fe_ivw"] = agg_nd["wt_fe_sum"] / np.maximum(agg_nd["wt_sum"], 1e-12)
                agg_nd = agg_nd.drop(columns=["wt_sum", "wt_fe_sum"])

                # 主导单节点
                dom_agg = nd_qc[nd_qc["node_id"] == dom_node].groupby(["utc_day", "pass_id"]).agg(
                    wse_dom_node=("wse", "median"),
                    wse_sm_dom=("wse_sm", "median"),
                    width_dom_node=("width", "median"),
                ).reset_index()

                df_ov = df_ov.merge(agg_nd, on=["utc_day", "pass_id"], how="left")
                df_ov = df_ov.merge(dom_agg, on=["utc_day", "pass_id"], how="left")
            else:
                for c in ["wse_detrend_pwse", "wse_node_fe", "wse_node_fe_ivw", "wse_sm_detrend",
                          "width_nd_med", "n_nd_qc", "nd_dist_min", "wse_dom_node", "wse_sm_dom", "width_dom_node"]:
                    df_ov[c] = np.nan
        else:
            for c in ["wse_detrend_pwse", "wse_node_fe", "wse_node_fe_ivw", "wse_sm_detrend",
                      "width_nd_med", "n_nd_qc", "nd_dist_min", "wse_dom_node", "wse_sm_dom", "width_dom_node"]:
                df_ov[c] = np.nan

        # 标记节点原生冰风险
        df_ov["node_ice_any"] = [
            bool(ice_any_map.get((d, p), False))
            for d, p in zip(df_ov["utc_day"], df_ov["pass_id"])
        ]
        # 综合冰标记（原生节点 OR 过境表）
        df_ov["ice_flag"] = (
            df_ov["node_ice_any"] |
            (df_ov["ice_clim_f"].fillna(0) >= 1) |
            (df_ov["ice_dyn_f"].fillna(0) >= 1)
        )

        # 站级稳健严格正坡度（纯卫星：仅用 reach_slope_strict > 0 按 1/slope_u^2 加权中位/均值）
        if "reach_slope_strict" in df_ov.columns:
            s_strict = df_ov.loc[
                (~df_ov["ice_flag"]) & np.isfinite(df_ov["reach_slope_strict"]) & (df_ov["reach_slope_strict"] > 1e-7),
                ["reach_slope_strict", "reach_slope_u"]
            ]
            if len(s_strict) >= 3:
                s_stat = float(np.median(s_strict["reach_slope_strict"].values))
            else:
                s_pos = df_ov.loc[np.isfinite(df_ov["reach_slope"]) & (df_ov["reach_slope"] > 1e-7), "reach_slope"]
                s_stat = float(np.median(s_pos.values)) if len(s_pos) else np.nan
        else:
            s_pos = df_ov.loc[np.isfinite(df_ov["reach_slope"]) & (df_ov["reach_slope"] > 1e-7), "reach_slope"]
            s_stat = float(np.median(s_pos.values)) if len(s_pos) else np.nan
        df_ov["slope_station_med"] = s_stat

        # 站级审计指标（在无冰 + 有效 Q/Z 配对记录上）
        valid_zq = df_ov[(~df_ov["ice_flag"]) & np.isfinite(df_ov["gauge_Q"]) & (df_ov["gauge_Q"] > 0)].copy()
        lq = np.log(valid_zq["gauge_Q"].values) if len(valid_zq) else np.array([])
        gz = valid_zq["gauge_Z"].values if ("gauge_Z" in valid_zq.columns and len(valid_zq)) else np.array([])

        st_row = dict(
            station_id=sid,
            n_ov_total=len(df_ov),
            n_ov_icefree=int((~df_ov["ice_flag"]).sum()),
            n_q_pos_all=int((np.isfinite(df_ov["gauge_Q"]) & (df_ov["gauge_Q"] > 0)).sum()),
            n_q_pos_icefree=len(valid_zq),
            n_z_valid_icefree=int(np.isfinite(gz).sum()) if len(gz) else 0,
            n_nodes_qc=n_nodes_raw,
            dom_node_dist_km=med_node_dist_km,
            ov_dist_med_km=float(np.nanmedian(df_ov["dist_m"])) / 1000.0 if df_ov["dist_m"].notna().any() else np.nan,
            frac_slope_fb=float(valid_zq["slope_fb"].mean()) if len(valid_zq) else np.nan,
            frac_slope_strict_neg=float((valid_zq["reach_slope_strict"] <= 0).mean()) if ("reach_slope_strict" in valid_zq.columns and len(valid_zq)) else np.nan,
            slope_station_med=s_stat,
            datum_status=dshift_map.get(sid, (0.0, False, "missing"))[2],
            datum_applied=dshift_map.get(sid, (0.0, False, "missing"))[1],
            Q_med=float(np.median(valid_zq["gauge_Q"])) if len(valid_zq) else np.nan,
            Q_cv=float(np.std(valid_zq["gauge_Q"]) / np.mean(valid_zq["gauge_Q"])) if len(valid_zq) >= 5 else np.nan,
            r_Z_logQ=pearson_r(gz, lq) if len(valid_zq) else np.nan,
            rho_Z_logQ=spearman_r(gz, lq) if len(valid_zq) else np.nan,
        )

        # 对比 6 种 WSE 口径
        wse_cols = [
            ("orig", "wse"),
            ("detrend_pwse", "wse_detrend_pwse"),
            ("node_fe", "wse_node_fe"),
            ("node_fe_ivw", "wse_node_fe_ivw"),
            ("dom_node", "wse_dom_node"),
            ("wse_sm", "wse_sm_detrend"),
            ("reach_wse", "reach_wse"),
        ]
        for tag, col in wse_cols:
            if col in valid_zq.columns and len(valid_zq):
                h = valid_zq[col].values.astype(float)
                st_row[f"n_{tag}"] = int(np.isfinite(h).sum())
                st_row[f"r_logQ_{tag}"] = pearson_r(h, lq)
                st_row[f"rho_logQ_{tag}"] = spearman_r(h, lq)
                st_row[f"r_Z_{tag}"] = pearson_r(h, gz)
                st_row[f"sd_Z_{tag}"] = robust_resid_sd(h, gz)
            else:
                st_row[f"n_{tag}"] = 0
                st_row[f"r_logQ_{tag}"] = np.nan
                st_row[f"rho_logQ_{tag}"] = np.nan
                st_row[f"r_Z_{tag}"] = np.nan
                st_row[f"sd_Z_{tag}"] = np.nan

        st_audit_rows.append(st_row)

        # 精简列保存全量长序列（供 Step 2/3 使用）
        keep_cols = [
            "station_id", "t", "utc_day", "cycle_id", "pass_id", "reach_id_x", "node_id",
            "wse", "wse_datum_adjusted", "wse_u", "wse_sm", "wse_sm_u",
            "wse_detrend_pwse", "wse_node_fe", "wse_node_fe_ivw", "wse_dom_node",
            "wse_sm_detrend", "wse_sm_dom", "reach_wse", "reach_wse_u",
            "width", "width_u", "width_nd_med", "width_dom_node", "reach_width", "reach_width_u",
            "reach_d_x_area", "reach_d_x_area_u",
            "reach_slope", "reach_slope_u", "reach_slope_strict", "slope_fb", "slope_station_med",
            "p_wse", "p_width", "p_dist_out", "reach_p_width", "reach_p_maf",
            "dark_frac", "n_good_pix", "xtrk_dist", "node_q", "xovr_cal_q",
            "reach_obs_frac_n", "reach_reach_q", "n_nd_qc", "dist_m", "nd_dist_min",
            "ice_flag", "gauge_Z", "gauge_Q", "datum_applied"
        ]
        keep_cols = [c for c in keep_cols if c in df_ov.columns]
        all_ov_rows.append(df_ov[keep_cols])

        if (idx_s + 1) % 100 == 0 or (idx_s + 1) == len(sids):
            print(f"  已处理 {idx_s+1}/{len(sids)} 站 ({time.time()-t0:.1f}s)")

    ov_all = pd.concat(all_ov_rows, ignore_index=True)
    st_df = pd.DataFrame(st_audit_rows).merge(meta, on="station_id", how="left")

    # 保存核心派生表
    ov_path = os.path.join(OUT_DIR, "v3_542_long_overpasses.pkl")
    st_path = os.path.join(OUT_DIR, "v3_542_station_audit.csv")
    ov_all.to_pickle(ov_path)
    st_df.to_csv(st_path, index=False, encoding="utf-8-sig")

    # ---------------- 汇总打印 ----------------
    print("\n" + "=" * 72)
    print(f"数据加载汇总：overpass 文件 {n_ov_files}/542（{total_raw_ov:,} 行），node 文件 {n_nd_files}/542（{total_raw_nd:,} 行）")
    print(f"无冰长序列过境数: {(~ov_all['ice_flag']).sum():,} / {len(ov_all):,} ({100*(~ov_all['ice_flag']).mean():.1f}%)")
    print(f"有实测 Q>0 且无冰记录: {st_df['n_q_pos_icefree'].sum():,} 条 / {(st_df['n_q_pos_icefree']>0).sum()} 站")
    print(f"  其中 Q>0 无冰 >=5 条: {(st_df['n_q_pos_icefree']>=5).sum()} 站；>=7 条: {(st_df['n_q_pos_icefree']>=7).sum()} 站；>=10 条: {(st_df['n_q_pos_icefree']>=10).sum()} 站")

    print("\n--- [审计 2] 空间匹配距离异常（542 站） ---")
    dist_km = st_df["dom_node_dist_km"].fillna(st_df["ov_dist_med_km"])
    for thr in [1, 2, 5, 10, 50]:
        sub = st_df[dist_km > thr]
        r_sub = sub["r_logQ_orig"].median() if len(sub) else np.nan
        print(f"  距离 > {thr:2d} km: {len(sub):3d} 站 ({100*len(sub)/len(st_df):4.1f}%) | 原 wse vs logQ 中位 r = {r_sub:+.3f}")
    sub_ok = st_df[dist_km <= 2]
    print(f"  距离 <=  2 km: {len(sub_ok):3d} 站 ({100*len(sub_ok)/len(st_df):4.1f}%) | 原 wse vs logQ 中位 r = {sub_ok['r_logQ_orig'].median():+.3f}")

    print("\n--- [审计 3] 坡度回填（fallback）与负严格坡度比例（542 站无冰 Q>0 记录） ---")
    q_if = ov_all[(~ov_all["ice_flag"]) & np.isfinite(ov_all["gauge_Q"]) & (ov_all["gauge_Q"] > 0)]
    print(f"  使用非同过境坡度回填 (slope_fb=True) 的记录: {int(q_if['slope_fb'].sum()):,} / {len(q_if):,} ({100*q_if['slope_fb'].mean():.1f}%)")
    if "reach_slope_strict" in q_if.columns:
        neg_s = (q_if["reach_slope_strict"] <= 0) | (~np.isfinite(q_if["reach_slope_strict"]))
        print(f"  严格同过境坡度无效/为负 (reach_slope_strict<=0/NaN): {int(neg_s.sum()):,} / {len(q_if):,} ({100*neg_s.mean():.1f}%)")
    # 统计站内 reach_slope 的变异系数
    scv = q_if[q_if["reach_slope"] > 0].groupby("station_id")["reach_slope"].agg(
        lambda s: float(np.std(s) / np.mean(s)) if len(s) >= 5 else np.nan
    ).dropna()
    print(f"  站内瞬时 reach_slope CV: 中位 {scv.median():.3f}, q75 {scv.quantile(0.75):.3f}, q90 {scv.quantile(0.90):.3f}")

    print("\n--- [审计 4] 6 种纯卫星 WSE 口径 vs 实测 gauge_Z / log(gauge_Q)（542 站全量） ---")
    print(f"  [参考上限] 地面实测水位 gauge_Z vs log(Q): 站数 {st_df['r_Z_logQ'].notna().sum()}, 中位 Pearson r = {st_df['r_Z_logQ'].median():.3f}, Spearman rho = {st_df['rho_Z_logQ'].median():.3f}")

    comp_rows = []
    tags = [
        ("orig", "1. 原融合 wse（基线）"),
        ("detrend_pwse", "2. 节点扣 p_wse 纵比降归算"),
        ("node_fe", "3. 节点 3.4年实测固定效应(中位)"),
        ("node_fe_ivw", "4. 节点固定效应 + 逆方差加权"),
        ("dom_node", "5. 固定主导单节点"),
        ("wse_sm", "6. 官方贝叶斯 wse_sm(扣p_wse)"),
        ("reach_wse", "7. 官方河段 reach_wse"),
    ]
    print("\n[全站口径（各方法有效站，n>=5）]")
    print(f"{'WSE 口径':<30s} {'站数':>5s} {'r(H,Z)':>8s} {'SD(Z-H)m':>9s} {'r(H,lnQ)':>9s} {'ρ(H,lnQ)':>9s} {'配对Δr(vs原)':>12s} {'配对ΔSD(m)':>11s}")
    for tag, lab in tags:
        rZ = st_df[f"r_Z_{tag}"]
        sdZ = st_df[f"sd_Z_{tag}"]
        rQ = st_df[f"r_logQ_{tag}"]
        rhoQ = st_df[f"rho_logQ_{tag}"]
        drQ = (rQ - st_df["r_logQ_orig"]).dropna()
        dSD = (sdZ - st_df["sd_Z_orig"]).dropna()
        print(f"{lab:<30s} {int(rQ.notna().sum()):5d} {rZ.median():8.3f} {sdZ.median():9.3f} {rQ.median():9.3f} {rhoQ.median():9.3f} {drQ.median():+12.4f} {dSD.median():+11.4f}")
        comp_rows.append(dict(
            scope="all_542", wse_method=tag, label=lab,
            n_stations=int(rQ.notna().sum()),
            r_Z_med=rZ.median(), sd_Z_med=sdZ.median(),
            r_logQ_med=rQ.median(), rho_logQ_med=rhoQ.median(),
            paired_dr_logQ=drQ.median(), paired_dSD_Z=dSD.median(),
            pct_r_improved=100.0 * (drQ > 1e-6).mean() if len(drQ) else np.nan,
            pct_sd_improved=100.0 * (dSD < -1e-6).mean() if len(dSD) else np.nan,
        ))

    # 重点看多节点站（n_nodes_qc >= 2）与 距离 <= 2km 站的差异
    multi = st_df[st_df["n_nodes_qc"] >= 2]
    print(f"\n[多节点站子集（n_nodes_qc>=2, {len(multi)} 站）]")
    for tag, lab in tags:
        rZ = multi[f"r_Z_{tag}"]
        sdZ = multi[f"sd_Z_{tag}"]
        rQ = multi[f"r_logQ_{tag}"]
        drQ = (rQ - multi["r_logQ_orig"]).dropna()
        dSD = (sdZ - multi["sd_Z_orig"]).dropna()
        print(f"{lab:<30s} {int(rQ.notna().sum()):5d} {rZ.median():8.3f} {sdZ.median():9.3f} {rQ.median():9.3f} {'':9s} {drQ.median():+12.4f} {dSD.median():+11.4f}")

    # 按河型分组（干流 / 大支流 / 中小支流 / 未分类）
    print("\n[按河型分组：r(H, lnQ) 中位数对比]")
    grp_cols = ["orig", "detrend_pwse", "node_fe", "node_fe_ivw", "dom_node", "wse_sm", "reach_wse"]
    g_rows = []
    for gname, g in st_df.groupby("group_name"):
        row = dict(group=gname, n_st=len(g), r_gaugeZ=g["r_Z_logQ"].median())
        for c in grp_cols:
            row[c] = g[f"r_logQ_{c}"].median()
        g_rows.append(row)
    gdf = pd.DataFrame(g_rows)
    print(gdf.round(3).to_string(index=False))

    # 单独检查：v15 验证 422 站子集（对照 v0.2.0 口径）
    v15_sa = pd.read_csv(os.path.join(CV_DIR, "split_assignments_RESTRICTED.csv"), dtype={"station_id": str}, usecols=["station_id"])
    s422 = set(v15_sa["station_id"].unique())
    st422 = st_df[st_df["station_id"].isin(s422)]
    print(f"\n[422 验证站子集 ({len(st422)} 站)：距离 >10 km 有 {(st422['dom_node_dist_km'].fillna(st422['ov_dist_med_km'])>10).sum()} 站，>2 km 有 {(st422['dom_node_dist_km'].fillna(st422['ov_dist_med_km'])>2).sum()} 站]")
    for tag, lab in tags:
        rZ = st422[f"r_Z_{tag}"]
        sdZ = st422[f"sd_Z_{tag}"]
        rQ = st422[f"r_logQ_{tag}"]
        print(f"  {lab:<30s} n={int(rQ.notna().sum()):3d} | r(H,Z)={rZ.median():.3f} | SD(Z-H)={sdZ.median():.3f} m | r(H,lnQ)={rQ.median():.3f}")

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(os.path.join(OUT_DIR, "v3_step1_wse_signal_comparison.csv"), index=False, encoding="utf-8-sig")
    gdf.to_csv(os.path.join(OUT_DIR, "v3_step1_wse_by_group.csv"), index=False, encoding="utf-8-sig")
    print(f"\n已保存:\n  {ov_path}\n  {st_path}\n  {os.path.join(OUT_DIR, 'v3_step1_wse_signal_comparison.csv')}")
    print(f"总耗时: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
