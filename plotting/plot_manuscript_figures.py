# -*- coding: utf-8 -*-
"""
C-SWOT-RESEARCH — Official v0.3.0 Publication-Quality Figures (300 DPI)
生成全部论文图件（Figures 1-6 + Figure S1）至 figures/v3/：
  - Publication formatting checklist:
    * 彻底去除 RMSEp/RMSEg/NSEp/NSEg 下标与 pooled 术语
    * 图 6 彻底重构：主指标 |bias| / NRMSE_range 分组 + 样本量单调提升曲线 + 空间分布图区分 n>=10 与 n<10（浅灰）+ 典型过程线
"""
import os
import sys
import struct
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm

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
BASIN_SHP = str(BASIN_SHP_PATH)


def load_shp_polygons(shp_path):
    """纯 Python 解析 ESRI Polygon Shapefile（WGS84），返回所有环的 (N, 2) 顶点数组列表。"""
    rings = []
    with open(shp_path, "rb") as f:
        f.seek(100)
        while True:
            rh = f.read(8)
            if len(rh) < 8:
                break
            _, rlen = struct.unpack(">ii", rh)
            rec = f.read(rlen * 2)
            stype = struct.unpack("<i", rec[0:4])[0]
            if stype not in (5, 15, 25):  # Polygon / PolygonZ / PolygonM
                continue
            num_parts, num_pts = struct.unpack("<ii", rec[36:44])
            parts = list(struct.unpack(f"<{num_parts}i", rec[44:44 + 4 * num_parts]))
            pts_off = 44 + 4 * num_parts
            pts = np.frombuffer(rec[pts_off:pts_off + 16 * num_pts], dtype="<f8").reshape(num_pts, 2)
            parts.append(num_pts)
            for i in range(num_parts):
                seg = pts[parts[i]:parts[i + 1]]
                if len(seg) >= 3:
                    rings.append(seg)
    return rings


_BASIN_RINGS = None


def get_basin_rings():
    global _BASIN_RINGS
    if _BASIN_RINGS is None and os.path.exists(BASIN_SHP):
        _BASIN_RINGS = load_shp_polygons(BASIN_SHP)
    return _BASIN_RINGS or []


def draw_china_basemap_and_scs_inset(ax, scatter_fn=None, inset_bounds=(0.79, 0.025, 0.195, 0.31)):
    """
    在主图 ax 绘制 BasinSHP (Class2_hydrounits.shp) 中国二级流域底图，
    并在右下角添加规范的南海诸岛小框（含 BasinSHP 南海/海南/台湾多边形与九段线参考示意）。
    scatter_fn(target_ax, is_inset=True/False) 用于在主图和小框同步绘制站点点位。
    """
    rings = get_basin_rings()
    if rings:
        pc = PolyCollection(rings, facecolors="#f2f4f7", edgecolors="#9aa5b1", linewidths=0.45, zorder=1)
        ax.add_collection(pc)

    if scatter_fn is not None:
        scatter_fn(ax, False)

    ax.set_xlim(72.5, 137.8)
    ax.set_ylim(17.2, 54.8)
    ax.set_aspect(1.18, adjustable="box")

    # 右下角南海诸岛小框（位于 124°E 以东，不遮挡台湾与华南站点）
    ax_in = ax.inset_axes(list(inset_bounds))
    ax_in.set_facecolor("#eef6fb")
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#333333")
        sp.set_linewidth(0.85)
    if rings:
        pc_in = PolyCollection(rings, facecolors="#f2f4f7", edgecolors="#7f8c8d", linewidths=0.45, zorder=1)
        ax_in.add_collection(pc_in)

    # 九段线/十段线参考示意线（南海小框地理示意）
    dashes = [
        ([121.8, 122.4], [24.2, 22.8]),
        ([121.0, 119.8], [21.3, 19.6]),
        ([119.2, 118.8], [18.2, 16.5]),
        ([118.4, 117.7], [14.8, 13.0]),
        ([116.8, 115.6], [11.2, 9.6]),
        ([114.6, 113.1], [7.8, 6.2]),
        ([111.8, 110.2], [4.6, 4.3]),
        ([109.1, 108.6], [5.8, 7.6]),
        ([108.5, 108.9], [10.0, 12.0]),
        ([109.2, 108.8], [14.2, 16.2]),
    ]
    for xs, ys in dashes:
        ax_in.plot(xs, ys, color="#555555", lw=0.85, solid_capstyle="round", zorder=2)

    if scatter_fn is not None:
        scatter_fn(ax_in, True)

    ax_in.set_xlim(105.0, 123.5)
    ax_in.set_ylim(1.4, 24.6)
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.text(0.50, 0.02, "South China Sea", transform=ax_in.transAxes,
               ha="center", va="bottom", fontsize=6.0, color="#333333", style="italic")
    return ax_in

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

REPO = str(REPO_ROOT)
V3_DIR = str(DERIVED_DIR)
TAB_DIR = str(METRICS_DIR)
FIG_DIR = str(FIGURES_DIR)
os.makedirs(FIG_DIR, exist_ok=True)

GRP_EN = {
    "干流": "Mainstem",
    "大支流": "Large trib.",
    "中小支流": "Small-medium",
    "未分类": "Unclassified",
}
GRP_ORDER = ["Mainstem", "Large trib.", "Small-medium", "Unclassified"]
GRP_COLORS = {
    "Mainstem": "#1f6aa5",
    "Large trib.": "#2e8b57",
    "Small-medium": "#d97724",
    "Unclassified": "#7f8c8d",
}


def make_fig1_workflow():
    """
    Water Resources Research (AGU) 经典水文学概念与流程图风格：
    - 纯白底、无彩色大卡片/无深色标题横幅/无总标题（标题归入图注）
    - 极简文字（纯图解+数学符号），左中右三栏以细虚线分隔，视觉流清晰
    - (a) 纯卫星重构  ->  (b) 改进曼宁断面机理（固定 n0=0.035，率定 κ_c, d_eff）  ->  (c) 时间平滑与分层验证
    """
    fig = plt.figure(figsize=(12.8, 5.40), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.40)
    ax.set_facecolor("white")
    ax.axis("off")

    # 极简顶部分支图例（居中置顶，与下方子图标题留足白边）
    ax.add_patch(patches.Rectangle((4.12, 5.13), 0.24, 0.11, facecolor="#2b6cb0", edgecolor="none"))
    ax.text(4.44, 5.185, "Satellite-only (zero ground data)", ha="left", va="center", fontsize=7.6, color="#374151")
    ax.add_patch(patches.Rectangle((6.88, 5.13), 0.24, 0.11, facecolor="#c05621", edgecolor="none"))
    ax.text(7.20, 5.185, "Sparse gauge (training folds only)", ha="left", va="center", fontsize=7.6, color="#374151")

    # 极淡垂直细虚线分隔三栏（经典 AGU/WRR 版式，无重框）
    for vx in (4.32, 8.80):
        ax.plot([vx, vx], [0.18, 4.62], color="#d1d5db", lw=0.85, linestyle="--", zorder=1)

    # AGU 规范小写粗体子图标题（无底色条）
    ax.text(0.18, 4.76, "(a) Satellite-only reconstruction", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color="#111827")
    ax.text(4.54, 4.76, "(b) Modified Manning formulation", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color="#111827")
    ax.text(9.02, 4.76, "(c) Smoothing and verification", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color="#111827")

    # 栏目间主数据流箭头（细锐箭头 + 极简数学符号）
    ax.annotate("", xy=(4.62, 2.75), xytext=(4.04, 2.75),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.24", color="#374151", lw=1.35), zorder=6)
    ax.text(4.33, 2.91, r"$H_{\mathrm{kal}},\,W(H),\,S$", ha="center", va="bottom",
            fontsize=7.3, color="#1f2937",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.95), zorder=7)

    ax.annotate("", xy=(9.12, 2.75), xytext=(8.52, 2.75),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.24", color="#374151", lw=1.35), zorder=6)
    ax.text(8.82, 2.91, r"$Q_{\mathrm{raw}}(t)$", ha="center", va="bottom",
            fontsize=7.5, color="#1f2937",
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.95), zorder=7)

    # =========================================================================
    # PANEL (a): 纯卫星多节点对齐 + RTS 水位滤波 + 单调 W(H)
    # =========================================================================
    # a1 (顶部): 河段纵剖面与节点对齐示意（无外框，直接画在白底上）
    ax_a1 = fig.add_axes([0.020, 0.485, 0.295, 0.355])
    ax_a1.set_xlim(0, 10)
    ax_a1.set_ylim(0, 4.8)
    ax_a1.set_facecolor("white")
    ax_a1.axis("off")

    # 极简几何卫星与雷达波束
    ax_a1.add_patch(patches.Rectangle((4.55, 3.85), 0.90, 0.26, facecolor="#334155", edgecolor="#1e293b", lw=0.7))
    ax_a1.add_patch(patches.Rectangle((3.50, 3.93), 1.00, 0.10, facecolor="#60a5fa", edgecolor="#2b6cb0", lw=0.5))
    ax_a1.add_patch(patches.Rectangle((5.50, 3.93), 1.00, 0.10, facecolor="#60a5fa", edgecolor="#2b6cb0", lw=0.5))
    ax_a1.text(5.0, 4.26, "SWOT", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1e3a5f")
    beam = patches.Polygon([[4.78, 3.82], [5.22, 3.82], [8.6, 1.45], [1.4, 1.45]],
                           closed=True, facecolor="#93c5fd", alpha=0.14, edgecolor="none")
    ax_a1.add_patch(beam)

    # 河段纵向水面线与 4 个 SWORD 节点
    nx = np.array([1.7, 3.8, 6.2, 8.3])
    ny = np.array([2.62, 2.26, 1.84, 1.48])
    ax_a1.plot([1.0, 9.0], [2.74, 1.36], color="#2b6cb0", lw=1.8)
    ax_a1.fill_between([1.0, 9.0], [2.74, 1.36], [0.85, 0.85], color="#dbeafe", alpha=0.55)
    ax_a1.plot([1.0, 9.0], [0.85, 0.85], color="#94a3b8", lw=0.7)
    # 主导节点基准虚线
    ax_a1.plot([1.2, 8.9], [ny[1], ny[1]], color="#1e40af", linestyle="--", lw=0.95, alpha=0.85)
    ax_a1.text(8.95, ny[1] + 0.14, "Dominant frame", ha="right", va="bottom", fontsize=6.8, color="#1e40af", style="italic")

    for i, (xi, yi) in enumerate(zip(nx, ny)):
        if i == 1:
            ax_a1.scatter([xi], [yi], s=48, c="#1e40af", edgecolors="#111827", lw=0.8, zorder=5)
            ax_a1.text(xi, yi - 0.36, "Dominant node", ha="center", va="top", fontsize=6.9, color="#1e3a5f")
        else:
            ax_a1.scatter([xi], [yi], s=32, c="#ffffff", edgecolors="#2b6cb0", lw=1.1, zorder=5)
            ax_a1.annotate("", xy=(xi, ny[1]), xytext=(xi, yi),
                           arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.20", color="#b91c1c", lw=1.0))
    ax_a1.text(8.52, 1.87, r"$-\Delta h_i$", ha="left", va="center", fontsize=7.4, color="#b91c1c")
    ax_a1.text(5.0, 0.25, "Node fixed-effect & pass alignment", ha="center", va="center", fontsize=7.5, color="#374151")

    # a2 (左下): 异方差 RTS 水位滤波（标准论文坐标轴）
    ax_a2 = fig.add_axes([0.042, 0.115, 0.125, 0.285])
    ax_a2.set_facecolor("white")
    rng = np.random.default_rng(7)
    t_s = np.linspace(0, 10, 15)
    h_true = 2.0 + 0.48 * np.sin(0.65 * t_s) + 1.50 * np.exp(-((t_s - 6.2) / 0.85) ** 2)
    h_raw = h_true + rng.normal(0, 0.20, len(t_s))
    h_raw[3] = 4.30
    ax_a2.errorbar(t_s, h_raw, yerr=0.20, fmt="o", ms=2.6, color="#9ca3af", ecolor="#cbd5e1", elinewidth=0.65, capsize=1.2)
    ax_a2.scatter([t_s[3]], [h_raw[3]], s=28, facecolors="none", edgecolors="#b91c1c", lw=1.0, zorder=5)
    ax_a2.annotate("Spike", xy=(t_s[3] + 0.15, h_raw[3]), xytext=(t_s[3] + 1.1, 4.35),
                   fontsize=6.5, color="#b91c1c", ha="left", va="center",
                   arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=0.7))
    t_fine = np.linspace(0, 10, 120)
    h_sm = 2.0 + 0.48 * np.sin(0.65 * t_fine) + 1.44 * np.exp(-((t_fine - 6.2) / 0.88) ** 2)
    ax_a2.plot(t_fine, h_sm, color="#2b6cb0", lw=1.7)
    ax_a2.text(9.8, 3.72, r"$H_{\mathrm{kal}}$", fontsize=7.3, color="#2b6cb0", ha="right", va="bottom", fontweight="bold")
    ax_a2.set_ylim(0.9, 4.85)
    ax_a2.set_xticks([])
    ax_a2.set_yticks([])
    ax_a2.set_xlabel("Time (3.4 yr)", fontsize=7.2, labelpad=3)
    ax_a2.set_ylabel("WSE", fontsize=7.2, labelpad=3)
    ax_a2.set_title("RTS WSE smoothing", fontsize=7.6, fontweight="normal", color="#1f2937", pad=5)
    for sp in ("top", "right"):
        ax_a2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_a2.spines[sp].set_color("#4b5563")
        ax_a2.spines[sp].set_linewidth(0.8)

    # a3 (右下): 单调 W(H) 曲线
    ax_a3 = fig.add_axes([0.194, 0.115, 0.118, 0.285])
    ax_a3.set_facecolor("white")
    h_c = np.linspace(0.5, 4.5, 80)
    w_c = 1.15 + 0.55 * (h_c - 0.5) ** 1.15
    h_sc = np.linspace(0.6, 4.3, 20)
    w_sc = 1.15 + 0.55 * (h_sc - 0.5) ** 1.15 + rng.normal(0, 0.25, len(h_sc))
    ax_a3.scatter(h_sc, w_sc, s=9, color="#9ca3af", alpha=0.75)
    ax_a3.plot(h_c, w_c, color="#2f855a", lw=1.7)
    ax_a3.axvline(1.05, color="#6b7280", linestyle="--", lw=0.85)
    ax_a3.text(1.18, 3.75, r"$H_{\mathrm{ref}}$", fontsize=7.1, color="#374151", va="top")
    ax_a3.text(4.35, 2.35, r"$W(H)$", fontsize=7.3, color="#2f855a", ha="right", va="top", fontweight="bold")
    ax_a3.set_xticks([])
    ax_a3.set_yticks([])
    ax_a3.set_xlabel("WSE (H)", fontsize=7.2, labelpad=3)
    ax_a3.set_ylabel("Width W", fontsize=7.2, labelpad=3)
    ax_a3.set_title("Monotone W(H) & S", fontsize=7.6, fontweight="normal", color="#1f2937", pad=5)
    for sp in ("top", "right"):
        ax_a3.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_a3.spines[sp].set_color("#4b5563")
        ax_a3.spines[sp].set_linewidth(0.8)

    # =========================================================================
    # PANEL (b): 水文学教科书级河流横断面机理图 + 精炼公式 + 稀疏率定箭头
    # =========================================================================
    ax_b1 = fig.add_axes([0.362, 0.435, 0.305, 0.415])
    ax_b1.set_xlim(0, 10)
    ax_b1.set_ylim(0.2, 5.75)
    ax_b1.set_facecolor("white")
    ax_b1.axis("off")

    bed_x = np.array([0.4, 1.2, 2.25, 3.15, 6.85, 7.75, 8.8, 9.6])
    bed_y = np.array([4.65, 4.45, 2.70, 1.25, 1.25, 2.70, 4.45, 4.65])
    soil_poly = np.vstack([np.column_stack([bed_x, bed_y]), [[9.6, 0.35], [0.4, 0.35]]])
    ax_b1.add_patch(patches.Polygon(soil_poly, closed=True, facecolor="#ebe3d5", edgecolor="none", zorder=1))

    h_ref_y = 2.70
    h_cur_y = 4.10
    # 水下未知梯形基底 A_0
    sub_poly = np.array([[2.25, h_ref_y], [3.15, 1.25], [6.85, 1.25], [7.75, h_ref_y]])
    ax_b1.add_patch(patches.Polygon(sub_poly, closed=True, facecolor="#3b76a8", alpha=0.80,
                                    edgecolor="#1e4e79", lw=0.75, hatch="///", zorder=2))
    # SWOT 可观测面积增量 \delta A(H)
    top_poly = np.array([[1.42, h_cur_y], [2.25, h_ref_y], [7.75, h_ref_y], [8.58, h_cur_y]])
    ax_b1.add_patch(patches.Polygon(top_poly, closed=True, facecolor="#bae6fd", alpha=0.82,
                                    edgecolor="#0284c7", lw=0.75, zorder=2))

    # 河床边界与水位线
    ax_b1.plot(bed_x, bed_y, color="#6b533b", lw=1.6, zorder=3)
    ax_b1.plot([1.42, 8.58], [h_cur_y, h_cur_y], color="#0369a1", lw=1.5, zorder=4)
    ax_b1.plot([2.05, 8.15], [h_ref_y, h_ref_y], color="#f8fafc", linestyle="--", lw=1.1, zorder=4)

    # 工程制图式标注（简洁符号）
    ax_b1.annotate("", xy=(8.58, 4.60), xytext=(1.42, 4.60),
                   arrowprops=dict(arrowstyle="<->", color="#1f2937", lw=0.95), zorder=5)
    ax_b1.text(5.0, 4.76, r"$W(H)$", ha="center", va="bottom", fontsize=8.4, color="#111827")
    ax_b1.text(8.75, h_cur_y, r"$H_{\mathrm{kal}}$", ha="left", va="center", fontsize=7.6, color="#0369a1")
    ax_b1.text(8.25, h_ref_y, r"$H_{\mathrm{ref}}$", ha="left", va="center", fontsize=7.6, color="#1e4e79")

    # 面积标注
    ax_b1.text(5.0, 3.42, r"$\delta A(H) = \int_{H_{\mathrm{ref}}}^{H} W(h)\,dh$",
               ha="center", va="center", fontsize=7.8, color="#0c4a6e", zorder=5)
    ax_b1.text(5.0, 2.00, r"$A_0 = \frac{1}{2}(w_0 + W_{\mathrm{ref}})\,d_{\mathrm{eff}}$",
               ha="center", va="center", fontsize=7.6, color="white",
               bbox=dict(boxstyle="square,pad=0.14", fc="#27567d", ec="none", alpha=0.88), zorder=5)

    # d_eff 工程制图式外引标尺（高对比度红褐色 + 水平延伸线）
    ax_b1.plot([1.55, 2.22], [h_ref_y, h_ref_y], color="#9a3412", lw=0.65, linestyle=":", zorder=4)
    ax_b1.plot([1.55, 3.12], [1.25, 1.25], color="#9a3412", lw=0.65, linestyle=":", zorder=4)
    ax_b1.annotate("", xy=(1.78, h_ref_y), xytext=(1.78, 1.25),
                   arrowprops=dict(arrowstyle="<->", color="#9a3412", lw=1.0), zorder=5)
    ax_b1.text(1.62, 1.98, r"$d_{\mathrm{eff}}$", ha="right", va="center", fontsize=8.0, color="#9a3412", zorder=6)

    ax_b1.annotate("", xy=(6.85, 0.96), xytext=(3.15, 0.96),
                   arrowprops=dict(arrowstyle="<->", color="#574330", lw=0.85), zorder=5)
    ax_b1.text(5.0, 0.68, r"$w_0$ (unobserved bed)", ha="center", va="center", fontsize=7.0, color="#574330", style="italic")

    # Panel (b) 下方：极简细线公式区（非卡片）
    ax.plot([4.85, 8.25], [2.22, 2.22], color="#cbd5e1", lw=0.75)
    ax.text(6.55, 1.86, r"$Q(t) = \frac{\kappa_c}{n_0}\,A_{\mathrm{eff}}(H)^{5/3}\,W(H)^{-2/3}\,S^{1/2}$",
            ha="center", va="center", fontsize=9.8, color="#111827")
    ax.text(6.55, 1.46, r"Fixed $n_0 = 0.035$   |   Calibrated: $\kappa_c,\;d_{\mathrm{eff}}$",
            ha="center", va="center", fontsize=7.4, color="#4b5563")
    ax.plot([4.85, 8.25], [1.26, 1.26], color="#cbd5e1", lw=0.75)

    # 底部稀疏地面流量约束（极简细红褐框 + 向上箭头）
    ax.add_patch(patches.Rectangle((5.15, 0.24), 2.80, 0.56, facecolor="#fff7ed", edgecolor="#c05621", lw=1.0, zorder=3))
    ax.text(6.55, 0.60, r"Sparse local $Q_{\mathrm{obs}}$ calibration", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color="#9a3412", zorder=4)
    ax.text(6.55, 0.38, "Training folds only  •  No global priors", ha="center", va="center",
            fontsize=6.8, color="#7c2d12", zorder=4)
    ax.annotate("", xy=(6.55, 1.24), xytext=(6.55, 0.82),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.20", color="#c05621", lw=1.25), zorder=5)

    # =========================================================================
    # PANEL (c): 对数 RTS 平滑过程线 + WSE 分层条 + 极简评估节点
    # =========================================================================
    # c1 (顶部): 流量平滑过程线（水平居中对齐下方分层条 x=10.85）
    ax_c1 = fig.add_axes([0.742, 0.535, 0.228, 0.275])
    ax_c1.set_facecolor("white")
    t_q = np.linspace(0, 12, 22)
    q_obs = 80 + 55 * np.sin(0.52 * t_q - 0.6) + 185 * np.exp(-((t_q - 6.8) / 1.45) ** 2)
    q_raw = np.clip(q_obs * np.exp(rng.normal(0, 0.26, len(t_q))), 20, None)
    q_rts = 80 + 50 * np.sin(0.52 * t_q - 0.6) + 152 * np.exp(-((t_q - 6.8) / 1.65) ** 2)
    ax_c1.plot(t_q, q_raw, "--", color="#9ca3af", lw=1.0, label=r"$Q_{\mathrm{raw}}$")
    ax_c1.plot(t_q, q_rts, "-", color="#2b6cb0", lw=1.8, label=r"$Q_{\mathrm{est}}$")
    ax_c1.scatter(t_q[::2], q_obs[::2], s=14, color="#111827", zorder=5, label=r"$Q_{\mathrm{obs}}$")
    ax_c1.set_xticks([])
    ax_c1.set_yticks([])
    ax_c1.set_xlabel("Time", fontsize=7.2, labelpad=3)
    ax_c1.set_ylabel("Discharge Q", fontsize=7.2, labelpad=3)
    ax_c1.set_title("Bias-preserving log-RTS (Eq. 3)", fontsize=7.6, fontweight="normal", color="#1f2937", pad=5)
    ax_c1.legend(loc="upper left", frameon=False, fontsize=6.8, handlelength=1.6, labelspacing=0.25)
    for sp in ("top", "right"):
        ax_c1.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax_c1.spines[sp].set_color("#4b5563")
        ax_c1.spines[sp].set_linewidth(0.8)

    # c1 -> c2 细箭头
    ax.annotate("", xy=(10.85, 2.02), xytext=(10.85, 2.42),
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.18", color="#4b5563", lw=1.0), zorder=5)

    # c2 (中部): WSE 分层五折验证条（扁平、柔和学术色）
    ax.text(10.85, 1.90, "WSE-stratified fivefold cross-validation", ha="center", va="center",
            fontsize=7.6, color="#1f2937")
    seg_y, seg_h = 1.40, 0.34
    ax.add_patch(patches.Rectangle((9.18, seg_y), 0.88, seg_h, facecolor="#74a9cf", edgecolor="#374151", lw=0.6))
    ax.add_patch(patches.Rectangle((10.06, seg_y), 1.58, seg_h, facecolor="#41ae76", edgecolor="#374151", lw=0.6))
    ax.add_patch(patches.Rectangle((11.64, seg_y), 0.88, seg_h, facecolor="#ec7014", edgecolor="#374151", lw=0.6))
    ax.text(9.62, seg_y + seg_h / 2, "Below", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
    ax.text(10.85, seg_y + seg_h / 2, "Within range", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
    ax.text(12.08, seg_y + seg_h / 2, "Above", ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")

    # c2 -> c3 分叉箭头
    ax.plot([10.85, 10.85], [1.38, 1.12], color="#4b5563", lw=0.95)
    ax.plot([9.98, 11.72], [1.12, 1.12], color="#4b5563", lw=0.95)
    ax.annotate("", xy=(9.98, 0.86), xytext=(9.98, 1.12),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.16", color="#4b5563", lw=0.95))
    ax.annotate("", xy=(11.72, 0.86), xytext=(11.72, 1.12),
                arrowprops=dict(arrowstyle="-|>,head_width=0.14,head_length=0.16", color="#4b5563", lw=0.95))

    # c3 (底部): 两个极简白底细框流程图节点
    ax.add_patch(patches.Rectangle((9.18, 0.24), 1.60, 0.60, facecolor="white", edgecolor="#6b7280", lw=0.85))
    ax.text(9.98, 0.64, "Dual-scale metrics", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#111827")
    ax.text(9.98, 0.40, "All records  |  Gauges", ha="center", va="center", fontsize=6.7, color="#4b5563")

    ax.add_patch(patches.Rectangle((10.92, 0.24), 1.60, 0.60, facecolor="white", edgecolor="#6b7280", lw=0.85))
    ax.text(11.72, 0.64, "Benchmarks", ha="center", va="center", fontsize=7.4, fontweight="bold", color="#111827")
    ax.text(11.72, 0.40, r"Rating | L4 | $N_{\mathrm{cal}}$", ha="center", va="center", fontsize=6.7, color="#4b5563")

    fig.savefig(os.path.join(FIG_DIR, "Fig1_workflow.png"), dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    print("Saved WRR-style Fig1_workflow.png")


def make_fig2_funnel_and_map(I_fin):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.05, 1.35]})

    # (a) Strictly monotone data screening funnel with explicit section mapping
    stages = [
        "Archived gauge-overpass\n(1,446 mapped gauges)",
        "Complete inputs & Q > 0\n(797 gauges; Sec. 2.1)",
        "Satellite QC, datum & ice\n(777 gauges; Sec. 2.1)",
        "Calibration-eligible (>=5)\n(542 gauges; Sec. 2.2–2.4)",
        "5-fold CV primary (>=7)\n(422 gauges; Sec. 2.5, 3.2)",
        "Individual gauges n >= 5\n(418 gauges; Sec. 3.3)",
        "Individual gauges n >= 10\n(284 gauges; Sec. 3.3)",
        "Strict 5-fold (>=5/fold)\n(62 gauges; Sec. 3.3)",
    ]
    counts = [78643, 10756, 8859, 8268, 7615, 7550, 6491, 3454]
    colors = ["#b0c4de", "#8fb3d9", "#6ba0d4", "#4682b4", "#3572a5", "#1f6aa5", "#2e8b57", "#d97724"]
    y_pos = np.arange(len(stages))[::-1]
    bars = ax1.barh(y_pos, counts, color=colors, edgecolor="#333333", linewidth=0.6, height=0.68)
    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(stages, fontsize=7.9)
    ax1.set_xlabel("Number of gauge-overpass records (log scale)")
    ax1.set_title("(a) Data screening and verification funnel")
    ax1.set_xlim(1000, 260000)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for b, c in zip(bars, counts):
        ax1.text(c * 1.12, b.get_y() + b.get_height() / 2, f"{c:,}", va="center", ha="left", fontsize=8.0, fontweight="bold")

    # (b) Spatial distribution of 418 gauges on BasinSHP China map + South China Sea inset
    dfm = I_fin.dropna(subset=["station_lon", "station_lat"]).copy()
    dfm["group_en"] = dfm["group_name"].map(GRP_EN).fillna("Unclassified")

    def _plot_fig2_pts(target_ax, is_inset):
        s_lo = 10 if is_inset else 18
        s_hi = 16 if is_inset else 30
        src = dfm[dfm["station_lat"] <= 21.8] if is_inset else dfm
        for g in GRP_ORDER:
            sub = src[src["group_en"] == g]
            sub_hi = sub[sub["n"] >= 10]
            sub_lo = sub[sub["n"] < 10]
            target_ax.scatter(sub_lo["station_lon"], sub_lo["station_lat"], s=s_lo, facecolors="none",
                              edgecolors=GRP_COLORS[g], linewidths=0.75, alpha=0.72, zorder=3)
            target_ax.scatter(sub_hi["station_lon"], sub_hi["station_lat"], s=s_hi, c=GRP_COLORS[g],
                              edgecolors="#222222", linewidths=0.40, alpha=0.90, zorder=4,
                              label=(None if is_inset else f"{g} (n={len(sub)})"))

    ax2.set_facecolor("#f8fbfe")
    draw_china_basemap_and_scs_inset(ax2, scatter_fn=_plot_fig2_pts, inset_bounds=(0.79, 0.025, 0.195, 0.31))
    ax2.scatter([], [], s=30, c="#444444", edgecolors="#222222", linewidths=0.4, label="Filled: n >= 10 (284)")
    ax2.scatter([], [], s=18, facecolors="none", edgecolors="#444444", linewidths=0.85, label="Open: 5 <= n < 10 (134)")
    ax2.set_xlabel("Longitude (°E)")
    ax2.set_ylabel("Latitude (°N)")
    ax2.set_title("(b) Distribution of verification gauges across China (n = 418)")
    ax2.grid(linestyle=":", alpha=0.40, zorder=0)
    ax2.legend(loc="lower left", frameon=True, framealpha=0.93, ncol=1, fontsize=7.2)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Fig2_data_funnel_and_map.png"))
    plt.close(fig)
    print("Saved Fig2_data_funnel_and_map.png")


def make_fig3_all_tested(res_B, T2):
    # 对称"品"字形布局：上方适度横向拉伸 (a) + 色条，使六边形在像素空间严格呈等边正六边形；下方并排 (b) 与 (c)
    fig_w, fig_h = 11.4, 8.6
    fig = plt.figure(figsize=(fig_w, fig_h))
    nx, ny = 45, 19
    ax_h_frac = 0.39
    ax_h_in = ax_h_frac * fig_h
    ax_w_in = (nx / (np.sqrt(3.0) * ny)) * ax_h_in  # exact 1.367x horizontal stretch -> 100% regular hexagons in pixels
    ax_w_frac = ax_w_in / fig_w
    ax_left = 0.50 - (ax_w_frac + 0.030) / 2.0
    ax1 = fig.add_axes([ax_left, 0.545, ax_w_frac, ax_h_frac])
    cax = fig.add_axes([ax_left + ax_w_frac + 0.013, 0.560, 0.017, 0.36])
    gs_bot = fig.add_gridspec(1, 2, top=0.445, bottom=0.075, left=0.08, right=0.96, wspace=0.36)

    # (a) Log-log hexbin scatter of all 7,615 tested records (exact regular hexagons)
    ok = np.isfinite(res_B["Qobs"]) & np.isfinite(res_B["Q_v3_final"]) & (res_B["Qobs"] > 0) & (res_B["Q_v3_final"] > 0)
    d = res_B.loc[ok].copy()
    y = d["Qobs"].values
    q = d["Q_v3_final"].values
    fac2 = 100.0 * np.mean((q / y >= 0.5) & (q / y <= 2.0))
    lims = [-1.0, 4.7]
    hb = ax1.hexbin(
        np.log10(y), np.log10(q),
        gridsize=(nx, ny),
        extent=(lims[0], lims[1], lims[0], lims[1]),
        cmap="viridis", mincnt=1, bins="log", linewidths=0.15, edgecolors="face"
    )
    ax1.plot(lims, lims, "r-", lw=1.4, label="1:1 line")
    ax1.plot(lims, [l + np.log10(2) for l in lims], "r--", lw=0.95, alpha=0.75, label="Factor of 2")
    ax1.plot(lims, [l - np.log10(2) for l in lims], "r--", lw=0.95, alpha=0.75)
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel(r"$\log_{10}$ Observed discharge ($\mathrm{m^3\,s^{-1}}$)")
    ax1.set_ylabel(r"$\log_{10}$ Estimated discharge ($\mathrm{m^3\,s^{-1}}$)")
    ax1.set_title("(a) All tested records (n = 7,615; 422 gauges)")
    ax1.text(0.04, 0.95,
             f"Per-fold median (5 folds):\nNSE = 0.936 (complete OOF: 0.933)\nRMSE = 285.7 m³ s⁻¹\nBias = −0.3%\nWithin 2× = {fac2:.1f}%",
             transform=ax1.transAxes, va="top", ha="left", fontsize=8.0,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#888888", alpha=0.92))
    ax1.legend(loc="lower right", frameon=True, fontsize=8.0)
    cbar = plt.colorbar(hb, cax=cax)
    cbar.set_label("Record count", fontsize=8.5)

    # (b) Cross-fold stability across all 5 WSE-stratified verification folds
    ax2 = fig.add_subplot(gs_bot[0, 0])
    f_ids = sorted(d["fold_id"].unique())
    f_nse, f_rmse = [], []
    for fid in f_ids:
        gf = d[d["fold_id"] == fid]
        yf = gf["Qobs"].values
        qf = gf["Q_v3_final"].values
        f_nse.append(1.0 - np.sum((qf - yf) ** 2) / np.sum((yf - yf.mean()) ** 2))
        f_rmse.append(np.sqrt(np.mean((qf - yf) ** 2)))

    x = np.arange(len(f_ids))
    b1 = ax2.bar(x, f_nse, width=0.46, color="#1f6aa5", edgecolor="#222222", lw=0.5, label="NSE")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Fold {i + 1}" for i in range(len(f_ids))], fontsize=8.6)
    ax2.set_ylim(0.50, 1.05)
    ax2.set_ylabel("NSE (all tested records)")
    ax2.set_title("(b) Stability across five verification folds")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#103d66")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x, f_rmse, "o-", color="#c0392b", lw=1.7, ms=5.8, label="RMSE")
    for xi, rv in zip(x, f_rmse):
        ax2_r.text(xi, rv - 22, f"{rv:.0f}", ha="center", va="top", fontsize=7.5, color="#c0392b", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax2_r.set_ylabel("RMSE (m³ s⁻¹)", color="#c0392b")
    ax2_r.tick_params(axis="y", colors="#c0392b")
    ax2_r.set_ylim(0, 520)
    lines1, lab1 = ax2.get_legend_handles_labels()
    lines2, lab2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lab1 + lab2, loc="lower center", ncol=2, frameon=True, fontsize=8.0)

    # (c) Cumulative error distribution |ln(Qest/Qobs)| by river class
    ax3 = fig.add_subplot(gs_bot[0, 1])
    d["group_en"] = d["group_name"].map(GRP_EN).fillna("Unclassified")
    e_all = np.sort(np.abs(np.log(q / y)))
    ax3.plot(e_all, np.linspace(0, 100, len(e_all)), color="#111111", lw=2.0,
             label=f"All records (med={np.median(e_all):.2f})")
    for g in GRP_ORDER:
        subg = d[d["group_en"] == g]
        eg = np.sort(np.abs(np.log(subg["Q_v3_final"].values / subg["Qobs"].values)))
        ax3.plot(eg, np.linspace(0, 100, len(eg)), color=GRP_COLORS[g], lw=1.5, linestyle="-",
                 label=f"{g} (med={np.median(eg):.2f})")
    ax3.axvline(np.log(2), color="#c0392b", linestyle=":", lw=1.2, label="Factor of 2 (0.69)")
    ax3.set_xlim(0, 2.5)
    ax3.set_ylim(0, 100)
    ax3.set_xlabel(r"Absolute log error $|\ln(Q_{\mathrm{est}}/Q_{\mathrm{obs}})|$")
    ax3.set_ylabel("Cumulative percentage of records (%)")
    ax3.set_title("(c) Error distribution by river class")
    ax3.grid(linestyle="--", alpha=0.35)
    ax3.legend(loc="lower right", frameon=True, fontsize=7.8)

    fig.savefig(os.path.join(FIG_DIR, "Fig3_all_tested_records.png"))
    plt.close(fig)
    print("Saved Fig3_all_tested_records.png")


def make_fig4_wse_stratified(res_B, T3):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3))
    cats = ["WSE below", "WSE within", "WSE above"]
    cat_labs = ["Below calibration\nWSE range\n(n = 429)", "Within calibration\nWSE range\n(n = 6,755)", "Above calibration\nWSE range\n(n = 431)"]
    sub = T3[(T3["Method"] == "v0.3.0 B3+Q50 (Official)") & (T3["Category"].isin(cats))].set_index("Category").loc[cats]

    x = np.arange(len(cats))
    b1 = ax1.bar(x, sub["NSE"].values, width=0.44, color="#1f6aa5", edgecolor="#333333", lw=0.6, label="NSE (5-fold median)")
    for b in b1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.018, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#103d66")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labs, fontsize=8.3)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("NSE (all tested records)")
    ax1.set_title("(a) Accuracy across calibration WSE regimes")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, sub["RMSE"].values, "D-", color="#c0392b", lw=1.7, ms=6.0, label="RMSE (m³ s⁻¹)")
    for xi, rv in zip(x, sub["RMSE"].values):
        ax1_r.text(xi, rv + 28, f"{rv:.0f}", ha="center", va="bottom", fontsize=7.8, color="#c0392b", fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax1_r.set_ylabel("RMSE (m³ s⁻¹)", color="#c0392b")
    ax1_r.tick_params(axis="y", colors="#c0392b")
    ax1_r.set_ylim(0, 760)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower center", ncol=2, frameon=True, fontsize=7.4)

    # (b) Extreme-error concentration & trimming curve (top 0%, 0.5%, 1%, 2%, 5% |error| excluded)
    ok = np.isfinite(res_B["Qobs"]) & np.isfinite(res_B["Q_v3_final"])
    y = res_B.loc[ok, "Qobs"].values
    q = res_B.loc[ok, "Q_v3_final"].values
    ae = np.abs(q - y)
    se = (q - y) ** 2
    tot_se = se.sum()
    pcts = [0.0, 0.5, 1.0, 2.0, 5.0]
    nses, rmses, sse_rem = [], [], []
    for pct in pcts:
        m = np.ones(len(y), dtype=bool) if pct == 0 else (ae <= np.percentile(ae, 100.0 - pct))
        nses.append(1.0 - np.sum((q[m] - y[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2))
        rmses.append(np.sqrt(np.mean((q[m] - y[m]) ** 2)))
        sse_rem.append(100.0 * (1.0 - se[m].sum() / tot_se))

    xt = np.arange(len(pcts))
    ax2.plot(xt, nses, "o-", color="#1f6aa5", lw=2.0, ms=6.5, label="NSE after trimming")
    for xi, nv in zip(xt, nses):
        ax2.text(xi, nv + 0.004, f"{nv:.3f}", ha="center", va="bottom", fontsize=7.6, color="#1f6aa5", fontweight="bold")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([f"0%\n(all)" if p == 0 else f"Top {p:g}%" for p in pcts], fontsize=8.3)
    ax2.set_ylim(0.91, 1.005)
    ax2.set_xlabel("Largest absolute errors excluded")
    ax2.set_ylabel("NSE (all tested records)", color="#1f6aa5")
    ax2.tick_params(axis="y", colors="#1f6aa5")
    ax2.set_title("(b) Sensitivity to extreme errors (SSE concentration)")
    ax2.grid(linestyle="--", alpha=0.35)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(xt, rmses, width=0.40, color="#d97724", alpha=0.28, edgecolor="#d97724", lw=0.8, label="RMSE (m³ s⁻¹)")
    for xi, rv, ss in zip(xt, rmses, sse_rem):
        lbl = f"{rv:.0f}" if ss == 0 else f"{rv:.0f}\n({ss:.0f}% SSE)"
        ax2_r.text(xi, rv + 8, lbl, ha="center", va="bottom", fontsize=7.0, color="#9c4a0e")
    ax2_r.set_ylabel("RMSE (m³ s⁻¹)", color="#9c4a0e")
    ax2_r.tick_params(axis="y", colors="#9c4a0e")
    ax2_r.set_ylim(0, 345)
    ll1, llb1 = ax2.get_legend_handles_labels()
    ll2, llb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(ll1 + ll2, llb1 + llb2, loc="center right", frameon=True, fontsize=7.6)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Fig4_wse_stratified.png"))
    plt.close(fig)
    print("Saved Fig4_wse_stratified.png")


def make_fig5_products(T2, T5):
    sub = T2[T2["Scope"].str.startswith("Common product")].copy()
    keep = [
        ("Official v0.3.0 (B3+Q50)", "This study"),
        ("SWOT SIC4DVar (unconstrained)", "SIC4DVar"),
        ("SWOT MOMMA (unconstrained)", "MOMMA"),
        ("SWOT Consensus (unconstrained)", "Consensus"),
        ("SWOT MetroMan (unconstrained)", "MetroMan"),
    ]
    sub = sub.set_index("Method").loc[[k[0] for k in keep]]
    labs = [k[1] for k in keep]
    x = np.arange(len(labs))

    # Individual-gauge stats across 67 common gauges (n>=5)
    t5_all = T5[T5["Group"] == "All common gauges (n>=5)"].set_index("Scope")
    t5_keys = ["Official v0.3.0 (B3+Q50)", "SIC4DVar", "MOMMA", "Consensus", "MetroMan"]
    t5_sub = t5_all.loc[t5_keys]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.6, 4.3))

    # (a) All tested records on common sample (794 records, 108 gauges)
    b1 = ax1.bar(x, sub["NSE_fold_med"].values, width=0.46, color="#1f6aa5", edgecolor="#222222", lw=0.5, label="NSE")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labs, fontsize=8.0, rotation=12)
    ax1.set_ylim(0.0, 1.15)
    ax1.set_ylabel("NSE (5-fold median)")
    ax1.set_title("(a) All tested records (n = 794; 108 gauges)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b1:
        v = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#103d66")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(x, sub["RMSE_fold_med"].values, "D-", color="#c0392b", lw=1.6, ms=5.0, label="RMSE")
    ax1_r.set_ylabel("RMSE (m³ s⁻¹)", color="#c0392b")
    ax1_r.tick_params(axis="y", colors="#c0392b")
    ax1_r.set_ylim(0, 1650)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", ncol=2, frameon=True, fontsize=7.4)

    # (b) Individual-gauge |bias| and NRMSE_range (67 common gauges)
    b3 = ax2.bar(x - 0.19, t5_sub["absbias_med"].values, width=0.34, color="#d97724", label="Median |bias| (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labs, fontsize=8.0, rotation=12)
    ax2.set_ylabel("Median |bias| (%)", color="#a85513")
    ax2.tick_params(axis="y", colors="#a85513")
    ax2.set_ylim(0, 275)
    ax2.set_title("(b) Individual-gauge error (67 gauges, n ≥ 5)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b in b3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 5, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#a85513")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(x + 0.21, t5_sub["NRMSE_range"].values, "s-", color="#6b46c1", lw=1.7, ms=5.5, label="Median NRMSE_range")
    for xi, nv in zip(x + 0.21, t5_sub["NRMSE_range"].values):
        ax2_r.text(xi, nv + 0.08, f"{nv:.2f}", ha="center", va="bottom", fontsize=7.2, color="#4c2c92", fontweight="bold")
    ax2_r.set_ylabel("Median NRMSE_range", color="#6b46c1")
    ax2_r.tick_params(axis="y", colors="#6b46c1")
    ax2_r.set_ylim(0, 2.70)
    l3, lb3 = ax2.get_legend_handles_labels()
    l4, lb4 = ax2_r.get_legend_handles_labels()
    ax2.legend(l3 + l4, lb3 + lb4, loc="upper left", frameon=True, fontsize=7.2)

    # (c) Share of gauges with individual NSE > 0 (+ median NSE annotation)
    bar_cols = ["#1f6aa5", "#7fb3d5", "#a9cce3", "#d4e6f1", "#cbd5e1"]
    b5 = ax3.bar(x, t5_sub["NSE_pos_pct"].values, width=0.52, color=bar_cols, edgecolor="#333333", lw=0.6)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labs, fontsize=8.0, rotation=12)
    ax3.set_ylim(0, 78)
    ax3.set_ylabel("Gauges with individual NSE > 0 (%)")
    ax3.set_title("(c) Positive-NSE share across 67 gauges")
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    for b, nse_m in zip(b5, t5_sub["NSE_med"].values):
        h = b.get_height()
        ax3.text(b.get_x() + b.get_width() / 2, h + 1.8, f"{h:.1f}%\n(med {nse_m:.2f})",
                 ha="center", va="bottom", fontsize=7.1, fontweight="bold")

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Fig6_products_comparison.png"))
    plt.close(fig)
    print("Saved Fig6_products_comparison.png")


def make_fig6_individual_gauges(I_fin, res_B):
    """
    精简强化版 Figure 5（删除视觉散乱的空间 NSE 图，聚焦三个强说服力面板）：
      (a) 按河型分组的逐站主指标：Relative bias (%) 与 NRMSE_range（含清晰图例）
      (b) 样本量门槛与空间匹配距离效应：n>=5 -> n>=10 -> n>=15 -> n>=20 -> 严苛5折
      (c) 底部横排 3 条典型过程线（干流、大支流、中小支流各 1 站）
    """
    fig = plt.figure(figsize=(13.2, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.90], hspace=0.38, wspace=0.36)

    # ---------- (a) 分组主指标：|bias| 与 NRMSE_range ----------
    ax1 = fig.add_subplot(gs[0, 0])
    df_i = I_fin.copy()
    df_i["group_en"] = df_i["group_name"].map(GRP_EN).fillna("Unclassified")
    data_bias = [df_i.loc[df_i["group_en"] == g, "bias"].clip(-50, 50).values for g in GRP_ORDER]
    data_nr = [df_i.loc[df_i["group_en"] == g, "NRMSE_range"].clip(0, 0.9).values for g in GRP_ORDER]

    pos = np.arange(len(GRP_ORDER))
    bp1 = ax1.boxplot(data_bias, positions=pos - 0.17, widths=0.28, patch_artist=True, showfliers=False,
                      medianprops=dict(color="white", lw=1.8))
    for patch, g in zip(bp1["boxes"], GRP_ORDER):
        patch.set_facecolor(GRP_COLORS[g])
        patch.set_alpha(0.88)
    ax1.axhline(0, color="#333333", linestyle="--", lw=0.8)
    ax1.set_xticks(pos)
    ax1.set_xticklabels([f"{g}\n(n={len(df_i[df_i['group_en']==g])})" for g in GRP_ORDER], fontsize=8.3)
    ax1.set_ylabel("Relative bias (%) [left boxes]", color="#1f6aa5")
    ax1.set_ylim(-42, 36)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    bp2 = ax1_r.boxplot(data_nr, positions=pos + 0.17, widths=0.28, patch_artist=True, showfliers=False,
                        manage_ticks=False, medianprops=dict(color="#111111", lw=1.8))
    for patch in bp2["boxes"]:
        patch.set_facecolor("#f0e6d2")
        patch.set_edgecolor("#8c564b")
    ax1_r.set_ylabel("NRMSE_range [right boxes]", color="#8c564b")
    ax1_r.tick_params(axis="y", colors="#8c564b")
    ax1_r.set_ylim(-0.08, 0.78)
    ax1_r.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax1.set_xlim(-0.55, len(GRP_ORDER) - 0.45)
    ax1.set_xticks(pos)
    ax1.set_xticklabels([f"{g}\n(n={len(df_i[df_i['group_en']==g])})" for g in GRP_ORDER], fontsize=8.3)
    ax1.set_title("(a) Individual-gauge bias and NRMSE_range by river class (n = 418)")
    leg_handles = [
        patches.Patch(facecolor="#1f6aa5", edgecolor="#222222", alpha=0.88, label="Relative bias (%) [left, colored by class]"),
        patches.Patch(facecolor="#f0e6d2", edgecolor="#8c564b", label="NRMSE_range [right]"),
    ]
    ax1.legend(handles=leg_handles, loc="lower center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.5)
    for i, g in enumerate(GRP_ORDER):
        ab = df_i.loc[df_i["group_en"] == g, "absbias"].median()
        nr = df_i.loc[df_i["group_en"] == g, "NRMSE_range"].median()
        ax1.text(i, 33.5, f"|bias|={ab:.1f}%\nNRMSE={nr:.2f}", ha="center", va="top", fontsize=7.2,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", alpha=0.88))

    # ---------- (b) 样本量与空间匹配距离对逐站 NSE 的单调影响 ----------
    ax2 = fig.add_subplot(gs[0, 1])
    x_labs = ["n >= 5\n(all)", "n >= 10\n(primary)", "n >= 15", "n >= 20", "Strict 5-fold\n(>=5/fold)"]
    nse_all, pos_all = [], []
    nse_5k, pos_5k = [], []
    n_cnts = []
    for mn in [5, 10, 15, 20]:
        s_a = df_i[df_i["n"] >= mn]
        s_5 = df_i[(df_i["n"] >= mn) & (df_i["dist_km"] <= 5.0)]
        nse_all.append(s_a["NSE"].median())
        pos_all.append(100.0 * (s_a["NSE"] > 0).mean())
        nse_5k.append(s_5["NSE"].median())
        pos_5k.append(100.0 * (s_5["NSE"] > 0).mean())
        n_cnts.append(len(s_a))
    s5f_a = df_i[df_i["n_valid_folds_ge5"] >= 5]
    s5f_5 = s5f_a[s5f_a["dist_km"] <= 5.0]
    nse_all.append(s5f_a["NSE"].median())
    pos_all.append(100.0 * (s5f_a["NSE"] > 0).mean())
    nse_5k.append(s5f_5["NSE"].median())
    pos_5k.append(100.0 * (s5f_5["NSE"] > 0).mean())
    n_cnts.append(len(s5f_a))

    xx = np.arange(len(x_labs))
    ax2.axhline(0, color="#333333", linestyle="--", lw=0.9)
    ax2.plot(xx, nse_all, "o-", color="#1f6aa5", lw=2.0, ms=6.5, label="All eligible gauges (n = 418): median NSE")
    ax2.plot(xx, nse_5k, "s--", color="#2e8b57", lw=1.8, ms=6.0, label="Dist <= 5 km subset: median NSE")
    for xi, va, v5, nc in zip(xx, nse_all, nse_5k, n_cnts):
        ax2.text(xi, va - 0.017, f"{va:.3f}\n({nc})", ha="center", va="top", fontsize=7.2, color="#1f6aa5")
        ax2.text(xi, v5 + 0.010, f"{v5:.3f}", ha="center", va="bottom", fontsize=7.2, color="#2e8b57")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(x_labs, fontsize=8.1)
    ax2.set_ylim(-0.06, 0.24)
    ax2.set_ylabel("Median NSE for individual gauges")
    ax2.grid(linestyle=":", alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.bar(xx, pos_all, width=0.42, color="#1f6aa5", alpha=0.14, label="Share of gauges with NSE > 0 (%)")
    ax2_r.set_ylabel("Gauges with NSE > 0 (%)", color="#555555")
    ax2_r.set_ylim(30, 80)
    ax2.set_title("(b) Individual-gauge NSE by sample size & matching distance")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=7.5)

    # ---------- (c) 底部横排 3 条典型过程线（干流 / 大支流 / 中小支流） ----------
    import matplotlib.dates as mdates
    gs_sub = gs[1, :].subgridspec(1, 3, wspace=0.25)
    examples = []
    for g_cn, g_en in [("干流", "Mainstem"), ("大支流", "Large tributary"), ("中小支流", "Small-medium tributary")]:
        cand = df_i[(df_i["group_name"] == g_cn) & (df_i["n"] >= 12) & (df_i["NSE"] > 0.25) & (df_i["NSE"] < 0.80)].sort_values("NSE")
        if len(cand) == 0:
            cand = df_i[(df_i["group_name"] == g_cn) & (df_i["n"] >= 10)].sort_values("NSE")
        pick = cand.iloc[int(0.6 * len(cand))]
        examples.append((pick["station_id"], g_en, pick["NSE"], pick["bias"], int(pick["n"])))

    sub_tags = ["(c) ", "", ""]
    for idx_e, (sid, g_en, nse_v, bias_v, n_v) in enumerate(examples):
        ax_h = fig.add_subplot(gs_sub[0, idx_e])
        gg = res_B[res_B["station_id"] == sid].sort_values("t")
        ax_h.plot(gg["t"], gg["Qobs"], "o-", color="#222222", lw=1.4, ms=3.8, label="Observed Q")
        ax_h.plot(gg["t"], gg["Q_v3_final"], "s-", color="#1f6aa5", lw=1.4, ms=3.4, label="Estimated Q")
        if idx_e == 0:
            ax_h.set_ylabel(r"Discharge ($\mathrm{m^3\,s^{-1}}$)", fontsize=8.5)
            ax_h.legend(loc="upper right", frameon=True, ncol=1, fontsize=7.6)
        ax_h.tick_params(labelsize=7.6)
        ax_h.grid(linestyle=":", alpha=0.45)
        ax_h.set_title(f"{sub_tags[idx_e]}{g_en}\nGauge {sid} (n={n_v}: NSE={nse_v:.2f}, bias={bias_v:.1f}%)",
                       fontsize=8.5, loc="left", fontweight="bold" if idx_e == 0 else "normal")
        ax_h.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        ax_h.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        for lbl in ax_h.get_xticklabels():
            lbl.set_rotation(20)
            lbl.set_ha("right")

    fig.savefig(os.path.join(FIG_DIR, "Fig5_individual_gauges.png"))
    plt.close(fig)
    print("Saved Fig5_individual_gauges.png")


def make_figS1_diag(TS2, I_fin):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4))

    # (a) Water-level input diagnostic across n>=5, n>=10, strict 5-fold
    labs = ["In-situ\ngauge Z\n(rating)", "Raw SWOT\nWSE\n(rating)", "Node-aligned\nSWOT H_kal\n(rating)", "This study\n(Manning\n+ RTS)"]
    x = np.arange(len(labs))
    w = 0.26
    b1 = ax1.bar(x - w, TS2["ind_n5_NSE"].values, width=w, color="#95a5a6", label="n >= 5 (418 gauges)")
    b2 = ax1.bar(x, TS2["ind_n10_NSE"].values, width=w, color="#5dade2", label="n >= 10 (284 gauges)")
    b3 = ax1.bar(x + w, TS2["strict5f_NSE"].values, width=w, color="#1f6aa5", label="Strict 5-fold (62 gauges)")
    ax1.axhline(0, color="#333333", lw=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labs, fontsize=8.3)
    ax1.set_ylim(-0.30, 1.08)
    ax1.set_ylabel("Median NSE for individual gauges")
    ax1.set_title("(a) Five-fold water-level input diagnostic (422 gauges)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", frameon=True, fontsize=7.8)
    for b in list(b1) + list(b2) + list(b3):
        v = b.get_height()
        v_txt = "0.00" if abs(v) < 0.005 else f"{v:.2f}"
        ax1.text(b.get_x() + b.get_width() / 2, v + (0.02 if v >= -0.005 else -0.055), v_txt, ha="center", va="bottom", fontsize=7.0)

    # (b) Hydrograph error component decomposition (r, alpha, beta; Gupta et al., 2009) by river class
    df_i = I_fin.copy()
    df_i["group_en"] = df_i["group_name"].map(GRP_EN).fillna("Unclassified")
    r_m = [df_i.loc[df_i["group_en"] == g, "r"].median() for g in GRP_ORDER]
    a_m = [df_i.loc[df_i["group_en"] == g, "alpha"].median() for g in GRP_ORDER]
    b_m = [df_i.loc[df_i["group_en"] == g, "beta"].median() for g in GRP_ORDER]
    xg = np.arange(len(GRP_ORDER))
    ax2.axhline(1.0, color="#2e8b57", linestyle="--", lw=1.0, label="Ideal mean/variability = 1.0")
    ax2.axhline(0.0, color="#333333", lw=0.7)
    bb1 = ax2.bar(xg - w, r_m, width=w, color="#1f6aa5", label="Correlation r")
    bb2 = ax2.bar(xg, a_m, width=w, color="#d97724", label="Variability ratio α")
    bb3 = ax2.bar(xg + w, b_m, width=w, color="#2e8b57", label="Mean ratio β")
    for b in list(bb1) + list(bb2) + list(bb3):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.025 if v >= 0 else -0.075), f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(GRP_ORDER, fontsize=8.5)
    ax2.set_ylim(-0.30, 1.22)
    ax2.set_ylabel("Median component value")
    ax2.set_title("(b) Hydrograph error components by river class (β ≈ 1; α ≈ r)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower left", frameon=True, ncol=2, fontsize=7.8)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "FigS1_waterlevel_and_kge.png"))
    plt.close(fig)
    print("Saved FigS1_waterlevel_and_kge.png")


def make_fig7_learning_curve():
    lc_path = os.path.join(TAB_DIR, "v3_calibration_learning_curve.csv")
    pb_path = os.path.join(TAB_DIR, "v3_product_baselines_complete_oof.csv")
    if not os.path.exists(lc_path):
        print("Learning curve CSV not found; skipping Fig7.")
        return
    lc = pd.read_csv(lc_path)
    pb = pd.read_csv(pb_path).set_index("Product") if os.path.exists(pb_path) else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # ---------- (a) National well-sampled gauges (n >= 20, 81 gauges) ----------
    subA = lc[lc["Dataset"] == "National_n20"].sort_values("N_cal_num").copy()
    xa = np.arange(len(subA))
    labs_a = [str(v) for v in subA["N_cal"].values]

    ax1.axhline(0.0, color="#333333", linestyle=":", lw=0.9)
    # Highlight N_cal = 5 knee
    if "5" in labs_a:
        idx5 = labs_a.index("5")
        ax1.axvline(idx5, color="#555555", linestyle="--", lw=1.0, alpha=0.65)
        ax1.text(idx5 + 0.12, 0.165, "Stability knee\n(N_cal = 5)", fontsize=7.3, color="#333333",
                 va="top", ha="left", style="italic")

    ax1.fill_between(xa, subA["ind_NSE_q25"], subA["ind_NSE_q75"], color="#1f6aa5", alpha=0.16)
    ax1.plot(xa, subA["ind_NSE_med"], "o-", color="#1f6aa5", lw=2.0, ms=6.0, label="Median individual-gauge NSE")
    for xi, (lab, nv) in enumerate(zip(labs_a, subA["ind_NSE_med"].values)):
        above = (nv >= 0) or (lab == "3")
        off = 0.014 if above else -0.020
        ax1.text(xi, nv + off, f"{nv:.2f}", ha="center", va="bottom" if above else "top",
                 fontsize=7.2, color="#1f6aa5", fontweight="bold")
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labs_a, fontsize=8.4)
    ax1.set_xlabel("Calibration discharge measurements per gauge ($N_{\\mathrm{cal}}$)")
    ax1.set_ylabel("Median NSE for individual gauges", color="#1f6aa5")
    ax1.tick_params(axis="y", colors="#1f6aa5")
    ax1.set_ylim(-0.22, 0.20)
    ax1.grid(linestyle=":", alpha=0.45)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.fill_between(xa, subA["ind_absbias_q25"], subA["ind_absbias_q75"], color="#d97724", alpha=0.14)
    ax1_r.plot(xa, subA["ind_absbias_med"], "s--", color="#d97724", lw=1.8, ms=5.5, label="Median |bias| (%)")
    for xi, (lab, bv) in enumerate(zip(labs_a, subA["ind_absbias_med"].values)):
        if lab == "3":
            ax1_r.text(xi, bv - 1.6, f"{bv:.1f}%", ha="center", va="top", fontsize=7.1, color="#a85513")
        else:
            ax1_r.text(xi, bv + 1.4, f"{bv:.1f}%", ha="center", va="bottom", fontsize=7.1, color="#a85513")
    ax1_r.set_ylabel("Median |bias| (%)", color="#a85513")
    ax1_r.tick_params(axis="y", colors="#a85513")
    ax1_r.set_ylim(0, 38)
    ax1.set_title("(a) Calibration learning curve (81 gauges, n ≥ 20)")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center right", bbox_to_anchor=(0.98, 0.44), frameon=True, fontsize=7.5)

    # ---------- (b) Shared SWOT product gauges: N_cal vs. Unconstrained SWOT L4 products ----------
    subB = lc[lc["Dataset"] == "ProductOverlap_108"].sort_values("N_cal_num").copy()
    xb = np.arange(len(subB))
    labs_b = [str(v) for v in subB["N_cal"].values]

    ax2.fill_between(xb, subB["ind_absbias_q25"], subB["ind_absbias_q75"], color="#d97724", alpha=0.16)
    ax2.plot(xb, subB["ind_absbias_med"], "s-", color="#d97724", lw=2.0, ms=6.0, label="This study: median |bias| (%)")
    for xi, bv in zip(xb, subB["ind_absbias_med"].values):
        ax2.text(xi, bv - 3.8 if bv > 18 else bv + 2.4, f"{bv:.0f}%", ha="center",
                 va="top" if bv > 18 else "bottom", fontsize=7.3, color="#a85513", fontweight="bold")

    if pb is not None:
        ax2.axhline(pb.loc["MOMMA", "ind_absbias"], color="#7f8c8d", linestyle="--", lw=1.1)
        ax2.text(0.05, pb.loc["MOMMA", "ind_absbias"] + 1.3,
                 f"MOMMA ({pb.loc['MOMMA', 'ind_absbias']:.0f}%)", ha="left", va="bottom", fontsize=7.0, color="#555555")
        ax2.axhline(pb.loc["SIC4DVar", "ind_absbias"], color="#5b4b9a", linestyle="-.", lw=1.1)
        ax2.text(0.05, pb.loc["SIC4DVar", "ind_absbias"] + 1.3,
                 f"SIC4DVar ({pb.loc['SIC4DVar', 'ind_absbias']:.0f}%)", ha="left", va="bottom", fontsize=7.0, color="#5b4b9a")
        ax2.axhline(pb.loc["Consensus", "ind_absbias"], color="#c0392b", linestyle=":", lw=1.2)
        ax2.text(0.05, pb.loc["Consensus", "ind_absbias"] + 1.8,
                 f"Consensus ({pb.loc['Consensus', 'ind_absbias']:.0f}%; MetroMan 229%)", ha="left", va="bottom", fontsize=7.0, color="#c0392b")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labs_b, fontsize=8.4)
    ax2.set_xlabel("Calibration discharge measurements per gauge ($N_{\\mathrm{cal}}$)")
    ax2.set_ylabel("Individual-gauge median |bias| (%)", color="#a85513")
    ax2.tick_params(axis="y", colors="#a85513")
    ax2.set_ylim(0, 92)
    ax2.grid(linestyle=":", alpha=0.45)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.fill_between(xb, subB["ind_NSE_pos_pct_q25"], subB["ind_NSE_pos_pct_q75"], color="#1f6aa5", alpha=0.14)
    ax2_r.plot(xb, subB["ind_NSE_pos_pct_med"], "o-", color="#1f6aa5", lw=2.0, ms=6.0, label="This study: gauges with NSE > 0 (%)")
    for xi, pv in zip(xb, subB["ind_NSE_pos_pct_med"].values):
        ax2_r.text(xi, pv + 2.2, f"{pv:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#1f6aa5", fontweight="bold")
    if pb is not None:
        sic_p = pb.loc["SIC4DVar", "ind_NSE_pos_pct"]
        ax2_r.axhline(sic_p, color="#1f6aa5", linestyle=":", lw=1.0, alpha=0.75)
        ax2_r.text(len(xb) - 0.55, sic_p - 2.2, f"Best unconstrained (SIC4DVar: {sic_p:.1f}%)",
                   ha="right", va="top", fontsize=6.9, color="#1f6aa5", style="italic")
    ax2_r.set_ylabel("Gauges with individual NSE > 0 (%)", color="#1f6aa5")
    ax2_r.tick_params(axis="y", colors="#1f6aa5")
    ax2_r.set_ylim(0, 96)
    ax2.set_title("(b) Sparse calibration vs. unconstrained SWOT products (67 gauges)")
    l3, lb3 = ax2.get_legend_handles_labels()
    l4, lb4 = ax2_r.get_legend_handles_labels()
    ax2.legend(l3 + l4, lb3 + lb4, loc="center right", bbox_to_anchor=(0.98, 0.42), frameon=True, fontsize=7.3)

    plt.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "Fig7_calibration_learning_curve.png"))
    plt.close(fig)
    print("Saved Fig7_calibration_learning_curve.png")


def main():
    res_B = pd.read_pickle(os.path.join(V3_DIR, "v3_official_records.pkl"))
    T2 = pd.read_csv(os.path.join(TAB_DIR, "v3_table2_all_tested_records.csv"))
    T3 = pd.read_csv(os.path.join(TAB_DIR, "v3_table3_wse_stratified_and_extremes.csv"))
    T5 = pd.read_csv(os.path.join(TAB_DIR, "v3_table5_products_individual_by_group.csv"))
    I_fin = pd.read_csv(os.path.join(TAB_DIR, "v3_tableS1_individual_gauge_metrics.csv"), dtype={"station_id": str})
    TS2 = pd.read_csv(os.path.join(TAB_DIR, "v3_tableS2_water_level_input_diagnostic.csv"))

    make_fig1_workflow()
    make_fig2_funnel_and_map(I_fin)
    make_fig3_all_tested(res_B, T2)
    make_fig4_wse_stratified(res_B, T3)
    make_fig5_products(T2, T5)
    make_fig6_individual_gauges(I_fin, res_B)
    make_figS1_diag(TS2, I_fin)
    make_fig7_learning_curve()
    print(f"\nAll 8 publication figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
