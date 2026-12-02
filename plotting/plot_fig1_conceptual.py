# -*- coding: utf-8 -*-
"""
Figure 1 Conceptual Diagram (AB-Top / C-Bottom, Official NASA/JPL SWOT Scene)
Run directly:
    python plotting/plot_fig1_conceptual.py
Outputs:
    outputs/figures/Fig1_workflow.png
"""
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "mathtext.fontset": "dejavusans",
})

ROOT = Path(__file__).resolve().parent.parent
NASA_SCENE = ROOT / "plotting" / "assets" / "nasa_swot_collection_gal02.jpg"
OUT_PNG = ROOT / "outputs" / "figures" / "Fig1_workflow.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)

# 1. Load & tightly trim white border of official NASA/JPL SWOT diagram
im = Image.open(NASA_SCENE).convert("RGB")
arr = np.array(im, dtype=np.uint8)
nonwhite = (arr[:, :, 0] < 248) | (arr[:, :, 1] < 248) | (arr[:, :, 2] < 248)
ys, xs = np.where(nonwhite)
pad = 16
y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad)
x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad)
arr_crop = arr[y0:y1, x0:x1].copy()
near_w = (arr_crop[:, :, 0] > 246) & (arr_crop[:, :, 1] > 246) & (arr_crop[:, :, 2] > 246)
arr_crop[near_w] = 255
ch, cw, _ = arr_crop.shape

FIG_W, FIG_H = 11.4, 7.65
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300, facecolor="white")
ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.set_facecolor("white")
ax.axis("off")

# =============================================================================
# PANEL HEADERS & CLEAN DIVIDERS (AB on top, C on bottom)
# =============================================================================
ax.text(0.022, 0.978, "(a) SWOT KaRIn wide-swath observation",
        ha="left", va="top", fontsize=10.6, fontweight="bold", color="#111827")
ax.text(0.505, 0.978, "(b) Cross-section geometry & gauge calibration",
        ha="left", va="top", fontsize=10.6, fontweight="bold", color="#111827")
ax.text(0.022, 0.456, "(c) Bias removal, overpass denoising & flow reconstruction",
        ha="left", va="top", fontsize=10.6, fontweight="bold", color="#111827")

ax.plot([0.482, 0.482], [0.505, 0.942], color="#e5e7eb", lw=0.9, ls="--", zorder=1)
ax.plot([0.022, 0.978], [0.476, 0.476], color="#e5e7eb", lw=0.9, ls="--", zorder=1)

# =============================================================================
# PANEL (a) [TOP-LEFT]: Official NASA/JPL-Caltech SWOT Data Collection Diagram
# =============================================================================
box_w_in = 0.440 * FIG_W
box_h_in = 0.382 * FIG_H
img_aspect = cw / ch
if box_w_in / box_h_in > img_aspect:
    use_h_in = box_h_in
    use_w_in = use_h_in * img_aspect
else:
    use_w_in = box_w_in
    use_h_in = use_w_in / img_aspect

img_w = use_w_in / FIG_W
img_h = use_h_in / FIG_H
img_x0 = 0.020 + (0.440 - img_w) * 0.5
img_y0 = 0.562 + (0.382 - img_h) * 0.5
ax.imshow(arr_crop, extent=[img_x0, img_x0 + img_w, img_y0, img_y0 + img_h], aspect="auto", zorder=2)

rx0 = img_x0 + 0.665 * img_w
ry0 = img_y0 + 0.268 * img_h
rw  = 0.092 * img_w
rh  = 0.092 * img_h
rect_zoom = patches.Rectangle((rx0, ry0), rw, rh, fill=False, edgecolor="#ea580c", lw=1.6, zorder=5)
ax.add_patch(rect_zoom)

ax.annotate(
    "",
    xy=(0.512, 0.742),
    xytext=(rx0 + rw, ry0 + 0.58 * rh),
    arrowprops=dict(
        arrowstyle="-|>,head_width=0.22,head_length=0.24",
        color="#ea580c", lw=1.4,
        connectionstyle="arc3,rad=-0.16",
    ),
    zorder=6,
)
ax.text(0.456, 0.728, "River\nreach", ha="center", va="center",
        fontsize=7.7, fontweight="bold", color="#c2410c", linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#fdba74", lw=0.85),
        zorder=7)

# SWOT observables pill moved cleanly into Panel (a) below NASA diagram
ax.text(0.240, 0.530, r"SWOT observations:  WSE $H(t)$, width $W(t)$, slope $S$",
        ha="center", va="center", fontsize=8.0, color="#0c4a6e",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#f0f9ff", edgecolor="#bae6fd", lw=0.85),
        zorder=6)

ax.text(0.022, 0.488, "Diagram adapted from NASA/JPL-Caltech (public domain)",
        ha="left", va="bottom", fontsize=6.8, color="#6b7280", style="italic")

# =============================================================================
# PANEL (b) [TOP-RIGHT]: River Cross-Section + In Situ Gauge
# =============================================================================
ax_xs = fig.add_axes([0.505, 0.502, 0.475, 0.438])
ax_xs.set_xlim(0.0, 12.2)
ax_xs.set_ylim(0.15, 6.45)
ax_xs.set_facecolor("white")
ax_xs.axis("off")

xb = np.array([0.3, 1.35, 2.35, 3.15, 7.85, 8.65, 9.65, 11.75])
yb = np.array([4.82, 4.78, 3.28, 1.82, 1.82, 3.28, 4.78, 4.82])
x_dense = np.linspace(0.3, 11.75, 420)
y_bank = np.interp(x_dense, xb, yb)

ax_xs.fill_between(x_dense, 1.32, y_bank, color="#e7e5e4", zorder=1)
ax_xs.plot(x_dense, y_bank, color="#57534e", lw=1.5, zorder=4)

y_h0 = 3.28
y_ht = 4.40

mask_sub = y_bank < y_h0
ax_xs.fill_between(x_dense, y_bank, y_h0, where=mask_sub, color="#60a5fa", alpha=0.50, zorder=2)

mask_top = y_bank < y_ht
ax_xs.fill_between(x_dense, np.maximum(y_bank, y_h0), y_ht, where=mask_top, color="#38bdf8", alpha=0.35, zorder=2)

x_ht_l = float(np.interp(y_ht, [3.28, 4.78], [2.35, 1.35]))
x_ht_r = float(np.interp(y_ht, [3.28, 4.78], [8.65, 9.65]))
x_h0_l, x_h0_r = 2.35, 8.65

ax_xs.plot([x_ht_l, x_ht_r], [y_ht, y_ht], color="#0284c7", lw=2.2, zorder=5)
ax_xs.plot([x_h0_l, x_h0_r], [y_h0, y_h0], color="#1d4ed8", lw=1.3, ls="--", zorder=5)

ax_xs.annotate("", xy=(x_ht_r, 5.22), xytext=(x_ht_l, 5.22),
               arrowprops=dict(arrowstyle="<->", color="#0284c7", lw=1.2))
ax_xs.plot([x_ht_l, x_ht_l], [y_ht, 5.34], color="#0284c7", lw=0.75, ls=":")
ax_xs.plot([x_ht_r, x_ht_r], [y_ht, 5.34], color="#0284c7", lw=0.75, ls=":")
ax_xs.text(5.50, 5.38, r"SWOT surface width $W(t)$", fontsize=8.4, fontweight="bold", color="#0369a1", ha="center", va="bottom")

ax_xs.text(5.50, 3.85, r"SWOT-observed area change  $\delta A(H)$",
           fontsize=8.3, fontweight="bold", color="#0c4a6e", ha="center", va="center", zorder=6)
ax_xs.text(6.05, 2.55, "Unobserved submerged base\n" + r"$A_0\,(d_{\mathrm{eff}})$",
           fontsize=8.1, fontweight="bold", color="#1e3a8a", ha="center", va="center", linespacing=1.2, zorder=6)

ax_xs.annotate("", xy=(3.28, y_h0 - 0.05), xytext=(3.28, 1.85),
               arrowprops=dict(arrowstyle="<->", color="#1e40af", lw=1.1), zorder=6)
ax_xs.text(3.42, 2.55, r"$d_{\mathrm{eff}}$", fontsize=8.1, color="#1e40af", ha="left", va="center")

ax_xs.plot([0.92, x_ht_l], [y_ht, y_ht], color="#0284c7", lw=0.8, ls=":", zorder=5)
ax_xs.plot([0.92, x_h0_l], [y_h0, y_h0], color="#1d4ed8", lw=0.8, ls=":", zorder=5)
ax_xs.text(0.84, y_ht, r"$H(t)$", fontsize=8.0, color="#0284c7", ha="right", va="center")
ax_xs.text(0.84, y_h0, r"$H_0$", fontsize=8.0, color="#1d4ed8", ha="right", va="center")

gx = 10.75
gy_ground = 4.80
ax_xs.plot([9.22, 9.22], [3.68, 5.18], color="#9a3412", lw=1.8, zorder=6)
ax_xs.scatter([9.22], [y_ht], s=28, color="#ea580c", edgecolors="white", lw=0.7, zorder=8)
house = patches.Rectangle((gx - 0.43, gy_ground), 0.86, 0.70,
                          facecolor="#ffedd5", edgecolor="#c2410c", lw=1.25, zorder=7)
roof = patches.Polygon([[gx - 0.56, gy_ground + 0.70], [gx + 0.56, gy_ground + 0.70], [gx, gy_ground + 1.12]],
                       closed=True, facecolor="#ea580c", edgecolor="#9a3412", lw=0.95, zorder=7)
ax_xs.add_patch(house)
ax_xs.add_patch(roof)
ax_xs.plot([9.22, gx - 0.43], [5.12, gy_ground + 0.35], color="#c2410c", lw=0.9, ls="--", zorder=6)

ax_xs.text(gx, gy_ground + 1.24, "In situ gauge",
           fontsize=8.2, fontweight="bold", color="#9a3412", ha="center", va="bottom")

ax_xs.annotate(
    "",
    xy=(9.20, 0.68),
    xytext=(10.75, 4.70),
    arrowprops=dict(
        arrowstyle="-|>,head_width=0.18,head_length=0.22",
        color="#c2410c", lw=1.25, ls="--",
        connectionstyle="arc3,rad=-0.26",
    ),
    zorder=7,
)
ax_xs.text(10.82, 2.75, "Gauge\ncalibration", fontsize=7.7, fontweight="bold", color="#c2410c",
           ha="center", va="center", linespacing=1.15,
           bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fed7aa", lw=0.8), zorder=8)

ax_xs.text(5.30, 0.68,
           r"$Q_{\mathrm{raw}}(t) = \kappa_c\, n_0^{-1}\,[A_0(d_{\mathrm{eff}}) + \delta A(H)]^{5/3}\, W^{-2/3}\, S^{1/2}$",
           fontsize=8.5, color="#111827", ha="center", va="center",
           bbox=dict(boxstyle="round,pad=0.34", facecolor="#fff7ed", edgecolor="#fdba74", lw=1.0), zorder=6)

ax.annotate(
    "",
    xy=(0.715, 0.450),
    xytext=(0.715, 0.496),
    arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.24", color="#374151", lw=1.5),
    zorder=8,
)

# =============================================================================
# PANEL (c) LEFT [左下角概念过程线 — 可直接按需微调参数]
# =============================================================================
ax_h = fig.add_axes([0.068, 0.070, 0.532, 0.348])
ax_h.set_facecolor("#f8fafc")  # 率定折默认背景色

t = np.linspace(0.0, 12.0, 240)
# 1) 校正平滑流量曲线 Q_est (蓝色实线)
q_smooth = (
    1.65
    + 0.45 * np.sin(0.50 * t - 1.0)
    + 2.75 * np.exp(-((t - 6.65) / 1.35) ** 2)
    + 0.72 * np.exp(-((t - 10.45) / 0.85) ** 2)
)
# 2) 无约束全球先验曲线 (橙色虚线；可调 1.36 与 0.35 控制偏移幅度)
q_global = 1.36 * q_smooth + 0.35

# 3) 背景色带：用浅绿色表示 5 折交叉验证留出检验折 (Held-out fold)
band1 = (2.15, 3.35)
band2 = (8.35, 9.55)
ax_h.axvspan(band1[0], band1[1], color="#dcfce7", alpha=0.72, lw=0, zorder=0)
ax_h.axvspan(band2[0], band2[1], color="#dcfce7", alpha=0.72, lw=0, zorder=0)
for bx in (band1[0], band1[1], band2[0], band2[1]):
    ax_h.axvline(bx, color="#86efac", lw=0.7, ls=":", zorder=1)

# 4) 两类观测散点（可自行增删坐标或调整噪声）
#    - 单次过境 SWOT 观测 (蓝色空心圆，适当拉大离散度以直观体现单次过境噪声)
t_swot = np.array([0.75, 1.85, 2.95, 4.10, 5.05, 6.05, 7.15, 8.15, 9.35, 10.65, 11.45])
q_swot_true = np.interp(t_swot, t, q_smooth)
noise = np.array([0.58, -0.52, 0.62, -0.68, 0.65, -0.72, 0.68, -0.62, 0.58, -0.56, 0.48])
q_raw_pts = q_swot_true + noise

#    - 水文站实测 Q_obs (黑色实心圆)
t_gauge = np.array([1.25, 2.75, 5.15, 6.65, 8.95, 10.45])
q_gauge = np.interp(t_gauge, t, q_smooth) + np.array([-0.05, 0.06, -0.05, -0.06, 0.06, -0.05])

# 5) 绘图主体
l_glob, = ax_h.plot(t, q_global, "--", color="#d97706", lw=1.95, label="Unconstrained SWOT discharge", zorder=3)
l_est,  = ax_h.plot(t, q_smooth, "-", color="#1d4ed8", lw=2.35, label=r"RTS-smoothed $Q_{\mathrm{est}}$", zorder=5)
s_swot  = ax_h.scatter(t_swot, q_raw_pts, s=32, facecolors="white", edgecolors="#0284c7", lw=1.25,
                       label="SWOT observations", zorder=6)
s_gauge = ax_h.scatter(t_gauge, q_gauge, s=44, color="#111827", edgecolors="white", lw=0.8,
                       label=r"In situ gauge $Q_{\mathrm{obs}}$", zorder=7)

p_cal = patches.Patch(facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.8, label="Calibration folds")
p_val = patches.Patch(facecolor="#dcfce7", edgecolor="#86efac", lw=0.8, label="Held-out fold")

# 6) 核心机理标注（精简无冗余编号）
i_pk = int(np.argmin(np.abs(t - 6.65)))
ax_h.annotate(
    "", xy=(t[i_pk], q_smooth[i_pk] + 0.14), xytext=(t[i_pk], q_global[i_pk] - 0.14),
    arrowprops=dict(arrowstyle="<->", color="#b45309", lw=1.45), zorder=6,
)
ax_h.annotate(
    "Scale bias removed\n" + r"(calibrated $\kappa_c, d_{\mathrm{eff}}$)",
    xy=(t[i_pk] + 0.08, 0.52 * q_global[i_pk] + 0.48 * q_smooth[i_pk]),
    xytext=(7.75, 7.15),
    ha="left", va="center", fontsize=7.8, fontweight="bold", color="#b45309", linespacing=1.2,
    bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.86, edgecolor="none"),
    arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.95, connectionstyle="arc3,rad=0.12"),
    zorder=8,
)

ax_h.text(0.5 * (band2[0] + band2[1]), 0.65, "Out-of-fold\nvalidation",
          ha="center", va="center", fontsize=7.35, fontweight="bold", color="#166534", linespacing=1.15, zorder=8)

ax_h.set_xlim(0.0, 12.1)
ax_h.set_ylim(0.0, 9.6)
ax_h.set_xticks([])
ax_h.set_yticks([])
ax_h.set_xlabel("Time (multi-year SWOT overpasses)", fontsize=8.6, color="#1f2937", labelpad=5)
ax_h.set_ylabel("River discharge Q", fontsize=8.6, color="#1f2937", labelpad=5)

leg = ax_h.legend(
    handles=[l_glob, s_swot, p_cal, l_est, s_gauge, p_val],
    loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.90, edgecolor="none",
    fontsize=6.95, handlelength=1.8, columnspacing=1.0, labelspacing=0.32, borderaxespad=0.35,
)
leg.set_zorder(9)
for sp in ("top", "right"):
    ax_h.spines[sp].set_visible(False)

# =============================================================================
# PANEL (c) RIGHT: 3-Stage Mechanistic Explanation
# =============================================================================
ax.plot([0.626, 0.626], [0.068, 0.415], color="#e5e7eb", lw=0.85, ls="-")

ax.text(0.646, 0.422, "Mechanism of each stage", ha="left", va="top",
        fontsize=8.9, fontweight="bold", color="#1e3a5f")

stages = [
    (
        "#0284c7",
        "Stage 1  |  Satellite-only hydraulic inputs",
        "Kalman-smoothed multi-year WSE ($H_{\\mathrm{kal}}$), reach width\n"
        "$W(H)$, and slope $S$ yield observable area change $\\delta A(H)$.",
    ),
    (
        "#c2410c",
        "Stage 2  |  Gauge calibration (bias removal)",
        "Fixing $n_0 = 0.035$ and calibrating $(\\kappa_c, d_{\\mathrm{eff}})$ from\n"
        "sparse $Q_{\\mathrm{obs}}$ resolves $A_0$ and removes global-prior bias.",
    ),
    (
        "#15803d",
        "Stage 3  |  RTS denoising & 5-fold verification",
        "Mean-preserving RTS smoothing suppresses single-pass\n"
        "scatter; shaded held-out folds verify generalization.",
    ),
]

y_pos = [0.342, 0.222, 0.102]
for idx, ((col, title, body), yy) in enumerate(zip(stages, y_pos)):
    ax.add_patch(patches.Rectangle((0.646, yy - 0.038), 0.0065, 0.074, facecolor=col, edgecolor="none"))
    ax.text(0.662, yy + 0.022, title, ha="left", va="center", fontsize=8.3, fontweight="bold", color="#111827")
    ax.text(0.662, yy - 0.017, body, ha="left", va="center", fontsize=7.5, color="#374151", linespacing=1.32)
    if idx < 2:
        ax.annotate("", xy=(0.6492, y_pos[idx + 1] + 0.044), xytext=(0.6492, yy - 0.044),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.11,head_length=0.12", color="#9ca3af", lw=1.0))

OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.08, facecolor="white")
plt.close(fig)
print("Saved:", OUT_PNG)
