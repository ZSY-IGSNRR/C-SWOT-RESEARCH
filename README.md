# C-SWOT-RESEARCH

**Public Code & Hydraulic Model Release** accompanying the *Water Resources Research* manuscript:

> **Zou, S., Xu, Z., Tian, J., Wang, J., Tang, Z., Wang, X., Huang, Z., Wei, H., Miao, P., & Zhang, Y. (2026).** *Estimating Streamflow Across Major Chinese Rivers Using SWOT Satellite Data and Sparse Ground Observations.* Water Resources Research.

> **Data Privacy Notice / 数据隐私说明**：本公开代码包**仅包含建模算法、分析流水线与论文绘图代码（不含任何真实水文站实测水位/流量观测数据）**。实测水文资料受原始数据提供方再分发限制，不随本仓库公开。可使用内置的纯合成数据演示脚本（`examples/run_synthetic_demo.py`）一键验证完整算法流程与模型序列化。

---

## 1. Framework Overview

This repository provides a complete, self-contained Python implementation (pure `NumPy` + `pandas` + `Matplotlib` + `Pillow`) of the sparse-gauge locally calibrated SWOT river discharge framework:

1. **Satellite-Only Node-Level WSE Reconstruction (`src/cswot/preprocessing.py`, `pipelines/01_node_wse_reconstruction.py`)**
   - Dominant-node cascade + multi-year node fixed-effect alignment (`estimate_node_fe_offsets`)
   - Satellite-only seasonal harmonic + Empirical Bayes pass-offset shrinkage (`fit_pass_offsets_noZ`, prior SD $\tau = 0.15\text{ m}$)
   - Irregular-time 1D heteroscedastic Rauch–Tung–Striebel (RTS) Kalman WSE filter (`rts_hetero_adaptive`) with isolated-spike downweighting and width-coupled flood-peak preservation
   - Native ice screening (`ice_clim_f`, `ice_dyn_f`) and station-level robust positive reach slope

2. **Satellite-Only Monotonic Hydraulic Geometry (`src/cswot/geometry.py`)**
   - Weighted Pool-Adjacent-Violators Algorithm (`pava`) monotonic width–elevation curve $W(H)$ in the same elevation datum as $H_{\mathrm{kal}}$, with physically bounded upper bank slope $s_{\mathrm{top}}$ and exact trapezoidal integration for $\Delta A(H)$

3. **Two-Parameter Modified Manning Model (`src/cswot/manning.py`, `pipelines/03_balanced_2par_runner.py`)**
   - Forward discharge model (`forward_manning`):
     $$Q(t) = \frac{1}{n_{\mathrm{eff}}} \, A(t)^{5/3} \, W(t)^{-2/3} \, S^{1/2}$$
     parameterized by effective roughness $n_{\mathrm{eff}}$ (equivalently effective conveyance $\kappa_c$) and effective submerged depth $d_{\mathrm{eff}}$ below the 10th-percentile reference stage $H_{\mathrm{ref}}$, with physically bounded upper depth $d_{\mathrm{eff}} \le \min(20,\max(3.5, 0.22 W_{\mathrm{ref}}))$
   - Global log-spaced profile scan over $d_{\mathrm{eff}}$ + box-constrained Nelder–Mead refinement (`fit_balanced_2par`) and 1-observation fallback (`fit_1pt_manning`)

4. **Bias-Preserving Log-Space Temporal Smoothing (`src/cswot/smoothing.py`)**
   - Irregular-time 1D RTS smoother in $\ln Q$ space (`rts_q_log`, $r_{\mathrm{obs}} = 0.50$) with station process-noise scale $q_s$ estimated strictly from training-fold discharge pairs (`estimate_log_q_process_noise`) and multiplicative mean-preserving rescaling (`apply_bias_preserving_q_rts`) to eliminate Jensen's inequality bias

5. **Verification, Diagnostics & Visualization (`src/cswot/evaluation.py`, `pipelines/04–05`, `plotting/`)**
   - WSE-stratified fivefold cross-validation, fivefold isotonic stage–discharge rating benchmark, unconstrained SWOT Level-4 product comparison, controlled $N_{\mathrm{cal}} \in \{1,2,3,5,8,12,16,\text{Full}\}$ learning curves, and 300-DPI publication figure scripts (Figures 1–8)

---

## 2. Repository Structure

```text
C-SWOT-RESEARCH/
├── README.md                                  # Project documentation
├── LICENSE                                    # MIT License (code & model software)
├── CITATION.cff                               # Citation metadata (GitHub / Zenodo ready)
├── requirements.txt                           # Python 3.11 minimal dependencies
├── config/
│   └── paths.py                               # Centralized relative & ENV-configurable paths
├── src/
│   └── cswot/                                 # Reusable Python model package
│       ├── __init__.py
│       ├── preprocessing.py                   # Node FE, pass-offset EB, heteroscedastic WSE RTS
│       ├── geometry.py                        # PAVA monotonic W(H) & ΔA(H)
│       ├── manning.py                         # 2-parameter modified Manning forward & calibration
│       ├── smoothing.py                       # Log-space irregular-time Q-RTS + bias preservation
│       ├── evaluation.py                      # WSE-stratified 5-fold CV, metrics, PAVA rating benchmark
│       └── model.py                           # High-level SWOTDischargeModel class + JSON save/load
├── pipelines/                                 # Full manuscript computation scripts (no real data)
│   ├── 01_node_wse_reconstruction.py          # Multi-year node-level WSE reconstruction & audit
│   ├── 02_model_core_and_ablation.py          # Core modeling utilities & end-to-end ablation suite
│   ├── 03_balanced_2par_runner.py             # Official B3 + Q50 model runner
│   ├── 04_official_pipeline_and_tables.py     # Master metrics, stage-discharge diagnostic & Tables 1–2
│   └── 05_calibration_learning_curve.py       # Controlled N_cal subsampling & parameter convergence
├── plotting/                                  # Publication-quality figure generators (300 DPI)
│   ├── plot_fig1_conceptual.py                # Figure 1 conceptual mechanism diagram (runnable now)
│   ├── fig1_layout_config.json                # Editable Figure 1 layout parameters
│   ├── fig1_interactive_editor.html           # Interactive HTML/SVG visual editor for Figure 1
│   ├── assets/nasa_swot_collection_gal02.jpg  # Official NASA/JPL-Caltech diagram (public domain)
│   └── plot_manuscript_figures.py             # Figures 2–8 generator
├── examples/
│   └── run_synthetic_demo.py                  # Runnable end-to-end demo on 100% synthetic data
└── data/
    └── README.md                              # Required input schema for authorized gauge datasets
```

---

## 3. Quickstart (No Restricted Data Required)

Tested on **Python 3.11** with `NumPy`, `pandas`, `Matplotlib`, and `Pillow`.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the self-contained synthetic end-to-end verification demo
python examples/run_synthetic_demo.py

# 3. Generate Figure 1 (uses public-domain NASA/JPL-Caltech SWOT diagram)
python plotting/plot_fig1_conceptual.py
```

The synthetic demo (`examples/run_synthetic_demo.py`) generates a 3.4-year synthetic multi-node SWOT river archive with realistic inter-node offsets, pass biases, isolated outlier spikes, and 35 sparse synthetic gauge pairings, runs the complete `SWOTDischargeModel` pipeline + 5-fold cross-validation, exports a fitted station model JSON to `outputs/demo/synthetic_station_model.json`, and saves a diagnostic plot to `outputs/demo/synthetic_demo_hydrograph.png`.

### Using the Model Package in Your Own Project

```python
from cswot import SWOTDischargeModel

model = SWOTDischargeModel(d_cap_mode="phys20", loss_mode="kge_sq", r_obs=0.50)
model.fit_satellite_geometry(h_sat, w_sat, slope_sat)
model.fit(h_cal, s_cal, q_cal, t_days_cal=t_days_cal)
q_raw, q_smooth = model.predict_smoothed(t_days_all, h_all, s_all)

# Export fitted station parameters (contains zero gauge observations)
model.save_json("outputs/my_station_model.json")
```

---

## 4. Manuscript-to-Code Traceability

| Manuscript Element | Script / Module |
| :--- | :--- |
| Section 2.2 Preprocessing & WSE RTS | `src/cswot/preprocessing.py`, `pipelines/01_node_wse_reconstruction.py` |
| Section 2.3–2.4 Geometry & Modified Manning | `src/cswot/geometry.py`, `src/cswot/manning.py`, `pipelines/03_balanced_2par_runner.py` |
| Section 2.4 Log-Space Bias-Preserving Q-RTS | `src/cswot/smoothing.py` |
| Section 2.5–2.6 Verification, Rating & $N_{\mathrm{cal}}$ | `src/cswot/evaluation.py`, `pipelines/04_official_pipeline_and_tables.py`, `pipelines/05_calibration_learning_curve.py` |
| Table 1 & Table 2 | `pipelines/04_official_pipeline_and_tables.py` |
| Figure 1 (Conceptual Mechanism) | `plotting/plot_fig1_conceptual.py` (+ `plotting/fig1_interactive_editor.html`) |
| Figures 2–8 | `plotting/plot_manuscript_figures.py` |

To reproduce the full study using authorized gauge datasets and SWOT Version D / SoS v3 / SWORD v16–v17b archives, place your input files according to [`data/README.md`](data/README.md) (or override directory locations via environment variables documented in [`config/paths.py`](config/paths.py)) and execute `pipelines/01` through `pipelines/05` followed by `plotting/plot_manuscript_figures.py`.

---

## 5. License & Acknowledgments

- **Code & Model Software**: Distributed under the **MIT License** (see [`LICENSE`](LICENSE)).
- **Third-Party Visual Asset**: `plotting/assets/nasa_swot_collection_gal02.jpg` is adapted from the official NASA/JPL-Caltech *Diagram of SWOT Data Collection* (public domain).
- **Public Satellite Data**: SWOT Level-2 River Single-Pass Vector Data Product (Version D), SWOT Level-4 Sword of Science (SoS v3), and SWORD (v16, v17b) are publicly available from NASA PO.DAAC and Zenodo.
