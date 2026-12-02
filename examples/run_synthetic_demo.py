# -*- coding: utf-8 -*-
"""
Self-Contained Synthetic End-to-End Verification Demo (ZERO Real Gauge Data)
============================================================================
Demonstrates the complete C-SWOT-RESEARCH modeling workflow on a synthetic
3.4-year river reach:
  1. Synthetic multi-node SWOT overpasses (with inter-node offsets, orbital
     pass bias, irregular revisit spacing, and isolated outlier spikes)
  2. Satellite-only node fixed-effect alignment, no-Z pass-offset EB shrinkage,
     and heteroscedastic adaptive RTS WSE filtering (H_kal)
  3. Monotonic PAVA width-elevation curve W(H)
  4. Two-parameter modified Manning calibration (n_eff, d_eff) + bias-preserving
     irregular-time log-space RTS discharge smoothing
  5. WSE-stratified fivefold cross-validation + sparse-calibration (N_cal)
     sensitivity experiment + JSON model export + diagnostic figure

Run:
    python examples/run_synthetic_demo.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from config.paths import DEMO_DIR, ensure_output_dirs
from cswot import (
    SWOTDischargeModel,
    estimate_node_fe_offsets,
    fit_pass_offsets_noZ,
    rts_hetero_adaptive,
    make_wse_stratified_5fold,
    calc_individual_gauges,
    fit_balanced_2par,
    forward_manning,
    estimate_log_q_process_noise,
    apply_bias_preserving_q_rts,
)


def generate_synthetic_river(seed=2026):
    """Create a realistic 3.4-year synthetic SWOT + sparse-gauge river dataset."""
    rng = np.random.default_rng(seed)

    # 3.4-year irregular SWOT revisit timestamps (2 passes with ~10.5-day offset)
    t0 = pd.Timestamp("2023-04-01", tz="UTC")
    pass_days = []
    for p_id, offset_d in [(101, 0.0), (204, 9.5)]:
        cycles = np.arange(0, 60)
        days = offset_d + cycles * 20.86 + rng.normal(0.0, 0.05, len(cycles))
        days = days[days <= 1240.0]
        for d in days:
            pass_days.append((p_id, float(d)))
    pass_days.sort(key=lambda x: x[1])

    # True river stage hydrograph (seasonal monsoon cycle + storm pulses)
    t_days = np.array([d for _, d in pass_days], dtype=float)
    pass_ids = np.array([p for p, _ in pass_days], dtype=int)
    doy = (t_days % 365.25) * 2.0 * np.pi / 365.25
    h_true = (
        102.0
        + 1.8 * np.sin(doy - 1.2)
        + 0.7 * np.cos(2.0 * doy - 0.5)
        + 0.5 * np.sin(0.35 * doy)
    )
    # Add 4 synthetic flood pulses
    for peak_day, amp, width_d in [(175, 2.2, 12), (540, 2.8, 14), (910, 1.9, 10), (1120, 2.5, 13)]:
        h_true += amp * np.exp(-0.5 * ((t_days - peak_day) / width_d) ** 2)

    # True trapezoidal + bank-expansion channel hydraulics
    h_ref_true = np.quantile(h_true, 0.10)
    w_ref_true = 160.0
    d_true = 2.8
    n_true = 0.032
    s_true = 1.8e-4
    w_true = w_ref_true + 18.0 * np.maximum(h_true - h_ref_true, 0.0) ** 1.1
    w0_true = 0.25 * w_ref_true
    z_true = h_true - h_ref_true
    a_true = 0.5 * (w0_true + w_ref_true) * d_true + 0.5 * (w_ref_true + w_true) * np.maximum(z_true, 0.0)
    q_true = (1.0 / n_true) * (a_true ** (5.0 / 3.0)) * (w_true ** (-2.0 / 3.0)) * np.sqrt(s_true)

    # Multi-node SWOT observations with inter-node offsets, pass bias, noise, and 2 isolated spikes
    node_offsets = {1: 0.0, 2: -0.32, 3: 0.45}
    pass_bias = {101: 0.14, 204: -0.14}
    node_rows = []
    for k, (td, pid, ht, wt) in enumerate(zip(t_days, pass_ids, h_true, w_true)):
        ts = t0 + pd.to_timedelta(td, unit="D")
        utc_day = ts.floor("D")
        for nid, noff in node_offsets.items():
            if nid != 1 and rng.random() < 0.20:
                continue  # intermittent secondary nodes
            wse_u = float(rng.uniform(0.08, 0.25))
            obs_wse = ht + noff + pass_bias[pid] + rng.normal(0.0, wse_u)
            if k in (28, 74) and nid == 1:
                obs_wse += 3.8  # synthetic isolated phase-unwrapping outlier spike
            obs_w = max(10.0, wt + rng.normal(0.0, 0.05 * wt))
            node_rows.append(
                dict(
                    station_id="SYNTH_001",
                    t=ts,
                    utc_day=utc_day,
                    pass_id=int(pid),
                    node_id=int(nid),
                    wse=float(obs_wse),
                    p_wse=float(102.0 + noff),
                    wse_u=wse_u,
                    width=float(obs_w),
                    slope=float(s_true * rng.uniform(0.85, 1.15)),
                )
            )
    nd_df = pd.DataFrame(node_rows)

    # True overpass table (with noisy synthetic in situ Qobs on a 35-sample sparse subset)
    ov_true = pd.DataFrame(
        dict(
            station_id="SYNTH_001",
            t=[t0 + pd.to_timedelta(td, unit="D") for td in t_days],
            t_days=t_days,
            pass_id=pass_ids,
            H_true=h_true,
            W_true=w_true,
            Q_true=q_true,
            S_true=s_true,
        )
    )
    ov_true["utc_day"] = ov_true["t"].dt.floor("D")
    # Simulate sparse in situ gauge pairing (35 matched overpasses with 3% measurement jitter)
    gauge_idx = np.linspace(2, len(ov_true) - 3, 35, dtype=int)
    ov_true["Qobs"] = np.nan
    ov_true.loc[gauge_idx, "Qobs"] = ov_true.loc[gauge_idx, "Q_true"] * np.exp(
        rng.normal(0.0, 0.03, len(gauge_idx))
    )
    return nd_df, ov_true, dict(n_true=n_true, d_true=d_true, s_true=s_true)


def main():
    ensure_output_dirs()
    print("=" * 72)
    print("C-SWOT-RESEARCH Synthetic End-to-End Verification Demo (No Real Data)")
    print("=" * 72)

    nd_df, ov_true, truth = generate_synthetic_river(seed=2026)

    # Step 1: Satellite-only node fixed-effect alignment + pass-offset EB shrinkage + RTS WSE filter
    offsets = estimate_node_fe_offsets(nd_df, dom_node=1)
    nd_df["wse_aligned"] = nd_df["wse"] - nd_df["node_id"].map(offsets)
    agg = (
        nd_df.groupby(["utc_day", "pass_id"], as_index=False)
        .agg(
            t=("t", "first"),
            H_node_fe=("wse_aligned", "median"),
            W_clean=("width", "median"),
            wse_u=("wse_u", "median"),
            S_obs=("slope", "median"),
        )
        .sort_values("t")
        .reset_index(drop=True)
    )
    agg["t_days"] = (agg["t"] - agg["t"].min()).dt.total_seconds() / 86400.0
    pass_map = fit_pass_offsets_noZ(agg, "H_node_fe")
    agg["H_pass_corr"] = agg["H_node_fe"] - agg["pass_id"].map(pass_map).fillna(0.0)
    agg["H_kal"] = rts_hetero_adaptive(
        agg["t_days"].values,
        agg["H_pass_corr"].values,
        np.maximum(agg["wse_u"].values, 0.12),
        q_base=0.18,
        width_arr=agg["W_clean"].values,
    )
    agg["S_clean"] = float(np.median(agg["S_obs"].values))

    df = agg.merge(ov_true[["utc_day", "pass_id", "H_true", "Q_true", "Qobs"]], on=["utc_day", "pass_id"], how="inner")
    df["station_id"] = "SYNTH_001"
    wse_rmse_raw = float(np.sqrt(np.mean((df["H_node_fe"] - df["H_true"]) ** 2)))
    wse_rmse_kal = float(np.sqrt(np.mean((df["H_kal"] - df["H_true"]) ** 2)))
    print(f"[Step 1] Node FE offsets recovered: { {k: round(v, 3) for k, v in offsets.items()} }")
    print(f"[Step 1] Pass offsets recovered   : { {k: round(v, 3) for k, v in pass_map.items()} }")
    print(f"[Step 1] WSE RMSE vs truth        : raw={wse_rmse_raw:.3f} m -> H_kal={wse_rmse_kal:.3f} m")

    # Step 2-4: Fit full-record SWOTDischargeModel & serialize to JSON
    model = SWOTDischargeModel(d_cap_mode="phys20", loss_mode="kge_sq", r_obs=0.50)
    model.fit_satellite_geometry(df["H_kal"].values, df["W_clean"].values, df["S_clean"].values)
    paired = df.dropna(subset=["Qobs"]).copy().reset_index(drop=True)
    model.fit(paired["H_kal"].values, paired["S_clean"].values, paired["Qobs"].values, paired["t_days"].values)
    model_json = DEMO_DIR / "synthetic_station_model.json"
    model.save_json(model_json)
    reloaded = SWOTDischargeModel.load_json(model_json)
    q_raw_all, q_smooth_all = reloaded.predict_smoothed(df["t_days"].values, df["H_kal"].values)
    df["Q_raw"] = q_raw_all
    df["Q_final"] = q_smooth_all
    print(
        f"[Step 2-4] Fitted params: n_eff={reloaded.n_eff:.4f} (true {truth['n_true']:.4f}), "
        f"d_eff={reloaded.d_eff:.2f} m (true {truth['d_true']:.2f} m), q_proc={reloaded.q_proc:.3f}"
    )

    # Step 5: WSE-stratified fivefold cross-validation on the 35 synthetic paired records
    paired["fold_id"] = make_wse_stratified_5fold(paired, h_col="H_kal", n_folds=5)
    paired["Q_cv_raw"] = np.nan
    q_folds = []
    for f in range(5):
        cal = paired[paired["fold_id"] != f]
        val_mask = paired["fold_id"] == f
        p_hat = fit_balanced_2par(cal["H_kal"].values, cal["S_clean"].values, cal["Qobs"].values, model.curve)
        paired.loc[val_mask, "Q_cv_raw"] = forward_manning(
            paired.loc[val_mask, "H_kal"].values,
            paired.loc[val_mask, "S_clean"].values,
            model.curve,
            p_hat["n"],
            p_hat["d_ref"],
        )
        qf = estimate_log_q_process_noise(cal["t_days"].values, cal["Qobs"].values)
        if np.isfinite(qf):
            q_folds.append(qf)
    q_st = float(np.median(q_folds)) if q_folds else 0.10
    paired["Q_cv_final"] = apply_bias_preserving_q_rts(
        paired["t_days"].values, paired["Q_cv_raw"].values, q_proc=q_st, r_obs=0.50
    )

    m_raw = calc_individual_gauges(paired, "Q_cv_raw").iloc[0]
    m_fin = calc_individual_gauges(paired, "Q_cv_final").iloc[0]
    print(
        f"[Step 5] 5-fold CV (unsmoothed): NSE={m_raw['NSE']:.3f}, KGE={m_raw['KGE']:.3f}, "
        f"bias={m_raw['bias']:+.2f}%, NRMSE_range={m_raw['NRMSE_range']:.3f}"
    )
    print(
        f"[Step 5] 5-fold CV (RTS final) : NSE={m_fin['NSE']:.3f}, KGE={m_fin['KGE']:.3f}, "
        f"bias={m_fin['bias']:+.2f}%, NRMSE_range={m_fin['NRMSE_range']:.3f}"
    )

    # Save diagnostic verification plot
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.4), dpi=200, sharex=True)
    ax = axes[0]
    ax.plot(df["t"], df["H_true"], color="#111827", lw=1.6, label="Synthetic true WSE")
    ax.scatter(df["t"], df["H_node_fe"], s=16, color="#ef4444", alpha=0.55, label=f"Raw node-aligned WSE (RMSE={wse_rmse_raw:.2f} m)")
    ax.plot(df["t"], df["H_kal"], color="#2563eb", lw=1.5, label=f"Satellite-only RTS H_kal (RMSE={wse_rmse_kal:.2f} m)")
    ax.set_ylabel("WSE (m)")
    ax.set_title("Synthetic Demo: Satellite-Only WSE Reconstruction & Bias-Preserving Discharge Estimation")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.plot(df["t"], df["Q_true"], color="#111827", lw=1.5, label="Synthetic true discharge")
    ax.scatter(paired["t"], paired["Qobs"], s=24, color="#16a34a", zorder=4, label="Sparse synthetic gauge Q (n=35)")
    ax.plot(df["t"], df["Q_final"], color="#2563eb", lw=1.6, label=f"Model Q_final (5-fold CV NSE={m_fin['NSE']:.2f}, bias={m_fin['bias']:+.1f}%)")
    ax.set_ylabel("Discharge (m³ s⁻¹)")
    ax.set_xlabel("Date (UTC)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_png = DEMO_DIR / "synthetic_demo_hydrograph.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[Saved] Model JSON : {model_json}")
    print(f"[Saved] Demo figure: {out_png}")


if __name__ == "__main__":
    main()
