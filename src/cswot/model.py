# -*- coding: utf-8 -*-
"""
High-level station discharge model encapsulating satellite geometry,
two-parameter modified Manning calibration, bias-preserving log-space RTS
smoothing, and JSON parameter serialization.
"""
import json
from pathlib import Path
import numpy as np

from .geometry import build_wh_curve
from .manning import fit_balanced_2par, forward_manning
from .smoothing import estimate_log_q_process_noise, apply_bias_preserving_q_rts


class SWOTDischargeModel:
    """
    Sparse-gauge locally calibrated SWOT river discharge model (v1.0.0 / B3+Q50).
    """

    def __init__(self, d_cap_mode="phys20", loss_mode="kge_sq", r_obs=0.50, q_global=0.10):
        self.d_cap_mode = d_cap_mode
        self.loss_mode = loss_mode
        self.r_obs = float(r_obs)
        self.q_global = float(q_global)
        self.curve = None
        self.n_eff = None
        self.d_eff = None
        self.q_proc = None
        self.slope_ref = None

    def fit_satellite_geometry(self, h_sat, w_sat, slope_sat=None, nonsat_top=True):
        """Build monotonic W(H) curve strictly from multi-year satellite observations."""
        self.curve = build_wh_curve(h_sat, w_sat, nonsat_top=nonsat_top)
        if self.curve is None:
            raise ValueError("Insufficient valid satellite (WSE, width) pairs (need >= 6).")
        if slope_sat is not None:
            s_arr = np.asarray(slope_sat, dtype=float)
            s_pos = s_arr[np.isfinite(s_arr) & (s_arr > 0)]
            if len(s_pos):
                self.slope_ref = float(np.median(s_pos))
        return self

    def fit(self, h_cal, s_cal, q_cal, t_days_cal=None):
        """Calibrate (n_eff, d_eff) and training-only log-Q process noise q_proc."""
        if self.curve is None:
            raise RuntimeError("Call fit_satellite_geometry() before fit().")
        params = fit_balanced_2par(
            h_cal,
            s_cal,
            q_cal,
            self.curve,
            d_cap_mode=self.d_cap_mode,
            loss_mode=self.loss_mode,
        )
        self.n_eff = float(params["n"])
        self.d_eff = float(params["d_ref"])
        if t_days_cal is not None:
            q_est = estimate_log_q_process_noise(t_days_cal, q_cal)
            self.q_proc = float(q_est) if np.isfinite(q_est) else self.q_global
        else:
            self.q_proc = self.q_global
        return self

    def predict(self, h, s=None):
        """Predict unsmoothed hydraulic discharge Q_raw (m^3 s^-1)."""
        if self.n_eff is None or self.d_eff is None:
            raise RuntimeError("Model is not calibrated. Call fit() first.")
        h_arr = np.asarray(h, dtype=float)
        if s is None:
            if self.slope_ref is None:
                raise ValueError("Slope s must be supplied if slope_ref was not set.")
            s_arr = np.full_like(h_arr, self.slope_ref, dtype=float)
        else:
            s_arr = np.asarray(s, dtype=float)
        return forward_manning(h_arr, s_arr, self.curve, self.n_eff, self.d_eff, beta=1.0, w0_ratio=0.25)

    def predict_smoothed(self, t_days, h, s=None):
        """Predict discharge with bias-preserving irregular-time log-space RTS smoothing."""
        q_raw = self.predict(h, s)
        q_smooth = apply_bias_preserving_q_rts(
            t_days,
            q_raw,
            q_proc=(self.q_proc if self.q_proc is not None else self.q_global),
            r_obs=self.r_obs,
            q_global=self.q_global,
        )
        return q_raw, q_smooth

    def to_dict(self):
        """Serialize fitted station model parameters (zero observation data)."""
        curve_dict = None
        if self.curve is not None:
            curve_dict = {
                k: (v.tolist() if isinstance(v, np.ndarray) else float(v))
                for k, v in self.curve.items()
            }
        return dict(
            model_version="1.0.0",
            d_cap_mode=self.d_cap_mode,
            loss_mode=self.loss_mode,
            r_obs=self.r_obs,
            q_global=self.q_global,
            n_eff=self.n_eff,
            d_eff=self.d_eff,
            q_proc=self.q_proc,
            slope_ref=self.slope_ref,
            curve=curve_dict,
        )

    def save_json(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        m = cls(
            d_cap_mode=d.get("d_cap_mode", "phys20"),
            loss_mode=d.get("loss_mode", "kge_sq"),
            r_obs=d.get("r_obs", 0.50),
            q_global=d.get("q_global", 0.10),
        )
        m.n_eff = d.get("n_eff")
        m.d_eff = d.get("d_eff")
        m.q_proc = d.get("q_proc")
        m.slope_ref = d.get("slope_ref")
        if d.get("curve") is not None:
            c = dict(d["curve"])
            for k in ("x", "width", "integral"):
                c[k] = np.asarray(c[k], dtype=float)
            m.curve = c
        return m
