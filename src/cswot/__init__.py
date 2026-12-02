# -*- coding: utf-8 -*-
"""
C-SWOT-RESEARCH: Sparse Local Hydraulic Calibration for SWOT River Discharge.

Public model package accompanying:
    Zou et al. (2026), "Estimating Streamflow Across Major Chinese Rivers Using
    SWOT Satellite Data and Sparse Ground Observations", Water Resources Research.
"""
from .preprocessing import (
    haversine_m,
    estimate_node_fe_offsets,
    fit_pass_offsets_noZ,
    rts_hetero_adaptive,
    screen_satellite_overpasses,
)
from .geometry import pava, build_wh_curve, eval_curve_W_and_deltaA
from .manning import (
    forward_manning,
    nelder_mead,
    fit_balanced_2par,
    fit_1pt_manning,
)
from .smoothing import (
    rts_q_log,
    estimate_log_q_process_noise,
    apply_bias_preserving_q_rts,
)
from .evaluation import (
    make_wse_stratified_5fold,
    calc_all_tested,
    calc_individual_gauges,
    isotonic_rating_5fold,
)
from .model import SWOTDischargeModel

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "SWOTDischargeModel",
    "haversine_m",
    "estimate_node_fe_offsets",
    "fit_pass_offsets_noZ",
    "rts_hetero_adaptive",
    "screen_satellite_overpasses",
    "pava",
    "build_wh_curve",
    "eval_curve_W_and_deltaA",
    "forward_manning",
    "nelder_mead",
    "fit_balanced_2par",
    "fit_1pt_manning",
    "rts_q_log",
    "estimate_log_q_process_noise",
    "apply_bias_preserving_q_rts",
    "make_wse_stratified_5fold",
    "calc_all_tested",
    "calc_individual_gauges",
    "isotonic_rating_5fold",
]
