# -*- coding: utf-8 -*-
"""
Centralized path configuration for C-SWOT-RESEARCH.

All data and output directories default to paths inside this repository and can
be overridden via environment variables so no local/private machine paths are
hardcoded in any pipeline or plotting script.
"""
from pathlib import Path
import os

REPO_ROOT = Path(__file__).resolve().parents[1]

# Input data directories (user-supplied authorized data; not distributed in this public release)
DATA_DIR = Path(os.environ.get("CSWOT_DATA_DIR", REPO_ROOT / "data"))
RAW_INPUT_DIR = Path(os.environ.get("CSWOT_RAW_DIR", DATA_DIR / "authorized_inputs"))
FUSED_OVERPASS_DIR = Path(os.environ.get("CSWOT_FUSED_OVERPASS_DIR", RAW_INPUT_DIR / "station_overpasses_datum_adjusted"))
FUSED_NODE_DIR = Path(os.environ.get("CSWOT_FUSED_NODE_DIR", RAW_INPUT_DIR / "station_node_records"))
DATUM_SHIFT_CSV = Path(os.environ.get("CSWOT_DATUM_SHIFT_CSV", RAW_INPUT_DIR / "datum_shift.csv"))
STATION_META_CSV = Path(os.environ.get("CSWOT_STATION_META_CSV", RAW_INPUT_DIR / "station_metadata.csv"))
SWORD_WIDTH_CSV = Path(os.environ.get("CSWOT_SWORD_WIDTH_CSV", RAW_INPUT_DIR / "station_sword_width.csv"))
CV_PRIVATE_DIR = Path(os.environ.get("CSWOT_CV_DIR", RAW_INPUT_DIR / "fivefold_cv"))
REFERENCE_BASELINE_DIR = Path(os.environ.get("CSWOT_REF_BASELINE_DIR", RAW_INPUT_DIR / "reference_baselines"))
BASIN_SHP_PATH = Path(os.environ.get("CSWOT_BASIN_SHP", RAW_INPUT_DIR / "basins" / "Class2_hydrounits.shp"))

# Output directories
OUTPUT_DIR = Path(os.environ.get("CSWOT_OUTPUT_DIR", REPO_ROOT / "outputs"))
DERIVED_DIR = Path(os.environ.get("CSWOT_DERIVED_DIR", OUTPUT_DIR / "derived"))
METRICS_DIR = Path(os.environ.get("CSWOT_METRICS_DIR", OUTPUT_DIR / "metrics"))
FIGURES_DIR = Path(os.environ.get("CSWOT_FIGURES_DIR", OUTPUT_DIR / "figures"))
DEMO_DIR = Path(os.environ.get("CSWOT_DEMO_DIR", OUTPUT_DIR / "demo"))
PLOTTING_ASSETS_DIR = REPO_ROOT / "plotting" / "assets"


def ensure_output_dirs():
    for d in (OUTPUT_DIR, DERIVED_DIR, METRICS_DIR, FIGURES_DIR, DEMO_DIR):
        d.mkdir(parents=True, exist_ok=True)
