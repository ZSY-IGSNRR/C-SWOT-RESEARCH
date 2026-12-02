# Authorized Input Data Schema (No Real Data Distributed)

This public code package **does not redistribute any restricted in situ gauge discharge/stage observations** or observation-level evaluation tables containing measured discharge.

To run the full manuscript reproduction scripts in `pipelines/` and `plotting/plot_manuscript_figures.py` with your own authorized gauge records and public SWOT archives, place files in `data/authorized_inputs/` (or point environment variables in `config/paths.py` to your local directories):

## Expected Input Files

1. **Public Satellite Data (NASA PO.DAAC / Zenodo)**
   - SWOT Level-2 River Single-Pass Vector Data Product, Version D (`PIXC` / `RiverSP` node and reach tables, retrieved via NASA PO.DAAC or Hydrocron v1.6.4).
   - SWOT River Database (SWORD) v16 and v17b (Zenodo).
   - SWOT Level-4 Sword of Science (SoS v3) discharge products (`SIC4DVar`, `MOMMA`, `MetroMan`, `Consensus`) for Section 4.2 benchmarks.

2. **Paired Overpass & Node Tables (`CSWOT_FUSED_OVERPASS_DIR`, `CSWOT_FUSED_NODE_DIR`)**
   - Per-station CSV/Parquet files containing SWOT node-level and overpass-level variables:
     - Identifiers & timestamps: `station_id`, `t` (UTC), `utc_day`, `pass_id`, `cycle_id`, `node_id`, `reach_id`
     - Satellite hydraulic variables: `wse`, `wse_u`, `p_wse`, `width`, `slope`, `dark_frac`, `n_good_pix`, `xtrk_dist`, `ice_clim_f`, `ice_dyn_f`, `node_q`, `reach_q`
     - Authorized local gauge variables (calibration/verification only): `Qobs` ($\text{m}^3\text{ s}^{-1}$), `gauge_Z` ($\text{m}$, optional diagnostic)

3. **Station Metadata & Optional Basemap (`CSWOT_STATION_META_CSV`, `CSWOT_SWORD_WIDTH_CSV`, `CSWOT_BASIN_SHP`)**
   - `station_metadata.csv`: station attributes (`station_id`, `group_name`, `river_role`, `station_lon`, `station_lat`).
   - `station_sword_width.csv`: SWORD prior reach width (`station_id`, `sword_prior_width_m`, `station_lon`, `station_lat`).
   - `Class2_hydrounits.shp` (optional): polygon shapefile for the China basin map background in Figures 2 and 5.

## Environment Variable Overrides (`config/paths.py`)

```bash
export CSWOT_RAW_DIR=/path/to/your/authorized_inputs
export CSWOT_OUTPUT_DIR=/path/to/your/outputs
export CSWOT_BASIN_SHP=/path/to/Class2_hydrounits.shp
```

To verify that all algorithms and plotting utilities work without restricted data, run:

```bash
python examples/run_synthetic_demo.py
python plotting/plot_fig1_conceptual.py
```
