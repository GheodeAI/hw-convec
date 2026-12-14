# Design notes for selected scripts

Each script starts with a one- or two-line summary. This file keeps the longer design notes that do not fit there. Outputs are listed in [outputs.md](outputs.md).

## First CG

**`scripts/figures/first_cg_comparable_controls.py`** (Figs 6, 7, S17, S18). Run after `recompute_first_cg_curves_clustered.py`, whose unmatched difference table is the grey line in Fig S18.

1. *Same onset rule.* A compound first CG is kept only if, like a non-heatwave onset, its cell has no CG in the previous 12 hourly bins and t0 is at least 12 h into the year's hourly record. This subsets existing anchors; no values are re-extracted.
2. *Matching, two fixed levels.* Level 1: same ERA5 cell × calendar month of t0 × UTC 3-h slot, used if the stratum holds ≥ 5 non-heatwave onsets. Level 2: otherwise the same 1° box (floor(lat), floor(lon)) × month × slot, again with all non-heatwave onsets and ≥ 5 required. Onsets matched at neither level are dropped. Each matched onset gives total weight 1 to its stratum, shared equally; a control used at both levels receives the sum of its weights. The level depends only on control counts, never on the variable or hour. `--year-block N` adds fixed N-year blocks to both levels. Elevation is not matched but reported (`balance.csv`, `elevation_mismatch.csv`).
3. *Paired differences.* For each variable and hour, d_i = x_i − mean of the non-missing controls in the onset's stratum, computed only if x_i is present and ≥ 5 controls are non-missing. Compound means, matched-control means and mean d_i at an hour use the same onsets; adjacent-hour changes need valid d_i at both hours.

Uncertainty: cluster bootstrap over parent regional events (1000 replicates), p from the bootstrap SE, BH-corrected over the 9 hours or 8 adjacent changes per variable. Controls shared across events are treated as fixed.

**`scripts/figures/recompute_first_cg_curves_clustered.py`**. Unmatched composites of all compound first CGs and all non-heatwave onsets. Clusters: the parent regional event for compound onsets, the grid cell for non-heatwave onsets. Cluster bootstrap (1000 replicates) for hourly means and adjacent-hour changes, BH-corrected over the adjacent comparisons per group and variable.

**`scripts/figures/analyze_first_cg_peak_intensity_timing.py`** (Fig 5). Regional-event level only. The peak day is the day of maximum footprint-mean wet-bulb excess; negative lags mean the first CG precedes the peak.

**`scripts/figures/plot_gridcell_first_cg_lifecycle.py`** (Fig S16). Lifecycle phase = hours from local onset / (24 × local duration). Values above one fall in the 24 h after the spell and are drawn as a separate segment in hours.

## Robustness

**`scripts/sensitivity/euclid_core_sensitivity.py`** (Table S2). The core polygon is defined in ETRS89-LAEA (EPSG:3035), so its edges are straight in that projection; a cell is included if its centre lies inside. The occurrence model (same retention filters, standardized margins, two-way cell + UTC-date CR1 delta-method covariance as `report_warmseason_fe_margins.py`) and the intensity model (as `fit_land_intensity.py`, full-domain quintile edges; events crossing the boundary keep only in-core cell-days) are refitted without other changes. Both are first refitted on the full domain and checked against the saved main results.

**`scripts/pipeline/compute_pre_cg_environment.py`** (Fig S15). Matching is unchanged. Compound events are averaged over [onset, t_c), with t_c the earliest CG in the footprint; each control is averaged over the same elapsed time since its own onset, truncated at its end. The footprint is the event's cells during that window. Pairs with t_c within 12 h (or 24 h) of onset are dropped, and the whole-event average is refitted on the same pairs.

**`scripts/sensitivity/run_cg_window_sensitivity.py`**. Events are reclassified using CG during the event only, rematched with the main design (exact start month, five covariates, Mahalanobis caliper 0.75, greedy 1:1) and refitted with pair + start-year effects. Standardized differences use the main analysis's pre-match pooled SD.

**`scripts/sensitivity/run_absolute_threshold_sweep.py`**. Per threshold: build heatwaves (batched), the unmasked regional catalogue, the land rebuild, `fit_land_intensity.py`, `fit_cg_heatwave_fixed_effects.py` and `report_warmseason_fe_margins.py` (which refits the model for the delta-method CI, so it runs after both the rebuild and the FE fit). Completed stages are skipped; `--dry-run` prints the commands.

**`scripts/sensitivity/run_environment_sensitivity_sweep.py`**. Per threshold, after the rebuild: coverage, baseline match (only needed by the next step), area/year balance, first-CG anchors, environment (the shared climatology is reused because it does not depend on the threshold), the exact-month five-covariate match and the pair + year FE regression. Collects differences, 95% CIs and BH p-values per variable.

**`scripts/figures/compare_wetbulb_methods.py`** (Fig S9). Compares the Stull and Romps 90p+20 heatwave-day masks for 2006–2025 and relates per-cell disagreement to ERA5 surface elevation. The downstream pipeline is not rerun.

## Statistics

**`scripts/statistics/make_supplementary_tables.py`**. Reads the outputs of the two FE models and the two compound-definition sensitivities; the heatwave days left out of the quintile sample are recomputed from the daily arrays and checked against both models' sample sizes.

**`scripts/statistics/diagnose_cg_coverage_exclusions.py`**. Regional events are delineated on the ERA5 domain (to 66.5° E) but the EUCLID grid stops at 32.94° E, so any event extending further east has incomplete coverage; the script separates this from edge effects.

**`scripts/statistics/test_domain_mean_trends.py`**. Both series use Mann-Kendall (Kendall's tau against year), the Theil-Sen slope with its 95% interval, and OLS for reference.
