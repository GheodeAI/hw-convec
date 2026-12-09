#!/usr/bin/env python3
"""Figs 6, 7, S17, S18: first-CG onset environments versus matched non-heatwave onsets.

Same onset rule for both groups; controls from cell (then 1-degree box) x month x 3-h slot; see docs/scripts.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xarray as xr
from scipy import sparse, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.analysis_inputs import input_path
from common.figures import save_figure
from common.first_cg import monthly_value_files
from common.io import dump
from common.stats import bh
from common.style import BLUE, FULL_WIDTH, MID_WIDTH, ORANGE, apply_style, label_panels

apply_style()

VARIABLES = ["tcwv", "cape", "cin", "omega700"]
UNITS = {
    "tcwv": r"kg m$^{-2}$",
    "cape": r"J kg$^{-1}$",
    "cin": r"J kg$^{-1}$",
    "omega700": r"Pa s$^{-1}$",
}
HOURS = np.arange(-12, 13, 3)
QUIET_HOURS = 12  # same as the non-heatwave onset rule
SLOT_HOURS = 3
MIN_CONTROLS = 5  # per matching stratum, counted over onsets
MIN_VALID_CONTROLS = 5  # per stratum, variable and hour, non-missing values
N_BOOT = 1000
BOOT_CHUNK = 100
SEED = 20261204
FIRST_YEAR = 2006
# Surface geopotential is time-invariant; any single ERA5 instant file has it
# (same source as the wet-bulb method comparison, Fig S9).
ELEVATION_FILE = Path(__file__).resolve().parents[2] / "data/Era5/2006/instant/2006_01.nc"
GRAVITY = 9.80665


# ----------------------------------------------------------------- inputs
def load_anchors(out: Path) -> pd.DataFrame:
    a = pd.read_parquet(
        out / "first_cg/data/confirmed_anchors.parquet",
        columns=[
            "id",
            "kind",
            "cell",
            "event_id",
            "first_cg_time",
            "reference_time",
            "year",
            "latitude",
            "longitude",
        ],
    )
    return a.reset_index(drop=True)


def load_values(out: Path, anchor_ids: np.ndarray) -> dict[str, np.ndarray]:
    """Anchor x relative-hour arrays of climatological anomalies (NaN = missing)."""
    n = len(anchor_ids)
    value_set = pa.array(anchor_ids)
    values = {v: np.full((n, len(HOURS)), np.nan, np.float32) for v in VARIABLES}
    seen = np.zeros(n * len(HOURS), np.uint8)
    columns = ["id", "relative_hour"] + [f"{v}_climatological_anomaly" for v in VARIABLES]
    for path in monthly_value_files(out):
        table = pq.read_table(path, columns=columns)
        row = pc.index_in(table["id"], value_set=value_set)
        if row.null_count:
            raise ValueError(f"{path.name}: {row.null_count} rows without an anchor")
        row = row.to_numpy().astype(np.int64)
        hour = table["relative_hour"].to_numpy().astype(np.int64)
        if np.any(hour % 3) or hour.min() < HOURS[0] or hour.max() > HOURS[-1]:
            raise ValueError(f"{path.name}: unexpected relative hours")
        j = (hour - HOURS[0]) // 3
        seen += np.bincount(row * len(HOURS) + j, minlength=seen.size).astype(np.uint8)
        for v in VARIABLES:
            values[v][row, j] = np.asarray(
                table[f"{v}_climatological_anomaly"].to_numpy(), dtype=np.float32
            )
        print(f"Read {path.name}: {table.num_rows:,} rows", flush=True)
    if not np.all(seen == 1):
        raise ValueError("Every anchor must have exactly one row per relative hour")
    return values


def quiet_flags(out: Path, compound: pd.DataFrame) -> np.ndarray:
    """True if the cell has no CG in the 12 hourly bins before t0 and t0 >= 12 h
    into the year, i.e. the non-heatwave onset rule of prepare_confirmed_land."""
    flags = np.zeros(len(compound), bool)
    position = pd.Series(np.arange(len(compound)), index=compound.index)
    for year, g in compound.groupby("year"):
        hourly = sparse.load_npz(input_path(out, f"cg_hourly_era5_{year}.npz")).tocsc()
        hourly.sort_indices()
        offset = (g.first_cg_time - pd.Timestamp(f"{year}-01-01")) / pd.Timedelta(hours=1)
        if not np.allclose(offset, np.round(offset)):
            raise ValueError("first CG times are not on the hourly grid")
        result = []
        for cell, h in zip(g.cell.to_numpy(), np.round(offset).astype(np.int64)):
            hours = hourly.indices[hourly.indptr[cell] : hourly.indptr[cell + 1]]
            k = np.searchsorted(hours, h)
            if k >= len(hours) or hours[k] != h:
                raise ValueError(f"first CG at hour {h} of {year} not found in cell {cell}")
            result.append(h >= QUIET_HOURS and (k == 0 or hours[k - 1] < h - QUIET_HOURS))
        flags[position[g.index].to_numpy()] = result
        print(
            f"Quiet-period check {year}: {int(np.sum(result))}/{len(g)} compound onsets kept",
            flush=True,
        )
    return flags


# ----------------------------------------------------------------- matching
def stratum_keys(a: pd.DataFrame, year_block: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Level-1 (cell) and level-2 (1-degree box) keys over month x 3-h slot,
    optionally also x fixed year blocks of `year_block` years from 2006."""
    month = a.first_cg_time.dt.month.to_numpy().astype(np.int64)
    slot = a.reference_time.dt.hour.to_numpy().astype(np.int64) // SLOT_HOURS
    block = (a.year.to_numpy().astype(np.int64) - FIRST_YEAR) // year_block if year_block else 0
    time_key = (block * 16 + month) * 8 + slot  # < 2**12 for <= 32 blocks
    cell_key = a.cell.to_numpy().astype(np.int64) * 4096 + time_key
    box = (
        (np.floor(a.latitude.to_numpy()).astype(np.int64) + 90) * 360
        + np.floor(a.longitude.to_numpy()).astype(np.int64)
        + 180
    )
    return cell_key, box * 4096 + time_key


def load_elevation(out: Path) -> np.ndarray:
    """Surface elevation (m) on the flattened ERA5 analysis grid, indexed by cell."""
    grid = np.load(input_path(out, "grids.npz"))
    with xr.open_dataset(ELEVATION_FILE) as ds:
        z = ds["z"]
        for dim in ("time", "valid_time"):
            if dim in z.dims:
                z = z.isel({dim: 0})
        z = z.sel(latitude=grid["latitude"], longitude=grid["longitude"])
        return (z.values / GRAVITY).astype(np.float64).ravel()


def locate(unique: np.ndarray, keys: np.ndarray) -> np.ndarray:
    pos = np.minimum(np.searchsorted(unique, keys), len(unique) - 1)
    return np.where(unique[pos] == keys, pos, -1)


def match(compound: pd.DataFrame, controls: pd.DataFrame, year_block: int = 0):
    levels = []
    for c_key, k_key in zip(stratum_keys(compound, year_block), stratum_keys(controls, year_block)):
        unique, inverse, counts = np.unique(k_key, return_inverse=True, return_counts=True)
        code = locate(unique, c_key)
        levels.append(
            dict(
                unique=unique,
                inverse=inverse,
                counts=counts,
                code=code,
                n=np.where(code >= 0, counts[np.maximum(code, 0)], 0),
            )
        )
    l1, l2 = levels
    level = np.where(l1["n"] >= MIN_CONTROLS, 1, np.where(l2["n"] >= MIN_CONTROLS, 2, 0))
    weights = np.zeros(len(controls))
    parts = {}
    for lv, info in zip((1, 2), levels):
        n_onsets = np.bincount(info["code"][level == lv], minlength=len(info["unique"]))
        parts[lv] = (n_onsets / info["counts"])[info["inverse"]]
        weights += parts[lv]
    if not np.isclose(weights.sum(), (level > 0).sum()):
        raise AssertionError("control weights must sum to the number of matched onsets")
    return level, levels, weights, parts


# ----------------------------------------------------------------- statistics
def cluster_boot(values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    _, inverse = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(float)
    boot = np.empty(N_BOOT)
    for start in range(0, N_BOOT, BOOT_CHUNK):
        stop = min(start + BOOT_CHUNK, N_BOOT)
        picked = rng.integers(len(sums), size=(stop - start, len(sums)))
        boot[start:stop] = sums[picked].sum(axis=1) / counts[picked].sum(axis=1)
    return boot


def describe(values: np.ndarray, clusters: np.ndarray, rng: np.random.Generator) -> dict:
    mean = float(values.mean()) if len(values) else np.nan
    if len(np.unique(clusters)) < 2:
        return dict(mean=mean, ci95_lower=np.nan, ci95_upper=np.nan, se=np.nan, p=np.nan)
    boot = cluster_boot(values, clusters, rng)
    se = float(np.std(boot, ddof=1))
    p = float(2 * stats.norm.sf(abs(mean / se))) if se > 0 else np.nan
    return dict(
        mean=mean,
        ci95_lower=float(np.quantile(boot, 0.025)),
        ci95_upper=float(np.quantile(boot, 0.975)),
        se=se,
        p=p,
    )


def two_sample(x1, c1, x2, c2, rng) -> dict:
    """Criterion-only comparison: same-rule compound onsets (clustered by event)
    against all non-HW onsets (clustered by cell), as in the original Fig 7."""
    boot = cluster_boot(x1, c1, rng) - cluster_boot(x2, c2, rng)
    diff = float(x1.mean() - x2.mean())
    se = float(np.std(boot, ddof=1))
    return dict(
        difference=diff,
        ci95_lower=float(np.quantile(boot, 0.025)),
        ci95_upper=float(np.quantile(boot, 0.975)),
        p=float(2 * stats.norm.sf(abs(diff / se))) if se > 0 else np.nan,
    )


def smd_table(compound_all, controls, matched, weights) -> pd.DataFrame:
    def features(a):
        return pd.DataFrame(
            dict(
                latitude=a.latitude.to_numpy(),
                longitude=a.longitude.to_numpy(),
                elevation=a.elevation.to_numpy(),
                day_of_year=a.first_cg_time.dt.dayofyear.to_numpy(),
                utc_hour=a.first_cg_time.dt.hour.to_numpy(),
                year=a.year.to_numpy(),
            )
        )

    fc, fk, fm = features(compound_all), features(controls), features(matched)
    rows = []
    for col in fc:
        scale = np.sqrt((fc[col].var() + fk[col].var()) / 2)
        wmean = np.average(fk[col], weights=weights)
        rows.append(
            dict(
                variable=col,
                compound_mean_before=fc[col].mean(),
                control_mean_before=fk[col].mean(),
                smd_before=(fc[col].mean() - fk[col].mean()) / scale,
                compound_mean_after=fm[col].mean(),
                control_weighted_mean_after=wmean,
                smd_after=(fm[col].mean() - wmean) / scale,
            )
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figures
def significance_markers(ax, x, y, sig, color, marker, zorder) -> None:
    """Filled markers where significant after BH correction, open markers otherwise
    (the convention of Figs 6, 7 and S18)."""
    x, y, sig = np.asarray(x), np.asarray(y), np.asarray(sig, bool)
    for keep, face in [(sig, color), (~sig, "white")]:
        ax.scatter(
            x[keep],
            y[keep],
            marker=marker,
            s=16,
            facecolors=face,
            edgecolors=color,
            linewidths=0.9,
            zorder=zorder,
        )


def significance_line(ax, d: pd.DataFrame, color, ls, marker, alpha, zorder) -> None:
    """Difference line with its CI and filled/open markers by BH q < 0.05."""
    d = d.sort_values("hour")
    ax.fill_between(d.hour, d.ci95_lower, d.ci95_upper, color=color, alpha=alpha, linewidth=0)
    ax.plot(d.hour, d.difference, ls=ls, c=color, lw=1.3, zorder=zorder)
    significance_markers(ax, d.hour, d.difference, d.p_bh < 0.05, color, marker, zorder + 1)


def plot_curves(
    out: Path, curves: pd.DataFrame, changes: pd.DataFrame, fig_dir: Path | None = None
) -> None:
    """Fig 6: heatwave-related (blue, with IQR) and matched non-heatwave (orange)
    composites. A marker is filled when the three-hour change into that lag is
    significant after BH correction, open otherwise (always open at -12 h)."""
    fig, axs = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.8))
    for ax, v in zip(axs.flat, VARIABLES):
        for kind, color, ls, marker, band, zorder in [
            ("compound", BLUE, "-", "o", 0.3, 4),
            ("matched_control", ORANGE, "--", "^", 0.25, 3),
        ]:
            a = curves[(curves.kind == kind) & (curves.variable == v)].sort_values("hour")
            if kind == "compound":
                ax.fill_between(a.hour, a.q25, a.q75, color="#a5d0e5", alpha=0.5, linewidth=0)
            ax.fill_between(
                a.hour, a.ci95_lower, a.ci95_upper, color=color, alpha=band, linewidth=0
            )
            ax.plot(a.hour, a["mean"], ls=ls, c=color, lw=1.3, zorder=zorder)
            sig_hours = changes[
                (changes.kind == kind) & (changes.variable == v) & (changes.p_bh < 0.05)
            ].hour
            significance_markers(
                ax, a.hour, a["mean"], a.hour.isin(sig_hours), color, marker, zorder + 1
            )
        ax.axvline(0, c="black", lw=0.7)
        ax.axhline(0, c="grey", lw=0.9, ls="--")
        ax.set_ylabel(UNITS[v])
        ax.set_xticks(range(-12, 13, 3))
        ax.grid(alpha=0.2)
    fig.supxlabel(
        "Hours from CG reference (nearest 3-hour slot)", fontsize=plt.rcParams["axes.labelsize"]
    )
    fig.tight_layout(h_pad=1.6)
    label_panels(fig, axs.flat, "abcd")
    save_figure(
        fig,
        "first_CG_comparable_merged",
        run_dir=out,
        directory=fig_dir,
        dpi=1200,
        bbox_inches="tight",
    )
    plt.close(fig)


def finish_difference_figure(fig, axs) -> None:
    for ax, v in zip(axs.flat, VARIABLES):
        ax.axvline(0, c="black", lw=0.7)
        ax.axhline(0, c="grey", lw=0.9, ls="--")
        ax.set_ylabel(f"Difference ({UNITS[v]})")
        ax.set_xticks(range(-12, 13, 3))
        ax.grid(alpha=0.2)
    fig.supxlabel(
        "Hours from CG reference (nearest 3-hour slot)", fontsize=plt.rcParams["axes.labelsize"]
    )
    fig.tight_layout(h_pad=1.6)
    label_panels(fig, axs.flat, "abcd")


def plot_differences(out: Path, comparison: pd.DataFrame, fig_dir: Path | None = None) -> None:
    """Fig 7: matched difference with CI; filled/open circles by BH significance."""
    fig, axs = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.8))
    for ax, v in zip(axs.flat, VARIABLES):
        significance_line(
            ax,
            comparison[(comparison.design == "matched") & (comparison.variable == v)],
            BLUE,
            "-",
            "o",
            0.2,
            4,
        )
    finish_difference_figure(fig, axs)
    save_figure(
        fig,
        "first_CG_comparable_difference",
        run_dir=out,
        directory=fig_dir,
        dpi=1200,
        bbox_inches="tight",
    )
    plt.close(fig)


PAPER_YEAR_BLOCK = 5  # the year-block run shown in Fig S18
# Not orange (non-heatwave onsets in Fig 6) and not purple (too close to the blue
# matched line); green with dashes and triangles stays distinct from blue and grey.
YEAR_BLOCK_COLOR = "#33a02c"


def plot_design_comparison(out: Path) -> None:
    """Fig S18: matched difference of the main design (blue line, circles, CI),
    the same matching with additional 5-year-block strata (green dashed line,
    triangles, lighter CI) and the unmatched comparison (grey dotted line).
    Markers are filled where the difference is significant after BH correction
    across lags and open otherwise.
    Drawn by both the main and the year-block run; until the year-block tables
    exist the green line is omitted."""
    main = pd.read_csv(out / "first_cg/comparable/difference_comparison.csv")
    block_table = output_dirs(out, PAPER_YEAR_BLOCK)[0] / "difference_comparison.csv"
    block = pd.read_csv(block_table) if block_table.exists() else None
    if block is None:
        print(f"Fig S18 drawn without the year-block line: {block_table} not found yet")
    fig, axs = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.8))
    for ax, v in zip(axs.flat, VARIABLES):
        significance_line(
            ax, main[(main.design == "matched") & (main.variable == v)], BLUE, "-", "o", 0.2, 4
        )
        if block is not None:
            significance_line(
                ax,
                block[(block.design == "matched") & (block.variable == v)],
                YEAR_BLOCK_COLOR,
                "--",
                "^",
                0.15,
                3,
            )
        o = main[(main.design == "original") & (main.variable == v)].sort_values("hour")
        if len(o):
            ax.plot(o.hour, o.difference, c="grey", ls=":", lw=1.2, zorder=3)
    finish_difference_figure(fig, axs)
    save_figure(
        fig, "first_CG_difference_design_comparison", run_dir=out, dpi=1200, bbox_inches="tight"
    )
    plt.close(fig)


BALANCE_LABELS = {
    "latitude": "Latitude",
    "longitude": "Longitude",
    "elevation": "Elevation",
    "day_of_year": "Day of year",
    "utc_hour": "UTC hour of t0",
    "year": "Year",
}


def plot_balance(out: Path, balance: pd.DataFrame, fig_dir: Path | None = None) -> None:
    """Fig S17: signed SMD (compound minus non-HW) before matching (red circles,
    all controls) and after (blue squares, matched onsets vs weighted controls);
    solid zero line, dashed +-0.1 reference lines."""
    b = balance.set_index("variable").loc[[v for v in BALANCE_LABELS if v in set(balance.variable)]]
    before, after = b.smd_before.to_numpy(), b.smd_after.to_numpy()
    ys = np.arange(len(b))
    fig, ax = plt.subplots(figsize=(MID_WIDTH, 2.9))
    for y, x1, x2 in zip(ys, before, after):
        ax.annotate(
            "",
            xy=(x2, y),
            xytext=(x1, y),
            arrowprops=dict(arrowstyle="->", ls="--", color="grey", lw=1.2),
        )
    ax.scatter(before, ys, c="#ec5353", s=36, zorder=3)
    ax.scatter(after, ys, c="#4e79a7", s=36, marker="s", zorder=3)
    ax.axvline(0, c="black", lw=0.8)
    for x in (-0.1, 0.1):
        ax.axvline(x, c="grey", ls="--", lw=0.9)
    lim = max(0.15, float(np.nanmax(np.abs(np.r_[before, after]))) * 1.1)
    ax.set_xlim(-lim, lim)
    ax.set_yticks(ys, [BALANCE_LABELS[v] for v in b.index])
    ax.invert_yaxis()
    ax.set(xlabel="Standardized mean difference (compound − non-heatwave)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save_figure(
        fig,
        "first_CG_matching_balance",
        run_dir=out,
        directory=fig_dir,
        dpi=1200,
        bbox_inches="tight",
    )
    plt.close(fig)


# ----------------------------------------------------------------- driver
def output_dirs(out: Path, year_block: int) -> tuple[Path, Path | None]:
    """Main design: tables in first_cg/comparable, paper figures in their
    assigned place. Year-block sensitivity: tables and figures together in
    first_cg/comparable_yearblock<N>, never overwriting the paper figures."""
    if not year_block:
        return out / "first_cg/comparable", None
    directory = out / f"first_cg/comparable_yearblock{year_block}"
    return directory, directory


def replot(out: Path, year_block: int = 0) -> None:
    directory, fig_dir = output_dirs(out, year_block)
    plot_curves(
        out,
        pd.read_csv(directory / "curve_summary.csv"),
        pd.read_csv(directory / "adjacent_changes.csv"),
        fig_dir,
    )
    plot_differences(out, pd.read_csv(directory / "difference_comparison.csv"), fig_dir)
    plot_balance(out, pd.read_csv(directory / "balance.csv"), fig_dir)
    if year_block in (0, PAPER_YEAR_BLOCK):
        plot_design_comparison(out)


def elevation_mismatch(
    matched: pd.DataFrame,
    controls: pd.DataFrame,
    lv: np.ndarray,
    code: np.ndarray,
    levels: list[dict],
) -> tuple[np.ndarray, pd.DataFrame]:
    """Per matched onset: its elevation minus the mean elevation of its control
    stratum (all controls, equal shares). Zero by construction at level 1."""
    elev_ctrl = controls.elevation.to_numpy()
    ctrl_mean = np.full(len(matched), np.nan)
    for lvl, info in zip((1, 2), levels):
        s = np.bincount(info["inverse"], weights=elev_ctrl, minlength=len(info["unique"]))
        here = lv == lvl
        ctrl_mean[here] = s[code[here]] / info["counts"][code[here]]
    delta = matched.elevation.to_numpy() - ctrl_mean
    rows = []
    for name, keep in [
        ("level1", lv == 1),
        ("level2", lv == 2),
        ("all_matched", np.ones(len(lv), bool)),
    ]:
        d = delta[keep]
        a = np.abs(d)
        rows.append(
            dict(
                sample=name,
                onsets=int(keep.sum()),
                mean_difference_m=float(d.mean()),
                median_abs_difference_m=float(np.median(a)),
                p90_abs_difference_m=float(np.quantile(a, 0.9)),
                max_abs_difference_m=float(a.max()),
                fraction_abs_gt_200m=float((a > 200).mean()),
                fraction_abs_gt_500m=float((a > 500).mean()),
            )
        )
    return delta, pd.DataFrame(rows)


def run(out: Path, year_block: int = 0) -> None:
    directory, fig_dir = output_dirs(out, year_block)
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    anchors = load_anchors(out)
    anchors["elevation"] = load_elevation(out)[anchors.cell.to_numpy()]
    values = load_values(out, anchors.id.to_numpy())
    is_compound = (anchors.kind == "compound").to_numpy()
    is_control = (anchors.kind == "nonhw_onset").to_numpy()
    compound_all = anchors[is_compound]
    quiet = quiet_flags(out, compound_all)
    compound = compound_all[quiet]
    controls = anchors[is_control]
    rows_compound = compound.index.to_numpy()
    rows_control = controls.index.to_numpy()

    level, levels, weights, parts = match(compound, controls, year_block)
    matched = compound[level > 0]
    lv = level[level > 0]
    code = np.where(lv == 1, levels[0]["code"][level > 0], levels[1]["code"][level > 0])
    n_controls = np.where(lv == 1, levels[0]["n"][level > 0], levels[1]["n"][level > 0])
    events = matched.event_id.to_numpy()
    rows_matched = matched.index.to_numpy()

    # ---- per-onset compound value, matched-control mean and valid-control count
    X, M, NC = {}, {}, {}
    for v in VARIABLES:
        X[v] = values[v][rows_matched].astype(float)
        M[v] = np.full(X[v].shape, np.nan)
        NC[v] = np.zeros(X[v].shape, np.int64)
        for j in range(len(HOURS)):
            xc = values[v][rows_control, j]
            ok = np.isfinite(xc)
            for lvl, info in zip((1, 2), levels):
                s = np.bincount(info["inverse"][ok], weights=xc[ok], minlength=len(info["unique"]))
                c = np.bincount(info["inverse"][ok], minlength=len(info["unique"]))
                here = lv == lvl
                NC[v][here, j] = c[code[here]]
                with np.errstate(invalid="ignore", divide="ignore"):
                    M[v][here, j] = s[code[here]] / c[code[here]]

    # ---- curves, matched differences and validity
    curve_rows, validity_rows, comparison_rows = [], [], []
    valid = {}
    for v in VARIABLES:
        valid[v] = np.isfinite(X[v]) & (NC[v] >= MIN_VALID_CONTROLS)
        for j, h in enumerate(HOURS):
            ok = valid[v][:, j]
            x, m, e = X[v][ok, j], M[v][ok, j], events[ok]
            base = dict(
                variable=v, hour=int(h), n_onsets=int(ok.sum()), n_events=int(len(np.unique(e)))
            )
            validity_rows.append(
                dict(
                    **base,
                    n_matched_onsets=len(matched),
                    skipped_compound_missing=int((~np.isfinite(X[v][:, j])).sum()),
                    skipped_fewer_than_5_valid_controls=int(
                        (np.isfinite(X[v][:, j]) & (NC[v][:, j] < MIN_VALID_CONTROLS)).sum()
                    ),
                )
            )
            spread = (
                dict(
                    median=float(np.median(x)),
                    q25=float(np.quantile(x, 0.25)),
                    q75=float(np.quantile(x, 0.75)),
                )
                if len(x)
                else dict(median=np.nan, q25=np.nan, q75=np.nan)
            )
            curve_rows.append(dict(kind="compound", **base, **describe(x, e, rng), **spread))
            curve_rows.append(dict(kind="matched_control", **base, **describe(m, e, rng)))
            d = describe(x - m, e, rng)
            curve_rows.append(dict(kind="difference", **base, **d))
            comparison_rows.append(
                dict(
                    design="matched",
                    variable=v,
                    hour=int(h),
                    difference=d["mean"],
                    ci95_lower=d["ci95_lower"],
                    ci95_upper=d["ci95_upper"],
                    p=d["p"],
                )
            )
    curves = pd.DataFrame(curve_rows)
    diff_rows = curves.kind == "difference"
    curves.loc[diff_rows, "p_bh"] = (
        curves[diff_rows].groupby("variable").p.transform(lambda p: bh(p.to_numpy()))
    )

    change_rows = []
    for v in VARIABLES:
        for kind, Y in [("compound", X[v]), ("matched_control", M[v])]:
            for j in range(1, len(HOURS)):
                ok = valid[v][:, j] & valid[v][:, j - 1]
                delta = Y[ok, j] - Y[ok, j - 1]
                change_rows.append(
                    dict(
                        kind=kind,
                        variable=v,
                        hour=int(HOURS[j]),
                        n_onsets=int(ok.sum()),
                        n_events=int(len(np.unique(events[ok]))),
                        **describe(delta, events[ok], rng),
                    )
                )
    changes = pd.DataFrame(change_rows)
    changes["p_bh"] = changes.groupby(["kind", "variable"]).p.transform(lambda p: bh(p.to_numpy()))

    # ---- criterion-only design (same onset rule, all controls, no matching)
    comp_events = compound.event_id.to_numpy()
    ctrl_cells = controls.cell.to_numpy()
    for v in VARIABLES:
        for j, h in enumerate(HOURS):
            x1 = values[v][rows_compound, j]
            x2 = values[v][rows_control, j]
            k1, k2 = np.isfinite(x1), np.isfinite(x2)
            comparison_rows.append(
                dict(
                    design="criterion_only",
                    variable=v,
                    hour=int(h),
                    **two_sample(
                        x1[k1].astype(float),
                        comp_events[k1],
                        x2[k2].astype(float),
                        ctrl_cells[k2],
                        rng,
                    ),
                )
            )
    original = out / "first_cg/tables/first_cg_compound_vs_nonHW_difference.csv"
    comparison = pd.DataFrame(comparison_rows)
    if original.exists():
        o = pd.read_csv(original)
        comparison = pd.concat(
            [
                comparison,
                o.assign(design="original")[
                    [
                        "design",
                        "variable",
                        "hour",
                        "difference",
                        "ci95_lower",
                        "ci95_upper",
                        "p",
                        "p_bh",
                    ]
                ],
            ],
            ignore_index=True,
        )
    else:
        print(f"Original Fig 7 table not found ({original}); comparison omits it")
    new = comparison.design != "original"
    comparison.loc[new, "p_bh"] = (
        comparison[new].groupby(["design", "variable"]).p.transform(lambda p: bh(p.to_numpy()))
    )

    # ---- sample accounting, weights and balance
    ess = float(weights.sum() ** 2 / np.sum(weights**2))
    counts = [
        ("compound_first_cg_all", len(compound_all), compound_all.event_id.nunique()),
        ("compound_same_onset_rule", len(compound), compound.event_id.nunique()),
        (
            "matched_level1_cell_month_slot",
            int((level == 1).sum()),
            compound[level == 1].event_id.nunique(),
        ),
        (
            "matched_level2_1deg_month_slot",
            int((level == 2).sum()),
            compound[level == 2].event_id.nunique(),
        ),
        (
            "dropped_no_stratum_with_5_controls",
            int((level == 0).sum()),
            compound[level == 0].event_id.nunique(),
        ),
        ("matched_total", len(matched), matched.event_id.nunique()),
    ]
    summary = pd.DataFrame(counts, columns=["sample", "onsets", "events"])
    summary["fraction_of_matched"] = summary.onsets / len(matched)
    summary.loc[~summary["sample"].str.startswith("matched"), "fraction_of_matched"] = np.nan
    control_stats = dict(
        nonhw_onsets=len(controls),
        controls_with_weight=int((weights > 0).sum()),
        controls_with_weight_both_levels=int(((parts[1] > 0) & (parts[2] > 0)).sum()),
        control_weight_sum=float(weights.sum()),
        control_kish_ess=ess,
    )
    summary.to_csv(directory / "matching_summary.csv", index=False)
    pd.DataFrame([control_stats]).to_csv(directory / "control_weights_summary.csv", index=False)
    elev_delta, elev_table = elevation_mismatch(matched, controls, lv, code, levels)
    elev_table.to_csv(directory / "elevation_mismatch.csv", index=False)
    pd.DataFrame(
        dict(
            id=matched.id.to_numpy(),
            event_id=events,
            cell=matched.cell.to_numpy(),
            level=lv,
            n_controls=n_controls,
            elevation_minus_control_mean_m=elev_delta,
        )
    ).to_parquet(directory / "matched_compound.parquet", index=False)
    used = weights > 0
    pd.DataFrame(
        dict(
            id=controls.id.to_numpy()[used],
            weight_level1=parts[1][used],
            weight_level2=parts[2][used],
            weight=weights[used],
        )
    ).to_parquet(directory / "control_weights.parquet", index=False)
    balance = smd_table(compound, controls, matched, weights)
    balance.to_csv(directory / "balance.csv", index=False)
    curves.to_csv(directory / "curve_summary.csv", index=False)
    changes.to_csv(directory / "adjacent_changes.csv", index=False)
    comparison.to_csv(directory / "difference_comparison.csv", index=False)
    pd.DataFrame(validity_rows).to_csv(directory / "validity_by_variable_hour.csv", index=False)
    dump(
        directory / "comparable_definition.json",
        dict(
            onset_rule=f"compound first CG kept only if its cell has no CG in the previous {QUIET_HOURS} hourly bins and t0 >= {QUIET_HOURS} h into the year (non-HW onset rule)",
            strata=f"calendar month of first_cg_time x UTC {SLOT_HOURS}-h slot of reference_time"
            + (f" x fixed {year_block}-year blocks from {FIRST_YEAR}" if year_block else ""),
            year_block=year_block,
            elevation=f"ERA5 surface geopotential / g from {ELEVATION_FILE.name}; reported in balance.csv and elevation_mismatch.csv, not matched on",
            level1=f"same ERA5 cell x month x slot, >= {MIN_CONTROLS} non-HW onsets",
            level2=f"otherwise fixed 1-degree box (floor(lat), floor(lon)) x month x slot using all non-HW onsets, >= {MIN_CONTROLS}",
            unmatched="dropped",
            weights="each matched onset gives total weight 1 to its stratum, shared equally; weights from both levels are summed",
            d_i=f"x_i minus the mean of non-missing controls in its stratum; computed only if x_i is present and >= {MIN_VALID_CONTROLS} controls are non-missing for that variable and hour; the level never changes by variable",
            adjacent_changes="onsets with valid d_i at both hours",
            uncertainty=f"cluster bootstrap over event_id, B={N_BOOT}, seed={SEED}; p from bootstrap SE (normal approximation); BH over 9 hours or 8 adjacent changes per variable",
            criterion_only="same onset rule, all controls, two-sample cluster bootstrap (event_id / cell), as the original Fig 7",
            **{
                k: (int(v) if isinstance(v, (int, np.integer)) else v)
                for k, v in control_stats.items()
            },
        ),
    )
    plot_curves(out, curves, changes, fig_dir)
    plot_differences(out, comparison, fig_dir)
    plot_balance(out, balance, fig_dir)
    if year_block in (0, PAPER_YEAR_BLOCK):
        plot_design_comparison(out)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.to_string(index=False))
        print(control_stats)
        print(balance.to_string(index=False))
        print(elev_table.to_string(index=False))
        print(
            comparison[
                (comparison.design == "matched") & (comparison.variable == "omega700")
            ].to_string(index=False)
        )
    print(f"Wrote {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--year-block",
        type=int,
        default=0,
        help="Sensitivity: also stratify both levels by fixed N-year blocks from 2006 "
        "(e.g. 5 -> 2006-10, 2011-15, 2016-20, 2021-25). Output goes to "
        "first_cg/comparable_yearblock<N>/ and never replaces the paper figures.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the figures from the existing tables of the selected design.",
    )
    args = parser.parse_args()
    if args.year_block < 0 or args.year_block > 20:
        parser.error("--year-block must be between 0 (off) and 20")
    if args.plot_only:
        replot(args.out, args.year_block)
    else:
        run(args.out, args.year_block)
