#!/usr/bin/env python3
"""Table S3: occurrence and intensity FE models refitted inside the EUCLID network core.

Full-domain refits are checked against the main analysis first; see docs/scripts.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as PolygonPath
from pyproj import Transformer
from scipy.special import expit
from scipy.stats import norm

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "pipeline"))
from fit_land_intensity import fit as fit_intensity
from fit_land_intensity import influence

from common.analysis_inputs import input_path
from common.config import RUN_DIR
from common.fe_logit import fit_absorbed_logit
from common.layout import sensitivity_dir

YEARS = list(range(2006, 2026))
MONTHS = list(range(4, 10))
# Core polygon vertices, EPSG:3035 (easting, northing) in metres, and the
# same vertices in geographic coordinates for a projection self-check.
CORE_VERTICES_3035 = [
    (5_000_000.0, 2_917_680.0),
    (5_000_000.0, 2_450_000.0),
    (4_000_000.0, 2_450_000.0),
    (4_000_000.0, 3_600_000.0),
    (4_499_165.0, 3_600_000.0),
]
CORE_VERTICES_LATLON = [
    (48.98557, 19.30259),
    (44.80960, 18.58908),
    (45.08301, 5.92751),
    (55.40315, 4.93068),
    (55.47339, 12.81671),
]
Z975 = float(norm.ppf(0.975))


# ---------------------------------------------------------------- core mask
def core_mask(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    to_laea = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
    vx, vy = to_laea.transform(
        [v[1] for v in CORE_VERTICES_LATLON], [v[0] for v in CORE_VERTICES_LATLON]
    )
    expected = np.asarray(CORE_VERTICES_3035)
    # Geographic vertices are rounded to 1e-5 degrees (about 1 m).
    if not (np.allclose(vx, expected[:, 0], atol=10) and np.allclose(vy, expected[:, 1], atol=10)):
        raise ValueError(f"Core vertices do not round-trip through EPSG:3035: {vx}, {vy}")
    x, y = to_laea.transform(longitude, latitude)
    polygon = PolygonPath(np.vstack([expected, expected[:1]]), closed=True)
    return polygon.contains_points(np.column_stack([x, y]))


def core_outline_latlon(points_per_edge: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Densified outline in lon/lat, for the diagnostic map."""
    to_geo = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)
    vertices = np.asarray(CORE_VERTICES_3035 + CORE_VERTICES_3035[:1])
    xs, ys = [], []
    for start, stop in zip(vertices[:-1], vertices[1:]):
        t = np.linspace(0, 1, points_per_edge, endpoint=False)
        xs.append(start[0] + t * (stop[0] - start[0]))
        ys.append(start[1] + t * (stop[1] - start[1]))
    lon, lat = to_geo.transform(
        np.concatenate(xs + [vertices[:1, 0]]), np.concatenate(ys + [vertices[:1, 1]])
    )
    return np.asarray(lon), np.asarray(lat)


# ---------------------------------------------------------- occurrence model
def load_daily(
    source: Path, cells: np.ndarray
) -> list[tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]]:
    daily = []
    for year in YEARS:
        with np.load(input_path(source, f"daily_{year}.npz")) as d:
            dates = pd.DatetimeIndex(d["dates"])
            keep = (dates.month >= MONTHS[0]) & (dates.month <= MONTHS[-1])
            daily.append(
                (
                    dates[keep],
                    d["hw"][keep][:, cells].astype(bool),
                    d["cg"][keep][:, cells].astype(bool),
                )
            )
        print("Loaded", year, flush=True)
    return daily


def occurrence(daily) -> tuple[pd.DataFrame, dict]:
    """Same estimator as report_warmseason_fe_margins.py on a subset of cells."""
    nc = daily[0][1].shape[1]
    nm = len(MONTHS)
    ny = len(daily)
    k = ny  # (ny - 1) year effects + beta
    ng = nc * nm
    cells = np.arange(nc)
    counts = np.zeros((ng, ny, 2), dtype=np.int64)
    successes = np.zeros_like(counts)
    for yi, (dates, hw, cg) in enumerate(daily):
        for mi, month in enumerate(MONTHS):
            mask = dates.month == month
            h = hw[mask]
            y = cg[mask]
            g = cells * nm + mi
            counts[g, yi, 1] = h.sum(0)
            counts[g, yi, 0] = len(h) - h.sum(0)
            successes[g, yi, 1] = (y & h).sum(0)
            successes[g, yi, 0] = (y & ~h).sum(0)
    n = counts.sum((1, 2))
    nh = counts[:, :, 1].sum(1)
    s = successes.sum((1, 2))
    retained = (nh > 0) & (nh < n) & (s > 0) & (s < n)
    c = counts[retained]
    sy = successes[retained]
    g, yr, h = np.nonzero(c)
    totals = c[g, yr, h].astype(float)
    yy = sy[g, yr, h].astype(float)
    h = h.astype(float)
    G = int(retained.sum())
    N = int(c.sum())
    fit = fit_absorbed_logit(g, yr, h, totals, yy, G, ny, 100, 1e-9)
    if not fit.converged:
        raise RuntimeError("Occurrence logit did not converge")

    w = fit.weights
    A = np.bincount(g, weights=w, minlength=G)
    Wgy = np.bincount(g * ny + yr, weights=w, minlength=G * ny).reshape(G, ny)
    B = np.column_stack([Wgy[:, 1:], np.bincount(g, weights=w * h, minlength=G)])
    C = np.zeros((k, k))
    C[: k - 1, : k - 1] = np.diag(Wgy[:, 1:].sum(0))
    C[: k - 1, k - 1] = np.bincount(yr, weights=w * h, minlength=ny)[1:]
    C[k - 1, : k - 1] = C[: k - 1, k - 1]
    C[k - 1, k - 1] = np.sum(w * h * h)
    schur = C - B.T @ (B / A[:, None])
    weights = c.sum(2).astype(float) / N
    gamma = np.r_[0.0, fit.year_effects]
    ga = np.zeros((G, 3))
    gb = np.zeros((k, 3))
    margins = []
    for j in [0, 1]:
        p = expit(fit.alpha[:, None] + gamma[None, :] + j * fit.beta)
        margins.append(float(np.sum(weights * p)))
        deriv = weights * p * (1 - p)
        ga[:, j] = deriv.sum(1)
        gb[: k - 1, j] = deriv.sum(0)[1:]
        gb[k - 1, j] = j * deriv.sum()
    gb[k - 1, 2] = 1.0
    vb = np.linalg.solve(schur, gb - B.T @ (ga / A[:, None]))
    va = (ga - B @ vb) / A[:, None]

    mapping = np.full(ng, -1, dtype=np.int64)
    mapping[retained] = np.arange(G)
    cell_scores = np.zeros((nc, 3))
    date_scores = []
    intersection = np.zeros((3, 3))
    for yi, (dates, hw, cg) in enumerate(daily):
        for mi, month in enumerate(MONTHS):
            keep = retained[cells * nm + mi]
            fi = mapping[cells[keep] * nm + mi]
            mask = dates.month == month
            hday = hw[mask][:, keep].astype(float)
            yday = cg[mask][:, keep].astype(float)
            residual = yday - expit(fit.alpha[fi][None, :] + gamma[yi] + fit.beta * hday)
            vy = vb[yi - 1] if yi > 0 else np.zeros(3)
            infl = (
                va[fi][None, :, :] + vy[None, None, :] + hday[:, :, None] * vb[k - 1]
            ) * residual[:, :, None]
            cell_scores[keep] += infl.sum(0)
            date_scores.append(infl.sum(1))
            flat = infl.reshape(-1, 3)
            intersection += flat.T @ flat
    ds = np.vstack(date_scores)
    active = retained.reshape(nc, nm).any(1)
    common = (N - 1) / (N - (G + k))
    gc = int(active.sum())
    gd = len(ds)
    covariance = (
        common * gc / (gc - 1) * (cell_scores[active].T @ cell_scores[active])
        + common * gd / (gd - 1) * (ds.T @ ds)
        - common * N / (N - 1) * intersection
    )
    if not np.all(np.linalg.eigvalsh(covariance) > 0):
        raise RuntimeError("Occurrence covariance is not positive definite")

    p0, p1 = margins
    rows = []
    for name, value, gradient, logscale in [
        ("p_nonheatwave", p0, [1.0, 0, 0], False),
        ("p_heatwave", p1, [0.0, 1, 0], False),
        ("probability_difference", p1 - p0, [-1.0, 1, 0], False),
        ("occurrence_ratio", p1 / p0, [-1 / p0, 1 / p1, 0], True),
        ("odds_ratio", float(np.exp(fit.beta)), [0.0, 0, 1], True),
    ]:
        gradient = np.asarray(gradient)
        se = float(np.sqrt(gradient @ covariance @ gradient))
        if logscale:
            lower, upper = np.exp(np.log(value) + np.array([-1, 1]) * Z975 * se)
        else:
            lower, upper = value + np.array([-1, 1]) * Z975 * se
        rows.append(
            dict(
                metric=name,
                estimate=value,
                ci95_lower=lower,
                ci95_upper=upper,
                se_on_log_scale=se if logscale else np.nan,
                se=se * value if logscale else se,
            )
        )
    sample = dict(
        land_cells=nc,
        original_records=int(n.sum()),
        heatwave_records=int(nh.sum()),
        retained_strata=G,
        retained_records=N,
        retained_heatwave_records=int(c[:, :, 1].sum()),
        cell_clusters=gc,
        date_clusters=gd,
        heatwave_logit_coefficient=float(fit.beta),
        heatwave_coefficient_two_way_cluster_se=float(np.sqrt(covariance[2, 2])),
        heatwave_coefficient_p=float(2 * norm.sf(abs(fit.beta / np.sqrt(covariance[2, 2])))),
    )
    return pd.DataFrame(rows), sample


# ----------------------------------------------------------- intensity model
def intensity(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Same estimator as fit_land_intensity.py; quintiles q are taken as given."""
    strata = df.cell.to_numpy() * 12 + df.month.to_numpy()
    _, gi = np.unique(strata, return_inverse=True)
    n = np.bincount(gi)
    s = np.bincount(gi, weights=df.cg)
    retain = ((s > 0) & (s < n))[gi]
    df = df.loc[retain].reset_index(drop=True)
    _, g = np.unique(strata[retain], return_inverse=True)
    q = df.q.to_numpy()
    if set(np.unique(q)) != {1, 2, 3, 4, 5}:
        raise RuntimeError("Not every heatwave-intensity quintile is present")
    present_years, year = np.unique(df.year.to_numpy(), return_inverse=True)
    ky = len(present_years)  # columns 0..ky-2 are years, ky-1 is duration
    duration = df.duration.to_numpy(float)
    duration = (duration - duration.mean()) / duration.std()
    nobs = len(df)
    row = np.arange(nobs)

    from scipy import sparse

    def design(ordered: bool = False):
        kq = 1 if ordered else 4
        r = [row[year > 0], row]
        c = [year[year > 0] - 1, np.full(nobs, ky - 1)]
        v = [np.ones(np.sum(year > 0)), duration]
        if ordered:
            r.append(row)
            c.append(np.full(nobs, ky))
            v.append(q.astype(float) - 1)
        else:
            r.append(row[q > 1])
            c.append(ky + q[q > 1] - 2)
            v.append(np.ones(np.sum(q > 1)))
        return sparse.csr_matrix(
            (np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(nobs, ky + kq)
        )

    z = design()
    y = df.cg.to_numpy(float)
    alpha, coef, a, b, schur, resid, _ = fit_intensity(g, z, y)
    event_codes, eg = np.unique(df.event_id, return_inverse=True)
    ga = np.zeros((len(a), 9))
    gb = np.zeros((len(coef), 9))
    margins = []
    observed_q = np.where(q == 1, 0, coef[ky + np.maximum(q - 2, 0)])
    base = alpha[g] + z @ coef - observed_q
    nuisance = z[:, :ky]
    for j in range(5):
        p = expit(base + (0 if j == 0 else coef[ky - 1 + j]))
        margins.append(p.mean())
        derivative = p * (1 - p) / nobs
        ga[:, j] = np.bincount(g, weights=derivative, minlength=len(a))
        gb[:ky, j] = np.asarray(nuisance.T @ derivative).ravel()
        if j:
            gb[ky - 1 + j, j] = derivative.sum()
    gb[ky:, 5:] = np.eye(4)
    infl = influence(g, z, a, b, schur, resid, ga, gb)
    scores = np.column_stack([np.bincount(eg, weights=infl[:, j]) for j in range(9)])
    ne = len(event_codes)
    covariance = scores.T @ scores * ne / (ne - 1)
    se = np.sqrt(np.diag(covariance))
    margins = np.asarray(margins)
    diff = margins[4] - margins[0]
    dse = float(np.sqrt(covariance[4, 4] + covariance[0, 0] - 2 * covariance[4, 0]))
    table = pd.DataFrame(
        dict(
            q=np.arange(1, 6),
            n=np.bincount(q, minlength=6)[1:],
            adjusted_probability=margins,
            se=se[:5],
            ci95_lower=margins - 1.96 * se[:5],
            ci95_upper=margins + 1.96 * se[:5],
        )
    )
    del infl

    zo = design(True)
    ao, co, aa, bb, ss, rr, _ = fit_intensity(g, zo, y)
    grad_a = np.zeros((len(aa), 1))
    grad_b = np.zeros((len(co), 1))
    grad_b[-1] = 1
    oi = influence(g, zo, aa, bb, ss, rr, grad_a, grad_b)[:, 0]
    oscore = np.bincount(eg, weights=oi)
    ose = float(np.sqrt(np.sum(oscore**2) * ne / (ne - 1)))
    beta = float(co[-1])
    summary = dict(
        retained_n=nobs,
        retained_strata=int(g.max()) + 1,
        regional_event_clusters=ne,
        years_present=int(ky),
        q5_minus_q1=float(diff),
        q5_minus_q1_se=dse,
        q5_minus_q1_ci95_lower=float(diff - 1.96 * dse),
        q5_minus_q1_ci95_upper=float(diff + 1.96 * dse),
        q5_over_q1=float(margins[4] / margins[0]),
        ordered_beta=beta,
        ordered_beta_se=ose,
        ordered_or=float(np.exp(beta)),
        ordered_or_ci95_lower=float(np.exp(beta - 1.96 * ose)),
        ordered_or_ci95_upper=float(np.exp(beta + 1.96 * ose)),
        ordered_p=float(2 * norm.sf(abs(beta / ose))),
    )
    return table, summary


# ------------------------------------------------------------------ checks
def check_occurrence(full: pd.DataFrame, out: Path) -> None:
    saved = pd.read_csv(out / "occurrence/tables/adjusted_effects_95CI.csv").set_index("metric")
    mine = full.set_index("metric")
    for column in ["estimate", "ci95_lower", "ci95_upper"]:
        if not np.allclose(mine.loc[saved.index, column], saved[column], rtol=1e-6, atol=0):
            raise AssertionError(
                f"Full-domain occurrence {column} does not reproduce the main analysis"
            )
    print("Full-domain occurrence margins reproduce adjusted_effects_95CI.csv", flush=True)


def check_intensity(table: pd.DataFrame, summary: dict, out: Path) -> None:
    saved = pd.read_csv(out / "intensity/tables/quintile_adjusted.csv")
    if not np.allclose(
        table.adjusted_probability, saved.adjusted_probability, rtol=1e-6, atol=0
    ) or not np.allclose(table.se, saved.se, rtol=1e-6, atol=0):
        raise AssertionError(
            "Full-domain intensity quintiles do not reproduce quintile_adjusted.csv"
        )
    diagnostics = json.loads((out / "intensity/tables/quintile_diagnostics.json").read_text())
    for key in ["q5_minus_q1", "ordered_beta", "ordered_beta_se"]:
        if not np.isclose(summary[key], diagnostics[key], rtol=1e-6, atol=0):
            raise AssertionError(
                f"Full-domain intensity {key} does not reproduce quintile_diagnostics.json"
            )
    print(
        "Full-domain intensity model reproduces quintile_adjusted.csv and quintile_diagnostics.json",
        flush=True,
    )


# ------------------------------------------------------------------ outputs
def plot_mask(latitude, longitude, core, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lon, lat = core_outline_latlon()
    fig, ax = plt.subplots(figsize=(5, 5))
    # Square markers about one cell wide; sub-pixel dots alias into stripes.
    ax.scatter(
        longitude[~core],
        latitude[~core],
        s=1.0,
        marker="s",
        color="0.8",
        linewidths=0,
        rasterized=True,
    )
    ax.scatter(
        longitude[core],
        latitude[core],
        s=1.0,
        marker="s",
        color="#1b9e77",
        linewidths=0,
        rasterized=True,
    )
    ax.plot(lon, lat, color="k", lw=0.8)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_aspect(1 / np.cos(np.deg2rad(50)))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=RUN_DIR, help="Main-analysis run directory.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory (default: <sensitivity dir of the run>/euclid_core).",
    )
    args = parser.parse_args()
    out = args.out
    target = args.output or sensitivity_dir(out) / "euclid_core"
    target.mkdir(parents=True, exist_ok=True)

    with np.load(input_path(out, "grids.npz")) as grid:
        ilat, ilon = np.unravel_index(grid["cg_ids"], grid["cg_land"].shape)
        latitude = grid["cg_latitude"][ilat]
        longitude = grid["cg_longitude"][ilon]
    core = core_mask(latitude, longitude)
    core_cells = np.flatnonzero(core)
    print(
        f"EUCLID core: {core.sum():,} of {core.size:,} land cells "
        f"({latitude[core].min():.2f}–{latitude[core].max():.2f}°N, "
        f"{longitude[core].min():.2f}–{longitude[core].max():.2f}°E)",
        flush=True,
    )
    pd.DataFrame(
        dict(cell_id=core_cells, latitude=latitude[core], longitude=longitude[core])
    ).to_csv(target / "core_cells.csv", index=False)
    plot_mask(latitude, longitude, core, target / "core_mask.png")

    # Occurrence: full domain (validation) then core.
    effects, samples = [], []
    for domain, cells in [("full", np.arange(core.size)), ("core", core_cells)]:
        table, sample = occurrence(load_daily(out, cells))
        if domain == "full":
            check_occurrence(table, out)
        effects.append(table.assign(domain=domain))
        samples.append(dict(domain=domain, **sample))
    effects = pd.concat(effects)[
        ["domain", "metric", "estimate", "ci95_lower", "ci95_upper", "se", "se_on_log_scale"]
    ]
    effects.to_csv(target / "occurrence_effects.csv", index=False)
    pd.DataFrame(samples).to_csv(target / "occurrence_sample.csv", index=False)

    # Intensity: full domain (validation) then core, full-domain quintile edges.
    sample = pd.read_parquet(out / "intensity/data/intensity_sample.parquet")
    quintiles, summaries = [], []
    for domain, rows in [
        ("full", np.ones(len(sample), dtype=bool)),
        ("core", core[sample.cell.to_numpy()]),
    ]:
        table, summary = intensity(sample.loc[rows].reset_index(drop=True))
        if domain == "full":
            check_intensity(table, summary, out)
        quintiles.append(table.assign(domain=domain))
        summaries.append(dict(domain=domain, input_n=int(rows.sum()), **summary))
    quintiles = pd.concat(quintiles)[
        ["domain", "q", "n", "adjusted_probability", "se", "ci95_lower", "ci95_upper"]
    ]
    quintiles.to_csv(target / "intensity_quintiles.csv", index=False)
    summaries = pd.DataFrame(summaries)
    summaries.to_csv(target / "intensity_summary.csv", index=False)

    # Compact full-vs-core comparison for the manuscript.
    rows = []
    for domain in ["full", "core"]:
        e = effects[effects.domain == domain].set_index("metric")
        sm = next(s for s in samples if s["domain"] == domain)
        it = summaries.set_index("domain").loc[domain]
        qt = quintiles[quintiles.domain == domain].set_index("q")
        rows.append(
            dict(
                domain=domain,
                land_cells=sm["land_cells"],
                occurrence_retained_records=sm["retained_records"],
                p_cg_nonheatwave=e.loc["p_nonheatwave", "estimate"],
                p_cg_heatwave=e.loc["p_heatwave", "estimate"],
                occurrence_ratio=e.loc["occurrence_ratio", "estimate"],
                occurrence_ratio_ci95=f"{e.loc['occurrence_ratio', 'ci95_lower']:.3f}–{e.loc['occurrence_ratio', 'ci95_upper']:.3f}",
                probability_difference=e.loc["probability_difference", "estimate"],
                probability_difference_ci95=f"{e.loc['probability_difference', 'ci95_lower']:.4f}–{e.loc['probability_difference', 'ci95_upper']:.4f}",
                odds_ratio=e.loc["odds_ratio", "estimate"],
                odds_ratio_ci95=f"{e.loc['odds_ratio', 'ci95_lower']:.3f}–{e.loc['odds_ratio', 'ci95_upper']:.3f}",
                intensity_retained_n=int(it.retained_n),
                intensity_event_clusters=int(it.regional_event_clusters),
                p_cg_q1=qt.loc[1, "adjusted_probability"],
                p_cg_q5=qt.loc[5, "adjusted_probability"],
                q5_minus_q1=it.q5_minus_q1,
                q5_minus_q1_ci95=f"{it.q5_minus_q1_ci95_lower:.4f}–{it.q5_minus_q1_ci95_upper:.4f}",
                ordered_or_per_quintile=it.ordered_or,
                ordered_or_ci95=f"{it.ordered_or_ci95_lower:.3f}–{it.ordered_or_ci95_upper:.3f}",
            )
        )
    comparison = pd.DataFrame(rows)
    comparison.to_csv(target / "full_vs_core.csv", index=False)

    definition = dict(
        core_polygon_epsg3035_easting_northing_m=CORE_VERTICES_3035,
        core_polygon_lat_lon=CORE_VERTICES_LATLON,
        membership="CG land-cell centre inside the polygon in EPSG:3035 (edges straight in ETRS89-LAEA)",
        core_land_cells=int(core.sum()),
        full_land_cells=int(core.size),
        occurrence_model="Unchanged from the main analysis (report_warmseason_fe_margins.py): cell-month + year FE logit, "
        "retention filters re-applied within the core, two-way cell + UTC-date CR1 delta-method CIs",
        intensity_model="Unchanged from fit_land_intensity.py: categorical and ordered quintile FE logits, regional-event "
        "CR1 clusters; quintile edges fixed at the full-domain edges; events crossing the core boundary keep only "
        "their in-core cell-days",
        validation="Full-domain refits reproduce the saved main-analysis margins, CIs and intensity estimates (rtol 1e-6)",
    )
    (target / "definition.json").write_text(
        json.dumps(definition, indent=2, ensure_ascii=False) + "\n"
    )
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(comparison.T.to_string(header=False), flush=True)
    print(f"Wrote {target}", flush=True)


if __name__ == "__main__":
    main()
