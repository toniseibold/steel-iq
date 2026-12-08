"""Reproducible figures for the standard, CBAM and forced-primary experiment sets.

Run with ``python -m steelo.adapters.dataprocessing.postprocessing.scenario_story_analysis
cluster/results_11_23``. Intermediate tables are cached per immutable simulation.
"""

from __future__ import annotations

from .figure_export import save_figure

import argparse
import html
import json
from os.path import relpath
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pycountry
from matplotlib.lines import Line2D

from . import cbam_scenario_comparison as cbam
from . import europe_scenario_post_analysis as europe
from . import world_scenario_analysis as world
from .route_classification import technology_route_label

YEARS = tuple(range(2025, 2061))
FRONTIER_YEARS = (2050, 2060)
PAPER_FRONTIER_FIGURES = (
    "combined_average_iron_cost_frontiers.png",
    "combined_iron_cost_with_annualized_support_frontiers.png",
    "combined_annualized_support_frontiers.png",
    "forced_project_npv_gaps_by_investment_year.png",
)
CURVES = {
    ("dri", "eu"): ("Any primary — EU iron", "#7f2704", "o", "-"),
    ("dri", "global"): ("Any primary — any-origin iron", "#d95f0e", "s", "--"),
    ("h2_dri", "eu"): ("H₂-DRI — EU", "#006d2c", "o", "-"),
    ("h2_dri", "global"): ("H₂-DRI — global", "#41ab5d", "s", "--"),
}


def resolve_scenario(parent: Path, index: int, source: str) -> europe.ScenarioInput:
    completed = europe._completed_run(parent)
    if completed is None:
        raise FileNotFoundError(f"No completed simulation in {parent}")
    status = parent / "live/exit_status"
    if status.exists() and status.read_text().strip() != "0":
        raise ValueError(f"Nonzero exit status in {parent}")
    run, plants = completed
    return europe.ScenarioInput(index, europe.SCENARIO_TITLES[index], source, run, plants)


def demand_from_trade(run: Path) -> pd.DataFrame:
    """Use model demand (after integer-kt input conversion), once per destination."""
    records = []
    for year in YEARS:
        trade = pd.read_csv(
            run / f"TM/steel_trade_allocations_{year}.csv",
            usecols=[
                "commodity",
                "destination_type",
                "destination_id",
                "destination_location",
                "demand_at_destination",
            ],
        )
        demand = trade[trade.commodity.eq("steel") & trade.destination_type.eq("DemandCenter")].copy()
        demand["iso3"] = demand.destination_location.map(europe._trade_location_iso3)
        if demand.iso3.eq("").any():
            raise ValueError(f"Unresolved demand country: {run}, {year}")
        demand = demand[demand.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
        if demand.groupby("destination_id").demand_at_destination.nunique().gt(1).any():
            raise ValueError("Inconsistent demand reported for a destination")
        tonnes = demand.drop_duplicates("destination_id").demand_at_destination.sum()
        records.append(dict(year=year, steel_demand_t=tonnes, steel_demand_mt=tonnes / 1e6))
    return pd.DataFrame(records)


def extract(scenario: europe.ScenarioInput, cache: Path, refresh: bool) -> dict[str, pd.DataFrame]:
    destination = cache / scenario.run_dir.parent.name
    destination.mkdir(parents=True, exist_ok=True)
    names = ("production", "trade_flows", "trade_summary", "supply", "portfolio", "world_iron", "demand")
    stamp = {
        "run": str(scenario.run_dir),
        "size": scenario.plants_csv.stat().st_size,
        "mtime": scenario.plants_csv.stat().st_mtime_ns,
        "schema": 1,
    }
    manifest = destination / "cache.json"
    if not refresh and manifest.exists() and json.loads(manifest.read_text()) == stamp:
        if all((destination / f"{name}.csv").exists() for name in names):
            return {name: pd.read_csv(destination / f"{name}.csv") for name in names}
    print(f"Extracting {scenario.run_dir.parent.name}", flush=True)
    production = europe.load_production_matrix([scenario], YEARS)
    flows, trade = europe.collect_europe_trade([scenario])
    demand = demand_from_trade(scenario.run_dir)
    supply = europe.calculate_primary_iron_self_sufficiency(production, demand)
    supply = europe.add_primary_steel_demand_coverage(supply, production, trade)
    tables = dict(
        production=production,
        trade_flows=flows,
        trade_summary=trade,
        supply=supply,
        portfolio=europe.load_europe_technology_portfolio([scenario]),
        demand=demand,
        world_iron=world.calculate_global_iron_production_by_technology(
            world.ScenarioRun(scenario.index, scenario.title, scenario.run_dir, scenario.plants_csv)
        ),
    )
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    manifest.write_text(json.dumps(stamp, indent=2))
    return tables


def save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def standard_figures(
    tables: dict[str, pd.DataFrame],
    output: Path,
    *,
    quadrant: bool = False,
    reference: pd.DataFrame | None = None,
    trade_limits=None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    grid = cbam.SCENARIO_GRID if quadrant else europe.DEFAULT_SCENARIO_GRID
    europe.plot_production_matrices(
        tables["production"][tables["production"].year.isin(cbam.PRODUCTION_YEARS)],
        cbam.PRODUCTION_YEARS,
        output / "europe_production_matrices.png",
        scenario_grid=grid,
        colour_reference=None if reference is None else reference[reference.year.isin(cbam.PRODUCTION_YEARS)],
    )
    europe.plot_net_trade_matrix(
        tables["trade_summary"],
        cbam.TRADE_YEARS,
        output / "europe_net_trade_scenario_matrix.png",
        scenario_grid=grid,
        y_limits=trade_limits,
    )
    europe.plot_primary_iron_self_sufficiency_matrix(
        tables["supply"], output / "europe_primary_iron_self_sufficiency_scenario_matrix.png", scenario_grid=grid
    )
    if not quadrant:
        for product in ("iron", "steel"):
            europe.plot_europe_technology_capacity_matrix(
                tables["portfolio"],
                cbam.TRADE_YEARS,
                product,
                output / f"europe_{product}_capacity_by_technology_scenario_matrix.png",
            )
        world.plot_global_iron_production_by_technology(
            tables["world_iron"], output / "world_iron_production_by_technology_scenario_matrix.png"
        )
        partners = europe.aggregate_trade_partners(tables["trade_flows"])
        europe.plot_trade_partner_matrix(partners, 2060, output / "europe_trade_partners_2060_scenario_matrix.png")


def compare_cbam(tables: dict[str, pd.DataFrame], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    production, trade, supply = (tables[name] for name in ("production", "trade_summary", "supply"))
    limits = cbam.trade_y_limits(trade)
    for label, folder in [("No CBAM", "no_cbam"), ("CBAM", "with_cbam")]:
        selected = {name: table[table.variant.eq(label)].drop(columns="variant") for name, table in tables.items()}
        standard_figures(selected, output / folder, quadrant=True, reference=production, trade_limits=limits)
    delta = cbam.production_difference(production)
    delta.to_csv(output / "production_cbam_minus_no_cbam.csv", index=False)
    cbam.plot_production_difference(
        delta[delta.year.isin(cbam.PRODUCTION_YEARS)], output / "production_cbam_minus_no_cbam.png"
    )
    cbam.plot_trade_comparison(trade, output / "net_trade_cbam_comparison.png")
    cbam.plot_supply_comparison(supply, output / "primary_supply_cbam_comparison.png")
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    for axis, index in zip(axes.flat, cbam.SCENARIO_ORDER):
        for metric, colour, label in [
            ("iron_production_mt", "#1f78b4", "Iron"),
            ("steel_primary_mt", "#636363", "Primary steel"),
            ("steel_secondary_mt", "#b2df8a", "Secondary steel"),
        ]:
            for variant, style in [("No CBAM", "--"), ("CBAM", "-")]:
                data = production[production.scenario_index.eq(index) & production.variant.eq(variant)]
                axis.plot(data.year, data[metric], color=colour, linestyle=style, label=f"{label} · {variant}")
        axis.set_title(europe.SCENARIO_TITLES[index])
        axis.set_ylabel("Production [Mt/a]")
        axis.grid(alpha=0.25)
    axes[0, 0].set_ylim(
        0, production[["iron_production_mt", "steel_primary_mt", "steel_secondary_mt"]].max().max() * 1.07
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("EU+EFTA+UK production: CBAM versus no CBAM")
    fig.tight_layout(rect=(0, 0.09, 1, 0.96))
    save(fig, output / "production_cbam_comparison_timeseries.png")


def forced_projects(run: Path, family: str) -> pd.DataFrame:
    """Read construction-time NPVs once per forced furnace, including downstream EAFs."""
    folder = run / "data" / ("primary_steel_policy" if family == "dri" else "h2_dri_quota")
    frames = []
    if family == "dri":
        paths = sorted(folder.glob("capacity_projects_*.csv"))
    else:
        paths = [p for p in (folder / "forced_projects.csv", folder / "forced_eaf_projects.csv") if p.exists()]
    for path in paths:
        data = pd.read_csv(path)
        if data.empty:
            continue
        if family == "dri":
            data = data.rename(
                columns={"baseline_npv_usd": "project_npv_usd", "indicative_support_npv_usd": "support_gap_usd"}
            )
        else:
            data = data.rename(
                columns={"latest_npv_usd": "project_npv_usd", "indicative_policy_support_npv_usd": "support_gap_usd"}
            )
            if path.name == "forced_eaf_projects.csv":
                data["technology"] = "EAF"
                data["chosen_reductant"] = ""
                data["support_gap_usd"] = (-data.project_npv_usd).clip(lower=0)
        if not np.isfinite(data[["project_npv_usd", "support_gap_usd"]].to_numpy()).all():
            raise ValueError(f"Missing project NPV: {path}")
        if not np.allclose(data.support_gap_usd, (-data.project_npv_usd).clip(lower=0)):
            raise ValueError(f"Recorded gap differs from max(0, -NPV): {path}")
        data["project_record"] = str(path)
        frames.append(data)
    if not frames:
        return pd.DataFrame(
            columns=[
                "furnace_group_id",
                "planning_year",
                "operation_start_year",
                "technology",
                "capacity_t",
                "project_npv_usd",
                "support_gap_usd",
            ]
        )
    projects = pd.concat(frames, ignore_index=True)
    if projects.furnace_group_id.duplicated().any():
        raise ValueError(f"Duplicate forced project records in {run}")
    projects["product"] = np.where(projects.technology.str.startswith(("EAF", "BOF")), "steel", "iron")
    return projects


def compliance(run: Path, family: str, year: int, share: float) -> dict:
    if family == "dri":
        folder = run / "data/primary_steel_policy"
        final = pd.read_csv(folder / f"final_compliance_{year}.csv").iloc[0]
        lp = pd.read_csv(folder / f"compliance_{year}.csv").iloc[0]
        demand = float(lp.steel_demand_t)
        achieved = float(final.final_credited_primary_steel_t)
        target = float(final.required_primary_steel_t)
    else:
        table = pd.read_csv(run / "data/h2_dri_quota/eu_h2_dri_quota_summary.csv")
        final = table[table.year.eq(year)].iloc[0]
        demand = float(final.eu_steel_demand_t)
        achieved = float(final.quota_h2_dri_delivered_to_eu_eaf_t / final.quota_iron_per_steel)
        target = float(final.quota_production_target_t / final.quota_iron_per_steel)
    if not np.isclose(target, share * demand, atol=1):
        raise ValueError(f"Target demand mismatch: {run}, {year}")
    shortfall = max(0.0, target - achieved)
    return dict(
        eu_steel_demand_t=demand,
        target_steel_equivalent_t=target,
        achieved_steel_equivalent_t=achieved,
        achieved_share=achieved / demand,
        shortfall_t=shortfall,
        material_shortfall=shortfall > max(1.0, 0.001 * target),
    )


def frontier_plot(
    data: pd.DataFrame, output: Path, metric: str, ylabel: str, title: str, note: str, scale: float = 1.0
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2), sharey=True)
    for axis, year in zip(axes, FRONTIER_YEARS):
        for (family, scope), (label, colour, marker, style) in CURVES.items():
            selected = data[data.family.eq(family) & data.scope.eq(scope) & data.year.eq(year)].set_index("share")
            selected = selected.reindex([0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]).rename_axis("share").reset_index()
            axis.plot(
                selected.share * 100,
                selected[metric] / scale,
                color=colour,
                linestyle=style,
                linewidth=1.7,
                label=label,
            )
            for unmet, points in selected.groupby("material_shortfall"):
                axis.scatter(
                    points.share * 100,
                    points[metric] / scale,
                    color=colour,
                    marker=marker,
                    facecolors="white" if unmet else colour,
                    zorder=4,
                    s=45,
                )
        axis.set_title(str(year))
        axis.set_xticks([2, 5, 10, 15, 20, 25, 30])
        axis.set_xlabel("Requested quota share of EU+EFTA+UK steel demand [%]")
        axis.grid(alpha=0.25)
    # Set shared limits after both years to avoid freezing autoscaling early.
    axes[0].set_ylim(0, max(float(data[metric].max() / scale) * 1.07, 1.0))
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#555555", marker="o", markerfacecolor="white", linestyle="none"))
    labels.append("Hollow marker: >0.1% of target unmet")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.13), ncol=2, frameon=False)
    fig.suptitle(title + "\nAsymmetric EC-W · EU CBAM on · quotas from 2035", fontsize=14)
    fig.text(0.5, 0.025, note, ha="center", va="bottom", fontsize=9)
    fig.tight_layout(rect=(0, 0.30, 1, 0.94))
    save(fig, output)


def combined_frontiers(root: Path, output: Path, *, allow_incomplete: bool = False) -> None:
    output.mkdir(parents=True, exist_ok=True)
    baseline_provenance = json.loads((root / "std/master_input_1/live/provenance.json").read_text())
    records, project_tables, manifest, annual = [], [], [], []
    for family in ("dri", "h2_dri"):
        for parent in sorted((root / family).iterdir()):
            # Sensitivity runs belong in their explicit paired comparison, not
            # the original four-curve experiment grid.
            if parent.name.startswith("div-h2dri_"):
                continue
            if not parent.is_dir() or not list(parent.glob("sim_*")):
                continue
            run, _ = europe._completed_run(parent) or (None, None)
            if run is None:
                if allow_incomplete:
                    continue
                raise ValueError(f"Incomplete run: {parent}")
            cfg = json.loads((run / "simulation_config.json").read_text())
            policy = cfg["primary_steel_policy" if family == "dri" else "h2_dri_quota"]
            if not policy["enabled"]:
                raise ValueError(f"Policy-disabled run in frontier: {parent}")
            scope = (
                ("eu" if policy["iron_origin"] == "eu" else "global") if family == "dri" else policy["candidate_scope"]
            )
            share = float(policy["demand_share"])
            provenance = json.loads((parent / "live/provenance.json").read_text())
            if provenance["master_excel_sha256"] != baseline_provenance["master_excel_sha256"]:
                raise ValueError(f"Workbook differs from standard baseline: {parent}")
            changed = [
                k
                for k, v in baseline_provenance["source_sha256"].items()
                if "/postprocessing/" not in k and provenance["source_sha256"].get(k) != v
            ]
            if changed:
                raise ValueError(f"Model source differs from baseline: {parent}: {changed}")
            projects = forced_projects(run, family)
            projects["family"], projects["scope"], projects["share"] = family, scope, share
            projects["run_dir"] = str(run)
            if not projects.empty:
                project_tables.append(projects)
            manifest.append(
                dict(
                    family=family,
                    scope=scope,
                    share=share,
                    start_year=policy["start_year"],
                    run_dir=str(run),
                    master_excel_sha256=provenance["master_excel_sha256"],
                )
            )
            for year in range(int(policy["start_year"]), 2061):
                active = projects[projects.operation_start_year.le(year)]
                record = dict(
                    family=family,
                    scope=scope,
                    share=share,
                    year=year,
                    curve=CURVES[family, scope][0],
                    recorded_support_gap_usd=active.support_gap_usd.sum(),
                    iron_support_gap_usd=active.loc[
                        active.get("product", pd.Series(index=active.index, dtype=str)).eq("iron"), "support_gap_usd"
                    ].sum(),
                    steel_support_gap_usd=active.loc[
                        active.get("product", pd.Series(index=active.index, dtype=str)).eq("steel"), "support_gap_usd"
                    ].sum(),
                    forced_projects=len(active),
                    **compliance(run, family, year, share),
                )
                annual.append(record)
                if year in FRONTIER_YEARS:
                    records.append(record)
    data = pd.DataFrame(records)
    if data.duplicated(["family", "scope", "share", "year"]).any():
        raise ValueError("Duplicate frontier runs")
    expected = {
        (family, scope, share, year)
        for family, scope in CURVES
        for share in [0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
        for year in FRONTIER_YEARS
    }
    observed = set(map(tuple, data[["family", "scope", "share", "year"]].to_numpy()))
    if observed - expected or (not allow_incomplete and observed != expected):
        raise ValueError("Incomplete experiment grid")
    data.to_csv(output / "combined_support_frontiers.csv", index=False)
    pd.DataFrame(annual).to_csv(output / "annual_support_and_compliance.csv", index=False)
    pd.concat(project_tables, ignore_index=True).to_csv(output / "forced_project_support_ledger.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "run_manifest.csv", index=False)
    note = (
        "Sum of max(0, −project NPV) for forced ironmaking + steelmaking commissioned by the stated year, including replacements.\n"
        "NPVs retain their investment-year valuation dates; this sum is not a common-date NPV or an annual subsidy budget.\n"
        "Project NPVs cover forecast lifetimes, including years after the stated year.\n"
        "Excludes retained-plant support and adjustments for realised losses after investment."
    )
    frontier_plot(
        data,
        output / "combined_recorded_npv_support_frontiers.png",
        "recorded_support_gap_usd",
        "Cumulative recorded project support gaps [USD billion]",
        "Forced primary production: recorded project NPV gaps",
        note,
        scale=1e9,
    )
    frontier_plot(
        data,
        output / "combined_ironmaking_npv_support_frontiers.png",
        "iron_support_gap_usd",
        "Cumulative recorded ironmaking support gaps [USD billion]",
        "Forced primary production: ironmaking project NPV gaps",
        note.replace("ironmaking + steelmaking", "ironmaking") + "\nExcludes downstream EAF/BOF support.",
        scale=1e9,
    )
    data["achieved_pct"] = data.achieved_share * 100
    frontier_plot(
        data,
        output / "combined_achieved_quota_shares.png",
        "achieved_pct",
        "Achieved qualifying volume / regional steel demand [%]",
        "Requested versus achieved qualifying primary supply",
        "Any primary: credited primary-derived steel made in Europe (exports allowed).\n"
        "H₂-DRI: eligible iron delivered to European EAFs, converted to steel equivalent; not necessarily final European consumption.",
    )
    # Destination-independent project inventory exposes technology and country concentration.
    projects = pd.concat(project_tables, ignore_index=True)
    if "chosen_reductant" in projects:
        projects["reductant"] = projects.get("reductant", pd.Series(index=projects.index, dtype=str)).fillna(
            projects.chosen_reductant
        )
    projects["reductant"] = projects.reductant.fillna("")
    projects.groupby(["family", "scope", "share", "iso3", "technology", "reductant"], dropna=False).agg(
        capacity_t=("capacity_t", "sum"),
        projects=("furnace_group_id", "count"),
        support_gap_usd=("support_gap_usd", "sum"),
    ).reset_index().to_csv(output / "forced_projects_by_country_technology.csv", index=False)
    print(
        f"Frontiers: {len(data)} observations; {int(data.material_shortfall.sum())} materially unmet targets",
        flush=True,
    )
    # Keep the source NPV ledger, but present operating annual equivalents.
    from .annualized_support_frontiers import run_analysis as annualize_frontiers

    annualize_frontiers(root, output=output)


def paper_frontier_figure_dir(root: Path) -> Path | None:
    """Locate the paper's figure folder for results under the repository's cluster directory."""
    root = root.resolve()
    cluster = root.parent
    documentation = cluster.parent / "documentation"
    if cluster.name == "cluster" and (documentation / "current_setup_and_first_findings.tex").is_file():
        figures = documentation / "figures"
        if root.name.startswith("results_"):
            batch = figures / root.name.removeprefix("results_")
            if batch.is_dir():
                return batch
        return figures
    return None


def write_index(output: Path) -> None:
    parts = [
        '<!doctype html><html><head><meta charset="utf-8"><title>Steel scenario figures</title>',
        "<style>body{font:16px system-ui;max-width:1200px;margin:40px auto}img{max-width:100%;height:auto}figure{margin:35px 0}a{color:#126}</style></head><body>",
        "<h1>Steel scenario analysis — 23 November runs</h1>",
        "<p>EU+EFTA+UK throughout. Figures are exported as 300 dpi PNG previews and PDF companions. Tables and run manifests sit alongside each figure.</p>",
        '<p><a href="pdf_figures.html">Browse PDF figures</a> · <a href="analysis_figures_pdf.zip">Download all PDF figures</a></p>',
        '<p><a href="methodology.txt">Accounting and interpretation notes</a></p>',
    ]
    sections = [
        ("overview_no_cbam", "1. General overview — EU CBAM off"),
        ("cbam_comparison", "2. Asymmetric futures — CBAM versus no CBAM"),
        ("combined_cost_frontiers", "3. Forced primary production — combined support frontiers"),
        (
            "h2_dri_diversification_comparison",
            "4. H₂-DRI sourcing — unrestricted China versus diversified global supply",
        ),
        (
            "carbon_price_sensitivity_comparison",
            "5. Carbon-price sensitivity — effective 600 versus 400 USD (both sensitivity folders ran 600)",
        ),
    ]
    paper_figures = paper_frontier_figure_dir(output.parent)
    for folder, title in sections:
        parts.append(f"<h2>{title}</h2>")
        figures = {path.name: path for path in (output / folder).glob("*.png")}
        if folder == "combined_cost_frontiers" and paper_figures is not None:
            for name in PAPER_FRONTIER_FIGURES:
                path = paper_figures / name
                if path.is_file():
                    figures[name] = path
        for path in sorted(figures.values(), key=lambda figure: figure.name):
            if (
                path.name
                in {"combined_recorded_npv_support_frontiers.png", "combined_ironmaking_npv_support_frontiers.png"}
                and "combined_annualized_support_frontiers.png" in figures
            ):
                continue  # Compatibility aliases duplicate the explicitly named annualised figures.
            relative = Path(relpath(path, output)).as_posix()
            parts.append(
                f'<figure><figcaption><a href="{relative}">{html.escape(path.stem.replace("_", " "))}</a></figcaption><a href="{relative}"><img loading="lazy" src="{relative}"></a></figure>'
            )
        for sub in ("no_cbam", "with_cbam"):
            if (output / folder / sub).exists():
                parts.append(
                    f"<p>{sub}: "
                    + " · ".join(
                        f'<a href="{p.relative_to(output).as_posix()}">{html.escape(p.stem)}</a>'
                        for p in sorted((output / folder / sub).glob("*.png"))
                    )
                    + "</p>"
                )
    parts.append("</body></html>")
    (output / "figure_index.html").write_text("\n".join(parts))


def h2_sourcing(root: Path, output: Path) -> None:
    """Show actual H2 iron deliveries by origin, rather than inferred project locations."""
    frames = []
    for scope in ("eu", "global"):
        for parent in sorted((root / "h2_dri").glob(f"h2dri_{scope}_*")):
            run, _ = europe._completed_run(parent) or (None, None)
            if run is None:
                continue
            config = json.loads((run / "simulation_config.json").read_text())
            share = config["h2_dri_quota"]["demand_share"]
            folder = run / "data/h2_dri_quota"
            flows = pd.read_csv(folder / "eu_h2_dri_quota_flows.csv")
            flows = flows[flows.year.isin(FRONTIER_YEARS)]
            if scope == "eu":
                flows = flows[flows.source_iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
            grouped = flows.groupby(["year", "source_iso3", "source_country"], as_index=False).volume_t.sum()
            grouped = grouped.rename(columns={"volume_t": "h2_iron_delivered_to_eu_eaf_t"})
            outcomes = pd.read_csv(folder / "forced_project_outcomes.csv")
            outcomes = outcomes[outcomes.year.isin(FRONTIER_YEARS)].drop_duplicates(["year", "furnace_group_id"])
            outcomes["operating_capacity_t"] = outcomes.capacity_t.where(outcomes.status.eq("operating"), 0.0)
            inventory = outcomes.groupby(["year", "iso3"], as_index=False).agg(
                forced_operating_capacity_t=("operating_capacity_t", "sum"),
                forced_project_production_t=("production_t", "sum"),
            )
            grouped = grouped.merge(
                inventory,
                left_on=["year", "source_iso3"],
                right_on=["year", "iso3"],
                how="outer",
                validate="one_to_one",
            )
            grouped["source_iso3"] = grouped.source_iso3.fillna(grouped.iso3)
            country_lookup = outcomes.drop_duplicates("iso3").set_index("iso3").country
            grouped["source_country"] = grouped.source_country.fillna(grouped.source_iso3.map(country_lookup))
            grouped = grouped.drop(columns="iso3")
            grouped[["h2_iron_delivered_to_eu_eaf_t", "forced_operating_capacity_t", "forced_project_production_t"]] = (
                grouped[
                    ["h2_iron_delivered_to_eu_eaf_t", "forced_operating_capacity_t", "forced_project_production_t"]
                ].fillna(0.0)
            )
            grouped["scope"], grouped["share"] = scope, share
            frames.append(grouped)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(output / "h2_dri_sourcing_by_country.csv", index=False)
    plot_h2_sourcing_countries(data, output)


def plot_h2_sourcing_countries(data: pd.DataFrame, output: Path) -> None:
    countries = sorted(data.source_country.dropna().unique())
    colours = {country: plt.get_cmap("tab20")(index % 20) for index, country in enumerate(countries)}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    for row, scope in enumerate(("eu", "global")):
        for col, year in enumerate(FRONTIER_YEARS):
            table = data[data.scope.eq(scope) & data.year.eq(year)].pivot_table(
                index="share",
                columns="source_country",
                values="h2_iron_delivered_to_eu_eaf_t",
                aggfunc="sum",
                fill_value=0.0,
            )
            table = table.reindex(columns=countries, fill_value=0.0) / 1e6
            axis = axes[row, col]
            table.plot.bar(stacked=True, ax=axis, color=[colours[c] for c in countries], legend=False)
            axis.set_title(f"H₂-DRI {scope.upper()} — {year}")
            axis.set_xticklabels([f"{share * 100:g}%" for share in table.index], rotation=0)
            axis.set_xlabel("Requested share of regional steel demand")
            axis.set_ylabel("H₂ iron delivered to European EAFs [Mt/a]")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylim(
        0, data.groupby(["scope", "year", "share"]).h2_iron_delivered_to_eu_eaf_t.sum().max() / 1e6 * 1.07
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
    fig.suptitle("Actual H₂-DRI sourcing by country · asymmetric EC-W, EU CBAM on")
    fig.tight_layout(rect=(0, 0.13, 1, 0.96))
    save(fig, output / "h2_dri_sourcing_by_country.png")


def iron_sourcing_table(plants: pd.DataFrame, trade: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Actual iron shipments into European steelworks, with supplier inventories.

    Count iron at the steelworks boundary, once per shipment; furnace inventories
    are counted once per source furnace despite repeated feedstock/flow rows.
    """
    plants = plants.drop_duplicates("furnace_group_id").copy()
    iron = plants[plants["product"].eq("iron")].set_index("furnace_group_id")
    steel = plants[plants["product"].eq("steel") & plants.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
    if scope == "eu":
        iron = iron[iron.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
    flows = trade[
        trade.source_id.isin(iron.index)
        & trade.destination_id.isin(steel.furnace_group_id)
        & trade.commodity.isin((europe.METALLIC_INPUTS - {"scrap"}) | {"iron"})
        & trade.allocated_volume.gt(0)
    ].copy()
    suppliers = iron.loc[iron.index.isin(flows.source_id)].copy()
    suppliers["technology_route"] = [
        technology_route_label(t, r).replace("DRI", str(t).upper(), 1)
        if str(t).upper().startswith("DRI")
        else technology_route_label(t, r)
        for t, r in zip(suppliers.technology, suppliers.chosen_reductant)
    ]
    flows["source_iso3"] = flows.source_id.map(suppliers.iso3)
    flows["technology_route"] = flows.source_id.map(suppliers.technology_route)
    delivered = flows.groupby(["source_iso3", "technology_route"], as_index=False).allocated_volume.sum()
    delivered = delivered.rename(columns={"allocated_volume": "iron_delivered_to_eu_steel_t"})
    inventory = suppliers.groupby(["iso3", "technology_route"], as_index=False).agg(
        supplier_capacity_t=("capacity", "sum"),
        supplier_total_production_t=("production", "sum"),
        supplier_furnaces=("production", "size"),
    )
    result = delivered.merge(
        inventory,
        left_on=["source_iso3", "technology_route"],
        right_on=["iso3", "technology_route"],
        validate="one_to_one",
    ).drop(columns="iso3")
    result["source_country"] = result.source_iso3.map(
        lambda code: getattr(pycountry.countries.get(alpha_3=code), "name", code)
    )
    return result


def dri_sourcing(root: Path, output: Path, *, allow_incomplete: bool = False) -> None:
    """Matching country chart for the any-primary policy experiments (folder dri)."""
    output.mkdir(parents=True, exist_ok=True)
    frames = []
    for scope in ("eu", "global"):
        for parent in sorted((root / "dri").glob(f"*dri_{scope}_*")):
            run, plants_csv = europe._completed_run(parent) or (None, None)
            if run is None:
                if allow_incomplete:
                    continue
                raise ValueError(f"Incomplete run: {parent}")
            config = json.loads((run / "simulation_config.json").read_text())
            policy = config["primary_steel_policy"]
            expected_origin = "eu" if scope == "eu" else "any"
            if not policy["enabled"] or policy["iron_origin"] != expected_origin:
                raise ValueError(f"Unexpected policy in {parent}")
            print(f"Extracting iron sourcing: {parent.name}", flush=True)
            plants = pd.read_csv(
                plants_csv,
                usecols=[
                    "year",
                    "furnace_group_id",
                    "product",
                    "iso3",
                    "technology",
                    "chosen_reductant",
                    "production",
                    "capacity",
                ],
                low_memory=False,
            )
            for year in FRONTIER_YEARS:
                trade = pd.read_csv(
                    run / f"TM/steel_trade_allocations_{year}.csv",
                    usecols=["commodity", "source_id", "destination_id", "allocated_volume"],
                )
                table = iron_sourcing_table(plants[plants.year.eq(year)], trade, scope)
                table["year"], table["scope"], table["share"] = year, scope, policy["demand_share"]
                table["run_dir"] = str(run)
                frames.append(table)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(output / "dri_sourcing_by_country.csv", index=False)
    plot_dri_sourcing_countries(data, output)


def plot_dri_sourcing_countries(data: pd.DataFrame, output: Path) -> None:
    countries = sorted(data.source_country.unique())
    palette = [plt.get_cmap(name)(i) for name in ("tab20", "tab20b", "tab20c") for i in range(20)]
    colours = {country: palette[i % len(palette)] for i, country in enumerate(countries)}
    fig, axes = plt.subplots(2, 2, figsize=(14, 11), sharey=True)
    for row, scope in enumerate(("eu", "global")):
        for col, year in enumerate(FRONTIER_YEARS):
            selected = data[data.scope.eq(scope) & data.year.eq(year)]
            table = (
                selected.pivot_table(
                    index="share",
                    columns="source_country",
                    values="iron_delivered_to_eu_steel_t",
                    aggfunc="sum",
                    fill_value=0.0,
                ).reindex(columns=countries, fill_value=0.0)
                / 1e6
            )
            axis = axes[row, col]
            table.plot.bar(stacked=True, ax=axis, color=[colours[c] for c in countries], legend=False)
            label = "EU iron requirement" if scope == "eu" else "Any-origin iron requirement"
            axis.set_title(f"{label} — {year}")
            axis.set_xticklabels([f"{q * 100:g}%" for q in table.index], rotation=0)
            axis.set_xlabel("Requested share of regional steel demand")
            axis.set_ylabel("Iron delivered to European steelmakers [Mt/a]")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylim(
        0, data.groupby(["scope", "year", "share"]).iron_delivered_to_eu_steel_t.sum().max() / 1e6 * 1.07
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Iron sourcing in ‘Any primary’ runs · asymmetric EC-W, EU CBAM on")
    fig.text(
        0.5,
        0.01,
        "All iron routes included (BF/DRI, fossil/CCS/H₂); these runs do not enforce grey DRI.\n"
        "Physical iron deliveries, including domestic transfers; not steel-equivalent volumes or finished-steel imports.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.10 + 0.018 * ((len(countries) + 5) // 6), 1, 0.96))
    save(fig, output / "dri_sourcing_by_country.png")
    plot_iron_sourcing_technologies(data, output)


def plot_iron_sourcing_technologies(data: pd.DataFrame, output: Path) -> None:
    """Stack the same physical deliveries as the country chart by ironmaking route."""
    keys = ["scope", "year", "share"]
    volumes = data.groupby(keys + ["technology_route"], as_index=False).iron_delivered_to_eu_steel_t.sum()
    totals = volumes.groupby(keys).iron_delivered_to_eu_steel_t.transform("sum")
    volumes["technology_share_pct"] = 100 * volumes.iron_delivered_to_eu_steel_t / totals
    volumes.to_csv(output / "dri_sourcing_by_technology.csv", index=False)
    routes = sorted(volumes.technology_route.unique())
    fixed = {
        "BF": "#636363",
        "BF+CCS": "#969696",
        "DRI (natural gas)": "#f2c14e",
        "DRI (hydrogen)": "#1f78b4",
        "MOE": "#9467bd",
    }
    colours = {r: fixed.get(r, plt.get_cmap("tab20")(i % 20)) for i, r in enumerate(routes)}
    labels = {"MOE": "MOE (molten oxide electrolysis)"}
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
    for row, scope in enumerate(("eu", "global")):
        for col, year in enumerate(FRONTIER_YEARS):
            selected = volumes[volumes.scope.eq(scope) & volumes.year.eq(year)]
            table = selected.pivot(index="share", columns="technology_route", values="iron_delivered_to_eu_steel_t")
            table = table.reindex(columns=routes).fillna(0.0) / 1e6
            axis = axes[row, col]
            bottom = np.zeros(len(table))
            positions = np.arange(len(table))
            for route in routes:
                values = table[route].to_numpy()
                bars = axis.bar(
                    positions,
                    values,
                    bottom=bottom,
                    label=labels.get(route, route),
                    color=colours[route],
                    hatch="///" if "+CCS" in route else "",
                )
                for bar, value, base in zip(bars, values, bottom):
                    if value >= 0.6:
                        axis.text(
                            bar.get_x() + bar.get_width() / 2,
                            base + value / 2,
                            f"{value:.1f}",
                            ha="center",
                            va="center",
                            fontsize=9,
                        )
                bottom += values
            for position, total in zip(positions, bottom):
                axis.annotate(
                    f"{total:.1f}",
                    (position, total),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            axis.set_xticks(positions, [f"{q * 100:g}%" for q in table.index])
            label = "EU iron requirement" if scope == "eu" else "Any-origin iron requirement"
            axis.set_title(f"{label} — {year}")
            axis.set_xlabel("Requested share of regional steel demand")
            axis.set_ylabel("Iron supplied to European steelmakers [Mt/a]")
            axis.grid(axis="y", alpha=0.25)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylim(0, volumes.groupby(keys).iron_delivered_to_eu_steel_t.sum().max() / 1e6 * 1.12)
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=4, frameon=False)
    fig.suptitle(
        "Ironmaking technologies supplying European steelmakers\nAny-primary quota runs · asymmetric EC-W, EU CBAM on"
    )
    fig.text(
        0.5,
        0.015,
        "EU iron requirement: regionally produced iron delivered to regional steelworks. "
        "Any-origin: regional and imported iron.\n"
        "EU+EFTA+UK; physical iron tonnes, including BF and electrolysis routes. Excludes finished-steel imports and iron exported from the region.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    save(fig, output / "dri_sourcing_by_technology.png")


def run_analysis(root: Path, *, refresh: bool = False) -> Path:
    root = root.resolve()
    output = root / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    std = [resolve_scenario(root / "std" / f"master_input_{i}", i, "standard") for i in range(16)]
    no_cbam = {
        i: resolve_scenario(root / "std" / f"master_input_{i}_no_CBAM", i, "EU CBAM off") for i in cbam.SCENARIO_ORDER
    }
    all_scenarios = std + list(no_cbam.values())
    pd.DataFrame(
        [
            dict(
                scenario_index=s.index,
                scenario_title=s.title,
                variant="No CBAM" if s.index in no_cbam and s.source == "EU CBAM off" else "Standard",
                run_dir=str(s.run_dir),
                master_excel_sha256=json.loads((s.run_dir.parent / "live/provenance.json").read_text())[
                    "master_excel_sha256"
                ],
            )
            for s in all_scenarios
        ]
    ).to_csv(output / "standard_run_manifest.csv", index=False)
    extracted = {s.run_dir.parent.name: extract(s, output / "cache", refresh) for s in all_scenarios}
    overview_runs = [no_cbam.get(s.index, s) for s in std]
    overview = {
        name: pd.concat([extracted[s.run_dir.parent.name][name] for s in overview_runs], ignore_index=True)
        for name in extracted[std[0].run_dir.parent.name]
    }
    print("Rendering general overview", flush=True)
    standard_figures(overview, output / "overview_no_cbam")
    pd.DataFrame(
        [dict(index=s.index, scenario=s.title, source=s.source, run_dir=str(s.run_dir)) for s in overview_runs]
    ).to_csv(output / "overview_no_cbam/run_manifest.csv", index=False)
    comparison = {}
    for name in overview:
        comparison[name] = pd.concat(
            [
                extracted[s.run_dir.parent.name][name].assign(variant=variant)
                for variant, scenarios in [
                    ("CBAM", [s for s in std if s.index in no_cbam]),
                    ("No CBAM", list(no_cbam.values())),
                ]
                for s in scenarios
            ],
            ignore_index=True,
        )
    print("Rendering CBAM comparison", flush=True)
    compare_cbam(comparison, output / "cbam_comparison")
    print("Calculating recorded project NPV gaps", flush=True)
    combined_frontiers(root, output / "combined_cost_frontiers")
    h2_sourcing(root, output / "combined_cost_frontiers")
    dri_sourcing(root, output / "combined_cost_frontiers")
    (output / "methodology.txt").write_text(
        "EUROPE = EU27 + EFTA + UK; Ukraine excluded. All units are metric tonnes.\n\n"
        "OVERVIEW: replaces standard scenarios 1, 3, 9, 11 with their paired _no_CBAM runs. "
        "The other twelve scenarios are unchanged. This is an EU-CBAM-off overview, not a claim that "
        "all non-European border mechanisms have been disabled. See run_manifest.csv.\n"
        "Trade excludes CO2 stored and ore. Primary versus secondary steel is allocated by the producing "
        "furnace's metallic charge, not by assuming all EAF steel is secondary.\n"
        "Demand denominators use actual model demand recorded once per steel destination in annual TM files.\n"
        "All annual data cover 2025–2060. Production snapshots: 2040/2050/2060; trade/capacity snapshots: 2030/2040/2050/2060.\n\n"
        "CBAM: paired runs 1, 3, 9, 11, identical scenario definitions, solid = CBAM, dashed = no CBAM. "
        "Production differences are CBAM minus no CBAM. Standalone paired matrices share colour/y scales.\n\n"
        "FRONTIERS: main support plots now show annual-equivalent operating support, using project-specific cost of equity, construction lag and operating lifetime. "
        "Only in-service projects within their support term are counted at a snapshot; retired generations are not accumulated. "
        "USD/t figures divide by achieved qualifying steel-equivalent output. See combined_cost_frontiers/annualized_support_methodology.txt. "
        "Cumulative plots are retained in cumulative_archive; the following describes the original source NPV ledger. "
        "SOURCE LEDGER: actual forced-project construction records, not a static site merit order. "
        "The main metric sums max(0, -NPV) at the construction decision across forced iron and steel projects "
        "commissioned by 2050 or 2060, including replacements. EAF records are included for both policy families. "
        "Do not sum annual outcome NPVs: the same project recurs each year. Each furnace is counted once.\n"
        "These are investment-date NPV gaps summed without rebasing; they are not a common-date NPV, annual "
        "public expenditure, levelised USD/t, or an estimate of full policy cost. They omit existing-capacity "
        "retention support, adjustments for realised losses after investment, other market effects and non-forced projects. "
        "NPVs include forecast cash flows throughout the project lifetime, including years after the snapshot year. "
        "No gaps are inferred for unrecorded projects. Positive project NPVs contribute zero.\n"
        "Any primary (folder dri) enforces primary-derived steel production in Europe, allowing exports; "
        "EU iron restricts iron origin, any-origin iron allows imported intermediates. It is not a DRI-only policy. "
        "H2-DRI enforces eligible iron delivery to European EAFs, divided by the configured iron/steel ratio "
        "to express a steel equivalent. These policies have different qualifying volumes; their x axes represent "
        "requested quotas, not identical delivered services. Neither guarantees all qualifying steel meets European final demand.\n"
        "Quotas start in 2035. Hollow markers mean final shortfall exceeds 0.1% of the target (or 1 t). "
        "Exact shortfalls and achieved shares are in the CSVs; unfilled targets are not removed or treated as fulfilled. "
        "All quota runs are checked against std/master_input_1 for workbook and model-source hashes.\n"
        "The H2 sourcing chart uses recorded physical iron deliveries. Its CSV additionally reports "
        "operating capacity and total production of forced H2 projects; these inventory columns exclude "
        "non-forced H2 plants and must not be treated as a census of every H2 plant.\n"
        "The DRI sourcing chart uses the any-primary policy runs and includes all iron technologies, "
        "including BF, CCS and hydrogen. It counts physical iron shipments directly into regional "
        "steelworks, including domestic transfers. EU-origin cases include only regional iron suppliers. "
        "Countries identify the immediate iron producer; ore origins and finished steel imports are excluded. "
        "The CSV splits deliveries by technology and reports each supplying furnace's capacity and total "
        "production once, including its production for other destinations. These are supplier inventories, "
        "not country-wide inventories or forced-project-only inventories.\n"
    )
    write_index(output)
    print(f"Figure index: {output / 'figure_index.html'}", flush=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--refresh", action="store_true", help="Re-extract cached source tables")
    args = parser.parse_args()
    run_analysis(args.results_dir, refresh=args.refresh)


if __name__ == "__main__":
    main()
