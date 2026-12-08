"""Volume-weighted supplied-iron costs, including outbound freight and CBAM."""

from __future__ import annotations

import argparse
import hashlib
import json
from math import ceil, floor
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .analysis_scope import EUROPE_ANALYSIS_ISO3 as EU
from .annualized_support_frontiers import fleet_statuses_at_year, in_service_projects
from .any_primary_sourcing import draw_country_and_route, draw_route_pies, source_mix
from .europe_scenario_post_analysis import METALLIC_INPUTS
from .scenario_story_analysis import CURVES, paper_frontier_figure_dir, save, write_index

IRON = (set(METALLIC_INPUTS) - {"scrap"}) | {"iron", "electrolytic_iron"}
FRONTIER_YEARS = (2040, 2050, 2060)
COMPONENTS = ("plant_cost_usd_t", "transport_cost_usd_t", "cbam_cost_usd_t")
STYLES = {("dri", "eu"): "-", ("dri", "global"): "--", ("h2_dri", "eu"): "-.", ("h2_dri", "global"): ":"}
IRON_BENCHMARKS = {
    "global_iron_production_cost_usd_t": ("Global plant-gate cost · average", "#466a83", ":"),
    "global_iron_production_cost_p90_usd_t": ("Global plant-gate cost · 90th percentile", "#466a83", "--"),
}


def costed_deliveries(plants, trade, charges, transport, family, scope):
    """Cost every eligible physical tonne at the EU steelworks boundary once.

    Source unit cost is the saved all-in average, not the trade LP objective.
    In particular allocation_cost includes downstream energy and source carbon
    and must not be added to plant cost. CBAM comes from its separate arc ledger.
    """
    meta = plants.drop_duplicates("furnace_group_id").set_index("furnace_group_id")
    sources = meta[meta["product"].eq("iron")]
    if scope == "eu":
        sources = sources[sources.iso3.isin(EU)]
    destinations = meta[meta["product"].eq("steel") & meta.iso3.isin(EU)]
    if family == "h2_dri":
        sources = sources[sources.technology.eq("DRI") & sources.chosen_reductant.eq("hydrogen")]
        destinations = destinations[destinations.technology.eq("EAF")]
    flows = trade[
        trade.source_id.isin(sources.index)
        & trade.destination_id.isin(destinations.index)
        & trade.commodity.isin(IRON)
        & trade.allocated_volume.gt(0)
    ].copy()
    flows = flows[["source_id", "destination_id", "commodity", "allocated_volume"]]
    if flows.duplicated(["source_id", "destination_id", "commodity"]).any():
        raise ValueError("Duplicate physical iron delivery arcs")
    flows["source_iso3"] = flows.source_id.map(sources.iso3)
    flows["destination_iso3"] = flows.destination_id.map(destinations.iso3)
    flows["technology"] = flows.source_id.map(sources.technology)
    flows["reductant"] = flows.source_id.map(sources.chosen_reductant)
    flows["plant_cost_usd_t"] = flows.source_id.map(sources.unit_production_cost)
    if not np.isfinite(flows.plant_cost_usd_t).all():
        raise ValueError("Missing/non-finite recorded production cost for an iron supplier")
    keys = pd.MultiIndex.from_frame(flows[["source_iso3", "destination_iso3", "commodity"]])
    freight = transport.reindex(keys)
    flows["transport_lookup_missing"] = freight.isna().to_numpy()
    # Same fallback as TradeLPModel.get_transportation_cost.
    flows["transport_cost_usd_t"] = freight.fillna(0).to_numpy()
    ledger = charges[charges.kind.eq("charge") & charges.commodity.isin(IRON)].copy()
    ledger = ledger.rename(
        columns={"from_name": "source_id", "to_name": "destination_id", "adjustment_usd_t": "cbam_cost_usd_t"}
    )
    keys = ["source_id", "destination_id", "commodity"]
    if ledger.duplicated(keys).any():
        raise ValueError("Duplicate CBAM charge arcs")
    flows = flows.merge(ledger[keys + ["cbam_cost_usd_t"]], on=keys, how="left", validate="one_to_one")
    flows["imported"] = ~flows.source_iso3.isin(EU)
    if (flows.imported & flows.cbam_cost_usd_t.isna()).any():
        missing = flows.loc[flows.imported & flows.cbam_cost_usd_t.isna(), keys].head().to_dict("records")
        raise ValueError(f"Imported iron deliveries lack a CBAM ledger entry: {missing}")
    flows["cbam_cost_usd_t"] = flows.cbam_cost_usd_t.fillna(0)
    flows["production_plus_cbam_usd_t"] = flows.plant_cost_usd_t + flows.cbam_cost_usd_t
    flows["supplied_cost_usd_t"] = flows[list(COMPONENTS)].sum(axis=1)
    return flows


def average_cost(flows):
    volume = float(flows.allocated_volume.sum())
    result = dict(
        iron_supplied_t=volume,
        imported_iron_t=float(flows.loc[flows.imported, "allocated_volume"].sum()),
        supplier_furnaces=flows.source_id.nunique(),
        transport_missing_arcs=int(flows.transport_lookup_missing.sum()),
    )
    for component in (*COMPONENTS, "production_plus_cbam_usd_t", "supplied_cost_usd_t"):
        total = float((flows.allocated_volume * flows[component]).sum())
        result[f"total_{component.removesuffix('_usd_t')}_usd"] = total
        result[f"average_{component}"] = total / volume if volume > 0 else np.nan
    result["average_supplied_cost_excluding_cbam_usd_t"] = (
        result["average_supplied_cost_usd_t"] - result["average_cbam_cost_usd_t"]
    )
    result["total_supplied_cost_excluding_cbam_usd"] = result["total_supplied_cost_usd"] - result["total_cbam_cost_usd"]
    return result


def transport_lookup(master_excel, output, expected_hash):
    digest = hashlib.sha256(master_excel.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise ValueError("Transport-cost workbook does not match the quota runs' recorded workbook hash")
    cache, stamp = output / "iron_cost_transport_lookup.csv", output / "iron_cost_transport_lookup.json"
    if cache.exists() and stamp.exists() and json.loads(stamp.read_text()).get("master_excel_sha256") == digest:
        table = pd.read_csv(cache)
    else:
        print("Reading recorded-workbook transport costs", flush=True)
        table = pd.read_excel(
            master_excel,
            sheet_name="Transportation costs",
            usecols=["reporterISO", "partnerISO", "commodity", "transportation_cost"],
        )
        table = table[table.commodity.isin(IRON) & table.partnerISO.isin(EU)].drop_duplicates(
            ["reporterISO", "partnerISO", "commodity"], keep="last"
        )
        table.to_csv(cache, index=False)
        stamp.write_text(json.dumps(dict(master_excel=str(master_excel), master_excel_sha256=digest), indent=2))
    tariffs = pd.read_excel(master_excel, sheet_name="Tariffs")
    applicable = tariffs[tariffs.Commodity.isin(IRON | {"*"})]
    if (applicable["Tax [$/t]"].fillna(0).ne(0) | applicable["Tax [%]"].fillna(0).ne(0)).any():
        raise ValueError("Workbook has non-zero potential iron tariffs; these need separate accounting")
    return table.set_index(["reporterISO", "partnerISO", "commodity"]).transportation_cost


def draw_frontier(
    data,
    output,
    metric,
    ylabel,
    title,
    note,
    *,
    scale=1,
    cbam_metric=None,
    limits=None,
    benchmarks=False,
    sourcing=None,
    pie_quota=None,
):
    """Use matching axes across the three snapshots."""
    with_pies = sourcing is not None
    fig, axes = plt.subplots(1, len(FRONTIER_YEARS), figsize=(11.6, 6.7 if with_pies else 4.9), sharey=True)
    fig.subplots_adjust(
        left=0.092, right=0.973, top=0.82 if with_pies else 0.77, bottom=0.465 if with_pies else 0.34, wspace=0.17
    )
    curves = [
        (family, scope, label, colour, marker, STYLES[family, scope], metric)
        for (family, scope), (label, colour, marker, _) in CURVES.items()
    ]
    if cbam_metric:
        curves.append(("dri", "global", "Any primary · any origin + CBAM", "#a64411", "D", "-.", cbam_metric))
    for year, axis in zip(FRONTIER_YEARS, axes):
        for family, scope, label, colour, marker, style, value in curves:
            selected = data[data.year.eq(year) & data.family.eq(family) & data.scope.eq(scope)].set_index("share")
            selected = selected.reindex([0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]).rename_axis("share").reset_index()
            axis.plot(
                selected.share * 100,
                selected[value] / scale,
                color=colour,
                linestyle=style,
                linewidth=1.65,
                label=label,
            )
            for unmet, points in selected.groupby("material_shortfall"):
                axis.scatter(
                    points.share * 100,
                    points[value] / scale,
                    edgecolors=colour,
                    marker=marker,
                    facecolors="white" if unmet else colour,
                    linewidths=0.8,
                    s=24,
                    zorder=4,
                )
        if benchmarks:
            global_runs = data[data.year.eq(year) & data.family.eq("dri") & data.scope.eq("global")].sort_values(
                "share"
            )
            for value, (label, colour, style) in IRON_BENCHMARKS.items():
                axis.plot(
                    global_runs.share * 100,
                    global_runs[value],
                    color=colour,
                    linestyle=style,
                    linewidth=1.6,
                    alpha=0.75,
                    label=label,
                )
        axis.set_title(str(year), color="#233343", loc="left", fontsize=12, fontweight="bold")
        axis.set(xlim=(0, 32), xticks=[2, 5, 10, 15, 20, 25, 30])
        axis.tick_params(length=0, labelsize=9, colors="#465766")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#d9e1e7", linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel(ylabel, fontsize=9.5, color="#465766")
    if limits:
        axes[0].set_ylim(limits)
    else:
        axes[0].set_ylim(bottom=0)
    fig.text(0.055, 0.96, title, fontsize=17, fontweight="bold", color="#233343", va="top")
    fig.text(
        0.055,
        0.887 if with_pies else 0.867,
        "Asymmetric EC–W · Quotas from 2035",
        fontsize=10,
        color="#465766",
        va="top",
    )
    fig.text(
        0.53,
        0.413 if with_pies else 0.245,
        "Requested share of European steel demand (%)",
        ha="center",
        fontsize=10,
        color="#465766",
    )
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#465766", marker="o", markerfacecolor="white", linestyle=""))
    labels.append("Quota shortfall > 0.1% of target")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.058 if with_pies else 0.113),
        ncol=5 if with_pies else 3,
        frameon=False,
        fontsize=8.5,
    )
    if with_pies:
        if pie_quota is None:
            draw_route_pies(fig, axes, FRONTIER_YEARS, sourcing)
        else:
            draw_route_pies(fig, axes, FRONTIER_YEARS, sourcing, pie_quota)
    if any(len(part) < 7 for _, part in data.groupby(["family", "scope", "year"])):
        note += "\nGaps indicate unavailable runs."
    fig.text(
        0.055, 0.018 if with_pies else 0.037, note, ha="left", va="bottom", fontsize=8, color="#465766", linespacing=1.4
    )
    save(fig, output)


def draw_investment_cohorts(projects, output, *, available=None):
    cohort = projects[projects.share.eq(0.30)].sort_values(["valuation_year", "project_npv_usd"])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.10, right=0.968, top=0.764, bottom=0.204, wspace=0.17, hspace=0.38)
    colours = {"iron": "#a13e29", "steel": "#255c86"}
    top = 500 * ceil(cohort.support_gap_usd.max() / 5e8)
    for axis, ((family, scope), (label, _, _, _)) in zip(axes.flat, CURVES.items()):
        selected = cohort[cohort.family.eq(family) & cohort.scope.eq(scope)]
        if available is not None and (family, scope) not in available:
            axis.text(0.5, 0.5, "Run unavailable", transform=axis.transAxes, ha="center", color="#465766")
        for product, data in selected.groupby("product"):
            by_year = data.groupby("valuation_year")
            # Spread marks within each year so overlapping project values remain visible.
            rank = by_year.cumcount()
            width = (by_year.valuation_year.transform("size") - 1).replace(0, 1)
            offset = ((rank / width) - 0.5).where(by_year.valuation_year.transform("size").gt(1), 0) * 0.66
            axis.scatter(
                data.valuation_year + offset,
                data.support_gap_usd / 1e6,
                color=colours[product],
                s=15,
                alpha=0.82,
                linewidths=0,
                zorder=3,
            )
        if (family, scope) == ("h2_dri", "global"):
            iron = selected[selected["product"].eq("iron")]
            for year, group in iron.groupby("valuation_year"):
                if len(group) < 2:
                    continue
                gap = group.support_gap_usd.mean() / 1e6
                start = group.operation_start_year.iat[0]
                axis.annotate(
                    f"${gap:.0f}m avg\n{start} start",
                    (year, gap),
                    xytext=(3, 10),
                    textcoords="offset points",
                    fontsize=8,
                    color="#7f3629",
                    ha="left",
                )
        axis.set_title(label, loc="left", fontsize=10.5, fontweight="bold", color="#233343")
        axis.set(xlim=(2028, 2062), ylim=(0, top), xticks=range(2030, 2061, 5))
        axis.tick_params(length=0, labelsize=8, colors="#465766")
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#d9e1e7", linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_visible(False)
    fig.text(
        0.055, 0.96, "Recorded NPV gaps by investment year", fontsize=17, fontweight="bold", color="#233343", va="top"
    )
    fig.text(
        0.055,
        0.866,
        "Asymmetric EC–W · 30% requested quota · Each dot is one forced project",
        fontsize=10,
        color="#465766",
        va="top",
    )
    fig.supylabel("Recorded NPV gap (USD million per project)", x=0.026, fontsize=9, color="#465766")
    fig.text(0.53, 0.137, "Investment decision year", ha="center", fontsize=9.5, color="#465766")
    handles = [
        Line2D([], [], color=colours[product], marker="o", linestyle="", label=label)
        for product, label in (("iron", "Ironmaking"), ("steel", "EAF steelmaking"))
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.53, 0.068), ncol=2, frameon=False, fontsize=9)
    fig.text(
        0.055,
        0.034,
        "Values are present values at each decision date. An operating start can occur several years later.",
        fontsize=8,
        color="#465766",
    )
    save(fig, output)


def draw_annual_support_frontier(snapshots, output, sourcing=None, *, sizing_note=None):
    note = (
        "Annual-equivalent payments close the recorded investment-date gaps for projects in service.\n"
        "The total includes the full ironmaking and EAF payments, including output sold outside Europe."
    )
    pie_quota = None
    if sourcing is not None:
        note += " Pies show shares of physical iron delivered to European steelworks."
        shares = snapshots[snapshots.family.eq("dri")].groupby("scope").share.unique()
        common = set(shares["eu"]) & set(shares["global"])
        if common:
            pie_quota = max(common)
    if sizing_note:
        note += f"\n{sizing_note}"
    draw_frontier(
        snapshots,
        output / "combined_annualized_support_frontiers.png",
        "annualized_support_usd_per_year",
        "Support (USD billion/year)",
        "Annual support for forced ironmaking and EAF projects",
        note,
        scale=1e9,
        sourcing=sourcing,
        pie_quota=pie_quota,
    )


def draw_cost_frontiers(summary, output, *, sizing_note=None):
    base = "average_supplied_cost_excluding_cbam_usd_t"
    supported = "average_cost_with_iron_support_excluding_cbam_usd_t"
    any_origin = summary[summary.family.eq("dri") & summary.scope.eq("global")]
    plotted_min = min(summary[base].min(), any_origin[list(IRON_BENCHMARKS)].min().min())
    plotted_max = max(
        summary[supported].max(),
        any_origin.average_cost_with_iron_support_including_cbam_usd_t.max(),
        any_origin[list(IRON_BENCHMARKS)].max().max(),
    )
    limits = (max(0, 100 * floor(plotted_min / 100)), 100 * ceil((plotted_max + 20) / 100))
    cbam_note = "The CBAM line adds recorded border charges to the same any-origin deliveries."
    benchmark_note = (
        "Global plant-gate benchmarks are weighted by tonnes dispatched in each any-primary, any-origin run."
    )
    if sizing_note:
        benchmark_note += f"\n{sizing_note}"
    draw_frontier(
        summary,
        output / "combined_average_iron_cost_frontiers.png",
        base,
        "USD per tonne of iron",
        "Iron delivered to Europe before investment support",
        f"Delivered cost includes plant-gate cost and outbound freight. {cbam_note}\n{benchmark_note}",
        cbam_metric="average_supplied_cost_usd_t",
        limits=limits,
        benchmarks=True,
    )
    draw_frontier(
        summary,
        output / "combined_iron_cost_with_annualized_support_frontiers.png",
        supported,
        "USD per tonne of iron",
        "Delivered iron cost plus annual-equivalent investment support",
        f"Delivered cost includes annual-equivalent ironmaking support. {cbam_note}\n{benchmark_note}",
        cbam_metric="average_cost_with_iron_support_including_cbam_usd_t",
        limits=limits,
        benchmarks=True,
    )


def allocate_iron_support(flows, production, projects, year, statuses):
    """Spread each operating project's annuity over its own physical output."""
    funded = in_service_projects(projects[projects["product"].eq("iron")], year, statuses)
    annuities = funded.groupby("furnace_group_id").annualized_support_usd_per_year.sum()
    deliveries = flows.groupby("source_id").allocated_volume.sum()
    funded_sources = deliveries.index.intersection(annuities.index)
    output = production.reindex(funded_sources)
    if output.isna().any() or output.le(0).any() or deliveries.loc[funded_sources].sub(output).gt(1).any():
        raise ValueError(f"Forced iron deliveries exceed reported production or lack output in {year}")
    unit_support = annuities.loc[funded_sources].div(output)
    return flows.assign(
        source_production_t=flows.source_id.map(production),
        iron_support_usd_t=flows.source_id.map(unit_support).fillna(0.0),
    )


def iron_market_benchmarks(manifest):
    """Summarize global dispatched costs and retain the model price for reference."""
    records = []
    runs = manifest[manifest.family.eq("dri") & manifest.scope.eq("global")]
    for info in runs.itertuples(index=False):
        run = Path(info.run_dir)
        prices = pd.read_csv(run / "data/market_prices_2025_2060.csv").set_index("year")
        plants = pd.read_csv(
            next(run.glob("post_processed_*.csv")),
            usecols=["year", "furnace_group_id", "product", "unit_production_cost"],
        )
        iron = plants[plants["product"].eq("iron")].drop_duplicates(["year", "furnace_group_id"])
        for year in FRONTIER_YEARS:
            costs = iron[iron.year.eq(year)].set_index("furnace_group_id").unit_production_cost
            trade = pd.read_csv(
                run / "TM" / f"steel_trade_allocations_{year}.csv",
                usecols=["source_id", "commodity", "allocated_volume"],
            )
            shipped = trade[trade.commodity.isin(IRON) & trade.allocated_volume.gt(0)]
            volumes = shipped.loc[shipped.source_id.isin(costs.index)].groupby("source_id").allocated_volume.sum()
            unit_costs = costs.loc[volumes.index].sort_values()
            price = prices.at[year, "iron_price_usd_per_t"]
            if volumes.empty or not np.isfinite(unit_costs).all() or not np.isfinite(price):
                raise ValueError(f"Missing iron market benchmark in {run.name} for {year}")
            sorted_volumes = volumes.loc[unit_costs.index]
            cumulative = sorted_volumes.cumsum()
            p90_index = cumulative.searchsorted(0.90 * cumulative.iloc[-1])
            records.append(
                dict(
                    family=info.family,
                    scope=info.scope,
                    share=info.share,
                    year=year,
                    global_iron_production_cost_usd_t=np.average(unit_costs, weights=sorted_volumes),
                    global_iron_market_price_usd_t=price,
                    global_iron_production_cost_p90_usd_t=unit_costs.iloc[p90_index],
                )
            )
    return pd.DataFrame(
        records,
        columns=[
            "family",
            "scope",
            "share",
            "year",
            "global_iron_production_cost_usd_t",
            "global_iron_market_price_usd_t",
            "global_iron_production_cost_p90_usd_t",
        ],
    )


def run_analysis(root: Path, master_excel: Path, *, reuse=False, figures: Path | None = None):
    root = root.resolve()
    output = root / "analysis/combined_cost_frontiers"
    output.mkdir(parents=True, exist_ok=True)
    figures = figures or paper_frontier_figure_dir(root) or output
    figures.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(output / "run_manifest.csv")
    hashes = manifest.master_excel_sha256.unique()
    if len(hashes) != 1:
        raise ValueError("Frontier runs use different workbooks")
    transport = transport_lookup(master_excel, output, hashes[0])
    projects = pd.read_csv(output / "annualized_project_support_ledger.csv")
    if not projects.master_excel_sha256.eq(hashes[0]).all():
        raise ValueError("Support ledger uses a different master workbook")
    support_path = output / "annual_support_and_compliance.csv"
    cache = output / "iron_cost_cache"
    cache.mkdir(exist_ok=True)
    records, ledgers = [], []
    for info in manifest.itertuples(index=False):
        run = Path(info.run_dir)
        csv = next(run.glob("post_processed_*.csv"))
        fleet_path = run / "plant_agent_fleet_decisions.csv"
        files = [
            csv,
            run / "TM/carbon_border_charges.csv",
            fleet_path,
            output / "annualized_project_support_ledger.csv",
        ] + [run / "TM" / f"steel_trade_allocations_{y}.csv" for y in FRONTIER_YEARS]
        stamp = dict(
            schema=3,
            workbook_sha256=hashes[0],
            files=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in files],
        )
        name = run.parent.name
        cached, marker = cache / f"{name}.csv", cache / f"{name}.json"
        if reuse and cached.exists() and marker.exists() and json.loads(marker.read_text()) == stamp:
            flows = pd.read_csv(cached)
        else:
            print("Costing supplied iron:", name, flush=True)
            plants = pd.read_csv(
                csv,
                usecols=[
                    "year",
                    "furnace_group_id",
                    "product",
                    "iso3",
                    "technology",
                    "chosen_reductant",
                    "unit_production_cost",
                    "production",
                ],
                low_memory=False,
            )
            plants = plants[plants.year.isin(FRONTIER_YEARS)].drop_duplicates(["year", "furnace_group_id"])
            fleet = pd.read_csv(fleet_path, usecols=["year", "furnace_group_id", "status"]).drop_duplicates(
                ["year", "furnace_group_id"], keep="last"
            )
            funded_projects = projects[projects.run_dir.eq(info.run_dir)]
            charges = pd.read_csv(run / "TM/carbon_border_charges.csv")
            frames = []
            for year in FRONTIER_YEARS:
                trade = pd.read_csv(
                    run / "TM" / f"steel_trade_allocations_{year}.csv",
                    usecols=["source_id", "destination_id", "commodity", "allocated_volume"],
                )
                annual_plants = plants[plants.year.eq(year)]
                frame = costed_deliveries(
                    annual_plants,
                    trade,
                    charges[charges.year.eq(year)],
                    transport,
                    info.family,
                    info.scope,
                )
                frame = allocate_iron_support(
                    frame,
                    annual_plants.set_index("furnace_group_id").production,
                    funded_projects,
                    year,
                    fleet_statuses_at_year(fleet, year),
                )
                frame["year"] = year
                frames.append(frame)
            flows = pd.concat(frames, ignore_index=True)
            flows.to_csv(cached, index=False)
            marker.write_text(json.dumps(stamp, indent=2))
        flows["family"], flows["scope"], flows["share"] = info.family, info.scope, info.share
        ledgers.append(flows)
        for year, group in flows.groupby("year"):
            result = average_cost(group)
            allocated_support = float((group.allocated_volume * group.iron_support_usd_t).sum())
            unit_support = allocated_support / result["iron_supplied_t"]
            records.append(
                dict(
                    family=info.family,
                    scope=info.scope,
                    share=info.share,
                    year=year,
                    **result,
                    allocated_iron_support_usd_per_year=allocated_support,
                    allocated_iron_support_usd_t=unit_support,
                    average_cost_with_iron_support_excluding_cbam_usd_t=(
                        result["average_supplied_cost_excluding_cbam_usd_t"] + unit_support
                    ),
                    average_cost_with_iron_support_including_cbam_usd_t=result["average_supplied_cost_usd_t"]
                    + unit_support,
                )
            )
    summary = pd.DataFrame(records)
    keys = ["family", "scope", "share", "year"]
    compliance = pd.read_csv(support_path)
    snapshots = compliance[compliance.year.isin(FRONTIER_YEARS)]
    summary = snapshots[keys + ["material_shortfall", "achieved_share", "annualized_iron_support_usd_per_year"]].merge(
        summary,
        on=keys,
        how="left",
        validate="one_to_one",
    )
    if not summary.groupby("year").size().eq(len(manifest)).all() or set(summary.year) != set(FRONTIER_YEARS):
        raise ValueError("Missing frontier compliance snapshots")
    difference = summary.annualized_iron_support_usd_per_year - summary.allocated_iron_support_usd_per_year
    if difference.lt(-100).any():
        raise ValueError("Allocated support exceeds the annual-equivalent ironmaking support")
    summary["iron_support_outside_eligible_deliveries_usd_per_year"] = difference.clip(lower=0)
    summary = summary.merge(iron_market_benchmarks(manifest), on=keys, how="left", validate="one_to_one")
    summary.to_csv(output / "combined_average_iron_cost_frontiers.csv", index=False)
    deliveries = pd.concat(ledgers, ignore_index=True)
    deliveries.to_csv(output / "supplied_iron_cost_ledger.csv", index=False)
    sourcing = source_mix(deliveries)
    draw_cost_frontiers(summary, figures)
    snapshots.to_csv(output / "combined_annualized_support_frontiers.csv", index=False)
    draw_annual_support_frontier(snapshots, figures, sourcing)
    any_primary = manifest[manifest.family.eq("dri")]
    missing = {(scope, share) for scope in ("eu", "global") for share in manifest.share.unique()} - set(
        zip(any_primary.scope, any_primary.share)
    )
    draw_country_and_route(
        sourcing, figures / "appendix/any_primary_sourcing_by_country_and_technology.png", missing=missing
    )
    draw_country_and_route(
        source_mix(deliveries, family="h2_dri"), figures / "appendix/h2_dri_sourcing_by_country.png", hydrogen=True
    )
    cohort_runs = manifest[manifest.share.eq(0.30)]
    draw_investment_cohorts(
        projects,
        figures / "forced_project_npv_gaps_by_investment_year.png",
        available=set(zip(cohort_runs.family, cohort_runs.scope)),
    )
    write_index(output.parent)
    (output / "average_iron_cost_methodology.txt").write_text(
        "Annual actual quota-run costs, 2040/2050/2060. Four main curves: any-primary EU/global and H2-DRI EU/global. "
        "All four omit destination CBAM. The fifth curve adds recorded CBAM to the same any-primary global deliveries. "
        "This accounting comparison preserves the investment, dispatch, volumes and prices of the original CBAM runs. "
        "The CSV also includes the applicable CBAM for H2-DRI deliveries.\n"
        "Global plant-gate benchmarks use each corresponding any-primary, any-origin run. The average and "
        "90th percentile weight each furnace's reported unit production cost by its positive iron dispatch. "
        "The percentile is the cost of the first furnace at which cumulative dispatch reaches 90 percent of "
        "the total after sorting furnaces by unit cost. Both benchmarks exclude outbound freight, destination "
        "CBAM and allocated investment support. The model's annual market price remains in the CSV.\n"
        "Average = sum(delivered iron tonnes * arc-specific cost) / sum(delivered iron tonnes). All eligible physical deliveries are counted, not only forced projects or marginal capacity. "
        "EU means EU27+EFTA+UK. Any-primary uses all primary-iron deliveries to EU steelworks; H2 uses hydrogen DRI deliveries to EU EAFs. "
        "EU sourcing restricts the source location; global sourcing permits both EU and non-EU sources. Actual delivered volumes may differ from nominal quotas.\n"
        "Cost = source furnace's reported unit_production_cost + outbound country-pair/commodity transportation cost + recorded arc CBAM. "
        "Production already contains inbound feedstock costs, own carbon, fixed OPEX, current debt service and booked support; do not add source carbon again. "
        "Source averages apply uniformly to its delivered grades. The allocation_cost column is NOT used: it also includes destination steelmaking energy, tariffs, source carbon and willingness-to-pay adjustments.\n"
        "Transport data come from the exact SHA256-matching master workbook recorded in the runs. Missing transport entries default to zero, as in the simulation, and are flagged. "
        "No non-zero potential iron tariffs are present (checked). CBAM uses adjustment_usd_t from TM/carbon_border_charges.csv, joined by year/source/destination/commodity. "
        "The ledger rounds CBAM to USD0.01/t. Import arcs missing ledger entries fail; domestic missing entries are zero. Residual H2 emissions attract CBAM where recorded.\n"
        "The cost-only figure excludes project NPV gaps. The support-inclusive figure adds annual-equivalent ironmaking support. "
        "For in-service project k in year T, the unit allocation is A_k / Q_k,T, where A_k is the annual-equivalent payment "
        "and Q_k,T is the project's total actual physical iron production in the year. Each eligible delivery from that "
        "project receives this amount per tonne; unforced suppliers receive zero. Average support is weighted by the same "
        "eligible deliveries as the cost. The CSV reports annual iron support outside those deliveries separately.\n"
        "Combined annual support counts the full annual-equivalent payments for all in-service forced ironmaking and EAF "
        "projects, including projects with output sold elsewhere. The cohort plot shows per-project NPV gaps at their "
        "original investment decision dates, for the four 30% quota cases. Commissioning dates are stored in the ledger.\n"
        "The per-tonne figures use physical tonnes of iron delivered. They exclude downstream steelmaking, unobserved "
        "mark-ups and opportunity costs. The annual-equivalent support allocation is an accounting measure, not a "
        "transaction price, an observed subsidy payment, or a separately estimated operating premium. "
        "Quota shares refer to steel demand. Hollow markers indicate more than 0.1% of the quota target unmet.\n"
    )
    print("Saved frontier figures to:", figures, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--master-excel", required=True, type=Path)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run_analysis(args.results_dir, args.master_excel, reuse=args.reuse)
