"""Render the retirement, carbon price and CO₂ storage sensitivities for the paper."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from . import europe_scenario_post_analysis as europe
from .annualized_support_frontiers import (
    annualize_projects,
    equity_rates,
    fleet_statuses_at_year,
    resolve_master,
    snapshot_support,
)
from .any_primary_sourcing import route_styles
from .carbon_price_sensitivity_comparison import DIRECT, effective_target
from .scenario_story_analysis import compliance, forced_projects, iron_sourcing_table, paper_frontier_figure_dir, save

INK = "#233343"
MUTED = "#465766"
GRID = "#dce4ea"
BLUE = "#25658b"
ORANGE = "#c06627"
GREY = "#6b7783"
GREEN = "#3e7969"
YEARS = (2050, 2060)
ASYMMETRIC = (1, 3, 9, 11)
GREEN_FUTURE = (5, 7, 13, 15)
WRITEUP = "Comparisons with the older standard runs are exploratory because simulation source versions differ."


def figure(title, subtitle, note, *, height=5.0, left=0.105, top=0.73, bottom=0.25, wspace=0.27):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, height))
    fig.subplots_adjust(left=left, right=0.968, top=top, bottom=bottom, wspace=wspace)
    fig.text(0.055, 0.965, title, va="top", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.055, 0.875, subtitle, va="top", fontsize=10, color=MUTED)
    fig.text(0.055, 0.034, note, va="bottom", fontsize=8.5, color=MUTED, linespacing=1.5)
    return fig, axes


def format_axis(ax, title, *, xlabel=None, ylabel=None, grid="y"):
    ax.set_title(title, fontsize=11, loc="left", fontweight="bold", color=INK, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(length=0, labelsize=9, colors=MUTED)
    ax.set_axisbelow(True)
    ax.grid(axis=grid, color=GRID, linewidth=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)


def legend(fig, handles, *, columns, y=0.111):
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.52, y),
        ncol=columns,
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )


def plot_retirement(data, output, *, note=None):
    fig, axes = figure(
        "European production under alternative BF–BOF retirement schedules",
        "Grey future (E–W)  /  European production, 2025–2060",
        note or "Relaxed retirement schedules preserve more production through the 2040s.",
    )
    styles = {
        "standard_E-W": ("Standard retirement schedule", GREY, "-"),
        "previous_BF_sensitivity": ("Initial BF retirement relaxed", GREEN, ":"),
        "BF_sens_new": ("Initial BF and BOF retirement relaxed", BLUE, "-"),
    }
    for ax, metric, name in zip(
        axes, ["iron_production_mt", "steel_primary_mt"], ["Ironmaking", "Primary steelmaking"]
    ):
        for run, (label, colour, style) in styles.items():
            group = data[data.run.eq(run)].sort_values("year")
            if group.empty:
                continue
            ax.plot(group.year, group[metric], color=colour, linestyle=style, label=label, linewidth=2)
            endpoint = group[group.year.eq(2060)]
            ax.scatter(endpoint.year, endpoint[metric], color=colour, s=12, zorder=5)
        ax.set(
            xlim=(2025, 2060.7), ylim=(0, max(100, data[metric].max() * 1.05)), xticks=[2025, 2030, 2040, 2050, 2060]
        )
        format_axis(ax, name, ylabel="Production (Mt/year)")
    legend(fig, axes[0].get_legend_handles_labels()[0], columns=3)
    save(fig, output)


def carbon_target_data(root):
    analysis = root / "analysis"
    standard_path = analysis / "carbon_price_sensitivity_comparison"
    lower_path = analysis / "carbon_price_200_summary"
    audit = pd.read_csv(standard_path / "run_manifest.csv", dtype={"case": str})
    higher = audit.loc[audit.case.eq("600")].set_index("scenario_index")
    for index in (*ASYMMETRIC, *GREEN_FUTURE):
        for target in (200, 600):
            run, _ = completed(root / f"CO2_{target}USD" / f"input_{index}_{target}")
            if effective_target(run) != target:
                raise ValueError(f"{run} does not have the {target} USD endpoint")
            if target == 600 and Path(higher.at[index, "run_dir"]).resolve() != run.resolve():
                raise ValueError(f"The cached 600 USD data do not match {run}")
    keys = ["year", "scenario_index", "scenario_title", "case"]
    tables = []
    for path, cases in ((standard_path, ["400", "600"]), (lower_path, ["200"])):
        prod = pd.read_csv(path / "production.csv", dtype={"case": str})
        emissions = pd.read_csv(path / "emissions.csv", dtype={"case": str})
        tables.append(
            prod[prod.case.isin(cases)].merge(
                emissions.loc[emissions.scope.eq("Global"), keys + ["direct_emissions_mtco2e"]],
                on=keys,
                validate="one_to_one",
            )
        )
    return pd.concat(tables, ignore_index=True)


def plot_carbon_targets(data, output, *, note=None):
    selected = data[data.year.eq(2060)]
    scenarios = (*ASYMMETRIC, *GREEN_FUTURE)
    fig, axes = figure(
        "European primary steel and emissions under alternative carbon prices",
        "2060 outcomes  /  Carbon price reaches its target in 2050  /  USD per tonne of CO₂",
        note or "European ironmaking and primary steelmaking are both zero in the asymmetric cases.\n" + WRITEUP,
        height=5.7,
        top=0.75,
        bottom=0.245,
        wspace=0.22,
    )
    palette = {"200": ORANGE, "400": GREY, "600": BLUE}
    offsets = {"200": -0.22, "400": 0.0, "600": 0.22}
    y = np.arange(len(scenarios), dtype=float)
    y[len(ASYMMETRIC) :] += 0.65
    for ax, metric, title, xlabel in zip(
        axes,
        ["steel_primary_mt", "direct_emissions_mtco2e"],
        ["European primary steel", "Global direct emissions"],
        ["Production (Mt/year)", "Change from 400 USD (%)"],
    ):
        for index, row in zip(scenarios, y):
            group = selected[selected.scenario_index.eq(index)].set_index("case")
            baseline = float(group.at["400", metric])
            for price in palette:
                if price not in group.index:
                    continue
                value = float(group.at[price, metric])
                if metric == "direct_emissions_mtco2e":
                    value = (value / baseline - 1) * 100
                ax.scatter(value, row + offsets[price], color=palette[price], s=23, zorder=3)
        ax.set_yticks(y, [europe.SCENARIO_TITLES[index] for index in scenarios] if ax is axes[0] else [])
        ax.set_ylim(y[-1] + 0.55, -0.55)
        ax.axhline((y[3] + y[4]) / 2, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.9)
        format_axis(ax, title, xlabel=xlabel, grid="x")
    legend(
        fig,
        [
            Line2D([], [], color=colour, marker="o", linestyle="", label=f"{price} USD/tCO₂")
            for price, colour in palette.items()
        ],
        columns=3,
        y=0.127,
    )
    save(fig, output)


def completed(parent):
    match = europe._completed_run(parent)
    if match is None:
        raise ValueError(f"Missing completed run: {parent}")
    return match


def ccs_data(root, audit_output, *, allow_incomplete=False, sensitivity_runs=None):
    analysis = root / "analysis/combined_cost_frontiers"
    manifest = pd.read_csv(analysis / "run_manifest.csv")
    standard = pd.read_csv(analysis / "combined_annualized_support_frontiers.csv")
    standard = standard[standard.family.eq("dri") & standard.scope.eq("eu") & standard.year.isin(YEARS)].copy()
    baseline_ledger = pd.read_csv(analysis / "dri_sourcing_by_country.csv")
    routes = baseline_ledger[baseline_ledger.scope.eq("eu") & baseline_ledger.year.isin(YEARS)].copy()
    routes["storage_cost"] = 30
    standard["storage_cost"] = 30
    cases = []
    config_by_run = {}
    workbook_records = []
    parents = (
        sorted((root / "ccs_sensitivity").glob("anydri_eu_ccs*")) if sensitivity_runs is None else sensitivity_runs
    )
    for parent in parents:
        match = europe._completed_run(parent)
        if match is None and allow_incomplete:
            continue
        run, post = match or completed(parent)
        config = json.loads((run / "simulation_config.json").read_text())
        policy = config["primary_steel_policy"]
        if not policy["enabled"] or policy["iron_origin"] != "eu" or policy["start_year"] != 2035:
            raise ValueError(f"Unexpected primary steel policy in {run}")
        share = float(policy["demand_share"])
        provenance = json.loads((parent / "live/provenance.json").read_text())
        workbook_records.append(
            dict(run_dir=str(run), share=share, master_excel_sha256=provenance["master_excel_sha256"])
        )
        config_by_run[str(run)] = config
        cases.append((run, post, share))
    if not allow_incomplete and sorted(share for _, _, share in cases) != sorted(standard.share.unique()):
        raise ValueError("The CCS sensitivity does not match the baseline quota sweep")
    sensitivity_manifest = pd.DataFrame(workbook_records)
    base_manifest = manifest[manifest.family.eq("dri") & manifest.scope.eq("eu")]
    masters = (
        resolve_master(root, base_manifest, None),
        resolve_master(root, sensitivity_manifest, None),
    )
    for master, expected in zip(masters, (30, 60)):
        costs = pd.read_excel(master, sheet_name="Input costs", usecols=lambda col: col in {"Commodity", *YEARS})
        prices = costs.loc[costs.Commodity.eq("CO2 - stored"), [2050, 2060]].stack()
        if prices.empty or not prices.eq(expected).all():
            raise ValueError(f"CO₂ storage price does not match {expected} USD/t in {master}")
    rates = equity_rates(masters[1])
    support = []
    route_frames = [routes]
    for run, post, share in cases:
        projects = forced_projects(run, "dri").assign(run_dir=str(run))
        projects = annualize_projects(projects, config_by_run, rates)
        fleet = pd.read_csv(run / "plant_agent_fleet_decisions.csv", usecols=["year", "furnace_group_id", "status"])
        fleet = fleet.drop_duplicates(["year", "furnace_group_id"], keep="last")
        plants = pd.read_csv(
            post,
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
        )
        for year in YEARS:
            status = fleet_statuses_at_year(fleet, year)
            support.append(
                dict(
                    year=year,
                    share=share,
                    storage_cost=60,
                    run_dir=str(run),
                    **compliance(run, "dri", year, share),
                    **snapshot_support(projects, year, status),
                )
            )
            trade = pd.read_csv(
                run / "TM" / f"steel_trade_allocations_{year}.csv",
                usecols=["commodity", "source_id", "destination_id", "allocated_volume"],
            )
            route_frames.append(
                iron_sourcing_table(plants[plants.year.eq(year)], trade, "eu").assign(
                    year=year,
                    share=share,
                    storage_cost=60,
                    scope="eu",
                    run_dir=str(run),
                )
            )
    annual = pd.concat([standard, pd.DataFrame(support)], ignore_index=True)
    deliveries = pd.concat(route_frames, ignore_index=True)
    annual.to_csv(audit_output / "ccs_eu_annual_support.csv", index=False)
    deliveries.to_csv(audit_output / "ccs_eu_iron_sourcing.csv", index=False)
    return annual, deliveries


def plot_ccs(annual, deliveries, output, *, note=None):
    fig, axes = figure(
        "European iron supply and support under higher CO₂ storage costs",
        "EC–W  /  Any-primary quota with an EU-origin iron requirement",
        "Storage cost rises from 30 to 60 USD/tCO₂ stored, with corresponding fallback material costs. The NPV gap includes forced ironmaking and EAF projects.\n"
        + (note or WRITEUP),
        height=5.25,
        bottom=0.26,
    )
    comparable = annual.groupby("storage_cost").share.unique()
    common_quota = max(set(comparable[30]) & set(comparable[60]))
    route_data = deliveries[deliveries.share.eq(common_quota)].rename(columns={"technology_route": "route"})
    styles = route_styles(route_data)
    volumes = route_data.groupby(["year", "storage_cost", "route"]).iron_delivered_to_eu_steel_t.sum() / 1e6
    ax = axes[0]
    positions = [0, 1, 2.45, 3.45]
    for position, (year, storage) in zip(positions, [(year, storage) for year in YEARS for storage in (30, 60)]):
        bottom = 0.0
        for route, (_, colour) in styles.items():
            value = volumes.get((year, storage, route), 0.0)
            ax.bar(position, value, bottom=bottom, color=colour, width=0.72)
            if value >= 3:
                ax.text(
                    position,
                    bottom + value / 2,
                    f"{value:.0f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if route == "DRI (hydrogen)" else INK,
                )
            bottom += value
    y_max = max(46, float(volumes.groupby(level=[0, 1]).sum().max()) * 1.16)
    ax.set(ylim=(0, y_max), xticks=positions, xticklabels=["30", "60", "30", "60"])
    for x, year in zip((0.5, 2.95), YEARS):
        ax.text(x, y_max * 0.9, str(year), ha="center", fontsize=9, fontweight="bold", color=INK)
    format_axis(
        ax,
        f"Iron delivered at the {common_quota:.0%} quota",
        xlabel="Storage cost (USD/tCO₂)",
        ylabel="Iron delivered (Mt/year)",
    )
    ax = axes[1]
    year_colours = dict(zip(YEARS, (BLUE, ORANGE)))
    for (year, storage), group in annual.groupby(["year", "storage_cost"]):
        group = group.set_index("share").reindex([0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]).reset_index()
        ax.plot(
            group.share * 100,
            group.annualized_support_usd_per_year / 1e9,
            color=year_colours[year],
            linestyle="--" if storage == 30 else "-",
            linewidth=1.8,
        )
        for unmet, part in group.groupby("material_shortfall"):
            ax.scatter(
                part.share * 100,
                part.annualized_support_usd_per_year / 1e9,
                edgecolor=year_colours[year],
                facecolor="white" if unmet else year_colours[year],
                s=20,
                linewidth=0.9,
                zorder=4,
            )
    ax.set(xlim=(0, 32), ylim=(0, None), xticks=[2, 5, 10, 15, 20, 25, 30])
    format_axis(
        ax,
        "Annualized NPV gap across quotas",
        xlabel="Requested quota (% of steel demand)",
        ylabel="Annualized NPV gap (USD billion/year)",
    )
    handles = [Patch(color=colour, label=label) for label, colour in styles.values()]
    handles += [Line2D([], [], color=colour, label=str(year)) for year, colour in year_colours.items()]
    handles += [
        Line2D([], [], color=GREY, linestyle=line, label=f"{storage} USD/tCO₂")
        for storage, line in ((30, "--"), (60, "-"))
    ]
    if annual.material_shortfall.any():
        handles.append(
            Line2D([], [], color=GREY, marker="o", markerfacecolor="white", linestyle="", label="Quota shortfall")
        )
    legend(fig, handles, columns=len(handles), y=0.13)
    save(fig, output)


def row_carbon_data(root, audit_output, *, sensitivity_runs=None):
    frames = []
    rates = []
    for index in ASYMMETRIC:
        sensitivity = sensitivity_runs[index] if sensitivity_runs else root / "co2_sensitivity" / f"co2price_{index}"
        parents = (root / "std" / f"master_input_{index}", sensitivity)
        variant = {}
        for case, parent in zip(("Standard", "Systemiq prices"), parents):
            run, post = completed(parent)
            provenance = json.loads((parent / "live/provenance.json").read_text())
            manifest = pd.DataFrame({"master_excel_sha256": [provenance["master_excel_sha256"]]})
            master = resolve_master(root, manifest, None)
            sheet = pd.read_excel(
                master,
                sheet_name="Carbon cost",
                usecols=lambda col: col == "ISO 3-letter code_Bloc" or isinstance(col, int) and 2025 <= col <= 2060,
            )
            prices = sheet.set_index("ISO 3-letter code_Bloc").dropna(how="all")
            variant[case] = prices
            cols = ["year", "furnace_group_id", "product", "production", "iso3", "feedstock", "demand", DIRECT]
            plants = pd.read_csv(post, usecols=cols)
            meta = plants.drop_duplicates(["year", "furnace_group_id"])
            produced = meta[meta.production.gt(0) & meta["product"].isin(["iron", "steel"])]
            origin = europe._steel_origin(plants)
            primary = origin.loc[origin.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)].groupby("year").steel_primary_mt.sum()
            emissions = produced.groupby("year")[DIRECT].sum() / 1e6
            frames.append(
                pd.DataFrame(
                    {
                        "year": emissions.index,
                        "scenario_index": index,
                        "scenario_title": europe.SCENARIO_TITLES[index],
                        "case": case,
                        "europe_primary_steel_mt": primary.reindex(emissions.index, fill_value=0).to_numpy(),
                        "global_direct_emissions_mtco2e": emissions.to_numpy(),
                        "run_dir": str(run),
                    }
                )
            )
        standard, systemiq = variant["Standard"].align(variant["Systemiq prices"], join="outer")
        changes = systemiq.sub(standard).fillna(0)
        changed = changes[changes.ne(0).any(axis=1)]
        if changed.index.isin(europe.EUROPE_ANALYSIS_ISO3 | {"EU", "EFTA/EUCU"}).any():
            raise ValueError(f"European carbon prices differ in Systemiq workbook for scenario {index}")
        rates.append(systemiq.loc[changed.index, [2025, *YEARS]].reset_index().assign(scenario_index=index))
        for frame in frames[-2:]:
            frame["changed_carbon_price_rows"] = len(changed)
    data = pd.concat(frames, ignore_index=True)
    data.to_csv(audit_output / "non_european_carbon_price_outcomes.csv", index=False)
    pd.concat(rates, ignore_index=True).to_csv(audit_output / "non_european_carbon_price_inputs.csv", index=False)
    return data


def plot_row_carbon(data, output, *, note=None):
    fig, axes = figure(
        "Production and emissions with non-European carbon prices",
        "Asymmetric EC–W family  /  Systemiq workbook prices in selected non-European countries",
        "Shaded areas span the four subsidy combinations. Hatched bars mark reruns with unchanged carbon-price inputs.\n"
        + (note or WRITEUP),
        height=5.1,
        bottom=0.265,
    )
    ax = axes[0]
    for case, colour in (("Standard", GREY), ("Systemiq prices", GREEN)):
        sub = data[data.case.eq(case) & data.year.ge(2030)]
        stats = sub.groupby("year").europe_primary_steel_mt.agg(["min", "max", "median"])
        ax.fill_between(stats.index, stats["min"], stats["max"], alpha=0.19, color=colour)
        ax.plot(stats.index, stats["median"], color=colour, linewidth=1.8, label=case)
    ax.set(xlim=(2030, 2060), ylim=(0, None), xticks=[2030, 2040, 2050, 2060])
    format_axis(ax, "European primary steel output", ylabel="Production (Mt/year)")
    ax = axes[1]
    selected = data[data.year.isin(YEARS)].pivot(
        index=["scenario_index", "year"], columns="case", values="global_direct_emissions_mtco2e"
    )
    changes = 100 * (selected["Systemiq prices"] / selected["Standard"] - 1)
    price_rows = data.groupby("scenario_index").changed_carbon_price_rows.first().reindex(ASYMMETRIC)
    for i, (year, colour) in enumerate(zip(YEARS, (BLUE, ORANGE))):
        values = changes.xs(year, level="year").reindex(ASYMMETRIC)
        bars = ax.barh(np.arange(len(ASYMMETRIC)) + (i - 0.5) * 0.29, values, height=0.25, color=colour)
        for bar, value, count in zip(bars, values, price_rows):
            if count == 0:
                bar.set(facecolor="white", edgecolor=colour, hatch="///")
            ax.annotate(
                f"{value:+.1f}%",
                (value, bar.get_y() + bar.get_height() / 2),
                xytext=(-4 if value < 0 else 4, 0),
                textcoords="offset points",
                ha="right" if value < 0 else "left",
                va="center",
                fontsize=8,
                color=MUTED,
            )
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(np.arange(len(ASYMMETRIC)), [europe.SCENARIO_TITLES[index] for index in ASYMMETRIC])
    ax.set_ylim(len(ASYMMETRIC) - 0.5, -0.5)
    ax.margins(x=0.15)
    format_axis(ax, "Change in global direct emissions", xlabel="Change relative to matched standard run (%)", grid="x")
    handles = axes[0].get_legend_handles_labels()[0]
    handles += [Patch(color=colour, label=str(year)) for year, colour in zip(YEARS, (BLUE, ORANGE))]
    legend(fig, handles, columns=4, y=0.132)
    save(fig, output)


def run_analysis(root: Path, output: Path | None = None):
    root = root.resolve()
    audit_output = root / "analysis/sensitivities"
    paper = paper_frontier_figure_dir(root)
    output = output or (paper / "appendix/sensitivities" if paper else audit_output)
    audit_output.mkdir(parents=True, exist_ok=True)
    retirement = pd.read_csv(root / "analysis/BF_sens_new_comparison/annual_eu_production_comparison.csv")
    plot_retirement(retirement, output / "grey_future_bf_bof_retirement.png")
    carbon = carbon_target_data(root)
    plot_carbon_targets(carbon, output / "carbon_price_targets_200_400_600.png")
    support, sourcing = ccs_data(root, audit_output)
    plot_ccs(support, sourcing, output / "higher_ccs_cost_eu_iron.png")
    row_prices = row_carbon_data(root, audit_output)
    plot_row_carbon(row_prices, output / "non_european_carbon_prices.png")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    print(run_analysis(args.results_dir, args.output))
