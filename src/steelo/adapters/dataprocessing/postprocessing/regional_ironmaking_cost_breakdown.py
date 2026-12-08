"""Reconcile reported iron cost-curve values and compare their components by region.

This analyses realised unit-cost snapshots, not unobserved ex-ante bids. The
viewer and engine screens differ; both are exported. No simulation is rerun.
"""

from __future__ import annotations

from .figure_export import save_figure

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from steelo.domain.constants import MINIMUM_PRODUCTION_VOLUME_FOR_COST_CURVE, MINIMUM_UTILIZATION_RATE_FOR_COST_CURVE
from .analysis_scope import EUROPE_ANALYSIS_ISO3
from .europe_scenario_post_analysis import _completed_run
from .route_classification import technology_route_label

PREFIX = "cost_breakdown - "
MATERIAL = PREFIX + "material cost (incl. transport and tariffs)"
EU = "EU+EFTA+UK"
COMPONENTS = {
    "metallic_charge": ("Ore / metallic charge¹", "#a6a6a6"),
    "coking_coal": ("Coking coal", "#5c4033"),
    "coal_pci": ("Coal and PCI", "#303030"),
    "biomass_pci": ("Biomass PCI", "#8c6d31"),
    "natural_gas": ("Natural gas", "#f2c14e"),
    "hydrogen": ("Hydrogen", "#56b4e9"),
    "electricity": ("Electricity", "#e76f51"),
    "other_consumables": ("Other consumables", "#e9cba7"),
    "co2_storage": ("CO₂ storage / disposal", "#8c6bb1"),
    "other_process_net": ("Other energy / by-product net²", "#66a182"),
    "fixed_opex": ("Fixed OPEX", "#b8c95d"),
    "debt_service": ("Debt service", "#cc79a7"),
    "opex_subsidy": ("OPEX subsidy adjustment", "#006d2c"),
    "rounding_residual": ("Reconciliation residual", "#ff0000"),
}
BROAD = {
    "variable_opex": ("Variable OPEX¹", "#a6a6a6"),
    "fixed_opex": COMPONENTS["fixed_opex"],
    "carbon_cost": ("Own-stage carbon cost", "#d73027"),
    "debt_service": COMPONENTS["debt_service"],
    "secondary_adjustment": ("Secondary-output net adjustment", "#66a182"),
    "opex_subsidy": COMPONENTS["opex_subsidy"],
}
# Carbon has its own entry in both accounting views.
COMPONENTS["carbon_cost"] = BROAD["carbon_cost"]
REQUIRED = [
    "year",
    "furnace_group_id",
    "product",
    "region",
    "iso3",
    "technology",
    "chosen_reductant",
    "status",
    "capacity",
    "production",
    "unit_production_cost",
    "unit_vopex",
    "unit_fopex",
    "unit_debt_repayment",
    "unit_secondary_output_costs",
    "unit_carbon_cost",
    "unit_subsidy_opex",
    "feedstock",
]
META = [c for c in REQUIRED if c != "feedstock"]
KEYS = ["scenario", "scenario_index", "scenario_title", "variant", "in_overview", "year"]
MEANS = list(dict.fromkeys([*COMPONENTS, *BROAD, "unit_production_cost", "detail_error_usd_t", "top_error_usd_t"]))


def component_for(column: str) -> str:
    name = column.removeprefix(PREFIX)
    return {
        "material cost (incl. transport and tariffs)": "metallic_charge",
        "coking_coal": "coking_coal",
        "coal": "coal_pci",
        "pci": "coal_pci",
        "bio_pci": "biomass_pci",
        "natural_gas": "natural_gas",
        "hydrogen": "hydrogen",
        "electricity": "electricity",
        "burnt_lime": "other_consumables",
        "burnt_dolomite": "other_consumables",
        "olivine": "other_consumables",
        "co2_stored": "co2_storage",
    }.get(name, "other_process_net")


def decompose(data: pd.DataFrame, active_statuses: list[str], capacity_limit: float) -> pd.DataFrame:
    """Sum already share-weighted feedstock costs, but keep furnace metadata once."""
    missing = set(REQUIRED + [MATERIAL]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing cost-ledger columns: {sorted(missing)}")
    data = data[data["product"].eq("iron")].copy()
    keys = ["year", "furnace_group_id"]
    if data.duplicated(keys + ["feedstock"]).any():
        raise ValueError("Duplicate furnace/year/feedstock rows would double-count costs")
    frame = data.drop_duplicates(keys)[META].set_index(keys).copy()
    raw = [c for c in data if c.startswith(PREFIX) and c != PREFIX + "demand_share_pct"]
    frame[raw] = data.groupby(keys, dropna=False)[raw].sum(min_count=1).fillna(0.0)
    for component in COMPONENTS:
        frame[component] = 0.0
    for column in raw:
        frame[component_for(column)] += frame[column]
    frame["variable_opex"] = frame.unit_vopex
    frame["fixed_opex"] = frame.unit_fopex
    frame["carbon_cost"] = frame.unit_carbon_cost
    frame["debt_service"] = frame.unit_debt_repayment
    frame["secondary_adjustment"] = frame.unit_secondary_output_costs
    frame["opex_subsidy"] = -frame.unit_subsidy_opex
    frame["top_error_usd_t"] = frame.unit_production_cost - frame[list(BROAD)].sum(axis=1)
    frame["detail_error_usd_t"] = frame.unit_production_cost - frame[list(COMPONENTS)].sum(axis=1)
    # A separately exported rounding term closes the plotted ledger exactly.
    frame["rounding_residual"] = frame.detail_error_usd_t
    frame["utilisation"] = frame.production.div(frame.capacity.where(frame.capacity.gt(0)))
    frame["offer_capacity_t"] = frame.capacity * capacity_limit
    frame["viewer_screen"] = (
        frame.unit_production_cost.gt(0) & frame.capacity.gt(0) & np.isfinite(frame.unit_production_cost)
    )
    frame["engine_screen"] = (
        frame.status.str.lower().isin(active_statuses)
        & frame.capacity.gt(0)
        & frame.production.gt(MINIMUM_PRODUCTION_VOLUME_FOR_COST_CURVE)
        & frame.utilisation.gt(MINIMUM_UTILIZATION_RATE_FOR_COST_CURVE)
        & np.isfinite(frame.unit_production_cost)
    )
    participant = frame.viewer_screen | frame.engine_screen
    if (
        frame.loc[
            participant,
            [
                "unit_vopex",
                "unit_fopex",
                "unit_carbon_cost",
                "unit_debt_repayment",
                "unit_secondary_output_costs",
                "unit_subsidy_opex",
            ],
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("Missing ledger values for a participating furnace")
    errors = frame.loc[participant, ["top_error_usd_t", "detail_error_usd_t"]].abs()
    if (errors > 0.001).any().any():
        bad = frame.loc[
            participant & (frame.detail_error_usd_t.abs().gt(0.001) | frame.top_error_usd_t.abs().gt(0.001))
        ]
        raise ValueError(f"Cost components do not reconcile within USD 0.001/t: {bad.index.tolist()[:5]}")
    frame["model_region"] = frame.region
    frame["region"] = np.where(
        frame.iso3.isin(EUROPE_ANALYSIS_ISO3), EU, np.where(frame.region.eq("Europe"), "Other Europe", frame.region)
    )
    frame["technology_route"] = [
        technology_route_label(t, r).replace("DRI", str(t).upper(), 1)
        if str(t).upper().startswith("DRI")
        else technology_route_label(t, r)
        for t, r in zip(frame.technology, frame.chosen_reductant)
    ]
    # Additional ore-grade fields are diagnostic subsets of metallic_charge, not extra costs.
    for grade in ["io_low", "io_mid", "io_high"]:
        frame[f"metallic_{grade}_usd_t"] = (
            data[data.feedstock.eq(grade)].groupby(keys)[MATERIAL].sum().reindex(frame.index, fill_value=0.0)
        )
    return frame.reset_index()


def discover(root: Path) -> list[dict]:
    runs = []
    for parent in sorted((root / "std").iterdir()):
        match = re.fullmatch(r"master_input_(\d+)(_no_CBAM)?", parent.name)
        if not match:
            continue
        completed = _completed_run(parent)
        if not completed:
            raise FileNotFoundError(f"No completed run in {parent}")
        run, csv = completed
        index = int(match[1])
        from .europe_scenario_post_analysis import SCENARIO_TITLES

        runs.append(
            dict(
                scenario=parent.name,
                scenario_index=index,
                scenario_title=SCENARIO_TITLES[index],
                variant="No bloc CBAM" if match[2] else "Standard",
                in_overview=bool(match[2]) or index not in [1, 3, 9, 11],
                run_dir=str(run),
                plants_csv=str(csv),
            )
        )
    if not runs:
        raise FileNotFoundError(f"No standard runs in {root / 'std'}")
    return runs


def extract(runs: list[dict], years: tuple[int, ...]) -> pd.DataFrame:
    frames = []
    for info in runs:
        print(f"Reading and reconciling {info['scenario']}", flush=True)
        config = json.loads((Path(info["run_dir"]) / "simulation_config.json").read_text())
        data = pd.read_csv(
            info["plants_csv"], usecols=lambda c: c in REQUIRED or c.startswith(PREFIX), low_memory=False
        )
        data = data[data.year.isin(years) & data["product"].eq("iron")]
        frame = decompose(data, config["active_statuses"], config["capacity_limit"])
        for name in KEYS[:-1]:
            frame[name] = info[name]
        frame["run_dir"] = info["run_dir"]
        frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    result["merit_rank_engine_screen"] = np.nan
    result["cumulative_offer_capacity_t"] = np.nan
    for _, selected in result[result.engine_screen].groupby(["scenario", "year"]):
        selected = selected.sort_values(["unit_production_cost", "furnace_group_id"])
        result.loc[selected.index, "merit_rank_engine_screen"] = np.arange(1, len(selected) + 1)
        result.loc[selected.index, "cumulative_offer_capacity_t"] = selected.offer_capacity_t.cumsum()
    return result


def summarise(frame: pd.DataFrame, geography: str = "region", *, by_technology: bool = False) -> pd.DataFrame:
    keys = KEYS + [geography] + (["technology_route"] if by_technology else [])
    # Explicit empty groups distinguish absent bidders from a zero-cost observation.
    scenarios = frame[KEYS].drop_duplicates()
    places = (
        [EU] + sorted(set(frame[geography].dropna()) - {EU})
        if geography == "region"
        else sorted(frame[geography].dropna().unique())
    )
    grid = (
        scenarios.merge(pd.DataFrame({geography: places}), how="cross")
        if not by_technology
        else frame[keys].drop_duplicates()
    )
    output = []
    extra = ["metallic_io_low_usd_t", "metallic_io_mid_usd_t", "metallic_io_high_usd_t"]
    for population in ["engine_screen", "viewer_screen"]:
        selected = frame[frame[population]].copy()
        for weighting, column in [
            ("capacity", "offer_capacity_t"),
            ("production", "production"),
            ("equal_furnace", None),
        ]:
            records = []
            for group_keys, group in selected.groupby(keys, dropna=False, sort=False):
                weights = group[column] if column else pd.Series(1.0, index=group.index)
                record = dict(zip(keys, group_keys))
                record.update(
                    n_furnaces=len(group),
                    production_t=group.production.sum(),
                    offer_capacity_t=group.offer_capacity_t.sum(),
                    mean_utilisation=group.production.sum() / group.capacity.sum(),
                )
                for name in MEANS + extra:
                    record[name] = np.average(group[name], weights=weights) if weights.sum() > 0 else np.nan
                record["weighted_abs_reconciliation_error_usd_t"] = (
                    np.average(group.detail_error_usd_t.abs(), weights=weights) if weights.sum() > 0 else np.nan
                )
                record["max_abs_reconciliation_error_usd_t"] = group.detail_error_usd_t.abs().max()
                records.append(record)
            means = pd.DataFrame(
                records,
                columns=keys
                + [
                    "n_furnaces",
                    "production_t",
                    "offer_capacity_t",
                    "mean_utilisation",
                    *MEANS,
                    *extra,
                    "weighted_abs_reconciliation_error_usd_t",
                    "max_abs_reconciliation_error_usd_t",
                ],
            )
            table = grid.merge(means, on=keys, how="left", validate="one_to_one")
            for count in ["n_furnaces", "production_t", "offer_capacity_t"]:
                table[count] = table[count].fillna(0)
            table["population"], table["weighting"] = population, weighting
            output.append(table)
    return pd.concat(output, ignore_index=True)


def draw_breakdown(
    data: pd.DataFrame, output: Path, title: str, years: tuple[int, ...], *, broad: bool = False
) -> None:
    definitions = BROAD if broad else COMPONENTS
    components = [c for c in definitions if data[c].abs().max() > 0.001]
    regions = [EU] + sorted(set(data.region) - {EU})
    fig, axes = plt.subplots(1, len(years), figsize=(8.5 * len(years), 9), sharex=True, squeeze=False)
    lower, upper = 0.0, 0.0
    for axis, year in zip(axes.flat, years):
        selected = data[data.year.eq(year)].set_index("region").reindex(regions)
        y = np.arange(len(regions))
        positive, negative = np.zeros(len(regions)), np.zeros(len(regions))
        for component in components:
            values = selected[component].fillna(0).to_numpy()
            bottom = np.where(values >= 0, positive, negative)
            axis.barh(y, values, left=bottom, color=definitions[component][1], height=0.7)
            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)
        axis.scatter(selected.unit_production_cost, y, marker="D", color="black", s=22, zorder=5)
        for position, (_, row) in enumerate(selected.iterrows()):
            if pd.isna(row.unit_production_cost):
                axis.text(2, position, "No observations", ha="left", va="center", fontsize=9, color="#666666")
        lower, upper = min(lower, negative.min()), max(upper, positive.max())
        axis.set_yticks(y, [f"{r} (n={int(n) if pd.notna(n) else 0})" for r, n in zip(regions, selected.n_furnaces)])
        axis.tick_params(axis="y", labelleft=True)
        axis.set_title(str(year))
        axis.set_xlabel("Recorded unit production cost [USD/t iron]")
        axis.axvline(0, color="black", linewidth=0.7)
        axis.grid(axis="x", alpha=0.25)
        axis.set_axisbelow(True)
        axis.invert_yaxis()
    axes[0, 0].set_xlim(lower - 15, max(upper * 1.08, 100))
    handles = [Patch(facecolor=definitions[c][1], label=definitions[c][0]) for c in components]
    handles.append(Line2D([], [], color="black", marker="D", linestyle="", label="Net average cost"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=5, frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=16)
    fig.text(
        0.5,
        0.015,
        "Capacity-weighted means; end-of-year engine-screen participants (>50 kt/a, >30% utilisation, active status).\n"
        "¹ Metallic inputs include inbound freight/tariffs and embodied costs. Energy/carbon/debt costs are as booked, net of applicable support.\n"
        "² Negative stacks include by-product credits. No outbound freight or destination CBAM is added. These are reported costs, not ex-ante offers.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.19, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_viewer(summary: pd.DataFrame, routes: pd.DataFrame, destination: Path) -> None:
    from plotly.offline import get_plotlyjs

    columns = [
        "scenario",
        "scenario_title",
        "variant",
        "year",
        "region",
        "population",
        "weighting",
        "technology_route",
        "n_furnaces",
        "production_t",
        "offer_capacity_t",
        "unit_production_cost",
        *COMPONENTS,
        *BROAD,
    ]
    data = pd.concat([summary.assign(technology_route="All routes"), routes], ignore_index=True)
    data = data[list(dict.fromkeys(columns))].astype(object).where(pd.notna(data), None)
    packed = json.dumps(data.to_dict("records"), ensure_ascii=False, allow_nan=False).replace("</", "<\\/")
    definitions = json.dumps(COMPONENTS, ensure_ascii=False)
    template = """<!doctype html><html><head><meta charset="utf-8"><title>Regional iron cost components</title>
<style>body{font:15px system-ui;margin:30px}select{margin:8px;padding:6px}#chart{width:100%;height:850px}p{max-width:1200px}</style>
<script>__PLOTLY__</script></head><body><h1>Regional ironmaking cost components</h1>
<p>Reported unit costs, not unobserved ex-ante offers. The primary screen follows the engine's active-status, production and utilisation cutoffs on the saved snapshot. The viewer screen instead keeps positive cost and capacity. Capacity weights match merit-curve widths; production and equal-furnace weights are alternatives. Europe means EU27+EFTA+UK; other European countries are separate.</p>
<label>Run<select id="scenario"></select></label><label>Year<select id="year"></select></label>
<label>Population<select id="population"></select></label><label>Average<select id="weighting"></select></label>
<label>Technology<select id="technology_route"></select></label><div id="chart"></div>
<p>Material costs include inbound freight/tariffs and embodied costs. Costs already include applicable energy subsidies and financing support. Do not subtract total subsidy columns again. Outbound transport, destination CBAM and markups are not added. Missing regional observations do not imply zero costs. Differences between regions also reflect technology, ore, vintage and utilisation composition.</p>
<script>const rows=__DATA__, defs=__DEFS__;
for(const id of ['scenario','year','population','weighting','technology_route']){
const values=[...new Set(rows.map(r=>r[id]))]; if(id==='technology_route')values.sort((a,b)=>a==='All routes'?-1:b==='All routes'?1:a.localeCompare(b));
for(const value of values){const o=document.createElement('option');o.value=value;const labels={engine_screen:'Engine-eligible snapshot',viewer_screen:'Cost-curve viewer',capacity:'Capacity weighted',production:'Production weighted',equal_furnace:'Equal weight per furnace'};const row=rows.find(r=>r.scenario===value);o.textContent=id==='scenario'&&row?row.scenario_title+' · '+row.variant+' ('+value+')':labels[value]||value;document.getElementById(id).appendChild(o);}document.getElementById(id).onchange=draw;}
function draw(){const selected=rows.filter(r=>['scenario','year','population','weighting','technology_route'].every(k=>String(r[k])===document.getElementById(k).value)).sort((a,b)=>a.region==='EU+EFTA+UK'?-1:b.region==='EU+EFTA+UK'?1:a.region.localeCompare(b.region));
const labels=selected.map(r=>r.region+' (n='+r.n_furnaces+')');const traces=Object.entries(defs).filter(([key])=>selected.some(r=>Math.abs(r[key]||0)>.001)).map(([key,[label,colour]])=>({type:'bar',orientation:'h',name:label,y:labels,x:selected.map(r=>r[key]),marker:{color:colour},hovertemplate:'%{y}<br>'+label+': %{x:.2f} USD/t<extra></extra>'}));
traces.push({type:'scatter',mode:'markers',name:'Net average cost',y:labels,x:selected.map(r=>r.unit_production_cost),marker:{color:'black',symbol:'diamond',size:8},hovertemplate:'%{y}<br>Average: %{x:.2f} USD/t<extra></extra>'});
Plotly.newPlot('chart',traces,{barmode:'relative',title:selected.length?selected[0].scenario_title+' · '+selected[0].variant:'No observations',margin:{l:230,b:180,t:65},xaxis:{title:'USD/t iron',zeroline:true},yaxis:{autorange:'reversed'},legend:{orientation:'h',y:-.17}},{responsive:true});}draw();</script></body></html>"""
    destination.write_text(
        template.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", packed).replace("__DEFS__", definitions)
    )


def draw_ng_dri_geography(info: dict, output: Path) -> None:
    """Track physical NG-DRI capacity and output, without relocating plants."""
    columns = ["year", "furnace_group_id", "iso3", "technology", "chosen_reductant", "status", "capacity", "production"]
    data = pd.read_csv(info["plants_csv"], usecols=columns).drop_duplicates(["year", "furnace_group_id"])
    config = json.loads((Path(info["run_dir"]) / "simulation_config.json").read_text())
    years = sorted(data.year.unique())
    selected = data[
        data.technology.eq("DRI")
        & data.chosen_reductant.eq("natural_gas")
        & data.status.str.lower().isin(config["active_statuses"])
    ]
    country = selected.groupby(["year", "iso3"])[["capacity", "production"]].sum().reset_index()
    country.to_csv(output / f"{info['scenario']}_ng_dri_geography.csv", index=False)
    top = country.groupby("iso3").production.sum().nlargest(8).index.tolist()
    labels = top + ["Other countries"]
    palette = [plt.get_cmap("tab10")(i) for i in range(len(labels))]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    for ax, column, title in zip(axes, ["capacity", "production"], ["Active nameplate capacity", "Production"]):
        table = country.pivot(index="year", columns="iso3", values=column).reindex(years).fillna(0) / 1e6
        table["Other countries"] = table.drop(columns=top, errors="ignore").sum(axis=1)
        ax.stackplot(
            table.index, *[table.get(c, pd.Series(0, index=table.index)) for c in labels], labels=labels, colors=palette
        )
        ax.set(ylabel="Mt/a", title=title, ylim=(0, None))
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", ncol=3, fontsize=9)
    axes[1].set_xlabel("Year")
    fig.suptitle(f"NG-DRI geography over time · {info['scenario_title']}", fontsize=16)
    fig.text(
        0.5,
        0.02,
        "Countries are fixed plant locations. Changes reflect additions, closures, route changes and utilisation; closed snapshots are excluded.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    save_figure(fig, output / f"{info['scenario']}_ng_dri_geography.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analysis(root: Path, years: tuple[int, ...] = (2050, 2060), *, reuse: bool = False) -> Path:
    root = root.resolve()
    output = root / "analysis/ironmaking_bid_cost_breakdown"
    output.mkdir(parents=True, exist_ok=True)
    runs = discover(root)
    manifest = [
        {**r, "size": Path(r["plants_csv"]).stat().st_size, "mtime_ns": Path(r["plants_csv"]).stat().st_mtime_ns}
        for r in runs
    ]
    stamp = dict(years=list(years), schema=1, runs=manifest)
    stamp_path = output / "extraction_manifest.json"
    if reuse and stamp_path.exists() and json.loads(stamp_path.read_text()) == stamp:
        frame = pd.read_csv(output / "furnace_bid_components.csv", low_memory=False)
    else:
        frame = extract(runs, years)
        frame.to_csv(output / "furnace_bid_components.csv", index=False)
        stamp_path.write_text(json.dumps(stamp, indent=2))
    summary = summarise(frame)
    routes = summarise(frame, by_technology=True)
    countries = summarise(frame, "iso3")
    for name, table in [
        ("regional_component_means", summary),
        ("regional_technology_means", routes),
        ("country_component_means", countries),
    ]:
        table.to_csv(output / f"{name}.csv", index=False)
    # Unit costs are undefined for idle furnaces. Audit only the two included
    # populations, while retaining all snapshot counts in the coverage table.
    frame["participating_abs_error_usd_t"] = frame.detail_error_usd_t.abs().where(
        frame.engine_screen | frame.viewer_screen
    )
    coverage = (
        frame.groupby(KEYS + ["region"], dropna=False)
        .agg(
            snapshot_furnaces=("furnace_group_id", "size"),
            engine_screen_furnaces=("engine_screen", "sum"),
            viewer_screen_furnaces=("viewer_screen", "sum"),
            max_abs_error_usd_t=("participating_abs_error_usd_t", "max"),
        )
        .reset_index()
    )
    coverage.to_csv(output / "participation_audit.csv", index=False)
    reference = routes[routes.region.eq(EU)].drop(columns="region")
    difference = routes.merge(
        reference,
        on=KEYS + ["technology_route", "population", "weighting"],
        suffixes=("", "_eu"),
        validate="many_to_one",
    )
    for c in MEANS:
        difference[f"eu_minus_region_{c}"] = difference[f"{c}_eu"] - difference[c]
    difference.to_csv(output / "same_route_europe_minus_region.csv", index=False)
    selected = summary[summary.population.eq("engine_screen") & summary.weighting.eq("capacity")]
    for info in runs:
        group = selected[selected.scenario.eq(info["scenario"])]
        draw_breakdown(
            group,
            output / "per_scenario" / f"{info['scenario']}_detailed.png",
            f"Ironmaking cost components · {info['scenario_title']} · {info['variant']}",
            years,
        )
        from .europe_bf_exit_diagnostics import draw_exit_diagnostic

        draw_exit_diagnostic(info, output)
        if info["scenario_index"] == 0 and info["in_overview"]:
            draw_ng_dri_geography(info, output)
    for i in [0, 5, 1]:
        group = selected[selected.scenario_index.eq(i) & selected.in_overview]
        if not group.empty:
            draw_breakdown(
                group,
                output / f"overview_{i}_ledger.png",
                f"Ironmaking cost ledger · {group.scenario_title.iloc[0]} · overview",
                years,
                broad=True,
            )
    for index, route, slug in [(0, "DRI (natural gas)", "natural_gas"), (5, "DRI (hydrogen)", "hydrogen")]:
        group = routes[
            routes.scenario_index.eq(index)
            & routes.in_overview
            & routes.population.eq("engine_screen")
            & routes.weighting.eq("capacity")
            & routes.technology_route.eq(route)
        ]
        if not group.empty:
            draw_breakdown(
                group,
                output / f"same_route_{index}_dri_{slug}.png",
                f"Same technology: {route} · {group.scenario_title.iloc[0]} · overview",
                years,
            )
    write_viewer(summary, routes, output / "regional_bid_components.html")
    (output / "methodology.txt").write_text(
        f"REGIONAL IRONMAKING REPORTED COSTS — {'/'.join(map(str, years))}\n\n"
        "Scope: every standard run and the four paired no-CBAM variants in std/. in_overview substitutes off variants for 1,3,9,11, matching the paper.\n"
        "The cost_curves viewer ranks reported unit_production_cost. These are ex-post all-in cost snapshots, not recorded ex-ante offers or LP objective coefficients. Annual dispatch uses a different variable-cost chain objective.\n"
        "Primary engine_screen: active status as configured, production >50,000 t/a and production/capacity >0.3, positive capacity and finite cost. These are the engine rules applied to the saved snapshot, not an assertion of identical within-year timing.\n"
        "Alternative viewer_screen: positive unit_production_cost and capacity, without status/production cutoffs, matching the viewer. Closed-at-snapshot furnaces can retain values from their last operating year. Both populations and their counts are exported. Idle zero-cost rows are not hypothetical zero-cost offers.\n"
        "Regions: EU27+EFTA+UK as a fixed scope; raw model Europe outside that scope is Other Europe; all other model regions retained. Original model_region and iso3 remain in furnace data.\n"
        "One metadata row per furnace/year. Feedstock breakdowns are already product-share-weighted USD/t iron and are SUMMED, not averaged or weighted by demand shares again. demand_share_pct is a physical coefficient and is excluded from cost sums.\n"
        "Identity: cost = variable OPEX + fixed OPEX + own carbon + current debt service + secondary-output net adjustment - OPEX subsidy. Detailed material/carrier/output components + fixed OPEX + own carbon + debt - OPEX subsidy independently reproduce this identity. Errors must be <= USD 0.001/t for all included furnaces. Rounding residuals are exported explicitly.\n"
        "Capacity averages weight by configured capacity_limit * capacity, matching merit-curve widths. Production averages weight by actual production; equal_furnace is an unweighted sensitivity. Empty cells are NaN, never zero. n_furnaces, volumes and utilisation accompany means. Negative components are credits/subsidies. Black diamonds in PNGs are net averages.\n"
        "Energy costs already reflect energy subsidies; financing already reflects relevant CAPEX/debt support. Do not subtract total_subsidy again. Debt service is current booked financing, not annualised new-build CAPEX.\n"
        "Fixed OPEX and debt per tonne already use the model's current utilisation and minimum-utilisation floors; do not divide them by utilisation again. These burdens may partly be consequences of dispatch. The curve does not recover a new investment's full capital cost or required equity return. Negative carbon entries are retained as recorded credits, not floored to zero.\n"
        "Metallic charge includes ore/intermediate prices and inbound freight/tariffs/embodied costs. The CSVs additionally separate ore grades as subsets, not extra costs. Freight versus raw-material price cannot be isolated from this bundled entry alone. Raw cost_breakdown columns remain in the furnace CSV.\n"
        "No destination CBAM, outbound freight, steel conversion, mark-up or scarcity price premium is added. This is a plant-gate cost comparison, not a delivered-EU landed-cost comparison.\n"
        "Regional means mix technologies, ore charges, vintages and utilisation. regional_technology_means and same_route_europe_minus_region provide descriptive within-route comparisons; they do not identify causal location effects. No European participants means no surviving-fleet cost comparison, not a zero European cost. Earlier years or consistently valued candidate plants are needed to explain exit.\n"
        "EU BF exit companion figures cover all saved years for unabated BF. Active fleet output excludes closed snapshots, which can retain stale production. Closure events use pam_motions source: input_data denotes expiry of an input-set clock without a prior model build/switch/renovation; pam denotes model-origin events, not necessarily a negative-NPV decision. Source does not identify the precise economic trigger. The cumulative historic balance at the last snapshot strictly before closure is not NPV or annual profit. Closure-specific NPVs are absent from these exports; no missing NPVs are inferred. Global price and output-weighted surviving-fleet cost are descriptive and do not reconstruct the dispatch objective.\n"
        "Price-buffer shading identifies years where the saved iron price reconciles exactly (absolute tolerance USD 0.00001/t) with the configured iron_price_buffer plus the last cost-curve entry below iron_market_clearing_share times screened capacity. Pegged-price runs are not classified. Non-matches are unclassified, not proof of no buffer. The reference line subtracts only identified buffers; actual model prices are retained. This is a visual decomposition, not a re-simulation without the buffer. The cost-curve buffer is separate from the trade LP's unmet-demand penalty, and can trigger before physical capacity is exhausted.\n"
        "A carrier's USD/t component combines its input price and process requirement; those effects cannot be separated from these cost columns alone.\n"
        "Reproduce with: MPLBACKEND=Agg .venv/bin/python -m steelo.adapters.dataprocessing.postprocessing.regional_ironmaking_cost_breakdown cluster/results_11_23 --years 2050 2060. Add --reuse to reuse unchanged furnace extraction.\n"
    )
    links = [
        "<h1>Regional ironmaking cost components</h1>",
        '<p><a href="regional_bid_components.html">Interactive region / technology / weighting explorer</a> · <a href="methodology.txt">Definitions and accounting</a></p>',
    ]
    for path in sorted(output.glob("*.png")) + sorted((output / "per_scenario").glob("*.png")):
        rel = path.relative_to(output).as_posix()
        links.append(f'<p><a href="{rel}">{path.stem}</a></p>')
    for path in sorted(output.glob("*.csv")):
        links.append(f'<p><a href="{path.name}">{path.name}</a></p>')
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:35px}</style>' + "".join(links)
    )
    print("Results:", output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--years", type=int, nargs="+", default=[2050, 2060])
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run_analysis(args.results_dir, tuple(args.years), reuse=args.reuse)


if __name__ == "__main__":
    main()
