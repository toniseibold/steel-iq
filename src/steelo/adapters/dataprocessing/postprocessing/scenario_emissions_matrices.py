"""Annual emissions and flow-traced primary-steel intensity for the 16 main runs."""

from __future__ import annotations

from .figure_export import save_figure

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .analysis_scope import EUROPE_ANALYSIS_ISO3
from .europe_scenario_post_analysis import METALLIC_INPUTS, _completed_run
from .world_scenario_analysis import SCENARIO_GRID_ORDER, SCENARIO_TITLES

DIRECT = "emissions_rs-inspired_direct_ghg"
INDIRECT = "emissions_rs-inspired_indirect_ghg"
FG = "Plant-FurnaceGroup"
COLORS = {"Global": "#424242", "EU+EFTA+UK": "#0072b2"}
METALS = set(METALLIC_INPUTS) | {"iron", "electrolytic_iron"}
IRON = METALS - {"scrap"}
COLUMNS = ["year", "furnace_group_id", "iso3", "product", "production", DIRECT, INDIRECT]
FLOW_COLUMNS = ["source_type", "source_id", "destination_type", "destination_id", "commodity", "allocated_volume"]


def trace_steel_emissions(metadata: pd.DataFrame, allocations: pd.DataFrame):
    """Trace iron-stage emissions to steelmakers, then split conversion emissions.

    Primary steel output and its conversion emissions use the metallic-input mass
    fraction, matching the existing production plots. All iron-stage emissions
    reaching a steelmaker belong to its primary fraction. EU scope follows the
    steelmaker, including imported iron, rather than the emitting ironworks.
    """
    meta = metadata.drop_duplicates("furnace_group_id").set_index("furnace_group_id").copy()
    flows = allocations[allocations.allocated_volume.gt(0)].copy()
    shipped = flows[flows.source_type.eq(FG) & flows.commodity.isin(IRON | {"steel"})]
    volume = shipped.groupby("source_id").allocated_volume.sum()
    unknown = set(volume.index) - set(meta.index)
    if unknown:
        raise ValueError(f"Shipping furnaces missing from emissions data: {sorted(unknown)[:5]}")
    steel = meta[meta["product"].eq("steel") & meta.production.gt(0)].copy()
    difference = (volume.reindex(steel.index, fill_value=0) - steel.production).abs()
    if difference.max() > 1:
        raise ValueError(f"Steel shipments do not reconcile with production: {difference.max():g} t")
    inputs = flows[
        flows.destination_type.eq(FG) & flows.destination_id.isin(steel.index) & flows.commodity.isin(METALS)
    ].copy()
    inputs["primary"] = inputs.allocated_volume.where(inputs.commodity.ne("scrap"), 0.0)
    charges = inputs.groupby("destination_id")[["allocated_volume", "primary"]].sum()
    missing = set(steel.index) - set(charges.index)
    if missing:
        raise ValueError(f"Producing steelmakers lack metallic inputs: {sorted(missing)[:5]}")
    steel["primary_share"] = charges.primary / charges.allocated_volume
    steel["primary_t"] = steel.production * steel.primary_share

    edges = shipped[shipped.destination_type.eq(FG)]
    successors = defaultdict(list)
    indegree = dict.fromkeys(volume.index, 0)
    for row in edges.itertuples():
        if row.destination_id not in indegree:
            raise ValueError(f"Intermediate recipient ships no output: {row.destination_id}")
        successors[row.source_id].append((row.destination_id, row.allocated_volume / volume[row.source_id]))
        indegree[row.destination_id] += 1
    carried = {key: np.zeros(2) for key in volume.index}
    products = meta["product"].to_dict()
    own_emissions = {key: row for key, row in zip(meta.index, meta[[DIRECT, INDIRECT]].to_numpy(dtype=float))}
    queue = deque(key for key, degree in indegree.items() if degree == 0)
    visited = 0
    for_steel = {}
    while queue:
        key = queue.popleft()
        visited += 1
        if products[key] == "iron":
            carried[key] += own_emissions[key]
        elif products[key] == "steel":
            for_steel[key] = carried[key].copy()
        for destination, fraction in successors[key]:
            carried[destination] += carried[key] * fraction
            indegree[destination] -= 1
            if indegree[destination] == 0:
                queue.append(destination)
    if visited != len(volume):
        raise ValueError("Cycle in intermediate trade graph")
    upstream = pd.DataFrame.from_dict(for_steel, orient="index", columns=["iron_direct", "iron_indirect"])
    steel = steel.join(upstream).fillna({"iron_direct": 0, "iron_indirect": 0})
    steel["primary_direct"] = steel.iron_direct + steel[DIRECT] * steel.primary_share
    steel["primary_indirect"] = steel.iron_indirect + steel[INDIRECT] * steel.primary_share
    steel["secondary_t"] = steel.production - steel.primary_t
    steel["secondary_direct"] = steel[DIRECT] * (1 - steel.primary_share)
    steel["secondary_indirect"] = steel[INDIRECT] * (1 - steel.primary_share)
    steel["all_direct"] = steel[DIRECT] + steel.iron_direct
    steel["all_indirect"] = steel[INDIRECT] + steel.iron_indirect
    produced = meta[meta["product"].isin(["iron", "steel"]) & meta.production.gt(0)]
    expected = produced.loc[produced["product"].eq("iron"), [DIRECT, INDIRECT]].sum().sum()
    traced = steel[["iron_direct", "iron_indirect"]].sum().sum()
    if not np.isclose(expected, traced, atol=1, rtol=1e-9):
        raise ValueError(f"Iron-stage emissions not conserved: exported {expected:g}, traced {traced:g}")
    return meta, steel, volume, float(difference.max()) if len(difference) else 0


def annual_metrics(metadata: pd.DataFrame, allocations: pd.DataFrame, minimum_primary_t: float = 100000) -> list[dict]:
    """Global and EU primary-steel intensity and site-attributed annual totals."""
    meta, steel, volume, volume_error = trace_steel_emissions(metadata, allocations)
    produced = meta[meta["product"].isin(["iron", "steel"]) & meta.production.gt(0)]
    records = []
    for scope in COLORS:
        eu = scope != "Global"
        plants = produced[produced.iso3.isin(EUROPE_ANALYSIS_ISO3)] if eu else produced
        primary = steel[steel.iso3.isin(EUROPE_ANALYSIS_ISO3)] if eu else steel
        denominator = float(primary.primary_t.sum())
        primary_emissions = float((primary.primary_direct + primary.primary_indirect).sum())
        records.append(
            dict(
                scope=scope,
                direct_emissions_tco2e=float(plants[DIRECT].sum()),
                indirect_emissions_tco2e=float(plants[INDIRECT].sum()),
                total_emissions_mtco2e=float(plants[[DIRECT, INDIRECT]].sum().sum()) / 1e6,
                primary_steel_t=denominator,
                primary_chain_direct_tco2e=float(primary.primary_direct.sum()),
                primary_chain_indirect_tco2e=float(primary.primary_indirect.sum()),
                primary_intensity_tco2e_t=primary_emissions / denominator
                if denominator >= minimum_primary_t
                else np.nan,
                negligible_primary_production=denominator < minimum_primary_t,
                unshipped_emissions_tco2e=float(
                    produced.loc[~produced.index.isin(volume.index), [DIRECT, INDIRECT]].sum().sum()
                ),
                max_steel_volume_error_t=volume_error,
            )
        )
    return records


def direct_only_summary(data: pd.DataFrame, minimum_primary_t: float) -> pd.DataFrame:
    """Select direct emissions for publication while retaining both raw scopes.

    Cached flow tracing stores scopes separately, so this requires no simulation
    rerun. Explicit combined-scope columns preserve the earlier accounting.
    """
    data = data.copy()
    valid = data.primary_steel_t.ge(minimum_primary_t) & data.primary_steel_t.gt(0)
    data["direct_indirect_total_emissions_mtco2e"] = (data.direct_emissions_tco2e + data.indirect_emissions_tco2e) / 1e6
    data["direct_indirect_primary_intensity_tco2e_t"] = (
        data.primary_chain_direct_tco2e + data.primary_chain_indirect_tco2e
    ) / data.primary_steel_t.where(valid)
    data["total_emissions_mtco2e"] = data.direct_emissions_tco2e / 1e6
    data["primary_intensity_tco2e_t"] = data.primary_chain_direct_tco2e / data.primary_steel_t.where(valid)
    data["emissions_basis"] = "direct_only"
    return data


def draw_matrices(data: pd.DataFrame, output: Path, minimum_primary_t: float, *, include_indirect: bool = False):
    basis = "direct and indirect" if include_indirect else "direct only"
    emission_label = "Direct and indirect emissions" if include_indirect else "Direct emissions"
    boundary = (
        "Electricity and other recorded indirect emissions are included."
        if include_indirect
        else "Electricity and other indirect emissions are excluded."
    )
    if include_indirect:
        data = data.assign(
            total_emissions_mtco2e=data.direct_indirect_total_emissions_mtco2e,
            primary_intensity_tco2e_t=data.direct_indirect_primary_intensity_tco2e_t,
        )
    handles = [Line2D([], [], color=color, label=scope, linewidth=2) for scope, color in COLORS.items()]
    # Two vertically aligned scales per cell avoid hiding EU detail. These are
    # separate labelled scales, not a broken axis claiming an empty numeric gap.
    global_max = data.loc[data.scope.eq("Global"), "total_emissions_mtco2e"].max() * 1.08
    eu_limits = {}
    for position, index in enumerate(SCENARIO_GRID_ORDER):
        quadrant = (position // 8, (position % 4) // 2)
        maximum = data.loc[data.scope.ne("Global") & data.scenario_index.eq(index), "total_emissions_mtco2e"].max()
        eu_limits[quadrant] = max(eu_limits.get(quadrant, 0), maximum * 1.08)
    fig = plt.figure(figsize=(20, 17))
    outer = fig.add_gridspec(4, 4, left=0.07, right=0.985, bottom=0.10, top=0.91, hspace=0.40, wspace=0.25)
    for position, index in enumerate(SCENARIO_GRID_ORDER):
        inner = outer[position // 4, position % 4].subgridspec(2, 1, hspace=0.10)
        quadrant = (position // 8, (position % 4) // 2)
        for row, (scope, limit) in enumerate(zip(COLORS, [global_max, eu_limits[quadrant]])):
            ax = fig.add_subplot(inner[row])
            selected = data[data.scenario_index.eq(index) & data.scope.eq(scope)].sort_values("year")
            ax.plot(selected.year, selected.total_emissions_mtco2e, color=COLORS[scope], linewidth=2)
            ax.set(
                xlim=(2030, 2060),
                ylim=(min(0, selected.total_emissions_mtco2e.min()), limit),
                xticks=[2030, 2040, 2050, 2060],
            )
            ax.grid(alpha=0.22)
            ax.tick_params(labelsize=8, labelbottom=row == 1)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", colors=COLORS[scope])
            if row == 0:
                ax.set_title(SCENARIO_TITLES[index], fontsize=12, fontweight="bold")
            if position % 4 == 0:
                ax.set_ylabel(("Global" if row == 0 else "EU+EFTA+UK") + "\nMtCO₂e/yr", color=COLORS[scope], fontsize=9)
    fig.suptitle(f"Annual iron and steel emissions · {basis}", fontsize=19, y=0.975)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False)
    fig.text(
        0.5,
        0.04,
        "Each scenario has separate global (upper) and EU (lower) y-scales. Global scale is common to all panels; EU scale is common within each 2×2 quadrant.\n"
        "Global includes Europe. Totals cover ironmaking and primary/secondary steelmaking at sites in each geography.\n"
        f"{boundary} EU site totals exclude emissions at foreign ironworks. Recorded negative direct values are retained.",
        ha="center",
        fontsize=10,
    )
    save_figure(fig, output / "annual_emissions_global_eu_scenario_matrix.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(4, 4, figsize=(20, 15), sharex=True, sharey=True)
    valid = data.primary_intensity_tco2e_t.dropna()
    lower, upper = min(0, valid.min() * 1.1), valid.max() * 1.08
    for index, ax in zip(SCENARIO_GRID_ORDER, axes.flat):
        for scope in COLORS:
            selected = data[data.scenario_index.eq(index) & data.scope.eq(scope)].sort_values("year")
            ax.plot(selected.year, selected.primary_intensity_tco2e_t, color=COLORS[scope], linewidth=2)
            missing = selected[selected.negligible_primary_production]
            if len(missing):
                ax.scatter(
                    missing.year,
                    np.full(len(missing), 0.035 if scope == "Global" else 0.075),
                    transform=ax.get_xaxis_transform(),
                    marker="x",
                    s=16,
                    color=COLORS[scope],
                )
        ax.set(title=SCENARIO_TITLES[index], xlim=(2030, 2060), ylim=(lower, upper), xticks=[2030, 2040, 2050, 2060])
        ax.grid(alpha=0.22)
        ax.tick_params(labelbottom=True, labelleft=True, labelsize=9)
    fig.suptitle(f"Primary-steel intensity · ironmaking + steel conversion · {basis}", fontsize=19, y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=2, frameon=False)
    fig.supylabel(f"{emission_label} [tCO₂e/t primary steel]", x=0.015)
    fig.supxlabel("Year", y=0.105)
    fig.text(
        0.5,
        0.035,
        f"{boundary} Recorded negative direct values are retained.\n"
        "EU intensity follows primary steel made in EU+EFTA+UK, including ironmaking emissions embodied in imported intermediates.\n"
        "Primary output and steel-conversion emissions are apportioned by metallic-input mass; iron emissions follow realised supply flows.\n"
        f"× marks primary production below {minimum_primary_t / 1e6:g} Mt/a (intensity undefined). No smoothing or interpolation across missing years.\n"
        "The 16 main workbook runs are used, with CBAM as configured; additional no-CBAM comparison runs are excluded.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.035, 0.14, 1, 0.92))
    save_figure(fig, output / "primary_steel_emissions_intensity_global_eu_scenario_matrix.png", dpi=300)
    plt.close(fig)


def run_analysis(root: Path, *, reuse: bool = False, minimum_primary_t: float = 100000) -> Path:
    root = root.resolve()
    output = root / "analysis/emissions_scenario_matrices"
    cache = output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames, manifests = [], []
    for index in range(16):
        completed = _completed_run(root / "std" / f"master_input_{index}")
        if completed is None:
            raise FileNotFoundError(f"Missing completed main scenario {index}")
        run, csv = completed
        files = [csv] + [run / "TM" / f"steel_trade_allocations_{year}.csv" for year in range(2030, 2061)]
        stamp = dict(
            schema=1,
            minimum_primary_t=minimum_primary_t,
            files=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in files],
        )
        manifest = cache / f"master_input_{index}.json"
        cached = cache / f"master_input_{index}.csv"
        if reuse and manifest.exists() and cached.exists() and json.loads(manifest.read_text()) == stamp:
            frame = pd.read_csv(cached)
        else:
            print(f"Tracing emissions: master_input_{index}", flush=True)
            plants = pd.read_csv(csv, usecols=COLUMNS).drop_duplicates(["year", "furnace_group_id"])
            plants = plants[plants.year.between(2030, 2060)]
            if plants.loc[plants.production.gt(0), [DIRECT, INDIRECT]].isna().any().any():
                raise ValueError(f"Missing emission values in {csv}")
            plants[[DIRECT, INDIRECT]] = plants[[DIRECT, INDIRECT]].fillna(0.0)
            records = []
            for year, group in plants.groupby("year"):
                allocations = pd.read_csv(run / "TM" / f"steel_trade_allocations_{year}.csv", usecols=FLOW_COLUMNS)
                for record in annual_metrics(group, allocations, minimum_primary_t):
                    records.append(dict(scenario_index=index, scenario=SCENARIO_TITLES[index], year=year, **record))
            frame = pd.DataFrame(records)
            frame.to_csv(cached, index=False)
            manifest.write_text(json.dumps(stamp, indent=2))
        frames.append(frame)
        manifests.append(dict(scenario_index=index, run_dir=str(run), plants_csv=str(csv)))
    data = direct_only_summary(pd.concat(frames, ignore_index=True), minimum_primary_t)
    data.to_csv(output / "annual_emissions_and_primary_intensity.csv", index=False)
    data[data.year.isin([2030, 2040, 2050, 2060])].to_csv(output / "emissions_decadal_snapshots.csv", index=False)
    pd.DataFrame(manifests).to_csv(output / "run_manifest.csv", index=False)
    draw_matrices(data, output, minimum_primary_t)
    (output / "methodology.txt").write_text(
        "16 main std/master_input_0..15 runs, 2030-2060 inclusive; no no_CBAM substitutions.\n"
        "PUBLISHED FIGURES: DIRECT EMISSIONS ONLY. total_emissions_mtco2e and primary_intensity_tco2e_t use RS-inspired direct_ghg only. "
        "Electricity and all other indirect emissions are excluded. Raw direct/indirect scope columns and explicitly named direct_indirect_* comparison columns remain in the CSV. "
        "Metadata are counted once per furnace/year; direct_with_biomass is an alternative scope and is NOT added. Negative recorded direct values are preserved.\n"
        "Total site-attributed emissions sum iron and steel process stages, including secondary steelmaking. "
        "EU+EFTA+UK is a fixed ISO3 set; Global includes Europe. These annual direct totals follow emitting sites.\n"
        "Year-end status is not used to delete annual emissions: agents decide closures after the year's allocation. "
        "Positive production and one metadata row per furnace/year are used. Steel output must reconcile with shipments within 1 tonne.\n"
        "Primary steel output and steel-conversion emissions use primary iron / total metallic input mass, matching the existing production-matrix attribution. "
        "This is a mixed-output attribution convention, not a separate observation of pure primary steel or the quota planner's BOM-equivalent measure.\n"
        "Ironworks emissions are carried over realised positive iron allocations in proportion to shipped tonnes, through intermediate iron stages if any, to steelmakers. "
        "All arriving direct ironmaking emissions are assigned to primary output; only the primary share of the steelmaker's own direct emissions is added. "
        "Global iron-stage emissions must reconcile with traced emissions within max(1 tonne, 1e-9 relative). "
        "EU intensity follows the steelmaking location and includes foreign ironmaking, while excluding imported finished steel.\n"
        f"Intensity below {minimum_primary_t:g} t/a primary output is undefined and shown as crosses, never zero. "
        "Annual primary output, both emission scopes, numerical reconciliation errors and unshipped emissions are exported.\n"
        "Total figure uses two labelled stacked scales per scenario: global common across all panels, EU common within each 2x2 quadrant; these are independent scales, not a discontinuous shared numerical axis. "
        "Intensity has one common linear y-scale and annual points, without smoothing or bridging missing years.\n"
        "Run: MPLBACKEND=Agg python -m steelo.adapters.dataprocessing.postprocessing.scenario_emissions_matrices cluster/results_11_23 --reuse\n"
    )
    print(f"Saved figures and tables: {output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--minimum-primary-mt", type=float, default=0.1)
    args = parser.parse_args()
    run_analysis(args.results_dir, reuse=args.reuse, minimum_primary_t=args.minimum_primary_mt * 1e6)
