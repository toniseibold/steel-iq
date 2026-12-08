"""Compare the asymmetric quadrant with and without CBAM using standard accounting."""

from __future__ import annotations

from .figure_export import save_figure

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from . import europe_scenario_post_analysis as europe


SCENARIO_GRID = ((9, 11), (1, 3))
SCENARIO_ORDER = tuple(index for row in SCENARIO_GRID for index in row)
VARIANTS = {"minusCBAM": "No CBAM", "400USD": "CBAM"}
PRODUCTION_YEARS = (2040, 2050, 2060)
TRADE_YEARS = (2030, 2040, 2050, 2060)
SUPPLY_LINES = (
    ("primary_iron_self_sufficiency_pct", "Regional primary iron (steel equivalent)", "#1f78b4"),
    ("primary_steel_production_share_pct", "Primary steel produced in region", "#636363"),
    ("primary_steel_demand_coverage_pct", "Primary steel available (production + imports − exports)", "#33a02c"),
)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def production_difference(production: pd.DataFrame) -> pd.DataFrame:
    """Paired differences in Mt/a; never substitute zero for a missing observation."""
    keys = ["scenario_index", "scenario_title", "year", "x", "y"]
    metrics = ["iron_production_mt", "steel_primary_mt", "steel_secondary_mt"]
    cbam = production[production["variant"].eq("CBAM")][keys + metrics]
    no_cbam = production[production["variant"].eq("No CBAM")][keys + metrics]
    result = cbam.merge(
        no_cbam, on=keys, suffixes=("_cbam", "_no_cbam"), validate="one_to_one", how="outer", indicator=True
    )
    if not result["_merge"].eq("both").all():
        raise ValueError("Missing paired production observations")
    for metric in metrics:
        result[metric] = result.pop(f"{metric}_cbam") - result.pop(f"{metric}_no_cbam")
    return result.drop(columns="_merge")


def plot_production_difference(difference: pd.DataFrame, output: Path) -> Path:
    metrics = {
        "iron_production_mt": "Iron production",
        "steel_primary_mt": "Primary steel production",
        "steel_secondary_mt": "Secondary steel production",
    }
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    fig.suptitle("EU+EFTA+UK production difference: CBAM − no CBAM", fontsize=16)
    for column, (metric, label) in enumerate(metrics.items()):
        norm = TwoSlopeNorm(
            vmin=-max(difference[metric].abs().max(), 1.0), vcenter=0, vmax=max(difference[metric].abs().max(), 1.0)
        )
        for row, year in enumerate(PRODUCTION_YEARS):
            axis = axes[row, column]
            matrix = difference[difference["year"].eq(year)].pivot(index="y", columns="x", values=metric)
            matrix = matrix.reindex(index=["WS", "W"], columns=["EC", "ECS"])
            image = axis.imshow(matrix, cmap="RdBu", norm=norm)
            axis.set_xticks([0, 1], ["Carbon Tax", "C+S"], rotation=40, ha="right")
            axis.set_yticks([0, 1], ["Subsidies", ""])
            axis.set_xlabel("Europe")
            if column == 0:
                axis.set_ylabel("World")
            axis.set_title(f"{label} — {year}")
            for r in range(2):
                for c in range(2):
                    axis.text(c, r, f"{matrix.iloc[r, c]:+.1f}", ha="center", va="center")
            fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04, label="Change [Mt/a]")
    return _save(fig, output)


def plot_trade_comparison(totals: pd.DataFrame, output: Path) -> Path:
    data = europe._trade_plot_categories(totals)
    data = data[~data["commodity"].str.startswith("io_") & data["commodity"].ne("co2_stored")]
    data = data[data["year"].isin(TRADE_YEARS)]
    categories = sorted(set(zip(data["commodity"], data["carbon_route"])))
    colours = europe._trade_colours(sorted(data["commodity"].unique()))
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharey=True)
    for axis, index in zip(axes.flat, SCENARIO_ORDER):
        selected = data[data["scenario_index"].eq(index)]
        table = selected.pivot_table(
            index=["year", "variant"],
            columns=["commodity", "carbon_route"],
            values="net_imports_t",
            aggfunc="sum",
            fill_value=0,
        )
        table = table.reindex(pd.MultiIndex.from_product([TRADE_YEARS, ["No CBAM", "CBAM"]]), fill_value=0)
        table = table.reindex(columns=pd.MultiIndex.from_tuples(categories), fill_value=0) / 1e6
        table.plot.bar(stacked=True, ax=axis, legend=False, color=[colours[c] for c, _ in categories], width=0.8)
        for container, (_, route) in zip(axis.containers, categories):
            for patch in container.patches:
                patch.set_hatch(europe.CARBON_ROUTE_HATCHES.get(route, ""))
        axis.set_xticks(
            range(8),
            [f"{year}\n{variant}" for year in TRADE_YEARS for variant in ("No CBAM", "CBAM")],
            rotation=45,
            ha="right",
            fontsize=8,
        )
        axis.set_title(europe.SCENARIO_TITLES[index])
        axis.set_xlabel("")
        axis.set_ylabel("Net imports [Mt/a]")
        axis.axhline(0, color="black", linewidth=0.8)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.set_axisbelow(True)
    axes[0, 0].set_ylim(*trade_y_limits(totals))
    handles = [
        Patch(facecolor=colours[c], label=europe.STEEL_TRADE_LABELS.get(c, c.replace("_", " ").title()))
        for c in sorted(colours)
    ]
    handles += [
        Patch(
            facecolor="white",
            edgecolor="#555555",
            hatch=europe.CARBON_ROUTE_HATCHES.get(route, ""),
            label=f"Iron route — {europe.CARBON_ROUTE_LABELS.get(route, route)}",
        )
        for route in sorted(set(data["carbon_route"]) - {"not_applicable"})
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(5, len(handles)), frameon=False)
    fig.suptitle("EU+EFTA+UK net trade: CBAM versus no CBAM", fontsize=16)
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    return _save(fig, output)


def trade_y_limits(totals: pd.DataFrame) -> tuple[float, float]:
    """One range for both variants, including both sides of each stacked bar."""
    data = europe._trade_plot_categories(totals)
    data = data[
        data["year"].isin(TRADE_YEARS) & ~data["commodity"].str.startswith("io_") & data["commodity"].ne("co2_stored")
    ]
    table = (
        data.pivot_table(
            index=["scenario_index", "year", "variant"],
            columns=["commodity", "carbon_route"],
            values="net_imports_t",
            aggfunc="sum",
            fill_value=0,
        )
        / 1e6
    )
    lower, upper = float(table.clip(upper=0).sum(axis=1).min()), float(table.clip(lower=0).sum(axis=1).max())
    margin = max((upper - lower) * 0.05, 1.0)
    return lower - margin, upper + margin


def plot_supply_comparison(supply: pd.DataFrame, output: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True, sharey=True)
    for axis, index in zip(axes.flat, SCENARIO_ORDER):
        for variant, style in (("No CBAM", "--"), ("CBAM", "-")):
            selected = supply[supply["scenario_index"].eq(index) & supply["variant"].eq(variant)].sort_values("year")
            for metric, _, colour in SUPPLY_LINES:
                axis.plot(selected["year"], selected[metric], color=colour, linestyle=style, linewidth=1.8)
        axis.set_title(europe.SCENARIO_TITLES[index])
        axis.set_ylim(0, 100)
        axis.set_ylabel("Share of steel demand")
        axis.set_xlabel("Year")
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        axis.grid(linestyle="--", alpha=0.35)
    handles = [Line2D([0], [0], color=colour, label=label) for _, label, colour in SUPPLY_LINES]
    handles += [
        Line2D([0], [0], color="black", linestyle=style, label=variant)
        for variant, style in (("No CBAM", "--"), ("CBAM", "-"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=False)
    fig.suptitle("EU+EFTA+UK primary supply: CBAM versus no CBAM", fontsize=16)
    fig.tight_layout(rect=(0, 0.17, 1, 0.95))
    return _save(fig, output)


def run_scenario_comparison(root: Path, output: Path | None = None, *, reuse_tables: bool = False) -> list[Path]:
    root = root.resolve()
    output = (output or root / "cbam_comparison").resolve()
    output.mkdir(parents=True, exist_ok=True)
    production_frames, trade_frames, supply_frames, manifest = [], [], [], []
    for folder, label in VARIANTS.items():
        destination = output / ("no_cbam" if folder == "minusCBAM" else "with_cbam")
        destination.mkdir(parents=True, exist_ok=True)
        if reuse_tables:
            production = pd.read_csv(destination / "europe_production_matrix.csv")
            totals = pd.read_csv(destination / "europe_trade_summary.csv")
            supply = pd.read_csv(destination / "europe_primary_iron_self_sufficiency.csv")
        else:
            scenarios = [
                item for item in europe.discover_scenario_inputs(root / folder) if item.index in SCENARIO_ORDER
            ]
            if {item.index for item in scenarios} != set(SCENARIO_ORDER):
                raise ValueError(f"Missing asymmetric scenarios in {root / folder}")
            demands = []
            for scenario in scenarios:
                config = json.loads((scenario.run_dir / "simulation_config.json").read_text())
                original = Path(config["master_excel_path"])
                master = original if original.is_file() else europe.DEFAULT_MASTER_EXCEL.parent / original.name
                demand = europe.load_europe_steel_demand(
                    master, range(2025, 2061), demand_scenario=config.get("chosen_demand_scenario", "BAU")
                )
                demand["scenario_index"] = scenario.index
                demands.append(demand)
                manifest.append(
                    dict(
                        variant=label,
                        scenario_index=scenario.index,
                        run_dir=str(scenario.run_dir),
                        plants_csv=str(scenario.plants_csv),
                        master_excel=str(master),
                    )
                )
            print(f"Loading {label}: production and trade", flush=True)
            production = europe.load_production_matrix(scenarios, range(2025, 2061))
            flows, totals = europe.collect_europe_trade(scenarios)
            flows.to_csv(destination / "europe_trade_flows.csv", index=False)
            supply = pd.concat(
                [
                    europe.calculate_primary_iron_self_sufficiency(
                        production[production["scenario_index"].eq(demand["scenario_index"].iloc[0])],
                        demand.drop(columns="scenario_index"),
                    )
                    for demand in demands
                ],
                ignore_index=True,
            )
            supply = europe.add_primary_steel_demand_coverage(supply, production, totals)
            for table, filename in (
                (production, "europe_production_matrix.csv"),
                (totals, "europe_trade_summary.csv"),
                (supply, "europe_primary_iron_self_sufficiency.csv"),
            ):
                table.to_csv(destination / filename, index=False)
        production_frames.append(production.assign(variant=label))
        trade_frames.append(totals.assign(variant=label))
        supply_frames.append(supply.assign(variant=label))
    production, totals, supply = (
        pd.concat(frames, ignore_index=True) for frames in (production_frames, trade_frames, supply_frames)
    )
    if manifest:
        pd.DataFrame(manifest).to_csv(output / "scenario_matrix_sources.csv", index=False)
    figures = []
    reference = production[production["year"].isin(PRODUCTION_YEARS)]
    for folder, label in VARIANTS.items():
        destination = output / ("no_cbam" if folder == "minusCBAM" else "with_cbam")
        paths = [
            destination / filename
            for filename in (
                "europe_production_matrices.png",
                "europe_net_trade_scenario_matrix.png",
                "europe_primary_iron_self_sufficiency_scenario_matrix.png",
            )
        ]
        europe.plot_production_matrices(
            reference[reference["variant"].eq(label)],
            PRODUCTION_YEARS,
            paths[0],
            scenario_grid=SCENARIO_GRID,
            colour_reference=reference,
        )
        europe.plot_net_trade_matrix(
            totals[totals["variant"].eq(label)],
            TRADE_YEARS,
            paths[1],
            scenario_grid=SCENARIO_GRID,
            y_limits=trade_y_limits(totals),
        )
        europe.plot_primary_iron_self_sufficiency_matrix(
            supply[supply["variant"].eq(label)], paths[2], scenario_grid=SCENARIO_GRID
        )
        figures.extend(paths)
    delta = production_difference(reference)
    delta.to_csv(output / "europe_production_cbam_minus_no_cbam.csv", index=False)
    figures += [
        plot_production_difference(delta, output / "europe_production_cbam_minus_no_cbam.png"),
        plot_trade_comparison(totals, output / "europe_net_trade_cbam_comparison.png"),
        plot_supply_comparison(supply, output / "europe_primary_iron_self_sufficiency_cbam_comparison.png"),
    ]
    (output / "SCENARIO_MATRICES.md").write_text(
        "# Asymmetric scenario matrices\n\n"
        "Layout matches the lower-right quadrant of the standard matrix: EC-WS, ECS-WS above EC-W, ECS-W.\n\n"
        "`no_cbam/` and `with_cbam/` contain matching production, net-trade and primary-supply figures and CSVs. "
        "Production is shown for 2040/2050/2060, trade for 2030/2040/2050/2060, and primary supply for 2025–2060. "
        "Production colour scales and trade y-axis limits are shared across both variants. Net imports are positive; stored CO2 and ore are excluded from trade plots. "
        "Steel trade uses the standard source-furnace primary/secondary attribution. The three supply lines use the same standard definitions, "
        "including net finished-primary-steel imports, with plotted shares capped at 100% and raw values retained in CSVs. "
        "Demand comes from each run's named master workbook. Sources are recorded in `scenario_matrix_sources.csv`.\n\n"
        "The production difference is CBAM minus no CBAM in Mt/a; blue is positive and red negative. "
        "The paired trade plot uses a common y-axis across all four scenarios. "
        "In the supply comparison, colour identifies the metric; solid lines identify CBAM and dashed lines no CBAM. "
        "All PNGs are rendered at 300 dpi.\n",
        encoding="utf-8",
    )
    return figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--reuse-tables", action="store_true", help="Redraw previously generated comparison CSVs")
    args = parser.parse_args()
    figures = run_scenario_comparison(args.results_root, args.output_dir, reuse_tables=args.reuse_tables)
    print(f"Created {len(figures)} scenario figures", flush=True)


if __name__ == "__main__":
    main()
