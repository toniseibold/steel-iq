"""European production and trade comparison for the 16-run scenario matrix."""

from __future__ import annotations

from .figure_export import save_figure

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import AsinhNorm
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

from .analysis_scope import EUROPE_ANALYSIS_ISO3, EUROPE_ANALYSIS_LABEL
from .europe_trade_summary import _location_iso3
from .route_classification import (
    CARBON_ROUTE_COMMODITIES,
    CARBON_ROUTE_HATCHES,
    CARBON_ROUTE_LABELS,
    source_route_lookup,
)
from .world_scenario_analysis import (
    COMMODITY_COLOURS,
    SCENARIO_COLUMN_LABELS,
    SCENARIO_GRID_ORDER,
    SCENARIO_ROW_LABELS,
    SCENARIO_TITLES,
)


X_LABELS = ("E", "EC", "ES", "ECS")
Y_LABELS = ("W", "WC", "WS", "WCS")
POLICY_LABELS = ("", "Carbon Tax", "Subsidies", "C+S")
GRID_COLUMN_POLICY_LABELS = ("", "Subsidies", "Carbon Tax", "C+S")
GRID_ROW_POLICY_LABELS = ("C+S", "Carbon Tax", "Subsidies", "")
DEFAULT_SCENARIO_GRID = tuple(tuple(SCENARIO_GRID_ORDER[row : row + 4]) for row in range(0, 16, 4))
METALLIC_INPUTS = {
    "scrap",
    "hot_metal",
    "pig_iron",
    "dri_low",
    "dri_mid",
    "dri_high",
    "hbi_low",
    "hbi_mid",
    "hbi_high",
    "electrolytic_iron",
    "liquid_iron",
}
LOCATION_COUNTRY_ALIASES = {
    "bosnia & herzegovina": "BIH",
}
IRON_TECHNOLOGY_COLOURS = {
    "BF": "#4c78a8",
    "BF_CHARCOAL": "#9c755f",
    "DRI hydrogen": "#72b7b2",
    "DRI natural_gas": "#f2cf5b",
    "E-WIN": "#b279a2",
    "SR": "#f28e2c",
}
STEEL_TECHNOLOGY_COLOURS = {
    "BOF": "#e45756",
    "EAF": "#54a24b",
    "EAF scrap": "#a6dda0",
}
STEEL_TRADE_LABELS = {
    "steel_primary": "Primary steel",
    "steel_secondary": "Secondary steel",
    "steel_unknown": "Steel (unknown origin)",
}
CARBON_STORED = "carbon_breakdown - co2_stored"
CARBON_UTILISED = "carbon_breakdown - co2_utilised"
DEMAND_SHEET = "Demand and scrap availability"
STEEL_DEMAND_METRIC = "crude steel consumption for forming [kt]"
DEFAULT_MASTER_EXCEL = Path.home() / ".steelo" / "data_cache" / "master-input-v2.0.0" / "master_input_0.xlsx"

# Tonnes of primary iron input required per tonne of liquid steel. These are
# the metallic-input coefficients in the master workbook's Bill of Materials
# (steel_bof/steel_eaf). DRI and HBI of the same grade use the same coefficient.
IRON_TO_STEEL_REQUIREMENT = {
    "hot_metal": 1.135120,
    "pig_iron": 1.135120,
    "dri_low": 1.455669,
    "dri_mid": 1.235782,
    "dri_high": 1.170923,
    "hbi_low": 1.455669,
    "hbi_mid": 1.235782,
    "hbi_high": 1.170923,
    "electrolytic_iron": 1.047573,
    "liquid_iron": 1.047573,
}

# Ore requirements are only needed to split a DRI furnace's reported total
# production when it uses more than one ore grade. The post-processed table
# reports ore demand by grade but only one total production value per furnace.
ORE_TO_DRI_REQUIREMENT = {
    "io_low": 1.350382,
    "io_mid": 1.376676,
    "io_high": 1.357472,
}


@dataclass(frozen=True)
class ScenarioInput:
    index: int
    title: str
    source: str
    run_dir: Path
    plants_csv: Path


def _completed_run(scenario_dir: Path) -> tuple[Path, Path] | None:
    candidates = []
    latest = scenario_dir / "latest"
    if latest.is_dir():
        candidates.append(latest)
    candidates.extend(sorted(scenario_dir.glob("sim_*"), reverse=True))
    for run_dir in candidates:
        post_processed = sorted(run_dir.glob("post_processed_*.csv"))
        if post_processed and (run_dir / "TM").is_dir():
            return run_dir.resolve(), post_processed[-1].resolve()
    return None


def discover_scenario_inputs(
    results_dir: Path,
    *,
    skip_runs: Iterable[int] = (),
) -> list[ScenarioInput]:
    """Resolve completed scenarios strictly below the supplied results directory."""
    skipped = set(skip_runs)
    scenarios: list[ScenarioInput] = []
    for index, title in enumerate(SCENARIO_TITLES):
        if index in skipped:
            continue
        completed = _completed_run(results_dir / f"master_input_{index}")
        if completed is not None:
            run_dir, plants_csv = completed
            scenarios.append(ScenarioInput(index, title, "primary", run_dir, plants_csv))
    if not scenarios:
        raise FileNotFoundError(f"No completed scenarios found below {results_dir}")
    return scenarios


def _europe_iso3(scenario: ScenarioInput, include_ukraine: bool = False) -> set[str]:
    """Return the fixed comparison scope, independent of model region labels."""
    _ = scenario  # Kept in the signature for callers that already pass a scenario.
    countries = set(EUROPE_ANALYSIS_ISO3)
    if include_ukraine:
        countries.add("UKR")
    else:
        countries.discard("UKR")
    return countries


def _trade_location_iso3(value: object) -> str:
    iso3 = _location_iso3(value)
    if iso3:
        return iso3
    text = str(value).casefold()
    return next((code for name, code in LOCATION_COUNTRY_ALIASES.items() if name in text), "")


def _steel_origin_by_year(plants_csv: Path) -> pd.DataFrame:
    """Split steel production by scrap share without duplicating furnace rows."""
    columns = ["year", "region", "iso3", "furnace_group_id", "product", "production", "feedstock", "demand"]
    plants = pd.read_csv(plants_csv, usecols=lambda column: column in columns, low_memory=False)
    missing = set(columns) - set(plants.columns)
    if missing:
        raise ValueError(f"{plants_csv} is missing columns: {', '.join(sorted(missing))}")
    return _steel_origin(plants)


def _steel_origin(plants: pd.DataFrame) -> pd.DataFrame:
    """Use each furnace's annual metallic charge mix to apportion its output."""
    steel = plants[plants["product"].astype(str).str.casefold().eq("steel")].copy()
    steel["feedstock"] = steel["feedstock"].fillna("").astype(str).str.strip().str.casefold()
    steel["demand"] = pd.to_numeric(steel["demand"], errors="coerce").fillna(0.0).clip(lower=0.0)
    metadata = steel.drop_duplicates(["year", "furnace_group_id"])[
        [column for column in ("year", "region", "iso3", "furnace_group_id", "production") if column in steel]
    ].copy()
    metadata["production"] = pd.to_numeric(metadata["production"], errors="coerce").fillna(0.0)
    metallic = steel[steel["feedstock"].isin(METALLIC_INPUTS)].copy()
    metallic["scrap_demand"] = metallic["demand"].where(metallic["feedstock"].eq("scrap"), 0.0)
    shares = metallic.groupby(["year", "furnace_group_id"], as_index=False).agg(
        metallic_demand=("demand", "sum"), scrap_demand=("scrap_demand", "sum")
    )
    data = metadata.merge(shares, on=["year", "furnace_group_id"], how="left").fillna(
        {"metallic_demand": 0.0, "scrap_demand": 0.0}
    )
    data["secondary_share"] = np.where(
        data["metallic_demand"].gt(0), data["scrap_demand"] / data["metallic_demand"], 0.0
    )
    data["secondary_share"] = data["secondary_share"].clip(0.0, 1.0)
    data["steel_secondary_mt"] = data["production"] * data["secondary_share"] / 1e6
    data["steel_primary_mt"] = data["production"] * (1.0 - data["secondary_share"]) / 1e6
    return data


def _split_steel_trade(trade: pd.DataFrame, origins: pd.DataFrame, year: int) -> pd.DataFrame:
    """Apportion every steel flow by its source furnace's annual scrap share.

    This assumes the furnace's charge mix applies to all its customers. It is
    an attribution of mixed output, rather than tracing individual steel tonnes.
    Missing source records or positive metallic inputs remain explicitly unknown.
    """
    trade = trade.copy()
    trade["steel_origin"] = "not_applicable"
    steel = trade["commodity"].astype(str).str.casefold().eq("steel")
    if not steel.any():
        return trade
    shares = origins.loc[
        origins["year"].eq(year) & origins["metallic_demand"].gt(0),
        ["furnace_group_id", "secondary_share"],
    ].copy()
    shares["furnace_group_id"] = shares["furnace_group_id"].astype(str)
    share_by_source = shares.set_index("furnace_group_id")["secondary_share"]
    secondary = trade.loc[steel, "source_id"].astype(str).map(share_by_source)
    unknown = trade.loc[secondary[secondary.isna()].index].copy()
    unknown["steel_origin"] = "unknown"
    known = trade.loc[secondary.dropna().index]
    parts = [trade.loc[~steel], unknown]
    for origin, fraction in (("primary", 1.0 - secondary), ("secondary", secondary)):
        part = known.copy()
        part["steel_origin"] = origin
        part["allocated_volume"] *= fraction.loc[part.index]
        parts.append(part[part["allocated_volume"].ne(0)])
    return pd.concat(parts, ignore_index=True)


def _trade_plot_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Keep CSV commodities intact, and distinguish steel origins in the charts."""
    data = data.copy()
    if "steel_origin" in data:
        steel = data["commodity"].eq("steel")
        data.loc[steel, "commodity"] = "steel_" + data.loc[steel, "steel_origin"]
    return data


def _trade_colours(commodities: Iterable[str]) -> dict[str, str]:
    colours = {
        **COMMODITY_COLOURS,
        "steel_primary": COMMODITY_COLOURS["steel"],
        "steel_secondary": "#bdbdbd",
        "steel_unknown": "#e5e5e5",
    }
    return {commodity: colours.get(commodity, "#bdbdbd") for commodity in commodities}


def _iron_steel_equivalent_by_year(plants: pd.DataFrame) -> pd.DataFrame:
    """Return physical iron and its liquid-steel equivalent by year.

    BF, DRI+ESF, and SR production is treated as hot metal. MOE and E-WIN are
    treated as electrolytic/liquid iron. For DRI routes, ore demand is used to
    split production between low-, mid-, and high-grade DRI/HBI before applying
    the grade-specific steelmaking yield. The DRI/HBI distinction does not
    affect the result because both forms have the same coefficient by grade.
    """
    required = {"year", "furnace_group_id", "technology", "production", "feedstock", "demand"}
    if missing := required - set(plants.columns):
        raise ValueError(f"Iron-production data is missing columns: {', '.join(sorted(missing))}")

    iron = plants.copy()
    iron["technology"] = iron["technology"].fillna("").astype(str).str.strip().str.upper()
    iron["feedstock"] = iron["feedstock"].fillna("").astype(str).str.strip().str.casefold()
    iron["production"] = pd.to_numeric(iron["production"], errors="coerce").fillna(0.0)
    iron["demand"] = pd.to_numeric(iron["demand"], errors="coerce").fillna(0.0).clip(lower=0.0)

    furnaces = iron.drop_duplicates(["year", "furnace_group_id"])[
        ["year", "furnace_group_id", "technology", "production"]
    ].copy()
    furnaces["steel_equivalent_factor"] = 1.0 / IRON_TO_STEEL_REQUIREMENT["hot_metal"]

    electrolysis = furnaces["technology"].isin({"MOE", "E-WIN", "EWIN"})
    furnaces.loc[electrolysis, "steel_equivalent_factor"] = 1.0 / IRON_TO_STEEL_REQUIREMENT["electrolytic_iron"]

    furnaces["is_dri"] = furnaces["technology"].str.startswith("DRI") & ~furnaces["technology"].str.contains("ESF")
    dri_ids = furnaces.loc[furnaces["is_dri"], ["year", "furnace_group_id"]]
    if not dri_ids.empty:
        ore = iron[iron["feedstock"].isin(ORE_TO_DRI_REQUIREMENT)].merge(
            dri_ids, on=["year", "furnace_group_id"], how="inner"
        )
        if not ore.empty:
            ore["estimated_iron_t"] = ore["demand"] / ore["feedstock"].map(ORE_TO_DRI_REQUIREMENT)
            ore["steel_requirement"] = (
                ore["feedstock"].str.removeprefix("io_").map(lambda grade: IRON_TO_STEEL_REQUIREMENT[f"dri_{grade}"])
            )
            ore["estimated_steel_t"] = ore["estimated_iron_t"] / ore["steel_requirement"]
            grade_mix = ore.groupby(["year", "furnace_group_id"], as_index=False).agg(
                estimated_iron_t=("estimated_iron_t", "sum"),
                estimated_steel_t=("estimated_steel_t", "sum"),
            )
            grade_mix["steel_equivalent_factor"] = np.where(
                grade_mix["estimated_iron_t"].gt(0),
                grade_mix["estimated_steel_t"] / grade_mix["estimated_iron_t"],
                1.0 / IRON_TO_STEEL_REQUIREMENT["dri_high"],
            )
            furnaces = furnaces.merge(
                grade_mix[["year", "furnace_group_id", "steel_equivalent_factor"]],
                on=["year", "furnace_group_id"],
                how="left",
                suffixes=("", "_dri"),
            )
            furnaces.loc[furnaces["is_dri"], "steel_equivalent_factor"] = furnaces.loc[
                furnaces["is_dri"], "steel_equivalent_factor_dri"
            ].fillna(1.0 / IRON_TO_STEEL_REQUIREMENT["dri_high"])
            furnaces = furnaces.drop(columns="steel_equivalent_factor_dri")
        else:
            furnaces.loc[furnaces["is_dri"], "steel_equivalent_factor"] = 1.0 / IRON_TO_STEEL_REQUIREMENT["dri_high"]

    furnaces["iron_steel_equivalent"] = furnaces["production"] * furnaces["steel_equivalent_factor"]
    return furnaces.groupby("year", as_index=False).agg(
        iron_production_t=("production", "sum"),
        iron_steel_equivalent_t=("iron_steel_equivalent", "sum"),
    )


def load_production_matrix(
    scenarios: Iterable[ScenarioInput], years: Iterable[int], *, include_ukraine: bool = False
) -> pd.DataFrame:
    """Return European iron and steel production, including iron's steel equivalent."""
    years = tuple(int(year) for year in years)
    records: list[dict[str, object]] = []
    for scenario in scenarios:
        europe = _europe_iso3(scenario, include_ukraine)
        iron_columns = [
            "year",
            "iso3",
            "furnace_group_id",
            "technology",
            "product",
            "production",
            "feedstock",
            "demand",
        ]
        iron = pd.read_csv(scenario.plants_csv, usecols=iron_columns, low_memory=False)
        iron = iron[
            iron["iso3"].astype(str).str.upper().isin(europe) & iron["product"].astype(str).str.casefold().eq("iron")
        ].copy()
        iron = _iron_steel_equivalent_by_year(iron).set_index("year") / 1e6
        origin = _steel_origin_by_year(scenario.plants_csv)
        origin = origin[origin["iso3"].astype(str).str.upper().isin(europe)]
        origin = origin.groupby("year", as_index=True)[["steel_primary_mt", "steel_secondary_mt"]].sum()
        for year in years:
            split = origin.loc[year] if year in origin.index else pd.Series(dtype=float)
            primary = float(split.get("steel_primary_mt", 0.0))
            secondary = float(split.get("steel_secondary_mt", 0.0))
            records.append(
                {
                    "scenario_index": scenario.index,
                    "scenario_title": scenario.title,
                    "source": scenario.source,
                    "year": year,
                    "x": X_LABELS[scenario.index % 4],
                    "y": Y_LABELS[scenario.index // 4],
                    "iron_production_mt": float(iron["iron_production_t"].get(year, 0.0)),
                    "iron_steel_equivalent_mt": float(iron["iron_steel_equivalent_t"].get(year, 0.0)),
                    "steel_production_mt": primary + secondary,
                    "steel_primary_mt": primary,
                    "steel_secondary_mt": secondary,
                }
            )
    return pd.DataFrame.from_records(records)


def load_europe_steel_demand(
    master_excel: Path,
    years: Iterable[int],
    *,
    demand_scenario: str = "BAU",
    include_ukraine: bool = False,
) -> pd.DataFrame:
    """Load total steel demand for the fixed EU27 + EFTA + UK analysis scope.

    Demand is read from the master workbook in kt/a and returned in both tonnes
    and Mt/a. Metric and scenario matching ignore surrounding whitespace and
    letter case because historical workbooks contain padded metric labels.
    """
    master_excel = Path(master_excel).expanduser().resolve()
    if not master_excel.is_file():
        raise FileNotFoundError(f"Master Excel file not found: {master_excel}")

    requested_years = tuple(dict.fromkeys(int(year) for year in years))
    demand = pd.read_excel(master_excel, sheet_name=DEMAND_SHEET)
    required = {"ISO-3 code", "Metric", "Scenario", "Unit"}
    if missing := required - set(demand.columns):
        raise ValueError(f"{master_excel} sheet '{DEMAND_SHEET}' is missing: {', '.join(sorted(missing))}")

    year_columns = {int(column): column for column in demand.columns if str(column).strip().isdigit()}
    missing_years = [year for year in requested_years if year not in year_columns]
    if missing_years:
        raise ValueError(
            f"{master_excel} sheet '{DEMAND_SHEET}' has no demand columns for years: "
            f"{', '.join(map(str, missing_years))}"
        )

    metric = demand["Metric"].fillna("").astype(str).str.strip().str.casefold()
    scenario = demand["Scenario"].fillna("").astype(str).str.strip().str.casefold()
    selected = demand[
        metric.eq(STEEL_DEMAND_METRIC.casefold()) & scenario.eq(str(demand_scenario).strip().casefold())
    ].copy()
    if selected.empty:
        available = sorted(demand.loc[metric.eq(STEEL_DEMAND_METRIC.casefold()), "Scenario"].astype(str).unique())
        raise ValueError(
            f"No '{STEEL_DEMAND_METRIC}' rows for scenario '{demand_scenario}' in {master_excel}; "
            f"available scenarios: {available}"
        )

    scope = set(EUROPE_ANALYSIS_ISO3)
    if include_ukraine:
        scope.add("UKR")
    selected["iso3"] = selected["ISO-3 code"].fillna("").astype(str).str.strip().str.upper()
    selected = selected[selected["iso3"].isin(scope)].copy()

    unit_factors = {"t": 1.0, "kt": 1e3, "mt": 1e6}
    units = selected["Unit"].fillna("").astype(str).str.strip().str.casefold()
    unknown_units = sorted(set(units) - set(unit_factors))
    if unknown_units:
        raise ValueError(f"Unsupported steel-demand units in {master_excel}: {unknown_units}")
    factors = units.map(unit_factors)

    records = []
    for year in requested_years:
        values = pd.to_numeric(selected[year_columns[year]], errors="coerce").fillna(0.0)
        demand_t = float((values * factors).sum())
        records.append({"year": year, "steel_demand_t": demand_t, "steel_demand_mt": demand_t / 1e6})
    return pd.DataFrame.from_records(records)


def calculate_primary_iron_self_sufficiency(
    production: pd.DataFrame,
    steel_demand: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate the steel-equivalent of primary iron as a share of steel demand.

    ``primary_iron_self_sufficiency_pct`` is bounded to the requested 0--100%
    interpretation. ``primary_iron_to_demand_ratio`` remains uncapped so export
    surpluses are not hidden in the accompanying CSV. Iron production is first
    adjusted for the route-specific tonnes of iron needed per tonne of steel.
    """
    production_columns = [
        "scenario_index",
        "scenario_title",
        "year",
        "iron_production_mt",
        "iron_steel_equivalent_mt",
    ]
    if missing := set(production_columns) - set(production.columns):
        raise ValueError(f"Production data is missing columns: {', '.join(sorted(missing))}")
    if missing := {"year", "steel_demand_mt"} - set(steel_demand.columns):
        raise ValueError(f"Demand data is missing columns: {', '.join(sorted(missing))}")

    result = production[production_columns].merge(
        steel_demand[["year", "steel_demand_mt"]], on="year", how="left", validate="many_to_one"
    )
    result["primary_iron_to_demand_ratio"] = np.where(
        result["steel_demand_mt"].gt(0),
        result["iron_steel_equivalent_mt"] / result["steel_demand_mt"],
        np.nan,
    )
    result["primary_iron_self_sufficiency_pct"] = (
        result["primary_iron_to_demand_ratio"].clip(lower=0.0, upper=1.0) * 100.0
    )
    return result.sort_values(["scenario_index", "year"]).reset_index(drop=True)


def plot_primary_iron_self_sufficiency_matrix(
    data: pd.DataFrame, output_path: Path, *, scenario_grid: tuple[tuple[int, ...], ...] = DEFAULT_SCENARIO_GRID
) -> None:
    """Compare regional iron, regional primary steel, and net primary-steel supply."""
    rows, columns = len(scenario_grid), len(scenario_grid[0])
    order = [index for row in scenario_grid for index in row]
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 13) if rows == columns == 4 else (10, 8),
        dpi=180,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.suptitle(
        f"{EUROPE_ANALYSIS_LABEL} primary-iron self-sufficiency\n"
        "Primary iron and steel as shares of regional steel demand",
        fontsize=17,
    )
    all_years = sorted(pd.to_numeric(data["year"], errors="coerce").dropna().astype(int).unique())
    year_ticks = [year for year in all_years if year % 5 == 0]
    if all_years and not year_ticks:
        year_ticks = all_years

    for position, (index, axis) in enumerate(zip(order, axes.flat)):
        selected = data[data["scenario_index"].eq(index)].sort_values("year")
        if selected.empty:
            axis.axis("off")
            axis.set_title(f"{SCENARIO_TITLES[index]} — unavailable")
            continue
        for column, label, colour, style in (
            ("primary_iron_self_sufficiency_pct", "Regional primary iron (steel equivalent)", "#1f78b4", "-"),
            ("primary_steel_production_share_pct", "Primary steel produced in region", "#636363", "--"),
            (
                "primary_steel_demand_coverage_pct",
                "Primary steel available (production + imports − exports)",
                "#33a02c",
                "-.",
            ),
        ):
            if column in selected:
                axis.plot(
                    selected["year"],
                    selected[column],
                    color=colour,
                    linestyle=style,
                    marker="o",
                    markersize=2.0,
                    linewidth=1.6,
                    label=label,
                )
        axis.set_title(SCENARIO_TITLES[index])
        axis.set_ylim(0.0, 100.0)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=100.0, decimals=0))
        axis.grid(axis="both", linestyle="--", linewidth=0.5, color="grey", alpha=0.45)
        axis.set_axisbelow(True)
        if year_ticks:
            axis.set_xticks(year_ticks)
        if position % columns == 0:
            axis.set_ylabel("Share of steel demand")
        if position // columns == rows - 1:
            axis.set_xlabel("Year")
        else:
            axis.tick_params(axis="x", labelbottom=False)
    handles, labels = next((axis.get_legend_handles_labels() for axis in axes.flat if axis.lines), ([], []))
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=1, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.075, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def add_primary_steel_demand_coverage(
    self_sufficiency: pd.DataFrame, production: pd.DataFrame, trade_totals: pd.DataFrame
) -> pd.DataFrame:
    """Add primary-steel production and net supply relative to regional demand.

    Regional steel production includes steel made from imported iron intermediates.
    Finished primary-steel imports are added and exports removed to estimate the
    primary share serving regional demand. Charts cap shares at 100%; CSV ratios
    and volumes retain surpluses. Missing or unclassified trade leaves coverage
    unknown, rather than silently assuming zero primary-steel imports or exports.
    """
    keys = ["scenario_index", "year"]
    required = {
        "production": (production, {*keys, "steel_primary_mt"}),
        "trade": (trade_totals, {*keys, "commodity", "steel_origin", "imports_t", "exports_t"}),
    }
    for name, (frame, columns) in required.items():
        if missing := columns - set(frame.columns):
            raise ValueError(f"{name.title()} data is missing columns: {', '.join(sorted(missing))}")
    result = self_sufficiency.merge(
        production[[*keys, "steel_primary_mt"]].rename(columns={"steel_primary_mt": "primary_steel_production_mt"}),
        on=keys,
        how="left",
        validate="one_to_one",
    )
    trade = trade_totals.copy()
    primary = trade["commodity"].eq("steel") & trade["steel_origin"].eq("primary")
    unknown = trade["commodity"].eq("steel") & ~trade["steel_origin"].isin(["primary", "secondary"])
    trade["primary_steel_imports_mt"] = trade["imports_t"].where(primary, 0.0) / 1e6
    trade["primary_steel_exports_mt"] = trade["exports_t"].where(primary, 0.0) / 1e6
    trade["unclassified_steel_trade_mt"] = (trade["imports_t"] + trade["exports_t"]).where(unknown, 0.0) / 1e6
    volumes = ["primary_steel_imports_mt", "primary_steel_exports_mt", "unclassified_steel_trade_mt"]
    result = result.merge(
        trade.groupby(keys, as_index=False)[volumes].sum(), on=keys, how="left", validate="one_to_one"
    )
    result["primary_steel_available_mt"] = (
        result["primary_steel_production_mt"] + result["primary_steel_imports_mt"] - result["primary_steel_exports_mt"]
    )
    positive_demand = result["steel_demand_mt"].gt(0)
    result["primary_steel_production_to_demand_ratio"] = result["primary_steel_production_mt"] / result[
        "steel_demand_mt"
    ].where(positive_demand)
    result["primary_steel_available_to_demand_ratio"] = result["primary_steel_available_mt"] / result[
        "steel_demand_mt"
    ].where(positive_demand & result["unclassified_steel_trade_mt"].eq(0))
    for ratio, percentage in (
        ("primary_steel_production_to_demand_ratio", "primary_steel_production_share_pct"),
        ("primary_steel_available_to_demand_ratio", "primary_steel_demand_coverage_pct"),
    ):
        result[percentage] = result[ratio].clip(lower=0.0, upper=1.0) * 100.0
    return result


def load_europe_technology_portfolio(
    scenarios: Iterable[ScenarioInput], *, include_ukraine: bool = False
) -> pd.DataFrame:
    """Aggregate European capacity and production once per furnace and classify technology routes.

    DRI is split by its chosen reductant. An EAF is labelled ``EAF scrap`` only if
    all of its positive metallic input is scrap; mixed-charge EAFs remain ``EAF``.
    Carbon breakdown contributions are summed over feedstock rows and converted to
    annual tonnes using the furnace's production before aggregation.
    """
    required = {
        "year",
        "iso3",
        "furnace_group_id",
        "product",
        "technology",
        "chosen_reductant",
        "capacity",
        "production",
        "feedstock",
        "demand",
    }
    requested = required | {CARBON_STORED, CARBON_UTILISED}
    frames: list[pd.DataFrame] = []
    for scenario in scenarios:
        plants = pd.read_csv(
            scenario.plants_csv,
            usecols=lambda column: column in requested,
            low_memory=False,
        )
        if missing := required - set(plants.columns):
            raise ValueError(f"{scenario.plants_csv} is missing columns: {', '.join(sorted(missing))}")
        for column in (CARBON_STORED, CARBON_UTILISED):
            if column not in plants:
                plants[column] = 0.0
        for column in ("year", "capacity", "production", "demand", CARBON_STORED, CARBON_UTILISED):
            plants[column] = pd.to_numeric(plants[column], errors="coerce").fillna(0.0)
        plants["iso3"] = plants["iso3"].fillna("").astype(str).str.upper()
        plants["product"] = plants["product"].fillna("").astype(str).str.casefold()
        plants["technology"] = plants["technology"].fillna("Unknown").astype(str)
        plants["chosen_reductant"] = (
            plants["chosen_reductant"].fillna("").astype(str).str.strip().str.casefold().str.replace(" ", "_")
        )
        plants["feedstock"] = plants["feedstock"].fillna("").astype(str).str.casefold()
        plants = plants[plants["iso3"].isin(_europe_iso3(scenario, include_ukraine))].copy()
        if plants.empty:
            continue

        keys = ["year", "furnace_group_id"]
        metadata = plants.drop_duplicates(keys)[
            keys + ["product", "technology", "chosen_reductant", "capacity", "production"]
        ].copy()
        carbon = plants.groupby(keys, as_index=False).agg(
            co2_stored_tco2_per_t=(CARBON_STORED, "sum"),
            co2_utilised_tco2_per_t=(CARBON_UTILISED, "sum"),
        )
        metallic = plants[plants["feedstock"].isin(METALLIC_INPUTS) & plants["demand"].gt(0)].copy()
        metallic["scrap_demand"] = metallic["demand"].where(metallic["feedstock"].eq("scrap"), 0.0)
        charge = metallic.groupby(keys, as_index=False).agg(
            metallic_demand_t=("demand", "sum"),
            scrap_demand_t=("scrap_demand", "sum"),
        )
        data = metadata.merge(carbon, on=keys, how="left").merge(charge, on=keys, how="left")
        data = data.fillna(
            {
                "co2_stored_tco2_per_t": 0.0,
                "co2_utilised_tco2_per_t": 0.0,
                "metallic_demand_t": 0.0,
                "scrap_demand_t": 0.0,
            }
        )
        data["technology_route"] = data["technology"]
        dri = data["technology"].str.casefold().eq("dri")
        data.loc[dri, "technology_route"] = "DRI " + data.loc[dri, "chosen_reductant"].replace("", "unknown")
        scrap_only = (
            data["technology"].str.casefold().eq("eaf")
            & data["metallic_demand_t"].gt(0)
            & np.isclose(data["metallic_demand_t"], data["scrap_demand_t"])
        )
        data.loc[scrap_only, "technology_route"] = "EAF scrap"
        data["co2_stored_t"] = data["co2_stored_tco2_per_t"] * data["production"]
        data["co2_utilised_t"] = data["co2_utilised_tco2_per_t"] * data["production"]
        summary = data.groupby(["year", "product", "technology_route"], as_index=False).agg(
            capacity_t=("capacity", "sum"),
            production_t=("production", "sum"),
            co2_stored_t=("co2_stored_t", "sum"),
            co2_utilised_t=("co2_utilised_t", "sum"),
            furnace_groups=("furnace_group_id", "nunique"),
        )
        summary.insert(0, "scenario_title", scenario.title)
        summary.insert(0, "scenario_index", scenario.index)
        frames.append(summary)
    if not frames:
        return pd.DataFrame(
            columns=[
                "scenario_index",
                "scenario_title",
                "year",
                "product",
                "technology_route",
                "capacity_t",
                "production_t",
                "co2_stored_t",
                "co2_utilised_t",
                "furnace_groups",
            ]
        )
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["scenario_index", "year", "product", "technology_route"])
        .reset_index(drop=True)
    )


def _ordered_technologies(data: pd.DataFrame, product: str) -> list[str]:
    preferred = IRON_TECHNOLOGY_COLOURS if product == "iron" else STEEL_TECHNOLOGY_COLOURS
    available = set(data.loc[data["product"].eq(product), "technology_route"].astype(str))
    return [technology for technology in preferred if technology in available] + sorted(available - set(preferred))


def plot_europe_technology_capacity_matrix(
    portfolio: pd.DataFrame,
    years: Iterable[int],
    product: str,
    output_path: Path,
) -> None:
    """Plot installed capacity by technology in a 4×4 scenario matrix."""
    years = tuple(int(year) for year in years)
    selected = portfolio[portfolio["year"].isin(years) & portfolio["product"].eq(product)].copy()
    technologies = _ordered_technologies(selected, product)
    palette = IRON_TECHNOLOGY_COLOURS if product == "iron" else STEEL_TECHNOLOGY_COLOURS
    totals = selected.groupby(["scenario_index", "year"])["capacity_t"].sum() / 1e6
    ymax = max(float(totals.max()) * 1.12 if not totals.empty else 1.0, 1.0)
    product_label = "Ironmaking" if product == "iron" else "Steelmaking"
    fig, axes = _scenario_axes(
        f"{EUROPE_ANALYSIS_LABEL} {product_label.lower()} installed capacity by technology",
        figsize=(16, 14),
    )
    for position, (index, axis) in enumerate(zip(SCENARIO_GRID_ORDER, axes.flat)):
        scenario = selected[selected["scenario_index"].eq(index)]
        if scenario.empty:
            axis.axis("off")
            axis.set_title(f"{SCENARIO_TITLES[index]} — unavailable")
            continue
        table = scenario.pivot_table(
            index="year",
            columns="technology_route",
            values="capacity_t",
            aggfunc="sum",
            fill_value=0.0,
        )
        table = table.reindex(index=years, columns=technologies, fill_value=0.0) / 1e6
        table.plot(
            kind="bar",
            stacked=True,
            ax=axis,
            color=[palette.get(technology, "#bab0ac") for technology in technologies],
            legend=False,
            width=0.78,
        )
        axis.set_title(SCENARIO_TITLES[index])
        axis.set_xlabel("")
        axis.set_ylim(0.0, ymax)
        axis.set_xticklabels([str(year) for year in years], rotation=0)
        axis.grid(axis="y", linestyle="--", linewidth=0.5, color="grey", alpha=0.45)
        axis.set_axisbelow(True)
        if position % 4 == 0:
            axis.set_ylabel("Installed capacity [Mt/a]")
        for x, total in enumerate(table.sum(axis=1)):
            if total > 0:
                axis.text(x, total + ymax * 0.012, f"{total:.0f}", ha="center", va="bottom", fontsize=7)
    handles = [Patch(facecolor=palette.get(technology, "#bab0ac"), label=technology) for technology in technologies]
    fig.legend(handles=handles, loc="lower center", ncol=max(1, len(handles)), frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def collect_europe_trade(
    scenarios: Iterable[ScenarioInput], *, include_ukraine: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return external European bilateral flows and commodity totals for all runs."""
    all_flows: list[pd.DataFrame] = []
    for scenario in scenarios:
        europe = _europe_iso3(scenario, include_ukraine)
        plant_columns = [
            "year",
            "furnace_group_id",
            "technology",
            "chosen_reductant",
            "region",
            "iso3",
            "product",
            "production",
            "feedstock",
            "demand",
        ]
        plants = pd.read_csv(scenario.plants_csv, usecols=lambda column: column in plant_columns, low_memory=False)
        origin_columns = {"year", "furnace_group_id", "product", "production", "feedstock", "demand"}
        origins = (
            _steel_origin(plants)
            if origin_columns.issubset(plants.columns)
            else pd.DataFrame(columns=["year", "furnace_group_id", "metallic_demand", "secondary_share"])
        )
        for path in sorted((scenario.run_dir / "TM").glob("steel_trade_allocations_*.csv")):
            try:
                year = int(path.stem.rsplit("_", 1)[1])
            except ValueError:
                continue
            trade = pd.read_csv(
                path,
                usecols=["commodity", "source_id", "source_location", "destination_location", "allocated_volume"],
            )
            trade["country_from"] = trade["source_location"].map(_trade_location_iso3)
            trade["country_to"] = trade["destination_location"].map(_trade_location_iso3)
            trade["carbon_route"] = "not_applicable"
            if "source_id" in trade:
                routes = source_route_lookup(plants, year).set_index("furnace_group_id")["carbon_route"]
                route_sensitive = trade["commodity"].astype(str).str.casefold().isin(CARBON_ROUTE_COMMODITIES)
                trade.loc[route_sensitive, "carbon_route"] = (
                    trade.loc[route_sensitive, "source_id"].astype(str).map(routes).fillna("unknown")
                )
            unresolved = trade["country_from"].eq("") | trade["country_to"].eq("")
            if unresolved.any():
                raise ValueError(f"Could not resolve countries in {int(unresolved.sum())} rows of {path}")
            source_europe = trade["country_from"].isin(europe)
            destination_europe = trade["country_to"].isin(europe)
            boundary = trade[source_europe ^ destination_europe].copy()
            boundary["direction"] = np.where(destination_europe[source_europe ^ destination_europe], "import", "export")
            boundary["year"] = year
            boundary["scenario_index"] = scenario.index
            boundary["scenario_title"] = scenario.title
            boundary = _split_steel_trade(boundary, origins, year)
            all_flows.append(
                boundary.groupby(
                    [
                        "scenario_index",
                        "scenario_title",
                        "year",
                        "direction",
                        "country_from",
                        "country_to",
                        "commodity",
                        "carbon_route",
                        "steel_origin",
                    ],
                    as_index=False,
                )["allocated_volume"]
                .sum()
                .rename(columns={"allocated_volume": "volume_t"})
            )
    if not all_flows:
        return pd.DataFrame(), pd.DataFrame()
    flows = pd.concat(all_flows, ignore_index=True)
    totals = flows.pivot_table(
        index=["scenario_index", "scenario_title", "year", "commodity", "carbon_route", "steel_origin"],
        columns="direction",
        values="volume_t",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()
    for column in ("import", "export"):
        if column not in totals:
            totals[column] = 0.0
    totals = totals.rename(columns={"import": "imports_t", "export": "exports_t"})
    totals["net_imports_t"] = totals["imports_t"] - totals["exports_t"]
    return flows, totals


def aggregate_trade_partners(flows: pd.DataFrame, threshold_t: float = 1e6) -> pd.DataFrame:
    """Aggregate small external partners into Rest for readable labels."""
    data = flows.copy()
    if "carbon_route" not in data:
        data["carbon_route"] = "not_applicable"
    if "steel_origin" not in data:
        data["steel_origin"] = np.where(data["commodity"].eq("steel"), "unknown", "not_applicable")
    data["partner_country"] = data["country_from"].where(data["direction"].eq("import"), data["country_to"])
    data = data.groupby(
        [
            "scenario_index",
            "scenario_title",
            "year",
            "direction",
            "commodity",
            "carbon_route",
            "steel_origin",
            "partner_country",
        ],
        as_index=False,
    )["volume_t"].sum()
    partner_volume = data.groupby(
        ["scenario_index", "year", "direction", "commodity", "carbon_route", "partner_country"]
    )["volume_t"].transform("sum")
    data["country_plot"] = data["partner_country"].where(partner_volume.gt(threshold_t), "Rest")
    return data.groupby(
        [
            "scenario_index",
            "scenario_title",
            "year",
            "direction",
            "commodity",
            "carbon_route",
            "steel_origin",
            "country_plot",
        ],
        as_index=False,
    )["volume_t"].sum()


def _scenario_axes(title: str, figsize: tuple[float, float] = (16, 15)) -> tuple[plt.Figure, np.ndarray]:
    fig, axes = plt.subplots(4, 4, figsize=figsize, dpi=180, sharex=False, sharey=False)
    fig.suptitle(title, fontsize=17)
    return fig, axes


def plot_production_matrices(
    data: pd.DataFrame,
    years: Iterable[int],
    output_path: Path,
    *,
    scenario_grid: tuple[tuple[int, ...], ...] = DEFAULT_SCENARIO_GRID,
    colour_reference: pd.DataFrame | None = None,
) -> None:
    metrics = {
        "iron_production_mt": "Iron production",
        "steel_primary_mt": "Primary steel production",
        "steel_secondary_mt": "Secondary steel production",
    }
    years = tuple(years)
    row_labels = [Y_LABELS[row[0] // 4] for row in scenario_grid]
    column_labels = [X_LABELS[index % 4] for index in scenario_grid[0]]
    row_policies = [GRID_ROW_POLICY_LABELS[SCENARIO_ROW_LABELS.index(label)] for label in row_labels]
    column_policies = [GRID_COLUMN_POLICY_LABELS[SCENARIO_COLUMN_LABELS.index(label)] for label in column_labels]
    fig, axes = plt.subplots(
        len(years), len(metrics), figsize=(15, 4.5 * len(years)), dpi=180, squeeze=False, constrained_layout=True
    )
    for column, (metric, label) in enumerate(metrics.items()):
        values = (data if colour_reference is None else colour_reference)[metric].dropna().to_numpy(dtype=float)
        vmax = max(float(values.max()) if values.size else 1.0, 1.0)
        positive = values[values > 0]
        linear_width = max(float(np.median(positive)) * 0.2 if positive.size else 1.0, 1.0)
        norm = AsinhNorm(linear_width=linear_width, vmin=0.0, vmax=vmax)
        for row, year in enumerate(years):
            axis = axes[row, column]
            selected = data[data["year"] == year]
            matrix = selected.pivot(index="y", columns="x", values=metric).reindex(
                index=row_labels,
                columns=column_labels,
            )
            cmap = plt.get_cmap("RdYlGn").copy()
            cmap.set_bad("#D9D9D9")
            image = axis.imshow(np.ma.masked_invalid(matrix.to_numpy(dtype=float)), cmap=cmap, norm=norm)
            axis.set_xticks(range(len(column_labels)), column_policies, rotation=40, ha="right")
            axis.set_yticks(range(len(row_labels)), row_policies)
            axis.set_title(f"{label} — {year}")
            axis.set_xlabel("Europe")
            if column == 0:
                axis.set_ylabel("World")
            for r in range(len(row_labels)):
                for c in range(len(column_labels)):
                    value = matrix.iloc[r, c]
                    text = f"{value:.1f}" if pd.notna(value) else "N/A"
                    axis.text(c, r, text, ha="center", va="center", fontsize=8)
            colorbar = fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
            colorbar.set_label("Production [Mt/a]", fontsize=8)
            colorbar.ax.tick_params(labelsize=7)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_net_trade_matrix(
    totals: pd.DataFrame,
    years: Iterable[int],
    output_path: Path,
    *,
    include_ore: bool = False,
    label_threshold_mt: float = 20.0,
    scenario_grid: tuple[tuple[int, ...], ...] = DEFAULT_SCENARIO_GRID,
    y_limits: tuple[float, float] | None = None,
) -> None:
    years = tuple(years)
    data = _trade_plot_categories(totals)
    data = data[data["commodity"].ne("co2_stored")]
    if not include_ore:
        data = data[~data["commodity"].astype(str).str.startswith("io_")]
    commodities = sorted(data["commodity"].unique())
    colours = _trade_colours(commodities)
    rows, columns = len(scenario_grid), len(scenario_grid[0])
    order = [index for row in scenario_grid for index in row]
    fig, axes = plt.subplots(rows, columns, figsize=(16, 15) if rows == columns == 4 else (10, 10), squeeze=False)
    fig.suptitle(f"{EUROPE_ANALYSIS_LABEL} net trade by commodity", fontsize=17)
    for position, (index, axis) in enumerate(zip(order, axes.flat)):
        selected = data[data["scenario_index"] == index]
        if selected.empty:
            axis.axis("off")
            axis.set_title(f"{SCENARIO_TITLES[index]} — unavailable")
            continue
        table = selected.pivot_table(
            index="year", columns=["commodity", "carbon_route"], values="net_imports_t", aggfunc="sum", fill_value=0.0
        )
        table = table.reindex(years, fill_value=0.0) / 1e6
        table.plot(
            kind="bar",
            stacked=True,
            ax=axis,
            color=[colours[commodity] for commodity, _route in table.columns],
            legend=False,
        )
        for container, (_commodity, route) in zip(axis.containers, table.columns):
            for patch in container.patches:
                patch.set_hatch(CARBON_ROUTE_HATCHES.get(route, ""))
        axis.axhline(0.0, color="black", linewidth=0.9)
        axis.grid(axis="y", linestyle="--", linewidth=0.6, color="grey", alpha=0.5)
        axis.set_axisbelow(True)
        axis.set_title(SCENARIO_TITLES[index])
        axis.set_xlabel("")
        if position % columns == 0:
            axis.set_ylabel("Net imports [Mt/a]")
        if position // columns != rows - 1:
            axis.set_xticklabels([])
        for patch in axis.patches:
            height = patch.get_height()
            if abs(height) >= label_threshold_mt:
                axis.text(
                    patch.get_x() + patch.get_width() / 2,
                    patch.get_y() + height / 2,
                    f"{height:.0f}",
                    ha="center",
                    va="center",
                    fontsize=6,
                )
    # Share limits within each visual 2-by-2 quadrant of the scenario matrix.
    for row in range(0, rows, 2):
        for column in range(0, columns, 2):
            quadrant = [axis for axis in axes[row : row + 2, column : column + 2].flat if axis.axison]
            if quadrant:
                lower = min(axis.get_ylim()[0] for axis in quadrant)
                upper = max(axis.get_ylim()[1] for axis in quadrant)
                for axis in quadrant:
                    axis.set_ylim(*(y_limits or (lower, upper)))
    handles = [
        Patch(facecolor=colours[name], label=STEEL_TRADE_LABELS.get(name, name.replace("_", " ").title()))
        for name in commodities
    ]
    iron_routes = sorted(set(data["carbon_route"]) - {"not_applicable"})
    handles += [
        Patch(
            facecolor="white",
            edgecolor="#555555",
            hatch=CARBON_ROUTE_HATCHES.get(route, ""),
            label=f"Iron route — {CARBON_ROUTE_LABELS.get(route, route)}",
        )
        for route in iron_routes
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(3 if columns == 2 else 6, len(handles)),
        frameon=False,
        fontsize=8 if columns == 2 else 10,
    )
    fig.tight_layout(rect=(0, 0.12 if columns == 2 else 0.06, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_trade_partner_matrix(
    partners: pd.DataFrame,
    year: int,
    output_path: Path,
    *,
    country_label_threshold_mt: float = 5.0,
) -> None:
    data = _trade_plot_categories(partners[partners["year"] == year])
    commodities = sorted(data["commodity"].unique())
    colours = _trade_colours(commodities)
    fig, axes = _scenario_axes(f"{EUROPE_ANALYSIS_LABEL} trade partners — {year}")
    for position, (index, axis) in enumerate(zip(SCENARIO_GRID_ORDER, axes.flat)):
        selected = data[data["scenario_index"] == index]
        if selected.empty:
            axis.axis("off")
            axis.set_title(f"{SCENARIO_TITLES[index]} — unavailable")
            continue
        label_keys: set[tuple[str, str, str]] = set()
        for direction in ("import", "export"):
            largest = selected[selected["direction"] == direction].nlargest(5, "volume_t")
            label_keys.update(
                (str(item.direction), str(item.commodity), str(item.country_plot))
                for item in largest.itertuples(index=False)
                if float(item.volume_t) / 1e6 >= country_label_threshold_mt
            )
        positive_bottom = negative_bottom = 0.0
        for commodity in commodities:
            commodity_rows = selected[selected["commodity"] == commodity]
            for direction in ("import", "export"):
                rows = commodity_rows[commodity_rows["direction"] == direction].copy()
                rows["is_rest"] = rows["country_plot"].eq("Rest")
                rows = rows.sort_values(["is_rest", "volume_t"], ascending=[True, False])
                for item in rows.itertuples(index=False):
                    volume_mt = float(item.volume_t) / 1e6
                    if direction == "import":
                        height, bottom = volume_mt, positive_bottom
                        positive_bottom += volume_mt
                    else:
                        height, bottom = -volume_mt, negative_bottom
                        negative_bottom -= volume_mt
                    axis.bar(0, height, bottom=bottom, color=colours[commodity], edgecolor="white", linewidth=0.45)
                    axis.patches[-1].set_hatch(CARBON_ROUTE_HATCHES.get(item.carbon_route, ""))
                    label_key = (str(item.direction), str(item.commodity), str(item.country_plot))
                    if label_key in label_keys:
                        axis.text(0, bottom + height / 2, item.country_plot, ha="center", va="center", fontsize=6)
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.grid(axis="y", linestyle="--", linewidth=0.5, color="grey", alpha=0.4)
        axis.set_axisbelow(True)
        axis.set_xticks([0], [str(year)])
        axis.set_title(SCENARIO_TITLES[index])
        if position % 4 == 0:
            axis.set_ylabel("Imports (+) / exports (−) [Mt/a]")
    handles = [
        Patch(facecolor=colours[name], label=STEEL_TRADE_LABELS.get(name, name.replace("_", " ").title()))
        for name in commodities
    ]
    iron_routes = sorted(set(data["carbon_route"]) - {"not_applicable"})
    handles += [
        Patch(
            facecolor="white",
            edgecolor="#555555",
            hatch=CARBON_ROUTE_HATCHES.get(route, ""),
            label=f"Iron route — {CARBON_ROUTE_LABELS.get(route, route)}",
        )
        for route in iron_routes
    ]
    fig.legend(handles=handles, loc="lower center", ncol=min(6, len(handles)), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_europe_scenario_analysis(
    results_dir: Path,
    *,
    output_dir: Path | None = None,
    master_excel: Path = DEFAULT_MASTER_EXCEL,
    demand_scenario: str = "BAU",
    skip_runs: Iterable[int] = (),
    production_years: Iterable[int] = (2040, 2050, 2060),
    self_sufficiency_years: Iterable[int] = tuple(range(2025, 2061)),
    trade_years: Iterable[int] = (2030, 2040, 2050, 2060),
    partner_year: int = 2050,
    portfolio_years: Iterable[int] = (2030, 2040, 2050, 2060),
    include_ukraine: bool = False,
) -> list[Path]:
    results_dir = results_dir.resolve()
    destination = (output_dir or results_dir / "europe_scenario_post_analysis").resolve()
    scenarios = discover_scenario_inputs(
        results_dir,
        skip_runs=skip_runs,
    )
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "scenario_manifest.csv"
    pd.DataFrame(
        [
            {
                "scenario_index": item.index,
                "scenario_title": item.title,
                "source": item.source,
                "run_dir": str(item.run_dir),
            }
            for item in scenarios
        ]
    ).to_csv(manifest_path, index=False)

    production = load_production_matrix(scenarios, production_years, include_ukraine=include_ukraine)
    production_path = destination / "europe_production_matrix.csv"
    production_plot = destination / "europe_production_matrices.png"
    production.to_csv(production_path, index=False)
    plot_production_matrices(production, production_years, production_plot)

    self_sufficiency_years = tuple(int(year) for year in self_sufficiency_years)
    self_sufficiency_production = load_production_matrix(
        scenarios, self_sufficiency_years, include_ukraine=include_ukraine
    )
    steel_demand = load_europe_steel_demand(
        master_excel,
        self_sufficiency_years,
        demand_scenario=demand_scenario,
        include_ukraine=include_ukraine,
    )
    flows, totals = collect_europe_trade(scenarios, include_ukraine=include_ukraine)
    self_sufficiency = calculate_primary_iron_self_sufficiency(self_sufficiency_production, steel_demand)
    self_sufficiency = add_primary_steel_demand_coverage(self_sufficiency, self_sufficiency_production, totals)
    self_sufficiency_path = destination / "europe_primary_iron_self_sufficiency.csv"
    self_sufficiency_plot = destination / "europe_primary_iron_self_sufficiency_scenario_matrix.png"
    self_sufficiency.to_csv(self_sufficiency_path, index=False)
    plot_primary_iron_self_sufficiency_matrix(self_sufficiency, self_sufficiency_plot)

    portfolio = load_europe_technology_portfolio(scenarios, include_ukraine=include_ukraine)
    portfolio_years = tuple(int(year) for year in portfolio_years)
    capacity = portfolio[portfolio["year"].isin(portfolio_years)][
        [
            "scenario_index",
            "scenario_title",
            "year",
            "product",
            "technology_route",
            "capacity_t",
            "furnace_groups",
        ]
    ].copy()
    capacity["capacity_mt"] = capacity["capacity_t"] / 1e6
    year_slug = "_".join(str(year) for year in portfolio_years)
    capacity_path = destination / f"europe_technology_capacity_{year_slug}.csv"
    iron_capacity_plot = destination / "europe_iron_capacity_by_technology_scenario_matrix.png"
    steel_capacity_plot = destination / "europe_steel_capacity_by_technology_scenario_matrix.png"
    capacity.to_csv(capacity_path, index=False)
    plot_europe_technology_capacity_matrix(portfolio, portfolio_years, "iron", iron_capacity_plot)
    plot_europe_technology_capacity_matrix(portfolio, portfolio_years, "steel", steel_capacity_plot)

    flows_path = destination / "europe_trade_flows.csv"
    totals_path = destination / "europe_trade_summary.csv"
    flows.to_csv(flows_path, index=False)
    totals.to_csv(totals_path, index=False)
    net_trade_plot = destination / "europe_net_trade_scenario_matrix.png"
    plot_net_trade_matrix(totals, trade_years, net_trade_plot)

    partners = aggregate_trade_partners(flows)
    partners_path = destination / f"europe_trade_partners_{partner_year}.csv"
    partners[partners["year"] == partner_year].to_csv(partners_path, index=False)
    partner_plot = destination / f"europe_trade_partners_{partner_year}_scenario_matrix.png"
    plot_trade_partner_matrix(partners, partner_year, partner_plot)
    return [
        manifest_path,
        production_path,
        production_plot,
        self_sufficiency_path,
        self_sufficiency_plot,
        capacity_path,
        iron_capacity_plot,
        steel_capacity_plot,
        flows_path,
        totals_path,
        net_trade_plot,
        partners_path,
        partner_plot,
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--master-excel", type=Path, default=DEFAULT_MASTER_EXCEL)
    parser.add_argument("--demand-scenario", default="BAU")
    parser.add_argument("--skip-runs", type=int, nargs="*", default=[])
    parser.add_argument("--production-years", type=int, nargs="+", default=[2040, 2050, 2060])
    parser.add_argument("--self-sufficiency-years", type=int, nargs="+", default=list(range(2025, 2061)))
    parser.add_argument("--trade-years", type=int, nargs="+", default=[2030, 2040, 2050, 2060])
    parser.add_argument("--partner-year", type=int, default=2050)
    parser.add_argument("--portfolio-years", type=int, nargs="+", default=[2030, 2040, 2050, 2060])
    parser.add_argument("--include-ukraine", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    created = run_europe_scenario_analysis(
        args.results_dir,
        output_dir=args.output_dir,
        master_excel=args.master_excel,
        demand_scenario=args.demand_scenario,
        skip_runs=args.skip_runs,
        production_years=args.production_years,
        self_sufficiency_years=args.self_sufficiency_years,
        trade_years=args.trade_years,
        partner_year=args.partner_year,
        portfolio_years=args.portfolio_years,
        include_ukraine=args.include_ukraine,
    )
    print(
        f"Created {len(created)} files in {(args.output_dir or args.results_dir / 'europe_scenario_post_analysis').resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
