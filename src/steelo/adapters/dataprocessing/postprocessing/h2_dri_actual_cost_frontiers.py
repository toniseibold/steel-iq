"""Consolidate actual quota-run chain costs against an explicit no-quota run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from steelo.h2_dri_quota.policy import EU_EFTA_UK_ISO3

from .europe_scenario_post_analysis import _trade_location_iso3
from .h2_dri_green_frontiers import DEFAULT_SHARES, SCOPE_STYLES
from .h2_dri_quota_comparison import _latest_simulation_dir


PLANT_COLUMNS = [
    "year",
    "furnace_group_id",
    "product",
    "technology",
    "chosen_reductant",
    "iso3",
    "status",
    "production",
    "capacity",
    "unit_production_cost",
    "unit_fopex",
    "unit_debt_repayment",
    "unit_secondary_output_costs",
    "debt_repayment_for_current_year",
]


def consolidate_costs(
    plants: pd.DataFrame, trade: pd.DataFrame, active_statuses: list[str], iron_per_steel: float, scope: str
) -> dict[str, float]:
    """Consolidate full-chain model-accounting costs without counting iron inputs twice.

    The model propagates upstream material, energy and carbon charges into the
    steel BOM, but does not propagate upstream FOPEX, debt or secondary-output
    adjustments. Add only those missing charges through the actual shipment DAG.
    Idle active-furnace FOPEX/debt is counted globally, without assigning it to
    consumers. The boundary is the steel gate: final LP allocation coefficients
    mix freight with carbon charges and willingness to pay, so are not costs.
    """
    plants = plants.drop_duplicates("furnace_group_id").copy()
    plants["furnace_group_id"] = plants["furnace_group_id"].astype(str)
    plants = plants.set_index("furnace_group_id")
    plants = plants[plants["product"].isin(["iron", "steel"])]
    inactive = plants["production"].eq(0)
    plants.loc[inactive, "unit_secondary_output_costs"] = plants.loc[inactive, "unit_secondary_output_costs"].fillna(0)
    numeric = [
        "production",
        "capacity",
        "unit_production_cost",
        "unit_fopex",
        "unit_debt_repayment",
        "unit_secondary_output_costs",
        "debt_repayment_for_current_year",
    ]
    if not np.isfinite(plants[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Missing or non-finite furnace cost/volume data")
    positive = plants[plants["production"].gt(0)]
    iron = positive[positive["product"].eq("iron")]
    steel = positive[positive["product"].eq("steel")]
    trade = trade[trade["allocated_volume"].gt(0)].copy()
    for column in ("source_id", "destination_id"):
        trade[column] = trade[column].astype(str)
    if not np.isfinite(trade[["allocated_volume", "allocation_cost"]].to_numpy(dtype=float)).all():
        raise ValueError("Missing shipment volumes or allocation costs")

    iron_flows = trade[trade["source_id"].isin(iron.index)]
    if not iron_flows["destination_id"].isin(positive.index).all():
        raise ValueError("Iron output leaves the modelled furnace chain; cannot consolidate this dataset")
    shipped = iron_flows.groupby("source_id")["allocated_volume"].sum().reindex(iron.index, fill_value=0)
    if not np.allclose(shipped, iron["production"], rtol=1e-8, atol=0.1):
        raise ValueError("Iron shipments do not reconcile with reported physical production")
    final = trade[trade["commodity"].eq("steel") & trade["destination_type"].eq("DemandCenter")].copy()
    if not final["source_id"].isin(steel.index).all():
        raise ValueError("Final steel shipments have unknown producing furnaces")
    steel_shipped = final.groupby("source_id")["allocated_volume"].sum().reindex(steel.index, fill_value=0)
    if not np.allclose(steel_shipped, steel["production"], rtol=1e-8, atol=0.1):
        raise ValueError("Final steel shipments do not reconcile with reported production")

    missing_iron_cost = (iron["unit_fopex"] + iron["unit_debt_repayment"] + iron["unit_secondary_output_costs"]) * iron[
        "production"
    ]
    overhead = {fg: float(missing_iron_cost.get(fg, 0)) for fg in positive.index}
    network = nx.DiGraph()
    network.add_nodes_from(positive.index)
    network.add_edges_from(zip(iron_flows["source_id"], iron_flows["destination_id"]))
    if not nx.is_directed_acyclic_graph(network):
        raise ValueError("Cyclic intermediate flows prevent cost attribution")
    shipments = {source: group for source, group in iron_flows.groupby("source_id")}
    for source in nx.topological_sort(network):
        if source not in shipments:
            continue
        unit_overhead = overhead[source] / positive.loc[source, "production"]
        for row in shipments[source].itertuples(index=False):
            overhead[row.destination_id] += row.allocated_volume * unit_overhead
    steel_chain_unit_cost = (
        steel["unit_production_cost"] + pd.Series(overhead).reindex(steel.index) / steel["production"]
    )
    final["plant_chain_cost_usd"] = final["allocated_volume"] * final["source_id"].map(steel_chain_unit_cost)
    expected_producing = float((steel["unit_production_cost"] * steel["production"]).sum() + missing_iron_cost.sum())
    if not np.isclose(final["plant_chain_cost_usd"].sum(), expected_producing, rtol=1e-9, atol=0.1):
        raise ValueError("Cost attribution fails to reconcile to the consolidated chain ledger")

    locations = pd.concat([final["destination_location"], iron_flows["destination_location"]]).unique()
    countries = {location: _trade_location_iso3(location) for location in locations}
    if any(not value for value in countries.values()):
        raise ValueError("Unresolved destination country in shipments")
    final_eu = final[final["destination_location"].map(countries).isin(EU_EFTA_UK_ISO3)]
    active = plants[plants["status"].isin(active_statuses)]
    idle = active[active["production"].eq(0)]
    idle_fopex = float((idle["unit_fopex"] * idle["capacity"]).sum())
    idle_debt = float(idle["debt_repayment_for_current_year"].sum())
    hydrogen = iron[
        iron["technology"].astype(str).str.upper().str.startswith("DRI") & iron["chosen_reductant"].eq("hydrogen")
    ]
    if scope == "eu":
        hydrogen = hydrogen[hydrogen["iso3"].isin(EU_EFTA_UK_ISO3)]
    eligible = iron_flows[
        iron_flows["source_id"].isin(hydrogen.index)
        & iron_flows["destination_id"].isin(steel.index)
        & iron_flows["destination_location"].map(countries).isin(EU_EFTA_UK_ISO3)
    ]
    received = eligible.groupby("destination_id")["allocated_volume"].sum() / iron_per_steel
    # Retain the observed export share of the receiving EAF, rather than assuming
    # all steel made from the quota iron ultimately meets European final demand.
    eu_sales = final_eu.groupby("source_id")["allocated_volume"].sum().reindex(steel.index, fill_value=0)
    eu_retention = eu_sales / steel["production"]
    retained = float((received * eu_retention.reindex(received.index)).sum())
    return dict(
        global_producing_chain_cost_usd=expected_producing,
        global_idle_fopex_usd=idle_fopex,
        global_idle_debt_usd=idle_debt,
        global_annual_chain_cost_usd=float(final["plant_chain_cost_usd"].sum()) + idle_fopex + idle_debt,
        eu_consumption_attributed_production_cost_usd=float(final_eu["plant_chain_cost_usd"].sum()),
        global_steel_demand_t=float(final["allocated_volume"].sum()),
        eu_steel_demand_t=float(final_eu["allocated_volume"].sum()),
        h2_steel_equivalent_delivered_to_eu_works_t=float(received.sum()),
        h2_steel_equivalent_retained_in_eu_consumption_t=retained,
        iron_fopex_debt_secondary_cost_added_usd=float(missing_iron_cost.sum()),
    )


def load_run_costs(run: Path, years: tuple[int, ...], scope: str, iron_per_steel: float) -> pd.DataFrame:
    config = json.loads((run / "simulation_config.json").read_text())
    plants = pd.read_csv(sorted(run.glob("post_processed_*.csv"))[-1], usecols=PLANT_COLUMNS, low_memory=False)
    records = []
    for year in years:
        trade = pd.read_csv(run / f"TM/steel_trade_allocations_{year}.csv")
        record = consolidate_costs(
            plants[plants["year"].eq(year)], trade, config["active_statuses"], iron_per_steel, scope
        )
        records.append({"year": year, "run_dir": str(run.resolve()), **record})
    return pd.DataFrame(records)


def build_additional_cost_table(runs: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    """Difference actual annual cost accounts at equal demand and actual green delivery."""
    result = runs.merge(
        baseline.add_prefix("baseline_").rename(columns={"baseline_year": "year"}), on="year", validate="many_to_one"
    )
    for volume in ("global_steel_demand_t", "eu_steel_demand_t"):
        if not np.allclose(result[volume], result["baseline_" + volume], rtol=1e-8, atol=0.1):
            raise ValueError("Counterfactual demand differs; direct additional-cost comparison is invalid")
    quantity = "h2_steel_equivalent_delivered_to_eu_works_t"
    result["additional_qualifying_steel_equivalent_t"] = result[quantity] - result["baseline_" + quantity]
    if not result["additional_qualifying_steel_equivalent_t"].gt(0).all():
        raise ValueError("No positive additional qualifying output relative to baseline")
    result["achieved_share_of_eu_demand"] = result[quantity] / result["eu_steel_demand_t"]
    result = result.sort_values(["candidate_scope", "year", "quota_share"]).reset_index(drop=True)
    for geography, column in (
        ("global", "global_annual_chain_cost_usd"),
        ("eu_consumption", "eu_consumption_attributed_production_cost_usd"),
    ):
        delta = f"{geography}_additional_annual_cost_usd"
        result[delta] = result[column] - result["baseline_" + column]
        result[f"{geography}_average_additional_cost_usd_per_t"] = (
            result[delta] / result["additional_qualifying_steel_equivalent_t"]
        )
        groups = result.groupby(["candidate_scope", "year"])
        previous_cost = groups[delta].shift().fillna(0)
        previous_volume = groups["additional_qualifying_steel_equivalent_t"].shift().fillna(0)
        interval_volume = result["additional_qualifying_steel_equivalent_t"] - previous_volume
        result[f"{geography}_interval_marginal_cost_usd_per_t"] = (
            result[delta] - previous_cost
        ) / interval_volume.where(interval_volume.gt(0))
    return result


def plot_additional_costs(
    data: pd.DataFrame, output: Path, years: tuple[int, ...], *, include_global: bool = True
) -> list[Path]:
    geographies = (
        ("global", "Global consolidated production chain"),
        ("eu_consumption", "Production serving EU+EFTA+UK demand"),
    )
    if not include_global:
        geographies = geographies[1:]
    paths = []
    for slug, measure, title, ylabel, scale in (
        (
            "average",
            "average_additional_cost_usd_per_t",
            "Average additional cost from actual quota runs",
            "Average additional cost [USD/t steel-equivalent]",
            1,
        ),
        (
            "marginal",
            "interval_marginal_cost_usd_per_t",
            "Incremental cost between actual quota runs",
            "Marginal additional cost [USD/t steel-equivalent]",
            1,
        ),
        (
            "annual",
            "additional_annual_cost_usd",
            "Total additional annual cost from actual quota runs",
            "Additional annual cost [USD billion/year]",
            1e9,
        ),
    ):
        fig, axes = plt.subplots(
            len(geographies),
            len(years),
            figsize=(8 * len(years), 9 if include_global else 5.6),
            sharey="row",
            squeeze=False,
        )
        fig.suptitle(title, fontsize=16)
        for row, (geography, label) in enumerate(geographies):
            for axis, year in zip(axes[row], years):
                for scope, (name, colour, marker) in SCOPE_STYLES.items():
                    selected = data[data["candidate_scope"].eq(scope) & data["year"].eq(year)]
                    axis.plot(
                        selected["quota_share"] * 100,
                        selected[f"{geography}_{measure}"] / scale,
                        label=name,
                        color=colour,
                        marker=marker,
                    )
                axis.set_title(f"{label} — {year}")
                axis.set_xticks(sorted(data["quota_share"].unique() * 100))
                axis.set_xlabel("H₂-DRI quota / regional steel demand [%]")
                axis.axhline(0, color="#333333", linewidth=0.8)
                axis.grid(alpha=0.3, linestyle="--")
            axes[row, 0].set_ylabel(ylabel)
        axes[0, 0].legend(frameon=False)
        caption = (
            "Actual annual model accounts at the steel gate, including financing charges; not fully levelised resource costs or subsidies.\n"
            "Denominator: additional H₂ steel-equivalent delivered to EU steelworks. Negative differences are retained. EU-consumption allocation excludes idle costs."
            if include_global
            else "Difference from the no-quota baseline; USD/t denominator: additional H₂ steel-equivalent delivered to EU steelworks.\n"
            "EU-consumption allocation at the steel gate, including financing charges; excludes idle costs and final delivery freight.\n"
            "Annual model accounts, not a plant-level price premium or subsidy requirement. Green global/EU denote H₂-DRI sourcing."
        )
        fig.text(
            0.5,
            0.015,
            caption,
            ha="center",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.08 if include_global else 0.16, 1, 0.95))
        suffix = "" if include_global else "_eu_consumption_only"
        path = output / f"actual_{slug}_additional_cost_frontiers{suffix}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def run_analysis(
    root: Path,
    baseline_run: Path,
    output: Path | None = None,
    years: tuple[int, ...] = (2050, 2060),
    shares: tuple[float, ...] = DEFAULT_SHARES,
) -> list[Path]:
    root, baseline_run = root.resolve(), baseline_run.resolve()
    output = (output or root / "analysis/actual_cost_frontiers").resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline_config = json.loads((baseline_run / "simulation_config.json").read_text())
    if baseline_config.get("h2_dri_quota", {}).get("enabled", False):
        raise ValueError("Baseline run has the H2 quota enabled")
    frames, baselines, source_rows = [], [], []
    for folder, scope in (("EU", "eu"), ("global", "global")):
        base = None
        for container in sorted((root / folder).glob("h2dri_*")):
            run = _latest_simulation_dir(container)
            config = json.loads((run / "simulation_config.json").read_text())
            quota = config["h2_dri_quota"]
            if not any(np.isclose(quota["demand_share"], share) for share in shares):
                continue
            if quota["candidate_scope"] != scope:
                raise ValueError(f"Sourcing scope mismatch in {run}")
            print(f"Accounting {scope} / {quota['demand_share']:.0%}", flush=True)
            annual = load_run_costs(run, years, scope, quota["iron_per_steel"])
            annual["candidate_scope"], annual["quota_share"] = scope, quota["demand_share"]
            frames.append(annual)
            if base is None:
                base = load_run_costs(baseline_run, years, scope, quota["iron_per_steel"])
                base["candidate_scope"] = scope
                baselines.append(base)
            source_rows.append(
                dict(
                    candidate_scope=scope,
                    quota_share=quota["demand_share"],
                    run_dir=str(run),
                    master_excel_path=config.get("master_excel_path"),
                )
            )
    runs, baseline = pd.concat(frames, ignore_index=True), pd.concat(baselines, ignore_index=True)
    result = pd.concat(
        [
            build_additional_cost_table(
                runs[runs["candidate_scope"].eq(scope)],
                baseline[baseline["candidate_scope"].eq(scope)].drop(columns="candidate_scope"),
            )
            for scope in SCOPE_STYLES
        ],
        ignore_index=True,
    )
    if len(result) != 2 * len(shares) * len(years):
        raise ValueError("Missing or duplicate scope/quota/year results")
    if not np.allclose(result["achieved_share_of_eu_demand"], result["quota_share"], atol=1e-7, rtol=1e-7):
        raise ValueError("Reconstructed qualifying deliveries do not meet the nominal quotas")
    path = output / "actual_additional_cost_frontiers.csv"
    result.to_csv(path, index=False)
    components = output / "actual_annual_cost_accounts.csv"
    pd.concat([runs, baseline.assign(quota_share=0)], ignore_index=True).to_csv(components, index=False)
    paths = [
        path,
        components,
        *plot_additional_costs(result, output, years),
        *plot_additional_costs(result, output, years, include_global=False),
    ]
    prices = pd.read_csv(sorted((baseline_run / "data").glob("market_prices_*.csv"))[-1])
    provenance = output / "sources.json"
    provenance.write_text(
        json.dumps(
            dict(
                baseline_run=str(baseline_run),
                baseline_master_excel_path=baseline_config.get("master_excel_path"),
                quota_runs=source_rows,
                baseline_market_prices=prices[prices["year"].isin(years)].to_dict("records"),
                market_prices_used_in_additional_cost_formula=False,
            ),
            indent=2,
        )
        + "\n"
    )
    notes = output / "methodology.txt"
    notes.write_text(
        "ACTUAL-RUN ADDITIONAL ANNUAL CHAIN COST\n\n"
        f"Baseline: {baseline_run}\nQuota observations: original EU/global h2dri_* runs under {root}. No static investment merit-order curves enter this calculation. Vanilla market prices do not enter it either.\n\n"
        "For each observed year: global annual cost = sum(final steel output x reported steel unit production cost) + missing upstream iron fixed OPEX/debt/secondary-output adjustments + active idle-furnace fixed OPEX/debt. The boundary is the steel gate.\n"
        "Reason: reported downstream steel BOMs already carry upstream material/energy/carbon cost. Summing full iron AND full steel production costs would duplicate those legs. Iron fixed OPEX, debt service and secondary-output adjustments are not propagated by the connector; these are added once and assigned through actual shipments to final steel. Iron/steel shipment volumes and the full cost attribution are checked against the source ledgers.\n"
        "The EU-consumption account assigns each producing steel furnace's full-chain steel-gate cost to its actual final shipments into EU+EFTA+UK. Upstream fixed/debt charges follow actual iron flows. Idle costs have no shipment-based consumer attribution and appear only in the global account. Final delivery transport is excluded: allocation_cost mixes freight with source carbon and willingness to pay. Adding it would duplicate carbon and book consumer preferences as negative costs.\n\n"
        "AVERAGE additional cost = (quota-run annual account minus baseline annual account) / (quota-run qualifying H2 steel-equivalent delivered to EU steelworks minus baseline qualifying deliveries). Steel-equivalent = H2-DRI input / the run's configured iron_per_steel. This input may later be exported as steel; the retained-in-EU-consumption estimate is reported separately using the receiving steel plant's export mix.\n"
        "MARGINAL interval cost = change in the additional annual account / change in additional qualifying volume between tested quota runs, with the no-quota run as the first reference. No monotonic smoothing or negative-value clipping.\n"
        "Global and European final steel demand are required to match baseline at each checkpoint. Negative costs mean lower total reported model costs, which may reflect induced global investment/dispatch changes; they are not negative subsidy payments or a claim that every green project is individually profitable.\n\n"
        "LIMIT: These are annual model-accounting costs, NOT fully levelised social/resource costs. They include reported debt-service financing, carbon charges, tariff/border charges and existing subsidies embedded in the ledger. They do not reconstruct full capital annuities or equity returns. Consequently this computes actual annual additional costs, but cannot recover the fully annualised economic-system-cost frontier suggested earlier without further investment-accounting assumptions or new model outputs.\n"
        "Baseline and forced runs are saved experiments, not reruns from a newly harmonised code/data snapshot. Source workbook paths are recorded in sources.json. Equal demand and accounting identities are checked; perfect causal comparability of historical experiments is not asserted.\n",
        encoding="utf-8",
    )
    paths.extend([provenance, notes])
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    paths = run_analysis(args.results_root, args.baseline_run, args.output_dir)
    print(f"Created {len(paths)} files in {paths[0].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
