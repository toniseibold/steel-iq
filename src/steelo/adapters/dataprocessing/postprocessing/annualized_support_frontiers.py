"""Annual-equivalent operating support from recorded forced-project NPV gaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

import pandas as pd


def annual_payment(gap: float, rate: float, lifetime: int, construction_years: int) -> float:
    """Constant end-of-operating-year payment whose investment-date PV is gap.

    Matches calculate_npv_full: construction zeros precede lifetime cash flows;
    calculate_npv_costs discounts the first operating cash flow by (1+r)^(L+1).
    """
    if not all(math.isfinite(x) for x in (gap, rate)) or gap < 0 or rate < 0:
        raise ValueError("Support gap and cost of equity must be finite and non-negative")
    if (
        lifetime <= 0
        or int(lifetime) != lifetime
        or construction_years < 0
        or int(construction_years) != construction_years
    ):
        raise ValueError("Lifetime must be a positive integer and construction lag a non-negative integer")
    factor = sum((1 + rate) ** -(construction_years + t) for t in range(1, int(lifetime) + 1))
    return gap / factor


def resolve_master(root: Path, manifest: pd.DataFrame, master: Path | None) -> Path:
    hashes = manifest.master_excel_sha256.unique()
    if len(hashes) != 1:
        raise ValueError("Annualisation requires a single matching master workbook")
    candidates = [master] if master is not None else []
    if master is None:
        for folder in [Path.home() / ".steelo/data_cache", root.parents[1] / ".cluster/steelo_home/data_cache"]:
            if folder.exists():
                candidates.extend(folder.glob("master-input-*/**/master_input*.xlsx"))
    for path in candidates:
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == hashes[0]:
            return path.resolve()
    raise ValueError("No SHA256-matching master workbook found; pass --master-excel")


def equity_rates(master: Path) -> dict:
    rates = {}
    capital = pd.read_excel(master, sheet_name="Cost of capital")
    for row in capital.to_dict("records"):
        key = str(row["ISO-3 Code"]).upper(), str(row["Tech"]).casefold()
        rate = float(row["Cost of equity"])
        if key in rates and not math.isclose(rates[key], rate):
            raise ValueError(f"Conflicting cost-of-equity values: {key}")
        rates[key] = rate
    return rates


def annualize_projects(projects: pd.DataFrame, configs: dict, rates: dict) -> pd.DataFrame:
    result = projects.copy()
    values = []
    for row in result.itertuples():
        cfg = configs[row.run_dir]
        rate = rates[str(row.iso3).upper(), str(row.technology).casefold()]
        start = int(row.operation_start_year)
        valuation = getattr(row, "npv_construction_start_year", float("nan"))
        valuation = int(valuation) if pd.notna(valuation) else int(row.planning_year)
        lifetime = int(cfg["plant_lifetime"])
        values.append(
            (
                rate,
                valuation,
                lifetime,
                start + lifetime,
                annual_payment(float(row.support_gap_usd), rate, lifetime, start - valuation),
            )
        )
    result[
        [
            "cost_of_equity",
            "valuation_year",
            "support_lifetime_years",
            "support_end_year_exclusive",
            "annualized_support_usd_per_year",
        ]
    ] = pd.DataFrame(values, index=result.index)
    return result


def fleet_statuses_at_year(fleet: pd.DataFrame, year: int) -> pd.Series:
    """Carry explicit closures forward when the fleet log drops closed furnaces."""
    history = fleet[fleet.year.le(year)].sort_values("year", kind="stable")
    latest = history.drop_duplicates("furnace_group_id", keep="last")
    terminal = latest.status.str.casefold().eq("closed")
    return latest[latest.year.eq(year) | terminal].set_index("furnace_group_id").status


def in_service_projects(projects: pd.DataFrame, year: int, statuses: pd.Series) -> pd.DataFrame:
    """Count in-service projects within their assumed operating support term."""
    scheduled = projects.operation_start_year.le(year) & projects.support_end_year_exclusive.gt(year)
    missing = set(projects.loc[scheduled, "furnace_group_id"]) - set(statuses.index)
    if missing:
        raise ValueError(f"Missing fleet status in {year}: {sorted(missing)}")
    in_service = (
        projects.furnace_group_id.map(statuses).fillna("").astype(str).str.casefold().str.startswith("operating")
    )
    return projects[scheduled & in_service]


def snapshot_support(projects: pd.DataFrame, year: int, statuses: pd.Series) -> dict:
    active = in_service_projects(projects, year, statuses)
    return dict(
        annualized_support_usd_per_year=active.annualized_support_usd_per_year.sum(),
        annualized_iron_support_usd_per_year=active.loc[
            active["product"].eq("iron"), "annualized_support_usd_per_year"
        ].sum(),
        annualized_steel_support_usd_per_year=active.loc[
            active["product"].eq("steel"), "annualized_support_usd_per_year"
        ].sum(),
        supported_in_service_projects=len(active),
    )


def run_analysis(root: Path, master_excel: Path | None = None, *, output: Path | None = None) -> pd.DataFrame:
    from .any_primary_sourcing import source_mix
    from .combined_iron_cost_frontiers import FRONTIER_YEARS, draw_annual_support_frontier
    from .scenario_story_analysis import frontier_plot, paper_frontier_figure_dir, write_index

    paper_figures = paper_frontier_figure_dir(root) if output is None else None
    output = output or root / "analysis/combined_cost_frontiers"
    figures = paper_figures or output
    figures.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(output / "run_manifest.csv")
    master = resolve_master(root, manifest, master_excel)
    rates = equity_rates(master)
    raw = pd.read_csv(output / "forced_project_support_ledger.csv")
    configs = {name: json.loads((Path(name) / "simulation_config.json").read_text()) for name in manifest.run_dir}
    projects = annualize_projects(raw, configs, rates)
    projects["master_excel_sha256"] = manifest.master_excel_sha256.iloc[0]
    projects.to_csv(output / "annualized_project_support_ledger.csv", index=False)
    annual = pd.read_csv(output / "annual_support_and_compliance.csv")
    snapshots = []
    for run in manifest.itertuples():
        subset = projects[projects.run_dir.eq(run.run_dir)]
        fleet = pd.read_csv(
            Path(run.run_dir) / "plant_agent_fleet_decisions.csv", usecols=["year", "furnace_group_id", "status"]
        )
        fleet = fleet[fleet.furnace_group_id.isin(subset.furnace_group_id)].drop_duplicates(
            ["year", "furnace_group_id"], keep="last"
        )
        for year in annual.loc[
            annual.family.eq(run.family) & annual.scope.eq(run.scope) & annual.share.eq(run.share), "year"
        ]:
            statuses = fleet_statuses_at_year(fleet, int(year))
            snapshots.append(
                dict(
                    family=run.family,
                    scope=run.scope,
                    share=run.share,
                    year=int(year),
                    **snapshot_support(subset, int(year), statuses),
                )
            )
    measures = pd.DataFrame(snapshots)
    keys = ["family", "scope", "share", "year"]
    annual = annual.drop(columns=[c for c in measures if c not in keys and c in annual]).merge(
        measures, on=keys, validate="one_to_one"
    )
    denom = annual.achieved_steel_equivalent_t.where(annual.achieved_steel_equivalent_t.gt(0))
    annual["annualized_support_usd_per_t_steel_equivalent"] = annual.annualized_support_usd_per_year / denom
    annual["annualized_iron_support_usd_per_t_steel_equivalent"] = annual.annualized_iron_support_usd_per_year / denom
    annual.to_csv(output / "annual_support_and_compliance.csv", index=False)
    data = annual[annual.year.isin([2050, 2060])].copy()
    data.to_csv(output / "combined_support_frontiers.csv", index=False)
    support_frontier = annual[annual.year.isin(FRONTIER_YEARS)]
    support_frontier.to_csv(output / "combined_annualized_support_frontiers.csv", index=False)
    note = (
        "Equivalent annual payments closing forecast NPV gaps, at project-specific equity rates and construction/operating timing.\n"
        "Only in-service cohorts within support term; excludes retired projects, retained-existing-plant support and realised-loss adjustments.\n"
        "Full forced-project support counted; not observed fiscal expenditure or delivered production cost."
    )
    archive = output / "cumulative_archive"
    archive.mkdir(exist_ok=True)
    for name in ["combined_recorded_npv_support_frontiers.png", "combined_ironmaking_npv_support_frontiers.png"]:
        if (output / name).exists() and not (archive / name).exists():
            shutil.copy2(output / name, archive / name)
    plots = [
        (
            "combined_annualized_support_frontiers.png",
            "annualized_support_usd_per_year",
            "Annual-equivalent project support [USD billion/year]",
            "Forced primary production: annual-equivalent support",
            1e9,
        ),
        (
            "combined_annualized_ironmaking_support_frontiers.png",
            "annualized_iron_support_usd_per_year",
            "Annual-equivalent ironmaking support [USD billion/year]",
            "Forced primary production: annual-equivalent ironmaking support",
            1e9,
        ),
        (
            "combined_annualized_support_per_tonne.png",
            "annualized_support_usd_per_t_steel_equivalent",
            "Annual-equivalent support [USD/t qualifying steel equivalent]",
            "Forced primary production: support per achieved tonne",
            1,
        ),
        (
            "combined_annualized_ironmaking_support_per_tonne.png",
            "annualized_iron_support_usd_per_t_steel_equivalent",
            "Annual-equivalent ironmaking support [USD/t qualifying steel equivalent]",
            "Forced primary production: ironmaking support per achieved tonne",
            1,
        ),
    ]
    ledger = output / "supplied_iron_cost_ledger.csv"
    sourcing = source_mix(pd.read_csv(ledger, low_memory=False)) if ledger.is_file() else None
    draw_annual_support_frontier(support_frontier, figures, sourcing)
    for name, metric, ylabel, title, scale in plots[1:]:
        extra = (
            "\nPer-tonne denominator: achieved regional primary steel (any-primary) or H2-DRI deliveries converted to steel equivalent (hydrogen)."
            if "per_tonne" in name
            else ""
        )
        frontier_plot(data, output / name, metric, ylabel, title, note + extra, scale=scale)
    # Existing external links now display annualised figures; cumulative versions are archived.
    for old, new in [
        ("combined_recorded_npv_support_frontiers.png", figures / plots[0][0]),
        ("combined_ironmaking_npv_support_frontiers.png", output / plots[1][0]),
    ]:
        shutil.copy2(new, output / old)
        new_pdf = new.with_suffix(".pdf")
        if new_pdf.exists():
            shutil.copy2(new_pdf, (output / old).with_suffix(".pdf"))
    (output / "annualized_support_methodology.txt").write_text(
        note + "\n\nA_k = max(0,-NPV_k) / sum_{t=1..n_k}(1+r_k)^(-(L_k+t)).\n"
        "r_k: country/technology cost of equity in exact SHA256-matching master; not WACC or a social discount rate.\n"
        "L_k: operation start minus NPV construction/decision year. The first operating payment is discounted by L_k+1.\n"
        "Support term: operation_start <= snapshot_year < operation_start + plant_lifetime; fleet status must start with operating.\n"
        "No payments are imputed to construction, closed, expired or not-yet-commissioned projects. Payments are annual equivalents, not historical transfers.\n"
        "USD/t divides the full eligible fleet annual equivalent by achieved qualifying steel-equivalent output in that year.\n"
        "This is not a levelised whole-policy cost: retained plant losses, actual support contracts and unforced projects are excluded.\n"
        "Original cumulative USD NPV columns remain explicitly named in CSVs; cumulative plots are archived.\n"
        f"Master workbook: {master}\nSHA256: {manifest.master_excel_sha256.iloc[0]}\n"
    )
    methodology = root / "analysis/methodology.txt"
    if methodology.exists():
        text = methodology.read_text()
        text = text.replace(
            "FRONTIERS: actual forced-project", "ORIGINAL CUMULATIVE LEDGER (archived plots): actual forced-project"
        )
        if not text.startswith("CURRENT SUPPORT FIGURES:"):
            text = (
                "CURRENT SUPPORT FIGURES: annual-equivalent in-service project support (USD/year and USD/t), not cumulative generations. See combined_cost_frontiers/annualized_support_methodology.txt. Original cumulative CSV columns are retained for audit.\n\n"
                + text
            )
        methodology.write_text(text)
    write_index(root / "analysis")
    print(f"Annualised support: {len(data)} snapshots, {len(projects)} project records; master {master}", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--master-excel", type=Path)
    args = parser.parse_args()
    run_analysis(args.results_dir.resolve(), args.master_excel)


if __name__ == "__main__":
    main()
