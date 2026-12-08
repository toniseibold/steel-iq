"""Green-only H2-DRI investment-support frontiers and realised cost diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .h2_dri_quota_comparison import _latest_simulation_dir


DEFAULT_SHARES = (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
SCOPE_STYLES = {"global": ("Green global", "#238b45", "o"), "eu": ("Green EU", "#2171b5", "s")}


def build_investment_frontiers(
    merits: dict[str, pd.DataFrame], demand: pd.DataFrame, shares: tuple[float, ...] = DEFAULT_SHARES
) -> pd.DataFrame:
    """Integrate static baseline investment opportunities, allowing a fractional last site.

    Payments close the recorded ironmaking NPV gap, annualised using the saved
    site-specific capital recovery factors. These are not total system costs,
    delivered steel costs, or a simulated public subsidy scheme.
    """
    shares = tuple(sorted(set(shares)))
    if not shares or any(not np.isfinite(q) or not 0 < q <= 1 for q in shares):
        raise ValueError("Shares must be finite and in (0, 1]")
    if demand["year"].duplicated().any() or not demand["eu_steel_demand_t"].gt(0).all():
        raise ValueError("Demand must contain one positive value per year")
    records = []
    for scope, merit in merits.items():
        for reference in demand.itertuples(index=False):
            sites = merit[merit["target_year"].eq(reference.year)].copy()
            columns = ["annual_steel_equivalent_t", "annual_iron_output_t", "annualized_support_usd"]
            sites[columns] = sites[columns].apply(pd.to_numeric, errors="coerce")
            if not np.isfinite(sites[columns].to_numpy()).all() or (sites[columns] < 0).any().any():
                raise ValueError(f"Invalid site volumes or annualised support for {scope}/{reference.year}")
            sites = sites[sites["annual_steel_equivalent_t"].gt(0)].copy()
            sites["unit_support"] = sites["annualized_support_usd"] / sites["annual_steel_equivalent_t"]
            sites = sites.sort_values("unit_support", kind="stable")
            previous_target = previous_support = 0.0
            for share in shares:
                target = share * reference.eu_steel_demand_t
                remaining, support, iron, last_unit = target, 0.0, 0.0, np.nan
                for site in sites.itertuples(index=False):
                    if remaining <= 1e-6:
                        break
                    take = min(remaining, site.annual_steel_equivalent_t)
                    fraction = take / site.annual_steel_equivalent_t
                    support += fraction * site.annualized_support_usd
                    iron += fraction * site.annual_iron_output_t
                    last_unit = site.unit_support
                    remaining -= take
                covered = target - remaining
                complete = remaining <= max(1e-6, target * 1e-10)
                annual = support if complete else np.nan
                records.append(
                    dict(
                        candidate_scope=scope,
                        year=reference.year,
                        quota_share=share,
                        eu_steel_demand_t=reference.eu_steel_demand_t,
                        target_steel_equivalent_t=target,
                        covered_steel_equivalent_t=covered,
                        iron_output_t=iron,
                        portfolio_complete=complete,
                        annualized_investment_support_usd=annual,
                        average_investment_support_usd_per_t_steel_equivalent=annual / target,
                        marginal_site_support_usd_per_t_steel_equivalent=last_unit if complete else np.nan,
                        interval_marginal_support_usd_per_t_steel_equivalent=(annual - previous_support)
                        / (target - previous_target),
                        interval_start_share=previous_target / reference.eu_steel_demand_t,
                    )
                )
                previous_target, previous_support = target, annual
    return pd.DataFrame(records)


def load_realised_runs(root: Path, years: tuple[int, ...], shares: tuple[float, ...]) -> pd.DataFrame:
    """Read realised production, delivery and cost observations from the original runs."""
    references = pd.read_csv(root / "analysis/vanilla_price_reference.csv")
    records = []
    for folder, scope in (("EU", "eu"), ("global", "global")):
        for container in sorted((root / folder).glob("h2dri_*")):
            run = _latest_simulation_dir(container)
            config = json.loads((run / "simulation_config.json").read_text())
            quota = config["h2_dri_quota"]
            share = float(quota["demand_share"])
            if not any(np.isclose(share, q) for q in shares):
                continue
            if quota["candidate_scope"] != scope:
                raise ValueError(f"Unexpected sourcing scope in {run}")
            summary = pd.read_csv(run / "data/h2_dri_quota/eu_h2_dri_quota_summary.csv")
            for row in summary[summary["year"].isin(years)].itertuples(index=False):
                valid = np.isfinite(row.eu_steel_demand_t) and row.eu_steel_demand_t > 0
                delivered = row.quota_h2_dri_delivered_to_eu_eaf_t / quota["iron_per_steel"]
                records.append(
                    dict(
                        candidate_scope=scope,
                        year=row.year,
                        quota_share=share,
                        run_dir=str(run.resolve()),
                        run_valid=valid,
                        eu_steel_demand_t=row.eu_steel_demand_t,
                        iron_per_steel=quota["iron_per_steel"],
                        h2_dri_production_t=row.quota_scope_h2_dri_production_t,
                        h2_dri_delivered_to_eu_t=row.quota_h2_dri_delivered_to_eu_eaf_t,
                        delivered_steel_equivalent_t=delivered,
                        delivered_share_of_eu_demand=delivered / row.eu_steel_demand_t if valid else np.nan,
                        h2_dri_production_cost_usd_per_t_iron=row.h2_dri_unit_production_cost_usd_t,
                        receiving_eaf_production_cost_usd_per_t_steel=row.h2_dri_downstream_steel_unit_production_cost_usd_t,
                    )
                )
    if not records:
        raise FileNotFoundError(f"No matching H2-DRI quota runs found below {root}")
    result = pd.DataFrame(records).merge(references, on="year", how="left", validate="many_to_one")
    baseline_columns = ["vanilla_market_iron_price_usd_per_t", "vanilla_eu_steel_production_cost_usd_per_t"]
    if not np.isfinite(result[baseline_columns].to_numpy()).all():
        raise ValueError("Missing finite vanilla cost references for requested years")
    if result.duplicated(["candidate_scope", "year", "quota_share"]).any():
        raise ValueError("Duplicate scope/year/quota observations")
    result["h2_dri_cost_premium_vs_vanilla_iron_market_usd_per_t_iron"] = (
        result["h2_dri_production_cost_usd_per_t_iron"] - result["vanilla_market_iron_price_usd_per_t"]
    )
    result["receiving_eaf_cost_premium_vs_vanilla_eu_steel_cost_usd_per_t_steel"] = (
        result["receiving_eaf_production_cost_usd_per_t_steel"] - result["vanilla_eu_steel_production_cost_usd_per_t"]
    )
    return result.sort_values(["candidate_scope", "year", "quota_share"]).reset_index(drop=True)


def _draw_lines(axis, data, column, year, shares, *, scale=1.0):
    for scope, (label, colour, marker) in SCOPE_STYLES.items():
        selected = data[data["candidate_scope"].eq(scope) & data["year"].eq(year)].set_index("quota_share")
        selected = selected.reindex(shares)
        axis.plot(np.array(shares) * 100, selected[column] / scale, color=colour, marker=marker, label=label)
    axis.set_title(str(year))
    axis.set_xlabel("H₂-DRI quota / EU+EFTA+UK steel demand [%]")
    axis.set_xticks(np.array(shares) * 100)
    axis.axhline(0, color="#555555", linewidth=0.7)
    axis.grid(axis="both", alpha=0.3, linestyle="--")
    axis.set_axisbelow(True)


def plot_support_frontiers(
    data: pd.DataFrame, output: Path, years: tuple[int, ...], shares: tuple[float, ...]
) -> list[Path]:
    outputs = []
    for slug, column, title, ylabel, scale in (
        (
            "average",
            "average_investment_support_usd_per_t_steel_equivalent",
            "Average investment-support frontier",
            "Indicative support [USD/t steel-equivalent]",
            1,
        ),
        (
            "marginal",
            "interval_marginal_support_usd_per_t_steel_equivalent",
            "Marginal investment support between quota points",
            "Incremental support [USD/t steel-equivalent]",
            1,
        ),
        (
            "annual",
            "annualized_investment_support_usd",
            "Annualised investment support for the quota portfolio",
            "Indicative support [USD billion/year]",
            1e9,
        ),
    ):
        fig, axes = plt.subplots(1, len(years), figsize=(7 * len(years), 5.5), squeeze=False, sharey=True)
        fig.suptitle(title + " — H₂-DRI ironmaking only", fontsize=15)
        for axis, year in zip(axes.flat, years):
            _draw_lines(axis, data, column, year, shares, scale=scale)
        axes[0, 0].set_ylabel(ylabel)
        axes[0, 0].legend(frameon=False)
        footer = "Static baseline-site merit order; fractional final project. NPV-gap estimate, not total system cost or delivered-steel subsidy."
        if slug == "marginal":
            footer += "\nEach point is the average incremental cost from the preceding quota (first: 0–2%)."
        fig.text(0.5, 0.015, footer, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.09, 1, 0.94))
        path = output / f"green_{slug}_investment_support_frontiers.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        outputs.append(path)
    return outputs


def plot_realised_costs(data: pd.DataFrame, output: Path, years: tuple[int, ...], shares: tuple[float, ...]) -> Path:
    fig, axes = plt.subplots(2, len(years), figsize=(7 * len(years), 9), squeeze=False, sharey="row")
    fig.suptitle("Realised green quota-run cost premiums — portfolio diagnostics", fontsize=15)
    valid = data[data["run_valid"]]
    for row, (column, label) in enumerate(
        (
            (
                "h2_dri_cost_premium_vs_vanilla_iron_market_usd_per_t_iron",
                "H₂-DRI cost − vanilla iron market price\n[USD/t iron]",
            ),
            (
                "receiving_eaf_cost_premium_vs_vanilla_eu_steel_cost_usd_per_t_steel",
                "Receiving-EAF cost − vanilla EU steel cost\n[USD/t steel]",
            ),
        )
    ):
        for axis, year in zip(axes[row], years):
            _draw_lines(axis, valid, column, year, shares)
        axes[row, 0].set_ylabel(label)
    axes[0, 0].legend(frameon=False)
    fig.text(
        0.5,
        0.015,
        "Observed portfolio averages: different receiving EAFs, mixed charges and utilisation.\nNot marginal route costs, full delivered levelised costs, or required subsidies. No monotonic smoothing.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.96))
    path = output / "green_realised_cost_premium_frontiers.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def run_analysis(
    root: Path,
    output: Path | None = None,
    years: tuple[int, ...] = (2050, 2060),
    shares: tuple[float, ...] = DEFAULT_SHARES,
) -> list[Path]:
    root = root.resolve()
    output = (output or root / "analysis/green_frontiers").resolve()
    output.mkdir(parents=True, exist_ok=True)
    actual = load_realised_runs(root, years, shares)
    valid = actual[actual["run_valid"]]
    for year in years:
        observations = valid[valid["year"].eq(year)]
        if len(observations) != len(shares) * 2 or not np.allclose(
            observations["eu_steel_demand_t"], observations["eu_steel_demand_t"].iloc[0]
        ):
            raise ValueError(f"Missing runs or inconsistent quota-run demand for {year}")
    demand = valid.groupby("year", as_index=False)["eu_steel_demand_t"].first()
    merits = {
        scope: pd.read_csv(root / folder / "analysis/ex_post_h2_dri_merit_curve.csv")
        for folder, scope in (("EU", "eu"), ("global", "global"))
    }
    frontier = build_investment_frontiers(merits, demand, shares)
    frontier_path, actual_path = (
        output / "green_investment_support_frontiers.csv",
        output / "green_realised_cost_frontiers.csv",
    )
    frontier.to_csv(frontier_path, index=False)
    actual.to_csv(actual_path, index=False)
    paths = [
        frontier_path,
        actual_path,
        *plot_support_frontiers(frontier, output, years, shares),
        plot_realised_costs(actual, output, years, shares),
    ]
    methodology = output / "methodology.txt"
    methodology.write_text(
        "GREEN-ONLY H2-DRI FRONTIERS\n\n"
        "Scope: green means hydrogen-locked DRI in these runs, not an independently audited lifecycle emissions threshold. Global sourcing includes EU sites; downstream steelmaking remains European.\n"
        "Investment curves integrate the saved baseline ex-post H2-DRI opportunities, ranked by annualised NPV gap per expected steel-equivalent tonne. Site-specific capital recovery factors are already recorded in ex_post_h2_dri_merit_curve.csv. A fractional last project gives a continuous-portfolio relaxation.\n"
        "For each quota, target = quota x observed EU+EFTA+UK steel demand in that year. The same quota-run demand is used for both scopes; the original merit-order demand field is not used because it differs from the quota-run demand.\n"
        "Average support = annualised investment NPV gap / target steel-equivalent output. Marginal support = change in annualised gap / change in target output between adjacent requested points, starting at zero output/support. Annual support is the same gap in USD billion/year. Short portfolios are left unavailable; no extrapolation.\n"
        "These are ironmaking investment-support ESTIMATES under baseline assumptions, not observed fiscal payments, a complete iron-plus-steel support requirement, or incremental annualised system costs. They omit proof of EU delivery and complete downstream/transport investment gaps. The frontier reselects greenfield sites separately for 2050/2060; it is not the observed vintage portfolio of the dynamic quota runs.\n"
        "Realised curves use ORIGINAL quota summaries. Iron cost is compared with the existing vanilla iron market reference; receiving-EAF cost with the vanilla EU steel-production-cost reference. Source: analysis/vanilla_price_reference.csv. These baselines come from the previously selected vanilla simulation, not a freshly matched counterfactual.\n"
        "Receiving-EAF costs cover whole plants receiving any H2-DRI and include mixed metallic charges; they are not costs isolated to H2-derived steel. Iron production cost excludes full delivery-to-EU costs. Do not add iron cost to EAF cost: metallic purchases are already included downstream. Annual cost snapshots are not lifetime levelised costs. Negative/nonmonotonic cost premiums are retained.\n"
        "No full-system-cost frontier is claimed: the saved outputs do not provide a consistent incremental annualised resource-cost account, and multiplying both iron and steel total production costs would double-count intermediates.\n"
        "CSV delivery checks report H2-DRI delivered / configured iron-per-steel / observed EU steel demand, alongside the nominal quota. Steel-equivalent is a scenario conversion, not verified final primary-steel consumption.\n",
        encoding="utf-8",
    )
    paths.append(methodology)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--years", type=int, nargs="+", default=[2050, 2060])
    parser.add_argument("--shares", type=float, nargs="+", default=list(DEFAULT_SHARES))
    args = parser.parse_args(argv)
    paths = run_analysis(args.results_root, args.output_dir, tuple(args.years), tuple(sorted(set(args.shares))))
    print(f"Created {len(paths)} files in {paths[0].parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
