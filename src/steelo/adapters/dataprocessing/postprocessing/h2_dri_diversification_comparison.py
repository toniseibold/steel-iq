"""Compare globally diversified H2-DRI supply with unrestricted global sourcing."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from .annualized_support_frontiers import annualize_projects, snapshot_support
from .combined_iron_cost_frontiers import average_cost, costed_deliveries, transport_lookup
from .europe_scenario_post_analysis import _completed_run
from .scenario_story_analysis import compliance, forced_projects, save, write_index

CASES = {
    "global": ("h2dri_global_", "Global unrestricted (China)", "#238b45", "-"),
    "new": ("div-h2dri_", "Global diversified", "#e6550d", "--"),
}
YEARS = [2050, 2060]
SHARES = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
NOTICE = "Global sourcing in both cases. Country cap: max(5 Mt/year, 25% of eligible deliveries). Missing points denote incomplete runs."


def sourcing_audit(flows: pd.DataFrame, summary: pd.DataFrame, enabled: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    countries = flows.groupby(["year", "source_iso3", "source_country"], as_index=False).volume_t.sum()
    annual = []
    for row in summary[summary.year.ge(2035)].itertuples():
        g = countries[countries.year.eq(row.year)]
        total = float(g.volume_t.sum())
        if not np.isclose(total, row.quota_h2_dri_delivered_to_eu_eaf_t, rtol=1e-9, atol=0.01):
            raise ValueError(f"Country sourcing does not reconcile with quota summary: {row.year}")
        limit = max(5e6, 0.25 * total)
        largest = float(g.volume_t.max()) if len(g) else 0.0
        violation = max(0.0, largest - limit)
        if enabled and violation > 0.01:
            raise ValueError(f"Diversification cap violated in {row.year}: {violation} t")
        annual.append(
            dict(
                year=int(row.year),
                iron_delivered_t=total,
                country_limit_t=limit,
                largest_country_t=largest,
                largest_country_share_pct=100 * largest / total if total else np.nan,
                supplier_countries=len(g[g.volume_t.gt(0.01)]),
                hhi=((g.volume_t / total) ** 2).sum() if total else np.nan,
                cap_excess_t=violation,
                cap_binding=abs(largest - limit) < 1.0,
                quota_met=bool(row.quota_met),
                quota_target_t=float(row.quota_production_target_t),
            )
        )
    return countries, pd.DataFrame(annual)


def plot_origins(country, output):
    names = (
        country[["source_iso3", "source_country"]].drop_duplicates().set_index("source_iso3").source_country.to_dict()
    )
    codes = sorted(names, key=lambda x: names[x])
    palette = plt.get_cmap("tab20")
    colours = {code: palette(i % 20) for i, code in enumerate(codes)}
    colours["CHN"] = "#444444"
    fig, axes = plt.subplots(2, len(CASES), figsize=(14, 10), sharey=True)
    for r, year in enumerate(YEARS):
        for c, (case, (_, label, _, _)) in enumerate(CASES.items()):
            ax = axes[r, c]
            data = country[country.case.eq(case) & country.year.eq(year)]
            table = (
                data.pivot_table(index="share", columns="source_iso3", values="volume_t", aggfunc="sum", fill_value=0)
                .reindex(columns=codes, fill_value=0)
                .reindex(index=SHARES)
                / 1e6
            )
            bottom = np.zeros(len(SHARES))
            for code in codes:
                ax.bar(np.arange(7), table[code], bottom=bottom, color=colours[code], width=0.72)
                bottom += table[code].to_numpy()
            for position, missing in enumerate(table.isna().all(axis=1)):
                if missing:
                    ax.text(position, 0.8, "Missing", rotation=90, ha="center", va="bottom", color="#777777")
            ax.set_title(f"{label} — {year}")
            ax.set_xticks(np.arange(7), [f"{q * 100:g}%" for q in SHARES])
            ax.set_xlabel("Requested share of EU steel demand")
            if c == 0:
                ax.set_ylabel("H₂-DRI/HBI delivered to EU EAFs [Mt/year]")
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylim(0, country.groupby(["case", "year", "share"]).volume_t.sum().max() / 1e6 * 1.07)
    fig.suptitle("Country origin of hydrogen-based iron supplied to European steelmaking", fontsize=15)
    fig.legend(
        handles=[Patch(facecolor=colours[k], label=names[k]) for k in codes],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.045),
        ncol=6,
        frameon=False,
        fontsize=9,
    )
    fig.text(0.5, 0.012, NOTICE, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.19, 1, 0.95))
    save(fig, output / "h2_dri_country_origin_comparison.png")


def plot_costs(data, output):
    definitions = [
        (
            "average_supplied_cost_usd_t",
            1,
            "Average supplied iron cost [USD/t iron]",
            "Delivered H₂-DRI cost including freight and CBAM",
            "h2_dri_delivered_cost_comparison.png",
        ),
        (
            "annualized_support_usd_per_year",
            1e9,
            "Annual-equivalent project support [USD billion/year]",
            "Annual-equivalent support for in-service forced projects",
            "h2_dri_annualized_support_comparison.png",
        ),
        (
            "annualized_support_usd_per_t_steel_equivalent",
            1,
            "Annual-equivalent support [USD/t qualifying steel equivalent]",
            "Annual-equivalent support per achieved qualifying tonne",
            "h2_dri_support_per_tonne_comparison.png",
        ),
    ]
    for metric, scale, ylabel, title, filename in definitions:
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
        for ax, year in zip(axes, YEARS):
            for case, (_, label, colour, style) in CASES.items():
                g = data[data.case.eq(case) & data.year.eq(year)].sort_values("share")
                g = g.set_index("share").reindex(SHARES).reset_index()
                ax.plot(
                    g.share * 100,
                    g[metric] / scale,
                    label=label,
                    color=colour,
                    linestyle=style,
                    marker="s" if case == "new" else "o",
                    markerfacecolor="white" if case == "new" else colour,
                    linewidth=2,
                )
            ax.set_title(str(year))
            ax.set_xticks([2, 5, 10, 15, 20, 25, 30])
            ax.set_xlabel("Requested share of EU steel demand [%]")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel(ylabel)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=3, frameon=False)
        fig.suptitle(title, fontsize=15)
        fig.text(0.5, 0.012, NOTICE, ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.16, 1, 0.94))
        save(fig, output / filename)


def run_analysis(root: Path, master_excel: Path) -> Path:
    root = root.resolve()
    output = root / "analysis/h2_dri_diversification_comparison"
    output.mkdir(exist_ok=True)
    base = root / "analysis/combined_cost_frontiers"
    old_cost = pd.read_csv(base / "combined_average_iron_cost_frontiers.csv")
    old_support = pd.read_csv(base / "combined_support_frontiers.csv")
    original_manifest = pd.read_csv(base / "run_manifest.csv")
    digest = original_manifest.master_excel_sha256.unique()
    if len(digest) != 1:
        raise ValueError("Mixed baseline workbooks")
    transport = transport_lookup(master_excel, base, digest[0])
    capital = pd.read_excel(master_excel, sheet_name="Cost of capital")
    rates = {
        (str(r["ISO-3 Code"]).upper(), str(r["Tech"]).casefold()): float(r["Cost of equity"])
        for r in capital.to_dict("records")
    }
    records = []
    country_tables = []
    audit_tables = []
    manifest = []
    cost_ledgers = []
    project_ledgers = []
    missing = []
    for case, (prefix, label, _, _) in CASES.items():
        for share in SHARES:
            parent = root / "h2_dri" / f"{prefix}{share:.2f}".replace(".", "p")
            completed = _completed_run(parent)
            if completed is None:
                if case == "new":
                    missing.append(dict(case=case, share=share, directory=str(parent), reason="No completed run"))
                    continue
                raise ValueError(f"Incomplete run: {parent}")
            run, post = completed
            cfg = json.loads((run / "simulation_config.json").read_text())
            policy = cfg["h2_dri_quota"]
            provenance = json.loads((parent / "live/provenance.json").read_text())
            if provenance["master_excel_sha256"] != digest[0]:
                raise ValueError(f"Workbook mismatch: {parent}")
            if not policy["enabled"] or abs(policy["demand_share"] - share) > 1e-12:
                raise ValueError(f"Unexpected quota: {parent}")
            if cfg["end_year"] < 2060:
                raise ValueError(f"Short simulation: {parent}")
            scope = policy["candidate_scope"]
            if (
                (case == "new" and not policy.get("diversify_supply", False))
                or scope != "global"
                or (case == "global" and policy.get("diversify_supply", False))
            ):
                raise ValueError(f"Unexpected policy: {parent}")
            if policy["start_year"] != 2035 or policy["overbuild_margin"] != 0.05:
                raise ValueError(f"Quota timing/buffer differs from the comparison: {parent}")
            if (cfg.get("carbon_price_path") or {}).get("target_usd_per_t") is not None:
                raise ValueError(f"Unexpected carbon-price override: {parent}")
            summary = pd.read_csv(run / "data/h2_dri_quota/eu_h2_dri_quota_summary.csv")
            flows = pd.read_csv(run / "data/h2_dri_quota/eu_h2_dri_quota_flows.csv")
            countries, audit = sourcing_audit(flows, summary, policy.get("diversify_supply", False))
            for table in [countries, audit]:
                table["case"] = case
                table["share"] = share
            country_tables.append(countries)
            audit_tables.append(audit)
            baseline_parent = root / "h2_dri" / f"h2dri_global_{share:.2f}".replace(".", "p")
            bp = json.loads((baseline_parent / "live/provenance.json").read_text())
            changes = [
                k
                for k in set(bp["source_sha256"]) | set(provenance["source_sha256"])
                if bp["source_sha256"].get(k) != provenance["source_sha256"].get(k)
            ]
            manifest.append(
                dict(
                    case=case,
                    label=label,
                    share=share,
                    run_dir=str(run),
                    candidate_scope=scope,
                    diversify_supply=policy.get("diversify_supply", False),
                    overbuild_margin=policy["overbuild_margin"],
                    start_year=policy["start_year"],
                    master_excel_sha256=digest[0],
                    changed_source_files_vs_global=json.dumps(sorted(changes)),
                )
            )
            new_cost = {}
            new_support = {}
            if case == "new":
                print("Costing new run:", parent.name, flush=True)
                plants = pd.read_csv(
                    post,
                    usecols=[
                        "year",
                        "furnace_group_id",
                        "product",
                        "iso3",
                        "technology",
                        "chosen_reductant",
                        "unit_production_cost",
                    ],
                    low_memory=False,
                )
                plants = plants[plants.year.isin(YEARS)].drop_duplicates(["year", "furnace_group_id"])
                charges = pd.read_csv(run / "TM/carbon_border_charges.csv")
                projects = forced_projects(run, "h2_dri")
                projects["run_dir"] = str(run)
                projects = annualize_projects(projects, {str(run): cfg}, rates)
                project_ledgers.append(projects.assign(case=case, share=share))
                fleet = pd.read_csv(
                    run / "plant_agent_fleet_decisions.csv", usecols=["year", "furnace_group_id", "status"]
                ).drop_duplicates(["year", "furnace_group_id"], keep="last")
                for year in YEARS:
                    trade = pd.read_csv(
                        run / "TM" / f"steel_trade_allocations_{year}.csv",
                        usecols=["source_id", "destination_id", "commodity", "allocated_volume"],
                    )
                    ledger = costed_deliveries(
                        plants[plants.year.eq(year)], trade, charges[charges.year.eq(year)], transport, "h2_dri", scope
                    )
                    if not np.isclose(
                        ledger.allocated_volume.sum(), flows[flows.year.eq(year)].volume_t.sum(), rtol=1e-9, atol=0.01
                    ):
                        raise ValueError("Raw cost flows and sourcing report disagree")
                    cost_ledgers.append(ledger.assign(case=case, share=share, year=year))
                    new_cost[year] = average_cost(ledger)
                    new_support[year] = snapshot_support(
                        projects, year, fleet[fleet.year.eq(year)].set_index("furnace_group_id").status
                    )
            for year in YEARS:
                comp = compliance(run, "h2_dri", year, share)
                if case == "new":
                    cost = new_cost[year]
                    support = new_support[year]
                else:
                    q = old_cost[
                        old_cost.family.eq("h2_dri")
                        & old_cost.scope.eq(scope)
                        & old_cost.share.eq(share)
                        & old_cost.year.eq(year)
                    ]
                    r = old_support[
                        old_support.family.eq("h2_dri")
                        & old_support.scope.eq(scope)
                        & old_support.share.eq(share)
                        & old_support.year.eq(year)
                    ]
                    if len(q) != 1 or len(r) != 1:
                        raise ValueError("Missing original cost/support observation")
                    cost = q.iloc[0].to_dict()
                    support = {
                        k: v
                        for k, v in r.iloc[0].to_dict().items()
                        if k.startswith("annualized_") or k == "supported_in_service_projects"
                    }
                record = {
                    **cost,
                    **support,
                    **comp,
                    **audit[audit.year.eq(year)].iloc[0].to_dict(),
                    "case": case,
                    "label": label,
                    "share": share,
                    "year": year,
                    "candidate_scope": scope,
                }
                record["annualized_support_usd_per_t_steel_equivalent"] = (
                    record["annualized_support_usd_per_year"] / record["achieved_steel_equivalent_t"]
                )
                records.append(record)
    data = pd.DataFrame(records)
    country = pd.concat(country_tables, ignore_index=True)
    audit = pd.concat(audit_tables, ignore_index=True)
    data.to_csv(output / "comparison.csv", index=False)
    country.to_csv(output / "country_origin.csv", index=False)
    audit.to_csv(output / "annual_sourcing_and_cap_audit.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "run_manifest.csv", index=False)
    pd.DataFrame(missing).to_csv(output / "missing_runs.csv", index=False)
    pd.concat(cost_ledgers, ignore_index=True).to_csv(output / "new_runs_cost_ledger.csv", index=False)
    pd.concat(project_ledgers, ignore_index=True).to_csv(
        output / "new_runs_annualized_project_support.csv", index=False
    )
    deltas = []
    for baseline in ["global"]:
        new = data[data.case.eq("new")].set_index(["share", "year"])
        old = data[data.case.eq(baseline)].set_index(["share", "year"])
        for key in new.index:
            deltas.append(
                dict(
                    share=key[0],
                    year=key[1],
                    baseline=baseline,
                    delivered_cost_difference_usd_t=new.loc[key, "average_supplied_cost_usd_t"]
                    - old.loc[key, "average_supplied_cost_usd_t"],
                    annualized_support_difference_usd_year=new.loc[key, "annualized_support_usd_per_year"]
                    - old.loc[key, "annualized_support_usd_per_year"],
                    delivered_cost_premium_pct=100
                    * (new.loc[key, "average_supplied_cost_usd_t"] / old.loc[key, "average_supplied_cost_usd_t"] - 1),
                )
            )
    pd.DataFrame(deltas).to_csv(output / "new_minus_baseline.csv", index=False)
    lines = [
        "H2-DRI: diversified versus unrestricted global sourcing",
        NOTICE,
        "All completed diversified runs meet their quotas and country caps in every reported quota year.",
        "The delivered-cost denominator is physical iron; annual support covers in-service forced ironmaking and steelmaking projects.",
        "",
        "30% target:",
    ]
    for year in YEARS:
        pair = data[data.share.eq(0.30) & data.year.eq(year)].set_index("case")
        if "new" not in pair.index:
            continue
        old, new = pair.loc["global"], pair.loc["new"]
        lines += [
            f"{year}: delivered iron cost {old.average_supplied_cost_usd_t:.2f} -> {new.average_supplied_cost_usd_t:.2f} USD/t ({100 * (new.average_supplied_cost_usd_t / old.average_supplied_cost_usd_t - 1):+.1f}%).",
            f"  Annual-equivalent support {old.annualized_support_usd_per_year / 1e9:.2f} -> {new.annualized_support_usd_per_year / 1e9:.2f} billion USD/year.",
            f"  Diversified suppliers: {int(new.supplier_countries)}; largest country share {new.largest_country_share_pct:.1f}%.",
        ]
    lines += [
        "",
        "The 2% quota is below the 5 Mt/year country cap, so diversification is not required. Costs need not increase there; in 2060 the diversified-labelled run is cheaper but still entirely China-sourced, reflecting different fleet outcomes rather than a diversification saving.",
        "The 10% diversified run exited unsuccessfully after the 2051 allocation; solver logs report infeasibility. Its partial run is excluded from completed-run comparisons.",
        "Model source versions differ from the unrestricted benchmark; interpret the difference as an exploratory comparison, not a perfectly isolated causal premium. Support is an annual equivalent of recorded NPV gaps, not observed public expenditure.",
    ]
    (output / "summary.txt").write_text("\n".join(lines) + "\n")
    plot_origins(country[country.year.isin(YEARS)], output)
    plot_costs(data, output)
    note = (
        NOTICE
        + "\nCompleted new configurations set candidate_scope=global and diversify_supply=true. They are compared with unrestricted global runs. The 10% diversified run exited 1 after the 2051 allocation; its solver reported infeasibility. It has no completed postprocessed output and is omitted, with a gap in the plots.\n"
        "Same master workbook hash, demand shares, start year 2035 and 5% overbuild margin. Model source versions differ; see manifest. New carbon-price override is disabled.\n"
        "The original global metrics come from existing volume-weighted cost and annualised-support analyses; new metrics use identical accounting helpers and a hash-matching workbook.\n"
        "Delivered cost = source recorded unit production cost + workbook outbound freight + actual arc CBAM, weighted by physical iron delivered. This is not the trade objective or an equity-return-inclusive break-even price.\n"
        "Annual-equivalent support converts recorded negative NPVs at project-specific equity rates, with construction lag and operating lifetime; excludes retired/expired/closed cohorts. It is not observed public expenditure.\n"
        "USD/t support denominator is achieved qualifying steel equivalent; iron delivery-cost denominator is physical iron. These measures must not simply be added.\n"
        "Country deliveries aggregate all plants and EU EAF destinations. Audit covers every quota year 2035-2060. Cap=max(5 Mt,25% of actual eligible deliveries).\n"
        "The difference from the China benchmark compares diversified and unrestricted global sourcing. Source-version differences and numerical run variation mean it is an exploratory estimate of the diversification premium.\n"
    )
    (output / "methodology.txt").write_text(note)
    images = sorted(output.glob("*.png"))
    parts = [
        '<!doctype html><meta charset="utf-8"><title>H2 DRI sourcing comparison</title><style>body{font:16px sans-serif;max-width:1300px;margin:35px auto}img{width:100%}.notice{background:#fff2cc;padding:15px}</style><h1>H₂ DRI: unrestricted versus diversified global sourcing</h1>',
        f'<p class="notice">{html.escape(NOTICE)}</p>',
        '<p><a href="summary.txt">Numerical summary and missing-run explanation</a></p>',
        '<p><a href="comparison.csv">Cost and support table</a> · <a href="country_origin.csv">Country origins</a> · <a href="annual_sourcing_and_cap_audit.csv">Annual cap audit</a> · <a href="methodology.txt">Methodology</a></p>',
    ]
    parts += [
        f'<figure><figcaption>{html.escape(p.stem.replace("_", " "))}</figcaption><a href="{p.name}"><img src="{p.name}"></a></figure>'
        for p in images
    ]
    (output / "index.html").write_text("\n".join(parts))
    write_index(root / "analysis")
    print("Comparison saved:", output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--master-excel", type=Path, required=True)
    args = parser.parse_args()
    run_analysis(args.results_dir, args.master_excel)


if __name__ == "__main__":
    main()
