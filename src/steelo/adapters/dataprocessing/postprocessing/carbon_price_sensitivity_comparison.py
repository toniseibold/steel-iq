"""Compare effective carbon-price sensitivities with matched standard scenarios."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd

from . import europe_scenario_post_analysis as europe
from .scenario_emissions_matrices import DIRECT, INDIRECT, annual_metrics, direct_only_summary
from .scenario_story_analysis import save

INDICES = [1, 3, 5, 7, 9, 11, 13, 15]
GRID = ((13, 15), (5, 7), (9, 11), (1, 3))
SNAPSHOTS = [2030, 2040, 2050, 2060]
COLORS = {"400": "#3182bd", "600": "#e6550d"}
NOTICE = "Both sensitivity folders contain 600 USD/tCO₂ runs; no 200 USD/tCO₂ experiment is present. Standard counterparts retain CBAM."


def effective_target(run: Path) -> float:
    cfg = json.loads((run / "simulation_config.json").read_text())
    path = cfg.get("carbon_price_path") or {}
    target = path.get("target_usd_per_t")
    if target is None:
        raise ValueError(f"Sensitivity has no active carbon-price override: {run}")
    actual = pd.read_csv(run / "data/carbon_price_override.csv")
    endpoint = actual[actual.year.ge(path["target_year"])]
    if endpoint.empty or not np.allclose(endpoint.carbon_price_usd_per_t, target):
        raise ValueError(f"Effective carbon-price ledger disagrees with configuration: {run}")
    return float(target)


def extract(run, post, index, case, cache, cfg):
    cache.mkdir(parents=True, exist_ok=True)
    inputs = [post] + [run / "TM" / f"steel_trade_allocations_{y}.csv" for y in SNAPSHOTS]
    stamp = dict(schema=1, files=[dict(path=str(p), size=p.stat().st_size, mtime=p.stat().st_mtime_ns) for p in inputs])
    names = ["production", "emissions", "intensity", "trade", "supply", "world_iron"]
    marker = cache / "cache.json"
    if (
        marker.exists()
        and json.loads(marker.read_text()) == stamp
        and all((cache / f"{n}.csv").exists() for n in names)
    ):
        return {n: pd.read_csv(cache / f"{n}.csv", dtype={"case": str}) for n in names}
    print("Extracting", case, europe.SCENARIO_TITLES[index], flush=True)
    cols = [
        "year",
        "region",
        "iso3",
        "furnace_group_id",
        "technology",
        "chosen_reductant",
        "product",
        "production",
        "capacity",
        "status",
        "feedstock",
        "demand",
        DIRECT,
        INDIRECT,
    ]
    raw = pd.read_csv(post, usecols=cols, low_memory=False)
    meta = raw.drop_duplicates(["year", "furnace_group_id"])
    if meta.loc[meta.production.gt(0), [DIRECT, INDIRECT]].isna().any().any():
        raise ValueError("Missing emissions")
    eu = meta[meta.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
    origin = europe._steel_origin(raw)
    origin_eu = origin[origin.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
    prod = origin_eu.groupby("year")[["steel_primary_mt", "steel_secondary_mt"]].sum()
    prod["steel_production_mt"] = prod.steel_primary_mt + prod.steel_secondary_mt
    iron = europe._iron_steel_equivalent_by_year(
        raw[raw.iso3.isin(europe.EUROPE_ANALYSIS_ISO3) & raw["product"].eq("iron")]
    ).set_index("year")
    prod["iron_production_mt"] = iron.iron_production_t / 1e6
    prod["iron_steel_equivalent_mt"] = iron.iron_steel_equivalent_t / 1e6
    active = eu[eu.status.str.casefold().isin([x.casefold() for x in cfg["active_statuses"]])]
    for product in ["iron", "steel"]:
        prod[f"{product}_capacity_mt"] = active[active["product"].eq(product)].groupby("year").capacity.sum() / 1e6
    prod = prod.fillna(0).reset_index()
    totals = []
    for scope, units in [("Global", meta), ("EU+EFTA+UK", eu)]:
        produced = units[units["product"].isin(["iron", "steel"]) & units.production.gt(0)]
        g = produced.groupby("year")[DIRECT].sum().rename("direct_emissions_tco2e").reset_index()
        g["scope"] = scope
        g["direct_emissions_mtco2e"] = g.direct_emissions_tco2e / 1e6
        totals.append(g)
    trade_tables = []
    intensities = []
    demands = []
    for year in SNAPSHOTS:
        trade = pd.read_csv(run / "TM" / f"steel_trade_allocations_{year}.csv")
        for record in annual_metrics(meta[meta.year.eq(year)], trade):
            intensities.append(dict(year=year, **record))
        final = trade[trade.commodity.eq("steel") & trade.destination_type.eq("DemandCenter")].copy()
        final["iso3"] = final.destination_location.map(europe._trade_location_iso3)
        demand = (
            final[final.iso3.isin(europe.EUROPE_ANALYSIS_ISO3)]
            .drop_duplicates("destination_id")
            .demand_at_destination.sum()
        )
        demands.append(dict(year=year, steel_demand_mt=demand / 1e6))
        useful = trade.commodity.isin(europe.METALLIC_INPUTS | {"steel"})
        t = trade[useful].copy()
        t["from_iso"] = t.source_location.map(europe._trade_location_iso3)
        t["to_iso"] = t.destination_location.map(europe._trade_location_iso3)
        inside = t.from_iso.isin(europe.EUROPE_ANALYSIS_ISO3)
        dest = t.to_iso.isin(europe.EUROPE_ANALYSIS_ISO3)
        t = t[inside ^ dest].copy()
        t["imports_t"] = t.allocated_volume.where(dest.loc[t.index], 0.0)
        t["exports_t"] = t.allocated_volume.where(inside.loc[t.index], 0.0)
        # Split allocated_volume first, then recompute import/export quantities.
        t = europe._split_steel_trade(t, origin, year)
        t["imports_t"] = t.allocated_volume.where(t.to_iso.isin(europe.EUROPE_ANALYSIS_ISO3), 0.0)
        t["exports_t"] = t.allocated_volume.where(t.from_iso.isin(europe.EUROPE_ANALYSIS_ISO3), 0.0)
        t = t.groupby(["commodity", "steel_origin"], as_index=False)[["imports_t", "exports_t"]].sum()
        t["net_imports_t"] = t.imports_t - t.exports_t
        t["year"] = year
        trade_tables.append(t)
    trades = pd.concat(trade_tables, ignore_index=True)
    supply = europe.calculate_primary_iron_self_sufficiency(
        prod.assign(scenario_index=index, scenario_title=europe.SCENARIO_TITLES[index]), pd.DataFrame(demands)
    )
    supply = europe.add_primary_steel_demand_coverage(
        supply,
        prod.assign(scenario_index=index, scenario_title=europe.SCENARIO_TITLES[index]),
        trades.assign(scenario_index=index),
    )
    world = meta[meta["product"].eq("iron") & meta.production.gt(0)].copy()
    world["technology_route"] = world.technology + " / " + world.chosen_reductant.fillna("")
    world = world.groupby(["year", "technology_route"], as_index=False).production.sum()
    world["production_mt"] = world.production / 1e6
    tables = dict(
        production=prod,
        emissions=pd.concat(totals, ignore_index=True),
        intensity=direct_only_summary(pd.DataFrame(intensities), 100000),
        trade=trades,
        supply=supply,
        world_iron=world,
    )
    for name, table in tables.items():
        table["scenario_index"] = index
        table["scenario_title"] = europe.SCENARIO_TITLES[index]
        table["case"] = case
        table["x"] = europe.X_LABELS[index % 4]
        table["y"] = europe.Y_LABELS[index // 4]
        table.to_csv(cache / f"{name}.csv", index=False)
    marker.write_text(json.dumps(stamp, indent=2))
    return tables


def matrix_changes(data, output, target="600"):
    metrics = {
        "iron_production_mt": "Ironmaking",
        "steel_primary_mt": "Primary steel",
        "steel_secondary_mt": "Secondary steel",
    }
    x = data[data.case.eq(target)].merge(
        data[data.case.eq("400")], on=["scenario_index", "year"], suffixes=("_target", "_400"), validate="one_to_one"
    )
    fig, axes = plt.subplots(3, 3, figsize=(13, 12), constrained_layout=True)
    for col, (metric, label) in enumerate(metrics.items()):
        x[metric] = x[metric + "_target"] - x[metric + "_400"]
        limit = max(float(x[x.year.isin([2040, 2050, 2060])][metric].abs().max()), 0.1)
        for row, year in enumerate([2040, 2050, 2060]):
            ax = axes[row, col]
            a = x[x.year.eq(year)].set_index("scenario_index").reindex(INDICES)
            values = np.array([[a.loc[i, metric] for i in line] for line in GRID])
            im = ax.imshow(values, cmap="RdBu", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
            ax.set_xticks([0, 1], ["EU C", "EU C+S"])
            ax.set_yticks(range(4), ["ROW C+S", "ROW C", "ROW S", "ROW none"])
            ax.set_title(f"{label} — {year}")
            for r in range(4):
                for c in range(2):
                    value = values[r, c]
                    ax.text(
                        c, r, f"{value:+.1f}" if np.isfinite(value) else "Missing", ha="center", va="center", fontsize=9
                    )
            fig.colorbar(im, ax=ax, label="Change [Mt/year]", fraction=0.046, pad=0.04)
    fig.suptitle(f"EU+EFTA+UK production: {target} minus standard 400 USD/tCO₂", fontsize=15)
    save(fig, output / f"europe_production_changes_{target}_minus_400.png")


def scenario_lines(data, metric, ylabel, title, filename, output, scope=None, *, cases=("400", "600"), note=None):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), sharex=True)
    # Green futures above asymmetric futures; same order of subsidy combinations.
    for ax, index in zip(axes.flat, [5, 7, 13, 15, 1, 3, 9, 11]):
        for case in cases:
            g = data[data.case.eq(case) & data.scenario_index.eq(index)]
            if scope is not None:
                g = g[g.scope.eq(scope)]
            g = g.sort_values("year")
            ax.plot(
                g.year,
                g[metric],
                label=f"{case} USD/tCO₂",
                color="#238b45" if case == "200" else COLORS[case],
                linewidth=1.8,
                marker="o" if len(g) <= 4 else None,
                markersize=3,
            )
        repeat = data[data.case.eq("600_folder200") & data.scenario_index.eq(index)]
        canonical = data[data.case.eq("600") & data.scenario_index.eq(index)]
        if scope is not None:
            repeat = repeat[repeat.scope.eq(scope)]
            canonical = canonical[canonical.scope.eq(scope)]
        if not repeat.empty:
            paired = (
                canonical[["year", metric]]
                .merge(repeat[["year", metric]], on="year", suffixes=("_a", "_b"), validate="one_to_one")
                .sort_values("year")
            )
            ax.fill_between(
                paired.year,
                paired[[metric + "_a", metric + "_b"]].min(axis=1),
                paired[[metric + "_a", metric + "_b"]].max(axis=1),
                color=COLORS["600"],
                alpha=0.18,
                label="600: range of two batches",
            )
        ax.set_title(europe.SCENARIO_TITLES[index])
        ax.set_xlabel("Year")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.set_xlim(2025, 2060)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3, frameon=False)
    fig.suptitle(title, fontsize=15)
    fig.text(
        0.5,
        0.008,
        note
        or "Green futures: upper row. Asymmetric futures: lower row. Same standard CBAM settings in each pair; no 200 USD runs available.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    save(fig, output / filename)


def trade_comparison(trade, output, *, cases=("400", "600"), note=None):
    """Compare net imports by material, retaining primary/secondary steel attribution."""
    data = trade[trade.case.isin(cases)].copy()
    data["material"] = np.where(data.commodity.eq("steel"), "Steel: " + data.steel_origin, data.commodity)
    data.loc[data.commodity.str.startswith("hbi"), "material"] = "DRI/HBI"
    categories = ["Steel: primary", "Steel: secondary", "scrap", "pig_iron", "DRI/HBI"]
    unknown = set(data.material) - set(categories)
    if unknown:
        raise ValueError(f"Unclassified trade materials: {unknown}")
    colors = ["#666666", "#bdbdbd", "#e7ba52", "#756bb1", "#31a354"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 9), sharex=True)
    for ax, index in zip(axes.flat, [5, 7, 13, 15, 1, 3, 9, 11]):
        width = 0.72 / len(cases)
        for position, case in enumerate(cases):
            offset = (position - (len(cases) - 1) / 2) * width
            group = data[data.scenario_index.eq(index) & data.case.eq(case)]
            if group.empty:
                continue
            values = group.groupby(["year", "material"]).net_imports_t.sum().unstack(fill_value=0)
            values = values.reindex(index=SNAPSHOTS, columns=categories, fill_value=0) / 1e6
            up, down = np.zeros(4), np.zeros(4)
            for category, color in zip(categories, colors):
                v = values[category].to_numpy()
                ax.bar(
                    np.arange(4) + offset,
                    v,
                    width=width * 0.96,
                    bottom=np.where(v >= 0, up, down),
                    color=color,
                    label=category if case == "400" else None,
                    hatch="//" if case == "600" else None,
                    edgecolor="white",
                    linewidth=0.4,
                )
                up += np.maximum(v, 0)
                down += np.minimum(v, 0)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(europe.SCENARIO_TITLES[index])
        ax.set_xticks(range(4), SNAPSHOTS)
        ax.set_ylabel("Net imports [Mt/year]")
        ax.grid(axis="y", alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.045))
    title = ", ".join(cases)
    fig.suptitle(f"EU+EFTA+UK net trade by carbon-price target ({title} USD/tCO₂)", fontsize=15)
    fig.text(
        0.5,
        0.015,
        note
        or "Positive = net imports; negative = net exports. Original CBAM-on counterparts. 600 uses CO2_600USD batch.",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    save(fig, output / "europe_net_trade_comparison.png")


def run_analysis(root: Path):
    root = root.resolve()
    output = root / "analysis/carbon_price_sensitivity_comparison"
    output.mkdir(exist_ok=True)
    manifest = []
    frames = {k: [] for k in ["production", "emissions", "intensity", "trade", "supply", "world_iron"]}
    for case, folder_price in [("400", None), ("600", 600), ("600_folder200", 200)]:
        for index in INDICES:
            parent = (
                root / "std" / f"master_input_{index}"
                if folder_price is None
                else root / f"CO2_{folder_price}USD" / f"input_{index}_{folder_price}"
            )
            completed = europe._completed_run(parent)
            if completed is None:
                raise ValueError(f"Incomplete run: {parent}")
            run, post = completed
            cfg = json.loads((run / "simulation_config.json").read_text())
            actual = 400.0 if folder_price is None else effective_target(run)
            if folder_price is not None and actual != 600:
                raise ValueError("Observed price levels changed; update labels and comparison selection")
            base = next((root / "std" / f"master_input_{index}").glob("sim_*"))
            provenance = json.loads((parent / "live/provenance.json").read_text())
            bp = json.loads((base.parent / "live/provenance.json").read_text())
            if provenance["master_excel_sha256"] != bp["master_excel_sha256"]:
                raise ValueError(f"Input workbook differs from matched baseline: {parent}")
            if (
                cfg["start_year"] != 2025
                or cfg["end_year"] != 2060
                or cfg["primary_steel_policy"]["enabled"]
                or cfg["h2_dri_quota"]["enabled"]
            ):
                raise ValueError("Unexpected simulation settings")
            if folder_price is not None:
                path = cfg["carbon_price_path"]
                if (path["start_usd_per_t"], path["start_year"], path["target_year"]) != (60, 2025, 2050):
                    raise ValueError("Unexpected carbon-price ramp")
            changes = [
                k
                for k in set(bp["source_sha256"]) | set(provenance["source_sha256"])
                if bp["source_sha256"].get(k) != provenance["source_sha256"].get(k)
            ]
            manifest.append(
                dict(
                    case=case,
                    folder_price=folder_price,
                    actual_target=actual,
                    scenario_index=index,
                    scenario_title=europe.SCENARIO_TITLES[index],
                    run_dir=str(run),
                    master_excel_sha256=provenance["master_excel_sha256"],
                    source_changes_vs_standard=json.dumps(sorted(changes)),
                    command=json.dumps(provenance.get("command")),
                )
            )
            tables = extract(run, post, index, case, output / "cache" / f"{case}_{index}", cfg)
            for name, table in tables.items():
                frames[name].append(table)
    tables = {k: pd.concat(v, ignore_index=True) for k, v in frames.items()}
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    pd.DataFrame(manifest).to_csv(output / "run_manifest.csv", index=False)
    production = tables["production"]
    main = production[production.case.isin(["400", "600"])]
    reference = main[main.year.isin([2040, 2050, 2060])]
    for case in ["400", "600"]:
        europe.plot_production_matrices(
            main[main.case.eq(case)],
            [2040, 2050, 2060],
            output / f"europe_production_matrices_{case}USD.png",
            scenario_grid=GRID,
            colour_reference=reference,
        )
    matrix_changes(main, output)
    trade_comparison(tables["trade"], output)
    for metric, label, name in [
        ("iron_production_mt", "Iron production [Mt/year]", "ironmaking"),
        ("steel_primary_mt", "Primary steel production [Mt/year]", "primary_steelmaking"),
        ("steel_secondary_mt", "Secondary steel production [Mt/year]", "secondary_steelmaking"),
        ("iron_capacity_mt", "Installed iron capacity [Mt/year]", "ironmaking_capacity"),
    ]:
        scenario_lines(
            production,
            metric,
            label,
            f"EU+EFTA+UK {name.replace('_', ' ')}: carbon-price sensitivity",
            f"europe_{name}_comparison.png",
            output,
        )
    for scope, key in [("Global", "global"), ("EU+EFTA+UK", "eu")]:
        scenario_lines(
            tables["emissions"],
            "direct_emissions_mtco2e",
            "Direct emissions [MtCO₂e/year]",
            f"{scope}: annual direct iron and steel emissions",
            f"{key}_direct_emissions_comparison.png",
            output,
            scope,
        )
        scenario_lines(
            tables["intensity"],
            "primary_intensity_tco2e_t",
            "Direct emissions [tCO₂e/t primary steel]",
            f"{scope}: direct primary-steel chain intensity",
            f"{key}_primary_steel_direct_intensity_comparison.png",
            output,
            scope,
        )
    for metric, label, name in [
        ("primary_steel_demand_coverage_pct", "Primary steel available / EU demand [%]", "primary_supply"),
        ("primary_iron_self_sufficiency_pct", "Regional iron / EU steel demand [%]", "iron_self_sufficiency"),
    ]:
        scenario_lines(
            tables["supply"],
            metric,
            label,
            f"EU+EFTA+UK: {name.replace('_', ' ')}",
            f"europe_{name}_comparison.png",
            output,
        )
    # Exact snapshot differences, including the mislabelled batch as a diagnostic only.
    differences = []
    for index in INDICES:
        for year in [2050, 2060]:
            for case in ["600", "600_folder200"]:
                a = production[
                    production.scenario_index.eq(index) & production.year.eq(year) & production.case.eq(case)
                ].iloc[0]
                b = production[
                    production.scenario_index.eq(index) & production.year.eq(year) & production.case.eq("400")
                ].iloc[0]
                record = dict(scenario_index=index, scenario_title=europe.SCENARIO_TITLES[index], year=year, case=case)
                for metric in [
                    "iron_production_mt",
                    "steel_primary_mt",
                    "steel_secondary_mt",
                    "steel_production_mt",
                    "iron_capacity_mt",
                ]:
                    record[metric + "_400"] = b[metric]
                    record[metric + "_600"] = a[metric]
                    record[metric + "_difference"] = a[metric] - b[metric]
                for scope, label in [("Global", "global"), ("EU+EFTA+UK", "eu")]:
                    s = tables["emissions"]
                    filters = s.scenario_index.eq(index) & s.year.eq(year) & s.scope.eq(scope)
                    bv = s[filters & s.case.eq("400")].direct_emissions_mtco2e.iloc[0]
                    av = s[filters & s.case.eq(case)].direct_emissions_mtco2e.iloc[0]
                    record[label + "_emissions_400_mt"] = bv
                    record[label + "_emissions_600_mt"] = av
                    record[label + "_emissions_difference_mt"] = av - bv
                differences.append(record)
    pd.DataFrame(differences).to_csv(output / "snapshot_comparison.csv", index=False)
    summary = [
        "Carbon-price sensitivity: first findings",
        NOTICE,
        "",
        "The CO2_600USD folder supplies the main 600 lines and matrices. Orange shading in time-series plots spans both effective-600 batches; it is a two-run range, not a confidence interval. Numerical outcomes differ despite matching recorded workbook and source hashes between those batches. The cause of that variation has not been isolated.",
        "Compared with the original CBAM-on 400 USD runs:",
        "- All four asymmetric cases still have zero European ironmaking and primary steelmaking in 2050 and 2060 in both 600 batches. Increasing the unilateral carbon price does not reverse this result.",
        "- Secondary steelmaking increases in every green case by 2060 in both 600 batches. This is consistent with the stronger relative incentive for scrap-based production, whose modelled direct emissions are low.",
        "- Primary steelmaking and ironmaking responses are mixed across green scenarios: a higher carbon price does not uniformly improve Europe's position relative to other carbon-pricing regions.",
        "- Global direct emissions in asymmetric scenarios do not consistently decline. In green scenarios, reductions are generally clearer in 2050, while the 2060 response depends strongly on the scenario and baseline transition timing.",
        "",
        "European production in 2060 [Mt/year]; 600 range spans the two batches:",
    ]
    delta = pd.DataFrame(differences)
    for index in [5, 7, 13, 15]:
        subset = delta[delta.scenario_index.eq(index) & delta.year.eq(2060)]
        summary.append(europe.SCENARIO_TITLES[index])
        for metric, label in [
            ("iron_production_mt", "Iron"),
            ("steel_primary_mt", "Primary steel"),
            ("steel_secondary_mt", "Secondary steel"),
        ]:
            summary.append(
                f"  {label}: 400 = {subset.iloc[0][metric + '_400']:.2f}; 600 = {subset[metric + '_600'].min():.2f}–{subset[metric + '_600'].max():.2f}"
            )
    summary += [
        "",
        "Interpretation limits: no valid 200 USD comparison is available. Only eight EU-carbon scenarios were rerun. Input workbook hashes match, but model source versions differ from the older standard runs. Treat these comparisons as exploratory rather than a clean, code-identical estimate of the carbon-price effect. Re-run with --carbon-price-target 200 for the lower-price sensitivity; a same-version 400 repeat would help separate price effects from run variation.",
        "EU always means EU27+EFTA+UK; emissions use direct emissions only. See methodology.txt for accounting.",
    ]
    (output / "summary.txt").write_text("\n".join(summary) + "\n")
    note = (
        NOTICE
        + "\nBoth batches use --carbon-price-target 600 in recorded commands and effective ledgers. The 200-labelled batch is retained separately as a diagnostic, never plotted as a 200 USD experiment.\n"
        "Eight matched scenarios with EU carbon pricing: 1,3,5,7,9,11,13,15. All use original standard CBAM-on counterparts, not no-CBAM substitutions from the general overview.\n"
        "Ramp 60 USD/t in 2025 to 600 in 2050, flat thereafter, applied to existing positive country/bloc trajectories. Baseline ramps to 400. Master workbook hashes match each pair; source versions differ as recorded in manifest.\n"
        "EU=EU27+EFTA+UK. Primary/secondary steel attributed by metallic charge, matching standard production matrices. Iron and steel capacities are year-end active nameplate. Annual output includes plants closed after allocation.\n"
        "Emissions are DIRECT ONLY (RS-inspired), preserving negative biogenic-CCS factors. Annual totals follow emitting sites, deduplicated furnace-year, with positive production. Global includes EU.\n"
        "Primary-steel chain intensities trace upstream ironmaking emissions through realised flows to steelmaking regions; denominators below 0.1 Mt/year are undefined, not zero. Intensity, trade and supply snapshots: 2030/2040/2050/2060.\n"
        "Common production-matrix colour scales across 400/600. Difference is 600 minus 400; grey and reverse-asymmetric scenarios were not rerun and are not fabricated.\n"
        "Time-series shading spans the two effective-600 batches; it is not a statistical confidence interval. Main matrices and trade plots use CO2_600USD only. Numerical batch variation is not a carbon-price effect.\n"
    )
    (output / "methodology.txt").write_text(note)
    images = sorted(output.glob("*.png"))
    parts = [
        '<!doctype html><meta charset="utf-8"><title>Carbon-price sensitivity comparison</title><style>body{font:16px sans-serif;max-width:1400px;margin:35px auto}img{width:100%}.notice{padding:15px;background:#fff2cc}</style><h1>Carbon prices: effective 600 versus standard 400 USD/tCO₂</h1>',
        f'<p class="notice">{html.escape(NOTICE)}</p>',
        '<p><a href="summary.txt">First findings and numerical summary</a></p>',
        "<p>Orange shading spans the two effective-600 batches (not a confidence interval). Matrices and trade plots use CO2_600USD. Source versions differ from the older standard runs; see the audit before attributing small differences to price.</p>",
        '<p><a href="snapshot_comparison.csv">Snapshot comparison</a> · <a href="run_manifest.csv">Run/configuration audit</a> · <a href="methodology.txt">Accounting</a></p>',
    ]
    parts += [
        f'<figure><figcaption>{html.escape(p.stem.replace("_", " "))}</figcaption><a href="{p.name}"><img loading="lazy" src="{p.name}"></a></figure>'
        for p in images
    ]
    (output / "index.html").write_text("\n".join(parts))
    print("Saved", output, flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    run_analysis(args.results_dir)


if __name__ == "__main__":
    main()
