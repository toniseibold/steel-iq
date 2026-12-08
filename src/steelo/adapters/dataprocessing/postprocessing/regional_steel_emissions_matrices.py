"""Flow-traced regional all-, primary- and secondary-steel emission intensities."""

from __future__ import annotations

from .figure_export import save_figure

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .analysis_scope import EUROPE_ANALYSIS_ISO3
from .europe_scenario_post_analysis import _completed_run
from .scenario_emissions_matrices import COLUMNS, DIRECT, FLOW_COLUMNS, INDIRECT, trace_steel_emissions
from .world_scenario_analysis import SCENARIO_GRID_ORDER, SCENARIO_TITLES

REGIONS = (
    "EU",
    "Rest of Europe",
    "India",
    "China",
    "MENA",
    "Developed Asia",
    "Other Asia",
    "CIS",
    "Subsaharan Africa",
    "North America",
    "Latin America",
    "Oceania",
)
COLOURS = dict(
    zip(
        REGIONS,
        [
            "#0072b2",
            "#56b4e9",
            "#e69f00",
            "#d62728",
            "#009e73",
            "#9467bd",
            "#17becf",
            "#8c564b",
            "#555555",
            "#cc79a7",
            "#909e00",
            "#b218b2",
        ],
    )
)
STYLES = dict(zip(REGIONS, ["-", "--", "-", "-", "-", "--", "--", "--", ":", "-.", "-.", "-"]))
MARKERS = {"Subsaharan Africa": "x", "Oceania": "D"}
STAGES = {"all": "All steel", "primary": "Primary steel", "secondary": "Secondary steel"}


def analysis_regions(frame: pd.DataFrame) -> pd.Series:
    """Use a fixed EU27+EFTA+UK scope; retain the remaining model-Europe bin."""
    return pd.Series(
        np.where(
            frame.iso3.isin(EUROPE_ANALYSIS_ISO3),
            "EU",
            np.where(frame.region.eq("Europe"), "Rest of Europe", frame.region),
        ),
        index=frame.index,
    )


def regional_metrics(metadata: pd.DataFrame, allocations: pd.DataFrame, minimum_output_t=100000) -> list[dict]:
    meta, steel, _, error = trace_steel_emissions(metadata, allocations)
    steel["region"] = analysis_regions(steel)
    unknown = set(steel.region.dropna()) - set(REGIONS)
    if unknown or steel.region.isna().any():
        raise ValueError(f"Steel production has missing/unrecognised regions: {unknown}")
    records = []
    for region in REGIONS:
        group = steel[steel.region.eq(region)]
        for stage in STAGES:
            production = group.production.sum() if stage == "all" else group[f"{stage}_t"].sum()
            direct = float(group[f"{stage}_direct"].sum())
            indirect = float(group[f"{stage}_indirect"].sum())
            records.append(
                dict(
                    region=region,
                    stage=stage,
                    production_t=float(production),
                    direct_emissions_tco2e=direct,
                    indirect_emissions_tco2e=indirect,
                    intensity_tco2e_t=(direct + indirect) / production if production >= minimum_output_t else np.nan,
                    negligible_production=production < minimum_output_t,
                    max_steel_volume_error_t=error,
                )
            )
    # Region sums and the mixed-output split must both conserve model emissions.
    frame = pd.DataFrame(records)
    for column in ["production_t", "direct_emissions_tco2e", "indirect_emissions_tco2e"]:
        total = frame.loc[frame.stage.eq("all"), column].sum()
        split = frame.loc[frame.stage.ne("all"), column].sum()
        if not np.isclose(total, split, atol=1e-5, rtol=1e-10):
            raise ValueError(f"Primary/secondary split fails conservation for {column}")
    expected = meta.loc[meta["product"].isin(["iron", "steel"]) & meta.production.gt(0), [DIRECT, INDIRECT]].sum().sum()
    attributed = frame.loc[frame.stage.eq("all"), ["direct_emissions_tco2e", "indirect_emissions_tco2e"]].sum().sum()
    if not np.isclose(expected, attributed, atol=1, rtol=1e-9):
        raise ValueError("Regional chain emissions do not match global site emissions")
    return records


def direct_only_regional_summary(data: pd.DataFrame, minimum_output_t: float) -> pd.DataFrame:
    """Publish direct-only intensities from separately cached emission scopes."""
    data = data.copy()
    valid = data.production_t.ge(minimum_output_t) & data.production_t.gt(0)
    data["direct_indirect_intensity_tco2e_t"] = (
        data.direct_emissions_tco2e + data.indirect_emissions_tco2e
    ) / data.production_t.where(valid)
    data["intensity_tco2e_t"] = data.direct_emissions_tco2e / data.production_t.where(valid)
    data["emissions_basis"] = "direct_only"
    return data


def regional_site_totals(metadata: pd.DataFrame) -> pd.DataFrame:
    """Annual direct emissions by emitting site, without reassigning imports."""
    plants = metadata.drop_duplicates(["year", "furnace_group_id"]).copy()
    years = sorted(plants.year.unique())
    plants = plants[plants["product"].isin(["iron", "steel"]) & plants.production.gt(0)].copy()
    plants["region"] = analysis_regions(plants)
    if plants.region.isna().any() or not set(plants.region).issubset(REGIONS):
        raise ValueError("Unrecognised emitting-site region")
    index = pd.MultiIndex.from_product([years, REGIONS], names=["year", "region"])
    return (
        plants.groupby(["year", "region"])[DIRECT]
        .sum()
        .reindex(index, fill_value=0)
        .rename("direct_emissions_tco2e")
        .reset_index()
    )


def draw_direct_emissions_bars(data: pd.DataFrame, output: Path):
    years = [2030, 2040, 2050, 2060]
    selected = data[data.year.isin(years)].copy()
    selected.to_csv(output / "regional_direct_emissions_decadal.csv", index=False)
    table = selected.pivot(index=["scenario_index", "year"], columns="region", values="direct_emissions_tco2e") / 1e6
    positive = table.clip(lower=0).sum(axis=1)
    negative = table.clip(upper=0).sum(axis=1)
    span = max(1, positive.max() - negative.min())
    limits = (min(0, negative.min()) - 0.035 * span, positive.max() + 0.12 * span)
    fig, axes = plt.subplots(4, 4, figsize=(22, 16), sharex=True, sharey=True)
    hatch = {"Rest of Europe": "//", "Subsaharan Africa": "..", "Oceania": "\\\\"}
    for scenario, ax in zip(SCENARIO_GRID_ORDER, axes.flat):
        values = table.loc[scenario].reindex(years).reindex(columns=REGIONS)
        x = np.arange(len(years))
        above, below = np.zeros(len(years)), np.zeros(len(years))
        for region in REGIONS:
            y = values[region].to_numpy()
            ax.bar(
                x,
                y,
                bottom=np.where(y >= 0, above, below),
                width=0.62,
                color=COLOURS[region],
                edgecolor="white",
                linewidth=0.35,
                hatch=hatch.get(region, ""),
            )
            above += np.maximum(y, 0)
            below += np.minimum(y, 0)
        net = values.sum(axis=1).to_numpy()
        ax.scatter(x, net, color="black", marker="D", s=15, zorder=5)
        for position, total, top in zip(x, net, above):
            ax.annotate(
                f"{total:,.0f}",
                (position, top),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
        ax.set(title=SCENARIO_TITLES[scenario], xticks=x, xticklabels=years, ylim=limits)
        ax.axhline(0, color="#555555", linewidth=0.7)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.tick_params(labelleft=True, labelbottom=True, labelsize=9)
    handles = [Patch(facecolor=COLOURS[r], hatch=hatch.get(r, ""), label=r) for r in REGIONS]
    handles.append(Line2D([], [], color="black", marker="D", linestyle="", label="Net global total"))
    fig.suptitle("Annual direct iron and steel emissions · by emitting region", fontsize=19, y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=7, frameon=False, fontsize=10)
    fig.supylabel("Direct emissions [MtCO₂e/year]", x=0.015)
    fig.supxlabel("Year", y=0.085)
    fig.text(
        0.5,
        0.025,
        "Stacks sum to global direct emissions from ironmaking and primary/secondary steelmaking; electricity and other indirect emissions are excluded.\n"
        "Regions follow emitting sites: imported iron emissions remain with the producing region. EU = EU27+EFTA+UK.\n"
        "Recorded negative regional emissions are stacked below zero. Diamonds and numbers show net global totals, including negative values.\n"
        "Common y-scale across all 16 main scenarios; CBAM as configured. Regional colours match the intensity figures.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.035, 0.12, 1, 0.90))
    save_figure(fig, output / "annual_direct_emissions_regional_stacked_scenario_matrix.png", dpi=300)
    plt.close(fig)


def draw_regional_matrix(
    data: pd.DataFrame, output: Path, stage: str, minimum_output_t: float, *, include_indirect=False
):
    selected = data[data.stage.eq(stage)]
    basis = "direct and indirect" if include_indirect else "direct only"
    emission_label = "Direct and indirect emissions" if include_indirect else "Direct emissions"
    if include_indirect:
        selected = selected.assign(intensity_tco2e_t=selected.direct_indirect_intensity_tco2e_t)
    valid = selected.intensity_tco2e_t.dropna()
    lower, upper = min(0, float(valid.min()) * 1.08), max(0.1, float(valid.max()) * 1.08)
    fig, axes = plt.subplots(4, 4, figsize=(22, 16), sharex=True, sharey=True)
    for scenario, ax in zip(SCENARIO_GRID_ORDER, axes.flat):
        group = selected[selected.scenario_index.eq(scenario)]
        for region in REGIONS:
            series = group[group.region.eq(region)].sort_values("year")
            ax.plot(
                series.year,
                series.intensity_tco2e_t,
                color=COLOURS[region],
                linestyle=STYLES[region],
                linewidth=2.2 if region == "EU" else 1.5,
                marker=MARKERS.get(region),
                markersize=3.5,
                markevery=5,
                alpha=0.95,
            )
        ax.set(title=SCENARIO_TITLES[scenario], xlim=(2030, 2060), ylim=(lower, upper), xticks=[2030, 2040, 2050, 2060])
        ax.grid(alpha=0.2)
        if lower < 0:
            ax.axhline(0, color="#666666", linewidth=0.6)
        ax.tick_params(labelleft=True, labelbottom=True, labelsize=9)
    fig.suptitle(f"Regional emissions intensity · {STAGES[stage].lower()} · {basis}", fontsize=19, y=0.98)
    handles = [
        Line2D([], [], color=COLOURS[r], linestyle=STYLES[r], marker=MARKERS.get(r), markersize=4, linewidth=2, label=r)
        for r in REGIONS
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=6, frameon=False, fontsize=11)
    fig.supylabel(f"{emission_label} [tCO₂e/t {STAGES[stage].lower()}]", x=0.015)
    fig.supxlabel("Year", y=0.10)
    boundary = (
        "Includes ironmaking emissions carried by domestic and imported intermediates to the steelmaking region."
        if stage != "secondary"
        else "Scrap-derived share of steel-conversion emissions. Prior-life ironmaking emissions are not assigned to scrap."
    )
    scope_note = (
        "Electricity and other recorded indirect emissions are included."
        if include_indirect
        else "Electricity and other indirect emissions are excluded."
    )
    fig.text(
        0.5,
        0.025,
        "Production-weighted regional means: total attributed emissions / steel output. One common y-scale across all 16 scenarios.\n"
        f"{scope_note} Recorded negative direct values are retained.\n" + boundary + "\n"
        "Primary/secondary output and conversion emissions are split by metallic-input mass; secondary is a share of mixed output, not all EAF output.\n"
        f"Gaps indicate production below {minimum_output_t / 1e6:g} Mt/a; missing intensities are never plotted as zero. EU = EU27+EFTA+UK; Rest of Europe = other model-Europe countries.\n"
        "The 16 main scenarios are shown with CBAM as configured, 2030–2060. Regional membership and annual data accompany the figures.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.035, 0.14, 1, 0.90))
    save_figure(fig, output / f"{stage}_steel_emissions_intensity_regional_scenario_matrix.png", dpi=300)
    plt.close(fig)


def run_analysis(root: Path, *, reuse=False, minimum_output_t=100000) -> Path:
    root = root.resolve()
    output = root / "analysis/emissions_scenario_matrices"
    cache = output / "regional_cache"
    cache.mkdir(parents=True, exist_ok=True)
    frames, memberships, manifests, site_frames = [], [], [], []
    for index in range(16):
        completed = _completed_run(root / "std" / f"master_input_{index}")
        if completed is None:
            raise FileNotFoundError(f"Missing main scenario {index}")
        run, csv = completed
        files = [csv] + [run / "TM" / f"steel_trade_allocations_{y}.csv" for y in range(2030, 2061)]
        stamp = dict(
            schema=2,
            minimum_output_t=minimum_output_t,
            files=[dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns) for p in files],
        )
        manifest, cached = cache / f"master_input_{index}.json", cache / f"master_input_{index}.csv"
        cache_valid = reuse and manifest.exists() and cached.exists() and json.loads(manifest.read_text()) == stamp
        plants = None
        if cache_valid:
            frame = pd.read_csv(cached)
            membership = pd.read_csv(cache / f"master_input_{index}_regions.csv")
        else:
            print(f"Tracing regional emissions: master_input_{index}", flush=True)
            plants = pd.read_csv(csv, usecols=COLUMNS + ["region"]).drop_duplicates(["year", "furnace_group_id"])
            membership = plants[["iso3", "region"]].drop_duplicates()
            membership["model_region"] = membership.region
            membership["region"] = analysis_regions(membership)
            plants = plants[plants.year.between(2030, 2060)]
            if plants.loc[plants.production.gt(0), [DIRECT, INDIRECT]].isna().any().any():
                raise ValueError(f"Missing emissions on producing furnaces: {csv}")
            plants[[DIRECT, INDIRECT]] = plants[[DIRECT, INDIRECT]].fillna(0.0)
            records = []
            for year, group in plants.groupby("year"):
                flows = pd.read_csv(run / "TM" / f"steel_trade_allocations_{year}.csv", usecols=FLOW_COLUMNS)
                for record in regional_metrics(group, flows, minimum_output_t):
                    records.append(dict(scenario_index=index, scenario=SCENARIO_TITLES[index], year=year, **record))
            frame = pd.DataFrame(records)
            frame.to_csv(cached, index=False)
            membership.to_csv(cache / f"master_input_{index}_regions.csv", index=False)
            manifest.write_text(json.dumps(stamp, indent=2))
        site_cached = cache / f"master_input_{index}_site_emissions.csv"
        if cache_valid and site_cached.exists():
            site = pd.read_csv(site_cached)
        else:
            if plants is None:
                plants = pd.read_csv(csv, usecols=COLUMNS + ["region"]).drop_duplicates(["year", "furnace_group_id"])
                plants = plants[plants.year.between(2030, 2060)]
            site = regional_site_totals(plants)
            site["scenario_index"] = index
            site["scenario"] = SCENARIO_TITLES[index]
            site.to_csv(site_cached, index=False)
        site_frames.append(site)
        frames.append(frame)
        memberships.append(membership.assign(scenario_index=index))
        manifests.append(dict(scenario_index=index, run_dir=str(run), plants_csv=str(csv)))
    data = direct_only_regional_summary(pd.concat(frames, ignore_index=True), minimum_output_t)
    data.to_csv(output / "regional_steel_emissions_intensity_annual.csv", index=False)
    data[data.year.isin([2030, 2040, 2050, 2060])].to_csv(
        output / "regional_steel_emissions_intensity_decadal.csv", index=False
    )
    pd.concat(memberships, ignore_index=True).to_csv(output / "regional_membership.csv", index=False)
    pd.DataFrame(manifests).to_csv(output / "regional_run_manifest.csv", index=False)
    for stage in STAGES:
        draw_regional_matrix(data, output, stage, minimum_output_t)
    sites = pd.concat(site_frames, ignore_index=True)
    sites.to_csv(output / "regional_direct_emissions_annual.csv", index=False)
    draw_direct_emissions_bars(sites, output)
    (output / "regional_methodology.txt").write_text(
        "Main 16 scenarios, 2030-2060. EU is the fixed EU27+EFTA+UK ISO3 scope; Rest of Europe is the remaining raw-model-Europe countries. "
        "All other raw model regions are retained. regional_membership.csv lists plotted and original regions. "
        "Oceania is magenta solid with diamonds; Subsaharan Africa is grey dotted with crosses.\n"
        "PUBLISHED FIGURES: DIRECT EMISSIONS ONLY. intensity_tco2e_t uses RS-inspired direct_ghg only. "
        "Electricity and other indirect emissions are excluded. Raw direct/indirect emission columns and direct_indirect_intensity_tco2e_t remain exported. "
        "Metadata are deduplicated by furnace/year. No direct_with_biomass addition; negative recorded direct values are retained.\n"
        "Ironmaking emissions are traced pro rata to physical shipped tonnes through the realised intermediate trade graph to steelmaking sites, including imported iron. "
        "All-steel intensity = (attributed direct ironmaking + direct steel-conversion emissions) / total steel output, including primary and secondary.\n"
        "Primary/secondary output and conversion emissions are split by primary versus scrap metallic-input mass, as in existing production plots. "
        "All upstream direct ironmaking is assigned to primary output. Secondary output receives only its allocated direct steel-conversion emissions; "
        "no prior-life ironmaking burden is assigned to scrap. Secondary is not synonymous with EAF: mixed furnaces can contribute to both categories. "
        "This is attribution of mixed-furnace emissions, not a counterfactual pure-scrap process or a full scrap life-cycle inventory.\n"
        f"Regions with less than {minimum_output_t:g} t/a output in the selected category have undefined intensity (line gaps). Raw numerators and denominators remain exported.\n"
        "Checks: steel output versus shipments within 1 t; iron-stage and regional-global emission conservation within max(1 t, 1e-9 relative); "
        "primary + secondary conserve total output and attributed emissions. Global benchmark CSV from the earlier figures can be recovered by summing regional numerators and denominators.\n"
        "The stacked direct-emissions total figure instead assigns emissions to their emitting sites (no reassignment of imported iron). "
        "It sums iron and steel stages once per furnace/year, includes secondary steelmaking, and shows 2030/2040/2050/2060. "
        "Negative regional contributions are stacked below zero; diamonds and labels give net global totals. Annual and decadal site-based totals are exported separately.\n"
        "Reproduce: MPLBACKEND=Agg python -m steelo.adapters.dataprocessing.postprocessing.regional_steel_emissions_matrices cluster/results_11_23 --reuse\n"
    )
    print("Saved:", output, flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--minimum-output-mt", type=float, default=0.1)
    args = parser.parse_args()
    run_analysis(args.results_dir, reuse=args.reuse, minimum_output_t=args.minimum_output_mt * 1e6)
