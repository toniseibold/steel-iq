"""Reconstruct the iron merit order and European deliveries for the 30% global quota."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .combined_iron_cost_frontiers import IRON
from .figure_export import save_figure
from .regional_ironmaking_cost_breakdown import COMPONENTS, PREFIX, REQUIRED, decompose
from .scenario_story_analysis import paper_frontier_figure_dir

YEARS = (2050, 2060)
INK = "#263a4b"
MUTED = "#546777"
CURVE = "#a2afbb"
SUPPLIER = "#cb6a24"
PRICE = "#2f6387"
PLANT_COSTS = {
    "metallic_charge": ("Ore incl. inbound freight", COMPONENTS["metallic_charge"][1]),
    "electricity": ("Electricity", COMPONENTS["electricity"][1]),
    "natural_gas": ("Natural gas", COMPONENTS["natural_gas"][1]),
    "fixed_opex": ("Fixed operating costs", COMPONENTS["fixed_opex"][1]),
    "debt_service": ("Debt service", COMPONENTS["debt_service"][1]),
}
COSTS = {
    **PLANT_COSTS,
    "other_plant_costs": ("Other plant costs, net", "#9daca8"),
    "transport_cost_usd_t": ("Outbound freight", "#6294b3"),
    "before_cbam": ("Delivered before CBAM", INK),
    "cbam_cost_usd_t": ("CBAM", "#af4b38"),
    "supplied_cost_usd_t": ("Delivered including CBAM", INK),
}


def weighted_mean(frame, column):
    return float(np.average(frame[column], weights=frame.allocated_volume))


def sourcing_table(deliveries, country_names):
    records = []
    total_delivered = deliveries.groupby("year").allocated_volume.sum()
    for (year, iso3, route), group in deliveries.groupby(["year", "source_iso3", "technology_route"]):
        suppliers = group.drop_duplicates("source_id")
        delivered = group.allocated_volume.sum()
        records.append(
            dict(
                year=year,
                source_iso3=iso3,
                source_country=country_names[iso3],
                technology_route=route,
                iron_delivered_to_europe_mt=delivered / 1e6,
                share_of_european_deliveries_pct=100 * delivered / total_delivered.loc[year],
                supplier_furnaces=len(suppliers),
                supplier_nameplate_capacity_mt_per_year=suppliers.capacity.sum() / 1e6,
                supplier_total_production_mt=suppliers.production.sum() / 1e6,
                delivery_weighted_utilization_pct=100 * weighted_mean(group, "utilisation"),
                plant_gate_cost_usd_t=weighted_mean(group, "unit_production_cost"),
                outbound_freight_usd_t=weighted_mean(group, "transport_cost_usd_t"),
                delivered_excluding_cbam_usd_t=weighted_mean(group, "before_cbam"),
                cbam_usd_t=weighted_mean(group, "cbam_cost_usd_t"),
                delivered_including_cbam_usd_t=weighted_mean(group, "supplied_cost_usd_t"),
            )
        )
    return pd.DataFrame(records).sort_values(["year", "iron_delivered_to_europe_mt"], ascending=[True, False])


def draw_merit_order(ax, curve, demand, cutoff, price, buffer):
    edges = np.r_[0, curve.offer_capacity_t.cumsum().to_numpy() / 1e9]
    costs = curve.unit_production_cost.to_numpy()
    ax.stairs(costs, edges, baseline=None, linewidth=1.15, color=CURVE)
    highlighted = np.flatnonzero(curve.supplies_europe.to_numpy())
    segments = [[(edges[i], costs[i]), (edges[i + 1], costs[i])] for i in highlighted]
    ax.add_collection(LineCollection(segments, colors=SUPPLIER, linewidths=3.0, zorder=4))
    centers = (edges[highlighted] + edges[highlighted + 1]) / 2
    ax.scatter(centers, costs[highlighted], s=7, color=SUPPLIER, linewidths=0, zorder=4)
    ax.axvline(demand, color=PRICE, linewidth=0.9, linestyle="--", alpha=0.8)
    ax.text(
        demand,
        222,
        f"{demand:.2f}",
        ha="center",
        va="bottom",
        color=PRICE,
        fontsize=8,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.3),
    )
    price_label = f"Global price {price:,.0f} USD/t"
    if demand > cutoff:
        ax.axvline(cutoff, color=PRICE, linewidth=0.8, linestyle=":")
        ax.annotate(
            "", (cutoff, price), (cutoff, price - buffer), arrowprops=dict(arrowstyle="-|>", color=PRICE, lw=1.0)
        )
        ax.annotate(
            f"{price_label}\nIncludes {buffer:,.0f} USD/t shortage premium",
            (cutoff, price),
            xytext=(cutoff - 0.11, price - 8),
            ha="right",
            va="top",
            fontsize=9,
            color=PRICE,
        )
        ax.scatter(cutoff, price, color=PRICE, s=22, zorder=5)
    else:
        ax.scatter(demand, price, color=PRICE, s=25, zorder=5)
        ax.annotate(
            price_label,
            (demand, price),
            xytext=(-12, 21),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=PRICE,
            arrowprops=dict(arrowstyle="-", color=PRICE, lw=0.8),
        )
    ax.set(
        xlim=(0, max(2.35, edges[-1] * 1.02)),
        ylim=(218, 622),
        yticks=[250, 350, 450, 550],
        ylabel="USD/t iron at plant gate",
        xlabel="Cumulative capacity at 95% of nameplate (Gt/year)",
    )
    ax.grid(axis="y", color="#e1e7eb", linewidth=0.7)
    ax.set_axisbelow(True)


def draw_delivered_cost(ax, deliveries):
    end = 0.0
    for row, (key, (label, color)) in enumerate(COSTS.items()):
        value = weighted_mean(deliveries, key)
        subtotal = key in {"before_cbam", "supplied_cost_usd_t"}
        ax.barh(row, value, left=0 if subtotal else end, color=color, height=0.57)
        end = value if subtotal else end + value
        weight = "bold" if subtotal else "normal"
        ax.text(
            -0.035,
            row,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=INK,
            fontsize=8.5,
            fontweight=weight,
        )
        ax.text(
            1.035,
            row,
            f"{value:,.1f}",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            color=INK,
            fontsize=8.5,
            fontweight=weight,
        )
    ax.set(xlim=(0, 800), ylim=(len(COSTS) - 0.4, -0.75), xlabel="USD/t delivered to European steelworks")
    ax.set_yticks([])
    ax.grid(axis="x", color="#e1e7eb", linewidth=0.7)
    ax.set_axisbelow(True)


def draw_figure(snapshots, output, buffer):
    fig = plt.figure(figsize=(13.2, 8.7))
    grid = fig.add_gridspec(
        2, 3, width_ratios=(1.42, 0.98, 1.12), left=0.075, right=0.95, bottom=0.155, top=0.83, hspace=0.54, wspace=0.03
    )
    fig.text(
        0.055, 0.96, "Iron supply to Europe under the 30% quota", fontsize=22, color=INK, va="top", fontweight="bold"
    )
    fig.text(0.055, 0.903, "EC–W  /  Any primary  /  Iron may come from any origin", fontsize=11, color=MUTED, va="top")
    for row, (year, (curve, demand, cutoff, price, delivered, sources)) in enumerate(snapshots.items()):
        merit = fig.add_subplot(grid[row, 0])
        merit.set_title(
            f"{year}   Global iron merit order", loc="left", fontsize=13, color=INK, pad=12, fontweight="bold"
        )
        draw_merit_order(merit, curve, demand, cutoff, price, buffer)
        bridge = fig.add_subplot(grid[row, 1])
        bridge.axis("off")
        utilization = 100 * weighted_mean(delivered, "utilisation")
        main = sources.iloc[0]
        bridge.text(0.31, 0.72, "Trade allocation", ha="center", fontsize=9, color=MUTED)
        bridge.annotate(
            "",
            (0.54, 0.66),
            (0.08, 0.66),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color=SUPPLIER, lw=1.3),
        )
        bridge.text(0.31, 0.55, f"{utilization:.0f}% utilized", ha="center", fontsize=11, color=INK, fontweight="bold")
        bridge.text(0.31, 0.46, "at plants supplying Europe", ha="center", fontsize=8, color=MUTED)
        bridge.text(
            0.31,
            0.32,
            f"{main.source_country}\n{main.share_of_european_deliveries_pct:.0f}% of deliveries"
            f"\n{main.delivery_weighted_utilization_pct:.0f}% utilized",
            linespacing=1.4,
            ha="center",
            va="top",
            fontsize=8,
            color=MUTED,
        )
        costs = fig.add_subplot(grid[row, 2])
        costs.set_title("Cost of the deliveries", loc="left", fontsize=13, color=INK, pad=12, fontweight="bold")
        draw_delivered_cost(costs, delivered)
        for ax in (merit, costs):
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors=MUTED)
            ax.xaxis.label.set(color=MUTED, size=9)
            ax.yaxis.label.set(color=MUTED, size=9)
    fig.legend(
        handles=[
            Line2D([], [], color=CURVE, label="Global iron capacity"),
            Line2D(
                [], [], color=SUPPLIER, linewidth=2, marker="o", markersize=3, label="EU suppliers on the price curve"
            ),
            Line2D([], [], color=PRICE, linestyle="--", label="Global iron demand"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.052, 0.085),
        ncol=3,
        frameon=False,
        labelcolor=INK,
        fontsize=9,
    )
    fig.text(
        0.055,
        0.032,
        "Curve widths use 95% of nameplate capacity. Curve heights use reported unit costs at actual utilization.\n"
        "Utilization and costs include all suppliers, including furnaces that deliver iron before closing later that year.",
        fontsize=8.5,
        color=MUTED,
        va="bottom",
        linespacing=1.45,
    )
    save_figure(fig, output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def dispatched_iron_curve(run, furnaces, deliveries):
    """Rank actual iron output by reported average plant-gate cost."""
    frames = []
    for year in YEARS:
        plants = furnaces[furnaces.year.eq(year)].set_index("furnace_group_id")
        trade = pd.read_csv(
            run / "TM" / f"steel_trade_allocations_{year}.csv",
            usecols=["source_id", "commodity", "allocated_volume"],
        )
        flows = trade[trade.commodity.isin(IRON) & trade.allocated_volume.gt(0)]
        volumes = flows.groupby("source_id").allocated_volume.sum()
        if volumes.empty or not volumes.index.isin(plants.index).all():
            raise ValueError(f"{year} iron dispatch is empty or has unmatched furnace IDs")
        curve = plants.loc[volumes.index, ["year", "iso3", "technology_route", "unit_production_cost"]].copy()
        if not np.allclose(volumes, plants.loc[volumes.index, "production"], atol=1e-3, rtol=0):
            raise ValueError(f"{year} iron dispatch does not reconcile with furnace production")
        if not np.isfinite(curve.unit_production_cost).all():
            raise ValueError(f"{year} iron dispatch contains missing or non-finite unit costs")
        europe = deliveries[deliveries.year.eq(year)].groupby("source_id").allocated_volume.sum()
        if not europe.index.isin(volumes.index).all() or europe.sub(volumes, fill_value=0).gt(1e-3).any():
            raise ValueError(f"{year} European deliveries exceed actual global dispatch")
        curve["world_dispatch_t"] = volumes
        curve["delivered_to_europe_t"] = europe.reindex(curve.index, fill_value=0.0).clip(upper=volumes)
        curve = curve.rename_axis("furnace_group_id").reset_index()
        curve = curve.sort_values(["unit_production_cost", "furnace_group_id"])
        curve["cumulative_world_dispatch_t"] = curve.world_dispatch_t.cumsum()
        frames.append(curve)
    return pd.concat(frames, ignore_index=True)


def draw_dispatch_curve(dispatch, output, *, quota_label, delivery_label, xlim, ylim):
    fig, axes = plt.subplots(1, len(YEARS), figsize=(11.5, 5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.73, bottom=0.30, wspace=0.15)
    fig.text(0.055, 0.96, "Cost of the iron actually dispatched", va="top", fontsize=20, color=INK, fontweight="bold")
    fig.text(0.055, 0.877, f"EC–W  /  {quota_label}  /  Any origin", va="top", fontsize=10, color=MUTED)
    for year, ax in zip(YEARS, axes):
        curve = dispatch[dispatch.year.eq(year)]
        ends = curve.cumulative_world_dispatch_t.to_numpy() / 1e9
        edges = np.r_[0, ends]
        costs = curve.unit_production_cost.to_numpy()
        europe = curve.delivered_to_europe_t.to_numpy() / 1e9
        ax.stairs(costs, edges, baseline=None, linewidth=1.5, color=PRICE)
        segments = [[(end - tonnes, cost), (end, cost)] for end, tonnes, cost in zip(ends, europe, costs) if tonnes > 0]
        ax.add_collection(LineCollection(segments, colors=SUPPLIER, linewidths=3, zorder=4))
        supplies_europe = europe > 0
        ax.scatter(
            ends[supplies_europe] - europe[supplies_europe] / 2,
            costs[supplies_europe],
            color=SUPPLIER,
            s=6,
            linewidths=0,
            zorder=4,
        )
        mean = np.average(costs, weights=curve.world_dispatch_t)
        ax.set_title(
            f"{year}   |   {ends[-1]:.3f} Gt dispatched · {mean:.0f} USD/t avg.",
            fontsize=11,
            loc="left",
            color=INK,
            fontweight="bold",
        )
        ax.set(xlim=xlim, ylim=ylim)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e7eb", linewidth=0.7)
        ax.tick_params(length=0, labelsize=9, colors=MUTED)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Reported plant-gate cost (USD/t iron)", fontsize=9.5, color=MUTED)
    fig.text(0.53, 0.22, "Cumulative iron actually dispatched (Gt/year)", ha="center", fontsize=10, color=MUTED)
    fig.legend(
        handles=[
            Line2D([], [], color=PRICE, linewidth=1.5, label="Global dispatch"),
            Line2D([], [], color=SUPPLIER, linewidth=2, marker="o", markersize=3, label=delivery_label),
        ],
        loc="lower center",
        bbox_to_anchor=(0.53, 0.112),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=9,
    )
    fig.text(
        0.055,
        0.025,
        "Each step uses a furnace’s actual dispatched tonnes and reported average cost at actual utilization.\n"
        "Plant-gate costs include fixed costs and debt service. Outbound freight and destination CBAM are excluded.",
        color=MUTED,
        fontsize=8.5,
        va="bottom",
        linespacing=1.45,
    )
    save_figure(fig, output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def read_furnaces(run, config):
    raw = pd.read_csv(
        next(run.glob("post_processed_*.csv")), usecols=lambda col: col in REQUIRED or col.startswith(PREFIX)
    )
    return decompose(raw[raw.year.isin(YEARS)], config["active_statuses"], config["capacity_limit"])


def run_analysis(results, output):
    analysis = results / "analysis/combined_cost_frontiers"
    manifest = pd.read_csv(analysis / "run_manifest.csv")
    runs = manifest.loc[manifest.scope.eq("global") & manifest.share.eq(0.30)].set_index("family").run_dir
    arcs = pd.read_csv(analysis / "supplied_iron_cost_ledger.csv", low_memory=False)
    arcs = arcs[arcs.scope.eq("global") & arcs.share.eq(0.30) & arcs.year.isin(YEARS)]
    run = Path(runs["dri"])
    config = json.loads((run / "simulation_config.json").read_text())
    if not np.isclose(config["capacity_limit"], 0.95) or config["peg_iron_to_steel_price"]:
        raise ValueError("This figure expects a 95% capacity limit and an unpegged iron price")
    furnaces = read_furnaces(run, config)
    deliveries = arcs[arcs.family.eq("dri")]
    deliveries = deliveries.merge(
        furnaces,
        left_on=["year", "source_id"],
        right_on=["year", "furnace_group_id"],
        how="left",
        validate="many_to_one",
        suffixes=("", "_furnace"),
    )
    off_curve = deliveries[~deliveries.engine_screen.eq(True)]
    if not off_curve.status.eq("closed").all():
        raise ValueError(
            "An iron supplier to Europe lacks a recorded closure or a place on the reconstructed cost curve"
        )
    if not np.allclose(deliveries.plant_cost_usd_t, deliveries.unit_production_cost):
        raise ValueError("Delivery and furnace ledgers disagree on plant-gate cost")
    deliveries["before_cbam"] = deliveries.unit_production_cost + deliveries.transport_cost_usd_t
    deliveries["other_plant_costs"] = deliveries.unit_production_cost - deliveries[list(PLANT_COSTS)].sum(axis=1)
    if not np.allclose(deliveries.before_cbam + deliveries.cbam_cost_usd_t, deliveries.supplied_cost_usd_t):
        raise ValueError("Delivered costs do not reconcile")
    names = pd.read_csv(analysis / "dri_sourcing_by_country.csv", usecols=["source_iso3", "source_country"])
    sourcing = sourcing_table(deliveries, names.drop_duplicates("source_iso3").set_index("source_iso3").source_country)

    log = (run.parent / "live/run.stdout.log").read_text()
    demand_by_year = {
        int(year): float(value.replace(",", "")) / 1e6
        for year, value in re.findall(r"Iron demand based on production in year (\d{4}) is ([\d,]+) kt", log)
    }
    prices = pd.read_csv(run / "data/market_prices_2025_2060.csv").set_index("year")
    buffer = config["iron_price_buffer"]
    snapshots = {}
    for year in YEARS:
        delivered = deliveries[deliveries.year.eq(year)]
        curve = furnaces[furnaces.year.eq(year) & furnaces.engine_screen].sort_values("unit_production_cost").copy()
        curve["supplies_europe"] = curve.furnace_group_id.isin(delivered.source_id)
        cumulative = curve.offer_capacity_t.cumsum() / 1e9
        cutoff = config["iron_market_clearing_share"] * cumulative.iloc[-1]
        demand = demand_by_year[year]
        price = prices.at[year, "iron_price_usd_per_t"]
        if demand > cutoff:
            expected = curve.loc[cumulative.le(cutoff), "unit_production_cost"].iloc[-1] + buffer
        else:
            expected = curve.loc[cumulative.ge(demand), "unit_production_cost"].iloc[0]
        if not np.isclose(expected, price, atol=0.01, rtol=0):
            raise ValueError(f"{year} reconstructed price {expected:.2f} differs from reported price {price:.2f}")
        snapshots[year] = (curve, demand, cutoff, price, delivered, sourcing[sourcing.year.eq(year)])

    output.mkdir(parents=True, exist_ok=True)
    dispatch = dispatched_iron_curve(run, furnaces, deliveries)
    h2_run = Path(runs["h2_dri"])
    h2_config = json.loads((h2_run / "simulation_config.json").read_text())
    h2_deliveries = arcs[arcs.family.eq("h2_dri")]
    if set(h2_deliveries.year) != set(YEARS) or not h2_deliveries.reductant.eq("hydrogen").all():
        raise ValueError("Missing or invalid hydrogen DRI deliveries in the selected years")
    h2_dispatch = dispatched_iron_curve(h2_run, read_furnaces(h2_run, h2_config), h2_deliveries)
    all_dispatch = pd.concat([dispatch, h2_dispatch], ignore_index=True)
    xlim = (0, np.ceil(all_dispatch.cumulative_world_dispatch_t.max() / 1e8) / 10 + 0.05)
    ylim = (
        float(all_dispatch.unit_production_cost.min()) - 10,
        float(all_dispatch.unit_production_cost.max()) + 10,
    )
    sourcing.to_csv(output / "any_primary_any_origin_30pct_sourcing.csv", index=False, float_format="%.4f")
    draw_figure(snapshots, output / "any_primary_any_origin_30pct_merit_order.png", buffer)
    for data, stem, quota, delivery in (
        (dispatch, "any_primary_any_origin", "30% any-primary quota", "Iron delivered to European steelworks"),
        (h2_dispatch, "h2_dri_any_origin", "30% H₂ DRI quota", "H₂ DRI delivered to European EAFs"),
    ):
        base = output / f"{stem}_30pct_dispatched_iron_cost_curve"
        data.to_csv(base.with_suffix(".csv"), index=False)
        draw_dispatch_curve(
            data, base.with_suffix(".png"), quota_label=quota, delivery_label=delivery, xlim=xlim, ylim=ylim
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default_output = (
        paper_frontier_figure_dir(args.results_dir) or args.results_dir / "analysis/combined_cost_frontiers"
    )
    run_analysis(args.results_dir, args.output or default_output / "appendix")
