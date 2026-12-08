"""Observed BF exit evidence; closure sources are not inferred NPV reasons."""

from pathlib import Path

from .figure_export import save_figure

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis_scope import EUROPE_ANALYSIS_ISO3
from steelo.domain.constants import MINIMUM_PRODUCTION_VOLUME_FOR_COST_CURVE, MINIMUM_UTILIZATION_RATE_FOR_COST_CURVE


def reconcile_price_buffer(data, prices, config):
    """Identify only buffers which reconcile exactly with the saved iron curve.

    Snapshot timing can differ from pricing timing. A non-match is unclassified,
    not proof of no scarcity. Steel-price pegging is deliberately unsupported.
    """
    result = prices[["iron_price_usd_per_t"]].rename(columns={"iron_price_usd_per_t": "global_iron_price_usd_t"}).copy()
    result["snapshot_boundary_cost_usd_t"] = np.nan
    result["identified_price_buffer_usd_t"] = np.nan
    result["price_without_identified_buffer_usd_t"] = result.global_iron_price_usd_t
    if config.get("peg_iron_to_steel_price", False):
        return result
    data = data.drop_duplicates(["year", "furnace_group_id"])
    active = data[
        data["product"].eq("iron")
        & data.status.str.lower().isin(config["active_statuses"])
        & data.production.gt(MINIMUM_PRODUCTION_VOLUME_FOR_COST_CURVE)
        & data.production.div(data.capacity.where(data.capacity.gt(0))).gt(MINIMUM_UTILIZATION_RATE_FOR_COST_CURVE)
    ]
    for year, group in active.groupby("year"):
        if year not in result.index:
            continue
        curve = group.sort_values("unit_production_cost").copy()
        curve["cumulative"] = curve.capacity.cumsum() * config["capacity_limit"]
        cap = curve.cumulative.iloc[-1] * config["iron_market_clearing_share"]
        truncated = curve[curve.cumulative.le(cap)]
        if truncated.empty:
            continue
        boundary = truncated.unit_production_cost.iloc[-1]
        result.loc[year, "snapshot_boundary_cost_usd_t"] = boundary
        buffer = config["iron_price_buffer"]
        if buffer > 0 and np.isclose(result.loc[year, "global_iron_price_usd_t"], boundary + buffer, atol=1e-5, rtol=0):
            result.loc[year, "identified_price_buffer_usd_t"] = buffer
            result.loc[year, "price_without_identified_buffer_usd_t"] = boundary
    return result


def prepare_exit_data(data, motions, active_statuses):
    """Keep furnace snapshots once and join each closure to its prior snapshot.

    Closed snapshots can retain stale production/costs, so they never contribute
    to operating capacity, output or cost. Historic balance is cumulative, not NPV.
    """
    data = data.drop_duplicates(["year", "furnace_group_id"])
    bf = data[data.iso3.isin(EUROPE_ANALYSIS_ISO3) & data.technology.eq("BF")].copy()
    years = sorted(data.year.unique())
    active = bf[bf.status.str.lower().isin(active_statuses)]
    annual = active.groupby("year").agg(capacity_t=("capacity", "sum"), production_t=("production", "sum"))
    annual = annual.reindex(years, fill_value=0)
    operating = active[active.production.gt(0) & active.unit_production_cost.gt(0)].copy()
    operating["cost_times_output"] = operating.unit_production_cost * operating.production
    costs = operating.groupby("year")[["cost_times_output", "production"]].sum()
    annual["bf_cost_usd_t"] = costs.cost_times_output / costs.production
    closures = motions[
        motions.kind.eq("close")
        & motions.old_technology.eq("BF")
        & motions.geo_key.str.split(":").str[0].isin(EUROPE_ANALYSIS_ISO3)
        & motions.year.between(min(years), max(years))
    ].copy()
    snapshots = []
    for row in closures.itertuples():
        prior = bf[bf.furnace_group_id.eq(row.furnace_group_id) & bf.year.lt(row.year)].sort_values("year")
        latest = prior.iloc[-1] if len(prior) else None
        snapshots.append(
            {
                "prior_snapshot_year": latest.year if latest is not None else np.nan,
                "prior_status": latest.status if latest is not None else None,
                "prior_historic_balance_usd": latest.furnace_group_profit_and_loss if latest is not None else np.nan,
            }
        )
    closures = pd.concat(
        [
            closures.reset_index(drop=True),
            pd.DataFrame(snapshots, columns=["prior_snapshot_year", "prior_status", "prior_historic_balance_usd"]),
        ],
        axis=1,
    )
    closures["prior_historic_balance_usd_per_t_capacity"] = (
        closures.prior_historic_balance_usd / closures.old_capacity_t
    )
    closures["closure_evidence"] = np.where(
        closures.source.eq("input_data"), "Input-clock end of life", "Model-origin closure; reason not exported"
    )
    return annual, closures


def draw_exit_diagnostic(info: dict, output: Path) -> None:
    run = Path(info["run_dir"])
    import json

    config = json.loads((run / "simulation_config.json").read_text())
    columns = [
        "year",
        "furnace_group_id",
        "iso3",
        "technology",
        "product",
        "status",
        "capacity",
        "production",
        "unit_production_cost",
        "furnace_group_profit_and_loss",
    ]
    data = pd.read_csv(info["plants_csv"], usecols=columns)
    motions = pd.read_csv(run / "data/pam_motions.csv")
    annual, closures = prepare_exit_data(data, motions, config["active_statuses"])
    prices = pd.read_csv(next((run / "data").glob("market_prices_*.csv"))).set_index("year")
    annual = annual.join(reconcile_price_buffer(data, prices, config))
    stem = output / f"{info['scenario']}_eu_bf_exit"
    annual.to_csv(stem.with_suffix(".csv"), index_label="year")
    closures.to_csv(stem.with_name(stem.name + "_closures.csv"), index=False)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax = axes[0, 0]
    ax.plot(annual.index, annual.capacity_t / 1e6, label="Active nameplate capacity", color="#555555")
    ax.plot(annual.index, annual.production_t / 1e6, label="Production", color="#0072b2")
    ax.set(title="EU+EFTA+UK unabated BF fleet", ylabel="Mt/a", ylim=(0, None))
    ax.legend()
    ax = axes[0, 1]
    bottom = np.zeros(len(annual))
    categories = [("input_data", "Input-clock end of life", "#aaaaaa"), ("pam", "Model-origin closure", "#d55e00")]
    for source, label, color in categories:
        selected = closures[closures.source.eq(source)]
        values = selected.groupby("year").old_capacity_t.sum().reindex(annual.index, fill_value=0) / 1e6
        total = selected.old_capacity_t.sum() / 1e6
        ax.bar(annual.index, values, bottom=bottom, label=f"{label}: {total:.1f} Mt/a", color=color)
        bottom += values.to_numpy()
    ax.set(title="Closure events by recorded origin", ylabel="Nameplate capacity closed [Mt/a]")
    ax.legend(fontsize=9)
    ax = axes[1, 0]
    ax.plot(
        annual.index, annual.global_iron_price_usd_t, label="Actual global iron price", color="black", linestyle=":"
    )
    ax.plot(
        annual.index,
        annual.price_without_identified_buffer_usd_t,
        label="Price reference excluding identified buffer",
        color="#777777",
        linestyle="--",
    )
    identified = annual.identified_price_buffer_usd_t.notna()
    if identified.any():
        ax.fill_between(
            annual.index,
            annual.price_without_identified_buffer_usd_t,
            annual.global_iron_price_usd_t,
            where=identified,
            color="#e69f00",
            alpha=0.2,
            label=f"Identified scarcity buffer (${config['iron_price_buffer']:g}/t)",
            interpolate=False,
        )
    ax.plot(annual.index, annual.bf_cost_usd_t, label="EU BF reported cost (output-weighted)", color="#0072b2")
    ax.set(title="Market price, identified scarcity buffer and EU BF cost", ylabel="USD/t iron")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    for source, label, color in categories:
        selected = closures[closures.source.eq(source)]
        ax.scatter(
            selected.year,
            selected.prior_historic_balance_usd_per_t_capacity,
            s=selected.old_capacity_t / 1e6 * 28,
            label=label,
            color=color,
            alpha=0.75,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(title="Cumulative balance before closure (not NPV)", ylabel="USD/t nameplate capacity")
    ax.legend(fontsize=9)
    for ax in axes.flat:
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)
        ax.set_xlabel("Year")
    fig.suptitle(f"European BF exit evidence · {info['scenario_title']} · {info['variant']}", fontsize=16)
    fig.text(
        0.5,
        0.02,
        "Closure origin distinguishes input-clock expiry from model-origin events; it does not identify the financial trigger.\n"
        "Model closure rules include accumulated losses, non-positive renovation NPV and insufficient renovation funds. Closure NPVs are not exported.\n"
        "Balances are the latest snapshot strictly before closure; bubble area scales with capacity. Positive past earnings do not establish future viability.\n"
        "Orange shading identifies a price buffer only where price reconciles exactly with the saved cost-curve boundary plus the configured buffer.\n"
        "Reported costs include fixed costs and debt service; annual dispatch uses a different objective. Surviving-fleet averages do not measure exit causality.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 0.95))
    save_figure(fig, stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
