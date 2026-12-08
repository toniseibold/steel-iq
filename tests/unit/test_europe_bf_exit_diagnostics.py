import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.europe_bf_exit_diagnostics import (
    prepare_exit_data,
    reconcile_price_buffer,
)


def test_exit_diagnostic_excludes_stale_closed_output_and_uses_prior_balance():
    first = dict(
        year=2025,
        furnace_group_id="a",
        iso3="DEU",
        technology="BF",
        status="operating",
        capacity=1e6,
        production=9e5,
        unit_production_cost=400,
        furnace_group_profit_and_loss=2e8,
    )
    closed = dict(first, year=2026, status="closed", furnace_group_profit_and_loss=-1e9)
    # Feedstock rows repeat furnace metadata in the source export.
    data = pd.DataFrame([first, first, closed, closed])
    motions = pd.DataFrame(
        [
            dict(
                year=2026,
                kind="close",
                source="pam",
                old_technology="BF",
                geo_key="DEU",
                furnace_group_id="a",
                old_capacity_t=1e6,
            )
        ]
    )
    annual, closures = prepare_exit_data(data, motions, ["operating"])
    assert annual.loc[2025, "production_t"] == 9e5
    assert annual.loc[2026, "production_t"] == 0
    assert pd.isna(annual.loc[2026, "bf_cost_usd_t"])
    assert closures.iloc[0].prior_snapshot_year == 2025
    assert closures.iloc[0].prior_historic_balance_usd_per_t_capacity == pytest.approx(200)
    assert "reason not exported" in closures.iloc[0].closure_evidence


def test_no_closures_is_valid():
    data = pd.DataFrame(
        [
            dict(
                year=2025,
                furnace_group_id="a",
                iso3="CHN",
                technology="BF",
                status="operating",
                capacity=1e6,
                production=9e5,
                unit_production_cost=300,
                furnace_group_profit_and_loss=0,
            )
        ]
    )
    motions = pd.DataFrame(
        columns=["year", "kind", "source", "old_technology", "geo_key", "furnace_group_id", "old_capacity_t"]
    )
    annual, closures = prepare_exit_data(data, motions, ["operating"])
    assert annual.loc[2025, "capacity_t"] == 0
    assert closures.empty


def test_price_buffer_requires_exact_reconciliation_and_no_pegging():
    data = pd.DataFrame(
        [
            dict(
                year=y,
                furnace_group_id=str(i),
                product="iron",
                status="operating",
                production=900000,
                capacity=1000000,
                unit_production_cost=cost,
            )
            for y in [2054, 2055]
            for i, cost in enumerate([300, 400])
        ]
    )
    prices = pd.DataFrame({"iron_price_usd_per_t": [400, 500]}, index=[2054, 2055])
    config = dict(
        active_statuses=["operating"],
        capacity_limit=0.95,
        iron_market_clearing_share=0.95,
        iron_price_buffer=200,
        peg_iron_to_steel_price=False,
    )
    result = reconcile_price_buffer(data, prices, config)
    assert pd.isna(result.loc[2054, "identified_price_buffer_usd_t"])
    assert result.loc[2054, "price_without_identified_buffer_usd_t"] == 400
    assert result.loc[2055, "identified_price_buffer_usd_t"] == 200
    assert result.loc[2055, "price_without_identified_buffer_usd_t"] == 300
    pegged = reconcile_price_buffer(data, prices, dict(config, peg_iron_to_steel_price=True))
    assert pegged.identified_price_buffer_usd_t.isna().all()
    assert pegged.loc[2055, "price_without_identified_buffer_usd_t"] == 500
