import numpy as np
import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.regional_ironmaking_cost_breakdown import (
    BROAD,
    COMPONENTS,
    EU,
    MATERIAL,
    PREFIX,
    decompose,
    summarise,
)


def ledger():
    first = dict(
        year=2050,
        furnace_group_id="a",
        product="iron",
        region="Europe",
        iso3="DEU",
        technology="BF+CCS",
        chosen_reductant="coke",
        status="operating",
        capacity=1e6,
        production=5e5,
        unit_production_cost=201.0,
        unit_vopex=180.0,
        unit_fopex=30.0,
        unit_debt_repayment=10.0,
        unit_secondary_output_costs=-10.0,
        unit_carbon_cost=-4.0,
        unit_subsidy_opex=5.0,
    )
    second = dict(
        first,
        furnace_group_id="b",
        iso3="CHN",
        region="China",
        technology="DRI+CCS",
        chosen_reductant="natural_gas",
        capacity=2e6,
        production=8e5,
        unit_production_cost=270.0,
        unit_vopex=210.0,
        unit_fopex=40.0,
        unit_debt_repayment=20.0,
        unit_secondary_output_costs=0.0,
        unit_carbon_cost=0.0,
        unit_subsidy_opex=0.0,
    )
    return pd.DataFrame(
        [
            {
                **first,
                "feedstock": "io_low",
                MATERIAL: 100.0,
                PREFIX + "electricity": 15.0,
                PREFIX + "bf_gas": -5.0,
                PREFIX + "demand_share_pct": 1.1,
            },
            {
                **first,
                "feedstock": "io_high",
                MATERIAL: 60.0,
                PREFIX + "electricity": 5.0,
                PREFIX + "bf_gas": -5.0,
                PREFIX + "demand_share_pct": 0.5,
            },
            {
                **second,
                "feedstock": "io_high",
                MATERIAL: 200.0,
                PREFIX + "electricity": 10.0,
                PREFIX + "bf_gas": 0.0,
                PREFIX + "demand_share_pct": 1.2,
            },
        ]
    )


def test_feedstock_components_sum_once_and_both_ledgers_reconcile():
    result = decompose(ledger(), ["operating"], 0.95).set_index("furnace_group_id")
    assert len(result) == 2
    assert result.loc["a", "metallic_charge"] == 160
    assert result.loc["a", "electricity"] == 20
    assert result.loc["a", "other_process_net"] == -10
    assert result.loc["a", "fixed_opex"] == 30  # Not repeated for each feedstock.
    assert result.loc["a", "carbon_cost"] == -4  # Keep the booked carbon credit.
    assert result.loc["a", "opex_subsidy"] == -5
    assert result.loc["a", "metallic_io_low_usd_t"] == 100
    assert result.loc["b", "technology_route"] == "DRI+CCS (natural gas)"
    np.testing.assert_allclose(result[list(COMPONENTS)].sum(axis=1), result.unit_production_cost)
    np.testing.assert_allclose(result[list(BROAD)].sum(axis=1), result.unit_production_cost)


def test_screens_separate_closed_small_and_low_utilisation_furnaces():
    data = ledger()
    data.loc[data.furnace_group_id.eq("a"), "status"] = "closed"
    data.loc[data.furnace_group_id.eq("b"), "production"] = 6e5  # Exactly 30%, below strict >30%.
    result = decompose(data, ["operating"], 0.95)
    assert not result.engine_screen.any()
    assert result.viewer_screen.all()
    data = ledger()
    data.loc[data.furnace_group_id.eq("a"), ["capacity", "production"]] = [1e5, 5e4]
    result = decompose(data, ["operating"], 0.95).set_index("furnace_group_id")
    assert not result.loc["a", "engine_screen"]  # Exactly 50 kt is not >50 kt.


def test_bad_or_duplicated_breakdown_is_rejected():
    data = ledger()
    data.loc[0, MATERIAL] += 0.01
    with pytest.raises(ValueError, match="reconcile"):
        decompose(data, ["operating"], 0.95)
    with pytest.raises(ValueError, match="Duplicate"):
        decompose(pd.concat([ledger(), ledger().iloc[[0]]]), ["operating"], 0.95)


def test_weights_and_empty_region_cells_are_explicit():
    data = ledger()
    data["iso3"] = "DEU"
    frame = decompose(data, ["operating"], 0.95)
    frame["scenario"], frame["scenario_index"], frame["scenario_title"] = "test", 0, "E-W"
    frame["variant"], frame["in_overview"] = "Standard", True
    means = summarise(frame)
    group = means[means.population.eq("engine_screen") & means.region.eq(EU)].set_index("weighting")
    assert group.loc["capacity", "unit_production_cost"] == pytest.approx((201 + 270 * 2) / 3)
    assert group.loc["production", "unit_production_cost"] == pytest.approx((201 * 0.5 + 270 * 0.8) / 1.3)
    assert group.loc["equal_furnace", "unit_production_cost"] == pytest.approx((201 + 270) / 2)
    # One region only has off-curve snapshots: retain its empty means, not zeros.
    frame.loc[frame.furnace_group_id.eq("b"), "region"] = "China"
    frame.loc[frame.furnace_group_id.eq("b"), "engine_screen"] = False
    means = summarise(frame)
    empty = means[means.region.eq("China") & means.population.eq("engine_screen")]
    assert empty.n_furnaces.eq(0).all()
    assert empty.unit_production_cost.isna().all()


def test_an_entirely_empty_engine_screen_keeps_missing_means():
    frame = decompose(ledger(), ["operating"], 0.95)
    frame["engine_screen"] = False
    frame["scenario"], frame["scenario_index"], frame["scenario_title"] = "test", 0, "E-W"
    frame["variant"], frame["in_overview"] = "Standard", True
    means = summarise(frame)
    absent = means[means.population.eq("engine_screen")]
    assert absent.n_furnaces.eq(0).all()
    assert absent.unit_production_cost.isna().all()
    assert means[means.population.eq("viewer_screen")].n_furnaces.sum() > 0
