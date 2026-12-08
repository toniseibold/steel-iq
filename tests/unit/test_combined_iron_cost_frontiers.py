import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.combined_iron_cost_frontiers import (
    allocate_iron_support,
    average_cost,
    costed_deliveries,
)


@pytest.fixture
def deliveries():
    plants = pd.DataFrame(
        [
            dict(
                furnace_group_id="foreign",
                product="iron",
                iso3="CHN",
                technology="DRI",
                chosen_reductant="hydrogen",
                unit_production_cost=500,
            ),
            dict(
                furnace_group_id="domestic",
                product="iron",
                iso3="AUT",
                technology="BF+CCS",
                chosen_reductant="coke+bio_pci",
                unit_production_cost=700,
            ),
            dict(
                furnace_group_id="steel",
                product="steel",
                iso3="DEU",
                technology="EAF",
                chosen_reductant=None,
                unit_production_cost=900,
            ),
        ]
    )
    trade = pd.DataFrame(
        [
            dict(
                source_id="foreign",
                destination_id="steel",
                commodity="hbi_high",
                allocated_volume=2.0,
                allocation_cost=9999,
            ),
            dict(
                source_id="domestic",
                destination_id="steel",
                commodity="pig_iron",
                allocated_volume=1.0,
                allocation_cost=9999,
            ),
        ]
    )
    charges = pd.DataFrame(
        [dict(kind="charge", from_name="foreign", to_name="steel", commodity="hbi_high", adjustment_usd_t=100)]
    )
    transport = pd.Series(
        [30.0, 5.0], index=pd.MultiIndex.from_tuples([("CHN", "DEU", "hbi_high"), ("AUT", "DEU", "pig_iron")])
    )
    return plants, trade, charges, transport


def test_whole_volume_weighting_and_no_allocation_cost_double_count(deliveries):
    plants, trade, charges, transport = deliveries
    # Multiple feedstock rows must not duplicate a furnace's physical deliveries.
    plants = pd.concat([plants, plants])
    flows = costed_deliveries(plants, trade, charges, transport, "dri", "global")
    result = average_cost(flows)
    assert result["iron_supplied_t"] == 3
    assert result["average_plant_cost_usd_t"] == pytest.approx(1700 / 3)
    assert result["average_cbam_cost_usd_t"] == pytest.approx(200 / 3)
    assert result["average_transport_cost_usd_t"] == pytest.approx(65 / 3)
    assert result["average_supplied_cost_usd_t"] == pytest.approx(655)
    assert result["average_supplied_cost_excluding_cbam_usd_t"] == pytest.approx(1765 / 3)
    assert result["total_supplied_cost_excluding_cbam_usd"] == pytest.approx(1765)


def test_hydrogen_imports_also_include_recorded_cbam(deliveries):
    plants, trade, charges, transport = deliveries
    result = average_cost(costed_deliveries(plants, trade, charges, transport, "h2_dri", "global"))
    assert result["iron_supplied_t"] == 2
    assert result["average_supplied_cost_usd_t"] == 630


def test_eu_curve_excludes_foreign_iron(deliveries):
    plants, trade, charges, transport = deliveries
    result = average_cost(costed_deliveries(plants, trade, charges, transport, "dri", "eu"))
    assert result["iron_supplied_t"] == 1
    assert result["imported_iron_t"] == 0
    assert result["average_supplied_cost_usd_t"] == 705


def test_missing_import_cbam_entry_fails_instead_of_assuming_zero(deliveries):
    plants, trade, charges, transport = deliveries
    with pytest.raises(ValueError, match="lack a CBAM ledger entry"):
        costed_deliveries(plants, trade, charges.iloc[:0], transport, "dri", "global")


def test_missing_transport_uses_model_fallback_and_is_flagged(deliveries):
    plants, trade, charges, transport = deliveries
    result = average_cost(costed_deliveries(plants, trade, charges, transport.iloc[:0], "dri", "global"))
    assert result["transport_missing_arcs"] == 2
    assert result["average_transport_cost_usd_t"] == 0


def test_iron_support_follows_fraction_of_furnace_production_delivered():
    flows = pd.DataFrame({"source_id": ["forced", "forced", "commercial", "retired"], "allocated_volume": [2, 1, 4, 1]})
    production = pd.Series({"forced": 10, "commercial": 4, "retired": 1})
    projects = pd.DataFrame(
        {
            "furnace_group_id": ["forced", "retired", "steel", "idle"],
            "product": ["iron", "iron", "steel", "iron"],
            "operation_start_year": [2035, 2025, 2045, 2045],
            "support_end_year_exclusive": [2055, 2045, 2065, 2065],
            "annualized_support_usd_per_year": [100, 40, 75, 120],
        }
    )
    statuses = pd.Series({"forced": "operating", "retired": "closed", "steel": "operating", "idle": "operating"})

    costed = allocate_iron_support(flows, production, projects, 2050, statuses)

    assert costed.iron_support_usd_t.tolist() == [10, 10, 0, 0]
    assert (costed.allocated_volume * costed.iron_support_usd_t).sum() == 30
