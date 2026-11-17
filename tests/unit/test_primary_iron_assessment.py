import csv
from dataclasses import asdict
from types import SimpleNamespace as NS

import pytest

from steelo.domain.carbon_border import carbon_border_adjustment
from steelo.primary_iron.assessment import (
    capacity_screen,
    export_candidate_screen,
    export_capacity_screen,
)
from steelo.primary_iron.config import PrimaryIronAssessmentConfig


def furnace(
    capacity,
    *,
    start=2020,
    end=2060,
    status="operating",
    reductant="natural_gas",
    product="iron",
):
    return NS(
        capacity=capacity,
        technology=NS(name="DRI", product=product),
        chosen_reductant=reductant,
        status=status,
        lifetime=NS(time_frame=NS(start=start, end=end)),
    )


def make_bus(tmp_path, *, enabled=True):
    cfg = NS(
        primary_iron_assessment=PrimaryIronAssessmentConfig(enabled=enabled),
        output_dir=tmp_path,
        end_year=2040,
        capacity_limit=0.8,
        consideration_time=3,
        construction_time=4,
    )
    centers = [
        NS(
            demand_center_id=iso,
            center_of_gravity=NS(iso3=iso),
            demand_by_year=dict.fromkeys(range(2025, 2041), amount),
        )
        for iso, amount in [("DEU", 60), ("GBR", 20), ("LIE", 20), ("CHN", 900)]
    ]
    plants = [
        NS(location=NS(iso3="DEU"), furnace_groups=[furnace(5, end=2031)]),
        NS(
            location=NS(iso3="SAU"),
            furnace_groups=[furnace(10, start=2032, status="construction", reductant="hydrogen")],
        ),
        NS(location=NS(iso3="CHN"), furnace_groups=[furnace(1000, status="considered")]),
        NS(location=NS(iso3="FRA"), furnace_groups=[furnace(1000, product="steel")]),
    ]
    return NS(
        env=NS(year=2025, config=cfg),
        uow=NS(
            plants=NS(list=lambda: plants),
            repository=NS(demand_centers=NS(list=lambda: centers)),
        ),
    )


@pytest.mark.parametrize("share", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_share(share):
    with pytest.raises(ValueError, match="demand_share"):
        PrimaryIronAssessmentConfig(demand_share=share)


def test_config_ramp_and_serialization():
    cfg = PrimaryIronAssessmentConfig(demand_share=0.2, ramp_years=4)
    assert cfg.share_in_year(2029) == 0
    assert cfg.share_in_year(2030) == 0
    assert cfg.share_in_year(2032) == 0.1
    assert cfg.share_in_year(2040) == 0.2
    assert asdict(cfg)["demand_share"] == 0.2
    assert PrimaryIronAssessmentConfig().demand_share == 0.10


def test_capacity_screen_accounts_for_geography_lifecycle_and_ordinary_lead_time(
    tmp_path,
):
    bus = make_bus(tmp_path)
    rows = {row["target_year"]: row for row in capacity_screen(bus)}
    assert rows[2030]["known_steel_demand_t"] == 100  # UK and Liechtenstein included
    assert rows[2030]["required_primary_iron_t"] == pytest.approx(11)
    assert rows[2030]["eu_gross_supply_upper_bound_t"] == 4
    assert rows[2030]["row_gross_supply_upper_bound_t"] == 0
    assert rows[2030]["global_capacity_gap_lower_bound_t"] == pytest.approx(7)
    assert rows[2031]["eu_gross_supply_upper_bound_t"] == 0
    assert rows[2032]["global_h2_supply_upper_bound_t"] == 8
    assert rows[2032]["global_capacity_gap_lower_bound_t"] == pytest.approx(3)
    assert rows[2032]["new_candidate_can_operate"] is False
    assert rows[2033]["new_candidate_can_operate"] is True
    bus.env.config.primary_iron_assessment.demand_share = 0.2
    assert capacity_screen(bus)[5]["required_primary_iron_t"] == pytest.approx(22)


def test_missing_future_demand_is_not_silently_zero(tmp_path):
    bus = make_bus(tmp_path)
    del bus.uow.repository.demand_centers.list()[0].demand_by_year[2030]
    row = capacity_screen(bus)[5]
    assert row["demand_complete"] is False
    assert row["required_primary_iron_t"] is None
    assert row["global_capacity_gap_lower_bound_t"] is None
    assert row["missing_demand_centers"] == "DEU"


def test_disabled_is_noop_and_year_exports_are_idempotent(tmp_path):
    bus = make_bus(tmp_path, enabled=False)
    export_capacity_screen(bus)
    assert list(tmp_path.iterdir()) == []
    bus.env.config.primary_iron_assessment.enabled = True
    export_capacity_screen(bus)
    export_capacity_screen(bus)
    path = tmp_path / "data/primary_iron_assessment/capacity_screen_2025.csv"
    with path.open() as handle:
        assert len(list(csv.DictReader(handle))) == 16
    assert bus.uow.plants.list()[0].furnace_groups[0].status == "operating"


def test_candidate_reports_future_demand_without_relabelling_baseline_npv(tmp_path):
    bus = make_bus(tmp_path)
    candidates = [{"operation_start_year": 2033, "npv_usd": -100, "iso3": "SAU"}]
    export_candidate_screen(bus, candidates)
    with (tmp_path / "data/primary_iron_assessment/h2_candidates_2025.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["required_primary_iron_at_operation_t"]) == pytest.approx(11)
    assert row["valuation_basis"] == "baseline_product_market_not_destination_cbam"
    assert row["missed_investment_proven"] == "False"
    assert "valuation_basis" not in candidates[0]


def test_border_charge_changes_delivered_ranking_without_assuming_producer_revenue():
    grey_charge = carbon_border_adjustment(
        embedded_emissions=1.5,
        carbon_paid=0,
        destination_price=400,
        destination_covered=True,
    )
    green_charge = carbon_border_adjustment(
        embedded_emissions=0.1,
        carbon_paid=0,
        destination_price=400,
        destination_covered=True,
    )
    assert grey_charge == 600
    assert green_charge == 40
    assert 400 + grey_charge > 650 + green_charge  # Delivered costs favour green.


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, 400),
        ({"exempt": True}, 0),
        ({"destination_covered": False}, 0),
        ({"carbon_paid": 900}, 0),
        ({"carbon_paid": 900, "source_covered": True, "export_rebates": True}, -300),
    ],
)
def test_border_charge_credit_and_exemptions(overrides, expected):
    args = {
        "embedded_emissions": 1.5,
        "carbon_paid": 200,
        "destination_price": 400,
        "destination_covered": True,
    }
    assert carbon_border_adjustment(**(args | overrides)) == expected
