from pathlib import Path

import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.analysis_scope import EUROPE_ANALYSIS_LABEL
from steelo.adapters.dataprocessing.postprocessing.world_scenario_analysis import (
    COMMODITY_COLOURS,
    SCENARIO_GRID_ORDER,
    SCENARIO_GRID_POSITION,
    ScenarioRun,
    _fixed_colours,
    aggregate_trade,
    calculate_production_metrics,
    calculate_global_iron_production_by_technology,
    plot_global_iron_production_by_technology,
)


def test_shared_scenario_grid_uses_requested_row_major_order():
    assert SCENARIO_GRID_ORDER == (
        12,
        14,
        13,
        15,
        4,
        6,
        5,
        7,
        8,
        10,
        9,
        11,
        0,
        2,
        1,
        3,
    )
    assert SCENARIO_GRID_POSITION[0] == (3, 0)
    assert SCENARIO_GRID_POSITION[10] == (2, 1)
    assert SCENARIO_GRID_POSITION[5] == (1, 2)
    assert SCENARIO_GRID_POSITION[15] == (0, 3)


def test_aggregate_trade_uses_external_flows_and_signed_balances():
    trade = pd.DataFrame(
        [
            {
                "source_continent": "Europe",
                "destination_continent": "Asia",
                "commodity": "steel",
                "allocated_volume": 3_000_000.0,
                "source_tech": "EAF",
            },
            {
                "source_continent": "Asia",
                "destination_continent": "Europe",
                "commodity": "steel",
                "allocated_volume": 2_000_000.0,
                "source_tech": "BOF",
            },
            {
                "source_continent": "Europe",
                "destination_continent": "Europe",
                "commodity": "steel",
                "allocated_volume": 4_000_000.0,
                "source_tech": "EAF",
            },
        ]
    )

    flows, balances, production = aggregate_trade(trade, "steel")

    assert flows["volume_t"].sum() == 5_000_000.0
    europe = balances[balances["continent"] == "Europe"].set_index("direction")["volume_t"]
    assert europe["outgoing"] == 3_000_000.0
    assert europe["incoming"] == -2_000_000.0
    assert production["volume_t"].sum() == 9_000_000.0


def test_commodity_colours_do_not_change_when_other_categories_are_absent():
    all_colours = _fixed_colours(["io_high", "io_mid", "io_low"], COMMODITY_COLOURS)
    subset_colours = _fixed_colours(["io_high", "io_low"], COMMODITY_COLOURS)

    assert subset_colours["io_high"] == all_colours["io_high"] == "#e31a1c"
    assert subset_colours["io_low"] == all_colours["io_low"] == "#fcae91"


def test_intermediate_trade_keeps_green_and_grey_routes_separate():
    trade = pd.DataFrame(
        [
            {
                "source_continent": "Europe",
                "destination_continent": "Asia",
                "commodity": "hbi_high",
                "carbon_route": "green",
                "allocated_volume": 3.0,
            },
            {
                "source_continent": "Europe",
                "destination_continent": "Asia",
                "commodity": "hbi_high",
                "carbon_route": "grey",
                "allocated_volume": 2.0,
            },
        ]
    )

    flows, balances, _production = aggregate_trade(trade, "intermediates")

    assert set(flows["carbon_route"]) == {"green", "grey"}
    assert set(balances["carbon_route"]) == {"green", "grey"}


def test_metrics_are_production_weighted_and_do_not_duplicate_feedstocks(tmp_path: Path):
    rows = [
        {
            "year": 2050,
            "iso3": "DEU",
            "furnace_group_id": "eu",
            "product": "steel",
            "production": 100.0,
            "unit_production_cost": 500.0,
            "emissions_rs-inspired_direct_ghg": 100.0,
            "emissions_rs-inspired_indirect_ghg": 50.0,
        },
        {
            "year": 2050,
            "iso3": "DEU",
            "furnace_group_id": "eu",
            "product": "steel",
            "production": 100.0,
            "unit_production_cost": 500.0,
            "emissions_rs-inspired_direct_ghg": 100.0,
            "emissions_rs-inspired_indirect_ghg": 50.0,
        },
        {
            "year": 2050,
            "iso3": "USA",
            "furnace_group_id": "global",
            "product": "steel",
            "production": 300.0,
            "unit_production_cost": 700.0,
            "emissions_rs-inspired_direct_ghg": 600.0,
            "emissions_rs-inspired_indirect_ghg": 300.0,
        },
    ]
    plants_csv = tmp_path / "post_processed_test.csv"
    pd.DataFrame(rows).to_csv(plants_csv, index=False)
    run = ScenarioRun(0, "E-W", tmp_path, plants_csv)

    result = calculate_production_metrics(run, [2050])
    eu = result[result["scope"] == EUROPE_ANALYSIS_LABEL].iloc[0]
    global_row = result[result["scope"] == "Global"].iloc[0]

    assert eu["carbon_intensity_tco2e_per_t"] == pytest.approx(1.5)
    assert eu["average_production_cost_usd_per_t"] == pytest.approx(500.0)
    assert global_row["carbon_intensity_tco2e_per_t"] == pytest.approx(1050.0 / 400.0)
    assert global_row["average_production_cost_usd_per_t"] == pytest.approx(650.0)


def test_global_iron_routes_count_physical_output_once_and_keep_ccs_and_reductants(tmp_path):
    rows = [
        dict(
            year=2025,
            furnace_group_id="eu-bf",
            iso3="DEU",
            product="iron",
            technology="BF",
            chosen_reductant="coke+pci",
            production=100e6,
        ),
        dict(
            year=2025,
            furnace_group_id="eu-bf",
            iso3="DEU",
            product="iron",
            technology="BF",
            chosen_reductant="coke+pci",
            production=100e6,
        ),
        dict(
            year=2025,
            furnace_group_id="row-bf",
            iso3="CHN",
            product="iron",
            technology="BF",
            chosen_reductant="coke+pci",
            production=200e6,
        ),
        dict(
            year=2030,
            furnace_group_id="gas",
            iso3="USA",
            product="iron",
            technology="DRI",
            chosen_reductant="natural_gas",
            production=20e6,
        ),
        dict(
            year=2030,
            furnace_group_id="ccs",
            iso3="USA",
            product="iron",
            technology="DRI+CCS",
            chosen_reductant="natural_gas",
            production=30e6,
        ),
        dict(
            year=2030,
            furnace_group_id="h2",
            iso3="AUS",
            product="iron",
            technology="DRI",
            chosen_reductant="hydrogen",
            production=50e6,
        ),
        dict(
            year=2030,
            furnace_group_id="steel",
            iso3="DEU",
            product="steel",
            technology="EAF",
            chosen_reductant=None,
            production=999e6,
        ),
        dict(
            year=2060,
            furnace_group_id="eu-bf",
            iso3="DEU",
            product="iron",
            technology="BF",
            chosen_reductant="coke+pci",
            production=0,
        ),
    ]
    path = tmp_path / "plants.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    result = calculate_global_iron_production_by_technology(ScenarioRun(0, "E-W", tmp_path, path))
    routes = result.set_index(["year", "technology_route"])
    assert routes.loc[(2025, "BF"), "production_mt"] == pytest.approx(300)
    assert routes.loc[(2025, "BF"), "furnace_groups"] == 2
    assert routes.loc[(2030, "DRI (natural gas)"), "production_mt"] == pytest.approx(20)
    assert routes.loc[(2030, "DRI+CCS (natural gas)"), "production_mt"] == pytest.approx(30)
    assert routes.loc[(2030, "DRI (hydrogen)"), "production_share_pct"] == pytest.approx(50)
    assert result.groupby("year")["production_mt"].sum().to_dict() == {2025: 300, 2030: 100, 2060: 0}
    assert pd.isna(routes.loc[(2060, "BF"), "production_share_pct"])


def test_global_iron_without_reductants_still_counts_production(tmp_path):
    path = tmp_path / "plants.csv"
    pd.DataFrame([dict(year=2060, furnace_group_id="dri", product="iron", technology="DRI", production=5e6)]).to_csv(
        path, index=False
    )
    result = calculate_global_iron_production_by_technology(ScenarioRun(1, "EC-W", tmp_path, path)).iloc[0]
    assert result["technology_route"] == "DRI (unknown reductant)"
    assert result["production_mt"] == pytest.approx(5)
    assert result["scenario_index"] == 1


def test_global_iron_matrix_uses_annual_stacked_bars_in_shared_scenario_order(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    data = pd.DataFrame(
        [
            dict(
                scenario_index=index, year=year, technology_route=route, production_t=volume * 1e6, production_mt=volume
            )
            for index in [0, 12]
            for year in [2025, 2060]
            for route, volume in [("BF", 300), ("DRI (hydrogen)", 100), ("DRI+CCS (natural gas)", 50)]
        ]
    )
    plot_global_iron_production_by_technology(data, tmp_path / "matrix.png")
    figure = figures[0]
    assert figure.axes[0].get_title() == "E-WCS"
    assert figure.axes[12].get_title() == "E-W"
    assert "unavailable" in figure.axes[1].get_title()
    for axis in (figure.axes[0], figure.axes[12]):
        assert sum(patch.get_height() for patch in axis.patches) == pytest.approx(900)
        assert max(patch.get_y() + patch.get_height() for patch in axis.patches) == pytest.approx(450)
        assert any(patch.get_hatch() == "///" for patch in axis.patches)
        assert 2060 in axis.get_xticks()
    assert {text.get_text() for text in figure.legends[0].get_texts()} == {
        "BF",
        "DRI (hydrogen)",
        "DRI+CCS (natural gas)",
    }
