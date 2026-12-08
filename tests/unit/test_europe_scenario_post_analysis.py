from pathlib import Path

import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.europe_scenario_post_analysis import (
    ScenarioInput,
    _europe_iso3,
    _iron_steel_equivalent_by_year,
    _steel_origin_by_year,
    aggregate_trade_partners,
    calculate_primary_iron_self_sufficiency,
    add_primary_steel_demand_coverage,
    collect_europe_trade,
    discover_scenario_inputs,
    load_europe_steel_demand,
    load_europe_technology_portfolio,
    build_parser,
    plot_net_trade_matrix,
    plot_trade_partner_matrix,
    plot_production_matrices,
    plot_primary_iron_self_sufficiency_matrix,
)


def test_europe_scope_does_not_expand_from_model_region(tmp_path: Path):
    path = tmp_path / "post_processed_test.csv"
    pd.DataFrame(
        [
            {"iso3": "DEU", "region": "Europe"},
            {"iso3": "GBR", "region": "Europe"},
            {"iso3": "SRB", "region": "Europe"},
        ]
    ).to_csv(path, index=False)
    scenario = ScenarioInput(0, "E-W", "primary", tmp_path, path)

    scope = _europe_iso3(scenario)

    assert {"DEU", "GBR"} <= scope
    assert "SRB" not in scope


def test_scenarios_only_use_supplied_results_directory_and_missing_run_is_skipped(tmp_path: Path):
    primary = tmp_path / "250USD"
    other_results = tmp_path / "180USD"
    for root, index in ((primary, 0), (primary, 1), (other_results, 2)):
        run = root / f"master_input_{index}" / "sim_1"
        (run / "TM").mkdir(parents=True)
        pd.DataFrame([{"year": 2050}]).to_csv(run / "post_processed_test.csv", index=False)

    scenarios = discover_scenario_inputs(primary, skip_runs=[11])

    assert [(item.index, item.title, item.source) for item in scenarios] == [
        (0, "E-W", "primary"),
        (1, "EC-W", "primary"),
    ]


def test_primary_secondary_split_conserves_furnace_production(tmp_path: Path):
    rows = [
        {
            "year": 2050,
            "region": "Europe",
            "iso3": "DEU",
            "furnace_group_id": "fg1",
            "product": "steel",
            "production": 100.0,
            "feedstock": "scrap",
            "demand": 30.0,
        },
        {
            "year": 2050,
            "region": "Europe",
            "iso3": "DEU",
            "furnace_group_id": "fg1",
            "product": "steel",
            "production": 100.0,
            "feedstock": "pig_iron",
            "demand": 70.0,
        },
    ]
    path = tmp_path / "plants.csv"
    pd.DataFrame(rows).to_csv(path, index=False)

    result = _steel_origin_by_year(path).iloc[0]

    assert result["steel_secondary_mt"] == pytest.approx(30.0 / 1e6)
    assert result["steel_primary_mt"] == pytest.approx(70.0 / 1e6)
    assert result["steel_primary_mt"] + result["steel_secondary_mt"] == pytest.approx(100.0 / 1e6)


def _trade_scenario(tmp_path):
    """Mixed US imports, scrap-only EU exports, and an untraceable import."""
    (tmp_path / "TM").mkdir()
    plants = []
    for year, scrap in ((2030, 25), (2060, 75)):
        for source, iso3, charges in (
            ("mixed", "USA", [("scrap", scrap), ("pig_iron", 100 - scrap), ("electricity", 999)]),
            ("recycled", "DEU", [("scrap", 100)]),
            ("virgin", "CAN", [("pig_iron", 100)]),
            ("no-inputs", "CAN", [("scrap", 0)]),
        ):
            for feedstock, demand in charges:
                plants.append(
                    dict(
                        year=year,
                        region="",
                        iso3=iso3,
                        furnace_group_id=source,
                        product="steel",
                        technology="EAF",
                        production=100,
                        feedstock=feedstock,
                        demand=demand,
                    )
                )
        pd.DataFrame(
            [
                dict(
                    commodity=commodity,
                    source_id=source,
                    source_location=f"Location(iso3='{country_from}')",
                    destination_location=f"Location(iso3='{country_to}')",
                    allocated_volume=volume,
                )
                for commodity, source, country_from, country_to, volume in (
                    ("steel", "mixed", "USA", "DEU", 8e6),
                    ("steel", "recycled", "DEU", "USA", 2e6),
                    ("steel", "virgin", "CAN", "DEU", 1e6),
                    ("steel", "missing", "CAN", "DEU", 3e6),
                    ("steel", "no-inputs", "CAN", "DEU", 4e6),
                    ("steel", "recycled", "DEU", "FRA", 99e6),
                    ("pig_iron", "virgin", "CAN", "DEU", 5e6),
                )
            ]
        ).to_csv(tmp_path / "TM" / f"steel_trade_allocations_{year}.csv", index=False)
    path = tmp_path / "plants.csv"
    pd.DataFrame(plants).to_csv(path, index=False)
    return ScenarioInput(0, "E-W", "primary", tmp_path, path)


def test_trade_origin_uses_source_charge_mix_in_each_year_and_preserves_totals(tmp_path):
    flows, totals = collect_europe_trade([_trade_scenario(tmp_path)])
    steel = totals[totals["commodity"].eq("steel")].set_index(["year", "steel_origin"])
    assert steel.loc[(2030, "secondary"), "imports_t"] == pytest.approx(2e6)
    assert steel.loc[(2060, "secondary"), "imports_t"] == pytest.approx(6e6)
    assert steel.loc[(2030, "primary"), "imports_t"] == pytest.approx(7e6)
    assert steel.loc[(2060, "primary"), "imports_t"] == pytest.approx(3e6)
    for year in (2030, 2060):
        annual = steel.loc[year]
        assert annual["imports_t"].sum() == pytest.approx(16e6)
        assert annual["exports_t"].sum() == pytest.approx(2e6)
        assert annual["net_imports_t"].sum() == pytest.approx(14e6)
        assert annual.loc["unknown", "imports_t"] == pytest.approx(7e6)
        assert annual.loc["secondary", "exports_t"] == pytest.approx(2e6)
        assert annual.loc["primary", "exports_t"] == pytest.approx(0)
    assert set(flows.loc[flows["commodity"].eq("pig_iron"), "steel_origin"]) == {"not_applicable"}


def test_trade_without_charge_data_is_unknown(tmp_path):
    scenario = _trade_scenario(tmp_path)
    plants = pd.read_csv(scenario.plants_csv).drop(columns=["demand", "feedstock"])
    plants.to_csv(scenario.plants_csv, index=False)
    flows, _ = collect_europe_trade([scenario])
    assert set(flows.loc[flows["commodity"].eq("steel"), "steel_origin"]) == {"unknown"}


def test_partner_threshold_applies_to_combined_primary_and_secondary_steel():
    flows = pd.DataFrame(
        [
            dict(
                scenario_index=0,
                scenario_title="E-W",
                year=2060,
                direction="import",
                country_from="USA",
                country_to="DEU",
                commodity="steel",
                steel_origin=origin,
                volume_t=0.6e6,
            )
            for origin in ("primary", "secondary")
        ]
    )
    partners = aggregate_trade_partners(flows)
    assert set(partners["country_plot"]) == {"USA"}
    assert set(partners["steel_origin"]) == {"primary", "secondary"}
    assert partners["volume_t"].sum() == pytest.approx(1.2e6)


def test_trade_plots_show_both_steel_shades_and_2060(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from matplotlib.colors import to_hex
    from steelo.adapters.dataprocessing.postprocessing.world_scenario_analysis import COMMODITY_COLOURS

    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    flows, totals = collect_europe_trade([_trade_scenario(tmp_path)])
    plot_net_trade_matrix(totals, [2030, 2040, 2050, 2060], tmp_path / "net.png")
    plot_trade_partner_matrix(aggregate_trade_partners(flows), 2060, tmp_path / "partners.png")
    for figure in figures:
        legend = {
            text.get_text(): handle
            for text, handle in zip(figure.legends[0].get_texts(), figure.legends[0].legend_handles)
        }
        assert to_hex(legend["Primary steel"].get_facecolor()) == COMMODITY_COLOURS["steel"]
        assert to_hex(legend["Secondary steel"].get_facecolor()) == "#bdbdbd"
        assert "Steel (unknown origin)" in legend
        assert any(tick.get_text() == "2060" for axis in figure.axes for tick in axis.get_xticklabels())


def test_default_analysis_horizon_includes_2060_and_production_has_extra_row(tmp_path, monkeypatch):
    from matplotlib.figure import Figure
    from steelo.adapters.dataprocessing.postprocessing.world_scenario_analysis import build_parser as world_parser

    args = build_parser().parse_args([str(tmp_path)])
    assert args.production_years == [2040, 2050, 2060]
    assert args.trade_years == [2030, 2040, 2050, 2060]
    assert 2060 in args.portfolio_years
    assert world_parser().parse_args([str(tmp_path)]).matrix_years == [2040, 2050, 2060]
    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    data = pd.DataFrame(
        [
            dict(year=year, x="E", y="W", iron_production_mt=1, steel_primary_mt=2, steel_secondary_mt=3)
            for year in args.production_years
        ]
    )
    plot_production_matrices(data, args.production_years, tmp_path / "production.png")
    assert sum("2060" in axis.get_title() for axis in figures[0].axes) == 3
    assert sum(bool(axis.get_title()) for axis in figures[0].axes) == 9


def test_load_europe_steel_demand_uses_fixed_scope_scenario_and_units(tmp_path: Path):
    workbook = tmp_path / "master.xlsx"
    rows = [
        ["Germany", "DEU", " Crude steel consumption for forming [kt] ", "BAU", "kt", 1_000.0, 1_100.0],
        ["United Kingdom", "GBR", "Crude steel consumption for forming [kt]", "BAU", "kt", 500.0, 600.0],
        ["Serbia", "SRB", "Crude steel consumption for forming [kt]", "BAU", "kt", 900.0, 900.0],
        ["Germany", "DEU", "Crude steel consumption for forming [kt]", "Other", "kt", 5_000.0, 5_000.0],
        ["Germany", "DEU", "Total available scrap", "BAU", "kt", 8_000.0, 8_000.0],
    ]
    pd.DataFrame(
        rows,
        columns=["Country", "ISO-3 code", "Metric", "Scenario", "Unit", 2030, 2040],
    ).to_excel(workbook, sheet_name="Demand and scrap availability", index=False)

    result = load_europe_steel_demand(workbook, [2030, 2040]).set_index("year")

    assert result.loc[2030, "steel_demand_mt"] == pytest.approx(1.5)
    assert result.loc[2040, "steel_demand_mt"] == pytest.approx(1.7)


def test_primary_iron_self_sufficiency_uses_iron_and_preserves_uncapped_ratio():
    production = pd.DataFrame(
        [
            {
                "scenario_index": 0,
                "scenario_title": "E-W",
                "year": 2030,
                "iron_production_mt": 45.0,
                "iron_steel_equivalent_mt": 40.0,
            },
            {
                "scenario_index": 0,
                "scenario_title": "E-W",
                "year": 2040,
                "iron_production_mt": 135.0,
                "iron_steel_equivalent_mt": 120.0,
            },
        ]
    )
    demand = pd.DataFrame(
        [
            {"year": 2030, "steel_demand_mt": 100.0},
            {"year": 2040, "steel_demand_mt": 100.0},
        ]
    )

    result = calculate_primary_iron_self_sufficiency(production, demand).set_index("year")

    assert result.loc[2030, "primary_iron_to_demand_ratio"] == pytest.approx(0.4)
    assert result.loc[2030, "primary_iron_self_sufficiency_pct"] == pytest.approx(40.0)
    assert result.loc[2040, "primary_iron_to_demand_ratio"] == pytest.approx(1.2)
    assert result.loc[2040, "primary_iron_self_sufficiency_pct"] == pytest.approx(100.0)


@pytest.mark.parametrize(
    "production_mt,imports_mt,exports_mt,demand_mt,production_pct,coverage_pct,available_ratio",
    [
        (60, 30, 10, 100, 60, 80, 0.8),
        (120, 20, 5, 100, 100, 100, 1.35),
        (10, 0, 30, 100, 10, 0, -0.2),
        (60, 30, 10, 0, None, None, None),
    ],
)
def test_primary_steel_demand_coverage_counts_finished_imports_and_removes_exports(
    production_mt, imports_mt, exports_mt, demand_mt, production_pct, coverage_pct, available_ratio
):
    base = pd.DataFrame(
        [dict(scenario_index=0, year=2060, steel_demand_mt=demand_mt, primary_iron_self_sufficiency_pct=20)]
    )
    production = pd.DataFrame([dict(scenario_index=0, year=2060, steel_primary_mt=production_mt)])
    trade = pd.DataFrame(
        [
            dict(
                scenario_index=0,
                year=2060,
                commodity=commodity,
                steel_origin=origin,
                imports_t=imports * 1e6,
                exports_t=exports * 1e6,
            )
            for commodity, origin, imports, exports in [
                ("steel", "primary", imports_mt, exports_mt),
                ("steel", "secondary", 40, 5),
                ("hbi_high", "not_applicable", 50, 0),
            ]
        ]
    )
    result = add_primary_steel_demand_coverage(base, production, trade).iloc[0]
    assert result["primary_iron_self_sufficiency_pct"] == 20
    assert result["primary_steel_production_mt"] == production_mt
    assert result["primary_steel_imports_mt"] == imports_mt
    assert result["primary_steel_exports_mt"] == exports_mt
    assert result["primary_steel_available_mt"] == production_mt + imports_mt - exports_mt
    for column, expected in [
        ("primary_steel_production_share_pct", production_pct),
        ("primary_steel_demand_coverage_pct", coverage_pct),
        ("primary_steel_available_to_demand_ratio", available_ratio),
    ]:
        if expected is None:
            assert pd.isna(result[column])
        else:
            assert result[column] == pytest.approx(expected)


def test_primary_steel_coverage_leaves_missing_or_unclassified_trade_unknown():
    base = pd.DataFrame([dict(scenario_index=0, year=year, steel_demand_mt=100) for year in [2040, 2050, 2060]])
    production = base[["scenario_index", "year"]].assign(steel_primary_mt=60)
    trade = pd.DataFrame(
        [
            dict(
                scenario_index=0,
                year=2040,
                commodity="hbi_high",
                steel_origin="not_applicable",
                imports_t=5e6,
                exports_t=0,
            ),
            dict(scenario_index=0, year=2050, commodity="steel", steel_origin="unknown", imports_t=5e6, exports_t=0),
        ]
    )
    result = add_primary_steel_demand_coverage(base, production, trade).set_index("year")
    assert result.loc[2040, "primary_steel_demand_coverage_pct"] == pytest.approx(60)
    assert pd.isna(result.loc[2050, "primary_steel_demand_coverage_pct"])
    assert pd.isna(result.loc[2060, "primary_steel_demand_coverage_pct"])
    assert result["primary_steel_production_share_pct"].eq(60).all()


def test_self_sufficiency_chart_contains_three_named_demand_share_lines(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    data = pd.DataFrame(
        [
            dict(
                scenario_index=0,
                year=2060,
                primary_iron_self_sufficiency_pct=20,
                primary_steel_production_share_pct=60,
                primary_steel_demand_coverage_pct=80,
            )
        ]
    )
    plot_primary_iron_self_sufficiency_matrix(data, tmp_path / "shares.png")
    axis = next(axis for axis in figures[0].axes if axis.lines)
    assert [line.get_ydata()[0] for line in axis.lines] == [20, 60, 80]
    assert len(figures[0].legends[0].get_texts()) == 3
    assert "imports" in figures[0].legends[0].get_texts()[2].get_text()


def test_iron_production_is_converted_to_steel_equivalent_by_route():
    rows = [
        {
            "year": 2050,
            "furnace_group_id": "bf",
            "technology": "BF",
            "production": 113.512,
            "feedstock": "io_high",
            "demand": 0.0,
        },
        {
            "year": 2050,
            "furnace_group_id": "dri-high",
            "technology": "DRI",
            "production": 117.0923,
            "feedstock": "io_high",
            "demand": 117.0923 * 1.357472,
        },
        {
            "year": 2050,
            "furnace_group_id": "dri-low",
            "technology": "DRI+CCS",
            "production": 145.5669,
            "feedstock": "io_low",
            "demand": 145.5669 * 1.350382,
        },
        {
            "year": 2050,
            "furnace_group_id": "electrolysis",
            "technology": "E-WIN",
            "production": 104.7573,
            "feedstock": "io_high",
            "demand": 0.0,
        },
    ]

    result = _iron_steel_equivalent_by_year(pd.DataFrame(rows)).iloc[0]

    assert result["iron_production_t"] == pytest.approx(480.9285)
    assert result["iron_steel_equivalent_t"] == pytest.approx(400.0)


def test_small_partner_flows_are_combined_as_rest():
    flows = pd.DataFrame(
        [
            {
                "scenario_index": 0,
                "scenario_title": "E-W",
                "year": 2050,
                "direction": "import",
                "country_from": "USA",
                "country_to": "DEU",
                "commodity": "steel",
                "volume_t": 2_000_000.0,
            },
            {
                "scenario_index": 0,
                "scenario_title": "E-W",
                "year": 2050,
                "direction": "import",
                "country_from": "CAN",
                "country_to": "DEU",
                "commodity": "steel",
                "volume_t": 400_000.0,
            },
            {
                "scenario_index": 0,
                "scenario_title": "E-W",
                "year": 2050,
                "direction": "import",
                "country_from": "MEX",
                "country_to": "DEU",
                "commodity": "steel",
                "volume_t": 600_000.0,
            },
        ]
    )

    result = aggregate_trade_partners(flows, threshold_t=1e6).set_index("country_plot")

    assert result.loc["USA", "volume_t"] == pytest.approx(2_000_000.0)
    assert result.loc["Rest", "volume_t"] == pytest.approx(1_000_000.0)


def test_technology_portfolio_counts_each_furnace_once_and_classifies_routes(tmp_path: Path):
    common = {"year": 2050, "region": "Europe", "iso3": "DEU"}
    rows = [
        {
            **common,
            "furnace_group_id": "dri-h2",
            "product": "iron",
            "technology": "DRI",
            "chosen_reductant": "hydrogen",
            "capacity": 100.0,
            "production": 80.0,
            "feedstock": "io_high",
            "demand": 90.0,
            "carbon_breakdown - co2_stored": 0.2,
            "carbon_breakdown - co2_utilised": 0.1,
        },
        {
            **common,
            "furnace_group_id": "dri-h2",
            "product": "iron",
            "technology": "DRI",
            "chosen_reductant": "hydrogen",
            "capacity": 100.0,
            "production": 80.0,
            "feedstock": "scrap",
            "demand": 10.0,
            "carbon_breakdown - co2_stored": 0.3,
            "carbon_breakdown - co2_utilised": 0.0,
        },
        {
            **common,
            "furnace_group_id": "eaf-scrap",
            "product": "steel",
            "technology": "EAF",
            "chosen_reductant": None,
            "capacity": 200.0,
            "production": 150.0,
            "feedstock": "scrap",
            "demand": 160.0,
            "carbon_breakdown - co2_stored": 0.0,
            "carbon_breakdown - co2_utilised": 0.0,
        },
        {
            **common,
            "furnace_group_id": "eaf-mixed",
            "product": "steel",
            "technology": "EAF",
            "chosen_reductant": None,
            "capacity": 300.0,
            "production": 240.0,
            "feedstock": "scrap",
            "demand": 120.0,
            "carbon_breakdown - co2_stored": 0.0,
            "carbon_breakdown - co2_utilised": 0.0,
        },
        {
            **common,
            "furnace_group_id": "eaf-mixed",
            "product": "steel",
            "technology": "EAF",
            "chosen_reductant": None,
            "capacity": 300.0,
            "production": 240.0,
            "feedstock": "pig_iron",
            "demand": 120.0,
            "carbon_breakdown - co2_stored": 0.0,
            "carbon_breakdown - co2_utilised": 0.0,
        },
        {
            "year": 2050,
            "region": "North America",
            "iso3": "USA",
            "furnace_group_id": "outside-europe",
            "product": "steel",
            "technology": "EAF",
            "chosen_reductant": None,
            "capacity": 999.0,
            "production": 999.0,
            "feedstock": "scrap",
            "demand": 999.0,
            "carbon_breakdown - co2_stored": 0.0,
            "carbon_breakdown - co2_utilised": 0.0,
        },
    ]
    path = tmp_path / "post_processed_test.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    scenario = ScenarioInput(0, "E-W", "primary", tmp_path, path)

    result = load_europe_technology_portfolio([scenario]).set_index("technology_route")

    assert result.loc["DRI hydrogen", "capacity_t"] == pytest.approx(100.0)
    assert result.loc["DRI hydrogen", "production_t"] == pytest.approx(80.0)
    assert result.loc["DRI hydrogen", "co2_stored_t"] == pytest.approx(40.0)
    assert result.loc["EAF scrap", "capacity_t"] == pytest.approx(200.0)
    assert result.loc["EAF", "capacity_t"] == pytest.approx(300.0)
    assert result["capacity_t"].sum() == pytest.approx(600.0)
