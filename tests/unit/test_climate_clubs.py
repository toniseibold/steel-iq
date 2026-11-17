"""Alliance overrides stay run-local and use the same inputs as investment and dispatch."""

import copy
import json
from types import SimpleNamespace as NS

import pytest

from steelo.climate_clubs import ClimateClubConfig, apply_climate_club, sourcing_members
from steelo.domain.models import CarbonBorderMechanism, CountryMappingService, Subsidy, Environment
from steelo.domain.trade_modelling.set_up_steel_trade_lp import resolve_destination_carbon_prices
from steelo.h2_dri_quota.policy import EU_EFTA_UK_ISO3


def subsidy(iso3, amount=0.1, geo_unit=None, item="capex"):
    return Subsidy("policy", iso3, 2030, 2040, "DRI", item, "relative", amount, geo_unit)


def environment(tmp_path, *, investment="individual", reference="DEU"):
    mappings = [
        NS(
            country=iso,
            iso3=iso,
            irena_name=iso,
            irena_region="region",
            region_for_outputs="region",
            ssp_region="region",
            gem_country=iso,
            ws_region="region",
            eu_region="EU" if iso == "DEU" else "ROW",
            EU=iso == "DEU",
        )
        for iso in ("DEU", "FRA", "GBR", "AUS", "CAN", "USA")
    ]
    club = ClimateClubConfig(presets=["australia"], investment_parameters=investment, investment_reference=reference)
    return NS(
        config=NS(climate_club=club, output_dir=tmp_path),
        country_mappings=CountryMappingService(mappings),
        carbon_costs={
            "EU": {2030: 100, 2040: 200},
            "DEU": {2030: 90},
            "AUS": {2030: 10},
            "AUS:AU-WA": {2030: 0},
            "USA": {2030: 5},
        },
        carbon_border_mechanisms=[CarbonBorderMechanism("EU", "EU", 2026, 2100, True)],
        cost_of_debt_by_tech={"DEU": {"DRI": 0.04}, "FRA": {"DRI": 0.03}, "AUS": {"DRI": 0.07}, "USA": {"DRI": 0.06}},
        cost_of_equity_by_tech={"DEU": {"DRI": 0.08}, "FRA": {"DRI": 0.07}, "AUS": {"DRI": 0.12}},
        cost_of_capital_by_tech={"DEU": {"DRI": 0.05, "Hydrogen": 0.06}, "FRA": {"DRI": 0.04}, "AUS": {"DRI": 0.09}},
        capex_subsidies={
            "DEU": {"DRI": [subsidy("DEU")]},
            "AUS": {"DRI": [subsidy("AUS", 0.3)]},
            "AUS:AU-WA": {"DRI": [subsidy("AUS", 0.4, "AU-WA")]},
            "USA": {"DRI": [subsidy("USA", 0.2)]},
        },
        opex_subsidies={},
        debt_subsidies={},
        energy_subsidies={"hydrogen": {"DEU": {"DRI": [subsidy("DEU", item="hydrogen")]}}},
        carbon_price_for_year=None,
    )


def test_combinations_and_sourcing_are_independent():
    config = ClimateClubConfig(presets=["china", "resource-partners"], additional_members=["jpn", "AUS"])
    assert config.members == EU_EFTA_UK_ISO3 | {"CHN", "AUS", "CAN", "JPN"}
    outer = NS(climate_club=config)
    assert sourcing_members(outer) == EU_EFTA_UK_ISO3
    config.join_sourcing = True
    assert sourcing_members(outer) == config.members


@pytest.mark.parametrize(
    "kwargs",
    [
        {"presets": ["typo"]},
        {"additional_members": ["Australia"]},
        {"presets": ["australia"], "investment_reference": "USA"},
        {"join_sourcing": True},
        {"investment_parameters": "same"},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ClimateClubConfig(**kwargs)


def test_disabled_is_a_complete_noop(tmp_path):
    env = environment(tmp_path)
    env.config.climate_club = ClimateClubConfig()
    before = copy.deepcopy(vars(env))
    apply_climate_club(env)
    assert env.carbon_costs == before["carbon_costs"]
    assert env.cost_of_debt_by_tech == before["cost_of_debt_by_tech"]
    assert not list(tmp_path.iterdir())


def test_common_carbon_price_cbam_and_individual_finance(tmp_path):
    env = environment(tmp_path)
    before = copy.deepcopy(env)
    raw_australia = env.country_mappings._mappings["AUS"]
    apply_climate_club(env)
    assert env.carbon_costs["AUS"] == env.carbon_costs["EU"]
    assert env.carbon_costs["GBR"] == env.carbon_costs["EU"]
    assert env.carbon_costs["AUS:AU-WA"] == env.carbon_costs["EU"]
    assert env.carbon_costs["USA"] == before.carbon_costs["USA"]
    assert env.cost_of_debt_by_tech == before.cost_of_debt_by_tech
    assert env.capex_subsidies == before.capex_subsidies
    assert not hasattr(raw_australia, "climate_club")
    assert not hasattr(before.country_mappings._mappings["AUS"], "climate_club")
    mechanism = env.carbon_border_mechanisms[-1]
    assert (mechanism.start_year, mechanism.end_year) == (2026, 2100)
    mappings = {m.iso3: m for m in env.country_mappings._mappings.values()}
    assert mechanism.get_applying_region_countries(mappings) == {"DEU", "FRA", "GBR", "AUS"}
    env.carbon_price_for_year = lambda code, year: env.carbon_costs[code].get(year, 0)
    prices = resolve_destination_carbon_prices(env, env.carbon_border_mechanisms, mappings, 2030)
    assert prices["AUS"] == prices["GBR"] == prices["DEU"] == 100
    report = json.loads((tmp_path / "climate_club_overrides.json").read_text())
    assert report["before"]["AUS"]["carbon_prices"]["2030"] == 10
    assert report["after"]["AUS"]["carbon_prices"]["2030"] == 100
    with pytest.raises(ValueError, match="already"):
        apply_climate_club(env)


def test_same_financing_replaces_partner_provincial_support_without_leaking(tmp_path):
    env = environment(tmp_path, investment="same")
    before = copy.deepcopy(env)
    apply_climate_club(env)
    for name in ("cost_of_debt_by_tech", "cost_of_equity_by_tech", "cost_of_capital_by_tech"):
        assert getattr(env, name)["AUS"] == getattr(env, name)["DEU"]
        assert getattr(env, name)["AUS"] is not getattr(env, name)["DEU"]
    assert "AUS:AU-WA" not in env.capex_subsidies
    row = env.capex_subsidies["AUS"]["DRI"][0]
    assert row.iso3 == "AUS" and row.geo_unit is None and row.subsidy_amount == 0.1
    assert row.subsidy_name.startswith("AUS_")
    assert env.energy_subsidies["hydrogen"]["AUS"]["DRI"][0].iso3 == "AUS"
    assert env.capex_subsidies["USA"] == before.capex_subsidies["USA"]
    assert before.capex_subsidies["AUS"]["DRI"][0].subsidy_amount == 0.3


def test_alternative_reference_and_empty_scheme_replace_existing_subsidies(tmp_path):
    env = environment(tmp_path, investment="same", reference="FRA")
    apply_climate_club(env)
    assert env.cost_of_debt_by_tech["AUS"]["DRI"] == 0.03
    assert env.capex_subsidies["AUS"] == {}


@pytest.mark.parametrize("case", ["country", "carbon", "cbam", "finance"])
def test_missing_required_inputs_fail_before_mutating(tmp_path, case):
    env = environment(tmp_path, investment="same")
    if case == "country":
        env.config.climate_club.additional_members = ["XYZ"]
    elif case == "carbon":
        del env.carbon_costs["EU"]
    elif case == "cbam":
        env.carbon_border_mechanisms = []
    else:
        env.cost_of_equity_by_tech["DEU"] = {}
    carbon_before = copy.deepcopy(env.carbon_costs)
    with pytest.raises(ValueError):
        apply_climate_club(env)
    assert env.carbon_costs == carbon_before
    assert not (tmp_path / "climate_club_overrides.json").exists()


def test_environment_keeps_workbook_wacc_for_all_technology_categories(tmp_path):
    from steelo.domain.models import CostOfCapital, TechFinancingRates

    env = NS()
    Environment.initiate_cost_of_capital(
        env,
        [
            CostOfCapital(
                "Australia",
                "AUS",
                {
                    "Hydrogen": TechFinancingRates(0.05, 0.10, 0.06),
                    "DRI": TechFinancingRates(0.04, 0.08, 0.05),
                },
            )
        ],
    )
    assert env.cost_of_capital_by_tech["AUS"] == {"Hydrogen": 0.06, "DRI": 0.05}


def test_club_imports_are_charged_once_and_internal_trade_is_exempt(tmp_path):
    from steelo.domain.trade_modelling.set_up_steel_trade_lp import adapt_allocation_costs_for_carbon_border_mechanisms
    from steelo.domain.trade_modelling.trade_lp_modelling import ProcessType

    env = environment(tmp_path)
    # A different EFTA common price must not override the club's EU price.
    env.carbon_costs["EFTA_EUCU"] = {2030: 500}
    env.carbon_border_mechanisms.append(CarbonBorderMechanism("EFTA", "EFTA_EUCU", 2026, 2100, True))
    env.country_mappings._mappings["GBR"].EFTA_EUCU = True
    apply_climate_club(env)
    mappings = {m.iso3: m for m in env.country_mappings._mappings.values()}
    env.carbon_price_for_year = lambda code, year: env.carbon_costs[code].get(year, 0)
    prices = resolve_destination_carbon_prices(env, env.carbon_border_mechanisms, mappings, 2030)
    assert prices["GBR"] == 100

    def node(iso):
        return NS(
            name=iso,
            location=NS(iso3=iso),
            process=NS(type=ProcessType.PRODUCTION),
            emission_intensity=1.5,
            upstream_emission_intensity=0,
            production_cost=10,
            upstream_carbon_cost_paid=0,
        )

    usa, aus, deu = node("USA"), node("AUS"), node("DEU")
    arcs = [
        (usa, aus, NS(name="steel")),
        (usa, deu, NS(name="steel")),
        (aus, deu, NS(name="steel")),
        (deu, aus, NS(name="steel")),
    ]
    lp = NS(
        legal_allocations=arcs,
        lp_model=NS(allocation_costs={(a.name, b.name, c.name): 100 for a, b, c in arcs}, carbon_border_charge={}),
    )
    adapt_allocation_costs_for_carbon_border_mechanisms(lp, env.carbon_border_mechanisms, mappings, 2030, prices)
    assert lp.lp_model.carbon_border_charge == {("USA", "AUS", "steel"): 140, ("USA", "DEU", "steel"): 140}
    assert lp.lp_model.allocation_costs["AUS", "DEU", "steel"] == 100
    assert lp.lp_model.allocation_costs["USA", "AUS", "steel"] == 240
    assert not env.carbon_border_mechanisms[0].is_active(2025)
