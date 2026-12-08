from types import SimpleNamespace as NS

import pandas as pd
import pytest

from steelo.primary_iron.investment import (
    capacity_plan,
    procure_domestic_capacity,
    required_domestic_opportunities,
    retain_domestic_capacity,
)
from steelo.primary_iron.policy_config import PrimarySteelPolicyConfig
from steelo.domain.quota_project_sizing import QuotaProjectSizing


def feed(charge, output, ratio=1, maximum=1):
    return NS(
        metallic_charge=charge,
        required_quantity_per_ton_of_product=ratio,
        maximum_share_in_product=maximum,
        get_primary_outputs=lambda _: {output: 1},
    )


def plant(
    name,
    *,
    product="iron",
    tech="DRI",
    iso="DEU",
    capacity=20,
    end=2060,
    status="operating",
    npv=-1e6,
    candidate=False,
    output="hbi_high",
    reductant="natural_gas",
    lat=50,
):
    feeds = [feed("io_high", output)] if product == "iron" else [feed(output, "steel", 1.2)]
    fg = NS(
        furnace_group_id=name,
        capacity=capacity,
        status=status,
        chosen_reductant=reductant,
        technology=NS(name=tech, product=product),
        effective_primary_feedstocks=feeds,
        lifetime=NS(time_frame=NS(start=2020, end=end)),
        unit_production_cost=300,
        historical_npv_business_opportunities={2036: npv},
        primary_steel_candidate_year=2036 if candidate else None,
    )
    return NS(plant_id=name, location=NS(iso3=iso, lat=lat, lon=10), furnace_groups=[fg])


def bus(tmp_path, plants, *, origin="eu", share=0.1, year=2036):
    cfg = NS(
        primary_steel_policy=PrimarySteelPolicyConfig(enabled=True, iron_origin=origin, demand_share=share),
        capacity_limit=1.0,
        primary_products=["hbi_high", "steel", "hot_metal", "pig_iron"],
        closely_allocated_products=["hot_metal"],
        distantly_allocated_products=["hbi_high"],
        hot_metal_radius=1,
        construction_time=4,
        end_year=2045,
        expanded_capacity=20,
        output_dir=tmp_path,
    )
    center = NS(center_of_gravity=NS(iso3="DEU"), demand_by_year={y: 100 for y in range(2025, 2061)})
    obj = NS(
        env=NS(year=year, config=cfg, get_co2_need=lambda *_: 0, get_co2_headroom=lambda *_: 0),
        uow=NS(plants=NS(list=lambda: plants), repository=NS(demand_centers=NS(list=lambda: [center]))),
    )

    def handle(cmd):
        p = next(p for p in plants if p.plant_id == cmd.plant_id)
        fg = p.furnace_groups[0]
        fg.status = cmd.new_status
        if cmd.new_status == "construction":
            fg.lifetime.time_frame = NS(start=year + 4, end=year + 24)

    obj.handle = handle
    return obj


def steel():
    return plant("steel", product="steel", tech="EAF", lat=52, capacity=100)


def test_protects_only_needed_domestic_assets_and_respects_retirement(tmp_path):
    old, row, eaf = plant("old", end=2039), plant("row", iso="CAN"), steel()
    b = bus(tmp_path, [old, row, eaf])
    retain_domestic_capacity(b)
    assert old.furnace_groups[0].primary_steel_protected
    assert eaf.furnace_groups[0].primary_steel_protected
    assert not row.furnace_groups[0].primary_steel_protected
    assert old.furnace_groups[0].lifetime.time_frame.end == 2039
    assert capacity_plan(b, 2040)["shortfall_t"] == pytest.approx(10)
    assert required_domestic_opportunities(b) > 0


def test_procures_negative_npv_replacement_before_retirement_without_double_build(tmp_path):
    old = plant("old", end=2040)
    ng = plant("ng", status="considered", candidate=True, npv=-1e6)
    h2 = plant("h2", status="considered", candidate=True, npv=-2e6, reductant="hydrogen")
    b = bus(tmp_path, [old, ng, h2, steel()])
    procure_domestic_capacity(b)
    assert ng.furnace_groups[0].status == "construction"
    assert h2.furnace_groups[0].status != "construction"
    assert ng.furnace_groups[0].lifetime.time_frame.start == 2040
    assert capacity_plan(b, 2040)["shortfall_t"] < 1e-5
    projects = pd.read_csv(tmp_path / "data/primary_steel_policy/capacity_projects_2036.csv")
    assert projects.indicative_support_npv_usd.sum() == 1e6
    assert required_domestic_opportunities(b) == 0
    procure_domestic_capacity(b)
    assert h2.furnace_groups[0].status != "construction"
    # Annual retirement/closure protection survives until the end of this smoke horizon.
    for year in range(2040, 2046):
        b.env.year = year
        ng.furnace_groups[0].status = "operating"
        retain_domestic_capacity(b)
        assert ng.furnace_groups[0].primary_steel_protected
        assert capacity_plan(b, year)["shortfall_t"] < 1e-5


def test_can_select_hydrogen_and_both_iron_and_steel_projects(tmp_path):
    ng = plant("ng", status="considered", candidate=True, npv=-2e6)
    h2 = plant("h2", status="considered", candidate=True, npv=-1e6, reductant="hydrogen")
    eaf = steel()
    eaf.furnace_groups[0].status = "considered"
    eaf.furnace_groups[0].primary_steel_candidate_year = 2036
    b = bus(tmp_path, [ng, h2, eaf])
    procure_domestic_capacity(b)
    assert h2.furnace_groups[0].status == eaf.furnace_groups[0].status == "construction"
    assert ng.furnace_groups[0].status != "construction"


def test_conversion_losses_and_feedstock_maximum_are_counted(tmp_path):
    iron, eaf = plant("iron", capacity=12), steel()
    b = bus(tmp_path, [iron, eaf])
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(10)
    eaf.furnace_groups[0].effective_primary_feedstocks[0].maximum_share_in_product = 0.05
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(5)


def test_shared_co2_headroom_blocks_infeasible_ccs_builds(tmp_path):
    a = plant("a", status="considered", candidate=True, tech="DRI+CCS", capacity=7)
    c = plant("c", status="considered", candidate=True, tech="DRI+CCS", capacity=7)
    b = bus(tmp_path, [a, c, steel()])
    b.env.get_co2_need = lambda *_: 5
    b.env.get_co2_headroom = lambda *_: 5
    plan = capacity_plan(b, 2040, candidates=True)
    assert len(plan["builds"]) == 1
    assert plan["covered_t"] == pytest.approx(7 / 1.2)


def test_hot_metal_cannot_reach_remote_steelworks(tmp_path):
    bf = plant("bf", tech="BF", output="hot_metal")
    bof = plant("bof", product="steel", tech="BOF", output="hot_metal", lat=60)
    b = bus(tmp_path, [bf, bof])
    assert capacity_plan(b, 2040)["shortfall_t"] == 10


@pytest.mark.parametrize("origin,share", [("any", 0), ("eu", 0)])
def test_zero_share_does_not_force_capacity(tmp_path, origin, share):
    new = plant("new", status="considered", candidate=True)
    b = bus(tmp_path, [new, steel()], origin=origin, share=share)
    retain_domestic_capacity(b)
    procure_domestic_capacity(b)
    assert required_domestic_opportunities(b) == 0
    assert new.furnace_groups[0].status == "considered"


@pytest.mark.parametrize("origin,expected", [("any", 25), ("eu", 0)])
def test_sourcing_switch_controls_iron_but_never_foreign_steel(tmp_path, origin, expected):
    exporter = plant("canadian_iron", iso="CAN", capacity=30)
    foreign_steel = plant("foreign_steel", iso="USA", product="steel", capacity=100)
    b = bus(tmp_path, [exporter, steel(), foreign_steel], origin=origin, share=0.25)
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(expected)
    retain_domestic_capacity(b)
    assert not foreign_steel.furnace_groups[0].primary_steel_protected
    assert exporter.furnace_groups[0].primary_steel_protected == (origin == "any")
    b.uow.plants.list = lambda: [exporter, foreign_steel]
    assert capacity_plan(b, 2040)["shortfall_t"] == pytest.approx(25)


def test_any_replaces_eu_steelmaking_and_builds_foreign_iron_for_25_percent(tmp_path):
    old = steel()
    old.furnace_groups[0].lifetime.time_frame.end = 2040
    iron = plant("new_iron", iso="CAN", capacity=30, status="considered", candidate=True)
    eaf = plant("new_steel", product="steel", capacity=25, status="considered", candidate=True, lat=52)
    b = bus(tmp_path, [old, iron, eaf], origin="any", share=0.25)
    assert capacity_plan(b, 2040)["shortfall_t"] == pytest.approx(25)
    procure_domestic_capacity(b)
    assert iron.furnace_groups[0].status == eaf.furnace_groups[0].status == "construction"
    assert capacity_plan(b, 2040)["shortfall_t"] < 1e-5


def test_missing_demand_fails_and_late_candidates_cannot_cover_current_gap(tmp_path):
    new = plant("new", status="considered", candidate=True)
    b = bus(tmp_path, [new, steel()])
    assert capacity_plan(b, 2037, candidates=True)["shortfall_t"] == 10
    b.uow.repository.demand_centers.list()[0].demand_by_year.pop(2040)
    with pytest.raises(ValueError, match="complete EU demand"):
        required_domestic_opportunities(b)


@pytest.mark.parametrize("partner_origin,global_origin", [(False, False), (True, False), (False, True)])
def test_eu_candidates_survive_negative_npv_global_filter_and_use_construction_year(
    monkeypatch, partner_origin, global_origin
):
    import inspect
    from steelo.domain.models import PlantGroup
    from steelo.domain import new_plant_opening, calculate_costs

    method = PlantGroup.identify_new_business_opportunities_4indi
    origin = "USA" if global_origin else "AUS" if partner_origin else "DEU"
    # Cost valuation itself has its own tests. Exercise the real reservation and
    # generation path with a global commercial pool containing no EU project.
    inputs = {
        k: {}
        for k, v in inspect.signature(method).parameters.items()
        if k != "self" and v.default is inspect.Parameter.empty
    }
    inputs.update(
        current_year=2036,
        consideration_time=3,
        construction_time=4,
        plant_lifetime=20,
        locations={
            "iron": [{"iso3": "DEU"}, {"iso3": "USA"}, {"iso3": "AUS"}],
            "steel": [{"iso3": "DEU"}, {"iso3": "AUS"}],
        },
        market_price={"iron": [400.0] * 30},
        all_plant_ids=[],
        allowed_techs={2036: ["DRI", "BF"], 2039: ["DRI", "BF"], 2040: ["DRI", "BF", "DRI+CCS"]},
        tech_to_product={"DRI": "iron", "BF": "iron", "DRI+CCS": "iron"},
        steel_plant_capacity=20,
        equity_share=0.2,
        top_n_loctechs_as_business_op=1,
        opportunity_pool_depth=1,
        calculate_npv_sites_share=0.1,
        active_statuses=["operating"],
        priority_dri_iso3=frozenset({"DEU"}),
        minimum_primary_steel_opportunities=1,
        flexible_quota_project_sizing=True,
        primary_iron_sourcing_iso3=frozenset({"DEU", "AUS"}) if partner_origin else None,
        primary_iron_global_sourcing=global_origin,
        dynamic_feedstocks={},
    )
    calls = []

    def cost_data(**kwargs):
        calls.append(kwargs)
        return {"iron": {(50.0, 10.0, origin): {"DRI": {}, "BF": {}}}}

    monkeypatch.setattr(new_plant_opening, "prepare_cost_data_for_business_opportunity", cost_data)
    monkeypatch.setattr(new_plant_opening, "select_location_subset", lambda **_: {"iron": [{"iso3": "USA"}]})
    monkeypatch.setattr(new_plant_opening, "select_top_opportunities_by_npv", lambda **_: {})
    valuations = []

    def npvs(**kwargs):
        valuations.append(kwargs)
        if (sizes := kwargs.get("quota_project_sizes")) is not None:
            sizes["iron", (50.0, 10.0, origin), "BF"] = QuotaProjectSizing(2036, 4, -15)
        return {"iron": {(50.0, 10.0, origin): {"DRI": -2e6, "BF": -1e6}}}

    monkeypatch.setattr(calculate_costs, "calculate_business_opportunity_npvs", npvs)
    generated = []

    def generate(self, **kwargs):
        generated.append(kwargs)
        return NS(plant_id=str(len(generated)), furnace_groups=[NS()])

    monkeypatch.setattr(PlantGroup, "generate_new_plant", generate)
    command = method(PlantGroup(plant_group_id="indi", plants=[]), **inputs)
    assert len(command.new_plants) == 2
    assert {p.furnace_groups[0].primary_steel_candidate_year for p in command.new_plants} == {2036}
    assert [p.furnace_groups[0].quota_project_sizing for p in command.new_plants] == [
        None,
        QuotaProjectSizing(2036, 4, -15),
    ]
    assert {g["technology_name"] for g in generated} == {"DRI", "BF"}
    assert calls[-1]["best_locations_subset"] == {
        "iron": inputs["locations"]["iron"]
        if global_origin
        else ([{"iso3": "DEU"}, {"iso3": "AUS"}] if partner_origin else [{"iso3": "DEU"}]),
        "steel": [{"iso3": "DEU"}],
    }
    assert all(g["site_id"][2] == origin for g in generated)
    assert calls[-1]["target_year"] == valuations[-1]["target_year"] == 2036
    assert calls[-1]["product_to_tech"] == {"iron": ["DRI", "BF"]}
    assert calls[-1]["captive_energy_at"] is inputs["captive_energy_at"]
    assert "forced_reductant" not in calls[-1]


def test_adjustable_quota_changes_capacity_requirement(tmp_path):
    b = bus(tmp_path, [plant("iron", capacity=30), steel()], share=0.2)
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(20)
    b.env.config.primary_steel_policy.demand_share = 0.05
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(5)


@pytest.mark.parametrize("storage_headroom,expected", [(3_000_000, "bf"), (2_600_000, "moe")])
def test_buffered_quota_revalues_an_upsized_project_and_checks_storage(tmp_path, storage_headroom, expected):
    bfs = [
        plant(name, tech="BF+CCS", capacity=2.5e6, status="considered", candidate=True, output="pig_iron", npv=-1.5e9)
        for name in ("bf", "bf-alt")
    ]
    moe = plant("moe", tech="MOE", capacity=2.5e6, status="considered", candidate=True, npv=-2.86e9)
    eaf = plant("eaf", product="steel", tech="EAF", lat=52, capacity=10e6)
    ratios = {"pig_iron": 1.113417, "hbi_high": 1.04}
    eaf.furnace_groups[0].effective_primary_feedstocks = [feed(k, "steel", ratio) for k, ratio in ratios.items()]
    b = bus(tmp_path, [*bfs, moe, eaf], share=0.02)
    b.env.config.capacity_limit = 0.95
    b.env.config.flexible_quota_project_sizing = True
    b.env.config.primary_steel_policy.overbuild_margin = 0.05
    b.uow.repository.demand_centers.list()[0].demand_by_year[2040] = 110e6
    b.env.get_co2_need = lambda tech, cap, _: cap if tech.name == "BF+CCS" else 0
    b.env.get_co2_headroom = lambda *_: storage_headroom
    b.env.get_bom_from_avg_boms = lambda _, tech, cap, reductant: ({"nameplate": cap}, 0.8, reductant, {})
    for candidate in [*bfs, moe]:
        fg = candidate.furnace_groups[0]
        fg.energy_costs = {}
        fg.quota_project_sizing = QuotaProjectSizing(2036, 500_000, -500)

    procure_domestic_capacity(b)

    projects = pd.read_csv(tmp_path / "data/primary_steel_policy/capacity_projects_2036.csv")
    chosen = projects.iloc[0]
    assert len(projects) == 1
    assert chosen.technology == ("BF+CCS" if expected == "bf" else "MOE")
    ratio = ratios["pig_iron" if expected == "bf" else "hbi_high"]
    capacity = 2.31e6 * ratio / 0.95
    base_npv = -1.5e9 if expected == "bf" else -2.86e9
    assert chosen.capacity_t == pytest.approx(capacity)
    assert chosen.baseline_npv_usd == pytest.approx(base_npv - 500 * (capacity - 2.5e6))
    furnace = next(p.furnace_groups[0] for p in [*bfs, moe] if p.plant_id == chosen.plant_id)
    assert furnace.status == "construction"
    assert furnace.bill_of_materials["nameplate"] == pytest.approx(capacity)
    plan = pd.read_csv(tmp_path / "data/primary_steel_policy/capacity_plan_2036.csv").iloc[0]
    assert plan.required_primary_steel_t == pytest.approx(2.2e6)
    assert plan.planning_target_primary_steel_t == pytest.approx(2.31e6)
    assert plan.planned_primary_steel_t == pytest.approx(2.31e6)


@pytest.mark.parametrize("share", [0.2, 0.5, 0.75, 1.0])
@pytest.mark.parametrize("iron_capacity", [30, 120])
def test_higher_shares_respect_available_capacity(tmp_path, share, iron_capacity):
    b = bus(tmp_path, [plant("iron", capacity=iron_capacity), steel()], share=share)
    plan = capacity_plan(b, 2040)
    target = 100 * share
    expected_coverage = min(target, iron_capacity / 1.2)
    assert plan["covered_t"] == pytest.approx(expected_coverage)
    assert plan["shortfall_t"] == pytest.approx(target - expected_coverage, abs=1e-5)


def test_mandatory_scrap_does_not_count_as_primary_capacity(tmp_path):
    eaf = steel()
    scrap = feed("scrap", "steel")
    scrap.minimum_share_in_product = 0.95
    eaf.furnace_groups[0].effective_primary_feedstocks.append(scrap)
    b = bus(tmp_path, [plant("iron", capacity=30), eaf])
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(5)


def resource_constraint(resource, limit, countries=("DEU",), years=range(2030, 2046)):
    from steelo.domain.models import SecondaryFeedstockConstraint

    return SecondaryFeedstockConstraint(resource, list(countries), {y: limit for y in years})


def biomass_furnace(name, *, iso="DEU", capacity=20, cost=0, **kwargs):
    p = plant(name, tech="BF", reductant="coke+bio_pci", iso=iso, capacity=capacity, **kwargs)
    p.furnace_groups[0].unit_production_cost = cost
    p.furnace_groups[0].effective_primary_feedstocks[0].energy_requirements = {"bio_pci": 0.2}
    return p


def test_zero_biomass_blocks_idle_bf_and_retains_usable_dri(tmp_path):
    bf = biomass_furnace("idle_bf")
    dri = plant("usable_dri")
    b = bus(tmp_path, [bf, dri, steel()])
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 0)]
    retain_domestic_capacity(b)
    assert not bf.furnace_groups[0].primary_steel_protected
    assert dri.furnace_groups[0].primary_steel_protected
    assert capacity_plan(b, 2040)["shortfall_t"] < 1e-5
    assert required_domestic_opportunities(b) == 0


def test_unavailable_biomass_triggers_negative_npv_replacement(tmp_path):
    bf = biomass_furnace("idle_bf")
    new = plant("replacement", status="considered", candidate=True)
    b = bus(tmp_path, [bf, new, steel()])
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 0)]
    assert required_domestic_opportunities(b) > 0
    procure_domestic_capacity(b)
    assert new.furnace_groups[0].status == "construction"
    assert new.furnace_groups[0].lifetime.time_frame.start == 2040
    assert capacity_plan(b, 2040)["shortfall_t"] < 1e-5


def test_regional_biomass_is_shared_between_furnaces_and_countries(tmp_path):
    de = biomass_furnace("de", iso="DEU")
    fr = biomass_furnace("fr", iso="FRA")
    b = bus(tmp_path, [de, fr, steel()])
    # Enough for six tonnes of iron TOTAL, not six at each plant.
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 1.2, ("DEU", "FRA"))]
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(5)
    # An independent German limit further constrains the same German flow.
    b.env.secondary_feedstock_constraints.append(resource_constraint("bio_pci", 0, ("DEU",)))
    plan = capacity_plan(b, 2040)
    assert plan["covered_t"] == pytest.approx(5)
    assert "de" not in {fg.furnace_group_id for _, fg in plan["retained"]}


def test_resource_schedule_uses_delivery_year_without_mutating_environment(tmp_path):
    b = bus(tmp_path, [biomass_furnace("bf"), steel()])
    c = resource_constraint("bio_pci", 0)
    c.maximum_constraint_per_year[2036] = 100
    b.env.secondary_feedstock_constraints = [c]
    assert capacity_plan(b, 2036)["covered_t"] == pytest.approx(10)
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(0)
    assert b.env.year == 2036


def test_resource_limit_also_applies_to_consuming_steel_and_conversion_losses(tmp_path):
    p, eaf = plant("iron"), steel()
    p.furnace_groups[0].effective_primary_feedstocks[0].energy_requirements = {"bio_pci": 0.2}
    eaf.furnace_groups[0].effective_primary_feedstocks[0].secondary_feedstock = {"bio_pci": 0.1}
    b = bus(tmp_path, [p, eaf])
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 1.7)]
    # 5 steel * (1.2 iron/steel * .2 biomass/iron + .1 biomass/steel).
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(5)


def test_existing_ccs_fleet_cannot_ignore_annual_storage_budget(tmp_path):
    p = plant("ccs", tech="DRI+CCS")
    p.furnace_groups[0].effective_primary_feedstocks[0].carbon_outputs = {"co2_stored": 1.5}
    b = bus(tmp_path, [p, steel()])
    b.env.secondary_feedstock_constraints = [resource_constraint("co2_stored", 9)]
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(5)


def test_unmapped_country_cannot_bypass_zero_global_synthetic_supply(tmp_path):
    b = bus(tmp_path, [biomass_furnace("bf", iso="NOR"), steel()])
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 0, ("DEU",))]
    assert capacity_plan(b, 2040)["covered_t"] == pytest.approx(0)


def test_future_reductant_switch_is_forecast_before_closure_decisions(tmp_path):
    from steelo.primary_iron.investment import _planning_feedstocks

    bf, dri, eaf = biomass_furnace("bf"), plant("dri"), steel()
    b = bus(tmp_path, [bf, dri, eaf], year=2030)
    bio = bf.furnace_groups[0].effective_primary_feedstocks[0]
    bio.reductant = "coke+bio_pci"
    fossil = feed("io_high", "hbi_high")
    fossil.reductant = "coke+pci"
    fg = bf.furnace_groups[0]
    fg.chosen_reductant = "coke+pci"
    fg.effective_primary_feedstocks = [fossil]
    fg.technology.dynamic_business_case = [fossil, bio]
    for p in [dri, eaf]:
        f = p.furnace_groups[0]
        for case in f.effective_primary_feedstocks:
            case.reductant = f.chosen_reductant
        f.technology.dynamic_business_case = f.effective_primary_feedstocks
    calls = []

    def forecast(location, technology, shares, start, end, **kwargs):
        calls.append((start, end, kwargs))
        return NS(
            picks=[
                "coke+bio_pci"
                if technology == "BF" and start >= 2034
                else "coke+pci"
                if technology == "BF"
                else "natural_gas"
            ]
        )

    b.env.reductant_score_series = forecast
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 0)]
    assert _planning_feedstocks(b, bf, fg, 2030)[1] == "coke+pci"
    future = capacity_plan(b, 2034)
    assert future["covered_t"] == pytest.approx(10)
    assert future["reductants"]["bf"] == "coke+bio_pci"
    assert {f.furnace_group_id for _, f in future["retained"]} == {"dri", "steel"}
    retain_domestic_capacity(b)
    assert dri.furnace_groups[0].primary_steel_protected
    assert fg.chosen_reductant == "coke+pci"
    assert b.env.year == 2030
    assert any(start == 2034 and end == 2035 for start, end, _ in calls)


@pytest.mark.parametrize("available", [0.0, 1.2, 100.0])
def test_resource_capacity_plan_agrees_with_native_trade_dispatch(tmp_path, available):
    import pyomo.environ as pyo
    from steelo.primary_iron.policy import add_primary_steel_policy
    from steelo.domain.trade_modelling.trade_lp_modelling import (
        BOMElement,
        Commodity,
        Process,
        ProcessCenter,
        ProcessConnector,
        ProcessType,
        TradeLPModel,
    )

    b = bus(tmp_path, [biomass_furnace("bf"), steel()])
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", available)]
    planned = capacity_plan(b, 2036)
    cs = {n: Commodity(n) for n in ["io_high", "hbi_high", "bio_pci", "scrap", "steel"]}

    def bom(name, source, outputs, ratio, **kwargs):
        return BOMElement(name, cs[source], [cs[n] for n in outputs], {"input_ratio": ratio}, **kwargs)

    ps = {
        "ore": Process("ore", ProcessType.SUPPLY, [bom("ore", "io_high", ["io_high"], 1)]),
        "bio": Process("bio", ProcessType.SUPPLY, [bom("bio", "bio_pci", ["bio_pci"], 1)]),
        "bf": Process(
            "bf",
            ProcessType.PRODUCTION,
            [bom("iron", "io_high", ["hbi_high"], 1.5, dependent_commodities={cs["bio_pci"]: 0.2 / 1.5})],
        ),
        "scrap": Process("scrap", ProcessType.SUPPLY, [bom("scrap", "scrap", ["scrap"], 1)]),
        "steel": Process(
            "steel",
            ProcessType.PRODUCTION,
            [bom("primary", "hbi_high", ["steel"], 1.2), bom("secondary", "scrap", ["steel"], 1.1)],
        ),
        "demand": Process("demand", ProcessType.DEMAND, [bom("demand", "steel", [], 1)]),
    }
    pcs = {
        name: ProcessCenter(
            name,
            proc,
            location=NS(iso3="DEU", lat=50, lon=10),
            capacity=20 if name == "bf" else 100 if name in ["steel", "demand"] else 1000,
            production_cost=100 if name == "ore" else 50 if name == "scrap" else 0,
        )
        for name, proc in ps.items()
    }
    lp = TradeLPModel(distance_function=lambda *_: 0)
    lp.add_commodities(list(cs.values()))
    lp.add_processes(list(ps.values()))
    lp.add_process_centers(list(pcs.values()))
    lp.add_process_connectors(
        [
            ProcessConnector(ps[a], ps[z])
            for a, z in [("ore", "bf"), ("bio", "bf"), ("bf", "steel"), ("scrap", "steel"), ("steel", "demand")]
        ]
    )
    lp.secondary_feedstock_constraints = {"bio_pci": {"DEU": available}}
    lp.build_lp_model()
    add_primary_steel_policy(lp, b, 2036, {"DEU": 400})
    result = pyo.SolverFactory("appsi_highs").solve(lp.lp_model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    assert pyo.value(lp.lp_model.primary_steel_credited) == pytest.approx(planned["covered_t"])
    assert pyo.value(lp.lp_model.primary_steel_shortfall) == pytest.approx(planned["shortfall_t"])


@pytest.mark.parametrize("origin", ["any", "eu"])
@pytest.mark.parametrize("share", [0.1, 0.25, 0.5])
def test_zero_biomass_retention_and_replacement_rollout_through_2045(tmp_path, origin, share):
    iso = "CAN" if origin == "any" else "DEU"
    iron_capacity = 100 * share * 1.2
    plants = [biomass_furnace("bf"), plant("existing_dri", end=2039, iso=iso, capacity=iron_capacity), steel()]
    b = bus(tmp_path, plants, year=2030, origin=origin, share=share)
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 0)]
    # Exercise the annual ordering: dispatch -> retention/PAM -> procurement,
    # with a commercially unprofitable fleet and four years of construction.
    built = []

    def handle(cmd):
        fg = next(p.furnace_groups[0] for p in plants if p.plant_id == cmd.plant_id)
        fg.status = cmd.new_status
        if cmd.new_status == "construction":
            fg.lifetime.time_frame = NS(start=b.env.year + 4, end=b.env.year + 24)
            built.append((b.env.year, fg.lifetime.time_frame.start))

    b.handle = handle
    for year in range(2030, 2046):
        b.env.year = year
        for p in plants:
            fg = p.furnace_groups[0]
            if year >= fg.lifetime.time_frame.end:
                fg.status = "closed"
            elif fg.status == "construction" and year >= fg.lifetime.time_frame.start:
                fg.status = "operating"
        assert capacity_plan(b, year)["shortfall_t"] < 1e-5
        retain_domestic_capacity(b)
        for p in plants:
            fg = p.furnace_groups[0]
            if fg.status == "operating" and not fg.primary_steel_protected:
                fg.status = "closed"
        if required_domestic_opportunities(b):
            p = plant(f"new_{year}", status="considered", candidate=True, iso=iso, capacity=iron_capacity)
            p.furnace_groups[0].primary_steel_candidate_year = year
            p.furnace_groups[0].historical_npv_business_opportunities = {year: -1e6}
            plants.append(p)
        procure_domestic_capacity(b)
    assert built == [(2035, 2039)]


def test_planning_uses_real_reductant_score_for_future_resource_requirements(tmp_path):
    from types import MethodType
    from steelo.domain.models import Environment, PrimaryFeedstock, TechnologyEmissionFactors

    bf, dri, eaf = biomass_furnace("bf"), plant("dri"), steel()
    b = bus(tmp_path, [bf, dri, eaf], year=2030)
    cases = {}
    efs = []

    def recipe(tech, charge, product, reductant, energy):
        f = PrimaryFeedstock(charge, reductant, tech)
        f.required_quantity_per_ton_of_product = 1.2 if tech == "EAF" else 1.5
        f.maximum_share_in_product = 1.0
        f.minimum_share_in_product = 0.0
        f.outputs = {product: 1.0}
        f.energy_requirements = energy
        cases.setdefault(tech, []).append(f)
        efs.append(
            TechnologyEmissionFactors(
                business_case=f.name,
                technology=tech,
                boundary="rs-inspired",
                metallic_charge=charge,
                reductant=reductant,
                direct_ghg_factor=0,
                direct_with_biomass_ghg_factor=0,
                indirect_ghg_factor=0,
            )
        )
        return f

    fossil = recipe("BF", "io_high", "hbi_high", "coke+pci", {"pci": 1})
    recipe("BF", "io_high", "hbi_high", "coke+bio_pci", {"bio_pci": 0.2})
    recipe("DRI", "io_high", "hbi_high", "natural_gas", {"natural_gas": 1})
    recipe("EAF", "hbi_high", "steel", "natural_gas", {"electricity": 1})
    for p in [bf, dri, eaf]:
        p.location.geo_key = p.location.iso3
        fg = p.furnace_groups[0]
        fg.technology.dynamic_business_case = cases[fg.technology.name]
        fg.effective_primary_feedstocks = [fossil] if p is bf else cases[fg.technology.name]
    bf.furnace_groups[0].chosen_reductant = "coke+pci"
    previous_env = b.env
    b.env = object.__new__(Environment)
    b.env.__dict__.update(previous_env.__dict__)
    b.env.capped_hydrogen_costs_by_year = {}
    b.env.energy_subsidies = {}
    b.env.carbon_costs = {}
    b.env.input_costs = {}
    b.env.dynamic_feedstocks = cases
    b.env.technology_emission_factors = efs
    b.env.config.chosen_emissions_boundary_for_carbon_costs = "rs-inspired"
    b.env.config.disposal_cost_outputs = frozenset()
    b.env.carbon_price_for_year = lambda *_: 0
    b.env.candidate_energy_costs_for_year = lambda loc, tech, year, **_: (
        {"pci": 1, "bio_pci": 100 if year < 2034 else 1, "natural_gas": 1, "electricity": 1},
        {},
    )
    b.env.reductant_score_series = MethodType(Environment.reductant_score_series, b.env)
    b.env.secondary_feedstock_constraints = [resource_constraint("bio_pci", 0)]
    plan = capacity_plan(b, 2034)
    assert plan["reductants"]["bf"] == "coke+bio_pci"
    assert {fg.furnace_group_id for _, fg in plan["retained"]} == {"dri", "steel"}
    assert plan["shortfall_t"] < 1e-5
    assert bf.furnace_groups[0].chosen_reductant == "coke+pci"


@pytest.mark.parametrize("join_sourcing", [False, True])
def test_club_partner_iron_capacity_can_supply_europe_but_partner_steel_cannot(tmp_path, join_sourcing):
    from steelo.climate_clubs import ClimateClubConfig

    australian_iron = plant("aus", iso="AUS", status="considered", candidate=True)
    australian_steel = plant("aus_steel", iso="AUS", product="steel", tech="EAF", capacity=100)
    european_steel = steel()
    b = bus(tmp_path, [australian_iron, australian_steel, european_steel])
    b.env.config.climate_club = ClimateClubConfig(presets=["australia"], join_sourcing=join_sourcing)
    plan = capacity_plan(b, 2040, candidates=True)
    assert plan["shortfall_t"] == pytest.approx(0 if join_sourcing else 10, abs=1e-5)
    if join_sourcing:
        assert [p.plant_id for p, _ in plan["builds"]] == ["aus"]
        assert all(p.plant_id != "aus_steel" for p, _ in plan["retained"])
