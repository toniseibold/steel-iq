from pathlib import Path
from types import SimpleNamespace

import pyomo.environ as pyo
import pandas as pd
import pytest

from steelo.domain import Year
from steelo.h2_dri_quota.config import H2DRIQuotaConfig
from steelo.h2_dri_quota.policy import (
    add_h2_dri_production_quota,
    force_eu_eaf_capacity,
    force_h2_dri_capacity,
    required_eu_eaf_opportunity_count,
    required_h2_dri_opportunity_count,
)


def _location(iso3: str):
    return SimpleNamespace(iso3=iso3)


def test_config_defaults_and_validation():
    config = H2DRIQuotaConfig()
    assert config.enabled is False
    assert config.demand_share == 0.10
    assert config.start_year == 2030
    assert config.overbuild_margin == 0.10
    assert config.iron_per_steel == pytest.approx(1.170923)
    with pytest.raises(ValueError, match="demand_share"):
        H2DRIQuotaConfig(demand_share=1.1)


def test_lp_constraint_counts_hydrogen_dri_into_european_steel():
    source_process = SimpleNamespace(technology="DRI", name="DRI_hydrogen", products=[SimpleNamespace(name="dri_high")])
    steel_process = SimpleNamespace(technology="EAF", name="EAF", products=[SimpleNamespace(name="steel")])
    source = SimpleNamespace(name="source", location=_location("DEU"), process=source_process)
    destination = SimpleNamespace(name="steel", location=_location("FRA"), process=steel_process)
    commodity = SimpleNamespace(name="dri_high")
    model = pyo.ConcreteModel()
    model.allocation_variables = pyo.Var([("source", "steel", "dri_high")], domain=pyo.NonNegativeReals)
    trade_lp = SimpleNamespace(
        legal_allocations=[(source, destination, commodity)],
        lp_model=model,
    )
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    repository = SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center]))
    bus = SimpleNamespace(
        env=SimpleNamespace(
            config=SimpleNamespace(h2_dri_quota=H2DRIQuotaConfig(enabled=True, demand_share=0.10, iron_per_steel=1.2))
        ),
        uow=SimpleNamespace(repository=repository),
    )

    target = add_h2_dri_production_quota(trade_lp, bus, 2030)

    assert target == pytest.approx(120.0)
    assert pyo.value(model.h2_dri_quota_constraint.lower) == pytest.approx(120.0)
    assert model.h2_dri_quota_arc_count == 1


def test_lp_constraint_blocks_hydrogen_dri_to_non_eaf_steelmaking():
    source_process = SimpleNamespace(technology="DRI", name="DRI_hydrogen", products=[])
    eaf_process = SimpleNamespace(technology="EAF", name="EAF", products=[SimpleNamespace(name="steel")])
    bof_process = SimpleNamespace(technology="BOF", name="BOF", products=[SimpleNamespace(name="steel")])
    source = SimpleNamespace(name="source", location=_location("DEU"), process=source_process)
    eaf = SimpleNamespace(name="eaf", location=_location("FRA"), process=eaf_process)
    bof = SimpleNamespace(name="bof", location=_location("FRA"), process=bof_process)
    commodity = SimpleNamespace(name="dri_high")
    keys = [("source", "eaf", "dri_high"), ("source", "bof", "dri_high")]
    model = pyo.ConcreteModel()
    model.allocation_variables = pyo.Var(keys, domain=pyo.NonNegativeReals)
    trade_lp = SimpleNamespace(
        legal_allocations=[(source, eaf, commodity), (source, bof, commodity)],
        lp_model=model,
    )
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    repository = SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center]))
    bus = SimpleNamespace(
        env=SimpleNamespace(
            config=SimpleNamespace(h2_dri_quota=H2DRIQuotaConfig(enabled=True, demand_share=0.10, iron_per_steel=1.2))
        ),
        uow=SimpleNamespace(repository=repository),
    )

    add_h2_dri_production_quota(trade_lp, bus, 2030)

    assert model.h2_dri_quota_arc_count == 1
    assert model.h2_dri_non_eaf_arc_count == 1
    assert model.allocation_variables[("source", "bof", "dri_high")].fixed
    assert pyo.value(model.allocation_variables[("source", "bof", "dri_high")]) == pytest.approx(0.0)


def test_global_scope_counts_row_hydrogen_dri_feeding_european_eaf():
    source_process = SimpleNamespace(technology="DRI", name="DRI_hydrogen", products=[])
    eaf_process = SimpleNamespace(technology="EAF", name="EAF", products=[SimpleNamespace(name="steel")])
    source = SimpleNamespace(name="source", location=_location("CAN"), process=source_process)
    destination = SimpleNamespace(name="eaf", location=_location("DEU"), process=eaf_process)
    commodity = SimpleNamespace(name="dri_high")
    model = pyo.ConcreteModel()
    model.allocation_variables = pyo.Var([("source", "eaf", "dri_high")], domain=pyo.NonNegativeReals)
    trade_lp = SimpleNamespace(legal_allocations=[(source, destination, commodity)], lp_model=model)
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    cfg = H2DRIQuotaConfig(enabled=True, demand_share=0.1, iron_per_steel=1.0, candidate_scope="global")
    bus = SimpleNamespace(
        env=SimpleNamespace(config=SimpleNamespace(h2_dri_quota=cfg)),
        uow=SimpleNamespace(repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center]))),
    )

    add_h2_dri_production_quota(trade_lp, bus, 2030)

    assert model.h2_dri_quota_arc_count == 1


def test_capacity_forcing_ranks_candidates_by_npv_and_overbuilds(tmp_path: Path):
    def candidate(name: str, npv: float):
        return SimpleNamespace(
            furnace_group_id=name,
            capacity=70.0,
            status="considered",
            technology=SimpleNamespace(name="DRI", dynamic_business_case=[SimpleNamespace(reductant="hydrogen")]),
            chosen_reductant="hydrogen",
            quota_reductant_lock="hydrogen",
            h2_dri_quota_candidate=True,
            historical_npv_business_opportunities={2026: npv},
        )

    low = candidate("low", 10.0)
    high = candidate("high", 20.0)
    plants = [
        SimpleNamespace(plant_id="p-low", location=_location("DEU"), furnace_groups=[low]),
        SimpleNamespace(plant_id="p-high", location=_location("FRA"), furnace_groups=[high]),
    ]
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    commands = []
    bus = SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=H2DRIQuotaConfig(
                    enabled=True, demand_share=0.10, start_year=2030, overbuild_margin=0.10, iron_per_steel=1.0
                ),
                construction_time=4,
                capacity_limit=0.95,
                end_year=2040,
                output_dir=tmp_path,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: plants),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center])),
        ),
        handle=commands.append,
    )

    result = force_h2_dri_capacity(bus)

    assert result is not None
    assert result.planned_nameplate_t == pytest.approx(100.0 / 0.95 * 1.10)
    assert result.forced_nameplate_t == 140.0
    assert [command.fg_id for command in commands] == ["high", "low"]
    assert high.quota_reductant_lock == "hydrogen"
    assert high.h2_dri_quota_protected is True
    assert high.chosen_reductant == "hydrogen"
    assert result.forced_projects_npv_usd == pytest.approx(30.0)
    assert result.indicative_policy_support_npv_usd == pytest.approx(0.0)
    assert (tmp_path / "data" / "h2_dri_quota" / "capacity_plan.csv").exists()


def test_capacity_forcing_outputs_negative_npv_as_policy_support(tmp_path: Path):
    candidate = SimpleNamespace(
        furnace_group_id="negative",
        capacity=200.0,
        status="considered",
        technology=SimpleNamespace(name="DRI", dynamic_business_case=[SimpleNamespace(reductant="hydrogen")]),
        chosen_reductant="hydrogen",
        quota_reductant_lock="hydrogen",
        h2_dri_quota_candidate=True,
        historical_npv_business_opportunities={2026: -75.0},
    )
    plant = SimpleNamespace(plant_id="p-negative", location=_location("DEU"), furnace_groups=[candidate])
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    bus = SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=H2DRIQuotaConfig(
                    enabled=True, demand_share=0.10, start_year=2030, overbuild_margin=0.0, iron_per_steel=1.0
                ),
                construction_time=4,
                capacity_limit=0.95,
                output_dir=tmp_path,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: [plant]),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center])),
        ),
        handle=lambda _command: None,
    )

    result = force_h2_dri_capacity(bus)
    forced = pd.read_csv(tmp_path / "data" / "h2_dri_quota" / "forced_projects.csv")

    assert result is not None
    assert result.forced_projects_npv_usd == pytest.approx(-75.0)
    assert result.indicative_policy_support_npv_usd == pytest.approx(75.0)
    assert forced.loc[0, "latest_npv_usd"] == pytest.approx(-75.0)
    assert forced.loc[0, "indicative_policy_support_npv_usd"] == pytest.approx(75.0)


def test_opportunity_count_reserves_enough_regional_dri_candidates():
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    bus = SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=H2DRIQuotaConfig(
                    enabled=True,
                    demand_share=0.10,
                    start_year=2030,
                    overbuild_margin=0.10,
                    iron_per_steel=1.0,
                ),
                construction_time=4,
                capacity_limit=0.95,
                expanded_capacity=70.0,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: []),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center])),
        ),
    )

    assert required_h2_dri_opportunity_count(bus) == 2


def test_ordinary_gas_dri_is_not_treated_as_quota_candidate():
    gas = SimpleNamespace(
        capacity=200.0,
        status="considered",
        technology=SimpleNamespace(name="DRI", dynamic_business_case=[SimpleNamespace(reductant="hydrogen")]),
        chosen_reductant="natural_gas",
        quota_reductant_lock=None,
        h2_dri_quota_candidate=False,
    )
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    bus = SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=H2DRIQuotaConfig(enabled=True, demand_share=0.1, iron_per_steel=1.0),
                construction_time=4,
                capacity_limit=0.95,
                expanded_capacity=70.0,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: [SimpleNamespace(location=_location("DEU"), furnace_groups=[gas])]),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center])),
        ),
    )

    assert required_h2_dri_opportunity_count(bus) == 2


def test_forcing_ignores_higher_npv_ordinary_gas_candidate(tmp_path: Path):
    gas = SimpleNamespace(
        furnace_group_id="gas",
        capacity=200.0,
        status="considered",
        technology=SimpleNamespace(name="DRI", dynamic_business_case=[SimpleNamespace(reductant="hydrogen")]),
        chosen_reductant="natural_gas",
        quota_reductant_lock=None,
        h2_dri_quota_candidate=False,
        historical_npv_business_opportunities={2026: 1_000.0},
    )
    hydrogen = SimpleNamespace(
        furnace_group_id="hydrogen",
        capacity=200.0,
        status="considered",
        technology=SimpleNamespace(name="DRI", dynamic_business_case=[SimpleNamespace(reductant="hydrogen")]),
        chosen_reductant="hydrogen",
        quota_reductant_lock="hydrogen",
        h2_dri_quota_candidate=True,
        historical_npv_business_opportunities={2026: -100.0},
    )
    plants = [
        SimpleNamespace(plant_id="p-gas", location=_location("DEU"), furnace_groups=[gas]),
        SimpleNamespace(plant_id="p-hydrogen", location=_location("FRA"), furnace_groups=[hydrogen]),
    ]
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    commands = []
    bus = SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=H2DRIQuotaConfig(enabled=True, demand_share=0.1, iron_per_steel=1.0),
                construction_time=4,
                capacity_limit=0.95,
                output_dir=tmp_path,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: plants),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center])),
        ),
        handle=commands.append,
    )

    force_h2_dri_capacity(bus)

    assert [command.fg_id for command in commands] == ["hydrogen"]


def test_eaf_planner_forces_and_protects_best_european_candidate(tmp_path: Path):
    candidate = SimpleNamespace(
        furnace_group_id="eaf-best",
        capacity=200.0,
        status="considered",
        technology=SimpleNamespace(name="EAF"),
        historical_npv_business_opportunities={2026: 25.0},
        h2_dri_quota_protected=False,
        h2_dri_quota_eaf_candidate=True,
    )
    plant = SimpleNamespace(plant_id="p-eaf", location=_location("DEU"), furnace_groups=[candidate])
    demand_center = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): 1_000.0})
    commands = []
    bus = SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=H2DRIQuotaConfig(enabled=True, demand_share=0.1, iron_per_steel=1.0),
                construction_time=4,
                capacity_limit=0.95,
                expanded_capacity=200.0,
                output_dir=tmp_path,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: [plant]),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [demand_center])),
        ),
        handle=commands.append,
    )

    assert required_eu_eaf_opportunity_count(bus) == 0
    remaining = force_eu_eaf_capacity(bus)

    assert remaining == 0.0
    assert candidate.h2_dri_quota_protected is True
    assert [command.fg_id for command in commands] == ["eaf-best"]


def _diversification_bus(tmp_path, plants, target):
    cfg = H2DRIQuotaConfig(
        enabled=True,
        demand_share=1.0,
        start_year=2030,
        overbuild_margin=0,
        iron_per_steel=1.0,
        candidate_scope="global",
        diversify_supply=True,
    )
    dc = SimpleNamespace(center_of_gravity=_location("DEU"), demand_by_year={Year(2030): target})
    commands = []
    return SimpleNamespace(
        env=SimpleNamespace(
            year=Year(2026),
            config=SimpleNamespace(
                h2_dri_quota=cfg,
                construction_time=4,
                capacity_limit=1.0,
                expanded_capacity=2_500_000,
                output_dir=tmp_path,
            ),
        ),
        uow=SimpleNamespace(
            plants=SimpleNamespace(list=lambda: plants),
            repository=SimpleNamespace(demand_centers=SimpleNamespace(list=lambda: [dc])),
        ),
        handle=commands.append,
    ), commands


def _h2_plant(iso, name, npv, capacity=2_500_000, operating=False):
    fg = SimpleNamespace(
        furnace_group_id=name,
        capacity=capacity,
        status="operating" if operating else "considered",
        technology=SimpleNamespace(name="DRI"),
        chosen_reductant="hydrogen",
        h2_dri_quota_candidate=True,
        historical_npv_business_opportunities={2026: npv},
        lifetime=SimpleNamespace(time_frame=SimpleNamespace(start=2025, end=2050)),
    )
    return SimpleNamespace(plant_id=name, location=_location(iso), furnace_groups=[fg])


def test_diversified_forcing_chooses_least_support_across_countries(tmp_path):
    # China has ample cheap capacity; a third Chinese plant cannot replace Canada.
    plants = [_h2_plant("CHN", f"china-{i}", -1_000_000) for i in range(4)] + [
        _h2_plant("CAN", "canada", -2_000_000),
        _h2_plant("AUS", "australia", -9_000_000),
    ]
    bus, commands = _diversification_bus(tmp_path, plants, 7_500_000)
    result = force_h2_dri_capacity(bus)
    assert len(commands) == 3
    assert "canada" in [c.fg_id for c in commands]
    assert "australia" not in [c.fg_id for c in commands]
    assert sum(c.fg_id.startswith("china") for c in commands) == 2
    assert result.indicative_policy_support_npv_usd == pytest.approx(4_000_000)
    assert result.remaining_shortfall_t == pytest.approx(0)


def test_concentrated_existing_capacity_still_requires_foreign_candidates(tmp_path):
    plants = [_h2_plant("CHN", "existing", 0, capacity=30_000_000, operating=True)]
    bus, _ = _diversification_bus(tmp_path, plants, 10_000_000)
    assert required_h2_dri_opportunity_count(bus) == 2
    plants.extend([_h2_plant("CAN", f"canada-{i}", -1_000_000) for i in range(2)])
    result = force_h2_dri_capacity(bus)
    assert result.forced_projects == 2
    assert result.committed_nameplate_t == pytest.approx(5_000_000)
    assert result.remaining_shortfall_t == pytest.approx(0)


def test_small_quota_needs_only_one_plant_and_existing_assets_are_preferred(tmp_path):
    plants = [_h2_plant("CHN", "china", -1_000_000), _h2_plant("CAN", "canada", -3_000_000)]
    bus, commands = _diversification_bus(tmp_path, plants, 2_500_000)
    assert force_h2_dri_capacity(bus).forced_projects == 1
    assert [c.fg_id for c in commands] == ["china"]
    plants[0] = _h2_plant("CHN", "existing", 0, operating=True)
    assert force_h2_dri_capacity(bus).forced_projects == 0


@pytest.mark.parametrize("diversified", [False, True])
@pytest.mark.parametrize("product", ["iron", "steel"])
def test_flexible_h2_quota_uses_one_upscaled_project(tmp_path, diversified, product):
    from steelo.domain.quota_project_sizing import QuotaProjectSizing

    plants = [_h2_plant("DEU", "preferred", -1e9), _h2_plant("DEU", "other", -2e9)]
    bus, commands = _diversification_bus(tmp_path, plants, 2.8e6)
    bus.env.config.h2_dri_quota.overbuild_margin = 0.05
    bus.env.config.h2_dri_quota.diversify_supply = diversified
    bus.env.config.flexible_quota_project_sizing = True
    bus.env.get_bom_from_avg_boms = lambda _, tech, cap, reductant: ({"nameplate": cap}, 0.8, reductant, {})
    for plant in plants:
        fg = plant.furnace_groups[0]
        fg.energy_costs = {}
        fg.quota_project_sizing = QuotaProjectSizing(2026, 500_000, -500)
        if product == "steel":
            fg.technology.name = "EAF"
            fg.chosen_reductant = ""
            fg.h2_dri_quota_eaf_candidate = True

    if product == "iron":
        result = force_h2_dri_capacity(bus)
        assert result.required_production_t == pytest.approx(2.8e6)
        assert result.forced_nameplate_t == pytest.approx(2.94e6)
        assert result.indicative_policy_support_npv_usd == pytest.approx(1.22e9)
    else:
        assert force_eu_eaf_capacity(bus) == pytest.approx(0, abs=1e-5)
    assert [cmd.fg_id for cmd in commands] == ["preferred"]
    assert plants[0].furnace_groups[0].capacity == pytest.approx(2.94e6)
    assert plants[0].furnace_groups[0].historical_npv_business_opportunities[2026] == pytest.approx(-1.22e9)


def test_diversified_capacity_shortfall_is_country_capped(tmp_path):
    bus, _ = _diversification_bus(tmp_path, [_h2_plant("CHN", "china", -1e6, capacity=30e6)], 10e6)
    result = force_h2_dri_capacity(bus)
    assert result.forced_nameplate_t == pytest.approx(30e6)
    assert result.remaining_shortfall_t == pytest.approx(5e6)


def test_reservation_keeps_npv_ranked_alternatives_in_every_country():
    from steelo.h2_dri_quota.policy import reserve_country_candidates

    rows = [
        (npv, "iron", (0, i, iso), "DRI")
        for i, (npv, iso) in enumerate([(-1, "CHN"), (-2, "CHN"), (-3, "CHN"), (-4, "CAN"), (-5, "CAN"), (-6, "AUS")])
    ]
    assert [r[0] for r in reserve_country_candidates(rows, 2)] == [-1, -2, -4, -5, -6]


@pytest.mark.parametrize("target,expected_china", [(2.5e6, 2.5e6), (10e6, 5e6), (24e6, 6e6)])
def test_trade_caps_country_total_across_plants_and_preserves_row(tmp_path, target, expected_china):
    model, bus = _diversified_trade(tmp_path, target)
    # Minimise expensive alternatives to China; ROW remains unrestricted.
    model.objective = pyo.Objective(
        expr=sum(
            (0 if key[0].startswith("CHN") else 1) * model.allocation_variables[key]
            for key in model.allocation_variables
            if key[1] == "eu"
        )
    )
    pyo.SolverFactory("appsi_highs").solve(model)
    china = sum(
        pyo.value(model.allocation_variables[k])
        for k in model.allocation_variables
        if k[0].startswith("CHN") and k[1] == "eu"
    )
    assert china == pytest.approx(expected_china)
    assert pyo.value(model.allocation_variables[("CHN0", "row", "dri_high")]) == pytest.approx(10e6)


def _diversified_trade(tmp_path, target, actual=None):
    bus, _ = _diversification_bus(tmp_path, [], target)
    source_process = SimpleNamespace(technology="DRI", name="DRI_hydrogen", products=[])
    eaf_process = SimpleNamespace(technology="EAF", products=[SimpleNamespace(name="steel")])
    eu = SimpleNamespace(name="eu", location=_location("DEU"), process=eaf_process)
    row = SimpleNamespace(name="row", location=_location("USA"), process=eaf_process)
    commodity = SimpleNamespace(name="dri_high")
    arcs = []
    for iso in ["CHN", "CAN", "AUS", "BRA"]:
        for i in range(2):
            source = SimpleNamespace(name=f"{iso}{i}", location=_location(iso), process=source_process, capacity=20e6)
            arcs.extend([(source, eu, commodity), (source, row, commodity)])
    keys = [(a.name, b.name, c.name) for a, b, c in arcs]
    model = pyo.ConcreteModel()
    model.allocation_variables = pyo.Var(keys, bounds=(0, 20e6))
    model.total = pyo.Constraint(
        expr=sum(model.allocation_variables[k] for k in keys if k[1] == "eu") == (actual or target)
    )
    model.allocation_variables[("CHN0", "row", "dri_high")].fix(10e6)
    add_h2_dri_production_quota(SimpleNamespace(lp_model=model, legal_allocations=arcs), bus, 2030)
    return model, bus


def test_trade_cap_uses_actual_deliveries_above_quota(tmp_path):
    model, _ = _diversified_trade(tmp_path, target=10e6, actual=28e6)
    model.objective = pyo.Objective(expr=-sum(model.h2_dri_country_deliveries[iso] for iso in ["CHN"]))
    pyo.SolverFactory("appsi_highs").solve(model)
    assert pyo.value(model.h2_dri_country_deliveries["CHN"]) == pytest.approx(7e6)


def test_trade_solver_automatically_handles_exact_max_binary(tmp_path):
    import logging
    from steelo.domain.trade_modelling.trade_lp_modelling import TradeLPModel

    model, _ = _diversified_trade(tmp_path, 10e6)
    model.objective = pyo.Objective(expr=-model.h2_dri_country_deliveries["CHN"])
    trade = TradeLPModel.__new__(TradeLPModel)
    trade.lp_model = model
    trade.solver, trade.random_seed, trade.solver_options = "highs", 42, {}
    solver, result = trade._run_solver("hipo", False, logging.getLogger(__name__))
    assert solver.options["solver"] == "choose"
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    model.solutions.load_from(result)
    assert pyo.value(model.h2_dri_country_deliveries["CHN"]) == pytest.approx(5e6)
