import csv
from collections import defaultdict
from types import SimpleNamespace as NS

import pyomo.environ as pyo
import pytest

from steelo.domain.trade_modelling.trade_lp_modelling import ProcessType
from steelo.primary_iron.policy import add_primary_steel_policy, audit_final_primary_steel, export_primary_steel_policy
from steelo.primary_iron.policy_config import PrimarySteelPolicyConfig


class Node:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def network(tmp_path, *, origin="any", local_capacity=200, foreign_capacity=200, launder=False, enabled=True):
    """Small mass-balanced network: EU steel exports, imported ore and scrap."""
    production = ProcessType.PRODUCTION
    nodes = {}
    for name, iso, kind, emissions, paid in [
        ("ore", "AUS", ProcessType.SUPPLY, 0, 0),
        ("grey", "SAU", production, 1.5, 0),
        ("local", "DEU", production, 0.1, 40),
        ("briquette", "FRA", production, 0, 0),
        ("scrap", "GBR", ProcessType.SUPPLY, 0, 0),
        ("eaf", "GBR", production, 0, 0),
        ("export", "USA", ProcessType.DEMAND, 0, 0),
    ]:
        nodes[name] = Node(
            name=name,
            location=NS(iso3=iso),
            process=NS(type=kind),
            emission_intensity=emissions,
            upstream_emission_intensity=0,
            production_cost=paid,
            upstream_carbon_cost_paid=0,
        )
    edges = [
        ("ore", "grey", "io_high"),
        ("ore", "local", "io_high"),
        ("local", "eaf", "dri_high"),
        ("scrap", "eaf", "scrap"),
        ("eaf", "export", "steel"),
    ]
    if launder:
        edges += [("grey", "briquette", "dri_high"), ("briquette", "eaf", "hbi_high")]
    else:
        edges += [("grey", "eaf", "dri_high")]
    m = pyo.ConcreteModel()
    m.allocation_variables = pyo.Var(edges, domain=pyo.NonNegativeReals)
    m.inbound_arcs = defaultdict(list)
    m.outbound_arcs = defaultdict(list)
    for key in edges:
        m.inbound_arcs[key[1]].append(key)
        m.outbound_arcs[key[0]].append(key)
    m.bom_parameters = {
        ("grey", "io_high", "input_ratio"): 1.5,
        ("local", "io_high", "input_ratio"): 1.5,
        ("briquette", "dri_high", "input_ratio"): 1.01,
        ("eaf", "dri_high", "input_ratio"): 1.2,
        ("eaf", "hbi_high", "input_ratio"): 1.2,
        ("eaf", "scrap", "input_ratio"): 1.1,
    }
    m.primary_outputs_of_feedstock = {
        ("grey", "io_high"): ["dri_high"],
        ("local", "io_high"): ["dri_high"],
        ("briquette", "dri_high"): ["hbi_high"],
        ("eaf", "dri_high"): ["steel"],
        ("eaf", "hbi_high"): ["steel"],
        ("eaf", "scrap"): ["steel"],
    }
    for name, node in nodes.items():
        node.process.bill_of_materials = [
            NS(
                commodity=NS(name=commodity),
                parameters={"input_ratio": ratio},
                output_commodities=[NS(name=output) for output in m.primary_outputs_of_feedstock[name, commodity]],
            )
            for (destination, commodity, _), ratio in m.bom_parameters.items()
            if destination == name
        ]
    m.mass_balance = pyo.ConstraintList()
    for node in ("grey", "local", "briquette", "eaf"):
        if not m.outbound_arcs[node]:
            continue
        m.mass_balance.add(
            sum(
                m.allocation_variables[key] / m.bom_parameters[node, key[2], "input_ratio"]
                for key in m.inbound_arcs[node]
            )
            == sum(m.allocation_variables[key] for key in m.outbound_arcs[node])
        )
    m.capacity = pyo.ConstraintList()
    for node, cap in [("grey", foreign_capacity), ("local", local_capacity)]:
        m.capacity.add(sum(m.allocation_variables[key] for key in m.outbound_arcs[node]) <= cap)
    m.allocation_variables["eaf", "export", "steel"].fix(100)
    m.allocation_costs = {
        key: 400 if key[0] == "grey" else 650 if key[0] == "local" else 50 if key[0] == "scrap" else 0 for key in edges
    }
    m.carbon_border_charge = {}
    m.objective = pyo.Objective(
        expr=sum(m.allocation_variables[key] * cost for key, cost in m.allocation_costs.items())
    )
    lp = NS(
        lp_model=m,
        legal_allocations=[(nodes[f], nodes[t], NS(name=c)) for f, t, c in edges],
        process_centers=list(nodes.values()),
        real_life_costs_normalization_factor=1,
        allocations=None,
    )
    cfg = PrimarySteelPolicyConfig(enabled=enabled, iron_origin=origin)
    center = NS(center_of_gravity=NS(iso3="GBR"), demand_by_year={2030: 100})
    bus = NS(
        env=NS(config=NS(primary_steel_policy=cfg, output_dir=tmp_path)),
        uow=NS(repository=NS(demand_centers=NS(list=lambda: [center]))),
    )
    return lp, bus


def solve(lp):
    solver = pyo.SolverFactory("appsi_highs")
    result = solver.solve(lp.lp_model)
    assert result.solver.termination_condition == pyo.TerminationCondition.optimal
    lp.allocations = NS()  # Mark successful solve for reporting.


def test_imported_grey_pays_cbam_and_only_primary_share_counts_even_when_steel_exported(tmp_path):
    lp, bus = network(tmp_path, local_capacity=0)
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    m = lp.lp_model
    assert pyo.value(m.primary_steel_credited) == pytest.approx(10)
    assert pyo.value(m.allocation_variables["grey", "eaf", "dri_high"]) == pytest.approx(12)
    assert pyo.value(m.allocation_variables["scrap", "eaf", "scrap"]) == pytest.approx(99)
    assert m.carbon_border_charge["grey", "eaf", "dri_high"] == 600
    assert pyo.value(m.primary_steel_shortfall) == 0
    export_primary_steel_policy(lp, bus, 2030)
    with (tmp_path / "data/primary_steel_policy/compliance_2030.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["lp_row_iron_carbon_adjustment_usd"]) == pytest.approx(7200)


def test_cbam_changes_dispatch_ranking_and_is_not_double_charged(tmp_path):
    lp, bus = network(tmp_path)
    m = lp.lp_model
    key = ("grey", "eaf", "dri_high")
    # Existing workbook CBAM has already charged 600.
    m.carbon_border_charge[key] = 600
    m.allocation_costs[key] += 600
    m.objective.set_value(m.objective.expr + m.allocation_variables[key] * 600)
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    assert m.allocation_costs[key] == 1000
    assert pyo.value(m.allocation_variables[key]) == 0
    assert pyo.value(m.allocation_variables["local", "eaf", "dri_high"]) == pytest.approx(12)


def test_eu_origin_tracks_ore_reduction_and_does_not_relabel_imported_iron(tmp_path):
    lp, bus = network(tmp_path, origin="eu", local_capacity=0, launder=True)
    # Grey DRI enters France and must pay at the first border, not again in UK.
    add_primary_steel_policy(lp, bus, 2030, {"FRA": 400, "GBR": 400})
    solve(lp)
    m = lp.lp_model
    assert pyo.value(m.primary_steel_credited) == 0
    assert pyo.value(m.primary_steel_shortfall) == pytest.approx(10)
    assert m.carbon_border_charge["grey", "briquette", "dri_high"] == 600
    assert ("briquette", "eaf", "hbi_high") not in m.carbon_border_charge


def test_eu_origin_allows_imported_ore_reduced_locally(tmp_path):
    lp, bus = network(tmp_path, origin="eu")
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    assert pyo.value(lp.lp_model.primary_steel_credited) == pytest.approx(10)
    assert pyo.value(lp.lp_model.allocation_variables["local", "eaf", "dri_high"]) == pytest.approx(12)


def test_no_iron_capacity_reports_shortfall_instead_of_infeasibility(tmp_path):
    lp, bus = network(tmp_path, local_capacity=0, foreign_capacity=0)
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    assert pyo.value(lp.lp_model.primary_steel_shortfall) == pytest.approx(10)


def test_disabled_does_not_change_dispatch_or_charge_imports(tmp_path):
    lp, bus = network(tmp_path, enabled=False)
    add_primary_steel_policy(lp, bus, 2030, {})
    solve(lp)
    assert not hasattr(lp.lp_model, "primary_steel_floor")
    assert pyo.value(lp.lp_model.allocation_variables["scrap", "eaf", "scrap"]) == pytest.approx(110)


def test_missing_price_and_demand_do_not_silently_exempt_imports(tmp_path):
    lp, bus = network(tmp_path)
    with pytest.raises(ValueError, match="Missing destination carbon price"):
        add_primary_steel_policy(lp, bus, 2030, {})
    bus.uow.repository.demand_centers.list()[0].demand_by_year = {}
    with pytest.raises(ValueError, match="complete EU steel demand"):
        add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})


def test_zero_share_and_ramp(tmp_path):
    lp, bus = network(tmp_path)
    bus.env.config.primary_steel_policy.ramp_years = 5
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    assert lp.lp_model.primary_steel_target == 0
    assert pyo.value(lp.lp_model.primary_steel_shortfall) == 0
    cfg = PrimarySteelPolicyConfig(enabled=True, demand_share=0.2, ramp_years=5)
    assert cfg.share_in_year(2029) == 0
    assert cfg.share_in_year(2035) == 0.2


@pytest.mark.parametrize("origin", ["any", "eu"])
def test_final_flow_audit_measures_realized_credit_and_detects_disaggregation_drift(tmp_path, origin):
    lp, bus = network(tmp_path, origin=origin)
    bus.env.config.primary_steel_policy.overbuild_margin = 0.05
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    assert lp.lp_model.primary_steel_target == pytest.approx(10)
    flows = {}
    for source, destination, commodity in lp.legal_allocations:
        value = pyo.value(lp.lp_model.allocation_variables[source.name, destination.name, commodity.name])
        # Model a disaggregation loss of half the local iron delivered to EAF.
        if source.name == "local":
            value /= 2
        if value > 0:
            flows[source, destination, Node(name=commodity.name)] = value
    audit_final_primary_steel(NS(allocations=flows), bus, 2030)
    with (tmp_path / "data/primary_steel_policy/final_compliance_2030.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["final_credited_primary_steel_t"]) == pytest.approx(5)
    assert float(row["final_primary_steel_shortfall_t"]) == pytest.approx(5)


def test_foreign_carbon_payment_is_credited(tmp_path):
    lp, bus = network(tmp_path, local_capacity=0)
    grey = next(pc for pc in lp.process_centers if pc.name == "grey")
    grey.production_cost = 200
    grey.upstream_emission_intensity = 0.5
    grey.upstream_carbon_cost_paid = 100
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    assert lp.lp_model.carbon_border_charge["grey", "eaf", "dri_high"] == 500


def test_finished_steel_imports_do_not_qualify(tmp_path):
    lp, bus = network(tmp_path, local_capacity=0, foreign_capacity=0)
    # Move steelmaking abroad and delivery into EU: output remains 100t.
    for pc in lp.process_centers:
        if pc.name == "eaf":
            pc.location.iso3 = "SAU"
        elif pc.name == "export":
            pc.location.iso3 = "GBR"
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    solve(lp)
    assert pyo.value(lp.lp_model.primary_steel_credited) == 0
    assert pyo.value(lp.lp_model.primary_steel_shortfall) == pytest.approx(10)


@pytest.mark.parametrize(
    "kwargs", [{"demand_share": 1.01}, {"iron_origin": "ROW"}, {"shortfall_penalty_usd_per_t": float("nan")}]
)
def test_policy_configuration_validation(kwargs):
    with pytest.raises(ValueError):
        PrimarySteelPolicyConfig(**kwargs)


@pytest.mark.parametrize("origin", ["any", "eu"])
@pytest.mark.parametrize("share", [0.1, 0.25, 0.5])
def test_policy_with_native_trade_model_build_and_charge_extraction(tmp_path, origin, share):
    from steelo.domain.trade_modelling.trade_lp_modelling import (
        BOMElement,
        Commodity,
        Process,
        ProcessCenter,
        ProcessConnector,
        TradeLPModel,
    )

    _, bus = network(tmp_path, origin=origin)
    bus.env.config.primary_steel_policy.demand_share = share
    materials = {name: Commodity(name) for name in ("io_high", "dri_high", "scrap", "steel")}

    def bom(name, feed, outputs, ratio):
        return BOMElement(name, materials[feed], [materials[c] for c in outputs], {"input_ratio": ratio})

    processes = {
        "ore": Process("ore", ProcessType.SUPPLY, [bom("ore", "io_high", ["io_high"], 1)]),
        "dri": Process("dri", ProcessType.PRODUCTION, [bom("reduction", "io_high", ["dri_high"], 1.5)]),
        "scrap": Process("scrap", ProcessType.SUPPLY, [bom("scrap", "scrap", ["scrap"], 1)]),
        "steel": Process(
            "eaf",
            ProcessType.PRODUCTION,
            [
                bom("primary", "dri_high", ["steel"], 1.2),
                bom("secondary", "scrap", ["steel"], 1.1),
            ],
        ),
        "export": Process("export", ProcessType.DEMAND, [bom("demand", "steel", [], 1)]),
    }
    pcs = {}
    for name, iso in [
        ("ore", "AUS"),
        ("dri", "SAU" if origin == "any" else "DEU"),
        ("scrap", "GBR"),
        ("steel", "GBR"),
        ("export", "USA"),
    ]:
        pcs[name] = ProcessCenter(
            name,
            processes[name],
            location=NS(iso3=iso, lat=0, lon=0),
            capacity=100 if name == "export" else 1000,
            production_cost=100 if name == "ore" else 50 if name == "scrap" else 0,
            emission_intensity=1.5 if name == "dri" else 0,
        )
    lp = TradeLPModel(distance_function=lambda *_: 0)
    lp.add_commodities(list(materials.values()))
    lp.add_processes(list(processes.values()))
    lp.add_process_centers(list(pcs.values()))
    lp.add_process_connectors(
        [
            ProcessConnector(processes[a], processes[b])
            for a, b in [("ore", "dri"), ("dri", "steel"), ("scrap", "steel"), ("steel", "export")]
        ]
    )
    lp.build_lp_model()
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400})
    result = pyo.SolverFactory("appsi_highs").solve(lp.lp_model)
    lp.solution_status = result.solver.status
    lp.extract_solution()
    assert pyo.value(lp.lp_model.primary_steel_credited) == pytest.approx(100 * share)
    assert pyo.value(lp.lp_model.primary_steel_shortfall) == pytest.approx(0)
    if origin == "any":
        assert lp.allocations.carbon_border_charges[pcs["dri"], pcs["steel"], materials["dri_high"]] == 600
    audit_final_primary_steel(lp.allocations, bus, 2030)


@pytest.mark.parametrize("join_sourcing", [False, True])
def test_club_iron_is_border_exempt_but_only_counts_when_sourcing_enabled(tmp_path, join_sourcing):
    from steelo.climate_clubs import ClimateClubConfig

    lp, bus = network(tmp_path, origin="eu", local_capacity=0)
    bus.env.config.climate_club = ClimateClubConfig(additional_members=["SAU"], join_sourcing=join_sourcing)
    # A large partner demand must not inflate the European primary-steel target.
    centers = bus.uow.repository.demand_centers.list()
    bus.uow.repository.demand_centers.list = lambda: centers + [
        NS(center_of_gravity=NS(iso3="SAU"), demand_by_year={2030: 10000})
    ]
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400, "SAU": 400})
    solve(lp)
    assert lp.lp_model.primary_steel_target == 10
    assert ("grey", "eaf", "dri_high") not in lp.lp_model.carbon_border_charge
    assert pyo.value(lp.lp_model.primary_steel_credited) == pytest.approx(10 if join_sourcing else 0)
    audit_final_primary_steel(
        NS(
            allocations={
                (f, t, Node(name=c.name)): pyo.value(lp.lp_model.allocation_variables[f.name, t.name, c.name])
                for f, t, c in lp.legal_allocations
            }
        ),
        bus,
        2030,
    )
    with (tmp_path / "data/primary_steel_policy/final_compliance_2030.csv").open() as handle:
        row = next(csv.DictReader(handle))
    assert float(row["final_credited_primary_steel_t"]) == pytest.approx(10 if join_sourcing else 0)


def test_club_sourcing_does_not_launder_nonmember_iron(tmp_path):
    from steelo.climate_clubs import ClimateClubConfig

    lp, bus = network(tmp_path, origin="eu", local_capacity=0, launder=True)
    bus.env.config.climate_club = ClimateClubConfig(presets=["australia"], join_sourcing=True)
    # Briquetting in an eligible partner cannot relabel Saudi ore reduction.
    next(pc for pc in lp.process_centers if pc.name == "briquette").location.iso3 = "AUS"
    add_primary_steel_policy(lp, bus, 2030, {"GBR": 400, "AUS": 400})
    solve(lp)
    assert pyo.value(lp.lp_model.primary_steel_credited) == 0
    assert lp.lp_model.carbon_border_charge["grey", "briquette", "dri_high"] == 600
