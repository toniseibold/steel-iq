"""Explicit domestic-capacity procurement for the primary-steel security policy.

This is a policy intervention, not a commercial price forecast. Existing assets
are retained only within their recorded lifetime. Additional projects can be
commissioned despite negative NPVs; their indicative support is reported. The
small planning network checks metallic compatibility and steel conversion, but
annual trade dispatch remains authoritative for ore availability, detailed
transport and operating costs. Regional dependent-input budgets apply here too.
"""

import csv
import logging
import math
from collections import defaultdict
from pathlib import Path

import pyomo.environ as pyo

from steelo.climate_clubs import sourcing_members
from steelo.domain.commands import UpdateFurnaceGroupStatus
from steelo.domain import Year
from steelo.domain.quota_project_sizing import quota_project_sizing, upsize_quota_project
from steelo.h2_dri_quota.policy import EU_EFTA_UK_ISO3
from steelo.primary_iron.policy import IRON, _is_ore

logger = logging.getLogger(__name__)
LIVE = {"operating", "operating pre-retirement", "construction"}


def domestic_policy(bus):
    cfg = getattr(bus.env.config, "primary_steel_policy", None)
    # Both sourcing modes require steelmaking in Europe. The origin switch
    # restricts iron suppliers, not participation in capacity planning.
    return cfg if cfg is not None and cfg.enabled else None


def _target(bus, year):
    cfg = domestic_policy(bus)
    if cfg is None or cfg.share_in_year(year) == 0:
        return 0.0
    centers = [d for d in bus.uow.repository.demand_centers.list() if d.center_of_gravity.iso3 in EU_EFTA_UK_ISO3]
    if not centers or any(year not in d.demand_by_year for d in centers):
        raise ValueError(f"Primary-steel capacity planning needs complete EU demand for {year}")
    return sum(float(d.demand_by_year[year]) for d in centers) * cfg.share_in_year(year)


def _npv(fg):
    values = fg.historical_npv_business_opportunities
    return float(values[max(values)]) if values else float("nan")


def _distance(a, b):
    lat1, lat2 = math.radians(a.lat), math.radians(b.lat)
    value = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(math.radians(b.lon - a.lon) / 2) ** 2
    )
    return 6371.0 * 2 * math.asin(min(1.0, math.sqrt(value)))


def _planning_feedstocks(bus, plant, fg, year):
    """Forecast the annual reductant pick without mutating the operating asset.

    A cheap route is not necessarily resource-feasible: the planning LP below
    must still budget its dependent inputs. In particular, never freeze today's
    coke/PCI route when the annual model will switch to bio-PCI before delivery.
    """
    feeds = fg.effective_primary_feedstocks
    reductant = fg.chosen_reductant
    forecast = getattr(bus.env, "reductant_score_series", None)
    if year != int(bus.env.year) and callable(forecast):
        cases = fg.technology.dynamic_business_case or []
        charges = {f.metallic_charge for f in cases if isinstance(f.metallic_charge, str)}
        if not charges:
            return [], reductant
        shares = getattr(fg, "output_shares", None) or {charge: 1 / len(charges) for charge in charges}
        # Match PAM's forward valuation using the site's locked energy stack.
        captive = getattr(fg, "captive_energy", None)
        series = forecast(
            plant.location,
            fg.technology.name,
            shares,
            Year(year),
            Year(year + 1),
            captive=captive,
            forced_reductant=getattr(fg, "quota_reductant_lock", None),
        )
        if len(series.picks) != 1:
            raise ValueError(f"Missing primary-steel reductant forecast for {fg.furnace_group_id}/{year}")
        reductant = series.picks[0]
        feeds = [f for f in cases if f.reductant == reductant]
    return feeds, reductant


def _dependent_inputs(feed):
    """Per tonne of output, using the same precedence as the trade BOM builder."""
    amounts = dict(getattr(feed, "secondary_feedstock", {}) or {})
    amounts.update(getattr(feed, "energy_requirements", {}) or {})
    amounts.update({k: v for k, v in (getattr(feed, "carbon_outputs", {}) or {}).items() if v})
    return amounts


def _resource_limits(bus, year):
    # The ordinary accessor reads env.year. Read the schedules directly so
    # future plans use future availability without changing global state.
    limits = {
        (c.secondary_feedstock_name, frozenset(c.region_iso3s)): float(c.get_constraint_for_year(Year(year)))
        for c in getattr(bus.env, "secondary_feedstock_constraints", [])
        if c.has_constraint_for_year(Year(year))
    }
    return [(resource, countries, limit) for (resource, countries), limit in limits.items()]


def capacity_plan(bus, year, *, candidates=False):
    """Return a compatible EU iron-to-steel plan, in tonnes (LP units are Mt).

    Maximize coverage first, then minimize policy support for whole new projects.
    Existing assets are preferred to construction. A project cannot supply more
    than its capacity, even if it offers several grades. Consumer capacity and
    each feedstock's maximum steel share are respected. CCS builds share the
    country's remaining storage headroom, rather than passing independent gates.
    All credited iron/steel production also consumes its BOM-dependent biomass,
    storage and other constrained inputs from shared target-year regional budgets.
    """
    required = _target(bus, year)
    target = required * (1 + domestic_policy(bus).overbuild_margin) if required else 0.0
    result = dict(
        required_t=required,
        target_t=target,
        covered_t=0.0,
        shortfall_t=target,
        retained=[],
        builds=[],
        reductants={},
        extra_capacity_t={},
    )
    if target == 0:
        return result
    units = 1e6
    nodes, fresh = {}, {}
    current = int(bus.env.year)
    for plant in bus.uow.plants.list():
        if domestic_policy(bus).iron_origin == "eu" and plant.location.iso3 not in sourcing_members(bus.env.config):
            continue
        for fg in plant.furnace_groups:
            # Partners may supply iron, but the floor still requires steel made in Europe.
            if plant.location.iso3 not in EU_EFTA_UK_ISO3 and fg.technology.product != "iron":
                continue
            if fg.capacity <= 0:
                continue
            status = fg.status.casefold()
            new = (
                candidates
                and status == "considered"
                and getattr(fg, "primary_steel_candidate_year", None) == current
                and math.isfinite(_npv(fg))
            )
            if new:
                available = current + bus.env.config.construction_time <= year
            else:
                available = status in LIVE and int(fg.lifetime.time_frame.start) <= year < int(
                    fg.lifetime.time_frame.end
                )
            if available:
                key = fg.furnace_group_id
                nodes[key] = (plant, fg)
                if new:
                    fresh[key] = fg

    producers, consumers, primary_share_limits = {}, {}, {}
    recipes, consumer_feeds = {}, {}
    for key, (plant, fg) in nodes.items():
        feeds, reductant = _planning_feedstocks(bus, plant, fg, year)
        result["reductants"][key] = reductant
        if fg.technology.product == "iron":
            outputs = set()
            for feed in feeds:
                if isinstance(feed.metallic_charge, str) and _is_ore(feed.metallic_charge):
                    products = set(feed.get_primary_outputs(bus.env.config.primary_products)) & IRON
                    outputs.update(products)
                    for product in products:
                        recipes[key, product, feed.metallic_charge] = feed
            if outputs:
                producers[key] = outputs
        elif fg.technology.product == "steel":
            inputs = {}
            for feed in feeds:
                if feed.metallic_charge in IRON and "steel" in feed.get_primary_outputs(
                    bus.env.config.primary_products
                ):
                    ratio = float(feed.required_quantity_per_ton_of_product)
                    share = float(feed.maximum_share_in_product if feed.maximum_share_in_product is not None else 1)
                    if not math.isfinite(ratio) or ratio <= 0:
                        raise ValueError(f"Invalid primary-steel planning BOM for {key}")
                    if share > 0:
                        inputs[feed.metallic_charge] = (ratio, share)
                        consumer_feeds[key, feed.metallic_charge] = feed
            if inputs:
                consumers[key] = inputs
                # Mandatory scrap/other charge occupies part of the steel output.
                # Count each metallic input once, as in the dispatch BOM.
                minimum_other = {
                    f.metallic_charge: float(getattr(f, "minimum_share_in_product", 0) or 0)
                    for f in feeds
                    if f.metallic_charge not in IRON
                    and "steel" in f.get_primary_outputs(bus.env.config.primary_products)
                }
                primary_share_limits[key] = max(0.0, 1.0 - sum(minimum_other.values()))
    arcs = {}
    for source, outputs in producers.items():
        for dest, inputs in consumers.items():
            for commodity in outputs & inputs.keys():
                distance = _distance(nodes[source][0].location, nodes[dest][0].location)
                if (
                    commodity in bus.env.config.closely_allocated_products
                    and distance > bus.env.config.hot_metal_radius
                ):
                    continue
                if (
                    commodity in bus.env.config.distantly_allocated_products
                    and distance <= bus.env.config.hot_metal_radius
                ):
                    continue
                arcs[source, dest, commodity] = inputs[commodity]
    if not arcs:
        return result
    m = pyo.ConcreteModel()
    m.flow = pyo.Var(list(arcs), domain=pyo.NonNegativeReals)
    m.production = pyo.Var(list(recipes), domain=pyo.NonNegativeReals)
    m.build = pyo.Var(list(fresh), domain=pyo.Binary)
    upsizable = {}
    if getattr(bus.env.config, "flexible_quota_project_sizing", False):
        for key, fg in fresh.items():
            if sizing := quota_project_sizing(fg, current):
                upsizable[key] = sizing
    m.extra = pyo.Var(list(upsizable), bounds=lambda _, key: (0, upsizable[key].max_extra_t / units))
    m.uncovered = pyo.Var(domain=pyo.NonNegativeReals, bounds=(0, target / units))
    m.bounds = pyo.ConstraintList()
    outgoing, incoming, by_feed = defaultdict(list), defaultdict(list), defaultdict(list)
    for key, (ratio, _) in arcs.items():
        outgoing[key[0]].append(m.flow[key])
        incoming[key[1]].append(m.flow[key] / ratio)
        by_feed[key[1], key[2]].append(m.flow[key] / ratio)

    def cap(key):
        amount = float(nodes[key][1].capacity) * bus.env.config.capacity_limit / units
        if key in upsizable:
            return amount * m.build[key] + m.extra[key] * bus.env.config.capacity_limit
        return amount * m.build[key] if key in fresh else amount

    sizing_bounds = defaultdict(list)

    def limit_flow(key, flow, share=1.0):
        m.bounds.add(flow <= cap(key) * share)
        if key in upsizable and share > 0:
            sizing_bounds[key].append(cap(key) - flow / share)

    for key, flows in outgoing.items():
        limit_flow(key, sum(flows))
    for key, flows in incoming.items():
        limit_flow(key, sum(flows), primary_share_limits[key])
    for (key, commodity), flows in by_feed.items():
        limit_flow(key, sum(flows), consumers[key][commodity][1])

    m.sizing_bound = pyo.Var(
        [(key, index) for key, bounds in sizing_bounds.items() for index in range(len(bounds))], domain=pyo.Binary
    )
    extended = defaultdict(list)
    for key, sizing in upsizable.items():
        bounds = sizing_bounds[key]
        binding = sum(m.sizing_bound[key, index] for index in range(len(bounds)))
        m.bounds.add(binding <= m.build[key])
        m.bounds.add(m.extra[key] <= sizing.max_extra_t / units * binding)
        maximum = (float(fresh[key].capacity) + sizing.max_extra_t) * bus.env.config.capacity_limit / units
        for index, slack in enumerate(bounds):
            # Upsize only if planned throughput (or a recipe limit) needs the added capacity.
            m.bounds.add(slack <= maximum * (1 - m.sizing_bound[key, index]))
            extended[fresh[key].technology.product].append(m.sizing_bound[key, index])
    for bindings in extended.values():
        m.bounds.add(sum(bindings) <= 1)
    # Track recipes explicitly: different ore grades can require different
    # amounts of biomass/CO2 storage. Alias outputs (hot metal/pig iron) share
    # the same plant capacity; they do not create extra iron.
    production_by_output, sales_by_output = defaultdict(list), defaultdict(list)
    resources = defaultdict(list)
    for recipe, feed in recipes.items():
        source, product, _ = recipe
        production_by_output[source, product].append(m.production[recipe])
        for resource, amount in _dependent_inputs(feed).items():
            if amount > 0:
                resources[resource, nodes[source][0].location.iso3].append(m.production[recipe] * amount)
    for arc, (ratio, _) in arcs.items():
        source, dest, product = arc
        sales_by_output[source, product].append(m.flow[arc])
        for resource, amount in _dependent_inputs(consumer_feeds[dest, product]).items():
            if amount > 0:
                resources[resource, nodes[dest][0].location.iso3].append(m.flow[arc] / ratio * amount)
    for key, production in production_by_output.items():
        m.bounds.add(sum(production) == sum(sales_by_output[key]))
    total_limits = defaultdict(float)
    for resource, countries, limit in _resource_limits(bus, year):
        total_limits[resource] += limit
        terms = [term for iso in countries for term in resources[resource, iso]]
        if terms:
            m.bounds.add(sum(terms) <= limit / units)
    # Dispatch creates one synthetic supplier capped at the sum of the regional
    # budgets. This also limits plants not covered by a named region.
    for resource, limit in total_limits.items():
        terms = [term for (name, _), values in resources.items() if name == resource for term in values]
        if terms:
            m.bounds.add(sum(terms) <= limit / units)
    needs = defaultdict(list)
    for key, fg in fresh.items():
        need = bus.env.get_co2_need(fg.technology, fg.capacity, result["reductants"][key])
        if need > 0:
            storage_need = m.build[key] * need / units
            if key in upsizable:
                storage_need += m.extra[key] * need / fg.capacity
            needs[nodes[key][0].location.iso3].append(storage_need)
    for iso, values in needs.items():
        m.bounds.add(sum(values) <= max(0, bus.env.get_co2_headroom(iso, year, 0.0)) / units)
    m.covered = pyo.Expression(expr=sum(sum(values) for values in incoming.values()))
    m.floor = pyo.Constraint(expr=m.covered + m.uncovered >= target / units)
    # Avoid unwanted surplus and choose the cheapest feasible whole-project set.
    m.ceiling = pyo.Constraint(expr=m.covered <= target / units)
    m.objective = pyo.Objective(expr=m.uncovered)
    solver = pyo.SolverFactory("appsi_highs")
    solved = solver.solve(m)
    if solved.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError("Primary-steel capacity planning failed")
    minimum_gap = max(0.0, pyo.value(m.uncovered))
    m.uncovered.fix(minimum_gap)
    # Positive baseline NPVs need no support. A small build cost avoids gratuitous
    # projects; a tiny flow cost chooses economical existing supply in ties.
    source_costs = {key: max(0.0, float(getattr(nodes[key][1], "unit_production_cost", 0))) for key in outgoing}
    steel_costs = {key: max(0.0, float(getattr(nodes[key][1], "unit_production_cost", 0))) for key in incoming}
    m.support = pyo.Var(list(upsizable), domain=pyo.NonNegativeReals)
    for key, sizing in upsizable.items():
        m.bounds.add(m.support[key] >= -_npv(fresh[key]) / units * m.build[key] - sizing.npv_per_extra_t * m.extra[key])
    m.objective.set_value(
        sum(
            m.build[key] + (m.support[key] if key in upsizable else max(0.0, -_npv(fg)) / units * m.build[key])
            for key, fg in fresh.items()
        )
        + sum(m.flow[key] * (1 + source_costs[key[0]] + steel_costs[key[1]] / arcs[key][0]) * 1e-6 for key in arcs)
    )
    solved = solver.solve(m)
    if solved.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError("Primary-steel project selection failed")
    used = set()
    for key in arcs:
        if pyo.value(m.flow[key]) * units > 1:
            used.update(key[:2])
    result.update(
        covered_t=pyo.value(m.covered) * units,
        shortfall_t=minimum_gap * units,
        retained=[nodes[key] for key in sorted(used) if key not in fresh],
        builds=[nodes[key] for key in fresh if pyo.value(m.build[key]) > 0.5],
        extra_capacity_t={key: pyo.value(m.extra[key]) * units for key in upsizable},
    )
    return result


def _write(bus, name, rows):
    if not rows:
        return
    path = Path(bus.env.config.output_dir) / "data" / "primary_steel_policy" / f"{name}_{int(bus.env.year)}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def retain_domestic_capacity(bus):
    """Run before PAM can close needed capacity; never extend a retirement date."""
    if domestic_policy(bus) is None:
        return
    for plant in bus.uow.plants.list():
        for fg in plant.furnace_groups:
            fg.primary_steel_protected = False
    rows = []
    now = int(bus.env.year)
    end = min(int(bus.env.config.end_year), now + bus.env.config.construction_time)
    for year in range(now, end + 1):
        plan = capacity_plan(bus, year)
        for plant, fg in plan["retained"]:
            fg.primary_steel_protected = True
            rows.append(
                dict(
                    planning_year=now,
                    target_year=year,
                    furnace_group_id=fg.furnace_group_id,
                    iso3=plant.location.iso3,
                    technology=fg.technology.name,
                    reductant=plan["reductants"][fg.furnace_group_id],
                    current_reductant=fg.chosen_reductant,
                    capacity_t=float(fg.capacity),
                    retirement_year=int(fg.lifetime.time_frame.end),
                )
            )
    _write(bus, "retained_capacity", rows)


def required_domestic_opportunities(bus):
    """Reserve EU candidates before the commercial global NPV truncation."""
    if domestic_policy(bus) is None:
        return 0
    year = int(bus.env.year) + bus.env.config.construction_time
    if year > int(bus.env.config.end_year):
        return 0
    plan = capacity_plan(bus, year)
    if plan["shortfall_t"] <= 1:
        return 0
    # Candidate pool per technology, not an enforced iron/steel conversion ratio.
    return math.ceil(plan["target_t"] * 1.5 / (bus.env.config.expanded_capacity * bus.env.config.capacity_limit)) + 1


def procure_domestic_capacity(bus):
    if domestic_policy(bus) is None:
        return
    year = int(bus.env.year) + bus.env.config.construction_time
    if year > int(bus.env.config.end_year):
        return
    before = capacity_plan(bus, year)
    if before["target_t"] == 0:
        return
    plan = capacity_plan(bus, year, candidates=True) if before["shortfall_t"] > 1 else before
    projects = []
    for plant, fg in plan["builds"]:
        npv = upsize_quota_project(bus, fg, plan["extra_capacity_t"].get(fg.furnace_group_id, 0), _npv(fg))
        fg.primary_steel_protected = True
        # Use the standard construction handler: lifetime, debt, capacity and
        # CO2 commitments follow the normal project lifecycle. Policy bypasses
        # commercial NPV/treasury and annual build-volume gates explicitly.
        bus.handle(
            UpdateFurnaceGroupStatus(fg_id=fg.furnace_group_id, plant_id=plant.plant_id, new_status="construction")
        )
        projects.append(
            dict(
                planning_year=int(bus.env.year),
                operation_start_year=year,
                plant_id=plant.plant_id,
                furnace_group_id=fg.furnace_group_id,
                iso3=plant.location.iso3,
                technology=fg.technology.name,
                reductant=fg.chosen_reductant,
                capacity_t=float(fg.capacity),
                baseline_npv_usd=npv,
                indicative_support_npv_usd=max(0.0, -npv),
            )
        )
    # Unselected policy-only opportunities must not enter the ordinary
    # consideration pipeline with NPVs valued on a different start date.
    for plant in bus.uow.plants.list():
        for fg in plant.furnace_groups:
            if (
                getattr(fg, "primary_steel_candidate_year", None) == int(bus.env.year)
                and fg.status.casefold() == "considered"
            ):
                bus.handle(
                    UpdateFurnaceGroupStatus(fg_id=fg.furnace_group_id, plant_id=plant.plant_id, new_status="discarded")
                )
    _write(bus, "capacity_projects", projects)
    _write(
        bus,
        "capacity_plan",
        [
            dict(
                planning_year=int(bus.env.year),
                target_year=year,
                required_primary_steel_t=plan["required_t"],
                planning_target_primary_steel_t=plan["target_t"],
                coverage_before_builds_t=before["covered_t"],
                planned_primary_steel_t=plan["covered_t"],
                remaining_capacity_shortfall_t=plan["shortfall_t"],
                new_projects=len(projects),
                indicative_support_npv_usd=sum(p["indicative_support_npv_usd"] for p in projects),
            )
        ],
    )
    logger.info(
        "operation=primary_steel_capacity_plan year=%d target_year=%d required_t=%.3f "
        "planning_target_t=%.3f planned_t=%.3f projects=%d shortfall_t=%.3f",
        bus.env.year,
        year,
        plan["required_t"],
        plan["target_t"],
        plan["covered_t"],
        len(projects),
        plan["shortfall_t"],
    )
    if plan["shortfall_t"] > 1:
        logger.warning(
            "operation=primary_steel_capacity_shortfall year=%d target_year=%d shortfall_t=%.3f",
            bus.env.year,
            year,
            plan["shortfall_t"],
        )
