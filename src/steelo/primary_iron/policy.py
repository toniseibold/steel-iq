"""Primary-derived steel floor and iron import carbon adjustment.

Credit is measured in steel tonnes using the same BOM coefficients as dispatch.
EU-origin tracking starts at ore reduction in EU, not at an intermediate's last
shipping point. Neither steel exports nor iron imports are prohibited.
"""

import csv
import logging
import math
from collections import defaultdict
from pathlib import Path

import pyomo.environ as pyo

from steelo.climate_clubs import border_members, sourcing_members
from steelo.domain.carbon_border import carbon_border_adjustment
from steelo.domain.trade_modelling.trade_lp_modelling import ProcessType
from steelo.h2_dri_quota.policy import EU_EFTA_UK_ISO3

IRON = frozenset(
    {"iron", "hot_metal", "pig_iron", "liquid_iron", "electrolytic_iron"}
    | {f"{form}_{grade}" for form in ("dri", "hbi") for grade in ("low", "mid", "high")}
)


def _is_ore(commodity: str) -> bool:
    return commodity == "iron_ore" or commodity.startswith(("io_", "iron_ore_"))


def _ratio(model, destination: str, commodity: str) -> float:
    value = model.bom_parameters.get((destination, commodity, "input_ratio"))
    if value is None or not math.isfinite(float(value)) or float(value) <= 0:
        raise ValueError(f"Primary-steel policy needs a positive BOM ratio for {destination}/{commodity}")
    return float(value)


def _add_eu_origin_tracking(trade_lp, eligible_iso3=EU_EFTA_UK_ISO3):
    """Conserved eligible-origin iron tags bounded by physical flows.

    Every output group has its own balance, matching the dispatch BOM. Ore
    reduced outside the eligible region creates no origin tags; imported ore
    does not change this. The sourcing flag can extend origins to club partners. Intermediates can carry existing tags through further processing.
    """
    m = trade_lp.lp_model
    iron_keys = [key for key in m.allocation_variables if key[2] in IRON]
    m.eu_origin_iron = pyo.Var(iron_keys, domain=pyo.NonNegativeReals)
    m.eu_origin_physical_bound = pyo.Constraint(
        iron_keys, rule=lambda model, f, t, c: model.eu_origin_iron[f, t, c] <= model.allocation_variables[f, t, c]
    )
    m.eu_origin_balance = pyo.ConstraintList()
    by_source = defaultdict(list)
    for key in iron_keys:
        by_source[key[0]].append(key)
    groups_by_output = defaultdict(set)
    for (destination, _), outputs in m.primary_outputs_of_feedstock.items():
        for output in outputs:
            if output in IRON:
                groups_by_output[destination, output].add(frozenset(outputs))
    for pc in trade_lp.process_centers:
        outgoing = by_source[pc.name]
        if not outgoing:
            continue
        groups = defaultdict(set)
        for key in outgoing:
            matching = groups_by_output[pc.name, key[2]]
            if not matching or pc.process.type != ProcessType.PRODUCTION:
                m.eu_origin_balance.add(m.eu_origin_iron[key] == 0)
                continue
            # Ambiguous output groups would allow counting one output twice.
            if len(matching) != 1:
                raise ValueError(f"Ambiguous primary-iron output groups at {pc.name}")
            groups[next(iter(matching))].add(key)
        for outputs, keys in groups.items():
            terms = []
            for key in m.inbound_arcs[pc.name]:
                commodity = key[2]
                if frozenset(m.primary_outputs_of_feedstock.get((pc.name, commodity), ())) != outputs:
                    continue
                if commodity in IRON:
                    terms.append(m.eu_origin_iron[key] / _ratio(m, pc.name, commodity))
                elif pc.location.iso3 in eligible_iso3 and _is_ore(commodity):
                    terms.append(m.allocation_variables[key] / _ratio(m, pc.name, commodity))
            m.eu_origin_balance.add(sum(m.eu_origin_iron[key] for key in keys) <= sum(terms))
    return m.eu_origin_iron


def _apply_iron_border_adjustment(trade_lp, destination_prices, applying_iso3=EU_EFTA_UK_ISO3):
    """Apply one net charge on all ROW iron arrivals into the full EU scope.

    Existing CBAM adjustments on these arcs are replaced, not added a second
    time. Intra-EU iron is exempt even where workbook bloc flags are incomplete.
    Resolved workbook prices are required; no arbitrary carbon price is invented.
    """
    m = trade_lp.lp_model
    objective_delta = []
    for source, destination, commodity in trade_lp.legal_allocations:
        if commodity.name not in IRON or destination.location.iso3 not in applying_iso3:
            continue
        if source.process.type != ProcessType.PRODUCTION:
            raise ValueError("Primary iron imports must have a production source with embedded-emissions accounting")
        key = (source.name, destination.name, commodity.name)
        imported = source.location.iso3 not in applying_iso3
        price = destination_prices.get(destination.location.iso3)
        if imported and price is None:
            raise ValueError(
                f"Missing destination carbon price for primary iron imported into {destination.location.iso3}"
            )
        embedded = source.emission_intensity + source.upstream_emission_intensity
        paid = source.production_cost + source.upstream_carbon_cost_paid
        if not all(math.isfinite(float(v)) for v in (embedded, paid, price or 0)):
            raise ValueError(f"Non-finite carbon inputs on {key}")
        desired = carbon_border_adjustment(
            embedded_emissions=embedded,
            carbon_paid=paid,
            destination_price=price or 0.0,
            destination_covered=imported,
        )
        previous = m.carbon_border_charge.get(key, 0.0)
        delta = desired - previous
        m.allocation_costs[key] += delta
        if desired:
            m.carbon_border_charge[key] = desired
        else:
            m.carbon_border_charge.pop(key, None)
        if delta:
            objective_delta.append(m.allocation_variables[key] * delta / trade_lp.real_life_costs_normalization_factor)
    m.objective.set_value(m.objective.expr + sum(objective_delta))


def add_primary_steel_policy(trade_lp, bus, year: int, destination_prices) -> None:
    cfg = getattr(bus.env.config, "primary_steel_policy", None)
    if cfg is None or not cfg.enabled or year < cfg.start_year:
        return
    centers = [dc for dc in bus.uow.repository.demand_centers.list() if dc.center_of_gravity.iso3 in EU_EFTA_UK_ISO3]
    if not centers or any(year not in dc.demand_by_year for dc in centers):
        raise ValueError(f"Primary-steel policy requires complete EU steel demand for {year}")
    demand = sum(float(dc.demand_by_year[year]) for dc in centers)
    if not math.isfinite(demand) or demand < 0:
        raise ValueError("EU steel demand must be finite and non-negative")
    _apply_iron_border_adjustment(trade_lp, destination_prices, border_members(bus.env.config))
    m = trade_lp.lp_model
    credited_flow = (
        _add_eu_origin_tracking(trade_lp, sourcing_members(bus.env.config))
        if cfg.iron_origin == "eu"
        else m.allocation_variables
    )
    weights = {}
    by_steelmaker = defaultdict(list)
    for source, destination, commodity in trade_lp.legal_allocations:
        if (
            commodity.name not in IRON
            or source.process.type != ProcessType.PRODUCTION
            or destination.process.type != ProcessType.PRODUCTION
            or destination.location.iso3 not in EU_EFTA_UK_ISO3
        ):
            continue
        outputs = set(m.primary_outputs_of_feedstock.get((destination.name, commodity.name), ()))
        if "steel" not in outputs:
            continue
        if outputs != {"steel"}:
            raise ValueError(f"Ambiguous steel output attribution at {destination.name}: {outputs}")
        key = (source.name, destination.name, commodity.name)
        weights[key] = 1.0 / _ratio(m, destination.name, commodity.name)
        by_steelmaker[destination.name].append(key)
    m.primary_steel_weights = weights
    m.primary_steel_output_bound = pyo.ConstraintList()
    for name, keys in by_steelmaker.items():
        # Do not credit inputs without matching steel output, including exports.
        steel_out = sum(m.allocation_variables[key] for key in m.outbound_arcs[name] if key[2] == "steel")
        m.primary_steel_output_bound.add(sum(credited_flow[key] * weights[key] for key in keys) <= steel_out)
    m.primary_steel_credited = pyo.Expression(expr=sum(credited_flow[key] * weight for key, weight in weights.items()))
    m.primary_steel_shortfall = pyo.Var(domain=pyo.NonNegativeReals, bounds=(0, demand * cfg.share_in_year(year)))
    m.primary_steel_target = demand * cfg.share_in_year(year)
    m.primary_steel_demand = demand
    m.primary_steel_floor = pyo.Constraint(
        expr=m.primary_steel_credited + m.primary_steel_shortfall >= m.primary_steel_target
    )
    m.objective.set_value(
        m.objective.expr
        + m.primary_steel_shortfall * cfg.shortfall_penalty_usd_per_t / trade_lp.real_life_costs_normalization_factor
    )
    logging.getLogger(__name__).info(
        "operation=primary_steel_policy year=%d target_steel_t=%.3f share=%.4f iron_origin=%s eligible_arcs=%d",
        year,
        m.primary_steel_target,
        cfg.share_in_year(year),
        cfg.iron_origin,
        len(weights),
    )


def export_primary_steel_policy(trade_lp, bus, year: int) -> None:
    cfg = getattr(bus.env.config, "primary_steel_policy", None)
    if cfg is None or cfg.enabled is not True:
        return
    m = trade_lp.lp_model
    if not hasattr(m, "primary_steel_floor") or trade_lp.allocations is None:
        return
    credited = pyo.value(m.primary_steel_credited)
    shortfall = pyo.value(m.primary_steel_shortfall)
    import_volume = 0.0
    import_charge = 0.0
    for source, destination, commodity in trade_lp.legal_allocations:
        if (
            commodity.name in IRON
            and source.location.iso3 not in border_members(bus.env.config)
            and destination.location.iso3 in border_members(bus.env.config)
        ):
            key = (source.name, destination.name, commodity.name)
            volume = pyo.value(m.allocation_variables[key])
            import_volume += volume
            import_charge += volume * m.carbon_border_charge.get(key, 0.0)
    row = {
        "year": year,
        "scope": "EU+EFTA+UK",
        "iron_origin": cfg.iron_origin,
        "eligible_iron_origin_iso3": ",".join(sorted(sourcing_members(bus.env.config)))
        if cfg.iron_origin == "eu"
        else "any",
        "steel_demand_t": m.primary_steel_demand,
        "primary_steel_share": cfg.share_in_year(year),
        "required_primary_steel_t": m.primary_steel_target,
        "lp_credited_primary_steel_t": credited,
        "lp_primary_steel_shortfall_t": shortfall,
        "shortfall_penalty_usd": shortfall * cfg.shortfall_penalty_usd_per_t,
        "lp_row_iron_imports_t": import_volume,
        "lp_row_iron_carbon_adjustment_usd": import_charge,
        "accounting_stage": "solved_lp_before_disaggregation",
    }
    path = Path(bus.env.config.output_dir) / "data" / "primary_steel_policy" / f"compliance_{year}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    logging.getLogger(__name__).info(
        "operation=primary_steel_compliance year=%d target_t=%.3f credited_t=%.3f shortfall_t=%.3f iron_cbam_usd=%.2f",
        year,
        m.primary_steel_target,
        credited,
        shortfall,
        import_charge,
    )


def audit_final_primary_steel(allocations, bus, year: int) -> None:
    """Audit delivered/disaggregated flows, including conserved origin if required.

    This does not modify physical allocations. It exposes disaggregation drift
    rather than reporting the clustered LP's compliance as final compliance.
    """
    cfg = getattr(bus.env.config, "primary_steel_policy", None)
    if cfg is None or cfg.enabled is not True or year < cfg.start_year:
        return
    pcs = {}
    flows = defaultdict(float)
    for (source, destination, commodity), volume in allocations.allocations.items():
        pcs[source.name] = source
        pcs[destination.name] = destination
        flows[source.name, destination.name, commodity.name] += volume
    m = pyo.ConcreteModel()
    m.allocation_variables = pyo.Var(list(flows), domain=pyo.NonNegativeReals)
    m.inbound_arcs = defaultdict(list)
    m.outbound_arcs = defaultdict(list)
    for key, volume in flows.items():
        m.allocation_variables[key].fix(volume)
        m.inbound_arcs[key[1]].append(key)
        m.outbound_arcs[key[0]].append(key)
    m.bom_parameters = {}
    m.primary_outputs_of_feedstock = {}
    for name, pc in pcs.items():
        for bom in pc.process.bill_of_materials:
            if bom.parameters.get("input_ratio") is not None:
                m.bom_parameters[name, bom.commodity.name, "input_ratio"] = bom.parameters["input_ratio"]
                m.primary_outputs_of_feedstock[name, bom.commodity.name] = [
                    output.name for output in bom.output_commodities
                ]
    from types import SimpleNamespace

    tracked = (
        _add_eu_origin_tracking(
            SimpleNamespace(lp_model=m, process_centers=list(pcs.values())), sourcing_members(bus.env.config)
        )
        if cfg.iron_origin == "eu"
        else m.allocation_variables
    )
    credited_by_destination = defaultdict(list)
    for key in flows:
        source, destination, commodity = key
        if (
            commodity in IRON
            and pcs[source].process.type == ProcessType.PRODUCTION
            and pcs[destination].location.iso3 in EU_EFTA_UK_ISO3
            and pcs[destination].process.type == ProcessType.PRODUCTION
            and set(m.primary_outputs_of_feedstock.get((destination, commodity), ())) == {"steel"}
        ):
            credited_by_destination[destination].append(tracked[key] / _ratio(m, destination, commodity))
    # Cap credit by actual steel outflow; never certify input overshoots as output.
    m.credited = pyo.Var(list(credited_by_destination), domain=pyo.NonNegativeReals)
    m.credit_bounds = pyo.ConstraintList()
    for destination, terms in credited_by_destination.items():
        steel = sum(flows[key] for key in m.outbound_arcs[destination] if key[2] == "steel")
        m.credit_bounds.add(m.credited[destination] <= sum(terms))
        m.credit_bounds.add(m.credited[destination] <= steel)
    if cfg.iron_origin == "eu" and credited_by_destination:
        m.objective = pyo.Objective(expr=sum(m.credited.values()), sense=pyo.maximize)
        result = pyo.SolverFactory("appsi_highs").solve(m)
        if result.solver.termination_condition != pyo.TerminationCondition.optimal:
            raise ValueError("Unable to certify EU-origin primary steel in final allocations")
        credited = sum(pyo.value(var) for var in m.credited.values())
    else:
        credited = sum(
            min(
                sum(pyo.value(term) for term in terms),
                sum(flows[key] for key in m.outbound_arcs[destination] if key[2] == "steel"),
            )
            for destination, terms in credited_by_destination.items()
        )
    centers = bus.uow.repository.demand_centers.list()
    target = cfg.share_in_year(year) * sum(
        float(dc.demand_by_year[year]) for dc in centers if dc.center_of_gravity.iso3 in EU_EFTA_UK_ISO3
    )
    shortfall = max(0.0, target - credited)
    path = Path(bus.env.config.output_dir) / "data" / "primary_steel_policy" / f"final_compliance_{year}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "year": year,
        "iron_origin": cfg.iron_origin,
        "eligible_iron_origin_iso3": ",".join(sorted(sourcing_members(bus.env.config)))
        if cfg.iron_origin == "eu"
        else "any",
        "required_primary_steel_t": target,
        "final_credited_primary_steel_t": credited,
        "final_primary_steel_shortfall_t": shortfall,
    }
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    logging.getLogger(__name__).info(
        "operation=primary_steel_final_compliance year=%d target_t=%.3f credited_t=%.3f shortfall_t=%.3f",
        year,
        target,
        credited,
        shortfall,
    )
