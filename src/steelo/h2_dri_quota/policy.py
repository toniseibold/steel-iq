"""Investment and trade enforcement for the European H2-DRI quota."""

from __future__ import annotations

import csv
import logging
import math
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyomo.environ as pyo

from steelo.domain import Year
from steelo.domain.commands import UpdateFurnaceGroupStatus
from steelo.domain.quota_project_sizing import quota_project_sizing, upsize_quota_project

if TYPE_CHECKING:
    from steelo.domain.trade_modelling.trade_lp_modelling import TradeLPModel
    from steelo.service_layer.message_bus import MessageBus


EU_EFTA_UK_ISO3 = frozenset(
    {
        "AUT",
        "BEL",
        "BGR",
        "HRV",
        "CYP",
        "CZE",
        "DNK",
        "EST",
        "FIN",
        "FRA",
        "DEU",
        "GRC",
        "HUN",
        "IRL",
        "ITA",
        "LVA",
        "LTU",
        "LUX",
        "MLT",
        "NLD",
        "POL",
        "PRT",
        "ROU",
        "SVK",
        "SVN",
        "ESP",
        "SWE",
        "ISL",
        "LIE",
        "NOR",
        "CHE",
        "GBR",
    }
)
IRON_COMMODITIES = frozenset({"dri_low", "dri_mid", "dri_high", "hbi_low", "hbi_mid", "hbi_high"})

logger = logging.getLogger(__name__)


# Physical tonnes per year; these limits concern EU deliveries, not world output.
COUNTRY_DELIVERY_FLOOR_T = 5_000_000.0
COUNTRY_DELIVERY_SHARE = 0.25


def country_delivery_limit(total_t: float) -> float:
    return max(COUNTRY_DELIVERY_FLOOR_T, COUNTRY_DELIVERY_SHARE * total_t)


def reserve_country_candidates(ranked: list, count: int) -> list:
    """Keep the best ``count`` hydrogen-valued opportunities in every country."""
    counts = {}
    result = []
    for row in ranked:
        iso3 = row[2][2]  # site_id = (latitude, longitude, iso3)
        if counts.get(iso3, 0) < count:
            result.append(row)
            counts[iso3] = counts.get(iso3, 0) + 1
    return result


def _capped_capacity(by_country: dict[str, float], limit: float) -> float:
    return sum(min(amount, limit) for amount in by_country.values())


def _select_quota_projects(
    candidates: list,
    existing: dict[str, float],
    target: float,
    limit: float,
    *,
    solver_backend: str = "highs",
    sizing_year: int | None = None,
) -> list:
    """Minimize project NPV support after maximizing feasible coverage.

    Planning uses quota deliveries (rather than unknown future surplus trade),
    scaling both the target and country allowance by the overbuild/utilisation
    factor. Whole plants may exceed their country's credited delivery capacity.
    """
    candidates = [row for row in candidates if math.isfinite(row[0])]
    if not candidates:
        return []
    units = 1e6
    m = pyo.ConcreteModel()
    m.build = pyo.Var(range(len(candidates)), domain=pyo.Binary)
    upsizable = {}
    if sizing_year is not None:
        for i, (_, _, fg) in enumerate(candidates):
            if sizing := quota_project_sizing(fg, sizing_year):
                upsizable[i] = sizing
    m.extra = pyo.Var(list(upsizable), bounds=lambda _, i: (0, upsizable[i].max_extra_t / units))
    m.resize = pyo.Var(list(upsizable), domain=pyo.Binary)
    m.extra_support = pyo.Var(list(upsizable), domain=pyo.NonNegativeReals)
    countries = sorted(set(existing) | {plant.location.iso3 for _, plant, _ in candidates})
    m.credit = pyo.Var(countries, bounds=(0, limit / units))
    m.capacity = pyo.ConstraintList()
    if upsizable:
        resizing = sum(m.resize.values())
        m.capacity.add(resizing <= 1)
        m.country_capped = pyo.Var(countries, domain=pyo.Binary)
        for i, sizing in upsizable.items():
            m.capacity.add(m.resize[i] <= m.build[i])
            m.capacity.add(m.extra[i] <= sizing.max_extra_t / units * m.resize[i])
            m.capacity.add(
                m.extra_support[i] >= -candidates[i][0] / units * m.build[i] - sizing.npv_per_extra_t * m.extra[i]
            )
    for iso3 in countries:
        sources = [(i, fg) for i, (_, plant, fg) in enumerate(candidates) if plant.location.iso3 == iso3]
        flexible = [i for i, _ in sources if i in upsizable]
        base = min(existing.get(iso3, 0.0), limit) / units
        offered = base + sum(float(fg.capacity) / units * m.build[i] for i, fg in sources)
        offered += sum(m.extra[i] for i in flexible)
        m.capacity.add(m.credit[iso3] <= offered)
        if upsizable:
            maximum = base + sum(float(fg.capacity) / units for _, fg in sources)
            maximum += sum(upsizable[i].max_extra_t / units for i in flexible)
            capped = m.country_capped[iso3]
            # With an upsized project, credit the full available supply up to
            # each country's limit. The resized project's country must use its extra tonnes.
            m.capacity.add(m.credit[iso3] >= offered - maximum * (1 - resizing + capped))
            m.capacity.add(m.credit[iso3] >= limit / units * (resizing + capped - 1))
            m.capacity.add(capped + sum(m.resize[i] for i in flexible) <= 1)
    m.shortfall = pyo.Var(bounds=(0, target / units))
    m.coverage = pyo.Constraint(expr=sum(m.credit.values()) + m.shortfall == target / units)
    m.objective = pyo.Objective(expr=m.shortfall)
    solver = pyo.SolverFactory({"highs": "appsi_highs", "gurobi": "appsi_gurobi"}[solver_backend])
    solver.options["MIPGap" if solver_backend == "gurobi" else "mip_rel_gap"] = 0.0
    if allocated_cpus := os.environ.get("SLURM_CPUS_PER_TASK"):
        solver.options["Threads" if solver_backend == "gurobi" else "threads"] = int(allocated_cpus)

    def solve():
        result = solver.solve(m)
        if result.solver.termination_condition != pyo.TerminationCondition.optimal:
            raise RuntimeError("H2-DRI quota project selection failed")

    solve()
    m.shortfall.fix(max(0.0, pyo.value(m.shortfall)))
    m.support = pyo.Expression(
        expr=sum(
            m.extra_support[i] if i in upsizable else max(0.0, -npv) / units * m.build[i]
            for i, (npv, _, _) in enumerate(candidates)
        )
    )
    m.objective.set_value(m.support)
    solve()
    m.minimum_support = pyo.Constraint(expr=m.support <= pyo.value(m.support) + 1e-8)
    # Prefer fewer projects, then the highest NPVs within equal-support choices.
    ranks = {
        i: rank for rank, i in enumerate(sorted(range(len(candidates)), key=lambda i: candidates[i][0], reverse=True))
    }
    m.objective.set_value(sum((1 + ranks[i] / (len(candidates) + 1) ** 2) * m.build[i] for i in range(len(candidates))))
    solve()
    return [
        (*row, pyo.value(m.extra[i]) * units if i in upsizable else 0.0)
        for i, row in enumerate(candidates)
        if pyo.value(m.build[i]) > 0.5
    ]


def is_h2_dri(technology: object, reductant: object) -> bool:
    """Return whether a technology/reductant pair is hydrogen-fired DRI."""

    return str(technology).strip().casefold() == "dri" and str(reductant).strip().casefold() == "hydrogen"


def _supports_hydrogen(furnace_group: object) -> bool:
    feedstocks = getattr(getattr(furnace_group, "technology", None), "dynamic_business_case", None) or []
    return any(str(getattr(feedstock, "reductant", "")).strip().casefold() == "hydrogen" for feedstock in feedstocks)


def regional_steel_demand(bus: "MessageBus", year: int) -> float:
    """Return EU27+EFTA+UK final steel demand in tonnes for ``year``."""

    target = Year(year)
    return float(
        sum(
            dc.demand_by_year.get(target, 0.0)
            for dc in bus.uow.repository.demand_centers.list()
            if dc.center_of_gravity.iso3 in EU_EFTA_UK_ISO3
        )
    )


def quota_production_target(bus: "MessageBus", year: int, config: object | None = None) -> float:
    """Physical H2-DRI tonnes required by the production quota."""

    if config is None:
        config = getattr(bus.env, "config", None)
    cfg = getattr(config, "h2_dri_quota", None)
    # Keeping this hook inert for legacy/test configurations is important: the
    # policy must not change ordinary trade models unless it is explicitly on.
    if cfg is None:
        return 0.0
    if not cfg.enabled or year < cfg.start_year:
        return 0.0
    return regional_steel_demand(bus, year) * cfg.demand_share * cfg.iron_per_steel


def _latest_npv(furnace_group: object) -> float:
    history = getattr(furnace_group, "historical_npv_business_opportunities", None) or {}
    finite = [float(value) for value in history.values() if value is not None and float(value) != float("-inf")]
    return finite[-1] if finite else float("-inf")


def _source_in_scope(iso3: str, cfg: object) -> bool:
    """Return whether an H2-DRI source is allowed by the configured merit order."""

    return getattr(cfg, "candidate_scope", "eu") == "global" or iso3 in EU_EFTA_UK_ISO3


def required_h2_dri_opportunity_count(bus: "MessageBus") -> int:
    """Return additional European DRI candidates needed for the next build decision.

    The ordinary opportunity selector keeps only the globally best location and
    technology pairs. A regional quota must therefore reserve enough European
    DRI candidates before that global truncation is applied.
    """

    cfg = getattr(getattr(bus.env, "config", None), "h2_dri_quota", None)
    if cfg is None or not cfg.enabled:
        return 0
    planning_year = int(bus.env.year)
    construction_time = bus.env.config.construction_time
    if planning_year + construction_time < cfg.start_year:
        return 0

    quota_year = max(cfg.start_year, planning_year + construction_time)
    required_production = quota_production_target(bus, quota_year)
    planned_nameplate = required_production / bus.env.config.capacity_limit * (1.0 + cfg.overbuild_margin)
    available_nameplate = 0.0
    by_country = {}
    for plant in bus.uow.plants.list():
        if not _source_in_scope(plant.location.iso3, cfg):
            continue
        for fg in plant.furnace_groups:
            if str(fg.technology.name).strip().casefold() != "dri":
                continue
            status = fg.status.casefold()
            if status in {"operating", "operating pre-retirement", "construction"}:
                if is_h2_dri(fg.technology.name, fg.chosen_reductant) and (
                    int(fg.lifetime.time_frame.start) <= quota_year < int(fg.lifetime.time_frame.end)
                ):
                    available_nameplate += float(fg.capacity)
                    iso3 = plant.location.iso3
                    by_country[iso3] = by_country.get(iso3, 0.0) + float(fg.capacity)
            elif status in {"considered", "announced"} and (
                getattr(fg, "h2_dri_quota_candidate", False) or getattr(fg, "quota_reductant_lock", None) == "hydrogen"
            ):
                available_nameplate += float(fg.capacity)
                iso3 = plant.location.iso3
                by_country[iso3] = by_country.get(iso3, 0.0) + float(fg.capacity)

    if getattr(cfg, "diversify_supply", False):
        limit = country_delivery_limit(required_production) / bus.env.config.capacity_limit * (1 + cfg.overbuild_margin)
        available_nameplate = _capped_capacity(by_country, limit)
    missing_nameplate = max(0.0, planned_nameplate - available_nameplate)
    candidate_capacity = float(bus.env.config.expanded_capacity)
    return math.ceil(missing_nameplate / candidate_capacity) if candidate_capacity > 0.0 else 0


def required_eu_eaf_opportunity_count(bus: "MessageBus") -> int:
    """Return the European EAF candidates needed to consume the quota iron."""

    cfg = getattr(getattr(bus.env, "config", None), "h2_dri_quota", None)
    if cfg is None or not cfg.enabled:
        return 0
    planning_year = int(bus.env.year)
    construction_time = bus.env.config.construction_time
    if planning_year + construction_time < cfg.start_year:
        return 0
    quota_year = max(cfg.start_year, planning_year + construction_time)
    required_steel = regional_steel_demand(bus, quota_year) * cfg.demand_share
    planned_nameplate = required_steel / bus.env.config.capacity_limit * (1.0 + cfg.overbuild_margin)
    available_nameplate = 0.0
    for plant in bus.uow.plants.list():
        if plant.location.iso3 not in EU_EFTA_UK_ISO3:
            continue
        for fg in plant.furnace_groups:
            if str(fg.technology.name).strip().casefold() != "eaf":
                continue
            status = fg.status.casefold()
            if status in {"operating", "operating pre-retirement", "construction"}:
                if int(fg.lifetime.time_frame.start) <= quota_year < int(fg.lifetime.time_frame.end):
                    available_nameplate += float(fg.capacity)
            elif status in {"considered", "announced"} and getattr(fg, "h2_dri_quota_eaf_candidate", False):
                available_nameplate += float(fg.capacity)
    missing_nameplate = max(0.0, planned_nameplate - available_nameplate)
    candidate_capacity = float(bus.env.config.expanded_capacity)
    return math.ceil(missing_nameplate / candidate_capacity) if candidate_capacity > 0.0 else 0


def force_eu_eaf_capacity(bus: "MessageBus") -> float:
    """Build and protect enough EU+EFTA+UK EAF nameplate for quota iron."""

    cfg = getattr(getattr(bus.env, "config", None), "h2_dri_quota", None)
    if cfg is None or not cfg.enabled:
        return 0.0
    planning_year = int(bus.env.year)
    quota_year = max(cfg.start_year, planning_year + bus.env.config.construction_time)
    if planning_year + bus.env.config.construction_time < cfg.start_year:
        return 0.0
    required_steel = regional_steel_demand(bus, quota_year) * cfg.demand_share
    planned_nameplate = required_steel / bus.env.config.capacity_limit * (1.0 + cfg.overbuild_margin)
    committed = 0.0
    operating: list[tuple[bool, object]] = []
    candidates: list[tuple[float, object, object]] = []
    for plant in bus.uow.plants.list():
        if plant.location.iso3 not in EU_EFTA_UK_ISO3:
            continue
        for fg in plant.furnace_groups:
            if str(fg.technology.name).strip().casefold() != "eaf":
                continue
            status = fg.status.casefold()
            if status in {"operating", "operating pre-retirement", "construction"}:
                if int(fg.lifetime.time_frame.start) <= quota_year < int(fg.lifetime.time_frame.end):
                    operating.append((bool(getattr(fg, "h2_dri_quota_protected", False)), fg))
            elif status in {"considered", "announced"} and getattr(fg, "h2_dri_quota_eaf_candidate", False):
                candidates.append((_latest_npv(fg), plant, fg))

    # Protect only the amount credited to this policy, preferring projects
    # already protected in prior planning years.
    for _already_protected, fg in sorted(operating, key=lambda item: item[0], reverse=True):
        if committed >= planned_nameplate:
            break
        fg.h2_dri_quota_protected = True
        committed += float(fg.capacity)

    gap = max(0.0, planned_nameplate - committed)
    forced = 0.0
    forced_rows: list[dict[str, object]] = []
    flexible = getattr(bus.env.config, "flexible_quota_project_sizing", False)
    selected = (
        _select_quota_projects(
            candidates,
            {"existing": committed},
            planned_nameplate,
            planned_nameplate,
            solver_backend=getattr(bus.env.config, "optimization_solver", "highs"),
            sizing_year=planning_year,
        )
        if flexible and gap > 0
        else [(*row, 0.0) for row in sorted(candidates, key=lambda item: item[0], reverse=True)]
    )
    for npv, plant, fg, extra_t in selected:
        if forced >= gap:
            break
        npv = upsize_quota_project(bus, fg, extra_t, npv)
        fg.h2_dri_quota_protected = True
        bus.handle(
            UpdateFurnaceGroupStatus(
                fg_id=fg.furnace_group_id,
                plant_id=plant.plant_id,
                new_status="construction",
            )
        )
        forced += float(fg.capacity)
        forced_rows.append(
            {
                "planning_year": planning_year,
                "quota_year": quota_year,
                "plant_id": plant.plant_id,
                "furnace_group_id": fg.furnace_group_id,
                "iso3": plant.location.iso3,
                "npv_construction_start_year": planning_year,
                "operation_start_year": planning_year + bus.env.config.construction_time,
                "latest_npv_usd": npv,
                "capacity_t": float(fg.capacity),
            }
        )
    remaining = max(0.0, gap - forced)
    logger.info(
        "operation=h2_dri_quota_eaf_capacity planning_year=%d quota_year=%d planned_nameplate_t=%.0f "
        "committed_nameplate_t=%.0f forced_nameplate_t=%.0f remaining_shortfall_t=%.0f",
        planning_year,
        quota_year,
        planned_nameplate,
        committed,
        forced,
        remaining,
    )
    if remaining > 1.0:
        logger.warning("[H2-DRI QUOTA] European EAF capacity plan remains %.0f t short", remaining)
    if forced_rows:
        policy_dir = bus.env.config.output_dir / "data" / "h2_dri_quota"
        policy_dir.mkdir(parents=True, exist_ok=True)
        _append_csv_rows(policy_dir / "forced_eaf_projects.csv", forced_rows)
    return remaining


@dataclass(frozen=True)
class ForcedCapacityResult:
    planning_year: int
    quota_year: int
    required_production_t: float
    planned_nameplate_t: float
    committed_nameplate_t: float
    forced_nameplate_t: float
    forced_projects: int
    forced_projects_npv_usd: float
    indicative_policy_support_npv_usd: float
    remaining_shortfall_t: float


def force_h2_dri_capacity(bus: "MessageBus") -> ForcedCapacityResult | None:
    """Force the best eligible opportunities into construction for a future quota year.

    The planning year is construction-time years before the first quota year and
    every year thereafter plans against the year in which newly started projects
    would commission. Existing operating/construction H2-DRI capacity is credited
    when its lifetime covers that quota year. Considered and announced European
    hydrogen-locked DRI opportunities are ranked by their hydrogen-specific NPV
    and forced into construction until the
    demand-equivalent target plus the configured capacity margin is covered.
    """

    cfg = getattr(getattr(bus.env, "config", None), "h2_dri_quota", None)
    if cfg is None or not cfg.enabled:
        return None

    planning_year = int(bus.env.year)
    quota_year = max(cfg.start_year, planning_year + bus.env.config.construction_time)
    if planning_year + bus.env.config.construction_time < cfg.start_year:
        return None

    required_production = quota_production_target(bus, quota_year)
    planned_nameplate = required_production / bus.env.config.capacity_limit * (1.0 + cfg.overbuild_margin)

    diversified = getattr(cfg, "diversify_supply", False)
    country_limit = (
        country_delivery_limit(required_production) / bus.env.config.capacity_limit * (1 + cfg.overbuild_margin)
    )
    by_country = {}
    committed = 0.0
    operating: list[tuple[bool, object, object]] = []
    candidates: list[tuple[float, object, object]] = []
    for plant in bus.uow.plants.list():
        if not _source_in_scope(plant.location.iso3, cfg):
            continue
        for fg in plant.furnace_groups:
            if str(fg.technology.name).strip().casefold() != "dri":
                continue
            status = fg.status.casefold()
            if status in {"operating", "operating pre-retirement", "construction"}:
                if is_h2_dri(fg.technology.name, fg.chosen_reductant) and (
                    int(fg.lifetime.time_frame.start) <= quota_year < int(fg.lifetime.time_frame.end)
                ):
                    operating.append((bool(getattr(fg, "h2_dri_quota_protected", False)), plant, fg))
            elif status in {"considered", "announced"} and (
                getattr(fg, "h2_dri_quota_candidate", False) or getattr(fg, "quota_reductant_lock", None) == "hydrogen"
            ):
                candidates.append((_latest_npv(fg), plant, fg))

    for _already_protected, plant, fg in sorted(operating, key=lambda item: item[0], reverse=True):
        if committed >= planned_nameplate:
            break
        iso3 = plant.location.iso3
        if diversified and by_country.get(iso3, 0.0) >= country_limit:
            continue
        fg.h2_dri_quota_protected = True
        fg.quota_reductant_lock = "hydrogen"
        by_country[iso3] = by_country.get(iso3, 0.0) + float(fg.capacity)
        committed = _capped_capacity(by_country, country_limit) if diversified else sum(by_country.values())

    gap = max(0.0, planned_nameplate - committed)
    forced_capacity = 0.0
    forced_projects = 0
    forced_projects_npv = 0.0
    indicative_policy_support_npv = 0.0
    forced_rows: list[dict[str, object]] = []
    flexible = getattr(bus.env.config, "flexible_quota_project_sizing", False)
    selected = (
        _select_quota_projects(
            candidates,
            by_country,
            planned_nameplate,
            country_limit if diversified else planned_nameplate,
            solver_backend=getattr(bus.env.config, "optimization_solver", "highs"),
            sizing_year=planning_year if flexible else None,
        )
        if diversified or (flexible and gap > 0)
        else [(*row, 0.0) for row in sorted(candidates, key=lambda item: item[0], reverse=True)]
    )
    for npv, plant, fg, extra_t in selected:
        if not (diversified or flexible) and forced_capacity >= gap:
            break
        if gap <= 0:
            break
        npv = upsize_quota_project(bus, fg, extra_t, npv)
        # This candidate was valued with hydrogen locked. Reassert the lock
        # before construction so annual cost refreshes cannot change route.
        fg.quota_reductant_lock = "hydrogen"
        fg.h2_dri_quota_protected = True
        fg.chosen_reductant = "hydrogen"
        refresh_energy_cost = getattr(fg, "generate_energy_vopex_by_reductant", None)
        if callable(refresh_energy_cost):
            refresh_energy_cost(forced_reductant="hydrogen")
        rebuild_bom = getattr(bus.env, "get_bom_from_avg_boms", None)
        if callable(rebuild_bom):
            bom, _utilization, reductant, output_shares = rebuild_bom(
                fg.energy_costs,
                fg.technology.name,
                float(fg.capacity),
                "hydrogen",
            )
            if bom is None or str(reductant).casefold() != "hydrogen":
                raise ValueError(f"Unable to rebuild hydrogen BOM for quota project {fg.furnace_group_id}")
            fg.bill_of_materials = bom
            fg.output_shares = output_shares
        bus.handle(
            UpdateFurnaceGroupStatus(
                fg_id=fg.furnace_group_id,
                plant_id=plant.plant_id,
                new_status="construction",
            )
        )
        iso3 = plant.location.iso3
        by_country[iso3] = by_country.get(iso3, 0.0) + float(fg.capacity)
        forced_capacity += float(fg.capacity)
        forced_projects += 1
        forced_projects_npv += npv
        policy_support_npv = max(0.0, -npv)
        indicative_policy_support_npv += policy_support_npv
        forced_rows.append(
            {
                "planning_year": planning_year,
                "quota_year": quota_year,
                "plant_id": plant.plant_id,
                "furnace_group_id": fg.furnace_group_id,
                "iso3": plant.location.iso3,
                "technology": fg.technology.name,
                "chosen_reductant": fg.chosen_reductant,
                "candidate_scope": cfg.candidate_scope,
                "npv_route": "DRI hydrogen",
                "npv_construction_start_year": planning_year,
                "operation_start_year": planning_year + bus.env.config.construction_time,
                "latest_npv_usd": npv,
                "indicative_policy_support_npv_usd": policy_support_npv,
                "capacity_t": float(fg.capacity),
            }
        )
        logger.info(
            "[H2-DRI QUOTA] forced plant=%s fg=%s iso3=%s npv=%.2f capacity_t=%.0f quota_year=%d",
            plant.plant_id,
            fg.furnace_group_id,
            plant.location.iso3,
            npv,
            float(fg.capacity),
            quota_year,
        )

    remaining = (
        max(0.0, planned_nameplate - _capped_capacity(by_country, country_limit))
        if diversified
        else max(0.0, gap - forced_capacity)
    )
    result = ForcedCapacityResult(
        planning_year=planning_year,
        quota_year=quota_year,
        required_production_t=required_production,
        planned_nameplate_t=planned_nameplate,
        committed_nameplate_t=committed,
        forced_nameplate_t=forced_capacity,
        forced_projects=forced_projects,
        forced_projects_npv_usd=forced_projects_npv,
        indicative_policy_support_npv_usd=indicative_policy_support_npv,
        remaining_shortfall_t=remaining,
    )
    logger.info(
        "operation=h2_dri_quota_capacity planning_year=%d quota_year=%d required_production_t=%.0f "
        "planned_nameplate_t=%.0f committed_nameplate_t=%.0f forced_nameplate_t=%.0f "
        "forced_projects=%d forced_projects_npv_usd=%.0f indicative_policy_support_npv_usd=%.0f "
        "remaining_shortfall_t=%.0f",
        result.planning_year,
        result.quota_year,
        result.required_production_t,
        result.planned_nameplate_t,
        result.committed_nameplate_t,
        result.forced_nameplate_t,
        result.forced_projects,
        result.forced_projects_npv_usd,
        result.indicative_policy_support_npv_usd,
        result.remaining_shortfall_t,
    )
    if remaining > 1.0:
        logger.warning(
            "[H2-DRI QUOTA] Eligible hydrogen-DRI opportunities are %.0f t short of the "
            "%d capacity plan; the %d production quota may be infeasible",
            remaining,
            quota_year,
            quota_year,
        )
    policy_dir = bus.env.config.output_dir / "data" / "h2_dri_quota"
    policy_dir.mkdir(parents=True, exist_ok=True)
    plan_path = policy_dir / "capacity_plan.csv"
    plan_row = {
        "planning_year": result.planning_year,
        "quota_year": result.quota_year,
        "required_production_t": result.required_production_t,
        "planned_nameplate_t": result.planned_nameplate_t,
        "committed_nameplate_t": result.committed_nameplate_t,
        "forced_nameplate_t": result.forced_nameplate_t,
        "forced_projects": result.forced_projects,
        "forced_projects_npv_usd": result.forced_projects_npv_usd,
        "indicative_policy_support_npv_usd": result.indicative_policy_support_npv_usd,
        "remaining_shortfall_t": result.remaining_shortfall_t,
        "candidate_scope": cfg.candidate_scope,
        "diversify_supply": diversified,
        "country_delivery_limit_t": country_delivery_limit(required_production) if diversified else "",
    }
    _append_csv_rows(plan_path, [plan_row])
    if forced_rows:
        _append_csv_rows(policy_dir / "forced_projects.csv", forced_rows)
    return result


def _append_csv_rows(path: object, rows: list[dict[str, object]]) -> None:
    """Append homogeneous policy records while writing the header once."""

    from pathlib import Path

    destination = Path(path)
    is_new = not destination.exists()
    with destination.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def export_h2_dri_merit_order(output_dir: object, rows: list[dict[str, object]]) -> None:
    """Append one year's diagnostic H2-DRI merit order without affecting policy state."""

    if not rows:
        return
    from pathlib import Path

    destination = Path(output_dir) / "data" / "h2_dri_merit_order.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    _append_csv_rows(destination, rows)


def _add_country_delivery_caps(model, by_country, source_bounds, target):
    """Enforce country <= max(5 Mt, 25% of ACTUAL eligible deliveries).

    Above a 20 Mt quota the percentage branch is necessarily active and linear.
    Below it, one binary selects the common absolute/percentage branch exactly;
    country source capacities provide finite, physical big-M bounds.
    """
    model.h2_dri_eligible_deliveries = pyo.Expression(
        expr=sum(model.allocation_variables[key] for keys in by_country.values() for key in keys)
    )
    model.h2_dri_country_deliveries = pyo.Expression(
        sorted(by_country), rule=lambda m, iso: sum(m.allocation_variables[key] for key in by_country[iso])
    )
    model.h2_dri_country_caps = pyo.ConstraintList()
    if target >= COUNTRY_DELIVERY_FLOOR_T / COUNTRY_DELIVERY_SHARE:
        for iso in sorted(by_country):
            model.h2_dri_country_caps.add(
                model.h2_dri_country_deliveries[iso] <= COUNTRY_DELIVERY_SHARE * model.h2_dri_eligible_deliveries
            )
        return
    restricted = [iso for iso in sorted(by_country) if source_bounds[iso] > COUNTRY_DELIVERY_FLOOR_T]
    if not restricted:
        return
    model.h2_dri_percentage_cap_active = pyo.Var(domain=pyo.Binary)
    z = model.h2_dri_percentage_cap_active
    for iso in restricted:
        bound = source_bounds[iso]
        model.h2_dri_country_caps.add(
            model.h2_dri_country_deliveries[iso] <= COUNTRY_DELIVERY_FLOOR_T + (bound - COUNTRY_DELIVERY_FLOOR_T) * z
        )
        model.h2_dri_country_caps.add(
            model.h2_dri_country_deliveries[iso]
            <= COUNTRY_DELIVERY_SHARE * model.h2_dri_eligible_deliveries + bound * (1 - z)
        )


def add_h2_dri_production_quota(
    trade_lp: "TradeLPModel", bus: "MessageBus", year: int, config: object | None = None
) -> float:
    """Add the binding European H2-DRI-to-European-EAF lower bound to the LP."""

    target = quota_production_target(bus, year, config)
    if target <= 0.0:
        return 0.0

    eligible = []
    by_country = {}
    sources = {}
    cfg = getattr(config or getattr(bus.env, "config", None), "h2_dri_quota", None)
    diversified = getattr(cfg, "diversify_supply", False)
    blocked_non_eaf = 0
    for from_pc, to_pc, commodity in trade_lp.legal_allocations:
        if commodity.name not in IRON_COMMODITIES:
            continue
        if from_pc.process.technology.casefold() != "dri" or "hydrogen" not in from_pc.process.name.casefold():
            continue
        if not any(product.name == "steel" for product in to_pc.process.products):
            continue
        key = (from_pc.name, to_pc.name, commodity.name)
        if to_pc.process.technology.casefold() != "eaf":
            # H2-DRI is a quota-backed primary iron route in this policy and may
            # only be converted to steel in an EAF. This blocks BOF and any
            # other steelmaking destinations, including outside Europe.
            trade_lp.lp_model.allocation_variables[key].fix(0.0)
            blocked_non_eaf += 1
            continue
        if cfg is None or not _source_in_scope(from_pc.location.iso3, cfg):
            continue
        if to_pc.location.iso3 not in EU_EFTA_UK_ISO3:
            continue
        eligible.append(key)
        if diversified:
            iso3 = from_pc.location.iso3
            by_country.setdefault(iso3, []).append(key)
            capacity = getattr(from_pc, "capacity", None)
            if capacity is None or not math.isfinite(float(capacity)) or capacity < 0:
                raise ValueError(f"Diversified H2-DRI needs finite source capacity: {from_pc.name}")
            sources.setdefault(iso3, {})[from_pc.name] = float(capacity)

    if not eligible:
        raise ValueError(
            f"H2-DRI quota is active in {year}, but the trade LP has no eligible hydrogen-DRI to EU+EFTA+UK EAF arcs"
        )

    trade_lp.lp_model.h2_dri_quota_target_t = target
    trade_lp.lp_model.h2_dri_quota_arc_count = len(eligible)
    trade_lp.lp_model.h2_dri_non_eaf_arc_count = blocked_non_eaf
    trade_lp.lp_model.h2_dri_quota_constraint = pyo.Constraint(
        expr=sum(trade_lp.lp_model.allocation_variables[key] for key in eligible) >= target
    )
    if diversified:
        _add_country_delivery_caps(
            trade_lp.lp_model, by_country, {iso: sum(values.values()) for iso, values in sources.items()}, target
        )
    logger.info(
        "operation=h2_dri_quota_lp year=%d target_t=%.0f eligible_eaf_arcs=%d blocked_non_eaf_arcs=%d",
        year,
        target,
        len(eligible),
        blocked_non_eaf,
    )
    return target
