"""Read-only capacity screening and baseline candidate diagnostics.

Gross supply ignores competing demand and network/BOM restrictions. A positive
gap is evidence of insufficient aggregate capacity; zero is NOT evidence of
deliverability. Candidate NPVs remain baseline NPVs, not CBAM-aware valuations.
"""

import csv
from pathlib import Path

from steelo.h2_dri_quota.policy import EU_EFTA_UK_ISO3, is_h2_dri


def capacity_screen(bus) -> list[dict[str, object]]:
    cfg = getattr(bus.env.config, "primary_iron_assessment", None)
    if cfg is None or not cfg.enabled:
        return []
    year = int(bus.env.year)
    # Include the ordinary opportunity lifecycle, not only construction time.
    lead_time = bus.env.config.consideration_time + 1 + bus.env.config.construction_time
    end = min(int(bus.env.config.end_year), year + max(cfg.horizon_years, lead_time))
    demand_centers = [
        dc for dc in bus.uow.repository.demand_centers.list() if dc.center_of_gravity.iso3 in EU_EFTA_UK_ISO3
    ]
    plants = list(bus.uow.plants.list())
    rows = []
    for target_year in range(year, end + 1):
        missing = [dc.demand_center_id for dc in demand_centers if target_year not in dc.demand_by_year]
        known_demand = sum(float(dc.demand_by_year.get(target_year, 0.0)) for dc in demand_centers)
        complete = bool(demand_centers) and not missing
        share = cfg.share_in_year(target_year)
        requirement = known_demand * share * cfg.iron_per_steel if complete else None
        capacity = {"eu": 0.0, "row": 0.0, "h2": 0.0}
        for plant in plants:
            for fg in plant.furnace_groups:
                if str(fg.technology.product).casefold() != "iron":
                    continue
                if str(fg.status).casefold() not in {
                    "operating",
                    "operating pre-retirement",
                    "construction",
                }:
                    continue
                if not int(fg.lifetime.time_frame.start) <= target_year < int(fg.lifetime.time_frame.end):
                    continue
                amount = float(fg.capacity) * bus.env.config.capacity_limit
                capacity["eu" if plant.location.iso3 in EU_EFTA_UK_ISO3 else "row"] += amount
                if is_h2_dri(fg.technology.name, fg.chosen_reductant):
                    capacity["h2"] += amount
        gross = capacity["eu"] + capacity["row"]
        rows.append(
            {
                "assessment_year": year,
                "target_year": target_year,
                "scope": "EU+EFTA+UK",
                "basis": "steel_demand_equivalent",
                "demand_complete": complete,
                "missing_demand_centers": ";".join(missing),
                "known_steel_demand_t": known_demand,
                "primary_share": share,
                "iron_per_steel": cfg.iron_per_steel,
                "required_primary_iron_t": requirement,
                "eu_gross_supply_upper_bound_t": capacity["eu"],
                "row_gross_supply_upper_bound_t": capacity["row"],
                "global_h2_supply_upper_bound_t": capacity["h2"],
                "global_capacity_gap_lower_bound_t": (max(0.0, requirement - gross) if complete else None),
                "earliest_new_candidate_operation_year": year + lead_time,
                "new_candidate_can_operate": target_year >= year + lead_time,
                "deliverability_assessed": False,
                "cbam_aware_investment_assessed": False,
            }
        )
    return rows


def _write_partition(output_dir, name: str, year: int, rows: list[dict[str, object]]) -> None:
    """Overwrite one year's diagnostic partition so resumed runs do not duplicate it."""
    path = Path(output_dir) / "data" / "primary_iron_assessment" / f"{name}_{year}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.unlink(missing_ok=True)
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_capacity_screen(bus) -> None:
    rows = capacity_screen(bus)
    if rows:
        _write_partition(bus.env.config.output_dir, "capacity_screen", int(bus.env.year), rows)


def export_candidate_screen(bus, candidates: list[dict[str, object]]) -> None:
    """Preserve baseline H2 opportunity evidence without implying green demand."""
    cfg = getattr(bus.env.config, "primary_iron_assessment", None)
    if cfg is None or not cfg.enabled:
        return
    demand_centers = [
        dc for dc in bus.uow.repository.demand_centers.list() if dc.center_of_gravity.iso3 in EU_EFTA_UK_ISO3
    ]
    rows = []
    for candidate in candidates:
        row = dict(candidate)
        operation_year = int(row["operation_start_year"])
        complete = bool(demand_centers) and all(operation_year in dc.demand_by_year for dc in demand_centers)
        demand = sum(float(dc.demand_by_year.get(operation_year, 0.0)) for dc in demand_centers)
        row.update(
            {
                "valuation_basis": "baseline_product_market_not_destination_cbam",
                "primary_share_at_operation": cfg.share_in_year(operation_year),
                "required_primary_iron_at_operation_t": (
                    demand * cfg.share_in_year(operation_year) * cfg.iron_per_steel if complete else None
                ),
                "demand_complete_at_operation": complete,
                "deliverability_assessed": False,
                "missed_investment_proven": False,
            }
        )
        rows.append(row)
    _write_partition(bus.env.config.output_dir, "h2_candidates", int(bus.env.year), rows)
