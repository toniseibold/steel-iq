"""Capacity and investment appraisal for an upsized quota project."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from .constants import Volumes

if TYPE_CHECKING:
    from steelo.service_layer.message_bus import MessageBus
    from .models import FurnaceGroup


MAX_QUOTA_PROJECT_UPSIZE = 0.20


@dataclass(frozen=True)
class QuotaProjectSizing:
    valuation_year: int
    max_extra_t: float
    npv_per_extra_t: float


def quota_project_sizing(fg: "FurnaceGroup", year: int) -> QuotaProjectSizing | None:
    sizing = getattr(fg, "quota_project_sizing", None)
    if sizing is not None and sizing.valuation_year == year and fg.status.casefold() == "considered":
        return sizing
    return None


def upsize_quota_project(bus: "MessageBus", fg: "FurnaceGroup", extra_t: float, base_npv: float) -> float:
    """Commit the sized BOM and construction-date NPV before the normal construction handler runs."""
    if extra_t <= 1e-4:
        return base_npv
    year = int(bus.env.year)
    sizing = quota_project_sizing(fg, year)
    if sizing is None or extra_t > sizing.max_extra_t + 1e-4:
        raise ValueError(f"Invalid capacity increase for quota project {fg.furnace_group_id}")
    capacity = float(fg.capacity) + min(extra_t, sizing.max_extra_t)
    bom, _, reductant, shares = bus.env.get_bom_from_avg_boms(
        fg.energy_costs, fg.technology.name, capacity, fg.chosen_reductant
    )
    if bom is None or reductant != fg.chosen_reductant:
        raise ValueError(f"Could not rebuild the selected recipe for quota project {fg.furnace_group_id}")
    npv = base_npv + (capacity - fg.capacity) * sizing.npv_per_extra_t
    fg.capacity = Volumes(capacity)
    fg.bill_of_materials = bom
    fg.output_shares = shares
    fg.historical_npv_business_opportunities[year] = npv
    fg.quota_project_sizing = None
    return npv
