"""Run-local carbon-price sensitivity paths; prepared input caches stay unchanged."""

from __future__ import annotations

import csv
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from steelo.domain import Year


@dataclass
class CarbonPricePathConfig:
    """Optional linear trajectory for countries/blocs already pricing carbon.

    A missing target leaves workbook trajectories intact. Positive workbook
    trajectories from start_year onward opt in; all-zero/absent series do not.
    Prices before start_year are retained; prices after target_year are flat.
    """

    target_usd_per_t: float | None = None
    start_usd_per_t: float = 60.0
    start_year: int = 2025
    target_year: int = 2050

    def __post_init__(self):
        for name in ("start_usd_per_t", "target_usd_per_t"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.start_year < 0 or self.target_year <= self.start_year:
            raise ValueError("Carbon-price target_year must be greater than non-negative start_year")

    def price(self, year: int) -> float:
        if self.target_usd_per_t is None:
            raise ValueError("Carbon-price path has no target")
        progress = min(1.0, max(0.0, (year - self.start_year) / (self.target_year - self.start_year)))
        return self.start_usd_per_t + progress * (self.target_usd_per_t - self.start_usd_per_t)


def apply_carbon_price_path(env) -> None:
    """Override loaded country AND bloc schedules before any derived valuations.

    Bloc rows are used for common-price CBAM, so must track the same sensitivity.
    Country membership/zero-price exemptions from the prepared workbook remain
    authoritative. Climate-club overrides run afterwards and inherit this path.
    """
    cfg = getattr(env.config, "carbon_price_path", None)
    if cfg is None or cfg.target_usd_per_t is None:
        return
    modified = []
    for code, original in list(env.carbon_costs.items()):
        if not any(int(year) >= cfg.start_year and float(value) > 0 for year, value in original.items()):
            continue
        last_year = max(int(env.config.end_year), cfg.target_year, *(int(year) for year in original))
        series = {Year(int(year)): float(value) for year, value in original.items() if int(year) < cfg.start_year}
        series.update({Year(year): cfg.price(year) for year in range(cfg.start_year, last_year + 1)})
        env.carbon_costs[code] = series
        modified.append(code)
    env.clear_reductant_score_cache()
    logger = logging.getLogger(__name__)
    logger.info(
        "Carbon-price override: %.2f USD/t in %d to %.2f in %d, flat thereafter; %d country/bloc series updated",
        cfg.start_usd_per_t,
        cfg.start_year,
        cfg.target_usd_per_t,
        cfg.target_year,
        len(modified),
    )
    if not modified:
        logger.warning("Carbon-price override found no positive country/bloc trajectories; prices remain unchanged")
    if env.config.output_dir:
        path = Path(env.config.output_dir) / "data" / "carbon_price_override.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["country_or_bloc", "year", "carbon_price_usd_per_t"])
            for code in sorted(modified):
                for year, price in sorted(env.carbon_costs[code].items()):
                    writer.writerow([code, int(year), price])
