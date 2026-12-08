"""Security-of-supply policy for primary-derived steel made in EU+EFTA+UK."""

import math
from dataclasses import dataclass


@dataclass
class PrimarySteelPolicyConfig:
    enabled: bool = False
    demand_share: float = 0.10
    start_year: int = 2030
    ramp_years: int = 0
    iron_origin: str = "any"
    shortfall_penalty_usd_per_t: float = 5000.0
    overbuild_margin: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.demand_share) or not 0 <= self.demand_share <= 1:
            raise ValueError("demand_share must be finite and within [0, 1]")
        if self.iron_origin not in {"any", "eu"}:
            raise ValueError("iron_origin must be 'any' or 'eu'")
        for name in ("start_year", "ramp_years"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not math.isfinite(self.shortfall_penalty_usd_per_t) or self.shortfall_penalty_usd_per_t <= 0:
            raise ValueError("shortfall_penalty_usd_per_t must be finite and positive")
        if not math.isfinite(self.overbuild_margin) or self.overbuild_margin < 0:
            raise ValueError("overbuild_margin must be finite and non-negative")

    def share_in_year(self, year: int) -> float:
        if not self.enabled or year < self.start_year:
            return 0.0
        if self.ramp_years == 0:
            return self.demand_share
        return self.demand_share * min(1.0, (year - self.start_year) / self.ramp_years)
