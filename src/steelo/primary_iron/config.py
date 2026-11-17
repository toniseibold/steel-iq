"""Inputs for the diagnostic phase; these do not enforce production."""

import math
from dataclasses import dataclass


@dataclass
class PrimaryIronAssessmentConfig:
    enabled: bool = False
    demand_share: float = 0.10
    start_year: int = 2030
    ramp_years: int = 0
    # Explicit scenario conversion, not a technology-specific BOM coefficient.
    iron_per_steel: float = 1.1
    horizon_years: int = 15

    def __post_init__(self) -> None:
        if not math.isfinite(self.demand_share) or not 0 <= self.demand_share <= 1:
            raise ValueError("demand_share must be finite and within [0, 1]")
        if not math.isfinite(self.iron_per_steel) or self.iron_per_steel <= 0:
            raise ValueError("iron_per_steel must be finite and positive")
        for name in ("start_year", "ramp_years", "horizon_years"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")

    def share_in_year(self, year: int) -> float:
        """Ramp from zero at start_year to the full share ramp_years later."""
        if year < self.start_year:
            return 0.0
        if self.ramp_years == 0:
            return self.demand_share
        return self.demand_share * min(1.0, (year - self.start_year) / self.ramp_years)
