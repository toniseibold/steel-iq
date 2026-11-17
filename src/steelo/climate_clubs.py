"""Run-local climate alliances; never modify workbook inputs or prepared caches."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from pathlib import Path

from steelo.domain.models import CarbonBorderMechanism, Subsidy
from steelo.h2_dri_quota.policy import EU_EFTA_UK_ISO3


PRESETS = {
    "europe": (),
    "china": ("CHN",),
    "india": ("IND",),
    "australia": ("AUS",),
    "canada": ("CAN",),
    "resource-partners": ("AUS", "CAN"),
    "southern-partners": ("BRA", "CHL", "ZAF"),
    "balanced": ("AUS", "CAN", "JPN", "KOR"),
    "india-plus": ("IND", "AUS", "CHL", "ZAF"),
    "china-plus": ("CHN", "AUS", "CHL", "ZAF"),
}
CLUB_COLUMN = "climate_club"


@dataclass
class ClimateClubConfig:
    presets: list[str] = field(default_factory=list)
    additional_members: list[str] = field(default_factory=list)
    join_sourcing: bool = False
    investment_parameters: str = "individual"
    investment_reference: str = "DEU"

    def __post_init__(self):
        self.additional_members = sorted({code.upper().strip() for code in self.additional_members})
        self.investment_reference = self.investment_reference.upper().strip()
        unknown = set(self.presets) - PRESETS.keys()
        if unknown:
            raise ValueError(f"Unknown climate club presets: {sorted(unknown)}")
        if any(len(code) != 3 or not code.isalpha() or not code.isascii() for code in self.additional_members):
            raise ValueError("Climate club members must be ISO-3 country codes")
        if self.investment_parameters not in {"individual", "same"}:
            raise ValueError("Climate club investment parameters must be 'individual' or 'same'")
        if self.investment_reference not in EU_EFTA_UK_ISO3:
            raise ValueError("Climate club investment reference must be an EU+EFTA+UK ISO-3 country")
        if not self.enabled and (self.join_sourcing or self.investment_parameters != "individual"):
            raise ValueError("Climate club sourcing/investment overrides require a club preset or members")

    @property
    def enabled(self) -> bool:
        return bool(self.presets or self.additional_members)

    @property
    def members(self) -> frozenset[str]:
        if not self.enabled:
            return frozenset()
        return (
            EU_EFTA_UK_ISO3
            | frozenset(self.additional_members)
            | frozenset(country for preset in self.presets for country in PRESETS[preset])
        )


def sourcing_members(config) -> frozenset[str]:
    """Eligible ore-reduction origins; European steel demand/destinations stay fixed."""
    club = getattr(config, "climate_club", None)
    return club.members if club is not None and club.enabled and club.join_sourcing else EU_EFTA_UK_ISO3


def border_members(config) -> frozenset[str]:
    club = getattr(config, "climate_club", None)
    return club.members if club is not None and club.enabled else EU_EFTA_UK_ISO3


def _clone_subsidy(subsidy, iso3):
    return Subsidy(
        scenario_name=subsidy.scenario_name,
        iso3=iso3,
        start_year=subsidy.start_year,
        end_year=subsidy.end_year,
        technology_name=subsidy.technology_name,
        cost_item=subsidy.cost_item,
        subsidy_type=subsidy.subsidy_type,
        subsidy_amount=subsidy.subsidy_amount,
    )


def _copy_subsidy_scheme(mapping, reference, partners):
    """Replace partner national AND provincial schemes; copy reference national rows only."""
    reference_scheme = mapping.get(reference, {})
    for key in list(mapping):
        if key.split(":", 1)[0] in partners:
            del mapping[key]
    for country in partners:
        mapping[country] = {
            tech: [_clone_subsidy(subsidy, country) for subsidy in subsidies]
            for tech, subsidies in reference_scheme.items()
        }


def apply_climate_club(env) -> None:
    """Apply once, after raw environment inputs load and before derived prices/plant costs."""
    club = getattr(env.config, "climate_club", None)
    if club is None or not club.enabled:
        return
    if getattr(env, "_climate_club_applied", False):
        raise ValueError("Climate club overrides have already been applied to this environment")
    mappings = {m.iso3: m for m in env.country_mappings._mappings.values()} if env.country_mappings else {}
    # Small territories may be absent in an input package; explicitly requested partners may not.
    requested = set(club.additional_members) | {c for preset in club.presets for c in PRESETS[preset]}
    missing = requested - mappings.keys()
    if missing:
        raise ValueError(f"Climate club members missing from country mappings: {sorted(missing)}")
    members = club.members & mappings.keys()
    partners = members - EU_EFTA_UK_ISO3
    eu_series = env.carbon_costs.get("EU")
    if not eu_series or not any(float(v) > 0 for v in eu_series.values()):
        raise ValueError("Climate club requires a non-zero EU carbon-price trajectory in the master inputs")
    european_mechanisms = [m for m in env.carbon_border_mechanisms if m.applying_region_column == "EU"]
    if not european_mechanisms:
        raise ValueError("Climate club requires an EU CBAM mechanism to inherit its start/end years")
    reference = club.investment_reference
    if club.investment_parameters == "same":
        for name in ("cost_of_debt_by_tech", "cost_of_equity_by_tech", "cost_of_capital_by_tech"):
            values = getattr(env, name, {})
            if not values.get(reference):
                raise ValueError(f"Climate club investment reference {reference} has no {name}")
            for country in partners:
                missing_techs = set(values.get(country, {})) - values[reference].keys()
                if missing_techs:
                    raise ValueError(f"Reference {reference} lacks {name} technologies: {sorted(missing_techs)}")
    before = {
        country: {
            "carbon_prices": copy.deepcopy(env.carbon_costs.get(country)),
            "cost_of_debt": copy.deepcopy(env.cost_of_debt_by_tech.get(country, {})),
            "cost_of_equity": copy.deepcopy(env.cost_of_equity_by_tech.get(country, {})),
            "wacc": copy.deepcopy(getattr(env, "cost_of_capital_by_tech", {}).get(country, {})),
        }
        for country in sorted(members)
    }
    # New objects, not modifications to CountryMapping instances shared with repositories/tests.
    for name, mapping in list(env.country_mappings._mappings.items()):
        replacement = copy.copy(mapping)
        setattr(replacement, CLUB_COLUMN, mapping.iso3 in members)
        env.country_mappings._mappings[name] = replacement
    for country in members:
        env.carbon_costs[country] = copy.deepcopy(eu_series)
    # Provincial series must not shadow the common national trajectory.
    for key in list(env.carbon_costs):
        if key.split(":", 1)[0] in members:
            env.carbon_costs[key] = copy.deepcopy(eu_series)
    env.carbon_costs[CLUB_COLUMN] = copy.deepcopy(eu_series)
    # Replace the European mechanisms rather than retaining a second, potentially
    # different EFTA price. Other unrelated border mechanisms remain unchanged.
    env.carbon_border_mechanisms = [
        m for m in env.carbon_border_mechanisms if m.applying_region_column not in {"EU", "EFTA_EUCU", "EFTA/EUCU"}
    ] + [
        CarbonBorderMechanism(
            mechanism_name=f"ClimateClub:{m.mechanism_name}",
            applying_region_column=CLUB_COLUMN,
            start_year=m.start_year,
            end_year=m.end_year,
            common_carbon_cost=True,
        )
        for m in european_mechanisms
    ]
    if club.investment_parameters == "same":
        for name in ("cost_of_debt_by_tech", "cost_of_equity_by_tech", "cost_of_capital_by_tech"):
            values = getattr(env, name)
            for country in partners:
                values[country] = copy.deepcopy(values[reference])
        for name in ("capex_subsidies", "opex_subsidies", "debt_subsidies"):
            _copy_subsidy_scheme(getattr(env, name), reference, partners)
        for mapping in env.energy_subsidies.values():
            _copy_subsidy_scheme(mapping, reference, partners)
    env._climate_club_applied = True
    if env.config.output_dir:
        path = Path(env.config.output_dir) / "climate_club_overrides.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "configured_members": sorted(club.members),
            "members": sorted(members),
            "missing_european_mapping_rows": sorted(EU_EFTA_UK_ISO3 - mappings.keys()),
            "partners": sorted(partners),
            "sourcing_members": sorted(sourcing_members(env.config)),
            "primary_steel_target_scope": "EU+EFTA+UK",
            "carbon_price_reference": "EU",
            "cbam_schedule_source": "EU",
            "subsidy_reference_scope": "national reference-country rows; partner regional rows replaced",
            "energy_price_note": "Precomputed electricity/hydrogen prices are not recalculated from financing rates",
            "investment_parameters": club.investment_parameters,
            "investment_reference": reference if club.investment_parameters == "same" else None,
            "before": before,
            "after": {
                c: {
                    "carbon_prices": env.carbon_costs[c],
                    "cost_of_debt": env.cost_of_debt_by_tech.get(c, {}),
                    "cost_of_equity": env.cost_of_equity_by_tech.get(c, {}),
                    "wacc": getattr(env, "cost_of_capital_by_tech", {}).get(c, {}),
                }
                for c in sorted(members)
            },
            "subsidies": {
                name: {
                    key: {tech: [vars(s) for s in rows] for tech, rows in scheme.items()}
                    for key, scheme in getattr(env, name).items()
                    if key.split(":", 1)[0] in members
                }
                for name in ("capex_subsidies", "opex_subsidies", "debt_subsidies")
            },
            "energy_subsidies": {
                carrier: {
                    key: {tech: [vars(s) for s in rows] for tech, rows in scheme.items()}
                    for key, scheme in mapping.items()
                    if key.split(":", 1)[0] in members
                }
                for carrier, mapping in env.energy_subsidies.items()
            },
        }
        path.write_text(json.dumps(report, indent=2, default=str))
