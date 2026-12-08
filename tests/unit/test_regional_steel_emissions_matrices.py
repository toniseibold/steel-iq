import numpy as np
import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.regional_steel_emissions_matrices import (
    regional_metrics,
    direct_only_regional_summary,
    regional_site_totals,
)
from steelo.adapters.dataprocessing.postprocessing.scenario_emissions_matrices import DIRECT, INDIRECT


@pytest.fixture
def mixed_steel():
    meta = pd.DataFrame(
        [
            dict(
                furnace_group_id="iron",
                region="North America",
                iso3="CAN",
                product="iron",
                production=100,
                **{DIRECT: 100, INDIRECT: 10},
            ),
            dict(
                furnace_group_id="steel",
                region="Europe",
                iso3="DEU",
                product="steel",
                production=180,
                **{DIRECT: 20, INDIRECT: 4},
            ),
        ]
    )
    flows = pd.DataFrame(
        [
            dict(
                source_type="Plant-FurnaceGroup",
                source_id="iron",
                destination_type="Plant-FurnaceGroup",
                destination_id="steel",
                commodity="pig_iron",
                allocated_volume=100,
            ),
            dict(
                source_type="Supplier",
                source_id="scrap",
                destination_type="Plant-FurnaceGroup",
                destination_id="steel",
                commodity="scrap",
                allocated_volume=100,
            ),
            dict(
                source_type="Plant-FurnaceGroup",
                source_id="steel",
                destination_type="DemandCenter",
                destination_id="demand",
                commodity="steel",
                allocated_volume=180,
            ),
        ]
    )
    return meta, flows


def test_regional_all_primary_secondary_split_and_imported_iron(mixed_steel):
    meta, flows = mixed_steel
    result = {(r["region"], r["stage"]): r for r in regional_metrics(meta, flows, 1)}
    total, primary, secondary = [result["EU", stage] for stage in ["all", "primary", "secondary"]]
    assert total["intensity_tco2e_t"] == pytest.approx(134 / 180)
    assert primary["intensity_tco2e_t"] == pytest.approx(122 / 90)
    assert secondary["intensity_tco2e_t"] == pytest.approx(12 / 90)
    assert primary["production_t"] + secondary["production_t"] == total["production_t"]
    assert result["North America", "all"]["production_t"] == 0
    assert np.isnan(result["North America", "all"]["intensity_tco2e_t"])
    # The EU scope follows EU27+EFTA+UK.
    assert total["production_t"] == 180


def test_threshold_is_specific_to_output_category(mixed_steel):
    meta, flows = mixed_steel
    result = {(r["region"], r["stage"]): r for r in regional_metrics(meta, flows, 100)}
    assert not result["EU", "all"]["negligible_production"]
    assert result["EU", "secondary"]["negligible_production"]
    assert np.isnan(result["EU", "secondary"]["intensity_tco2e_t"])


def test_unknown_region_is_not_silently_dropped(mixed_steel):
    meta, flows = mixed_steel
    meta.loc[meta["product"].eq("steel"), "region"] = "Unknown"
    meta.loc[meta["product"].eq("steel"), "iso3"] = "ZZZ"
    with pytest.raises(ValueError, match="unrecognised regions"):
        regional_metrics(meta, flows, 1)


def test_eu_and_rest_of_europe_are_separate_without_losing_output(mixed_steel):
    meta, flows = mixed_steel
    meta.loc[meta["product"].eq("steel"), "iso3"] = "BIH"
    result = {(r["region"], r["stage"]): r for r in regional_metrics(meta, flows, 1)}
    assert result["Rest of Europe", "all"]["production_t"] == 180
    assert result["EU", "all"]["production_t"] == 0
    assert sum(r["production_t"] for r in result.values() if r["stage"] == "all") == 180


def test_eu_country_scope_takes_precedence_over_model_region(mixed_steel):
    meta, flows = mixed_steel
    meta.loc[meta["product"].eq("steel"), "region"] = "Other Asia"
    result = {(r["region"], r["stage"]): r for r in regional_metrics(meta, flows, 1)}
    assert result["EU", "all"]["production_t"] == 180
    assert result["Other Asia", "all"]["production_t"] == 0


def test_regional_direct_only_publication_preserves_category_boundaries(mixed_steel):
    meta, flows = mixed_steel
    raw = pd.DataFrame(regional_metrics(meta, flows, 1))
    result = direct_only_regional_summary(raw, 1).set_index(["region", "stage"])
    assert result.loc[("EU", "all"), "intensity_tco2e_t"] == pytest.approx(120 / 180)
    assert result.loc[("EU", "primary"), "intensity_tco2e_t"] == pytest.approx(110 / 90)
    assert result.loc[("EU", "secondary"), "intensity_tco2e_t"] == pytest.approx(10 / 90)
    assert result.loc[("EU", "all"), "direct_indirect_intensity_tco2e_t"] == pytest.approx(134 / 180)
    assert np.isnan(result.loc[("Oceania", "all"), "intensity_tco2e_t"])


def test_stacked_totals_use_emitting_region_and_count_furnaces_once(mixed_steel):
    meta, _ = mixed_steel
    meta["year"] = 2060
    result = regional_site_totals(pd.concat([meta, meta])).set_index("region")
    assert result.loc["EU", "direct_emissions_tco2e"] == 20
    assert result.loc["North America", "direct_emissions_tco2e"] == 100
    assert result.direct_emissions_tco2e.sum() == 120


def test_stacked_totals_preserve_negative_regional_values(mixed_steel):
    meta, _ = mixed_steel
    meta["year"] = 2060
    meta.loc[meta["product"].eq("iron"), DIRECT] = -100
    result = regional_site_totals(meta).set_index("region")
    assert result.loc["North America", "direct_emissions_tco2e"] == -100
    assert result.direct_emissions_tco2e.sum() == -80
