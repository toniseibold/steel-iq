import numpy as np
import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.scenario_emissions_matrices import (
    DIRECT,
    INDIRECT,
    annual_metrics,
    direct_only_summary,
)


def example():
    metadata = pd.DataFrame(
        [
            dict(furnace_group_id="iron", iso3="CAN", product="iron", production=100, **{DIRECT: 100, INDIRECT: 10}),
            dict(furnace_group_id="steel", iso3="DEU", product="steel", production=180, **{DIRECT: 20, INDIRECT: 4}),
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
    return metadata, flows


def test_imported_iron_is_in_eu_intensity_but_not_eu_site_totals():
    metadata, flows = example()
    result = {r["scope"]: r for r in annual_metrics(metadata, flows, minimum_primary_t=1)}
    eu, world = result["EU+EFTA+UK"], result["Global"]
    assert eu["primary_steel_t"] == 90
    assert eu["primary_chain_direct_tco2e"] == 110
    assert eu["primary_chain_indirect_tco2e"] == 12
    assert eu["primary_intensity_tco2e_t"] == pytest.approx(122 / 90)
    assert eu["total_emissions_mtco2e"] == pytest.approx(24 / 1e6)
    assert world["total_emissions_mtco2e"] == pytest.approx(134 / 1e6)


def test_repeated_feedstock_metadata_does_not_duplicate_emissions():
    metadata, flows = example()
    expected = annual_metrics(metadata, flows, 1)
    actual = annual_metrics(pd.concat([metadata, metadata]), flows, 1)
    assert actual == expected


def test_negligible_primary_is_undefined_not_zero():
    metadata, flows = example()
    result = annual_metrics(metadata, flows, minimum_primary_t=100)
    assert all(r["negligible_primary_production"] for r in result)
    assert all(np.isnan(r["primary_intensity_tco2e_t"]) for r in result)


def test_iron_intermediate_stage_emissions_are_carried_once():
    metadata, flows = example()
    extra = pd.DataFrame(
        [dict(furnace_group_id="esf", iso3="CAN", product="iron", production=100, **{DIRECT: 30, INDIRECT: 5})]
    )
    original = flows.iloc[0].copy()
    flows.loc[0, "destination_id"] = "esf"
    original["source_id"] = "esf"
    flows = pd.concat([flows, original.to_frame().T], ignore_index=True)
    result = annual_metrics(pd.concat([metadata, extra]), flows, 1)[1]
    assert result["primary_chain_direct_tco2e"] == 140
    assert result["primary_chain_indirect_tco2e"] == 17


def test_production_shipment_mismatch_is_rejected():
    metadata, flows = example()
    flows.loc[2, "allocated_volume"] = 100
    with pytest.raises(ValueError, match="shipments do not reconcile"):
        annual_metrics(metadata, flows, 1)


def test_untraced_iron_emissions_are_rejected():
    metadata, flows = example()
    orphan = pd.DataFrame(
        [dict(furnace_group_id="orphan", iso3="CAN", product="iron", production=100, **{DIRECT: 10, INDIRECT: 5})]
    )
    with pytest.raises(ValueError, match="Iron-stage emissions not conserved"):
        annual_metrics(pd.concat([metadata, orphan]), flows, 1)


def test_iron_emissions_are_split_between_eu_and_foreign_steelmakers():
    metadata, flows = example()
    metadata.loc[metadata.furnace_group_id.eq("steel"), "production"] = 90
    foreign = metadata[metadata.furnace_group_id.eq("steel")].copy()
    foreign["furnace_group_id"] = "foreign"
    foreign["iso3"] = "CHN"
    metadata = pd.concat([metadata, foreign])
    flows["allocated_volume"] /= 2
    foreign_flows = flows.copy()
    foreign_flows["source_id"] = foreign_flows.source_id.replace({"steel": "foreign"})
    foreign_flows["destination_id"] = foreign_flows.destination_id.replace({"steel": "foreign"})
    result = {r["scope"]: r for r in annual_metrics(metadata, pd.concat([flows, foreign_flows]), 1)}
    assert result["EU+EFTA+UK"]["primary_chain_direct_tco2e"] == 60  # half the iron + half EU conversion
    assert result["Global"]["primary_chain_direct_tco2e"] == 120


def test_direct_only_publication_excludes_indirect_but_keeps_imported_iron():
    metadata, flows = example()
    raw = pd.DataFrame(annual_metrics(metadata, flows, 1))
    result = direct_only_summary(raw, 1).set_index("scope")
    assert result.loc["Global", "total_emissions_mtco2e"] == pytest.approx(120 / 1e6)
    assert result.loc["EU+EFTA+UK", "total_emissions_mtco2e"] == pytest.approx(20 / 1e6)
    assert result.loc["EU+EFTA+UK", "primary_intensity_tco2e_t"] == pytest.approx(110 / 90)
    assert result.loc["Global", "direct_indirect_total_emissions_mtco2e"] == pytest.approx(134 / 1e6)
    assert result.emissions_basis.eq("direct_only").all()
    assert direct_only_summary(raw, 100).primary_intensity_tco2e_t.isna().all()
