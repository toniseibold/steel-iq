"""Checks for actual-project support accounting and final quota compliance."""

import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.scenario_story_analysis import compliance, forced_projects


def test_h2_support_includes_eafs_and_counts_only_construction_records(tmp_path):
    folder = tmp_path / "data/h2_dri_quota"
    folder.mkdir(parents=True)
    common = dict(planning_year=2031, operation_start_year=2035, iso3="CHN", capacity_t=100)
    pd.DataFrame(
        [
            dict(
                common,
                furnace_group_id="iron",
                technology="DRI",
                latest_npv_usd=-50,
                indicative_policy_support_npv_usd=50,
            )
        ]
    ).to_csv(folder / "forced_projects.csv", index=False)
    pd.DataFrame(
        [
            dict(common, furnace_group_id="eaf", latest_npv_usd=-20),
            dict(common, furnace_group_id="profitable_eaf", latest_npv_usd=10),
        ]
    ).to_csv(folder / "forced_eaf_projects.csv", index=False)
    # Annual outcomes repeatedly report the same furnace and must not be summed.
    pd.DataFrame([dict(furnace_group_id="iron", year=y, latest_npv_usd=-999) for y in [2035, 2036]]).to_csv(
        folder / "forced_project_outcomes.csv", index=False
    )
    result = forced_projects(tmp_path, "h2_dri")
    assert result.support_gap_usd.sum() == 70
    assert result.groupby("product").support_gap_usd.sum().to_dict() == {"iron": 50, "steel": 20}


def test_duplicate_project_is_rejected(tmp_path):
    folder = tmp_path / "data/primary_steel_policy"
    folder.mkdir(parents=True)
    project = dict(
        planning_year=2031,
        operation_start_year=2035,
        furnace_group_id="same",
        technology="EAF",
        capacity_t=100,
        baseline_npv_usd=-20,
        indicative_support_npv_usd=20,
    )
    for year in [2031, 2032]:
        pd.DataFrame([project]).to_csv(folder / f"capacity_projects_{year}.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate forced project"):
        forced_projects(tmp_path, "dri")


def test_primary_compliance_uses_final_not_lp_credit(tmp_path):
    folder = tmp_path / "data/primary_steel_policy"
    folder.mkdir(parents=True)
    pd.DataFrame([dict(steel_demand_t=1000, lp_credited_primary_steel_t=100)]).to_csv(
        folder / "compliance_2050.csv", index=False
    )
    pd.DataFrame([dict(required_primary_steel_t=100, final_credited_primary_steel_t=80)]).to_csv(
        folder / "final_compliance_2050.csv", index=False
    )
    result = compliance(tmp_path, "dri", 2050, 0.1)
    assert result["achieved_share"] == 0.08
    assert result["shortfall_t"] == 20
    assert result["material_shortfall"]


def test_h2_compliance_converts_iron_to_steel_equivalent(tmp_path):
    folder = tmp_path / "data/h2_dri_quota"
    folder.mkdir(parents=True)
    pd.DataFrame(
        [
            dict(
                year=2050,
                eu_steel_demand_t=1000,
                quota_iron_per_steel=1.2,
                quota_h2_dri_delivered_to_eu_eaf_t=120,
                quota_production_target_t=120,
            )
        ]
    ).to_csv(folder / "eu_h2_dri_quota_summary.csv", index=False)
    result = compliance(tmp_path, "h2_dri", 2050, 0.1)
    assert result["achieved_steel_equivalent_t"] == 100
    assert not result["material_shortfall"]


def test_frontier_shared_scale_contains_both_years(tmp_path, monkeypatch):
    from steelo.adapters.dataprocessing.postprocessing import scenario_story_analysis as story

    data = pd.DataFrame(
        [
            dict(
                family=family,
                scope=scope,
                share=0.3,
                year=year,
                cost=1 if year == 2050 else 100,
                material_shortfall=False,
            )
            for family, scope in story.CURVES
            for year in [2050, 2060]
        ]
    )
    figures = []
    monkeypatch.setattr(story, "save", lambda fig, path: figures.append(fig))
    story.frontier_plot(data, tmp_path / "test.png", "cost", "Cost", "Test", "Note")
    try:
        assert all(axis.get_ylim()[1] > 100 for axis in figures[0].axes)
    finally:
        story.plt.close(figures[0])


@pytest.mark.parametrize("dri_technology", ["DRI", "DRI+CCS"])
def test_iron_sourcing_includes_bf_and_h2_without_double_counting_suppliers(dri_technology):
    from steelo.adapters.dataprocessing.postprocessing.scenario_story_analysis import iron_sourcing_table

    plants = pd.DataFrame(
        [
            dict(
                furnace_group_id="eu_bf",
                product="iron",
                iso3="DEU",
                technology="BF+CCS",
                chosen_reductant="coke",
                capacity=100,
                production=80,
            ),
            dict(
                furnace_group_id="eu_bf",
                product="iron",
                iso3="DEU",
                technology="BF+CCS",
                chosen_reductant="coke",
                capacity=100,
                production=80,
            ),
            dict(
                furnace_group_id="row_dri",
                product="iron",
                iso3="CHN",
                technology=dri_technology,
                chosen_reductant="hydrogen",
                capacity=200,
                production=150,
            ),
            dict(
                furnace_group_id="eu_steel",
                product="steel",
                iso3="FRA",
                technology="EAF",
                chosen_reductant="",
                capacity=300,
                production=200,
            ),
            dict(
                furnace_group_id="row_steel",
                product="steel",
                iso3="CHN",
                technology="EAF",
                chosen_reductant="",
                capacity=300,
                production=200,
            ),
        ]
    )
    flows = pd.DataFrame(
        [
            dict(source_id="eu_bf", destination_id="eu_steel", allocated_volume=20),
            dict(source_id="eu_bf", destination_id="eu_steel", allocated_volume=30),
            dict(source_id="eu_bf", destination_id="row_steel", allocated_volume=30),
            dict(source_id="row_dri", destination_id="eu_steel", allocated_volume=100),
            dict(source_id="row_dri", destination_id="row_steel", allocated_volume=50),
        ]
    )
    flows["commodity"] = "pig_iron"
    global_result = iron_sourcing_table(plants, flows, "global").set_index("source_iso3")
    assert global_result.iron_delivered_to_eu_steel_t.to_dict() == {"CHN": 100, "DEU": 50}
    assert global_result.loc["DEU", "supplier_capacity_t"] == 100
    assert global_result.loc["DEU", "supplier_total_production_t"] == 80
    assert global_result.loc["CHN", "technology_route"] == f"{dri_technology} (hydrogen)"
    eu_result = iron_sourcing_table(plants, flows, "eu")
    assert eu_result.source_iso3.tolist() == ["DEU"]
    assert eu_result.iron_delivered_to_eu_steel_t.sum() == 50
