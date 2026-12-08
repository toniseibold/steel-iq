"""Annual support must reproduce project NPV and exclude retired generations."""

import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.annualized_support_frontiers import (
    annual_payment,
    annualize_projects,
    snapshot_support,
)
from steelo.domain.calculate_costs import calculate_npv_costs


@pytest.mark.parametrize("rate,lag,lifetime", [(0.0, 4, 20), (0.08, 4, 20), (0.12, 0, 30)])
def test_operating_annuity_closes_original_investment_date_gap(rate, lag, lifetime):
    gap = 2e9
    payment = annual_payment(gap, rate, lifetime, lag)
    remaining = -gap + calculate_npv_costs([0] * lag + [payment] * lifetime, rate, 0)
    assert remaining == pytest.approx(0, abs=1e-5)


def test_construction_lag_is_not_ignored():
    assert annual_payment(100, 0.1, 20, 4) == pytest.approx(annual_payment(100, 0.1, 20, 0) * 1.1**4)


def test_snapshot_does_not_add_retired_and_replacement_generations():
    p = pd.DataFrame(
        [
            dict(
                furnace_group_id="old",
                operation_start_year=2035,
                support_end_year_exclusive=2055,
                product="iron",
                annualized_support_usd_per_year=10,
            ),
            dict(
                furnace_group_id="replacement",
                operation_start_year=2055,
                support_end_year_exclusive=2075,
                product="iron",
                annualized_support_usd_per_year=11,
            ),
            dict(
                furnace_group_id="eaf",
                operation_start_year=2044,
                support_end_year_exclusive=2064,
                product="steel",
                annualized_support_usd_per_year=2,
            ),
        ]
    )
    statuses = pd.Series({"old": "closed", "replacement": "operating", "eaf": "operating"})
    new = snapshot_support(p, 2060, statuses)
    assert new["annualized_support_usd_per_year"] == 13
    assert new["supported_in_service_projects"] == 2
    old = snapshot_support(p, 2050, pd.Series({"old": "operating", "replacement": "construction", "eaf": "operating"}))
    assert old["annualized_support_usd_per_year"] == 12
    assert snapshot_support(p, 2055, statuses)["annualized_support_usd_per_year"] == 13


def test_early_closed_projects_are_excluded_and_missing_status_is_not_silent():
    p = pd.DataFrame(
        [
            dict(
                furnace_group_id="early",
                operation_start_year=2040,
                support_end_year_exclusive=2060,
                product="iron",
                annualized_support_usd_per_year=50,
            )
        ]
    )
    assert snapshot_support(p, 2050, pd.Series({"early": "closed"}))["annualized_support_usd_per_year"] == 0
    with pytest.raises(ValueError, match="Missing fleet status"):
        snapshot_support(p, 2050, pd.Series(dtype=str))


def test_project_specific_equity_and_valuation_year_are_used():
    p = pd.DataFrame(
        [
            dict(
                run_dir="run",
                iso3="DEU",
                technology="DRI",
                planning_year=2030,
                npv_construction_start_year=2031,
                operation_start_year=2035,
                support_gap_usd=100,
            )
        ]
    )
    result = annualize_projects(p, {"run": {"plant_lifetime": 20}}, {("DEU", "dri"): 0.08})
    assert result.iloc[0].annualized_support_usd_per_year == pytest.approx(annual_payment(100, 0.08, 20, 4))
    assert result.iloc[0].support_end_year_exclusive == 2055


@pytest.mark.parametrize("args", [(1, -0.1, 20, 4), (-1, 0.1, 20, 4), (1, 0.1, 0, 4), (1, 0.1, 20, -1)])
def test_invalid_annuity_inputs_fail(args):
    with pytest.raises(ValueError):
        annual_payment(*args)


def test_no_forced_projects_means_zero_support():
    projects = pd.DataFrame(
        columns=[
            "furnace_group_id",
            "operation_start_year",
            "support_end_year_exclusive",
            "product",
            "annualized_support_usd_per_year",
        ]
    )
    result = snapshot_support(projects, 2050, pd.Series(dtype=str))
    assert result["annualized_support_usd_per_year"] == 0
    assert result["supported_in_service_projects"] == 0
