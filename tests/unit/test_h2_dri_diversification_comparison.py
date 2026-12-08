"""Country caps aggregate plants and use actual eligible EU deliveries."""

import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.h2_dri_diversification_comparison import sourcing_audit


def audit(amounts, enabled=True, target=None):
    flows = pd.DataFrame(
        [dict(year=2050, source_iso3=iso, source_country=iso, volume_t=volume) for iso, volume in amounts]
    )
    total = sum(v for _, v in amounts)
    summary = pd.DataFrame(
        [
            dict(
                year=2050,
                quota_h2_dri_delivered_to_eu_eaf_t=total,
                quota_production_target_t=total if target is None else target,
                quota_met=True,
            )
        ]
    )
    return sourcing_audit(flows, summary, enabled)


def test_low_volume_can_have_one_supplier():
    _, annual = audit([("CHN", 2.5e6)])
    assert annual.iloc[0].supplier_countries == 1
    assert annual.iloc[0].country_limit_t == 5e6
    assert not annual.iloc[0].cap_binding


def test_all_plants_of_one_country_count_together():
    with pytest.raises(ValueError, match="cap violated"):
        audit([("CHN", 4e6), ("CHN", 2e6), ("CAN", 1e6)])


def test_percentage_branch_uses_actual_volume_not_quota():
    _, annual = audit([(c, 7e6) for c in ["CHN", "CAN", "AUS", "BRA"]], target=10e6)
    assert annual.iloc[0].country_limit_t == 7e6
    assert annual.iloc[0].cap_binding
    assert annual.iloc[0].hhi == pytest.approx(0.25)


def test_unrestricted_counterfactual_violation_is_reported_without_failure():
    _, annual = audit([("CHN", 28e6)], enabled=False)
    assert annual.iloc[0].cap_excess_t == 21e6


def test_sourcing_summary_mismatch_is_rejected():
    flows = pd.DataFrame([dict(year=2050, source_iso3="CHN", source_country="China", volume_t=1)])
    summary = pd.DataFrame(
        [dict(year=2050, quota_h2_dri_delivered_to_eu_eaf_t=2, quota_production_target_t=2, quota_met=False)]
    )
    with pytest.raises(ValueError, match="does not reconcile"):
        sourcing_audit(flows, summary, False)
