import numpy as np
import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.h2_dri_actual_cost_frontiers import (
    build_additional_cost_table,
    consolidate_costs,
)


def _plant(fg, product, production, cost, fopex=0, debt=0, secondary=0, capacity=None):
    return dict(
        furnace_group_id=fg,
        product=product,
        technology="DRI" if product == "iron" else "EAF",
        chosen_reductant="hydrogen" if product == "iron" else "",
        iso3="NOR",
        status="operating",
        production=production,
        capacity=capacity or production,
        unit_production_cost=cost,
        unit_fopex=fopex,
        unit_debt_repayment=debt,
        unit_secondary_output_costs=secondary,
        debt_repayment_for_current_year=production * debt,
    )


def _flow(source, dest, volume, country="DEU", commodity="hbi_high", final=False, allocation_cost=-999):
    return dict(
        source_id=source,
        destination_id=dest,
        allocated_volume=volume,
        commodity=commodity,
        destination_type="DemandCenter" if final else "Plant-FurnaceGroup",
        destination_location=f"Location(iso3='{country}')",
        allocation_cost=allocation_cost,
    )


def _case():
    iron = _plant("iron", "iron", 100, 200, fopex=30, debt=40, secondary=20)
    idle = _plant("idle", "steel", 0, 0, fopex=2, secondary=np.nan, capacity=10)
    idle["debt_repayment_for_current_year"] = 5
    return pd.DataFrame([iron, iron, _plant("steel", "steel", 80, 400), idle]), pd.DataFrame(
        [
            _flow("iron", "steel", 100),
            _flow("steel", "Germany", 40, commodity="steel", final=True),
            _flow("steel", "USA", 40, country="USA", commodity="steel", final=True),
        ]
    )


def test_actual_chain_cost_avoids_duplicate_variable_cost_and_ignores_lp_objective_coefficients():
    plants, flows = _case()
    result = consolidate_costs(plants, flows, ["operating"], 1.25, "eu")
    # 80*400 final steel already embeds upstream variable costs; add 100*(30+40+20), not 100*200.
    assert result["global_producing_chain_cost_usd"] == pytest.approx(41000)
    assert result["global_annual_chain_cost_usd"] == pytest.approx(41025)
    assert result["global_idle_fopex_usd"] == pytest.approx(20)
    assert result["global_idle_debt_usd"] == pytest.approx(5)
    assert result["eu_consumption_attributed_production_cost_usd"] == pytest.approx(20500)
    assert result["h2_steel_equivalent_delivered_to_eu_works_t"] == pytest.approx(80)
    assert result["h2_steel_equivalent_retained_in_eu_consumption_t"] == pytest.approx(40)
    assert result["global_steel_demand_t"] == 80
    assert result["eu_steel_demand_t"] == 40
    changed = consolidate_costs(plants, flows.assign(allocation_cost=5000), ["operating"], 1.25, "eu")
    assert changed == result


def test_upstream_fixed_charges_follow_multiple_iron_stages_once():
    plants = pd.DataFrame(
        [
            _plant("iron-a", "iron", 100, 200, fopex=10),
            _plant("iron-b", "iron", 80, 500, fopex=20),
            _plant("steel", "steel", 60, 300),
        ]
    )
    flows = pd.DataFrame(
        [
            _flow("iron-a", "iron-b", 100),
            _flow("iron-b", "steel", 80),
            _flow("steel", "Germany", 60, commodity="steel", final=True),
        ]
    )
    result = consolidate_costs(plants, flows, ["operating"], 1.25, "global")
    assert result["global_producing_chain_cost_usd"] == pytest.approx(60 * 300 + 100 * 10 + 80 * 20)
    assert result["eu_consumption_attributed_production_cost_usd"] == result["global_producing_chain_cost_usd"]


def test_actual_account_refuses_unreconciled_production_and_missing_costs():
    plants, flows = _case()
    with pytest.raises(ValueError, match="Iron shipments"):
        consolidate_costs(plants, flows.assign(allocated_volume=[99, 40, 40]), ["operating"], 1.25, "global")
    plants.loc[plants.furnace_group_id.eq("steel"), "unit_production_cost"] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        consolidate_costs(plants, flows, ["operating"], 1.25, "global")


def _counterfactuals():
    base = dict(
        year=2050,
        global_steel_demand_t=100,
        eu_steel_demand_t=50,
        h2_steel_equivalent_delivered_to_eu_works_t=0,
        global_annual_chain_cost_usd=1000,
        eu_consumption_attributed_production_cost_usd=400,
    )
    runs = pd.DataFrame(
        [
            {
                **base,
                "candidate_scope": "eu",
                "quota_share": quota,
                "h2_steel_equivalent_delivered_to_eu_works_t": volume,
                "global_annual_chain_cost_usd": cost,
                "eu_consumption_attributed_production_cost_usd": eu_cost,
            }
            for quota, volume, cost, eu_cost in [(0.1, 10, 1100, 420), (0.2, 20, 1120, 460), (0.3, 30, 980, 390)]
        ]
    )
    return runs, pd.DataFrame([base])


def test_additional_cost_uses_actual_volume_and_retains_negative_nonmonotonic_results():
    runs, baseline = _counterfactuals()
    result = build_additional_cost_table(runs, baseline)
    assert result["global_average_additional_cost_usd_per_t"].to_list() == pytest.approx([10, 6, -20 / 30])
    assert result["global_interval_marginal_cost_usd_per_t"].to_list() == pytest.approx([10, 2, -14])
    assert result["eu_consumption_average_additional_cost_usd_per_t"].to_list() == pytest.approx([2, 3, -10 / 30])


def test_additional_cost_rejects_different_demand_and_nonadditional_output():
    runs, baseline = _counterfactuals()
    with pytest.raises(ValueError, match="demand differs"):
        build_additional_cost_table(runs.assign(global_steel_demand_t=200), baseline)
    with pytest.raises(ValueError, match="positive additional"):
        build_additional_cost_table(runs.assign(h2_steel_equivalent_delivered_to_eu_works_t=0), baseline)
