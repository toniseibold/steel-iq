import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.cbam_scenario_comparison import (
    production_difference,
    trade_y_limits,
)


def test_production_difference_preserves_sign_and_rejects_missing_pairs():
    records = []
    for variant, volumes in (("CBAM", (0, 10, 40)), ("No CBAM", (5, 15, 30))):
        records.append(
            dict(
                scenario_index=1,
                scenario_title="EC-W",
                year=2050,
                x="EC",
                y="W",
                variant=variant,
                iron_production_mt=volumes[0],
                steel_primary_mt=volumes[1],
                steel_secondary_mt=volumes[2],
            )
        )
    data = pd.DataFrame(records)
    delta = production_difference(data).iloc[0]
    assert delta["iron_production_mt"] == -5
    assert delta["steel_primary_mt"] == -5
    assert delta["steel_secondary_mt"] == 10
    with pytest.raises(ValueError, match="Missing paired"):
        production_difference(data.iloc[:1])


def test_trade_limits_use_both_sides_of_stack_and_exclude_stored_co2_and_ore():
    data = pd.DataFrame(
        [
            dict(
                scenario_index=1,
                year=2050,
                variant="CBAM",
                commodity=commodity,
                carbon_route="not_applicable",
                net_imports_t=volume * 1e6,
            )
            for commodity, volume in (
                ("scrap", -100),
                ("steel_primary", 40),
                ("pig_iron", 20),
                ("co2_stored", 9999),
                ("io_high", -9999),
            )
        ]
    )
    assert trade_y_limits(data) == pytest.approx((-108, 68))
