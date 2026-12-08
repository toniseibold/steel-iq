"""Carbon sensitivity labels must follow the effective price, not directory names."""

import json

import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.carbon_price_sensitivity_comparison import effective_target


def make_run(tmp_path, target=600, prices=(600, 600)):
    run = tmp_path / "CO2_200USD"
    (run / "data").mkdir(parents=True)
    (run / "simulation_config.json").write_text(
        json.dumps({"carbon_price_path": {"target_usd_per_t": target, "target_year": 2050}})
    )
    pd.DataFrame({"year": [2050, 2060], "carbon_price_usd_per_t": prices}).to_csv(
        run / "data/carbon_price_override.csv", index=False
    )
    return run


def test_effective_price_ignores_misleading_folder_label(tmp_path):
    assert effective_target(make_run(tmp_path)) == 600


def test_effective_ledger_must_match_configured_price(tmp_path):
    with pytest.raises(ValueError, match="disagrees"):
        effective_target(make_run(tmp_path, prices=(200, 200)))


def test_price_must_remain_at_target_after_target_year(tmp_path):
    with pytest.raises(ValueError, match="disagrees"):
        effective_target(make_run(tmp_path, prices=(600, 200)))


def test_inactive_override_cannot_be_labelled_as_sensitivity(tmp_path):
    with pytest.raises(ValueError, match="no active"):
        effective_target(make_run(tmp_path, target=None))
