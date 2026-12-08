"""Runtime sensitivities reach plant valuations and CBAM without changing inputs."""

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from steelo.carbon_price import CarbonPricePathConfig, apply_carbon_price_path
from steelo.domain import Year
from steelo.domain.models import Environment, CarbonBorderMechanism
from steelo.domain.trade_modelling.set_up_steel_trade_lp import resolve_destination_carbon_prices
from steelo.entrypoints.cli import _build_parser
from steelo.simulation import SimulationConfig, config_as_json_dict


def environment(tmp_path, target):
    env = Environment.__new__(Environment)
    env.config = SimpleNamespace(
        carbon_price_path=CarbonPricePathConfig(target_usd_per_t=target),
        end_year=2060,
        output_dir=tmp_path,
    )
    positive = {Year(y): 60 + min(25, y - 2025) * 340 / 25 for y in range(2025, 2061)}
    env.carbon_costs = {
        "EU": positive,
        "DEU": positive,
        "OECD": {**positive},
        "CHN": {Year(y): 0.0 for y in range(2025, 2061)},
        "USA": {},
    }
    env.clear_reductant_score_cache = Mock()
    return env


@pytest.mark.parametrize("target", [200.0, 600.0])
def test_linear_path_replaces_positive_schedules_and_holds_target(tmp_path, target):
    env = environment(tmp_path, target)
    original = copy.deepcopy(env.carbon_costs)
    shared_original = env.carbon_costs["EU"]
    apply_carbon_price_path(env)
    for code in ("EU", "DEU", "OECD"):
        assert env.carbon_price_for_year(code, Year(2025)) == 60.0
        assert env.carbon_price_for_year(code, Year(2030)) == pytest.approx(60 + (target - 60) / 5)
        assert env.carbon_price_for_year(code, Year(2050)) == target
        assert env.carbon_price_for_year(code, Year(2060)) == target
        assert env.carbon_price_for_year(code, Year(2080)) == target
    assert env.carbon_costs["CHN"] == original["CHN"]
    assert env.carbon_costs["USA"] == {}
    assert "IND" not in env.carbon_costs
    assert shared_original == original["EU"]  # Loaded input objects were not mutated.
    env.clear_reductant_score_cache.assert_called_once()
    saved = pd.read_csv(tmp_path / "data/carbon_price_override.csv")
    assert set(saved.country_or_bloc) == {"EU", "DEU", "OECD"}
    assert saved.loc[saved.year.eq(2060), "carbon_price_usd_per_t"].eq(target).all()


def test_disabled_override_leaves_workbook_series_and_files_untouched(tmp_path):
    env = environment(tmp_path, None)
    original = copy.deepcopy(env.carbon_costs)
    apply_carbon_price_path(env)
    assert env.carbon_costs == original
    env.clear_reductant_score_cache.assert_not_called()
    assert not (tmp_path / "data").exists()


def test_no_positive_trajectories_does_not_introduce_carbon_pricing(tmp_path, caplog):
    env = environment(tmp_path, 200)
    env.carbon_costs = {"CHN": {Year(2025): 0, Year(2060): 0}}
    apply_carbon_price_path(env)
    assert not any(env.carbon_costs["CHN"].values())
    assert "no positive" in caplog.text


def test_preserves_history_but_fills_sparse_future_and_extends_short_input(tmp_path):
    env = environment(tmp_path, 600)
    env.config.end_year = 2040  # A short test must still value the full future ramp.
    env.carbon_costs = {"DEU": {Year(2020): 20, Year(2025): 60, Year(2030): 120}}
    apply_carbon_price_path(env)
    assert env.carbon_costs["DEU"][Year(2020)] == 20
    assert env.carbon_price_for_year("DEU", Year(2035)) == pytest.approx(276)
    assert env.carbon_price_for_year("DEU", Year(2050)) == 600
    assert env.carbon_price_for_year("DEU", Year(2060)) == 600


def test_custom_ramp_dates_and_start_price(tmp_path):
    env = environment(tmp_path, 600)
    env.config.carbon_price_path = CarbonPricePathConfig(
        target_usd_per_t=200,
        start_usd_per_t=100,
        start_year=2030,
        target_year=2060,
    )
    previous = env.carbon_costs["DEU"][Year(2029)]
    apply_carbon_price_path(env)
    assert env.carbon_price_for_year("DEU", Year(2029)) == previous
    assert env.carbon_price_for_year("DEU", Year(2030)) == 100
    assert env.carbon_price_for_year("DEU", Year(2045)) == 150
    assert env.carbon_price_for_year("DEU", Year(2060)) == 200


def test_common_price_cbam_inherits_override(tmp_path):
    env = environment(tmp_path, 600)
    apply_carbon_price_path(env)
    mechanism = CarbonBorderMechanism("EU", "EU", 2026, 2100, True)
    mappings = {"DEU": SimpleNamespace(EU=True), "CHN": SimpleNamespace(EU=False)}
    prices = resolve_destination_carbon_prices(env, [mechanism], mappings, 2050)
    assert prices["DEU"] == 600
    assert prices["CHN"] == 0


def test_cli_and_config_record_runtime_override(tmp_path):
    args = _build_parser().parse_args(["--carbon-price-target", "600"])
    cfg = CarbonPricePathConfig(
        target_usd_per_t=args.carbon_price_target,
        start_usd_per_t=args.carbon_price_start,
        start_year=args.carbon_price_start_year,
        target_year=args.carbon_price_target_year,
    )
    config = SimulationConfig(
        start_year=Year(2025),
        end_year=Year(2060),
        master_excel_path=Path("test.xlsx"),
        output_dir=tmp_path,
        carbon_price_path=cfg,
    )
    saved = json.loads(json.dumps(config_as_json_dict(config)))
    assert saved["carbon_price_path"] == {
        "target_usd_per_t": 600,
        "start_usd_per_t": 60,
        "start_year": 2025,
        "target_year": 2050,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_usd_per_t": -1},
        {"target_usd_per_t": float("nan")},
        {"target_usd_per_t": float("inf")},
        {"start_usd_per_t": -1},
        {"start_year": 2050, "target_year": 2050},
        {"start_year": -1},
    ],
)
def test_invalid_price_paths_fail_early(kwargs):
    with pytest.raises(ValueError):
        CarbonPricePathConfig(**kwargs)
