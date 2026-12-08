from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from steelo.adapters.dataprocessing.postprocessing.h2_dri_green_frontiers import (
    build_investment_frontiers,
    load_realised_runs,
    plot_realised_costs,
    plot_support_frontiers,
)


def _merit():
    return pd.DataFrame(
        [
            dict(target_year=2050, annual_steel_equivalent_t=40, annual_iron_output_t=48, annualized_support_usd=800),
            dict(target_year=2050, annual_steel_equivalent_t=20, annual_iron_output_t=24, annualized_support_usd=200),
        ]
    )


def test_investment_frontier_sorts_by_unit_support_and_prorates_final_site():
    demand = pd.DataFrame([dict(year=2050, eu_steel_demand_t=100)])
    data = build_investment_frontiers({"eu": _merit()}, demand, (0.1, 0.3, 0.6))
    assert data["annualized_investment_support_usd"].to_list() == pytest.approx([100, 400, 1000])
    assert data["average_investment_support_usd_per_t_steel_equivalent"].to_list() == pytest.approx(
        [10, 400 / 30, 1000 / 60]
    )
    assert data["interval_marginal_support_usd_per_t_steel_equivalent"].to_list() == pytest.approx([10, 15, 20])
    assert data["marginal_site_support_usd_per_t_steel_equivalent"].to_list() == pytest.approx([10, 20, 20])
    assert data["iron_output_t"].to_list() == pytest.approx([12, 36, 72])
    assert data["portfolio_complete"].all()


def test_investment_frontier_uses_common_demand_and_does_not_extrapolate():
    merit = _merit().assign(steel_demand_t=99999)
    data = build_investment_frontiers({"eu": merit}, pd.DataFrame([dict(year=2050, eu_steel_demand_t=100)]), (0.3, 0.7))
    assert data.iloc[0]["target_steel_equivalent_t"] == 30
    assert data.iloc[1]["covered_steel_equivalent_t"] == 60
    assert not data.iloc[1]["portfolio_complete"]
    assert pd.isna(data.iloc[1]["annualized_investment_support_usd"])
    assert pd.isna(data.iloc[1]["interval_marginal_support_usd_per_t_steel_equivalent"])


@pytest.mark.parametrize("share", [0, -0.1, 1.1, np.nan])
def test_investment_frontier_rejects_invalid_shares(share):
    with pytest.raises(ValueError, match="Shares"):
        build_investment_frontiers({"eu": _merit()}, pd.DataFrame([dict(year=2050, eu_steel_demand_t=100)]), (share,))


def test_investment_frontier_rejects_missing_site_support():
    merit = _merit()
    merit.loc[0, "annualized_support_usd"] = np.nan
    with pytest.raises(ValueError, match="Invalid site"):
        build_investment_frontiers({"eu": merit}, pd.DataFrame([dict(year=2050, eu_steel_demand_t=100)]), (0.1,))


def test_realised_runs_use_delivered_steel_equivalent_and_separate_cost_references(tmp_path):
    (tmp_path / "analysis").mkdir()
    pd.DataFrame(
        [dict(year=2050, vanilla_market_iron_price_usd_per_t=200, vanilla_eu_steel_production_cost_usd_per_t=500)]
    ).to_csv(tmp_path / "analysis/vanilla_price_reference.csv", index=False)
    run = tmp_path / "global/h2dri_0p10/sim_test"
    (run / "data/h2_dri_quota").mkdir(parents=True)
    (run / "simulation_config.json").write_text(
        json.dumps({"h2_dri_quota": {"demand_share": 0.1, "candidate_scope": "global", "iron_per_steel": 1.2}})
    )
    pd.DataFrame(
        [
            dict(
                year=2050,
                eu_steel_demand_t=100,
                quota_h2_dri_delivered_to_eu_eaf_t=12,
                quota_scope_h2_dri_production_t=18,
                h2_dri_unit_production_cost_usd_t=250,
                h2_dri_downstream_steel_unit_production_cost_usd_t=580,
            )
        ]
    ).to_csv(run / "data/h2_dri_quota/eu_h2_dri_quota_summary.csv", index=False)
    result = load_realised_runs(tmp_path, (2050,), (0.1,)).iloc[0]
    assert result["delivered_steel_equivalent_t"] == pytest.approx(10)
    assert result["delivered_share_of_eu_demand"] == pytest.approx(0.1)
    assert result["h2_dri_cost_premium_vs_vanilla_iron_market_usd_per_t_iron"] == pytest.approx(50)
    assert result["receiving_eaf_cost_premium_vs_vanilla_eu_steel_cost_usd_per_t_steel"] == pytest.approx(80)


def test_green_plots_distinguish_years_scopes_and_keep_realised_nonmonotonic_points(tmp_path: Path, monkeypatch):
    from matplotlib.figure import Figure

    figures = []
    monkeypatch.setattr(Figure, "savefig", lambda self, *args, **kwargs: figures.append(self))
    shares = (0.02, 0.05, 0.1)
    frames = []
    for year in [2050, 2060]:
        for scope in ["eu", "global"]:
            for share, premium in zip(shares, [100, 200, 150]):
                frames.append(
                    dict(
                        candidate_scope=scope,
                        year=year,
                        quota_share=share,
                        run_valid=True,
                        average_investment_support_usd_per_t_steel_equivalent=premium,
                        interval_marginal_support_usd_per_t_steel_equivalent=premium,
                        annualized_investment_support_usd=premium * 1e7,
                        h2_dri_cost_premium_vs_vanilla_iron_market_usd_per_t_iron=premium,
                        receiving_eaf_cost_premium_vs_vanilla_eu_steel_cost_usd_per_t_steel=premium,
                    )
                )
    data = pd.DataFrame(frames)
    plot_support_frontiers(data, tmp_path, (2050, 2060), shares)
    plot_realised_costs(data, tmp_path, (2050, 2060), shares)
    assert len(figures) == 4
    for fig in figures:
        assert [axis.get_title() for axis in fig.axes[:2]] == ["2050", "2060"]
        assert [line.get_label() for line in fig.axes[0].lines[:2]] == ["Green global", "Green EU"]
    assert figures[-1].axes[0].lines[0].get_ydata().tolist() == [100, 200, 150]
    assert figures[-1].axes[0].lines[0].get_xdata().tolist() == [2, 5, 10]
