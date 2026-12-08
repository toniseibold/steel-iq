"""Both solver backends must respect the CPUs requested for a paid Slurm job."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from steelo.domain.trade_modelling import trade_lp_modelling as trade


@pytest.mark.parametrize("backend,option", [("highs", "threads"), ("gurobi", "Threads")])
@pytest.mark.parametrize("cpus", [2, 4])
def test_solver_thread_limit_matches_allocation(monkeypatch, backend, option, cpus):
    solver = SimpleNamespace(options={}, config=SimpleNamespace(load_solution=True), solve=Mock(return_value="solved"))
    monkeypatch.setattr(trade.pyo, "SolverFactory", lambda name: solver)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", str(cpus))
    model = trade.TradeLPModel.__new__(trade.TradeLPModel)
    model.solver = backend
    model.random_seed = 42
    model.solver_options = {option: 99}
    model.lp_model = object()
    actual, result = model._run_solver("hipo", False, logging.getLogger(__name__))
    assert result == "solved"
    assert actual.options[option] == cpus
    solver.solve.assert_called_once()


def test_explicit_threads_are_preserved_outside_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
    solver = SimpleNamespace(options={}, config=SimpleNamespace(load_solution=True), solve=Mock())
    monkeypatch.setattr(trade.pyo, "SolverFactory", lambda name: solver)
    model = trade.TradeLPModel.__new__(trade.TradeLPModel)
    model.solver, model.random_seed = "highs", 42
    model.solver_options, model.lp_model = {"threads": 3}, object()
    model._run_solver("simplex", False, logging.getLogger(__name__))
    assert solver.options["threads"] == 3
