"""Validate paid CPU-hour accounting and controlled Slurm submissions without a cluster."""

import json
from types import SimpleNamespace
import subprocess

import pytest

from steelo.entrypoints import cluster_cpu_smoke_test as smoke


def args_for(master, **changes):
    return SimpleNamespace(
        **{
            **dict(
                master_excel=str(master),
                start_year=2025,
                end_year=2026,
                cpus=[2, 4],
                simulation_args=[],
                time="01:00:00",
                dry_run=False,
                solver="highs",
                partition="small",
                mem="32G",
                account=None,
                constraint=None,
            ),
            **changes,
        }
    )


def test_allocated_hours_include_idle_time_and_do_not_double_count_batch_steps():
    text = (
        "101|COMPLETED|3600|2|7200|00:30:00||0:0|node1\n"
        "101.batch|COMPLETED|3600|2|7200|00:30:00|8000000K|0:0|node1\n"
        "102|COMPLETED|2400|4|9600|00:00:00||0:0|node2\n"
        "102.batch|COMPLETED|2400|4|9600|01:00:00|9000000K|0:0|node2\n"
    )
    rows = smoke.accounting_rows(text, [dict(job_id="101", cpus=2), dict(job_id="102", cpus=4)])
    assert rows[0]["allocated_cpu_hours"] == 2  # pay for both CPUs for the entire hour
    assert rows[0]["used_cpu_hours"] == 0.5
    assert rows[0]["cpu_efficiency_pct"] == 25
    assert rows[1]["used_cpu_hours"] == 1  # fall back to the batch step's usage
    assert rows[1]["allocated_cpu_hours"] == pytest.approx(8 / 3)
    assert "25.0% fewer" in smoke.comparison_message(rows)
    assert "1.50×" in smoke.comparison_message(rows)


def test_pending_or_failed_runs_do_not_produce_scaling_claims():
    jobs = [dict(job_id="101", cpus=2), dict(job_id="102", cpus=4)]
    rows = smoke.accounting_rows("101|TIMEOUT|3600|2|7200|01:00:00||0:15|node1", jobs)
    assert rows[1]["state"] == "NOT_REPORTED"
    assert "No scaling conclusion" in smoke.comparison_message(rows)
    assert rows[0]["allocated_cpu_hours"] == 2  # failures still cost money


def test_duration_parser():
    assert smoke.duration_seconds("1-02:03:04.5") == 93784.5
    assert smoke.duration_seconds("12:30") == 750
    assert smoke.time_limit_seconds("01:00:00") == 3600
    with pytest.raises(ValueError):
        smoke.time_limit_seconds("UNLIMITED")


def test_submission_uses_matched_inputs_distinct_caches_and_sequential_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "PROJECT", tmp_path)
    master = tmp_path / "master.xlsx"
    master.write_bytes(b"workbook")
    checks, calls = [], []
    monkeypatch.setattr(smoke, "preflight", lambda *args: checks.append(args))

    def sbatch(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout=f"{100 + len(calls)}\n", stderr="")

    monkeypatch.setattr(smoke.subprocess, "run", sbatch)
    smoke.submit(args_for(master, simulation_args=["--", "--enable-eu-primary-steel-policy"]))
    assert len(checks) == 1
    assert len(calls) == 2
    for cpu, (command, kwargs) in zip((2, 4), calls):
        assert f"--cpus-per-task={cpu}" in command
        assert "--partition=small" in command
        assert command[-1] == "--enable-eu-primary-steel-policy"
        assert kwargs["env"]["MASTER_EXCEL"] == str(master)
        assert kwargs["env"]["START_YEAR"] == "2025"
        assert kwargs["env"]["END_YEAR"] == "2026"
    assert "--dependency=afterok:101" in calls[1][0]
    assert calls[0][1]["env"]["STEELO_PERSISTENT_HOME"] != calls[1][1]["env"]["STEELO_PERSISTENT_HOME"]
    manifest = json.loads(next((tmp_path / "cluster/results").glob("*/manifest.json")).read_text())
    assert [job["job_id"] for job in manifest["jobs"]] == ["101", "102"]
    assert manifest["time_limit_seconds"] == 3600


def test_failed_preflight_submits_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "PROJECT", tmp_path)
    master = tmp_path / "master.xlsx"
    master.touch()

    def fail(*args):
        raise ValueError("missing geo-data")

    monkeypatch.setattr(smoke, "preflight", fail)
    monkeypatch.setattr(smoke.subprocess, "run", lambda *a, **k: pytest.fail("Must not submit"))
    with pytest.raises(ValueError, match="missing geo-data"):
        smoke.submit(args_for(master))
    assert not (tmp_path / "cluster/results").exists()


def test_partial_submission_preserves_first_job_for_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "PROJECT", tmp_path)
    master = tmp_path / "master.xlsx"
    master.touch()
    monkeypatch.setattr(smoke, "preflight", lambda *a: None)
    calls = []

    def sbatch(command, **kwargs):
        calls.append(command)
        if len(calls) == 2:
            raise subprocess.CalledProcessError(1, command, stderr="Submission rejected")
        return SimpleNamespace(stdout="101;cluster\n", stderr="")

    monkeypatch.setattr(smoke.subprocess, "run", sbatch)
    with pytest.raises(subprocess.CalledProcessError):
        smoke.submit(args_for(master))
    manifest = json.loads(next((tmp_path / "cluster/results").glob("*/manifest.json")).read_text())
    assert len(manifest["jobs"]) == 1
    assert manifest["jobs"][0]["job_id"] == "101"


def test_dry_run_writes_no_results_or_submissions(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "PROJECT", tmp_path)
    master = tmp_path / "master.xlsx"
    master.touch()
    monkeypatch.setattr(smoke.subprocess, "run", lambda *a, **k: pytest.fail("Dry run must not submit"))
    smoke.submit(args_for(master, dry_run=True))
    assert not (tmp_path / "cluster").exists()


def test_simulation_args_cannot_override_matched_workload(tmp_path):
    master = tmp_path / "master.xlsx"
    master.touch()
    with pytest.raises(ValueError, match="through the smoke-test options"):
        smoke.submit(args_for(master, simulation_args=["--", "--end-year=2060"]))


def test_report_writes_allocated_hours_csv_and_checks_provenance(tmp_path, monkeypatch, capsys):
    jobs = []
    for job_id, cpus in (("101", 2), ("102", 4)):
        result = tmp_path / job_id
        (result / "live").mkdir(parents=True)
        (result / "live/provenance.json").write_text(
            json.dumps(
                {
                    "master_excel_sha256": "same-workbook",
                    "source_sha256": {"solver.py": "same-code"},
                }
            )
        )
        jobs.append(dict(job_id=job_id, cpus=cpus, result_dir=str(result)))
    manifest = dict(jobs=jobs, start_year=2025, end_year=2026, solver="highs", master_sha256="same-workbook")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    text = "101|COMPLETED|3600|2|7200|00:30:00||0:0|node1\n102|COMPLETED|2400|4|9600|01:00:00||0:0|node2\n"
    monkeypatch.setattr(smoke.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=text))
    smoke.report(SimpleNamespace(manifest=path))
    output = capsys.readouterr().out
    assert "25.0% fewer" in output
    assert "4.667" in output
    assert (tmp_path / "cpu_hours.csv").read_text().count("COMPLETED") == 2
    assert smoke.input_mismatch(manifest) is None
    (tmp_path / "102/live/provenance.json").write_text(
        json.dumps(
            {
                "master_excel_sha256": "different-workbook",
                "source_sha256": {"solver.py": "same-code"},
            }
        )
    )
    assert "changed workbook" in smoke.input_mismatch(manifest)


def test_preflight_uses_checkout_interpreter_and_valid_python(tmp_path, monkeypatch):
    monkeypatch.setattr(smoke, "PROJECT", tmp_path)
    bin_dir = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").touch()
    (bin_dir / "run_simulation").touch()
    calls = []

    def execute(command, **kwargs):
        calls.append(command)
        compile(command[2], "preflight", "exec")
        assert command[0] == str(bin_dir / "python")
        assert command[-1] == "highs"
        assert kwargs["timeout"] == 300

    monkeypatch.setattr(smoke.subprocess, "run", execute)
    smoke.preflight(tmp_path / "master.xlsx", tmp_path / "cache", "highs")
    assert len(calls) == 1


def test_report_rejects_cpu_allocation_increased_by_scheduler():
    rows = smoke.accounting_rows(
        "101|COMPLETED|1800|12|21600|00:25:00||0:0|node1",
        [dict(job_id="101", cpus=2)],
    )
    assert rows[0]["allocated_cpu_hours"] == 6  # actual allocation, not 2 * half an hour
    assert rows[0]["requested_cpus"] == 2
    assert "INVALID CPU comparison" in smoke.comparison_message(rows)


@pytest.mark.parametrize("per_task,allocated", [("11", "12"), ("2", "12(x1)"), ("2", "")])
def test_batch_guard_stops_before_creating_outputs_when_allocation_changes(tmp_path, per_task, allocated):
    import os

    script = smoke.PROJECT / "cluster/run_simulation.sbatch"
    env = os.environ.copy()
    env.update(
        SLURM_SUBMIT_DIR=str(tmp_path),
        STEELO_EXPECTED_CPUS="2",
        SLURM_CPUS_PER_TASK=per_task,
        SLURM_JOB_CPUS_PER_NODE=allocated,
    )
    env.pop("SLURM_CPUS_ON_NODE", None)
    result = subprocess.run(["bash", str(script)], cwd=tmp_path, env=env, text=True, capture_output=True, timeout=10)
    assert result.returncode == 2
    assert "Slurm changed the CPU allocation" in result.stderr
    assert not (tmp_path / "cluster").exists()
