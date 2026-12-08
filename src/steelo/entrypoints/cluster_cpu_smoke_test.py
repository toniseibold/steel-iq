"""Submit matched Slurm CPU smoke tests and report allocated CPU-hours.

Uses the standard library and the existing batch launcher. Run from the checkout
on the cluster; report uses sacct, so waiting for storage is included in cost.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import textwrap
import uuid


PROJECT = Path(__file__).resolve().parents[3]
ACCOUNTING_FIELDS = "JobIDRaw,State,ElapsedRaw,AllocCPUS,CPUTimeRAW,TotalCPU,MaxRSS,ExitCode,NodeList"


def duration_seconds(value: str) -> float:
    """Parse Slurm [days-]hours:minutes:seconds[.fraction] (and mm:ss)."""
    if not value or value in {"Unknown", "UNLIMITED", "N/A"}:
        return 0.0
    days, clock = value.split("-", 1) if "-" in value else ("0", value)
    parts = [float(part) for part in clock.split(":")]
    seconds = sum(part * 60**position for position, part in enumerate(reversed(parts)))
    return int(days) * 86400 + seconds


def time_limit_seconds(value: str) -> int:
    if not re.fullmatch(r"\d+:\d{2}:\d{2}", value):
        raise ValueError("Use --time HH:MM:SS, e.g. 01:00:00")
    hours, minutes, seconds = map(int, value.split(":"))
    if minutes >= 60 or seconds >= 60 or not (total := hours * 3600 + minutes * 60 + seconds):
        raise ValueError("Invalid positive time limit")
    return total


def preflight(master: Path, cache: Path, solver: str) -> None:
    """Fail before paid submission for missing dependencies or cached inputs."""
    python = PROJECT / ".venv/bin/python"
    if not python.is_file() or not (PROJECT / ".venv/bin/run_simulation").is_file():
        raise ValueError("Missing cluster environment. Run uv sync --locked --no-dev --python 3.13 first.")
    code = textwrap.dedent("""\
        import importlib, sys
        from pathlib import Path
        import cartopy, fiona, geopandas, h5netcdf, h5py, netCDF4, xarray
        importlib.import_module('highspy' if sys.argv[2] == 'highs' else 'gurobipy')
        assert {'netcdf4', 'h5netcdf'} <= set(xarray.backends.list_engines()), 'Missing NetCDF engines'
        from steelo.data import DataManager
        manager = DataManager(cache_dir=Path(sys.argv[1]), offline_mode=True)
        missing = []
        for package in manager.manifest.get_required_packages():
            root = manager.get_package_path(package.name)
            missing.extend(str(root / name) for name in package.files if not (root / name).is_file())
        if missing:
            raise SystemExit('Missing cached input files; prepare data before submitting:\\n' + '\\n'.join(missing[:20]))
        print('Preflight: runtime imports, selected solver import and cached package files OK', flush=True)
        """)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(PROJECT / ".cluster/matplotlib"))
    env["MPLBACKEND"] = "Agg"
    subprocess.run([str(python), "-c", code, str(cache), solver], cwd=PROJECT, env=env, check=True, timeout=300)
    print(f"Master workbook: {master}", flush=True)
    print("Compute-node execution and solver licensing are checked by the smoke jobs.", flush=True)


def submit(args: argparse.Namespace) -> None:
    if not args.master_excel:
        raise ValueError("Pass --master-excel or set MASTER_EXCEL to your scenario workbook")
    master = Path(args.master_excel).expanduser().resolve()
    if not master.is_file():
        raise ValueError(f"Master workbook not found: {master}")
    if args.end_year < args.start_year or not args.cpus or any(cpu < 1 for cpu in args.cpus):
        raise ValueError("Use a valid year range and positive CPU counts")
    if len(set(args.cpus)) != len(args.cpus):
        raise ValueError("CPU counts must be unique")
    simulation_args = args.simulation_args
    if simulation_args[:1] == ["--"]:
        simulation_args = simulation_args[1:]
    reserved = {
        "--start-year",
        "--end-year",
        "--optimization-solver",
        "--master-excel",
        "--steelo-home",
        "--output-dir",
    }
    if any(value.split("=", 1)[0] in reserved for value in simulation_args):
        raise ValueError("Set years, solver and workbook through the smoke-test options, not after --")
    time_limit = time_limit_seconds(args.time)
    cache = (
        Path(os.environ.get("STEELO_DATA_CACHE", str(PROJECT / ".cluster/steelo_home/data_cache")))
        .expanduser()
        .resolve()
    )
    if not args.dry_run:
        preflight(master, cache, args.solver)
    name = "cpu_smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    output = PROJECT / "cluster/results" / name
    manifest_path = output / "manifest.json"
    with master.open("rb") as stream:
        master_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        master_excel=str(master),
        master_sha256=master_hash,
        solver=args.solver,
        lp_algorithm=os.environ.get("STEELO_LP_SOLVER", "hipo"),
        start_year=args.start_year,
        end_year=args.end_year,
        partition=args.partition,
        memory=args.mem,
        time_limit_seconds=time_limit,
        simulation_args=simulation_args,
        data_cache=str(cache),
        jobs=[],
    )
    print(f"Test: {args.start_year}–{args.end_year}; CPUs: {args.cpus}; solver: {args.solver}", flush=True)
    print(
        f"Planned CPU-hours at requested limits: {sum(args.cpus) * time_limit / 3600:.2f}; "
        "jobs stop before simulation if Slurm changes their CPU allocation.",
        flush=True,
    )
    if not args.dry_run:
        output.mkdir(parents=True)
        (PROJECT / "cluster/logs").mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    previous = None
    for cpus in args.cpus:
        run_name = f"{name}_{cpus}cpu"
        env = os.environ.copy()
        env.update(
            RUN_NAME=run_name,
            MASTER_EXCEL=str(master),
            START_YEAR=str(args.start_year),
            END_YEAR=str(args.end_year),
            LOG_LEVEL="INFO",
            STEELO_DATA_CACHE=str(cache),
            STEELO_PERSISTENT_HOME=str(output / f"prep_{cpus}cpu"),
            STEELO_STACK_SAMPLE_SECONDS="0",
            STEELO_EXPECTED_CPUS=str(cpus),
        )
        command = [
            "sbatch",
            "--parsable",
            f"--partition={args.partition}",
            f"--cpus-per-task={cpus}",
            f"--mem={args.mem}",
            f"--time={args.time}",
            f"--job-name=steel-smoke-{cpus}cpu",
            "--export=ALL",
        ]
        if args.account:
            command.append(f"--account={args.account}")
        if args.constraint:
            command.append(f"--constraint={args.constraint}")
        if previous:
            command.append(f"--dependency=afterok:{previous}")
        command += [
            str(PROJECT / "cluster/run_simulation.sbatch"),
            "--optimization-solver",
            args.solver,
            "--force-refresh",
            *simulation_args,
        ]
        print(shlex.join(command), flush=True)
        if args.dry_run:
            previous = "PREVIOUS_JOB_ID"
            continue
        result = subprocess.run(command, cwd=PROJECT, env=env, text=True, capture_output=True, check=True)
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise ValueError(f"Unexpected sbatch response: {result.stdout!r}; inspect squeue before resubmitting")
        previous = job_id
        manifest["jobs"].append(
            dict(
                job_id=job_id,
                cpus=cpus,
                run_name=run_name,
                result_dir=str(PROJECT / "cluster/results" / f"{run_name}_job_{job_id}"),
            )
        )
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"Submitted {cpus} CPUs: job {job_id}", flush=True)
    if not args.dry_run:
        print(f"Manifest: {manifest_path}")
        print("Report: .venv/bin/python cluster/cpu_smoke_test.py report")
        print("Jobs run sequentially; later jobs wait for the previous test to succeed.")


def accounting_rows(text: str, jobs: list[dict]) -> list[dict]:
    """Use allocation rows once; step rows supply usage, never duplicate cost."""
    parsed = {}
    for line in text.splitlines():
        fields = line.split("|")
        if len(fields) >= 9:
            parsed[fields[0]] = dict(zip(ACCOUNTING_FIELDS.split(","), fields[:9]))
    rows = []
    for job in jobs:
        main = parsed.get(job["job_id"])
        if main is None:
            rows.append(dict(job_id=job["job_id"], cpus=job["cpus"], state="NOT_REPORTED"))
            continue
        batch = parsed.get(job["job_id"] + ".batch", {})
        elapsed = float(main["ElapsedRaw"] or 0)
        cpus = int(main["AllocCPUS"] or 0) or job["cpus"]
        allocated = float(main["CPUTimeRAW"]) if main["CPUTimeRAW"] else elapsed * cpus
        consumed = duration_seconds(main["TotalCPU"]) or duration_seconds(batch.get("TotalCPU", ""))
        rows.append(
            dict(
                job_id=job["job_id"],
                requested_cpus=job["cpus"],
                cpus=cpus,
                state=main["State"],
                exit_code=main["ExitCode"],
                elapsed_hours=elapsed / 3600,
                allocated_cpu_hours=allocated / 3600,
                used_cpu_hours=consumed / 3600,
                cpu_efficiency_pct=100 * consumed / allocated if allocated else 0,
                max_rss=batch.get("MaxRSS") or main["MaxRSS"],
                nodes=main["NodeList"],
            )
        )
    return rows


def comparison_message(rows: list[dict]) -> str:
    mismatches = [
        row for row in rows if row.get("elapsed_hours", 0) > 0 and row["cpus"] != row.get("requested_cpus", row["cpus"])
    ]
    if mismatches:
        detail = "; ".join(
            f"job {row['job_id']}: requested {row['requested_cpus']}, allocated {row['cpus']}" for row in mismatches
        )
        return "INVALID CPU comparison: " + detail + ". Check partition/memory allocation rules before resubmitting."
    if not all(row.get("state") == "COMPLETED" and row.get("exit_code") == "0:0" for row in rows):
        return "No scaling conclusion yet: both tests must complete successfully. Usage counters can lag while running."
    by_cpu = {row["cpus"]: row for row in rows}
    if 2 not in by_cpu or 4 not in by_cpu:
        return "Compare allocated CPU-hours only for successful runs of the same workload."
    two, four = by_cpu[2], by_cpu[4]
    if not four["allocated_cpu_hours"] or not four["elapsed_hours"]:
        return "Accounting is incomplete; refresh after Slurm updates the records."
    saving = 100 * (1 - two["allocated_cpu_hours"] / four["allocated_cpu_hours"])
    ratio = two["elapsed_hours"] / four["elapsed_hours"]
    return (
        f"2 CPUs take {ratio:.2f}× the runtime of 4 CPUs and use {saving:+.1f}% fewer allocated CPU-hours. "
        "This includes setup and output copying. Repeat or extend the test before extrapolating to 2060."
    )


def input_mismatch(manifest: dict) -> str | None:
    """Do not compare successful jobs if the shared checkout or workbook changed."""
    sources = []
    for job in manifest["jobs"]:
        path = Path(job["result_dir"]) / "live/provenance.json"
        if not path.is_file():
            return "Source/workbook provenance is not available for every job yet."
        provenance = json.loads(path.read_text())
        if int(provenance.get("slurm_cpus_per_task", job["cpus"])) != job["cpus"]:
            return (
                f"Job {job['job_id']} ran with {provenance['slurm_cpus_per_task']} CPUs per task "
                f"instead of the requested {job['cpus']}; not a valid CPU-scaling comparison."
            )
        if provenance.get("master_excel_sha256") != manifest["master_sha256"]:
            return "A job used a changed workbook; these are not matched runs."
        sources.append(provenance.get("source_sha256"))
    if not all(sources) or any(source != sources[0] for source in sources):
        return "Source files differ between jobs or were not recorded; these are not verified matched runs."
    return None


def report(args: argparse.Namespace) -> None:
    if args.manifest:
        manifest_path = args.manifest.expanduser().resolve()
    else:
        candidates = sorted((PROJECT / "cluster/results").glob("cpu_smoke_*/manifest.json"))
        if not candidates:
            raise ValueError("No smoke-test manifest found. Pass its path after report.")
        manifest_path = candidates[-1]
    manifest = json.loads(manifest_path.read_text())
    jobs = manifest["jobs"]
    if not jobs:
        raise ValueError("No jobs recorded in this manifest")
    result = subprocess.run(
        [
            "sacct",
            "--noheader",
            "--parsable2",
            "--jobs=" + ",".join(j["job_id"] for j in jobs),
            "--format=" + ACCOUNTING_FIELDS,
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    rows = accounting_rows(result.stdout, jobs)
    print(f"{manifest_path}\n{manifest['start_year']}–{manifest['end_year']}; solver={manifest['solver']}")
    print("JOB          CPUS STATE                  WALL h   ALLOC CPU h   USED CPU h   EFF %   MAX RSS")
    for row in rows:
        print(
            f"{row['job_id']:<12} {row['cpus']:>4} {row['state']:<22} "
            f"{row.get('elapsed_hours', 0):>7.3f} {row.get('allocated_cpu_hours', 0):>13.3f} "
            f"{row.get('used_cpu_hours', 0):>12.3f} {row.get('cpu_efficiency_pct', 0):>7.1f} {row.get('max_rss', ''):>9}"
        )
    print(f"Total allocated CPU-hours so far: {sum(row.get('allocated_cpu_hours', 0) for row in rows):.3f}")
    mismatch = input_mismatch(manifest)
    allocation_message = comparison_message(rows)
    if allocation_message.startswith("INVALID"):
        print(allocation_message)
    print("No scaling conclusion: " + mismatch if mismatch else comparison_message(rows))
    print("Billable estimate = allocated CPU-hours × your CPU-hour price; not used CPU-hours.")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    destination = manifest_path.parent / "cpu_hours.csv"
    with destination.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV: {destination}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    submit_parser = sub.add_parser("submit", help="Check setup and submit short, sequential CPU tests")
    submit_parser.add_argument("--master-excel", default=os.environ.get("MASTER_EXCEL"))
    submit_parser.add_argument("--partition", default="small")
    submit_parser.add_argument("--account")
    submit_parser.add_argument("--constraint", help="Optional site CPU-model constraint for a closer comparison")
    submit_parser.add_argument("--cpus", nargs="+", type=int, default=[2, 4])
    submit_parser.add_argument("--mem", default="32G")
    submit_parser.add_argument("--time", default="01:00:00", help="Per-job wall-time cap, HH:MM:SS")
    submit_parser.add_argument("--start-year", type=int, default=2025)
    submit_parser.add_argument("--end-year", type=int, default=2026)
    submit_parser.add_argument("--solver", choices=("highs", "gurobi"), default="highs")
    submit_parser.add_argument(
        "--dry-run", action="store_true", help="Print commands; no checks, submissions or files written"
    )
    submit_parser.add_argument(
        "simulation_args", nargs=argparse.REMAINDER, help="Additional simulation options after --"
    )
    report_parser = sub.add_parser("report", help="Show current Slurm usage and save cpu_hours.csv")
    report_parser.add_argument("manifest", type=Path, nargs="?", help="Default: latest smoke-test manifest")
    args = parser.parse_args()
    try:
        submit(args) if args.action == "submit" else report(args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"Smoke test failed: {error}", file=sys.stderr)
        if isinstance(error, subprocess.CalledProcessError) and error.stderr:
            print(error.stderr, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
