# Cluster setup smoke test and allocated CPU-hour comparison

Use `steelo.entrypoints.cluster_cpu_smoke_test` from the cluster checkout's virtual environment. It checks runtime imports and cached package files before submitting paid work, then uses the existing `cluster/run_simulation.sbatch` launcher. It does not download inputs or change the environment.

## Submit a short matched pair

From the repository root on the cluster login node:

```bash
export STEELO_DATA_CACHE="$PWD/.cluster/steelo_home/data_cache"
export MASTER_EXCEL="$STEELO_DATA_CACHE/master-input-v2.0.0/master_input_400USD/master_input_1.xlsx"

.venv/bin/python -m steelo.entrypoints.cluster_cpu_smoke_test submit \
  --master-excel "$MASTER_EXCEL" \
  --partition small \
  --cpus 2 4 \
  --solver highs
```

The convenience wrapper `.venv/bin/python cluster/cpu_smoke_test.py` accepts the same arguments. Copy that file as well if using it; the implementation lives in the version-controlled Python package.

Defaults are 2025–2026, 32 GB memory, and a **one-hour limit per job**. The planned pair requests **6 allocated CPU-hours** (2 × 1 + 4 × 1) if the requested counts are honoured, subject to scheduler termination overhead and the site's charging rules. The updated batch launcher checks both CPUs per task and allocated CPUs on the node before launching the simulation; a different allocation stops the job early, although its short startup still consumes allocated time. Sync `cluster/run_simulation.sbatch` with the helper to enable this check. An account may be supplied with `--account`. Use `--solver gurobi` for a Gurobi comparison; install the extra and configure its compute-node license first. Do not compare different solvers when estimating CPU scaling.

Some clusters increase CPU allocation to satisfy memory rules or allocate CPUs in larger units. The initial ZIB smoke runs requested 2 and 4 CPUs with 32 GB, but both ran with 11 solver threads and the saved accounting snapshot showed 12 allocated CPUs for the first job. That pair is not a CPU-scaling benchmark. Check final `sacct` records and partition memory settings before rerunning; do not simply lower memory below the model's measured requirement to obtain fewer CPUs. Reports flag allocations that differ from the request and always use actual allocated CPUs for cost.

The helper checks imports for the selected solver, geospatial libraries and NetCDF backends, verifies that required package files and the master workbook exist, then submits the 2-CPU job. The 4-CPU job has an `afterok` dependency and starts only if the first job succeeds. Each job has a fresh, separate preparation cache and an explicit data-cache path; both use `--force-refresh`. Solver thread counts follow `SLURM_CPUS_PER_TASK` for both HiGHS and Gurobi. The actual solves also check compute-node setup and licensing.

Submission prints a manifest path under `cluster/results/cpu_smoke_<timestamp>_<id>/manifest.json`. Job outputs remain in the normal `cluster/results/<run_name>_job_<id>/` folders. If a later submission fails, already-submitted IDs remain in the manifest. If the first job fails or times out, inspect its logs and cancel any dependent job still waiting with `scancel JOB_ID` before submitting another pair.

Use `--dry-run` to preview commands without imports, submission or result files. Pass `--cpus 2` to submit only a setup smoke test. Additional simulation flags go after `--`, for example:

```bash
.venv/bin/python -m steelo.entrypoints.cluster_cpu_smoke_test submit \
  --master-excel "$MASTER_EXCEL" --partition small --cpus 2 4 --solver highs \
  -- --enable-eu-primary-steel-policy --eu-primary-steel-share 0.10 \
     --eu-primary-steel-start-year 2030 --eu-primary-steel-iron-origin any
```

The default short run does **not** reach a policy starting in 2030. To test its activation, choose an end year of at least 2030, for example `--end-year 2031 --time 04:00:00`. That increases the pair's maximum allocation to 24 CPU-hours. The helper prints the requested maximum before submitting.

## Track allocated CPU-hours

Run this while jobs are active or after they finish:

```bash
.venv/bin/python -m steelo.entrypoints.cluster_cpu_smoke_test report
```

It selects the latest smoke-test manifest. To select a specific pair, append its manifest path. To refresh every minute:

```bash
watch -n 60 '.venv/bin/python -m steelo.entrypoints.cluster_cpu_smoke_test report'
```

The report uses Slurm `sacct` and writes `cpu_hours.csv` alongside the manifest. It shows elapsed hours, allocated CPU-hours, consumed CPU-hours, CPU efficiency, reported peak RSS and node names. **Allocated CPU-hours are the relevant cost measure here**: Slurm's `CPUTimeRAW / 3600`, equivalent to elapsed seconds × allocated CPUs / 3600. Filesystem waits count. It uses each allocation row only once; batch-step rows supply actual CPU/memory usage when needed, without duplicating the allocation charge. Pending jobs cost zero CPU-hours; failed or timed-out jobs still consume their allocation while running. Accounting can lag, and memory/usage may be unavailable depending on site configuration. RSS is a reported process/step statistic, not a promise of the memory needed by a full run.

The report compares scaling only after successful completion and matching workbook/source provenance. The setup, solver, plotting and result-copying time all count toward allocated time. Do not change the checkout, environment, workbook or data packages while the pair is queued or running. Different node hardware and filesystem caching can affect results; an optional site-specific `--constraint` can help select comparable CPUs. Repeat the pair or use a longer representative run before extrapolating to a 2025–2060 scenario.

Two CPUs save allocated hours if their runtime is less than twice the four-CPU runtime. For example, 2 CPUs × 1 hour = 2 CPU-hours, versus 4 CPUs × 40 minutes = 2.67 CPU-hours: the 2-CPU run is slower but costs 25% fewer CPU-hours.

References: [Slurm accounting fields](https://slurm.schedmd.com/sacct.html) and [HiGHS thread option](https://ergo-code.github.io/HiGHS/dev/options/definitions/#threads).
