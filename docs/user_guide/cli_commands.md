# CLI Commands

## Run Steel Model Simulation

The main command to run a steel model simulation with automatic data preparation and caching.

```shell
❯ run_simulation -h
usage: run_simulation [-h] [--start-year START_YEAR] [--end-year END_YEAR]
                      [--output-dir OUTPUT_DIR]
                      [--demand-scenario DEMAND_SCENARIO]
                      [--scrap-scenario SCRAP_SCENARIO]
                      [--grid-emissions-scenario GRID_EMISSIONS_SCENARIO]
                      [--run-name RUN_NAME]
                      [--hydrogen-ceiling-percentile HYDROGEN_CEILING_PERCENTILE]
                      [--intraregional-trade | --no-intraregional-trade]
                      [--power-mix MIX]
                      [--log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}]
                      [--resume-from-year RESUME_FROM_YEAR]
                      [--master-excel MASTER_EXCEL] [--no-cache]
                      [--force-refresh] [--steelo-home STEELO_HOME]
                      [--cache-stats] [--clear-cache] [--boa-run BOA_RUN]
                      [--clustering | --no-clustering] [--plot-tm]
                      [--plot-geo]
                      [--clustering-scope {iso3,plant_group,plant}]
                      [--peg-iron-to-steel-price]
                      [--iron-to-steel-price-ratio IRON_TO_STEEL_PRICE_RATIO]
                      [--random-seed RANDOM_SEED] [--enable-capacity-policy]
                      [--credit-validity-years CREDIT_VALIDITY_YEARS]
                      [--cbam-rebate] [--optimization-solver {highs,gurobi}]

Run a full steel model simulation.

options:
  -h, --help            show this help message and exit
  --start-year START_YEAR
                        The year to start the simulation (default: 2025)
  --end-year END_YEAR   The year to end the simulation (default: 2060)
  --output-dir OUTPUT_DIR
                        Base output directory for simulation results (default:
                        $STEELO_HOME/output)
  --demand-scenario DEMAND_SCENARIO
                        Steel demand scenario of the run, named as in the
                        'Demand and scrap availability' sheet and picked at
                        run time from the prepared data; a name it lacks stops
                        the run before it starts (default: BAU)
  --scrap-scenario SCRAP_SCENARIO
                        Scrap availability scenario of the run, named and
                        picked the same way (default: same as --demand-
                        scenario)
  --grid-emissions-scenario GRID_EMISSIONS_SCENARIO
                        Grid emissivity projection applied at run time, named
                        as in the 'Power grid emissivity' sheet without its
                        'projection_' prefix (default: 'Business As Usual';
                        alternative: 'Net Zero')
  --run-name RUN_NAME   Human-readable run name shown in the interactive plot
                        titles (default: the sim_<timestamp> dir name); a name
                        already in use under the output base gets _2, _3, and
                        so on
  --hydrogen-ceiling-percentile HYDROGEN_CEILING_PERCENTILE
                        Percentile of a region's LCOH used as the regional
                        hydrogen price cap (default: the GeoConfig value, 100,
                        which disables the cap)
  --intraregional-trade, --no-intraregional-trade
                        Allow hydrogen imports between linked regions
                        (default: the GeoConfig value, off)
  --power-mix MIX       Power mix, quoted: Grid only, Not included, 85%
                        baseload + 15% grid, 90% baseload + 10% grid, 95%
                        baseload + 5% grid. A baseload mix reads the BOA LCOE
                        file of its coverage (default: the GeoConfig value,
                        85% baseload + 15% grid)
  --log-level {DEBUG,INFO,WARNING,ERROR,CRITICAL}
                        Set the logging level (default: WARNING)
  --resume-from-year RESUME_FROM_YEAR
                        Resume simulation from a checkpoint at the specified
                        year
  --master-excel MASTER_EXCEL
                        Path to master Excel file (uses default or downloads
                        if not provided)
  --no-cache            Disable preparation cache
  --force-refresh       Force data re-preparation even if cached
  --steelo-home STEELO_HOME
                        STEELO_HOME directory (default: ~/.steelo or
                        $STEELO_HOME)
  --cache-stats         Show cache statistics and exit
  --clear-cache         Clear preparation cache and exit
  --boa-run BOA_RUN     Promoted BOA run that prices baseload power: a folder,
                        or a run name under $BOA_DATA_ROOT (else ~/.boa)/lcoe-
                        only/ (default: the LCOE files geo-data ships in the
                        prepared data)
  --clustering, --no-clustering
                        Cluster furnace groups to reduce LP complexity
                        (default: on)
  --plot-tm             Write the per-year trade maps under plots/TM (off by
                        default; the interactive trade viewers replace them)
  --plot-geo            Write the geospatial PNGs under plots/GEO (off by
                        default)
  --clustering-scope {iso3,plant_group,plant}
                        When clustering is enabled, geographical scope for
                        clustering hot-metal-affected techs. 'plant'
                        (default): cluster by individual plant. 'plant_group':
                        cluster by corporate group. 'iso3': cluster by
                        country. Only affects FGs with
                        hot_metal/dri_*/liquid_iron feedstocks or outputs.
  --peg-iron-to-steel-price
                        Enable iron price pegging to steel price (default:
                        disabled)
  --iron-to-steel-price-ratio IRON_TO_STEEL_PRICE_RATIO
                        Ratio of steel price for iron floor when pegging is
                        enabled (default: 0.8)
  --random-seed RANDOM_SEED
                        Seed for the run-time RNGs shared by the plant agent,
                        geospatial and trade LP modules (default: 42); data
                        preparation keeps its own fixed seed
  --enable-capacity-policy
                        Enable China's capacity-replacement policy (default:
                        disabled)
  --credit-validity-years CREDIT_VALIDITY_YEARS
                        Years a capacity-pool credit may sit banked before it
                        expires; requires --enable-capacity-policy (default:
                        no expiry)
  --cbam-rebate         Rebate the carbon already paid on exports leaving a
                        carbon border region (default: disabled)
  --optimization-solver {highs,gurobi}
                        Trade LP solver backend (default: highs). 'gurobi'
                        requires your own Gurobi license and a gurobipy
                        installation reachable from wherever the simulation
                        runs; you must follow the terms of your license.
```

Gurobi is commercial software that this project does not license. Selecting `--optimization-solver gurobi` prints a license reminder. You need your own Gurobi license and must use it as its license agreement allows (for example, an academic license is not valid for commercial use). `gurobipy` is installed by a standard `uv sync`; `uv sync --extra gurobi` remains supported.

Every run writes to a fresh `sim_<timestamp>/` directory under `--output-dir` (default `$STEELO_HOME/output`), also linked as `latest` in that output directory and as `$STEELO_HOME/output_latest`.

Examples:

```shell
# Run simulation with default settings
run_simulation

# Run shorter simulation
run_simulation --start-year 2025 --end-year 2030

# Run against a specific master input workbook
run_simulation --master-excel ./master_input/my_master.xlsx

# Enable iron price pegging with default 80% ratio
run_simulation --peg-iron-to-steel-price

# Enable iron price pegging with custom 75% ratio
run_simulation --peg-iron-to-steel-price --iron-to-steel-price-ratio 0.75

# View cache statistics
run_simulation --cache-stats

# Clear cache
run_simulation --clear-cache

# Force fresh preparation
run_simulation --force-refresh

# Run with China's capacity-replacement policy enabled, credits expiring after 5 years
run_simulation --enable-capacity-policy --credit-validity-years 5

# Cap regional hydrogen prices at the 20th LCOH percentile and allow hydrogen imports between linked regions
run_simulation --hydrogen-ceiling-percentile 20 --intraregional-trade

# Price new sites' power at 90% baseload, from geo-data's default 90% LCOE file
run_simulation --power-mix "90% baseload + 10% grid"

# Solve the trade LP with Gurobi instead of HiGHS (requires a license)
run_simulation --optimization-solver gurobi
```

A run ends by printing where its results are and how to open them in the [Scenario Viewer](scenario_viewer.md):

```text
Simulation completed!
Results in: /Users/me/.steelo/output/sim_20261023_101500
View it: steelo-viewer /Users/me/.steelo/output/sim_20261023_101500
Latest symlink: /Users/me/.steelo/output/latest
```

### Features:
- **Automatic Caching**: Caches prepared data keyed on the master Excel's content and the cache version
- **Fast Reruns**: Reuses cached data when running with the same master Excel; one preparation holds every demand and scrap scenario, so changing the scenario reuses it too
- **Backward Compatibility**: Creates symlinks at `data/` and `output/`
- **Cache Management**: Built-in commands to view and manage cache
- **Iron Price Pegging**: Optionally peg iron prices to steel prices to ensure minimum value ratios (new feature)
- **Capacity Policy**: Optionally enable China's capacity-replacement policy (`--enable-capacity-policy`), gating Chinese replacements and new builds on a national pool of retirement credits

## steelo-viewer

Serves the [Scenario Viewer](scenario_viewer.md) for local runs on `127.0.0.1`, or rebuilds a run's viewer files.

```shell
❯ steelo-viewer -h
usage: steelo-viewer [-h] [--steelo-home STEELO_HOME]
                     [--output-dir OUTPUT_DIR] [--port PORT] [--no-browser]
                     [RUN_DIR ...]

Serve the scenario viewer for local runs.

positional arguments:
  RUN_DIR               run folder to serve (default: every run)

options:
  -h, --help            show this help message and exit
  --steelo-home STEELO_HOME
                        STEELO_HOME directory (default: ~/.steelo or
                        $STEELO_HOME)
  --output-dir OUTPUT_DIR
                        output base holding the run folders (default:
                        $STEELO_HOME/output)
  --port PORT           port to serve on (default: a free port)
  --no-browser          do not open the viewer in the browser

steelo-viewer regenerate RUN_DIR [RUN_DIR ...] rebuilds the viewer files of
finished runs; see steelo-viewer regenerate --help.
```

- With no `RUN_DIR`, every run folder directly under `--output-dir` is served; symlinked folders such as `latest` are skipped there. Named `RUN_DIR`s are served alone, by their real paths, and `--output-dir` and `--steelo-home` are not used.
- A run is listed once its folder holds `viewer/run.json`. The viewer looks for runs again each time the page loads.
- The command prints the viewer's address and "Runs served: N; press Ctrl-C to stop", opens the default browser unless `--no-browser` is given, and serves until Ctrl-C. It answers only requests addressed to `127.0.0.1` or `localhost`.
- It exits with code 1 when the output folder does not exist, when no run holds `viewer/run.json`, or when two named run folders share a folder name.

```bash
# Every run under $STEELO_HOME/output
steelo-viewer

# The latest run only, on port 8080
steelo-viewer ~/.steelo/output/latest --port 8080
```

### steelo-viewer regenerate

```shell
❯ steelo-viewer regenerate -h
usage: steelo-viewer regenerate [-h] [--master-excel MASTER_EXCEL]
                                RUN_DIR [RUN_DIR ...]

Rebuild the viewer files of finished runs.

positional arguments:
  RUN_DIR               run folder to rebuild

options:
  -h, --help            show this help message and exit
  --master-excel MASTER_EXCEL
                        master workbook to read instead of the one each run
                        recorded
```

Rebuilds the `viewer/` folder of finished runs. Each run folder must hold a `post_processed_*.csv`, `simulation_config.json`, `preparation_metadata.json` and `plots/interactive/emissions.html`, and the master workbook the run recorded, or the one `--master-excel` names, must exist. Every run is checked first: when an input is missing, the command names it, writes nothing for any run and exits with code 1. Otherwise each run's `viewer/` folder is deleted and written again, and the plot pages and model outputs are left alone.

```bash
steelo-viewer regenerate ~/.steelo/output/sim_20261023_101500
```

## Data Preparation Commands

These commands prepare the datasets required for simulations. They are safe to run repeatedly; the tooling handles caching and incremental refreshes.

### steelo-data-prepare

```shell
❯ steelo-data-prepare -h
usage: steelo-data-prepare [-h] [--output-dir OUTPUT_DIR]
                           [--cache-dir CACHE_DIR]
                           [--master-excel-file MASTER_EXCEL_FILE]
                           [--geo-version GEO_VERSION] [--skip-existing]
                           [--no-skip-existing] [--list-files] [--verbose]
                           [--force-refresh] [--use-furnace-units-sheet]
                           [--use-plants-sheet]

Prepare all data files for simulation.
```

Prepares every data file a simulation needs by extracting the raw files and creating the JSON repositories. `run_simulation` already prepares data automatically and caches the result, so you only need this command to prepare data without running a simulation.

```bash
# Prepare all data (uses the cache if available)
steelo-data-prepare

# Force fresh preparation (bypasses the cache and recreates all files)
steelo-data-prepare --force-refresh

# Use a specific master input workbook
steelo-data-prepare --master-excel-file /path/to/master_input.xlsx

# List all files that can be prepared
steelo-data-prepare --list-files
```

Options:
- `--output-dir`: Destination for the prepared files (default: `./data`). A custom directory bypasses the cache.
- `--cache-dir`: Cache directory for downloaded data.
- `--master-excel-file`: Master input workbook to use instead of the downloaded one.
- `--geo-version`: Version of the geo-data package to use, for example `1.1.0-dev`. Can also be set with the `STEELO_GEO_VERSION` environment variable.
- `--force-refresh`: Prepare again even if cached results exist. Implies `--no-skip-existing`.
- `--skip-existing` / `--no-skip-existing`: Keep files that already exist (default) or recreate all of them.
- `--list-files`: List every file that can be prepared, then exit.
- `--verbose`: Show detailed progress.
- `--use-furnace-units-sheet`: Build the starting fleet from the `Furnace units` sheet (default).
- `--use-plants-sheet`: Build it from the older `Iron and steel plants` sheet instead, for workbooks authored before the `Furnace units` sheet existed. See the [Master Input Reference](master_input_reference.md#furnace-units).

The command prepares files from four sources, in this order:
1. **Master Excel files**: extracted from the master input workbook.
2. **Core data files**: copied from the core-data package.
3. **Derived files**: generated from other data files.
4. **Geo data files**: extracted from the geo-data package.

**Caching**: when `run_simulation` prepares data, it caches the result in `$STEELO_HOME/preparation_cache/`, keyed on the content of the master workbook and the cache version. One preparation holds every demand and scrap scenario, so no scenario is part of the key. Later runs with the same workbook reuse the cache, whichever scenarios they pick, typically in under a second. The timing shown is the original preparation time, even when the cache is used.

### steelo-data-recreate

```shell
❯ steelo-data-recreate -h
usage: steelo-data-recreate [-h] [--package PACKAGE] [--output-dir OUTPUT_DIR]
                            [--cache-dir CACHE_DIR] [--force-download]
                            [--use-furnace-units-sheet] [--use-plants-sheet]

Recreate JSON repositories from downloaded data packages (similar to recreate_sample_data).
```

Key options:
- `--package`: Specific package to recreate from (defaults to all required packages).
- `--output-dir`: Output directory for the JSON repositories (default: `./data/repositories`).
- `--cache-dir`: Cache directory for downloaded data.
- `--force-download`: Force re-download of packages instead of using cached archives.
- `--use-furnace-units-sheet` / `--use-plants-sheet`: Which sheet builds the starting fleet, as for `steelo-data-prepare` (default: `Furnace units`).

Use `steelo-data-recreate` when you already have the packaged data archives and only need to regenerate the JSON repositories.

```bash
# Recreate from one package only
steelo-data-recreate --package core-data

# Download the packages again before recreating
steelo-data-recreate --force-download
```

### generate-geo-options

```shell
❯ generate-geo-options -h
usage: generate-geo-options [-h] [--fixtures-dir FIXTURES_DIR] [--out OUT]

Generate geo_options.csv (authorable geo-keys) from a prepared
geo_hierarchy.json

options:
  -h, --help            show this help message and exit
  --fixtures-dir FIXTURES_DIR
                        Directory containing geo_hierarchy.json (default:
                        ~/.steelo/data/fixtures)
  --out OUT             Output CSV path (default: ./geo_options.csv)
```


Writes the list of province keys (`CHN:CN-HE` and so on) that the master workbook can use in its geo-keyed sheets, one row per unit. Data preparation already writes `geo_options.csv` to the data root when the geo-data package includes the Natural Earth admin-1 shapefile; run this command to regenerate it after preparation, or to write it elsewhere. It fails if `geo_hierarchy.json` has not been prepared yet. See [Sub-national Geography](../domain_simulation_logic/overarching_elements/sub_national_geography.md).

## steelo-boa-run

Reruns BOA, which computes the baseload power LCOE the simulation reads, at the BOA release this version of steel-iq pins, and prints the `run_simulation --boa-run` value for its run. `uvx` runs BOA's `boa-lcoe` command in an environment of its own, with every argument passed on unchanged, so the help is BOA's own. Its description of the steps is left out here:

```shell
❯ steelo-boa-run -h
usage: boa-lcoe [-h] [--input-file INPUT_FILE] [--scenario SCENARIO]
                [--weather-year WEATHER_YEAR] [--run RUN]
                [--coverage COVERAGE [COVERAGE ...]] [--start-year START_YEAR]
                [--end-year END_YEAR] [--frequency FREQUENCY]
                [--load-density LOAD_DENSITY] [--workers WORKERS]
                [--like LIKE] [--dry-run]

options:
  -h, --help            show this help message and exit
  --input-file INPUT_FILE
                        Cost workbook for a custom scenario (boa-data-prepare
                        --input-file).
  --scenario SCENARIO   Cost-set name (boa-data-prepare --scenario, boa-run
                        --cost-input).
  --weather-year WEATHER_YEAR
                        Weather year (boa-cds-prepare --weather_year, boa-run
                        --weather-input cds-<year>; default: 2024).
  --run RUN             Run label (boa-run --run).
  --coverage COVERAGE [COVERAGE ...]
                        Coverage fractions, one boa-run each (boa-run
                        --coverage).
  --start-year START_YEAR
                        boa-run --start-year.
  --end-year END_YEAR   boa-run --end-year.
  --frequency FREQUENCY
                        boa-run --frequency.
  --load-density LOAD_DENSITY
                        boa-run --load-density.
  --workers WORKERS     boa-run --workers.
  --like LIKE           Promoted LCOE file to rerun; its settings fill every
                        option not given.
  --dry-run             Print every step's command, skip both preparation
                        steps and pass --dry-run to boa-run.
```

- It needs [uv](https://docs.astral.sh/uv/getting-started/installation/), which provides `uvx`. Without `uvx` on `PATH`, it says how to install uv and exits with code 1.
- It relays BOA's output as it comes. On success it ends with `Run the steel simulation with: run_simulation --boa-run <name>`, the name taken from BOA's `BOA_RUN=` line, except after `--dry-run`, which produces no run. Otherwise it exits with BOA's exit code.
- BOA writes under `$BOA_DATA_ROOT`, else `~/.boa`, where `run_simulation --boa-run` looks the name up.

```bash
# One BOA run per coverage, then the simulation priced with it
steelo-boa-run --coverage 0.85 0.95
run_simulation --boa-run <name>
```

Custom cost workbooks, which need a `--scenario` name of their own, `--like`, when a new `--run` is needed, disk and time, and the rule for custom cost data are in [Rerunning BOA for Baseload Power Prices](running_simulations_locally.md#rerunning-boa-for-baseload-power-prices).

## List Available Binaries

This command line entrypoint lists available Steel Model standalone binaries on S3, showing build information, platforms, and download URLs.

```shell
❯ list-binaries -h
usage: list-binaries [-h] [--build BUILD] [--recent RECENT]

List available Steel Model binaries on S3

options:
  -h, --help       show this help message and exit
  --build BUILD    List files in a specific build
  --recent RECENT  Show only the N most recent builds

Examples:
  # List all available builds
  list-binaries
  
  # List files in a specific build
  list-binaries --build a8dc48073c62ec8d8af38161c72c3ed7c60e407b-20250621-060029
  
  # List only recent builds
  list-binaries --recent 5
```

Example output:
```shell
❯ list-binaries --recent 3
Available builds:

Commit     Date/Time            Platforms                 Download URLs
------------------------------------------------------------------------------------------------------------------------
4e979b2    2025-07-04 07:46:50  Windows                   Win: https://github-action-artifacts-steel-model.s3.eu-north-1.amazonaws.com/builds/20250704-074650-4e979b2/steelo-electron-windows-20250704-074650-4e979b2.zip
4e979b2    2025-07-04 07:43:52  macOS                     Mac: https://github-action-artifacts-steel-model.s3.eu-north-1.amazonaws.com/builds/20250704-074352-4e979b2/steelo-electron-macos-20250704-074352-4e979b2.tar.gz
60cd434    2025-07-03 20:18:47  Windows                   Win: https://github-action-artifacts-steel-model.s3.eu-north-1.amazonaws.com/builds/20250703-201847-60cd434/steelo-electron-windows-20250703-201847-60cd434.zip

Total: 3 build(s)
```

## Download Standalone Binaries

This command line entrypoint downloads the Steel Model standalone binaries (Electron apps) from S3.

```shell
❯ download-binaries -h
usage: download-binaries [-h] [--output-dir OUTPUT_DIR] [--platforms {macos,windows} [{macos,windows} ...]] identifier

Download Steel Model standalone binaries from S3

positional arguments:
  identifier            Build identifier or commit ID (e.g., '4e979b2' or 'a8dc48073c62ec8d8af38161c72c3ed7c60e407b-20250621-060029')

options:
  -h, --help            show this help message and exit
  --output-dir OUTPUT_DIR
                        Directory to save downloaded files (default: ./dist/github-action-builds)
  --platforms {macos,windows} [{macos,windows} ...]
                        Platforms to download (default: all platforms)

Examples:
  # Download using commit ID (as shown in list-binaries)
  download-binaries 4e979b2

  # Download using full build ID
  download-binaries a8dc48073c62ec8d8af38161c72c3ed7c60e407b-20250621-060029
  
  # Download only macOS binaries using commit ID
  download-binaries 4e979b2 --platforms macos
  
  # Download only Windows binaries using commit ID
  download-binaries 4e979b2 --platforms windows
  
  # Download to a custom directory
  download-binaries 4e979b2 --output-dir ./my-downloads
```

## Download Latest Binaries

This command line entrypoint downloads the latest Steel Model standalone binaries from S3 for a specific platform.

```shell
❯ download-latest -h
usage: download-latest [-h] --platform {windows,macos} [--output-dir OUTPUT_DIR]

Download latest Steel Model binaries from S3

options:
  -h, --help            show this help message and exit
  --platform {windows,macos}
                        Platform to download (windows or macos)
  --output-dir OUTPUT_DIR
                        Directory to save downloaded files (default: ./dist/github-action-builds)

Examples:
  # Download latest Windows binary
  download-latest --platform windows
  
  # Download latest macOS binary
  download-latest --platform macos
  
  # Download to custom directory
  download-latest --platform windows --output-dir ./my-downloads
```


## Primary-iron assessment (diagnostic phase)

`run_simulation` accepts an opt-in EU+EFTA+UK assessment:

```bash
run_simulation --master-excel /path/to/master_input.xlsx \
  --assess-eu-primary-iron \
  --eu-primary-iron-share 0.10 \
  --eu-primary-iron-start-year 2030 \
  --eu-primary-iron-ramp-years 5 \
  --eu-primary-iron-per-steel 1.1 \
  --eu-primary-iron-horizon-years 15
```

`--eu-primary-iron-share` is a fraction of **EU+EFTA+UK steel demand**,
not a fraction of actual metallic inputs. Set `0.15` for 15%. The default is
`0.10`; the assessment is disabled unless `--assess-eu-primary-iron` is passed.
The scenario conversion from steel to physical iron tonnes is explicit and
adjustable. With a five-year ramp starting in 2030, the target is zero in 2030
and reaches the full configured share in 2035. A zero-year ramp starts at the
full share.

Python callers can set `SimulationConfig.primary_iron_assessment` to a
`PrimaryIronAssessmentConfig`. The CLI saves these settings in the run's
`simulation_config.json`.

Each geospatial investment cycle exports CSV partitions under
`data/primary_iron_assessment/`:

- `capacity_screen_YEAR.csv`: annual demand-equivalent targets, gross EU/ROW
  primary-iron supply from operating and under-construction capacity, H2 capacity,
  and the earliest ordinary candidate commissioning year. Retirements and
  commissioning dates are respected. Missing demand is flagged, not treated as
  a zero requirement. The look-ahead spans at least the ordinary candidate lead
  time and stops at the simulation end year.
- `h2_candidates_YEAR.csv`: existing H2 merit-order diagnostics annotated with
  the primary requirement at commissioning. NPVs are **baseline product-market
  NPVs**, not EU destination/CBAM-aware valuations. The candidate set is the
  existing sampled/filtered merit-order set, not an exhaustive project search.
  This file is omitted when there are no candidate rows.

These are read-only diagnostics: no quota is imposed, no construction is forced,
and no price or investment decision is changed. Gross capacity ignores competing
ROW demand, material compatibility and trade restrictions: a zero gross capacity
gap does not demonstrate deliverability. Positive H2 capacity is not a guarantee
that it is available to EU customers. Reports do not claim to prove a missed
investment. Destination-aware project valuation and network-constrained supply
assessment are subsequent implementation stages.

This feature is separate from `--enable-eu-h2-dri-quota`, which explicitly forces
H2 investment and enforces an H2 delivery floor.

## Carbon-price sensitivity without editing Excel

Append `--carbon-price-target 200` or `--carbon-price-target 600` to any
`run_simulation` command, including arguments passed to `cluster/run_simulation.sbatch`:

```bash
run_simulation --master-excel /path/to/master_input.xlsx --carbon-price-target 200
run_simulation --master-excel /path/to/master_input.xlsx --carbon-price-target 600
```

This replaces existing positive carbon-price trajectories with **60 USD/tCO2 in
2025, rising linearly to the target in 2050, then staying flat**. The anchor years
are independent of simulation duration: a 2025–2040 test uses the same trajectory
as a full 2025–2060 run. Annual prices are also filled through the target year
for forward investment valuation, even when the simulation ends earlier.

The workbook still determines which countries price carbon. Only country/bloc
series with a positive price at some point from the ramp's start year onward
are replaced. Entirely zero, empty and missing schedules remain unchanged;
this does not introduce carbon pricing in previously unpriced countries.
For eligible series, the override replaces the future path including any
initial zero years or later phase-out. Prices before the ramp start are retained.
Positive bloc rows (EU, OECD, etc.) are updated too, so common-price CBAM uses
the same sensitivity as national investment and operating costs. Existing CBAM
membership and activation dates are unchanged. Climate clubs, when used,
subsequently inherit the updated EU trajectory.

Optional controls are `--carbon-price-start` (default 60),
`--carbon-price-start-year` (2025), and `--carbon-price-target-year` (2050).
They take effect when `--carbon-price-target` is supplied. Without a target,
the workbook trajectories apply exactly as before.

The override runs after inputs load for both cached and fresh preparations;
Excel files and shared prepared data are unchanged, so no `--force-refresh`
is needed for this sensitivity. Each run saves the settings under
`carbon_price_path` in `simulation_config.json` and the modified effective
country/bloc schedules in `data/carbon_price_override.csv`.

## Diversified H2-DRI sourcing

Add `--diversify-eu-h2-dri-supply` to an H2-DRI quota run, for example:

```bash
run_simulation --master-excel /path/to/master_input.xlsx \
  --enable-eu-h2-dri-quota \
  --eu-h2-dri-quota-share 0.30 \
  --eu-h2-dri-quota-start-year 2035 \
  --eu-h2-dri-candidate-scope global \
  --diversify-eu-h2-dri-supply
```

The flag is disabled by default and requires `--enable-eu-h2-dri-quota`.
It caps each origin country's annual H2-DRI/HBI deliveries to EU+EFTA+UK EAFs
at **max(5 Mt/year, 25% of actual eligible deliveries)**, summed across all
plants, grades and European destinations. The denominator is physical iron,
not steel-equivalent demand or the requested quota. EU origin countries also
count individually. Production sold elsewhere is unrestricted by this cap.
At a 2.5 Mt/year target one country can supply everything; a 30 Mt/year
portfolio permits at most 7.5 Mt/year from each country.

The plant-agent opportunity selection reserves hydrogen-specific NPV candidates
in every eligible country before global truncation. Capacity procurement credits
existing operating/under-construction supply only up to each country's allowance,
then selects whole new projects to maximise quota coverage and minimise the sum
of `max(0, -project NPV)`. Equal-support portfolios prefer fewer projects and
higher NPVs. This is optimal within the available candidate pool, not a claim of
an exhaustive global site search or a minimum delivered-cost portfolio. NPVs
retain the existing baseline market valuation; they are not EU export-contract
valuations including destination-specific CBAM.

Planning uses the future quota volume and scales both the target and the country
allowance by the existing utilisation/overbuild factor. A plant can be built
larger than its credited EU supply and sell the remainder elsewhere. Existing
asset lifetimes remain binding. If countries/candidates are insufficient,
the capacity plan reports a country-capped shortfall; the annual delivery quota
remains binding and can make the trade problem infeasible.

Annual trade optimisation enforces the cap against **actual deliveries**, including
volumes above the quota. When the quota is at least 20 Mt/year the country cap is
linear. Below that threshold, if source capacity can exceed 5 Mt/year, one binary
variable represents the exact maximum of the absolute and percentage allowances;
HiGHS automatically uses its MIP solver. Gurobi also supports this formulation.

Settings are saved in `simulation_config.json` as
`h2_dri_quota.diversify_supply`. `data/h2_dri_quota/capacity_plan.csv` records
the diversification setting and the quota-based physical country allowance.
The existing `forced_projects.csv` records selected countries and project NPVs;
`remaining_shortfall_t` is country-capped eligible nameplate, whereas
`forced_nameplate_t` records whole plants' actual nameplate capacity.

## EU primary-steel security policy

To activate the production requirement (rather than only its diagnostic):

```bash
run_simulation --master-excel /path/to/master_input.xlsx \
  --enable-eu-primary-steel-policy \
  --eu-primary-steel-share 0.10 \
  --eu-primary-steel-start-year 2030 \
  --eu-primary-steel-iron-origin any
```

The target is primary-derived **steel produced in EU+EFTA+UK**, measured against
total EU+EFTA+UK steel demand. EU-made steel exported to ROW qualifies. Imported
finished steel does not. Only the output attributable to primary iron counts:
the LP divides each primary-iron input by its steelmaking BOM input ratio.
Scrap-derived output is not credited. This uses process-specific yields, not the
diagnostic's `--eu-primary-iron-per-steel` conversion.

- `--eu-primary-steel-share`: adjustable fraction, default `0.10`.
- `--eu-primary-steel-iron-origin any`: imports allowed (default).
- `--eu-primary-steel-iron-origin eu`: iron must originate in EU ore reduction.
  Imported ore is allowed, but processing imported DRI/HBI in EU does not turn it
  into domestic primary iron. Conserved origin tags follow intermediate flows.
- `--eu-primary-steel-start-year`: default `2030`.
- `--eu-primary-steel-ramp-years`: default `0`. As with the diagnostic, a positive
  ramp starts at zero and reaches the target that many years after the start.
- `--eu-primary-steel-shortfall-penalty`: default `5000` USD per missing tonne of
  primary-derived steel. This is a soft constraint: impossible or sufficiently
  expensive compliance can produce a reported shortfall. The penalty is separate
  from the existing unmet-demand and minimum-utilization penalties.
- `--eu-primary-steel-overbuild-margin 0.05`: plan for 105% of the qualifying
  steel target. The trade constraint still uses the requested quota. The
  any-primary planning margin defaults to zero for both origin settings.
- `--eu-quota-overbuild-margin 0.05`: set the same planning margin for either
  quota family. This overrides `--eu-primary-steel-overbuild-margin` and
  `--eu-h2-dri-overbuild-margin`.
- `--flexible-quota-project-sizing`: allow each quota planner to enlarge up to
  one new ironmaking and one new steelmaking project per planning decision.
  An enlargement can cover the remaining capacity gap up to 20% above the
  standard project size (3.0 Mt/year at the default 2.5 Mt/year). Projects are
  revalued at the chosen size. Larger gaps can still require another whole
  project.

The share/start/ramp flags are aliases of the corresponding
`--eu-primary-iron-*` flags, so enabling both assessment and policy uses the same
target schedule. Python callers configure `SimulationConfig.primary_steel_policy`
with `PrimarySteelPolicyConfig`. It is disabled by default.

When the policy is active, primary-iron imports from ROW into the entire
EU+EFTA+UK scope receive the net carbon adjustment
`max(0, embedded_emissions * destination_carbon_price - carbon_already_paid)`.
This covers iron delivered to intermediate processors as well as steelmakers.
Existing adjustments on those arcs are replaced, not stacked; intra-EU iron
flows are exempt. Workbook destination prices (including existing common-bloc
price resolution) still determine the rate. Missing destination prices cause an
error instead of silently exempting imports. A configured zero price legitimately
produces no charge; this policy does not invent a USD 400 carbon price.
Grey iron pays where its embedded-carbon liability exceeds carbon already paid.
The charge enters both the LP objective and downstream material-cost accounting.
Emissions retain the trade model's own-stage plus lagged-upstream convention.

Annual outputs under `data/primary_steel_policy/`:

- `compliance_YEAR.csv`: solved LP target, credited steel, shortfall, iron imports,
  and realized carbon adjustment. This is explicitly before disaggregation.
- `final_compliance_YEAR.csv`: independent audit of final allocations, including
  origin tracing in EU-only mode. This exposes any additional shortfall caused by
  disaggregation rather than certifying compliance from the clustered LP alone.

Both `--eu-primary-steel-iron-origin any` and `eu` plan capacity
one construction period ahead. Before commercial plant decisions, the policy protects
eligible ironmaking and compatible EU steelmaking needed during that interval.
With `any`, existing iron suppliers and new iron projects worldwide participate;
with `eu`, iron suppliers must be in Europe (or explicitly joined sourcing partners).
Foreign steelmaking never counts toward the European production floor.
Protection does not extend recorded retirement dates. When future capacity is
insufficient, the planner reserves candidates in the eligible countries for every allowed
technology, values them for immediate construction using ordinary country carbon
prices and reductant optimization, and procures a compatible set of whole plants.
Projects may have negative commercial NPVs: this represents an explicit security
policy, not a prediction of unsubsidized private investment. The reported negative
NPV is indicative support required, not a transfer booked to company balances.

Policy procurement bypasses commercial profitability, consideration delays and
annual commercial build-volume limits. Construction lead times, technology
availability and shared CO2 storage headroom remain binding. The planning network
uses steelmaking BOM yields, feedstock maximum shares, source and consumer
capacities, and hot-metal distance restrictions. It forecasts the target-year
reductant using the ordinary annual cost rule and applies the target-year
regional biomass, CO2-storage and other secondary-feedstock limits to both
existing and new production. These are shared budgets across plants, with BOM
requirements in tonnes per tonne of output. A biomass-dependent blast furnace
with zero biomass supply cannot provide coverage or displace usable DRI in the
retention plan. The planner does not change the input availability or force a
different reductant to hide a shortage.

It is a capacity screen; annual trade dispatch still resolves ore, energy prices,
detailed transport and actual
compliance. Unavoidable capacity or dispatch shortfalls remain explicitly
reported, including shortages arising too late for construction to finish.

Additional outputs in both sourcing modes:

- `retained_capacity_YEAR.csv`: assets protected from commercial closure or
  switching, with target years and unchanged retirement dates. `reductant` is the
  projected target-year route; `current_reductant` records the route observed
  when planning.
- `capacity_plan_YEAR.csv`: future trade requirement, buffered planning target,
  coverage before and after procurement, remaining planning shortfall and
  indicative support.
- `capacity_projects_YEAR.csv`: selected technology, reductant, location,
  commissioning year, final nameplate capacity, baseline NPV and indicative
  support for each new project.

The adjustable share remains `--eu-primary-steel-share` (default `0.10`). No new
flag is needed for capacity planning. For a 25% floor use
`--eu-primary-steel-share 0.25`. Global-origin (`any`) projects use the same explicit
policy procurement as EU-origin projects; this is not an endogenous export-price
or subsidy forecast. Imported iron remains subject to the existing net carbon
adjustment in annual dispatch. Neither mode mandates hydrogen.

## Climate clubs

Climate clubs apply run-local overrides **after prepared master inputs load** and
before plant costs, hydrogen cost caps and investment decisions are initialized.
They work with cached preparation and leave the workbook and shared JSON caches
unchanged. Without a climate-club option, baseline behaviour is unchanged.

Every club includes Europe, defined here as **EU27 + EFTA + UK**. Membership is a
separate attribute; partners do not become EU members for unrelated model rules.

| `--climate-club` preset | Additional countries |
|---|---|
| `europe` | None (European carbon-policy harmonisation only) |
| `china` | China |
| `india` | India |
| `australia` | Australia |
| `canada` | Canada |
| `resource-partners` | Australia, Canada |
| `southern-partners` | Brazil, Chile, South Africa |
| `balanced` | Australia, Canada, Japan, South Korea |

Repeat `--climate-club` to combine presets. Alternatively, or additionally, use
`--climate-club-members AUS CAN ...` with ISO-3 codes. Unknown country codes fail
when the prepared country mappings are loaded.

All members adopt the **EU carbon-price trajectory from the master inputs** for
all simulation years. EU/EFTA border mechanisms are replaced by a common club
CBAM using the workbook's EU start/end dates. Imports into any member are covered,
trade within the club is exempt, and foreign carbon payments receive the model's
existing credit. Unrelated border mechanisms and ordinary tariffs are retained.
The model requires a non-zero EU carbon trajectory and an EU CBAM input row.

### Sourcing eligibility

By default, partners do **not** join the European primary-iron origin requirement.
To make ore reduced in partner countries eligible, combine:

```bash
run_simulation \
  --climate-club resource-partners \
  --climate-club-join-sourcing \
  --enable-eu-primary-steel-policy \
  --eu-primary-steel-share 0.10 \
  --eu-primary-steel-start-year 2030 \
  --eu-primary-steel-iron-origin eu
```

Use `0.20` for a 20% requirement. The target remains based on **European steel
demand**, and only steel production **in Europe** qualifies. Partners' primary
iron can supply that steel; their finished steel does not qualify. Origin is
tracked from ore reduction, preventing re-export/briquetting from relabelling
nonmember iron. The investment planner can retain/procure eligible partner iron
plants, while eligible steelmaking capacity remains European. As with the existing
European policy, procurement can construct negative-NPV projects and reports its
indicative support. No new financing subsidy is created by sourcing membership.
This is a primary-steel requirement, not a low-emissions technology requirement.

`--no-climate-club-join-sourcing` explicitly keeps Europe-only origins (the default).
The positive flag requires an enabled primary-steel policy and `iron-origin eu`;
with `iron-origin any`, all iron origins already qualify.

### Investment parameters

`--climate-club-investment-parameters individual` is the default: every country
keeps the workbook's financing rates and subsidies.

To replace **partners'** financing and subsidy assumptions with those of a
European reference country:

```bash
run_simulation \
  --climate-club balanced \
  --climate-club-investment-parameters same \
  --climate-club-investment-reference DEU
```

The default reference is **Germany (`DEU`)**; another EU/EFTA/UK ISO-3 code can be
specified. European countries themselves keep their individual investment inputs.
The override copies per-technology cost of debt, cost of equity and recorded WACC,
plus the reference country's **national** CAPEX, OPEX, debt and energy subsidy
schedules. Partners' original national and subnational subsidy schedules are
replaced, avoiding stacking; reference-country subnational subsidies are not
copied. An empty national reference scheme therefore removes partner subsidies.
Reference financing data must cover the partner's technologies.

Resource availability, ore, transport, ordinary operating costs and unsubsidised
energy prices remain country-specific. In particular, this flag does **not**
recalculate externally prepared renewable electricity/hydrogen price datasets
from the copied WACC; it changes financing inputs used in modelled investments.
It adds no purchasing premium or additional demand policy.

The chosen options are saved in `simulation_config.json`. Once inputs load,
`climate_club_overrides.json` records resolved membership, sourcing eligibility,
before/after carbon and financing inputs, and effective subsidy schedules.
Python callers can supply `ClimateClubConfig` through `SimulationConfig.climate_club`.
