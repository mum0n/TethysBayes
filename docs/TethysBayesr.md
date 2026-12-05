---
title: "TethysBayes Command-Line Interface Runner (`TethysBayesr.jl`): Operating Guide and Technical Manual"
format: html
---

# TethysBayes Command-Line Interface Runner (`TethysBayesr.jl`)

## Overview

The `TethysBayesr.jl` command-line utility provides a declarative, scriptable interface to the `@tbm` Bayesian Spatio-Temporal Modeling framework. It reads a TOML configuration file, resolves environment dependencies, executes data preprocessing, compiles dynamic Turing probabilistic models, runs MCMC sampling, and persists outputs as **JLD2** model snapshots and **Parquet** result tables in the Tethys lakehouse.

```
                      ┌─────────────────────────────────┐
                      │    Configuration File (.toml)   │
                      │  - [environment], [data]        │
                      │  - [preprocessing], [model]     │
                      │  - [sampling], [output]         │
                      └────────────────┬────────────────┘
                                       │
                                       ▼
                      ┌─────────────────────────────────┐
                      │      scripts/TethysBayesr.jl    │
                      │   - Dynamic package loading     │
                      │   - Data preprocessing          │
                      │   - Model compilation & MCMC    │
                      │   - Analytical summary metrics  │
                      └────────┬───────────────┬────────┘
                               │               │
                               ▼               ▼
                      ┌────────────────┐ ┌──────────────────┐
                      │   Model State  │ │ Tethys lakehouse │
                      │  JLD2 snapshot │ │ Parquet tables   │
                      └────────────────┘ └──────────────────┘
```

---

## Command-Line Invocation and Options

### General Syntax

```bash
julia --project=. scripts/TethysBayesr.jl <config.toml> [options]
```

or using the `--config` option:

```bash
julia --project=. scripts/TethysBayesr.jl --config=<path_to_config.toml> [options]
```

### CLI Flags and Options

Command-line options override settings declared in the TOML configuration file:

| Option | Short Flag | Description | Default / Fallback |
| :--- | :--- | :--- | :--- |
| `--config=<path>` | `-c=<path>` | Path to the TOML configuration file | First positional argument |
| `--output=<path>` | `-o=<path>` | Destination output file or directory | `[output].path` in TOML |
| `--format=<fmt>` | `-f=<fmt>` | Output format: `jld2`, `lakehouse`, or `both` | `[output].format` in TOML |
| `--samples=<N>` | `-s=<N>` | Number of posterior MCMC iterations | `[sampling].n_samples` (100) |
| `--warmup=<N>` | `-w=<N>` | Number of warmup / adaptation steps | `[sampling].n_warmup` (50) |
| `--sampler=<name>`| — | Sampling algorithm: `optimal`, `nuts`, `gibbs`, `mh`, `hmc` | `[sampling].sampler` (`optimal`) |
| `--no-sample` | — | Compiles and validates model without running MCMC | False |
| `--dry-run` | — | Validates TOML, data, and formula syntax and exits | False |
| `--verbose` | `-v` | Enables detailed logging of compilation & execution | `[model].verbose` (False) |
| `--help` | `-h` | Prints formatted help guide with options and examples | — |

---

## TOML Configuration Specification

A `TethysBayesr` configuration file is organized into seven declarative tables:

### `[metadata]`
Records provenance and documentation stored in the output files:

```toml
[metadata]
name = "scotian_shelf_rff"
description = "Continuous spatial bathymetry model using Random Fourier Features"
project = "Scotian Shelf Ecosystem Mapping"
author = "Jae S. Choi"
```

### `[environment]`
Defines run-specific Julia libraries required for the workflow. These packages are dynamically imported into `Main` before data loading or preprocessing begins:

```toml
[environment]
# Julia package names to load into the execution runtime
packages = ["RData", "DataFrames", "SpatialData"]
```

### `[data]`
Specifies the input dataset source, format, and optional spatial geometry dependencies:

```toml
[data]
# Relative or absolute path to .rda/.rdata, .jld2, .csv, or a lakehouse collection directory
path = "data/scotian_shelf_bathymetry_subset.rda"

# Object key for .rda / .jld2 inputs; `table` selects a lakehouse table
key = "bathy"
# table = "bathymetry"

# Format indicator: "auto", "rda", "jld2", "csv", or "lakehouse"
format = "auto"

# Optional path to spatial areal units container (.jld2) for CAR/BYM2/SPDE models
# au_path = "data/scotian_shelf_areal_units.jld2"
```

### `[preprocessing]`
Configures data transformation prior to model compilation and sampling. Multiple preprocessing strategies can be combined and are executed in sequence:

```toml
[preprocessing]
# Run-specific packages needed for data transformation
packages = ["Statistics"]

# External Julia script: executes with `df_input` in Main and captures `df_output`
# script = "scripts/preprocess_bathymetry.jl"

# Function already defined in Main applied to the DataFrame
# transform = "clean_survey_observations"

# Inline Julia expression or block transforming `df`
code = "filter(:z => z -> !isnan(z) && z > -1500.0, df)"
```

#### Preprocessing Execution Sequence
- If `script` is specified, `df` is assigned to `Main.df_input`, the script is evaluated via `Base.include(Main, script_file)`, and the result is read from `Main.df_output` (or `Main.df_input`).
- If `transform` is specified, the named function is retrieved from `Main` and called via `Base.invokelatest(func, df)`.
- If `code` is specified, `df` is assigned to `Main.df`, and the code string is evaluated. If it evaluates to a `DataFrame`, the returned table replaces `df`.

### `[model]`
Defines the symbolic model formula and compilation options:

```toml
[model]
# Model formula using @tbm syntax
formula = "likelihood(z, family = gaussian) ~ intercept() + random(plat, plon, model = rff, n_features = 30)"

# Computational flags
verbose = false
use_gpu = false
prior_scheme = "pcpriors"  # Options: "pcpriors", "default", "informative"
```

### `[sampling]`
Configures posterior simulation and MCMC convergence parameters:

```toml
[sampling]
# Enable or disable MCMC sampling
sample = true

# Sampler strategy: "optimal" (auto-calibrated / promoted), "nuts", "gibbs", "mh", "hmc"
sampler = "optimal"

# Sampling dimensions
n_samples = 100       # Number of retained posterior draws
n_warmup = 50         # Adaptation / warmup iterations
n_chains = 1          # Number of independent chains
target_accept = 0.8   # NUTS target acceptance rate
progress = true       # Display terminal progress bar
```

### `[output]`
Controls persistence destinations, file formats, and storage compression:

```toml
[output]
# Destination JLD2 file or lakehouse collection directory
path = "output/scotian_shelf_rff"

# Format: "jld2", "lakehouse", or "both"
format = "lakehouse"

# Enable Zstd / native compression
compress = true

# Optional prefix for lakehouse result table names
table_prefix = "rff_"
```

---

## Examples

### Bathymetry Modeling with Lakehouse Export

**Configuration File (`scripts/tbmr_bathymetry_rff_example_lakehouse.toml`)**:
```toml
[metadata]
name = "scotian_shelf_rff_lakehouse"
description = "Random Fourier Features (RFF) bathymetry model with Parquet lakehouse output"
project = "Scotian Shelf Ecosystem Mapping"
author = "Jae S. Choi"

[environment]
packages = ["RData"]

[data]
path = "data/scotian_shelf_bathymetry_subset.rda"
key = "bathy"
format = "rda"

[preprocessing]
code = "filter(:z => z -> !isnan(z) && z > -1500.0, df)"

[model]
formula = "likelihood(z, family = gaussian) ~ intercept() + random(plat, plon, model = rff, n_features = 30)"
verbose = false
use_gpu = false
prior_scheme = "pcpriors"

[sampling]
sample = true
sampler = "optimal"
n_samples = 100
n_warmup = 50
n_chains = 1
target_accept = 0.8
progress = true

[output]
path = "output/scotian_shelf_rff"
format = "lakehouse"
compress = true
table_prefix = "rff_"
```

**Execution**:
```bash
julia --project=. scripts/TethysBayesr.jl scripts/tbmr_bathymetry_rff_example_lakehouse.toml
```

**Output Inspection**:
The resulting lakehouse collection contains named Parquet tables that can be loaded as DataFrames:
- `rff_model_metadata`: Model formula, sampler details, and runtime metadata.
- `rff_metrics`: Model evaluation metrics (RMSE, Pearson $r$, WAIC, $\hat{R}$, ESS).
- `rff_parameter_stats`: Posterior mean, standard deviations, and credible intervals ($q_{0.025}, q_{0.5}, q_{0.975}$).
- `rff_predictions`: Denoised latent surfaces ($\mu$), linear predictor ($\eta$), and observation-level intervals.

### Model Validation (`--no-sample` / `--dry-run`)

To verify configuration syntax, data accessibility, and model compilation without running MCMC sampling:

```bash
# Validates configuration, loads data, and instantiates model without MCMC
julia --project=. scripts/TethysBayesr.jl scripts/config_bathymetry_rff.toml --no-sample

# Dry-run check
julia --project=. scripts/TethysBayesr.jl scripts/config_bathymetry_rff.toml --dry-run
```

### Overriding Sampling Dimensions via CLI

Run sampling with 1,000 iterations and 500 warmup steps, overriding the TOML defaults:

```bash
julia --project=. scripts/TethysBayesr.jl scripts/config_bathymetry_rff.toml -s=1000 -w=500 --sampler=nuts
```

### Exporting JLD2 and Lakehouse Results

Save both the model state snapshot for warm restarts and the Parquet result tables:

```bash
julia --project=. scripts/TethysBayesr.jl scripts/config_bathymetry_rff.toml --format=both -o=output/scotian_shelf_bundle
```

This creates:
- `model.jld2`: model state snapshot stored in the lakehouse collection.
- Named `.parquet` files: model summaries and results in the same collection.

---

## Operational Notes

- **Missing Packages**:
  If an environment or preprocessing package is not installed, `TethysBayesr.jl` raises an error indicating the required `Pkg.add("<PackageName>")` call.
- **World-Age Handling in Dynamic Scripts**:
  The `TethysBayesr.jl` runner uses `Base.invokelatest` across model instantiation and sampling boundaries so dynamically compiled models and transformation functions execute in the current world age.
- **Memory Management on Large Datasets**:
  For point datasets with $N > 10^5$, continuous spatial approximations such as Random Fourier Features (`model = rff`) or NNGP (`model = nngp`) avoid the $\mathcal{O}(N^3)$ memory and compute scaling of dense covariance Gaussian Processes.
- **Lakehouse Collection Paths**:
  Specify a collection directory (rather than a single database filename) for `lakehouse` output. Relative paths are resolved within the `TethysBayes` lakehouse namespace; absolute paths select an explicit collection directory.
