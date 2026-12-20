# TethysBayes: Bayesian Spatiotemporal Models in Julia

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Julia 1.10+](https://img.shields.io/badge/Julia-1.10+-blue.svg)](https://julialang.org)
[![Turing.jl](https://img.shields.io/badge/Powered%20By-Turing.jl-purple.svg)](https://turinglang.org)

The **`TethysBayes`** framework provides a composable, formula-driven probabilistic programming interface for hierarchical Bayesian spatiotemporal modeling in Julia. Built on top of **Turing.jl** and the Julia scientific computing ecosystem, `TethysBayes` separates observation likelihood specifications from latent process dynamics. This separation permits assembling spatial, temporal, non-linear, and mechanistic differential components into a unified, differentiable probabilistic model.

Modeled on formula interfaces such as R's `brms` and `INLA` and drawing on design principles from `BUGS`, `JAGS`, and `Stan`, the framework provides code generation, automatic differentiation (`ForwardDiff`, `ReverseDiff`, `Enzyme`), adaptive composite block-sampling, posterior reconstruction, spatial tessellation, DataFrame-based lakehouse analytics, and diagnostic visualization. It represents a continuation of the `aegis`-based modeling workflow implemented in R (<https://github.com/jae0/aegis>, <https://github.com/jae0/carstm>, and <https://github.com/jae0/bio.snowcrab>), adapted to Julia's type system and automatic differentiation infrastructure to support reproducible ecological and epidemiological inference.

Gemini AI was used during package development to assist with code structuring, unit test coverage, visualization routines, and documentation consistency.

## Model Specification

The `@tbm` macro requires specifying the conditional observation likelihood and the additive latent processes on the linear predictor scale. From this specification, `TethysBayes` constructs the parameter registry, precision matrices, and dynamic `Turing.jl` model, which can be modified with custom components or estimated via Markov chain Monte Carlo (NUTS, HMC, composite Gibbs) or variational and point-estimation methods.

```julia
m = @tbm(
    likelihood(y, family=poisson) ~
        intercept() +
        fixed(elevation) +
        random(s_idx, model=bym2, W=W) +
        random(year_idx, model=ar1),
    data = st_data
)
```

---

## Core Capabilities

- **Formula DSL (`@tbm`)**:
  Declarative formula syntax separating observation likelihoods (`likelihood(y, family=...)`) on the left-hand side from latent processes (`intercept() + fixed() + random()`) on the right-hand side.
- **Latent Component Library**:
  - **Discrete Spatial GMRFs**: `BYM2` (Besag-York-Mollié with Riebler spectral scaling), `ICAR`, `Besag`, `Leroux`, `MCAR` (Multivariate Conditional Autoregressive), `SAR` (Simultaneous Autoregressive), `LocalAdaptive` (cluster-specific regime shifts), and `BCGN`.
  - **Continuous Geostatistics**: `NNGP` (Nearest Neighbor Gaussian Process scaling to $N > 10^5$), exact Gaussian Processes (`GP`), `SparseGP` (FITC pseudo-inputs), `RFF` (Random Fourier Features), and `SPDE` (triangulated mesh Matérn fields).
  - **Temporal and Seasonal**: `AR1`, `AR2`, `RW1` (stochastic level), `RW2` (stochastic curvature), `Harmonic` / `Cyclic` (Fourier seasonality), and `TAR` (Threshold Autoregressive).
  - **Nonparametric Smooths**: Penalized B-splines (`PSpline`), `BSpline`, Thin Plate Regression Splines (`TPS`), and `AdaptiveSmooth`.
  - **Mechanistic and Movement Dynamics**: Advection-Diffusion-Reaction (`movement()`), state-space dynamical systems (`dynamics()`), Bayesian factor analysis (`eigen()`), and ODE/SciML integration (`sciml()`).
- **Component Algebra and Compositional Operators**:
  - **Kronecker Interaction (`⊗`)**: Models non-separable space-time interactions (Knorr-Held Types I–IV, $Q_{st} = Q_t \otimes Q_s$).
  - **Pipe Operator (`|>`)**: Constructs Spatially-Varying Coefficients (SVC) and spatially-varying temporal curves (e.g., `covariate |> random(s_idx, model=icar)`).
  - **Composition (`∘`)**: Links intensity fields to point processes (e.g., Log-Gaussian Cox Processes `LGCP`).
- **Spatial Partitioning Subsystem** (provided by the [`Tethys`](../Tethys) partitioning subsystem, re-exported here):
  - Automated spatial discretization algorithms: `:hexagonal` (honeycomb packing), `:cvt` (Lloyd's centroidal relaxation), `:kvt` (K-means density balancing), `:qvt`, `:bvt`, `:hvt`, `:avt`, `:lattice` (regular raster), and spring-layout coordinate inference.
  - Polygon sizing and topological controls: `target_units`, `exact_units`, `target_area`, `min_area`, `merge_small_polygons`, `prune_empty`, and KD-tree island bridging (`ensure_connected!`) to enforce graph connectivity for GMRF identifiability.
  - Joint space-time synchronization: `assign_spatiotemporal_units` ($st = (t-1)S + s$).
- **Likelihoods and Observation Models**:
  - Supported distribution families: `:gaussian`, `:poisson`, `:negbin`, `:bernoulli`, `:binomial`, `:beta`, `:gamma`, `:lognormal`, `:student_t`, `:exponential`, `:inverse_gaussian`, `:half_normal`, `:half_student_t`, `:laplace`, `:pareto`, `:ordinal`, `:categorical`, `:multinomial`, `:dirichlet_multinomial`, `:dirichlet`, `:mvnormal` (alias `:multivariate_normal`), and `:inverse_wishart`.
  - Observation modifiers: `log_offsets` (rate modeling), `weights`, `trials`, `zero_inflated`, `hurdle`, `volatility`, `censor_lower`, and `censor_upper`.
- **Adaptive Sampler Construction (`get_optimal_sampler`)**:
  Introspects parameter supports and constructs composite Gibbs samplers assigning `PG` to discrete variables, `ESS` to Gaussian latent vectors, `Slice` to bounded parameters, and dimensionally pre-conditioned `NUTS` to continuous differentiable blocks.
- **Model Persistence and Lakehouse Results (`src/input_output.jl`)**:
  - **JLD2** stores callable Turing models (`m`), configurations, data, and MCMC chains (`chn`).
  - **Tethys lakehouse** stores normalized metrics, parameter summaries, predictions, WKT spatial geometries, diagnostic plot data, and posterior samples as named Parquet tables. Tables load as DataFrames for downstream analysis, Bayesian model averaging, sequential prior extraction, and CSV/GeoJSON export.
- **Diagnostics, Post-Processing, and Visualization (`src/plotting.jl`)**:
  Extraction of posterior credible intervals, predictive error metrics (RMSE, $R^2$, DIC, WAIC), spatial choropleth maps (`choropleth`), spatial adjacency graphs (`spatial_graph_plot`), movement paths (`render_paths!`), and timeseries ribbons (`timeseries_ci`).
- **Spatial Block Cross-Validation (`TethysBayes_cv_orchestrator`)**:
  Evaluates out-of-sample generalization using `:spatial_block`, `:temporal_block`, `:lolo` (leave-one-location-out), and `:temporal_forward_chain` to control for spatial and temporal autocorrelation leakage.
- **Modular Bayesian DAG Pipeline and Cross-Mesh Resharding (`src/pipeline.jl`)**:
  - Declarative workflow orchestrator (`TethysBayes_pipeline`) executing sequential multi-tier cut-posterior models.
  - Linear geometric transfer operators ($P \in \mathbb{R}^{N_{\text{dest}} \times N_{\text{src}}}$) mapping spatial latent fields across mismatched irregular polygonal tessellations via `:area_weighted`, `:gaussian_kernel`, and `:inverse_distance` weighting (`compute_network_transfer_matrix`).
  - Full Monte Carlo sample matrix transformation ($U_{\text{dest}} = P U_{\text{src}}$) preserving non-Gaussian posterior distributions (`reshard_spatial_field`, `summarize_sample_matrix`).
  - Master mesh harmonization across tiers with Tethys lakehouse persistence.
- **Continuous Surface Derivatives and Differential Geometry (`src/derivatives.jl`)**:
  - Analytical gradients ($\nabla z$), geomorphometric slopes ($\|\nabla z\|$, $\arctan\|\nabla z\|$), compass aspects, Hessians ($z_{xx}, z_{yy}, z_{xy}$), Laplacians ($\nabla^2 z$), profile/planform curvatures ($k_{\text{prof}}, k_{\text{plan}}$), and circular Bessel Bathymetric Position Indices ($\text{BPI}_r$) across `RFF`, `SpectralGP`, `WaveletGP`, `SPDE`, `PSpline`, and `TPS` (`TethysBayes_surface_derivatives`).
- **Errors-in-Variables (EIV) Covariate Priors (`src/model.jl`)**:
  - Propagates upstream posterior uncertainty into downstream linear predictors as latent Gaussian measurement error: $x_i \sim \mathcal{N}(\mu_{x, i}, \sigma^2_{x, i})$ via `fixed(cov, error_sd=:cov_sd)` or `eiv(cov, cov_sd)`.

---

## Installation and Setup

`TethysBayes` is structured as a Julia project environment. Clone the repository and initialize the environment:

```bash
git clone https://github.com/mum0n/TethysBayes.git
TethysBayes_location = "path/to/TethysBayes"
```

Start Julia within the repository:

```julia
# Working directory containing data and project configuration
myworkdir = pwd()

mkpath(myworkdir)
cd(myworkdir)

using Pkg
Pkg.activate(myworkdir)
Pkg.instantiate()

# Load module directly into the current session
TethysBayes_location = pwd()
include(joinpath(TethysBayes_location, "src", "TethysBayes.jl"))
using .TethysBayes

# Alternatively, install and import as a registered package:
# Pkg.add(url="https://github.com/mum0n/TethysBayes.git")
# using TethysBayes

# Or load in development mode:
cd(TethysBayes_location)
] dev .
using TethysBayes
```

## Examples

### Spatial Disease Mapping (Scottish Lip Cancer Data)

Fit a hierarchical BYM2 spatial model with an AR1 temporal trend, extract diagnostics, and persist a JLD2 and Parquet lakehouse bundle:

```julia
Random.seed!(42)

# Load benchmark dataset (56 Scottish districts across time)
data_scot = TethysBayes_data()
df = data_scot.data
W = data_scot.au.W

# Specify hierarchical spatiotemporal model
m = @tbm(
    likelihood(y, family=poisson, log_offsets=log_offsets) ~
        intercept() +
        fixed(cov1) +
        random(s_idx, model=bym2, W=W) +
        random(year, model=ar1),
    df
)

# Sample from posterior with NUTS
chn = sample(m, NUTS(), 30; progress=false)

# Extract diagnostics and parameter summaries
res = model_results_comprehensive(m, chn)
println("Model WAIC: ", res.metrics.waic)
display(res.parameters)

# Generate, display, and export diagnostic plots
plots_res = TethysBayes_plots(res; au=data_scot.au, save_dir="output/plots")
display(plots_res.plots[:spatial])

# Persist unified bundle to the Tethys lakehouse and JLD2
save_TethysBayes_bundle("output/scot_lip_model", m, chn, res; au=data_scot.au)
bn_bundle = load_TethysBayes_bundle("output/scot_lip_model")
keys(bn_bundle)

# Extract prior and posterior draws from the saved bundle
prior_posterior = extract_prior_posterior(bn_bundle)
display(prior_posterior[:prior, :parameters, 1:1000])
```

---

### Continuous Point Data Partitioning with Hexagonal Binning

Discretize continuous point coordinates into regular hexagons, construct the neighborhood topology, and fit a spatiotemporal model:

```julia
rng = MersenneTwister(42)
N = 400

# Continuous point observations
df = DataFrame(
    lon = rand(rng, N) .* 100.0,
    lat = rand(rng, N) .* 50.0,
    year = rand(rng, 2020:2024, N),
    elevation = randn(rng, N),
    y = rand(rng, 0:20, N)
)

# Partition space into hexagons across 5 years
st_data = assign_spatiotemporal_units(df;
    space_x = :lon,
    space_y = :lat,
    time_var = :year,
    area_method = :hexagonal,
    target_units = 16,
    radius = 10.0,
    exact_units = true
)

spatial_graph_plot(au=st_data.au_spatial, title="Spatial Units")

df.s_idx = st_data.s_idx
df.year_idx = st_data.t_idx

# Fit spatiotemporal model with BYM2 + AR1
m = @tbm(
    likelihood(y, family=poisson) ~
        intercept() +
        fixed(elevation) +
        random(s_idx, model=bym2) +
        random(year_idx, model=ar1),
    df,
    W = st_data.W_spatial,
    verbose = false
)

# Process results and generate plots
chn = sample(m, NUTS(), 300; progress=false)
res = model_results_comprehensive(m, chn)
plots_res = TethysBayes_plots(res; data=df, au=st_data.au_spatial)

p_map = plots_res.plots[:spatial]
p_ppc = plots_res.plots[:posterior_predictive_check]
plot(p_map, p_ppc, layout=(1, 2), size=(1000, 450))
```

---

### Multivariate Hierarchical Spatiotemporal Model

```julia
data_scot = TethysBayes_data()
df = data_scot.data
W = data_scot.au.W

m = @tbm(
    # Multivariate joint likelihood across two outcomes and distribution families
    likelihood((y, y_rate),
               family = (poisson, gaussian),
               # Optional offsets per outcome: log_offsets=(offset1, offset2)
    ) ~
        intercept() +
        fixed(cov1) +
        # Shared spatial random effect across both outcomes
        random(s_idx, model=bym2, W = W, key = :shared_spatial) +
        # Outcome-specific temporal effect
        random(t_idx, model=ar1, key = :temporal_by_outcome),
    df;
    model_arch = "multivariate",
    verbose = true
)
```

---

### Lakehouse Tables, Prior Extraction, and Chain Extension

Load a Parquet table as a DataFrame, derive informative priors, and extend MCMC sampling:

```julia
using TethysBayes

# Load a saved result table and filter it with DataFrames
df_spatial = load_TethysBayes_table("output/scot_lip_model", "plot_data_latent_field_spatial")
df_high_risk = sort(
    select(filter(row -> row.latent_field_mean > 1.0, df_spatial),
        :unit_id, :latent_field_mean, :latent_field_lower, :latent_field_upper),
    :latent_field_mean; rev=true
)
display(df_high_risk)

# Extract posterior parameters as informative priors for a subsequent model
priors = extract_posterior_priors("output/scot_lip_model")

# Load model state and extend MCMC chain with 500 additional samples
bundle = load_TethysBayes_bundle("output/scot_lip_model")
chn_extended = extend_sampling(bundle.model, bundle.chain, 500; progress=false)
```

---

### Modular Hierarchical DAG Pipeline and Surface Derivatives

Execute a multi-tier ecological workflow with analytical surface derivatives, cross-mesh resharding, Errors-in-Variables priors, and Tethys lakehouse persistence, following the hierarchical structure of the `aegis` workflow:

```julia
using TethysBayes, DataFrames, Turing

# Declarative multi-tier pipeline execution
pipe_result = TethysBayes_pipeline(
    :depth => (
        formula = "likelihood(depth) ~ intercept() + random(s_x, s_y, model=rff, n_features=25)",
        data = df_bathy,
        derivatives = [:slope, :curvature, :bpi],
        radii = [10.0, 25.0]
    ),
    :substrate => (
        formula = "likelihood(grain) ~ intercept() + fixed(depth_mu, error_sd=:depth_sd) + random(s_idx, model=bym2)",
        data = df_sub,
        au = au_sub
    ),
    :biology => (
        formula = "likelihood(biomass, family=gamma) ~ intercept() + fixed(grain_mu, error_sd=:grain_sd) + random(s_idx, model=bym2)",
        data = df_bio,
        au = au_master
    );
    master_au = au_master,
    lakehouse_path = "project_db/ecosystem_pipeline",
    geojson_path = "project_gis/master_habitat.geojson"
)

# Load the harmonized summary table from the lakehouse
df_master = first(load_TethysBayes_table("project_db/ecosystem_pipeline", "master_harmonized_summary"), 10)
display(df_master)
```

---

## Documentation

Technical documentation and methodological guides are located in the `docs/` directory:

- [**Integrated Hierarchical Workflows and ADR Telemetry** (`docs/hierarchical_workflow/hierarchical_workflow.md`)](docs/hierarchical_workflow/hierarchical_workflow.md):
  Directed Acyclic Graphs (DAGs), multi-scale cross-mesh resharding, Monte Carlo matrix transformations, Errors-in-Variables (EIV) priors, Habitat Suitability Index (HSI) estimation, analytical surface derivatives, Advection-Diffusion-Reaction (ADR) population dynamics, Lagrangian telemetry, lakehouse Parquet analytics, tempered power posteriors (fractional feedback $\lambda$), empirical spatial covariance in EIV, basis-polygon quadrature resharding, soft-sigmoid physiological HSI, and coupled oceanographic-active advection.
- [**Architectural and Methodological Overview** (`docs/TethysBayes.md`)](docs/TethysBayes.md):
  Design principles, formula syntax, component algebra, prior systems, and inference engines.
- [**Technical API Reference** (`docs/TethysBayes_api.md`)](docs/TethysBayes_api.md):
  Reference for the `ComponentModel` lifecycle, `ParamRegistry`, likelihood distributions, plotting functions, and AST parser.
- [**Spatial and Spatiotemporal Partitioning Guide** (`docs/TethysBayes_spatial_partitioning.md`)](docs/TethysBayes_spatial_partitioning.md):
  Mathematical formulations, Lloyd's relaxation, hexagonal geometry, MAUP mitigation, island bridging, cross-mesh transfer operators, and BYM2 spectral scaling. The partitioning engine resides in [`Tethys`](../Tethys) and is documented there as `docs/spatial_partitioning.md`.
- [**Input / Output and Persistence Guide** (`docs/TethysBayes_input_output.md`)](docs/TethysBayes_input_output.md):
  JLD2 model serialization, Parquet result tables in the Tethys lakehouse, sample extension, DataFrame-based analytics, and GIS export.
- [**Custom Components and Spatial SEIR Modeling Guide** (`docs/TethysBayes_custom.md`)](docs/TethysBayes_custom.md):
  Mechanistic process modeling, Turing code injection with `custom()`, `ComponentModel` implementation, and spatial SEIR disease dynamics. Modular extensions and composite architectures are implemented in `src/composed/`.

---

## Citation and References

Key methodological references underlying `TethysBayes` include:

- **Besag, J.** (1974). Spatial interaction and the statistical analysis of lattice systems. *Journal of the Royal Statistical Society: Series B*, 36(2), 192–225.
- **Hooten, M. B., & Hefley, T. J.** (2019). *Bringing Bayesian Models to Life*. CRC Press.
- **Knorr-Held, L.** (2000). Bayesian modelling of inseparable space-time variation in disease risk. *Statistical Methods in Medical Research*, 9(3), 205–220.
- **Riebler, A., Sørbye, S. H., Simpson, D., & Rue, H.** (2016). An intuitive Bayesian spatial model for disease mapping that accounts for scaling. *Statistical Methods in Medical Research*, 25(4), 1145–1165.
- **Ge, H., Xu, K., & Ghahramani, Z.** (2018). Turing: A language for flexible probabilistic programming. *International Conference on Artificial Intelligence and Statistics (AISTATS)*.

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
