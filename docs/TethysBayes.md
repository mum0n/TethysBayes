---
title: "The TethysBayes Framework: Architectural and Methodological Overview"
format: html
---

# The TethysBayes Framework: Architectural and Methodological Overview

## Introduction

The **Bayesian Spatio-Temporal Modeling (`TethysBayes`)** framework provides a composable, formula-driven probabilistic programming interface for hierarchical, spatial, temporal, and spatiotemporal models in Julia. Built on top of [Turing.jl](https://github.com/TuringLang/Turing.jl) and the Julia scientific computing ecosystem, `TethysBayes` links declarative formula specifications (comparable to R's `brms` and `INLA`) with general-purpose probabilistic programming and automatic differentiation.

### Architectural Principles

- **Decoupled Observation and Latent Processes**:
  The observation likelihood model (left-hand side) is separated from the latent spatiotemporal field specifications (right-hand side), permitting modular combinations of likelihood distributions and latent processes.
- **Algebra of Model Components**:
  Model formulas support algebraic operators (`+`, `⊗`, `|>`, `∘`) to compose Kronecker space-time interactions, spatially-varying coefficients, and multi-fidelity hierarchies.
- **Automatic Differentiability**:
  Component constructors and latent transformations preserve type stability for automatic differentiation (`ForwardDiff`, `ReverseDiff`, `Enzyme`), enabling gradient-based Hamiltonian Monte Carlo and NUTS sampling.
- **Workflow Integration**:
  `TethysBayes` unifies the modeling sequence: continuous spatial discretization $\to$ topological graph extraction $\to$ prior predictive checking $\to$ adaptive block-sampling $\to$ posterior parameter reconstruction $\to$ lakehouse-backed DataFrame analysis $\to$ spatial block cross-validation $\to$ Bayesian DAG pipeline $\to$ cross-mesh resharding $\to$ hierarchical cut-posterior simulation $\to$ continuous field inference $\to$ visualization.

```
                               ┌────────────────────────────────────────────────────────┐
                               │  Continuous Point / Tabular Data (s_x, s_y, t, y, x)   │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
                               ┌───────────────────────────┴────────────────────────────┐
                               ▼                                                        ▼
                 ┌───────────────────────────┐                            ┌───────────────────────────┐
                 │    Spatial Partitioning   │                            │   Temporal Discretization │
                 │  (:hexagonal, :cvt, etc.) │                            │ (Quantile, Jenks, KMeans) │
                 └─────────────┬─────────────┘                            └─────────────┬─────────────┘
                               │                                                        │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │  Declarative Formula Specification: @tbm(...)          │
                               │  likelihood(y, family=poisson) ~ intercept() +         │
                               │  random(s_idx, model=bym2) ⊗ random(year, model=ar1)   │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │  Code Assembly & Parameter Registry: TethysBayes_config│
                               │  (Precision matrices, bases, scaling factors)          │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │  Inference: get_optimal_sampler / sample(m, NUTS(), N) │
                               │  (Automatic Gibbs Block Partitioning & NUTS)           │
                               └───────────────────────────┬────────────────────────────┘
                                                           │
                                                           ▼
                               ┌────────────────────────────────────────────────────────┐
                               │  Diagnostics & Post-Processing:                        │
                               │  model_results_comprehensive / TethysBayes_plots       │
                               └────────────────────────────────────────────────────────┘
```

---

## The Formula Interface

The `@tbm` macro parses unquoted mathematical relationships into an Abstract Syntax Tree (AST).

### Basic Syntax

```julia
m = @tbm(
    likelihood(outcome, family=..., modifiers...) ~
        intercept() +
        fixed(covariate, ...) +
        random(grouping_covariate, model=..., ...) +
        other_modules(...),
    data_frame,
    W = spatial_adjacency_matrix,
    au = areal_units_object,
    verbose = false,
    keyword_arguments...
)
```

- **`verbose=false`**: Suppresses internal AST debug output, dynamic model compilation code, and prior predictive check summaries. Default is `false`.
- **`W`**: Adjacency matrix ($S \times S$) required for discrete spatial GMRFs (`:bym2`, `:icar`, `:besag`, `:leroux`, `:sar`).
- **`au`**: Areal units `NamedTuple` from `assign_spatial_units`, containing polygons, centroids, and topological metrics.

---

### Observation Likelihood Specification (`likelihood()`)

The left-hand side (LHS) `likelihood()` specifies the conditional observation distribution $p(y \mid \eta)$ and observation-level modifiers:

| Parameter | Example Usage | Description & Mathematical Role |
| :--- | :--- | :--- |
| `family` | `family=:poisson` | Observation likelihood distribution family. |
| `log_offsets` | `log_offsets=log_pop` | Additive offset on the linear predictor link scale ($\eta' = \eta + \text{offset}$), used for rate models ($\log(\text{Expected})$). |
| `weights` | `weights=sample_w` | Observation-level log-likelihood weighting: $\ell_i(\theta) = w_i \cdot \log p(y_i \mid \eta_i)$. |
| `trials` | `trials=n_total` | Number of binomial trials $N_i$ for `:binomial` models. |
| `zero_inflated` | `zero_inflated=true` | Adds a structural zero-inflation mixture probability $\pi \sim \operatorname{Beta}(1, 1)$. |
| `hurdle` | `hurdle=0` | Truncates likelihood below the hurdle threshold and models positive outcomes conditionally. |
| `volatility` | `volatility=true` | Enables spatiotemporally varying residual variance $\sigma_{y, i}$. |
| `censor_lower` | `censor_lower=limit_L` | Left-censoring threshold ($y_i \le c_{\text{lower}}$). |
| `censor_upper` | `censor_upper=limit_U` | Right-censoring threshold ($y_i \ge c_{\text{upper}}$). |

#### Supported Likelihood Families

| Family | Symbol (`family=...`) | Link Function | Output Support | Core Parameters & Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| **Gaussian** | `:gaussian` | $\mu = \eta$ | $y \in \mathbb{R}$ | Residual standard deviation $\sigma_y \sim \operatorname{Exponential}(1.0)$. |
| **Poisson** | `:poisson` | $\lambda = \exp(\eta)$ | $y \in \{0, 1, 2, \dots\}$ | Rate parameter $\lambda_i = \exp(\eta_i + \text{offset}_i)$. Equidispersed count processes. |
| **Negative Binomial** | `:negbin` | $\mu = \exp(\eta)$ | $y \in \{0, 1, 2, \dots\}$ | Dispersion $r$, $\operatorname{Var}(y) = \mu + \mu^2/r$. Overdispersed counts. |
| **Bernoulli** | `:bernoulli` | $p = \operatorname{logistic}(\eta)$ | $y \in \{0, 1\}$ | Binary classification and presence/absence (Binomial with one trial). |
| **Binomial** | `:binomial` | $p = \operatorname{logistic}(\eta)$ | $y \in \{0, \dots, N_i\}$ | Aggregated binary trials given `trials=N`. |
| **Beta** | `:beta` | $\mu = \operatorname{logistic}(\eta)$ | $y \in (0, 1)$ | Precision parameter $\kappa$. Fractional proportions. |
| **Gamma** | `:gamma` | $\mu = \exp(\eta)$ | $y > 0$ | Shape $\alpha$, scale $\theta = \mu / \alpha$. Positive right-skewed measurements. |
| **Log-Normal** | `:lognormal` | $\mu_{\log} = \eta - \sigma^2/2$ | $y > 0$ | Scale $\sigma_{\log}$. Multiplicative growth; the mean is $\exp(\eta)$. |
| **Student's T** | `:student_t` | $\mu = \eta$ | $y \in \mathbb{R}$ | Heavy-tailed regression with degrees of freedom $\nu$ and scale $\sigma$. |
| **Exponential** | `:exponential` | $\lambda = \exp(-\eta)$ | $y > 0$ | Memoryless survival time and event duration. |
| **Inverse Gaussian** | `:inverse_gaussian` | $\mu = \exp(\eta)$ | $y > 0$ | Shape $\lambda$; right-skewed positive measurements with variance $\mu^3/\lambda$. |
| **Half-Normal** | `:half_normal` | $\mu = \eta$ (truncated) | $y \ge 0$ | Normal truncated at zero; scale $\sigma$. |
| **Half-Student-t** | `:half_student_t` | $\mu = \eta$ (truncated) | $y \ge 0$ | Student-$t$ truncated at zero with degrees of freedom $\nu$ and scale $\sigma$. |
| **Laplace** | `:laplace` | $\mu = \eta$ | $y \in \mathbb{R}$ | Double-exponential errors with scale $\sigma$; robust to outliers. |
| **Pareto** | `:pareto` | $\operatorname{mean} = \exp(\eta)$ | $y \ge$ scale | Shape $\kappa$; heavy-tailed positive measurements. |
| **Ordinal** | `:ordinal` | Cutpoints $c_k$ | $y \in \{1, \dots, K\}$ | Latent threshold model; latent distribution `:logistic` (default), `:normal` (probit), or `:student_t`; optional non-proportional effects. |
| **Categorical** | `:categorical` | Softmax $\eta_k$ | $y \in \{1, \dots, K\}$ | Unordered discrete choice modeling with reference category $\eta_1 \equiv 0$. |
| **Multinomial** | `:multinomial` | Softmax $\eta_k$ | Count Vector | Compositional counts across competing classes. |
| **Dirichlet-Multinomial** | `:dirichlet_multinomial` | Softmax $\eta_k$ | Count Vector | Overdispersed compositional counts with concentration $\alpha_0$. |
| **Dirichlet** | `:dirichlet` | Softmax $\eta_k$ | Simplex $\Delta^{K-1}$ | Continuous compositional proportions summing to 1; concentration $\phi \cdot \operatorname{softmax}(\eta)$. |
| **Multivariate Normal** | `:mvnormal` (alias `:multivariate_normal`) | $\mu = \eta$ | $y \in \mathbb{R}^K$ | Covariance from `sig`, an LKJ correlation Cholesky, or an explicit `cov`. |
| **Inverse-Wishart** | `:inverse_wishart` | — | Covariance matrix | Covariance-matrix outcomes only; rejected in the univariate framework. |

Zero inflation (`zero_inflated=true`), hurdle specifications, censoring (`censor_lower` / `censor_upper`), volatility, and observation weights are modifiers applied on top of any family, not separate families.

---

### Right-Hand Side (RHS) Modules

The RHS formula combines linear fixed effects, structured random fields, and process dynamics:

| Module | Purpose | Key Parameters | Example Usage |
| :--- | :--- | :--- | :--- |
| `intercept()` | Controls global intercept prior. | `prior` | `intercept(prior=Normal(0, 5))` |
| `fixed()` | Fixed-effect regression coefficients. | `prior`, `contrast` | `fixed(elevation, prior=Normal(0, 1))` |
| `random()` | Structured & unstructured random fields. | `model`, `sigma`, `rho`, etc. | `random(s_idx, model=bym2)` |
| `mixed()` | Correlated random slopes and intercepts. | `model`, `method` | `mixed(1 + poverty \| region)` |
| `dynamics()` | Mechanistic state-space differential equations. | `model`, `r`, `K`, `velocity` | `dynamics(time, model=:logistic, r=Normal(0.5, 0.1))` |
| `eigen()` | Bayesian PCA factor analysis. | `n_factors`, `pca_sd` | `eigen(pollutant1, pollutant2, n_factors=1)` |
| `nested()`, `transfer()`, `fidelity()` | Multi-fidelity supervised proxy models & transfer learning. | `formula`, `data_source`, `mapping`, `prior`, `fixed` | `transfer(:proxy)` or `nested(proxy, formula="...", data_source=df)` |
| `sciml()` | Scientific Machine Learning ODE/PDE integration. | `model_func`, `solver` | `sciml(t, model_func=my_ode)` |
| `custom()` | User-injected raw Turing code fragments. | `code_fragment` | `custom(code_fragment="...")` |

---

## The Algebra of Components: Composition, Interactions, and Varying Curves

The formula parser evaluates algebraic operators to construct composite spatiotemporal structures:

```
                            ┌───────────────────────────────────────────────┐
                            │              Formula Operators                │
                            ├───────────────────────┬───────────────────────┤
                            │  Kronecker Product ⊗ │  Pipe Operator |>     │
                            │  Space-Time GMRF      │  Varying Coefficients │
                            └───────────────────────┴───────────────────────┘
```

### Kronecker Product (`⊗`) for Space-Time Interactions

Constructs non-separable Knorr-Held (2000) Type I–IV spatiotemporal interactions via Kronecker precision algebra:

$$
Q_{st} = Q_t \otimes Q_s
$$

```julia
# Knorr-Held Type IV interaction: structured space (ICAR) evolving over smooth time (AR1)
@tbm(
    likelihood(cases, family=poisson) ~ 
        intercept() + 
        random(s_idx, model=icar) ⊗ random(year, model=ar1),
    df, W=W
)
```

### Pipe Operator (`|>`) for Varying Coefficients (SVC / TVC)

The pipe operator routes covariates through latent fields to construct spatially or temporally varying effects:

```julia
# Spatially Varying Coefficient (SVC): regression slope of poverty varies across regions
@tbm(
    likelihood(y) ~ intercept() + (poverty |> random(s_idx, model=icar)),
    df, W=W
)

# Spatially Varying Temporal Curve: seasonal P-spline curve whose shape varies across space
@tbm(
    likelihood(y) ~ intercept() + (random(s_idx, model=icar) |> random(month, model=pspline)),
    df, W=W
)
```

### Declarative Multi-Equation Coupling (`:primary => ..., :proxy => ...`)

Multi-fidelity models integrate auxiliary proxy observations (such as satellite retrievals or coarse numerical simulations) with primary observations. Rather than nesting formula strings, `TethysBayes` supports declarative multi-equation pair syntax:

$$
\boldsymbol{\eta}_{\text{primary}} = \mathbf{X}_{\text{hi}} \boldsymbol{\beta}_{\text{hi}} + \sum_k f_k(\mathbf{s}, t) + \rho \cdot \boldsymbol{\eta}_{\text{proxy}}[\mathcal{M}]
$$

```julia
# Declarative multi-equation system with unquoted Julia formulas and observation mapping
model = @tbm(
    :primary => (
        formula = likelihood(pm25_ground) ~ 1 + fixed(elev) + transfer(:satellite),
        data    = df_ground
    ),
    :satellite => (
        formula = likelihood(aod) ~ 1 + fixed(humidity) + random(s_idx, model=bym2),
        data    = df_satellite,
        mapping = :satellite_cell_id,   # Aligns ground points to satellite pixels
        prior   = Normal(1.0, 0.25)     # Coupling weight prior rho ~ Normal
    )
)
```

---

## Component Catalog

`TethysBayes` organizes statistical and physical components across four primary structural families:

### Discrete Spatial GMRF Models

Designed for aggregated regional data defined on an adjacency matrix $W$:

| Model (`model=...`) | Mathematical Summary | Key Assumptions & Utility |
| :--- | :--- | :--- |
| **`:bym2`** | $\phi_s = \sigma (\sqrt{\rho}\,\tilde v_s + \sqrt{1-\rho}\, \epsilon_s)$ | **Disease Mapping**: Mixes the scaled ICAR field $\tilde v_s$ (structured, scaled by $s_{\text{scale}}$) with IID noise $\epsilon_s$ via $\rho = \operatorname{logistic}(\rho_{\text{unconstrained}}) \in [0, 1]$; $\sigma$ is the marginal scale. |
| **`:icar` / `:besag`** | $u \sim \mathcal{N}(0, (\tau Q)^{-1}), \; Q = \operatorname{diag}(W\mathbf{1}) - W$ | **Intrinsic CAR**: Local neighbor smoothing. Enforces sum-to-zero constraint $\sum u_i = 0$ for identifiability. |
| **`:leroux`** | $Q = (1 - \rho)I + \rho Q_{\text{ICAR}}$ | **Proper CAR**: Full-rank precision matrix for all $\rho \in [0, 1)$. Avoids boundary singularities. |
| **`:sar`** | $\phi = (I - \rho W_{\text{std}})^{-1} \epsilon$ | **Simultaneous Autoregressive**: Models spatial lag spillover feedback in spatial econometrics. |
| **`:localadaptive`**| $\phi \sim \mathcal{N}(\mu_{\text{cluster}(s)}, (\sigma^2 Q)^{-1})$ | **Regime Shifts**: Combines Leroux smoothing with cluster-specific mean shifts across borders. |
| **`:bcgn`** | Bipartite Graph Convolutional Network | **Bipartite Networks**: Spatial smoothing across multi-scale bipartite graphs. |
| **`:dag`** | Directed Acyclic Graph spatial model | **Directed Topology**: Non-reciprocal spatial flow relationships. |

---

### Continuous Geostatistical and Spectral Models

Designed for continuous 2D/3D point-referenced coordinates:

| Model (`model=...`) | Mathematical Summary | Key Assumptions & Computational Complexity |
| :--- | :--- | :--- |
| **`:gp`** | $f \sim \mathcal{GP}(0, k(x, x'))$ | **Exact Kriging**: Matérn/SE covariance. Exact dense $\mathcal{O}(N^3)$ Gaussian process. |
| **`:sparsegp` / `:fitc`**| $K_{ff} \approx K_{fu} K_{uu}^{-1} K_{uf} + \operatorname{diag}(\cdot)$ | **Pseudo-Inputs**: Low-rank FITC approximation scaling as $\mathcal{O}(NM^2)$ for $N > 10^5$. |
| **`:rff`** | $z(x) = \sqrt{2/D}\cos(Wx + b)$ | **Random Fourier Features**: Bochner spectral features providing linear $\mathcal{O}(ND)$ scaling. |
| **`:spde`** | $(\kappa^2 - \Delta)^{\alpha/2} u = \mathcal{W}$ | **Finite Element Mesh**: Triangulated mesh representation of continuous Matérn fields ($\mathcal{O}(N^{1.5})$). |
| **`:nystrom`** | Nyström low-rank projection | **Kernel Approximation**: Low-rank eigendecomposition on landmark points. |
| **`:waveletgp`** | Wavelet Multiresolution GP | **Multi-Scale**: Wavelet decomposition across localized spatial frequency bands. |

---

### Temporal and Longitudinal Models

| Model (`model=...`) | Mathematical Summary | Key Assumptions & Utility |
| :--- | :--- | :--- |
| **`:ar1` / `:ar2`** | $x_t = \sum_{k=1}^p \rho_k x_{t-k} + \sigma \epsilon_t$ | **Autoregressive**: Stationary serial correlation and short-term forecasting. |
| **`:rw1` / `:rw2`** | $\Delta x_t \sim \mathcal{N}(0, \sigma^2)$ or $\Delta^2 x_t \sim \mathcal{N}(0, \sigma^2)$ | **Random Walks**: Nonparametric stochastic level and curvature trends. |
| **`:harmonic` / `:cyclic`**| $f(t) = \sum (\beta_c \cos(\omega t) + \beta_s \sin(\omega t))$ | **Periodicity**: Deterministic or stochastic Fourier seasonality (annual, diurnal). |
| **`:tar`** | Threshold Autoregressive | **Nonlinear Regimes**: Asymmetric regime switching at threshold values. |

---

### Nonparametric Smooths and Splines

| Model (`model=...`) | Mathematical Summary | Key Assumptions & Utility |
| :--- | :--- | :--- |
| **`:pspline`** | Penalized B-splines with difference penalty | **1D Curves**: Nonparametric nonlinear covariate effects ($f(x)$). |
| **`:bspline`** | Unpenalized basis splines | **Polynomial Splines**: Fixed-knot curve fitting. |
| **`:tps`** | Thin Plate Regression Splines | **Multidimensional Smooths**: Isotropic 2D/3D surface smoothing. |
| **`:adaptivesmooth`**| Spatially adaptive P-splines | **Heterogeneous Smoothness**: Varying penalty parameter $\lambda(x)$ for local transitions. |

---

## Spatial and Spatiotemporal Partitioning Subsystem

Continuous point coordinates $(s_x, s_y)$ can be discretized into areal units using `assign_spatial_units`, generating neighborhood graphs $W$ and BYM2 spectral scaling factors.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    TethysBayes Spatial Partitioning Methodologies               │
├──────────────────────────┬────────────────────────────┬─────────────────────────┤
│ Geometric Voronoi        │ Density-Adaptive           │ Regular Grids           │
│  - :cvt (Lloyd's energy) │  - :kvt (K-means balanced) │  - :hexagonal (Uniform) │
│  - :avt (Bottom-up merge)│  - :qvt (Quadtree splits)  │  - :lattice (Raster)    │
│  - :bvt (Variance tree)  │  - :hvt (Hierarchical)     │  - Inferred spring map  │
└──────────────────────────┴────────────────────────────┴─────────────────────────┘
```

### Sizing, Count, and Geometry Controls

- **`exact_units=true`**: Enforces $S$ output polygons via post-clipping bisection and union merging.
- **`target_area=A`**: Scales hexagon radius $R = \sqrt{\frac{2 A}{3\sqrt{3}}}$ or lattice length scale $L = \sqrt{A}$.
- **`min_area` and `merge_small_polygons=true`**: Eliminates boundary slivers by merging small fragments into their longest-sharing neighbor using `LibGEOS.union`.
- **`prune_empty=true`**: Removes unobserved polygons containing zero data points.
- **`ensure_connected!`**: Detects disconnected spatial islands and adds minimal bridging edges to maintain a connected graph for GMRF identifiability.

### Joint Spatiotemporal Discretization (`assign_spatiotemporal_units`)

```julia
st_res = assign_spatiotemporal_units(df;
    space_x = :lon,
    space_y = :lat,
    time_var = :year,
    area_method = :hexagonal,
    target_units = 16,
    exact_units = true,
    time_method = "unique"
)
```

Synchronizes spatial areal units ($s \in 1\dots S$) and temporal intervals ($t \in 1\dots T$) into a joint composite index $st = (t - 1) \cdot S + s$, returning $W$, $S$, $T$, $ST$, and the BYM2 spectral scaling factor.

---

## Prior Specification Architecture, Penalized Complexity (`:pcpriors`), and Distributional Choices

`TethysBayes` resolves prior distributions across three precedence levels:
- **Local Parameter In-line Overrides** (highest precedence): e.g., `random(s_idx, model=bym2, sigma=(1.0, 0.01), rho=Beta(2, 2))`.
- **Global Overrides Dictionary**: Passed via `hyperpriors=Dict(:sigma => Exponential(1.0), :bym2_rho => Beta(1, 1))`.
- **Automated Prior Schemes (`prior_scheme`)**: Pre-calibrated scheme presets:
  - `:pcpriors` (default): Penalized Complexity priors (Simpson et al., 2017).
  - `:informative`: Regularizing priors for small-sample regimes.
  - `:uninformative`: Wide reference priors.

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    TethysBayes Prior Hierarchy Resolution                       │
├──────────────────────────┬────────────────────────────┬─────────────────────────┤
│ Local Formula Call       │ Global Hyperpriors Dict    │ Prior Scheme Presets    │
│  - sigma = (1.0, 0.01)   │  - :icar_sigma => ...      │  - :pcpriors (Default)  │
│  - rho = Beta(2, 2)      │  - :sigma => ...           │  - :informative         │
│  - prior = Normal(0, 1)  │  - :length_scale => ...    │  - :uninformative       │
└──────────────────────────┴────────────────────────────┴─────────────────────────┘
```

---

### Penalized Complexity (PC) Priors (`:pcpriors`)

Penalized Complexity (PC) priors (Simpson et al., 2017) provide an information-theoretic framework for constructing priors that regularize model components toward a simpler base specification.

#### Principles of PC Priors
- **Base Model Representation**: Every structured component (spatial field, autocorrelation, non-linear spline) is formulated as a flexible extension of a base model ($\sigma = 0$ corresponds to no spatial field; $\rho = 0$ corresponds to independence; $\ell = \infty$ corresponds to a constant mean).
- **Information-Theoretic Distance**: Divergence from the base model $f_0$ to the flexible model $f$ is measured using the square root of the Kullback-Leibler divergence (KLD):

  $$
  d(f \parallel f_0) = \sqrt{2 \operatorname{KLD}(f \parallel f_0)}
  $$

- **Constant Rate Penalization**: An exponential prior on the distance $d$ penalizes deviation from the base model at a constant rate $\lambda$:

  $$
  \pi(d) = \lambda \exp(-\lambda d)
  $$

- **Tail Quantile Calibration**: The rate $\lambda$ is calibrated via a tail probability statement $(U, \alpha)$:

  $$
  P(\text{parameter} > U) = \alpha
  $$

  specifying that the prior probability of the parameter exceeding threshold $U$ is $\alpha$.

#### Quantile Formulations in `TethysBayes`

- **Standard Deviation and Scale ($\sigma, \kappa$)**:
  - *Base Model*: $\sigma = 0$ (zero latent variation).
  - *Constraint*: $P(\sigma > U) = \alpha \implies \lambda = -\frac{\log(\alpha)}{U} \implies \sigma \sim \operatorname{Exponential}(\lambda)$.
  - *Example*: `random(s_idx, model=icar, sigma=(1.0, 0.01))` sets $P(\sigma > 1.0) = 0.01 \implies \lambda = -\log(0.01)/1.0 \approx 4.605$.

- **Autoregressive and Spatial Correlation ($\rho \in [0, 1)$ or $(-1, 1)$)**:
  - *Base Model*: $\rho = 0$ (independent innovations).
  - *Implementation*: the returned `Exponential(λ)` prior is placed on the
    unconstrained $\operatorname{logit}(\rho)$ scale, not directly on $\rho$.
  - *Calibration*: $P(\rho > U) = \alpha \implies \lambda = \frac{\log(\alpha)}{\log(1 - U)}$,
    the PC value for the distance $d = -\log(1-\rho) \sim \operatorname{Exponential}(\lambda)$;
    because the prior acts on $\operatorname{logit}(\rho)$ rather than on $d$, the
    tail probability $P(\rho > U) = \alpha$ is approximate.
  - *Example*: `random(year, model=ar1, rho=(0.5, 0.05))` sets $P(\rho > 0.5) \approx 0.05 \implies \lambda = \log(0.05)/\log(0.5) \approx 4.322$.

- **Gaussian Process and Spline Lengthscale ($\ell$)**:
  - *Base Model*: $\ell = \infty$ (constant function).
  - *Transform*: $\theta = 1/\ell \sim \operatorname{Exponential}(\lambda)$.
  - *Constraint*: $P(\ell < U) = \alpha \implies \lambda = -U \log(\alpha)$.
  - *Example*: `random(x, model=gp, length_scale=(0.1, 0.01))` sets $P(\ell < 0.1) = 0.01$ (penalizing high-frequency fluctuations).

- **Fixed Effect and Regression Coefficients ($\beta$)**:
  - *Base Model*: $\beta = 0$ (zero covariate effect).
  - *Constraint*: $P(|\beta| > U) = \alpha \implies \beta \sim \operatorname{Normal}(0, \sigma_{\beta})$ where $\sigma_{\beta} = \frac{-U}{\Phi^{-1}(\alpha/2)}$.
  - *Example*: `fixed(elevation, prior=(2.0, 0.05))` sets $P(|\beta| > 2.0) = 0.05 \implies \beta \sim \operatorname{Normal}(0, 1.02)$.

---

### Alternative Prior Distributions

| Prior Distribution | Parameter Domain | Typical Application | Key Properties & Practical Considerations |
| :--- | :--- | :--- | :--- |
| **`Exponential(λ)`** | $\sigma > 0$ | GMRF, BYM2, Spline scales | **PC prior**: Penalizes variance away from 0 at constant rate. Non-zero density at 0 prevents artificial variance inflation. |
| **`Beta(α, β)`** | $\rho \in [0, 1]$ | BYM2 mixing $\rho$, Leroux $\rho$ | `Beta(1, 1)` = Uniform; `Beta(2, 2)` = Symmetric around 0.5; `Beta(1, 2)` = Shrinks toward IID noise. |
| **`truncated(Cauchy(0, s), 0, Inf)`** | $\sigma > 0$ | Variance estimation | Heavy $1/x^2$ tails accommodate large variances without over-shrinkage; can induce wide energy basins in HMC. |
| **`truncated(Normal(0, s), 0, Inf)`** | $\sigma > 0$ | Regularized scales | Gaussian tail decay; stronger regularization than Cauchy against extreme variances. |
| **`InverseGamma(α, β)`** | $\sigma^2 > 0$, $\ell > 0$ | GP lengthscales, conjugate scales | **Boundary behavior (Gelman, 2006)**: Diffuse $\operatorname{IG}(\epsilon, \epsilon)$ concentrates mass near 0 and induces funnel geometry in HMC. Requires explicit scale calibration (e.g., $\operatorname{IG}(3, 3)$). |
| **`LogNormal(μ, σ)`** | $x > 0$ | Physical / mechanistic rates | Strictly positive, right-skewed; suited for velocity $v$, diffusion $D$, and carrying capacity $K$ in movement models. |
| **`LKJCholesky(K, η)`** | Correlation Cholesky $L$ | MCAR spatial, multivariate random slopes | $\eta = 1$ = Uniform over correlation matrices; $\eta > 1$ (e.g., $\eta = 2$) shrinks off-diagonal correlations toward 0. |

---

## Sampling, Inference, and Sampler Optimization

`TethysBayes` supports Markov chain Monte Carlo (composite Gibbs partitioning, HMC/NUTS, slice sampling) alongside optimization-based inference methods.

While MCMC characterizes the exact posterior distribution asymptotically, optimization-based methods exploit the same automatic differentiation backend at reduced computational cost (see [SciML Optimization](https://docs.sciml.ai/Optimization/stable/optimization_packages/optim/)):

- **Maximum Likelihood (ML)**: Optimizes the log-likelihood $\log p(y \mid \theta)$ to obtain a point estimate, omitting prior distributions and posterior sample storage.
- **Maximum A Posteriori (MAP)**: Optimizes the unnormalized log-posterior $\log p(y \mid \theta) + \log p(\theta)$ to obtain a penalized point estimate.
- **Variational Inference (VI)**: Approximates the intractable posterior distribution $p(z \mid x)$ with a parameterized family $q(z)$ by maximizing the Evidence Lower Bound (ELBO), which is equivalent to minimizing the Kullback-Leibler divergence $\operatorname{KLD}(q(z) \parallel p(z \mid x))$. Unlike Integrated Nested Laplace Approximation (INLA), which relies on Gaussian latent field assumptions and Taylor expansions around the mode, variational inference places no Gaussianity constraint on the likelihood, provided the log-joint density is differentiable.

All three optimization approaches operate directly on the compiled `Turing.jl` model:

```{julia}
using Optim, AdvancedVI, Turing

# Maximum likelihood estimation
res_opt = maximum_likelihood(m, LBFGS())
res_opt.optim_result.retcode
res_opt.params

res = model_results_comprehensive(m, res_opt, inp_scot, au_scot, n_samples=100)
 
# Maximum a posteriori estimation
res_map = maximum_a_posteriori(m, LBFGS())
res_map.optim_result.retcode
res_map.params
res = model_results_comprehensive(m, res_map, inp_scot, au_scot)

# Variational inference
samples_per_step = 10
max_iters = 1000
n_samples = 1000

q_init = q_fullrank_gaussian

chn_vi = vi(m, q_init, max_iters, adtype=AutoForwardDiff(),
    show_progress=true; optimizer=LBFGS())

res = model_results_comprehensive(m, chn_vi, inp_scot, au_scot)
pairs(res.metrics)
```

### Composite Gibbs Partitioning (`get_optimal_sampler`)

`get_optimal_sampler` inspects parameter supports and structure via `ParamRegistry` and constructs a partitioned composite Gibbs sampler matched to the model geometry:
- **Discrete Parameters**: `PG` (Particle Gibbs).
- **Gaussian Latent Vectors**: `ESS` (Elliptical Slice Sampling) for high-dimensional GMRFs.
- **Bounded Scalars ($\sigma > 0, \rho \in [0, 1]$)**: `Slice` or unconstrained `NUTS`.
- **Differentiable Continuous Parameter Blocks**: `NUTS(adaptation_steps, target_acceptance; init_ϵ=init_ϵ, max_depth=max_depth, adtype=adtype)`.

```julia
# Composite Gibbs sampler with pre-conditioned proposals
os = get_optimal_sampler(m; 
    init_ϵ = :auto,       # Dimensional scaling ϵ ~ 0.5 * D^(-1/4)
    max_depth = 10,       # Spectral condition number bound
    min_ϵ = 1e-4,         # Lower bound to prevent step collapse
    max_ϵ = 1.0,          # Upper bound to prevent divergence
    adtype = AutoForwardDiff()
)
chn = sample(m, os, 500; progress=false)

# Standard NUTS
chn = sample(m, NUTS(), 500; progress=false)

# Variational Inference (ADVI)
vi_res = vi(m, ADVI(10, 1000))

# Maximum A Posteriori (MAP)
map_res = optimize(m, MAP())
```

---

### Theoretical Foundations for NUTS Parameter Tuning

In high-dimensional spatial and spatiotemporal Bayesian models, default unconstrained sampler heuristics frequently fail during warmup. `TethysBayes` calibrates sampler hyperparameters using results from Hamiltonian dynamics, symplectic integration, and spectral graph theory.

#### Initial Step Size ($\epsilon$) Pre-Conditioning and Bounds
- **Instability of Heuristic Step-Size Search**: Turing's default `find_good_stepsize` initializes $\epsilon$ by doubling or halving until a single leapfrog step achieves acceptance probability $\approx 0.5$. In high-dimensional spatial fields (e.g., $S = 500$ areas), steep local gradients at initial values can cause $\epsilon$ to collapse to $10^{-6} - 10^{-8}$, triggering maximum tree-depth saturation ($2^{10} = 1024$ leapfrog steps per draw), or to grow to $10^2$, causing immediate numerical divergence.
- **Dimensional Curvature Scaling**: Following Roberts and Rosenthal (2001), the optimal step size for a parameter block of dimension $D$ scales as $\mathcal{O}(D^{-1/4})$. Standardized latent innovations (`ure ~ MvNormal(0, I)`) have prior Hessian curvature $I$, yielding the initial proposal:

  $$
  \epsilon_{\text{init}} = \operatorname{clamp}\left(0.5 \cdot D^{-1/4},\, \epsilon_{\min},\, \epsilon_{\max}\right)
  $$

  - Global scalars ($D = 1\text{--}5$): $\epsilon \approx 0.35\text{--}0.50$.
  - Spatial fields ($D = 50\text{--}5000$): $\epsilon \approx 0.05\text{--}0.18$.
- **Step-Size Bounds (`min_ϵ` and `max_ϵ`)**: Bounding $\epsilon \in [10^{-4}, 1.0]$ ensures that the dual-averaging controller starts within a numerically stable region.

#### Target Acceptance Rate ($\delta$) Selection
- **Asymptotic Efficiency ($\delta^* = 0.651$)**: For fixed-trajectory HMC in isotropic Gaussian targets, $\delta = 0.651$ maximizes Expected Squared Jumping Distance per gradient evaluation ($\text{ESJD} / N_{\text{grad}}$).
- **Curvature Control in Hierarchical Geometries ($\delta = 0.80\text{--}0.95$)**: In NUTS, variable-length trajectories traverse regions of varying curvature (e.g., hierarchical spatial variances $\sigma \to 0$, inducing Neal's funnel). Because the symplectic leapfrog integrator accumulates $\mathcal{O}(\epsilon^2)$ local Hamiltonian error, a higher target acceptance rate $\delta \in [0.80, 0.95]$ forces the dual-averaging scheme to select a smaller step size $\epsilon$, reducing divergent transitions near high-curvature boundaries.

#### Maximum Tree Depth (`max_depth`) and Spectral Condition Numbers
- **Harmonic Oscillator Stopping Time**: In Hamiltonian dynamics, a Gaussian target mode with variance $\sigma^2$ oscillates with period $T = 2\pi \sigma$. The trajectory length required before a U-turn is a half-period, $\tau^* = \pi \sigma_{\max}$.
- **Spectral Condition Number Bound**: For GMRFs with non-zero precision eigenvalues $\lambda_1 \le \dots \le \lambda_n$, the condition number is $\kappa = \lambda_{\max} / \lambda_{\min}$. The leapfrog steps required to traverse the slowest mode scale as $L^* \approx \pi \sqrt{\kappa}$, yielding the minimum binary tree depth:

  $$
  \text{depth}_{\max}^* = \left\lceil \log_2\left(\pi \sqrt{\kappa}\right) \right\rceil = \left\lceil \log_2(\pi) + \frac{1}{2}\log_2(\kappa) \right\rceil
  $$

| Model Structure | Condition Number $\kappa$ | Recommended `max_depth` | Recommended Target $\delta$ |
| :--- | :--- | :--- | :--- |
| **Spectral / Non-Centered / Marginalized** | $\kappa \le 100$ | **$4\text{--}6$** (16–64 steps) | **$0.65$** |
| **Standard ICAR / BYM2 / Leroux / AR(1)** | $100 < \kappa \le 10^4$ | **$6\text{--}8$** (64–256 steps) | **$0.80$** |
| **Unregularized GPs / Stiff Dynamics / SciML** | $\kappa > 10^4$ | **$8\text{--}10$** (256–1024 steps)| **$0.90\text{--}0.95$** |

#### Warmup and Adaptation Length Calibration ($N_{\text{adapt}}$)

- **Limitations of Fixed Warmup Proportions**:
  - **Short Runs ($N_{\text{samples}} = 100$)**: A fixed $25\%$ allocation provides only $25$ warmup iterations. Dual averaging ($\mathcal{O}(1/\sqrt{t})$ convergence) and empirical mass-matrix estimation fail to stabilize, producing divergences and high autocorrelation.
  - **Long Runs ($N_{\text{samples}} = 10,000$)**: A fixed $25\%$ allocation forces $2,500$ warmup iterations even when the metric and step size reach equilibrium within $300\text{--}500$ iterations.
- **Adaptation Stages**:
  - **Locating the Typical Set**: Transitioning from initial parameter values to the high-probability manifold ($\approx 75\text{--}100$ steps).
  - **Dual-Averaging Step-Size Stabilization**: Step size $\epsilon_t$ adaptation (Nesterov, 2009; Hoffman and Gelman, 2014) requires $N \ge 150\text{--}300$ steps to stabilize around $\epsilon^*$.
  - **Metric / Mass Matrix ($M$) Estimation**:
    - *Diagonal Metric*: Estimating coordinate marginal variances $\sigma_i^2$ scales as $\mathcal{O}(\sqrt{D})$.
    - *Dense Metric*: Estimating the $D(D+1)/2$ covariance entries requires $3D\text{--}5D$ draws for well-conditioned empirical covariance inversion.
- **Adaptation Scaling (`adaptation_steps = :auto`)**:

  $$
  N_{\text{adapt}}^{\text{diag}}(D) = \operatorname{clamp}\left(150 + 25 \sqrt{D}, \; 100, \; 1000\right)
  $$

  $$
  N_{\text{adapt}}^{\text{dense}}(D) = \operatorname{clamp}\left(150 + 4 D, \; 100, \; 1000\right)
  $$

  When the spectral condition number satisfies $\kappa > 1000$, a $1.3\times$ multiplier is applied to accommodate slow modes. When total $N_{\text{samples}}$ is specified, adaptation is bounded by $\min(N_{\text{adapt}}, \lceil 0.5 \cdot N_{\text{samples}} \rceil)$.

#### Diagnostics: Tree-Depth Saturation and E-BFMI
- **Tree-Depth Saturation ($f_{\text{sat}}$)**: The fraction of transitions reaching `max_depth`. If $f_{\text{sat}} > 0.05$ with zero divergences, increasing `max_depth` by 1–2 allows full U-turn traversal. If divergences occur simultaneously, increasing $\delta$ or applying non-centered/spectral reparameterization is required.
- **Energy-Bayesian Fraction of Missing Information (E-BFMI)**:

  $$
  \text{E-BFMI} = \frac{\sum_{i=1}^N (E_i - E_{i-1})^2}{\sum_{i=1}^N (E_i - \bar{E})^2}
  $$

  Values of $\text{E-BFMI} \ge 0.3$ indicate that momentum resampling explores the marginal energy distribution without severe funnel trapping.

---

### Pre-inspecting Proposal Configurations (`precompute_step_sizes`)

Analytical condition numbers, dimensional step sizes, adaptation lengths, and tree depths can be inspected prior to MCMC execution:

```julia
props = precompute_step_sizes(m; min_ϵ=1e-4, max_ϵ=1.0)
# Returns a Dict containing block dimensions, initial step sizes, condition numbers, max depths, and adaptation steps
```

---

## Diagnostics, Posterior Reconstruction, and Plotting

### Posterior Reconstruction (`model_results_comprehensive`)

`model_results_comprehensive` reconstructs posterior latent fields and summary metrics from the MCMC chain:

```julia
res = model_results_comprehensive(m, chn)

# Access parameter summary table and evaluation metrics
display(res.parameters) # R-hat, ESS, posterior means, quantiles
println("Model RMSE: ", res.metrics.rmse)
println("WAIC: ", res.metrics.waic)
```

### Plotting (`src/plotting.jl`)

```julia
# Generate diagnostic and spatial effect plots
plots_res = TethysBayes_plots(res; au=st_res.au_spatial, save_dir="output/plots")
display(plots_res.plots[:spatial])

# Spatial adjacency graph and polygon tessellation
spatial_graph_plot(au=st_res.au_spatial, title="Hexagonal Spatial Grid Topology")

# Credible interval timeseries ribbon
timeseries_ci(1:T, res.pstats.time_mean, res.pstats.time_lower, res.pstats.time_upper; title="Temporal Trend")

# Display all diagnostic plots
model_results_plots(res)
```

### Model State, Lakehouse Persistence, and Chain Extension (`src/input_output.jl`)

`TethysBayes` uses a two-part persistence structure:
- **JLD2 (`.jld2`)** stores callable Turing model states (`m`), data, and MCMC chains (`chn`).
- **Tethys lakehouse (Parquet)** stores normalized metrics, parameter summaries, predictions, and plot datasets as named tables. Tables load as DataFrames for analysis with standard Julia table operations.

```julia
# Save unified model state and lakehouse result tables
save_TethysBayes_bundle("runs/model_bym2", m, chn, res; au=st_res.au_spatial)

# Load a Parquet result table and filter it as a DataFrame
df_spatial = load_TethysBayes_table("runs/model_bym2", "plot_data_latent_field_spatial")
df_high_risk = sort(filter(row -> row.latent_field_mean > 1.2, df_spatial), :latent_field_mean; rev=true)

# Reload model and extend sampling with additional iterations
bundle = load_TethysBayes_bundle("runs/model_bym2")
chn_extended = extend_sampling(bundle.model, bundle.chain, 500; progress=false)
```

### Modular DAG Pipeline and Cross-Mesh Resharding (`src/pipeline.jl`)

The `TethysBayes_pipeline` orchestrator coordinates multi-tier cut-posterior models, transferring spatial fields across mismatched polygonal tessellations via geometric linear transfer operators ($P \in \mathbb{R}^{N_{\text{dest}} \times N_{\text{src}}}$):

```julia
pipe_res = TethysBayes_pipeline(
    :depth     => (formula = "likelihood(depth) ~ intercept() + random(s_x, s_y, model=rff)", data = df_bathy, derivatives = [:slope, :curvature, :bpi]),
    :substrate => (formula = "likelihood(grain) ~ intercept() + fixed(depth_mu, error_sd=:depth_sd) + random(s_idx, model=bym2)", data = df_sub, au = au_sub),
    :biology   => (formula = "likelihood(catch, family=gamma) ~ intercept() + fixed(grain_mu, error_sd=:grain_sd) + random(s_idx, model=bym2)", data = df_bio, au = au_master);
    master_au = au_master,
    lakehouse_path = "project_db/pipeline"
)
```

### Continuous Surface Derivatives and Differential Geometry (`src/derivatives.jl`)

Computes analytical continuous surface derivatives ($\nabla z, \nabla^2 z$), slopes, compass aspects, profile/planform curvatures, and circular Bessel Bathymetric Position Indices ($\text{BPI}_r$) across `RFF`, `SpectralGP`, `WaveletGP`, `SPDE`, `PSpline`, and `TPS`:

```julia
derivs = TethysBayes_surface_derivatives(m_depth, chn_depth, query_coords; metrics=[:slope, :curvature, :bpi], radii=[10.0, 25.0])
```

### Mechanistic Movement and Mark-Recapture Telemetry (`src/movement.jl`)

Models Advection-Diffusion-Reaction population dynamics, coupling Lagrangian mark-recapture tracking encounters ($u_{\text{rel}} \to u_{\text{rec}}$) with Eulerian population abundance surveys. The advective drift velocity $\mathbf{v} \propto \nabla \text{HSI}$ is driven by Habitat Suitability Index surfaces under `:exponential`, `:linear`, or `:logistic` link specifications:

```julia
m_mov = @tbm(
    likelihood(density, family=poisson) ~ 
        intercept() + 
        movement(
            unit_id, year,
            habitat = :habitat_p,
            relationship = :exponential,
            mark_recapture_data = df_telemetry,
            velocity = Truncated(Normal(1.0, 0.5), 0.0, Inf),
            diffusion = LogNormal(-0.5, 0.5)
        ),
    df_survey, W = au.W
)
```

Related documentation:
- [**Integrated Hierarchical Workflows and ADR Telemetry** (`docs/hierarchical_workflow/hierarchical_workflow.md`)](hierarchical_workflow/hierarchical_workflow.md)
- [**Spatial and Spatiotemporal Partitioning Guide** (`docs/TethysBayes_spatial_partitioning.md`)](TethysBayes_spatial_partitioning.md)
- [**Input / Output and Persistence Guide** (`docs/TethysBayes_input_output.md`)](TethysBayes_input_output.md)
- [**Custom Components and Spatial SEIR Modeling Guide** (`docs/TethysBayes_custom.md`)](TethysBayes_custom.md)
- [**Technical API Reference** (`docs/TethysBayes_api.md`)](TethysBayes_api.md)

---

## Complete Example: Spatiotemporal Modeling

```julia
using TethysBayes, DataFrames, Random, Plots

# Simulate point-referenced epidemiological data
rng = MersenneTwister(42)
N = 400
df = DataFrame(
    lon = rand(rng, N) .* 100.0,
    lat = rand(rng, N) .* 50.0,
    year = rand(rng, 2020:2024, N),
    elevation = randn(rng, N),
    y = rand(rng, 0:20, N)
)

# Partition space-time into 16 regular hexagons across 5 years
st_data = assign_spatiotemporal_units(df;
    space_x = :lon,
    space_y = :lat,
    time_var = :year,
    area_method = :hexagonal,
    target_units = 16,
    exact_units = true,
    merge_small_polygons = true
)

df.s_idx = st_data.s_idx
df.year_idx = st_data.t_idx

# Define and fit hierarchical BYM2 + AR1 + fixed-effects model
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

# Sample posterior with NUTS
chn = sample(m, NUTS(), 300; progress=false)

# Extract results and plot choropleth map
res = model_results_comprehensive(m, chn)
p_map = choropleth(st_data.au_spatial.polygons, res.effects.s_idx.structured.mean; title="BYM2 Spatial Random Effect")
p_graph = spatial_graph_plot(au=st_data.au_spatial; title="Hexagonal Grid Topology")
plot(p_map, p_graph, layout=(1, 2), size=(1000, 450))
```

---

## References

- **Besag, J.** (1974). Spatial interaction and the statistical analysis of lattice systems. *Journal of the Royal Statistical Society: Series B*, 36(2), 192–225.
- **Du, Q., Faber, V., & Gunzburger, M.** (1999). Centroidal Voronoi tessellations: Applications and algorithms. *SIAM Review*, 41(4), 637–676.
- **Gelfand, A. E., et al.** (2003). Spatial modeling with spatially varying coefficient processes. *Journal of the American Statistical Association*, 98(462), 387–396.
- **Gelman, A.** (2006). Prior distributions for variance parameters in hierarchical models. *Bayesian Analysis*, 1(3), 515–534.
- **Hoffman, M. D., & Gelman, A.** (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(1), 1593–1623.
- **Knorr-Held, L.** (2000). Bayesian modelling of inseparable space-time variation in disease risk. *Statistical Methods in Medical Research*, 9(3), 205–220.
- **Leroux, B. G., Lei, X., & Breslow, N.** (2000). Estimation of disease rates in small areas: A new mixed model for spatial dependence. In *Statistical Models in Epidemiology, the Environment, and Clinical Trials* (pp. 179–191). Springer.
- **Lindgren, F., Rue, H., & Lindström, J.** (2011). An explicit link between Gaussian fields and Gaussian Markov random fields: The SPDE approach. *Journal of the Royal Statistical Society: Series B*, 73(4), 423–498.
- **Lloyd, S.** (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137.
- **Nesterov, Y.** (2009). Primal-dual subgradient methods for convex problems. *Mathematical Programming*, 120(1), 221–259.
- **Rasmussen, C. E., & Williams, C. K. I.** (2006). *Gaussian Processes for Machine Learning*. MIT Press.
- **Riebler, A., Sørbye, S. H., Simpson, D., & Rue, H.** (2016). An intuitive Bayesian spatial model for disease mapping that accounts for scaling. *Statistical Methods in Medical Research*, 25(4), 1145–1165.
- **Roberts, D. R., et al.** (2017). Cross-validation strategies for data with temporal, spatial, hierarchical or phylogenetic structure. *Ecography*, 40(8), 913–929.
- **Roberts, G. O., & Rosenthal, J. S.** (2001). Optimal scaling for various Metropolis-Hastings algorithms. *Statistical Science*, 16(4), 351–367.
- **Simpson, D., Rue, H., Riebler, A., Martins, T. G., & Sørbye, S. H.** (2017). Penalising model component complexity: A principled, practical approach to constructing priors. *Statistical Science*, 32(1), 1–28.
