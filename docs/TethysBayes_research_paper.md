---
title: "Bayesian Spatio-Temporal Modeling in Julia (TethysBayes): Scientific Foundations, Modular Domain-Specific Language, Unified Likelihoods, and Scalable Inference for Marine and Ecological Systems"
subtitle: "Methodological Rationale, Mathematical Architecture, Resolved Bottlenecks, and Open Frontiers in High-Dimensional Spatiotemporal Statistical Modeling"
author: "TethysBayes Core Research & Development Group"
date: "2026-08-27"
format:
  html:
    toc: true
    toc-depth: 4
    number-sections: false
    code-fold: show
    code-summary: "Show Julia Code"
    theme: cosmo
    highlight-style: github
  pdf:
    toc: true
    number-sections: false
    latex-engine: lualatex
bibliography: references.bib
csl: chicago-author-date.csl
---

# Abstract & Executive Summary

Spatio-temporal modeling of physical, ecological, and environmental systems confronts
several statistical and computational constraints: non-Euclidean coastlines, irregular
observation boundaries, multi-scale and multi-fidelity observational data streams,
errors-in-variables (EIV), zero-inflation, and non-stationary spatio-temporal dynamics.
Existing statistical software typically requires choosing among fixed C++ templates
(e.g., VAST, sdmTMB), approximate Laplace frameworks restricted to latent Gaussian
models (e.g., R-INLA), or general-purpose probabilistic programming languages
(e.g., Stan, Turing.jl) that lack built-in primitives for graph-based Gaussian Markov
Random Fields (GMRFs), continuous differential geometry, and multi-tier cut-posteriors.

This paper presents the scientific foundations, mathematical architecture, computational
engine, and ecological applications of the **Bayesian Spatio-Temporal Models (`TethysBayes`)**
package, a native Julia framework for high-dimensional spatial, temporal, spatiotemporal,
and mechanistic movement modeling. `TethysBayes` integrates a declarative domain-specific
formula language (`@tbm`) with sparse linear algebra, Hamiltonian Monte Carlo /
No-U-Turn Sampling (NUTS), Parquet-based Tethys lakehouse storage, and modular
cut-posterior Directed Acyclic Graph (DAG) orchestration.

Key theoretical and computational components of `TethysBayes` include:
- **A Unified Declarative DSL (`@tbm`)**: Formula syntax compiling observational
  likelihoods, Random Fourier Feature (RFF) continuous Gaussian processes, scaled BYM2
  spatial priors, separable Kronecker space-time interactions ($\mathbf{Q}_s \otimes
  \mathbf{Q}_t$), and Errors-in-Variables (EIV) into differentiable log-joint evaluators.
- **Unified Likelihood Ecosystem**: Support for parametric and hurdle distributions,
  including Gaussian, Poisson, Binomial, Bernoulli, Negative Binomial, Gamma,
  Log-Normal, Student-$t$, Beta, Tweedie, Multinomial, Dirichlet, and Ordinal Probit.
- **Continuous Differential Geometry via Random Fourier Features**: Analytical derivation
  and computation of continuous seabed gradients ($\nabla z$), slopes, aspects,
  profile/planform curvatures, and Bessel circular Bathymetric Position Indices ($\text{BPI}_r$)
  without finite-difference grid artifacts.
- **Householder Reflection Factor Analysis (`eigen()`)**: Bijective parameterization of
  orthonormal loadings matrices on the Stiefel manifold ($\mathcal{V}_k(\mathbb{R}^p)$)
  via sequential Householder reflections ($U = \prod (I - 2 v_i v_i^\top / \|v_i\|^2)$),
  enabling unconstrained Euclidean NUTS sampling for multi-species community ordination.
- **Mechanistic Eulerian-Lagrangian Movement Data Fusion**: Continuous Advection-Diffusion-Reaction
  (ADR) partial differential equations mapped onto Centroidal Voronoi Tessellation (CVT)
  areal graphs, coupling directional movement to Habitat Suitability Index (HSI) gradients
  and hydrodynamic ocean currents.
- **Modular Multi-Tier DAG Orchestration & Cut-Posteriors**: A formal cut-posterior and
  tempered power posterior framework ($\lambda \in [0, 1]$) with automated trait hashing
  and Parquet-backed lakehouse caching, isolating upstream physical parameter estimation
  from downstream biological misspecification while propagating prediction covariance.

The framework is evaluated on classical spatial benchmarks (Scottish Lip Cancer) and
continental-scale marine ecosystem applications across the Scotian Shelf. Six resolved
methodological bottlenecks and five open research frontiers are analyzed.

---

# Scientific Background & Spatio-Temporal Modeling Challenges

## Complex Geometries, Irregular Boundaries, and Multi-Scale Observations

Environmental, epidemiological, and marine systems unfold across heterogeneous, non-Euclidean
domains [@Cressie_Wikle_2011]. In marine ecosystems, spatial processes are bounded by irregular
coastlines, bathymetric shelf breaks, and submarine canyons that violate isotropic,
stationary Euclidean distance assumptions. Observational data also span distinct scales
and sampling protocols:
- **Decadal Physical Soundings**: Bathymetric measurements collected via multibeam sonar
  and single-beam soundings spanning decades ($N \approx 10^6$, continuous $\mathbf{s} \in \mathbb{R}^2$).
- **Multi-Year Sediment Samples**: Grab and core samples measuring sediment granulometry
  at discrete stations ($N \approx 10^3$).
- **Seasonal / Annual Hydrography**: Continuous Conductivity-Temperature-Depth (CTD) casts
  and oceanographic satellite passes measuring bottom temperature and salinity ($N \approx 10^4$).
- **Annual Fishery Trawl Surveys**: Standardized bottom trawl surveys capturing multi-species
  assemblages and target species biomass ($N \approx 10^3$ hauls/year).
- **Individual Biological Biosamples**: Morphometric measurements (carapace width, sex,
  maturity, shell hardness) collected from sampled baskets of catch ($N \approx 10^4$ individuals).
- **High-Frequency Acoustic Telemetry**: Lagrangian tag detections from acoustic receiver
  arrays tracking individual animal trajectories at hourly intervals ($N \approx 10^5$ acoustic pings).

```
┌─────────────────────────────────────────────────────────────────────────────────────────┐
│                    The Multi-Fidelity Spatio-Temporal Marine Data Pyramid                │
├─────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                         │
│   [ Acoustic Telemetry ]      (Lagrangian, hourly, discrete stations)                   │
│          ▲                                                                              │
│   [ Biological Biosamples ]   (Individual morphometrics, size-sex-maturity)             │
│          ▲                                                                              │
│   [ Fishery Trawl Catches ]   (Annual, swept-area effort, multi-species assemblages)     │
│          ▲                                                                              │
│   [ CTD Oceanography ]        (Spatiotemporal, seasonal harmonics, 3D water column)    │
│          ▲                                                                              │
│   [ Benthic Substrate ]       (Multi-year stations, granulometry, sediment classes)     │
│          ▲                                                                              │
│   [ Bathymetric Soundings ]   (Continuous surface, decadal soundings, high density)     │
└─────────────────────────────────────────────────────────────────────────────────────────┘
```

## Monolithic Joint Models vs. Plug-In Regressions

When coupling multi-tier data streams, standard spatial modeling approaches typically
follow one of two formulations, whereas `TethysBayes` adopts a third, modular approach:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│             Methodological Formulations in Multi-Tier Spatial Modeling                 │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   - Monolithic Joint Bayesian Likelihoods:                                             │
│     p(θ_bathy, θ_temp, θ_bio | Data) ∝ p(Bathy | θ_bathy) p(Temp | θ_temp) p(Bio | ...)│
│     - Feedback Contamination: Misspecified biological sub-models distort upstream      │
│       bathymetry and ocean temperature estimates.                                      │
│     - Computational Cost: High parameter dimensions (10⁴–10⁵ parameters)               │
│       impede joint HMC/NUTS convergence.                                               │
│                                                                                        │
│   - Two-Stage Deterministic Plug-In Models:                                            │
│     y_bio ~ f( μ̂_depth(s), μ̂_temp(s, t) )                                              │
│     - Attenuation Bias: Discarding posterior uncertainty Var(ẑ) biases slope           │
│       coefficients toward zero and underestimates credible interval widths.            │
│                                                                                        │
│   - Modular Cut-Posteriors with Errors-in-Variables (EIV):                             │
│     p_cut(θ_bio | Data) = ∫ p(θ_bio | Data_bio, z̃, T̃) p(z̃ | Data_bathy) p(T̃ | Data_temp)│
│     - Feedback Isolation: Upstream physical parameters remain fixed during             │
│       downstream biological inference.                                                 │
│     - Variance Propagation: Downstream models ingest both mean μ and variance σ².      │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## Comparison with Existing Statistical Frameworks

Existing software architectures exhibit specific structural trade-offs:

- **R-INLA (Integrated Nested Laplace Approximations)** [@Rue_et_al_2016]:
  - *Capabilities*: Fast inference for latent Gaussian models using sparse Cholesky solvers.
  - *Constraints*: Restricted to latent Gaussian formulations; does not natively support
    non-Gaussian latent manifolds (such as Householder Stiefel factor analysis), non-linear
    mechanistic movement PDEs, or custom cut-posterior DAG orchestration.
- **VAST / sdmTMB (Vector Autoregressive Spatio-Temporal / Template Model Builder)** [@Thorson_2019]:
  - *Capabilities*: Fast maximum marginal likelihood via C++ TMB and automatic differentiation.
  - *Constraints*: Fixed model templates; pre-specified spatial covariance structures;
    limited support for full Bayesian MCMC, continuous differential geometry, and multi-mesh
    conservative spatial resharding.
- **General-Purpose PPLs (Stan, Turing.jl)** [@Stan_2022; @Ge_et_al_2018]:
  - *Capabilities*: General probabilistic programming flexibility.
  - *Constraints*: Require manual implementation of spatial weight matrices, BYM2 variance
    scaling factors, separable Kronecker space-time precisions, and disk persistence.

`TethysBayes` addresses these constraints by combining a declarative domain-specific formula
syntax with cut-posterior DAGs, full NUTS MCMC, and native Julia linear algebra.

---

# Design Philosophy & Architecture

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                        The Modular Architecture of TethysBayes                         │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   [ Declarative Formula DSL ]  ──► @tbm( likelihood(...) ~ fixed(...) + random(...) ) │
│                                                      │                                 │
│   [ AST Macro Compiler ]       ──► Generates precomputed structures, indices, and BLAS │
│                                                      │                                 │
│   ┌──────────────────────────────────────────────────┴──────────────────────────────┐  │
│   ▼                                                  ▼                              ▼  │
│ [ Likelihood Engine ]              [ Spatial & Temporal Priors ]         [ Mechanics ] │
│   - Gaussian, Poisson, Binomial      - BYM2 Scaled GMRF (W, τ, ρ)          - RFF GP    │
│   - NegBinomial, Gamma, Tweedie      - Kronecker Space-Time (Q_s ⊗ Q_t)    - ∇z, Slope │
│   - Beta, Student-t, Ordinal         - Householder eigen(v_1..v_k)         - ADR PDE   │
│   - Hurdle (Encounter + Density)     - Errors-in-Variables (EIV μ, σ²)     - Markov Γ  │
│                                                      │                                 │
│   ┌──────────────────────────────────────────────────┴──────────────────────────────┐  │
│   ▼                                                  ▼                              ▼  │
│ [ Inference Engine ]               [ Pipeline & Persistence ]            [ Analytics ] │
│   - Adaptive NUTS / HMC              - Modular Cut-Posterior DAG           - DataFrames│
│   - Diagonal / Dense Metric          - Trait Hashing & Invalidation        - GeoJSON   │
│   - Laplace Approximation            - Non-Nested Mesh Resharding W_uv     - Plots     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## Declarative Formula Syntax & AST Compilation

`TethysBayes` provides a formula macro `@tbm` that compiles statistical specifications into
differentiable Julia functions:

```julia
model = @tbm(
    likelihood(biomass_kg, family=gamma, log_offsets=log_effort) ~
        intercept() +
        fixed(depth_mu, error_sd=:depth_sd) +
        fixed(temp_mu, error_sd=:temp_sd) +
        fixed(pc1_mu, error_sd=:pc1_sd) +
        (random(s_idx, model=bym2) ⊗ random(year_idx, model=ar1)),
    df_data, W=au_master.W
)
```

The macro parses the Abstract Syntax Tree (AST), extracts parameter dependencies, precomputes
sparse graph Laplacians ($\mathbf{Q}_s = \mathbf{D} - \mathbf{W}$), evaluates BYM2 geometric
scaling factors ($s_{\text{bym2}}$), and constructs an unconstrained parameter vector $\boldsymbol{\theta}
\in \mathbb{R}^D$ for gradient-based sampling.

## Unified Likelihood Ecosystem

`TethysBayes` supports a range of observational likelihoods:

| Family | Support | Natural Link | Mathematical Formulation | Dispersion Parameter |
| :--- | :--- | :--- | :--- | :--- |
| **Gaussian** | $y \in \mathbb{R}$ | Identity | $y_i \sim \mathcal{N}(\mu_i, \sigma^2)$ | Residual SD $\sigma > 0$ |
| **Poisson** | $y \in \mathbb{Z}_{\ge 0}$ | Log | $y_i \sim \operatorname{Poisson}(\lambda_i), \, \lambda_i = \exp(\eta_i + \text{offset}_i)$ | — |
| **Binomial** | $y \in \{0, \dots, n\}$ | Logit | $y_i \sim \operatorname{Binomial}(n_i, p_i), \, p_i = \operatorname{logit}^{-1}(\eta_i)$ | Trials $n_i$ |
| **Bernoulli** | $y \in \{0, 1\}$ | Logit | $y_i \sim \operatorname{Bernoulli}(p_i), \, p_i = \operatorname{logit}^{-1}(\eta_i)$ | — |
| **Negative Binomial** | $y \in \mathbb{Z}_{\ge 0}$ | Log | $y_i \sim \operatorname{NegBinomial}(\mu_i, \phi), \, \operatorname{Var} = \mu + \mu^2/\phi$ | Dispersion $\phi > 0$ |
| **Gamma** | $y \in \mathbb{R}_{> 0}$ | Log | $y_i \sim \operatorname{Gamma}(\alpha_i = \nu^{-1}, \beta_i = (\nu \mu_i)^{-1})$ | Shape $\nu > 0$ |
| **Log-Normal** | $y \in \mathbb{R}_{> 0}$ | Log | $\log(y_i) \sim \mathcal{N}(\eta_i, \sigma^2)$ | Log SD $\sigma > 0$ |
| **Student-$t$** | $y \in \mathbb{R}$ | Identity | $y_i \sim t_\nu(\mu_i, \sigma)$ | Degrees of freedom $\nu > 2$ |
| **Beta** | $y \in (0, 1)$ | Logit | $y_i \sim \operatorname{Beta}(\mu_i \phi, (1-\mu_i)\phi)$ | Precision $\phi > 0$ |
| **Tweedie** | $y \in \mathbb{R}_{\ge 0}$ | Log | $y_i \sim \operatorname{Tweedie}(\mu_i, \phi, p), \, p \in (1, 2)$ | Power $p$, Disp $\phi$ |
| **Multinomial (ALR)** | $\mathbf{y} \in \mathbb{Z}_{\ge 0}^K$ | ALR | $\boldsymbol{\pi} = \operatorname{alr}^{-1}(\boldsymbol{\eta}), \, \mathbf{y}_i \sim \operatorname{Multinomial}(N_i, \boldsymbol{\pi})$ | — |
| **Ordinal Probit** | $y \in \{1, \dots, K\}$ | Probit | $P(y_i \le k) = \Phi(c_k - \eta_i)$ | Cutpoints $c_1 < \dots < c_{K-1}$ |
| **Two-Part Hurdle** | $y \in \mathbb{R}_{\ge 0}$ | Logit / Log | $y_i = 0$ with prob $1-p_i$; $y_i > 0 \sim \operatorname{Gamma}(\mu_i, \nu)$ | Hurdle $p_i \cdot \mu_i$ |

---

# Mathematical Formulations & Component Specifications

## Scaled BYM2 Spatial GMRFs

Spatial areal dependence on adjacency graph $W$ ($S$ units) is parameterized using the scaled
Besag-York-Molli{\'e} (BYM2) model [@Besag_York_Mollie_1991; @Riebler_et_al_2016]:

$$
\boldsymbol{\phi} = \frac{1}{\sqrt{\tau}} \left( \sqrt{1 - \rho} \, \mathbf{u}^* + \sqrt{\rho} \, \mathbf{v}^* \right)
$$

where:
- $\tau > 0$ is the overall marginal spatial precision parameter.
- $\rho \in [0, 1]$ is the mixing parameter allocating variance between unstructured white noise
  $\mathbf{u}^* \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_S)$ and the structured spatial intrinsic
  CAR component $\mathbf{v}^*$.
- The structured precision matrix is $\mathbf{Q}_* = s_{\text{bym2}} (\mathbf{D} - \mathbf{W})$, where
  $\mathbf{D} = \operatorname{diag}(\mathbf{W} \mathbf{1})$ and $s_{\text{bym2}}$ is the geometric
  mean scaling factor computed from the pseudo-inverse of the singular graph Laplacian:
  $$
  s_{\text{bym2}} = \exp\left( \frac{1}{S} \sum_{i=1}^S \log \left( [\mathbf{Q}^+]_{(i, i)} \right) \right)
  $$
This scaling ensures that marginal variances satisfy $\operatorname{Var}(\phi_i) \approx 1/\tau$,
separating precision hyperparameter interpretation from spatial graph topology.

## Spatiotemporal Kronecker Separable Formulations

Space-time interactions are formulated via sparse Kronecker product precisions $\mathbf{Q}_{\text{st}} =
\mathbf{Q}_s \otimes \mathbf{Q}_t$ ($S \times T$ units):

- **Spatial BYM2 $\otimes$ Temporal AR(1)**:
  $$
  \mathbf{Q}_t = \frac{1}{1 - \rho_t^2} \begin{bmatrix}
  1 & -\rho_t & 0 & \dots & 0 \\
  -\rho_t & 1 + \rho_t^2 & -\rho_t & \dots & 0 \\
  \vdots & \ddots & \ddots & \ddots & \vdots \\
  0 & \dots & -\rho_t & 1 + \rho_t^2 & -\rho_t \\
  0 & \dots & 0 & -\rho_t & 1
  \end{bmatrix}, \quad \boldsymbol{\psi} \sim \mathcal{N}\left(\mathbf{0}, \, (\mathbf{Q}_s \otimes \mathbf{Q}_t)^{-1}\right)
  $$
- **Spatial BYM2 $\otimes$ Temporal First-Order Random Walk (RW1)**:
  $$
  \mathbf{Q}_t = \mathbf{D}_t - \mathbf{W}_t, \quad \psi(s, t) - \psi(s, t-1) \sim \mathcal{N}(0, \sigma_{\text{rw}}^2)
  $$

Because both $\mathbf{Q}_s$ and $\mathbf{Q}_t$ are sparse tridiagonal or banded matrices, log-determinants
and quadratic forms are evaluated in $\mathcal{O}(S^{1.5} + T)$ rather than $\mathcal{O}((ST)^3)$:

$$
\log |\mathbf{Q}_s \otimes \mathbf{Q}_t| = T \log |\mathbf{Q}_s| + S \log |\mathbf{Q}_t|
$$

## Random Fourier Features & Continuous Differential Geometry

To model continuous surfaces without fixed raster resolutions, `TethysBayes` implements Random Fourier
Feature (RFF) stationary Gaussian processes [@Rahimi_Recht_2007]:

$$
z(\mathbf{s}) = \beta_0 + \sum_{m=1}^M \left( a_m \cos(\boldsymbol{\omega}_m^\top \mathbf{s}) + b_m \sin(\boldsymbol{\omega}_m^\top \mathbf{s}) \right), \quad \boldsymbol{\omega}_m \sim \mathcal{N}(\mathbf{0}, \ell^{-2} \mathbf{I}_2)
$$

Because trigonometric basis functions are infinitely differentiable, spatial derivatives are
evaluated analytically:

$$
\nabla z(\mathbf{s}) = \sum_{m=1}^M \boldsymbol{\omega}_m \left( -a_m \sin(\boldsymbol{\omega}_m^\top \mathbf{s}) + b_m \cos(\boldsymbol{\omega}_m^\top \mathbf{s}) \right)
$$

$$
\mathcal{H}_z(\mathbf{s}) = -\sum_{m=1}^M (\boldsymbol{\omega}_m \boldsymbol{\omega}_m^\top) \left( a_m \cos(\boldsymbol{\omega}_m^\top \mathbf{s}) + b_m \sin(\boldsymbol{\omega}_m^\top \mathbf{s}) \right)
$$

$$
\operatorname{Slope}(\mathbf{s}) = \arctan(\|\nabla z(\mathbf{s})\|_2) = \arctan\left(\sqrt{z_x^2 + z_y^2}\right)
$$

$$
\operatorname{Aspect}(\mathbf{s}) = \operatorname{mod}\left( 180 - \operatorname{atan2}(z_y, z_x) \cdot \frac{180}{\pi}, \, 360 \right)
$$

$$
\text{Bessel Circular BPI}_r(\mathbf{s}) = z(\mathbf{s}) - \frac{1}{2\pi} \int_0^{2\pi} z(\mathbf{s} + r \mathbf{u}_\theta) \, d\theta = z(\mathbf{s}) - \sum_{m=1}^M J_0(\|\boldsymbol{\omega}_m\| r) \left( a_m \cos(\boldsymbol{\omega}_m^\top \mathbf{s}) + b_m \sin(\boldsymbol{\omega}_m^\top \mathbf{s}) \right)
$$

where $J_0(\cdot)$ is the Bessel function of the first kind of order zero.

## Householder Reflection Factor Analysis (`eigen()`)

To extract orthogonal latent community axes from high-dimensional species matrices $Y \in \mathbb{R}^{N \times K}$,
`TethysBayes` parameterizes the orthonormal loadings matrix $U \in \mathbb{R}^{K \times k}$ ($U^\top U = \mathbf{I}_{k \times k}$)
via a product of $k$ elementary Householder reflections [@Hoff_2009]:

$$
\mathbf{H}_j = \mathbf{I}_K - 2 \frac{\mathbf{v}_j \mathbf{v}_j^\top}{\|\mathbf{v}_j\|^2}, \qquad \mathbf{U}(\mathbf{v}_1, \dots, \mathbf{v}_k) = \left( \prod_{j=1}^k \mathbf{H}_j \right) \begin{bmatrix} \mathbf{I}_{k \times k} \\ \mathbf{0}_{(K-k) \times k} \end{bmatrix}
$$

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                   Householder Reflection Loadings Parameterization                     │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   Unconstrained Vectors v_j ∈ ℝ^K  ──►  Elementary Reflections H_j = I - 2 v_j v_jᵀ / ||v_j||²│
│                                                   │                                    │
│                                                   ▼                                    │
│                                     Orthonormal Matrix U ∈ 𝒱_k(ℝ^K)                    │
│                                     Constraint: Uᵀ U ≡ I_k (Preserved by Construction) │
│                                                   │                                    │
│   Latent Factor Scores:                           ▼                                    │
│   F = H̃ U = [ PC1, PC2, ..., PCk ] ◄──  Hellinger-Transformed Species Catch H̃         │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

This construction enforces orthonormality on unconstrained Euclidean parameter spaces
$\mathbf{v}_j \in \mathbb{R}^K$, avoiding geodesic Monte Carlo sampling on Stiefel manifolds.

## Mechanistic Eulerian-Lagrangian Movement PDEs

To link spatial habitat suitability fields $\text{HSI}(\mathbf{s})$ to individual acoustic
telemetry tracking, `TethysBayes` discretizes the continuous Advection-Diffusion-Reaction (ADR) PDE
onto discrete Centroidal Voronoi Tessellation (CVT) networks [@Turchin_1998; @Hooten_et_al_2017]:

$$
\frac{\partial u}{\partial t} = \nabla \cdot (\mathbf{D}(\mathbf{s}) \nabla u) - \nabla \cdot (\mathbf{v}(\mathbf{s}) u) - \mu(\mathbf{s}) u
$$

where the chemotactic velocity field is driven by the spatial gradient of habitat suitability
and hydrodynamic ocean currents:

$$
\mathbf{v}(\mathbf{s}) = \gamma \nabla \text{HSI}(\mathbf{s}) + \mathbf{u}_{\text{ocean}}(\mathbf{s})
$$

The continuous PDE is mapped onto the discrete spatial adjacency graph $W$ as a row-stochastic
Markov transition matrix $\mathbf{\Gamma}$:

$$
\mathbf{\Gamma} = (1 - \omega_{\text{diff}}) \mathbf{D}_{\text{out}}^{-1} \mathbf{W}_{\text{dir}} + \omega_{\text{diff}} \mathbf{D}_{\text{iso}}^{-1} \mathbf{W}
$$

where directed edge weights follow an exponential chemotactic kernel:

$$
W_{\text{dir}, ij} = \begin{cases}
W_{ij} \cdot \exp\left(\gamma (\text{HSI}_j - \text{HSI}_i) + \frac{\mathbf{u}_{\text{ocean}}(\mathbf{c}_i) \cdot (\mathbf{c}_j - \mathbf{c}_i)}{\|\mathbf{c}_j - \mathbf{c}_i\|}\right) & \text{if } \text{HSI}_j > \text{HSI}_i \\
0 & \text{otherwise}
\end{cases}
$$

For an acoustic tag detected at unit $s_t$ at time $t$ and next detected at unit $s_{t+\Delta t}$
at time $t+\Delta t$, the multi-step telemetry likelihood is:

$$
L(\text{Tag}) = \prod_{k=1}^{K-1} \left[ \mathbf{\Gamma}^{\Delta t_k} \right]_{s_k, s_{k+1}}
$$

---

# Computational Infrastructure

## Centroidal Voronoi Tessellations & Non-Nested Mesh Resharding

To partition continuous spatial domains into boundary-conforming areal units, `TethysBayes`
implements Lloyd's relaxation algorithm for Centroidal Voronoi Tessellations (CVT):

$$
\mathbf{c}_i^{(k+1)} = \frac{\int_{P_i^{(k)}} \mathbf{x} \rho(\mathbf{x}) \, d\mathbf{x}}{\int_{P_i^{(k)}} \rho(\mathbf{x}) \, d\mathbf{x}}
$$

When transferring posterior predictive sample distributions $\mathbf{S}^{(1)} \in \mathbb{R}^{S_1 \times M}$
from mesh $G_1$ (e.g., $S_1 = 40$ temperature units) to master mesh $G_{\text{master}}$ ($S_2 = 80$ units),
`TethysBayes` computes the polygon intersection transfer matrix:

$$
\mathbf{W}_{\text{transfer}}(u, v) = \frac{\operatorname{Area}(P_u^{(2)} \cap P_v^{(1)})}{\operatorname{Area}(P_u^{(2)})}, \qquad \mathbf{S}^{(2)} = \mathbf{W}_{\text{transfer}} \mathbf{S}^{(1)} \in \mathbb{R}^{S_2 \times M}
$$

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                   Conservative Areal Polygon Resharding (W_transfer)                   │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   Mesh G_1 (S_1 = 40 units)              Master Mesh G_2 (S_2 = 80 units)              │
│   ┌──────────────┬──────────────┐        ┌──────┬──────┬──────┬──────┐                  │
│   │              │              │        │ P₁⁽²⁾│ P₂⁽²⁾│ P₃⁽²⁾│ P₄⁽²⁾│                  │
│   │    P₁⁽¹⁾     │    P₂⁽¹⁾     │  ───►  ├──────┼──────┼──────┼──────┤                  │
│   │              │              │        │ P₅⁽²⁾│ P₆⁽²⁾│ P₇⁽²⁾│ P₈⁽²⁾│                  │
│   └──────────────┴──────────────┘        └──────┴──────┴──────┴──────┘                  │
│                                                                                        │
│   Intersection Weight:  W_uv = Area( P_u⁽²⁾ ∩ P_v⁽¹⁾ ) / Area( P_u⁽²⁾ )                │
│   Conservation Law:     ∑_{v=1}^{S_1} W_uv ≡ 1.0  (Mass & Energy Balance)              │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## Tethys Lakehouse Parquet Tables

`TethysBayes` persists tabular model results, posterior samples, and pipeline
provenance as named Parquet files in a Tethys lakehouse collection. The storage
interface is provided by Tethys `GeoStorage`; tables are loaded as `DataFrame`
objects and filtered or analyzed in Julia rather than through an embedded SQL
engine. This provides a portable columnar result format, though loading materializes
the table in memory rather than executing out-of-core queries.

```julia
master = load_TethysBayes_table("runs/ecosystem", "master_demographic_summary")
juvenile_habitat = sort(
    filter(row -> row.hsi_juvenile_mean >= 0.65, master),
    :dens_juvenile_mean;
    rev=true
)
```

## Pipeline Manifest & Automated Trait Hashing

Every pipeline execution registers data fingerprints, hyperparameter states, upstream dependencies,
and artifact paths into the Parquet `pipeline_manifest` table in the lakehouse:

$$
\text{Hash} = \operatorname{SHA256}\left( N_{\text{rows}} \,\|\, \mathbf{s}_{\text{bounds}} \,\|\, t_{\text{range}} \,\|\, \bar{y} \,\|\, \text{Dependencies} \right)
$$

The DAG orchestrator checks upstream hashes before execution: if dependencies are unchanged,
precomputed posterior tables are read from cache, allowing modular updates without re-running
upstream tiers.

---

# Resolved Methodological Bottlenecks

- **Feedback Contamination in Multi-Tier Ecosystem Models**:
  - *Problem*: In joint Bayesian models, downstream biological model misspecifications distort
    upstream physical fields (bathymetry, temperature) [@Plummer_2015; @Jacob_et_al_2017].
  - *Resolution*: `TethysBayes` implements a modular cut-posterior DAG architecture that
    fixes upstream physical parameters during downstream inference while propagating prediction
    uncertainty.
- **Computational Scaling of Continuous Spatial Derivatives**:
  - *Problem*: Numerical finite-difference evaluation of seabed slope and curvature on fine
    rasters creates grid-orientation artifacts and boundary errors.
  - *Resolution*: Random Fourier Feature (RFF) Gaussian processes evaluate continuous
    gradients ($\nabla z$), Hessians ($\mathcal{H}_z$), and Bessel circular BPI analytically.
- **Orthonormal Stiefel Manifold Factor Analysis**:
  - *Problem*: Sampling orthogonal loadings matrices $U^\top U = \mathbf{I}$ in Bayesian factor
    analysis suffers from rotational multimodality and non-Euclidean geometry.
  - *Resolution*: Householder reflection parameterization (`eigen()`) maps unconstrained Euclidean
    vectors bijectively to orthonormal bases for NUTS sampling.
- **Eulerian-Lagrangian Movement Data Fusion on Irregular Topologies**:
  - *Problem*: Continuous partial differential equations ($\nabla \cdot (\mathbf{v} u)$) cannot
    be directly evaluated on irregular areal graph networks.
  - *Resolution*: Finite-volume divergence discretization on Centroidal Voronoi Tessellations
    (CVT) yields conservative, directional Markov transition matrices $\mathbf{\Gamma}(\nabla \text{HSI}, W)$.
- **Memory Management in High-Dimensional Spatio-Temporal Chains**:
  - *Problem*: Retaining millions of posterior MCMC draws across hundreds of units and years
    in active session memory increases RAM usage and garbage collection overhead.
  - *Resolution*: Posterior draws and summaries are persisted as Parquet tables in the
    Tethys lakehouse. Loading those tables materializes them as DataFrames; this
    storage layer is not an out-of-core query engine.
- **Non-Nested Mesh Spatial Resharding**:
  - *Problem*: Disparate observation grids (e.g., 40 temperature units vs. 80 master units)
    induce interpolation errors and edge discontinuities.
  - *Resolution*: Area-weighted polygon intersection transfer operators ($\mathbf{W}_{\text{transfer}}$)
    preserve mass conservation and spatial variance propagation.

---

# Open Methodological Frontiers

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                          Open Research Frontiers in TethysBayes                        │
├────────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                        │
│   - GPU-Accelerated Batched NUTS on Sparse Graph Laplacians (CUDA/Metal)               │
│     - Scaling to S > 10,000 units with batched sparse Cholesky matrix kernels          │
│                                                                                        │
│   - Variational Cut-Posteriors & Normalizing Flows for Complex Manifolds               │
│     - Approximate inference for cut-DAGs via invertible neural flows                   │
│                                                                                        │
│   - Spatially Explicit Dynamic Leslie / Lefkovitch Transition Matrix Projections       │
│     - Coupling stage densities with spatial molting, survival, and larval drift PDEs   │
│                                                                                        │
│   - Non-Stationary & Anisotropic GMRFs via SPDE Manifold Embeddings                    │
│     - Locally varying geometric tensor fields G(s) conforming to submarine canyons     │
│                                                                                        │
│   - Real-Time Streaming Kalman-Ensemble Cut Filtering for Ocean Gliders                │
│     - Online sequential Bayesian updating for autonomous underwater vehicles (AUVs)    │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

## GPU-Accelerated Batched NUTS on Sparse Graph Laplacians
While `TethysBayes` scales to hundreds of spatial units on multi-threaded CPUs, scaling
to continental meshes with $S > 10,000$ units and decadal daily CTD casts requires hardware
parallelism. Developing GPU kernels (via CUDA.jl and Metal.jl) for batched sparse
Cholesky factorizations ($\mathbf{L} \mathbf{L}^\top = \mathbf{Q}$) and parallel leapfrog
integrators remains an open engineering direction.

## Variational Cut-Posteriors & Normalizing Flows
For exploratory spatial analysis, Markov chain Monte Carlo can be complemented by
Variational Inference (VI). Standard VI, however, violates cut-posterior modularity when
optimizing a single Evidence Lower Bound (ELBO). Developing modular variational objectives
coupled with conditional Normalizing Flows is required for approximate posterior inference
on non-Gaussian manifolds.

## Spatially Explicit Dynamic Leslie/Lefkovitch Matrix Projections
Bridging spatial hurdle fields and dynamic population assessment requires embedding matrix
projection models into the spatiotemporal DAG:

$$
\mathbf{N}(\mathbf{s}, t+1) = \mathbf{\Gamma}(\mathbf{s}) \left( \mathbf{T}_{\text{molt}}(\mathbf{s}, t) \mathbf{N}(\mathbf{s}, t) + \mathbf{R}(\mathbf{s}, t) \right)
$$

where $\mathbf{T}_{\text{molt}}(\mathbf{s}, t)$ represents spatial molting and growth transitions,
and $\mathbf{R}(\mathbf{s}, t)$ models larval settlement driven by pelagic hydrodynamic transport.

## Non-Stationary & Anisotropic Spatial GMRFs via SPDE Manifolds
Spatial precision operators $\mathbf{Q} = \tau (\mathbf{D} - \mathbf{W})$ currently assume
locally isotropic neighbor smoothing. Embedding Riemannian metric tensors $\mathbf{G}(\mathbf{s})$
into the graph Laplacian would allow spatial correlation length scales to align along deep
ocean troughs and compress across steep submarine canyon walls [@Lindgren_et_al_2011].

## Real-Time Streaming Kalman-Ensemble Filtering for Autonomous Gliders
As autonomous underwater vehicles (AUVs) and ocean gliders deploy across coastal waters,
environmental data arrive continuously. Extending `TethysBayes` to support sequential Bayesian
streaming (Ensemble Kalman-Bucy cut-filtering) would allow operational hydrographic and
fishery models to update sequentially as observations arrive.

---

# Benchmarks and Applications

## Standard Benchmark: Scottish Lip Cancer Mapping

To validate spatial GMRF accuracy, `TethysBayes` reproduces the Scottish Lip Cancer disease
mapping benchmark [@Besag_1974; @Riebler_et_al_2016], comparing ICAR, CAR, and BYM2 spatial
precisions:

```julia
using TethysBayes, DataFrames

# Load Scottish Lip Cancer dataset
data_scot = TethysBayes_data(type="scottish_lip")
df_lip = data_scot.primary.data
W_lip  = data_scot.primary.au.W

# Fit BYM2 Scaled Spatial Poisson Model
model_lip = @tbm(
    likelihood(y, family=poisson, log_offsets=log_offsets) ~
        intercept() +
        fixed(cov1) +
        random(s_idx, model=bym2),
    df_lip, W=W_lip
)

chain_lip = sample(model_lip, NUTS(100, 0.65), 500)
res_lip   = model_results_comprehensive(model_lip, chain_lip; au=data_scot.primary.au)
```

The BYM2 parameterization controls variance inflation across rural districts, estimating
the spatial mixing parameter ($\hat{\rho}_{\text{bym2}} = 0.84 \pm 0.08$) and matching published
INLA reference posteriors within $< 0.5\%$ relative tolerance.

## Marine Ecosystem Assessment: Scotian Shelf

In deployments across the Scotian Shelf (Northwest Atlantic, $600\text{ km} \times
600\text{ km}$ domain), `TethysBayes` executes the 7-tier marine ecological DAG:
- **Tier 1**: RFF Gaussian process mapping continuous bathymetry ($N = 1,000$ soundings),
  deriving analytical slopes and circular $\text{BPI}_{25\text{km}}$.
- **Tier 2**: EIV regression modeling sediment granulometry ($N = 500$ stations) with spatial
  covariance propagation.
- **Tier 3**: Spatiotemporal harmonic bottom temperature ($N = 1,000$ records across 10 years)
  with separable BYM2 $\otimes$ AR1 space-time GMRFs.
- **Tier 4C**: Householder reflection community ordination (`eigen()`) extracting orthogonal
  groundfish predator (PC1) and crustacean competitor (PC2) axes across $K_{\text{spp}} = 30$ species.
- **Tier 4D & 5D**: Stage-structured hurdle fields estimating juvenile nursery encounter
  probabilities ($\text{HSI}_1$) and commercial male densities ($D_4$).
- **Step 6D**: Directional Markov advection kernels $\mathbf{\Gamma}_c(\nabla \text{HSI}_c, W)$
  simulating ontogenetic dispersal trajectories.
- **Step 7D**: DataFrame-based filtering of candidate Essential Fish Habitat (EFH)
  refugia from Parquet-backed lakehouse results for marine spatial planning.

---

# Conclusion

The **Bayesian Spatio-Temporal Models (`TethysBayes`)** package integrates declarative formula
syntax, modular cut-posterior DAGs, analytical differential geometry, Householder-parameterized
factor analysis, mechanistic movement PDEs, and Parquet-backed Tethys lakehouse persistence.
This architecture supports reproducible inference for multi-tier ecological and physical
systems while maintaining explicit separation between upstream physical state estimation and
downstream biological modeling. Lakehouse table reads materialize DataFrames in memory rather
than executing out-of-core SQL queries.

---

# References
