# Modelling the Bathymetry of the Scotian Shelf, Canada

## Introduction

Ecological and oceanographic analyses frequently require continuous predictions of physical and environmental features across broad spatial domains. The Scotian Shelf, off the coast of Nova Scotia, Canada, is a continental submarine plateau supporting demersal fish, benthic invertebrates, and marine mammals. Characterizing the seabed topography (bathymetry) of this domain provides physical boundary conditions and covariates—such as depth, seabed slope, aspect, curvature, and Bathymetric Position Index (BPI)—for habitat suitability and population dynamics models.

This document has two primary objectives:
- To demonstrate the specification and estimation of spatial bathymetric models in Julia using `TethysBayes`.
- To compare the mathematical properties, computational complexity, and predictive performance of continuous, spectral, and discrete areal spatial models.

The comparison evaluates discrete areal Gaussian Markov Random Fields (BYM2, Leroux, ICAR, SPDE) alongside continuous and spectral formulations (Random Fourier Features, Thin Plate Regression Splines, Penalized B-Splines, Nearest Neighbor Gaussian Processes, Sparse Gaussian Processes, Local Adaptive smoothing, and geostatistical kriging) using root mean squared error (RMSE), Pearson correlation ($r$), effective sample size (ESS), $\hat{R}$, and the Widely Applicable Information Criterion (WAIC).

## Setup

```julia
workdir = pwd()
mkpath(workdir)
cd(workdir)

using Pkg
Pkg.activate(workdir)
Pkg.instantiate()

TethysBayes_location = pwd()
include(joinpath(TethysBayes_location, "src", "TethysBayes.jl"))
using .TethysBayes
```

## Data

The primary bathymetric soundings derive from the Canadian Hydrographic Service (CHS), supplemented by Department of Fisheries and Oceans Canada (DFO) Ecosystem Research Vessel (RV) surveys and snow crab scientific trawl surveys.

A regional subset of the Scotian Shelf bathymetry dataset is loaded below, where `plon` and `plat` denote planar projected coordinates in kilometers and `z` denotes depth in meters:

```julia
using RData, DataFrames

data_location = normpath(joinpath(@__DIR__, "..", ".."))
fn = joinpath(data_location, "data", "scotian_shelf_bathymetry_subset.rda")
df_bathy = RData.load(fn)["bathy"]
```

## Spatial Modeling Formulations

The spatial methods implemented in `TethysBayes` fall into four structural categories:
- Geostatistical interpolation: Ordinary and universal kriging
- Continuous basis and process models: Random Fourier Features (`rff`), Thin Plate Regression Splines (`tps`), Penalized B-Splines (`pspline`), Nearest Neighbor Gaussian Processes (`nngp`), exact Gaussian Processes (`gp`), Sparse Gaussian Processes (`sparsegp`), and Adaptive Smooth models (`adaptivesmooth`)
- Areal and mesh-based Gaussian Markov Random Fields: Stochastic Partial Differential Equation Matérn fields (`spde`), Leroux (`leroux`), Intrinsic Conditional Autoregressive (`icar`), and scaled Besag-York-Mollié (`bym2`)
- Frequency and multi-resolution models: Fast Fourier Transform (`rff`), Spectral Gaussian Processes (`spectralgp`), and Wavelet Gaussian Processes (`waveletgp`)

### Geostatistical Kriging

Kriging provides a classical geostatistical baseline by treating the bathymetric surface as a realization of a Gaussian random field with an empirical variogram or covariance kernel. Standard kriging requires solving a dense linear system of dimension $N$, which scales at $\mathcal{O}(N^3)$ in computation and $\mathcal{O}(N^2)$ in memory, limiting direct application on large point clouds without local neighborhood truncation.

```julia
using TableTransforms, CategoricalArrays, CoordRefSystems, GeoTables, GeoStats, CairoMakie
using LinearAlgebra
import CairoMakie as Mke

TethysBayes_location = pwd()
include(joinpath(TethysBayes_location, "src", "kriging.jl"))

results = compute_kriging(df_bathy)
plot_kriging(results)
```

### Bayesian Spatial Models in `TethysBayes`

The `@tbm` formula interface specifies continuous and discrete spatial random effects using the observed projected coordinates (`plat`, `plon`) or tessellated areal unit indices (`s_idx`):

```julia
# Local adaptive clustered spatial GMRF
m_localadaptive = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = localadaptive, n_clusters = 8),
    df_bathy
)

# Random Fourier Features (RFF) spectral approximation
m_rff = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = rff, n_features = 30),
    df_bathy
)

# Thin Plate Regression Splines (TPS)
m_tps = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = tps, k = 40),
    df_bathy
)

# Penalized B-Splines (PSpline)
m_pspline = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = pspline, n_knots = 15),
    df_bathy
)

# Nearest Neighbor Gaussian Process (NNGP)
m_nngp = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = nngp, n_neighbors = 15),
    df_bathy
)

# Exact Gaussian Process (O(N^3) complexity; restricted to small subsets)
# m_gp = @tbm(
#     likelihood(z) ~ intercept() + random(plat, plon, model = gp),
#     df_bathy
# )

# Stochastic Partial Differential Equation (SPDE) Matern Field on AVT mesh
au = assign_spatial_units(df_bathy, area_method = :avt, target_units = 500)
df_bathy.s_idx = au.assignments

spatial_graph_plot(au = au, title = "Spatial Units")

m_spde = @tbm(
    likelihood(z) ~ intercept() + random(s_idx, model = spde, W = au.W),
    df_bathy
)

# Sparse Gaussian Process via inducing points (FITC / Predictive Process)
m_sparsegp = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = sparsegp, n_inducing = 100),
    df_bathy
)

# Adaptive Smooth Nonparametric Model for abrupt shelf-break transitions
m_adaptive = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = adaptivesmooth),
    df_bathy
)

# Spectral Gaussian Process (frequency-domain representation)
# m_spectralgp = @tbm(
#     likelihood(z) ~ intercept() + random(plat, plon, model = spectralgp, n_components = 32),
#     df_bathy
# )

# Wavelet Gaussian Process (localized multi-resolution basis)
# m_waveletgp = @tbm(
#     likelihood(z) ~ intercept() + random(plat, plon, model = waveletgp, levels = 4),
#     df_bathy
# )

# Higher-dimension Random Fourier Feature basis
m_fft = @tbm(
    likelihood(z) ~ intercept() + random(plat, plon, model = rff, n_features = 40),
    df_bathy
)

# Discrete Areal GMRF Models (Leroux, ICAR, BYM2)
m_leroux = @tbm(
    likelihood(z) ~ intercept() + random(s_idx, model = leroux, W = au.W),
    df_bathy
)

m_icar = @tbm(
    likelihood(z) ~ intercept() + random(s_idx, model = icar, W = au.W),
    df_bathy
)

m_bym2 = @tbm(
    likelihood(z) ~ intercept() + random(s_idx, model = bym2, W = au.W),
    df_bathy
)
```

### Parameter Estimation and Topographic Derivatives

Models can be estimated via Hamiltonian Monte Carlo (`NUTS`), Maximum A Posteriori (`maximum_a_posteriori`), Maximum Likelihood (`maximum_likelihood`), or Variational Inference (`vi`). Once fitted, `TethysBayes_surface_derivatives` evaluates continuous analytical gradients, slopes, profile/planform curvatures, and circular Bathymetric Position Indices ($\text{BPI}_r$).

```julia
m = m_rff

# Markov Chain Monte Carlo sampling
os = get_optimal_sampler(m)
chn = TethysBayes_sample(m, os, 100; progress = true)
res = model_results_comprehensive(m, chn)
res.metrics.waic

# Maximum Likelihood point estimation
res_opt = maximum_likelihood(m, LBFGS())
res = model_results_comprehensive(m, res_opt, df_bathy, au, n_samples = 100)
res.metrics.waic

# Maximum A Posteriori (MAP) point estimation
res_map = maximum_a_posteriori(m, LBFGS())
res = model_results_comprehensive(m, res_map, df_bathy, au)
res.metrics.waic

# Variational Inference (VI)
max_iters = 1000
q_init = q_fullrank_gaussian
chn_vi = vi(
    m, q_init, max_iters, adtype = AutoForwardDiff(),
    show_progress = true; optimizer = LBFGS()
)
res = model_results_comprehensive(m, chn_vi, df_bathy, au)
res.metrics.waic

# Diagnostic plots and analytical surface derivatives
plts = TethysBayes_plots(res; data = df_bathy, au = au)

coords = DataFrame(
    s_x = [c[1] for c in au.centroids],
    s_y = [c[2] for c in au.centroids]
)
derivs = TethysBayes_surface_derivatives(m, chn, coords; radii = [10.0, 25.0])
res_df = DataFrame(derivs.metrics)

res_bathy = DataFrame(
    unit_id     = 1:au.n_units,
    pred_mean   = res_df.summary.z_mean,
    pred_sd     = res_df.summary.z_sd,
    slope_mean  = res_df.summary.slope_mean,
    slope_sd    = res_df.summary.slope_sd,
    curv_mean   = res_df.summary.profile_curv_mean,
    bpi_10_mean = res_df.summary.bpi_r10_0_mean
)

write_tier_table!(db_path, res_bathy, "tier1_depth_predictions")
```

---

## Appendix: Model Selection Guide for Bathymetric Mapping

Based on the mathematical structure of the component models in `TethysBayes` and their empirical scaling on marine elevation soundings, this guide summarizes the trade-offs among candidate spatial representations for bathymetric mapping.

### Summary Comparison Table

| Model | Component Type | Domain Type | Complexity per MCMC Step | Topographic Derivatives (Slope, BPI) | Key Characteristics for Bathymetry |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Thin Plate Spline (`tps`)** | Reduced-Rank RBF | Continuous $\mathbb{R}^2$ | $\mathcal{O}(N \cdot k)$ ($k \approx 30\text{--}60$) | Analytical | Rotationally invariant bending energy penalty; smooth continuous relief |
| **Random Fourier Features (`rff`)** | Spectral GP Projection | Continuous $\mathbb{R}^2$ | $\mathcal{O}(N \cdot D)$ ($D \approx 30\text{--}60$) | Analytical | Linear scaling on large point clouds; orthogonal frequency sampling |
| **SPDE Matérn (`spde`)** | GMRF on Mesh/Graph | Triangulated / Areal Mesh | $\mathcal{O}(U^{1.5})$ ($U \approx 500\text{--}2000$ units) | Discrete / Mesh Gradients | Boundary-conforming; prevents smoothing across islands and peninsulas |
| **Multi-Fidelity Cascade (`transfer` / `nested`)** | Hierarchical Multi-Model | Continuous or Compound | Depends on tiers | Inherited from sub-models | Fuses coarse regional grids (GEBCO/altimetry) with localized multibeam surveys |
| **Penalized B-Splines (`pspline`)** | Tensor B-Spline | Continuous $\mathbb{R}^2$ | $\mathcal{O}(N \cdot K)$ | Analytical | Computationally stable tensor basis; coordinate-axis aligned |
| **Local Adaptive (`localadaptive`)** | Clustered Leroux GMRF | Spatial Units ($U$) | $\mathcal{O}(U \cdot k_{\text{clust}})$ | Discrete Unit Differencing | Accommodates non-stationary variance at shelf breaks and trench margins |

---

### Primary Candidate Models for Continuous and Boundary-Conforming Bathymetry

#### Thin Plate Regression Splines (`tps`)
- **Mathematical rationale**:
  Bathymetric surfaces represent continuous physical elevation fields where minimizing the thin-plate bending energy functional ($\iint [f_{xx}^2 + 2f_{xy}^2 + f_{yy}^2] \, dx \, dy$) provides a smooth interpolant without directional preference.
  - Unlike tensor-product splines, `tps` is rotationally invariant, modeling obliquely oriented submarine canyons and ridges without grid-axis bias.
  - Because the basis is twice continuously differentiable, spatial gradients (slope, aspect), surface curvature (Hessians), and multi-scale Bathymetric Position Index (BPI) evaluate analytically across the domain.
- **Computational scaling**:
  The $N \times k$ basis matrix ($k \approx 40$ knots placed via $k$-means) is precomputed prior to MCMC sampling. The sampler updates only the $k$ basis coefficients and smoothing penalty scale $\sigma_{\text{tps}}$.
- **Specification**:
  ```julia
  m_tps = @tbm(
      likelihood(z) ~ intercept() + random(
          plon, plat,
          model = tps,
          nbins = 40,
          method = :spectral
      ),
      df_bathy
  )
  ```

#### Random Fourier Features (`rff`)
- **Mathematical rationale**:
  RFF approximates a stationary Gaussian process (e.g., Matérn-3/2 or Squared Exponential) via Bochner's theorem by projecting coordinates $(\text{plon}, \text{plat})$ onto a spectral basis:
  $$\phi(x) = \sqrt{\frac{2}{D}} \left[ \cos(\omega_1^\top x + b_1), \dots, \cos(\omega_D^\top x + b_D) \right]$$
  - Orthogonal frequency sampling (`sampling = :orthogonal`) reduces Monte Carlo kernel approximation variance relative to independent random features.
  - Reduces an $\mathcal{O}(N^3)$ Gaussian process to an $\mathcal{O}(N \cdot D)$ linear basis projection, scaling to $10^4\text{--}10^5$ soundings.
- **Specification**:
  ```julia
  m_rff = @tbm(
      likelihood(z) ~ intercept() + random(
          plon, plat,
          model = rff,
          n_features = 40,
          kernel = "matern32",
          sampling = :orthogonal,
          method = :fixed
      ),
      df_bathy
  )
  ```

#### SPDE Matérn Field (`spde`)
- **Mathematical rationale**:
  Approximates the stochastic Helmholtz equation $(\kappa^2 - \Delta)^{\alpha/2} u(s) = \mathcal{W}(s)$ over an adjacency graph $W$ or polygonal mesh (generated via `assign_spatial_units(..., area_method = :avt)`).
  - Standard Euclidean Gaussian processes smooth across land barriers such as peninsulas and islands. The graph-based SPDE formulation restricts spatial correlation to connected water paths defined by the mesh topology.
  - The precision matrix $Q(\kappa, \sigma)$ is sparse ($\mathcal{O}(U)$ non-zero entries for $U$ units).
- **Specification**:
  ```julia
  au = assign_spatial_units(df_bathy, area_method = :avt, target_units = 500)
  df_bathy.s_idx = au.assignments

  m_spde = @tbm(
      likelihood(z) ~ intercept() + random(s_idx, model = spde, W = au.W),
      df_bathy
  )
  ```

#### Multi-Fidelity Cascading Model (`transfer` / `nested`)
- **Mathematical rationale**:
  Bathymetric compilations often combine two data classes:
  - Coarse regional grids (e.g., satellite altimetry or GEBCO) covering the entire offshore domain.
  - High-density localized soundings (e.g., multibeam sonar or acoustic trawl sounders).
  A multi-fidelity specification estimates the broad regional trend using a continuous basis (`tps` or `rff`) and transfers the predicted field into the local sounding likelihood across depth strata or oceanographic regions (`strata = [:region, :depth_stratum]`).
- **Specification**:
  ```julia
  cfg = TethysBayes_config(
      :primary => (
          formula = "likelihood(z_survey) ~ 1 + transfer(:coarse)",
          data    = df_high_res
      ),
      :coarse => (
          formula = "likelihood(z_coarse) ~ 1 + " *
                    "random(plon, plat, model = tps, nbins = 30)",
          data    = df_regional_gebco,
          strata  = :region,
          coupling = :additive
      )
  )
  ```

---

### Secondary Models for Specific Topographic Regimes

- **Local Adaptive Model (`localadaptive`)**:
  - Combines $k$-means spatial clustering with a Leroux GMRF precision matrix.
  - Useful when the bathymetry exhibits abrupt structural gradients (such as the continental shelf break where depth transitions from $\sim 200\,\text{m}$ to $> 2000\,\text{m}$ over a narrow margin).
  - Requires specifying the cluster count (`n_clusters = 6` to `10`).

- **Penalized B-Splines (`pspline`)**:
  - Uses a 2D tensor product of B-splines with second-order random walk (RW2) difference penalties.
  - Computationally fast, though the tensor-product knot grid aligns penalties along the Cartesian coordinate axes.

- **Besag-York-Mollié 2 (`bym2`) / Leroux (`leroux`)**:
  - Separates spatially structured variance from unstructured local variation on discrete areal units.
  - Produces piecewise-constant depth estimates per spatial unit rather than a continuous differentiable surface.

---

### Computational Constraints on Large Point Clouds

- **Exact Gaussian Process (`gp`)**: Requires $\mathcal{O}(N^3)$ dense covariance matrix factorizations per MCMC leapfrog step, restricting full MCMC usage to $N \lesssim 2,000$ observations.
- **Nearest Neighbor GP (`nngp`)**: While storage scales as $\mathcal{O}(N \cdot m)$, reverse-mode automatic differentiation through neighbor trees incurs high per-leapfrog overhead on large point clouds.
- **SpectralGP / WaveletGP**: Multi-resolution spectral representations incur higher per-iteration evaluation cost under full MCMC and are typically estimated via MAP or Variational Inference (`vi`).

---

### Guidelines for Bathymetric Workflows

- **For continuous surface mapping and analytical derivatives (slope, curvature, BPI)**: Use `tps` (`nbins = 35` to `50`) for rotationally invariant smoothing, or `rff` (`n_features = 40` to `60`, `sampling = :orthogonal`) for large point clouds ($N > 50,000$).
- **For complex coastal boundaries, islands, and narrow channels**: Use `spde` over a boundary-conforming AVT spatial unit mesh (`au = assign_spatial_units(df_bathy, area_method = :avt, target_units = 500)`).
