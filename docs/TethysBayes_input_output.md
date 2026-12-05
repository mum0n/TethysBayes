---
title: "TethysBayes Input / Output and Lakehouse Persistence"
format: html
---

# TethysBayes Input / Output and Lakehouse Persistence

`TethysBayes` separates executable model state from tabular analytical results. JLD2 stores callable `Turing.jl` models and MCMC chains; `Tethys.GeoStorage` stores normalized results as individual Parquet tables inside a lakehouse collection directory. Rather than relying on an external SQL query layer, named Parquet tables are loaded into memory as `DataFrame` objects and manipulated with standard Julia table operations.

## Storage Layout and Path Resolution

A saved bundle corresponds to a lakehouse collection directory:

```text
<collection>/
├── model.jld2
├── _tethys_storage.parquet   # GeoStorage anchor; may be empty or absent
├── model_metadata.parquet
├── metrics.parquet
├── parameter_stats.parquet
├── predictions.parquet
├── spatial_geometries.parquet # written when areal units are supplied
├── plot_data_<name>.parquet   # written when diagnostic plot data are supplied
└── posterior_samples.parquet  # written when a chain is supplied
```

The GeoParquet files are independent tables within the collection directory rather than a relational database. `Tethys.open_geostorage`, `write_storage_variable!`, `read_storage_variable`, and `list_storage_variables` provide the underlying storage interface.

- A relative collection path is resolved beneath the `TethysBayes` namespace in the shared `Tethys` lakehouse.
- An absolute path overrides namespace resolution and points directly to the specified directory.
- Result and bundle functions accept a collection directory path (for example, `"runs/model_bym2"`) rather than a database filename or `.jld2` file path.
- Model-state functions (`save_TethysBayes_model`, `load_TethysBayes_model`) accept a `.jld2` file path, with relative paths resolved beneath the `TethysBayes` lakehouse namespace.

## Saving and Loading a Bundle

```julia
res = model_results_comprehensive(model, chain; au=au)
bundle_paths = save_TethysBayes_bundle(
    "runs/model_bym2", model, chain, res; au=au,
    metadata=Dict("dataset" => "survey-2025")
)

# `results_path` is the collection directory expected by bundle and table readers
bundle = load_TethysBayes_bundle(bundle_paths.results_path)
model = bundle.model
chain = bundle.chain
```

`save_TethysBayes_bundle` returns a tuple `(model_file, results_path)`, where `model_file` is the JLD2 path and `results_path` is the lakehouse collection directory. `load_TethysBayes_bundle` restores the callable model, MCMC chain, reconstructed results, areal units, and metadata.

Model state can also be persisted and restored independently of the Parquet result tables:

```julia
save_TethysBayes_model(
    "runs/model_bym2/model.jld2", model;
    chain=chain, au=au, metadata=Dict("run" => "baseline")
)
model_state = load_TethysBayes_model("runs/model_bym2/model.jld2")
```

## Reading and Filtering Result Tables

Named Parquet tables load directly as `DataFrame` objects for filtering, joining, and aggregation:

```julia
plots = load_TethysBayes_table(
    "runs/model_bym2", "plot_data_latent_field_spatial"
)
high_risk = sort(
    filter(row -> row.latent_field_mean > 1.2, plots),
    :latent_field_mean;
    rev=true
)

available_tables = list_TethysBayes_tables("runs/model_bym2")
results = load_TethysBayes_results("runs/model_bym2")
parameter_stats = results.parameters
```

`load_TethysBayes_results` reconstructs the primary result fields (`metrics`, `parameters`, `predictions`, and `plots_data`). `load_TethysBayes_table` reads individual tables by name, including spatial geometries and posterior draws.

## Posterior Samples and Sequential Updating

Posterior draws can be written as a tidy (default) or wide Parquet table and reloaded as a `DataFrame`:

```julia
save_posterior_samples(
    "runs/model_bym2", chain, model;
    table_name="posterior_samples", format=:tidy
)
draws = load_posterior_samples("runs/model_bym2")
```

For sequential Bayesian updating, parametric prior distributions can be fitted to the posterior summaries of a completed run, and existing MCMC chains can be extended from their terminal state:

```julia
priors = extract_posterior_priors("runs/model_bym2")
bundle = load_TethysBayes_bundle("runs/model_bym2")
extended_chain = extend_sampling(bundle.model, bundle.chain, 500; progress=false)
```

`extract_prior_posterior` accepts a saved bundle path, the path tuple returned by `save_TethysBayes_bundle`, or a `(model, chain)` pair, returning prior and posterior draws alongside summary statistics.

## Ensembles and Out-of-Sample Predictions

Ensemble results and candidate model tables share a collection directory. The ensemble registry records WAIC differences ($\Delta \text{WAIC}$) and normalized pseudo-BMA weights, verifying that observation identifiers align across candidate models before aggregating predictions:

```julia
registry = save_model_ensemble("runs/ensemble", Dict(
    :candidate_a => (model=model_a, chain=chain_a, results=results_a),
    :candidate_b => (model=model_b, chain=chain_b, results=results_b),
))
bma = bma_weighted_predictions("runs/ensemble")

save_out_of_sample_predictions("runs/ensemble", prediction_df)
```

## CSV and GIS Export

Named Parquet tables can be exported to CSV, and spatial model summaries can be serialized with areal-unit polygon geometries to RFC 7946 GeoJSON:

```julia
export_results_to_csv(
    "runs/model_bym2", "parameter_stats", "exports/parameter_stats.csv"
)
export_spatial_results_to_geojson(
    "exports/model_bym2.geojson", results, au
)
```

## Pipeline Persistence

`TethysBayes_pipeline` writes per-tier posterior sample tables and the master harmonized summary to a lakehouse collection. Setting `lakehouse_path = nothing` disables disk persistence during pipeline execution:

```julia
pipeline = TethysBayes_pipeline(
    :depth => (formula="likelihood(depth) ~ intercept() + random(s_x, s_y, model=rff)", data=df_depth),
    :substrate => (formula="likelihood(grain) ~ intercept() + fixed(depth_mu)", data=df_substrate);
    master_au=au_master,
    lakehouse_path="runs/ecosystem_pipeline"
)
summary = load_TethysBayes_table(
    "runs/ecosystem_pipeline", "master_harmonized_summary"
)
```

Hierarchical provenance manifests and tier outputs are managed as Parquet tables through `init_pipeline_manifest!`, `write_tier_table!`, `read_tier_table`, `update_manifest_entry!`, and `check_pipeline_status`.

## API Summary

| Function | Purpose |
| :--- | :--- |
| `save_TethysBayes_model`, `load_TethysBayes_model` | Persist and restore a JLD2 model state. |
| `save_TethysBayes_bundle`, `load_TethysBayes_bundle` | Persist and restore model state plus a lakehouse results collection. |
| `save_TethysBayes_results`, `load_TethysBayes_results` | Write or reconstruct normalized result tables. |
| `load_TethysBayes_table`, `list_TethysBayes_tables` | Read a named Parquet table or list tables in a collection. |
| `save_posterior_samples`, `load_posterior_samples` | Persist posterior draws as Parquet and load them as a DataFrame. |
| `extract_posterior_priors` | Construct prior distributions from posterior parameter summaries. |
| `save_model_ensemble`, `bma_weighted_predictions` | Persist model comparisons and compute BMA predictions. |
| `save_out_of_sample_predictions` | Persist out-of-sample predictions as a Parquet table. |
| `export_results_to_csv` | Export a named lakehouse table to CSV. |
| `export_spatial_results_to_geojson` | Export spatial results and polygon geometry to GeoJSON. |
