"""
    input_output.jl

Serialization, Tethys lakehouse persistence, GIS export, and model ensembling
for Bayesian Spatio-Temporal Models (TethysBayes).

Version: v1.0.0
"""

using Dates, Printf

# ==============================================================================
# PREDICTIVE-SD RECOVERY HELPERS
#
# Resolves per-observation posterior predictive standard deviations from direct
# model estimates (`std`) or, when absent, by inverting the width of the 95%
# credible interval under a symmetric Gaussian approximation.
# ==============================================================================

# 97.5th standard-normal quantile corresponding to the half-width of a two-sided 95% interval.
const Z975 = 1.959963984540054

# Maximum relative midpoint displacement, normalized by the interval half-width,
# before a credible interval is flagged as too asymmetric for Gaussian width inversion.
const INTERVAL_ASYMMETRY_TOL = 0.05

_as_float(v) = v isa Real ? Float64(v) : NaN

"""
    _interval_asymmetry(lower, upper, mean) -> Float64

Computes the maximum relative displacement of a credible interval's midpoint from the
prediction mean, normalized by the interval half-width:

    max_i |(lower[i] + upper[i]) / 2 - mean[i]| / ((upper[i] - lower[i]) / 2)

Returns `0.0` when bounds are absent, mismatched in length, or non-finite.
"""
function _interval_asymmetry(lower, upper, mean::AbstractVector)
    n = length(mean)
    if lower === nothing || upper === nothing ||
            length(lower) != n || length(upper) != n
        return 0.0
    end
    worst = 0.0
    @inbounds for i in 1:n
        lo = _as_float(lower[i])
        hi = _as_float(upper[i])
        mu = _as_float(mean[i])
        if isfinite(lo) && isfinite(hi) && isfinite(mu) && hi > lo
            mid = (lo + hi) / 2
            half = (hi - lo) / 2
            rel = abs(mid - mu) / max(half, eps(Float64))
            rel > worst && (worst = rel)
        end
    end
    return worst
end

"""
    _warn_if_interval_asymmetric(asym, context) -> Bool

Logs a warning when the interval midpoint asymmetry exceeds `INTERVAL_ASYMMETRY_TOL`,
or an informational message when width inversion is used within tolerance.
Returns `true` if a warning was emitted.
"""
function _warn_if_interval_asymmetric(asym::Real, context::AbstractString)
    if asym > INTERVAL_ASYMMETRY_TOL
        @warn "Predictive SD for $(context) was derived from a credible interval whose " *
              "midpoint is up to $(round(asym * 100; digits=1))% of a half-width from the " *
              "mean, so the symmetric ±$(Z975)σ width inversion is biased. Re-fit the " *
              "model to populate `pred_sd` before relying on `bma_pred_sd`."
        return true
    end
    @info "Predictive SD for $(context) was derived from the 95% credible interval " *
          "width (±$(Z975)σ). Interval midpoint drift is $(round(asym * 100; digits=1))% " *
          "of a half-width, within tolerance. Treat the resulting `bma_pred_sd` as " *
          "approximate."
    return false
end

"""
    _recover_pred_sd(sd, lower, upper, mean) -> (sd, source, asymmetry)

Resolves the per-observation predictive standard deviation, preferring direct `sd`
estimates and falling back to the 95% credible interval width inversion
`sd = (upper - lower) / (2 * Z975)` per observation.

# Outputs
- `sd::Vector{Float64}`: Resolved standard deviation per observation.
- `source::Symbol`: Provenance indicator (`:model`, `:interval_width`, or `:missing`).
- `asymmetry::Float64`: Maximum relative interval asymmetry from `_interval_asymmetry`.
"""
function _recover_pred_sd(sd, lower, upper, mean::AbstractVector)
    n = length(mean)
    out = fill(NaN, n)
    n_from_sd = 0
    n_from_iv = 0

    if sd !== nothing && length(sd) == n
        @inbounds for i in 1:n
            v = _as_float(sd[i])
            if isfinite(v)
                out[i] = v
                n_from_sd += 1
            end
        end
    end

    if lower !== nothing && upper !== nothing &&
            length(lower) == n && length(upper) == n
        @inbounds for i in 1:n
            lo = _as_float(lower[i])
            hi = _as_float(upper[i])
            if !isfinite(out[i]) && isfinite(lo) && isfinite(hi) && hi > lo
                out[i] = (hi - lo) / (2 * Z975)
                n_from_iv += 1
            end
        end
    end

    source = if n_from_sd == n
        :model
    elseif n_from_iv > 0
        :interval_width
    else
        :missing
    end
    return out, source, _interval_asymmetry(lower, upper, mean)
end

# ==============================================================================
# JLD2 MODEL STATE PERSISTENCE
# ==============================================================================

"""
    TethysBayes_SCHEMA_VERSION

Schema version of the on-disk bundle layout written by [`save_TethysBayes_model`](@ref).

[`load_TethysBayes_model`](@ref) rejects bundles with a schema version greater than
`TethysBayes_SCHEMA_VERSION` and emits a warning when loading an older schema version.
"""
const TethysBayes_SCHEMA_VERSION = 2

"""
    save_TethysBayes_model(filepath::AbstractString, model::DynamicPPL.Model; 
                    chain=nothing, au=nothing, metadata::Dict=Dict(), compress::Bool=true)

Saves the complete state of a `TethysBayes` model `m` and optional posterior `chain` to a JLD2 file.

# Arguments
- `filepath::AbstractString`: Path to output file (should end with `.jld2` or `.TethysBayes`).
- `model::DynamicPPL.Model`: Instantiated `TethysBayes` Turing model.
- `chain`: (Optional) MCMC chain object (`FlexiChain` or `MCMCChains.Chains`).
- `au`: (Optional) Areal units NamedTuple from `assign_spatial_units`.
- `metadata::Dict`: (Optional) User-defined metadata dictionary (e.g. project name, notes, author).
- `compress::Bool`: Whether to compress data on disk (default: `true`).

# Example
```julia
save_TethysBayes_model("output/my_model.jld2", m; chain=chn, au=st_data.au_spatial)
```
"""
function save_TethysBayes_model(
    filepath::AbstractString, 
    model::DynamicPPL.Model; 
    chain=nothing, 
    au=nothing, 
    metadata::Dict=Dict(), 
    compress::Bool=true
)
    filepath = endswith(lowercase(filepath), ".jld2") ? String(filepath) : String(filepath) * ".jld2"
    filepath = _resolve_bayes_lakehouse_path(filepath)
    mkpath(dirname(filepath))

    M = model.args.M
    spec_registry = model.args.spec_registry

    # Package clean serializable configuration without redundant handles
    meta_info = merge(Dict(
        "created_at" => string(now()),
        "schema_version" => TethysBayes_SCHEMA_VERSION,
        "formula" => string(get(M, :formula, "")),
        "model_arch" => string(get(M, :model_arch, "univariate")),
        "family" => string(get(M, :family, :gaussian)),
        "n_obs" => size(get(M, :data, DataFrame()), 1),
        "has_chain" => !isnothing(chain),
        "has_au" => !isnothing(au)
    ), Dict(string(k) => v for (k, v) in metadata))

    # Strip non-serializable function handles from `spec_registry` and record omitted keys in `metadata`.
    clean_spec_reg = Dict{Symbol, Any}()
    dropped = String[]
    for (k, v) in pairs(spec_registry)
        if v isa Function
            push!(dropped, string(k))
            continue
        elseif v isa Dict
            sub_dict = Dict{Symbol, Any}()
            for (sk, sv) in pairs(v)
                if sv isa Function
                    push!(dropped, "$(k).$(sk)")
                else
                    sub_dict[sk] = sv
                end
            end
            clean_spec_reg[k] = sub_dict
        else
            clean_spec_reg[k] = v
        end
    end
    meta_info["dropped_spec_registry_keys"] = join(sort(dropped), ", ")

    # Extract W matrix if present
    W_mat = haskey(M, :W) ? M.W : (haskey(M, :technical) && haskey(M.technical, :W) ?
      M.technical[:W] : nothing)

    JLD2.jldsave(filepath; compress=compress,
        formula = string(M.formula),
        data = M.data,
        generated_model_code = get(M, :generated_model_code, ""),
        W = W_mat,
        spec_registry = clean_spec_reg,
        chain = chain,
        au = au,
        schema_version = TethysBayes_SCHEMA_VERSION,
        metadata = meta_info
    )

    @info "TethysBayes model successfully saved to '$filepath' (schema v$TethysBayes_SCHEMA_VERSION)."
    return filepath
end

"""
    load_TethysBayes_model(filepath::AbstractString; calling_module::Module=Main)

Loads a saved `TethysBayes` model from a JLD2 file and re-instantiates a live, callable
Turing `@model` object ready for sampling, prediction, or diagnostic post-processing.

# Returns
A `NamedTuple` containing:
- `model`: Instantiated, callable `DynamicPPL.Model`.
- `chain`: MCMC chain object (or `nothing` if not saved).
- `au`: Areal units object (or `nothing`).
- `metadata`: Saved metadata dictionary.

# Example
```julia
bundle = load_TethysBayes_model("output/my_model.jld2")
m = bundle.model
chn = bundle.chain
```
"""
function load_TethysBayes_model(filepath::AbstractString; calling_module::Module=Main)
    filepath = endswith(lowercase(filepath), ".jld2") ? String(filepath) : String(filepath) * ".jld2"
    filepath = _resolve_bayes_lakehouse_path(filepath)
    isfile(filepath) || error("TethysBayes model file not found: '$filepath'")

    f = JLD2.jldopen(filepath, "r")
    formula_str = f["formula"]
    data_df = f["data"]
    W_mat = haskey(f, "W") ? f["W"] : nothing
    chain = haskey(f, "chain") ? f["chain"] : nothing
    au = haskey(f, "au") ? f["au"] : nothing
    meta = haskey(f, "metadata") ? f["metadata"] : Dict()
    # Default to schema version 1 when loading legacy bundles without an explicit version marker.
    schema = haskey(f, "schema_version") ? Int(f["schema_version"]) :
        Int(get(meta, "schema_version", 1))
    close(f)

    if schema > TethysBayes_SCHEMA_VERSION
        error(
            "'$filepath' was written with TethysBayes bundle schema v$schema, but this version " *
            "of TethysBayes only understands up to v$TethysBayes_SCHEMA_VERSION. Upgrade TethysBayes to read it.")
    elseif schema < TethysBayes_SCHEMA_VERSION
        @warn "Bundle '$filepath' uses schema v$schema, older than the current v$TethysBayes_SCHEMA_VERSION. Loading may lose fields added since."
    end
    dropped = get(meta, "dropped_spec_registry_keys", "")
    if !isempty(dropped)
        @warn "Bundle '$filepath' omits non-serializable spec_registry entries: $dropped"
    end

    # Re-instantiate the live Turing Model using TethysBayes_core
    kwargs = Dict{Symbol, Any}()
    if !isnothing(W_mat)
        kwargs[:W] = W_mat
    end
    if !isnothing(au)
        kwargs[:au] = au
    end
    kwargs[:verbose] = false

    # Reconstruct live model
    live_model = TethysBayes_core(formula_str, data_df, calling_module; kwargs...)

    @info "TethysBayes model successfully loaded and instantiated from '$filepath' (schema v$schema)."
    return (
        model = live_model,
        chain = chain,
        au = au,
        metadata = meta
    )
end

# ==============================================================================
# Helper to convert polygon coordinates to Well-Known Text (WKT)
function _polygon_to_wkt(poly)
    pts = if poly isa AbstractVector
        if !isempty(poly) && poly[1] isa Tuple
            poly
        elseif !isempty(poly) && poly[1] isa AbstractVector
            [(p[1], p[2]) for p in poly]
        else
            return "POLYGON EMPTY"
        end
    else
        return "POLYGON EMPTY"
    end

    if isempty(pts)
        return "POLYGON EMPTY"
    end
    # Ensure closed ring
    closed_pts = copy(pts)
    if closed_pts[1] != closed_pts[end]
        push!(closed_pts, closed_pts[1])
    end

    coord_strs = ["$(p[1]) $(p[2])" for p in closed_pts]
    return "POLYGON((" * join(coord_strs, ", ") * "))"
end

# ==============================================================================
# SPATIAL GIS & GEOJSON EXPORT
# ==============================================================================

"""
    export_spatial_results_to_geojson(geojson_path::AbstractString, res::NamedTuple,
                                      au::NamedTuple; property_keys=nothing)

Exports spatial model estimates and polygon geometries to a standard RFC 7946 GeoJSON file
for direct visualization in GIS tools (QGIS, ArcGIS, Mapbox, Leaflet, Kepler.gl).

# Arguments
- `geojson_path::AbstractString`: Output `.geojson` file path.
- `res::NamedTuple`: Result from `model_results_comprehensive`.
- `au::NamedTuple`: Areal units object with `polygons` and `centroids`.
- `property_keys`: (Optional) Vector of column symbols to attach as GeoJSON properties.
"""
function export_spatial_results_to_geojson(
    geojson_path::AbstractString, 
    res::NamedTuple, 
    au::NamedTuple; 
    property_keys = nothing
)
    polys = au.polygons
    cents = au.centroids
    S = length(cents)

    # Extract spatial DataFrame from plots_data or pstats
    df_spatial = if hasproperty(res, :plots_data) && hasproperty(res.plots_data, :latent_field_spatial)
        res.plots_data.latent_field_spatial
    else
        DataFrame(unit_id = 1:S)
    end

    props_to_include = if isnothing(property_keys)
        names(df_spatial)
    else
        string.(property_keys)
    end

    features = String[]
    for i in 1:min(S, length(polys))
        p = polys[i]
        if isempty(p)
            continue
        end
        closed_p = copy(p)
        if closed_p[1] != closed_p[end]
            push!(closed_p, closed_p[1])
        end

        coord_json = "[" * join(["[$(pt[1]), $(pt[2])]" for pt in closed_p], ", ") * "]"
        
        # Build properties JSON
        prop_pairs = String[]
        if nrow(df_spatial) >= i
            row = df_spatial[i, :]
            for col in props_to_include
                if hasproperty(row, Symbol(col))
                    val = row[Symbol(col)]
                    if val isa Number
                        push!(prop_pairs, "\"$col\": $(val)")
                    else
                        push!(prop_pairs, "\"$col\": \"$(val)\"")
                    end
                end
            end
        end
        props_json = "{" * join(prop_pairs, ", ") * "}"

        feature_json = """{
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": [$coord_json]
            },
            "properties": $props_json
        }"""
        push!(features, feature_json)
    end

    geojson_str = """{
        "type": "FeatureCollection",
        "features": [
            $(join(features, ",\n"))
        ]
    }"""

    dir = dirname(geojson_path)
    if !isempty(dir) && !isdir(dir)
        mkpath(dir)
    end
    write(geojson_path, geojson_str)

    @info "Spatial model results successfully exported to GeoJSON: '$geojson_path'."
    return geojson_path
end

# ==============================================================================
# POSTERIOR SAMPLES EXPORT & MULTI-MODEL INTEGRATION
# ==============================================================================

function _chain_to_tidy_df(chain, model=nothing)
    if chain isa DataFrame
        return chain
    end
    p_names = _get_clean_chain_param_names(chain)
    if isempty(p_names) && !isnothing(model) && hasproperty(model.args, :M)
        p_names = build_param_registry(model.args.M).names
    end
    
    n_chains_val = _get_chain_n_chains(chain)
    
    rows = []
    for pname in p_names
        try
            samples_mat = extract_param_matrix(chain, pname)
            dim = size(samples_mat, 2)
            n_total = size(samples_mat, 1)
            n_iter_per_chain = n_chains_val >= 1 ? max(1, n_total ÷ n_chains_val) : n_total
            
            for d in 1:dim
                v = samples_mat[:, d]
                param_label = dim == 1 ? string(pname) : "$(pname)[$d]"
                for idx in 1:n_total
                    c = n_chains_val > 1 ? min(n_chains_val, (idx - 1) ÷ n_iter_per_chain + 1) : 1
                    it = n_chains_val > 1 ? ((idx - 1) % n_iter_per_chain + 1) : idx
                    push!(rows, (
                        iteration = it,
                        chain = c,
                        parameter = param_label,
                        value = Float64(v[idx])
                    ))
                end
            end
        catch
        end
    end
    return DataFrame(rows)
end

# CHAIN EXTENSION & RESUMING SAMPLING
# ==============================================================================

"""
    append_posterior_samples(chain1, chain2)

Concatenates two MCMC chains across sampling iterations.
Supports `FlexiChain`, `VNChain`, `MCMCChains.Chains`, and `DataFrame`.
"""
function append_posterior_samples(chain1, chain2)
    if isnothing(chain1)
        return chain2
    end
    if isnothing(chain2)
        return chain1
    end

    try
        return vcat(chain1, chain2)
    catch
        try
            return [chain1; chain2]
        catch
            return chain2
        end
    end
end

"""
    extend_sampling(model::DynamicPPL.Model, prev_chain, n_additional_samples::Int; 
                    sampler=NUTS(), kwargs...)

Draws `n_additional_samples` from `model` and concatenates them with `prev_chain`.
"""
function extend_sampling(
    model::DynamicPPL.Model, 
    prev_chain, 
    n_additional_samples::Int; 
    sampler=NUTS(), 
    kwargs...
)
    new_chain = sample(model, sampler, n_additional_samples; kwargs...)
    combined = append_posterior_samples(prev_chain, new_chain)
    @info "Successfully extended chain by $n_additional_samples iterations."
    return combined
end

# ==============================================================================
"""
    PriorPosteriorBundle

Structured container encapsulating both prior and posterior parameter distributions,
MCMC chains, and model provenance.

# Fields
- `model`: Underlying `DynamicPPL.Model`.
- `prior_chain`: MCMC draws sampled from the prior distribution.
- `posterior_chain`: MCMC draws sampled from the posterior distribution.
- `prior_parameters`: DataFrame of summary statistics for prior parameters.
- `posterior_parameters`: DataFrame of summary statistics for posterior parameters.
- `au`: Spatial analytical units or mesh metadata, if available.
- `metadata`: Provenance metadata dictionary.

# Indexing
- `bundle[:prior, :parameters]` -> returns prior summary DataFrame.
- `bundle[:prior, :parameters, 1:1000]` -> returns specified rows of prior summary DataFrame.
- `bundle[:posterior, :parameters]` -> returns posterior summary DataFrame.
- `bundle[:posterior, :parameters, 1:1000]` -> returns specified rows of posterior summary DataFrame.
- `bundle[:prior, :chain]` -> returns prior MCMC draws.
- `bundle[:posterior, :chain]` -> returns posterior MCMC draws.
- `bundle[:prior]` -> `(parameters = bundle.prior_parameters, chain = bundle.prior_chain)`
- `bundle[:posterior]` -> `(parameters = bundle.posterior_parameters, chain = bundle.posterior_chain)`
"""
struct PriorPosteriorBundle
    model::Any
    prior_chain::Any
    posterior_chain::Any
    prior_parameters::DataFrame
    posterior_parameters::DataFrame
    au::Any
    metadata::Dict
end

function Base.getindex(b::PriorPosteriorBundle, dist_type::Symbol)
    d = Symbol(lowercase(string(dist_type)))
    if d in (:prior, :priors)
        return (parameters = b.prior_parameters, chain = b.prior_chain)
    elseif d in (:posterior, :posteriors)
        return (parameters = b.posterior_parameters, chain = b.posterior_chain)
    else
        error("Invalid distribution key ':$dist_type'. Expected :prior or :posterior.")
    end
end

function Base.getindex(b::PriorPosteriorBundle, dist_type::Symbol, target::Symbol)
    d = Symbol(lowercase(string(dist_type)))
    t = Symbol(lowercase(string(target)))

    if d in (:prior, :priors)
        if t in (:param, :params, :parameters)
            return b.prior_parameters
        elseif t in (:chain, :chains, :draws)
            return b.prior_chain
        end
    elseif d in (:posterior, :posteriors)
        if t in (:param, :params, :parameters)
            return b.posterior_parameters
        elseif t in (:chain, :chains, :draws)
            return b.posterior_chain
        end
    end
    error("Invalid query: [:$dist_type, :$target]. Expected (:prior|:posterior, :parameters|:chain).")
end

function Base.getindex(b::PriorPosteriorBundle, dist_type::Symbol, target::Symbol, rows)
    obj = b[dist_type, target]
    if obj isa DataFrame
        max_r = nrow(obj)
        valid_rows = if rows isa AbstractRange
            intersect(rows, 1:max_r)
        elseif rows isa Integer
            clamp(rows, 1, max_r)
        else
            filter(r -> 1 <= r <= max_r, rows)
        end
        return obj[valid_rows, :]
    elseif obj isa AbstractMatrix
        return obj[rows, :]
    elseif obj isa AbstractArray && ndims(obj) >= 3
        # 3D chain containers (e.g. `MCMCChains.Chains` is `[iterations, params, chains]`,
        # `FlexiChains.VNChain` is `[iterations, chains]`) index on the leading dimension.
        # MCMCChains is an optional (undeclared) dependency, so dispatch structurally
        # rather than on its concrete type to avoid an `UndefVarError` at runtime.
        return obj[rows, :, :]
    else
        return obj[rows]
    end
end

function Base.show(io::IO, b::PriorPosteriorBundle)
    n_p = nrow(b.posterior_parameters)
    n_prior_p = nrow(b.prior_parameters)
    print(io, "PriorPosteriorBundle(\n")
    print(io, "  Prior Parameters:     $n_prior_p parameters\n")
    print(io, "  Posterior Parameters: $n_p parameters\n")
    print(io, "  Prior Chain:          $(!isnothing(b.prior_chain) ? string(typeof(b.prior_chain)) : "none")\n")
    print(io, "  Posterior Chain:      $(!isnothing(b.posterior_chain) ? string(typeof(b.posterior_chain)) : "none")\n")
    print(io, ")")
end

"""
    extract_prior_posterior(bundle; n_prior=1000, seed=42, calling_module=Main)
    extract_prior_posterior(model::DynamicPPL.Model, chain; n_prior=1000, seed=42, au=nothing, metadata=Dict())

Extracts prior and posterior chains and parameter summaries from a saved bundle,
model results, or model and chain.

# Mathematical Background
Given an observation likelihood \$\\mathcal{L}(\\mathbf{y} \\mid \\boldsymbol{\\theta})\$
and joint prior \$\\pi(\\boldsymbol{\\theta})\$, Bayesian inference computes the posterior:
\$\\pi(\\boldsymbol{\\theta} \\mid \\mathbf{y}) = \\frac{\\mathcal{L}(\\mathbf{y} \\mid \\boldsymbol{\\theta}) \\pi(\\boldsymbol{\\theta})}{\\int \\mathcal{L}(\\mathbf{y} \\mid \\boldsymbol{\\theta}) \\pi(\\boldsymbol{\\theta}) d\\boldsymbol{\\theta}}\$
This function extracts both the unconditioned prior realizations \$\\boldsymbol{\\theta}^{(s)} \\sim \\pi(\\boldsymbol{\\theta})\$
and the conditioned posterior realizations \$\\boldsymbol{\\theta}^{(s)} \\sim \\pi(\\boldsymbol{\\theta} \\mid \\mathbf{y})\$,
enabling direct prior-vs-posterior shrinkage and update diagnostics.

# Arguments
- `bundle`: A bundle NamedTuple returned by `save_TethysBayes_bundle` or `load_TethysBayes_bundle`,
  a lakehouse collection path, or a model results NamedTuple.
- `n_prior`: Number of prior samples to generate if prior draws were not pre-saved (default: 1000).
- `seed`: Random seed for prior sampling reproducibility (default: 42).

# Returns
A `PriorPosteriorBundle` supporting:
```julia
prior_posterior = extract_prior_posterior(bn_bundle)
display(prior_posterior[:prior, :parameters, 1:1000])
display(prior_posterior[:posterior, :parameters])
```
"""
function extract_prior_posterior(
    bundle;
    n_prior::Int=1000,
    seed::Int=42,
    calling_module::Module=Main
)
    model = nothing
    post_chain = nothing
    post_params = DataFrame()
    au = nothing
    metadata = Dict{String, Any}()

    if bundle isa AbstractString
        loaded = load_TethysBayes_bundle(bundle; calling_module=calling_module)
        model = loaded.model
        post_chain = loaded.chain
        au = loaded.au
        metadata = loaded.metadata
        if hasproperty(loaded, :results) && hasproperty(loaded.results, :parameters) &&
           loaded.results.parameters isa DataFrame && !isempty(loaded.results.parameters)
            post_params = loaded.results.parameters
        end
    elseif bundle isa NamedTuple && haskey(bundle, :results_path)
        loaded = load_TethysBayes_bundle(bundle.results_path; calling_module=calling_module)
        model = loaded.model
        post_chain = loaded.chain
        au = loaded.au
        metadata = loaded.metadata
        if hasproperty(loaded, :results) && hasproperty(loaded.results, :parameters) &&
           loaded.results.parameters isa DataFrame && !isempty(loaded.results.parameters)
            post_params = loaded.results.parameters
        end
    elseif bundle isa NamedTuple && haskey(bundle, :model) && haskey(bundle, :chain)
        model = bundle.model
        post_chain = bundle.chain
        au = get(bundle, :au, nothing)
        metadata = get(bundle, :metadata, Dict{String, Any}())
        if haskey(bundle, :results) && hasproperty(bundle.results, :parameters) &&
           bundle.results.parameters isa DataFrame && !isempty(bundle.results.parameters)
            post_params = bundle.results.parameters
        elseif haskey(bundle, :parameters) && bundle.parameters isa DataFrame && !isempty(bundle.parameters)
            post_params = bundle.parameters
        end
    elseif bundle isa NamedTuple && haskey(bundle, :parameters) && haskey(bundle, :effects)
        # return from model_results_comprehensive
        model = get(bundle, :model, nothing)
        post_chain = get(bundle, :chain, nothing)
        post_params = bundle.parameters
        au = get(bundle, :au, nothing)
    else
        error("Unrecognized bundle format passed to extract_prior_posterior. Expected filepath, NamedTuple from save_TethysBayes_bundle, or model results.")
    end

    if isnothing(model)
        error("Model object could not be resolved from bundle. Ensure the bundle contains the DynamicPPL model.")
    end

    # Sample prior draws
    rng = Random.MersenneTwister(seed)
    prior_chain = try
        Base.invokelatest(sample, rng, model, Prior(), n_prior; progress=false)
    catch e
        @warn "Prior sampling failed: $e. Returning empty prior chain."
        nothing
    end

    prior_params = if !isnothing(prior_chain)
        try
            _compute_direct_parameter_summary(prior_chain, model)
        catch e
            DataFrame()
        end
    else
        DataFrame()
    end

    if isempty(post_params) && !isnothing(post_chain)
        post_params = try
            _compute_direct_parameter_summary(post_chain, model)
        catch e
            DataFrame()
        end
    end

    return PriorPosteriorBundle(
        model,
        prior_chain,
        post_chain,
        prior_params,
        post_params,
        au,
        metadata
    )
end

function extract_prior_posterior(
    model::DynamicPPL.Model,
    chain;
    n_prior::Int=1000,
    seed::Int=42,
    au=nothing,
    metadata=Dict{String, Any}()
)
    rng = Random.MersenneTwister(seed)
    prior_chain = try
        Base.invokelatest(sample, rng, model, Prior(), n_prior; progress=false)
    catch e
        @warn "Prior sampling failed: $e. Returning empty prior chain."
        nothing
    end

    prior_params = if !isnothing(prior_chain)
        try
            _compute_direct_parameter_summary(prior_chain, model)
        catch e
            DataFrame()
        end
    else
        DataFrame()
    end

    post_params = try
        _compute_direct_parameter_summary(chain, model)
    catch e
        DataFrame()
    end

    return PriorPosteriorBundle(
        model,
        prior_chain,
        chain,
        prior_params,
        post_params,
        au,
        metadata
    )
end

