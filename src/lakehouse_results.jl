"""
    save_TethysBayes_results(lakehouse_path, res; model=nothing, chain=nothing, au=nothing,
        table_prefix="", overwrite=true)

Persists posterior summaries, metrics, predictions, spatial geometries, plot tables, and
optional posterior draws to Parquet tables in a Tethys lakehouse collection directory.

# Arguments
- `lakehouse_path::AbstractString`: Absolute path or relative path within the TethysBayes
  lakehouse namespace.
- `res::NamedTuple`: Analytical results container returned by `model_results_comprehensive`.
- `model`: Optional `DynamicPPL.Model` used to record formula, family, and observation metadata.
- `chain`: Optional MCMC chain persisted as a tidy `posterior_samples` table and used to
  compute parameter summaries when `res.parameters` is absent.
- `au`: Optional areal-unit geometry container with `:polygons` and `:centroids` fields.
- `table_prefix::String`: Optional prefix prepended to each written table name (default `""`).
- `overwrite::Bool`: Whether to overwrite existing Parquet tables (default `true`).

# Returns
- `String`: Resolved lakehouse directory path.
"""
function save_TethysBayes_results(
    lakehouse_path::AbstractString,
    res::NamedTuple;
    model = nothing,
    chain = nothing,
    au = nothing,
    table_prefix::String = "",
    overwrite::Bool = true
)
    root = _resolve_bayes_lakehouse_path(lakehouse_path; create = true)
    prefix = isempty(table_prefix) ? "" : (endswith(table_prefix, "_") ? table_prefix : table_prefix * "_")

    formula = !isnothing(model) && hasproperty(model, :args) && hasproperty(model.args, :M) ?
        string(model.args.M.formula) : "unknown"
    family = !isnothing(model) && hasproperty(model, :args) && hasproperty(model.args, :M) ?
        string(get(model.args.M, :family, :gaussian)) : "unknown"
    _write_bayes_table(root, "$(prefix)model_metadata", DataFrame(
        property = ["saved_at", "formula", "family", "TethysBayes_version"],
        value = [string(now()), formula, family, "1.0.0"]
    ); overwrite)

    if hasproperty(res, :metrics)
        metric_names = String[]
        metric_values = Float64[]
        for (key, value) in pairs(res.metrics)
            if value isa Number
                push!(metric_names, string(key))
                push!(metric_values, Float64(value))
            elseif value isa AbstractVector{<:Number}
                for (index, subvalue) in enumerate(value)
                    push!(metric_names, "$(key)_$(index)")
                    push!(metric_values, Float64(subvalue))
                end
            end
        end
        _write_bayes_table(root, "$(prefix)metrics", DataFrame(
            metric = metric_names, value = metric_values
        ); overwrite)
    end

    parameters = if hasproperty(res, :parameters) && res.parameters isa DataFrame &&
                    !isempty(res.parameters)
        res.parameters
    elseif !isnothing(chain)
        try
            _compute_direct_parameter_summary(chain, model)
        catch
            DataFrame()
        end
    else
        DataFrame()
    end
    !isempty(parameters) && _write_bayes_table(
        root, "$(prefix)parameter_stats", parameters; overwrite)

    denoised = hasproperty(res, :predictions) && hasproperty(res.predictions, :denoised) ?
        res.predictions.denoised : nothing
    if !isnothing(denoised) && denoised isa NamedTuple && hasproperty(denoised, :mean)
        count = length(denoised.mean)
        lower = hasproperty(denoised, :lower) ? denoised.lower : fill(NaN, count)
        upper = hasproperty(denoised, :upper) ? denoised.upper : fill(NaN, count)
        sd, sd_source, asymmetry = _recover_pred_sd(
            hasproperty(denoised, :std) ? denoised.std : nothing,
            lower,
            upper,
            denoised.mean
        )
        sd_source == :interval_width && _warn_if_interval_asymmetric(
            asymmetry, "the predictions table $(prefix)predictions")
        predictions = DataFrame(
            obs_id = 1:count,
            pred_mean = denoised.mean,
            pred_sd = sd,
            pred_sd_source = fill(string(sd_source), count),
            pred_lower = lower,
            pred_upper = upper
        )
        observed = if hasproperty(res.predictions, :observed) && !isnothing(res.predictions.observed)
            res.predictions.observed
        elseif !isnothing(model) && hasproperty(model, :args) && hasproperty(model.args, :M) &&
               hasproperty(model.args.M, :y_obs)
            Array(model.args.M.y_obs)
        else
            nothing
        end
        if !isnothing(observed) && length(observed) == count
            predictions.y_obs = observed
            predictions.residual = observed .- denoised.mean
        end
        _write_bayes_table(root, "$(prefix)predictions", predictions; overwrite)
    end

    if !isnothing(au) && hasproperty(au, :polygons) && hasproperty(au, :centroids)
        polygons = au.polygons
        centroids = au.centroids
        count = length(centroids)
        geometries = DataFrame(
            unit_id = 1:count,
            centroid_x = Float64[centroids[i][1] for i in 1:count],
            centroid_y = Float64[centroids[i][2] for i in 1:count],
            area = hasproperty(au, :areas) && length(au.areas) == count ?
                Float64.(au.areas) : fill(NaN, count),
            point_count = hasproperty(au, :point_counts) && length(au.point_counts) == count ?
                Int.(au.point_counts) : fill(0, count),
            wkt = String[_polygon_to_wkt(polygons[i]) for i in 1:min(count, length(polygons))]
        )
        if nrow(geometries) != count
            geometries.wkt = vcat(geometries.wkt, fill("POLYGON EMPTY", count - nrow(geometries)))
        end
        _write_bayes_table(root, "$(prefix)spatial_geometries", geometries; overwrite)
    end

    if hasproperty(res, :plots_data) && !isnothing(res.plots_data)
        for (key, frame) in pairs(res.plots_data)
            frame isa DataFrame && !isempty(frame) || continue
            _write_bayes_table(root, "$(prefix)plot_data_$(key)", frame; overwrite)
        end
    end

    if !isnothing(chain)
        samples = _chain_to_tidy_df(chain, model)
        !isempty(samples) && _write_bayes_table(
            root, "$(prefix)posterior_samples", samples; overwrite)
    end

    @info "TethysBayes results saved to the Tethys lakehouse at '$root'."
    return root
end

"""
    load_TethysBayes_table(lakehouse_path::AbstractString, table_name::AbstractString)::DataFrame

Reads a named Parquet table from a Tethys lakehouse collection directory.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `table_name::AbstractString`: Validated table name without the `.parquet` suffix.

# Returns
- `DataFrame`: Loaded table contents.
"""
function load_TethysBayes_table(lakehouse_path::AbstractString, table_name::AbstractString)::DataFrame
    return _read_bayes_table(lakehouse_path, table_name)
end

"""
    list_TethysBayes_tables(lakehouse_path::AbstractString)

Lists the Parquet table names stored in a Tethys lakehouse collection directory.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.

# Returns
- `Vector{String}`: Available table names, or an empty vector if the directory does not exist.
"""
function list_TethysBayes_tables(lakehouse_path::AbstractString)
    return _list_bayes_tables(lakehouse_path)
end

"""
    load_TethysBayes_results(lakehouse_path::AbstractString; table_prefix::String="")::NamedTuple

Loads persisted metrics, parameter summaries, denoised predictions, and plot tables from a
Tethys lakehouse collection directory.

When stored prediction tables omit `pred_sd`, the predictive standard deviation is recovered
from the credible interval width assuming symmetry, with a warning if the interval is
asymmetric around `pred_mean`.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `table_prefix::String`: Optional prefix matching the tables written by
  `save_TethysBayes_results` (default `""`).

# Returns
- `NamedTuple`: Container with fields `metrics`, `parameters`, `predictions`, and `plots_data`.
"""
function load_TethysBayes_results(
    lakehouse_path::AbstractString;
    table_prefix::String = ""
)::NamedTuple
    root = _resolve_bayes_lakehouse_path(lakehouse_path)
    prefix = isempty(table_prefix) ? "" : (endswith(table_prefix, "_") ? table_prefix : table_prefix * "_")

    metrics = (;)
    parameters = DataFrame()
    plots = Dict{Symbol, DataFrame}()
    predictions = (;)

    if _has_bayes_table(root, "$(prefix)metrics")
        metric_frame = _read_bayes_table(root, "$(prefix)metrics")
        metric_values = Dict{Symbol, Float64}()
        for row in eachrow(metric_frame)
            metric_values[Symbol(row.metric)] = Float64(row.value)
        end
        metrics = NamedTuple(metric_values)
    end
    _has_bayes_table(root, "$(prefix)parameter_stats") &&
        (parameters = _read_bayes_table(root, "$(prefix)parameter_stats"))

    if _has_bayes_table(root, "$(prefix)predictions")
        frame = _read_bayes_table(root, "$(prefix)predictions")
        lower = hasproperty(frame, :pred_lower) ? frame.pred_lower : fill(NaN, nrow(frame))
        upper = hasproperty(frame, :pred_upper) ? frame.pred_upper : fill(NaN, nrow(frame))
        sd, sd_source, asymmetry = _recover_pred_sd(
            hasproperty(frame, :pred_sd) ? frame.pred_sd : nothing,
            lower,
            upper,
            frame.pred_mean
        )
        sd_source == :interval_width && _warn_if_interval_asymmetric(
            asymmetry, "the stored table $(prefix)predictions")
        predictions = (denoised = (
            mean = frame.pred_mean,
            std = sd,
            std_source = string(sd_source),
            lower = lower,
            upper = upper
        ),)
    end

    plot_prefix = "$(prefix)plot_data_"
    for table_name in _list_bayes_tables(root)
        startswith(table_name, plot_prefix) || continue
        plot_name = Symbol(table_name[length(plot_prefix) + 1:end])
        plots[plot_name] = _read_bayes_table(root, table_name)
    end

    return (
        metrics = metrics,
        parameters = parameters,
        predictions = predictions,
        plots_data = NamedTuple(plots)
    )
end

"""
    extract_posterior_priors(source; parameter_names=nothing, prior_family::Symbol=:normal)

Constructs parametric prior distributions from posterior mean and standard deviation summaries
for sequential updating or transfer learning.

Each parameter with posterior mean ``\\hat{\\mu}`` and standard deviation ``\\hat{\\sigma}`` is
mapped to ``\\mathcal{N}(\\hat{\\mu}, \\max(\\hat{\\sigma}, 10^{-4}))`` (or its non-negative
truncation on ``[0, \\infty)`` when `prior_family == :truncated_normal`).

# Arguments
- `source::Union{AbstractString, NamedTuple}`: Lakehouse directory containing a
  `parameter_stats` table, or a results `NamedTuple` with a `:parameters` field.
- `parameter_names`: Optional collection of parameter `Symbol`s to retain; `nothing` retains
  all rows.
- `prior_family::Symbol`: Distribution family (`:normal` or `:truncated_normal`).

# Returns
- `Dict{Symbol, Any}`: Mapping from parameter symbols to `Distributions.Distribution` objects.
"""
function extract_posterior_priors(
    source::Union{AbstractString, NamedTuple};
    parameter_names = nothing,
    prior_family::Symbol = :normal
)
    parameter_stats = if source isa AbstractString
        _read_bayes_table(source, "parameter_stats")
    elseif hasproperty(source, :parameters)
        source.parameters
    else
        throw(ArgumentError("Source must be a Tethys lakehouse results path or a results NamedTuple."))
    end

    isempty(parameter_stats) && return Dict{Symbol, Any}()
    parameter_column = hasproperty(parameter_stats, :parameters) ? :parameters :
        (hasproperty(parameter_stats, :parameter) ? :parameter : Symbol(names(parameter_stats)[1]))
    priors = Dict{Symbol, Any}()
    for row in eachrow(parameter_stats)
        parameter = Symbol(row[parameter_column])
        !isnothing(parameter_names) && !(parameter in parameter_names) && continue
        mean_value = Float64(row.mean)
        standard_deviation = max(Float64(row.std), 1e-4)
        priors[parameter] = prior_family == :truncated_normal ?
            truncated(Normal(mean_value, standard_deviation), 0.0, Inf) :
            Normal(mean_value, standard_deviation)
    end
    @info "Extracted $(length(priors)) informative prior distributions."
    return priors
end

"""
    save_model_ensemble(lakehouse_path::AbstractString, ensemble_dict::Dict; overwrite::Bool=true)

Persists an ensemble of fitted models to a Tethys lakehouse directory and writes a
`models_registry` table containing WAIC-based Bayesian Model Averaging (BMA) weights.

Given candidate models ``m = 1, \\dots, M`` with Widely Applicable Information Criterion values
``\\mathrm{WAIC}_m``, weights are computed via the Akaike/WAIC pseudo-BMA transformation:
``\\Delta_m = \\mathrm{WAIC}_m - \\min_k \\mathrm{WAIC}_k`` and
``w_m = \\exp(-\\tfrac{1}{2} \\Delta_m) / \\sum_k \\exp(-\\tfrac{1}{2} \\Delta_k)``.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `ensemble_dict::Dict`: Mapping from model names to bundles containing `:results` (or a
  results `NamedTuple` directly) and optional `:model` and `:chain` fields.
- `overwrite::Bool`: Whether to overwrite existing Parquet tables (default `true`).

# Returns
- `DataFrame`: Registry table with columns `model_name`, `rmse`, `waic`, `delta_waic`, and
  `bma_weight`.
"""
function save_model_ensemble(
    lakehouse_path::AbstractString,
    ensemble_dict::Dict;
    overwrite::Bool = true
)
    root = _resolve_bayes_lakehouse_path(lakehouse_path; create = true)
    names = String[]
    waic_values = Float64[]
    rmse_values = Float64[]

    for (model_name, bundle) in ensemble_dict
        prefix = string(model_name) * "_"
        model = hasproperty(bundle, :model) ? bundle.model : nothing
        chain = hasproperty(bundle, :chain) ? bundle.chain : nothing
        results = hasproperty(bundle, :results) ? bundle.results : bundle
        save_TethysBayes_results(root, results; model, chain, table_prefix = prefix, overwrite)
        metrics = hasproperty(results, :metrics) ? results.metrics : (;)
        push!(names, string(model_name))
        push!(waic_values, hasproperty(metrics, :waic) ? Float64(metrics.waic) : NaN)
        push!(rmse_values, hasproperty(metrics, :rmse) && metrics.rmse isa Number ?
            Float64(metrics.rmse) : NaN)
    end

    valid_waic = filter(!isnan, waic_values)
    minimum_waic = isempty(valid_waic) ? 0.0 : minimum(valid_waic)
    delta_waic = [isnan(value) ? NaN : value - minimum_waic for value in waic_values]
    exp_weights = [isnan(value) ? 0.0 : exp(-0.5 * value) for value in delta_waic]
    total_weight = sum(exp_weights)
    weights = total_weight > 0 ? exp_weights ./ total_weight :
        fill(1.0 / max(length(names), 1), length(names))
    registry = DataFrame(
        model_name = names,
        rmse = rmse_values,
        waic = waic_values,
        delta_waic = delta_waic,
        bma_weight = weights
    )
    !isempty(registry) && _write_bayes_table(root, "models_registry", registry; overwrite)
    @info "Model ensemble saved to the Tethys lakehouse at '$root'."
    return registry
end

"""
    bma_weighted_predictions(lakehouse_path::AbstractString)::DataFrame

Computes Bayesian Model Averaging (BMA) predictive means and standard deviations across all
models registered in `models_registry` using the law of total variance.

For weights ``w_m`` (``\\sum_m w_m = 1``), model predictive means ``\\mu_{m,i}``, and predictive
standard deviations ``s_{m,i}``, the mixture mean and variance at observation ``i`` are:
``\\bar{\\mu}_i = \\sum_m w_m \\mu_{m,i}`` and
``\\mathrm{Var}(y_i) = \\sum_m w_m \\bigl(s_{m,i}^2 + (\\mu_{m,i} - \\bar{\\mu}_i)^2\\bigr)``.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse directory containing `models_registry` and
  `<model_name>_predictions` tables with matching `obs_id` ordering.

# Returns
- `DataFrame`: Table with columns `obs_id`, `bma_pred_mean`, and `bma_pred_sd`.
"""
function bma_weighted_predictions(lakehouse_path::AbstractString)::DataFrame
    registry = _read_bayes_table(lakehouse_path, "models_registry")
    registry = registry[.!isnan.(registry.bma_weight), :]
    isempty(registry) && throw(ArgumentError("No models with valid BMA weights found."))

    predictions = DataFrame[]
    weights = Float64[]
    model_names = String[]
    for row in eachrow(registry)
        name = string(row.model_name)
        frame = sort(_read_bayes_table(lakehouse_path, "$(name)_predictions"), :obs_id)
        push!(predictions, frame)
        push!(weights, Float64(row.bma_weight))
        push!(model_names, name)
    end

    reference_ids = predictions[1].obs_id
    all(frame -> frame.obs_id == reference_ids, predictions) || throw(DimensionMismatch(
        "BMA model predictions must have matching observation IDs and ordering."))
    count = nrow(predictions[1])
    mean = zeros(Float64, count)
    variance = zeros(Float64, count)
    for (frame, weight) in zip(predictions, weights)
        mean .+= weight .* frame.pred_mean
    end
    for (frame, weight, model_name) in zip(predictions, weights, model_names)
        lower = hasproperty(frame, :pred_lower) ? frame.pred_lower : nothing
        upper = hasproperty(frame, :pred_upper) ? frame.pred_upper : nothing
        sd, source, asymmetry = _recover_pred_sd(
            hasproperty(frame, :pred_sd) ? frame.pred_sd : nothing,
            lower,
            upper,
            frame.pred_mean
        )
        if source == :interval_width
            _warn_if_interval_asymmetric(asymmetry, "model '$model_name'")
        elseif source == :missing
            @warn "Model '$model_name' has no usable predictive SD; its BMA contribution is between-model variation only."
            sd = zeros(Float64, count)
        end
        variance .+= weight .* (sd .^ 2 .+ (frame.pred_mean .- mean) .^ 2)
    end
    return DataFrame(obs_id = reference_ids, bma_pred_mean = mean, bma_pred_sd = sqrt.(variance))
end

"""
    save_out_of_sample_predictions(lakehouse_path, prediction_frame;
        table_name="out_of_sample_predictions", overwrite=true)

Persists an out-of-sample prediction table to a Tethys lakehouse collection directory.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `prediction_frame::DataFrame`: Prediction table to store.
- `table_name::String`: Target table name (default `"out_of_sample_predictions"`).
- `overwrite::Bool`: Whether to overwrite an existing table (default `true`).

# Returns
- `Union{String, Nothing}`: Path to the written Parquet file, or `nothing` if `prediction_frame`
  is empty.
"""
function save_out_of_sample_predictions(
    lakehouse_path::AbstractString,
    prediction_frame::DataFrame;
    table_name::String = "out_of_sample_predictions",
    overwrite::Bool = true
)
    return _write_bayes_table(lakehouse_path, table_name, prediction_frame; overwrite)
end

"""
    export_results_to_csv(lakehouse_path, table_name, output_csv_path)

Reads a Parquet table from a Tethys lakehouse collection directory and writes it to a CSV file.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `table_name::AbstractString`: Name of the source lakehouse table.
- `output_csv_path::AbstractString`: Destination CSV file path.

# Returns
- `AbstractString`: Path to the written CSV file.
"""
function export_results_to_csv(
    lakehouse_path::AbstractString,
    table_name::AbstractString,
    output_csv_path::AbstractString
)
    frame = _read_bayes_table(lakehouse_path, table_name)
    return _write_bayes_csv(output_csv_path, frame)
end

"""
    save_posterior_samples(lakehouse_path, chain, model=nothing;
        table_name="posterior_samples", format=:tidy, overwrite=true)

Persists MCMC posterior draws to a Parquet table in either tidy (long) or wide tabular format.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `chain`: MCMC chain object; returns `nothing` if `isnothing(chain)`.
- `model`: Optional `DynamicPPL.Model` used for parameter name resolution in `:tidy` format.
- `table_name::String`: Target table name (default `"posterior_samples"`).
- `format::Symbol`: Table layout, either `:tidy` (default) or `:wide`.
- `overwrite::Bool`: Whether to overwrite an existing table (default `true`).

# Returns
- `Union{String, Nothing}`: Path to the written Parquet file, or `nothing` if `chain` is
  `nothing` or empty.
"""
function save_posterior_samples(
    lakehouse_path::AbstractString,
    chain,
    model = nothing;
    table_name::String = "posterior_samples",
    format::Symbol = :tidy,
    overwrite::Bool = true
)
    isnothing(chain) && return nothing
    samples = format == :wide ? DataFrame(chain) : _chain_to_tidy_df(chain, model)
    return _write_bayes_table(lakehouse_path, table_name, samples; overwrite)
end

"""
    load_posterior_samples(lakehouse_path::AbstractString;
        table_name::String="posterior_samples")::DataFrame

Loads stored posterior sample draws from a Tethys lakehouse collection directory.

# Arguments
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `table_name::String`: Source table name (default `"posterior_samples"`).

# Returns
- `DataFrame`: Posterior sample table.
"""
function load_posterior_samples(
    lakehouse_path::AbstractString;
    table_name::String = "posterior_samples"
)::DataFrame
    return _read_bayes_table(lakehouse_path, table_name)
end

"""
    save_TethysBayes_bundle(base_path, model, chain, results;
        au=nothing, metadata=Dict(), compress=true)

Persists both the serialized JLD2 model artifact (`model.jld2`) and the Parquet lakehouse
results tables into a single collection directory.

# Arguments
- `base_path::AbstractString`: Target lakehouse collection directory path.
- `model::DynamicPPL.Model`: Fitted Turing model.
- `chain`: MCMC chain object.
- `results::NamedTuple`: Analytical results container.
- `au`: Optional areal-unit geometry container.
- `metadata::Dict`: Additional metadata stored in `model.jld2`.
- `compress::Bool`: Whether to compress the JLD2 archive (default `true`).

# Returns
- `NamedTuple`: Paths `(model_file, results_path)`.
"""
function save_TethysBayes_bundle(
    base_path::AbstractString,
    model::DynamicPPL.Model,
    chain,
    results::NamedTuple;
    au = nothing,
    metadata::Dict = Dict(),
    compress::Bool = true
)
    root = _resolve_bayes_lakehouse_path(base_path; create = true)
    model_file = joinpath(root, "model.jld2")
    save_TethysBayes_model(model_file, model; chain, au, metadata, compress)
    save_TethysBayes_results(root, results; model, chain, au, overwrite = true)
    @info "Complete TethysBayes bundle saved in the Tethys lakehouse at '$root'."
    return (model_file = model_file, results_path = root)
end

"""
    load_TethysBayes_bundle(base_path::AbstractString; calling_module::Module=Main)

Loads a model bundle (`model.jld2` and associated lakehouse result tables) from a Tethys
lakehouse collection directory.

# Arguments
- `base_path::AbstractString`: Source lakehouse collection directory path.
- `calling_module::Module`: Module used to reconstruct model symbols (default `Main`).

# Returns
- `NamedTuple`: Container with fields `model`, `chain`, `results`, `au`, and `metadata`.
"""
function load_TethysBayes_bundle(
    base_path::AbstractString;
    calling_module::Module = Main
)
    root = _resolve_bayes_lakehouse_path(base_path)
    model_file = joinpath(root, "model.jld2")
    model_data = load_TethysBayes_model(model_file; calling_module)
    results = isempty(_list_bayes_tables(root)) ? (;) : load_TethysBayes_results(root)
    return (
        model = model_data.model,
        chain = model_data.chain,
        results = results,
        au = model_data.au,
        metadata = model_data.metadata
    )
end
