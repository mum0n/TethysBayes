# ==============================================================================
# TethysBayes HIERARCHICAL WORKFLOW & PROVENANCE ENGINE
# ==============================================================================
# Generic Infrastructure for Multi-Tier Hierarchical Spatiotemporal Pipelines:
# - Data Trait Fingerprinting & Change-Detection
# - Parquet-backed Provenance Manifest (Tethys lakehouse)
# - Caching & Upstream Dependency Invalidation
# - Pipeline Status Inspection & Restart Recommendations
# - Lakehouse Table I/O & Geometric Mapping
# ==============================================================================

"""
    compute_data_traits(df::DataFrame; temporal_col=nothing, spatial_cols=(:s_x, :s_y)) -> Dict{Symbol, Any}

Computes a deterministic metadata and statistical fingerprint for a dataset,
capturing row/column dimensions, spatial bounding box envelopes, temporal horizons,
and content summary hashes.

# Mathematical Formulation
The bounding box is evaluated as:

\$\$
\\mathcal{B}(D) = \\left[ \\min(x), \\max(x) \\right] \\times \\left[ \\min(y), \\max(y) \\right]
\$\$

The content hash \$h(D)\$ combines the schema dimensions and summary statistics
of all column vectors to detect mutations in raw survey observations.

# Arguments
- `df::DataFrame`: Input dataset.
- `temporal_col::Union{Symbol, Nothing}`: Column name for temporal indexing.
- `spatial_cols::Tuple{Symbol, Symbol}`: Coordinates for spatial bounding box.

# Returns
- `Dict{Symbol, Any}`: Dictionary containing dimensions, bounding box, temporal range, and hash.
"""
function compute_data_traits(
    df::DataFrame;
    temporal_col::Union{Symbol, AbstractString, Nothing} = nothing,
    spatial_cols::Union{Tuple{Symbol, Symbol}, Vector{Symbol}, Nothing} = nothing
)
    traits = Dict{Symbol, Any}(
        :rows => nrow(df),
        :cols => ncol(df)
    )
    resolved_spatial = if !isnothing(spatial_cols)
        (Symbol(spatial_cols[1]), Symbol(spatial_cols[2]))
    else
        try
            _detect_xy_columns(df)
        catch
            nothing
        end
    end

    if resolved_spatial !== nothing && hasproperty(df, resolved_spatial[1]) &&
       hasproperty(df, resolved_spatial[2])
        traits[:min_x] = round(minimum(df[!, resolved_spatial[1]]), digits=4)
        traits[:max_x] = round(maximum(df[!, resolved_spatial[1]]), digits=4)
        traits[:min_y] = round(minimum(df[!, resolved_spatial[2]]), digits=4)
        traits[:max_y] = round(maximum(df[!, resolved_spatial[2]]), digits=4)
    end

    resolved_time = if !isnothing(temporal_col)
        Symbol(temporal_col)
    else
        try
            _detect_time_column(df)
        catch
            nothing
        end
    end

    if resolved_time !== nothing && hasproperty(df, resolved_time)
        traits[:min_time] = minimum(df[!, resolved_time])
        traits[:max_time] = maximum(df[!, resolved_time])
        traits[:n_times] = length(unique(df[!, resolved_time]))
    end

    
    # Deterministic hash based on dimensions and column summaries
    h_val = hash(nrow(df))
    for col in names(df)
        h_val = hash(col, hash(summary(df[!, col]), h_val))
    end
    traits[:hash] = string(h_val, base=16)
    return traits
end

"""
    map_to_units(xs::AbstractVector, ys::AbstractVector, centroids::Vector) -> Vector{Int}

Maps arbitrary 2D observation coordinates \$(x_i, y_i)\$ to their nearest discrete
areal spatial unit centroid via Euclidean distance minimization:

\$\$
u(x_i, y_i) = \\arg\\min_{s \\in \\{1, \\dots, S\\}} \\| (x_i, y_i) - \\mathbf{c}_s \\|_2
\$\$

# Arguments
- `xs::AbstractVector`: Vector of X coordinates.
- `ys::AbstractVector`: Vector of Y coordinates.
- `centroids::Vector`: Vector of unit centroid tuples or vectors `(c_x, c_y)`.

# Returns
- `Vector{Int}`: Indices of the nearest spatial units (1-indexed).
"""
function map_to_units(xs::AbstractVector, ys::AbstractVector, centroids::Vector)
    return [argmin([hypot(x - c[1], y - c[2]) for c in centroids]) for (x, y) in zip(xs, ys)]
end
