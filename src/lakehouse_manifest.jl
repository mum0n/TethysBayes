"""
    init_pipeline_manifest!(lakehouse_path::AbstractString)

Initializes and resolves the directory path for a multi-tier pipeline provenance manifest
within the Tethys lakehouse.

# Inputs
- `lakehouse_path::AbstractString`: Relative or absolute lakehouse collection directory path.

# Outputs
- `String`: Resolved filesystem path to the lakehouse collection directory.
"""
function init_pipeline_manifest!(lakehouse_path::AbstractString)
    return _resolve_bayes_lakehouse_path(lakehouse_path; create = true)
end

"""
    write_tier_table!(lakehouse_path::AbstractString, df::DataFrame, table_name::AbstractString)

Writes a tabular dataset `df` as a Parquet table named `table_name` in the specified lakehouse directory.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `df::DataFrame`: Tabular data to persist.
- `table_name::AbstractString`: Alphanumeric identifier for the Parquet table.

# Outputs
- `Union{String, Nothing}`: Path to the written `.parquet` file, or `nothing` if `df` is empty.
"""
function write_tier_table!(lakehouse_path::AbstractString, df::DataFrame, table_name::AbstractString)
    return _write_bayes_table(lakehouse_path, table_name, df; overwrite = true)
end

"""
    read_tier_table(lakehouse_path::AbstractString, table_name::AbstractString)::DataFrame

Reads a persisted Parquet table `table_name` from the specified lakehouse directory into a `DataFrame`.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `table_name::AbstractString`: Identifier of the table to read.

# Outputs
- `DataFrame`: Deserialized tabular dataset.
"""
function read_tier_table(lakehouse_path::AbstractString, table_name::AbstractString)::DataFrame
    return _read_bayes_table(lakehouse_path, table_name)
end

"""
    has_tier_table(lakehouse_path::AbstractString, table_name::AbstractString)::Bool

Checks whether a Parquet table `table_name` exists in the specified lakehouse directory.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `table_name::AbstractString`: Identifier of the table to check.

# Outputs
- `Bool`: `true` if the `.parquet` file exists, `false` otherwise.
"""
function has_tier_table(lakehouse_path::AbstractString, table_name::AbstractString)::Bool
    return _has_bayes_table(lakehouse_path, table_name)
end

"""
    get_manifest_entry(lakehouse_path::AbstractString, tier_id::AbstractString)

Retrieves the provenance manifest record for a given `tier_id` from the `pipeline_manifest` table.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `tier_id::AbstractString`: Unique identifier of the pipeline tier.

# Outputs
- `Union{DataFrameRow, Nothing}`: Matching manifest row, or `nothing` if absent.
"""
function get_manifest_entry(lakehouse_path::AbstractString, tier_id::AbstractString)
    _has_bayes_table(lakehouse_path, "pipeline_manifest") || return nothing
    manifest = _read_bayes_table(lakehouse_path, "pipeline_manifest")
    row_index = findfirst(==(String(tier_id)), manifest.tier_id)
    return row_index === nothing ? nothing : manifest[row_index, :]
end

"""
    update_manifest_entry!(lakehouse_path::AbstractString; kwargs...)

Creates or updates the provenance manifest entry for `tier_id` in the `pipeline_manifest`
Parquet table, recording execution timestamp, data content hash, row count, and upstream dependencies.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `tier_id::AbstractString`: Unique identifier of the tier.
- `tier_name::AbstractString`: Human-readable name of the tier.
- `status::AbstractString`: Execution status (e.g., `"COMPLETED"`).
- `update_frequency::AbstractString`: Scheduled update cadence.
- `traits::Dict{Symbol, Any}`: Dataset fingerprint dictionary from [`compute_data_traits`](@ref).
- `upstream_deps::Vector{String}`: List of upstream tier identifiers.
- `bundle_path::AbstractString`: Path to the saved model bundle.
- `table_name::AbstractString`: Associated output table name.

# Outputs
- `Nothing`
"""
function update_manifest_entry!(
    lakehouse_path::AbstractString;
    tier_id::AbstractString,
    tier_name::AbstractString,
    status::AbstractString,
    update_frequency::AbstractString,
    traits::Dict{Symbol, Any},
    upstream_deps::Vector{String},
    bundle_path::AbstractString,
    table_name::AbstractString
)
    init_pipeline_manifest!(lakehouse_path)
    now_string = Dates.format(Dates.now(Dates.UTC), "yyyy-mm-dd HH:MM:SS") * " UTC"
    entry = DataFrame(
        tier_id = [String(tier_id)],
        tier_name = [String(tier_name)],
        status = [String(status)],
        update_frequency = [String(update_frequency)],
        last_run = [now_string],
        data_hash = [string(get(traits, :hash, ""))],
        data_rows = [Int64(get(traits, :rows, 0))],
        data_traits = [repr(traits)],
        upstream_deps = [join(upstream_deps, ",")],
        bundle_path = [String(bundle_path)],
        table_name = [String(table_name)]
    )

    if _has_bayes_table(lakehouse_path, "pipeline_manifest")
        current = _read_bayes_table(lakehouse_path, "pipeline_manifest")
        current = current[current.tier_id .!= String(tier_id), :]
        entry = vcat(current, entry; cols = :setequal)
    end
    _write_bayes_table(lakehouse_path, "pipeline_manifest", entry; overwrite = true)
    return nothing
end

"""
    is_tier_up_to_date(lakehouse_path::AbstractString, tier_id::AbstractString, current_traits::Dict{Symbol, Any}, upstream_deps::Vector{String})

Determines whether a cached pipeline tier remains valid by verifying that its status is
`"COMPLETED"`, its serialized model bundle exists on disk, its input data hash matches
`current_traits[:hash]`, and no upstream dependency has been re-executed more recently.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `tier_id::AbstractString`: Unique identifier of the tier.
- `current_traits::Dict{Symbol, Any}`: Current dataset fingerprint from [`compute_data_traits`](@ref).
- `upstream_deps::Vector{String}`: Upstream tier identifiers on which `tier_id` depends.

# Outputs
- `Bool`: `true` if the cached tier is valid and up to date, `false` otherwise.
"""
function is_tier_up_to_date(
    lakehouse_path::AbstractString,
    tier_id::AbstractString,
    current_traits::Dict{Symbol, Any},
    upstream_deps::Vector{String}
)
    entry = get_manifest_entry(lakehouse_path, tier_id)
    entry === nothing && return false
    entry.status == "COMPLETED" || return false

    bundle_path = _resolve_bayes_lakehouse_path(String(entry.bundle_path))
    bundle_file = endswith(lowercase(bundle_path), ".jld2") ?
        bundle_path : joinpath(bundle_path, "model.jld2")
    isfile(bundle_file) || return false

    String(entry.data_hash) == string(get(current_traits, :hash, "")) || return false
    for dependency in upstream_deps
        dependency_entry = get_manifest_entry(lakehouse_path, dependency)
        dependency_entry === nothing && return false
        dependency_entry.status == "COMPLETED" || return false
        dependency_entry.last_run > entry.last_run && return false
    end
    return true
end

"""
    check_pipeline_status(lakehouse_path::AbstractString, tiers_spec::Vector{<:NamedTuple}; verbose::Bool=true)::DataFrame

Evaluates the cache status (`"CACHED"`, `"NOT_RUN"`, or `"STALE"`) and execution recommendation
for each tier specification in `tiers_spec` against the lakehouse manifest.

# Inputs
- `lakehouse_path::AbstractString`: Lakehouse collection directory path.
- `tiers_spec::Vector{<:NamedTuple}`: Vector of tier specifications with fields `id`, `name`, `freq`, `traits`, and `deps`.
- `verbose::Bool`: If `true`, prints a formatted status table to standard output.

# Outputs
- `DataFrame`: Summary table with columns `tier_id`, `tier_name`, `update_frequency`, `status`, `last_run`, `data_rows`, and `recommendation`.
"""
function check_pipeline_status(
    lakehouse_path::AbstractString,
    tiers_spec::Vector{<:NamedTuple};
    verbose::Bool = true,
)::DataFrame
    init_pipeline_manifest!(lakehouse_path)
    records = DataFrame(
        tier_id = String[],
        tier_name = String[],
        update_frequency = String[],
        status = String[],
        last_run = String[],
        data_rows = Int64[],
        recommendation = String[]
    )

    for tier in tiers_spec
        up_to_date = is_tier_up_to_date(lakehouse_path, tier.id, tier.traits, tier.deps)
        entry = get_manifest_entry(lakehouse_path, tier.id)
        last_run = entry === nothing ? "Never" : String(entry.last_run)
        status = up_to_date ? "CACHED" : (entry === nothing ? "NOT_RUN" : "STALE")
        recommendation = up_to_date ? "[SKIP] Up-to-date (cached)" :
            (entry === nothing ? "[RUN] Initial Execution Required" : "[RUN] Data/Dep Changed")
        push!(records, (
            tier_id = String(tier.id),
            tier_name = String(tier.name),
            update_frequency = String(tier.freq),
            status = status,
            last_run = last_run,
            data_rows = Int64(get(tier.traits, :rows, 0)),
            recommendation = recommendation
        ))
    end

    if verbose
        println("\n" * "="^95)
        println("TethysBayes HIERARCHICAL WORKFLOW: STATUS & RESTART RECOMMENDATIONS")
        println("="^95)
        @printf("%-28s %-22s %-10s %-22s %-20s\n", "Tier / Segment", "Update Schedule", "Status", "Last Run (UTC)", "Action Recommendation")
        println("-"^95)
        for row in eachrow(records)
            @printf("%-28s %-22s %-10s %-22s %-20s\n", row.tier_name, row.update_frequency, row.status, row.last_run, row.recommendation)
        end
        println("="^95 * "\n")
    end
    return records
end
