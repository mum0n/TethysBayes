# GeoParquet-backed lakehouse storage helpers for TethysBayes.
# Resolves namespace-scoped collection directories, validates table identifiers,
# stages atomic Parquet writes via Tethys storage handles, and handles CSV export.

const _TETHYSBAYES_LAKEHOUSE_NAMESPACE = "TethysBayes"
const _TETHYSBAYES_STORAGE_ANCHOR = "_tethys_storage.parquet"

function _resolve_bayes_lakehouse_path(path::AbstractString; create::Bool = false)
    raw = String(path)
    isempty(strip(raw)) && throw(ArgumentError("Lakehouse path cannot be empty."))
    occursin(r"\.(duckdb|db)$"i, raw) && throw(ArgumentError(
        "Database-file paths are unsupported. Pass a lakehouse collection directory."))

    if isabspath(raw)
        resolved = normpath(raw)
        create && mkpath(resolved)
        return resolved
    end

    relative = normpath(raw)
    relative in (".", "") && return Tethys.lakehouse_dir(
        _TETHYSBAYES_LAKEHOUSE_NAMESPACE; create = create)
    first(splitpath(relative)) == ".." && throw(ArgumentError(
        "Relative TethysBayes storage paths cannot escape the shared lakehouse."))

    parts = splitpath(relative)
    return Tethys.lakehouse_dir(
        _TETHYSBAYES_LAKEHOUSE_NAMESPACE, parts...; create = create)
end

function _open_bayes_storage(path::AbstractString; read_only::Bool = false)
    root = _resolve_bayes_lakehouse_path(path; create = !read_only)
    return Tethys.open_tethys_storage(
        joinpath(root, _TETHYSBAYES_STORAGE_ANCHOR);
        backend = :geoparquet,
        read_only = read_only,
        create = !read_only
    )
end

function _validate_bayes_table_name(table_name::AbstractString)
    name = String(table_name)
    occursin(r"^[A-Za-z0-9_-]+$", name) || throw(ArgumentError(
        "Invalid lakehouse table name $(repr(name)); use letters, digits, '_' or '-'."))
    return name
end

function _normalized_bayes_table(df::DataFrame)
    normalized = copy(df)
    for column in names(normalized)
        values = normalized[!, column]
        if Base.nonmissingtype(eltype(values)) <: Symbol
            normalized[!, column] = [ismissing(value) ? missing : string(value) for value in values]
        end
    end
    return normalized
end

function _write_bayes_table(
    path::AbstractString,
    table_name::AbstractString,
    df::DataFrame;
    overwrite::Bool = true
)
    isempty(df) && return nothing
    name = _validate_bayes_table_name(table_name)
    root = _resolve_bayes_lakehouse_path(path; create = true)
    target = joinpath(root, name * ".parquet")
    isfile(target) && !overwrite && throw(ArgumentError(
        "Lakehouse table '$name' already exists at '$target'. Pass overwrite=true to replace it."))

    temporary_name = "_staging_$(time_ns())"
    storage = _open_bayes_storage(root)
    temporary = joinpath(root, temporary_name * ".parquet")
    try
        Tethys.write_storage_variable!(storage, temporary_name, _normalized_bayes_table(df))
    finally
        Tethys.close_tethys_storage(storage)
    end

    try
        mv(temporary, target; force = true)
    finally
        isfile(temporary) && rm(temporary; force = true)
    end
    return target
end

function _has_bayes_table(path::AbstractString, table_name::AbstractString)
    name = _validate_bayes_table_name(table_name)
    root = _resolve_bayes_lakehouse_path(path)
    return isfile(joinpath(root, name * ".parquet"))
end

function _read_bayes_table(path::AbstractString, table_name::AbstractString)::DataFrame
    name = _validate_bayes_table_name(table_name)
    root = _resolve_bayes_lakehouse_path(path)
    target = joinpath(root, name * ".parquet")
    isfile(target) || throw(ArgumentError("Lakehouse table '$name' not found at '$target'."))

    storage = _open_bayes_storage(root; read_only = true)
    try
        return DataFrame(Tethys.read_storage_variable(storage, name))
    finally
        Tethys.close_tethys_storage(storage)
    end
end

function _list_bayes_tables(path::AbstractString)
    root = _resolve_bayes_lakehouse_path(path)
    isdir(root) || return String[]
    storage = _open_bayes_storage(root; read_only = true)
    try
        return Tethys.list_storage_variables(storage)
    finally
        Tethys.close_tethys_storage(storage)
    end
end

function _csv_field(value)
    value === missing && return ""
    text = string(value)
    if occursin(',', text) || occursin('"', text) || occursin('\n', text) || occursin('\r', text)
        return "\"" * replace(text, "\"" => "\"\"") * "\""
    end
    return text
end

function _write_bayes_csv(path::AbstractString, df::DataFrame)
    parent = dirname(path)
    isempty(parent) || mkpath(parent)
    open(path, "w") do io
        println(io, join(_csv_field.(names(df)), ','))
        for row in eachrow(df)
            println(io, join((_csv_field(value) for value in row), ','))
        end
    end
    return path
end
