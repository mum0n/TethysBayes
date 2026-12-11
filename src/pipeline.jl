"""
    pipeline.jl

Declarative Modular DAG Pipeline Orchestrator (`TethysBayes_pipeline`), Multi-Tier
Spatial Network Resharding, Uncertainty Propagation (EIV), and Relational
Database Harmonization for Bayesian Spatio-Temporal Models.

# Mathematical Foundation & Multi-Tier Resharding
In hierarchical ecological workflows (e.g. Bathymetry -> Substrate -> Oceanography
-> Multi-Species -> Focal Biomass), different tiers represent physical or biological
processes operating at distinct observational scales, data densities, and geometries:
- **Tier 1 (Continuous Bathymetry)**: Point soundings modeled via continuous `RFF` or `SpectralGP`.
- **Tier 2 (Sediment Properties)**: Point core grabs discretized onto a coarse graph \$G_2 = (V_2, W_2)\$.
- **Tier 3 (Hydrography)**: Space-time CTD ocean casts on regular grid \$G_3 = (V_3, W_3)\$.
- **Tier 4 (Multispecies Assemblage)**: Trawl surveys on stratified stratum mesh \$G_4 = (V_4, W_4)\$.
- **Tier 5 (Target Species / Focal Assessment)**: Management area or fine master mesh \$G_{\\text{master}}\$.

### Information Transfer & Network Resharding:
- **Continuous-to-Discrete Evaluation**:
  For continuous models (\$f(\\mathbf{s})\$), the posterior mean and variance are evaluated
  directly at the target network's coordinates \$\\mathbf{s}_j \\in V_{\\text{dest}}\$:
  \$\\hat{z}(\\mathbf{s}_j) = \\mathbb{E}[f(\\mathbf{s}_j) \\mid \\mathcal{D}], \\quad \\hat{\\sigma}^2(\\mathbf{s}_j) = \\text{Var}(f(\\mathbf{s}_j) \\mid \\mathcal{D})\$
- **Discrete Mesh-to-Mesh Transfer (Area / Distance Weighting)**:
  For fields defined on areal units \$V_{\\text{src}} = \\{A_1, \\dots, A_m\\}\$ transferred to
  \$V_{\\text{dest}} = \\{B_1, \\dots, B_n\\}\$, the transfer matrix \$P \\in \\mathbb{R}^{n \\times m}\$ satisfies:
  \$P_{j, i} = \\frac{\\text{Area}(B_j \\cap A_i)}{\\text{Area}(B_j)}, \\quad \\sum_i P_{j, i} = 1\$
  \$\\mathbf{u}_{\\text{dest}} = P \\mathbf{u}_{\\text{src}}, \\quad \\text{Var}(\\mathbf{u}_{\\text{dest}}) = P \\text{Cov}(\\mathbf{u}_{\\text{src}}) P^\\top\$
- **Master Network Harmonization**:
  Upon pipeline completion, all upstream physical, sediment, oceanographic, and community
  covariates are resharded and joined onto \$G_{\\text{master}}\$, persisting Parquet tables
  in the Tethys lakehouse and exporting GIS GeoJSON files.

Version: v1.0.0
"""

# ==============================================================================
# SPATIAL NETWORK RESHARDING & TRANSFER OPERATORS
# ==============================================================================

"""
    compute_network_transfer_matrix(au_src::NamedTuple, au_dest::NamedTuple)

Computes the spatial interpolation / resharding matrix \$P \\in \\mathbb{R}^{n_{\\text{dest}} \\times n_{\\text{src}}}\$
between two areal unit spatial partitions.

Uses polygon geometric area-overlap weighting via `LibGEOS.intersection` when polygons
are available, with automated coordinate alignment, AABB envelope pre-filtering, and
row-stochastic normalization. Falls back to k-nearest inverse-distance-weighted (IDW)
centroid mapping if geometries are absent.
"""

# ==============================================================================
# DECLARATIVE PIPELINE ORCHESTRATOR ENGINE
# ==============================================================================

"""
    PipelineTierSpec

Specification for a single hierarchical modeling tier in `TethysBayes_pipeline`.
"""
struct PipelineTierSpec
    name::Symbol
    formula::String
    data::DataFrame
    au::Union{NamedTuple, Nothing}
    W::Union{AbstractMatrix, Nothing}
    sampler::Any
    n_samples::Int
    derivatives::Vector{Symbol}
    radii::Vector{Float64}
    eiv_inputs::Vector{Symbol}
    options::Dict{Symbol, Any}
end

function PipelineTierSpec(
    name::Symbol, conf::NamedTuple
)
    formula = string(get(conf, :formula, ""))
    data = get(conf, :data, DataFrame())
    au = get(conf, :au, nothing)
    W = get(conf, :W, nothing)
    sampler = get(conf, :sampler, NUTS(20, 0.65))
    n_samples = get(conf, :n_samples, 50)
    derivatives = get(conf, :derivatives, Symbol[])
    radii = get(conf, :radii, Float64[10.0, 20.0])
    eiv_inputs = get(conf, :eiv_inputs, Symbol[])
    
    opts = Dict{Symbol, Any}()
    for (k, v) in pairs(conf)
        if !(k in [:formula, :data, :au, :W, :sampler, :n_samples, :derivatives, :radii, :eiv_inputs])
            opts[k] = v
        end
    end

    return PipelineTierSpec(
        name, formula, data, au, W, sampler, n_samples, derivatives, radii, eiv_inputs, opts
    )
end

"""
    PipelineResult

Complete execution artifacts, multi-tier models, chains, lakehouse path,
and harmonized master datasets produced by `TethysBayes_pipeline`.
"""
struct PipelineResult
    tier_names::Vector{Symbol}
    models::Dict{Symbol, DynamicPPL.Model}
    chains::Dict{Symbol, Any}
    results::Dict{Symbol, Any}
    derivatives::Dict{Symbol, Any}
    tier_networks::Dict{Symbol, Union{NamedTuple, Nothing}}
    master_au::NamedTuple
    master_summary::DataFrame
    lakehouse_path::String
end

# ==============================================================================
# PUBLIC API (`TethysBayes_pipeline`)
# ==============================================================================

"""
    TethysBayes_pipeline(tiers...; master_au=nothing, lakehouse_path="pipeline_runs/latest", jld2_path=nothing, geojson_path=nothing, verbose=true)

Executes a multi-tier Bayesian Spatio-Temporal Model (TethysBayes) hierarchical pipeline
with automated network resharding, Errors-in-Variables (EIV) uncertainty propagation,
Tethys lakehouse persistence, and master network harmonization.

# Arguments
- `tiers...`: Pairs of `:tier_name => (formula=..., data=..., [au=...], [W=...], ...)`
- `master_au::NamedTuple`: The master spatial network / partition for final harmonization.
  If `nothing`, defaults to the network of the final tier.
- `lakehouse_path::Union{AbstractString, Nothing}`: Relative path within the TethysBayes lakehouse namespace. Pass `nothing` to disable persistence.
- `jld2_path::Union{String, Nothing}`: Optional file path to persist complete pipeline state.
- `geojson_path::Union{String, Nothing}`: Optional file path to export harmonized master GIS GeoJSON.
- `verbose::Bool`: Whether to print progress diagnostics (default: `true`).

# Returns
A `PipelineResult` object containing all models, chains, derivatives, the lakehouse path, and
the unified master summary DataFrame.
"""
function TethysBayes_pipeline(
    tiers::Pair{Symbol, <:NamedTuple}...;
    master_au::Union{NamedTuple, Nothing}=nothing,
    lakehouse_path::Union{AbstractString, Nothing}="pipeline_runs/latest",
    jld2_path::Union{AbstractString, Nothing}=nothing,
    geojson_path::Union{AbstractString, Nothing}=nothing,
    verbose::Bool=true
)
    tier_specs = [PipelineTierSpec(p.first, p.second) for p in tiers]
    n_tiers = length(tier_specs)
    storage_root = isnothing(lakehouse_path) ? nothing :
        _resolve_bayes_lakehouse_path(lakehouse_path; create = true)

    if n_tiers == 0
        error("TethysBayes_pipeline requires at least one modeling tier.")
    end

    models = Dict{Symbol, DynamicPPL.Model}()
    chains = Dict{Symbol, Any}()
    results = Dict{Symbol, Any}()
    derivatives = Dict{Symbol, Any}()
    tier_networks = Dict{Symbol, Union{NamedTuple, Nothing}}()
    tier_predictions = Dict{Symbol, DataFrame}()
    tier_unit_predictions = Dict{Symbol, Any}()

    if verbose
        println("\n==============================================================================")
        println("  TethysBayes HIERARCHICAL MODULAR DAG PIPELINE ORCHESTRATOR")
        println("  Tiers: $(join([string(t.name) for t in tier_specs], " -> "))")
        println("  Tethys lakehouse: $(something(storage_root, "disabled"))")
        println("==============================================================================\n")
    end

    # --- Sequential Execution Across Tiers ---
    for (t_idx, spec) in enumerate(tier_specs)
        t_name = spec.name
        if verbose
            println("--- [Tier $(t_idx)/$(n_tiers)]: $(uppercase(string(t_name))) ---")
            println("  Formula: $(spec.formula)")
        end

        cur_df = copy(spec.data)
        cur_au = spec.au
        cur_W = spec.W

        # Auto-resolve network if W not explicitly supplied but au is available
        if isnothing(cur_W) && !isnothing(cur_au) && hasproperty(cur_au, :W)
            cur_W = cur_au.W
        end

        # Propagate Upstream Covariates (EIV & Predictions)
        for (prev_name, prev_pred_df) in tier_predictions
            # Check if any column or tier name is referenced in formula
            val_col = Symbol("$(prev_name)_mean")
            sd_col = Symbol("$(prev_name)_sd")

            if hasproperty(prev_pred_df, val_col) && (
                occursin(string(prev_name), spec.formula) || 
                occursin(string(val_col), spec.formula)
            )
                # Map upstream prediction to current tier dataframe
                prev_spec = tier_specs[findfirst(s -> s.name == prev_name, tier_specs)]
                prev_au = tier_networks[prev_name]

                # Match coordinates or spatial units
                cur_xy = try _detect_xy_columns(cur_df) catch; nothing end
                prev_xy = try _detect_xy_columns(prev_pred_df) catch; nothing end

                if !isnothing(cur_xy) && !isnothing(prev_xy)
                    # Coordinate-based nearest neighbor / interpolation mapping
                    kdt = KDTree(hcat(prev_pred_df[!, prev_xy[1]], prev_pred_df[!, prev_xy[2]])')
                    query_pts = hcat(cur_df[!, cur_xy[1]], cur_df[!, cur_xy[2]])'
                    nns, _ = knn(kdt, query_pts, 1)
                    nn_idxs = [n[1] for n in nns]
                    cur_df[!, prev_name] = prev_pred_df[!, val_col][nn_idxs]
                    cur_df[!, Symbol("$(prev_name)_se")] = prev_pred_df[!, sd_col][nn_idxs]
                elseif hasproperty(cur_df, :s_idx) && !isnothing(cur_au) && !isnothing(prev_au)
                    # Mesh-to-mesh resharding transfer
                    if haskey(tier_unit_predictions, prev_name)
                        resharded = reshard_spatial_field(
                            tier_unit_predictions[prev_name], prev_au, cur_au; mode=:samples
                        )
                        cur_df[!, prev_name] = resharded.mean[cur_df.s_idx]
                        cur_df[!, Symbol("$(prev_name)_se")] = resharded.std[cur_df.s_idx]
                    else
                        P_trans = compute_network_transfer_matrix(prev_au, cur_au)
                        u_means = [mean(prev_pred_df[!, val_col][prev_pred_df.s_idx .== i]) for i in 1:prev_au.n_units]
                        u_sds   = [mean(prev_pred_df[!, sd_col][prev_pred_df.s_idx .== i]) for i in 1:prev_au.n_units]
                        unit_means = Vector{Float64}(P_trans * u_means)
                        unit_sds = Vector{Float64}(sqrt.(P_trans * (u_sds .^ 2)))
                        cur_df[!, prev_name] = unit_means[cur_df.s_idx]
                        cur_df[!, Symbol("$(prev_name)_se")] = unit_sds[cur_df.s_idx]
                    end
                end
            end
        end



        # Fit Model & Sample Posterior
        
        # wrap in trampoline
        
        function _sample_tier_model(m, sampler, n_samples)
            return Base.invokelatest(sample, m, sampler, n_samples; progress=false)
        end
 
        m_tier = if !isnothing(cur_W)
            TethysBayes_core(spec.formula, cur_df, @__MODULE__; W=cur_W, verbose=false)
        else
            TethysBayes_core(spec.formula, cur_df, @__MODULE__; verbose=false)
        end

         
        chn_tier = _sample_tier_model(m_tier, spec.sampler, spec.n_samples)
        
        res_tier = model_results_comprehensive(m_tier, chn_tier; alpha=0.05)
 
        models[t_name] = m_tier
        chains[t_name] = chn_tier
        results[t_name] = res_tier
        tier_networks[t_name] = cur_au

        # Compute Surface Derivatives if requested
        if !isempty(spec.derivatives)
            cur_xy = try _detect_xy_columns(cur_df) catch; nothing end
            coords_query = if !isnothing(cur_xy)
                cur_df[:, [cur_xy[1], cur_xy[2]]]
            elseif !isnothing(cur_au)
                DataFrame(s_x = [c[1] for c in cur_au.centroids], s_y = [c[2] for c in cur_au.centroids])
            else
                nothing
            end

            if !isnothing(coords_query)
                deriv_res = TethysBayes_surface_derivatives(
                    m_tier, chn_tier, coords_query;
                    metrics=spec.derivatives,
                    radii=spec.radii,
                    return_samples=true
                )
                derivatives[t_name] = deriv_res
            end
        end

        # Generate Predictions DataFrame for Downstream Sharing
        pred_df = copy(cur_df)
        pred_res = predict(m_tier, chn_tier, cur_df)
        pred_df[!, Symbol("$(t_name)_mean")] = pred_res.predictions_denoised.mean
        pred_df[!, Symbol("$(t_name)_sd")] = pred_res.predictions_denoised.std
        tier_predictions[t_name] = pred_df

        # Unit-level predictions on the tier's spatial network
        if !isnothing(cur_au)
            df_units = DataFrame(
                s_idx = 1:cur_au.n_units,
                s_x = [c[1] for c in cur_au.centroids],
                s_y = [c[2] for c in cur_au.centroids]
            )
            for col in names(cur_df)
                if !(col in ["s_idx", "s_x", "s_y", string(t_name), "y_obs"])
                    if eltype(cur_df[!, col]) <: Number
                        df_units[!, col] = fill(mean(skipmissing(cur_df[!, col])), cur_au.n_units)
                    else
                        df_units[!, col] = fill(first(cur_df[!, col]), cur_au.n_units)
                    end
                end
            end
            try
                pred_res_u = predict(m_tier, chn_tier, df_units)
                tier_unit_predictions[t_name] = pred_res_u.predictions_denoised
            catch
                u_m = [mean(pred_df[!, Symbol("$(t_name)_mean")][pred_df.s_idx .== i]) for i in 1:cur_au.n_units]
                u_s = [mean(pred_df[!, Symbol("$(t_name)_sd")][pred_df.s_idx .== i]) for i in 1:cur_au.n_units]
                tier_unit_predictions[t_name] = (mean=u_m, std=u_s, samples=nothing)
            end
        end

        # Persist each tier's posterior draws as a lakehouse Parquet table.
        if storage_root !== nothing
            table_name = "tier_$(t_idx)_$(t_name)"
            save_posterior_samples(
                storage_root, chn_tier, m_tier;
                table_name = table_name, overwrite = true
            )
            verbose && println("  Saved posterior samples to lakehouse table: $(table_name)")
        end
    end

    # --- Final Master Network Harmonization ---
    final_master_au = !isnothing(master_au) ? master_au : tier_networks[tier_specs[end].name]
    if isnothing(final_master_au)
        # Construct fallback master mesh from bounding coordinates
        all_x = Float64[]
        all_y = Float64[]
        for s in tier_specs
            s_xy = try _detect_xy_columns(s.data) catch; nothing end
            if !isnothing(s_xy)
                append!(all_x, s.data[!, s_xy[1]])
                append!(all_y, s.data[!, s_xy[2]])
            end
        end
        final_master_au = assign_spatial_units(all_x, all_y; target_units=30)
    end

    n_master = final_master_au.n_units
    master_df = DataFrame(
        unit_id = 1:n_master,
        s_x = [c[1] for c in final_master_au.centroids],
        s_y = [c[2] for c in final_master_au.centroids]
    )

    # Add WKT geometry column if polygons exist
    if hasproperty(final_master_au, :polygons)
        wkt_strings = String[]
        for poly in final_master_au.polygons
            poly_closed = copy(poly)
            if !isempty(poly) && poly[1] != poly[end]
                push!(poly_closed, poly[1])
            end
            coords_str = join(["$(pt[1]) $(pt[2])" for pt in poly_closed], ", ")
            push!(wkt_strings, "POLYGON(($(coords_str)))")
        end
        master_df[!, :geom_wkt] = wkt_strings
    end

    # Reshard / evaluate all tiers onto master network
    for (t_name, pred_df) in tier_predictions
        src_au = tier_networks[t_name]
        val_col = Symbol("$(t_name)_mean")
        sd_col = Symbol("$(t_name)_sd")

        if !isnothing(src_au) && haskey(tier_unit_predictions, t_name)
            resharded = reshard_spatial_field(
                tier_unit_predictions[t_name], src_au, final_master_au; mode=:samples
            )
            master_df[!, val_col] = resharded.mean
            master_df[!, sd_col] = resharded.std
        elseif !isnothing(src_au)
            P_master = compute_network_transfer_matrix(src_au, final_master_au)
            u_means = [mean(pred_df[!, val_col][pred_df.s_idx .== i]) for i in 1:src_au.n_units]
            u_sds   = [mean(pred_df[!, sd_col][pred_df.s_idx .== i]) for i in 1:src_au.n_units]
            master_df[!, val_col] = Vector{Float64}(P_master * u_means)
            master_df[!, sd_col] = Vector{Float64}(sqrt.(P_master * (u_sds .^ 2)))
        else
            pred_xy = try _detect_xy_columns(pred_df) catch; nothing end
            if !isnothing(pred_xy)
                kdt = KDTree(hcat(pred_df[!, pred_xy[1]], pred_df[!, pred_xy[2]])')
                q_pts = hcat(master_df.s_x, master_df.s_y)'
                nns, _ = knn(kdt, q_pts, 1)
                idxs = [n[1] for n in nns]
                master_df[!, val_col] = pred_df[!, val_col][idxs]
                master_df[!, sd_col] = pred_df[!, sd_col][idxs]
            end
        end
    end

    if storage_root !== nothing
        write_tier_table!(storage_root, master_df, "master_harmonized_summary")
    end

    # Export GeoJSON if requested
    if !isnothing(geojson_path)
        export_spatial_results_to_geojson(geojson_path, master_df, final_master_au)
    end

    # Save JLD2 bundle if requested
    if !isnothing(jld2_path)
        state_path = _resolve_bayes_lakehouse_path(jld2_path)
        endswith(lowercase(state_path), ".jld2") || (state_path *= ".jld2")
        mkpath(dirname(state_path))
        JLD2.jldsave(state_path;
            models=models, chains=chains, results=results,
            derivatives=derivatives, master_summary=master_df, master_au=final_master_au
        )
    end

    if verbose
        println("\n==============================================================================")
        println("  PIPELINE EXECUTION COMPLETE")
        println("  Master Network Units: $(n_master)")
        println("  Harmonized Summary Table: 'master_harmonized_summary'")
        println("==============================================================================\n")
    end

    return PipelineResult(
        [s.name for s in tier_specs],
        models,
        chains,
        results,
        derivatives,
        tier_networks,
        final_master_au,
        master_df,
        something(storage_root, "")
    )
end
