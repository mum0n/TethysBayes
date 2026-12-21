"""
    module TethysBayes

Bayesian spatio-temporal modeling and inference framework.
"""
module TethysBayes

    # Re-export core dependencies required at the user level for model specification,
    # probability distributions, random number generation, and tabular data handling.
    using Reexport

    @reexport using Random 
    @reexport using Distributions
    @reexport using Turing
    @reexport using DataFrames
    
    using 
        AbstractGPs, 
        AbstractMCMC,
        DynamicPPL,
        AdvancedVI,
        GLM,
        StatsBase,
        Statistics, 
        ADTypes,
        KernelAbstractions,
        Bijectors,
        CategoricalArrays,
        Clustering,
        Dates,
        DelaunayTriangulation,
        DimensionalData,

        LogExpFunctions,
        Distances,
        FFTW,
        FillArrays,
        FlexiChains,
        Graphs,
        HypothesisTests,
        Interpolations,
        JLD2,
        KernelFunctions,
        LibGEOS,
        LinearAlgebra,
        NamedArrays,
        NearestNeighbors,
        Optim,
        Optimisers,
        OrderedCollections,
        PDMats,
        Printf,
        PosteriorStats,
        PrecompileTools,
        SHA,
        SparseArrays,
        SpecialFunctions,
        StaticArrays,
        StatsModels,
        ForwardDiff,
        ReverseDiff,
        Enzyme,     
        Wavelets, 
        WaveletsExt, 
        NNlib, 
        CoordRefSystems, 
        Unitful

    # Import the public API of Tethys.Partitioning explicitly while keeping internal
    # methods (such as `_compute_scaling_factor`) isolated from `model.jl` dispatch tables.
    import Tethys
    using Tethys.Partitioning:
        assign_spatial_units,
        assign_spatial_units_inferred,
        assign_time_units,
        assign_spatiotemporal_units,
        discretize_data,
        spatial_block_cv,
        spatial_weights_matrix,
        spatial_knn_graph,
        spatial_radius_graph,
        scaling_factor_bym2,
        expand_hull,
        build_hex_mesh,
        map_point_to_units,
        lonlat_to_xy_km,
        xy_km_to_lonlat,
        reshard_spatial_field,
        compute_network_transfer_matrix,
        summarize_sample_matrix,
        libgeos_lattice_adjacency_matrix,
        get_polygon_area,
        get_coords_from_geom,
        estimate_local_kde_with_extrapolation,
        _detect_xy_columns,
        _detect_time_column,
        STANDARD_SPATIAL_COORDINATE_PAIRS,
        STANDARD_TEMPORAL_CANDIDATES

    # Unified visualization and mapping engine (consolidated into Tethys)
    using Tethys: TethysPlots
    @reexport using Tethys

    # Export thin wrappers for essential symbols from demoted packages.
    export LatLon, Mercator, Cartesian
    export @u_str, ustrip

    srcdir = @__DIR__  # TethysBayes/src
    rootdir = dirname(srcdir) # TethysBayes
    docsdir = joinpath(rootdir, "docs") # TethysBayes/docs

    # Bayesian-specific diagnostic plotting stubs for TethysBayesPlotsExt extension
    function TethysBayes_plots end
    function _TethysBayes_plots_impl end
    function model_results_plots end
    function par_credible_interval_plot end
    function par_forest_plot end
    function plot_ppc end
    function plot_prior_vs_posterior end
    function plot_marginal_effects end
    function plot_spatial_residuals end
    function plot_spatiotemporal_facets end

    # Core framework files 
    include( "definitions.jl")  # must be first
    
    # order is important:
    include( "data.jl")
    include( "derivatives.jl")
    include("lakehouse_storage.jl")
    include("lakehouse_manifest.jl")
    include("hierarchical.jl")
    include("input_output.jl")
    include("lakehouse_results.jl")
    include( "leaflet.jl")
    include( "likelihoods.jl")
    include( "model.jl")
    include( "parameters.jl")
    # `partitioning.jl` was relocated into Tethys.Partitioning.
    include( "pipeline.jl")
    include( "reconstruction.jl")  
    include( "par.jl")

    # Sort component files alphabetically so top-level registration into
    # `COMPONENT_TYPE_REGISTRY`, `COMPONENT_CONSTRUCTORS`, and `MODEL_TO_STRUCTURE_MAP`
    # occurs in a deterministic order across filesystems.
    components_dir = joinpath(srcdir, "components")

    for f in sort(readdir(components_dir))
        if endswith(f, ".jl")
            include(joinpath(components_dir, f))
        end
    end

    # work in progress: 
    # include( joinpath(docsdir, "hierarchical_workflow", "hierarchical_workflow.jl") )


    # User-facing API exports
    export 
        @tbm,
        TethysBayes_config,
        model_results_comprehensive,
        convert_to_chains,
        reconstruct,
        get_optimal_sampler,
        precompute_step_sizes,
        predict,
        show_model,
        TethysBayes_surface_derivatives,
        compute_topographic_metrics,
        generate_rff_params,
        build_structure_template,
        TethysBayes_pipeline,
        compute_network_transfer_matrix,
        reshard_spatial_field,
        summarize_sample_matrix,
        PipelineResult,
        PipelineTierSpec,
        TethysBayes_cv_orchestrator,
        TethysBayes_plots,
        plot_spatial_surface,
        TethysBayes_sample,
        save_plots,
        NESTED_COUPLING_MODES,
        STANDARD_SPATIAL_COORDINATE_PAIRS,
        STANDARD_TEMPORAL_CANDIDATES,
        STANDARD_SPATIAL_UNIT_CANDIDATES,
        STANDARD_SEASONAL_CANDIDATES,
        STANDARD_GROUP_CANDIDATES,

        assign_spatial_units_inferred, 
        plot_kde_simple,
        assign_spatial_units, 
        assign_time_units, 
        assign_spatiotemporal_units,
        discretize_data, 
        TethysBayes_data, 
        expand_hull, 
        generate_mock_hierarchical_datasets,
        map_to_units,
        spatial_block_cv, 
        spatial_weights_matrix, 
        spatial_knn_graph,
        spatial_radius_graph, 
        scaling_factor_bym2,
        load_open_bathymetry,
        extract_hydrodynamic_dataset,
        build_hex_mesh,
        map_point_to_units,
        lonlat_to_xy_km,
        xy_km_to_lonlat,

        ParamRegistry, 
        ParamDescriptor, 
        build_param_registry,
        calibrate_param_registry, 
        get_samples, 
        get_param_samples,
        get_descriptors_by_role,
        get_effects,

        # Model Architecture taxonomy
        AbstractModelArchitecture,
        UnivariateArchitecture,
        MultivariateArchitecture,
        MultifidelityArchitecture,
 
        create_theme, 
        choropleth, 
        timeseries_ci, 
        spatial_graph_plot,
        render_paths!, 
        map_point_occupancy, 
        save_plot, 
        model_results_plots,
        plot_hsi_choropleth, 
        plot_diffusion_map, 
        plot_residence_time_map,
        plot_advection_arrows, 
        plot_hexagonal_field,
        plot_hydrodynamic_stratification,
        plot_hydrodynamic_diffusion,
        plot_hydrodynamic_section,
        householder_to_eigenvector, 
        eigenvector_to_householder,

        # Leaflet Interactive HTML System exports
        LeafletMap, 
        save_html, 
        utm_to_lonlat, 
        lonlat_to_utm,
        leaflet_choropleth, 
        leaflet_spatial_graph,
        leaflet_hsi_map, 
        leaflet_diffusion_map, 
        leaflet_residence_time_map,
        leaflet_advection_arrows, 
        leaflet_spacetime_map,

        # Input / Output & Persistence exports
        save_TethysBayes_model,
        load_TethysBayes_model,
        TethysBayes_SCHEMA_VERSION,

        save_TethysBayes_results, 
        load_TethysBayes_results, 
        load_TethysBayes_table,
        list_TethysBayes_tables,
        save_posterior_samples,
        load_posterior_samples,
        append_posterior_samples, 
        extend_sampling,
        save_TethysBayes_bundle, 
        load_TethysBayes_bundle,
        export_spatial_results_to_geojson, 
        extract_posterior_priors,
        extract_prior_posterior,
        PriorPosteriorBundle,
        save_model_ensemble, 
        bma_weighted_predictions, 
        save_out_of_sample_predictions,
        export_results_to_csv,

        # Hierarchical Pipeline & Provenance exports
        compute_data_traits, 
        init_pipeline_manifest!, 
        write_tier_table!, 
        read_tier_table, 
        has_tier_table,
        get_manifest_entry, 
        update_manifest_entry!, 
        is_tier_up_to_date,
        check_pipeline_status,
        
        par_from_posterior, 
        summarize_par_effects, 
        par_counterfactual,
        export_par_to_table,
        par_credible_interval_plot, 
        par_forest_plot  


    # ---------------------------------------------------------------------------
    # Runtime namespace for generated model code
    #
    # Code emitted by `TethysBayes_text_assembler` is evaluated inside
    # `_GeneratedModelRuntime`, isolating its symbol resolution from top-level imports.
    # Package functions referenced by generated model bodies must be explicitly bound
    # via `_GENERATED_CODE_HELPERS`.
    # ---------------------------------------------------------------------------
    module _GeneratedModelRuntime
        using Turing
        using DynamicPPL
        using Distributions
        using LinearAlgebra
        using Statistics
        using Random
        using LogExpFunctions
        using FFTW
        using CategoricalArrays
        using Interpolations
        using SparseArrays
    end

    # Package helper functions bound into `_GeneratedModelRuntime` for generated model evaluation.
    const _GENERATED_CODE_HELPERS = Symbol[
        :_model_float_type,
        :TethysBayes_Likelihood,
        :evaluate_kernel_matrix,
        :evaluate_cross_kernel_matrix,
        :_sparse_gp_lambda_diag,
        :_zero_null_modes!,
        :anisotropic_matern_spectral_density,
        :householder_to_eigenvector,
        :ar1_statespace,
        :ar2_statespace,
        :_adaptivesmooth_log_marginal_likelihood,
        :_ar1_log_marginal_likelihood,
        :_ar2_log_marginal_likelihood,
        :_barycentric_log_marginal_likelihood,
        :_bcgn_log_marginal_likelihood,
        :_besag_log_marginal_likelihood,
        :_bspline_log_marginal_likelihood,
        :_bym2_log_marginal_likelihood,
        :_cyclic_log_marginal_likelihood,
        :_gp_log_marginal_likelihood,
        :_icar_log_marginal_likelihood,
        :_iid_log_marginal_likelihood,
        :_leroux_log_marginal_likelihood,
        :_moran_log_marginal_likelihood,
        :_pspline_log_marginal_likelihood,
        :_rff_log_marginal_likelihood,
        :_rw1_log_marginal_likelihood,
        :_rw2_log_marginal_likelihood,
        :_sar_log_marginal_likelihood,
        :_spde_log_marginal_likelihood,
        :_tps_log_marginal_likelihood,
        :TethysBayes_fourier_basis,
        :TethysBayes_tensor_product_wavelet_basis,
        :_evaluate_hyperbolic_kernel_matrix,
        :_ifft_real,
    ]
    for _helper in _GENERATED_CODE_HELPERS
        isdefined(@__MODULE__, _helper) || error(
            "generated-code helper `$_helper` is not defined; it is declared in " *
            "_GENERATED_CODE_HELPERS but missing from TethysBayes")
        Core.eval(_GeneratedModelRuntime, Expr(:const, _helper, getfield(@__MODULE__, _helper)))
    end

    # ---------------------------------------------------------------------------
    # Precompilation workload
    #
    # Exercises formula parsing, configuration, code generation, model instantiation,
    # prior sampling, and chain conversion at precompile time.
    # ---------------------------------------------------------------------------
    PrecompileTools.@setup_workload begin
        _wl_df = DataFrames.DataFrame(
            y = [3.0, 5.0, 4.0, 6.0, 2.0, 7.0],
            x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            s_idx = [1, 2, 3, 4, 5, 6],
        )
        _wl_W = spatial_knn_graph([(Float64(i), 0.0) for i in 1:6], 2)[2]

        _wl_m = TethysBayes_core(
            "likelihood(y, family=poisson) ~ intercept() + fixed(x) + random(s_idx, model=bym2)",
            _wl_df, TethysBayes; W = _wl_W, verbose = false)

        # Exercises model evaluation, the world-age trampoline and chain construction.
        _wl_chn = sample(_wl_m, Turing.Prior(), 3; progress = false, check_model = false)
        convert_to_chains(_wl_chn)
    end

end # module TethysBayes

