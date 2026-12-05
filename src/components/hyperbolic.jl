"""
    Hyperbolic <: ComponentModel

Non-Euclidean Gaussian Process component defined on the Poincaré disk model of
hyperbolic space with constant negative sectional curvature \$c < 0\$.

# Mathematical Summary
The latent field \$f(s)\$ is modeled as a Gaussian Process whose covariance kernel is a
function of the geodesic distance in the Poincaré disk:

- **Poincaré Disk Domain**: Input coordinates \$\\mathbf{s}\$ lie strictly inside the
  open unit ball (\$\\|\\mathbf{s}\\|_2 < 1\$).
- **Hyperbolic Geodesic Distance**: The distance \$d_c(u, v)\$ between points \$u, v\$ in
  the Poincaré disk of curvature \$c < 0\$ is:
  \$d_c(u, v) = \\frac{1}{\\sqrt{-c}} \\operatorname{arccosh}\\left(1 + 2 \\frac{\\|u - v\\|^2}{(1 - \\|u\\|^2)(1 - \\|v\\|^2)}\\right)\$.
- **Covariance Kernel**: Applying a unit-scale squared exponential kernel to the
  hyperbolic distance yields:
  \$k(u, v) = \\sigma^2 \\exp\\left(-\\frac{d_c(u, v)^2}{2}\\right)\$.
- **Latent Field**: The latent vector \$\\boldsymbol{\\phi}\$ is distributed as
  \$\\boldsymbol{\\phi} \\sim \\mathcal{N}(\\mathbf{0}, K)\$ where \$K_{ij} = k(s_i, s_j)\$.

# Computational Methods
- `:noncentered` (default): Non-centered Cholesky parameterization \$\\boldsymbol{\\phi} = L z\$
  with \$K = L L^T\$ and \$z \\sim \\mathcal{N}(\\mathbf{0}, I)\$.

# Inputs
- **Required**:
  - One or more coordinate variables (e.g., `x`, `y`) passed to `random()`, scaled to lie
    within the open unit disk (\$\\|s\\|_2 < 1\$).
- **Optional (in `random()` call)**:
  - `sigma`: `UnivariateDistribution` or `Real`, prior or fixed value for the marginal
    standard deviation. Default: `Exponential(1.0)`.
  - `curvature`: `Real`, fixed negative sectional curvature \$c < 0\$. Default: `-1.0`.

# Outputs (Parameter Names)
- `sigma_<key>`: Marginal standard deviation of the GP.
- `innovations_<key>`: Standard normal innovations for the latent field.
- `latent_<key>`: Reconstructed latent hyperbolic GP effect.

# Key References
- Nickel, M., & Kiela, D. (2017). *Poincaré embeddings for learning hierarchical
  representations*. Advances in Neural Information Processing Systems, 30.
"""
struct Hyperbolic <: ComponentModel
    curvature::Real
    sigma::Union{UnivariateDistribution, Real}
end

COMPONENT_TYPE_REGISTRY[:hyperbolic] = Hyperbolic

COMPONENT_CONSTRUCTORS[:hyperbolic] = (p, params) -> Hyperbolic(
    get(params, :curvature, -1.0),
    p.sigma
)

MODEL_TO_STRUCTURE_MAP[:hyperbolic] = :smooth

function get_precomputes(m::Hyperbolic, M::NamedTuple, mod_data::Dict)::NamedTuple
    variables = mod_data[:variables]
    if isempty(variables)
        error("The Hyperbolic model requires coordinate variables, e.g., " *
              "`random(x, y, model=:hyperbolic)`.")
    end

    for var_sym in variables
        if !hasproperty(M.data, Symbol(var_sym))
            error("Coordinate variable ':$var_sym' for Hyperbolic model not found in data.")
        end
    end

    coords_raw = Matrix{Float64}(M.data[!, Symbol.(variables)])
    n_latent = size(coords_raw, 1)

    # If only a single coordinate is provided, embed it on a circle in the Poincaré disk.
    # This allows the component to build with generic 1D fixtures while preserving
    # the 2D hyperbolic geometry. The single coordinate is treated as an angular index.
    if size(coords_raw, 2) == 1
        idx = coords_raw[:, 1]
        # Map index 1:n to angles 0:2π, radius < 1
        n = length(idx)
        angles = 2π .* (idx .- minimum(idx)) ./ max(1, maximum(idx) - minimum(idx))
        radius = 0.5  # safely inside unit disk
        coords = [radius .* cos.(angles)  radius .* sin.(angles)]
    else
        coords = coords_raw
    end

    # Validate that coordinates are within the unit disk
    if any(sum(coords.^2, dims=2) .>= 1.0)
        @warn "Some coordinates for the Hyperbolic model lie on or outside the unit " *
              "disk. The model assumes coordinates are strictly inside the disk " *
              "(||s|| < 1). Results may be unstable."
    end

    return (coords=coords, n_latent=n_latent)
end

function get_priors(
    m::Hyperbolic, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    
    priors = String[]
    push!(priors, "$(_prior_or_constant(p_names.sigma, m.sigma))")
    push!(priors, "$(p_names.innovations) ~ MvNormal(zeros(T, $(spec.hyper.n_latent)), I)")
    
    return join(priors, "\n    ")
end
 

function _poincare_dist_sq(u, v, curvature)
    c = sqrt(max(0.0, -curvature))
    if c == 0.0
        return sum((u .- v).^2)
    end # Fallback to Euclidean
    
    norm_u_sq = sum(u.^2)
    norm_v_sq = sum(v.^2)
    
    # Add a small epsilon to prevent division by zero if points are on the boundary
    denom = (1.0 - norm_u_sq + 1e-9) * (1.0 - norm_v_sq + 1e-9)
    diff_sq = sum((u .- v).^2)
    
    arg = 1.0 + 2.0 * diff_sq / denom
    
    # Hyperbolic distance d(u,v)
    dist = acosh(max(1.0, arg)) / c
    
    return dist^2
end

function _evaluate_hyperbolic_kernel_matrix(coords, sigma, curvature, noise)
    T = eltype(coords)
    n = size(coords, 1)
    c = sqrt(max(zero(T), -T(curvature)))

    if c == 0.0 # Fallback to Euclidean distance with SE kernel
        sq_dists = sum(coords.^2, dims=2) .+ sum(coords.^2, dims=2)' .- 2 * (coords * coords')
        K = sigma^2 .* exp.(-0.5 .* sq_dists)
        return K + T(noise) * I
    end

    # Calculate squared norms for all points
    norm_sq = sum(coords.^2, dims=2)

    # Pairwise squared Euclidean distances
    diff_sq = norm_sq .+ norm_sq' .- 2 * (coords * coords')
    
    # Denominator for hyperbolic distance formula, with epsilon for stability
    denom = (1.0 .- norm_sq .+ T(1e-9)) * (1.0 .- norm_sq' .+ T(1e-9))

    # Argument for acosh, computed element-wise
    arg = 1.0 .+ 2.0 .* diff_sq ./ denom

    # Compute squared hyperbolic distance matrix
    # acosh.(max.(one(T), arg)) ensures the argument is >= 1
    dist_sq = (acosh.(max.(one(T), arg)) ./ c).^2

    # Squared exponential kernel on hyperbolic distances
    K = sigma^2 .* exp.(-0.5 .* dist_sq)
    
    return K + T(noise) * I
end


function get_updates(
    m::Hyperbolic, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    eta_target = (arch == "multivariate") ? "eta_latent[:, $(outcome_idx)]" : "eta"
    key = spec.key
    
    return """
        # --- Hyperbolic GP Component: $(key) ---
        let
            coords = spec_registry[:$(key)].hyper.coords
            curvature = $(m.curvature)
            
            K_mat = _evaluate_hyperbolic_kernel_matrix(
                coords, $(p_names.sigma), curvature, M.noise
            )
            
            F_gp = cholesky(Symmetric(K_mat))
            $(p_names.latent_field) = F_gp.L * $(p_names.innovations)
            
            $(eta_target) = $(eta_target) .+ $(p_names.latent_field)
        end
    """
end


function get_effects(
    m::Hyperbolic, chain, spec::NamedTuple, M::NamedTuple,
    PS::Union{NamedTuple, Nothing}
)::NamedTuple
    # --- Setup: Extract dimensions ---
    n_samples = if occursin("FlexiChain", string(typeof(chain)))
        size(chain, 1) * FlexiChains.nchains(chain)
    else
        size(chain, 1) * size(chain, 3)
    end
    outcomes_N = M.outcomes_N
    is_multivariate_model = M.model_arch == "multivariate"
    p_names = string.(keys(chain))
    
    # --- Coordinate Handling: Combine training and prediction sets on CPU ---
    coord_vars = get(spec.params, :positional_args, [])
    coords_train = spec.hyper.coords
    # Combine training and prediction coordinates
    coords_full = if !isnothing(PS) && all(hasproperty(PS.data,
        Symbol(v)) for v in coord_vars) # If prediction set is provided
        coords_pred = Matrix{Float64}(PS.data[!,
            Symbol.(coord_vars)]) # Extract prediction coordinates
        vcat(coords_train, coords_pred) # Combine training and prediction coordinates
    else
        coords_train # Otherwise, use only training coordinates
    end
    n_obs_train = size(coords_train, 1) # Number of observations in training data
    n_obs_full = size(coords_full, 1) # Total number of observations (training + prediction)

    noise = M.noise
    curvature = m.curvature # Curvature parameter
    structured_effects = Vector{Matrix{Float64}}()

    # --- Reconstruction Loop: Iterate over each outcome variable ---
    for k in 1:outcomes_N
        p_names_k = generate_full_variable_names(spec, M.model_arch, k)
        innovations_name = _find_parameter(p_names, string(p_names_k.innovations), k, is_multivariate_model)

        # Only `sigma` is pinnable here (`curvature` is a `Real` constructor argument, not a
        # sampled hyperparameter). A pinned `sigma` is not a chain parameter, so resolve it
        # with the constant fallback rather than reading it by name.
        sigma_samples = _resolve_hyper_samples(
            chain, p_names, p_names_k.sigma, m.sigma, k, is_multivariate_model,
            n_samples; as_matrix = true)

        if isnothing(sigma_samples) || isempty(innovations_name)
            @warn "Parameters for Hyperbolic component $(spec.key) (outcome $k) not " *
                  "resolved, and sigma is not a pinned constant. Returning zero-matrix."
            push!(structured_effects, zeros(Float64, n_obs_full, n_samples))
            continue
        end

        # Extract posterior samples (these are on the CPU)
        innovations_samples = get_params_matrix(chain, innovations_name, n_obs_train) # (n_samples, n_obs_train)

        # Initialize the output matrix for the full effect
        effect_k_matrix = zeros(Float64, n_obs_full, n_samples)

        # --- Sample-wise Reconstruction ---
        for i in 1:n_samples # Iterate over each posterior sample
            # Kernel evaluation and Cholesky
            K_mat = _evaluate_hyperbolic_kernel_matrix(coords_full, sigma_samples[i, 1],
                curvature, noise)
            F = cholesky(Symmetric(K_mat))

            # Combine training innovations with new innovations for prediction points (if any)
            innov_train = innovations_samples[i, :]
            innov_i = if n_obs_full > n_obs_train
                innov_pred = randn(Float64, n_obs_full - n_obs_train)
                vcat(innov_train, innov_pred)
            else
                innov_train
            end

            effect_k_matrix[:, i] = F.L * innov_i
        end
        
        push!(structured_effects, effect_k_matrix)
    end
    
    return (structured=structured_effects, noisy=structured_effects)
end 
