"""
    GP <: ComponentModel

Full Gaussian Process (Kriging) component model. Evaluates the exact dense covariance
matrix across all observation coordinates for a specified stationary kernel function.

# Mathematical Summary
The latent field \$f(x)\$ is modeled as a realization of a zero-mean Gaussian Process:
\$f(x) \\sim \\mathcal{GP}(0, k(x, x'))\$.

For the isotropic Squared Exponential (SE) kernel:
\$k(x, x') = \\sigma^2 \\exp\\left(-\\frac{\\|x - x'\\|^2}{2\\ell^2}\\right)\$
where \$\\sigma^2\$ is the marginal variance and \$\\ell\$ is the characteristic length scale.

For anisotropic (Automatic Relevance Determination, ARD) kernels, each coordinate axis
\$d \\in \\{1, \\dots, D\\}\$ is scaled by an independent length scale \$\\ell_d\$:
\$k(x, x') = \\sigma^2 \\exp\\left(-\\frac{1}{2} \\sum_{d=1}^D \\frac{(x_d - x'_d)^2}{\\ell_d^2}\\right)\$.

At the observed coordinates \$X\$, the latent vector is distributed as
\$f \\sim \\mathcal{N}(0, K)\$ where \$K_{ij} = k(x_i, x_j)\$.

# Computational Methods
- `:noncentered` (default): Non-centered parameterization \$f = L z\$ where \$K = L L^T\$
  and \$z \\sim \\mathcal{N}(0, I)\$.
- `:centered`: Direct sampling from \$\\mathcal{N}(0, K)\$.
- `:marginalized`: Exact analytical marginalization of the latent Gaussian field \$f\$.

# Inputs
- **Required**:
  - One or more coordinate variables (e.g., `x`, `y`) passed to `random()`.
- **Optional (in `random()` call)**:
  - `kernel`: `String`, covariance kernel name (`"se"`, `"matern12"`, `"matern32"`,
    `"matern52"`). Default: `"se"`.
  - `sigma`: `UnivariateDistribution` or `Real`, prior or fixed value for the marginal
    standard deviation. Default: `Exponential(1.0)`.
  - `length_scale`: `UnivariateDistribution`, `Vector{<:UnivariateDistribution}`, or `Real`,
    prior or fixed value for the kernel length scale(s). Default: `Gamma(2, 0.5)`.
  - `anisotropic`: `Bool`, whether to estimate a separate length scale for each coordinate
    dimension (ARD). Default: `false`.
  - `method`: `Symbol`, computational method (`:noncentered`, `:centered`, or
    `:marginalized`). Default: `:noncentered`.

# Outputs (Parameter Names)
- `sigma_<key>`: Marginal standard deviation of the GP.
- `ls_<key>`: Kernel length scale(s).
- `innovations_<key>`: Standard normal innovations for the latent field (for `:noncentered`).
- `latent_<key>`: Latent GP field (for `:centered`).

# Key References
- Rasmussen, C. E., & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning*.
  MIT Press.
"""
struct GP <: ComponentModel
    length_scale::Union{Distribution, Vector{<:Distribution}, Real}
    sigma::Union{Distribution, Real}
    kernel::String
    method::Symbol
end

COMPONENT_TYPE_REGISTRY[:gp] = GP
COMPONENT_CONSTRUCTORS[:gp] = (p, params) -> GP(
    p.length_scale, p.sigma, string(get(params, :kernel, "se")),
    get(params, :method, :noncentered)
)

MODEL_TO_STRUCTURE_MAP[:gp] = :smooth

function get_precomputes(m::GP, M::NamedTuple, mod_data::Dict)::NamedTuple
    variables = mod_data[:variables]
    if isempty(variables)
        error("The GP model requires coordinate variables, e.g., `random(x, y, model=:gp)`.")
    end

    for var_sym in variables
        if !hasproperty(M.data, Symbol(var_sym))
            error("Coordinate variable ':$var_sym' for GP model not found in data.")
        end
    end

    # Extract coordinates to a CPU matrix.
    coords = Matrix{Float64}(M.data[!, Symbol.(variables)])
    n_latent = size(coords, 1)
    
    # Return CPU arrays.
    return (coords=coords, n_latent=n_latent)
end

"""
    _gp_log_marginal_likelihood(y_residual, coords, sigma, length_scale, kernel_type, y_sigma, noise=1e-6)

Computes the exact log marginal likelihood for a full Gaussian Process with latent field
  integrated out analytically.
"""
function _gp_log_marginal_likelihood(
    y_residual::AbstractVector{T},
    coords::AbstractMatrix,
    sigma::T,
    length_scale::Union{T, AbstractVector{T}},
    kernel_type::Symbol,
    y_sigma::T,
    noise::Real=1e-6
) where {T}
    N = length(y_residual)
    T_num = promote_type(T, typeof(noise))
    
    K_mat = evaluate_kernel_matrix(coords, sigma, length_scale, kernel_type, noise)
    total_noise = y_sigma^2 + T_num(noise)
    
    Ky = Matrix{T_num}(K_mat)
    for i in 1:N
        Ky[i, i] += total_noise
    end
    
    F = cholesky(Symmetric(Ky))
    log_det_Ky = 2 * sum(log.(diag(F.L)))  # NOT F.U
    
    v = F.L \ y_residual
    quad_term = dot(v, v)
    
    log_lik = - (N / 2) * log(2 * T_num(pi)) -
              (1 / 2) * log_det_Ky -
              (1 / 2) * quad_term
              
    return log_lik
end

function get_priors(
    m::GP, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    
    priors = String[]
    push!(priors, "$(_prior_or_constant(p_names.sigma, m.sigma))")

    # Emit a constant binding when `length_scale` is a fixed `Real`, or a prior otherwise.
    if m.length_scale isa Vector
        length_scale_priors_str = join([_distribution_to_string(p) for p in m.length_scale], ", ")
        push!(priors, "$(p_names.length_scale) ~ Product([$(length_scale_priors_str)])")
    elseif m.length_scale isa Real
        push!(priors, "$(p_names.length_scale) = $(m.length_scale)")
    else
        length_scale_prior_str = _distribution_to_string(m.length_scale)
        push!(priors, "$(p_names.length_scale) ~ $(length_scale_prior_str)")
    end
    
    if m.method == :noncentered
        push!(priors, "$(p_names.innovations) ~ MvNormal(zeros(T, $(spec.hyper.n_latent)), I)")
    end

    return join(priors, "\n    ")
end

function get_updates(
    m::GP, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    eta_target = (arch == "multivariate") ? "eta_latent[:, $(outcome_idx)]" : "eta"
    key = spec.key
    
    # The `evaluate_kernel_matrix` function is designed to handle both scalar and vector
    # length_scale parameters, correctly implementing isotropic and ARD kernels.
    common_code = """
        let
            coords = spec_registry[:$(key)].hyper.coords
            kernel_type = Symbol("$(m.kernel)")

            K_mat = evaluate_kernel_matrix(
                coords, $(p_names.sigma), $(p_names.length_scale), kernel_type, M.noise
            )
    """

    noncentered_code = """
        # --- GP (Non-Centered): $(key) ---
        $(common_code)
            F_gp = cholesky(Symmetric(K_mat))
            $(p_names.latent_field) = F_gp.L * $(p_names.innovations)
            $(eta_target) = $(eta_target) .+ $(p_names.latent_field)
        end
    """

    centered_code = """
        # --- GP (Centered): $(key) ---
        $(common_code)
            $(p_names.latent_field) ~ MvNormal(zeros(T, size(K_mat, 1)), Symmetric(K_mat))
            $(eta_target) = $(eta_target) .+ $(p_names.latent_field)
        end
    """

    marginalized_code = """
        # --- GP (Marginalized): $(key) ---
        let
            coords = spec_registry[:$(key)].hyper.coords
            kernel_type = Symbol("$(m.kernel)")
            y_residual = M.y_obs .- $(eta_target)
            log_lik_marginalized_$(key) = _gp_log_marginal_likelihood(
                y_residual,
                coords,
                $(p_names.sigma),
                $(p_names.length_scale),
                kernel_type,
                @isdefined(y_sigma) ? y_sigma : 0.0,
                M.noise
            )
            Turing.@addlogprob! log_lik_marginalized_$(key)
        end
    """

    if m.method == :noncentered
        return noncentered_code
    elseif m.method == :centered
        return centered_code
    elseif m.method == :marginalized
        return marginalized_code
    else
        error("Unsupported method '$(m.method)' for GP component. Use :noncentered, :centered, or :marginalized.")
    end
end

"""
    get_effects(m::GP, chain, spec::NamedTuple, M::NamedTuple, PS)

Reconstructs the `GP` component's effect from posterior samples. This version is
CPU-only and uses modern chain accessors.
"""
function get_effects(
    m::GP, chain, spec::NamedTuple, M::NamedTuple,
    PS::Union{NamedTuple, Nothing}
)::NamedTuple
    # --- Setup: Extract dimensions ---
    n_samples = _get_chain_n_samples(chain)
    outcomes_N = M.outcomes_N
    is_multivariate_model = M.model_arch == "multivariate"
    p_names = string.(keys(chain))
    
    # --- Coordinate Handling: Combine training and prediction sets on CPU ---
    coord_vars = get(spec.params, :positional_args, [])
    coords_train = spec.hyper.coords
    coords_full = if !isnothing(PS) && all(hasproperty(PS.data, Symbol(v)) for v in coord_vars)
        coords_pred = Matrix{Float64}(PS.data[!, Symbol.(coord_vars)])
        vcat(coords_train, coords_pred)
    else
        coords_train
    end
    n_obs_train = size(coords_train, 1)
    n_obs_full = size(coords_full, 1)
    
    noise = M.noise
    kernel_type = Symbol(m.kernel)
    structured_effects = Vector{Matrix{Float64}}()

    # --- Reconstruction Loop: Iterate over each outcome variable ---
    for k in 1:outcomes_N
        p_names_k = generate_full_variable_names(spec, M.model_arch, k)

        # Resolve chain samples or pinned constants for sigma and length_scale.
        sigma_samples = _resolve_hyper_samples(
            chain, p_names, p_names_k.sigma, m.sigma, k,
            is_multivariate_model, n_samples;
            as_matrix = true)

        length_scale_dim = m.length_scale isa Vector ? length(m.length_scale) : 1
        length_scale_samples = if m.length_scale isa Real
            fill(Float64(m.length_scale), n_samples, 1)
        else
            ls_name = _find_parameter(p_names, string(p_names_k.length_scale), k,
                                      is_multivariate_model)
            isempty(ls_name) ? nothing :
                get_params_matrix(chain, ls_name, length_scale_dim)
        end

        if isnothing(sigma_samples) || isnothing(length_scale_samples)
            @warn "Parameters for GP component $(spec.key) (outcome $k) not resolved, " *
                  "and sigma / length_scale are not both pinned constants. " *
                  "Returning zero-matrix."
            push!(structured_effects, zeros(Float64, n_obs_full, n_samples))
            continue
        end

        effect_k_matrix = zeros(Float64, n_obs_full, n_samples)

        # --- Sample-wise Reconstruction ---
        if m.method == :marginalized
            y_sigma_name = _find_parameter(p_names, "y_sigma", k, is_multivariate_model)
            y_sigma_samples = if !isempty(y_sigma_name)
                get_params_vector(chain, y_sigma_name, 1)[:, 1]
            else
                fill(1.0, n_samples)
            end
            
            y_vec = M.y_obs isa AbstractMatrix ? M.y_obs[:, k] : M.y_obs
            
            for i in 1:n_samples
                current_ls = length_scale_dim > 1 ? length_scale_samples[i, :] : length_scale_samples[i, 1]
                sig = sigma_samples[i, 1]
                y_sig = y_sigma_samples[i]
                
                K_ff = evaluate_kernel_matrix(coords_train, sig, current_ls, kernel_type, noise)
                Ky = Matrix{Float64}(K_ff)
                for j in 1:n_obs_train
                    Ky[j, j] += y_sig^2 + noise
                end
                
                F_y = cholesky(Symmetric(Ky))
                alpha = F_y \ y_vec
                
                if n_obs_full == n_obs_train
                    # Training conditional posterior: f | y ~ N(K_ff Ky^{-1} y, K_ff - K_ff
                    #   Ky^{-1} K_ff)
                    mu_train = K_ff * alpha
                    Sigma_train = K_ff - K_ff * (F_y \ K_ff)
                    for j in 1:n_obs_train
                        Sigma_train[j, j] = max(Sigma_train[j, j], noise)
                    end
                    F_cov = cholesky(Symmetric(Sigma_train + noise * I))
                    effect_k_matrix[:, i] = mu_train + F_cov.L * randn(n_obs_train)
                else
                    coords_pred = coords_full[(n_obs_train+1):end, :]
                    n_pred = size(coords_pred, 1)
                    
                    K_star_f = evaluate_cross_kernel_matrix(coords_pred, coords_train, sig,
                        current_ls, kernel_type)
                    K_star_star = evaluate_kernel_matrix(coords_pred, sig, current_ls,
                        kernel_type, noise)
                    
                    # Full joint covariance
                    K_full = evaluate_kernel_matrix(coords_full, sig, current_ls, kernel_type,
                        noise)
                    K_full_train = evaluate_cross_kernel_matrix(coords_full, coords_train, sig,
                        current_ls, kernel_type)
                    
                    mu_full = K_full_train * alpha
                    Sigma_full = K_full - K_full_train * (F_y \ K_full_train')
                    for j in 1:n_obs_full
                        Sigma_full[j, j] = max(Sigma_full[j, j], noise)
                    end
                    F_full = cholesky(Symmetric(Sigma_full + noise * I))
                    effect_k_matrix[:, i] = mu_full + F_full.L * randn(n_obs_full)
                end
            end
        elseif m.method == :noncentered
            innovations_name = _find_parameter(p_names, string(p_names_k.innovations), k, is_multivariate_model)
            innovations_samples = get_params_matrix(chain, innovations_name, n_obs_train)

            for i in 1:n_samples
                current_ls = length_scale_dim > 1 ? length_scale_samples[i, :] : length_scale_samples[i, 1]
                
                K_mat = evaluate_kernel_matrix(coords_full, sigma_samples[i, 1], current_ls,
                    kernel_type, noise)
                F = cholesky(Symmetric(K_mat))
                
                innov_train = innovations_samples[i, :]
                innov_i = if n_obs_full > n_obs_train
                    innov_pred = randn(Float64, n_obs_full - n_obs_train)
                    vcat(innov_train, innov_pred)
                else
                    innov_train
                end
                effect_k_matrix[:, i] = F.L * innov_i
            end
        elseif m.method == :centered
            latent_field_name = _find_parameter(p_names, string(p_names_k.latent_field), k, is_multivariate_model)
            latent_field_samples = get_params_matrix(chain, latent_field_name, n_obs_train)

            for i in 1:n_samples
                effect_k_matrix[1:n_obs_train, i] = latent_field_samples[i, :]
                
                if n_obs_full > n_obs_train
                    coords_pred = coords_full[(n_obs_train+1):end, :]
                    current_ls = length_scale_dim > 1 ? length_scale_samples[i, :] : length_scale_samples[i, 1]
                    
                    K_ff = evaluate_kernel_matrix(coords_train, sigma_samples[i, 1],
                        current_ls, kernel_type, noise)
                    K_star_f = evaluate_cross_kernel_matrix(coords_pred, coords_train,
                        sigma_samples[i, 1], current_ls, kernel_type)
                    K_star_star = evaluate_kernel_matrix(coords_pred, sigma_samples[i, 1],
                        current_ls, kernel_type, noise)
                    
                    L_ff = cholesky(Symmetric(K_ff)).L
                    A = L_ff' \ (L_ff \ K_star_f')
                    mu_pred = A' * latent_field_samples[i, :]
                    Sigma_pred = K_star_star - K_star_f * A
                    
                    pred_innov = randn(Float64, size(Sigma_pred, 1))
                    effect_k_matrix[(n_obs_train+1):end, i] = mu_pred + cholesky(Symmetric(Sigma_pred + noise * I)).L * pred_innov
                end
            end
        end
        
        push!(structured_effects, effect_k_matrix)
    end
    
    return (structured=structured_effects, noisy=structured_effects)
end 
