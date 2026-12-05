"""
    AdaptiveSmooth <: ComponentModel

A component for non-linear coordinate smoothing that applies a one-hidden-layer
multi-layer perceptron (MLP) transformation to the input coordinates prior to a
linear basis expansion.

# Mathematical Summary
The component models a function \$f(x)\$ by transforming the input coordinates
\$x\$ through a non-linear warping function \$g(x)\$ and evaluating a linear basis
expansion in the transformed space:

- **Warping Function (MLP)**: The input coordinates \$x \\in \\mathbb{R}^{D_{in}}\$
  are mapped through a hidden layer with a `tanh` activation function:
  \$h = \\tanh(x W_1 + b_1)\$
  where \$W_1 \\in \\mathbb{R}^{D_{in} \\times D_{hidden}}\$ and
  \$b_1 \\in \\mathbb{R}^{D_{hidden}}\$ are weights and biases.
- **Adaptive Basis Construction**: The hidden layer output \$h\$ is projected onto
  \$N_{bins}\$ basis functions via a second weight matrix
  \$W_2 \\in \\mathbb{R}^{D_{hidden} \\times N_{bins}}\$:
  \$B_{adaptive} = h W_2\$
- **Linear Combination**: The smooth effect is a linear combination of the
  adaptive basis functions with coefficients \$\\beta\$ scaled by a standard
  deviation \$\\sigma\$:
  \$f(x) = B_{adaptive} \\cdot (\\beta \\sigma)\$
  where the prior on \$\\beta\$ is determined by `method`.

# Computational Methods
- `:noncentered` (default): Non-centered parameterization where coefficients are
  drawn from a standard normal distribution and scaled by `sigma`.
- `:centered`: Centered parameterization where coefficients are drawn directly
  from `N(0, sigma^2)`.
- `:rw2_penalty`: Imposes a second-order random walk penalty on the basis
  coefficients via spectral decomposition of the RW2 precision matrix.
- `:marginalized`: Integrates out the basis weights analytically using the
  Woodbury matrix identity.

# Inputs
- **Required**:
  - One or more coordinate variables (e.g., `x`, `y`) passed to `random()`.
- **Optional (in `random()` call)**:
  - `hidden_dim`: `Int`, number of units in the MLP hidden layer. Default: `10`.
  - `nbins`: `Int`, number of adaptive basis functions. Default: `20`.
  - `sigma`: `UnivariateDistribution`, prior for the standard deviation of the basis
    coefficients. Default: `Exponential(1.0)`.
  - `method`: `Symbol`, computational method (`:noncentered`, `:centered`,
    `:rw2_penalty`, `:marginalized`). Default: `:noncentered`.

# Outputs (Parameter Names)
- `rff_weights_1_<key>`: `Matrix{Float64}`, MLP input weights.
- `rff_offsets_1_<key>`: `Vector{Float64}`, MLP hidden biases.
- `rff_weights_2_<key>`: `Matrix{Float64}`, MLP output weights.
- `sigma_<key>`: `Float64`, standard deviation of basis coefficients.
- `innovations_<key>`: `Vector{Float64}`, unscaled basis innovations (for
  `:noncentered` and `:rw2_penalty`).
- `latent_<key>`: `Vector{Float64}`, basis coefficients (for `:centered`).

# Key References
- Bishop, C. M. (1995). *Neural Networks for Pattern Recognition*. Oxford University Press.
- Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian inference for latent
  Gaussian models by using integrated nested Laplace approximations. *Journal of the Royal
  Statistical Society: Series B (Statistical Methodology)*, 71(2), 319-392.
"""
struct AdaptiveSmooth <: ComponentModel
    hidden_dim::Int
    nbins::Int
    sigma::Union{UnivariateDistribution, Real}
    method::Symbol # :noncentered, :centered, :rw2_penalty, :marginalized
end

COMPONENT_TYPE_REGISTRY[:adaptivesmooth] = AdaptiveSmooth

COMPONENT_CONSTRUCTORS[:adaptivesmooth] = (p, params) -> AdaptiveSmooth(
    get(params, :hidden_dim, 10),
    get(params, :nbins, 20),
    get(p, :sigma, Exponential(1.0)), # Default sigma prior
    get(params, :method, :noncentered) # Default method
)

MODEL_TO_STRUCTURE_MAP[:adaptivesmooth] = :smooth

"""
    get_precomputes(m::AdaptiveSmooth, M::NamedTuple, mod_data::Dict)::NamedTuple

Validates and stores coordinate data and, for the `:rw2_penalty` method,
pre-computes the penalty matrix and its spectral decomposition. This version is CPU-only.
"""
function get_precomputes(
    m::AdaptiveSmooth, M::NamedTuple, mod_data::Dict
)::NamedTuple
    variables = mod_data[:variables]
    if isempty(variables)
        error("The AdaptiveSmooth model requires at least one coordinate variable.")
    end

    for var_sym in variables
        if !hasproperty(M.data, Symbol(var_sym))
            error("Coordinate variable ':$var_sym' for AdaptiveSmooth model not found in data.")
        end
    end

    coords = Matrix{Float64}(M.data[!, Symbol.(variables)])
    in_dim = size(coords, 2)

    precomputes = Dict{Symbol, Any}(
        :coords => coords,
        :in_dim => in_dim
    )

    if m.method == :rw2_penalty
        n_latent = m.nbins
        template = build_structure_template(:rw2, n_latent)
        Q_template = template.matrix
        
        eig_decomp = eigen(Symmetric(Matrix(Q_template)))
        U = eig_decomp.vectors
        L = eig_decomp.values
        scaling_factor = _compute_scaling_factor(L, 2)
        
        precomputes[:Q_template] = Q_template ./ scaling_factor
        precomputes[:U] = U
        precomputes[:L] = L ./ scaling_factor
    end

    return NamedTuple(precomputes)

end


"""
    _adaptivesmooth_log_marginal_likelihood(y_residual, B, sigma, y_sigma, noise=1e-6)
Computes the exact log marginal likelihood for an AdaptiveSmooth component with latent basis
  weights integrated out analytically.
Uses Woodbury / matrix determinant identity in O(N*M + M^3) operations.
"""
function _adaptivesmooth_log_marginal_likelihood(
    y_residual::AbstractVector{T},
    B::AbstractMatrix{T},
    sigma::T,
    y_sigma::T,
    noise::Real=1e-6
) where {T}
    N = length(y_residual)
    M_dim = size(B, 2)
    T_num = promote_type(T, typeof(noise))
    inv_sigma2 = one(T_num) / (sigma^2 + T_num(noise))
    inv_y_sig2 = one(T_num) / (y_sigma^2 + T_num(noise))
    # Q_beta = (1/sigma^2)*I + (1/y_sig^2)*(B' * B)
    Q_beta = (B' * B) .* inv_y_sig2
    for d in 1:M_dim
        Q_beta[d, d] += inv_sigma2
    end
    F = cholesky(Symmetric(Q_beta))
    # Determinant of (sigma^2 B B' + y_sigma^2 I) via matrix determinant lemma:
    # log det = N * log(y_sigma^2) + M * log(sigma^2) + 2 * sum(log, diag(F.U))
    log_det = N * log(y_sigma^2 + T_num(noise)) + M_dim * log(sigma^2 + T_num(noise)) + 2 * sum(log.(diag(F.U)))
    # Quadratic term via Woodbury:
    # (1/y_sigma^2) * ||y_residual||^2 - (1/y_sigma^4) * y_res' * B * Q_beta^{-1} * B' * y_res
    b = (B' * y_residual) .* inv_y_sig2
    v = F.L \ b
    quad_term = inv_y_sig2 * dot(y_residual, y_residual) - dot(v, v)
    log_lik = - (N / 2) * log(2 * T_num(pi)) - (1 / 2) * log_det - (1 / 2) * quad_term
    return log_lik
end
"""
    get_priors(m::AdaptiveSmooth, spec::NamedTuple, arch::String, outcome_idx, M)

Generates priors for the MLP weights, basis coefficients, and scale, dispatching
on the chosen method.
"""
function get_priors(
    m::AdaptiveSmooth, spec::NamedTuple, arch::String,
    outcome_idx::Union{Int, Nothing}, M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    h_dim = m.hidden_dim
    in_dim = spec.hyper.in_dim
    n_bins = m.nbins

    priors = String[]
    push!(priors, "$(p_names.rff_weights_1) ~ MvNormal(zeros(T, $(in_dim * h_dim)), I)")
    push!(priors, "$(p_names.rff_offsets_1) ~ MvNormal(zeros(T, $(h_dim)), I)")
    push!(priors,
        "$(p_names.rff_weights_2) ~ MvNormal(zeros(T, $(h_dim * n_bins)), I)") # the output layer is always sampled
    push!(priors, "$(_prior_or_constant(p_names.sigma, m.sigma))")

    if m.method in [:noncentered, :rw2_penalty] # Latent field is sampled
        push!(priors, "$(p_names.innovations) ~ MvNormal(zeros(T, $(n_bins)), I)")
    elseif m.method == :centered
        push!(priors, "$(p_names.latent_field) ~ MvNormal(zeros(T, $(n_bins)), I)")
    end
    
    return join(priors, "\n    ")
end

"""
    get_updates(m::AdaptiveSmooth, spec::NamedTuple, arch::String, outcome_idx, M)

Generates the Turing code to construct the adaptive basis and compute the smooth
effect, dispatching on the chosen method.
"""
function get_updates(
    m::AdaptiveSmooth, spec::NamedTuple, arch::String,
    outcome_idx::Union{Int, Nothing}, M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    eta_target = (arch == "multivariate") ? "eta_latent[:, $(outcome_idx)]" : "eta"
    key = spec.key
    h_dim = m.hidden_dim
    in_dim = spec.hyper.in_dim
    n_bins = m.nbins

    common_code = """
        let
            hyper = spec_registry[:$(key)].hyper
            X_orig = hyper.coords
            rff_weights_1 = reshape($(p_names.rff_weights_1), $(in_dim), $(h_dim))
            rff_offsets_1 = $(p_names.rff_offsets_1)
            rff_weights_2 = reshape($(p_names.rff_weights_2), $(h_dim), $(n_bins))
            
            H = tanh.((X_orig * rff_weights_1) .+ rff_offsets_1')
            B_adaptive = H * rff_weights_2
    """

    noncentered_code = """
        # --- AdaptiveSmooth Component (Non-Centered): $(key) ---
        $(common_code)
            scaled_coeffs = $(p_names.innovations) .* $(p_names.sigma)
            adaptive_effect = B_adaptive * scaled_coeffs
            $(eta_target) = $(eta_target) .+ adaptive_effect
        end
    """

    centered_code = """
        # --- AdaptiveSmooth Component (Centered): $(key) ---
        $(common_code)
            coeffs = $(p_names.latent_field) .* $(p_names.sigma)
            adaptive_effect = B_adaptive * coeffs
            $(eta_target) = $(eta_target) .+ adaptive_effect
        end
    """

    rw2_penalty_code = """
        # --- AdaptiveSmooth Component (RW2 Penalty): $(key) ---
        $(common_code)
            hyper = spec_registry[:$(key)].hyper
            
            diag_D = $(p_names.sigma) ./ sqrt.(hyper.L .+ M.noise)
            diag_D[hyper.L .<= (1e-10 * maximum(hyper.L))] .= 0.0   # zero EVERY null direction (a disconnected graph has more than one)
            
            coeffs = hyper.U * (diag_D .* $(p_names.innovations))
            adaptive_effect = B_adaptive * coeffs
            
            $(eta_target) = $(eta_target) .+ adaptive_effect
        end
    """

    marginalized_code = """
        # --- AdaptiveSmooth Component (Marginalized): $(key) ---
        $(common_code)
            y_residual = M.y_obs .- $(eta_target)
            log_lik_marginalized_$(key) = _adaptivesmooth_log_marginal_likelihood(
                y_residual,
                B_adaptive,
                $(p_names.sigma),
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
    elseif m.method == :rw2_penalty
        return rw2_penalty_code
    elseif m.method == :marginalized
        return marginalized_code
    end
    
    error("Unsupported method '$(m.method)' for AdaptiveSmooth component.");
end

"""
    get_effects(m::AdaptiveSmooth, chain, spec, M, PS)

Reconstructs the `AdaptiveSmooth` component's effect from posterior samples,
dispatching on the method used during sampling. This version is CPU-only.
"""
function get_effects(
    m::AdaptiveSmooth, chain, spec::NamedTuple, M::NamedTuple,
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
    
    # --- Coordinate Handling: Combine training and prediction sets ---
    coords_train = spec.hyper.coords
    coord_vars = get(spec.params, :positional_args, [])
    
    coords_full = if !isnothing(PS) && all(hasproperty(PS.data, Symbol(v)) for v in coord_vars)
        coords_pred = Matrix{Float64}(PS.data[!, Symbol.(coord_vars)])
        vcat(coords_train, coords_pred)
    else
        coords_train
    end
    n_obs_full = size(coords_full, 1)

    structured_effects = Vector{Matrix{Float64}}()

    for k in 1:outcomes_N
        p_names_k = generate_full_variable_names(spec, M.model_arch, k)
        
        # Find parameter names in the MCMC chain
        rff_weights_1_name = _find_parameter(p_names, string(p_names_k.rff_weights_1), k, is_multivariate_model)
        rff_offsets_1_name = _find_parameter(p_names, string(p_names_k.rff_offsets_1), k, is_multivariate_model)
        rff_weights_2_name = _find_parameter(p_names, string(p_names_k.rff_weights_2), k, is_multivariate_model)
        # Only `sigma` is pinnable here: the RFF weight/offset parameters are always sampled.
        sigma_samples = _resolve_hyper_samples(
            chain, p_names, p_names_k.sigma, m.sigma, k, is_multivariate_model, n_samples)

        if isempty(rff_weights_1_name) || isempty(rff_offsets_1_name) ||
                isempty(rff_weights_2_name) || isnothing(sigma_samples)
            @warn "MLP parameters for AdaptiveSmooth component $(spec.key) (outcome $k) not " *
                  "resolved, and sigma is not a pinned constant. Returning zero-matrix."
            push!(structured_effects, zeros(Float64, n_obs_full, n_samples))
            continue
        end

        # Extract posterior samples from the chain
        rff_weights_1_samples = get_params_vector(chain, rff_weights_1_name, m.hidden_dim * spec.hyper.in_dim)
        rff_offsets_1_samples = get_params_vector(chain, rff_offsets_1_name, m.hidden_dim)
        rff_weights_2_samples = get_params_vector(chain, rff_weights_2_name, m.hidden_dim * m.nbins)

        # Initialize the output matrix on the CPU
        effect_k = zeros(Float64, n_obs_full, n_samples)

        # --- Sample-wise Reconstruction ---
        for i in 1:n_samples
            # Reshape samples
            rff_weights_1 = reshape(rff_weights_1_samples[i, :], spec.hyper.in_dim, m.hidden_dim)
            rff_offsets_1 = rff_offsets_1_samples[i, :]
            rff_weights_2 = reshape(rff_weights_2_samples[i, :], m.hidden_dim, m.nbins)
            
            # Compute adaptive basis
            H = tanh.((coords_full * rff_weights_1) .+ rff_offsets_1')
            B_adaptive = H * rff_weights_2
            
            # Reconstruct coefficients according to the sampling parameterization.
            local coeffs
            if m.method == :centered
                # generated: coeffs = latent_field .* sigma
                latent_field_name = _find_parameter(p_names, string(p_names_k.latent_field), k,
                    is_multivariate_model)
                if isempty(latent_field_name)
                    @warn "latent_field for AdaptiveSmooth component $(spec.key) " *
                          "(outcome $k) not found. Returning zero-matrix." maxlog = 1
                    push!(structured_effects, zeros(Float64, n_obs_full, n_samples))
                    break
                end
                latent = get_params_vector(chain, latent_field_name, m.nbins)
                coeffs = latent[i, :] .* sigma_samples[i]
            elseif m.method == :marginalized
                # Exact conditional Gaussian simulation for basis weights beta ~ N(0, sigma^2 I)
                y_sigma_name = _find_parameter(p_names, "y_sigma", k, is_multivariate_model)
                y_sig = !isempty(y_sigma_name) ? get_params_vector(chain, y_sigma_name, 1)[i,
                    1] : 1.0
                y_vec = M.y_obs isa AbstractMatrix ? M.y_obs[:, k] : M.y_obs
                n_train = size(coords_train, 1)
                B_train = B_adaptive[1:n_train, :]
                inv_sigma2 = 1.0 / (sigma_samples[i]^2 + M.noise)
                inv_y_sig2 = 1.0 / (y_sig^2 + M.noise)
                # Q_post = (1/sigma^2)*I + (1/y_sig^2)*(B_train' * B_train)
                Q_post = (B_train' * B_train) .* inv_y_sig2
                for d in 1:m.nbins
                    Q_post[d, d] += inv_sigma2
                end
                

                F = cholesky(Symmetric(Q_post))
                b = (B_train' * y_vec[1:n_train]) .* inv_y_sig2
                mu = F \ b
                z = randn(m.nbins)
                coeffs = mu + F.U \ z
            else # :noncentered or :rw2_penalty
                innovations_name = _find_parameter(p_names, string(p_names_k.innovations), k,
                    is_multivariate_model)
                if isempty(innovations_name)
                    @warn "innovations for AdaptiveSmooth component $(spec.key) " *
                          "(outcome $k) not found. Returning zero-matrix." maxlog = 1
                    push!(structured_effects, zeros(Float64, n_obs_full, n_samples))
                    break
                end
                innovations = get_params_vector(chain, innovations_name, m.nbins)
                if m.method == :noncentered
                    # generated: scaled_coeffs = innovations .* sigma
                    coeffs = innovations[i, :] .* sigma_samples[i]
                else # :rw2_penalty
                    # generated: coeffs = U * (diag_D .* innovations)
                    hyper_local = spec.hyper
                    diag_D = sigma_samples[i] ./ sqrt.(hyper_local.L .+ M.noise)
                    diag_D[hyper_local.L .<= (1e-10 * maximum(hyper_local.L))] .= 0.0
                    coeffs = hyper_local.U * (diag_D .* innovations[i, :])
                end
            end
            
            # Compute the effect for this sample
            effect_k[:, i] = B_adaptive * coeffs
        end
        
        push!(structured_effects, effect_k)
    end
    
    return (structured=structured_effects, noisy=structured_effects)
end
