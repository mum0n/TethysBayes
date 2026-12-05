"""
    AR2 <: ComponentModel

Second-order autoregressive (AR2) component model for discrete-time series with
second-order serial dependence and damped oscillatory dynamics.

# Mathematical Summary
The AR2 process models a latent field \$\\phi_t\$ at time \$t\$ as a linear
combination of its values at the two preceding time steps plus an independent
innovation term \$\\epsilon_t\$:
\$\\phi_t = \\rho_1 \\phi_{t-1} + \\rho_2 \\phi_{t-2} + \\epsilon_t\$, where \$\\epsilon_t \\sim \\mathcal{N}(0, \\sigma^2)\$.

Asymptotic stationarity requires \$(\\rho_1, \\rho_2)\$ to lie within the triangular
domain:
- \$\\rho_1 + \\rho_2 < 1\$
- \$\\rho_2 - \\rho_1 < 1\$
- \$|\\rho_2| < 1\$

This constraint is enforced by parameterizing the process via its partial
autocorrelations \$(\\pi_1, \\pi_2) \\in (-1, 1)^2\$, obtained by applying `tanh` to
unconstrained parameters. The AR coefficients are recovered through the Barndorff-Nielsen
and Schou (1973) bijection:
- \$\\rho_1 = \\pi_1 (1 - \\pi_2)\$
- \$\\rho_2 = \\pi_2\$

# Computational Methods
Controlled by the `method` parameter in the `random()` call:
- `:statespace` (default): Sequential state-space recursion initialized from the exact
  stationary \$2 \\times 2\$ marginal covariance.
- `:centered`: Direct sampling from the dense Toeplitz autocovariance matrix.
- `:marginalized`: Analytical integration of the latent AR(2) field.

# Inputs
- **Required**:
  - A temporal index variable (e.g., `year`) passed to `random()`.
- **Optional (in `random()` call)**:
  - `rho_regime_1_unconstrained`: `Distribution` prior for the first unconstrained partial
    autocorrelation coefficient. Default: `Normal(0, 1.5)`.
  - `rho_regime_2_unconstrained`: `Distribution` prior for the second unconstrained partial
    autocorrelation coefficient. Default: `Normal(0, 1.5)`.
  - `sigma`: `Distribution` prior for the innovation standard deviation.
    Default: `Exponential(1.0)`.
  - `method`: `Symbol` specifying the computational method (`:statespace`, `:centered`,
    or `:marginalized`). Default: `:statespace`.

# Outputs (Parameter Names)
- `rho1_unconstrained_<key>`: First unconstrained partial autocorrelation parameter.
- `rho2_unconstrained_<key>`: Second unconstrained partial autocorrelation parameter.
- `rho1_<key>`: First AR coefficient \$\\rho_1\$.
- `rho2_<key>`: Second AR coefficient \$\\rho_2\$.
- `sigma_<key>`: Standard deviation of the AR2 innovations.
- `innovations_<key>`: Standard normal innovations driving the process.
- `latent_field_<key>`: Reconstructed temporal latent field.

# Key References
- Barndorff-Nielsen, O., & Schou, G. (1973). On the parametrization of autoregressive
  models by partial autocorrelations. *Journal of Multivariate Analysis*, 3(4), 408-419.
- Hamilton, J. D. (1994). *Time Series Analysis*. Princeton University Press.
"""
struct AR2 <: ComponentModel
    rho_regime_1_unconstrained::Distribution
    rho_regime_2_unconstrained::Distribution
    sigma::Union{Distribution, Real}
    method::Symbol
end

COMPONENT_TYPE_REGISTRY[:ar2] = AR2
COMPONENT_CONSTRUCTORS[:ar2] = (p, params) -> AR2(
    get(p, :rho_regime_1_unconstrained, Normal(0, 1.5)),
    get(p, :rho_regime_2_unconstrained, Normal(0, 1.5)),
    get(p, :sigma, Exponential(1.0)),
    get(params, :method, :statespace)
)
MODEL_TO_STRUCTURE_MAP[:ar2] = :temporal

function get_precomputes(m::AR2, M::NamedTuple, mod_data::Dict)::NamedTuple
    t_N = get(M, :t_N, 0)
    if t_N == 0
        @warn "Could not determine number of time steps for AR2 component " *
              "'$(mod_data[:key])'. The component will have no effect."
    end
    return (n_latent=t_N,)
end
 
"""
    get_priors(m::AR2, spec::NamedTuple, arch::String, outcome_idx, M)::String

Generates Turing code for the priors of the `AR2` component.
"""
function get_priors(
    m::AR2, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    n_latent = spec.hyper.n_latent

    is_multivariate = arch == "multivariate"
    is_first_outcome = (outcome_idx == 1 || isnothing(outcome_idx))
    is_shared = get(spec.params, :shared, false)

    priors_acc = String[]

    if !is_multivariate || (is_multivariate && (!is_shared || is_first_outcome))
        push!(priors_acc, "$(_prior_or_constant(p_names.sigma, m.sigma))")
        push!(priors_acc, "$(p_names.rho_regime_1_unconstrained) ~ " *
                          "$(_distribution_to_string(m.rho_regime_1_unconstrained))")
        push!(priors_acc, "$(p_names.rho_regime_2_unconstrained) ~ " *
                          "$(_distribution_to_string(m.rho_regime_2_unconstrained))")
    end

    # For the :statespace method, priors are placed on the standard normal innovations.
    if m.method == :statespace
        push!(priors_acc, "$(p_names.innovations) ~ MvNormal(zeros(T, $(n_latent)), I)")
    end
    
    return join(priors_acc, "\n    ")
end

"""
    get_updates(m::AR2, spec::NamedTuple, arch::String, outcome_idx, M)::String

Generates Turing code to construct the `AR2` effect, dispatching on the chosen method.
"""
function get_updates(
    m::AR2, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    eta_target = (arch == "multivariate") ? "eta_latent[:, $(outcome_idx)]" : "eta"
    index_var = "t_idx"
    n_latent = spec.hyper.n_latent
    key = spec.key

    statespace_code = """
        # --- AR2 Component (State-Space, Stationarity-Enforced): $(spec.key) ---
        pi1 = tanh($(p_names.rho_regime_1_unconstrained))
        pi2 = tanh($(p_names.rho_regime_2_unconstrained))
        rho_regime_1 = pi1 * (1 - pi2)
        rho_regime_2 = pi2
        
        $(p_names.latent_field) = ar2_statespace(
            rho_regime_1, rho_regime_2, $(p_names.sigma), $(p_names.innovations), $(n_latent), M.noise
        )
        $(eta_target) = $(eta_target) .+ view($(p_names.latent_field), M.$(index_var))
    """

    centered_code = """
        # --- AR2 Component (Centered, Didactic): $(spec.key) ---
        pi1 = tanh($(p_names.rho_regime_1_unconstrained))
        pi2 = tanh($(p_names.rho_regime_2_unconstrained))
        rho_regime_1 = pi1 * (1 - pi2)
        rho_regime_2 = pi2
        
        let
            K = _ar2_covariance_matrix(
                rho_regime_1, rho_regime_2, $(p_names.sigma), $(n_latent), M.noise
            )
            $(p_names.latent_field) ~ MvNormal(zeros(T, $(n_latent)), Symmetric(K))
            $(eta_target) = $(eta_target) .+ view($(p_names.latent_field), M.$(index_var))
        end
    """

    marginalized_code = """
        # --- AR2 Component (Marginalized): $(spec.key) ---
        let
            pi1 = tanh($(p_names.rho_regime_1_unconstrained))
            pi2 = tanh($(p_names.rho_regime_2_unconstrained))
            rho_regime_1 = pi1 * (1 - pi2)
            rho_regime_2 = pi2
            y_residual = M.y_obs .- $(eta_target)
            log_lik_marginalized_$(spec.key) = _ar2_log_marginal_likelihood(
                y_residual,
                M.$(index_var),
                $(n_latent),
                rho_regime_1,
                rho_regime_2,
                $(p_names.sigma),
                @isdefined(y_sigma) ? y_sigma : 0.0,
                M.noise
            )
            Turing.@addlogprob! log_lik_marginalized_$(spec.key)
        end
    """

    if m.method == :statespace
        return statespace_code
    elseif m.method == :centered
        return centered_code
    elseif m.method == :marginalized
        return marginalized_code
    else
        error("Unsupported method '$(m.method)' for AR2 component. Use `:statespace`, `:centered`, or `:marginalized`.")
    end
end

"""
    _ar2_covariance_matrix(rho_regime_1, rho_regime_2, sigma, n, noise)

Helper function to construct the dense Toeplitz covariance matrix for a stationary
AR(2) process. Used by the `:centered` method. This version is CPU-only.
"""
function _ar2_covariance_matrix(rho_regime_1, rho_regime_2, sigma, n, noise)
    T_num = promote_type(typeof(rho_regime_1), typeof(rho_regime_2), typeof(sigma), typeof(noise))
    
    if rho_regime_1 + rho_regime_2 >= one(T_num) || rho_regime_2 - rho_regime_1 >= one(T_num) || abs(rho_regime_2) >= one(T_num)
        # Return a high-variance diagonal matrix to penalize non-stationary parameters
        return Diagonal(fill(T_num(1e12), n))
    end

    var_innov = sigma^2
    gamma_0 = var_innov * (one(T_num) - rho_regime_2) / 
              ((one(T_num) + rho_regime_2) * ((one(T_num) - rho_regime_2)^2 - rho_regime_1^2) + T_num(noise))
    gamma_1 = (rho_regime_1 / (one(T_num) - rho_regime_2)) * gamma_0

    # Calculate the first row of the Toeplitz matrix (the autocovariance function)
    acf = Vector{T_num}(undef, n)
    if n > 0
        acf[1] = gamma_0
    end
    if n > 1
        acf[2] = gamma_1
    end
    for i in 3:n
        acf[i] = rho_regime_1 * acf[i-1] + rho_regime_2 * acf[i-2]
    end

    # Construct the Toeplitz matrix from the ACF.
    C = Matrix{T_num}(undef, n, n)
    for i in 1:n
        for j in 1:n
            C[i, j] = acf[abs(i - j) + 1]
        end
    end
    
    return Symmetric(C)
end

"""
    _ar2_log_marginal_likelihood(y_residual, t_idx, t_N, rho_regime_1, rho_regime_2, sigma, y_sigma, noise=1e-6)

Computes the exact log marginal likelihood for an AR(2) process integrated out analytically.
"""
function _ar2_log_marginal_likelihood(
    y_residual::AbstractVector{T},
    t_idx::AbstractVector{Int},
    t_N::Int,
    rho_regime_1::T,
    rho_regime_2::T,
    sigma::T,
    y_sigma::T,
    noise::Real=1e-6
) where {T}
    N = length(y_residual)
    T_num = promote_type(T, typeof(noise))
    
    if rho_regime_1 + rho_regime_2 >= one(T_num) || rho_regime_2 - rho_regime_1 >= one(T_num) || abs(rho_regime_2) >= one(T_num)
        return -T_num(1e12)
    end
    
    K = _ar2_covariance_matrix(rho_regime_1, rho_regime_2, sigma, t_N, noise)
    
    # Pre-accumulate observation counts and sums per time index
    N_t = zeros(T_num, t_N)
    S_t = zeros(T_num, t_N)
    for i in 1:N
        t = t_idx[i]
        if 1 <= t <= t_N
            N_t[t] += one(T_num)
            S_t[t] += y_residual[i]
        end
    end
    
    inv_sigma_y2 = one(T_num) / (y_sigma^2 + T_num(noise))
    
    # Q_prior = inv(K)
    F_K = cholesky(Symmetric(K + T_num(noise) * I))
    Q_prior = inv(F_K)
    
    # Q_post = Q_prior + diag(N_t * inv_sigma_y2)
    Q_post = Matrix(Q_prior)
    for t in 1:t_N
        Q_post[t, t] += N_t[t] * inv_sigma_y2
    end
    
    F_post = cholesky(Symmetric(Q_post))
    
    log_det_diff = - 2 * sum(log.(diag(F_K.U))) - 2 * sum(log.(diag(F_post.U)))
    
    b = S_t .* inv_sigma_y2
    v = F_post.L \ b
    quad_term = dot(v, v)
    
    log_lik = - (N / 2) * log(2 * T_num(pi) * (y_sigma^2 + T_num(noise))) -
              (inv_sigma_y2 / 2) * dot(y_residual, y_residual) +
              (1 / 2) * log_det_diff +
              (1 / 2) * quad_term
              
    return log_lik
end

"""
    ar2_statespace(rho_regime_1, rho_regime_2, sigma, innovations, n_latent, noise)

Computes the state-space evolution of a stationary AR(2) process. This version is CPU-only.
"""
function ar2_statespace(
    rho_regime_1, rho_regime_2, sigma, innovations::AbstractVector, n_latent::Int, noise
)
    T_num = promote_type(
        typeof(rho_regime_1), typeof(rho_regime_2), typeof(sigma), eltype(innovations), typeof(noise)
    )
    latent = Vector{T_num}(undef, n_latent)
    if n_latent == 0
        return latent
    end

    # Check for stationarity; return NaN if parameters are invalid
    if rho_regime_1 + rho_regime_2 >= one(T_num) || rho_regime_2 - rho_regime_1 >= one(T_num) || abs(rho_regime_2) >= one(T_num)
        fill!(latent, T_num(NaN))
        return latent
    end

    var_innov = sigma^2
    gamma_0 = var_innov * (one(T_num) - rho_regime_2) / 
              ((one(T_num) + rho_regime_2) * ((one(T_num) - rho_regime_2)^2 - rho_regime_1^2) + T_num(noise))
    gamma_1 = (rho_regime_1 / (one(T_num) - rho_regime_2)) * gamma_0

    # Ensure the small 2x2 covariance matrix is created on the CPU
    cov_12 = Matrix{T_num}(undef, 2, 2)
    cov_12[1, 1] = gamma_0
    cov_12[2, 2] = gamma_0
    cov_12[1, 2] = gamma_1
    cov_12[2, 1] = gamma_1
    
    L_12 = cholesky(Symmetric(cov_12 + T_num(noise) * I)).L

    # Initialize the first two states
    if n_latent >= 2
        latent[1:2] = L_12 * view(innovations, 1:2)
    elseif n_latent == 1
        latent[1] = sqrt(gamma_0) * innovations[1]
    end

    # Evolve the process for the remaining time steps
    for t in 3:n_latent
        latent[t] = rho_regime_1 * latent[t-1] + rho_regime_2 * latent[t-2] + innovations[t] * sigma
    end

    return latent
end

"""
    get_effects(m::AR2, chain, spec, M, PS)

Reconstructs the `AR2` component's effect from posterior samples. This version is CPU-only
and uses modern chain accessors.
"""
function get_effects(
    m::AR2, chain, spec::NamedTuple, M::NamedTuple,
    PS::Union{NamedTuple, Nothing}
)::NamedTuple
    # --- Setup: Extract dimensions ---
    n_samples = _get_chain_n_samples(chain)
    outcomes_N = M.outcomes_N
    is_multivariate_model = M.model_arch == "multivariate"
    p_names = string.(keys(chain))
    
    noise_val = get(M, :noise, 1e-6)
    
    # --- Index Handling: Combine training and prediction sets ---
    t_idx_train = M.t_idx
    t_idx_full = if !isnothing(PS) && hasproperty(PS.data, :t_idx)
        vcat(t_idx_train, PS.data.t_idx)
    else
        t_idx_train
    end
    
    t_N_train = M.t_N
    t_N_full = isempty(t_idx_full) ? 0 : maximum(t_idx_full)
    N_total_obs = length(t_idx_full)

    structured_effects = Vector{Matrix{Float64}}()

    # --- Reconstruction Loop ---
    for k in 1:outcomes_N
        p_names_k = generate_full_variable_names(spec, M.model_arch, k)
        
        sigma_samples = _resolve_hyper_samples(
            chain, p_names, p_names_k.sigma, m.sigma, k,
            is_multivariate_model, n_samples)
        rho_regime_1_name = _find_parameter(
            p_names, string(p_names_k.rho_regime_1_unconstrained), k, is_multivariate_model)
        rho_regime_2_name = _find_parameter(
            p_names, string(p_names_k.rho_regime_2_unconstrained), k, is_multivariate_model)

        if isnothing(sigma_samples) || isempty(rho_regime_1_name) || isempty(rho_regime_2_name)
            @warn "Base parameters for AR2 component $(spec.key) (outcome $k) not " *
                  "resolved, and sigma is not a pinned constant. Returning zero-matrix."
            push!(structured_effects, zeros(Float64, N_total_obs, n_samples))
            continue
        end

        pi1_samples = tanh.(get_params_vector(chain, rho_regime_1_name, 1)[:, 1])
        pi2_samples = tanh.(get_params_vector(chain, rho_regime_2_name, 1)[:, 1])
        rho1_samples = pi1_samples .* (1 .- pi2_samples)
        rho2_samples = pi2_samples
        
        # Initialize output matrix for the full latent field
        latent_field_samples = zeros(Float64, t_N_full, n_samples)
        
        if m.method == :statespace
            innovations_name = _find_parameter(p_names, string(p_names_k.innovations), k, is_multivariate_model)
            innovations_samples = get_params_vector(chain, innovations_name, t_N_train)
            
            # Reconstruction for training period
            for j in 1:n_samples
                latent_field_train_j = ar2_statespace(
                    rho1_samples[j], rho2_samples[j], sigma_samples[j],
                    innovations_samples[j, :], t_N_train, noise_val
                )
                latent_field_samples[1:t_N_train, j] = latent_field_train_j
            end

        elseif m.method == :centered
            latent_field_name = _find_parameter(p_names, string(p_names_k.latent_field), k, is_multivariate_model)
            latent_field_samples = get_params_vector(chain, latent_field_name, t_N_train)
            latent_field_samples[1:t_N_train, :] = latent_field_samples'
            if t_N_full > t_N_train
                @warn "Forecasting for the AR2 component with the ':centered' method is not supported. Returning zeros for prediction time steps."
            end

        elseif m.method == :marginalized
            y_sigma_name = _find_parameter(p_names, "y_sigma", k, is_multivariate_model)
            y_sigma_samples = if !isempty(y_sigma_name)
                get_params_vector(chain, y_sigma_name, 1)[:, 1]
            else
                fill(1.0, n_samples)
            end
            
            y_vec = M.y_obs isa AbstractMatrix ? M.y_obs[:, k] : M.y_obs
            
            N_t = zeros(Float64, t_N_train)
            S_t = zeros(Float64, t_N_train)
            for i in 1:length(t_idx_train)
                t = t_idx_train[i]
                if 1 <= t <= t_N_train
                    N_t[t] += 1.0
                    S_t[t] += y_vec[i]
                end
            end
            
            for j in 1:n_samples
                r1 = rho1_samples[j]
                r2 = rho2_samples[j]
                sig = sigma_samples[j]
                y_sig = y_sigma_samples[j]
                
                K = _ar2_covariance_matrix(r1, r2, sig, t_N_train, noise_val)
                F_K = cholesky(Symmetric(K + noise_val * I))
                Q_prior = inv(F_K)
                
                inv_sigma_y2 = 1.0 / (y_sig^2 + noise_val)
                Q_post = Matrix(Q_prior)
                for t in 1:t_N_train
                    Q_post[t, t] += N_t[t] * inv_sigma_y2
                end
                
                F_post = cholesky(Symmetric(Q_post))
                b = S_t .* inv_sigma_y2
                mu = F_post \ b
                
                z = randn(t_N_train)
                x_train = mu + F_post.U \ z
                latent_field_samples[1:t_N_train, j] = x_train
            end
        end
        
        # Forecasting step for statespace and marginalized methods
        if (m.method in [:statespace, :marginalized]) && t_N_full > t_N_train
            for j in 1:n_samples
                for t in (t_N_train + 1):t_N_full
                    pred_innov = randn()
                    val_t1 = t - 1 >= 1 ? latent_field_samples[t-1, j] : 0.0
                    val_t2 = t - 2 >= 1 ? latent_field_samples[t-2, j] : 0.0
                    latent_field_samples[t, j] = rho1_samples[j] * val_t1 + rho2_samples[j] * val_t2 + pred_innov * sigma_samples[j]
                end
            end
        end
        
        # Indexing to get final effect
        effect_k = latent_field_samples[t_idx_full, :]
        push!(structured_effects, effect_k)
    end
    
    return (structured=structured_effects, noisy=structured_effects)
end
