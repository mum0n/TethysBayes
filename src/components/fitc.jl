# File: src/components/fitc.jl
"""
    FITC <: ComponentModel

Sparse Gaussian Process component supporting Fully Independent Training Conditional
(`:fitc`), Deterministic Training Conditional (`:dtc`), and Variational Free Energy
(`:vfe`) inducing-point approximations.

# Mathematical Summary
Each method approximates a full Gaussian Process using \$M\$ inducing locations \$Z\$.
The latent field \$f\$ is modeled as:
\$f \\sim \\mathcal{N}(\\mu_f, \\Sigma_f)\$
with conditional mean \$\\mu_f = K_{XZ} K_{ZZ}^{-1} u\$ and inducing values
\$u \\sim \\mathcal{N}(0, K_{ZZ})\$.

With whitened cross-covariance \$\\mathbf{A} = K_{XZ} L_{ZZ}^{-T}\$ (where \$K_{ZZ} = L_{ZZ} L_{ZZ}^T\$)
and prior marginal variance \$K_{nn} = \\sigma^2 I\$, the methods differ in the diagonal
conditional variance \$\\lambda_i\$:
- **`:fitc` (default)**: Fully Independent Training Conditional:
  \$\\lambda_i = \\sigma^2 - [\\mathbf{A}\\mathbf{B}^{-1}\\mathbf{A}^T]_{ii}\$, where
  \$\\mathbf{B} = I + \\sigma^{-2} \\mathbf{A}^T \\mathbf{A}\$.
- **`:dtc`**: Deterministic Training Conditional:
  \$\\lambda_i = \\sigma^2 - [\\mathbf{A}\\mathbf{A}^T]_{ii}\$. Because \$\\mathbf{B}^{-1} \\preceq I\$,
  \$\\lambda_{\\text{fitc}} \\ge \\lambda_{\\text{dtc}}\$. The DTC diagonal variance depends only
  on the inducing set \$Z\$ and the evaluation location, defining a consistent prior at
  out-of-sample coordinates.
- **`:vfe`**: Low-rank projection \$\\Sigma_f = Q_{XX} = K_{XZ} K_{ZZ}^{-1} K_{ZX}\$ with zero
  residual diagonal variance (\$\\lambda_i = 0\$).

# Computational Methods
- `:fitc` (default): FITC conditional diagonal variance.
- `:dtc`: DTC conditional diagonal variance.
- `:vfe`: Low-rank mean projection without diagonal residual variance.

# Inputs
- **Required**:
  - One or more coordinate variables (e.g., `x`, `y`) passed to `random()`.
- **Optional (in `random()` call)**:
  - `n_inducing`: `Int`, number of inducing points. Default: `20`.
  - `kernel`: `String`, covariance kernel name (e.g., `"se"`, `"matern32"`).
    Default: `"se"`.
  - `sigma`: `UnivariateDistribution` or `Real`, prior or fixed value for the marginal
    standard deviation. Default: `Exponential(1.0)`.
  - `length_scale`: `UnivariateDistribution`, `Vector{<:UnivariateDistribution}`, or `Real`,
    prior or fixed value for the kernel length scale(s). Default: `Gamma(2, 0.5)`.
  - `method`: `Symbol`, approximation method (`:fitc`, `:dtc`, or `:vfe`). Default: `:fitc`.
  - `knot_method`: `Symbol`, inducing-point placement strategy (`:kmeans`, `:random`,
    `:quantile`, `:range`). Default: `:kmeans`.

# Outputs (Parameter Names)
- `sigma_<key>`: Marginal standard deviation of the GP.
- `ls_<key>`: Kernel length scale(s).
- `inducing_innovations_<key>`: Standard normal innovations at the inducing points.
- `diag_innovations_<key>`: Standard normal innovations for the diagonal residual variance
  (for `:fitc` and `:dtc`).
- `latent_<key>`: Reconstructed latent GP effect.
"""
struct FITC <: ComponentModel
    length_scale::Union{Distribution, Real, Vector{<:Distribution}}
    sigma::Union{Distribution, Real}
    n_inducing::Int
    kernel::String
    method::Symbol
end

COMPONENT_TYPE_REGISTRY[:fitc] = FITC

COMPONENT_CONSTRUCTORS[:fitc] = (p, params) -> FITC(
    p.length_scale,
    p.sigma,
    get(params, :n_inducing, 20),
    string(get(params, :kernel, "se")),
    get(params, :method, :fitc)
)

MODEL_TO_STRUCTURE_MAP[:fitc] = :smooth

function get_precomputes(m::FITC, M::NamedTuple, mod_data::Dict)::NamedTuple
    variables = mod_data[:variables]
    params = mod_data[:params]

    if isempty(variables)
        error("The FITC model requires coordinate variables, e.g., `random(x, y, model=:fitc)`.")
    end

    for var_sym in variables
        if !hasproperty(M.data, Symbol(var_sym))
            error("Coordinate variable ':$var_sym' for FITC model not found in data.")
        end
    end

    # Perform data processing on the CPU
    coords_cpu = Matrix{Float64}(M.data[!, Symbol.(variables)])
    
    n_inducing = m.n_inducing
    knot_method = string(get(params, :knot_method, "kmeans"))
    Z_inducing_cpu = generate_inducing_points(coords_cpu, n_inducing; method=knot_method)

    return (
        coords=coords_cpu,
        Z_inducing=Z_inducing_cpu,
        n_latent=size(coords_cpu, 1)
    )
end

function get_priors(
    m::FITC, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    
    priors = String[]
    push!(priors, "$(_prior_or_constant(p_names.sigma, m.sigma))")

    if m.length_scale isa Vector
        length_scale_priors_str = join([_distribution_to_string(p) for p in m.length_scale], ", ")
        push!(priors, "$(p_names.length_scale) ~ Product([$(length_scale_priors_str)])")
    else
        push!(priors, _prior_or_constant(p_names.length_scale, m.length_scale))
    end
    
    push!(priors, "$(p_names.innovations_inducing) ~ MvNormal(zeros(T, $(m.n_inducing)), I)")
    
    if m.method === :dtc || m.method === :fitc
        push!(priors, "$(p_names.innovations_diagonal) ~ MvNormal(zeros(T, $(spec.hyper.n_latent)), I)")
    end

    return join(priors, "\n    ")
end

"""
    _fitc_lambda_diag(L_UU, K_XU, sigma)::Vector{Float64}

Compute the per-observation conditional variance under the FITC approximation
(Titsias, 2009; Hensman et al., 2013):

    lambda_i = sigma^2 - diag(A * B^{-1} * A')

where `A' = L_UU \\ K_XU'` (with `K_UU = L_UU * L_UU'`) and `B = I + (A' * A) / sigma^2`.
The triangular solve against `L_UU` avoids forming `L_UU^{-1}` explicitly, and `B` is
inverted via Cholesky factorization.
"""
function _fitc_lambda_diag(L_UU::AbstractMatrix, K_XU::AbstractMatrix, sigma::Real)
    n, M = size(K_XU)
    size(L_UU, 1) == M || throw(DimensionMismatch(
        "L_UU is $(size(L_UU, 1))x$(size(L_UU, 2)) but K_XU has $M columns."))
    s2 = Float64(sigma)^2
    Lm = Matrix(L_UU)
    W = Lm \ Matrix(K_XU')                       # M x n, satisfying W = L_UU^{-1} K_XU'
    B = Matrix{Float64}(I, M, M) + (W * W') ./ s2
    Binv_W = cholesky(Symmetric(B)) \ W
    correction = vec(sum(W .* Binv_W, dims=1))
    return max.(s2 .- correction, 0.0)
end

"""
    _dtc_lambda_diag(L_UU, K_XU, sigma)::Vector{Float64}

Compute the per-observation conditional variance under the Deterministic Training
Conditional (DTC) approximation:

    lambda_i = sigma^2 - diag(K_XU * K_UU^{-1} * K_XU')

Evaluated via the triangular solve `W = L_UU \\ K_XU'` so that
`diag(K_XU * K_UU^{-1} * K_XU')` equals the column-wise squared Euclidean norm of `W`.
"""
function _dtc_lambda_diag(L_UU::AbstractMatrix, K_XU::AbstractMatrix, sigma::Real)
    s2 = Float64(sigma)^2
    W = Matrix(L_UU) \ Matrix(K_XU')
    diag_AA = vec(sum(W .^ 2, dims=1))
    return max.(s2 .- diag_AA, 0.0)
end

"""
    _sparse_gp_lambda_diag(method, L_UU, K_XU, sigma)::Vector{Float64}

Evaluate the per-observation conditional diagonal variance for sparse GP approximations:
- `:dtc`: `diag(K_nn - K_nU * K_UU^{-1} * K_Un)`
- `:fitc`: `sigma^2 - diag(A * B^{-1} * A')` with `B = I + A' * A / sigma^2`
- `:vfe`: Throws an error as `:vfe` uses only the low-rank mean projection.
"""
function _sparse_gp_lambda_diag(method::Symbol, L_UU::AbstractMatrix,
                                K_XU::AbstractMatrix, sigma::Real)
    if method === :dtc
        return _dtc_lambda_diag(L_UU, K_XU, sigma)
    elseif method === :fitc
        return _fitc_lambda_diag(L_UU, K_XU, sigma)
    else
        error("Sparse-GP method $(repr(method)) has no diagonal noise term, so no " *
              "conditional variance is defined. `:vfe` uses the mean only.")
    end
end

function get_updates(
    m::FITC, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    p_names = generate_full_variable_names(spec, arch, outcome_idx)
    eta_target = (arch == "multivariate") ? "eta_latent[:, $(outcome_idx)]" : "eta"
    key = spec.key
    
    common_code = """
        let
            hyper = spec_registry[:$(key)].hyper
            X_coords = hyper.coords
            Z_coords = hyper.Z_inducing
            kernel_type = Symbol("$(m.kernel)")
            
            K_UU = evaluate_kernel_matrix(
                Z_coords, $(p_names.sigma), $(p_names.length_scale), kernel_type, M.noise
            )
            K_XU = evaluate_cross_kernel_matrix(
                X_coords, Z_coords, $(p_names.sigma), $(p_names.length_scale), kernel_type
            )
            
            L_UU = cholesky(Symmetric(K_UU)).L
            K_UU_inv_u = L_UU' \\ $(p_names.innovations_inducing)
    """

    # `:dtc` and `:fitc` share the same functional form, dispatching the diagonal
    # conditional variance through `_sparse_gp_lambda_diag`.
    diagonal_noise_code(m::FITC, key, common_code, p_names, eta_target) = """
        # --- $(m.method === :dtc ? "DTC" : "FITC") Sparse GP Component: $(key) ---
        $(common_code)
            mean_f = K_XU * K_UU_inv_u

            lambda_diag = _sparse_gp_lambda_diag($(QuoteNode(m.method)), L_UU, K_XU, $(p_names.sigma))

            $(p_names.latent_field) = mean_f .+
                sqrt.(lambda_diag .+ M.noise) .* $(p_names.innovations_diagonal)

            $(eta_target) = $(eta_target) .+ $(p_names.latent_field)
        end
    """

    vfe_code = """
        # --- VFE/DTC Sparse GP Component: $(key) ---
        $(common_code)
            $(p_names.latent_field) = K_XU * K_UU_inv_u
            $(eta_target) = $(eta_target) .+ $(p_names.latent_field)
        end
    """

    if m.method === :dtc || m.method === :fitc
        return diagonal_noise_code(m, key, common_code, p_names, eta_target)
    elseif m.method === :vfe
        return vfe_code
    else
        error("Unsupported method '$(m.method)' for FITC component. " *
              "Supported methods are :dtc, :fitc and :vfe.")
    end
end

"""
    get_effects(m::FITC, chain, spec::NamedTuple, M::NamedTuple, PS)

Reconstructs the sparse GP effect from posterior samples, dispatching on the
method used during sampling. This version is CPU-only and uses modern chain accessors.
"""
function get_effects(
    m::FITC, chain, spec::NamedTuple, M::NamedTuple,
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
    
    hyper = spec.hyper
    noise = M.noise
    n_latent_train = hyper.n_latent
    kernel_type = Symbol(m.kernel)
    
    # --- Coordinate and Inducing Point Handling ---
    coords_train = hyper.coords # Training coordinates
    Z_inducing = hyper.Z_inducing # Inducing points
    
    # Combine training and prediction coordinates
    coord_vars = get(spec.params, :positional_args, [])
    coords_full = if !isnothing(PS) && all(hasproperty(PS.data,
        Symbol(v)) for v in coord_vars) # If prediction set is provided
        coords_pred = Matrix{Float64}(PS.data[!,
            Symbol.(coord_vars)]) # Extract prediction coordinates
        vcat(coords_train, coords_pred) # Combine training and prediction coordinates
    else
        coords_train # Otherwise, use only training coordinates
    end
    n_obs_full = size(coords_full, 1) # Total number of observations (training + prediction)

    structured_effects = Vector{Matrix{Float64}}()

    # --- Reconstruction Loop: Iterate over each outcome variable ---
    for k in 1:outcomes_N
        p_names_k = generate_full_variable_names(spec, M.model_arch, k)
        
        # Find parameter names in the MCMC chain
        inducing_innovations_name = _find_parameter(p_names, string(p_names_k.innovations_inducing), k,
            is_multivariate_model)

        # Resolve chain samples or pinned constants for sigma and length_scale.
        sigma_samples = _resolve_hyper_samples(
            chain, p_names, p_names_k.sigma, m.sigma, k, is_multivariate_model,
            n_samples; as_matrix = true)
        length_scale_dim = m.length_scale isa Vector ? length(m.length_scale) : 1
        length_scale_samples = _resolve_hyper_samples(
            chain, p_names, p_names_k.length_scale, m.length_scale, k,
            is_multivariate_model, n_samples; as_matrix = true)

        if isnothing(sigma_samples) || isnothing(length_scale_samples) ||
                isempty(inducing_innovations_name)
            @warn "Parameters for FITC component $(spec.key) (outcome $k) not " *
                  "resolved, and sigma / length_scale are not both pinned constants. " *
                  "Returning zero-matrix." maxlog = 1
            push!(structured_effects, zeros(Float64, n_obs_full, n_samples))
            continue
        end

        # The only genuinely-sampled input left is the inducing innovations.
        inducing_innovations_samples = get_params_matrix(chain, inducing_innovations_name,
            m.n_inducing) # (n_samples, n_inducing)

        # Initialize the output matrix for the full effect
        effect_k_matrix = zeros(Float64, n_obs_full, n_samples)

        # --- Sample-wise Reconstruction ---
        for i in 1:n_samples # Iterate over each posterior sample
            current_sigma = sigma_samples[i, 1] # Sigma for current sample
            current_ls = length_scale_dim > 1 ? length_scale_samples[i, :] : length_scale_samples[i, 1] # Lengthscale for current sample
            current_innovations_unscaled = inducing_innovations_samples[i, :] # Unscaled innovations for inducing points for current sample
            
            # Kernel evaluations happen on the CPU
            K_UU = evaluate_kernel_matrix(Z_inducing, current_sigma, current_ls, kernel_type,
                noise)
            K_XU = evaluate_cross_kernel_matrix(coords_full, Z_inducing, current_sigma,
                current_ls, kernel_type)
            
            # Cholesky and linear solves happen on the CPU
            L_UU = cholesky(Symmetric(K_UU)).L
            u_latent = L_UU * current_innovations_unscaled
            K_UU_inv_u = K_UU \ u_latent
            mean_f = K_XU * K_UU_inv_u

            if m.method === :fitc || m.method === :dtc
                diagonal_innovations_name = _find_parameter(p_names, string(p_names_k.innovations_diagonal), k,
                    is_multivariate_model)
                
                diagonal_innovations_samples = get_params_matrix(chain, diagonal_innovations_name,
                    n_latent_train) # (n_samples, n_latent_train)
                
                # Handle prediction set by generating new innovations
                diagonal_innovations_i = if n_obs_full > n_latent_train
                    vcat(
                        diagonal_innovations_samples[i, :],
                        randn(Float64, n_obs_full - n_latent_train) # Generate new innovations for prediction points
                    )
                else
                    diagonal_innovations_samples[i, :]
                end

                lambda_diag = _sparse_gp_lambda_diag(m.method, L_UU, K_XU, current_sigma)

                effect_k_matrix[:, i] = mean_f .+ sqrt.(lambda_diag .+ noise) .* diagonal_innovations_i
            else # :vfe
                effect_k_matrix[:, i] = mean_f
            end
        end
        
        push!(structured_effects, effect_k_matrix)
    end
    
    return (structured=structured_effects, noisy=structured_effects)
end
