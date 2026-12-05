"""
    Custom <: ComponentModel

Component for injecting user-defined DynamicPPL / Turing.jl code blocks into a
`TethysBayes` model specification.

# Mathematical Summary
This component evaluates a user-supplied `code_fragment` string containing valid
Turing.jl model statements inside a local `let` scope. It enables arbitrary prior
specifications, non-linear transformations, or custom likelihood terms that modify
the linear predictor `eta`.

# Assumptions
- `code_fragment` is syntactically valid Turing.jl code.
- Parameter names defined within `code_fragment` are distinct from other model
  component parameters.
- Contributions to the linear predictor modify `eta` (or `eta_latent[:, k]` in
  multivariate models).
- All operations in `code_fragment` are compatible with the chosen automatic
  differentiation backend when gradient-based samplers are used.

# Inputs
- **Required**:
  - `code_fragment`: `String` containing valid Turing.jl model code, passed directly
    or as a `Symbol` resolving to a string in the calling module.
- **Optional**:
  - `params`: `Dict{Symbol, Any}` of user-defined parameters. The key
    `:reconstruct_func` may be provided with a function implementing posterior
    effect reconstruction.

# Outputs (Parameter Names)
- Defined by the user within `code_fragment`.

# Key References
- Ge, H., Xu, K., & Ghahramani, Z. (2018). Turing: A language for flexible
  probabilistic inference. *International Conference on Artificial Intelligence
  and Statistics*, 1682-1690.
"""
struct Custom <: ComponentModel
    code_fragment::String
    params::Dict{Symbol, Any}
end

COMPONENT_TYPE_REGISTRY[:custom] = Custom

COMPONENT_CONSTRUCTORS[:custom] = (p, params) -> begin
    code_fragment_val = get(params, :code_fragment, "")
    Custom(string(code_fragment_val), get(params, :params, Dict{Symbol, Any}()))
end

MODEL_TO_STRUCTURE_MAP[:custom] = :any

"""
    get_precomputes(m::Custom, M::NamedTuple, mod_data::Dict)::NamedTuple

Returns an empty `NamedTuple`. All pre-computation must be handled within the
user's code fragment.
"""
function get_precomputes(m::Custom, M::NamedTuple, mod_data::Dict)::NamedTuple
    return (;)
end

"""
    get_priors(m::Custom, spec::NamedTuple, arch::String, outcome_idx, M)::String

Returns an empty string. All priors must be defined within the user's
`code_fragment`.
"""
function get_priors(
    m::Custom, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    return ""
end

"""
    get_updates(m::Custom, spec::NamedTuple, arch::String, outcome_idx, M)::String

Injects the user-provided `code_fragment` directly into the model's update block,
wrapped in a `let` block to prevent variable scope leakage.
"""
function get_updates(
    m::Custom, spec::NamedTuple, arch::String, outcome_idx::Union{Int, Nothing},
    M::NamedTuple
)::String
    user_code = m.code_fragment
    
    if isempty(strip(user_code))
        @warn "Custom component '$(spec.key)' has an empty `code_fragment` and will have no effect."
        return ""
    end

    return """
        # --- Custom Code Block for $(spec.key) ---
        let
            $(user_code)
        end
    """
end

"""
    get_effects(m::Custom, chain, spec::NamedTuple, M::NamedTuple, PS)

Calls a user-provided `reconstruct_func` for posterior reconstruction. If no
function is provided, it returns a zero-effect with a warning.

The user's function is expected to have the signature:
`(m::Custom, chain, spec::NamedTuple, M::NamedTuple, PS::Union{NamedTuple, Nothing}) -> NamedTuple`

The user's function will receive standard CPU arrays within `M` and `spec` and
should return a `NamedTuple` containing standard CPU `Array`s.
"""
function get_effects(
    m::Custom, chain, spec::NamedTuple, M::NamedTuple,
    PS::Union{NamedTuple, Nothing}
)::NamedTuple
    reconstruct_func = get(m.params, :reconstruct_func, nothing)

    if !isnothing(reconstruct_func) && isa(reconstruct_func, Function)
        try
            # The user's function is called with the modern, standardized arguments.
            return reconstruct_func(m, chain, spec, M, PS)
        catch e
            @error "The custom reconstruction function for component '$(spec.key)' failed."
            rethrow(e)
        end
    else
        @warn "Reconstruction for custom component '$(spec.key)' is not defined. " *
              "Returning a zero-effect. Provide a `reconstruct_func` to the " *
              "`custom()` module to enable posterior reconstruction."
        
        n_samples = if occursin("FlexiChain", string(typeof(chain)))
            size(chain, 1) * FlexiChains.nchains(chain)
        else
            size(chain, 1) * size(chain, 3)
        end
        outcomes_N = M.outcomes_N
        N_total = M.y_N + (isnothing(PS) ? 0 : size(PS.data, 1))

        structured_effects = [
            zeros(Float64, N_total, n_samples) for _ in 1:outcomes_N
        ]
        return (structured=structured_effects, noisy=structured_effects)
    end
end 
 