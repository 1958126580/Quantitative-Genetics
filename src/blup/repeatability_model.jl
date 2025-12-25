# ============================================================================
# Repeatability Model BLUP
# From Xu (2022) Quantitative Genetics, Chapter 10
#
# The repeatability model handles multiple records per individual by
# partitioning variance into genetic, permanent environment, and
# temporary environment components.
# ============================================================================

"""
    RepeatabilityModel

Structure for repeatability model results.
"""
struct RepeatabilityModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z_a::Matrix{Float64}
    Z_pe::Matrix{Float64}
    β::Vector{Float64}
    ebv::Vector{Float64}
    pe::Vector{Float64}
    σ²_a::Float64
    σ²_pe::Float64
    σ²_e::Float64
    h²::Float64
    repeatability::Float64
    C::Matrix{Float64}
    converged::Bool
end

"""
    fit_repeatability_model(y::AbstractVector{<:Real},
                           individual::AbstractVector{<:Integer},
                           pedigree::DataFrame;
                           fixed_effects::DataFrame=DataFrame(),
                           maxiter::Int=100,
                           tol::Real=1e-6) -> RepeatabilityModel

Fit repeatability model for multiple records per individual.

# Arguments
- `y`: Phenotypic values (all records)
- `individual`: Individual identifier for each record
- `pedigree`: Pedigree DataFrame
- `fixed_effects`: Fixed effect classifications
- `maxiter`, `tol`: Estimation parameters

# Returns
RepeatabilityModel with EBV and permanent environment effects

# Mathematical Background
The repeatability model:
    y_ij = Xβ + Za_i + pe_i + e_ij

where:
- a_i: breeding value for individual i
- pe_i: permanent environmental effect
- e_ij: temporary environmental effect for record j

Variance structure:
- Var(a) = Aσ²_a
- Var(pe) = Iσ²_pe
- Var(e) = Iσ²_e

Phenotypic variance: σ²_P = σ²_a + σ²_pe + σ²_e
Repeatability: r = (σ²_a + σ²_pe) / σ²_P

# Reference
Xu (2022), Section 10.8: Repeatability Model

# Examples
```julia
# Multiple lactation records
model = fit_repeatability_model(milk_yield, cow_id, pedigree)
ebv = model.ebv
```
"""
function fit_repeatability_model(y::AbstractVector{<:Real},
                                 individual::AbstractVector{<:Integer},
                                 pedigree::DataFrame;
                                 fixed_effects::DataFrame=DataFrame(),
                                 maxiter::Int=100,
                                 tol::Real=1e-6)
    n_records = length(y)
    n_animals = nrow(pedigree)

    y_f = Float64.(y)

    # Build relationship matrix
    A = numerator_relationship_matrix(pedigree)
    A_inv = inv(A)

    # Fixed effects
    if nrow(fixed_effects) > 0
        X = build_fixed_effects_matrix(fixed_effects)
    else
        X = ones(n_records, 1)
    end

    # Animal incidence matrix
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n_animals)
    Z_a = zeros(n_records, n_animals)
    for i in 1:n_records
        anim_idx = get(id_to_idx, individual[i], 0)
        if anim_idx > 0
            Z_a[i, anim_idx] = 1.0
        end
    end

    # Permanent environment incidence matrix
    unique_ind = sort(unique(individual))
    n_pe = length(unique_ind)
    ind_map = Dict(ind => i for (i, ind) in enumerate(unique_ind))

    Z_pe = zeros(n_records, n_pe)
    for i in 1:n_records
        pe_idx = get(ind_map, individual[i], 0)
        if pe_idx > 0
            Z_pe[i, pe_idx] = 1.0
        end
    end

    # Initialize variance components
    total_var = var(y_f)
    σ²_a = total_var * 0.25
    σ²_pe = total_var * 0.25
    σ²_e = total_var * 0.50

    p = size(X, 2)
    q_a = n_animals
    q_pe = n_pe

    converged = false

    for iter in 1:maxiter
        λ_a = σ²_e / max(σ²_a, 1e-10)
        λ_pe = σ²_e / max(σ²_pe, 1e-10)

        # Build MME
        n_total = p + q_a + q_pe
        lhs = zeros(n_total, n_total)
        rhs = zeros(n_total)

        # Fixed effects
        lhs[1:p, 1:p] = X' * X
        lhs[1:p, (p+1):(p+q_a)] = X' * Z_a
        lhs[1:p, (p+q_a+1):end] = X' * Z_pe
        rhs[1:p] = X' * y_f

        # Animal effects
        lhs[(p+1):(p+q_a), 1:p] = Z_a' * X
        lhs[(p+1):(p+q_a), (p+1):(p+q_a)] = Z_a' * Z_a + λ_a * A_inv
        lhs[(p+1):(p+q_a), (p+q_a+1):end] = Z_a' * Z_pe
        rhs[(p+1):(p+q_a)] = Z_a' * y_f

        # Permanent environment
        lhs[(p+q_a+1):end, 1:p] = Z_pe' * X
        lhs[(p+q_a+1):end, (p+1):(p+q_a)] = Z_pe' * Z_a
        lhs[(p+q_a+1):end, (p+q_a+1):end] = Z_pe' * Z_pe + λ_pe * I(q_pe)
        rhs[(p+q_a+1):end] = Z_pe' * y_f

        # Solve
        C = inv(lhs)
        sol = C * rhs

        β = sol[1:p]
        a = sol[(p+1):(p+q_a)]
        pe = sol[(p+q_a+1):end]

        # Residuals
        e = y_f - X * β - Z_a * a - Z_pe * pe

        # EM updates
        C_a = C[(p+1):(p+q_a), (p+1):(p+q_a)]
        C_pe = C[(p+q_a+1):end, (p+q_a+1):end]

        σ²_a_new = (a' * A_inv * a + σ²_a * tr(A_inv * C_a))[1] / q_a
        σ²_pe_new = (pe' * pe + σ²_pe * tr(C_pe))[1] / q_pe
        σ²_e_new = (e' * e)[1] / (n_records - p)

        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_pe_new = max(1e-10, σ²_pe_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        # Check convergence
        change = abs(σ²_a_new - σ²_a) / σ²_a +
                 abs(σ²_pe_new - σ²_pe) / σ²_pe +
                 abs(σ²_e_new - σ²_e) / σ²_e

        if change < tol
            converged = true
        end

        σ²_a = σ²_a_new
        σ²_pe = σ²_pe_new
        σ²_e = σ²_e_new

        if converged
            break
        end
    end

    # Final solution
    λ_a = σ²_e / σ²_a
    λ_pe = σ²_e / σ²_pe

    n_total = p + q_a + q_pe
    lhs = zeros(n_total, n_total)
    rhs = zeros(n_total)

    lhs[1:p, 1:p] = X' * X
    lhs[1:p, (p+1):(p+q_a)] = X' * Z_a
    lhs[1:p, (p+q_a+1):end] = X' * Z_pe
    rhs[1:p] = X' * y_f

    lhs[(p+1):(p+q_a), 1:p] = Z_a' * X
    lhs[(p+1):(p+q_a), (p+1):(p+q_a)] = Z_a' * Z_a + λ_a * A_inv
    lhs[(p+1):(p+q_a), (p+q_a+1):end] = Z_a' * Z_pe
    rhs[(p+1):(p+q_a)] = Z_a' * y_f

    lhs[(p+q_a+1):end, 1:p] = Z_pe' * X
    lhs[(p+q_a+1):end, (p+1):(p+q_a)] = Z_pe' * Z_a
    lhs[(p+q_a+1):end, (p+q_a+1):end] = Z_pe' * Z_pe + λ_pe * I(q_pe)
    rhs[(p+q_a+1):end] = Z_pe' * y_f

    C = inv(lhs)
    sol = C * rhs

    β = sol[1:p]
    ebv = sol[(p+1):(p+q_a)]
    pe = sol[(p+q_a+1):end]

    σ²_p = σ²_a + σ²_pe + σ²_e
    h² = σ²_a / σ²_p
    r = (σ²_a + σ²_pe) / σ²_p

    return RepeatabilityModel(y_f, X, Z_a, Z_pe, β, ebv, pe,
                              σ²_a, σ²_pe, σ²_e, h², r, C, converged)
end

"""
    repeated_records_blup(model::RepeatabilityModel) -> Vector{Float64}

Get BLUP of animal effects from repeatability model.
"""
function repeated_records_blup(model::RepeatabilityModel)
    return model.ebv
end
