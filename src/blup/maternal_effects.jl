# ============================================================================
# Maternal Effects Model
# From Xu (2022) Quantitative Genetics, Chapter 10
#
# Maternal effects are non-genetic influences that a dam has on her
# offspring's phenotype. The maternal model separates direct genetic
# effects from maternal genetic and environmental effects.
# ============================================================================

"""
    MaternalModel

Structure for maternal effects model results.
"""
struct MaternalModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z_direct::Matrix{Float64}
    Z_maternal::Matrix{Float64}
    direct_bv::Vector{Float64}
    maternal_bv::Vector{Float64}
    pe::Vector{Float64}
    σ²_a::Float64
    σ²_m::Float64
    σ_am::Float64
    σ²_pe::Float64
    σ²_e::Float64
    h²_direct::Float64
    h²_maternal::Float64
    r_am::Float64
    converged::Bool
end

"""
    fit_maternal_model(y::AbstractVector{<:Real},
                      pedigree::DataFrame;
                      dam::AbstractVector=Int[],
                      fixed_effects::DataFrame=DataFrame(),
                      maxiter::Int=100,
                      tol::Real=1e-6) -> MaternalModel

Fit maternal effects model.

# Arguments
- `y`: Phenotypic values
- `pedigree`: Pedigree DataFrame [:id, :sire, :dam]
- `dam`: Dam identifier for each observation (for permanent environment)
- `fixed_effects`: Fixed effect classifications
- `maxiter`, `tol`: Estimation parameters

# Returns
MaternalModel with direct and maternal genetic effects

# Mathematical Background
The maternal model:
    y = Xβ + Z_a × a + Z_m × m + Z_pe × pe + e

where:
- a: direct additive genetic effects
- m: maternal additive genetic effects
- pe: permanent environmental effects of dam
- e: residuals

Variance structure:
    Var[a]   [Aσ²_a   Aσ_am]
    Var[m] = [Aσ_am   Aσ²_m]
    Var(pe) = Iσ²_pe
    Var(e) = Iσ²_e

Heritabilities:
    h²_a = σ²_a / σ²_p (direct)
    h²_m = σ²_m / σ²_p (maternal)
    c² = σ²_pe / σ²_p (permanent environment)

# Reference
Xu (2022), Section 10.7: Maternal Effects
Willham (1972)

# Examples
```julia
model = fit_maternal_model(weight, pedigree, dam=dam_ids)
direct = direct_effects(model)
maternal = maternal_effects(model)
```
"""
function fit_maternal_model(y::AbstractVector{<:Real},
                            pedigree::DataFrame;
                            dam::AbstractVector=Int[],
                            fixed_effects::DataFrame=DataFrame(),
                            maxiter::Int=100,
                            tol::Real=1e-6)
    n_animals = nrow(pedigree)
    n_records = length(y)

    y_f = Float64.(y)

    # Build relationship matrix
    A = numerator_relationship_matrix(pedigree)

    # Fixed effects design matrix
    if nrow(fixed_effects) > 0
        X = build_fixed_effects_matrix(fixed_effects)
    else
        X = ones(n_records, 1)
    end

    # Direct effects incidence matrix
    Z_a = zeros(n_records, n_animals)
    for i in 1:n_records
        Z_a[i, i] = 1.0
    end

    # Maternal effects incidence matrix
    Z_m = zeros(n_records, n_animals)
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n_animals)

    for i in 1:n_records
        dam_id = pedigree.dam[i]
        if !ismissing(dam_id) && dam_id != 0 && dam_id !== nothing
            dam_idx = get(id_to_idx, dam_id, 0)
            if dam_idx > 0
                Z_m[i, dam_idx] = 1.0
            end
        end
    end

    # Permanent environment matrix
    if !isempty(dam)
        unique_dams = sort(unique(dam))
        n_dams = length(unique_dams)
        dam_map = Dict(d => i for (i, d) in enumerate(unique_dams))

        Z_pe = zeros(n_records, n_dams)
        for i in 1:n_records
            if dam[i] > 0
                Z_pe[i, dam_map[dam[i]]] = 1.0
            end
        end
    else
        Z_pe = zeros(n_records, 0)
        n_dams = 0
    end

    # Initialize variance components
    total_var = var(y_f)
    σ²_a = total_var * 0.2
    σ²_m = total_var * 0.1
    σ_am = 0.0
    σ²_pe = total_var * 0.1
    σ²_e = total_var * 0.6

    # Simplified EM for demonstration (full implementation would use multivariate)
    A_inv = inv(A)
    converged = false

    p = size(X, 2)
    q_a = n_animals
    q_m = n_animals
    q_pe = n_dams

    for iter in 1:maxiter
        # Build genetic covariance matrix
        G0 = [σ²_a σ_am; σ_am σ²_m]
        G0_inv = inv(G0)

        # Construct MME (simplified)
        λ_a = σ²_e / max(σ²_a, 1e-10)
        λ_m = σ²_e / max(σ²_m, 1e-10)
        λ_pe = σ²_e / max(σ²_pe, 1e-10)

        # Build coefficient matrix
        n_total = p + q_a + q_m + q_pe
        lhs = zeros(n_total, n_total)
        rhs = zeros(n_total)

        # X'X
        lhs[1:p, 1:p] = X' * X
        rhs[1:p] = X' * y_f

        # X'Z_a, Z_a'X, Z_a'Z_a
        lhs[1:p, (p+1):(p+q_a)] = X' * Z_a
        lhs[(p+1):(p+q_a), 1:p] = Z_a' * X
        lhs[(p+1):(p+q_a), (p+1):(p+q_a)] = Z_a' * Z_a + λ_a * A_inv
        rhs[(p+1):(p+q_a)] = Z_a' * y_f

        # Maternal effects block
        offset_m = p + q_a
        lhs[1:p, (offset_m+1):(offset_m+q_m)] = X' * Z_m
        lhs[(offset_m+1):(offset_m+q_m), 1:p] = Z_m' * X
        lhs[(offset_m+1):(offset_m+q_m), (offset_m+1):(offset_m+q_m)] = Z_m' * Z_m + λ_m * A_inv
        rhs[(offset_m+1):(offset_m+q_m)] = Z_m' * y_f

        # Cross terms between direct and maternal
        lhs[(p+1):(p+q_a), (offset_m+1):(offset_m+q_m)] = Z_a' * Z_m
        lhs[(offset_m+1):(offset_m+q_m), (p+1):(p+q_a)] = Z_m' * Z_a

        # Permanent environment
        if q_pe > 0
            offset_pe = offset_m + q_m
            lhs[1:p, (offset_pe+1):(offset_pe+q_pe)] = X' * Z_pe
            lhs[(offset_pe+1):(offset_pe+q_pe), 1:p] = Z_pe' * X
            lhs[(offset_pe+1):(offset_pe+q_pe), (offset_pe+1):(offset_pe+q_pe)] = Z_pe' * Z_pe + λ_pe * I(q_pe)
            rhs[(offset_pe+1):(offset_pe+q_pe)] = Z_pe' * y_f
        end

        # Solve
        sol = lhs \ rhs

        β = sol[1:p]
        a = sol[(p+1):(p+q_a)]
        m = sol[(offset_m+1):(offset_m+q_m)]
        pe = q_pe > 0 ? sol[(offset_m+q_m+1):end] : Float64[]

        # Residuals
        e = y_f - X * β - Z_a * a - Z_m * m
        if q_pe > 0
            e -= Z_pe * pe
        end

        # Update variance components (simplified EM)
        σ²_a_new = (a' * A_inv * a)[1] / q_a
        σ²_m_new = (m' * A_inv * m)[1] / q_m
        σ_am_new = (a' * A_inv * m)[1] / q_a
        σ²_pe_new = q_pe > 0 ? sum(pe.^2) / q_pe : 0.0
        σ²_e_new = (e' * e)[1] / (n_records - p)

        # Ensure valid values
        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_m_new = max(1e-10, σ²_m_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        # Bound correlation
        max_cov = sqrt(σ²_a_new * σ²_m_new)
        σ_am_new = clamp(σ_am_new, -0.99 * max_cov, 0.99 * max_cov)

        # Check convergence
        change = abs(σ²_a_new - σ²_a) + abs(σ²_m_new - σ²_m) + abs(σ²_e_new - σ²_e)
        if change < tol
            converged = true
        end

        σ²_a = σ²_a_new
        σ²_m = σ²_m_new
        σ_am = σ_am_new
        σ²_pe = σ²_pe_new
        σ²_e = σ²_e_new

        if converged
            break
        end
    end

    # Final solution
    σ²_p = σ²_a + σ²_m + σ²_pe + σ²_e + 0.5 * σ_am
    h²_direct = σ²_a / σ²_p
    h²_maternal = σ²_m / σ²_p
    r_am = σ_am / sqrt(σ²_a * σ²_m)

    # Simplified final solve
    sol = lhs \ rhs
    a = sol[(p+1):(p+q_a)]
    m = sol[(p+q_a+1):(p+q_a+q_m)]
    pe = q_pe > 0 ? sol[(p+q_a+q_m+1):end] : Float64[]

    return MaternalModel(y_f, X, Z_a, Z_m, a, m, pe,
                         σ²_a, σ²_m, σ_am, σ²_pe, σ²_e,
                         h²_direct, h²_maternal, r_am, converged)
end

"""
    direct_effects(model::MaternalModel) -> Vector{Float64}

Extract direct genetic effects (breeding values).
"""
function direct_effects(model::MaternalModel)
    return model.direct_bv
end

"""
    maternal_effects(model::MaternalModel) -> Vector{Float64}

Extract maternal genetic effects.
"""
function maternal_effects(model::MaternalModel)
    return model.maternal_bv
end

"""
    permanent_environmental_effects(model::MaternalModel) -> Vector{Float64}

Extract permanent environmental effects of dams.
"""
function permanent_environmental_effects(model::MaternalModel)
    return model.pe
end

"""
    total_maternal_effect(model::MaternalModel) -> Vector{Float64}

Calculate total maternal influence (genetic + permanent environment).
"""
function total_maternal_effect(model::MaternalModel)
    if length(model.pe) == length(model.maternal_bv)
        return model.maternal_bv + model.pe
    else
        return model.maternal_bv
    end
end

"""
    total_genetic_value(model::MaternalModel, idx::Int;
                       as_dam::Bool=false) -> Float64

Calculate total genetic value including maternal contribution.

# Arguments
- `model`: Fitted MaternalModel
- `idx`: Animal index
- `as_dam`: If true, include maternal value for when animal is a dam

# Mathematical Background
Total merit when individual will be a parent:
    TM = a + 0.5 × m  (if will produce offspring)

Total breeding value:
    TBV = a + m (contribution to offspring through both paths)
"""
function total_genetic_value(model::MaternalModel, idx::Int; as_dam::Bool=false)
    direct = model.direct_bv[idx]

    if as_dam
        maternal = model.maternal_bv[idx]
        return direct + maternal
    else
        # Contribution to offspring as sire
        return direct
    end
end
