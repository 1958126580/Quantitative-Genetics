# ============================================================================
# Sire Model BLUP
# From Xu (2022) Quantitative Genetics, Chapter 10
#
# The sire model is a simplified genetic evaluation approach that only
# estimates breeding values for sires. It was historically important
# and remains useful for specific applications.
# ============================================================================

"""
    SireModel

Structure for sire model results.

# Fields
- `y`: Phenotypic observations
- `X`: Fixed effects design matrix
- `Z`: Sire incidence matrix
- `sire_ebv`: Estimated breeding values for sires
- `σ²_s`: Sire variance
- `σ²_e`: Residual variance
- `h²`: Heritability estimate
"""
struct SireModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    sire_ebv::Vector{Float64}
    σ²_s::Float64
    σ²_e::Float64
    h²::Float64
    C::Matrix{Float64}
    converged::Bool
end

"""
    fit_sire_model(y::AbstractVector{<:Real},
                  sire::AbstractVector{<:Integer};
                  fixed_effects::DataFrame=DataFrame(),
                  A_sires::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                  maxiter::Int=100,
                  tol::Real=1e-6) -> SireModel

Fit the sire model for genetic evaluation.

# Arguments
- `y`: Phenotypic values
- `sire`: Sire identifier for each observation
- `fixed_effects`: DataFrame with fixed effect columns
- `A_sires`: Relationship matrix among sires (identity if not provided)
- `maxiter`, `tol`: Variance estimation parameters

# Returns
SireModel struct with results

# Mathematical Background
The sire model:
    y_ijk = μ + fixed_i + s_j + e_ijk

where:
- s_j is the sire effect for sire j
- Var(s) = Aσ²_s (or Iσ²_s if sires unrelated)
- σ²_s = 0.25 × σ²_A

Conversion to heritability:
    h² = 4 × σ²_s / (σ²_s + σ²_e)

# Advantages
- Computationally simpler than animal model
- Useful when dam information is incomplete
- Good for sire evaluation programs

# Disadvantages
- Cannot evaluate females directly
- Ignores dam contributions
- Less accurate than animal model

# Reference
Xu (2022), Section 10.6: Sire Model
Henderson (1973)

# Examples
```julia
sire_ids = [1, 1, 1, 2, 2, 2, 3, 3, 3, 3]
y = [100.0, 105.0, 98.0, 110.0, 108.0, 112.0, 95.0, 92.0, 98.0, 96.0]
model = fit_sire_model(y, sire_ids)
```
"""
function fit_sire_model(y::AbstractVector{<:Real},
                        sire::AbstractVector{<:Integer};
                        fixed_effects::DataFrame=DataFrame(),
                        A_sires::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                        maxiter::Int=100,
                        tol::Real=1e-6)
    n = length(y)
    @assert length(sire) == n "sire vector must match y length"

    y_f = Float64.(y)

    # Build fixed effects matrix
    if nrow(fixed_effects) > 0
        X = build_fixed_effects_matrix(fixed_effects)
    else
        X = ones(n, 1)
    end

    # Build sire incidence matrix
    unique_sires = sort(unique(sire))
    n_sires = length(unique_sires)
    sire_map = Dict(s => i for (i, s) in enumerate(unique_sires))

    Z = zeros(n, n_sires)
    for i in 1:n
        Z[i, sire_map[sire[i]]] = 1.0
    end

    # Relationship matrix for sires
    if size(A_sires, 1) == n_sires
        A = Float64.(A_sires)
    else
        A = Matrix{Float64}(I, n_sires, n_sires)
    end

    # Initialize variance components
    σ²_e = var(y_f) * 0.75
    σ²_s = var(y_f) * 0.25

    # EM algorithm
    A_inv = inv(A)
    converged = false
    p = size(X, 2)
    q = n_sires

    for iter in 1:maxiter
        λ = σ²_e / max(σ²_s, 1e-10)

        # Build MME
        XtX = X' * X
        XtZ = X' * Z
        ZtZ = Z' * Z

        lhs = zeros(p + q, p + q)
        lhs[1:p, 1:p] = XtX
        lhs[1:p, (p+1):end] = XtZ
        lhs[(p+1):end, 1:p] = XtZ'
        lhs[(p+1):end, (p+1):end] = ZtZ + λ * A_inv

        rhs = vcat(X' * y_f, Z' * y_f)

        C = inv(lhs)
        sol = C * rhs

        β = sol[1:p]
        s = sol[(p+1):end]

        # Residuals
        e = y_f - X * β - Z * s

        # EM updates
        C22 = C[(p+1):end, (p+1):end]
        σ²_s_new = (s' * A_inv * s + σ²_s * tr(A_inv * C22))[1] / q
        σ²_e_new = (e' * e + σ²_e * (n - p - tr(C22 * ZtZ)))[1] / (n - p)

        σ²_s_new = max(1e-10, σ²_s_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        if abs(σ²_s_new - σ²_s) / σ²_s < tol && abs(σ²_e_new - σ²_e) / σ²_e < tol
            σ²_s = σ²_s_new
            σ²_e = σ²_e_new
            converged = true
            break
        end

        σ²_s = σ²_s_new
        σ²_e = σ²_e_new
    end

    # Final solution
    λ = σ²_e / σ²_s
    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = X' * X
    lhs[1:p, (p+1):end] = X' * Z
    lhs[(p+1):end, 1:p] = Z' * X
    lhs[(p+1):end, (p+1):end] = Z' * Z + λ * A_inv

    C = inv(lhs)
    sol = C * vcat(X' * y_f, Z' * y_f)
    sire_ebv = sol[(p+1):end]

    # Heritability: σ²_A = 4 × σ²_s
    h² = 4 * σ²_s / (σ²_s + σ²_e)
    h² = clamp(h², 0, 1)

    return SireModel(y_f, X, Z, sire_ebv, σ²_s, σ²_e, h², C, converged)
end

"""
    sire_breeding_values(model::SireModel) -> Vector{Float64}

Extract sire breeding values (= 2 × sire effect).

# Mathematical Background
Since σ²_s = 0.25 × σ²_A, the sire effect s is half the breeding value:
    BV_sire = 2 × s

# Reference
Xu (2022), Section 10.6
"""
function sire_breeding_values(model::SireModel)
    return 2.0 * model.sire_ebv
end

"""
    daughter_deviation(model::SireModel, sire_idx::Int) -> Float64

Calculate average daughter deviation for a sire.

# Arguments
- `model`: Fitted SireModel
- `sire_idx`: Index of sire in the unique sire list

# Returns
Mean yield deviation of daughters

# Reference
Xu (2022), Section 10.6
"""
function daughter_deviation(model::SireModel, sire_idx::Int)
    # Find daughters of this sire
    p = size(model.X, 2)
    β = model.C[1:p, :] * vcat(model.X' * model.y, model.Z' * model.y)

    # Adjusted phenotypes
    yd = model.y - model.X * β

    # Daughters of sire_idx
    daughters = model.Z[:, sire_idx] .> 0
    if sum(daughters) == 0
        return NaN
    end

    return mean(yd[daughters])
end

"""
    sire_reliability(model::SireModel, sire_idx::Int) -> Float64

Calculate reliability of sire EBV.

# Reference
Xu (2022), Section 10.6
"""
function sire_reliability(model::SireModel, sire_idx::Int)
    p = size(model.X, 2)
    pev = model.C[p + sire_idx, p + sire_idx] * model.σ²_e
    var_s = model.σ²_s

    # Reliability for sire effect
    rel_s = max(0, 1 - pev / var_s)

    # Reliability for breeding value = same (since BV = 2s is linear)
    return rel_s
end

"""
    sire_accuracy(model::SireModel, sire_idx::Int) -> Float64

Calculate accuracy of sire breeding value.

# Reference
Xu (2022), Section 10.6
"""
function sire_accuracy(model::SireModel, sire_idx::Int)
    return sqrt(sire_reliability(model, sire_idx))
end

"""
    progeny_test_accuracy(n_progeny::Int, h²::Real;
                         k::Real=1.0) -> Float64

Calculate expected accuracy of progeny testing.

# Arguments
- `n_progeny`: Number of progeny tested
- `h²`: Heritability
- `k`: Adjustment for intraclass correlation

# Returns
Expected accuracy

# Mathematical Background
For a sire with n progeny:
    r = √(n / (n + k × (4 - h²) / h²))

where k accounts for common environmental effects.

# Reference
Xu (2022), Section 10.6
"""
function progeny_test_accuracy(n_progeny::Int, h²::Real; k::Real=1.0)
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"
    @assert n_progeny ≥ 1 "Need at least 1 progeny"

    λ = k * (4 - h²) / h²
    return sqrt(n_progeny / (n_progeny + λ))
end

"""
    required_progeny(target_accuracy::Real, h²::Real;
                    k::Real=1.0) -> Int

Calculate number of progeny needed for target accuracy.

# Arguments
- `target_accuracy`: Desired accuracy (0 to 1)
- `h²`: Heritability
- `k`: Adjustment factor

# Returns
Required number of progeny

# Reference
Xu (2022), Section 10.6
"""
function required_progeny(target_accuracy::Real, h²::Real; k::Real=1.0)
    @assert 0 < target_accuracy < 1 "Target accuracy must be in (0, 1)"
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"

    λ = k * (4 - h²) / h²
    r² = target_accuracy^2

    n = λ * r² / (1 - r²)
    return ceil(Int, n)
end
