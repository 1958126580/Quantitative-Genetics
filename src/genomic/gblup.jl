# ============================================================================
# Genomic BLUP (GBLUP)
# From Xu (2022) Quantitative Genetics, Chapter 13
#
# GBLUP replaces the pedigree relationship matrix with the genomic
# relationship matrix for genetic evaluation using marker information.
# ============================================================================

"""
    GBLUP

Structure for GBLUP model results.
"""
struct GBLUP
    y::Vector{Float64}
    X::Matrix{Float64}
    G::Matrix{Float64}
    β::Vector{Float64}
    gebv::Vector{Float64}
    σ²_g::Float64
    σ²_e::Float64
    h²::Float64
    C::Matrix{Float64}
    converged::Bool
end

"""
    fit_gblup(y::AbstractVector{<:Real},
             M::AbstractMatrix{<:Integer};
             fixed_effects::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
             σ²_g::Real=0.0, σ²_e::Real=0.0,
             estimate_variance::Bool=true,
             maxiter::Int=100,
             tol::Real=1e-6) -> GBLUP

Fit GBLUP model.

# Arguments
- `y`: Phenotypic values
- `M`: Marker matrix (individuals × markers), coded 0, 1, 2
- `fixed_effects`: Fixed effects matrix
- `σ²_g`, `σ²_e`: Variance components (if known)
- `estimate_variance`: Estimate variance components
- `maxiter`, `tol`: Estimation parameters

# Returns
GBLUP model with genomic EBVs

# Mathematical Background
GBLUP model:
    y = Xβ + Zg + e

where:
- g ~ N(0, Gσ²_g) (genomic breeding values)
- G is the genomic relationship matrix
- e ~ N(0, Iσ²_e)

The MME:
    [X'X    X'Z      ] [β]   [X'y]
    [Z'X  Z'Z + λG⁻¹] [g] = [Z'y]

where λ = σ²_e/σ²_g

# Reference
Xu (2022), Section 13.3: GBLUP
Meuwissen et al. (2001), VanRaden (2008)

# Examples
```julia
model = fit_gblup(phenotypes, markers)
gebv = genomic_breeding_values(model)
```
"""
function fit_gblup(y::AbstractVector{<:Real},
                   M::AbstractMatrix{<:Integer};
                   fixed_effects::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                   σ²_g::Real=0.0, σ²_e::Real=0.0,
                   estimate_variance::Bool=true,
                   maxiter::Int=100,
                   tol::Real=1e-6)
    n = length(y)
    y_f = Float64.(y)

    # Build G matrix
    G = genomic_relationship_matrix(M)
    G = ensure_positive_definite(G)

    # Fixed effects
    if size(fixed_effects, 1) == n
        X = hcat(ones(n), fixed_effects)
    else
        X = ones(n, 1)
    end
    p = size(X, 2)

    # Random effects design (identity for GBLUP)
    Z = Matrix{Float64}(I, n, n)
    q = n

    # Initialize variance
    if σ²_g ≤ 0 || σ²_e ≤ 0
        σ²_e = var(y_f) * 0.6
        σ²_g = var(y_f) * 0.4
    end

    converged = true
    G_inv = inv(G)

    if estimate_variance
        # EM algorithm
        for iter in 1:maxiter
            λ = σ²_e / max(σ²_g, 1e-10)

            # Build MME
            XtX = X' * X
            XtZ = X' * Z
            ZtZ = Z' * Z

            lhs = zeros(p + q, p + q)
            lhs[1:p, 1:p] = XtX
            lhs[1:p, (p+1):end] = XtZ
            lhs[(p+1):end, 1:p] = XtZ'
            lhs[(p+1):end, (p+1):end] = ZtZ + λ * G_inv

            rhs = vcat(X' * y_f, Z' * y_f)

            C = inv(lhs)
            sol = C * rhs

            β = sol[1:p]
            g = sol[(p+1):end]

            e = y_f - X * β - Z * g

            # EM updates
            C_g = C[(p+1):end, (p+1):end]
            σ²_g_new = (g' * G_inv * g + σ²_g * tr(G_inv * C_g))[1] / q
            σ²_e_new = (e' * e + σ²_e * (n - p - tr(C_g * ZtZ)))[1] / (n - p)

            σ²_g_new = max(1e-10, σ²_g_new)
            σ²_e_new = max(1e-10, σ²_e_new)

            if abs(σ²_g_new - σ²_g) / σ²_g < tol &&
               abs(σ²_e_new - σ²_e) / σ²_e < tol
                σ²_g = σ²_g_new
                σ²_e = σ²_e_new
                converged = true
                break
            end

            σ²_g = σ²_g_new
            σ²_e = σ²_e_new
        end
    end

    # Final solution
    λ = σ²_e / σ²_g

    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = X' * X
    lhs[1:p, (p+1):end] = X' * Z
    lhs[(p+1):end, 1:p] = Z' * X
    lhs[(p+1):end, (p+1):end] = Z' * Z + λ * G_inv

    rhs = vcat(X' * y_f, Z' * y_f)
    C = inv(lhs)
    sol = C * rhs

    β = sol[1:p]
    gebv = sol[(p+1):end]

    h² = σ²_g / (σ²_g + σ²_e)

    return GBLUP(y_f, X, G, β, gebv, σ²_g, σ²_e, h², C, converged)
end

"""
    genomic_breeding_values(model::GBLUP) -> Vector{Float64}

Extract genomic estimated breeding values.
"""
function genomic_breeding_values(model::GBLUP)
    return model.gebv
end

# Alias
const gebv = genomic_breeding_values

"""
    gblup_reliability(model::GBLUP, idx::Int) -> Float64

Calculate reliability of GEBV for an individual.

# Reference
Xu (2022), Section 13.3
"""
function gblup_reliability(model::GBLUP, idx::Int)
    p = size(model.X, 2)
    pev = model.C[p + idx, p + idx] * model.σ²_e
    var_g = model.G[idx, idx] * model.σ²_g

    return max(0, 1 - pev / var_g)
end

"""
    genomic_accuracy(model::GBLUP, idx::Int) -> Float64

Calculate accuracy of GEBV.
"""
function genomic_accuracy(model::GBLUP, idx::Int)
    return sqrt(gblup_reliability(model, idx))
end

"""
    predict_ungenotyped(model::GBLUP,
                       G_new::AbstractMatrix{<:Real}) -> Vector{Float64}

Predict GEBVs for individuals not in training set.

# Arguments
- `model`: Fitted GBLUP model
- `G_new`: Genomic relationships between new and training individuals

# Returns
Predicted GEBVs for new individuals

# Mathematical Background
For new individuals:
    ĝ_new = G_new × G⁻¹ × ĝ

This is the conditional expectation of g_new given g_train.

# Reference
Xu (2022), Section 13.4
"""
function predict_ungenotyped(model::GBLUP,
                             G_new::AbstractMatrix{<:Real})
    G_inv = inv(model.G)
    return G_new * G_inv * model.gebv
end

"""
    gblup_from_G(y::AbstractVector{<:Real},
                G::AbstractMatrix{<:Real};
                X::AbstractMatrix{<:Real}=ones(length(y), 1),
                λ::Real=1.0) -> NamedTuple

Simplified GBLUP with given G matrix and variance ratio.

# Arguments
- `y`: Phenotypes
- `G`: Genomic relationship matrix
- `X`: Fixed effects (default: intercept)
- `λ`: Variance ratio σ²_e/σ²_g

# Returns
Named tuple with solutions
"""
function gblup_from_G(y::AbstractVector{<:Real},
                      G::AbstractMatrix{<:Real};
                      X::AbstractMatrix{<:Real}=ones(length(y), 1),
                      λ::Real=1.0)
    n = length(y)
    p = size(X, 2)

    G_inv = inv(G)

    # Build MME
    lhs = zeros(p + n, p + n)
    lhs[1:p, 1:p] = X' * X
    lhs[1:p, (p+1):end] = X'
    lhs[(p+1):end, 1:p] = X
    lhs[(p+1):end, (p+1):end] = I(n) + λ * G_inv

    rhs = vcat(X' * y, y)

    sol = lhs \ rhs
    β = sol[1:p]
    g = sol[(p+1):end]

    return (β=β, gebv=g)
end

"""
    equivalent_number_records(rel::Real, h²::Real) -> Float64

Calculate equivalent number of own records for given reliability.

# Mathematical Background
For GBLUP reliability:
    r² = n × h² / (1 + (n-1)h²)

Solving for n:
    n = r² / (h²(1 - r²))

# Reference
Xu (2022), Section 13.4
"""
function equivalent_number_records(rel::Real, h²::Real)
    @assert 0 ≤ rel < 1 "Reliability must be in [0, 1)"
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"

    return rel / (h² * (1 - rel))
end

"""
    theoretical_gblup_accuracy(n_ref::Int, m_eff::Real,
                              h²::Real, c::Real=1.0) -> Float64

Calculate theoretical GBLUP accuracy.

# Arguments
- `n_ref`: Size of reference population
- `m_eff`: Effective number of chromosome segments (Me)
- `h²`: Heritability
- `c`: Coefficient (1 for individuals, 2 for half-sibs)

# Mathematical Background
Daetwyler et al. (2008) formula:
    r = √(n × h² / (n × h² + Me))

Hayes et al. (2009):
    r = √(c × n × h² / (c × n × h² + Me))

# Reference
Xu (2022), Section 13.5
Daetwyler et al. (2008)
"""
function theoretical_gblup_accuracy(n_ref::Int, m_eff::Real,
                                    h²::Real, c::Real=1.0)
    @assert n_ref > 0 "Reference population must be positive"
    @assert m_eff > 0 "Effective markers must be positive"
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"

    numerator = c * n_ref * h²
    return sqrt(numerator / (numerator + m_eff))
end

"""
    effective_number_segments(Ne::Int, L::Real) -> Float64

Calculate effective number of chromosome segments.

# Arguments
- `Ne`: Effective population size
- `L`: Total genome length in Morgans

# Mathematical Background
    Me = 2 × Ne × L

This approximates the number of independent segments
that determine genetic variance.

# Reference
Xu (2022), Section 13.5
Goddard (2009)
"""
function effective_number_segments(Ne::Int, L::Real)
    return 2 * Ne * L
end
