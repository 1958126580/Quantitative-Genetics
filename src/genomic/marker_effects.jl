# ============================================================================
# Marker Effects Estimation
# From Xu (2022) Quantitative Genetics, Chapter 13
#
# SNP-BLUP and related methods estimate marker effects rather than
# individual breeding values, allowing prediction for new individuals.
# ============================================================================

"""
    marker_effects(y::AbstractVector{<:Real},
                  M::AbstractMatrix{<:Integer};
                  fixed_effects::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                  λ::Real=0.0,
                  maxiter::Int=100,
                  tol::Real=1e-6) -> NamedTuple

Estimate marker effects using SNP-BLUP (RR-BLUP).

# Arguments
- `y`: Phenotypic values
- `M`: Marker matrix (individuals × markers)
- `fixed_effects`: Fixed effects matrix
- `λ`: Variance ratio (if known); estimated if ≤ 0
- `maxiter`, `tol`: Estimation parameters

# Returns
Named tuple with marker effects and variance components

# Mathematical Background
SNP-BLUP model:
    y = Xβ + Ma + e

where:
- a ~ N(0, Iσ²_a) (marker effects)
- Each marker has variance σ²_a = σ²_g / m

The MME:
    [X'X    X'M      ] [β]   [X'y]
    [M'X  M'M + λI  ] [a] = [M'y]

where λ = σ²_e/σ²_a = m × σ²_e/σ²_g

GEBV = M × â

# Reference
Xu (2022), Section 13.3: SNP-BLUP
Meuwissen et al. (2001)
"""
function marker_effects(y::AbstractVector{<:Real},
                        M::AbstractMatrix{<:Integer};
                        fixed_effects::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                        λ::Real=0.0,
                        maxiter::Int=100,
                        tol::Real=1e-6)
    n, m = size(M)
    y_f = Float64.(y)
    M_f = Float64.(M)

    # Center markers
    p = vec(mean(M_f, dims=1)) / 2
    Z = M_f .- 2 .* p'

    # Fixed effects
    if size(fixed_effects, 1) == n
        X = hcat(ones(n), fixed_effects)
    else
        X = ones(n, 1)
    end
    n_fixed = size(X, 2)

    # Initialize variance components
    σ²_e = var(y_f) * 0.6
    σ²_a = var(y_f) * 0.4 / m

    if λ > 0
        estimate_var = false
    else
        estimate_var = true
        λ = σ²_e / σ²_a
    end

    converged = false

    if estimate_var
        for iter in 1:maxiter
            # Build MME
            XtX = X' * X
            XtZ = X' * Z
            ZtZ = Z' * Z

            lhs = zeros(n_fixed + m, n_fixed + m)
            lhs[1:n_fixed, 1:n_fixed] = XtX
            lhs[1:n_fixed, (n_fixed+1):end] = XtZ
            lhs[(n_fixed+1):end, 1:n_fixed] = XtZ'
            lhs[(n_fixed+1):end, (n_fixed+1):end] = ZtZ + λ * I(m)

            rhs = vcat(X' * y_f, Z' * y_f)

            sol = lhs \ rhs
            β = sol[1:n_fixed]
            a = sol[(n_fixed+1):end]

            e = y_f - X * β - Z * a

            # Update variance components
            σ²_a_new = sum(a.^2) / m
            σ²_e_new = sum(e.^2) / (n - n_fixed)

            σ²_a_new = max(1e-12, σ²_a_new)
            σ²_e_new = max(1e-10, σ²_e_new)

            λ_new = σ²_e_new / σ²_a_new

            if abs(λ_new - λ) / λ < tol
                λ = λ_new
                σ²_a = σ²_a_new
                σ²_e = σ²_e_new
                converged = true
                break
            end

            λ = λ_new
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
        end
    end

    # Final solution
    XtX = X' * X
    XtZ = X' * Z
    ZtZ = Z' * Z

    lhs = zeros(n_fixed + m, n_fixed + m)
    lhs[1:n_fixed, 1:n_fixed] = XtX
    lhs[1:n_fixed, (n_fixed+1):end] = XtZ
    lhs[(n_fixed+1):end, 1:n_fixed] = XtZ'
    lhs[(n_fixed+1):end, (n_fixed+1):end] = ZtZ + λ * I(m)

    rhs = vcat(X' * y_f, Z' * y_f)
    sol = lhs \ rhs

    β = sol[1:n_fixed]
    a = sol[(n_fixed+1):end]

    # Genomic EBV
    gebv = Z * a

    # Heritability
    σ²_g = m * σ²_a
    h² = σ²_g / (σ²_g + σ²_e)

    return (
        effects = a,
        β = β,
        gebv = gebv,
        σ²_a = σ²_a,
        σ²_g = σ²_g,
        σ²_e = σ²_e,
        λ = λ,
        h² = h²,
        allele_frequencies = p,
        converged = converged
    )
end

# Alias
const snp_effects = marker_effects

"""
    allele_substitution_effect(marker_effect::Real, p::Real) -> Float64

Calculate allele substitution effect.

# Arguments
- `marker_effect`: Estimated marker effect
- `p`: Allele frequency

# Returns
Allele substitution effect α

# Mathematical Background
For a marker with additive effect a:
    α = a + d(q - p)

where d is dominance (α = a for pure additive).

# Reference
Xu (2022), Section 13.1
"""
function allele_substitution_effect(marker_effect::Real, p::Real; d::Real=0.0)
    q = 1 - p
    return marker_effect + d * (q - p)
end

"""
    marker_variance(effect::Real, p::Real) -> Float64

Calculate variance explained by a marker.

# Mathematical Background
For a biallelic marker:
    Var = 2pq × α²

where α is the allele substitution effect.

# Reference
Xu (2022), Section 13.1
"""
function marker_variance(effect::Real, p::Real)
    q = 1 - p
    return 2 * p * q * effect^2
end

"""
    proportion_variance_explained(effects::AbstractVector{<:Real},
                                 p::AbstractVector{<:Real},
                                 σ²_g::Real) -> Vector{Float64}

Calculate proportion of genetic variance explained by each marker.

# Returns
Vector of variance proportions for each marker

# Reference
Xu (2022), Section 13.3
"""
function proportion_variance_explained(effects::AbstractVector{<:Real},
                                       p::AbstractVector{<:Real},
                                       σ²_g::Real)
    m = length(effects)
    @assert length(p) == m "Effects and frequencies must match"

    var_j = [marker_variance(effects[j], p[j]) for j in 1:m]

    if σ²_g > 0
        return var_j ./ σ²_g
    else
        total_var = sum(var_j)
        return total_var > 0 ? var_j ./ total_var : zeros(m)
    end
end

"""
    predict_gebv(M_new::AbstractMatrix{<:Integer},
                effects::AbstractVector{<:Real},
                p::AbstractVector{<:Real}) -> Vector{Float64}

Predict GEBVs for new individuals using marker effects.

# Arguments
- `M_new`: Marker matrix for new individuals
- `effects`: Estimated marker effects
- `p`: Allele frequencies (from training)

# Returns
Predicted GEBVs

# Reference
Xu (2022), Section 13.4
"""
function predict_gebv(M_new::AbstractMatrix{<:Integer},
                      effects::AbstractVector{<:Real},
                      p::AbstractVector{<:Real})
    M_f = Float64.(M_new)
    Z = M_f .- 2 .* p'

    return Z * effects
end

"""
    marker_effect_se(effects::AbstractVector{<:Real},
                    M::AbstractMatrix{<:Integer},
                    σ²_e::Real,
                    λ::Real) -> Vector{Float64}

Approximate standard errors for marker effects.

# Mathematical Background
SE(â_j) ≈ σ_e × √(C_jj)

where C = (Z'Z + λI)⁻¹

For large m, this simplifies to:
SE(â_j) ≈ σ_e / √(n + λ)

# Reference
Xu (2022), Section 13.3
"""
function marker_effect_se(effects::AbstractVector{<:Real},
                          M::AbstractMatrix{<:Integer},
                          σ²_e::Real,
                          λ::Real)
    n, m = size(M)
    M_f = Float64.(M)

    # Diagonal of (Z'Z + λI)⁻¹
    # Approximate: assume markers independent
    ZtZ_diag = vec(sum(M_f.^2, dims=1))
    se = sqrt.(σ²_e ./ (ZtZ_diag .+ λ))

    return se
end

"""
    significant_markers(effects::AbstractVector{<:Real},
                       se::AbstractVector{<:Real};
                       threshold::Real=2.0) -> BitVector

Identify significant markers.

# Arguments
- `effects`: Marker effects
- `se`: Standard errors
- `threshold`: Z-score threshold (default 2.0 ≈ p<0.05)

# Returns
Boolean vector of significant markers
"""
function significant_markers(effects::AbstractVector{<:Real},
                             se::AbstractVector{<:Real};
                             threshold::Real=2.0)
    z_scores = abs.(effects) ./ se
    return z_scores .> threshold
end

"""
    marker_ranking(effects::AbstractVector{<:Real},
                  p::AbstractVector{<:Real}) -> Vector{Int}

Rank markers by variance explained.

# Returns
Indices sorted by decreasing variance contribution
"""
function marker_ranking(effects::AbstractVector{<:Real},
                        p::AbstractVector{<:Real})
    var_j = [marker_variance(effects[j], p[j]) for j in 1:length(effects)]
    return sortperm(var_j, rev=true)
end
