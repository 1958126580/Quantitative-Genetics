# ============================================================================
# Variance Component Estimation
# From Xu (2022) Quantitative Genetics, Chapter 4-5
#
# Variance components partition total phenotypic variation into genetic
# and environmental sources. This module implements ANOVA-based and
# likelihood-based methods for variance component estimation.
# ============================================================================

"""
    additive_variance(data::AbstractVector{<:Real},
                     pedigree::DataFrame;
                     method::Symbol=:reml) -> Float64

Estimate additive genetic variance from phenotypic data and pedigree.

# Arguments
- `data`: Phenotypic values
- `pedigree`: Pedigree DataFrame with [:id, :sire, :dam]
- `method`: Estimation method (:reml, :ml, :anova)

# Returns
Estimated additive genetic variance σ²_A

# Mathematical Background
Additive genetic variance (σ²_A) is the variance of breeding values:
    σ²_A = Var(BV) = Var(Σ αᵢ)

where αᵢ are the average effects of alleles.

It can be estimated using:
1. Parent-offspring regression: σ²_A = 2 × Cov(P,O)
2. ANOVA from relatives: σ²_A = 4 × σ²_sire (half-sibs)
3. REML with relationship matrix

# Reference
Xu (2022), Section 4.1: Components of Phenotypic Variance
"""
function additive_variance(data::AbstractVector{<:Real},
                           pedigree::DataFrame;
                           method::Symbol=:reml)
    @assert length(data) == nrow(pedigree) "Data and pedigree must match"

    if method == :anova
        # Need family structure
        if !(:sire in propertynames(pedigree))
            throw(ArgumentError("ANOVA method requires :sire column"))
        end

        # Group by sire
        sire_groups = Int[]
        for i in 1:length(data)
            s = pedigree.sire[i]
            push!(sire_groups, ismissing(s) || s == 0 ? -i : Int(s))
        end

        result = heritability_anova(data, sire_groups, relationship=:half_sib)
        return result.σ²_between * 4  # σ²_A = 4 × σ²_sire

    elseif method == :reml
        # Build relationship matrix and use REML
        A = numerator_relationship_matrix(pedigree)
        n = length(data)
        Z = Matrix{Float64}(I, n, n)
        X = ones(n, 1)

        result = heritability_reml(data, Z, A, X=X)
        return result.σ²_a

    else
        throw(ArgumentError("Unknown method: $method"))
    end
end

"""
    dominance_variance(data_fullsibs::AbstractVector{<:Real},
                      data_halfsibs::AbstractVector{<:Real},
                      family_fs::AbstractVector{<:Integer},
                      family_hs::AbstractVector{<:Integer}) -> Float64

Estimate dominance variance from full-sib and half-sib data.

# Arguments
- `data_fullsibs`: Phenotypes of full-sibs
- `data_halfsibs`: Phenotypes of half-sibs
- `family_fs`: Full-sib family identifiers
- `family_hs`: Half-sib family identifiers

# Returns
Estimated dominance variance σ²_D

# Mathematical Background
Full-sibs share 50% of genes identical by descent, while half-sibs
share 25%. The difference in covariance allows estimation of dominance:

    Cov(FS) = 0.5 × σ²_A + 0.25 × σ²_D + σ²_EC
    Cov(HS) = 0.25 × σ²_A

Therefore:
    σ²_D = 4 × [Cov(FS) - 2 × Cov(HS) - σ²_EC]

Note: Common environment (σ²_EC) must be assumed or estimated separately.

# Reference
Xu (2022), Section 4.2: Estimation of Variance Components
"""
function dominance_variance(data_fullsibs::AbstractVector{<:Real},
                            data_halfsibs::AbstractVector{<:Real},
                            family_fs::AbstractVector{<:Integer},
                            family_hs::AbstractVector{<:Integer})
    # Estimate covariances for each design
    result_fs = intraclass_correlation(data_fullsibs, family_fs)
    result_hs = intraclass_correlation(data_halfsibs, family_hs)

    # Between-group variance
    σ²_B_fs = result_fs.σ²_between
    σ²_B_hs = result_hs.σ²_between

    # Covariance = σ²_between
    cov_fs = σ²_B_fs
    cov_hs = σ²_B_hs

    # Estimate additive variance from half-sibs
    σ²_A = 4 * cov_hs

    # Estimate dominance variance (assuming no common environment)
    σ²_D = 4 * (cov_fs - 2 * cov_hs)

    # Ensure non-negative
    σ²_D = max(0.0, σ²_D)

    return σ²_D
end

"""
    epistatic_variance(σ²_G::Real, σ²_A::Real, σ²_D::Real) -> Float64

Calculate epistatic variance by subtraction.

# Arguments
- `σ²_G`: Total genetic variance (broad-sense)
- `σ²_A`: Additive genetic variance
- `σ²_D`: Dominance variance

# Returns
Epistatic variance σ²_I

# Mathematical Background
Total genetic variance:
    σ²_G = σ²_A + σ²_D + σ²_I

Epistatic variance includes:
- Additive × additive (σ²_AA)
- Additive × dominance (σ²_AD)
- Dominance × dominance (σ²_DD)
- Higher order terms

# Reference
Xu (2022), Section 4.1
"""
function epistatic_variance(σ²_G::Real, σ²_A::Real, σ²_D::Real)
    @assert σ²_G ≥ σ²_A + σ²_D "Genetic variance must be ≥ sum of components"

    return σ²_G - σ²_A - σ²_D
end

"""
    environmental_variance(σ²_P::Real, σ²_G::Real) -> Float64

Calculate environmental variance by subtraction.

# Arguments
- `σ²_P`: Phenotypic variance
- `σ²_G`: Total genetic variance

# Returns
Environmental variance σ²_E

# Reference
Xu (2022), Section 4.1
"""
function environmental_variance(σ²_P::Real, σ²_G::Real)
    @assert σ²_P ≥ σ²_G "Phenotypic variance must be ≥ genetic variance"

    return σ²_P - σ²_G
end

"""
    phenotypic_variance(data::AbstractVector{<:Real}) -> Float64

Calculate phenotypic variance from observed data.

# Arguments
- `data`: Phenotypic values

# Returns
Sample phenotypic variance

# Reference
Xu (2022), Section 4.1
"""
function phenotypic_variance(data::AbstractVector{<:Real})
    return var(data, corrected=true)
end

"""
    partition_variance(data::AbstractVector{<:Real},
                      family::AbstractVector{<:Integer};
                      relationship::Symbol=:half_sib) -> NamedTuple

Partition phenotypic variance into components.

# Arguments
- `data`: Phenotypic values
- `family`: Family identifiers
- `relationship`: Family relationship type

# Returns
Named tuple with variance component estimates

# Mathematical Background
Phenotypic variance can be partitioned:
    σ²_P = σ²_A + σ²_D + σ²_I + σ²_E
         = σ²_G + σ²_E

For half-sibs:
    σ²_sire = 0.25 × σ²_A
    σ²_A = 4 × σ²_sire
    σ²_E = σ²_within - 0.75 × σ²_A - σ²_D

# Reference
Xu (2022), Section 4.2
"""
function partition_variance(data::AbstractVector{<:Real},
                            family::AbstractVector{<:Integer};
                            relationship::Symbol=:half_sib)
    # Total phenotypic variance
    σ²_P = var(data)

    # ANOVA decomposition
    result = intraclass_correlation(data, family)
    σ²_B = result.σ²_between
    σ²_W = result.σ²_within

    # Multipliers for additive variance
    multipliers = Dict(
        :half_sib => (a=4.0, note="σ²_sire = 0.25 × σ²_A"),
        :full_sib => (a=2.0, note="σ²_family = 0.5 × σ²_A + 0.25 × σ²_D"),
        :parent_offspring => (a=2.0, note="Cov(P,O) = 0.5 × σ²_A")
    )

    m = get(multipliers, relationship, (a=4.0, note=""))

    # Estimate additive variance
    σ²_A = m.a * σ²_B

    # Environmental variance (approximate)
    σ²_E = σ²_W - (m.a - 1) * σ²_B / m.a

    # Heritability
    h² = σ²_A / σ²_P

    return (
        σ²_P = σ²_P,
        σ²_A = σ²_A,
        σ²_E = max(0, σ²_E),
        σ²_between = σ²_B,
        σ²_within = σ²_W,
        h² = clamp(h², 0, 1),
        relationship = relationship,
        note = m.note
    )
end

"""
    variance_component_ratio(σ²_a::Real, σ²_e::Real) -> Float64

Calculate the variance component ratio (lambda).

# Arguments
- `σ²_a`: Random effect variance
- `σ²_e`: Residual variance

# Returns
Ratio λ = σ²_e / σ²_a

# Mathematical Background
The ratio λ = σ²_e / σ²_a is used in mixed model equations:
    [X'X    X'Z  ] [β]   [X'y]
    [Z'X  Z'Z+λA⁻¹] [u] = [Z'y]

# Reference
Xu (2022), Section 7.2: Mixed Model Equations
"""
function variance_component_ratio(σ²_a::Real, σ²_e::Real)
    @assert σ²_a > 0 "Random effect variance must be positive"

    return σ²_e / σ²_a
end

"""
    sampling_variance(σ²::Real, n::Int; type::Symbol=:normal) -> Float64

Calculate the sampling variance of a variance estimate.

# Arguments
- `σ²`: Variance estimate
- `n`: Sample size
- `type`: Distribution assumption

# Returns
Sampling variance of σ²

# Mathematical Background
For a normally distributed variable:
    Var(s²) = 2σ⁴ / (n - 1)

Standard error:
    SE(s²) = σ² × √(2 / (n - 1))

# Reference
Xu (2022), Section 4.3
"""
function sampling_variance(σ²::Real, n::Int; type::Symbol=:normal)
    @assert n > 1 "Sample size must be > 1"

    if type == :normal
        return 2 * σ²^2 / (n - 1)
    else
        throw(ArgumentError("Unknown distribution type: $type"))
    end
end

"""
    variance_function(relationship::Symbol) -> NamedTuple

Return variance component formulas for different family designs.

# Arguments
- `relationship`: Type of family relationship

# Returns
Named tuple with formulas and coefficients

# Reference
Xu (2022), Table 4.2
"""
function variance_function(relationship::Symbol)
    formulas = Dict(
        :parent_offspring => (
            cov = "0.5 × σ²_A",
            σ²_A_coef = 0.5,
            σ²_D_coef = 0.0,
            σ²_AA_coef = 0.25,
            description = "Covariance between parent and offspring"
        ),
        :full_sib => (
            cov = "0.5 × σ²_A + 0.25 × σ²_D + σ²_EC",
            σ²_A_coef = 0.5,
            σ²_D_coef = 0.25,
            σ²_AA_coef = 0.25,
            description = "Covariance between full siblings"
        ),
        :half_sib => (
            cov = "0.25 × σ²_A",
            σ²_A_coef = 0.25,
            σ²_D_coef = 0.0,
            σ²_AA_coef = 0.0625,
            description = "Covariance between half siblings (same sire)"
        ),
        :double_first_cousins => (
            cov = "0.25 × σ²_A + 0.0625 × σ²_D",
            σ²_A_coef = 0.25,
            σ²_D_coef = 0.0625,
            σ²_AA_coef = 0.0625,
            description = "Covariance between double first cousins"
        ),
        :first_cousins => (
            cov = "0.125 × σ²_A",
            σ²_A_coef = 0.125,
            σ²_D_coef = 0.0,
            σ²_AA_coef = 0.015625,
            description = "Covariance between first cousins"
        ),
        :grandparent_grandchild => (
            cov = "0.25 × σ²_A",
            σ²_A_coef = 0.25,
            σ²_D_coef = 0.0,
            σ²_AA_coef = 0.0625,
            description = "Covariance between grandparent and grandchild"
        )
    )

    if !haskey(formulas, relationship)
        throw(ArgumentError("Unknown relationship: $relationship"))
    end

    return formulas[relationship]
end

"""
    estimate_variance_components(y::AbstractVector{<:Real},
                                X::AbstractMatrix{<:Real},
                                Z::AbstractMatrix{<:Real},
                                A::AbstractMatrix{<:Real};
                                method::Symbol=:reml,
                                maxiter::Int=100,
                                tol::Real=1e-6) -> NamedTuple

Estimate variance components using specified method.

# Arguments
- `y`: Phenotypic values
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Relationship/covariance structure matrix
- `method`: Estimation method (:reml, :ml, :em)
- `maxiter`: Maximum iterations
- `tol`: Convergence tolerance

# Returns
Named tuple with variance component estimates

# Reference
Xu (2022), Chapter 5: Variance Component Estimation
"""
function estimate_variance_components(y::AbstractVector{<:Real},
                                      X::AbstractMatrix{<:Real},
                                      Z::AbstractMatrix{<:Real},
                                      A::AbstractMatrix{<:Real};
                                      method::Symbol=:reml,
                                      maxiter::Int=100,
                                      tol::Real=1e-6)
    n = length(y)
    q = size(Z, 2)
    p = size(X, 2)

    # Initialize
    σ²_e = var(y) * 0.5
    σ²_a = var(y) * 0.5

    if method == :em
        # EM algorithm
        for iter in 1:maxiter
            λ = σ²_e / σ²_a

            # Compute coefficient matrix
            ZAZ = Z * A * Z'
            V = ZAZ * σ²_a + σ²_e * I(n)
            V_inv = inv(V)

            # Fixed effects
            XtVX = X' * V_inv * X
            β = XtVX \ (X' * V_inv * y)

            # Random effects
            u = σ²_a * A * Z' * V_inv * (y - X * β)

            # Residuals
            e = y - X * β - Z * u

            # Update variance components (EM)
            σ²_a_new = (u' * inv(A) * u + σ²_a * tr(I(q) - σ²_a * inv(A) * Z' * V_inv * Z * A)) / q
            σ²_e_new = (e' * e + σ²_e * (n - p - tr(σ²_e * V_inv))) / (n - p)

            σ²_a_new = max(1e-10, σ²_a_new[1])
            σ²_e_new = max(1e-10, σ²_e_new[1])

            # Check convergence
            if abs(σ²_a_new - σ²_a) / σ²_a < tol && abs(σ²_e_new - σ²_e) / σ²_e < tol
                σ²_a = σ²_a_new
                σ²_e = σ²_e_new
                break
            end

            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
        end

    elseif method == :reml
        result = heritability_reml(y, Z, A, X=X, maxiter=maxiter, tol=tol)
        return result

    else
        throw(ArgumentError("Unknown method: $method"))
    end

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        σ²_p = σ²_a + σ²_e,
        h² = h²,
        λ = σ²_e / σ²_a,
        method = method
    )
end

"""
    likelihood_ratio_test_variance(model_full::NamedTuple,
                                   model_reduced::NamedTuple) -> NamedTuple

Test significance of variance component using likelihood ratio test.

# Arguments
- `model_full`: Full model results (with component)
- `model_reduced`: Reduced model (without component)

# Returns
Named tuple with LRT statistic and p-value

# Mathematical Background
LRT = 2 × (log L_full - log L_reduced)

Under H₀, LRT follows a mixture of χ² distributions:
    0.5 × χ²(0) + 0.5 × χ²(1)

for testing σ² = 0 (on boundary).

# Reference
Xu (2022), Section 5.4
"""
function likelihood_ratio_test_variance(model_full::NamedTuple,
                                        model_reduced::NamedTuple)
    # Check for likelihood values
    if !haskey(model_full, :loglik) || !haskey(model_reduced, :loglik)
        @warn "Models don't contain log-likelihood values"
        return (LRT=NaN, p_value=NaN)
    end

    LRT = 2 * (model_full.loglik - model_reduced.loglik)

    # P-value from mixture distribution (50% point mass at 0, 50% χ²(1))
    # P = 0.5 × P(χ²(0) > LRT) + 0.5 × P(χ²(1) > LRT)
    # = 0.5 × I(LRT ≤ 0) + 0.5 × (1 - F_χ²(1)(LRT))
    if LRT ≤ 0
        p_value = 1.0
    else
        p_value = 0.5 * (1 - cdf(Chisq(1), LRT))
    end

    return (
        LRT = LRT,
        p_value = p_value,
        significant = p_value < 0.05
    )
end
