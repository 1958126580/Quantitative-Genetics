# ============================================================================
# Covariance Functions for Relatives
# From Xu (2022) Quantitative Genetics, Chapter 4-6
#
# This module provides functions to calculate expected covariances between
# relatives based on their genetic relationship. These form the theoretical
# foundation for variance component estimation and relationship matrices.
# ============================================================================

"""
    covariance_between_relatives(r::Real, σ²_A::Real;
                                 Δ::Real=0.0, σ²_D::Real=0.0) -> Float64

Calculate expected covariance between relatives.

# Arguments
- `r`: Coefficient of relationship (proportion of shared genes)
- `σ²_A`: Additive genetic variance
- `Δ`: Coefficient of fraternity (probability of both alleles IBD)
- `σ²_D`: Dominance variance

# Returns
Expected covariance between relatives

# Mathematical Background
General formula for covariance between relatives:
    Cov(X, Y) = r × σ²_A + Δ × σ²_D

where:
- r = 2θ is twice the coefficient of coancestry
- Δ is the coefficient of fraternity (prob. of sharing both alleles IBD)

Common relationships:
| Relationship        |  r   |  Δ   |
|---------------------|------|------|
| Identical twins     | 1.0  | 1.0  |
| Full sibs           | 0.5  | 0.25 |
| Half sibs           | 0.25 | 0.0  |
| Parent-offspring    | 0.5  | 0.0  |
| Grandparent-offspring| 0.25| 0.0  |
| First cousins       | 0.125| 0.0  |

# Reference
Xu (2022), Section 4.4: Covariance Between Relatives
Falconer & Mackay (1996), Chapter 9

# Examples
```julia
# Full sibs: Cov = 0.5 × σ²_A + 0.25 × σ²_D
cov = covariance_between_relatives(0.5, 100.0, Δ=0.25, σ²_D=20.0)
```
"""
function covariance_between_relatives(r::Real, σ²_A::Real;
                                      Δ::Real=0.0, σ²_D::Real=0.0)
    @assert 0 ≤ r ≤ 1 "Coefficient of relationship must be between 0 and 1"
    @assert 0 ≤ Δ ≤ 1 "Coefficient of fraternity must be between 0 and 1"
    @assert σ²_A ≥ 0 && σ²_D ≥ 0 "Variances must be non-negative"

    return r * σ²_A + Δ * σ²_D
end

"""
    relationship_covariance(relationship::Symbol,
                           σ²_A::Real;
                           σ²_D::Real=0.0,
                           σ²_AA::Real=0.0,
                           σ²_EC::Real=0.0) -> Float64

Calculate covariance for named relationship types.

# Arguments
- `relationship`: Type of relationship (see list below)
- `σ²_A`: Additive genetic variance
- `σ²_D`: Dominance variance
- `σ²_AA`: Additive × additive epistatic variance
- `σ²_EC`: Common environmental variance

# Supported relationships:
- `:identical_twins` or `:MZ_twins`
- `:full_sibs`
- `:half_sibs`
- `:parent_offspring`
- `:midparent_offspring`
- `:grandparent_grandoffspring`
- `:first_cousins`
- `:double_first_cousins`
- `:uncle_nephew` or `:aunt_niece`

# Returns
Expected covariance

# Reference
Xu (2022), Table 4.1
"""
function relationship_covariance(relationship::Symbol,
                                 σ²_A::Real;
                                 σ²_D::Real=0.0,
                                 σ²_AA::Real=0.0,
                                 σ²_EC::Real=0.0)
    # Define coefficients for each relationship
    # (r, Δ, r_AA, common_env)
    coefficients = Dict(
        :identical_twins => (r=1.0, Δ=1.0, r_AA=1.0, ec=true),
        :MZ_twins => (r=1.0, Δ=1.0, r_AA=1.0, ec=true),
        :full_sibs => (r=0.5, Δ=0.25, r_AA=0.25, ec=true),
        :half_sibs => (r=0.25, Δ=0.0, r_AA=0.0625, ec=false),
        :parent_offspring => (r=0.5, Δ=0.0, r_AA=0.25, ec=false),
        :midparent_offspring => (r=0.5, Δ=0.0, r_AA=0.25, ec=false),
        :grandparent_grandoffspring => (r=0.25, Δ=0.0, r_AA=0.0625, ec=false),
        :first_cousins => (r=0.125, Δ=0.0, r_AA=0.015625, ec=false),
        :double_first_cousins => (r=0.25, Δ=0.0625, r_AA=0.0625, ec=false),
        :uncle_nephew => (r=0.25, Δ=0.0, r_AA=0.0625, ec=false),
        :aunt_niece => (r=0.25, Δ=0.0, r_AA=0.0625, ec=false)
    )

    if !haskey(coefficients, relationship)
        throw(ArgumentError("Unknown relationship: $relationship. Valid options: $(keys(coefficients))"))
    end

    c = coefficients[relationship]

    cov = c.r * σ²_A + c.Δ * σ²_D + c.r_AA * σ²_AA
    if c.ec
        cov += σ²_EC
    end

    return cov
end

"""
    genetic_covariance_matrix(pedigree::DataFrame, σ²_A::Real;
                              σ²_D::Real=0.0) -> Matrix{Float64}

Construct genetic covariance matrix from pedigree.

# Arguments
- `pedigree`: Pedigree DataFrame with [:id, :sire, :dam]
- `σ²_A`: Additive genetic variance
- `σ²_D`: Dominance variance (optional)

# Returns
Genetic covariance matrix G = σ²_A × A + σ²_D × D

where A is the numerator relationship matrix and D is the
dominance relationship matrix.

# Mathematical Background
The genetic covariance matrix for individuals in a pedigree is:
    G_ij = a_ij × σ²_A + d_ij × σ²_D

where:
- a_ij is the additive relationship coefficient (from A matrix)
- d_ij is the dominance relationship coefficient (from D matrix)

# Reference
Xu (2022), Section 4.4
"""
function genetic_covariance_matrix(pedigree::DataFrame, σ²_A::Real;
                                   σ²_D::Real=0.0)
    # Build numerator relationship matrix
    A = numerator_relationship_matrix(pedigree)
    n = size(A, 1)

    G = σ²_A * A

    if σ²_D > 0
        # Build dominance relationship matrix
        D = dominance_relationship_matrix(pedigree)
        G += σ²_D * D
    end

    return G
end

"""
    expected_covariance_matrix(relationship_matrix::AbstractMatrix{<:Real},
                              σ²_A::Real;
                              dominance_matrix::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                              σ²_D::Real=0.0) -> Matrix{Float64}

Construct expected covariance matrix from relationship matrices.

# Arguments
- `relationship_matrix`: Additive relationship matrix A
- `σ²_A`: Additive genetic variance
- `dominance_matrix`: Dominance relationship matrix D (optional)
- `σ²_D`: Dominance variance

# Returns
Genetic covariance matrix

# Reference
Xu (2022), Section 4.4
"""
function expected_covariance_matrix(relationship_matrix::AbstractMatrix{<:Real},
                                    σ²_A::Real;
                                    dominance_matrix::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                                    σ²_D::Real=0.0)
    G = σ²_A * relationship_matrix

    if size(dominance_matrix, 1) > 0 && σ²_D > 0
        G += σ²_D * dominance_matrix
    end

    return G
end

"""
    coefficient_of_relationship(pedigree::DataFrame,
                               id1::Any, id2::Any) -> Float64

Calculate coefficient of relationship between two individuals.

# Arguments
- `pedigree`: Pedigree DataFrame
- `id1`, `id2`: Individual identifiers

# Returns
Coefficient of relationship r = 2θ

# Mathematical Background
The coefficient of relationship is twice the coefficient of coancestry:
    r = 2θ

It represents the expected proportion of genes shared IBD between
two individuals.

# Reference
Xu (2022), Section 4.4
"""
function coefficient_of_relationship(pedigree::DataFrame,
                                     id1::Any, id2::Any)
    # Build full relationship matrix
    A = numerator_relationship_matrix(pedigree)

    # Find indices
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))

    idx1 = get(id_to_idx, id1, 0)
    idx2 = get(id_to_idx, id2, 0)

    if idx1 == 0 || idx2 == 0
        throw(ArgumentError("Individual ID not found in pedigree"))
    end

    return A[idx1, idx2]
end

"""
    coefficient_of_coancestry(pedigree::DataFrame,
                             id1::Any, id2::Any) -> Float64

Calculate coefficient of coancestry between two individuals.

# Arguments
- `pedigree`: Pedigree DataFrame
- `id1`, `id2`: Individual identifiers

# Returns
Coefficient of coancestry θ

# Mathematical Background
The coefficient of coancestry (kinship coefficient) θ is the probability
that an allele drawn randomly from id1 is IBD to a random allele from id2:
    θ = a_ij / 2

where a_ij is the additive relationship coefficient.

# Reference
Xu (2022), Section 4.4
"""
function coefficient_of_coancestry(pedigree::DataFrame,
                                   id1::Any, id2::Any)
    r = coefficient_of_relationship(pedigree, id1, id2)
    return r / 2
end

"""
    expected_regression_coefficient(relationship::Symbol) -> Float64

Return expected regression coefficient for different relative pairs.

# Arguments
- `relationship`: Type of relationship

# Returns
Expected regression coefficient b

# Mathematical Background
The regression of offspring (Y) on relative (X):
    b_YX = Cov(X, Y) / Var(X) = c × σ²_A / σ²_P = c × h²

where c depends on the relationship.

# Reference
Xu (2022), Section 4.2
"""
function expected_regression_coefficient(relationship::Symbol)
    coefficients = Dict(
        :parent_offspring => 0.5,    # b = 0.5 × h²
        :midparent_offspring => 1.0, # b = h²
        :full_sibs => 0.5,           # b = 0.5 × h²
        :half_sibs => 0.25,          # b = 0.25 × h²
        :grandparent_grandoffspring => 0.25  # b = 0.25 × h²
    )

    if !haskey(coefficients, relationship)
        throw(ArgumentError("Unknown relationship: $relationship"))
    end

    return coefficients[relationship]
end

"""
    phenotypic_covariance(r::Real, σ²_A::Real, σ²_P::Real;
                         Δ::Real=0.0, σ²_D::Real=0.0,
                         σ²_EC::Real=0.0) -> Float64

Calculate expected phenotypic covariance between relatives.

# Arguments
- `r`: Coefficient of relationship
- `σ²_A`: Additive genetic variance
- `σ²_P`: Phenotypic variance (for reference)
- `Δ`: Coefficient of fraternity
- `σ²_D`: Dominance variance
- `σ²_EC`: Common environmental variance

# Returns
Expected phenotypic covariance

# Reference
Xu (2022), Section 4.4
"""
function phenotypic_covariance(r::Real, σ²_A::Real, σ²_P::Real;
                                Δ::Real=0.0, σ²_D::Real=0.0,
                                σ²_EC::Real=0.0)
    genetic_cov = covariance_between_relatives(r, σ²_A, Δ=Δ, σ²_D=σ²_D)
    return genetic_cov + σ²_EC
end

"""
    correlation_between_relatives(relationship::Symbol, h²::Real;
                                 d²::Real=0.0, c²::Real=0.0) -> Float64

Calculate expected correlation between relatives.

# Arguments
- `relationship`: Type of relationship
- `h²`: Narrow-sense heritability
- `d²`: Dominance ratio (σ²_D / σ²_P)
- `c²`: Common environment ratio (σ²_EC / σ²_P)

# Returns
Expected phenotypic correlation

# Mathematical Background
For relatives sharing r of their genes and Δ for dominance:
    ρ = r × h² + Δ × d² + common_env × c²

# Reference
Xu (2022), Section 4.4
"""
function correlation_between_relatives(relationship::Symbol, h²::Real;
                                       d²::Real=0.0, c²::Real=0.0)
    # Get coefficients
    coefficients = Dict(
        :identical_twins => (r=1.0, Δ=1.0, ec=true),
        :full_sibs => (r=0.5, Δ=0.25, ec=true),
        :half_sibs => (r=0.25, Δ=0.0, ec=false),
        :parent_offspring => (r=0.5, Δ=0.0, ec=false)
    )

    if !haskey(coefficients, relationship)
        throw(ArgumentError("Unknown relationship: $relationship"))
    end

    c = coefficients[relationship]

    ρ = c.r * h² + c.Δ * d²
    if c.ec
        ρ += c²
    end

    return ρ
end

"""
    expected_correlation_table(h²::Real; d²::Real=0.0, c²::Real=0.0) -> DataFrame

Generate table of expected correlations for common relationships.

# Arguments
- `h²`: Heritability
- `d²`: Dominance ratio
- `c²`: Common environment ratio

# Returns
DataFrame with expected correlations

# Reference
Xu (2022), Table 4.1
"""
function expected_correlation_table(h²::Real; d²::Real=0.0, c²::Real=0.0)
    relationships = [
        :identical_twins,
        :full_sibs,
        :half_sibs,
        :parent_offspring,
        :grandparent_grandoffspring,
        :first_cousins
    ]

    correlations = Float64[]
    for rel in relationships
        try
            push!(correlations, correlation_between_relatives(rel, h², d²=d², c²=c²))
        catch
            push!(correlations, NaN)
        end
    end

    return DataFrame(
        relationship = string.(relationships),
        expected_correlation = correlations
    )
end

"""
    dominance_relationship_matrix(pedigree::DataFrame) -> Matrix{Float64}

Construct the dominance relationship matrix D.

# Arguments
- `pedigree`: Pedigree DataFrame with [:id, :sire, :dam]

# Returns
Dominance relationship matrix D

# Mathematical Background
The dominance relationship coefficient d_ij is the probability that
both alleles at a locus in individual i are IBD to both alleles in
individual j:
    d_ij = probability of complete allelic identity

For full sibs: d_ij = 0.25
For parent-offspring: d_ij = 0
For identical twins: d_ij = 1

# Reference
Xu (2022), Section 4.4
Henderson (1985)
"""
function dominance_relationship_matrix(pedigree::DataFrame)
    n = nrow(pedigree)
    D = zeros(n, n)

    # Create ID to index mapping
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n)

    for i in 1:n
        # Self: d_ii = 1
        D[i, i] = 1.0

        sire_i = pedigree.sire[i]
        dam_i = pedigree.dam[i]

        sire_i_known = !ismissing(sire_i) && sire_i != 0 && sire_i !== nothing
        dam_i_known = !ismissing(dam_i) && dam_i != 0 && dam_i !== nothing

        for j in (i+1):n
            sire_j = pedigree.sire[j]
            dam_j = pedigree.dam[j]

            sire_j_known = !ismissing(sire_j) && sire_j != 0 && sire_j !== nothing
            dam_j_known = !ismissing(dam_j) && dam_j != 0 && dam_j !== nothing

            if sire_i_known && dam_i_known && sire_j_known && dam_j_known
                # Check if full sibs (same parents)
                if sire_i == sire_j && dam_i == dam_j
                    # Full sibs: d_ij = 0.25 (for non-inbred parents)
                    D[i, j] = 0.25
                    D[j, i] = 0.25
                end
            end
        end
    end

    return D
end
