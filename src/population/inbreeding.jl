# ============================================================================
# Inbreeding Coefficients and Related Measures
# From Xu (2022) Quantitative Genetics, Chapter 2-3
#
# Inbreeding occurs when related individuals mate, increasing homozygosity
# in offspring. This module provides functions to calculate inbreeding
# coefficients from pedigree data and assess inbreeding effects.
#
# Key concepts:
# - Inbreeding coefficient (F): Probability of identity by descent
# - Coancestry: Relationship between individuals
# - Inbreeding depression: Fitness reduction due to inbreeding
# ============================================================================

"""
    inbreeding_coefficient(pedigree::DataFrame) -> Vector{Float64}

Calculate inbreeding coefficients for all individuals in a pedigree.

# Arguments
- `pedigree`: DataFrame with columns [:id, :sire, :dam]
  - Missing parents should be coded as 0, missing, or nothing

# Returns
Vector of inbreeding coefficients for each individual

# Mathematical Background
The inbreeding coefficient F_i is the probability that the two alleles
at any locus in individual i are identical by descent (IBD).

For individual i with sire s and dam d:
    F_i = 0.5 × (1 + F_A) × a_sd

where a_sd is the additive relationship between s and d, and F_A is
the inbreeding of their common ancestor A.

Using the tabular method (Henderson's algorithm):
    F_i = 0.5 × a_sd = 0.5 × a_s,d

# Reference
Xu (2022), Section 2.4: Inbreeding and Relationship
Henderson (1976): A Simple Method for Computing the Inverse of a
Numerator Relationship Matrix Used in Prediction of Breeding Values

# Examples
```julia
ped = DataFrame(
    id = [1, 2, 3, 4, 5],
    sire = [0, 0, 1, 1, 3],
    dam = [0, 0, 2, 2, 4]
)
F = inbreeding_coefficient(ped)
```
"""
function inbreeding_coefficient(pedigree::DataFrame)
    # Validate pedigree structure
    required_cols = [:id, :sire, :dam]
    for col in required_cols
        if !(col in propertynames(pedigree))
            throw(ArgumentError("Pedigree must contain column: $col"))
        end
    end

    n = nrow(pedigree)
    F = zeros(n)

    # Create ID to index mapping
    id_to_idx = Dict{Any, Int}()
    for i in 1:n
        id_to_idx[pedigree.id[i]] = i
    end

    # Process each individual in order (assumes sorted pedigree)
    for i in 1:n
        sire = pedigree.sire[i]
        dam = pedigree.dam[i]

        # Check if parents are known
        sire_known = !ismissing(sire) && sire != 0 && sire !== nothing
        dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

        if !sire_known || !dam_known
            # Unknown parent(s): F = 0 (assuming unrelated base population)
            F[i] = 0.0
        else
            # Get parent indices
            sire_idx = get(id_to_idx, sire, 0)
            dam_idx = get(id_to_idx, dam, 0)

            if sire_idx == 0 || dam_idx == 0
                F[i] = 0.0
            else
                # F_i = 0.5 × (relationship between parents)
                # This requires computing the full relationship matrix
                # Use the recursive formula:
                # a_sd = 0.5 × (a_s,d's_sire + a_s,d's_dam) if d has parents
                # For efficiency, compute relationship coefficient directly
                a_sd = relationship_coefficient(sire_idx, dam_idx, pedigree, F, id_to_idx)
                F[i] = 0.5 * a_sd
            end
        end
    end

    return F
end

"""
    relationship_coefficient(i::Int, j::Int, pedigree::DataFrame,
                            F::Vector{Float64}, id_map::Dict) -> Float64

Compute additive genetic relationship coefficient between two individuals.

# Arguments
- `i`, `j`: Indices of the two individuals
- `pedigree`: Pedigree DataFrame
- `F`: Vector of inbreeding coefficients (may be partial)
- `id_map`: Mapping from ID to index

# Returns
Additive relationship coefficient a_ij

# Mathematical Background
The relationship coefficient a_ij = 2 × Θ_ij where Θ_ij is coancestry.

Recursive formula:
- a_ii = 1 + F_i (self-relationship)
- a_ij = 0.5 × (a_i,j's_sire + a_i,j's_dam) if j is younger

# Reference
Xu (2022), Section 2.4
"""
function relationship_coefficient(i::Int, j::Int, pedigree::DataFrame,
                                   F::Vector{Float64}, id_map::Dict)
    # Base case: same individual
    if i == j
        return 1.0 + F[i]
    end

    # Ensure i < j (process in pedigree order)
    if i > j
        i, j = j, i
    end

    # Get parents of j
    sire = pedigree.sire[j]
    dam = pedigree.dam[j]

    sire_known = !ismissing(sire) && sire != 0 && sire !== nothing
    dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

    if !sire_known && !dam_known
        # j is a founder with unknown parents
        return 0.0
    end

    a_ij = 0.0

    if sire_known
        sire_idx = get(id_map, sire, 0)
        if sire_idx > 0
            a_ij += 0.5 * relationship_coefficient(i, sire_idx, pedigree, F, id_map)
        end
    end

    if dam_known
        dam_idx = get(id_map, dam, 0)
        if dam_idx > 0
            a_ij += 0.5 * relationship_coefficient(i, dam_idx, pedigree, F, id_map)
        end
    end

    return a_ij
end

"""
    coancestry_coefficient(i::Int, j::Int, pedigree::DataFrame) -> Float64

Calculate the coancestry (kinship) coefficient between two individuals.

# Arguments
- `i`, `j`: IDs of the two individuals
- `pedigree`: Pedigree DataFrame with columns [:id, :sire, :dam]

# Returns
Coancestry coefficient Θ_ij

# Mathematical Background
Coancestry (Θ) is the probability that randomly drawn alleles from
two individuals are IBD:

    Θ_ij = a_ij / 2 = (relationship coefficient) / 2

Key relationships:
- Θ_ii = (1 + F_i) / 2  (self-coancestry)
- Θ_parent-offspring = (1 + F_parent) / 4
- Θ_full-sibs = (1 + F_A) / 4  where A is a common ancestor

# Reference
Xu (2022), Section 2.4
"""
function coancestry_coefficient(id_i::Any, id_j::Any, pedigree::DataFrame)
    # Create ID mapping
    id_to_idx = Dict{Any, Int}()
    for k in 1:nrow(pedigree)
        id_to_idx[pedigree.id[k]] = k
    end

    i = get(id_to_idx, id_i, 0)
    j = get(id_to_idx, id_j, 0)

    if i == 0 || j == 0
        throw(ArgumentError("Individual ID not found in pedigree"))
    end

    # Calculate inbreeding coefficients
    F = inbreeding_coefficient(pedigree)

    # Get relationship coefficient
    a_ij = relationship_coefficient(i, j, pedigree, F, id_to_idx)

    # Coancestry = relationship / 2
    return a_ij / 2
end

"""
    inbreeding_from_pedigree(sire_path::Vector{Int}, dam_path::Vector{Int}) -> Float64

Calculate inbreeding coefficient from paths through ancestors.

# Arguments
- `sire_path`: Path from offspring to common ancestor through sire
- `dam_path`: Path from offspring to common ancestor through dam

# Returns
Contribution to inbreeding coefficient from this path

# Mathematical Background
For a path through common ancestor A:
    ΔF = (1/2)^(n₁ + n₂ + 1) × (1 + F_A)

where n₁ and n₂ are the number of generations from offspring to A
through sire and dam respectively.

Total F is the sum over all paths:
    F = Σ_A (1/2)^(n₁ + n₂ + 1) × (1 + F_A)

# Reference
Xu (2022), Section 2.4
"""
function inbreeding_from_pedigree(sire_path::Vector{Int}, dam_path::Vector{Int};
                                   F_ancestor::Real=0.0)
    n₁ = length(sire_path) - 1  # Generations through sire
    n₂ = length(dam_path) - 1   # Generations through dam

    # Contribution from this path
    return (0.5)^(n₁ + n₂ + 1) * (1 + F_ancestor)
end

"""
    inbreeding_depression(trait_inbred::AbstractVector,
                         trait_outbred::AbstractVector) -> NamedTuple

Calculate inbreeding depression from comparison of inbred and outbred groups.

# Arguments
- `trait_inbred`: Trait values for inbred individuals
- `trait_outbred`: Trait values for outbred individuals

# Returns
Named tuple with inbreeding depression statistics

# Mathematical Background
Inbreeding depression (ID) occurs when inbreeding reduces the mean
phenotypic value:

    ID = μ_outbred - μ_inbred

Proportional depression:
    ID% = (μ_outbred - μ_inbred) / μ_outbred × 100

The genetic basis involves:
1. Directional dominance (unfavorable alleles are recessive)
2. Overdominance (heterozygotes are superior)

# Reference
Xu (2022), Section 2.5: Inbreeding Depression
"""
function inbreeding_depression(trait_inbred::AbstractVector,
                               trait_outbred::AbstractVector)
    μ_inbred = mean(trait_inbred)
    μ_outbred = mean(trait_outbred)

    σ_inbred = std(trait_inbred)
    σ_outbred = std(trait_outbred)

    # Inbreeding depression
    ID = μ_outbred - μ_inbred

    # Proportional depression
    ID_percent = μ_outbred != 0 ? (ID / abs(μ_outbred)) * 100 : NaN

    # Statistical test (t-test)
    n_inbred = length(trait_inbred)
    n_outbred = length(trait_outbred)

    se_diff = sqrt(σ_inbred^2/n_inbred + σ_outbred^2/n_outbred)
    t_stat = se_diff > 0 ? ID / se_diff : 0.0
    df = n_inbred + n_outbred - 2
    p_value = df > 0 ? 2 * (1 - cdf(TDist(df), abs(t_stat))) : NaN

    return (
        mean_inbred = μ_inbred,
        mean_outbred = μ_outbred,
        depression = ID,
        depression_percent = ID_percent,
        t_statistic = t_stat,
        p_value = p_value,
        significant = p_value < 0.05
    )
end

"""
    inbreeding_depression_regression(trait::AbstractVector,
                                     F::AbstractVector) -> NamedTuple

Estimate inbreeding depression using regression on inbreeding coefficient.

# Arguments
- `trait`: Vector of trait values
- `F`: Vector of inbreeding coefficients

# Returns
Named tuple with regression results

# Mathematical Background
Linear regression model:
    y = μ + b×F + ε

where b is the inbreeding depression coefficient, representing the
change in trait value per unit increase in inbreeding.

For fitness traits, b is typically negative (inbreeding reduces fitness).

# Reference
Xu (2022), Section 2.5
"""
function inbreeding_depression_regression(trait::AbstractVector,
                                          F::AbstractVector)
    @assert length(trait) == length(F) "trait and F must have same length"

    n = length(trait)

    # Linear regression: y = a + b*F
    F_mean = mean(F)
    y_mean = mean(trait)

    # Regression coefficient b
    numerator = sum((F .- F_mean) .* (trait .- y_mean))
    denominator = sum((F .- F_mean).^2)

    if denominator == 0
        return (
            intercept = y_mean,
            slope = 0.0,
            se_slope = NaN,
            r_squared = 0.0,
            p_value = NaN
        )
    end

    b = numerator / denominator
    a = y_mean - b * F_mean

    # Predicted values and residuals
    y_pred = a .+ b .* F
    residuals = trait .- y_pred
    ss_res = sum(residuals.^2)
    ss_tot = sum((trait .- y_mean).^2)

    # R-squared
    r_squared = ss_tot > 0 ? 1 - ss_res/ss_tot : 0.0

    # Standard error of slope
    mse = ss_res / (n - 2)
    se_b = sqrt(mse / denominator)

    # t-test for slope
    t_stat = se_b > 0 ? b / se_b : 0.0
    p_value = n > 2 ? 2 * (1 - cdf(TDist(n-2), abs(t_stat))) : NaN

    return (
        intercept = a,
        slope = b,
        se_slope = se_b,
        r_squared = r_squared,
        t_statistic = t_stat,
        p_value = p_value,
        n = n,
        depression_interpretation = b < 0 ? "Inbreeding depression detected" :
                                   b > 0 ? "Inbreeding increases trait" :
                                   "No inbreeding effect"
    )
end

"""
    average_inbreeding(pedigree::DataFrame) -> Float64

Calculate the average inbreeding coefficient in a population.

# Reference
Xu (2022), Section 2.4
"""
function average_inbreeding(pedigree::DataFrame)
    F = inbreeding_coefficient(pedigree)
    return mean(F)
end

"""
    rate_of_inbreeding(F_t::Real, F_t_minus_1::Real) -> Float64

Calculate the rate of inbreeding between two generations.

# Mathematical Background
ΔF = (Fₜ - Fₜ₋₁) / (1 - Fₜ₋₁)

This standardized measure allows comparison across populations
with different initial inbreeding levels.

# Reference
Xu (2022), Section 2.4
"""
function rate_of_inbreeding(F_t::Real, F_t_minus_1::Real)
    if F_t_minus_1 >= 1
        return 0.0
    end
    return (F_t - F_t_minus_1) / (1 - F_t_minus_1)
end

"""
    effective_number_of_founders(pedigree::DataFrame) -> Float64

Calculate the effective number of founders in a pedigree.

# Mathematical Background
The effective number of founders accounts for unequal contributions:
    fₑ = 1 / Σᵢ qᵢ²

where qᵢ is the proportional genetic contribution of founder i
to the current population.

# Reference
Lacy (1989), Xu (2022), Section 2.4
"""
function effective_number_of_founders(pedigree::DataFrame)
    n = nrow(pedigree)

    # Identify founders (individuals with unknown parents)
    is_founder = falses(n)
    for i in 1:n
        sire = pedigree.sire[i]
        dam = pedigree.dam[i]

        sire_unknown = ismissing(sire) || sire == 0 || sire === nothing
        dam_unknown = ismissing(dam) || dam == 0 || dam === nothing

        is_founder[i] = sire_unknown && dam_unknown
    end

    n_founders = sum(is_founder)
    if n_founders == 0
        return 0.0
    end

    # Calculate founder contributions
    # Simplified: assume equal contributions from founders
    q = fill(1.0 / n_founders, n_founders)

    # Effective number
    return 1.0 / sum(q.^2)
end
