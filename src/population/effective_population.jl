# ============================================================================
# Effective Population Size
# From Xu (2022) Quantitative Genetics, Chapter 2
#
# Effective population size (Ne) is one of the most important parameters
# in population genetics. It represents the size of an idealized population
# that would experience the same rate of drift, inbreeding, or loss of
# genetic variation as the actual population.
#
# Key applications:
# - Predicting rates of genetic drift
# - Estimating inbreeding accumulation
# - Conservation genetics
# - Managing breeding populations
# ============================================================================

"""
    effective_population_size(census_size::Int;
                             sex_ratio::Real=0.5,
                             variance_offspring::Real=0.0,
                             fluctuation::AbstractVector{Int}=Int[]) -> Float64

Calculate effective population size from census data.

# Arguments
- `census_size`: Census (actual) population size N
- `sex_ratio`: Proportion of males (default 0.5)
- `variance_offspring`: Variance in offspring number (0 = Poisson)
- `fluctuation`: Vector of population sizes over generations (for fluctuating N)

# Returns
Effective population size Ne

# Mathematical Background
The effective population size is affected by:

1. Unequal sex ratio:
    Nₑ = 4NₘNf / (Nₘ + Nf)

2. Variance in reproductive success:
    Nₑ = (4N - 2) / (Vₖ + 2)
    where Vₖ is variance in offspring number

3. Fluctuating population size:
    Nₑ = t / Σᵢ(1/Nᵢ)  (harmonic mean)

# Reference
Xu (2022), Section 2.3: Effective Population Size

# Examples
```julia
# With unequal sex ratio
Ne = effective_population_size(100, sex_ratio=0.2)  # 80% females, 20% males

# With fluctuating size
Ne = effective_population_size(100, fluctuation=[100, 50, 10, 50, 100])
```
"""
function effective_population_size(census_size::Int;
                                   sex_ratio::Real=0.5,
                                   variance_offspring::Real=0.0,
                                   fluctuation::AbstractVector{Int}=Int[])
    @assert census_size > 0 "Census size must be positive"
    @assert 0 < sex_ratio < 1 "Sex ratio must be between 0 and 1"

    if length(fluctuation) > 0
        # Fluctuating population size: use harmonic mean
        return harmonic_mean_Ne(fluctuation)
    end

    # Start with census size
    Ne = Float64(census_size)

    # Adjust for unequal sex ratio
    if sex_ratio != 0.5
        Nm = round(Int, census_size * sex_ratio)  # Number of males
        Nf = census_size - Nm                      # Number of females

        if Nm > 0 && Nf > 0
            Ne = 4 * Nm * Nf / (Nm + Nf)
        else
            Ne = 0.0
        end
    end

    # Adjust for variance in offspring number
    if variance_offspring > 0
        # Vk = 2 corresponds to Poisson (Ne = N)
        # Vk > 2 reduces Ne
        Ne = (4 * Ne - 2) / (variance_offspring + 2)
    end

    return max(Ne, 0.0)
end

"""
    Ne_from_drift(var_p::Real, p₀::Real, t::Int) -> Float64

Estimate effective population size from observed genetic drift.

# Arguments
- `var_p`: Observed variance in allele frequency
- `p₀`: Initial allele frequency
- `t`: Number of generations

# Returns
Estimated effective population size

# Mathematical Background
From the drift variance formula:
    Var(p) = p₀(1-p₀) × [1 - (1 - 1/(2Nₑ))^t]

Solving for Nₑ:
    Nₑ = -t / (2 × ln(1 - Var(p)/(p₀(1-p₀))))

# Reference
Xu (2022), Section 2.3
"""
function Ne_from_drift(var_p::Real, p₀::Real, t::Int)
    @assert var_p > 0 "Variance must be positive"
    @assert 0 < p₀ < 1 "Initial frequency must be between 0 and 1"
    @assert t > 0 "Number of generations must be positive"

    max_var = p₀ * (1 - p₀)

    if var_p >= max_var
        return 1.0  # Minimum possible Ne
    end

    ratio = 1 - var_p / max_var

    if ratio ≤ 0
        return Inf
    end

    return -t / (2 * log(ratio))
end

"""
    Ne_from_inbreeding(F_t::Real, t::Int; F_0::Real=0.0) -> Float64

Estimate effective population size from inbreeding rate.

# Arguments
- `F_t`: Inbreeding coefficient at generation t
- `t`: Number of generations
- `F_0`: Initial inbreeding coefficient (default 0)

# Returns
Estimated effective population size

# Mathematical Background
Inbreeding accumulates according to:
    Fₜ = 1 - (1 - 1/(2Nₑ))^t × (1 - F₀)

Solving for Nₑ:
    Nₑ = -t / (2 × ln((1-Fₜ)/(1-F₀)))

# Reference
Xu (2022), Section 2.3
"""
function Ne_from_inbreeding(F_t::Real, t::Int; F_0::Real=0.0)
    @assert 0 ≤ F_t < 1 "F_t must be between 0 and 1"
    @assert 0 ≤ F_0 < 1 "F_0 must be between 0 and 1"
    @assert t > 0 "Number of generations must be positive"
    @assert F_t > F_0 "F_t must be greater than F_0"

    ratio = (1 - F_t) / (1 - F_0)

    if ratio ≤ 0
        return 1.0
    end

    return -t / (2 * log(ratio))
end

"""
    Ne_from_LD(r²::Real, c::Real; n_sample::Int=0) -> Float64

Estimate effective population size from linkage disequilibrium.

# Arguments
- `r²`: Squared correlation between loci
- `c`: Recombination fraction between loci
- `n_sample`: Sample size (for finite sample correction)

# Returns
Estimated effective population size

# Mathematical Background
At drift-recombination equilibrium:
    E[r²] = 1 / (1 + 4Nₑc)

For finite samples:
    E[r²] = 1 / (1 + 4Nₑc) + 1/n

Solving for Nₑ:
    Nₑ = (1 - r²) / (4c × r²)  # after sample correction

# Reference
Xu (2022), Section 2.3
Sved (1971), Hill (1981)
"""
function Ne_from_LD(r²::Real, c::Real; n_sample::Int=0)
    @assert 0 ≤ r² ≤ 1 "r² must be between 0 and 1"
    @assert 0 < c ≤ 0.5 "Recombination fraction must be between 0 and 0.5"

    # Correct for sample size if provided
    if n_sample > 0
        r²_corrected = r² - 1/n_sample
        r²_corrected = max(r²_corrected, 0.01)  # Avoid division by zero
    else
        r²_corrected = r²
    end

    if r²_corrected ≤ 0
        return Inf
    end

    # Ne = (1/r² - 1) / (4c)
    return (1/r²_corrected - 1) / (4 * c)
end

"""
    harmonic_mean_Ne(population_sizes::AbstractVector{<:Integer}) -> Float64

Calculate effective population size under fluctuating population size.

# Arguments
- `population_sizes`: Vector of population sizes over generations

# Returns
Harmonic mean effective population size

# Mathematical Background
When population size fluctuates, Ne is approximately the harmonic mean:
    Nₑ = t / Σᵢ(1/Nᵢ)

The harmonic mean is dominated by the smallest population sizes,
reflecting that genetic drift during bottlenecks has lasting effects.

# Reference
Xu (2022), Section 2.3

# Examples
```julia
# Population with a bottleneck
sizes = [1000, 1000, 50, 1000, 1000]
Ne = harmonic_mean_Ne(sizes)  # Much less than 1000
```
"""
function harmonic_mean_Ne(population_sizes::AbstractVector{<:Integer})
    @assert length(population_sizes) > 0 "Population sizes vector must not be empty"
    @assert all(x -> x > 0, population_sizes) "All population sizes must be positive"

    t = length(population_sizes)
    sum_reciprocals = sum(1.0 ./ population_sizes)

    return t / sum_reciprocals
end

"""
    variance_effective_size(N::Int, Vk_males::Real, Vk_females::Real;
                           sex_ratio::Real=0.5) -> Float64

Calculate variance effective size from variance in reproductive success.

# Arguments
- `N`: Census population size
- `Vk_males`: Variance in offspring number for males
- `Vk_females`: Variance in offspring number for females
- `sex_ratio`: Proportion of males

# Returns
Variance effective population size

# Mathematical Background
When males and females have different reproductive variances:

    Nₑ = 4NₘNf / (Nₘ(Vk_f + 2) + Nf(Vk_m + 2))

This accounts for the fact that polygamous mating systems typically
have higher male reproductive variance.

# Reference
Xu (2022), Section 2.3
Crow and Denniston (1988)
"""
function variance_effective_size(N::Int, Vk_males::Real, Vk_females::Real;
                                  sex_ratio::Real=0.5)
    @assert N > 0 "Population size must be positive"
    @assert Vk_males ≥ 0 "Variance must be non-negative"
    @assert Vk_females ≥ 0 "Variance must be non-negative"

    Nm = round(Int, N * sex_ratio)
    Nf = N - Nm

    if Nm == 0 || Nf == 0
        return 0.0
    end

    denominator = Nm * (Vk_females + 2) + Nf * (Vk_males + 2)

    if denominator == 0
        return 0.0
    end

    return 4 * Nm * Nf / denominator
end

"""
    inbreeding_effective_size(pedigree::DataFrame) -> Float64

Estimate effective population size from pedigree inbreeding rates.

# Arguments
- `pedigree`: DataFrame with columns [:id, :sire, :dam, :generation]

# Returns
Estimated effective population size

# Mathematical Background
From the rate of inbreeding per generation:
    ΔF = 1 / (2Nₑ)

Therefore:
    Nₑ = 1 / (2ΔF)

# Reference
Xu (2022), Section 2.3
"""
function inbreeding_effective_size(pedigree::DataFrame)
    # Calculate inbreeding coefficients
    F = inbreeding_coefficient(pedigree)

    # Need generation information
    if !(:generation in propertynames(pedigree))
        # Estimate from pedigree depth
        @warn "No generation column; estimating Ne from overall inbreeding"
        mean_F = mean(filter(!isnan, F))
        # Rough estimate assuming number of generations = pedigree depth
        estimated_gens = round(Int, sqrt(nrow(pedigree) / 2))
        if mean_F > 0 && estimated_gens > 0
            return 1 / (2 * (1 - (1 - mean_F)^(1/estimated_gens)))
        end
        return Inf
    end

    # Calculate ΔF between generations
    generations = sort(unique(pedigree.generation))

    if length(generations) < 2
        return Inf
    end

    delta_F_values = Float64[]

    for i in 2:length(generations)
        gen_prev = generations[i-1]
        gen_curr = generations[i]

        F_prev = mean(F[pedigree.generation .== gen_prev])
        F_curr = mean(F[pedigree.generation .== gen_curr])

        ΔF = rate_of_inbreeding(F_curr, F_prev)
        if ΔF > 0
            push!(delta_F_values, ΔF)
        end
    end

    if length(delta_F_values) == 0
        return Inf
    end

    mean_delta_F = mean(delta_F_values)

    if mean_delta_F > 0
        return 1 / (2 * mean_delta_F)
    else
        return Inf
    end
end

"""
    expected_heterozygosity_Ne(H₀::Real, Ne::Int, t::Int) -> Float64

Predict heterozygosity given effective population size.

# Arguments
- `H₀`: Initial heterozygosity
- `Ne`: Effective population size
- `t`: Number of generations

# Returns
Expected heterozygosity after t generations

# Reference
Xu (2022), Section 2.3
"""
function expected_heterozygosity_Ne(H₀::Real, Ne::Int, t::Int)
    return H₀ * (1 - 1/(2*Ne))^t
end

"""
    minimum_viable_Ne(target_H::Real, initial_H::Real, generations::Int) -> Int

Calculate minimum Ne required to maintain genetic diversity.

# Arguments
- `target_H`: Target heterozygosity to maintain (as proportion of initial)
- `initial_H`: Initial heterozygosity (can be 1.0 for relative calculation)
- `generations`: Time horizon in generations

# Returns
Minimum effective population size needed

# Mathematical Background
From: H_t = H_0 × (1 - 1/(2Ne))^t

Solving for Ne:
    Ne = -t / (2 × ln(H_t/H_0))

# Reference
Xu (2022), Section 2.3
Frankham et al. (2010): Conservation genetics
"""
function minimum_viable_Ne(target_H::Real, initial_H::Real, generations::Int)
    @assert 0 < target_H ≤ initial_H "Target H must be positive and ≤ initial H"
    @assert generations > 0 "Generations must be positive"

    ratio = target_H / initial_H

    if ratio >= 1
        return 1  # Any Ne will maintain H if target ≥ initial
    end

    Ne = -generations / (2 * log(ratio))

    return ceil(Int, Ne)
end

"""
    Ne_from_genotype_data(genotypes::AbstractMatrix{<:Integer};
                          method::Symbol=:LD,
                          min_maf::Real=0.05) -> Float64

Estimate effective population size from genotype data.

# Arguments
- `genotypes`: Matrix of genotypes (individuals × markers)
- `method`: Estimation method (:LD, :heterozygosity, :drift)
- `min_maf`: Minimum minor allele frequency for marker inclusion

# Returns
Estimated effective population size

# Reference
Xu (2022), Section 2.3
"""
function Ne_from_genotype_data(genotypes::AbstractMatrix{<:Integer};
                               method::Symbol=:LD,
                               min_maf::Real=0.05)
    n_ind, n_markers = size(genotypes)

    # Filter markers by MAF
    mafs = [minor_allele_frequency(genotypes[:, j]) for j in 1:n_markers]
    valid_markers = findall(maf -> !isnan(maf) && maf >= min_maf, mafs)

    if length(valid_markers) < 2
        @warn "Insufficient markers for Ne estimation"
        return NaN
    end

    if method == :LD
        # Estimate from LD between markers
        r²_values = Float64[]

        # Sample marker pairs (for efficiency)
        n_pairs = min(1000, length(valid_markers) ÷ 2)

        for _ in 1:n_pairs
            i, j = rand(valid_markers, 2)
            if i != j
                r² = marker_LD(genotypes[:, i], genotypes[:, j])
                if !isnan(r²)
                    push!(r²_values, r²)
                end
            end
        end

        if length(r²_values) == 0
            return NaN
        end

        mean_r² = mean(r²_values)

        # Assume average c ≈ 0.01 (adjust based on marker density)
        c = 0.01
        return Ne_from_LD(mean_r², c, n_sample=n_ind)

    elseif method == :heterozygosity
        # Estimate from heterozygosity levels
        H_obs = mean([observed_heterozygosity(genotypes[:, j]) for j in valid_markers])
        H_exp = mean([expected_heterozygosity(genotypes[:, j]) for j in valid_markers])

        F = 1 - H_obs / H_exp

        # Rough estimate assuming equilibrium
        if F > 0
            return 1 / (2 * F)
        else
            return Inf
        end

    else
        throw(ArgumentError("Unknown method: $method"))
    end
end

"""
    marker_LD(geno1::AbstractVector{<:Integer},
              geno2::AbstractVector{<:Integer}) -> Float64

Calculate linkage disequilibrium (r²) between two markers.

# Arguments
- `geno1`, `geno2`: Genotype vectors for two markers

# Returns
Squared correlation (r²) between markers
"""
function marker_LD(geno1::AbstractVector{<:Integer},
                   geno2::AbstractVector{<:Integer})
    valid = (geno1 .>= 0) .& (geno2 .>= 0)
    g1 = geno1[valid]
    g2 = geno2[valid]

    if length(g1) < 5
        return NaN
    end

    # Correlation between genotypes
    r = cor(Float64.(g1), Float64.(g2))

    return isnan(r) ? NaN : r^2
end
