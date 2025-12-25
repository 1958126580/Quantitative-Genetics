# ============================================================================
# Hardy-Weinberg Equilibrium
# From Xu (2022) Quantitative Genetics, Chapter 1-2
#
# The Hardy-Weinberg principle states that allele and genotype frequencies
# in a population will remain constant from generation to generation in the
# absence of other evolutionary influences. This module provides functions
# to test for HW equilibrium and calculate expected frequencies.
#
# Key conditions for HW equilibrium:
# 1. Random mating
# 2. No selection
# 3. No mutation
# 4. No migration
# 5. Large (infinite) population size
# ============================================================================

"""
    hardy_weinberg_frequencies(p::Real) -> NamedTuple

Calculate expected genotype frequencies under Hardy-Weinberg equilibrium.

# Arguments
- `p`: Frequency of allele A (reference allele)

# Returns
Named tuple containing expected frequencies:
- `f_AA`: Expected frequency of AA = p²
- `f_Aa`: Expected frequency of Aa = 2pq
- `f_aa`: Expected frequency of aa = q²

# Mathematical Background
Under Hardy-Weinberg equilibrium, if p is the frequency of allele A
and q = 1-p is the frequency of allele a, then the expected genotype
frequencies after one generation of random mating are:

    P(AA) = p²
    P(Aa) = 2pq
    P(aa) = q²

These frequencies satisfy: p² + 2pq + q² = (p + q)² = 1

# Reference
Xu (2022), Section 1.3: Hardy-Weinberg Equilibrium

# Examples
```julia
hw = hardy_weinberg_frequencies(0.6)
# hw.f_AA = 0.36, hw.f_Aa = 0.48, hw.f_aa = 0.16
```
"""
function hardy_weinberg_frequencies(p::Real)
    @assert 0 ≤ p ≤ 1 "Allele frequency p must be between 0 and 1"

    q = 1.0 - p
    return (f_AA = p^2, f_Aa = 2*p*q, f_aa = q^2)
end

"""
    hardy_weinberg_test(genotypes::AbstractVector{<:Integer};
                        method::Symbol=:chisq) -> NamedTuple

Test for deviation from Hardy-Weinberg equilibrium.

# Arguments
- `genotypes`: Vector of genotype codes (0=AA, 1=Aa, 2=aa)
- `method`: Test method
  - `:chisq` (default): Chi-square test
  - `:exact`: Exact test (recommended for small samples)
  - `:likelihood`: Likelihood ratio test

# Returns
Named tuple containing:
- `statistic`: Test statistic value
- `pvalue`: P-value for the test
- `df`: Degrees of freedom (for chi-square test)
- `observed`: Observed genotype counts
- `expected`: Expected genotype counts under HW
- `significant`: Whether deviation is significant at α=0.05

# Mathematical Background
The chi-square test for HW equilibrium:

    χ² = Σ (O_i - E_i)² / E_i

where O_i are observed counts and E_i are expected counts under HW.
For a biallelic locus, df = 1 (3 genotypes - 1 frequency parameter - 1).

# Reference
Xu (2022), Section 1.3

# Examples
```julia
geno = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]
result = hardy_weinberg_test(geno)
```
"""
function hardy_weinberg_test(genotypes::AbstractVector{<:Integer};
                             method::Symbol=:chisq)
    # Get observed genotype frequencies and counts
    obs = genotype_frequencies(genotypes)

    if obs.n < 5
        @warn "Sample size ($(obs.n)) is small; consider using exact test"
    end

    # Calculate allele frequency
    freq = allele_frequency(genotypes)
    p, q = freq.p, freq.q

    # Expected counts under HW equilibrium
    hw = hardy_weinberg_frequencies(p)
    exp_AA = hw.f_AA * obs.n
    exp_Aa = hw.f_Aa * obs.n
    exp_aa = hw.f_aa * obs.n

    observed = collect(obs.counts)
    expected = [exp_AA, exp_Aa, exp_aa]

    if method == :chisq
        return hw_chi_square(observed, expected)
    elseif method == :exact
        return hw_exact_test(observed)
    elseif method == :likelihood
        return hw_likelihood_ratio(observed, expected)
    else
        throw(ArgumentError("Unknown test method: $method"))
    end
end

"""
    hw_chi_square(observed::AbstractVector, expected::AbstractVector) -> NamedTuple

Perform chi-square test for Hardy-Weinberg equilibrium.

# Arguments
- `observed`: Vector of observed genotype counts [n_AA, n_Aa, n_aa]
- `expected`: Vector of expected genotype counts under HW

# Returns
Named tuple with test statistic, p-value, and additional information

# Mathematical Background
χ² = Σᵢ (Oᵢ - Eᵢ)² / Eᵢ

Under H₀ (HW equilibrium), χ² follows a chi-square distribution with
df = 1 (for a biallelic locus).

# Reference
Xu (2022), Section 1.3
"""
function hw_chi_square(observed::AbstractVector, expected::AbstractVector)
    @assert length(observed) == 3 "Expected 3 genotype classes"
    @assert length(expected) == 3 "Expected 3 expected values"

    # Chi-square statistic
    chisq = 0.0
    for i in 1:3
        if expected[i] > 0
            chisq += (observed[i] - expected[i])^2 / expected[i]
        end
    end

    # P-value from chi-square distribution with 1 df
    # (3 genotypes - 1 allele frequency - 1 = 1 df)
    df = 1
    pval = 1.0 - cdf(Chisq(df), chisq)

    return (
        statistic = chisq,
        pvalue = pval,
        df = df,
        observed = observed,
        expected = expected,
        significant = pval < 0.05,
        method = :chisq
    )
end

"""
    hw_exact_test(observed::AbstractVector) -> NamedTuple

Perform exact test for Hardy-Weinberg equilibrium.

# Arguments
- `observed`: Vector of observed genotype counts [n_AA, n_Aa, n_aa]

# Returns
Named tuple with p-value and additional information

# Mathematical Background
The exact test calculates the probability of observing the data or
more extreme data given the allele frequencies, using the exact
multinomial probability:

    P(n_AA, n_Aa, n_aa | n_A, n_a) = n! / (n_AA! n_Aa! n_aa!) ×
                                     (p^n_AA) × (2pq)^n_Aa × (q^n_aa)

The p-value is the sum of probabilities of all configurations
at least as unlikely as the observed.

# Reference
Wigginton et al. (2005) AJHG. Xu (2022), Section 1.3
"""
function hw_exact_test(observed::AbstractVector)
    @assert length(observed) == 3 "Expected 3 genotype classes"

    n_AA, n_Aa, n_aa = observed[1], observed[2], observed[3]
    n = n_AA + n_Aa + n_aa

    if n == 0
        return (statistic=NaN, pvalue=NaN, method=:exact, observed=observed)
    end

    # Total number of alleles
    n_A = 2 * n_AA + n_Aa
    n_a = 2 * n_aa + n_Aa

    # Calculate probability of observed configuration
    function hw_prob(n_het)
        # Given fixed allele counts, calculate probability of n_het heterozygotes
        n_AA_calc = (n_A - n_het) ÷ 2
        n_aa_calc = (n_a - n_het) ÷ 2

        # Check validity
        if n_AA_calc < 0 || n_aa_calc < 0
            return 0.0
        end
        if n_A - n_het < 0 || n_a - n_het < 0
            return 0.0
        end
        if (n_A - n_het) % 2 != 0 || (n_a - n_het) % 2 != 0
            return 0.0
        end

        # Calculate log probability using Stirling approximation for large n
        # log P ∝ log(n!) - log(n_AA!) - log(n_Aa!) - log(n_aa!)
        log_prob = lgamma(n + 1) - lgamma(n_AA_calc + 1) -
                   lgamma(n_het + 1) - lgamma(n_aa_calc + 1) +
                   n_het * log(2)

        return exp(log_prob)
    end

    # Probability of observed data
    p_obs = hw_prob(n_Aa)

    # Sum probabilities of all configurations at least as extreme
    p_value = 0.0
    for n_het in 0:2:min(n_A, n_a)  # n_het must have same parity as n_A and n_a
        if (n_A - n_het) % 2 == 0 && (n_a - n_het) % 2 == 0
            p = hw_prob(n_het)
            if p <= p_obs + 1e-10  # Include observed and more extreme
                p_value += p
            end
        end
    end

    # Normalize
    total_prob = 0.0
    for n_het in 0:2:min(n_A, n_a)
        if (n_A - n_het) % 2 == 0 && (n_a - n_het) % 2 == 0
            total_prob += hw_prob(n_het)
        end
    end

    if total_prob > 0
        p_value /= total_prob
    end

    return (
        statistic = p_obs,
        pvalue = min(1.0, p_value),
        method = :exact,
        observed = observed,
        significant = p_value < 0.05
    )
end

"""
    hw_likelihood_ratio(observed::AbstractVector, expected::AbstractVector) -> NamedTuple

Perform likelihood ratio test for Hardy-Weinberg equilibrium.

# Mathematical Background
G = 2 × Σᵢ Oᵢ × ln(Oᵢ / Eᵢ)

Under H₀, G approximately follows χ² with 1 df.

# Reference
Xu (2022), Section 1.3
"""
function hw_likelihood_ratio(observed::AbstractVector, expected::AbstractVector)
    G = 0.0
    for i in 1:3
        if observed[i] > 0 && expected[i] > 0
            G += 2 * observed[i] * log(observed[i] / expected[i])
        end
    end

    df = 1
    pval = 1.0 - cdf(Chisq(df), G)

    return (
        statistic = G,
        pvalue = pval,
        df = df,
        observed = observed,
        expected = expected,
        significant = pval < 0.05,
        method = :likelihood
    )
end

"""
    deviation_from_hw(genotypes::AbstractVector{<:Integer}) -> NamedTuple

Calculate deviation from Hardy-Weinberg equilibrium.

# Arguments
- `genotypes`: Vector of genotype codes (0=AA, 1=Aa, 2=aa)

# Returns
Named tuple containing:
- `F`: Inbreeding coefficient (fixation index)
- `D`: Deviation parameter (observed - expected heterozygosity)
- `interpretation`: String describing the deviation

# Mathematical Background
The inbreeding coefficient F measures deviation from HW:

    F = 1 - H_obs / H_exp = (H_exp - H_obs) / H_exp

where:
- F > 0: Deficit of heterozygotes (inbreeding)
- F < 0: Excess of heterozygotes (outbreeding/heterosis)
- F = 0: Hardy-Weinberg equilibrium

# Reference
Xu (2022), Section 1.4: Inbreeding and Fixation Index
"""
function deviation_from_hw(genotypes::AbstractVector{<:Integer})
    H_obs = observed_heterozygosity(genotypes)
    H_exp = expected_heterozygosity(genotypes)

    if H_exp == 0
        F = isnan(H_obs) ? NaN : (H_obs == 0 ? 0.0 : -Inf)
    else
        F = 1.0 - H_obs / H_exp
    end

    D = H_obs - H_exp

    # Interpretation
    if abs(F) < 0.05
        interpretation = "Near Hardy-Weinberg equilibrium"
    elseif F > 0
        interpretation = "Deficit of heterozygotes (F=$(round(F, digits=3)))"
    else
        interpretation = "Excess of heterozygotes (F=$(round(F, digits=3)))"
    end

    return (
        F = F,
        D = D,
        H_observed = H_obs,
        H_expected = H_exp,
        interpretation = interpretation
    )
end

"""
    hw_equilibrium_after_generations(p₀::Real, n_gen::Int=1) -> Vector{Float64}

Track genotype frequencies over generations under random mating.

# Arguments
- `p₀`: Initial frequency of allele A
- `n_gen`: Number of generations to simulate

# Returns
Matrix with genotype frequencies over generations

# Mathematical Background
Under random mating, Hardy-Weinberg equilibrium is achieved in a single
generation, regardless of initial genotype frequencies. This function
demonstrates this principle by tracking frequencies over generations.

# Reference
Xu (2022), Section 1.3
"""
function hw_equilibrium_after_generations(p₀::Real, n_gen::Int=1)
    @assert 0 ≤ p₀ ≤ 1 "Initial allele frequency must be between 0 and 1"
    @assert n_gen ≥ 0 "Number of generations must be non-negative"

    # Under random mating, HW equilibrium is reached in one generation
    hw = hardy_weinberg_frequencies(p₀)

    # Return frequencies for each generation (all same after gen 1)
    results = zeros(n_gen + 1, 3)
    results[1, :] = [hw.f_AA, hw.f_Aa, hw.f_aa]  # Start at equilibrium

    for gen in 2:(n_gen + 1)
        results[gen, :] = [hw.f_AA, hw.f_Aa, hw.f_aa]
    end

    return results
end

"""
    multiallelic_hw_test(genotype_counts::AbstractMatrix{<:Integer}) -> NamedTuple

Test Hardy-Weinberg equilibrium for a multiallelic locus.

# Arguments
- `genotype_counts`: Matrix of genotype counts (k×k for k alleles)
  - Diagonal elements are homozygote counts
  - Off-diagonal elements are heterozygote counts

# Returns
Named tuple with chi-square statistic and p-value

# Mathematical Background
For a locus with k alleles with frequencies p₁, p₂, ..., pₖ:
- Expected homozygote frequency: pᵢ²
- Expected heterozygote frequency: 2pᵢpⱼ

The degrees of freedom for the test is: k(k-1)/2

# Reference
Xu (2022), Section 1.3
"""
function multiallelic_hw_test(genotype_counts::AbstractMatrix{<:Integer})
    k = size(genotype_counts, 1)
    @assert size(genotype_counts, 2) == k "Genotype count matrix must be square"

    # Make symmetric (in case only upper/lower triangle provided)
    counts = genotype_counts + genotype_counts' - Diagonal(diag(genotype_counts))

    # Total sample size
    n = sum(counts) ÷ 2 + sum(diag(counts)) ÷ 2  # Account for symmetry

    # Calculate allele frequencies
    allele_counts = zeros(k)
    for i in 1:k
        allele_counts[i] = 2 * counts[i, i]  # Homozygotes contribute 2
        for j in 1:k
            if j != i
                allele_counts[i] += counts[i, j]  # Heterozygotes contribute 1
            end
        end
    end
    p = allele_counts / sum(allele_counts)

    # Calculate expected counts and chi-square
    chisq = 0.0
    df = 0

    for i in 1:k
        # Homozygotes
        exp_ii = n * p[i]^2
        if exp_ii > 0
            chisq += (counts[i, i] - exp_ii)^2 / exp_ii
        end
        df += 1

        # Heterozygotes (upper triangle only to avoid double counting)
        for j in (i+1):k
            exp_ij = 2 * n * p[i] * p[j]
            obs_ij = counts[i, j] + counts[j, i]
            if exp_ij > 0
                chisq += (obs_ij - exp_ij)^2 / exp_ij
            end
            df += 1
        end
    end

    # Adjust df: k genotype classes, k-1 independent allele frequencies
    df = div(k * (k + 1), 2) - k  # = k(k-1)/2

    if df < 1
        df = 1
    end

    pval = 1.0 - cdf(Chisq(df), chisq)

    return (
        statistic = chisq,
        pvalue = pval,
        df = df,
        allele_frequencies = p,
        significant = pval < 0.05
    )
end
