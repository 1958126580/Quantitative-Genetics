# ============================================================================
# Genetic Drift
# From Xu (2022) Quantitative Genetics, Chapter 2
#
# Genetic drift refers to random fluctuations in allele frequencies from
# generation to generation due to finite population size. This module
# provides functions to simulate and analyze genetic drift effects.
#
# Key concepts:
# - Random sampling of gametes leads to frequency changes
# - Smaller populations experience more drift
# - Eventually leads to fixation or loss of alleles
# ============================================================================

"""
    genetic_drift_simulation(p₀::Real, Ne::Int, n_generations::Int;
                            n_replicates::Int=100,
                            rng::AbstractRNG=Random.GLOBAL_RNG) -> Matrix{Float64}

Simulate genetic drift in a finite population.

# Arguments
- `p₀`: Initial allele frequency
- `Ne`: Effective population size
- `n_generations`: Number of generations to simulate
- `n_replicates`: Number of replicate simulations
- `rng`: Random number generator

# Returns
Matrix of allele frequencies (n_generations+1 × n_replicates)

# Mathematical Background
Genetic drift occurs due to binomial sampling of alleles each generation.
Given allele frequency p in generation t, the number of alleles in
generation t+1 is:

    n_A ~ Binomial(2Nₑ, p)
    p' = n_A / (2Nₑ)

The variance in allele frequency change per generation is:
    Var(Δp) = p(1-p) / (2Nₑ)

# Reference
Xu (2022), Section 2.2: Genetic Drift

# Examples
```julia
# Simulate drift with Ne=50 for 100 generations
trajectories = genetic_drift_simulation(0.5, 50, 100, n_replicates=1000)
```
"""
function genetic_drift_simulation(p₀::Real, Ne::Int, n_generations::Int;
                                  n_replicates::Int=100,
                                  rng::AbstractRNG=Random.GLOBAL_RNG)
    @assert 0 ≤ p₀ ≤ 1 "Initial frequency p₀ must be between 0 and 1"
    @assert Ne > 0 "Effective population size must be positive"
    @assert n_generations ≥ 0 "Number of generations must be non-negative"

    # Matrix to store frequencies: rows = generations, columns = replicates
    freqs = zeros(n_generations + 1, n_replicates)

    for rep in 1:n_replicates
        p = p₀
        freqs[1, rep] = p

        for gen in 1:n_generations
            if p == 0.0 || p == 1.0
                # Allele is fixed or lost
                freqs[gen + 1, rep] = p
            else
                # Binomial sampling
                n_alleles = 2 * Ne
                n_A = rand(rng, Binomial(n_alleles, p))
                p = n_A / n_alleles
                freqs[gen + 1, rep] = p
            end
        end
    end

    return freqs
end

"""
    variance_allele_frequency(p::Real, Ne::Int, t::Int) -> Float64

Calculate the expected variance of allele frequency after t generations of drift.

# Arguments
- `p`: Initial allele frequency
- `Ne`: Effective population size
- `t`: Number of generations

# Returns
Expected variance in allele frequency

# Mathematical Background
After t generations of drift, the variance of allele frequency is:

    Var(pₜ) = p₀(1 - p₀) × [1 - (1 - 1/(2Nₑ))^t]

As t → ∞, Var(pₜ) → p₀(1 - p₀), which is the maximum possible variance.

# Reference
Xu (2022), Section 2.2: Genetic Drift

# Examples
```julia
v = variance_allele_frequency(0.5, 100, 50)
```
"""
function variance_allele_frequency(p::Real, Ne::Int, t::Int)
    @assert 0 ≤ p ≤ 1 "Allele frequency must be between 0 and 1"
    @assert Ne > 0 "Effective population size must be positive"
    @assert t ≥ 0 "Number of generations must be non-negative"

    return p * (1 - p) * (1 - (1 - 1/(2*Ne))^t)
end

"""
    drift_effective_size(var_p::Real, p₀::Real, t::Int) -> Float64

Estimate effective population size from observed drift variance.

# Arguments
- `var_p`: Observed variance in allele frequency
- `p₀`: Initial allele frequency
- `t`: Number of generations

# Returns
Estimated effective population size

# Mathematical Background
Rearranging the drift variance formula:

    Nₑ = -t / (2 × ln(1 - Var(p) / (p₀(1-p₀))))

# Reference
Xu (2022), Section 2.2
"""
function drift_effective_size(var_p::Real, p₀::Real, t::Int)
    @assert var_p > 0 "Variance must be positive"
    @assert 0 < p₀ < 1 "Initial frequency must be between 0 and 1"
    @assert t > 0 "Number of generations must be positive"

    max_var = p₀ * (1 - p₀)
    if var_p >= max_var
        return Inf  # Consistent with infinite time or very small Ne
    end

    ratio = 1 - var_p / max_var
    if ratio ≤ 0
        return Inf
    end

    return -t / (2 * log(ratio))
end

"""
    fixation_probability(p::Real, Ne::Int=0; selection::Real=0.0) -> Float64

Calculate the probability that an allele will eventually fix in the population.

# Arguments
- `p`: Current allele frequency
- `Ne`: Effective population size (0 for infinite population)
- `selection`: Selection coefficient s (positive = beneficial)

# Returns
Probability of fixation

# Mathematical Background
Under neutrality (s=0), the fixation probability equals the current frequency:
    π = p

With selection, for a new mutation (p = 1/2N):
    π ≈ 2s    (for beneficial allele, s > 0)
    π ≈ 1/2N  (for neutral allele, s = 0)

For arbitrary initial frequency with selection:
    π = (1 - e^(-4Nₑsp)) / (1 - e^(-4Nₑs))

# Reference
Xu (2022), Section 2.3: Selection and Drift
"""
function fixation_probability(p::Real, Ne::Int=0; selection::Real=0.0)
    @assert 0 ≤ p ≤ 1 "Allele frequency must be between 0 and 1"

    if selection == 0.0
        # Neutral case: fixation probability equals frequency
        return p
    end

    if Ne == 0 || Ne == typemax(Int)
        # Infinite population: deterministic selection
        return selection > 0 ? 1.0 : 0.0
    end

    # Kimura's formula for fixation probability
    # π = (1 - e^(-4Nₑsp)) / (1 - e^(-4Nₑs))
    S = 4 * Ne * selection

    if abs(S) < 1e-10
        return p  # Effectively neutral
    end

    numerator = 1 - exp(-S * p)
    denominator = 1 - exp(-S)

    if denominator == 0
        return p
    end

    return numerator / denominator
end

"""
    expected_heterozygosity_drift(H₀::Real, Ne::Int, t::Int) -> Float64

Calculate expected heterozygosity after t generations of drift.

# Arguments
- `H₀`: Initial heterozygosity
- `Ne`: Effective population size
- `t`: Number of generations

# Returns
Expected heterozygosity at generation t

# Mathematical Background
Heterozygosity decays due to drift:
    Hₜ = H₀ × (1 - 1/(2Nₑ))^t

The rate of loss per generation is approximately 1/(2Nₑ).

# Reference
Xu (2022), Section 2.2
"""
function expected_heterozygosity_drift(H₀::Real, Ne::Int, t::Int)
    @assert 0 ≤ H₀ ≤ 1 "Heterozygosity must be between 0 and 1"
    @assert Ne > 0 "Effective population size must be positive"
    @assert t ≥ 0 "Number of generations must be non-negative"

    return H₀ * (1 - 1/(2*Ne))^t
end

"""
    time_to_fixation(Ne::Int; p::Real=0.5) -> NamedTuple

Calculate expected time to fixation or loss of an allele under drift.

# Arguments
- `Ne`: Effective population size
- `p`: Initial allele frequency

# Returns
Named tuple containing:
- `mean_time`: Expected time to fixation
- `time_if_fixed`: Expected time conditional on fixation
- `time_if_lost`: Expected time conditional on loss

# Mathematical Background
For a neutral allele:
- Mean time to fixation (conditional on fixation):
    t̄₁ = -4Nₑ(1-p)ln(1-p) / p
- Mean time to loss (conditional on loss):
    t̄₀ = -4Nₑp·ln(p) / (1-p)

# Reference
Xu (2022), Section 2.2
"""
function time_to_fixation(Ne::Int; p::Real=0.5)
    @assert Ne > 0 "Effective population size must be positive"
    @assert 0 < p < 1 "Allele frequency must be strictly between 0 and 1"

    # Time to fixation conditional on fixation occurring
    t_fix = -4 * Ne * (1 - p) * log(1 - p) / p

    # Time to loss conditional on loss occurring
    t_loss = -4 * Ne * p * log(p) / (1 - p)

    # Overall mean time (weighted by probabilities)
    mean_time = p * t_fix + (1 - p) * t_loss

    return (
        mean_time = mean_time,
        time_if_fixed = t_fix,
        time_if_lost = t_loss,
        prob_fixation = p
    )
end

"""
    drift_load(Ne::Int, μ::Real, s::Real) -> Float64

Calculate the genetic load due to fixation of deleterious mutations by drift.

# Arguments
- `Ne`: Effective population size
- `μ`: Deleterious mutation rate per generation
- `s`: Selection coefficient against deleterious alleles

# Returns
Expected genetic load (reduction in fitness)

# Mathematical Background
Small populations can accumulate deleterious mutations through drift
(Muller's ratchet). The drift load depends on the balance between
mutation, selection, and drift:

    L = 2Nₑμ × s × P_fix

where P_fix is the fixation probability of deleterious mutations.

# Reference
Xu (2022), Section 2.4
"""
function drift_load(Ne::Int, μ::Real, s::Real)
    @assert Ne > 0 "Effective population size must be positive"
    @assert μ ≥ 0 "Mutation rate must be non-negative"
    @assert s ≥ 0 "Selection coefficient must be non-negative"

    if s == 0 || μ == 0
        return 0.0
    end

    # For new mutations (p = 1/2N)
    p_new = 1 / (2 * Ne)

    # Fixation probability of deleterious mutation
    p_fix = fixation_probability(p_new, Ne, selection=-s)

    # Rate of fixation and load
    rate = 2 * Ne * μ * p_fix
    load = rate * s

    return load
end

"""
    coalescent_time(n::Int, Ne::Int) -> NamedTuple

Calculate expected coalescent times for a sample of n alleles.

# Arguments
- `n`: Sample size (number of alleles)
- `Ne`: Effective population size

# Returns
Named tuple with expected coalescent times

# Mathematical Background
Under the coalescent model, the expected time for n lineages to
coalesce to n-1 lineages is:
    E[Tₙ] = 2Nₑ / (n(n-1)/2) = 4Nₑ / (n(n-1))

The total time to the most recent common ancestor (MRCA) is:
    E[TMRCA] = 4Nₑ × (1 - 1/n)

# Reference
Xu (2022), Section 2.5: Coalescent Theory
"""
function coalescent_time(n::Int, Ne::Int)
    @assert n > 1 "Sample size must be at least 2"
    @assert Ne > 0 "Effective population size must be positive"

    # Expected time at each stage
    times = zeros(n - 1)
    for k in 2:n
        times[k-1] = 4 * Ne / (k * (k - 1))
    end

    # Total time to MRCA
    tmrca = sum(times)

    # Alternative formula
    tmrca_formula = 4 * Ne * (1 - 1/n)

    return (
        stage_times = times,
        total_tmrca = tmrca,
        formula_tmrca = tmrca_formula,
        n_coalescent_events = n - 1
    )
end

"""
    allele_age(p::Real, Ne::Int; n_simulations::Int=10000) -> NamedTuple

Estimate the age of an allele based on its current frequency.

# Arguments
- `p`: Current allele frequency
- `Ne`: Effective population size
- `n_simulations`: Number of simulations for age estimation

# Returns
Named tuple with estimated age statistics

# Mathematical Background
Under neutrality, the expected age of an allele at frequency p is:
    E[age] ≈ -4Nₑ × (1-p)/p × ln(1-p)

This function uses simulation to estimate the distribution of ages.

# Reference
Xu (2022), Section 2.5
"""
function allele_age(p::Real, Ne::Int; n_simulations::Int=10000)
    @assert 0 < p < 1 "Allele frequency must be strictly between 0 and 1"
    @assert Ne > 0 "Effective population size must be positive"

    # Theoretical expected age (conditional on reaching frequency p)
    theoretical_age = -4 * Ne * (1 - p) / p * log(1 - p)

    # Simulation-based estimation (trace back from frequency p)
    ages = Int[]

    for sim in 1:n_simulations
        p_current = p
        age = 0

        # Simulate backwards until frequency reaches 1/2N (new mutation)
        while p_current > 1/(2*Ne) && p_current < 1 - 1/(2*Ne)
            # Reverse drift step
            n_alleles = 2 * Ne
            # Sample ancestral frequency
            # This is an approximation - exact coalescent would be better
            p_current = rand(Binomial(n_alleles, p_current)) / n_alleles
            age += 1

            # Prevent infinite loops
            if age > 100 * Ne
                break
            end
        end

        if age <= 100 * Ne
            push!(ages, age)
        end
    end

    if length(ages) == 0
        return (
            mean_age = theoretical_age,
            theoretical_age = theoretical_age,
            n_samples = 0
        )
    end

    return (
        mean_age = mean(ages),
        median_age = median(ages),
        std_age = std(ages),
        theoretical_age = theoretical_age,
        n_samples = length(ages)
    )
end
