# ============================================================================
# Selection Response and Genetic Gain
# From Xu (2022) Quantitative Genetics, Chapter 3
#
# Selection is the fundamental mechanism for genetic improvement in animal
# and plant breeding. This module implements the breeder's equation and
# related formulas for predicting response to selection.
#
# The breeder's equation: R = h² × S
# where R = response, h² = heritability, S = selection differential
# ============================================================================

"""
    selection_differential(selected::AbstractVector{<:Real},
                          population::AbstractVector{<:Real}) -> Float64

Calculate the selection differential.

# Arguments
- `selected`: Trait values of selected individuals
- `population`: Trait values of the entire population before selection

# Returns
Selection differential S = μ_selected - μ_population

# Mathematical Background
The selection differential (S) is the difference between the mean of
selected parents and the mean of the population before selection:

    S = μ_s - μ_p

This measures the "reach" of selection within the parental generation.

# Reference
Xu (2022), Section 3.1: Response to Selection

# Examples
```julia
population = randn(1000)
top_10_percent = sort(population, rev=true)[1:100]
S = selection_differential(top_10_percent, population)
```
"""
function selection_differential(selected::AbstractVector{<:Real},
                                population::AbstractVector{<:Real})
    μ_selected = mean(selected)
    μ_population = mean(population)

    return μ_selected - μ_population
end

"""
    selection_differential(population::AbstractVector{<:Real},
                          proportion::Real) -> NamedTuple

Calculate selection differential for truncation selection.

# Arguments
- `population`: Trait values of the entire population
- `proportion`: Proportion of individuals selected (0 < p ≤ 1)

# Returns
Named tuple with:
- `S`: Selection differential
- `truncation_point`: Minimum value for selection
- `n_selected`: Number of selected individuals

# Reference
Xu (2022), Section 3.1
"""
function selection_differential(population::AbstractVector{<:Real},
                                proportion::Real)
    @assert 0 < proportion ≤ 1 "Selection proportion must be between 0 and 1"

    n = length(population)
    n_selected = max(1, round(Int, n * proportion))

    # Sort and select top individuals
    sorted_pop = sort(population, rev=true)
    selected = sorted_pop[1:n_selected]

    S = mean(selected) - mean(population)
    truncation_point = minimum(selected)

    return (
        S = S,
        truncation_point = truncation_point,
        n_selected = n_selected,
        mean_selected = mean(selected),
        mean_population = mean(population)
    )
end

"""
    selection_intensity(proportion::Real) -> Float64

Calculate the standardized selection intensity.

# Arguments
- `proportion`: Proportion of individuals selected (0 < p ≤ 1)

# Returns
Standardized selection intensity i

# Mathematical Background
For truncation selection from a normal distribution, the selection
intensity is:

    i = z(p) / p

where z(p) is the height of the normal density at the truncation point
corresponding to proportion p selected.

Approximation (Burrows):
    i ≈ 0.8 + 0.41 × ln((1-p)/p)  for 0.01 < p < 0.5

# Reference
Xu (2022), Section 3.1
Falconer & Mackay (1996)

# Examples
```julia
i = selection_intensity(0.1)   # Top 10%: i ≈ 1.755
i = selection_intensity(0.05)  # Top 5%: i ≈ 2.063
```
"""
function selection_intensity(proportion::Real)
    @assert 0 < proportion ≤ 1 "Selection proportion must be between 0 and 1"

    if proportion == 1.0
        return 0.0
    end

    # Use exact calculation from normal distribution
    # Truncation point
    x_p = quantile(Normal(), 1 - proportion)

    # Height of normal density at truncation point
    z_p = pdf(Normal(), x_p)

    # Selection intensity = z / p
    return z_p / proportion
end

"""
    selection_intensity(n_selected::Int, n_total::Int) -> Float64

Calculate selection intensity from selected and total counts.

# Arguments
- `n_selected`: Number of individuals selected
- `n_total`: Total number of individuals

# Returns
Standardized selection intensity
"""
function selection_intensity(n_selected::Int, n_total::Int)
    @assert n_selected > 0 "Number selected must be positive"
    @assert n_total >= n_selected "Total must be >= selected"

    proportion = n_selected / n_total
    return selection_intensity(proportion)
end

"""
    selection_response(h²::Real, S::Real) -> Float64
    selection_response(h²::Real, i::Real, σ_p::Real) -> Float64

Calculate the expected response to selection (breeder's equation).

# Arguments
Version 1:
- `h²`: Narrow-sense heritability
- `S`: Selection differential

Version 2:
- `h²`: Narrow-sense heritability
- `i`: Standardized selection intensity
- `σ_p`: Phenotypic standard deviation

# Returns
Expected selection response R (genetic change in offspring generation)

# Mathematical Background
The breeder's equation relates selection response to heritability:

    R = h² × S = h² × i × σ_p

This can also be written as:
    R = i × h × σ_A

where h = √h² is the square root of heritability and σ_A is the
additive genetic standard deviation.

# Reference
Xu (2022), Section 3.1: Response to Selection
Lush (1945): Animal Breeding Plans

# Examples
```julia
# With selection differential
R = selection_response(0.4, 10.0)  # h²=0.4, S=10: R=4.0

# With selection intensity and SD
R = selection_response(0.4, 1.4, 5.0)  # h²=0.4, i=1.4, σ_p=5: R=2.8
```
"""
function selection_response(h²::Real, S::Real)
    @assert 0 ≤ h² ≤ 1 "Heritability must be between 0 and 1"
    return h² * S
end

function selection_response(h²::Real, i::Real, σ_p::Real)
    @assert 0 ≤ h² ≤ 1 "Heritability must be between 0 and 1"
    @assert σ_p ≥ 0 "Standard deviation must be non-negative"
    return h² * i * σ_p
end

"""
    genetic_gain(h²::Real, i::Real, σ_p::Real, L::Real) -> Float64

Calculate genetic gain per year (ΔG).

# Arguments
- `h²`: Narrow-sense heritability
- `i`: Standardized selection intensity
- `σ_p`: Phenotypic standard deviation
- `L`: Generation interval (years per generation)

# Returns
Genetic gain per year ΔG

# Mathematical Background
The annual rate of genetic progress depends on generation interval:

    ΔG = (i × h × σ_A) / L = (i × h² × σ_p) / L

Shorter generation intervals increase the rate of genetic gain.

# Reference
Xu (2022), Section 3.2: Rate of Genetic Progress

# Examples
```julia
# Dairy cattle: L≈5 years
ΔG = genetic_gain(0.25, 1.4, 100.0, 5.0)

# Poultry: L≈1 year
ΔG = genetic_gain(0.25, 1.4, 100.0, 1.0)
```
"""
function genetic_gain(h²::Real, i::Real, σ_p::Real, L::Real)
    @assert L > 0 "Generation interval must be positive"
    R = selection_response(h², i, σ_p)
    return R / L
end

"""
    breeder_equation(;h²::Real=0.0, σ_a::Real=0.0, σ_p::Real=0.0,
                     i::Real=0.0, S::Real=0.0, R::Real=0.0) -> NamedTuple

Solve the breeder's equation for missing parameters.

# Arguments (provide 2-3 known parameters)
- `h²`: Narrow-sense heritability
- `σ_a`: Additive genetic standard deviation
- `σ_p`: Phenotypic standard deviation
- `i`: Standardized selection intensity
- `S`: Selection differential
- `R`: Selection response

# Returns
Named tuple with all parameters (solved for unknowns)

# Mathematical Background
The breeder's equation: R = h² × S = h × σ_a × i

Relationships:
- h² = σ_a² / σ_p²
- S = i × σ_p
- R = h² × S = σ_a × i × h

# Reference
Xu (2022), Section 3.1
"""
function breeder_equation(;h²::Real=0.0, σ_a::Real=0.0, σ_p::Real=0.0,
                          i::Real=0.0, S::Real=0.0, R::Real=0.0)
    # Count known parameters
    known = [h² > 0, σ_a > 0, σ_p > 0, i > 0, S > 0, R > 0]

    # Calculate what we can
    results = Dict{Symbol, Float64}()

    # If h² and σ_p known, calculate σ_a
    if h² > 0 && σ_p > 0 && σ_a == 0
        σ_a = sqrt(h²) * σ_p
    end

    # If σ_a and σ_p known, calculate h²
    if σ_a > 0 && σ_p > 0 && h² == 0
        h² = (σ_a / σ_p)^2
    end

    # If i and σ_p known, calculate S
    if i > 0 && σ_p > 0 && S == 0
        S = i * σ_p
    end

    # If S and σ_p known, calculate i
    if S > 0 && σ_p > 0 && i == 0
        i = S / σ_p
    end

    # If h² and S known, calculate R
    if h² > 0 && S > 0 && R == 0
        R = h² * S
    end

    # If R and S known, calculate h²
    if R > 0 && S > 0 && h² == 0
        h² = R / S
    end

    # If R and h² known, calculate S
    if R > 0 && h² > 0 && S == 0
        S = R / h²
    end

    return (
        h² = h²,
        σ_a = σ_a,
        σ_p = σ_p,
        i = i,
        S = S,
        R = R
    )
end

"""
    realized_selection_response(parent_mean::Real, offspring_mean::Real,
                               population_mean::Real) -> NamedTuple

Calculate realized selection response and heritability.

# Arguments
- `parent_mean`: Mean of selected parents
- `offspring_mean`: Mean of offspring from selected parents
- `population_mean`: Mean of the base population

# Returns
Named tuple with:
- `R`: Realized response
- `S`: Selection differential
- `h²`: Realized heritability

# Mathematical Background
Realized heritability is estimated from the ratio of response to
selection differential:

    h²_realized = R / S = (μ_offspring - μ_population) / (μ_parents - μ_population)

This provides an empirical estimate of heritability.

# Reference
Xu (2022), Section 3.1
"""
function realized_selection_response(parent_mean::Real, offspring_mean::Real,
                                     population_mean::Real)
    S = parent_mean - population_mean
    R = offspring_mean - population_mean

    h² = S != 0 ? R / S : NaN

    return (
        R = R,
        S = S,
        h²_realized = h²,
        interpretation = h² > 1 ? "Possible maternal effects or drift" :
                        h² < 0 ? "Selection may be ineffective or wrong direction" :
                        "Heritability estimate appears reasonable"
    )
end

"""
    multi_trait_response(G::AbstractMatrix{<:Real},
                        P::AbstractMatrix{<:Real},
                        β::AbstractVector{<:Real}) -> Vector{Float64}

Calculate correlated responses to multi-trait selection.

# Arguments
- `G`: Genetic covariance matrix (n_traits × n_traits)
- `P`: Phenotypic covariance matrix (n_traits × n_traits)
- `β`: Selection gradient vector (length n_traits)

# Returns
Vector of responses for each trait

# Mathematical Background
The multivariate breeder's equation:
    ΔZ = G × P⁻¹ × S = G × β

where:
- ΔZ is the vector of responses
- G is the genetic covariance matrix
- P is the phenotypic covariance matrix
- S is the vector of selection differentials
- β = P⁻¹ × S is the selection gradient

# Reference
Xu (2022), Section 3.3: Correlated Response
Lande (1979): Quantitative genetic analysis of multivariate evolution
"""
function multi_trait_response(G::AbstractMatrix{<:Real},
                              P::AbstractMatrix{<:Real},
                              β::AbstractVector{<:Real})
    n_traits = size(G, 1)
    @assert size(G) == (n_traits, n_traits) "G must be square"
    @assert size(P) == (n_traits, n_traits) "P must be square"
    @assert length(β) == n_traits "β must have same length as G dimension"

    # ΔZ = G × β
    return G * β
end

"""
    multi_trait_response(G::AbstractMatrix{<:Real},
                        P::AbstractMatrix{<:Real},
                        S::AbstractVector{<:Real}) -> NamedTuple

Calculate correlated responses from selection differentials.

# Arguments
- `G`: Genetic covariance matrix
- `P`: Phenotypic covariance matrix
- `S`: Selection differential vector

# Returns
Named tuple with responses and selection gradient
"""
function multi_trait_response(G::AbstractMatrix{<:Real},
                              P::AbstractMatrix{<:Real},
                              S::AbstractVector{<:Real};
                              use_selection_diff::Bool=true)
    if use_selection_diff
        # Calculate selection gradient
        β = P \ S  # β = P⁻¹ × S

        # Calculate response
        ΔZ = G * β

        return (
            response = ΔZ,
            selection_gradient = β,
            selection_differential = S
        )
    end
end

"""
    correlated_response(h²_x::Real, h²_y::Real, r_g::Real,
                       i::Real, σ_py::Real) -> Float64

Calculate correlated response in trait Y when selecting on trait X.

# Arguments
- `h²_x`: Heritability of selected trait X
- `h²_y`: Heritability of correlated trait Y
- `r_g`: Genetic correlation between X and Y
- `i`: Selection intensity on X
- `σ_py`: Phenotypic standard deviation of Y

# Returns
Correlated response in Y

# Mathematical Background
When selecting on trait X, the correlated response in trait Y is:

    CR_y = i × h_x × r_g × σ_ay
         = i × h_x × r_g × h_y × σ_py

where h = √h² and σ_ay is the additive genetic SD of Y.

# Reference
Xu (2022), Section 3.3: Correlated Response
Falconer & Mackay (1996)

# Examples
```julia
# Selecting for growth (X) affects feed efficiency (Y)
CR = correlated_response(0.3, 0.4, 0.6, 1.4, 10.0)
```
"""
function correlated_response(h²_x::Real, h²_y::Real, r_g::Real,
                             i::Real, σ_py::Real)
    @assert 0 ≤ h²_x ≤ 1 "Heritability must be between 0 and 1"
    @assert 0 ≤ h²_y ≤ 1 "Heritability must be between 0 and 1"
    @assert -1 ≤ r_g ≤ 1 "Genetic correlation must be between -1 and 1"

    h_x = sqrt(h²_x)
    h_y = sqrt(h²_y)

    return i * h_x * r_g * h_y * σ_py
end

"""
    indirect_selection(h²_x::Real, h²_y::Real, r_g::Real,
                      i_x::Real, i_y::Real, σ_py::Real) -> NamedTuple

Compare direct vs indirect selection for improving trait Y.

# Arguments
- `h²_x`: Heritability of indirect trait X
- `h²_y`: Heritability of target trait Y
- `r_g`: Genetic correlation between X and Y
- `i_x`: Selection intensity achievable for trait X
- `i_y`: Selection intensity achievable for trait Y
- `σ_py`: Phenotypic standard deviation of Y

# Returns
Named tuple comparing direct and indirect selection

# Mathematical Background
Indirect selection on trait X to improve trait Y is preferable when:

    CR_y / R_y = (i_x × h_x × r_g) / (i_y × h_y) > 1

This can occur when:
- X has higher heritability than Y
- X can be measured with higher selection intensity (cheaper/earlier)
- The genetic correlation is high

# Reference
Xu (2022), Section 3.3
"""
function indirect_selection(h²_x::Real, h²_y::Real, r_g::Real,
                            i_x::Real, i_y::Real, σ_py::Real)
    # Direct response in Y
    R_y = selection_response(h²_y, i_y, σ_py)

    # Correlated response in Y from selecting on X
    CR_y = correlated_response(h²_x, h²_y, r_g, i_x, σ_py)

    # Relative efficiency
    efficiency = R_y > 0 ? CR_y / R_y : NaN

    # Recommendation
    if abs(r_g) < 0.3
        recommendation = "Direct selection preferred (weak genetic correlation)"
    elseif efficiency > 1
        recommendation = "Indirect selection more efficient (ratio = $(round(efficiency, digits=2)))"
    else
        recommendation = "Direct selection more efficient (ratio = $(round(efficiency, digits=2)))"
    end

    return (
        direct_response = R_y,
        correlated_response = CR_y,
        relative_efficiency = efficiency,
        recommendation = recommendation
    )
end

"""
    selection_limit(Ne::Int, h²::Real, σ_p::Real,
                   n_generations::Int) -> NamedTuple

Predict the selection limit and half-life of response.

# Arguments
- `Ne`: Effective population size
- `h²`: Initial heritability
- `σ_p`: Phenotypic standard deviation
- `n_generations`: Number of generations to project

# Returns
Named tuple with selection limit predictions

# Mathematical Background
Long-term response to selection is limited by:
1. Exhaustion of genetic variance
2. Mutation-selection balance
3. Antagonistic pleiotropy

The selection limit (R_∞) depends on initial variance and Ne:
    R_∞ ≈ 2 × Nₑ × S × h²₀

Half-life of response:
    t₁/₂ ≈ 1.4 × Nₑ generations

# Reference
Xu (2022), Section 3.4: Long-term Response
Robertson (1960): Selection limits
"""
function selection_limit(Ne::Int, h²::Real, σ_p::Real,
                         n_generations::Int; i::Real=1.4)
    @assert Ne > 0 "Effective population size must be positive"
    @assert 0 < h² ≤ 1 "Heritability must be between 0 and 1"

    # Initial response per generation
    R₀ = h² * i * σ_p

    # Selection limit (Robertson's prediction)
    R_limit = 2 * Ne * h² * i * σ_p

    # Half-life
    t_half = 1.4 * Ne

    # Cumulative response over time
    cumulative = zeros(n_generations)
    variance_remaining = h² * σ_p^2

    for t in 1:n_generations
        # Response decreases as variance is exhausted
        h²_t = variance_remaining / σ_p^2
        cumulative[t] = t > 1 ? cumulative[t-1] + h²_t * i * σ_p : h²_t * i * σ_p

        # Variance decreases (simplified model)
        variance_remaining *= (1 - 1/(2*Ne))
    end

    return (
        initial_response = R₀,
        selection_limit = R_limit,
        half_life = t_half,
        cumulative_response = cumulative,
        final_response = cumulative[end],
        percent_limit = cumulative[end] / R_limit * 100
    )
end

"""
    optimal_contribution_selection(EBV::AbstractVector{<:Real},
                                  A::AbstractMatrix{<:Real},
                                  ΔF_max::Real) -> Vector{Float64}

Calculate optimal genetic contributions under constrained inbreeding.

# Arguments
- `EBV`: Estimated breeding values for candidates
- `A`: Relationship matrix among candidates
- `ΔF_max`: Maximum acceptable rate of inbreeding per generation

# Returns
Vector of optimal contributions for each candidate

# Mathematical Background
Optimal contribution selection (OCS) maximizes genetic gain while
constraining the rate of inbreeding:

    maximize: Σᵢ cᵢ × EBVᵢ
    subject to: c'Ac ≤ 2ΔF_max + 1
                Σᵢ cᵢ = 1
                cᵢ ≥ 0

# Reference
Xu (2022), Section 3.5: Managing Genetic Diversity
Meuwissen (1997): Maximizing response with inbreeding constraint
"""
function optimal_contribution_selection(EBV::AbstractVector{<:Real},
                                        A::AbstractMatrix{<:Real},
                                        ΔF_max::Real)
    n = length(EBV)
    @assert size(A) == (n, n) "A must match EBV length"
    @assert 0 < ΔF_max < 0.5 "ΔF_max should be between 0 and 0.5"

    # Simple Lagrangian solution (for small problems)
    # For large problems, use quadratic programming

    # Target average relationship
    target_rel = 2 * ΔF_max + 1

    # Initialize with equal contributions
    c = fill(1.0/n, n)

    # Iterative optimization (simple gradient method)
    max_iter = 1000
    tol = 1e-6

    for iter in 1:max_iter
        # Current average relationship
        current_rel = dot(c, A * c)

        # Gradient of gain
        grad_gain = EBV

        # Gradient of relationship constraint
        grad_rel = 2 * A * c

        # Lagrange multiplier for relationship constraint
        λ = max(0.0, (current_rel - target_rel) / (norm(grad_rel)^2 + 1e-10))

        # Update direction
        direction = grad_gain - λ * grad_rel

        # Project to maintain constraints
        c_new = c + 0.1 * direction
        c_new = max.(c_new, 0.0)  # Non-negativity
        c_new = c_new / sum(c_new)  # Sum to 1

        # Check convergence
        if norm(c_new - c) < tol
            c = c_new
            break
        end

        c = c_new
    end

    return c
end
