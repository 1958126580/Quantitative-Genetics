# ============================================================================
# Repeatability Estimation
# From Xu (2022) Quantitative Genetics, Chapter 5
#
# Repeatability (r) is the correlation between repeated measurements on the
# same individual. It sets the upper limit for heritability and is used in
# repeatability models for multiple records.
#
# r = (σ²_G + σ²_PE) / σ²_P = h² + c²
# where c² = σ²_PE / σ²_P (permanent environment ratio)
# ============================================================================

"""
    repeatability(σ²_G::Real, σ²_PE::Real, σ²_E::Real) -> Float64

Calculate repeatability from variance components.

# Arguments
- `σ²_G`: Genetic variance
- `σ²_PE`: Permanent environmental variance
- `σ²_E`: Temporary environmental variance

# Returns
Repeatability r

# Mathematical Background
Repeatability is defined as:
    r = (σ²_G + σ²_PE) / σ²_P
    r = (σ²_G + σ²_PE) / (σ²_G + σ²_PE + σ²_E)

It represents:
1. Correlation between repeated records on the same individual
2. Proportion of variance due to permanent differences
3. Upper bound for heritability (h² ≤ r)

# Reference
Xu (2022), Section 5.1: Definition of Repeatability

# Examples
```julia
r = repeatability(20.0, 10.0, 70.0)  # r = 0.30
```
"""
function repeatability(σ²_G::Real, σ²_PE::Real, σ²_E::Real)
    @assert all(≥(0), [σ²_G, σ²_PE, σ²_E]) "Variances must be non-negative"

    σ²_P = σ²_G + σ²_PE + σ²_E
    if σ²_P == 0
        return 0.0
    end

    return (σ²_G + σ²_PE) / σ²_P
end

"""
    intraclass_correlation(data::AbstractVector{<:Real},
                          group::AbstractVector{<:Integer}) -> NamedTuple

Calculate intraclass correlation (ICC) from grouped data.

# Arguments
- `data`: All observations
- `group`: Group (individual) identifier for each observation

# Returns
Named tuple with ICC and related statistics

# Mathematical Background
The intraclass correlation is estimated from one-way ANOVA:

    t = σ²_B / (σ²_B + σ²_W)

where:
- σ²_B = (MS_between - MS_within) / n₀ (between-group variance)
- σ²_W = MS_within (within-group variance)

For repeated measurements, ICC = repeatability.

# Reference
Xu (2022), Section 5.1

# Examples
```julia
# 5 individuals, 3 measurements each
data = [10, 11, 10.5, 15, 14, 16, 8, 9, 8.5, 12, 13, 12, 20, 19, 21]
group = [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5]
result = intraclass_correlation(data, group)
```
"""
function intraclass_correlation(data::AbstractVector{<:Real},
                                group::AbstractVector{<:Integer})
    @assert length(data) == length(group) "data and group must have same length"

    unique_groups = sort(unique(group))
    k = length(unique_groups)
    N = length(data)

    # Calculate group statistics
    group_means = Float64[]
    group_sizes = Int[]
    group_vars = Float64[]

    for g in unique_groups
        idx = group .== g
        g_data = data[idx]
        push!(group_means, mean(g_data))
        push!(group_sizes, length(g_data))
        push!(group_vars, var(g_data, corrected=true))
    end

    # Grand mean
    grand_mean = mean(data)

    # Sum of squares
    ss_between = sum(group_sizes .* (group_means .- grand_mean).^2)
    ss_within = sum((group_sizes .- 1) .* group_vars)

    # Degrees of freedom
    df_between = k - 1
    df_within = N - k

    # Mean squares
    ms_between = ss_between / df_between
    ms_within = df_within > 0 ? ss_within / df_within : 0.0

    # n₀ for unbalanced data
    n₀ = (N - sum(group_sizes.^2) / N) / (k - 1)

    # Variance components
    σ²_B = max(0, (ms_between - ms_within) / n₀)
    σ²_W = ms_within

    # ICC
    σ²_total = σ²_B + σ²_W
    icc = σ²_total > 0 ? σ²_B / σ²_total : 0.0

    # F-test
    F = ms_within > 0 ? ms_between / ms_within : Inf
    p_value = df_within > 0 ? 1 - cdf(FDist(df_between, df_within), F) : NaN

    # Confidence interval for ICC (Shrout & Fleiss method)
    F_L = F / quantile(FDist(df_between, df_within), 0.975)
    F_U = F * quantile(FDist(df_within, df_between), 0.975)
    icc_lower = (F_L - 1) / (F_L + n₀ - 1)
    icc_upper = (F_U - 1) / (F_U + n₀ - 1)

    return (
        icc = icc,
        ci_95 = (max(0, icc_lower), min(1, icc_upper)),
        σ²_between = σ²_B,
        σ²_within = σ²_W,
        F_statistic = F,
        p_value = p_value,
        n_groups = k,
        n_obs = N,
        avg_group_size = n₀
    )
end

"""
    repeatability_anova(data::AbstractVector{<:Real},
                       individual::AbstractVector{<:Integer}) -> NamedTuple

Estimate repeatability using ANOVA from repeated measurements.

# Arguments
- `data`: All phenotypic observations
- `individual`: Individual identifier for each observation

# Returns
Named tuple with repeatability estimate

# Mathematical Background
For repeated measurements on the same individuals:
    r = σ²_B / (σ²_B + σ²_W)

This is equivalent to the intraclass correlation.

# Reference
Xu (2022), Section 5.2
"""
function repeatability_anova(data::AbstractVector{<:Real},
                             individual::AbstractVector{<:Integer})
    result = intraclass_correlation(data, individual)

    return (
        repeatability = result.icc,
        ci_95 = result.ci_95,
        σ²_individual = result.σ²_between,
        σ²_residual = result.σ²_within,
        F_statistic = result.F_statistic,
        p_value = result.p_value,
        n_individuals = result.n_groups,
        n_observations = result.n_obs,
        avg_records = result.avg_group_size,
        method = "One-way ANOVA"
    )
end

"""
    repeatability_reml(y::AbstractVector{<:Real},
                      individual::AbstractVector{<:Integer};
                      fixed_effects::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                      maxiter::Int=100,
                      tol::Real=1e-6) -> NamedTuple

Estimate repeatability using REML.

# Arguments
- `y`: Phenotypic observations
- `individual`: Individual identifier for each observation
- `fixed_effects`: Matrix of fixed effect covariates
- `maxiter`: Maximum iterations
- `tol`: Convergence tolerance

# Returns
Named tuple with repeatability and variance components

# Mathematical Background
REML estimates variance components by maximizing the restricted
likelihood after eliminating fixed effects:

    l_R = -0.5 × [log|V| + log|X'V⁻¹X| + y'Py]

where P = V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹

# Reference
Xu (2022), Section 5.3
"""
function repeatability_reml(y::AbstractVector{<:Real},
                            individual::AbstractVector{<:Integer};
                            fixed_effects::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0),
                            maxiter::Int=100,
                            tol::Real=1e-6)
    n = length(y)
    unique_ind = sort(unique(individual))
    n_ind = length(unique_ind)

    # Create incidence matrix for individuals
    Z = zeros(n, n_ind)
    ind_map = Dict(id => i for (i, id) in enumerate(unique_ind))
    for i in 1:n
        Z[i, ind_map[individual[i]]] = 1.0
    end

    # Fixed effects design matrix
    if size(fixed_effects, 1) == n
        X = hcat(ones(n), fixed_effects)
    else
        X = ones(n, 1)
    end

    # Initialize variance components
    total_var = var(y)
    σ²_ind = total_var * 0.3
    σ²_e = total_var * 0.7

    # EM algorithm for REML
    for iter in 1:maxiter
        # Construct V matrix
        V = σ²_ind * (Z * Z') + σ²_e * I(n)

        # Invert V using Woodbury identity for efficiency
        # V⁻¹ = (1/σ²_e) × [I - Z × (Z'Z + (σ²_e/σ²_ind)I)⁻¹ × Z']
        λ = σ²_e / max(σ²_ind, 1e-10)
        ZtZ = Z' * Z
        M = ZtZ + λ * I(n_ind)
        M_inv = inv(M)

        V_inv = (1/σ²_e) * (I(n) - Z * M_inv * Z')

        # Fixed effects
        XtVX = X' * V_inv * X
        XtVy = X' * V_inv * y
        β = XtVX \ XtVy

        # Residuals
        r = y - X * β

        # P matrix
        P = V_inv - V_inv * X * inv(XtVX) * X' * V_inv

        # Update variance components (EM)
        σ²_ind_new = (r' * P * Z * Z' * P * r + tr(M_inv * ZtZ)) / n_ind
        σ²_e_new = (r' * P * r + tr(P) - tr(P * Z * M_inv * Z')) / (n - size(X, 2))

        σ²_ind_new = max(1e-6, σ²_ind_new[1])
        σ²_e_new = max(1e-6, σ²_e_new[1])

        # Check convergence
        if abs(σ²_ind_new - σ²_ind) / σ²_ind < tol &&
           abs(σ²_e_new - σ²_e) / σ²_e < tol
            σ²_ind = σ²_ind_new
            σ²_e = σ²_e_new
            break
        end

        σ²_ind = σ²_ind_new
        σ²_e = σ²_e_new
    end

    # Repeatability
    σ²_P = σ²_ind + σ²_e
    r = σ²_ind / σ²_P

    # Standard error of repeatability (delta method approximation)
    se_r = sqrt(2 * r^2 * (1 - r)^2 / n_ind)

    return (
        repeatability = r,
        se = se_r,
        σ²_individual = σ²_ind,
        σ²_residual = σ²_e,
        σ²_phenotypic = σ²_P,
        n_individuals = n_ind,
        n_observations = n,
        method = "REML"
    )
end

"""
    permanent_environmental_variance(r::Real, h²::Real, σ²_P::Real) -> Float64

Calculate permanent environmental variance from repeatability and heritability.

# Arguments
- `r`: Repeatability
- `h²`: Narrow-sense heritability
- `σ²_P`: Phenotypic variance

# Returns
Permanent environmental variance σ²_PE

# Mathematical Background
From the definitions:
    r = (σ²_A + σ²_PE) / σ²_P
    h² = σ²_A / σ²_P

Therefore:
    σ²_PE = (r - h²) × σ²_P = c² × σ²_P

where c² = r - h² is the permanent environment ratio.

# Reference
Xu (2022), Section 5.1
"""
function permanent_environmental_variance(r::Real, h²::Real, σ²_P::Real)
    @assert 0 ≤ h² ≤ r ≤ 1 "Must have 0 ≤ h² ≤ r ≤ 1"
    @assert σ²_P ≥ 0 "Phenotypic variance must be non-negative"

    c² = r - h²  # Permanent environment ratio
    return c² * σ²_P
end

"""
    optimal_records(r::Real) -> NamedTuple

Calculate optimal number of records for estimation accuracy.

# Arguments
- `r`: Repeatability

# Returns
Named tuple with recommendations for number of records

# Mathematical Background
The accuracy of individual's mean increases with number of records:
    Accuracy = n × r / (1 + (n-1) × r)

The marginal gain from additional records decreases. The optimal
number depends on the cost-benefit trade-off.

# Reference
Xu (2022), Section 5.4
"""
function optimal_records(r::Real)
    @assert 0 ≤ r ≤ 1 "Repeatability must be between 0 and 1"

    # Calculate accuracy for different numbers of records
    n_records = 1:20
    accuracy = [n * r / (1 + (n - 1) * r) for n in n_records]

    # Marginal gain
    marginal_gain = diff(accuracy)

    # Find where marginal gain drops below 5%
    threshold_5 = findfirst(x -> x < 0.05, marginal_gain)
    optimal_n = threshold_5 !== nothing ? threshold_5 : length(marginal_gain)

    return (
        n_records = collect(n_records),
        accuracy = accuracy,
        marginal_gain = vcat(accuracy[1], marginal_gain),
        recommended_n = optimal_n,
        accuracy_at_recommended = accuracy[optimal_n],
        interpretation = "After $(optimal_n) records, additional records contribute <5% accuracy"
    )
end

"""
    reliability_from_repeatability(r::Real, n::Int) -> Float64

Calculate reliability of individual mean from repeatability.

# Arguments
- `r`: Repeatability
- `n`: Number of repeated records

# Returns
Reliability of the individual's mean

# Mathematical Background
The reliability (accuracy²) of the mean of n records is:
    Rel = n × r / (1 + (n-1) × r)

This approaches 1 as n → ∞, but the gain diminishes with low r.

# Reference
Xu (2022), Section 5.4
"""
function reliability_from_repeatability(r::Real, n::Int)
    @assert 0 ≤ r ≤ 1 "Repeatability must be between 0 and 1"
    @assert n ≥ 1 "Number of records must be at least 1"

    return n * r / (1 + (n - 1) * r)
end

"""
    variance_of_individual_mean(σ²_P::Real, r::Real, n::Int) -> Float64

Calculate the variance of an individual's mean over n records.

# Arguments
- `σ²_P`: Phenotypic variance
- `r`: Repeatability
- `n`: Number of records

# Returns
Variance of the individual mean

# Mathematical Background
The variance of the mean of n repeated records is:
    Var(ȳᵢ) = σ²_P × [1 + (n-1)r] / n

As n → ∞, Var(ȳᵢ) → r × σ²_P (permanent component only).

# Reference
Xu (2022), Section 5.4
"""
function variance_of_individual_mean(σ²_P::Real, r::Real, n::Int)
    @assert σ²_P ≥ 0 "Variance must be non-negative"
    @assert 0 ≤ r ≤ 1 "Repeatability must be between 0 and 1"
    @assert n ≥ 1 "Number of records must be at least 1"

    return σ²_P * (1 + (n - 1) * r) / n
end

"""
    adjusted_repeatability(data::AbstractVector{<:Real},
                          individual::AbstractVector{<:Integer},
                          fixed_effects::DataFrame) -> NamedTuple

Estimate repeatability after adjusting for fixed effects.

# Arguments
- `data`: Phenotypic observations
- `individual`: Individual identifiers
- `fixed_effects`: DataFrame with fixed effect columns

# Returns
Named tuple with adjusted repeatability

# Reference
Xu (2022), Section 5.2
"""
function adjusted_repeatability(data::AbstractVector{<:Real},
                                individual::AbstractVector{<:Integer},
                                fixed_effects::DataFrame)
    n = length(data)

    # Create design matrix for fixed effects
    X = ones(n, 1)
    for col in propertynames(fixed_effects)
        levels = unique(fixed_effects[!, col])
        for (i, lev) in enumerate(levels[2:end])  # Reference level excluded
            X = hcat(X, Float64.(fixed_effects[!, col] .== lev))
        end
    end

    # Fit linear model and get residuals
    β = X \ data
    residuals = data - X * β

    # Estimate repeatability from residuals
    result = repeatability_anova(residuals, individual)

    return (
        repeatability_adjusted = result.repeatability,
        repeatability_unadjusted = repeatability_anova(data, individual).repeatability,
        variance_explained_by_fixed = var(X * β) / var(data),
        n_fixed_effects = size(X, 2) - 1,
        method = "Adjusted ANOVA"
    )
end
