# ============================================================================
# Heritability Estimation
# From Xu (2022) Quantitative Genetics, Chapter 4-5
#
# Heritability (h²) is the proportion of phenotypic variance attributable
# to additive genetic effects. It is fundamental to predicting selection
# response and designing breeding programs.
#
# Narrow-sense heritability: h² = σ²_A / σ²_P
# Broad-sense heritability: H² = σ²_G / σ²_P
# ============================================================================

"""
    heritability(σ²_A::Real, σ²_P::Real) -> Float64

Calculate narrow-sense heritability from variance components.

# Arguments
- `σ²_A`: Additive genetic variance
- `σ²_P`: Phenotypic variance

# Returns
Narrow-sense heritability h²

# Mathematical Background
Narrow-sense heritability is defined as:
    h² = σ²_A / σ²_P = σ²_A / (σ²_A + σ²_D + σ²_I + σ²_E)

where:
- σ²_A = Additive genetic variance
- σ²_D = Dominance variance
- σ²_I = Epistatic variance
- σ²_E = Environmental variance
- σ²_P = Total phenotypic variance

# Reference
Xu (2022), Section 4.1: Definition of Heritability

# Examples
```julia
h² = heritability(25.0, 100.0)  # h² = 0.25
```
"""
function heritability(σ²_A::Real, σ²_P::Real)
    @assert σ²_A ≥ 0 "Additive variance must be non-negative"
    @assert σ²_P > 0 "Phenotypic variance must be positive"
    @assert σ²_A ≤ σ²_P "Additive variance cannot exceed phenotypic variance"

    return σ²_A / σ²_P
end

"""
    heritability_parent_offspring(parent::AbstractVector{<:Real},
                                  offspring::AbstractVector{<:Real};
                                  regression::Symbol=:offspring_on_parent) -> NamedTuple

Estimate heritability from parent-offspring regression.

# Arguments
- `parent`: Phenotypic values of parents
- `offspring`: Phenotypic values of offspring (matched pairs)
- `regression`: Direction of regression
  - `:offspring_on_parent` (default): b = Cov(O,P)/Var(P) = 0.5h²
  - `:parent_on_offspring`: b = Cov(P,O)/Var(O)

# Returns
Named tuple containing:
- `h²`: Heritability estimate
- `se`: Standard error of estimate
- `b`: Regression coefficient
- `r`: Correlation

# Mathematical Background
For single parent-offspring pairs:
    Cov(Parent, Offspring) = 0.5 × σ²_A

Therefore:
    b = Cov(O,P) / Var(P) = 0.5 × σ²_A / σ²_P = 0.5 × h²
    h² = 2b

For mid-parent offspring regression:
    b = Cov(O, MP) / Var(MP) = 0.5 × σ²_A / (0.5 × σ²_P) = h²
    h² = b

# Reference
Xu (2022), Section 4.2: Parent-Offspring Regression

# Examples
```julia
parent = [100, 110, 95, 105, 115]
offspring = [105, 108, 98, 103, 110]
result = heritability_parent_offspring(parent, offspring)
```
"""
function heritability_parent_offspring(parent::AbstractVector{<:Real},
                                       offspring::AbstractVector{<:Real};
                                       regression::Symbol=:offspring_on_parent)
    @assert length(parent) == length(offspring) "Parent and offspring vectors must have same length"
    n = length(parent)

    # Calculate regression coefficient
    cov_po = cov(parent, offspring)
    var_p = var(parent)
    var_o = var(offspring)

    if var_p == 0
        return (h² = NaN, se = NaN, b = NaN, r = NaN, n = n)
    end

    # Regression of offspring on parent
    b = cov_po / var_p

    # Heritability = 2 × regression coefficient (single parent)
    h² = 2 * b

    # Correlation
    r = cor(parent, offspring)

    # Standard error of regression coefficient
    y_pred = mean(offspring) .+ b .* (parent .- mean(parent))
    residuals = offspring .- y_pred
    mse = sum(residuals.^2) / (n - 2)
    se_b = sqrt(mse / (var_p * (n - 1)))
    se_h² = 2 * se_b

    # Confidence interval
    t_crit = quantile(TDist(n - 2), 0.975)
    ci_lower = h² - t_crit * se_h²
    ci_upper = h² + t_crit * se_h²

    return (
        h² = h²,
        se = se_h²,
        b = b,
        r = r,
        ci_95 = (ci_lower, ci_upper),
        n = n,
        method = "Parent-offspring regression (single parent)"
    )
end

"""
    heritability_midparent(mother::AbstractVector{<:Real},
                          father::AbstractVector{<:Real},
                          offspring::AbstractVector{<:Real}) -> NamedTuple

Estimate heritability from mid-parent offspring regression.

# Arguments
- `mother`: Phenotypic values of mothers
- `father`: Phenotypic values of fathers
- `offspring`: Phenotypic values of offspring

# Returns
Named tuple with heritability estimate and statistics

# Mathematical Background
The mid-parent value is: MP = (Mother + Father) / 2

For mid-parent regression:
    Cov(Offspring, MidParent) = 0.5 × σ²_A
    Var(MidParent) = 0.5 × σ²_P  (assuming assortative mating is absent)

Therefore:
    b = Cov(O, MP) / Var(MP) = h²

# Reference
Xu (2022), Section 4.2
"""
function heritability_midparent(mother::AbstractVector{<:Real},
                                father::AbstractVector{<:Real},
                                offspring::AbstractVector{<:Real})
    @assert length(mother) == length(father) == length(offspring) "All vectors must have same length"
    n = length(offspring)

    # Mid-parent values
    midparent = (mother .+ father) ./ 2

    # Regression
    cov_om = cov(offspring, midparent)
    var_mp = var(midparent)

    if var_mp == 0
        return (h² = NaN, se = NaN, b = NaN, n = n)
    end

    # For mid-parent regression, b = h²
    b = cov_om / var_mp
    h² = b

    # Standard error
    y_pred = mean(offspring) .+ b .* (midparent .- mean(midparent))
    residuals = offspring .- y_pred
    mse = sum(residuals.^2) / (n - 2)
    se_b = sqrt(mse / (var_mp * (n - 1)))

    return (
        h² = h²,
        se = se_b,
        b = b,
        r = cor(offspring, midparent),
        n = n,
        method = "Mid-parent offspring regression"
    )
end

"""
    heritability_half_sib(sire_means::AbstractVector{<:Real},
                         n_offspring::AbstractVector{<:Integer};
                         total_variance::Real=0.0) -> NamedTuple

Estimate heritability from half-sib analysis (sire model).

# Arguments
- `sire_means`: Mean phenotypic values for each sire's offspring
- `n_offspring`: Number of offspring per sire
- `total_variance`: Total phenotypic variance (if known)

# Returns
Named tuple with heritability estimate from sire variance component

# Mathematical Background
In a half-sib design, offspring of the same sire share 25% of genes.
The among-sire variance component estimates:
    σ²_s = (1/4) × σ²_A

Therefore:
    h² = 4 × σ²_s / σ²_P = 4 × t

where t = σ²_s / (σ²_s + σ²_w) is the intraclass correlation.

This assumes:
- Random mating
- No epistasis or maternal effects
- No environmental covariance among half-sibs

# Reference
Xu (2022), Section 4.3: Analysis of Variance Methods

# Examples
```julia
sire_means = [100.0, 105.0, 98.0, 102.0, 110.0]
n_offspring = [10, 12, 8, 15, 11]
result = heritability_half_sib(sire_means, n_offspring)
```
"""
function heritability_half_sib(sire_means::AbstractVector{<:Real},
                               n_offspring::AbstractVector{<:Integer};
                               total_variance::Real=0.0)
    @assert length(sire_means) == length(n_offspring) "Vectors must have same length"

    n_sires = length(sire_means)
    N = sum(n_offspring)
    n̄ = N / n_sires  # Average offspring per sire

    # Grand mean
    grand_mean = sum(sire_means .* n_offspring) / N

    # Among-sire sum of squares
    SS_sire = sum(n_offspring .* (sire_means .- grand_mean).^2)

    # Expected mean squares
    # MS_sire = σ²_w + n₀ × σ²_s
    # where n₀ ≈ n̄ for balanced designs
    n₀ = n̄ - var(n_offspring) / (N - 1) / n̄  # Correction for unbalanced

    # Mean square among sires
    df_sire = n_sires - 1
    MS_sire = SS_sire / df_sire

    # We need within-sire variance
    # If not provided, estimate from the data (assume MS_within from residual)
    if total_variance > 0
        # Use provided total variance
        # σ²_P ≈ σ²_s + σ²_w
        # Estimate σ²_s from MS_sire
        σ²_w = total_variance * 0.75  # Approximate
        σ²_s = (MS_sire - σ²_w) / n₀
        σ²_s = max(0, σ²_s)
    else
        # Cannot estimate without within-sire data
        @warn "Within-sire variance needed for proper estimation. Using simplified method."
        # Simplified: assume among-sire variance from means
        σ²_s = var(sire_means)
        σ²_w = 3 * σ²_s  # Rough approximation for h² ≈ 0.25
    end

    # Heritability
    σ²_P = σ²_s + σ²_w
    t = σ²_s / σ²_P  # Intraclass correlation
    h² = 4 * t

    # Ensure valid range
    h² = clamp(h², 0.0, 1.0)

    # Standard error (approximate)
    se_t = sqrt(2 * (1 - t)^2 * (1 + (n̄ - 1) * t)^2 / (n̄ * (n̄ - 1) * (n_sires - 1)))
    se_h² = 4 * se_t

    return (
        h² = h²,
        se = se_h²,
        σ²_sire = σ²_s,
        σ²_within = σ²_w,
        intraclass_correlation = t,
        n_sires = n_sires,
        n_offspring = N,
        method = "Half-sib analysis (paternal)"
    )
end

"""
    heritability_full_sib(family_means::AbstractVector{<:Real},
                         n_per_family::AbstractVector{<:Integer};
                         within_family_var::AbstractVector{<:Real}=Float64[]) -> NamedTuple

Estimate heritability from full-sib analysis.

# Arguments
- `family_means`: Mean phenotypic values for each full-sib family
- `n_per_family`: Number of individuals per family
- `within_family_var`: Within-family variance for each family (optional)

# Returns
Named tuple with heritability estimate

# Mathematical Background
Full-sibs share on average 50% of genes, so:
    Cov(FS) = 0.5 × σ²_A + 0.25 × σ²_D + σ²_EC

where σ²_EC is common environmental variance.

The among-family variance component:
    σ²_B = 0.5 × σ²_A + 0.25 × σ²_D + σ²_EC

Upper bound for h²:
    h² ≤ 2 × σ²_B / σ²_P = 2t

This provides an upper bound because it includes dominance and
common environment effects.

# Reference
Xu (2022), Section 4.3
"""
function heritability_full_sib(family_means::AbstractVector{<:Real},
                               n_per_family::AbstractVector{<:Integer};
                               within_family_var::AbstractVector{<:Real}=Float64[])
    @assert length(family_means) == length(n_per_family) "Vectors must have same length"

    n_families = length(family_means)
    N = sum(n_per_family)

    # Grand mean
    grand_mean = sum(family_means .* n_per_family) / N

    # Among-family variance
    ss_between = sum(n_per_family .* (family_means .- grand_mean).^2)
    df_between = n_families - 1
    ms_between = ss_between / df_between

    # Within-family variance
    if length(within_family_var) == n_families
        # Weighted average of within-family variances
        df_within = sum(n_per_family .- 1)
        ss_within = sum((n_per_family .- 1) .* within_family_var)
        ms_within = ss_within / df_within
    else
        # Estimate from between-family variance
        @warn "Within-family variance not provided. Using approximation."
        ms_within = ms_between  # Rough approximation
    end

    # Average family size
    n₀ = (N - sum(n_per_family.^2) / N) / (n_families - 1)

    # Variance components
    σ²_B = (ms_between - ms_within) / n₀
    σ²_B = max(0, σ²_B)
    σ²_W = ms_within

    # Intraclass correlation
    σ²_P = σ²_B + σ²_W
    t = σ²_B / σ²_P

    # Heritability (upper bound for full-sibs)
    h²_upper = 2 * t

    return (
        h²_upper = min(h²_upper, 1.0),
        σ²_between = σ²_B,
        σ²_within = σ²_W,
        intraclass_correlation = t,
        n_families = n_families,
        n_total = N,
        method = "Full-sib analysis (upper bound)",
        note = "Includes dominance and common environment effects"
    )
end

"""
    heritability_regression(y::AbstractVector{<:Real},
                           r::AbstractVector{<:Real};
                           relationship::Symbol=:parent_offspring) -> NamedTuple

General heritability estimation from regression of related individuals.

# Arguments
- `y`: Phenotypic values of one group (e.g., offspring)
- `r`: Phenotypic values of related group (e.g., parents)
- `relationship`: Type of relationship
  - `:parent_offspring`: Single parent and offspring
  - `:midparent`: Mid-parent and offspring
  - `:full_sib`: Full siblings
  - `:half_sib`: Half siblings

# Returns
Named tuple with heritability estimate

# Mathematical Background
The regression coefficient b between relatives is:
    b = Cov(Y, R) / Var(R) = c × σ²_A / σ²_P

where c depends on the relationship:
- Parent-offspring: c = 0.5 → h² = 2b
- Mid-parent: c = 1.0 → h² = b
- Full-sibs: c = 0.5 → h² ≤ 2b
- Half-sibs: c = 0.25 → h² = 4b

# Reference
Xu (2022), Section 4.2-4.3
"""
function heritability_regression(y::AbstractVector{<:Real},
                                 r::AbstractVector{<:Real};
                                 relationship::Symbol=:parent_offspring)
    @assert length(y) == length(r) "Vectors must have same length"

    n = length(y)

    # Regression coefficient
    b = cov(y, r) / var(r)

    # Convert to heritability based on relationship
    multiplier = Dict(
        :parent_offspring => 2.0,
        :midparent => 1.0,
        :full_sib => 2.0,
        :half_sib => 4.0
    )

    if !haskey(multiplier, relationship)
        throw(ArgumentError("Unknown relationship: $relationship"))
    end

    h² = b * multiplier[relationship]
    h² = clamp(h², 0.0, 1.0)

    # Standard error
    y_pred = mean(y) .+ b .* (r .- mean(r))
    residuals = y .- y_pred
    mse = sum(residuals.^2) / (n - 2)
    se_b = sqrt(mse / (var(r) * (n - 1)))
    se_h² = se_b * multiplier[relationship]

    return (
        h² = h²,
        se = se_h²,
        b = b,
        r = cor(y, r),
        n = n,
        relationship = relationship
    )
end

"""
    realized_heritability(R::Real, S::Real) -> Float64

Calculate realized heritability from selection experiment.

# Arguments
- `R`: Observed selection response (change in offspring mean)
- `S`: Selection differential (change in parent mean from population mean)

# Returns
Realized heritability h²_r = R/S

# Mathematical Background
From the breeder's equation: R = h² × S

Therefore, realized heritability is:
    h²_realized = R / S

This provides an empirical estimate that may differ from predicted
heritability due to:
- Genetic drift in small populations
- Epistasis and gene frequency changes
- Environmental correlations
- Maternal effects

# Reference
Xu (2022), Section 4.4: Realized Heritability
"""
function realized_heritability(R::Real, S::Real)
    if S == 0
        return NaN
    end
    return R / S
end

"""
    narrow_sense_heritability(σ²_A::Real, σ²_D::Real, σ²_E::Real) -> Float64

Calculate narrow-sense heritability from variance components.

# Arguments
- `σ²_A`: Additive genetic variance
- `σ²_D`: Dominance variance
- `σ²_E`: Environmental variance

# Returns
Narrow-sense heritability h²

# Reference
Xu (2022), Section 4.1
"""
function narrow_sense_heritability(σ²_A::Real, σ²_D::Real, σ²_E::Real)
    @assert all(≥(0), [σ²_A, σ²_D, σ²_E]) "Variances must be non-negative"

    σ²_P = σ²_A + σ²_D + σ²_E
    return σ²_P > 0 ? σ²_A / σ²_P : 0.0
end

"""
    broad_sense_heritability(σ²_G::Real, σ²_E::Real) -> Float64

Calculate broad-sense heritability (repeatability for clones).

# Arguments
- `σ²_G`: Total genetic variance (additive + dominance + epistasis)
- `σ²_E`: Environmental variance

# Returns
Broad-sense heritability H²

# Mathematical Background
H² = σ²_G / σ²_P = σ²_G / (σ²_G + σ²_E)

This includes all genetic effects and represents the upper bound
of heritability. It equals repeatability for clonal organisms.

# Reference
Xu (2022), Section 4.1
"""
function broad_sense_heritability(σ²_G::Real, σ²_E::Real)
    @assert σ²_G ≥ 0 && σ²_E ≥ 0 "Variances must be non-negative"

    σ²_P = σ²_G + σ²_E
    return σ²_P > 0 ? σ²_G / σ²_P : 0.0
end

"""
    heritability_anova(data::AbstractVector{<:Real},
                      group::AbstractVector{<:Integer};
                      relationship::Symbol=:half_sib) -> NamedTuple

Estimate heritability using one-way ANOVA.

# Arguments
- `data`: Phenotypic values
- `group`: Group (family) identifiers
- `relationship`: Relationship within groups

# Returns
Named tuple with heritability estimate and ANOVA components

# Reference
Xu (2022), Section 4.3
"""
function heritability_anova(data::AbstractVector{<:Real},
                            group::AbstractVector{<:Integer};
                            relationship::Symbol=:half_sib)
    @assert length(data) == length(group) "data and group must have same length"

    unique_groups = sort(unique(group))
    k = length(unique_groups)  # Number of groups
    N = length(data)           # Total sample size

    # Calculate group means and sizes
    group_means = Float64[]
    group_sizes = Int[]

    for g in unique_groups
        idx = group .== g
        push!(group_means, mean(data[idx]))
        push!(group_sizes, sum(idx))
    end

    # Grand mean
    grand_mean = mean(data)

    # Sum of squares
    ss_between = sum(group_sizes .* (group_means .- grand_mean).^2)
    ss_within = sum((data .- [group_means[findfirst(==(g), unique_groups)] for g in group]).^2)
    ss_total = sum((data .- grand_mean).^2)

    # Degrees of freedom
    df_between = k - 1
    df_within = N - k
    df_total = N - 1

    # Mean squares
    ms_between = ss_between / df_between
    ms_within = ss_within / df_within

    # F-statistic
    F = ms_between / ms_within
    p_value = 1 - cdf(FDist(df_between, df_within), F)

    # Variance components
    n₀ = (N - sum(group_sizes.^2) / N) / (k - 1)
    σ²_B = max(0, (ms_between - ms_within) / n₀)
    σ²_W = ms_within

    # Intraclass correlation
    t = σ²_B / (σ²_B + σ²_W)

    # Heritability based on relationship
    multiplier = Dict(
        :half_sib => 4.0,
        :full_sib => 2.0,
        :clone => 1.0
    )

    h² = get(multiplier, relationship, 2.0) * t
    h² = clamp(h², 0.0, 1.0)

    return (
        h² = h²,
        σ²_between = σ²_B,
        σ²_within = σ²_W,
        intraclass_correlation = t,
        F_statistic = F,
        p_value = p_value,
        n_groups = k,
        n_total = N,
        relationship = relationship,
        method = "One-way ANOVA"
    )
end

"""
    heritability_reml(y::AbstractVector{<:Real},
                     Z::AbstractMatrix{<:Real},
                     A::AbstractMatrix{<:Real};
                     X::AbstractMatrix{<:Real}=ones(length(y), 1),
                     maxiter::Int=100,
                     tol::Real=1e-6) -> NamedTuple

Estimate heritability using REML with relationship matrix.

# Arguments
- `y`: Phenotypic values
- `Z`: Design matrix for random effects
- `A`: Relationship matrix
- `X`: Design matrix for fixed effects (default: intercept only)
- `maxiter`: Maximum iterations
- `tol`: Convergence tolerance

# Returns
Named tuple with heritability and variance components

# Reference
Xu (2022), Section 5.3: REML Estimation
"""
function heritability_reml(y::AbstractVector{<:Real},
                           Z::AbstractMatrix{<:Real},
                           A::AbstractMatrix{<:Real};
                           X::AbstractMatrix{<:Real}=ones(length(y), 1),
                           maxiter::Int=100,
                           tol::Real=1e-6)
    n = length(y)

    # Initialize variance components
    σ²_e = var(y) * 0.5
    σ²_a = var(y) * 0.5

    for iter in 1:maxiter
        # Variance ratio
        λ = σ²_e / σ²_a

        # Mixed model equations
        V = Z * A * Z' + λ * I(n)
        V_inv = inv(V)

        # REML estimation
        P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv

        # Update variance components
        σ²_a_new = (y' * P * Z * A * Z' * P * y) / (n - size(X, 2))
        σ²_e_new = (y' * P * y) / (n - size(X, 2)) - σ²_a_new

        σ²_a_new = max(0.001, σ²_a_new[1])
        σ²_e_new = max(0.001, σ²_e_new[1])

        # Check convergence
        if abs(σ²_a_new - σ²_a) < tol && abs(σ²_e_new - σ²_e) < tol
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        h² = h²,
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        σ²_p = σ²_a + σ²_e,
        method = "REML"
    )
end
