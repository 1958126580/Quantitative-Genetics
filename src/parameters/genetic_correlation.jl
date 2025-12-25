# ============================================================================
# Genetic Correlation Estimation
# From Xu (2022) Quantitative Genetics, Chapter 6
#
# Genetic correlations arise from pleiotropy (one gene affecting multiple
# traits) and linkage (genes affecting different traits located close
# together on chromosomes). They are crucial for predicting correlated
# responses to selection.
# ============================================================================

"""
    genetic_correlation(σ_A_xy::Real, σ²_A_x::Real, σ²_A_y::Real) -> Float64

Calculate genetic correlation from additive genetic variances and covariance.

# Arguments
- `σ_A_xy`: Additive genetic covariance between traits X and Y
- `σ²_A_x`: Additive genetic variance for trait X
- `σ²_A_y`: Additive genetic variance for trait Y

# Returns
Genetic correlation r_A

# Mathematical Background
The genetic correlation is:
    r_A = σ_A(X,Y) / √(σ²_A(X) × σ²_A(Y))

It represents the expected correlation between breeding values for
two traits. Values range from -1 to +1.

Causes:
1. Pleiotropy: Single genes affecting both traits
2. Linkage disequilibrium: Genes for different traits in LD

# Reference
Xu (2022), Section 6.1: Definition of Genetic Correlation

# Examples
```julia
r_A = genetic_correlation(15.0, 25.0, 36.0)  # r_A = 0.5
```
"""
function genetic_correlation(σ_A_xy::Real, σ²_A_x::Real, σ²_A_y::Real)
    @assert σ²_A_x ≥ 0 && σ²_A_y ≥ 0 "Variances must be non-negative"

    if σ²_A_x == 0 || σ²_A_y == 0
        return NaN
    end

    r_A = σ_A_xy / sqrt(σ²_A_x * σ²_A_y)

    # Ensure valid range (can exceed ±1 due to sampling error)
    return clamp(r_A, -1.0, 1.0)
end

"""
    phenotypic_correlation(x::AbstractVector{<:Real},
                          y::AbstractVector{<:Real}) -> NamedTuple

Calculate phenotypic correlation between two traits.

# Arguments
- `x`: Phenotypic values for trait X
- `y`: Phenotypic values for trait Y

# Returns
Named tuple with correlation and statistics

# Mathematical Background
The phenotypic correlation combines genetic and environmental correlations:
    r_P = h_x × h_y × r_A + e_x × e_y × r_E

where:
- h = √h² (square root of heritability)
- e = √(1-h²) (square root of environmental proportion)
- r_A = genetic correlation
- r_E = environmental correlation

# Reference
Xu (2022), Section 6.1
"""
function phenotypic_correlation(x::AbstractVector{<:Real},
                                y::AbstractVector{<:Real})
    @assert length(x) == length(y) "Vectors must have same length"
    n = length(x)

    r = cor(x, y)

    # Standard error
    se = sqrt((1 - r^2) / (n - 2))

    # t-test for significance
    t_stat = r * sqrt(n - 2) / sqrt(1 - r^2)
    p_value = 2 * (1 - cdf(TDist(n - 2), abs(t_stat)))

    # Confidence interval using Fisher's z-transformation
    z = atanh(r)  # Fisher's z
    se_z = 1 / sqrt(n - 3)
    z_lower = z - 1.96 * se_z
    z_upper = z + 1.96 * se_z
    ci_lower = tanh(z_lower)
    ci_upper = tanh(z_upper)

    return (
        r = r,
        se = se,
        ci_95 = (ci_lower, ci_upper),
        t_statistic = t_stat,
        p_value = p_value,
        n = n,
        significant = p_value < 0.05
    )
end

"""
    environmental_correlation(r_P::Real, r_A::Real, h²_x::Real, h²_y::Real) -> Float64

Calculate environmental correlation from phenotypic and genetic correlations.

# Arguments
- `r_P`: Phenotypic correlation
- `r_A`: Genetic correlation
- `h²_x`: Heritability of trait X
- `h²_y`: Heritability of trait Y

# Returns
Environmental correlation r_E

# Mathematical Background
From the decomposition:
    r_P = h_x × h_y × r_A + e_x × e_y × r_E

Solving for r_E:
    r_E = (r_P - h_x × h_y × r_A) / (e_x × e_y)

where e = √(1 - h²).

# Reference
Xu (2022), Section 6.1
"""
function environmental_correlation(r_P::Real, r_A::Real, h²_x::Real, h²_y::Real)
    @assert 0 ≤ h²_x ≤ 1 && 0 ≤ h²_y ≤ 1 "Heritabilities must be between 0 and 1"
    @assert -1 ≤ r_P ≤ 1 && -1 ≤ r_A ≤ 1 "Correlations must be between -1 and 1"

    h_x = sqrt(h²_x)
    h_y = sqrt(h²_y)
    e_x = sqrt(1 - h²_x)
    e_y = sqrt(1 - h²_y)

    if e_x == 0 || e_y == 0
        return NaN  # No environmental component
    end

    r_E = (r_P - h_x * h_y * r_A) / (e_x * e_y)

    return clamp(r_E, -1.0, 1.0)
end

"""
    genetic_covariance(data_x::AbstractVector{<:Real},
                      data_y::AbstractVector{<:Real},
                      group::AbstractVector{<:Integer};
                      relationship::Symbol=:half_sib) -> NamedTuple

Estimate genetic covariance between two traits.

# Arguments
- `data_x`: Phenotypic values for trait X
- `data_y`: Phenotypic values for trait Y
- `group`: Group (family) identifiers
- `relationship`: Type of relationship within groups

# Returns
Named tuple with genetic covariance and correlation

# Mathematical Background
For half-sibs:
    Cov_B(X, Y) = 0.25 × σ_A(X, Y)
    σ_A(X, Y) = 4 × Cov_B(X, Y)

The genetic correlation is:
    r_A = σ_A(X, Y) / √(σ²_A(X) × σ²_A(Y))

# Reference
Xu (2022), Section 6.2: Estimation from Family Data
"""
function genetic_covariance(data_x::AbstractVector{<:Real},
                            data_y::AbstractVector{<:Real},
                            group::AbstractVector{<:Integer};
                            relationship::Symbol=:half_sib)
    @assert length(data_x) == length(data_y) == length(group)

    unique_groups = sort(unique(group))
    k = length(unique_groups)
    N = length(data_x)

    # Calculate group means
    means_x = Float64[]
    means_y = Float64[]
    group_sizes = Int[]

    for g in unique_groups
        idx = group .== g
        push!(means_x, mean(data_x[idx]))
        push!(means_y, mean(data_y[idx]))
        push!(group_sizes, sum(idx))
    end

    # Grand means
    grand_mean_x = mean(data_x)
    grand_mean_y = mean(data_y)

    # Between-group covariance (ANOVA-based)
    n₀ = (N - sum(group_sizes.^2) / N) / (k - 1)

    # Cross-products
    sp_between = sum(group_sizes .* (means_x .- grand_mean_x) .* (means_y .- grand_mean_y))
    cp_between = sp_between / (k - 1)

    # Within-group cross-products
    sp_within = 0.0
    for g in unique_groups
        idx = group .== g
        sp_within += sum((data_x[idx] .- means_x[findfirst(==(g), unique_groups)]) .*
                        (data_y[idx] .- means_y[findfirst(==(g), unique_groups)]))
    end
    cp_within = sp_within / (N - k)

    # Covariance components
    cov_B = (cp_between - cp_within) / n₀
    cov_W = cp_within

    # Genetic covariance based on relationship
    multiplier = Dict(:half_sib => 4.0, :full_sib => 2.0)
    m = get(multiplier, relationship, 4.0)
    σ_A_xy = m * cov_B

    # Also estimate genetic variances for correlation
    result_x = heritability_anova(data_x, group, relationship=relationship)
    result_y = heritability_anova(data_y, group, relationship=relationship)

    σ²_A_x = result_x.σ²_between * m
    σ²_A_y = result_y.σ²_between * m

    # Genetic correlation
    r_A = genetic_correlation(σ_A_xy, σ²_A_x, σ²_A_y)

    # Phenotypic correlation
    r_P = cor(data_x, data_y)

    return (
        σ_A_xy = σ_A_xy,
        σ²_A_x = σ²_A_x,
        σ²_A_y = σ²_A_y,
        r_A = r_A,
        r_P = r_P,
        cov_between = cov_B,
        cov_within = cov_W,
        n_groups = k,
        n_total = N,
        relationship = relationship
    )
end

"""
    correlated_response(h²_x::Real, h²_y::Real, r_A::Real,
                       i_x::Real, σ_P_y::Real) -> Float64

Calculate correlated response in trait Y when selecting on trait X.

# Arguments
- `h²_x`: Heritability of selected trait X
- `h²_y`: Heritability of correlated trait Y
- `r_A`: Genetic correlation between X and Y
- `i_x`: Selection intensity applied to trait X
- `σ_P_y`: Phenotypic standard deviation of trait Y

# Returns
Correlated response CR_Y in trait Y

# Mathematical Background
The correlated response formula:
    CR_Y = i_X × h_X × r_A × h_Y × σ_P(Y)
         = i_X × h_X × r_A × σ_A(Y)

where h = √h² and σ_A = √σ²_A.

# Reference
Xu (2022), Section 6.3: Correlated Response to Selection

# Examples
```julia
# Selecting for growth (X), predicting response in feed efficiency (Y)
CR = correlated_response(0.35, 0.25, 0.4, 1.4, 10.0)
```
"""
function correlated_response(h²_x::Real, h²_y::Real, r_A::Real,
                             i_x::Real, σ_P_y::Real)
    @assert 0 ≤ h²_x ≤ 1 && 0 ≤ h²_y ≤ 1 "Heritabilities must be between 0 and 1"
    @assert -1 ≤ r_A ≤ 1 "Genetic correlation must be between -1 and 1"
    @assert σ_P_y ≥ 0 "Standard deviation must be non-negative"

    h_x = sqrt(h²_x)
    h_y = sqrt(h²_y)

    return i_x * h_x * r_A * h_y * σ_P_y
end

"""
    indirect_selection(h²_x::Real, h²_y::Real, r_A::Real,
                      i_x::Real, i_y::Real) -> NamedTuple

Compare direct vs indirect selection efficiency.

# Arguments
- `h²_x`: Heritability of indirect trait X
- `h²_y`: Heritability of target trait Y
- `r_A`: Genetic correlation between X and Y
- `i_x`: Selection intensity achievable for X
- `i_y`: Selection intensity achievable for Y

# Returns
Named tuple comparing selection strategies

# Mathematical Background
Relative efficiency of indirect selection:
    E = CR_Y / R_Y = (i_X × h_X × r_A) / (i_Y × h_Y)

Indirect selection is preferred when E > 1, which can occur when:
- X has higher heritability than Y
- X allows higher selection intensity (cheaper to measure)
- The genetic correlation is high

# Reference
Xu (2022), Section 6.3
"""
function indirect_selection(h²_x::Real, h²_y::Real, r_A::Real,
                            i_x::Real, i_y::Real)
    h_x = sqrt(h²_x)
    h_y = sqrt(h²_y)

    # Efficiency ratio
    if i_y > 0 && h_y > 0
        efficiency = (i_x * h_x * abs(r_A)) / (i_y * h_y)
    else
        efficiency = Inf
    end

    # Recommendation
    if efficiency > 1
        strategy = "Indirect selection on X is more efficient"
    elseif efficiency > 0.8
        strategy = "Similar efficiency; consider measurement costs"
    else
        strategy = "Direct selection on Y is more efficient"
    end

    return (
        efficiency = efficiency,
        r_A = r_A,
        h_x = h_x,
        h_y = h_y,
        i_x = i_x,
        i_y = i_y,
        strategy = strategy
    )
end

"""
    genetic_correlation_matrix(traits::AbstractMatrix{<:Real},
                              family::AbstractVector{<:Integer};
                              method::Symbol=:anova) -> Matrix{Float64}

Estimate genetic correlation matrix for multiple traits.

# Arguments
- `traits`: Matrix of trait values (individuals × traits)
- `family`: Family identifiers for each individual
- `method`: Estimation method (:anova, :reml)

# Returns
Genetic correlation matrix

# Reference
Xu (2022), Section 6.2
"""
function genetic_correlation_matrix(traits::AbstractMatrix{<:Real},
                                    family::AbstractVector{<:Integer};
                                    method::Symbol=:anova)
    n_traits = size(traits, 2)
    R = zeros(n_traits, n_traits)

    for i in 1:n_traits
        R[i, i] = 1.0
        for j in (i+1):n_traits
            result = genetic_covariance(traits[:, i], traits[:, j], family)
            R[i, j] = result.r_A
            R[j, i] = R[i, j]
        end
    end

    return R
end

"""
    genetic_covariance_matrix(traits::AbstractMatrix{<:Real},
                             family::AbstractVector{<:Integer};
                             relationship::Symbol=:half_sib) -> NamedTuple

Estimate genetic variance-covariance matrix for multiple traits.

# Arguments
- `traits`: Matrix of trait values (individuals × traits)
- `family`: Family identifiers
- `relationship`: Relationship within families

# Returns
Named tuple with G matrix and related statistics

# Reference
Xu (2022), Section 6.2
"""
function genetic_covariance_matrix(traits::AbstractMatrix{<:Real},
                                   family::AbstractVector{<:Integer};
                                   relationship::Symbol=:half_sib)
    n_traits = size(traits, 2)
    G = zeros(n_traits, n_traits)
    P = zeros(n_traits, n_traits)

    # Estimate all pairwise covariances
    for i in 1:n_traits
        result_i = heritability_anova(traits[:, i], family, relationship=relationship)
        multiplier = relationship == :half_sib ? 4.0 : 2.0
        G[i, i] = result_i.σ²_between * multiplier
        P[i, i] = result_i.σ²_between + result_i.σ²_within

        for j in (i+1):n_traits
            result = genetic_covariance(traits[:, i], traits[:, j], family,
                                        relationship=relationship)
            G[i, j] = result.σ_A_xy
            G[j, i] = G[i, j]
            P[i, j] = cov(traits[:, i], traits[:, j])
            P[j, i] = P[i, j]
        end
    end

    # Heritabilities
    h² = diag(G) ./ diag(P)

    # Genetic correlation matrix
    D = Diagonal(1 ./ sqrt.(diag(G)))
    R = D * G * D

    return (
        G = G,
        P = P,
        R = R,
        h² = h²,
        n_traits = n_traits,
        method = "ANOVA-based"
    )
end

"""
    coheritability(σ_A_xy::Real, σ²_P_x::Real, σ²_P_y::Real) -> Float64

Calculate coheritability between two traits.

# Arguments
- `σ_A_xy`: Additive genetic covariance
- `σ²_P_x`: Phenotypic variance of trait X
- `σ²_P_y`: Phenotypic variance of trait Y

# Returns
Coheritability h_xy

# Mathematical Background
Coheritability is defined as:
    h_xy = σ_A(X,Y) / √(σ²_P(X) × σ²_P(Y))

It can be decomposed as:
    h_xy = h_X × r_A × h_Y

where h = √h² and r_A is the genetic correlation.

# Reference
Xu (2022), Section 6.1
"""
function coheritability(σ_A_xy::Real, σ²_P_x::Real, σ²_P_y::Real)
    @assert σ²_P_x > 0 && σ²_P_y > 0 "Phenotypic variances must be positive"

    return σ_A_xy / sqrt(σ²_P_x * σ²_P_y)
end

"""
    selection_index_weights(G::AbstractMatrix{<:Real},
                           P::AbstractMatrix{<:Real},
                           a::AbstractVector{<:Real}) -> Vector{Float64}

Calculate optimal selection index weights.

# Arguments
- `G`: Genetic covariance matrix
- `P`: Phenotypic covariance matrix
- `a`: Economic weights for traits

# Returns
Optimal index weights b

# Mathematical Background
The selection index combines multiple traits to predict aggregate
breeding value. Optimal weights are:

    b = P⁻¹ × G × a

The resulting index is:
    I = b' × y

and correlates optimally with the breeding objective H = a' × g.

# Reference
Xu (2022), Section 6.4: Selection Index
Hazel (1943)
"""
function selection_index_weights(G::AbstractMatrix{<:Real},
                                 P::AbstractMatrix{<:Real},
                                 a::AbstractVector{<:Real})
    @assert size(G) == size(P) "G and P must have same dimensions"
    @assert size(G, 1) == length(a) "Dimensions must match"

    # b = P⁻¹ × G × a
    b = P \ (G * a)

    return b
end

"""
    selection_index_accuracy(b::AbstractVector{<:Real},
                            G::AbstractMatrix{<:Real},
                            P::AbstractMatrix{<:Real},
                            a::AbstractVector{<:Real}) -> Float64

Calculate accuracy of a selection index.

# Arguments
- `b`: Index weights
- `G`: Genetic covariance matrix
- `P`: Phenotypic covariance matrix
- `a`: Economic weights

# Returns
Accuracy (correlation between index and breeding objective)

# Mathematical Background
Index accuracy:
    r_IH = √(b' × G × a / (a' × G × a))

This is the correlation between the index I = b'y and the
breeding objective H = a'g.

# Reference
Xu (2022), Section 6.4
"""
function selection_index_accuracy(b::AbstractVector{<:Real},
                                  G::AbstractMatrix{<:Real},
                                  P::AbstractMatrix{<:Real},
                                  a::AbstractVector{<:Real})
    var_H = a' * G * a
    cov_IH = b' * G * a

    if var_H ≤ 0
        return NaN
    end

    var_I = b' * P * b

    return sqrt(cov_IH^2 / (var_I * var_H))
end
