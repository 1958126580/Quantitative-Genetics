# ============================================================================
# Multiple Testing Correction
# From Xu (2022) Quantitative Genetics, Chapter 15
#
# When testing thousands of markers, multiple testing correction is essential
# to control the false positive rate. This module implements various methods.
# ============================================================================

"""
    bonferroni_correction(p_values::AbstractVector{<:Real};
                         alpha::Real=0.05) -> NamedTuple

Apply Bonferroni correction for multiple testing.

# Arguments
- `p_values`: Vector of p-values
- `alpha`: Family-wise error rate

# Returns
Named tuple with adjusted threshold and significant indices

# Mathematical Background
Bonferroni correction controls the family-wise error rate (FWER):
    α_adjusted = α / m

where m is the number of tests. This is conservative when tests
are correlated.

# Reference
Xu (2022), Section 15.4
"""
function bonferroni_correction(p_values::AbstractVector{<:Real};
                               alpha::Real=0.05)
    valid = .!isnan.(p_values)
    m = sum(valid)

    if m == 0
        return (threshold=0.0, significant=Int[], n_significant=0)
    end

    adjusted_threshold = alpha / m
    significant = findall(p_values .< adjusted_threshold)

    return (
        threshold = adjusted_threshold,
        significant = significant,
        n_significant = length(significant),
        method = :bonferroni
    )
end

"""
    sidak_correction(p_values::AbstractVector{<:Real};
                    alpha::Real=0.05) -> NamedTuple

Apply Šidák correction for multiple testing.

# Arguments
- `p_values`: Vector of p-values
- `alpha`: Family-wise error rate

# Returns
Named tuple with adjusted threshold and significant indices

# Mathematical Background
Šidák correction is slightly less conservative than Bonferroni:
    α_adjusted = 1 - (1 - α)^(1/m)

This assumes independent tests.

# Reference
Xu (2022), Section 15.4
"""
function sidak_correction(p_values::AbstractVector{<:Real};
                          alpha::Real=0.05)
    valid = .!isnan.(p_values)
    m = sum(valid)

    if m == 0
        return (threshold=0.0, significant=Int[], n_significant=0)
    end

    adjusted_threshold = 1 - (1 - alpha)^(1/m)
    significant = findall(p_values .< adjusted_threshold)

    return (
        threshold = adjusted_threshold,
        significant = significant,
        n_significant = length(significant),
        method = :sidak
    )
end

"""
    benjamini_hochberg(p_values::AbstractVector{<:Real};
                      alpha::Real=0.05) -> NamedTuple

Apply Benjamini-Hochberg procedure for FDR control.

# Arguments
- `p_values`: Vector of p-values
- `alpha`: False discovery rate

# Returns
Named tuple with q-values and significant indices

# Mathematical Background
The Benjamini-Hochberg procedure controls the false discovery rate (FDR):

1. Sort p-values: p(1) ≤ p(2) ≤ ... ≤ p(m)
2. Find largest k such that p(k) ≤ k × α / m
3. Reject H(1), ..., H(k)

The q-value for test i is the minimum FDR at which test i would be significant.

# Reference
Xu (2022), Section 15.4
Benjamini & Hochberg (1995)

# Examples
```julia
result = benjamini_hochberg(p_values, alpha=0.05)
significant_markers = result.significant
```
"""
function benjamini_hochberg(p_values::AbstractVector{<:Real};
                            alpha::Real=0.05)
    n = length(p_values)
    valid = .!isnan.(p_values)
    m = sum(valid)

    if m == 0
        return (q_values=fill(NaN, n), significant=Int[], n_significant=0)
    end

    # Get valid p-values and their original indices
    valid_idx = findall(valid)
    p_valid = p_values[valid_idx]

    # Sort p-values
    order = sortperm(p_valid)
    p_sorted = p_valid[order]
    original_idx = valid_idx[order]

    # BH thresholds
    bh_threshold = (1:m) .* alpha ./ m

    # Find significant tests
    below_threshold = p_sorted .<= bh_threshold
    if any(below_threshold)
        k = findlast(below_threshold)
        significant_sorted = original_idx[1:k]
    else
        k = 0
        significant_sorted = Int[]
    end

    # Calculate q-values
    q_values = fill(NaN, n)
    q_sorted = similar(p_sorted)

    # Q-value is the minimum FDR at which test would be called significant
    q_sorted[m] = p_sorted[m]
    for i in (m-1):-1:1
        q_sorted[i] = min(q_sorted[i+1], m * p_sorted[i] / i)
    end
    q_sorted = min.(q_sorted, 1.0)

    # Map back to original order
    for (i, idx) in enumerate(original_idx)
        q_values[idx] = q_sorted[i]
    end

    return (
        q_values = q_values,
        threshold = k > 0 ? p_sorted[k] : 0.0,
        significant = sort(significant_sorted),
        n_significant = length(significant_sorted),
        method = :benjamini_hochberg
    )
end

"""
    benjamini_yekutieli(p_values::AbstractVector{<:Real};
                       alpha::Real=0.05) -> NamedTuple

Apply Benjamini-Yekutieli procedure for FDR control under dependence.

# Arguments
- `p_values`: Vector of p-values
- `alpha`: False discovery rate

# Returns
Named tuple with adjusted threshold and significant indices

# Mathematical Background
The BY procedure controls FDR under arbitrary dependence:
    Threshold = k × α / (m × Σᵢ 1/i)

This is more conservative than BH but valid for dependent tests.

# Reference
Benjamini & Yekutieli (2001)
"""
function benjamini_yekutieli(p_values::AbstractVector{<:Real};
                             alpha::Real=0.05)
    valid = .!isnan.(p_values)
    m = sum(valid)

    if m == 0
        return (threshold=0.0, significant=Int[], n_significant=0)
    end

    # Correction factor for dependence
    c_m = sum(1.0 ./ (1:m))

    # Get valid p-values
    valid_idx = findall(valid)
    p_valid = p_values[valid_idx]

    # Sort
    order = sortperm(p_valid)
    p_sorted = p_valid[order]
    original_idx = valid_idx[order]

    # BY thresholds
    by_threshold = (1:m) .* alpha ./ (m * c_m)

    # Find significant
    below_threshold = p_sorted .<= by_threshold
    if any(below_threshold)
        k = findlast(below_threshold)
        significant = sort(original_idx[1:k])
        threshold = p_sorted[k]
    else
        significant = Int[]
        threshold = 0.0
    end

    return (
        threshold = threshold,
        significant = significant,
        n_significant = length(significant),
        correction_factor = c_m,
        method = :benjamini_yekutieli
    )
end

"""
    storey_qvalue(p_values::AbstractVector{<:Real};
                 lambda::Real=0.5) -> Vector{Float64}

Calculate Storey's q-values with π₀ estimation.

# Arguments
- `p_values`: Vector of p-values
- `lambda`: Tuning parameter for π₀ estimation

# Returns
Vector of q-values

# Mathematical Background
Storey's method estimates the proportion of true nulls π₀:
    π̂₀ = #{p > λ} / ((1 - λ) × m)

Q-values are then:
    q(p) = π₀ × m × p / #{pᵢ ≤ p}

# Reference
Storey & Tibshirani (2003)
"""
function storey_qvalue(p_values::AbstractVector{<:Real};
                       lambda::Real=0.5)
    n = length(p_values)
    valid = .!isnan.(p_values) .& (p_values .>= 0) .& (p_values .<= 1)
    m = sum(valid)

    if m == 0
        return fill(NaN, n)
    end

    valid_idx = findall(valid)
    p_valid = p_values[valid_idx]

    # Estimate π₀
    n_above_lambda = sum(p_valid .> lambda)
    pi0 = n_above_lambda / ((1 - lambda) * m)
    pi0 = min(pi0, 1.0)

    # Sort p-values
    order = sortperm(p_valid)
    p_sorted = p_valid[order]

    # Calculate q-values
    q_sorted = pi0 * m * p_sorted ./ (1:m)

    # Ensure monotonicity
    for i in (m-1):-1:1
        q_sorted[i] = min(q_sorted[i], q_sorted[i+1])
    end
    q_sorted = min.(q_sorted, 1.0)

    # Map back
    q_values = fill(NaN, n)
    for (i, idx) in enumerate(valid_idx)
        rank = findfirst(order .== i)
        q_values[idx] = q_sorted[rank]
    end

    return q_values
end

"""
    effective_number_tests(genotypes::AbstractMatrix{<:Integer};
                          method::Symbol=:galwey) -> Float64

Estimate effective number of independent tests.

# Arguments
- `genotypes`: Genotype matrix
- `method`: Estimation method (:galwey, :li_ji, :cheverud)

# Returns
Effective number of tests

# Mathematical Background
Due to LD, the effective number of independent tests Meff < M.

Galwey method:
    Meff = Σλᵢ × (1 - (λᵢ - 1)² / (Σλⱼ² - 1))

where λᵢ are eigenvalues of the correlation matrix.

# Reference
Galwey (2009), Li & Ji (2005)
"""
function effective_number_tests(genotypes::AbstractMatrix{<:Integer};
                                 method::Symbol=:galwey)
    n, m = size(genotypes)

    # Convert to float and impute missing
    G = Float64.(genotypes)
    for j in 1:m
        valid = genotypes[:, j] .>= 0
        if any(valid) && !all(valid)
            G[.!valid, j] .= mean(G[valid, j])
        end
    end

    # Standardize
    for j in 1:m
        μ = mean(G[:, j])
        σ = std(G[:, j])
        if σ > 0
            G[:, j] = (G[:, j] .- μ) ./ σ
        end
    end

    # Correlation matrix (use subset for efficiency)
    if m > 1000
        sample_cols = sort(randperm(m)[1:1000])
        G_sample = G[:, sample_cols]
        R = cor(G_sample)
        scale_factor = m / 1000
    else
        R = cor(G)
        scale_factor = 1.0
    end

    # Eigenvalues
    eigenvalues = eigvals(Symmetric(R))
    eigenvalues = max.(eigenvalues, 0)  # Ensure non-negative

    if method == :galwey
        # Galwey's method
        sum_lambda = sum(eigenvalues)
        sum_lambda_sq = sum(eigenvalues.^2)

        Meff = 0.0
        for λ in eigenvalues
            if λ > 1
                Meff += 1
            elseif λ > 0
                # Contribution from smaller eigenvalues
                f = (sum_lambda_sq - 1) > 0 ? 1 - (λ - 1)^2 / (sum_lambda_sq - 1) : 0
                Meff += λ * f
            end
        end

        return Meff * scale_factor

    elseif method == :li_ji
        # Li & Ji method
        x = abs.(eigenvalues .- 1)
        Meff = sum(1 ./ (1 .+ x))
        return Meff * scale_factor

    else  # cheverud
        # Cheverud-Nyholt
        m_local = length(eigenvalues)
        var_lambda = var(eigenvalues)
        Meff = 1 + (m_local - 1) * (1 - var_lambda / m_local)
        return Meff * scale_factor
    end
end

"""
    permutation_fwer(p_values::AbstractVector{<:Real},
                    min_p_perm::AbstractVector{<:Real};
                    alpha::Real=0.05) -> NamedTuple

FWER control via permutation-based threshold.

# Arguments
- `p_values`: Observed p-values
- `min_p_perm`: Minimum p-values from each permutation
- `alpha`: Family-wise error rate

# Returns
Named tuple with threshold and significant indices

# Mathematical Background
The permutation-based threshold accounts for the correlation structure:
    Threshold = (1-α) quantile of min(p) distribution

# Reference
Xu (2022), Section 15.4
Churchill & Doerge (1994)
"""
function permutation_fwer(p_values::AbstractVector{<:Real},
                          min_p_perm::AbstractVector{<:Real};
                          alpha::Real=0.05)
    n_perm = length(min_p_perm)

    # Calculate threshold
    sorted_min_p = sort(min_p_perm)
    threshold_idx = ceil(Int, n_perm * alpha)
    threshold = sorted_min_p[threshold_idx]

    significant = findall(p_values .< threshold)

    return (
        threshold = threshold,
        significant = significant,
        n_significant = length(significant),
        n_permutations = n_perm,
        method = :permutation
    )
end

"""
    adjust_p_values(p_values::AbstractVector{<:Real};
                   method::Symbol=:bonferroni) -> Vector{Float64}

Adjust p-values for multiple testing.

# Arguments
- `p_values`: Raw p-values
- `method`: Adjustment method (:bonferroni, :holm, :hochberg, :bh, :by)

# Returns
Adjusted p-values

# Mathematical Background
Different adjustment methods:
- Bonferroni: p_adj = min(m × p, 1)
- Holm: Sequential Bonferroni
- Hochberg: Step-up version of Holm
- BH: Benjamini-Hochberg (q-values)
- BY: Benjamini-Yekutieli

# Reference
Xu (2022), Section 15.4
"""
function adjust_p_values(p_values::AbstractVector{<:Real};
                         method::Symbol=:bonferroni)
    n = length(p_values)
    valid = .!isnan.(p_values)
    m = sum(valid)

    if m == 0
        return copy(Float64.(p_values))
    end

    adjusted = fill(NaN, n)
    valid_idx = findall(valid)
    p_valid = p_values[valid_idx]

    if method == :bonferroni
        # Simple Bonferroni
        adjusted[valid_idx] = min.(p_valid .* m, 1.0)

    elseif method == :holm
        # Holm's step-down
        order = sortperm(p_valid)
        p_sorted = p_valid[order]

        adj_sorted = p_sorted .* (m .- (0:m-1))
        adj_sorted = min.(adj_sorted, 1.0)

        # Enforce monotonicity
        for i in 2:m
            adj_sorted[i] = max(adj_sorted[i], adj_sorted[i-1])
        end

        for (i, idx) in enumerate(valid_idx)
            rank = findfirst(order .== i)
            adjusted[idx] = adj_sorted[rank]
        end

    elseif method == :hochberg
        # Hochberg's step-up
        order = sortperm(p_valid, rev=true)
        p_sorted = p_valid[order]

        adj_sorted = p_sorted .* (1:m)
        adj_sorted = min.(adj_sorted, 1.0)

        # Enforce monotonicity (decreasing)
        for i in 2:m
            adj_sorted[i] = min(adj_sorted[i], adj_sorted[i-1])
        end

        for (i, idx) in enumerate(valid_idx)
            rank = findfirst(order .== i)
            adjusted[idx] = adj_sorted[rank]
        end

    elseif method == :bh
        # Benjamini-Hochberg (q-values)
        result = benjamini_hochberg(p_values)
        adjusted = result.q_values

    elseif method == :by
        # Benjamini-Yekutieli
        c_m = sum(1.0 ./ (1:m))

        order = sortperm(p_valid, rev=true)
        p_sorted = p_valid[order]

        adj_sorted = p_sorted .* m .* c_m ./ (m:-1:1)
        adj_sorted = min.(adj_sorted, 1.0)

        for i in 2:m
            adj_sorted[i] = min(adj_sorted[i], adj_sorted[i-1])
        end

        for (i, idx) in enumerate(valid_idx)
            rank = findfirst(order .== i)
            adjusted[idx] = adj_sorted[rank]
        end
    end

    return adjusted
end

"""
    fdr_level(p_values::AbstractVector{<:Real},
             threshold::Real) -> Float64

Estimate FDR at a given p-value threshold.

# Arguments
- `p_values`: Vector of p-values
- `threshold`: P-value threshold

# Returns
Estimated false discovery rate

# Mathematical Background
FDR estimate:
    FDR̂ = (m × threshold) / R

where R is the number of rejections.

# Reference
Storey & Tibshirani (2003)
"""
function fdr_level(p_values::AbstractVector{<:Real}, threshold::Real)
    valid = .!isnan.(p_values)
    m = sum(valid)
    p_valid = p_values[valid]

    R = sum(p_valid .<= threshold)

    if R == 0
        return 0.0
    end

    # Estimate π₀
    lambda = 0.5
    pi0 = sum(p_valid .> lambda) / ((1 - lambda) * m)
    pi0 = min(pi0, 1.0)

    fdr = pi0 * m * threshold / R
    return min(fdr, 1.0)
end

"""
    local_fdr(p_values::AbstractVector{<:Real};
             n_bins::Int=100) -> Vector{Float64}

Estimate local false discovery rate.

# Arguments
- `p_values`: Vector of p-values
- `n_bins`: Number of bins for density estimation

# Returns
Local FDR for each test

# Mathematical Background
Local FDR is the posterior probability that a specific test is null:
    lfdr(z) = π₀ × f₀(z) / f(z)

where f₀ is the null density and f is the mixture density.

# Reference
Efron (2007)
"""
function local_fdr(p_values::AbstractVector{<:Real};
                   n_bins::Int=100)
    n = length(p_values)
    valid = .!isnan.(p_values) .& (p_values .> 0) .& (p_values .< 1)

    if sum(valid) < 10
        return fill(NaN, n)
    end

    # Convert to z-scores
    z_scores = quantile.(Normal(), 1 .- p_values)

    # Bin-based density estimation
    z_valid = z_scores[valid]
    z_min, z_max = extrema(z_valid)
    bin_edges = range(z_min, z_max, length=n_bins+1)
    bin_centers = (bin_edges[1:end-1] .+ bin_edges[2:end]) ./ 2
    bin_width = bin_edges[2] - bin_edges[1]

    # Count observations in bins
    counts = zeros(n_bins)
    for z in z_valid
        bin = min(n_bins, max(1, floor(Int, (z - z_min) / bin_width) + 1))
        counts[bin] += 1
    end

    # Empirical density
    f_emp = counts ./ (sum(valid) * bin_width)

    # Theoretical null density (standard normal)
    f0 = pdf.(Normal(), bin_centers)

    # Estimate π₀ (proportion of nulls)
    central_bins = findall(abs.(bin_centers) .< 1)
    if length(central_bins) > 0
        pi0 = mean(f_emp[central_bins] ./ f0[central_bins])
        pi0 = clamp(pi0, 0.0, 1.0)
    else
        pi0 = 0.9
    end

    # Calculate local FDR
    lfdr = fill(NaN, n)
    for i in 1:n
        if !valid[i]
            continue
        end

        z = z_scores[i]
        bin = min(n_bins, max(1, floor(Int, (z - z_min) / bin_width) + 1))

        f_null = pdf(Normal(), z)
        f_mixture = max(f_emp[bin], 1e-10)

        lfdr[i] = min(1.0, pi0 * f_null / f_mixture)
    end

    return lfdr
end
