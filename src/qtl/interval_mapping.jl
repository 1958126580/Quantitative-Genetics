# ============================================================================
# Interval Mapping for QTL Detection
# From Xu (2022) Quantitative Genetics, Chapter 13-14
#
# Interval mapping uses flanking markers to estimate QTL position and effects
# within marker intervals. This method improves power over single-marker analysis.
# ============================================================================

"""
    IntervalMappingResult

Structure for interval mapping results.
"""
struct IntervalMappingResult
    positions::Vector{Float64}
    LOD::Vector{Float64}
    effect_a::Vector{Float64}
    effect_d::Vector{Float64}
    variance_explained::Vector{Float64}
    peak_position::Float64
    peak_LOD::Float64
    peak_effect_a::Float64
    peak_effect_d::Float64
    threshold::Float64
    significant::Bool
end

"""
    interval_mapping(y::AbstractVector{<:Real},
                    genotypes::AbstractMatrix{<:Integer},
                    positions::AbstractVector{<:Real};
                    step::Real=1.0,
                    model::Symbol=:full,
                    population::Symbol=:F2) -> IntervalMappingResult

Perform interval mapping for QTL detection.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Marker genotype matrix
- `positions`: Marker positions (cM)
- `step`: Step size for scanning (cM)
- `model`: Genetic model (:additive, :dominant, :full)
- `population`: Population type (:F2, :BC, :RIL)

# Returns
IntervalMappingResult with LOD profile

# Mathematical Background
Interval mapping (Lander & Botstein 1989) uses flanking markers M₁ and M₂
to infer QTL genotype probabilities:

    P(QQ|M₁M₂) = P(M₁M₂|QQ) × P(QQ) / P(M₁M₂)

The likelihood for individual i:
    L_i = Σ_Q P(Q|M₁ᵢM₂ᵢ) × φ((yᵢ - μ_Q) / σ)

where φ is the normal density and μ_Q depends on QTL genotype.

LOD score:
    LOD = log₁₀(L_QTL / L_null)

# Reference
Xu (2022), Section 13.4: Interval Mapping
Lander & Botstein (1989)

# Examples
```julia
result = interval_mapping(y, genotypes, positions, step=0.5)
plot(result.positions, result.LOD)
```
"""
function interval_mapping(y::AbstractVector{<:Real},
                          genotypes::AbstractMatrix{<:Integer},
                          positions::AbstractVector{<:Real};
                          step::Real=1.0,
                          model::Symbol=:full,
                          population::Symbol=:F2)
    n, m = size(genotypes)
    @assert length(y) == n "Dimensions must match"
    @assert length(positions) == m "Positions must match markers"
    @assert m >= 2 "Need at least 2 markers"

    y_f = Float64.(y)
    y_mean = mean(y_f)
    y_var = var(y_f)

    # Sort markers by position
    order = sortperm(positions)
    positions_sorted = positions[order]
    genotypes_sorted = genotypes[:, order]

    # Create scanning positions
    pos_min = positions_sorted[1]
    pos_max = positions_sorted[end]
    scan_positions = collect(pos_min:step:pos_max)

    # Storage for results
    LOD_values = Float64[]
    effect_a_values = Float64[]
    effect_d_values = Float64[]
    var_explained = Float64[]

    for pos in scan_positions
        # Find flanking markers
        left_idx = findlast(positions_sorted .<= pos)
        right_idx = findfirst(positions_sorted .> pos)

        if isnothing(left_idx)
            left_idx = 1
        end
        if isnothing(right_idx)
            right_idx = m
        end

        # Get flanking marker genotypes
        geno_left = genotypes_sorted[:, left_idx]
        geno_right = genotypes_sorted[:, right_idx]

        # Distances
        if left_idx == right_idx
            # At marker position
            result = _im_at_marker(y_f, geno_left, model, population)
        else
            pos_left = positions_sorted[left_idx]
            pos_right = positions_sorted[right_idx]

            d_left = (pos - pos_left) / 100  # Convert cM to Morgans
            d_right = (pos_right - pos) / 100

            result = _im_between_markers(y_f, geno_left, geno_right,
                                        d_left, d_right, model, population)
        end

        push!(LOD_values, result.LOD)
        push!(effect_a_values, result.effect_a)
        push!(effect_d_values, result.effect_d)
        push!(var_explained, result.var_explained)
    end

    # Find peak
    peak_idx = argmax(LOD_values)
    peak_position = scan_positions[peak_idx]
    peak_LOD = LOD_values[peak_idx]
    peak_effect_a = effect_a_values[peak_idx]
    peak_effect_d = effect_d_values[peak_idx]

    # Approximate significance threshold (LOD = 3 for genome-wide)
    threshold = 3.0
    significant = peak_LOD >= threshold

    return IntervalMappingResult(
        scan_positions,
        LOD_values,
        effect_a_values,
        effect_d_values,
        var_explained,
        peak_position,
        peak_LOD,
        peak_effect_a,
        peak_effect_d,
        threshold,
        significant
    )
end

"""
    _im_at_marker(y::AbstractVector{Float64},
                  genotype::AbstractVector{<:Integer},
                  model::Symbol, population::Symbol) -> NamedTuple

Internal function for interval mapping at a marker position.
"""
function _im_at_marker(y::AbstractVector{Float64},
                       genotype::AbstractVector{<:Integer},
                       model::Symbol, population::Symbol)
    valid = genotype .>= 0
    y_valid = y[valid]
    g_valid = genotype[valid]
    n = length(y_valid)

    if n < 10
        return (LOD=0.0, effect_a=0.0, effect_d=0.0, var_explained=0.0)
    end

    # Null model
    ss_null = sum((y_valid .- mean(y_valid)).^2)

    # Build design matrix
    if population == :BC
        # Backcross: only additive
        X_a = Float64.(g_valid)
        X = hcat(ones(n), X_a)
        n_params = 2
    elseif population == :RIL
        # RIL: only additive (no heterozygotes)
        X_a = Float64.(g_valid)
        X = hcat(ones(n), X_a)
        n_params = 2
    else  # F2
        if model == :additive
            X_a = Float64.(g_valid) .- 1.0
            X = hcat(ones(n), X_a)
            n_params = 2
        elseif model == :dominant
            X_d = Float64.(g_valid .== 1)
            X = hcat(ones(n), X_d)
            n_params = 2
        else  # Full
            X_a = Float64.(g_valid) .- 1.0
            X_d = Float64.(g_valid .== 1)
            X = hcat(ones(n), X_a, X_d)
            n_params = 3
        end
    end

    # Fit model
    β = X \ y_valid
    residuals = y_valid - X * β
    ss_full = sum(residuals.^2)

    # LOD score
    if ss_full > 0 && ss_null > ss_full
        LOD = (n/2) * log10(ss_null / ss_full)
    else
        LOD = 0.0
    end

    # Extract effects
    if n_params == 2
        effect_a = β[2]
        effect_d = 0.0
    else
        effect_a = β[2]
        effect_d = β[3]
    end

    # Variance explained
    var_explained = 1 - ss_full / ss_null

    return (LOD=LOD, effect_a=effect_a, effect_d=effect_d,
            var_explained=var_explained)
end

"""
    _im_between_markers(y::AbstractVector{Float64},
                        geno_left::AbstractVector{<:Integer},
                        geno_right::AbstractVector{<:Integer},
                        d_left::Real, d_right::Real,
                        model::Symbol, population::Symbol) -> NamedTuple

Internal function for interval mapping between markers using EM algorithm.
"""
function _im_between_markers(y::AbstractVector{Float64},
                              geno_left::AbstractVector{<:Integer},
                              geno_right::AbstractVector{<:Integer},
                              d_left::Real, d_right::Real,
                              model::Symbol, population::Symbol)
    valid = (geno_left .>= 0) .& (geno_right .>= 0)
    y_valid = y[valid]
    g_left = geno_left[valid]
    g_right = geno_right[valid]
    n = length(y_valid)

    if n < 10
        return (LOD=0.0, effect_a=0.0, effect_d=0.0, var_explained=0.0)
    end

    # Recombination fractions
    r_left = haldane_recombination(d_left)
    r_right = haldane_recombination(d_right)
    r_total = haldane_recombination(d_left + d_right)

    # Calculate QTL genotype probabilities given flanking markers
    prob_QQ = _qtl_genotype_probabilities(g_left, g_right, r_left, r_right,
                                          r_total, population)

    # EM algorithm for parameter estimation
    # Initialize
    μ_0 = mean(y_valid[g_left .== 0])
    μ_1 = mean(y_valid[g_left .== 1])
    μ_2 = mean(y_valid[g_left .== 2])

    if isnan(μ_0) μ_0 = mean(y_valid) end
    if isnan(μ_1) μ_1 = mean(y_valid) end
    if isnan(μ_2) μ_2 = mean(y_valid) end

    σ² = var(y_valid)

    # EM iterations
    for _ in 1:20
        # E-step: posterior probabilities
        posterior = zeros(n, 3)
        for i in 1:n
            for q in 0:2
                μ_q = q == 0 ? μ_0 : (q == 1 ? μ_1 : μ_2)
                likelihood = exp(-0.5 * (y_valid[i] - μ_q)^2 / σ²)
                posterior[i, q+1] = prob_QQ[i, q+1] * likelihood
            end
            posterior[i, :] ./= sum(posterior[i, :])
        end

        # M-step: update parameters
        n_0 = sum(posterior[:, 1])
        n_1 = sum(posterior[:, 2])
        n_2 = sum(posterior[:, 3])

        μ_0_new = sum(posterior[:, 1] .* y_valid) / n_0
        μ_1_new = sum(posterior[:, 2] .* y_valid) / n_1
        μ_2_new = sum(posterior[:, 3] .* y_valid) / n_2

        σ²_new = 0.0
        for i in 1:n
            for q in 0:2
                μ_q = q == 0 ? μ_0_new : (q == 1 ? μ_1_new : μ_2_new)
                σ²_new += posterior[i, q+1] * (y_valid[i] - μ_q)^2
            end
        end
        σ²_new /= n

        # Convergence check
        if abs(μ_0_new - μ_0) + abs(μ_1_new - μ_1) + abs(μ_2_new - μ_2) < 1e-6
            break
        end

        μ_0, μ_1, μ_2, σ² = μ_0_new, μ_1_new, μ_2_new, σ²_new
    end

    # Calculate LOD score
    # Null likelihood
    μ_null = mean(y_valid)
    σ²_null = var(y_valid)
    ll_null = -0.5 * n * log(2π * σ²_null) - 0.5 * sum((y_valid .- μ_null).^2) / σ²_null

    # QTL likelihood
    ll_qtl = 0.0
    for i in 1:n
        li = 0.0
        for q in 0:2
            μ_q = q == 0 ? μ_0 : (q == 1 ? μ_1 : μ_2)
            li += prob_QQ[i, q+1] * exp(-0.5 * (y_valid[i] - μ_q)^2 / σ²)
        end
        ll_qtl += log(li) - 0.5 * log(2π * σ²)
    end

    LOD = (ll_qtl - ll_null) / log(10)
    LOD = max(0.0, LOD)

    # Genetic effects
    effect_a = (μ_2 - μ_0) / 2
    effect_d = μ_1 - (μ_0 + μ_2) / 2

    # Variance explained
    var_explained = 1 - σ² / σ²_null

    return (LOD=LOD, effect_a=effect_a, effect_d=effect_d,
            var_explained=var_explained)
end

"""
    _qtl_genotype_probabilities(g_left::AbstractVector{<:Integer},
                                g_right::AbstractVector{<:Integer},
                                r_left::Real, r_right::Real, r_total::Real,
                                population::Symbol) -> Matrix{Float64}

Calculate QTL genotype probabilities given flanking marker genotypes.

# Returns
n × 3 matrix of P(QTL=0|markers), P(QTL=1|markers), P(QTL=2|markers)
"""
function _qtl_genotype_probabilities(g_left::AbstractVector{<:Integer},
                                     g_right::AbstractVector{<:Integer},
                                     r_left::Real, r_right::Real, r_total::Real,
                                     population::Symbol)
    n = length(g_left)
    prob = zeros(n, 3)

    if population == :BC
        # Backcross
        for i in 1:n
            if g_left[i] == 0 && g_right[i] == 0
                # Both homozygous
                prob[i, 1] = (1 - r_left) * (1 - r_right) / (1 - r_total)
                prob[i, 2] = r_left * r_right / (1 - r_total)
            elseif g_left[i] == 1 && g_right[i] == 1
                prob[i, 1] = r_left * r_right / r_total
                prob[i, 2] = (1 - r_left) * (1 - r_right) / r_total
            elseif g_left[i] == 0 && g_right[i] == 1
                prob[i, 1] = (1 - r_left) * r_right / 0.5
                prob[i, 2] = r_left * (1 - r_right) / 0.5
            else
                prob[i, 1] = r_left * (1 - r_right) / 0.5
                prob[i, 2] = (1 - r_left) * r_right / 0.5
            end
            prob[i, 3] = 0.0  # No QQ genotype in BC
        end
    else  # F2
        # F2 probabilities (simplified)
        for i in 1:n
            # Use conditional probabilities
            p_left = _conditional_prob_F2(g_left[i], r_left)
            p_right = _conditional_prob_F2(g_right[i], r_right)

            for q in 0:2
                prob[i, q+1] = p_left[q+1] * p_right[q+1]
            end
            prob[i, :] ./= sum(prob[i, :])
        end
    end

    return prob
end

"""
    _conditional_prob_F2(genotype::Integer, r::Real) -> Vector{Float64}

Calculate conditional probability of QTL genotype given marker genotype in F2.
"""
function _conditional_prob_F2(genotype::Integer, r::Real)
    prob = zeros(3)

    if genotype == 0  # Marker = AA
        prob[1] = (1 - r)^2
        prob[2] = 2 * r * (1 - r)
        prob[3] = r^2
    elseif genotype == 1  # Marker = Aa
        prob[1] = r * (1 - r)
        prob[2] = (1 - r)^2 + r^2
        prob[3] = r * (1 - r)
    else  # Marker = aa
        prob[1] = r^2
        prob[2] = 2 * r * (1 - r)
        prob[3] = (1 - r)^2
    end

    return prob / sum(prob)
end

"""
    confidence_interval(result::IntervalMappingResult;
                       LOD_drop::Real=1.5) -> Tuple{Float64, Float64}

Calculate confidence interval for QTL position using LOD drop method.

# Arguments
- `result`: IntervalMappingResult
- `LOD_drop`: LOD score drop from peak (1.5 ≈ 95% CI, 1.0 ≈ 90% CI)

# Returns
Tuple of (lower bound, upper bound) in cM

# Mathematical Background
The LOD-1.5 support interval is commonly used as an approximate 95%
confidence interval for QTL position.

# Reference
Xu (2022), Section 13.4
Lander & Botstein (1989)
"""
function confidence_interval(result::IntervalMappingResult;
                             LOD_drop::Real=1.5)
    peak_LOD = result.peak_LOD
    threshold = peak_LOD - LOD_drop

    # Find positions where LOD crosses threshold
    positions = result.positions
    LOD = result.LOD

    # Find left bound
    peak_idx = argmax(LOD)
    left_idx = peak_idx
    for i in peak_idx:-1:1
        if LOD[i] < threshold
            left_idx = i
            break
        end
    end

    # Find right bound
    right_idx = peak_idx
    for i in peak_idx:length(LOD)
        if LOD[i] < threshold
            right_idx = i
            break
        end
    end

    return (positions[left_idx], positions[right_idx])
end

"""
    multiple_interval_mapping(y::AbstractVector{<:Real},
                             genotypes::AbstractMatrix{<:Integer},
                             positions::AbstractVector{<:Real};
                             max_qtl::Int=5,
                             step::Real=2.0) -> Vector{NamedTuple}

Multiple interval mapping for detecting multiple QTLs.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Marker genotype matrix
- `positions`: Marker positions
- `max_qtl`: Maximum number of QTLs to detect
- `step`: Step size for scanning

# Returns
Vector of detected QTLs with positions and effects

# Mathematical Background
MIM extends interval mapping by:
1. Fitting multiple QTLs simultaneously
2. Using model selection (BIC) to choose number of QTLs
3. Iteratively searching for additional QTLs

Model: y = μ + Σⱼ aⱼXₐⱼ + Σⱼ dⱼXdⱼ + e

# Reference
Xu (2022), Section 14.2
Kao et al. (1999)
"""
function multiple_interval_mapping(y::AbstractVector{<:Real},
                                   genotypes::AbstractMatrix{<:Integer},
                                   positions::AbstractVector{<:Real};
                                   max_qtl::Int=5,
                                   step::Real=2.0)
    n = length(y)
    y_f = Float64.(y)

    detected_qtls = NamedTuple[]
    residuals = copy(y_f)

    for q in 1:max_qtl
        # Scan for next QTL using residuals
        result = interval_mapping(residuals, genotypes, positions, step=step)

        if !result.significant || result.peak_LOD < 3.0
            break
        end

        # Add QTL to list
        push!(detected_qtls, (
            position = result.peak_position,
            LOD = result.peak_LOD,
            effect_a = result.peak_effect_a,
            effect_d = result.peak_effect_d
        ))

        # Update residuals by fitting current QTL
        # Find closest marker
        closest_idx = argmin(abs.(positions .- result.peak_position))
        geno = Float64.(genotypes[:, closest_idx])
        valid = genotypes[:, closest_idx] .>= 0

        # Regress out effect
        X = hcat(ones(n), geno .- 1.0)
        β = X[valid, :] \ residuals[valid]
        residuals = residuals - X * β
        residuals[.!valid] .= mean(residuals[valid])
    end

    return detected_qtls
end

"""
    permutation_threshold(y::AbstractVector{<:Real},
                         genotypes::AbstractMatrix{<:Integer},
                         positions::AbstractVector{<:Real};
                         n_perm::Int=1000,
                         alpha::Real=0.05,
                         step::Real=2.0) -> Float64

Calculate significance threshold via permutation testing.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Marker genotype matrix
- `positions`: Marker positions
- `n_perm`: Number of permutations
- `alpha`: Significance level
- `step`: Step size for scanning

# Returns
LOD threshold for significance

# Mathematical Background
Permutation testing maintains the genotype structure while breaking
the phenotype-genotype relationship under the null hypothesis.

The threshold is the (1-α) quantile of the distribution of maximum
LOD scores under the null.

# Reference
Xu (2022), Section 13.5
Churchill & Doerge (1994)
"""
function permutation_threshold(y::AbstractVector{<:Real},
                               genotypes::AbstractMatrix{<:Integer},
                               positions::AbstractVector{<:Real};
                               n_perm::Int=1000,
                               alpha::Real=0.05,
                               step::Real=2.0)
    n = length(y)
    max_LODs = Float64[]

    for _ in 1:n_perm
        # Permute phenotypes
        y_perm = y[randperm(n)]

        # Run interval mapping
        result = interval_mapping(y_perm, genotypes, positions, step=step)
        push!(max_LODs, maximum(result.LOD))
    end

    # Calculate threshold
    sort!(max_LODs)
    threshold_idx = ceil(Int, n_perm * (1 - alpha))
    threshold_idx = min(threshold_idx, n_perm)

    return max_LODs[threshold_idx]
end
