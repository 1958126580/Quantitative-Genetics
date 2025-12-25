# ============================================================================
# Composite Interval Mapping (CIM)
# From Xu (2022) Quantitative Genetics, Chapter 14
#
# CIM improves upon interval mapping by including cofactors (background markers)
# to control for QTLs on other chromosomes, increasing power and precision.
# ============================================================================

"""
    CIMResult

Structure for composite interval mapping results.
"""
struct CIMResult
    positions::Vector{Float64}
    LOD::Vector{Float64}
    effect_a::Vector{Float64}
    effect_d::Vector{Float64}
    cofactors::Vector{Int}
    peak_position::Float64
    peak_LOD::Float64
    peak_effect_a::Float64
    peak_effect_d::Float64
    threshold::Float64
    significant::Bool
end

"""
    composite_interval_mapping(y::AbstractVector{<:Real},
                              genotypes::AbstractMatrix{<:Integer},
                              positions::AbstractVector{<:Real};
                              step::Real=1.0,
                              window::Real=10.0,
                              n_cofactors::Int=5,
                              cofactor_method::Symbol=:forward,
                              model::Symbol=:full) -> CIMResult

Perform composite interval mapping for QTL detection.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Marker genotype matrix
- `positions`: Marker positions (cM)
- `step`: Step size for scanning (cM)
- `window`: Window size around test position to exclude cofactors (cM)
- `n_cofactors`: Maximum number of cofactors
- `cofactor_method`: Method for selecting cofactors (:forward, :backward, :stepwise)
- `model`: Genetic model (:additive, :dominant, :full)

# Returns
CIMResult with LOD profile and cofactors

# Mathematical Background
CIM extends interval mapping by adding background markers as cofactors:

    y = μ + Σᵢ βᵢxᵢ + aX_a + dX_d + e

where xᵢ are cofactor genotypes controlling for other QTLs.

The key improvements over simple interval mapping:
1. Increased statistical power
2. Improved precision of QTL position estimates
3. Reduced bias in effect estimates

# Reference
Xu (2022), Section 14.1: Composite Interval Mapping
Zeng (1994), Jansen (1993)

# Examples
```julia
result = composite_interval_mapping(y, genotypes, positions,
                                    window=10.0, n_cofactors=5)
```
"""
function composite_interval_mapping(y::AbstractVector{<:Real},
                                    genotypes::AbstractMatrix{<:Integer},
                                    positions::AbstractVector{<:Real};
                                    step::Real=1.0,
                                    window::Real=10.0,
                                    n_cofactors::Int=5,
                                    cofactor_method::Symbol=:forward,
                                    model::Symbol=:full)
    n, m = size(genotypes)
    @assert length(y) == n "Dimensions must match"
    @assert length(positions) == m "Positions must match markers"

    y_f = Float64.(y)

    # Select cofactors
    cofactors = select_cofactors(y_f, genotypes, positions,
                                 n_cofactors=n_cofactors,
                                 method=cofactor_method)

    # Sort markers by position
    order = sortperm(positions)
    positions_sorted = positions[order]
    genotypes_sorted = genotypes[:, order]

    # Map cofactor indices to sorted order
    cofactors_sorted = [findfirst(order .== c) for c in cofactors]
    filter!(!isnothing, cofactors_sorted)

    # Create scanning positions
    pos_min = positions_sorted[1]
    pos_max = positions_sorted[end]
    scan_positions = collect(pos_min:step:pos_max)

    # Storage for results
    LOD_values = Float64[]
    effect_a_values = Float64[]
    effect_d_values = Float64[]

    for pos in scan_positions
        # Get cofactors outside window
        active_cofactors = [c for c in cofactors_sorted
                           if abs(positions_sorted[c] - pos) > window]

        # Build cofactor design matrix
        X_cof = ones(n, 1)
        for c in active_cofactors
            geno_c = Float64.(genotypes_sorted[:, c])
            geno_c[genotypes_sorted[:, c] .< 0] .= mean(geno_c[genotypes_sorted[:, c] .>= 0])
            X_cof = hcat(X_cof, geno_c .- 1.0)
        end

        # Find flanking markers
        left_idx = findlast(positions_sorted .<= pos)
        right_idx = findfirst(positions_sorted .> pos)

        if isnothing(left_idx) left_idx = 1 end
        if isnothing(right_idx) right_idx = m end

        # Get test interval genotypes
        if left_idx == right_idx
            # At marker position
            geno_test = genotypes_sorted[:, left_idx]
            result = _cim_at_marker(y_f, geno_test, X_cof, model)
        else
            geno_left = genotypes_sorted[:, left_idx]
            geno_right = genotypes_sorted[:, right_idx]

            d_left = (pos - positions_sorted[left_idx]) / 100
            d_right = (positions_sorted[right_idx] - pos) / 100

            result = _cim_between_markers(y_f, geno_left, geno_right,
                                          d_left, d_right, X_cof, model)
        end

        push!(LOD_values, result.LOD)
        push!(effect_a_values, result.effect_a)
        push!(effect_d_values, result.effect_d)
    end

    # Find peak
    peak_idx = argmax(LOD_values)
    peak_position = scan_positions[peak_idx]
    peak_LOD = LOD_values[peak_idx]
    peak_effect_a = effect_a_values[peak_idx]
    peak_effect_d = effect_d_values[peak_idx]

    threshold = 3.0
    significant = peak_LOD >= threshold

    return CIMResult(
        scan_positions,
        LOD_values,
        effect_a_values,
        effect_d_values,
        cofactors,
        peak_position,
        peak_LOD,
        peak_effect_a,
        peak_effect_d,
        threshold,
        significant
    )
end

"""
    select_cofactors(y::AbstractVector{Float64},
                    genotypes::AbstractMatrix{<:Integer},
                    positions::AbstractVector{<:Real};
                    n_cofactors::Int=5,
                    method::Symbol=:forward) -> Vector{Int}

Select cofactor markers for CIM.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Marker genotype matrix
- `positions`: Marker positions
- `n_cofactors`: Maximum number of cofactors
- `method`: Selection method (:forward, :backward, :stepwise)

# Returns
Vector of selected marker indices

# Mathematical Background
Cofactor selection aims to identify markers linked to QTLs that
explain significant phenotypic variance. Methods:

1. Forward selection: Add markers that most reduce residual variance
2. Backward elimination: Remove markers with smallest effects
3. Stepwise: Combine forward and backward

# Reference
Xu (2022), Section 14.1
"""
function select_cofactors(y::AbstractVector{Float64},
                          genotypes::AbstractMatrix{<:Integer},
                          positions::AbstractVector{<:Real};
                          n_cofactors::Int=5,
                          method::Symbol=:forward)
    n, m = size(genotypes)
    y_f = Float64.(y)

    if method == :forward
        return _forward_selection(y_f, genotypes, n_cofactors)
    elseif method == :backward
        return _backward_elimination(y_f, genotypes, n_cofactors)
    else  # stepwise
        return _stepwise_selection(y_f, genotypes, n_cofactors)
    end
end

"""
    _forward_selection(y::AbstractVector{Float64},
                       genotypes::AbstractMatrix{<:Integer},
                       max_cofactors::Int) -> Vector{Int}

Forward selection of cofactors.
"""
function _forward_selection(y::AbstractVector{Float64},
                            genotypes::AbstractMatrix{<:Integer},
                            max_cofactors::Int)
    n, m = size(genotypes)
    selected = Int[]
    available = collect(1:m)

    residuals = y .- mean(y)
    threshold_p = 0.05

    for _ in 1:max_cofactors
        best_marker = 0
        best_F = 0.0
        best_p = 1.0

        for j in available
            if j in selected
                continue
            end

            geno = Float64.(genotypes[:, j])
            valid = genotypes[:, j] .>= 0

            if sum(valid) < 20 || var(geno[valid]) < 1e-10
                continue
            end

            # Test marker effect
            X = hcat(ones(n), geno .- mean(geno[valid]))
            β = X[valid, :] \ residuals[valid]
            y_pred = X[valid, :] * β
            ss_res = sum((residuals[valid] - y_pred).^2)
            ss_null = sum(residuals[valid].^2)

            df1 = 1
            df2 = sum(valid) - 2

            if ss_res < ss_null && df2 > 0
                F_stat = ((ss_null - ss_res) / df1) / (ss_res / df2)
                p_val = 1 - cdf(FDist(df1, df2), F_stat)

                if F_stat > best_F
                    best_marker = j
                    best_F = F_stat
                    best_p = p_val
                end
            end
        end

        if best_p > threshold_p || best_marker == 0
            break
        end

        push!(selected, best_marker)
        filter!(x -> x != best_marker, available)

        # Update residuals
        geno = Float64.(genotypes[:, best_marker])
        valid = genotypes[:, best_marker] .>= 0
        X = hcat(ones(n), geno .- mean(geno[valid]))
        β = X[valid, :] \ residuals[valid]
        residuals = residuals - X * β
    end

    return selected
end

"""
    _backward_elimination(y::AbstractVector{Float64},
                          genotypes::AbstractMatrix{<:Integer},
                          target_cofactors::Int) -> Vector{Int}

Backward elimination of cofactors.
"""
function _backward_elimination(y::AbstractVector{Float64},
                               genotypes::AbstractMatrix{<:Integer},
                               target_cofactors::Int)
    n, m = size(genotypes)

    # Start with markers showing significant effects
    initial = _forward_selection(y, genotypes, min(m, target_cofactors * 2))

    if length(initial) <= target_cofactors
        return initial
    end

    selected = copy(initial)
    threshold_p = 0.05

    while length(selected) > target_cofactors
        worst_marker = 0
        worst_p = 0.0

        # Build full model
        X_full = ones(n, 1)
        for j in selected
            geno = Float64.(genotypes[:, j])
            geno[genotypes[:, j] .< 0] .= mean(geno[genotypes[:, j] .>= 0])
            X_full = hcat(X_full, geno .- 1.0)
        end

        β_full = X_full \ y
        residuals_full = y - X_full * β_full
        ss_full = sum(residuals_full.^2)

        # Test each marker for removal
        for (i, j) in enumerate(selected)
            # Reduced model without marker i
            cols = vcat(1, setdiff(2:length(selected)+1, i+1))
            X_reduced = X_full[:, cols]

            β_reduced = X_reduced \ y
            residuals_reduced = y - X_reduced * β_reduced
            ss_reduced = sum(residuals_reduced.^2)

            df1 = 1
            df2 = n - size(X_full, 2)

            if df2 > 0
                F_stat = ((ss_reduced - ss_full) / df1) / (ss_full / df2)
                p_val = 1 - cdf(FDist(df1, df2), F_stat)

                if p_val > worst_p
                    worst_marker = i
                    worst_p = p_val
                end
            end
        end

        if worst_p > threshold_p && worst_marker > 0
            deleteat!(selected, worst_marker)
        else
            break
        end
    end

    return selected
end

"""
    _stepwise_selection(y::AbstractVector{Float64},
                        genotypes::AbstractMatrix{<:Integer},
                        max_cofactors::Int) -> Vector{Int}

Stepwise selection combining forward and backward.
"""
function _stepwise_selection(y::AbstractVector{Float64},
                             genotypes::AbstractMatrix{<:Integer},
                             max_cofactors::Int)
    # Start with forward selection
    selected = _forward_selection(y, genotypes, max_cofactors + 2)

    # Apply backward elimination
    if length(selected) > max_cofactors
        selected = _backward_elimination(y, genotypes, max_cofactors)
    end

    return selected
end

"""
    _cim_at_marker(y::AbstractVector{Float64},
                   genotype::AbstractVector{<:Integer},
                   X_cof::AbstractMatrix{Float64},
                   model::Symbol) -> NamedTuple

CIM at a marker position.
"""
function _cim_at_marker(y::AbstractVector{Float64},
                        genotype::AbstractVector{<:Integer},
                        X_cof::AbstractMatrix{Float64},
                        model::Symbol)
    n = length(y)
    valid = genotype .>= 0

    if sum(valid) < 20
        return (LOD=0.0, effect_a=0.0, effect_d=0.0)
    end

    # Null model (with cofactors only)
    β_null = X_cof[valid, :] \ y[valid]
    residuals_null = y[valid] - X_cof[valid, :] * β_null
    ss_null = sum(residuals_null.^2)

    # Build QTL design matrix
    g = Float64.(genotype)
    if model == :additive
        X_qtl = hcat(X_cof, g .- 1.0)
    elseif model == :dominant
        X_qtl = hcat(X_cof, Float64.(genotype .== 1))
    else
        X_qtl = hcat(X_cof, g .- 1.0, Float64.(genotype .== 1))
    end

    # Full model
    β_full = X_qtl[valid, :] \ y[valid]
    residuals_full = y[valid] - X_qtl[valid, :] * β_full
    ss_full = sum(residuals_full.^2)

    n_valid = sum(valid)

    # LOD score
    if ss_full > 0 && ss_null > ss_full
        LOD = (n_valid / 2) * log10(ss_null / ss_full)
    else
        LOD = 0.0
    end

    # Extract effects
    n_cof = size(X_cof, 2)
    if model == :additive || model == :dominant
        effect_a = model == :additive ? β_full[n_cof + 1] : 0.0
        effect_d = model == :dominant ? β_full[n_cof + 1] : 0.0
    else
        effect_a = β_full[n_cof + 1]
        effect_d = β_full[n_cof + 2]
    end

    return (LOD=LOD, effect_a=effect_a, effect_d=effect_d)
end

"""
    _cim_between_markers(y::AbstractVector{Float64},
                         geno_left::AbstractVector{<:Integer},
                         geno_right::AbstractVector{<:Integer},
                         d_left::Real, d_right::Real,
                         X_cof::AbstractMatrix{Float64},
                         model::Symbol) -> NamedTuple

CIM between markers using regression on genotype probabilities.
"""
function _cim_between_markers(y::AbstractVector{Float64},
                              geno_left::AbstractVector{<:Integer},
                              geno_right::AbstractVector{<:Integer},
                              d_left::Real, d_right::Real,
                              X_cof::AbstractMatrix{Float64},
                              model::Symbol)
    n = length(y)
    valid = (geno_left .>= 0) .& (geno_right .>= 0)

    if sum(valid) < 20
        return (LOD=0.0, effect_a=0.0, effect_d=0.0)
    end

    # Calculate expected genotype at QTL position
    r_left = haldane_recombination(d_left)
    r_right = haldane_recombination(d_right)

    # Expected additive coding based on flanking markers
    X_a = zeros(n)
    X_d = zeros(n)

    for i in 1:n
        if !valid[i]
            continue
        end

        # Simple linear interpolation of expected genotype
        g_left = Float64(geno_left[i])
        g_right = Float64(geno_right[i])

        w_left = 1 - r_left
        w_right = 1 - r_right
        w_total = w_left + w_right

        expected_geno = (w_left * g_left + w_right * g_right) / w_total
        X_a[i] = expected_geno - 1.0

        # Approximate dominance (probability of heterozygote)
        if g_left == 1 || g_right == 1
            X_d[i] = 0.5
        else
            X_d[i] = r_left * (1 - r_left) + r_right * (1 - r_right)
        end
    end

    # Null model
    β_null = X_cof[valid, :] \ y[valid]
    residuals_null = y[valid] - X_cof[valid, :] * β_null
    ss_null = sum(residuals_null.^2)

    # Full model
    if model == :additive
        X_qtl = hcat(X_cof, X_a)
    elseif model == :dominant
        X_qtl = hcat(X_cof, X_d)
    else
        X_qtl = hcat(X_cof, X_a, X_d)
    end

    β_full = X_qtl[valid, :] \ y[valid]
    residuals_full = y[valid] - X_qtl[valid, :] * β_full
    ss_full = sum(residuals_full.^2)

    n_valid = sum(valid)

    # LOD score
    if ss_full > 0 && ss_null > ss_full
        LOD = (n_valid / 2) * log10(ss_null / ss_full)
    else
        LOD = 0.0
    end

    # Extract effects
    n_cof = size(X_cof, 2)
    if model == :additive || model == :dominant
        effect_a = model == :additive ? β_full[n_cof + 1] : 0.0
        effect_d = model == :dominant ? β_full[n_cof + 1] : 0.0
    else
        effect_a = β_full[n_cof + 1]
        effect_d = β_full[n_cof + 2]
    end

    return (LOD=max(0.0, LOD), effect_a=effect_a, effect_d=effect_d)
end

"""
    cim_by_chromosome(y::AbstractVector{<:Real},
                      genotypes::AbstractMatrix{<:Integer},
                      positions::AbstractVector{<:Real},
                      chromosome::AbstractVector{<:Integer};
                      kwargs...) -> Dict{Int, CIMResult}

Perform CIM separately by chromosome.

# Arguments
- Same as composite_interval_mapping
- `chromosome`: Chromosome assignment for each marker

# Returns
Dictionary mapping chromosome to CIMResult

# Reference
Xu (2022), Section 14.1
"""
function cim_by_chromosome(y::AbstractVector{<:Real},
                           genotypes::AbstractMatrix{<:Integer},
                           positions::AbstractVector{<:Real},
                           chromosome::AbstractVector{<:Integer};
                           kwargs...)
    chromosomes = unique(chromosome)
    results = Dict{Int, CIMResult}()

    # Select cofactors from full genome
    y_f = Float64.(y)
    all_cofactors = select_cofactors(y_f, genotypes, positions,
                                     n_cofactors=get(kwargs, :n_cofactors, 5))

    for chr in chromosomes
        # Markers on this chromosome
        chr_mask = chromosome .== chr
        chr_markers = findall(chr_mask)

        if length(chr_markers) < 2
            continue
        end

        # Cofactors on other chromosomes
        other_cofactors = [c for c in all_cofactors if chromosome[c] != chr]

        # Build cofactor matrix from other chromosomes
        n = length(y)
        X_cof = ones(n, 1)
        for c in other_cofactors
            geno = Float64.(genotypes[:, c])
            geno[genotypes[:, c] .< 0] .= mean(geno[genotypes[:, c] .>= 0])
            X_cof = hcat(X_cof, geno .- 1.0)
        end

        # Run CIM on this chromosome
        result = composite_interval_mapping(
            y, genotypes[:, chr_markers], positions[chr_markers];
            kwargs...
        )

        results[chr] = result
    end

    return results
end

"""
    qtl_summary(cim_result::CIMResult;
                threshold::Real=3.0) -> DataFrame

Summarize significant QTLs from CIM results.

# Arguments
- `cim_result`: CIMResult from CIM analysis
- `threshold`: LOD threshold for significance

# Returns
DataFrame with QTL positions, effects, and confidence intervals
"""
function qtl_summary(cim_result::CIMResult; threshold::Real=3.0)
    # Find peaks above threshold
    peaks = find_lod_peaks(cim_result.positions, cim_result.LOD, threshold)

    results = DataFrame(
        position = Float64[],
        LOD = Float64[],
        effect_a = Float64[],
        effect_d = Float64[],
        CI_lower = Float64[],
        CI_upper = Float64[]
    )

    for peak_idx in peaks
        pos = cim_result.positions[peak_idx]
        lod = cim_result.LOD[peak_idx]
        eff_a = cim_result.effect_a[peak_idx]
        eff_d = cim_result.effect_d[peak_idx]

        # Confidence interval (LOD-1.5 drop)
        ci = _local_confidence_interval(cim_result.positions, cim_result.LOD,
                                        peak_idx, 1.5)

        push!(results, (pos, lod, eff_a, eff_d, ci[1], ci[2]))
    end

    return results
end

"""
    find_lod_peaks(positions::Vector{Float64},
                   LOD::Vector{Float64},
                   threshold::Real) -> Vector{Int}

Find local peaks in LOD profile above threshold.
"""
function find_lod_peaks(positions::Vector{Float64},
                        LOD::Vector{Float64},
                        threshold::Real)
    n = length(LOD)
    peaks = Int[]

    for i in 2:(n-1)
        if LOD[i] >= threshold && LOD[i] > LOD[i-1] && LOD[i] > LOD[i+1]
            push!(peaks, i)
        end
    end

    # Check endpoints
    if n >= 1 && LOD[1] >= threshold && (n == 1 || LOD[1] > LOD[2])
        pushfirst!(peaks, 1)
    end
    if n >= 2 && LOD[n] >= threshold && LOD[n] > LOD[n-1]
        push!(peaks, n)
    end

    return peaks
end

"""
    _local_confidence_interval(positions::Vector{Float64},
                               LOD::Vector{Float64},
                               peak_idx::Int,
                               LOD_drop::Real) -> Tuple{Float64, Float64}

Calculate local confidence interval around a peak.
"""
function _local_confidence_interval(positions::Vector{Float64},
                                    LOD::Vector{Float64},
                                    peak_idx::Int,
                                    LOD_drop::Real)
    peak_LOD = LOD[peak_idx]
    threshold = peak_LOD - LOD_drop
    n = length(LOD)

    # Find left bound
    left_idx = peak_idx
    for i in peak_idx:-1:1
        if LOD[i] < threshold
            left_idx = i
            break
        end
    end

    # Find right bound
    right_idx = peak_idx
    for i in peak_idx:n
        if LOD[i] < threshold
            right_idx = i
            break
        end
    end

    return (positions[left_idx], positions[right_idx])
end
