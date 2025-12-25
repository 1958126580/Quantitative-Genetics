# ============================================================================
# Linkage Analysis for QTL Mapping
# From Xu (2022) Quantitative Genetics, Chapter 13
#
# Linkage analysis uses genetic markers linked to QTLs to map their positions.
# This module implements single-marker analysis and marker regression methods.
# ============================================================================

"""
    single_marker_analysis(y::AbstractVector{<:Real},
                          genotypes::AbstractMatrix{<:Integer};
                          model::Symbol=:additive) -> DataFrame

Perform single-marker analysis for QTL detection.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix (individuals × markers), coded 0/1/2
- `model`: Genetic model (:additive, :dominant, :full)

# Returns
DataFrame with test statistics for each marker

# Mathematical Background
For each marker, fit the model:
    y = μ + aX_a + dX_d + e

where:
- X_a = additive covariate (coded as -1, 0, 1 or 0, 1, 2)
- X_d = dominance covariate (coded as 0, 1, 0)
- a = additive effect
- d = dominance effect

Test statistic: F = MSR/MSE

# Reference
Xu (2022), Section 13.1: Single-Marker Analysis
"""
function single_marker_analysis(y::AbstractVector{<:Real},
                                genotypes::AbstractMatrix{<:Integer};
                                model::Symbol=:additive)
    n, m = size(genotypes)
    @assert length(y) == n "Phenotype and genotype dimensions must match"

    y_f = Float64.(y)
    y_mean = mean(y_f)
    ss_total = sum((y_f .- y_mean).^2)

    results = DataFrame(
        marker = Int[],
        effect_a = Float64[],
        effect_d = Float64[],
        se_a = Float64[],
        se_d = Float64[],
        F_statistic = Float64[],
        p_value = Float64[],
        R² = Float64[],
        n_obs = Int[]
    )

    for j in 1:m
        geno = genotypes[:, j]
        valid = geno .>= 0  # Filter missing genotypes

        if sum(valid) < 10
            push!(results, (j, NaN, NaN, NaN, NaN, NaN, NaN, NaN, sum(valid)))
            continue
        end

        y_valid = y_f[valid]
        g_valid = geno[valid]
        n_valid = length(y_valid)

        # Build design matrix based on model
        if model == :additive
            # Additive model only
            X_a = Float64.(g_valid) .- 1.0  # Code as -1, 0, 1
            X = hcat(ones(n_valid), X_a)

            # Fit model
            β = X \ y_valid
            y_pred = X * β
            residuals = y_valid - y_pred

            ss_res = sum(residuals.^2)
            ss_reg = sum((y_pred .- mean(y_valid)).^2)

            df_reg = 1
            df_res = n_valid - 2

            ms_reg = ss_reg / df_reg
            ms_res = ss_res / df_res

            F_stat = ms_reg / ms_res
            p_val = 1 - cdf(FDist(df_reg, df_res), F_stat)

            # Standard errors
            se = sqrt(ms_res * inv(X' * X)[2, 2])

            push!(results, (j, β[2], 0.0, se, NaN, F_stat, p_val,
                           ss_reg/sum((y_valid .- mean(y_valid)).^2), n_valid))

        elseif model == :dominant
            # Dominant model
            X_d = Float64.(g_valid .== 1)  # Heterozygote indicator
            X = hcat(ones(n_valid), X_d)

            β = X \ y_valid
            y_pred = X * β
            residuals = y_valid - y_pred

            ss_res = sum(residuals.^2)
            ss_reg = sum((y_pred .- mean(y_valid)).^2)

            df_reg = 1
            df_res = n_valid - 2

            ms_reg = ss_reg / df_reg
            ms_res = ss_res / df_res

            F_stat = ms_reg / ms_res
            p_val = 1 - cdf(FDist(df_reg, df_res), F_stat)

            se = sqrt(ms_res * inv(X' * X)[2, 2])

            push!(results, (j, 0.0, β[2], NaN, se, F_stat, p_val,
                           ss_reg/sum((y_valid .- mean(y_valid)).^2), n_valid))

        else  # Full model with additive and dominance
            X_a = Float64.(g_valid) .- 1.0
            X_d = Float64.(g_valid .== 1)
            X = hcat(ones(n_valid), X_a, X_d)

            β = X \ y_valid
            y_pred = X * β
            residuals = y_valid - y_pred

            ss_res = sum(residuals.^2)
            ss_reg = sum((y_pred .- mean(y_valid)).^2)

            df_reg = 2
            df_res = n_valid - 3

            ms_reg = ss_reg / df_reg
            ms_res = ss_res / df_res

            F_stat = ms_reg / ms_res
            p_val = 1 - cdf(FDist(df_reg, df_res), F_stat)

            # Standard errors
            C = inv(X' * X) * ms_res
            se_a = sqrt(C[2, 2])
            se_d = sqrt(C[3, 3])

            push!(results, (j, β[2], β[3], se_a, se_d, F_stat, p_val,
                           ss_reg/sum((y_valid .- mean(y_valid)).^2), n_valid))
        end
    end

    return results
end

"""
    marker_regression(y::AbstractVector{<:Real},
                     genotypes::AbstractMatrix{<:Integer},
                     positions::AbstractVector{<:Real};
                     covariates::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0)) -> DataFrame

Perform marker regression for QTL mapping.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix (individuals × markers)
- `positions`: Genetic positions (cM) of markers
- `covariates`: Optional covariate matrix

# Returns
DataFrame with regression results

# Mathematical Background
Marker regression extends single-marker analysis to account for:
- Multiple markers simultaneously
- Covariates (fixed effects)
- Genetic map positions

Model: y = Xβ + Σᵢ aᵢzᵢ + e

# Reference
Xu (2022), Section 13.2
"""
function marker_regression(y::AbstractVector{<:Real},
                           genotypes::AbstractMatrix{<:Integer},
                           positions::AbstractVector{<:Real};
                           covariates::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0))
    n, m = size(genotypes)
    @assert length(y) == n "Dimensions must match"
    @assert length(positions) == m "Position vector must match markers"

    y_f = Float64.(y)

    # Build base design matrix
    if size(covariates, 1) == n
        X_base = hcat(ones(n), covariates)
    else
        X_base = ones(n, 1)
    end
    p_base = size(X_base, 2)

    # Results storage
    results = DataFrame(
        marker = Int[],
        position = Float64[],
        effect = Float64[],
        se = Float64[],
        t_statistic = Float64[],
        p_value = Float64[],
        LOD = Float64[]
    )

    for j in 1:m
        geno = Float64.(genotypes[:, j])

        # Skip markers with missing or invariant genotypes
        valid = genotypes[:, j] .>= 0
        if sum(valid) < 10 || var(geno[valid]) < 1e-10
            push!(results, (j, positions[j], NaN, NaN, NaN, NaN, NaN))
            continue
        end

        # Center genotypes
        geno_centered = geno .- mean(geno[valid])

        # Full model
        X_full = hcat(X_base, geno_centered)

        # Fit via OLS
        β_full = X_full \ y_f
        residuals_full = y_f - X_full * β_full
        ss_res_full = sum(residuals_full.^2)
        df_res_full = n - size(X_full, 2)

        # Reduced model (without marker)
        β_reduced = X_base \ y_f
        residuals_reduced = y_f - X_base * β_reduced
        ss_res_reduced = sum(residuals_reduced.^2)
        df_res_reduced = n - size(X_base, 2)

        # F-test for marker effect
        ms_marker = (ss_res_reduced - ss_res_full) / 1
        ms_res = ss_res_full / df_res_full

        F_stat = ms_marker / ms_res
        p_val = 1 - cdf(FDist(1, df_res_full), F_stat)

        # LOD score
        LOD = (n/2) * log10(ss_res_reduced / ss_res_full)

        # Standard error
        C = inv(X_full' * X_full) * ms_res
        se = sqrt(C[end, end])

        # t-statistic
        t_stat = β_full[end] / se

        push!(results, (j, positions[j], β_full[end], se, t_stat, p_val, LOD))
    end

    return results
end

"""
    genotype_means(y::AbstractVector{<:Real},
                   genotype::AbstractVector{<:Integer}) -> NamedTuple

Calculate phenotypic means for each genotype class.

# Arguments
- `y`: Phenotypic values
- `genotype`: Genotype vector (coded 0, 1, 2)

# Returns
Named tuple with genotype means and counts

# Mathematical Background
Genotype means are used to estimate genetic effects:
- μ₀₀ = mean of homozygote AA
- μ₀₁ = mean of heterozygote Aa
- μ₁₁ = mean of homozygote aa

Additive effect: a = (μ₁₁ - μ₀₀) / 2
Dominance effect: d = μ₀₁ - (μ₀₀ + μ₁₁) / 2

# Reference
Xu (2022), Section 13.1
"""
function genotype_means(y::AbstractVector{<:Real},
                        genotype::AbstractVector{<:Integer})
    @assert length(y) == length(genotype) "Vectors must have same length"

    y_f = Float64.(y)

    # Calculate means for each genotype class
    means = Dict{Int, Float64}()
    counts = Dict{Int, Int}()
    vars = Dict{Int, Float64}()

    for g in 0:2
        mask = genotype .== g
        if sum(mask) > 0
            y_g = y_f[mask]
            means[g] = mean(y_g)
            counts[g] = length(y_g)
            vars[g] = var(y_g)
        else
            means[g] = NaN
            counts[g] = 0
            vars[g] = NaN
        end
    end

    # Estimate genetic effects
    if counts[0] > 0 && counts[2] > 0
        a = (means[2] - means[0]) / 2  # Additive effect
        midpoint = (means[0] + means[2]) / 2

        if counts[1] > 0
            d = means[1] - midpoint  # Dominance effect
        else
            d = NaN
        end
    else
        a = NaN
        d = NaN
    end

    return (
        mean_00 = means[0],
        mean_01 = means[1],
        mean_11 = means[2],
        n_00 = counts[0],
        n_01 = counts[1],
        n_11 = counts[2],
        var_00 = vars[0],
        var_01 = vars[1],
        var_11 = vars[2],
        additive_effect = a,
        dominance_effect = d,
        dominance_ratio = isnan(d) || isnan(a) || a == 0 ? NaN : d / abs(a)
    )
end

"""
    linkage_group_analysis(y::AbstractVector{<:Real},
                          genotypes::AbstractMatrix{<:Integer},
                          positions::AbstractVector{<:Real},
                          chromosome::AbstractVector{<:Integer};
                          model::Symbol=:additive) -> Dict

Perform linkage analysis by chromosome/linkage group.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix
- `positions`: Genetic positions
- `chromosome`: Chromosome assignments

# Returns
Dictionary of results by chromosome

# Reference
Xu (2022), Section 13.2
"""
function linkage_group_analysis(y::AbstractVector{<:Real},
                                genotypes::AbstractMatrix{<:Integer},
                                positions::AbstractVector{<:Real},
                                chromosome::AbstractVector{<:Integer};
                                model::Symbol=:additive)
    chromosomes = unique(chromosome)
    results = Dict{Int, DataFrame}()

    for chr in chromosomes
        mask = chromosome .== chr
        markers_chr = findall(mask)

        if length(markers_chr) == 0
            continue
        end

        geno_chr = genotypes[:, markers_chr]
        pos_chr = positions[markers_chr]

        # Single marker analysis for this chromosome
        chr_results = single_marker_analysis(y, geno_chr, model=model)
        chr_results.position = pos_chr
        chr_results.chromosome .= chr

        results[chr] = chr_results
    end

    return results
end

"""
    recombination_fraction(genotypes1::AbstractVector{<:Integer},
                          genotypes2::AbstractVector{<:Integer}) -> Float64

Estimate recombination fraction between two markers.

# Arguments
- `genotypes1`: Genotypes at marker 1
- `genotypes2`: Genotypes at marker 2

# Returns
Estimated recombination fraction

# Mathematical Background
For backcross design:
    r = (N_recombinant) / (N_total)

For F2 design (from EM algorithm):
    r estimated from two-locus genotype frequencies

# Reference
Xu (2022), Section 13.3
"""
function recombination_fraction(genotypes1::AbstractVector{<:Integer},
                                genotypes2::AbstractVector{<:Integer})
    @assert length(genotypes1) == length(genotypes2) "Vectors must match"

    valid = (genotypes1 .>= 0) .& (genotypes2 .>= 0)
    g1 = genotypes1[valid]
    g2 = genotypes2[valid]
    n = length(g1)

    if n < 5
        return NaN
    end

    # Count two-locus genotypes
    # For simplicity, use correlation-based estimate
    # r ≈ (1 - cor) / 2 for additive coding

    r_corr = cor(Float64.(g1), Float64.(g2))

    # Convert correlation to recombination fraction (approximate)
    # Assuming r² ≈ (1 - 2c)² for recombination fraction c
    if r_corr > 0
        c = (1 - sqrt(r_corr)) / 2
    else
        c = 0.5  # Unlinked
    end

    return clamp(c, 0.0, 0.5)
end

"""
    kosambi_distance(r::Real) -> Float64

Convert recombination fraction to genetic distance using Kosambi map function.

# Arguments
- `r`: Recombination fraction

# Returns
Genetic distance in Morgans

# Mathematical Background
Kosambi map function:
    d = 0.25 × ln((1 + 2r) / (1 - 2r))

This assumes positive interference between crossovers.

# Reference
Xu (2022), Section 13.3
"""
function kosambi_distance(r::Real)
    @assert 0 ≤ r < 0.5 "Recombination fraction must be in [0, 0.5)"

    if r == 0
        return 0.0
    end

    return 0.25 * log((1 + 2*r) / (1 - 2*r))
end

"""
    haldane_distance(r::Real) -> Float64

Convert recombination fraction to genetic distance using Haldane map function.

# Arguments
- `r`: Recombination fraction

# Returns
Genetic distance in Morgans

# Mathematical Background
Haldane map function:
    d = -0.5 × ln(1 - 2r)

This assumes no interference between crossovers.

# Reference
Xu (2022), Section 13.3
"""
function haldane_distance(r::Real)
    @assert 0 ≤ r < 0.5 "Recombination fraction must be in [0, 0.5)"

    if r == 0
        return 0.0
    end

    return -0.5 * log(1 - 2*r)
end

"""
    haldane_recombination(d::Real) -> Float64

Convert genetic distance to recombination fraction using Haldane map function.

# Arguments
- `d`: Genetic distance in Morgans

# Returns
Recombination fraction

# Reference
Xu (2022), Section 13.3
"""
function haldane_recombination(d::Real)
    @assert d ≥ 0 "Distance must be non-negative"

    return 0.5 * (1 - exp(-2*d))
end

"""
    kosambi_recombination(d::Real) -> Float64

Convert genetic distance to recombination fraction using Kosambi map function.

# Arguments
- `d`: Genetic distance in Morgans

# Returns
Recombination fraction

# Reference
Xu (2022), Section 13.3
"""
function kosambi_recombination(d::Real)
    @assert d ≥ 0 "Distance must be non-negative"

    return 0.5 * tanh(2*d)
end

"""
    LOD_score(y::AbstractVector{<:Real},
              genotype::AbstractVector{<:Integer};
              model::Symbol=:additive) -> Float64

Calculate LOD score for a single marker.

# Arguments
- `y`: Phenotypic values
- `genotype`: Marker genotypes
- `model`: Genetic model

# Returns
LOD score

# Mathematical Background
LOD = log₁₀(L(QTL)/L(no QTL))
    = (n/2) × log₁₀(SS_reduced / SS_full)

A LOD score of 3.0 is often used as threshold (p ≈ 0.001).

# Reference
Xu (2022), Section 13.1
"""
function LOD_score(y::AbstractVector{<:Real},
                   genotype::AbstractVector{<:Integer};
                   model::Symbol=:additive)
    valid = genotype .>= 0
    y_valid = Float64.(y[valid])
    g_valid = genotype[valid]
    n = length(y_valid)

    if n < 10
        return NaN
    end

    # Null model (no QTL)
    ss_null = sum((y_valid .- mean(y_valid)).^2)

    # Full model (with QTL)
    if model == :additive
        X = hcat(ones(n), Float64.(g_valid) .- 1.0)
    elseif model == :dominant
        X = hcat(ones(n), Float64.(g_valid .== 1))
    else
        X = hcat(ones(n), Float64.(g_valid) .- 1.0, Float64.(g_valid .== 1))
    end

    β = X \ y_valid
    residuals = y_valid - X * β
    ss_full = sum(residuals.^2)

    # LOD score
    if ss_full > 0 && ss_null > ss_full
        LOD = (n/2) * log10(ss_null / ss_full)
    else
        LOD = 0.0
    end

    return LOD
end
