# ============================================================================
# Genomic Prediction Accuracy
# From Xu (2022) Quantitative Genetics, Chapter 13-14
#
# This module implements various measures and theoretical predictions
# for genomic prediction accuracy.
# ============================================================================

"""
    genomic_prediction_accuracy(y_true::AbstractVector{<:Real},
                                y_pred::AbstractVector{<:Real};
                                h²::Real=0.0) -> NamedTuple

Calculate genomic prediction accuracy.

# Arguments
- `y_true`: True phenotypic or breeding values
- `y_pred`: Predicted breeding values
- `h²`: Heritability (for converting ability to accuracy)

# Returns
Named tuple with accuracy measures

# Mathematical Background
Prediction ability: r_yŷ = Cor(y, ŷ)
Prediction accuracy: r_gĝ = Cor(g, ĝ) ≈ r_yŷ / h

The accuracy is the correlation between true and predicted
breeding values. When h² is known:
    r_gĝ ≈ r_yŷ / √h²

# Reference
Xu (2022), Section 14.1: Accuracy of Genomic Prediction
"""
function genomic_prediction_accuracy(y_true::AbstractVector{<:Real},
                                      y_pred::AbstractVector{<:Real};
                                      h²::Real=0.0)
    @assert length(y_true) == length(y_pred) "Vectors must match"
    n = length(y_true)

    # Prediction ability
    r = cor(y_true, y_pred)

    # Convert to accuracy if h² known
    if h² > 0 && h² ≤ 1
        accuracy = r / sqrt(h²)
        accuracy = min(accuracy, 1.0)  # Cap at 1
    else
        accuracy = NaN
    end

    # Standard error of correlation
    se_r = sqrt((1 - r^2) / (n - 2))

    # Regression diagnostics
    b = cov(y_true, y_pred) / var(y_pred)

    return (
        prediction_ability = r,
        accuracy = accuracy,
        se = se_r,
        n = n,
        regression_slope = b,
        regression_bias = b - 1.0
    )
end

"""
    theoretical_accuracy(n::Int, h²::Real, Me::Real;
                        relationship::Symbol=:none) -> Float64

Calculate theoretical genomic prediction accuracy.

# Arguments
- `n`: Reference population size
- `h²`: Heritability
- `Me`: Effective number of chromosome segments
- `relationship`: Relationship between reference and candidates

# Returns
Expected prediction accuracy

# Mathematical Background
Daetwyler formula:
    r = √(n × h² / (n × h² + Me))

With relationship correction:
    r = √(n × h² × c / (n × h² × c + Me))

where c depends on genetic relationships.

# Reference
Xu (2022), Section 14.3
Daetwyler et al. (2008), Hayes et al. (2009)
"""
function theoretical_accuracy(n::Int, h²::Real, Me::Real;
                              relationship::Symbol=:none)
    @assert n > 0 "Sample size must be positive"
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"
    @assert Me > 0 "Me must be positive"

    c = 1.0
    if relationship == :half_sib
        c = 2.0
    elseif relationship == :full_sib
        c = 4.0
    elseif relationship == :parent_offspring
        c = 2.0
    end

    numerator = n * h² * c
    return sqrt(numerator / (numerator + Me))
end

"""
    empirical_accuracy(ebv::AbstractVector{<:Real},
                      phenotype::AbstractVector{<:Real},
                      h²::Real) -> Float64

Calculate empirical accuracy from EBVs and phenotypes.

# Mathematical Background
Empirical accuracy:
    r_gĝ = Cor(EBV, y) / √h²

This is commonly used when true breeding values are unknown.

# Reference
Xu (2022), Section 14.1
"""
function empirical_accuracy(ebv::AbstractVector{<:Real},
                            phenotype::AbstractVector{<:Real},
                            h²::Real)
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"

    r_yg = cor(phenotype, ebv)
    return r_yg / sqrt(h²)
end

"""
    realized_accuracy(ebv_current::AbstractVector{<:Real},
                     ebv_future::AbstractVector{<:Real}) -> Float64

Calculate realized accuracy from progeny testing.

# Arguments
- `ebv_current`: Current EBV predictions
- `ebv_future`: EBVs after progeny testing (more accurate)

# Mathematical Background
If future EBVs have accuracy approaching 1, then:
    r_gĝ ≈ Cor(EBV_current, EBV_future)

# Reference
Xu (2022), Section 14.1
"""
function realized_accuracy(ebv_current::AbstractVector{<:Real},
                           ebv_future::AbstractVector{<:Real})
    return cor(ebv_current, ebv_future)
end

"""
    accuracy_from_reliability(rel::Real) -> Float64

Convert reliability to accuracy.

# Mathematical Background
Accuracy = √reliability = r_gĝ

# Reference
Xu (2022), Section 14.1
"""
function accuracy_from_reliability(rel::Real)
    @assert 0 ≤ rel ≤ 1 "Reliability must be in [0, 1]"
    return sqrt(rel)
end

"""
    reliability_from_accuracy(acc::Real) -> Float64

Convert accuracy to reliability.

# Reference
Xu (2022), Section 14.1
"""
function reliability_from_accuracy(acc::Real)
    @assert 0 ≤ acc ≤ 1 "Accuracy must be in [0, 1]"
    return acc^2
end

"""
    accuracy_increase_genomic(n_progeny::Int, h²::Real,
                             rel_genomic::Real) -> NamedTuple

Compare accuracy with and without genomic information.

# Arguments
- `n_progeny`: Number of progeny in conventional evaluation
- `h²`: Heritability
- `rel_genomic`: Reliability from genomic prediction

# Returns
Comparison of accuracies

# Reference
Xu (2022), Section 14.4
"""
function accuracy_increase_genomic(n_progeny::Int, h²::Real,
                                   rel_genomic::Real)
    # Conventional accuracy from progeny
    λ = (4 - h²) / h²
    rel_conventional = n_progeny / (n_progeny + λ)
    acc_conventional = sqrt(rel_conventional)

    # Genomic accuracy
    acc_genomic = sqrt(rel_genomic)

    # Combined (approximate)
    # rel_combined ≈ rel_genomic + rel_conventional (if independent)
    rel_combined = rel_genomic + (1 - rel_genomic) * rel_conventional
    acc_combined = sqrt(rel_combined)

    return (
        accuracy_conventional = acc_conventional,
        accuracy_genomic = acc_genomic,
        accuracy_combined = acc_combined,
        reliability_conventional = rel_conventional,
        reliability_genomic = rel_genomic,
        reliability_combined = rel_combined,
        gain_from_genomic = acc_genomic / acc_conventional
    )
end

"""
    minimum_reference_size(target_accuracy::Real, h²::Real, Me::Real) -> Int

Calculate minimum reference population size for target accuracy.

# Arguments
- `target_accuracy`: Desired prediction accuracy
- `h²`: Heritability
- `Me`: Effective number of segments

# Returns
Required sample size

# Mathematical Background
From: r = √(n × h² / (n × h² + Me))

Solving for n:
    n = Me × r² / (h²(1 - r²))

# Reference
Xu (2022), Section 14.3
"""
function minimum_reference_size(target_accuracy::Real, h²::Real, Me::Real)
    @assert 0 < target_accuracy < 1 "Target accuracy must be in (0, 1)"
    @assert 0 < h² ≤ 1 "Heritability must be in (0, 1]"
    @assert Me > 0 "Me must be positive"

    r² = target_accuracy^2
    n = Me * r² / (h² * (1 - r²))

    return ceil(Int, n)
end

"""
    accuracy_decay(r_ref::Real, n_generations::Real, Me::Real) -> Float64

Estimate accuracy decay over generations from reference.

# Mathematical Background
Accuracy decreases as genetic relationships to reference decrease:
    r_g(t) ≈ r_ref × (1 - 1/(2Ne))^t

Alternatively using regression on reference:
    r(t) ≈ r_ref × c(t)

where c(t) is the average relationship to reference.

# Reference
Xu (2022), Section 14.5
"""
function accuracy_decay(r_ref::Real, n_generations::Real, Me::Real;
                        Ne::Int=100)
    decay_rate = 1 - 1/(2*Ne)
    return r_ref * decay_rate^n_generations
end

"""
    update_reference_gain(current_acc::Real, n_new::Int,
                          h²::Real, Me::Real) -> Float64

Estimate accuracy gain from updating reference population.

# Reference
Xu (2022), Section 14.5
"""
function update_reference_gain(current_acc::Real, n_new::Int,
                               h²::Real, Me::Real)
    # Current equivalent size
    current_r² = current_acc^2
    n_equiv = current_r² * Me / (h² * (1 - current_r²))

    # New size
    n_total = n_equiv + n_new

    # New accuracy
    new_acc = theoretical_accuracy(round(Int, n_total), h², Me)

    return (
        current_accuracy = current_acc,
        new_accuracy = new_acc,
        gain = new_acc - current_acc,
        relative_gain = (new_acc - current_acc) / current_acc
    )
end
