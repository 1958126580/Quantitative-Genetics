# ============================================================================
# Fine Mapping
# From Xu (2022) Quantitative Genetics, Chapter 15
#
# Fine mapping aims to identify the causal variants underlying GWAS signals
# by leveraging LD patterns and statistical approaches.
# ============================================================================

"""
    FineMappingResult

Structure for fine mapping results.
"""
struct FineMappingResult
    variants::Vector{Int}
    positions::Vector{Float64}
    pip::Vector{Float64}              # Posterior inclusion probability
    effect::Vector{Float64}
    credible_set::Vector{Int}
    credible_set_size::Int
    coverage::Float64
    method::Symbol
end

"""
    susie(y::AbstractVector{<:Real},
          genotypes::AbstractMatrix{<:Integer};
          L::Int=10,
          max_iter::Int=100,
          tol::Real=1e-3,
          coverage::Real=0.95) -> FineMappingResult

Sum of Single Effects (SuSiE) fine mapping.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix (individuals × variants)
- `L`: Maximum number of causal variants
- `max_iter`: Maximum iterations
- `tol`: Convergence tolerance
- `coverage`: Credible set coverage

# Returns
FineMappingResult with posterior inclusion probabilities

# Mathematical Background
SuSiE models the effect as a sum of L single effects:
    y = Xb + e
    b = Σₗ bₗ
    bₗ = γₗ × βₗ

where γₗ is a binary indicator for which SNP has effect l.

The posterior inclusion probability:
    PIP_j = 1 - Πₗ(1 - αₗⱼ)

where αₗⱼ is the posterior probability that effect l is at SNP j.

# Reference
Xu (2022), Section 15.5
Wang et al. (2020) - SuSiE paper

# Examples
```julia
result = susie(y, genotypes, L=5, coverage=0.95)
causal_snps = result.credible_set
```
"""
function susie(y::AbstractVector{<:Real},
               genotypes::AbstractMatrix{<:Integer};
               L::Int=10,
               max_iter::Int=100,
               tol::Real=1e-3,
               coverage::Real=0.95)
    n, p = size(genotypes)
    @assert length(y) == n "Dimensions must match"

    y_f = Float64.(y)
    y_centered = y_f .- mean(y_f)

    # Convert and scale genotypes
    X = Float64.(genotypes)
    for j in 1:p
        valid = genotypes[:, j] .>= 0
        if any(.!valid)
            X[.!valid, j] .= mean(X[valid, j])
        end
        μ = mean(X[:, j])
        σ = std(X[:, j])
        if σ > 0
            X[:, j] = (X[:, j] .- μ) ./ σ
        end
    end

    # Pre-compute X'X and X'y
    XtX = X' * X
    Xty = X' * y_centered
    yty = sum(y_centered.^2)

    # Initialize
    σ² = var(y_centered)
    α = ones(L, p) / p  # Posterior probability of each SNP for each effect
    μ_effects = zeros(L, p)  # Posterior mean effects
    σ²_effects = ones(L, p)  # Posterior variance of effects

    # Prior variance for effects
    σ²_prior = 0.01 * var(y_centered)

    for iter in 1:max_iter
        α_old = copy(α)

        for l in 1:L
            # Compute residuals excluding effect l
            b_other = zeros(p)
            for l2 in 1:L
                if l2 != l
                    b_other .+= α[l2, :] .* μ_effects[l2, :]
                end
            end
            r = y_centered - X * b_other

            # Update effect l
            Xtr = X' * r

            # Posterior for each SNP
            for j in 1:p
                σ²_j = 1 / (XtX[j, j] / σ² + 1 / σ²_prior)
                μ_j = σ²_j * Xtr[j] / σ²

                μ_effects[l, j] = μ_j
                σ²_effects[l, j] = σ²_j
            end

            # Bayes factors for variable selection
            bf = zeros(p)
            for j in 1:p
                # Approximate Bayes factor
                z² = Xtr[j]^2 / (σ² * XtX[j, j])
                bf[j] = sqrt(σ² / (σ² + XtX[j, j] * σ²_prior)) *
                        exp(0.5 * z² * σ²_prior / (σ² + XtX[j, j] * σ²_prior) * XtX[j, j])
            end

            # Posterior probabilities (uniform prior)
            α[l, :] = bf ./ sum(bf)
        end

        # Update σ²
        b_total = zeros(p)
        for l in 1:L
            b_total .+= α[l, :] .* μ_effects[l, :]
        end
        residuals = y_centered - X * b_total
        σ² = sum(residuals.^2) / n

        # Check convergence
        if maximum(abs.(α - α_old)) < tol
            break
        end
    end

    # Calculate posterior inclusion probabilities
    pip = ones(p)
    for l in 1:L
        pip .*= (1 .- α[l, :])
    end
    pip = 1 .- pip

    # Combined effect estimates
    effects = zeros(p)
    for l in 1:L
        effects .+= α[l, :] .* μ_effects[l, :]
    end

    # Construct credible set
    order = sortperm(pip, rev=true)
    cumsum_pip = cumsum(pip[order])
    cs_size = findfirst(cumsum_pip .>= coverage)
    if isnothing(cs_size)
        cs_size = p
    end
    credible_set = order[1:cs_size]

    return FineMappingResult(
        collect(1:p),
        collect(1.0:p),  # Placeholder positions
        pip,
        effects,
        credible_set,
        cs_size,
        coverage,
        :susie
    )
end

"""
    conditional_analysis(y::AbstractVector{<:Real},
                        genotypes::AbstractMatrix{<:Integer},
                        lead_snp::Int;
                        covariates::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0)) -> DataFrame

Conditional association analysis.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix
- `lead_snp`: Index of lead SNP to condition on
- `covariates`: Optional covariates

# Returns
DataFrame with conditional p-values

# Mathematical Background
Conditioning on the lead SNP tests for independent signals:
    y = Xβ + g_lead × α_lead + g_test × α_test + e

If α_test remains significant after conditioning, there is
evidence for a second independent signal.

# Reference
Xu (2022), Section 15.5
Yang et al. (2012)
"""
function conditional_analysis(y::AbstractVector{<:Real},
                              genotypes::AbstractMatrix{<:Integer},
                              lead_snp::Int;
                              covariates::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0))
    n, m = size(genotypes)
    y_f = Float64.(y)

    # Build base design matrix
    if size(covariates, 1) == n
        X_base = hcat(ones(n), covariates)
    else
        X_base = ones(n, 1)
    end

    # Add lead SNP as covariate
    g_lead = Float64.(genotypes[:, lead_snp])
    valid_lead = genotypes[:, lead_snp] .>= 0
    g_lead[.!valid_lead] .= mean(g_lead[valid_lead])
    X_cond = hcat(X_base, g_lead)

    results = DataFrame(
        marker = Int[],
        effect = Float64[],
        se = Float64[],
        t_statistic = Float64[],
        p_value = Float64[],
        p_value_original = Float64[]
    )

    for j in 1:m
        if j == lead_snp
            push!(results, (j, NaN, NaN, NaN, NaN, NaN))
            continue
        end

        geno = Float64.(genotypes[:, j])
        valid = genotypes[:, j] .>= 0

        if sum(valid) < 30 || var(geno[valid]) < 1e-10
            push!(results, (j, NaN, NaN, NaN, NaN, NaN))
            continue
        end

        geno[.!valid] .= mean(geno[valid])

        # Conditional model
        X_full = hcat(X_cond, geno)
        β = X_full \ y_f
        residuals = y_f - X_full * β
        σ² = sum(residuals.^2) / (n - size(X_full, 2))

        XtX_inv = inv(X_full' * X_full)
        se = sqrt(σ² * XtX_inv[end, end])
        t_stat = β[end] / se
        p_cond = 2 * (1 - cdf(TDist(n - size(X_full, 2)), abs(t_stat)))

        # Original (unconditional) model for comparison
        X_orig = hcat(X_base, geno)
        β_orig = X_orig \ y_f
        resid_orig = y_f - X_orig * β_orig
        σ²_orig = sum(resid_orig.^2) / (n - size(X_orig, 2))
        XtX_orig_inv = inv(X_orig' * X_orig)
        se_orig = sqrt(σ²_orig * XtX_orig_inv[end, end])
        t_orig = β_orig[end] / se_orig
        p_orig = 2 * (1 - cdf(TDist(n - size(X_orig, 2)), abs(t_orig)))

        push!(results, (j, β[end], se, t_stat, p_cond, p_orig))
    end

    return results
end

"""
    stepwise_conditional(y::AbstractVector{<:Real},
                        genotypes::AbstractMatrix{<:Integer};
                        p_threshold::Real=5e-8,
                        max_signals::Int=10) -> Vector{Int}

Stepwise conditional analysis to identify independent signals.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix
- `p_threshold`: Significance threshold
- `max_signals`: Maximum number of signals

# Returns
Vector of independent lead SNP indices

# Reference
Xu (2022), Section 15.5
"""
function stepwise_conditional(y::AbstractVector{<:Real},
                              genotypes::AbstractMatrix{<:Integer};
                              p_threshold::Real=5e-8,
                              max_signals::Int=10)
    n, m = size(genotypes)
    y_f = Float64.(y)

    independent_signals = Int[]
    current_covariates = ones(n, 1)

    for _ in 1:max_signals
        # Find SNP with minimum p-value conditional on current signals
        best_p = 1.0
        best_snp = 0
        best_effect = 0.0

        for j in 1:m
            if j in independent_signals
                continue
            end

            geno = Float64.(genotypes[:, j])
            valid = genotypes[:, j] .>= 0

            if sum(valid) < 30 || var(geno[valid]) < 1e-10
                continue
            end

            geno[.!valid] .= mean(geno[valid])

            X = hcat(current_covariates, geno)
            β = X \ y_f
            residuals = y_f - X * β
            σ² = sum(residuals.^2) / (n - size(X, 2))

            XtX_inv = inv(X' * X)
            se = sqrt(σ² * XtX_inv[end, end])
            t_stat = β[end] / se
            p_val = 2 * (1 - cdf(TDist(n - size(X, 2)), abs(t_stat)))

            if p_val < best_p
                best_p = p_val
                best_snp = j
                best_effect = β[end]
            end
        end

        if best_p > p_threshold || best_snp == 0
            break
        end

        push!(independent_signals, best_snp)

        # Add to covariates
        geno = Float64.(genotypes[:, best_snp])
        valid = genotypes[:, best_snp] .>= 0
        geno[.!valid] .= mean(geno[valid])
        current_covariates = hcat(current_covariates, geno)
    end

    return independent_signals
end

"""
    credible_set_ld(pip::AbstractVector{<:Real},
                    genotypes::AbstractMatrix{<:Integer},
                    coverage::Real=0.95;
                    purity_threshold::Real=0.5) -> Vector{Int}

Construct LD-based credible set with purity filter.

# Arguments
- `pip`: Posterior inclusion probabilities
- `genotypes`: Genotype matrix
- `coverage`: Target coverage
- `purity_threshold`: Minimum pairwise r² within set

# Returns
Vector of SNP indices in credible set

# Reference
Wang et al. (2020)
"""
function credible_set_ld(pip::AbstractVector{<:Real},
                         genotypes::AbstractMatrix{<:Integer},
                         coverage::Real=0.95;
                         purity_threshold::Real=0.5)
    p = length(pip)

    # Sort by PIP
    order = sortperm(pip, rev=true)

    credible_set = Int[]
    cumsum_pip = 0.0

    for idx in order
        # Check purity with existing set
        if length(credible_set) > 0
            # Calculate LD with set members
            min_r² = Inf
            for cs_idx in credible_set
                r² = marker_LD(genotypes[:, idx], genotypes[:, cs_idx])
                if !isnan(r²) && r² < min_r²
                    min_r² = r²
                end
            end

            if min_r² < purity_threshold
                continue  # Skip this SNP
            end
        end

        push!(credible_set, idx)
        cumsum_pip += pip[idx]

        if cumsum_pip >= coverage
            break
        end
    end

    return credible_set
end

"""
    abf_finemap(z_scores::AbstractVector{<:Real},
               LD::AbstractMatrix{<:Real};
               W::Real=0.04,
               prior::Real=1e-4) -> Vector{Float64}

Approximate Bayes Factor fine mapping.

# Arguments
- `z_scores`: Z-scores from association test
- `LD`: LD (correlation) matrix
- `W`: Prior variance for effect sizes
- `prior`: Prior probability of causality

# Returns
Posterior inclusion probabilities

# Mathematical Background
The approximate Bayes factor for SNP j:
    ABF_j = √(1/(1+W)) × exp(z_j² × W / (2(1+W)))

PIP_j = prior × ABF_j / Σᵢ(prior × ABF_i + (1-prior))

# Reference
Wakefield (2007)
"""
function abf_finemap(z_scores::AbstractVector{<:Real},
                     LD::AbstractMatrix{<:Real};
                     W::Real=0.04,
                     prior::Real=1e-4)
    p = length(z_scores)

    # Calculate ABF for each SNP
    abf = sqrt(1 / (1 + W)) .* exp.(z_scores.^2 .* W ./ (2 * (1 + W)))

    # Posterior probabilities (single causal variant assumption)
    prior_odds = prior / (1 - prior)
    posterior_odds = prior_odds .* abf
    pip = posterior_odds ./ (1 .+ sum(posterior_odds))

    return pip
end

"""
    coloc_analysis(z1::AbstractVector{<:Real},
                   z2::AbstractVector{<:Real},
                   LD::AbstractMatrix{<:Real};
                   p1::Real=1e-4,
                   p2::Real=1e-4,
                   p12::Real=1e-5) -> NamedTuple

Colocalization analysis between two traits.

# Arguments
- `z1`: Z-scores for trait 1
- `z2`: Z-scores for trait 2
- `LD`: LD matrix
- `p1`: Prior for trait 1 causal
- `p2`: Prior for trait 2 causal
- `p12`: Prior for shared causal

# Returns
Posterior probabilities for hypotheses

# Mathematical Background
Tests 5 hypotheses:
- H0: No causal variant
- H1: Causal for trait 1 only
- H2: Causal for trait 2 only
- H3: Two distinct causal variants
- H4: Shared causal variant

# Reference
Giambartolomei et al. (2014)
"""
function coloc_analysis(z1::AbstractVector{<:Real},
                        z2::AbstractVector{<:Real},
                        LD::AbstractMatrix{<:Real};
                        p1::Real=1e-4,
                        p2::Real=1e-4,
                        p12::Real=1e-5)
    p = length(z1)
    @assert length(z2) == p "Z-score vectors must match"

    W = 0.04  # Prior variance

    # ABFs for each trait
    abf1 = sqrt(1 / (1 + W)) .* exp.(z1.^2 .* W ./ (2 * (1 + W)))
    abf2 = sqrt(1 / (1 + W)) .* exp.(z2.^2 .* W ./ (2 * (1 + W)))

    # Combined ABF for shared signal
    abf12 = abf1 .* abf2

    # Sum over SNPs
    sum_abf1 = sum(abf1)
    sum_abf2 = sum(abf2)
    sum_abf12 = sum(abf12)

    # Hypothesis likelihoods (up to constants)
    L_H0 = 1.0
    L_H1 = sum_abf1
    L_H2 = sum_abf2
    L_H3 = sum_abf1 * sum_abf2  # Independent signals
    L_H4 = sum_abf12            # Shared signal

    # Posterior probabilities
    prior_H0 = 1 - p1 - p2 - p12
    prior_H1 = p1
    prior_H2 = p2
    prior_H3 = (p - 1) * p1 * p2  # Two different SNPs
    prior_H4 = p12

    posterior = [prior_H0 * L_H0, prior_H1 * L_H1, prior_H2 * L_H2,
                 prior_H3 * L_H3, prior_H4 * L_H4]
    posterior = posterior ./ sum(posterior)

    return (
        PP_H0 = posterior[1],
        PP_H1 = posterior[2],
        PP_H2 = posterior[3],
        PP_H3 = posterior[4],
        PP_H4 = posterior[5],
        colocalized = posterior[5] > 0.5
    )
end

"""
    variance_explained_finemap(pip::AbstractVector{<:Real},
                               effects::AbstractVector{<:Real},
                               maf::AbstractVector{<:Real}) -> Float64

Estimate variance explained by fine-mapped variants.

# Arguments
- `pip`: Posterior inclusion probabilities
- `effects`: Effect size estimates
- `maf`: Minor allele frequencies

# Returns
Proportion of variance explained

# Mathematical Background
Var_explained = Σⱼ PIPⱼ × 2p(1-p) × β²ⱼ / Var(y)
"""
function variance_explained_finemap(pip::AbstractVector{<:Real},
                                    effects::AbstractVector{<:Real},
                                    maf::AbstractVector{<:Real})
    p = length(pip)
    @assert length(effects) == p "Dimensions must match"
    @assert length(maf) == p "Dimensions must match"

    var_genetic = 0.0
    for j in 1:p
        if !isnan(pip[j]) && !isnan(effects[j]) && !isnan(maf[j])
            var_genetic += pip[j] * 2 * maf[j] * (1 - maf[j]) * effects[j]^2
        end
    end

    return var_genetic
end

"""
    annotation_enrichment(pip::AbstractVector{<:Real},
                         annotations::AbstractMatrix{<:Real};
                         n_bootstrap::Int=1000) -> DataFrame

Test enrichment of annotations in fine-mapped variants.

# Arguments
- `pip`: Posterior inclusion probabilities
- `annotations`: Binary annotation matrix (variants × annotations)
- `n_bootstrap`: Number of bootstrap samples

# Returns
DataFrame with enrichment statistics

# Reference
Finucane et al. (2015)
"""
function annotation_enrichment(pip::AbstractVector{<:Real},
                               annotations::AbstractMatrix{<:Real};
                               n_bootstrap::Int=1000)
    n_var, n_annot = size(annotations)
    @assert length(pip) == n_var "Dimensions must match"

    results = DataFrame(
        annotation = Int[],
        enrichment = Float64[],
        se = Float64[],
        p_value = Float64[]
    )

    total_pip = sum(pip[.!isnan.(pip)])

    for a in 1:n_annot
        annot = annotations[:, a]

        # Observed enrichment
        pip_in = sum(pip[annot .== 1 .& .!isnan.(pip)])
        frac_in = sum(annot) / n_var
        expected = total_pip * frac_in

        if expected > 0
            enrichment = pip_in / expected
        else
            enrichment = NaN
        end

        # Bootstrap for SE
        bootstrap_enrichments = Float64[]
        for _ in 1:n_bootstrap
            idx = rand(1:n_var, n_var)
            pip_boot = pip[idx]
            annot_boot = annot[idx]

            pip_in_boot = sum(pip_boot[annot_boot .== 1 .& .!isnan.(pip_boot)])
            total_boot = sum(pip_boot[.!isnan.(pip_boot)])
            frac_boot = sum(annot_boot) / n_var
            expected_boot = total_boot * frac_boot

            if expected_boot > 0
                push!(bootstrap_enrichments, pip_in_boot / expected_boot)
            end
        end

        se = std(bootstrap_enrichments)

        # P-value (two-sided test for enrichment ≠ 1)
        if se > 0
            z = (enrichment - 1) / se
            p_value = 2 * (1 - cdf(Normal(), abs(z)))
        else
            p_value = NaN
        end

        push!(results, (a, enrichment, se, p_value))
    end

    return results
end
