# ============================================================================
# Genome-Wide Association Studies (GWAS)
# From Xu (2022) Quantitative Genetics, Chapter 15
#
# GWAS uses high-density marker panels to detect associations between
# genetic variants and phenotypes in populations with diverse ancestries.
# ============================================================================

"""
    GWASResult

Structure for GWAS results.
"""
struct GWASResult
    marker_ids::Vector{Int}
    chromosomes::Vector{Int}
    positions::Vector{Float64}
    effects::Vector{Float64}
    se::Vector{Float64}
    t_statistics::Vector{Float64}
    p_values::Vector{Float64}
    maf::Vector{Float64}
    n_obs::Vector{Int}
    model::Symbol
    correction::Symbol
    lambda_gc::Float64
end

"""
    gwas(y::AbstractVector{<:Real},
         genotypes::AbstractMatrix{<:Integer};
         covariates::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0),
         model::Symbol=:linear,
         correction::Symbol=:none,
         kinship::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0),
         min_maf::Real=0.01) -> GWASResult

Perform genome-wide association study.

# Arguments
- `y`: Phenotypic values
- `genotypes`: Genotype matrix (individuals × markers), coded 0/1/2
- `covariates`: Optional fixed effect covariates
- `model`: Statistical model (:linear, :logistic, :mixed)
- `correction`: Population structure correction (:none, :pca, :kinship)
- `kinship`: Kinship matrix for mixed model
- `min_maf`: Minimum minor allele frequency

# Returns
GWASResult with test statistics for each marker

# Mathematical Background
The basic GWAS model:
    y = Xβ + wα + e

where:
- X = fixed effect covariates
- w = marker genotype
- α = marker effect
- e ~ N(0, σ²I)

For population structure correction:
- PCA: Include top principal components as covariates
- Kinship: Use mixed model y = Xβ + wα + u + e, u ~ N(0, σ²_g K)

# Reference
Xu (2022), Chapter 15: GWAS
Price et al. (2006) for PCA correction
Yu et al. (2006) for mixed model

# Examples
```julia
result = gwas(phenotype, genotypes, correction=:kinship, kinship=K)
significant = result.p_values .< 5e-8
```
"""
function gwas(y::AbstractVector{<:Real},
              genotypes::AbstractMatrix{<:Integer};
              covariates::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0),
              model::Symbol=:linear,
              correction::Symbol=:none,
              kinship::AbstractMatrix{<:Real}=Matrix{Float64}(undef,0,0),
              min_maf::Real=0.01)
    n, m = size(genotypes)
    @assert length(y) == n "Phenotype and genotype dimensions must match"

    y_f = Float64.(y)

    # Build base design matrix
    if size(covariates, 1) == n
        X_base = hcat(ones(n), covariates)
    else
        X_base = ones(n, 1)
    end

    # Add PCA correction if requested
    if correction == :pca
        pcs = compute_pca_covariates(genotypes, n_components=10)
        X_base = hcat(X_base, pcs)
    end

    # Pre-compute for mixed model
    if model == :mixed || correction == :kinship
        if size(kinship, 1) != n
            kinship = compute_kinship(genotypes)
        end
    end

    # Results storage
    marker_ids = Int[]
    effects = Float64[]
    se_values = Float64[]
    t_stats = Float64[]
    p_values = Float64[]
    maf_values = Float64[]
    n_obs_values = Int[]

    for j in 1:m
        geno = genotypes[:, j]
        valid = geno .>= 0
        n_valid = sum(valid)

        # Calculate MAF
        if n_valid > 0
            maf = sum(geno[valid]) / (2 * n_valid)
            maf = min(maf, 1 - maf)
        else
            maf = 0.0
        end

        # Skip low MAF markers
        if maf < min_maf || n_valid < 30
            push!(marker_ids, j)
            push!(effects, NaN)
            push!(se_values, NaN)
            push!(t_stats, NaN)
            push!(p_values, NaN)
            push!(maf_values, maf)
            push!(n_obs_values, n_valid)
            continue
        end

        # Get genotype vector
        g = Float64.(geno)
        g[.!valid] .= mean(g[valid])  # Impute missing

        if model == :linear
            result = _gwas_linear(y_f, g, X_base)
        elseif model == :logistic
            result = _gwas_logistic(y_f, g, X_base)
        else  # mixed
            result = _gwas_mixed(y_f, g, X_base, kinship)
        end

        push!(marker_ids, j)
        push!(effects, result.effect)
        push!(se_values, result.se)
        push!(t_stats, result.t_stat)
        push!(p_values, result.p_value)
        push!(maf_values, maf)
        push!(n_obs_values, n_valid)
    end

    # Calculate genomic inflation factor
    valid_p = filter(!isnan, p_values)
    if length(valid_p) > 0
        chi_sq = quantile.(Chisq(1), 1 .- valid_p)
        lambda_gc = median(chi_sq) / 0.4549  # Expected median for χ²(1)
    else
        lambda_gc = 1.0
    end

    return GWASResult(
        marker_ids,
        fill(0, m),  # Chromosomes (placeholder)
        collect(1.0:m),  # Positions (placeholder)
        effects,
        se_values,
        t_stats,
        p_values,
        maf_values,
        n_obs_values,
        model,
        correction,
        lambda_gc
    )
end

"""
    _gwas_linear(y::AbstractVector{Float64},
                 g::AbstractVector{Float64},
                 X_base::AbstractMatrix{Float64}) -> NamedTuple

Linear regression for GWAS.
"""
function _gwas_linear(y::AbstractVector{Float64},
                      g::AbstractVector{Float64},
                      X_base::AbstractMatrix{Float64})
    n = length(y)
    X = hcat(X_base, g)
    p = size(X, 2)

    # OLS
    β = X \ y
    residuals = y - X * β
    σ² = sum(residuals.^2) / (n - p)

    # Standard error of marker effect
    XtX_inv = inv(X' * X)
    se = sqrt(σ² * XtX_inv[end, end])

    effect = β[end]
    t_stat = effect / se
    df = n - p
    p_value = 2 * (1 - cdf(TDist(df), abs(t_stat)))

    return (effect=effect, se=se, t_stat=t_stat, p_value=p_value)
end

"""
    _gwas_logistic(y::AbstractVector{Float64},
                   g::AbstractVector{Float64},
                   X_base::AbstractMatrix{Float64}) -> NamedTuple

Logistic regression for GWAS (binary traits).
"""
function _gwas_logistic(y::AbstractVector{Float64},
                        g::AbstractVector{Float64},
                        X_base::AbstractMatrix{Float64})
    n = length(y)
    X = hcat(X_base, g)
    p = size(X, 2)

    # Check binary response
    y_binary = y .> median(y)

    # Newton-Raphson for logistic regression
    β = zeros(p)
    maxiter = 25
    tol = 1e-6

    for _ in 1:maxiter
        η = X * β
        μ = 1 ./ (1 .+ exp.(-η))
        μ = clamp.(μ, 1e-10, 1-1e-10)

        W = Diagonal(μ .* (1 .- μ))
        XtWX = X' * W * X
        XtWX += 1e-6 * I(p)  # Regularization

        score = X' * (y_binary - μ)
        Δβ = XtWX \ score

        if norm(Δβ) < tol
            break
        end

        β = β + Δβ
    end

    # Standard errors
    η = X * β
    μ = 1 ./ (1 .+ exp.(-η))
    μ = clamp.(μ, 1e-10, 1-1e-10)
    W = Diagonal(μ .* (1 .- μ))
    XtWX = X' * W * X
    XtWX += 1e-6 * I(p)

    se = sqrt(inv(XtWX)[end, end])
    effect = β[end]
    z_stat = effect / se
    p_value = 2 * (1 - cdf(Normal(), abs(z_stat)))

    return (effect=effect, se=se, t_stat=z_stat, p_value=p_value)
end

"""
    _gwas_mixed(y::AbstractVector{Float64},
                g::AbstractVector{Float64},
                X_base::AbstractMatrix{Float64},
                K::AbstractMatrix{Float64}) -> NamedTuple

Mixed model association test (EMMAX-style).
"""
function _gwas_mixed(y::AbstractVector{Float64},
                     g::AbstractVector{Float64},
                     X_base::AbstractMatrix{Float64},
                     K::AbstractMatrix{Float64})
    n = length(y)
    X = hcat(X_base, g)
    p = size(X, 2)

    # Estimate variance components (simplified)
    # Use spectral decomposition for efficiency
    eigenK = eigen(Symmetric(K))
    U = eigenK.vectors
    λ = eigenK.values

    # Transform data
    y_t = U' * y
    X_t = U' * X

    # Grid search for heritability
    best_ll = -Inf
    best_δ = 1.0

    for h² in 0.1:0.1:0.9
        δ = (1 - h²) / h²
        D_inv = Diagonal(1 ./ (λ .+ δ))

        XtDX = X_t' * D_inv * X_t
        XtDy = X_t' * D_inv * y_t
        β = XtDX \ XtDy

        residuals = y_t - X_t * β
        σ² = (residuals' * D_inv * residuals) / n

        ll = -0.5 * (n * log(2π * σ²) + sum(log.(λ .+ δ)) +
                     (residuals' * D_inv * residuals) / σ²)

        if ll > best_ll
            best_ll = ll
            best_δ = δ
        end
    end

    # Final estimates
    D_inv = Diagonal(1 ./ (λ .+ best_δ))
    XtDX = X_t' * D_inv * X_t
    XtDy = X_t' * D_inv * y_t
    β = XtDX \ XtDy

    residuals = y_t - X_t * β
    σ² = (residuals' * D_inv * residuals) / (n - p)

    # Standard error
    se = sqrt(σ² * inv(XtDX)[end, end])
    effect = β[end]
    t_stat = effect / se
    p_value = 2 * (1 - cdf(TDist(n - p), abs(t_stat)))

    return (effect=effect, se=se, t_stat=t_stat, p_value=p_value)
end

"""
    compute_pca_covariates(genotypes::AbstractMatrix{<:Integer};
                          n_components::Int=10) -> Matrix{Float64}

Compute PCA covariates for population structure correction.

# Arguments
- `genotypes`: Genotype matrix
- `n_components`: Number of principal components

# Returns
Matrix of principal component scores

# Reference
Xu (2022), Section 15.2
Price et al. (2006)
"""
function compute_pca_covariates(genotypes::AbstractMatrix{<:Integer};
                                n_components::Int=10)
    n, m = size(genotypes)

    # Convert and center genotypes
    G = Float64.(genotypes)

    # Replace missing with mean
    for j in 1:m
        col = G[:, j]
        valid = genotypes[:, j] .>= 0
        if any(valid)
            G[.!valid, j] .= mean(col[valid])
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

    # SVD for PCA
    G_centered = G .- mean(G, dims=1)
    F = svd(G_centered)

    n_comp = min(n_components, min(n, m) - 1)
    return F.U[:, 1:n_comp]
end

"""
    compute_kinship(genotypes::AbstractMatrix{<:Integer}) -> Matrix{Float64}

Compute kinship matrix from genotypes using VanRaden method.

# Reference
VanRaden (2008)
"""
function compute_kinship(genotypes::AbstractMatrix{<:Integer})
    n, m = size(genotypes)

    # Convert genotypes
    W = Float64.(genotypes)

    # Replace missing
    for j in 1:m
        valid = genotypes[:, j] .>= 0
        if any(valid)
            W[.!valid, j] .= mean(W[valid, j])
        end
    end

    # Allele frequencies
    p = vec(mean(W, dims=1)) ./ 2
    p = clamp.(p, 0.01, 0.99)

    # Center
    P = 2 .* p'
    Z = W .- P

    # Scale
    denom = 2 * sum(p .* (1 .- p))

    K = (Z * Z') / denom

    return K
end

"""
    genomic_control(p_values::AbstractVector{<:Real}) -> Vector{Float64}

Apply genomic control correction to p-values.

# Arguments
- `p_values`: Uncorrected p-values

# Returns
Corrected p-values

# Mathematical Background
Genomic control divides test statistics by λ_gc:
    χ²_corrected = χ²_observed / λ_gc

where λ_gc = median(χ²) / 0.4549

# Reference
Devlin & Roeder (1999)
"""
function genomic_control(p_values::AbstractVector{<:Real})
    valid = .!isnan.(p_values) .& (p_values .> 0) .& (p_values .< 1)
    valid_p = p_values[valid]

    if length(valid_p) == 0
        return p_values
    end

    # Calculate λ_gc
    chi_sq = quantile.(Chisq(1), 1 .- valid_p)
    lambda_gc = median(chi_sq) / 0.4549

    if lambda_gc < 1
        lambda_gc = 1.0
    end

    # Correct p-values
    corrected = copy(Float64.(p_values))
    chi_sq_all = quantile.(Chisq(1), 1 .- p_values[valid])
    chi_sq_corrected = chi_sq_all ./ lambda_gc
    corrected[valid] = 1 .- cdf.(Chisq(1), chi_sq_corrected)

    return corrected
end

"""
    manhattan_data(result::GWASResult,
                   positions::AbstractVector{<:Real},
                   chromosomes::AbstractVector{<:Integer}) -> DataFrame

Prepare data for Manhattan plot.

# Arguments
- `result`: GWASResult from GWAS
- `positions`: Base pair positions
- `chromosomes`: Chromosome assignments

# Returns
DataFrame with cumulative positions and -log10(p)
"""
function manhattan_data(result::GWASResult,
                        positions::AbstractVector{<:Real},
                        chromosomes::AbstractVector{<:Integer})
    n = length(result.p_values)
    @assert length(positions) == n "Position length must match"
    @assert length(chromosomes) == n "Chromosome length must match"

    # Calculate cumulative positions
    chr_max = Dict{Int, Float64}()
    for chr in unique(chromosomes)
        mask = chromosomes .== chr
        chr_max[chr] = maximum(positions[mask])
    end

    chr_offset = Dict{Int, Float64}()
    offset = 0.0
    for chr in sort(unique(chromosomes))
        chr_offset[chr] = offset
        offset += chr_max[chr] + 1e7  # Gap between chromosomes
    end

    cum_pos = [positions[i] + chr_offset[chromosomes[i]] for i in 1:n]

    # -log10 p-values
    log_p = -log10.(result.p_values)
    log_p[isnan.(log_p)] .= 0.0
    log_p[isinf.(log_p)] .= 30.0  # Cap at 30

    return DataFrame(
        marker = 1:n,
        chromosome = chromosomes,
        position = positions,
        cumulative_position = cum_pos,
        p_value = result.p_values,
        log10_p = log_p,
        effect = result.effects,
        maf = result.maf
    )
end

"""
    qq_data(p_values::AbstractVector{<:Real}) -> DataFrame

Prepare data for QQ plot.

# Arguments
- `p_values`: GWAS p-values

# Returns
DataFrame with observed and expected -log10(p)
"""
function qq_data(p_values::AbstractVector{<:Real})
    valid = .!isnan.(p_values) .& (p_values .> 0) .& (p_values .< 1)
    p_valid = sort(p_values[valid])
    n = length(p_valid)

    # Expected p-values under null
    expected = (1:n) ./ (n + 1)

    return DataFrame(
        expected = -log10.(expected),
        observed = -log10.(p_valid)
    )
end

"""
    significant_snps(result::GWASResult;
                     threshold::Real=5e-8,
                     method::Symbol=:bonferroni) -> DataFrame

Identify significant SNPs from GWAS.

# Arguments
- `result`: GWASResult
- `threshold`: Significance threshold
- `method`: Multiple testing correction (:none, :bonferroni, :fdr)

# Returns
DataFrame of significant markers
"""
function significant_snps(result::GWASResult;
                          threshold::Real=5e-8,
                          method::Symbol=:bonferroni)
    p_values = result.p_values
    n_tests = sum(.!isnan.(p_values))

    if method == :bonferroni
        adj_threshold = threshold / n_tests
    elseif method == :fdr
        # Benjamini-Hochberg
        adj_threshold = threshold  # Will apply FDR correction
        p_sorted = sort(filter(!isnan, p_values))
        ranks = 1:length(p_sorted)
        bh_thresholds = ranks .* threshold ./ length(p_sorted)

        sig_idx = findfirst(p_sorted .> bh_thresholds)
        if isnothing(sig_idx)
            adj_threshold = maximum(p_sorted)
        elseif sig_idx > 1
            adj_threshold = p_sorted[sig_idx - 1]
        else
            adj_threshold = 0.0
        end
    else
        adj_threshold = threshold
    end

    # Find significant markers
    sig_mask = p_values .< adj_threshold

    return DataFrame(
        marker = result.marker_ids[sig_mask],
        effect = result.effects[sig_mask],
        se = result.se[sig_mask],
        p_value = p_values[sig_mask],
        maf = result.maf[sig_mask]
    )
end

"""
    clump_snps(result::GWASResult,
               genotypes::AbstractMatrix{<:Integer},
               positions::AbstractVector{<:Real};
               p_threshold::Real=5e-8,
               r2_threshold::Real=0.1,
               window::Real=500000) -> Vector{Int}

LD clumping to identify independent significant signals.

# Arguments
- `result`: GWASResult
- `genotypes`: Genotype matrix
- `positions`: Base pair positions
- `p_threshold`: Significance threshold
- `r2_threshold`: LD threshold for clumping
- `window`: Window size in base pairs

# Returns
Vector of lead SNP indices

# Reference
Xu (2022), Section 15.3
"""
function clump_snps(result::GWASResult,
                    genotypes::AbstractMatrix{<:Integer},
                    positions::AbstractVector{<:Real};
                    p_threshold::Real=5e-8,
                    r2_threshold::Real=0.1,
                    window::Real=500000)
    p_values = result.p_values

    # Get significant SNPs sorted by p-value
    sig_idx = findall(p_values .< p_threshold)
    if length(sig_idx) == 0
        return Int[]
    end

    order = sortperm(p_values[sig_idx])
    sig_idx = sig_idx[order]

    lead_snps = Int[]
    clumped = Set{Int}()

    for idx in sig_idx
        if idx in clumped
            continue
        end

        push!(lead_snps, idx)

        # Find SNPs in window
        nearby = findall(abs.(positions .- positions[idx]) .< window)

        for j in nearby
            if j == idx || j in clumped
                continue
            end

            # Calculate r²
            r2 = marker_LD(genotypes[:, idx], genotypes[:, j])

            if !isnan(r2) && r2 > r2_threshold
                push!(clumped, j)
            end
        end
    end

    return lead_snps
end
