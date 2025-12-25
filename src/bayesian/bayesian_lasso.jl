# ============================================================================
# Bayesian LASSO for Genomic Selection
# From Xu (2022) Quantitative Genetics, Chapter 17
#
# The Bayesian LASSO places Laplace (double exponential) priors on regression
# coefficients, which can be represented as a scale mixture of normals.
# ============================================================================

"""
    BayesLassoResult

Structure for Bayesian LASSO results.
"""
struct BayesLassoResult
    marker_effects::Vector{Float64}
    marker_se::Vector{Float64}
    τ²::Vector{Float64}            # Latent scale parameters
    λ::Float64                      # Regularization parameter
    σ²_e::Float64
    gebv::Vector{Float64}
    samples::Dict{Symbol, Matrix{Float64}}
    n_iter::Int
    burnin::Int
end

"""
    bayesian_lasso(y::AbstractVector{<:Real},
                  X::AbstractMatrix{<:Real},
                  Z::AbstractMatrix{<:Real};
                  λ²::Real=0.0,
                  n_iter::Int=10000,
                  burnin::Int=2000,
                  thin::Int=10) -> BayesLassoResult

Bayesian LASSO for genomic prediction.

# Arguments
- `y`: Phenotypic values
- `X`: Fixed effects design matrix
- `Z`: Marker genotype matrix
- `λ²`: Regularization parameter (estimated if 0)
- `n_iter`, `burnin`, `thin`: MCMC parameters

# Returns
BayesLassoResult with marker effects and predictions

# Mathematical Background
The Bayesian LASSO uses a Laplace (double exponential) prior:
    p(uⱼ|λ) = (λ/2) × exp(-λ|uⱼ|)

This can be represented as a scale mixture of normals:
    uⱼ|τ²ⱼ ~ N(0, σ²_e × τ²ⱼ)
    τ²ⱼ ~ Exp(λ²/2)

The Laplace prior produces sparse solutions with many small effects.

# Reference
Xu (2022), Section 17.6: Bayesian LASSO
Park & Casella (2008)

# Examples
```julia
result = bayesian_lasso(y, X, Z, n_iter=50000, burnin=10000)
sparse_effects = result.marker_effects
```
"""
function bayesian_lasso(y::AbstractVector{<:Real},
                        X::AbstractMatrix{<:Real},
                        Z::AbstractMatrix{<:Real};
                        λ²::Real=0.0,
                        n_iter::Int=10000,
                        burnin::Int=2000,
                        thin::Int=10)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    y_f = Float64.(y)

    # Initialize λ² if not provided
    if λ² == 0.0
        λ² = m / sum(abs.(Z \ (y_f .- mean(y_f))))^2
    end

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    τ² = ones(m)
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    τ²_samples = zeros(n_samples, m)
    λ²_samples = zeros(n_samples)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample marker effects
        residual = y_f - X * β

        for j in 1:m
            residual_j = residual + Z[:, j] * u[j]
            z_j = Z[:, j]
            zjzj = sum(z_j.^2)
            zjr = sum(z_j .* residual_j)

            # Posterior for u[j] given τ²[j]
            post_var = σ²_e * τ²[j] / (zjzj * τ²[j] + 1)
            post_mean = post_var * zjr / σ²_e

            u[j] = rand(Normal(post_mean, sqrt(post_var)))
            residual = residual_j - z_j * u[j]
        end

        # Sample τ² (inverse Gaussian)
        for j in 1:m
            μ_ig = sqrt(λ² * σ²_e / u[j]^2)
            λ_ig = λ²

            # Sample from inverse Gaussian
            τ²[j] = sample_inverse_gaussian(μ_ig, λ_ig)
        end

        # Sample λ² (Gamma posterior)
        shape_λ = m + 1
        rate_λ = sum(τ²) / 2
        λ² = rand(Gamma(shape_λ, 1/rate_λ))

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (n + m) / 2
        rate_e = (sum(residual.^2) + sum(u.^2 ./ τ²)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            τ²_samples[sample_idx, :] = τ²
            λ²_samples[sample_idx] = λ²
            σ²_e_samples[sample_idx] = σ²_e
        end
    end

    # Posterior summaries
    u_mean = vec(mean(u_samples, dims=1))
    u_se = vec(std(u_samples, dims=1))
    τ²_mean = vec(mean(τ²_samples, dims=1))
    λ_mean = sqrt(mean(λ²_samples))
    σ²_e_mean = mean(σ²_e_samples)

    gebv = Z * u_mean

    return BayesLassoResult(
        u_mean, u_se, τ²_mean, λ_mean, σ²_e_mean, gebv,
        Dict(:u => u_samples, :τ² => τ²_samples,
             :λ² => reshape(λ²_samples, :, 1)),
        n_iter, burnin
    )
end

"""
    sample_inverse_gaussian(μ::Real, λ::Real) -> Float64

Sample from inverse Gaussian distribution.

# Arguments
- `μ`: Mean parameter
- `λ`: Shape parameter

# Returns
Sample from IG(μ, λ)

# Reference
Michael et al. (1976)
"""
function sample_inverse_gaussian(μ::Real, λ::Real)
    if μ ≤ 0 || λ ≤ 0
        return 1.0
    end

    ν = rand(Normal())
    y = ν^2
    x = μ + 0.5 * μ^2 * y / λ - 0.5 * (μ / λ) * sqrt(4 * μ * λ * y + μ^2 * y^2)

    if rand() < μ / (μ + x)
        return x
    else
        return μ^2 / x
    end
end

"""
    bayesian_elastic_net(y::AbstractVector{<:Real},
                        X::AbstractMatrix{<:Real},
                        Z::AbstractMatrix{<:Real};
                        α::Real=0.5,
                        λ::Real=0.0,
                        n_iter::Int=10000,
                        burnin::Int=2000,
                        thin::Int=10) -> NamedTuple

Bayesian Elastic Net for genomic prediction.

# Arguments
- `y`: Phenotypic values
- `X`: Fixed effects design matrix
- `Z`: Marker genotype matrix
- `α`: Mixing parameter (0=ridge, 1=LASSO)
- `λ`: Regularization parameter
- `n_iter`, `burnin`, `thin`: MCMC parameters

# Returns
Named tuple with marker effects and predictions

# Mathematical Background
The Elastic Net combines L1 and L2 penalties:
    Prior: exp(-λ₁|uⱼ| - λ₂u²ⱼ/2)

where λ₁ = αλ and λ₂ = (1-α)λ

# Reference
Li & Lin (2010)
"""
function bayesian_elastic_net(y::AbstractVector{<:Real},
                              X::AbstractMatrix{<:Real},
                              Z::AbstractMatrix{<:Real};
                              α::Real=0.5,
                              λ::Real=0.0,
                              n_iter::Int=10000,
                              burnin::Int=2000,
                              thin::Int=10)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    y_f = Float64.(y)

    # Initialize λ if not provided
    if λ == 0.0
        λ = 2 * m / var(y_f)
    end

    λ₁ = α * λ
    λ₂ = (1 - α) * λ

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    τ² = ones(m)
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample marker effects
        residual = y_f - X * β

        for j in 1:m
            residual_j = residual + Z[:, j] * u[j]
            z_j = Z[:, j]
            zjzj = sum(z_j.^2)
            zjr = sum(z_j .* residual_j)

            # Posterior variance includes L2 penalty
            post_var = σ²_e / (zjzj + λ₂ + 1/τ²[j])
            post_mean = post_var * zjr / σ²_e

            u[j] = rand(Normal(post_mean, sqrt(post_var)))
            residual = residual_j - z_j * u[j]
        end

        # Sample τ² (for L1 component)
        for j in 1:m
            if λ₁ > 0 && u[j] != 0
                μ_ig = sqrt(λ₁^2 * σ²_e / u[j]^2)
                λ_ig = λ₁^2
                τ²[j] = sample_inverse_gaussian(μ_ig, λ_ig)
            else
                τ²[j] = 1.0
            end
        end

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (n + m) / 2
        rate_e = (sum(residual.^2) + λ₂ * sum(u.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
        end
    end

    u_mean = vec(mean(u_samples, dims=1))
    gebv = Z * u_mean

    return (
        marker_effects = u_mean,
        gebv = gebv,
        σ²_e = σ²_e,
        α = α,
        λ = λ,
        samples = u_samples
    )
end

"""
    group_lasso(y::AbstractVector{<:Real},
               X::AbstractMatrix{<:Real},
               Z::AbstractMatrix{<:Real},
               groups::AbstractVector{<:Integer};
               n_iter::Int=10000,
               burnin::Int=2000,
               thin::Int=10) -> NamedTuple

Bayesian Group LASSO for genomic prediction.

# Arguments
- `y`: Phenotypic values
- `X`: Fixed effects design matrix
- `Z`: Marker genotype matrix
- `groups`: Group assignments for each marker
- `n_iter`, `burnin`, `thin`: MCMC parameters

# Returns
Named tuple with marker effects

# Mathematical Background
Group LASSO penalizes groups of variables together:
    Prior: Πg exp(-λg ||ug||₂)

This is useful when markers are grouped by gene or pathway.

# Reference
Xu (2022), Section 17.7
"""
function group_lasso(y::AbstractVector{<:Real},
                     X::AbstractMatrix{<:Real},
                     Z::AbstractMatrix{<:Real},
                     groups::AbstractVector{<:Integer};
                     n_iter::Int=10000,
                     burnin::Int=2000,
                     thin::Int=10)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    @assert length(groups) == m "Group vector must match number of markers"

    y_f = Float64.(y)
    unique_groups = unique(groups)
    n_groups = length(unique_groups)

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    τ²_group = ones(n_groups)
    σ²_e = var(y_f) * 0.5
    λ² = m / var(y_f)

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample marker effects within groups
        residual = y_f - X * β

        for (g_idx, g) in enumerate(unique_groups)
            markers_in_group = findall(groups .== g)
            ng = length(markers_in_group)

            if ng == 0
                continue
            end

            # Update residual for this group
            residual_g = residual + Z[:, markers_in_group] * u[markers_in_group]

            # Posterior for group
            Z_g = Z[:, markers_in_group]
            ZgZg = Z_g' * Z_g
            Zgr = Z_g' * residual_g

            C = ZgZg / σ²_e + I(ng) / (σ²_e * τ²_group[g_idx])
            C_inv = inv(C)
            u_mean = C_inv * Zgr / σ²_e

            u[markers_in_group] = rand(MvNormal(u_mean, Symmetric(C_inv)))
            residual = residual_g - Z_g * u[markers_in_group]
        end

        # Sample τ²_group
        for (g_idx, g) in enumerate(unique_groups)
            markers_in_group = findall(groups .== g)
            ng = length(markers_in_group)
            u_g = u[markers_in_group]
            norm_ug = sqrt(sum(u_g.^2))

            if norm_ug > 0
                μ_ig = sqrt(λ² * σ²_e / norm_ug^2 * ng)
                λ_ig = λ² * ng
                τ²_group[g_idx] = sample_inverse_gaussian(μ_ig, λ_ig)
            else
                τ²_group[g_idx] = 1.0
            end
        end

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (n + m) / 2
        ss_u = sum(u.^2 ./ [τ²_group[findfirst(unique_groups .== g)] for g in groups])
        rate_e = (sum(residual.^2) + ss_u) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
        end
    end

    u_mean = vec(mean(u_samples, dims=1))
    gebv = Z * u_mean

    return (
        marker_effects = u_mean,
        gebv = gebv,
        group_effects = τ²_group,
        samples = u_samples
    )
end

"""
    spike_slab_lasso(y::AbstractVector{<:Real},
                    X::AbstractMatrix{<:Real},
                    Z::AbstractMatrix{<:Real};
                    λ₀::Real=100.0,
                    λ₁::Real=1.0,
                    π::Real=0.1,
                    n_iter::Int=10000,
                    burnin::Int=2000,
                    thin::Int=10) -> NamedTuple

Spike-and-Slab LASSO for genomic prediction.

# Arguments
- `y`: Phenotypic values
- `X`: Fixed effects design matrix
- `Z`: Marker genotype matrix
- `λ₀`: Spike parameter (large = tight prior)
- `λ₁`: Slab parameter (small = diffuse prior)
- `π`: Prior inclusion probability
- `n_iter`, `burnin`, `thin`: MCMC parameters

# Returns
Named tuple with effects and inclusion probabilities

# Mathematical Background
Spike-and-Slab LASSO combines:
- Spike: Laplace(0, 1/λ₀) for zero effects
- Slab: Laplace(0, 1/λ₁) for non-zero effects

This provides better variable selection than standard LASSO.

# Reference
Ročková & George (2018)
"""
function spike_slab_lasso(y::AbstractVector{<:Real},
                          X::AbstractMatrix{<:Real},
                          Z::AbstractMatrix{<:Real};
                          λ₀::Real=100.0,
                          λ₁::Real=1.0,
                          π::Real=0.1,
                          n_iter::Int=10000,
                          burnin::Int=2000,
                          thin::Int=10)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    y_f = Float64.(y)

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    γ = zeros(Int, m)  # Inclusion indicators
    τ² = ones(m)
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    γ_samples = zeros(Int, n_samples, m)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample marker effects and indicators
        residual = y_f - X * β

        for j in 1:m
            residual_j = residual + Z[:, j] * u[j]
            z_j = Z[:, j]
            zjzj = sum(z_j.^2)
            zjr = sum(z_j .* residual_j)

            # Calculate posterior for both states
            # γ = 0 (spike)
            λ_spike = λ₀^2
            post_var_0 = σ²_e * τ²[j] / (zjzj * τ²[j] + 1)
            # Use λ₀ for τ² update when spike

            # γ = 1 (slab)
            λ_slab = λ₁^2
            post_var_1 = σ²_e / (zjzj + λ_slab)
            post_mean_1 = post_var_1 * zjr / σ²_e

            # Log posterior odds
            log_bf = 0.5 * (log(post_var_1 / post_var_0) +
                           post_mean_1^2 / post_var_1)

            prior_odds = π / (1 - π)
            post_odds = prior_odds * exp(log_bf)
            pip = post_odds / (1 + post_odds)

            γ[j] = rand() < pip ? 1 : 0

            # Sample u[j] from appropriate posterior
            if γ[j] == 1
                # Slab
                post_var = σ²_e / (zjzj + λ_slab)
                post_mean = post_var * zjr / σ²_e
                u[j] = rand(Normal(post_mean, sqrt(post_var)))
            else
                # Spike (very concentrated)
                post_var = σ²_e / (zjzj + λ_spike)
                post_mean = post_var * zjr / σ²_e
                u[j] = rand(Normal(post_mean, sqrt(post_var)))
            end

            residual = residual_j - z_j * u[j]
        end

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (n + m) / 2
        rate_e = sum(residual.^2) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Update π
        n_included = sum(γ)
        π = rand(Beta(1 + n_included, 1 + m - n_included))

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            γ_samples[sample_idx, :] = γ
        end
    end

    u_mean = vec(mean(u_samples, dims=1))
    pip = vec(mean(γ_samples, dims=1))
    gebv = Z * u_mean

    return (
        marker_effects = u_mean,
        pip = pip,
        gebv = gebv,
        σ²_e = σ²_e,
        samples = u_samples
    )
end
