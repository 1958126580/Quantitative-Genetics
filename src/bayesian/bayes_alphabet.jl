# ============================================================================
# Bayesian Alphabet Models for Genomic Selection
# From Xu (2022) Quantitative Genetics, Chapter 17
#
# The "Bayesian alphabet" refers to a family of Bayesian regression models
# for genomic prediction with different prior distributions on marker effects.
# ============================================================================

"""
    BayesResult

Structure for Bayesian genomic selection results.
"""
struct BayesResult
    marker_effects::Vector{Float64}
    marker_variance::Vector{Float64}
    gebv::Vector{Float64}
    σ²_e::Float64
    σ²_g::Float64
    π::Float64
    hyperparameters::Dict{Symbol, Float64}
    samples::Dict{Symbol, Matrix{Float64}}
    n_iter::Int
    burnin::Int
    method::Symbol
end

"""
    bayes_a(y::AbstractVector{<:Real},
            X::AbstractMatrix{<:Real},
            Z::AbstractMatrix{<:Real};
            n_iter::Int=10000,
            burnin::Int=2000,
            thin::Int=10,
            df::Real=4.0,
            scale::Real=0.0) -> BayesResult

BayesA for genomic prediction.

# Arguments
- `y`: Phenotypic values
- `X`: Fixed effects design matrix
- `Z`: Marker genotype matrix (scaled)
- `n_iter`, `burnin`, `thin`: MCMC parameters
- `df`: Degrees of freedom for scaled inverse chi-square prior
- `scale`: Scale parameter for prior (estimated if 0)

# Returns
BayesResult with marker effects and predictions

# Mathematical Background
BayesA assumes each marker has its own variance:
    y = Xβ + Zu + e
    uⱼ ~ N(0, σ²ⱼ)
    σ²ⱼ ~ scaled-Inv-χ²(ν, S)
    σ²_e ~ scaled-Inv-χ²(ν_e, S_e)

This allows marker-specific shrinkage, with more shrinkage for
markers with smaller effects.

# Reference
Xu (2022), Section 17.1: BayesA
Meuwissen et al. (2001)

# Examples
```julia
result = bayes_a(y, X, Z, n_iter=50000, burnin=10000)
gebv = result.gebv
```
"""
function bayes_a(y::AbstractVector{<:Real},
                 X::AbstractMatrix{<:Real},
                 Z::AbstractMatrix{<:Real};
                 n_iter::Int=10000,
                 burnin::Int=2000,
                 thin::Int=10,
                 df::Real=4.0,
                 scale::Real=0.0)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    y_f = Float64.(y)
    y_mean = mean(y_f)
    y_centered = y_f .- y_mean

    # Estimate scale if not provided
    if scale == 0.0
        σ²_total = var(y_f)
        scale = σ²_total * 0.5 * (df - 2) / (df * m)
    end

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    σ²_marker = fill(scale * df / (df - 2), m)
    σ²_e = var(y_f) * 0.5

    # Prior parameters
    ν = df
    S = scale

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample marker effects one by one
        residual = y_f - X * β

        for j in 1:m
            # Remove effect of marker j
            residual_j = residual + Z[:, j] * u[j]

            # Posterior for u[j]
            z_j = Z[:, j]
            zjzj = sum(z_j.^2)
            zjr = sum(z_j .* residual_j)

            post_var = 1 / (zjzj / σ²_e + 1 / σ²_marker[j])
            post_mean = post_var * zjr / σ²_e

            u[j] = rand(Normal(post_mean, sqrt(post_var)))

            # Update residual
            residual = residual_j - z_j * u[j]
        end

        # Sample marker variances
        for j in 1:m
            shape = (ν + 1) / 2
            rate = (ν * S + u[j]^2) / 2
            σ²_marker[j] = rand(InverseGamma(shape, rate))
        end

        # Sample residual variance
        residual = y_f - X * β - Z * u
        shape_e = (ν + n) / 2
        rate_e = (ν * S + sum(residual.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            σ²_e_samples[sample_idx] = σ²_e
        end
    end

    # Posterior means
    u_mean = vec(mean(u_samples, dims=1))
    σ²_e_mean = mean(σ²_e_samples)
    σ²_g_mean = sum(σ²_marker)

    # GEBVs
    gebv = Z * u_mean

    return BayesResult(
        u_mean, σ²_marker, gebv, σ²_e_mean, σ²_g_mean, 1.0,
        Dict(:df => df, :scale => scale),
        Dict(:u => u_samples),
        n_iter, burnin, :BayesA
    )
end

"""
    bayes_b(y::AbstractVector{<:Real},
            X::AbstractMatrix{<:Real},
            Z::AbstractMatrix{<:Real};
            π::Real=0.95,
            n_iter::Int=10000,
            burnin::Int=2000,
            thin::Int=10,
            df::Real=4.0,
            scale::Real=0.0) -> BayesResult

BayesB for genomic prediction with variable selection.

# Arguments
- Same as BayesA
- `π`: Prior probability that a marker has zero effect

# Returns
BayesResult with marker effects and inclusion probabilities

# Mathematical Background
BayesB extends BayesA with a spike-and-slab prior:
    uⱼ = 0 with probability π
    uⱼ ~ N(0, σ²ⱼ) with probability (1-π)
    σ²ⱼ ~ scaled-Inv-χ²(ν, S)

This performs variable selection by allowing markers to have
exactly zero effect.

# Reference
Xu (2022), Section 17.2: BayesB
Meuwissen et al. (2001)
"""
function bayes_b(y::AbstractVector{<:Real},
                 X::AbstractMatrix{<:Real},
                 Z::AbstractMatrix{<:Real};
                 π::Real=0.95,
                 n_iter::Int=10000,
                 burnin::Int=2000,
                 thin::Int=10,
                 df::Real=4.0,
                 scale::Real=0.0)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    y_f = Float64.(y)

    # Estimate scale
    if scale == 0.0
        σ²_total = var(y_f)
        scale = σ²_total * 0.5 * (df - 2) / (df * m * (1 - π))
    end

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    δ = zeros(Int, m)  # Inclusion indicators
    σ²_marker = fill(scale * df / (df - 2), m)
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    δ_samples = zeros(Int, n_samples, m)
    σ²_e_samples = zeros(n_samples)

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

            # Posterior for δ[j]
            # Log Bayes factor for inclusion
            post_var_1 = 1 / (zjzj / σ²_e + 1 / σ²_marker[j])
            post_mean_1 = post_var_1 * zjr / σ²_e

            log_bf = 0.5 * log(σ²_marker[j] / (σ²_marker[j] + zjzj * σ²_e / zjzj)) +
                     0.5 * post_mean_1^2 / post_var_1

            # Posterior inclusion probability
            prior_odds = (1 - π) / π
            post_odds = prior_odds * exp(log_bf)
            pip = post_odds / (1 + post_odds)

            δ[j] = rand() < pip ? 1 : 0

            # Sample u[j]
            if δ[j] == 1
                u[j] = rand(Normal(post_mean_1, sqrt(post_var_1)))
            else
                u[j] = 0.0
            end

            residual = residual_j - z_j * u[j]
        end

        # Sample marker variances (only for included markers)
        for j in 1:m
            if δ[j] == 1
                shape = (df + 1) / 2
                rate = (df * scale + u[j]^2) / 2
                σ²_marker[j] = rand(InverseGamma(shape, rate))
            end
        end

        # Sample residual variance
        residual = y_f - X * β - Z * u
        shape_e = (df + n) / 2
        rate_e = (df * scale + sum(residual.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            δ_samples[sample_idx, :] = δ
            σ²_e_samples[sample_idx] = σ²_e
        end
    end

    # Posterior means
    u_mean = vec(mean(u_samples, dims=1))
    pip_mean = vec(mean(δ_samples, dims=1))
    σ²_e_mean = mean(σ²_e_samples)

    gebv = Z * u_mean

    return BayesResult(
        u_mean, σ²_marker, gebv, σ²_e_mean, sum(σ²_marker), π,
        Dict(:df => df, :scale => scale, :pip => pip_mean),
        Dict(:u => u_samples, :δ => Float64.(δ_samples)),
        n_iter, burnin, :BayesB
    )
end

"""
    bayes_cpi(y::AbstractVector{<:Real},
              X::AbstractMatrix{<:Real},
              Z::AbstractMatrix{<:Real};
              π::Real=0.95,
              n_iter::Int=10000,
              burnin::Int=2000,
              thin::Int=10) -> BayesResult

BayesCπ for genomic prediction.

# Arguments
- Same as BayesB
- `π`: Initial value (will be estimated)

# Returns
BayesResult with marker effects

# Mathematical Background
BayesCπ differs from BayesB in two ways:
1. All non-zero markers share a common variance σ²_g
2. π is estimated from the data with a uniform prior

    uⱼ = 0 with probability π
    uⱼ ~ N(0, σ²_g) with probability (1-π)
    π ~ Uniform(0, 1)

# Reference
Xu (2022), Section 17.3: BayesCπ
Habier et al. (2011)
"""
function bayes_cpi(y::AbstractVector{<:Real},
                   X::AbstractMatrix{<:Real},
                   Z::AbstractMatrix{<:Real};
                   π::Real=0.95,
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
    δ = zeros(Int, m)
    σ²_g = var(y_f) * 0.5 / (m * (1 - π))
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    σ²_g_samples = zeros(n_samples)
    π_samples = zeros(n_samples)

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

            # Posterior for inclusion
            post_var_1 = 1 / (zjzj / σ²_e + 1 / σ²_g)
            post_mean_1 = post_var_1 * zjr / σ²_e

            log_bf = 0.5 * log(σ²_g / (σ²_g + σ²_e * zjzj / zjzj)) +
                     0.5 * post_mean_1^2 / post_var_1

            prior_odds = (1 - π) / π
            post_odds = prior_odds * exp(log_bf)
            pip = post_odds / (1 + post_odds)

            δ[j] = rand() < pip ? 1 : 0

            if δ[j] == 1
                u[j] = rand(Normal(post_mean_1, sqrt(post_var_1)))
            else
                u[j] = 0.0
            end

            residual = residual_j - z_j * u[j]
        end

        # Sample π from Beta posterior
        n_included = sum(δ)
        π = rand(Beta(1 + m - n_included, 1 + n_included))

        # Sample σ²_g
        if n_included > 0
            u_nonzero = u[δ .== 1]
            shape_g = (4 + n_included) / 2
            rate_g = (0.001 + sum(u_nonzero.^2)) / 2
            σ²_g = rand(InverseGamma(shape_g, rate_g))
        end

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (4 + n) / 2
        rate_e = (0.001 + sum(residual.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            σ²_g_samples[sample_idx] = σ²_g
            π_samples[sample_idx] = π
        end
    end

    u_mean = vec(mean(u_samples, dims=1))
    σ²_g_mean = mean(σ²_g_samples)
    π_mean = mean(π_samples)

    gebv = Z * u_mean

    return BayesResult(
        u_mean, fill(σ²_g_mean, m), gebv, σ²_e, σ²_g_mean, π_mean,
        Dict{Symbol, Float64}(),
        Dict(:u => u_samples),
        n_iter, burnin, :BayesCpi
    )
end

"""
    bayes_r(y::AbstractVector{<:Real},
            X::AbstractMatrix{<:Real},
            Z::AbstractMatrix{<:Real};
            n_components::Int=4,
            n_iter::Int=10000,
            burnin::Int=2000,
            thin::Int=10) -> BayesResult

BayesR for genomic prediction with mixture of normals.

# Arguments
- Same as other Bayes methods
- `n_components`: Number of mixture components

# Returns
BayesResult with marker effects

# Mathematical Background
BayesR uses a mixture of normal distributions:
    uⱼ ~ Σₖ πₖ N(0, σ²ₖ)

where σ²ₖ = 0, 0.0001σ²_g, 0.001σ²_g, 0.01σ²_g (default)

This provides more flexibility than BayesC.

# Reference
Xu (2022), Section 17.4: BayesR
Erbe et al. (2012)
"""
function bayes_r(y::AbstractVector{<:Real},
                 X::AbstractMatrix{<:Real},
                 Z::AbstractMatrix{<:Real};
                 n_components::Int=4,
                 n_iter::Int=10000,
                 burnin::Int=2000,
                 thin::Int=10)
    n = length(y)
    p_fixed = size(X, 2)
    m = size(Z, 2)

    y_f = Float64.(y)

    # Variance multipliers for components
    γ = [0.0, 0.0001, 0.001, 0.01]
    if n_components != 4
        γ = vcat([0.0], 10.0 .^ range(-4, -1, length=n_components-1))
    end

    # Initialize
    β = zeros(p_fixed)
    u = zeros(m)
    component = ones(Int, m)  # Which component each marker belongs to
    π_mix = fill(1.0/n_components, n_components)  # Mixture proportions
    σ²_g = var(y_f) * 0.5
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    component_samples = zeros(Int, n_samples, m)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample marker effects and component assignments
        residual = y_f - X * β

        for j in 1:m
            residual_j = residual + Z[:, j] * u[j]
            z_j = Z[:, j]
            zjzj = sum(z_j.^2)
            zjr = sum(z_j .* residual_j)

            # Calculate posterior probability for each component
            log_probs = zeros(n_components)
            for k in 1:n_components
                if γ[k] == 0
                    # Zero component
                    log_probs[k] = log(π_mix[k])
                else
                    σ²_k = γ[k] * σ²_g
                    post_var = 1 / (zjzj / σ²_e + 1 / σ²_k)
                    post_mean = post_var * zjr / σ²_e

                    log_probs[k] = log(π_mix[k]) +
                                   0.5 * log(post_var / σ²_k) +
                                   0.5 * post_mean^2 / post_var
                end
            end

            # Normalize
            log_probs .-= maximum(log_probs)
            probs = exp.(log_probs)
            probs ./= sum(probs)

            # Sample component
            component[j] = rand(Categorical(probs))

            # Sample effect
            if γ[component[j]] == 0
                u[j] = 0.0
            else
                σ²_k = γ[component[j]] * σ²_g
                post_var = 1 / (zjzj / σ²_e + 1 / σ²_k)
                post_mean = post_var * zjr / σ²_e
                u[j] = rand(Normal(post_mean, sqrt(post_var)))
            end

            residual = residual_j - z_j * u[j]
        end

        # Sample mixture proportions (Dirichlet posterior)
        counts = [sum(component .== k) for k in 1:n_components]
        π_mix = rand(Dirichlet(counts .+ 1.0))

        # Sample σ²_g
        ss_g = 0.0
        n_nonzero = 0
        for j in 1:m
            if component[j] > 1
                ss_g += u[j]^2 / γ[component[j]]
                n_nonzero += 1
            end
        end
        if n_nonzero > 0
            shape_g = (4 + n_nonzero) / 2
            rate_g = (0.001 + ss_g) / 2
            σ²_g = rand(InverseGamma(shape_g, rate_g))
        end

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (4 + n) / 2
        rate_e = (0.001 + sum(residual.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            component_samples[sample_idx, :] = component
        end
    end

    u_mean = vec(mean(u_samples, dims=1))
    gebv = Z * u_mean

    # Component membership probabilities
    pip = vec(mean(component_samples .> 1, dims=1))

    return BayesResult(
        u_mean, fill(σ²_g, m), gebv, σ²_e, σ²_g, 0.0,
        Dict(:pip => pip, :n_components => Float64(n_components)),
        Dict(:u => u_samples, :component => Float64.(component_samples)),
        n_iter, burnin, :BayesR
    )
end

"""
    rrblup_bayes(y::AbstractVector{<:Real},
                 X::AbstractMatrix{<:Real},
                 Z::AbstractMatrix{<:Real};
                 n_iter::Int=10000,
                 burnin::Int=2000,
                 thin::Int=10) -> BayesResult

Bayesian RR-BLUP (Ridge Regression BLUP).

# Arguments
- Same as other Bayes methods

# Returns
BayesResult with marker effects

# Mathematical Background
RR-BLUP assumes all markers share a common variance:
    uⱼ ~ N(0, σ²_u)
    σ²_u ~ scaled-Inv-χ²(ν, S)

This is equivalent to GBLUP when effects are transformed.

# Reference
Xu (2022), Section 17.5
"""
function rrblup_bayes(y::AbstractVector{<:Real},
                      X::AbstractMatrix{<:Real},
                      Z::AbstractMatrix{<:Real};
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
    σ²_u = var(y_f) / m
    σ²_e = var(y_f) * 0.5

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    u_samples = zeros(n_samples, m)
    σ²_u_samples = zeros(n_samples)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample fixed effects
        residual = y_f - Z * u
        XtX = X' * X + 1e-6 * I(p_fixed)
        β = rand(MvNormal(XtX \ (X' * residual), Symmetric(σ²_e * inv(XtX))))

        # Sample all marker effects jointly (more efficient for RR-BLUP)
        residual = y_f - X * β
        ZtZ = Z' * Z
        λ = σ²_e / σ²_u
        C = ZtZ + λ * I(m)
        C_inv = inv(C)
        u_mean = C_inv * (Z' * residual)
        u = rand(MvNormal(u_mean, Symmetric(σ²_e * C_inv)))

        # Sample σ²_u
        shape_u = (4 + m) / 2
        rate_u = (0.001 + sum(u.^2)) / 2
        σ²_u = rand(InverseGamma(shape_u, rate_u))

        # Sample σ²_e
        residual = y_f - X * β - Z * u
        shape_e = (4 + n) / 2
        rate_e = (0.001 + sum(residual.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            u_samples[sample_idx, :] = u
            σ²_u_samples[sample_idx] = σ²_u
            σ²_e_samples[sample_idx] = σ²_e
        end
    end

    u_mean = vec(mean(u_samples, dims=1))
    σ²_u_mean = mean(σ²_u_samples)
    σ²_e_mean = mean(σ²_e_samples)

    gebv = Z * u_mean

    return BayesResult(
        u_mean, fill(σ²_u_mean, m), gebv, σ²_e_mean, m * σ²_u_mean, 0.0,
        Dict{Symbol, Float64}(),
        Dict(:u => u_samples, :σ²_u => reshape(σ²_u_samples, :, 1)),
        n_iter, burnin, :RRBLUP
    )
end
