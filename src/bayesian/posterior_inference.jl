# ============================================================================
# Posterior Inference for Bayesian Methods
# From Xu (2022) Quantitative Genetics, Chapter 16-17
#
# This module provides tools for posterior inference, including
# credible intervals, hypothesis testing, and model comparison.
# ============================================================================

"""
    PosteriorSummary

Structure for posterior distribution summary.
"""
struct PosteriorSummary
    mean::Float64
    median::Float64
    mode::Float64
    std::Float64
    ci_lower::Float64
    ci_upper::Float64
    ci_level::Float64
    hpd_lower::Float64
    hpd_upper::Float64
    prob_positive::Float64
    prob_negative::Float64
end

"""
    posterior_summary(samples::AbstractVector{<:Real};
                     ci_level::Real=0.95) -> PosteriorSummary

Compute comprehensive summary of posterior samples.

# Arguments
- `samples`: MCMC samples
- `ci_level`: Credible interval level

# Returns
PosteriorSummary with point estimates and intervals

# Reference
Xu (2022), Section 16.7
"""
function posterior_summary(samples::AbstractVector{<:Real};
                           ci_level::Real=0.95)
    samples_f = Float64.(samples)
    n = length(samples_f)

    # Point estimates
    mean_val = mean(samples_f)
    median_val = median(samples_f)

    # Mode (from kernel density)
    mode_val = estimate_mode(samples_f)

    std_val = std(samples_f)

    # Equal-tailed credible interval
    alpha = 1 - ci_level
    ci_lower = quantile(samples_f, alpha/2)
    ci_upper = quantile(samples_f, 1 - alpha/2)

    # Highest posterior density interval
    hpd = highest_posterior_density(samples_f, ci_level)

    # Probability of sign
    prob_pos = mean(samples_f .> 0)
    prob_neg = mean(samples_f .< 0)

    return PosteriorSummary(
        mean_val, median_val, mode_val, std_val,
        ci_lower, ci_upper, ci_level,
        hpd[1], hpd[2],
        prob_pos, prob_neg
    )
end

"""
    estimate_mode(samples::AbstractVector{Float64}) -> Float64

Estimate posterior mode using kernel density estimation.

# Arguments
- `samples`: MCMC samples

# Returns
Estimated mode
"""
function estimate_mode(samples::AbstractVector{Float64})
    n = length(samples)

    if n < 10
        return median(samples)
    end

    # Kernel density estimation
    h = 1.06 * std(samples) * n^(-0.2)

    # Grid search
    x_min = minimum(samples)
    x_max = maximum(samples)
    n_grid = 100
    x_grid = range(x_min, x_max, length=n_grid)

    best_density = 0.0
    mode = median(samples)

    for x in x_grid
        density = mean(exp.(-0.5 * ((samples .- x) ./ h).^2)) / (h * sqrt(2π))
        if density > best_density
            best_density = density
            mode = x
        end
    end

    return mode
end

"""
    highest_posterior_density(samples::AbstractVector{<:Real},
                             level::Real=0.95) -> Tuple{Float64, Float64}

Calculate highest posterior density (HPD) interval.

# Arguments
- `samples`: MCMC samples
- `level`: Probability level

# Returns
Tuple of (lower, upper) bounds

# Mathematical Background
The HPD interval is the shortest interval containing (level × 100)%
of the posterior probability. Unlike equal-tailed intervals,
HPD intervals are not symmetric around the mean.

# Reference
Chen & Shao (1999)
"""
function highest_posterior_density(samples::AbstractVector{<:Real},
                                   level::Real=0.95)
    samples_sorted = sort(Float64.(samples))
    n = length(samples_sorted)

    interval_size = ceil(Int, n * level)
    n_intervals = n - interval_size

    if n_intervals <= 0
        return (samples_sorted[1], samples_sorted[end])
    end

    min_width = Inf
    best_lower = samples_sorted[1]
    best_upper = samples_sorted[end]

    for i in 1:n_intervals
        lower = samples_sorted[i]
        upper = samples_sorted[i + interval_size - 1]
        width = upper - lower

        if width < min_width
            min_width = width
            best_lower = lower
            best_upper = upper
        end
    end

    return (best_lower, best_upper)
end

"""
    bayes_factor(samples_H1::AbstractVector{<:Real},
                samples_H0::AbstractVector{<:Real};
                null_value::Real=0.0,
                method::Symbol=:savage_dickey) -> Float64

Calculate Bayes factor for hypothesis testing.

# Arguments
- `samples_H1`: Posterior samples under H1
- `samples_H0`: Prior samples (or samples under H0)
- `null_value`: Value under null hypothesis
- `method`: Calculation method (:savage_dickey, :bridge)

# Returns
Bayes factor BF₁₀ (values > 1 favor H1)

# Mathematical Background
Savage-Dickey density ratio:
    BF₁₀ = π(θ₀|H₁) / p(θ₀|y,H₁)

where θ₀ is the null value.

# Reference
Xu (2022), Section 16.8
Wagenmakers et al. (2010)
"""
function bayes_factor(samples_H1::AbstractVector{<:Real},
                      samples_H0::AbstractVector{<:Real};
                      null_value::Real=0.0,
                      method::Symbol=:savage_dickey)
    if method == :savage_dickey
        # Savage-Dickey density ratio
        # Prior density at null
        prior_density = kernel_density_at_point(Float64.(samples_H0), null_value)

        # Posterior density at null
        posterior_density = kernel_density_at_point(Float64.(samples_H1), null_value)

        if posterior_density < 1e-10
            return Inf  # Strong evidence for H1
        end

        return prior_density / posterior_density

    else
        # Bridge sampling (simplified)
        @warn "Bridge sampling not fully implemented, using Savage-Dickey"
        return bayes_factor(samples_H1, samples_H0,
                           null_value=null_value, method=:savage_dickey)
    end
end

"""
    kernel_density_at_point(samples::AbstractVector{Float64},
                           x::Real) -> Float64

Evaluate kernel density at a point.
"""
function kernel_density_at_point(samples::AbstractVector{Float64},
                                 x::Real)
    n = length(samples)
    h = 1.06 * std(samples) * n^(-0.2)

    density = mean(exp.(-0.5 * ((samples .- x) ./ h).^2)) / (h * sqrt(2π))
    return density
end

"""
    posterior_predictive(samples::AbstractMatrix{<:Real},
                        X_new::AbstractMatrix{<:Real},
                        Z_new::AbstractMatrix{<:Real},
                        β_idx::UnitRange{Int},
                        u_idx::UnitRange{Int};
                        σ²_e::Real=1.0) -> NamedTuple

Generate posterior predictive distribution.

# Arguments
- `samples`: MCMC samples (columns are parameters)
- `X_new`: Fixed effects for new observations
- `Z_new`: Random effects design for new observations
- `β_idx`: Column indices for β in samples
- `u_idx`: Column indices for u in samples
- `σ²_e`: Residual variance (or samples)

# Returns
Named tuple with predictive means and intervals
"""
function posterior_predictive(samples::AbstractMatrix{<:Real},
                              X_new::AbstractMatrix{<:Real},
                              Z_new::AbstractMatrix{<:Real},
                              β_idx::UnitRange{Int},
                              u_idx::UnitRange{Int};
                              σ²_e::Real=1.0)
    n_samples = size(samples, 1)
    n_new = size(X_new, 1)

    predictions = zeros(n_samples, n_new)

    for s in 1:n_samples
        β = samples[s, β_idx]
        u = samples[s, u_idx]

        μ = X_new * β + Z_new * u
        predictions[s, :] = μ
    end

    # Add residual noise for full posterior predictive
    for s in 1:n_samples
        predictions[s, :] .+= rand(Normal(0, sqrt(σ²_e)), n_new)
    end

    return (
        mean = vec(mean(predictions, dims=1)),
        std = vec(std(predictions, dims=1)),
        lower = [quantile(predictions[:, i], 0.025) for i in 1:n_new],
        upper = [quantile(predictions[:, i], 0.975) for i in 1:n_new]
    )
end

"""
    dic(log_likelihood::AbstractVector{<:Real},
       deviance_at_mean::Real) -> Float64

Calculate Deviance Information Criterion.

# Arguments
- `log_likelihood`: Log-likelihood at each MCMC sample
- `deviance_at_mean`: Deviance at posterior mean parameters

# Returns
DIC value (lower is better)

# Mathematical Background
DIC = D̄ + pD
    = 2D̄ - D(θ̄)

where D̄ is the posterior mean deviance and pD is the effective
number of parameters.

# Reference
Spiegelhalter et al. (2002)
"""
function dic(log_likelihood::AbstractVector{<:Real},
             deviance_at_mean::Real)
    deviance_samples = -2 .* log_likelihood
    D_bar = mean(deviance_samples)

    # Effective number of parameters
    pD = D_bar - deviance_at_mean

    return D_bar + pD
end

"""
    waic(log_likelihood_matrix::AbstractMatrix{<:Real}) -> NamedTuple

Calculate Widely Applicable Information Criterion.

# Arguments
- `log_likelihood_matrix`: Matrix of log-likelihoods (samples × observations)

# Returns
Named tuple with WAIC and effective parameters

# Mathematical Background
WAIC = -2(lppd - pWAIC)

lppd = Σᵢ log(1/S × Σₛ p(yᵢ|θₛ))
pWAIC = Σᵢ Var_S[log p(yᵢ|θₛ)]

# Reference
Watanabe (2010), Gelman et al. (2014)
"""
function waic(log_likelihood_matrix::AbstractMatrix{<:Real})
    n_samples, n_obs = size(log_likelihood_matrix)

    # Log pointwise predictive density
    lppd = 0.0
    for i in 1:n_obs
        # Log-sum-exp trick for stability
        max_ll = maximum(log_likelihood_matrix[:, i])
        lppd += max_ll + log(mean(exp.(log_likelihood_matrix[:, i] .- max_ll)))
    end

    # Effective number of parameters
    pWAIC = sum(var(log_likelihood_matrix, dims=1))

    waic_value = -2 * (lppd - pWAIC)

    return (
        waic = waic_value,
        lppd = lppd,
        pWAIC = pWAIC,
        se = sqrt(n_obs * var(-2 * (vec(mean(log_likelihood_matrix, dims=1)) .-
                                     vec(var(log_likelihood_matrix, dims=1)))))
    )
end

"""
    loo_cv(log_likelihood_matrix::AbstractMatrix{<:Real}) -> NamedTuple

Leave-one-out cross-validation via Pareto smoothed importance sampling.

# Arguments
- `log_likelihood_matrix`: Matrix of log-likelihoods (samples × observations)

# Returns
Named tuple with LOO-CV estimate

# Reference
Vehtari et al. (2017)
"""
function loo_cv(log_likelihood_matrix::AbstractMatrix{<:Real})
    n_samples, n_obs = size(log_likelihood_matrix)

    loo_i = zeros(n_obs)
    k_values = zeros(n_obs)

    for i in 1:n_obs
        ll_i = log_likelihood_matrix[:, i]

        # Importance weights
        log_weights = -ll_i
        max_lw = maximum(log_weights)
        weights = exp.(log_weights .- max_lw)

        # Pareto smoothing (simplified)
        sorted_idx = sortperm(weights, rev=true)
        M = min(n_samples ÷ 5, 20)

        if M > 3
            largest = weights[sorted_idx[1:M]]
            # Fit Pareto tail (very simplified)
            k = mean(log.(largest ./ minimum(largest))) / log(M)
            k_values[i] = k
        end

        # LOO predictive density
        weights ./= sum(weights)
        loo_i[i] = log(sum(weights .* exp.(ll_i)))
    end

    loo_value = sum(loo_i)

    return (
        loo = -2 * loo_value,
        loo_i = loo_i,
        pareto_k = k_values,
        n_bad_k = sum(k_values .> 0.7)
    )
end

"""
    model_comparison(models::Vector{<:NamedTuple}) -> DataFrame

Compare multiple models using information criteria.

# Arguments
- `models`: Vector of named tuples with :name, :waic, :dic fields

# Returns
DataFrame with model comparison
"""
function model_comparison(models::Vector{<:NamedTuple})
    n_models = length(models)

    names = [m.name for m in models]
    waics = [haskey(m, :waic) ? m.waic : NaN for m in models]
    dics = [haskey(m, :dic) ? m.dic : NaN for m in models]

    best_waic = minimum(filter(!isnan, waics))
    best_dic = minimum(filter(!isnan, dics))

    return DataFrame(
        model = names,
        WAIC = waics,
        ΔWAIC = waics .- best_waic,
        DIC = dics,
        ΔDIC = dics .- best_dic,
        weight = exp.(-0.5 .* (waics .- best_waic)) ./ sum(exp.(-0.5 .* (waics .- best_waic)))
    )
end

"""
    rope_test(samples::AbstractVector{<:Real},
             rope::Tuple{Real, Real}) -> NamedTuple

Region of Practical Equivalence (ROPE) test.

# Arguments
- `samples`: Posterior samples
- `rope`: ROPE bounds (lower, upper)

# Returns
Named tuple with ROPE probabilities

# Mathematical Background
The ROPE test computes:
- P(θ < rope_lower): Evidence for negative effect
- P(rope_lower ≤ θ ≤ rope_upper): Evidence for null effect
- P(θ > rope_upper): Evidence for positive effect

# Reference
Kruschke (2018)
"""
function rope_test(samples::AbstractVector{<:Real},
                   rope::Tuple{Real, Real})
    n = length(samples)

    p_below = mean(samples .< rope[1])
    p_in_rope = mean((samples .>= rope[1]) .& (samples .<= rope[2]))
    p_above = mean(samples .> rope[2])

    # HDI-ROPE decision
    hpd = highest_posterior_density(samples, 0.95)

    if hpd[1] > rope[2]
        decision = :accept_positive
    elseif hpd[2] < rope[1]
        decision = :accept_negative
    elseif hpd[1] >= rope[1] && hpd[2] <= rope[2]
        decision = :accept_null
    else
        decision = :undecided
    end

    return (
        p_below_rope = p_below,
        p_in_rope = p_in_rope,
        p_above_rope = p_above,
        hpd = hpd,
        rope = rope,
        decision = decision
    )
end

"""
    probability_of_direction(samples::AbstractVector{<:Real}) -> Float64

Calculate probability of direction (pd).

# Arguments
- `samples`: Posterior samples

# Returns
Probability of direction (ranges from 0.5 to 1.0)

# Mathematical Background
pd = max(P(θ > 0), P(θ < 0))

This is a simple index of effect existence.

# Reference
Makowski et al. (2019)
"""
function probability_of_direction(samples::AbstractVector{<:Real})
    p_positive = mean(samples .> 0)
    return max(p_positive, 1 - p_positive)
end

"""
    posterior_probability_effect(samples::AbstractVector{<:Real},
                                threshold::Real) -> Float64

Calculate posterior probability that effect exceeds threshold.

# Arguments
- `samples`: Posterior samples
- `threshold`: Effect threshold

# Returns
P(|θ| > threshold)
"""
function posterior_probability_effect(samples::AbstractVector{<:Real},
                                      threshold::Real)
    return mean(abs.(samples) .> threshold)
end

"""
    posterior_odds(samples::AbstractVector{<:Real},
                  prior_odds::Real=1.0) -> Float64

Calculate posterior odds that parameter is non-zero.

# Arguments
- `samples`: Posterior samples
- `prior_odds`: Prior odds of non-zero effect

# Returns
Posterior odds
"""
function posterior_odds(samples::AbstractVector{<:Real},
                       prior_odds::Real=1.0)
    # Use a small ROPE around zero
    eps = std(samples) * 0.1
    p_nonzero = mean(abs.(samples) .> eps)

    if p_nonzero < 1e-10
        return 0.0
    elseif p_nonzero > 1 - 1e-10
        return Inf
    end

    return (p_nonzero / (1 - p_nonzero)) / prior_odds * prior_odds
end
