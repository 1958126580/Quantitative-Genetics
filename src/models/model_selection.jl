# ============================================================================
# Model Selection and Comparison
# From Xu (2022) Quantitative Genetics, Chapter 8
#
# This module implements information criteria and likelihood ratio tests
# for comparing and selecting among candidate models.
# ============================================================================

"""
    aic(loglik::Real, k::Int) -> Float64

Calculate Akaike Information Criterion.

# Arguments
- `loglik`: Log-likelihood of the model
- `k`: Number of estimated parameters

# Returns
AIC value (lower is better)

# Mathematical Background
AIC = -2 × log L + 2k

AIC balances goodness of fit (log L) against model complexity (k).
It is derived as an asymptotic approximation to expected out-of-sample
prediction error.

Properties:
- Penalizes complexity less than BIC
- Tends to select larger models
- Not consistent (doesn't select true model as n → ∞)

# Reference
Xu (2022), Section 8.5: Model Selection
Akaike (1974)
"""
function aic(loglik::Real, k::Int)
    return -2 * loglik + 2 * k
end

"""
    bic(loglik::Real, k::Int, n::Int) -> Float64

Calculate Bayesian Information Criterion.

# Arguments
- `loglik`: Log-likelihood
- `k`: Number of parameters
- `n`: Sample size

# Returns
BIC value (lower is better)

# Mathematical Background
BIC = -2 × log L + k × log(n)

BIC provides a stronger penalty for model complexity than AIC.
It is an approximation to Bayes factor when priors are diffuse.

Properties:
- More parsimonious than AIC
- Consistent (selects true model as n → ∞)
- May underfit in small samples

# Reference
Xu (2022), Section 8.5
Schwarz (1978)
"""
function bic(loglik::Real, k::Int, n::Int)
    return -2 * loglik + k * log(n)
end

"""
    aicc(loglik::Real, k::Int, n::Int) -> Float64

Calculate corrected AIC for small samples.

# Arguments
- `loglik`: Log-likelihood
- `k`: Number of parameters
- `n`: Sample size

# Returns
AICc value

# Mathematical Background
AICc = AIC + 2k(k+1) / (n - k - 1)

The correction reduces overfitting in small samples by adding
a stronger penalty when n/k is small.

# Reference
Xu (2022), Section 8.5
Hurvich and Tsai (1989)
"""
function aicc(loglik::Real, k::Int, n::Int)
    if n - k - 1 ≤ 0
        return Inf
    end
    return aic(loglik, k) + 2 * k * (k + 1) / (n - k - 1)
end

"""
    likelihood_ratio_test(loglik_full::Real, loglik_reduced::Real,
                         df::Int) -> NamedTuple

Perform likelihood ratio test for nested models.

# Arguments
- `loglik_full`: Log-likelihood of full model
- `loglik_reduced`: Log-likelihood of reduced model
- `df`: Degrees of freedom (difference in number of parameters)

# Returns
Named tuple with test statistic and p-value

# Mathematical Background
LRT = 2 × (log L_full - log L_reduced)

Under H₀ (reduced model is true), LRT ~ χ²(df).

For testing variance components at the boundary (σ² = 0):
LRT ~ 0.5 × χ²(0) + 0.5 × χ²(1) (mixture distribution)

# Reference
Xu (2022), Section 8.5
"""
function likelihood_ratio_test(loglik_full::Real, loglik_reduced::Real,
                               df::Int; boundary::Bool=false)
    LRT = 2 * (loglik_full - loglik_reduced)

    if LRT < 0
        @warn "LRT is negative. Models may not be properly nested."
        return (statistic=LRT, df=df, p_value=1.0, significant=false)
    end

    if boundary
        # Testing variance at boundary (σ² = 0)
        # Distribution is 0.5 × χ²(0) + 0.5 × χ²(1)
        p_value = 0.5 * (1 - cdf(Chisq(1), LRT))
    else
        p_value = 1 - cdf(Chisq(df), LRT)
    end

    return (
        statistic = LRT,
        df = df,
        p_value = p_value,
        significant = p_value < 0.05
    )
end

"""
    model_comparison(models::Vector{NamedTuple}) -> DataFrame

Compare multiple models using information criteria.

# Arguments
- `models`: Vector of model results, each containing `loglik` and parameter counts

# Returns
DataFrame with model comparison statistics

# Reference
Xu (2022), Section 8.5
"""
function model_comparison(models::Vector{<:NamedTuple})
    n_models = length(models)

    names = String[]
    logliks = Float64[]
    n_params = Int[]
    n_obs = Int[]
    aics = Float64[]
    bics = Float64[]
    aiccs = Float64[]

    for (i, m) in enumerate(models)
        push!(names, haskey(m, :name) ? m.name : "Model $i")
        ll = haskey(m, :loglik) ? m.loglik :
             haskey(m, :loglik_reml) ? m.loglik_reml : NaN
        push!(logliks, ll)

        k = haskey(m, :n_params) ? m.n_params :
            haskey(m, :k) ? m.k : 2  # Default to 2 variance components
        push!(n_params, k)

        n = haskey(m, :n) ? m.n :
            haskey(m, :n_obs) ? m.n_obs : 100  # Default
        push!(n_obs, n)

        push!(aics, aic(ll, k))
        push!(bics, bic(ll, k, n))
        push!(aiccs, aicc(ll, k, n))
    end

    # Calculate delta values and weights
    min_aic = minimum(aics)
    delta_aic = aics .- min_aic
    aic_weights = exp.(-0.5 .* delta_aic)
    aic_weights ./= sum(aic_weights)

    min_bic = minimum(bics)
    delta_bic = bics .- min_bic

    return DataFrame(
        model = names,
        loglik = logliks,
        n_params = n_params,
        AIC = aics,
        ΔAIC = delta_aic,
        AIC_weight = aic_weights,
        BIC = bics,
        ΔBIC = delta_bic
    )
end

"""
    nested_model_test(model_full::NamedTuple, model_reduced::NamedTuple;
                     boundary::Bool=false) -> NamedTuple

Test nested models using likelihood ratio test.

# Arguments
- `model_full`: Full model results
- `model_reduced`: Reduced (nested) model results
- `boundary`: Whether testing a parameter at the boundary

# Returns
Named tuple with test results

# Reference
Xu (2022), Section 8.5
"""
function nested_model_test(model_full::NamedTuple, model_reduced::NamedTuple;
                           boundary::Bool=false)
    ll_full = haskey(model_full, :loglik) ? model_full.loglik :
              haskey(model_full, :loglik_reml) ? model_full.loglik_reml : NaN

    ll_reduced = haskey(model_reduced, :loglik) ? model_reduced.loglik :
                 haskey(model_reduced, :loglik_reml) ? model_reduced.loglik_reml : NaN

    k_full = haskey(model_full, :n_params) ? model_full.n_params : 2
    k_reduced = haskey(model_reduced, :n_params) ? model_reduced.n_params : 1

    df = k_full - k_reduced

    return likelihood_ratio_test(ll_full, ll_reduced, df, boundary=boundary)
end

"""
    cross_validation_ic(y::AbstractVector, X::AbstractMatrix,
                       Z::AbstractMatrix, A::AbstractMatrix;
                       k_folds::Int=5) -> NamedTuple

Estimate prediction error using cross-validation.

# Arguments
- `y`, `X`, `Z`, `A`: Model matrices
- `k_folds`: Number of cross-validation folds

# Returns
Cross-validated prediction error

# Mathematical Background
CV estimates out-of-sample prediction error:
    CV = (1/n) × Σᵢ (yᵢ - ŷ₍₋ᵢ₎)²

This is less prone to overfitting than in-sample criteria.

# Reference
Xu (2022), Section 8.5
"""
function cross_validation_ic(y::AbstractVector, X::AbstractMatrix,
                             Z::AbstractMatrix, A::AbstractMatrix;
                             k_folds::Int=5)
    n = length(y)
    fold_size = ceil(Int, n / k_folds)

    # Random fold assignment
    fold_ids = shuffle(repeat(1:k_folds, outer=fold_size)[1:n])

    cv_errors = Float64[]

    for fold in 1:k_folds
        # Test set
        test_idx = fold_ids .== fold
        train_idx = .!test_idx

        y_train = y[train_idx]
        X_train = X[train_idx, :]
        Z_train = Z[train_idx, :]

        y_test = y[test_idx]
        X_test = X[test_idx, :]
        Z_test = Z[test_idx, :]

        # Subset A matrix
        train_ids = findall(train_idx)
        A_train = A[train_ids, train_ids]

        # Fit model on training data
        try
            model = fit_mixed_model(y_train, X_train, Z_train, A_train)

            # Predict test set
            y_pred = X_test * model.β + Z_test * model.u[1:size(Z_test, 2)]

            # Calculate error
            fold_error = mean((y_test .- y_pred).^2)
            push!(cv_errors, fold_error)
        catch e
            @warn "Fold $fold failed: $e"
        end
    end

    return (
        cv_error = mean(cv_errors),
        cv_se = std(cv_errors) / sqrt(length(cv_errors)),
        fold_errors = cv_errors,
        k_folds = k_folds
    )
end

"""
    deviance_information_criterion(posterior_deviance::Real,
                                  effective_params::Real) -> Float64

Calculate Deviance Information Criterion (DIC).

# Arguments
- `posterior_deviance`: Mean deviance from posterior samples
- `effective_params`: Effective number of parameters (pD)

# Returns
DIC value

# Mathematical Background
DIC = D̄ + pD = D̄ + (D̄ - D(θ̄))

where:
- D̄ is the posterior mean of the deviance
- D(θ̄) is deviance at the posterior mean of parameters
- pD = D̄ - D(θ̄) is the effective number of parameters

# Reference
Xu (2022), Section 8.5
Spiegelhalter et al. (2002)
"""
function deviance_information_criterion(posterior_deviance::Real,
                                         effective_params::Real)
    return posterior_deviance + effective_params
end

"""
    waic(log_pointwise_predictive::AbstractVector{<:Real}) -> NamedTuple

Calculate Watanabe-Akaike (Widely Applicable) Information Criterion.

# Arguments
- `log_pointwise_predictive`: Log pointwise predictive density for each observation

# Returns
WAIC and its components

# Mathematical Background
WAIC = -2 × (lppd - p_WAIC)

where:
- lppd = Σᵢ log(E_posterior[p(yᵢ|θ)])
- p_WAIC = Σᵢ Var_posterior[log p(yᵢ|θ)]

# Reference
Xu (2022), Section 8.5
Watanabe (2010)
"""
function waic(log_pointwise_predictive::AbstractVector{<:Real})
    lppd = sum(log_pointwise_predictive)
    p_waic = sum(var.(log_pointwise_predictive))

    return (
        waic = -2 * (lppd - p_waic),
        lppd = lppd,
        p_waic = p_waic
    )
end

"""
    model_averaging(models::Vector{<:NamedTuple},
                   predictions::AbstractMatrix{<:Real}) -> Vector{Float64}

Perform Bayesian model averaging for predictions.

# Arguments
- `models`: Vector of model results with AIC or weights
- `predictions`: Matrix of predictions (observations × models)

# Returns
Weighted average predictions

# Mathematical Background
Model-averaged prediction:
    ŷ_MA = Σⱼ wⱼ × ŷⱼ

where wⱼ are model weights based on AIC:
    wⱼ = exp(-0.5 × ΔAICⱼ) / Σₖ exp(-0.5 × ΔAICₖ)

# Reference
Xu (2022), Section 8.5
Burnham and Anderson (2002)
"""
function model_averaging(models::Vector{<:NamedTuple},
                         predictions::AbstractMatrix{<:Real})
    n_models = length(models)
    @assert size(predictions, 2) == n_models "Number of models must match"

    # Calculate AIC weights
    aics = Float64[]
    for m in models
        ll = haskey(m, :loglik) ? m.loglik : 0.0
        k = haskey(m, :n_params) ? m.n_params : 2
        push!(aics, aic(ll, k))
    end

    min_aic = minimum(aics)
    weights = exp.(-0.5 .* (aics .- min_aic))
    weights ./= sum(weights)

    # Weighted average predictions
    avg_predictions = predictions * weights

    return avg_predictions
end
