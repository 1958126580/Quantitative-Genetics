# ============================================================================
# Cross-Validation for Genomic Prediction
# From Xu (2022) Quantitative Genetics, Chapter 13-14
#
# Cross-validation assesses the predictive ability of genomic models
# using held-out data.
# ============================================================================

"""
    cross_validation(y::AbstractVector{<:Real},
                    M::AbstractMatrix{<:Integer};
                    method::Symbol=:gblup,
                    k::Int=5,
                    n_reps::Int=1,
                    seed::Int=42) -> NamedTuple

Perform k-fold cross-validation for genomic prediction.

# Arguments
- `y`: Phenotypic values
- `M`: Marker matrix
- `method`: Prediction method (:gblup, :rrblup, :bayesa)
- `k`: Number of folds
- `n_reps`: Number of repetitions
- `seed`: Random seed

# Returns
Named tuple with cross-validation results

# Mathematical Background
k-fold CV:
1. Randomly partition data into k folds
2. For each fold:
   - Train on k-1 folds
   - Predict held-out fold
3. Calculate prediction correlation

Prediction ability = Cor(y, ŷ)
Prediction accuracy = Cor(y, ŷ) / h (if h is known)

# Reference
Xu (2022), Section 14.2: Cross-Validation
Legarra et al. (2008)
"""
function cross_validation(y::AbstractVector{<:Real},
                          M::AbstractMatrix{<:Integer};
                          method::Symbol=:gblup,
                          k::Int=5,
                          n_reps::Int=1,
                          seed::Int=42)
    n = length(y)
    @assert k ≥ 2 "k must be at least 2"
    @assert k ≤ n "k cannot exceed sample size"

    Random.seed!(seed)

    correlations = Float64[]
    mse_values = Float64[]
    biases = Float64[]

    for rep in 1:n_reps
        # Create folds
        indices = shuffle(1:n)
        fold_size = ceil(Int, n / k)

        for fold in 1:k
            # Define test set
            test_start = (fold - 1) * fold_size + 1
            test_end = min(fold * fold_size, n)
            test_idx = indices[test_start:test_end]

            train_idx = setdiff(1:n, test_idx)

            # Split data
            y_train = y[train_idx]
            y_test = y[test_idx]
            M_train = M[train_idx, :]
            M_test = M[test_idx, :]

            # Fit model
            if method == :gblup
                model = fit_gblup(y_train, M_train)
                # Predict test set
                G_train = genomic_relationship_matrix(M_train)
                G_test_train = genomic_relationship_matrix(
                    vcat(M_train, M_test))[length(train_idx)+1:end, 1:length(train_idx)]
                y_pred = predict_ungenotyped_gblup(model, G_test_train)

            elseif method == :rrblup
                result = marker_effects(y_train, M_train)
                y_pred = predict_gebv(M_test, result.effects, result.allele_frequencies)

            else
                throw(ArgumentError("Unknown method: $method"))
            end

            # Calculate metrics
            if length(y_pred) == length(y_test) && length(y_test) > 1
                r = cor(y_test, y_pred)
                push!(correlations, r)

                mse = mean((y_test .- y_pred).^2)
                push!(mse_values, mse)

                # Regression of observed on predicted
                b = cov(y_test, y_pred) / var(y_pred)
                push!(biases, b - 1.0)
            end
        end
    end

    return (
        correlation = mean(correlations),
        correlation_sd = std(correlations),
        mse = mean(mse_values),
        bias = mean(biases),
        all_correlations = correlations,
        k = k,
        n_reps = n_reps,
        method = method
    )
end

"""
    predict_ungenotyped_gblup(model::GBLUP,
                              G_new_train::AbstractMatrix{<:Real}) -> Vector{Float64}

Helper function for predicting in cross-validation.
"""
function predict_ungenotyped_gblup(model::GBLUP,
                                   G_new_train::AbstractMatrix{<:Real})
    G_inv = inv(model.G)
    return G_new_train * G_inv * model.gebv
end

"""
    k_fold_cv(y::AbstractVector{<:Real},
             M::AbstractMatrix{<:Integer};
             k::Int=5) -> NamedTuple

Simplified k-fold cross-validation using RR-BLUP.
"""
function k_fold_cv(y::AbstractVector{<:Real},
                   M::AbstractMatrix{<:Integer};
                   k::Int=5)
    return cross_validation(y, M, method=:rrblup, k=k)
end

"""
    leave_one_out_cv(y::AbstractVector{<:Real},
                    M::AbstractMatrix{<:Integer}) -> NamedTuple

Leave-one-out cross-validation.

# Mathematical Background
LOOCV is k-fold CV with k=n. It uses maximum training data
but can be computationally expensive.

For linear models, LOOCV can be computed efficiently using:
    ŷ₍₋ᵢ₎ = yᵢ - ûᵢ / (1 - Hᵢᵢ)

where H is the hat matrix.

# Reference
Xu (2022), Section 14.2
"""
function leave_one_out_cv(y::AbstractVector{<:Real},
                          M::AbstractMatrix{<:Integer})
    n = length(y)

    # Use efficient LOOCV formula with hat matrix
    result = marker_effects(y, M)
    M_f = Float64.(M)
    p = result.allele_frequencies
    Z = M_f .- 2 .* p'

    # Hat matrix diagonal
    m = size(M, 2)
    λ = result.λ
    ZtZ = Z' * Z
    H_diag = diag(Z * inv(ZtZ + λ * I(m)) * Z')

    # LOOCV residuals
    fitted = Z * result.effects
    residuals = y .- fitted
    loocv_residuals = residuals ./ (1 .- H_diag)

    # LOOCV predictions
    y_pred = y .- loocv_residuals

    r = cor(y, y_pred)
    mse = mean(loocv_residuals.^2)

    return (
        correlation = r,
        mse = mse,
        predictions = y_pred,
        method = :loocv
    )
end

"""
    forward_validation(y::AbstractVector{<:Real},
                      M::AbstractMatrix{<:Integer},
                      year::AbstractVector{<:Integer};
                      n_validation_years::Int=1) -> NamedTuple

Forward validation using time-based splits.

# Arguments
- `y`: Phenotypes
- `M`: Markers
- `year`: Birth year for each individual
- `n_validation_years`: Number of years for validation

# Mathematical Background
Forward validation mimics real breeding scenarios:
- Train on historical data
- Predict future cohorts

This accounts for genetic trends and population structure.

# Reference
Xu (2022), Section 14.2
"""
function forward_validation(y::AbstractVector{<:Real},
                            M::AbstractMatrix{<:Integer},
                            year::AbstractVector{<:Integer};
                            n_validation_years::Int=1)
    unique_years = sort(unique(year))
    n_years = length(unique_years)

    @assert n_years > n_validation_years "Not enough years for validation"

    validation_years = unique_years[(end-n_validation_years+1):end]
    training_years = unique_years[1:(end-n_validation_years)]

    train_idx = [y_i in training_years for y_i in year]
    test_idx = .!train_idx

    y_train = y[train_idx]
    y_test = y[test_idx]
    M_train = M[train_idx, :]
    M_test = M[test_idx, :]

    # Fit and predict
    result = marker_effects(y_train, M_train)
    y_pred = predict_gebv(M_test, result.effects, result.allele_frequencies)

    r = cor(y_test, y_pred)
    mse = mean((y_test .- y_pred).^2)

    # Regression statistics
    b = cov(y_test, y_pred) / var(y_pred)

    return (
        correlation = r,
        mse = mse,
        regression_slope = b,
        n_training = sum(train_idx),
        n_validation = sum(test_idx),
        validation_years = validation_years
    )
end

"""
    prediction_correlation(y_true::AbstractVector{<:Real},
                          y_pred::AbstractVector{<:Real}) -> NamedTuple

Calculate prediction correlation and related statistics.
"""
function prediction_correlation(y_true::AbstractVector{<:Real},
                                y_pred::AbstractVector{<:Real})
    @assert length(y_true) == length(y_pred) "Vectors must match"

    r = cor(y_true, y_pred)
    mse = mean((y_true .- y_pred).^2)
    mae = mean(abs.(y_true .- y_pred))

    # Regression of true on predicted
    b = cov(y_true, y_pred) / var(y_pred)
    a = mean(y_true) - b * mean(y_pred)

    return (
        correlation = r,
        r_squared = r^2,
        mse = mse,
        rmse = sqrt(mse),
        mae = mae,
        intercept = a,
        slope = b,
        bias = b - 1.0
    )
end
