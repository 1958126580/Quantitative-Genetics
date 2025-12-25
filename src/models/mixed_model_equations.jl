# ============================================================================
# Mixed Model Equations
# From Xu (2022) Quantitative Genetics, Chapter 7-8
#
# Linear mixed models are the foundation of modern genetic evaluation.
# Henderson's Mixed Model Equations (MME) provide simultaneous estimation
# of fixed effects and prediction of random effects (breeding values).
# ============================================================================

"""
    MixedModel

Structure to hold mixed model specification and results.

# Fields
- `y`: Response vector
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Relationship/covariance structure matrix
- `β`: Fixed effects estimates
- `u`: Random effects predictions (BLUPs)
- `σ²_a`: Additive genetic variance
- `σ²_e`: Residual variance
- `C`: Coefficient matrix inverse (for SE calculation)
"""
struct MixedModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    A::Matrix{Float64}
    β::Vector{Float64}
    u::Vector{Float64}
    σ²_a::Float64
    σ²_e::Float64
    C::Matrix{Float64}
    converged::Bool
end

"""
    fit_mixed_model(y::AbstractVector{<:Real},
                   X::AbstractMatrix{<:Real},
                   Z::AbstractMatrix{<:Real},
                   A::AbstractMatrix{<:Real};
                   σ²_a::Real=0.0, σ²_e::Real=0.0,
                   estimate_variance::Bool=true,
                   maxiter::Int=100,
                   tol::Real=1e-6) -> MixedModel

Fit a linear mixed model using Henderson's Mixed Model Equations.

# Arguments
- `y`: Response vector (phenotypes)
- `X`: Design matrix for fixed effects
- `Z`: Design matrix for random effects
- `A`: Relationship/covariance structure matrix for random effects
- `σ²_a`: Additive genetic variance (if known)
- `σ²_e`: Residual variance (if known)
- `estimate_variance`: Whether to estimate variance components
- `maxiter`: Maximum iterations for variance estimation
- `tol`: Convergence tolerance

# Returns
MixedModel struct with estimates

# Mathematical Background
The linear mixed model:
    y = Xβ + Zu + e

where:
- y is n×1 vector of observations
- X is n×p design matrix for fixed effects
- β is p×1 vector of fixed effects
- Z is n×q design matrix for random effects
- u is q×1 vector of random effects (breeding values)
- e is n×1 vector of residuals

Assumptions:
- u ~ N(0, Aσ²_a) where A is the relationship matrix
- e ~ N(0, Iσ²_e)
- Var(y) = V = ZAZ'σ²_a + Iσ²_e

Henderson's Mixed Model Equations:
    [X'X    X'Z      ] [β]   [X'y]
    [Z'X  Z'Z + λA⁻¹] [u] = [Z'y]

where λ = σ²_e/σ²_a

# Reference
Xu (2022), Section 7.2: Mixed Model Equations
Henderson (1984)

# Examples
```julia
# Simple animal model
model = fit_mixed_model(phenotypes, X, Z, A)
breeding_values = model.u
```
"""
function fit_mixed_model(y::AbstractVector{<:Real},
                         X::AbstractMatrix{<:Real},
                         Z::AbstractMatrix{<:Real},
                         A::AbstractMatrix{<:Real};
                         σ²_a::Real=0.0, σ²_e::Real=0.0,
                         estimate_variance::Bool=true,
                         maxiter::Int=100,
                         tol::Real=1e-6)
    # Convert to Float64 matrices
    y_f = Float64.(y)
    X_f = Float64.(X)
    Z_f = Float64.(Z)
    A_f = Float64.(A)

    n = length(y_f)
    p = size(X_f, 2)
    q = size(Z_f, 2)

    # Initialize variance components if not provided
    if σ²_a ≤ 0 || σ²_e ≤ 0
        σ²_e = var(y_f) * 0.6
        σ²_a = var(y_f) * 0.4
    end

    # Estimate variance components if requested
    if estimate_variance
        result = estimate_variance_components_em(y_f, X_f, Z_f, A_f,
                                                  σ²_a, σ²_e, maxiter, tol)
        σ²_a = result.σ²_a
        σ²_e = result.σ²_e
        converged = result.converged
    else
        converged = true
    end

    # Solve MME with final variance components
    λ = σ²_e / σ²_a

    # Build coefficient matrix
    A_inv = inv(A_f)
    lhs, rhs = henderson_equations(X_f, Z_f, A_inv, y_f, λ)

    # Solve
    C = inv(lhs)
    solutions = C * rhs

    # Extract solutions
    β = solutions[1:p]
    u = solutions[(p+1):(p+q)]

    return MixedModel(y_f, X_f, Z_f, A_f, β, u, σ²_a, σ²_e, C, converged)
end

"""
    mixed_model_equations(X::AbstractMatrix, Z::AbstractMatrix,
                         A_inv::AbstractMatrix, λ::Real) -> Matrix{Float64}

Construct the coefficient matrix for Henderson's MME.

# Arguments
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A_inv`: Inverse of relationship matrix
- `λ`: Variance ratio σ²_e/σ²_a

# Returns
Coefficient matrix (LHS of MME)

# Mathematical Background
The coefficient matrix is:
    C = [X'X    X'Z      ]
        [Z'X  Z'Z + λA⁻¹]

# Reference
Xu (2022), Section 7.2
"""
function mixed_model_equations(X::AbstractMatrix, Z::AbstractMatrix,
                               A_inv::AbstractMatrix, λ::Real)
    p = size(X, 2)
    q = size(Z, 2)

    # Build blocks
    XtX = X' * X
    XtZ = X' * Z
    ZtZ = Z' * Z

    # Assemble coefficient matrix
    C = zeros(p + q, p + q)
    C[1:p, 1:p] = XtX
    C[1:p, (p+1):(p+q)] = XtZ
    C[(p+1):(p+q), 1:p] = XtZ'
    C[(p+1):(p+q), (p+1):(p+q)] = ZtZ + λ * A_inv

    return C
end

"""
    henderson_equations(X::AbstractMatrix, Z::AbstractMatrix,
                       A_inv::AbstractMatrix, y::AbstractVector,
                       λ::Real) -> Tuple{Matrix{Float64}, Vector{Float64}}

Construct both LHS and RHS of Henderson's MME.

# Arguments
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A_inv`: Inverse of relationship matrix
- `y`: Response vector
- `λ`: Variance ratio σ²_e/σ²_a

# Returns
Tuple (LHS, RHS) of the mixed model equations

# Reference
Xu (2022), Section 7.2
"""
function henderson_equations(X::AbstractMatrix, Z::AbstractMatrix,
                             A_inv::AbstractMatrix, y::AbstractVector,
                             λ::Real)
    p = size(X, 2)
    q = size(Z, 2)

    # LHS
    lhs = mixed_model_equations(X, Z, A_inv, λ)

    # RHS
    rhs = zeros(p + q)
    rhs[1:p] = X' * y
    rhs[(p+1):(p+q)] = Z' * y

    return (lhs, rhs)
end

"""
    lhs_matrix(model::MixedModel; λ::Real=0.0) -> Matrix{Float64}

Get the left-hand side coefficient matrix from a fitted model.

# Reference
Xu (2022), Section 7.2
"""
function lhs_matrix(model::MixedModel; λ::Real=0.0)
    if λ == 0
        λ = model.σ²_e / model.σ²_a
    end
    A_inv = inv(model.A)
    return mixed_model_equations(model.X, model.Z, A_inv, λ)
end

"""
    rhs_vector(model::MixedModel) -> Vector{Float64}

Get the right-hand side vector from a fitted model.

# Reference
Xu (2022), Section 7.2
"""
function rhs_vector(model::MixedModel)
    p = size(model.X, 2)
    q = size(model.Z, 2)

    rhs = zeros(p + q)
    rhs[1:p] = model.X' * model.y
    rhs[(p+1):(p+q)] = model.Z' * model.y

    return rhs
end

"""
    estimate_variance_components_em(y::AbstractVector, X::AbstractMatrix,
                                    Z::AbstractMatrix, A::AbstractMatrix,
                                    σ²_a::Real, σ²_e::Real,
                                    maxiter::Int, tol::Real) -> NamedTuple

Estimate variance components using EM algorithm.

# Mathematical Background
EM updates:
σ²_a = [u'A⁻¹u + σ²_a×tr(A⁻¹C₂₂)] / q
σ²_e = [e'e + σ²_e×(n - tr(C⁻¹×XtX))] / n

where C₂₂ is the u×u block of C⁻¹.

# Reference
Xu (2022), Section 8.2: EM Algorithm
"""
function estimate_variance_components_em(y::AbstractVector, X::AbstractMatrix,
                                          Z::AbstractMatrix, A::AbstractMatrix,
                                          σ²_a::Real, σ²_e::Real,
                                          maxiter::Int, tol::Real)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    A_inv = inv(A)
    converged = false

    for iter in 1:maxiter
        λ = σ²_e / σ²_a

        # Build and solve MME
        lhs, rhs = henderson_equations(X, Z, A_inv, y, λ)
        C = inv(lhs)
        solutions = C * rhs

        β = solutions[1:p]
        u = solutions[(p+1):(p+q)]

        # Residuals
        e = y - X * β - Z * u

        # Extract C₂₂ (the u×u block of C)
        C22 = C[(p+1):(p+q), (p+1):(p+q)]

        # EM updates
        σ²_a_new = (u' * A_inv * u + σ²_a * tr(A_inv * C22)) / q
        σ²_e_new = (e' * e + σ²_e * (n - p - tr(C22 * (Z' * Z)))) / (n - p)

        σ²_a_new = max(1e-10, σ²_a_new[1])
        σ²_e_new = max(1e-10, σ²_e_new[1])

        # Check convergence
        if abs(σ²_a_new - σ²_a) / σ²_a < tol && abs(σ²_e_new - σ²_e) / σ²_e < tol
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            converged = true
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    return (σ²_a=σ²_a, σ²_e=σ²_e, converged=converged)
end

"""
    prediction_error_variance(model::MixedModel, idx::Int) -> Float64

Calculate prediction error variance for a specific random effect.

# Arguments
- `model`: Fitted MixedModel
- `idx`: Index of the random effect

# Returns
PEV = Var(u - û)

# Mathematical Background
PEV(i) = C₂₂[i,i] × σ²_e

where C₂₂ is the random effect block of the MME inverse.

# Reference
Xu (2022), Section 7.3: Accuracy of Prediction
"""
function prediction_error_variance(model::MixedModel, idx::Int)
    p = size(model.X, 2)
    return model.C[p + idx, p + idx] * model.σ²_e
end

"""
    reliability(model::MixedModel, idx::Int) -> Float64

Calculate reliability (squared accuracy) of a random effect prediction.

# Arguments
- `model`: Fitted MixedModel
- `idx`: Index of the random effect

# Returns
Reliability = 1 - PEV/σ²_a

# Mathematical Background
Reliability measures the precision of BLUP:
    rel = 1 - PEV/σ²_a = 1 - Var(u-û)/Var(u)

It ranges from 0 (no information) to 1 (perfect prediction).

# Reference
Xu (2022), Section 7.3
"""
function reliability(model::MixedModel, idx::Int)
    pev = prediction_error_variance(model, idx)
    return 1 - pev / model.σ²_a
end

"""
    accuracy(model::MixedModel, idx::Int) -> Float64

Calculate accuracy of a random effect prediction.

# Arguments
- `model`: Fitted MixedModel
- `idx`: Index of the random effect

# Returns
Accuracy = √reliability = Cor(u, û)

# Reference
Xu (2022), Section 7.3
"""
function accuracy(model::MixedModel, idx::Int)
    return sqrt(max(0, reliability(model, idx)))
end

"""
    residuals(model::MixedModel) -> Vector{Float64}

Calculate residuals from a fitted mixed model.

# Reference
Xu (2022), Section 7.2
"""
function residuals(model::MixedModel)
    return model.y - model.X * model.β - model.Z * model.u
end

"""
    fitted_values(model::MixedModel) -> Vector{Float64}

Calculate fitted values from a mixed model.

# Reference
Xu (2022), Section 7.2
"""
function fitted_values(model::MixedModel)
    return model.X * model.β + model.Z * model.u
end

"""
    standard_errors(model::MixedModel) -> NamedTuple

Calculate standard errors for fixed and random effects.

# Reference
Xu (2022), Section 7.3
"""
function standard_errors(model::MixedModel)
    p = size(model.X, 2)
    q = size(model.Z, 2)

    # Standard errors from C matrix
    se_β = sqrt.(diag(model.C[1:p, 1:p]) .* model.σ²_e)
    se_u = sqrt.(diag(model.C[(p+1):(p+q), (p+1):(p+q)]) .* model.σ²_e)

    return (se_β=se_β, se_u=se_u)
end

"""
    log_likelihood(model::MixedModel) -> Float64

Calculate the log-likelihood of the fitted model.

# Mathematical Background
log L = -0.5 × [n×log(2π) + log|V| + (y-Xβ)'V⁻¹(y-Xβ)]

where V = ZAZ'σ²_a + Iσ²_e

# Reference
Xu (2022), Section 8.1
"""
function log_likelihood(model::MixedModel)
    n = length(model.y)
    V = model.Z * model.A * model.Z' * model.σ²_a + I(n) * model.σ²_e
    V_inv = inv(V)

    r = model.y - model.X * model.β
    loglik = -0.5 * (n * log(2π) + logdet(V) + r' * V_inv * r)

    return loglik
end

"""
    reml_log_likelihood(model::MixedModel) -> Float64

Calculate the restricted log-likelihood (REML).

# Mathematical Background
log L_R = log L - 0.5 × log|X'V⁻¹X|

REML eliminates bias in variance estimation due to fixed effects.

# Reference
Xu (2022), Section 8.3
"""
function reml_log_likelihood(model::MixedModel)
    n = length(model.y)
    p = size(model.X, 2)

    V = model.Z * model.A * model.Z' * model.σ²_a + I(n) * model.σ²_e
    V_inv = inv(V)

    XtVX = model.X' * V_inv * model.X

    ll = log_likelihood(model)
    ll_reml = ll - 0.5 * logdet(XtVX)

    return ll_reml
end

"""
    aic(model::MixedModel) -> Float64

Calculate Akaike Information Criterion.

# Mathematical Background
AIC = -2 × log L + 2k

where k is the number of parameters.

# Reference
Xu (2022), Section 8.4
"""
function aic(model::MixedModel)
    k = size(model.X, 2) + 2  # Fixed effects + 2 variance components
    return -2 * log_likelihood(model) + 2 * k
end

"""
    bic(model::MixedModel) -> Float64

Calculate Bayesian Information Criterion.

# Mathematical Background
BIC = -2 × log L + k × log(n)

# Reference
Xu (2022), Section 8.4
"""
function bic(model::MixedModel)
    n = length(model.y)
    k = size(model.X, 2) + 2
    return -2 * log_likelihood(model) + k * log(n)
end
