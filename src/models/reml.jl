# ============================================================================
# Restricted Maximum Likelihood (REML)
# From Xu (2022) Quantitative Genetics, Chapter 8
#
# REML provides unbiased estimates of variance components by maximizing
# a likelihood that is invariant to fixed effects.
# ============================================================================

"""
    reml(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
        Z::AbstractMatrix{<:Real}, A::AbstractMatrix{<:Real};
        σ²_init::Vector{Float64}=Float64[],
        maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Perform REML estimation of variance components.

# Arguments
- `y`: Response vector
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Covariance structure matrix
- `σ²_init`: Initial variance component values
- `maxiter`: Maximum iterations
- `tol`: Convergence tolerance

# Returns
Named tuple with variance components and model statistics

# Mathematical Background
REML maximizes the restricted likelihood:

log L_R = -0.5 × [(n-p)×log(2π) + log|V| + log|X'V⁻¹X| + y'Py]

where P = V⁻¹ - V⁻¹X(X'V⁻¹X)⁻¹X'V⁻¹

REML eliminates bias from estimating fixed effects:
- ML estimates of σ² are biased: E[σ²_ML] = (n-p)/n × σ²
- REML estimates are unbiased

# Reference
Xu (2022), Section 8.3: REML Estimation
Patterson and Thompson (1971)
"""
function reml(y::AbstractVector{<:Real}, X::AbstractMatrix{<:Real},
              Z::AbstractMatrix{<:Real}, A::AbstractMatrix{<:Real};
              σ²_init::Vector{Float64}=Float64[],
              maxiter::Int=100, tol::Real=1e-6)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Initialize variance components
    if length(σ²_init) >= 2
        σ²_a = σ²_init[1]
        σ²_e = σ²_init[2]
    else
        σ²_a = var(y) * 0.4
        σ²_e = var(y) * 0.6
    end

    # Use AI-REML for estimation
    result = ai_reml_variance(y, X, Z, A, maxiter=maxiter, tol=tol)

    σ²_a = result.σ²_a
    σ²_e = result.σ²_e

    # Calculate final log-likelihood
    ZAZt = Z * A * Z'
    V = ZAZt * σ²_a + I(n) * σ²_e
    V_inv = inv(V)

    XtVX = X' * V_inv * X
    XtVy = X' * V_inv * y
    β = XtVX \ XtVy

    r = y - X * β
    loglik_reml = -0.5 * ((n - p) * log(2π) + logdet(V) +
                          logdet(XtVX) + r' * V_inv * r)

    # Solve for BLUPs
    A_inv = inv(A)
    λ = σ²_e / σ²_a

    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = X' * X
    lhs[1:p, (p+1):end] = X' * Z
    lhs[(p+1):end, 1:p] = Z' * X
    lhs[(p+1):end, (p+1):end] = Z' * Z + λ * A_inv

    rhs = vcat(X' * y, Z' * y)
    C = inv(lhs)
    sol = C * rhs

    β_hat = sol[1:p]
    u_hat = sol[(p+1):end]

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        se_σ²_a = haskey(result, :se_σ²_a) ? result.se_σ²_a : NaN,
        se_σ²_e = haskey(result, :se_σ²_e) ? result.se_σ²_e : NaN,
        h² = h²,
        β = β_hat,
        u = u_hat,
        C = C,
        loglik_reml = loglik_reml[1],
        converged = result.converged,
        iterations = result.iterations,
        method = :reml
    )
end

"""
    reml_likelihood(θ::AbstractVector{<:Real}, y::AbstractVector,
                   X::AbstractMatrix, Z::AbstractMatrix,
                   A::AbstractMatrix) -> Float64

Calculate REML log-likelihood for given variance components.

# Arguments
- `θ`: Variance components [σ²_a, σ²_e]
- `y`, `X`, `Z`, `A`: Model matrices

# Returns
REML log-likelihood value

# Reference
Xu (2022), Section 8.3
"""
function reml_likelihood(θ::AbstractVector{<:Real}, y::AbstractVector,
                         X::AbstractMatrix, Z::AbstractMatrix,
                         A::AbstractMatrix)
    σ²_a, σ²_e = θ[1], θ[2]

    if σ²_a ≤ 0 || σ²_e ≤ 0
        return -Inf
    end

    n = length(y)
    p = size(X, 2)

    # V = ZAZ'σ²_a + Iσ²_e
    ZAZt = Z * A * Z'
    V = ZAZt * σ²_a + I(n) * σ²_e

    try
        V_inv = inv(V)
        XtVX = X' * V_inv * X
        XtVy = X' * V_inv * y
        β = XtVX \ XtVy
        r = y - X * β

        loglik = -0.5 * ((n - p) * log(2π) + logdet(V) +
                        logdet(XtVX) + r' * V_inv * r)
        return loglik[1]
    catch
        return -Inf
    end
end

"""
    reml_gradient(θ::AbstractVector{<:Real}, y::AbstractVector,
                 X::AbstractMatrix, Z::AbstractMatrix,
                 A::AbstractMatrix) -> Vector{Float64}

Calculate gradient of REML log-likelihood.

# Reference
Xu (2022), Section 8.3
"""
function reml_gradient(θ::AbstractVector{<:Real}, y::AbstractVector,
                       X::AbstractMatrix, Z::AbstractMatrix,
                       A::AbstractMatrix)
    σ²_a, σ²_e = θ[1], θ[2]
    n = length(y)

    ZAZt = Z * A * Z'
    V = ZAZt * σ²_a + I(n) * σ²_e
    V_inv = inv(V)
    P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv
    Py = P * y

    # Derivatives of V
    dV_a = ZAZt
    dV_e = Matrix{Float64}(I, n, n)

    # Gradient
    g_a = -0.5 * (tr(P * dV_a) - Py' * dV_a * Py)
    g_e = -0.5 * (tr(P * dV_e) - Py' * dV_e * Py)

    return [g_a[1], g_e[1]]
end

"""
    reml_hessian(θ::AbstractVector{<:Real}, y::AbstractVector,
                X::AbstractMatrix, Z::AbstractMatrix,
                A::AbstractMatrix) -> Matrix{Float64}

Calculate Hessian of REML log-likelihood.

# Reference
Xu (2022), Section 8.3
"""
function reml_hessian(θ::AbstractVector{<:Real}, y::AbstractVector,
                      X::AbstractMatrix, Z::AbstractMatrix,
                      A::AbstractMatrix)
    σ²_a, σ²_e = θ[1], θ[2]
    n = length(y)

    ZAZt = Z * A * Z'
    V = ZAZt * σ²_a + I(n) * σ²_e
    V_inv = inv(V)
    P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv
    Py = P * y

    dV_a = ZAZt
    dV_e = Matrix{Float64}(I, n, n)

    # Hessian elements (expected information)
    H = zeros(2, 2)
    H[1, 1] = -0.5 * tr(P * dV_a * P * dV_a)
    H[1, 2] = -0.5 * tr(P * dV_a * P * dV_e)
    H[2, 1] = H[1, 2]
    H[2, 2] = -0.5 * tr(P * dV_e * P * dV_e)

    return H
end

"""
    ai_reml(y::AbstractVector, X::AbstractMatrix,
           Z::AbstractMatrix, A::AbstractMatrix;
           maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Average Information REML algorithm.

# Reference
Xu (2022), Section 8.3
"""
function ai_reml(y::AbstractVector, X::AbstractMatrix,
                 Z::AbstractMatrix, A::AbstractMatrix;
                 maxiter::Int=100, tol::Real=1e-6)
    return ai_reml_variance(y, X, Z, A, maxiter=maxiter, tol=tol)
end

"""
    em_reml(y::AbstractVector, X::AbstractMatrix,
           Z::AbstractMatrix, A::AbstractMatrix;
           maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

EM algorithm for REML estimation.

# Reference
Xu (2022), Section 8.2
"""
function em_reml(y::AbstractVector, X::AbstractMatrix,
                 Z::AbstractMatrix, A::AbstractMatrix;
                 maxiter::Int=100, tol::Real=1e-6)
    return em_variance_estimation(y, X, Z, A, maxiter=maxiter, tol=tol)
end

"""
    fisher_scoring(y::AbstractVector, X::AbstractMatrix,
                  Z::AbstractMatrix, A::AbstractMatrix;
                  maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Fisher scoring for REML.

# Reference
Xu (2022), Section 8.3
"""
function fisher_scoring(y::AbstractVector, X::AbstractMatrix,
                        Z::AbstractMatrix, A::AbstractMatrix;
                        maxiter::Int=100, tol::Real=1e-6)
    return fisher_scoring_variance(y, X, Z, A, maxiter=maxiter, tol=tol)
end

"""
    profile_reml(y::AbstractVector, X::AbstractMatrix,
                Z::AbstractMatrix, A::AbstractMatrix;
                h²_grid::AbstractVector=0.01:0.01:0.99) -> NamedTuple

Profile REML likelihood over heritability.

# Arguments
- `y`, `X`, `Z`, `A`: Model matrices
- `h²_grid`: Grid of heritability values

# Returns
Profile likelihood and MLE of h²

# Mathematical Background
The profile likelihood fixes h² and maximizes over σ²_p:
    σ²_p = y'Py / (n - p)
    σ²_a = h² × σ²_p
    σ²_e = (1 - h²) × σ²_p

# Reference
Xu (2022), Section 8.4
"""
function profile_reml(y::AbstractVector, X::AbstractMatrix,
                      Z::AbstractMatrix, A::AbstractMatrix;
                      h²_grid::AbstractVector=0.01:0.01:0.99)
    n = length(y)
    p = size(X, 2)

    profile_ll = Float64[]

    for h² in h²_grid
        # For given h², find optimal σ²_p
        σ²_p = var(y)  # Initial guess

        # Iterate to find optimal σ²_p
        for _ in 1:10
            σ²_a = h² * σ²_p
            σ²_e = (1 - h²) * σ²_p

            ZAZt = Z * A * Z'
            V = ZAZt * σ²_a + I(n) * σ²_e
            V_inv = inv(V)
            P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv

            σ²_p_new = (y' * P * y) / (n - p)
            σ²_p_new = σ²_p_new[1]

            if abs(σ²_p_new - σ²_p) / σ²_p < 1e-6
                σ²_p = σ²_p_new
                break
            end
            σ²_p = σ²_p_new
        end

        # Calculate likelihood at this h²
        ll = reml_likelihood([h² * σ²_p, (1 - h²) * σ²_p], y, X, Z, A)
        push!(profile_ll, ll)
    end

    # Find MLE
    max_idx = argmax(profile_ll)
    h²_mle = h²_grid[max_idx]

    return (
        h²_grid = collect(h²_grid),
        profile_ll = profile_ll,
        h²_mle = h²_mle,
        ll_max = profile_ll[max_idx]
    )
end
