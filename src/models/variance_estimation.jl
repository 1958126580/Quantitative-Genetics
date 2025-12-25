# ============================================================================
# Variance Estimation Methods
# From Xu (2022) Quantitative Genetics, Chapter 8
#
# This module implements various methods for estimating variance components
# in linear mixed models, including ANOVA, ML, and iterative methods.
# ============================================================================

"""
    variance_component_estimation(y::AbstractVector{<:Real},
                                 X::AbstractMatrix{<:Real},
                                 Z::AbstractMatrix{<:Real},
                                 A::AbstractMatrix{<:Real};
                                 method::Symbol=:reml,
                                 maxiter::Int=100,
                                 tol::Real=1e-6) -> NamedTuple

Estimate variance components using specified method.

# Arguments
- `y`: Response vector
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Relationship matrix
- `method`: Estimation method (:reml, :ml, :em, :ai, :fisher)
- `maxiter`: Maximum iterations
- `tol`: Convergence tolerance

# Returns
Named tuple with variance component estimates

# Reference
Xu (2022), Chapter 8: Variance Component Estimation
"""
function variance_component_estimation(y::AbstractVector{<:Real},
                                       X::AbstractMatrix{<:Real},
                                       Z::AbstractMatrix{<:Real},
                                       A::AbstractMatrix{<:Real};
                                       method::Symbol=:reml,
                                       maxiter::Int=100,
                                       tol::Real=1e-6)
    if method == :em
        return em_variance_estimation(y, X, Z, A, maxiter=maxiter, tol=tol)
    elseif method == :ai
        return ai_reml_variance(y, X, Z, A, maxiter=maxiter, tol=tol)
    elseif method == :fisher
        return fisher_scoring_variance(y, X, Z, A, maxiter=maxiter, tol=tol)
    elseif method == :reml
        return reml_variance_estimation(y, X, Z, A, maxiter=maxiter, tol=tol)
    else
        throw(ArgumentError("Unknown method: $method"))
    end
end

"""
    em_variance_estimation(y::AbstractVector, X::AbstractMatrix,
                          Z::AbstractMatrix, A::AbstractMatrix;
                          maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Estimate variance components using EM algorithm.

# Mathematical Background
The EM algorithm treats the random effects as missing data.

E-step: Compute expected sufficient statistics
M-step: Update variance components

EM updates for animal model:
σ²_a = [û'A⁻¹û + tr(A⁻¹C₂₂)σ²_a] / q
σ²_e = [ê'ê + (n-p)σ²_e - tr(C₂₂Z'Z)σ²_e] / (n-p)

Advantages:
- Guaranteed to increase likelihood
- Simple to implement
- Numerically stable

Disadvantages:
- Slow convergence near solution
- No standard errors directly

# Reference
Xu (2022), Section 8.2: EM Algorithm
Dempster et al. (1977)
"""
function em_variance_estimation(y::AbstractVector, X::AbstractMatrix,
                                Z::AbstractMatrix, A::AbstractMatrix;
                                maxiter::Int=100, tol::Real=1e-6)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Initialize
    σ²_e = var(y) * 0.6
    σ²_a = var(y) * 0.4

    A_inv = inv(A)
    converged = false
    iter = 0

    history = Float64[]

    for it in 1:maxiter
        iter = it
        λ = σ²_e / max(σ²_a, 1e-10)

        # Build MME
        XtX = X' * X
        XtZ = X' * Z
        ZtZ = Z' * Z
        Xty = X' * y
        Zty = Z' * y

        # Coefficient matrix
        lhs = zeros(p + q, p + q)
        lhs[1:p, 1:p] = XtX
        lhs[1:p, (p+1):end] = XtZ
        lhs[(p+1):end, 1:p] = XtZ'
        lhs[(p+1):end, (p+1):end] = ZtZ + λ * A_inv

        # Right-hand side
        rhs = vcat(Xty, Zty)

        # Solve
        C = inv(lhs)
        sol = C * rhs

        β = sol[1:p]
        u = sol[(p+1):end]

        # Residuals
        e = y - X * β - Z * u

        # Extract C₂₂
        C22 = C[(p+1):end, (p+1):end]

        # EM updates
        σ²_a_new = (u' * A_inv * u + σ²_a * tr(A_inv * C22)) / q
        σ²_e_new = (e' * e + σ²_e * (n - p - tr(C22 * ZtZ))) / (n - p)

        σ²_a_new = max(1e-10, σ²_a_new[1])
        σ²_e_new = max(1e-10, σ²_e_new[1])

        push!(history, σ²_a_new + σ²_e_new)

        # Check convergence
        rel_change = abs(σ²_a_new - σ²_a) / σ²_a + abs(σ²_e_new - σ²_e) / σ²_e

        if rel_change < tol
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            converged = true
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        h² = h²,
        λ = σ²_e / σ²_a,
        converged = converged,
        iterations = iter,
        method = :em
    )
end

"""
    ai_reml_variance(y::AbstractVector, X::AbstractMatrix,
                    Z::AbstractMatrix, A::AbstractMatrix;
                    maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Average Information REML algorithm.

# Mathematical Background
AI-REML uses an average of expected and observed information:

θ_new = θ + AI⁻¹ × ∂l/∂θ

where AI is the average information matrix:
AI = 0.5 × (E[I] + Obs[I])

For variance components:
AI_ij = 0.5 × y'PV_iPV_jPy

This provides faster convergence than EM while being more stable
than Fisher scoring.

# Reference
Xu (2022), Section 8.3: AI-REML
Gilmour et al. (1995)
"""
function ai_reml_variance(y::AbstractVector, X::AbstractMatrix,
                          Z::AbstractMatrix, A::AbstractMatrix;
                          maxiter::Int=100, tol::Real=1e-6)
    n = length(y)
    p = size(X, 2)

    # Initialize
    σ²_e = var(y) * 0.6
    σ²_a = var(y) * 0.4

    converged = false
    iter = 0

    for it in 1:maxiter
        iter = it

        # Construct V and P
        ZAZt = Z * A * Z'
        V = ZAZt * σ²_a + I(n) * σ²_e

        V_inv = inv(V)
        P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv

        # Gradient (first derivatives)
        Py = P * y

        # dV/dσ²_a = ZAZ', dV/dσ²_e = I
        g1 = -0.5 * tr(P * ZAZt) + 0.5 * Py' * ZAZt * Py
        g2 = -0.5 * tr(P) + 0.5 * Py' * Py

        gradient = [g1[1], g2[1]]

        # Average Information matrix
        PZAZt = P * ZAZt
        AI11 = 0.5 * (Py' * ZAZt * PZAZt * Py)
        AI12 = 0.5 * (Py' * ZAZt * P * Py)
        AI22 = 0.5 * (Py' * P * Py)

        AI = [AI11[1] AI12[1]; AI12[1] AI22[1]]

        # Update
        delta = AI \ gradient

        σ²_a_new = σ²_a + delta[1]
        σ²_e_new = σ²_e + delta[2]

        # Ensure positive
        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        # Check convergence
        rel_change = norm(delta) / (abs(σ²_a) + abs(σ²_e))

        if rel_change < tol
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            converged = true
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    # Calculate standard errors from AI inverse
    ZAZt = Z * A * Z'
    V = ZAZt * σ²_a + I(n) * σ²_e
    V_inv = inv(V)
    P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv
    Py = P * y

    AI11 = 0.5 * (Py' * ZAZt * P * ZAZt * Py)
    AI12 = 0.5 * (Py' * ZAZt * P * Py)
    AI22 = 0.5 * (Py' * P * Py)
    AI = [AI11[1] AI12[1]; AI12[1] AI22[1]]
    AI_inv = inv(AI)

    se_σ²_a = sqrt(AI_inv[1, 1])
    se_σ²_e = sqrt(AI_inv[2, 2])

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        se_σ²_a = se_σ²_a,
        se_σ²_e = se_σ²_e,
        h² = h²,
        converged = converged,
        iterations = iter,
        method = :ai_reml
    )
end

"""
    fisher_scoring_variance(y::AbstractVector, X::AbstractMatrix,
                           Z::AbstractMatrix, A::AbstractMatrix;
                           maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Fisher scoring algorithm for variance estimation.

# Mathematical Background
Fisher scoring uses expected information:

θ_new = θ + F⁻¹ × ∂l/∂θ

where F is the Fisher information matrix:
F_ij = 0.5 × tr(PV_iPV_j)

# Reference
Xu (2022), Section 8.3
"""
function fisher_scoring_variance(y::AbstractVector, X::AbstractMatrix,
                                  Z::AbstractMatrix, A::AbstractMatrix;
                                  maxiter::Int=100, tol::Real=1e-6)
    n = length(y)
    p = size(X, 2)

    # Initialize
    σ²_e = var(y) * 0.6
    σ²_a = var(y) * 0.4

    converged = false
    iter = 0

    for it in 1:maxiter
        iter = it

        # Construct V and P
        ZAZt = Z * A * Z'
        V = ZAZt * σ²_a + I(n) * σ²_e
        V_inv = inv(V)
        P = V_inv - V_inv * X * inv(X' * V_inv * X) * X' * V_inv

        # Gradient
        Py = P * y
        g1 = -0.5 * tr(P * ZAZt) + 0.5 * Py' * ZAZt * Py
        g2 = -0.5 * tr(P) + 0.5 * Py' * Py

        gradient = [g1[1], g2[1]]

        # Fisher information (expected)
        PZAZt = P * ZAZt
        F11 = 0.5 * tr(PZAZt * PZAZt)
        F12 = 0.5 * tr(PZAZt * P)
        F22 = 0.5 * tr(P * P)

        F = [F11 F12; F12 F22]

        # Update
        delta = F \ gradient

        σ²_a_new = σ²_a + delta[1]
        σ²_e_new = σ²_e + delta[2]

        # Ensure positive
        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        # Check convergence
        if norm(delta) / (abs(σ²_a) + abs(σ²_e)) < tol
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            converged = true
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        h² = h²,
        converged = converged,
        iterations = iter,
        method = :fisher
    )
end

"""
    reml_variance_estimation(y::AbstractVector, X::AbstractMatrix,
                            Z::AbstractMatrix, A::AbstractMatrix;
                            maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

REML estimation using AI-REML (default).

# Reference
Xu (2022), Section 8.3
"""
function reml_variance_estimation(y::AbstractVector, X::AbstractMatrix,
                                  Z::AbstractMatrix, A::AbstractMatrix;
                                  maxiter::Int=100, tol::Real=1e-6)
    return ai_reml_variance(y, X, Z, A, maxiter=maxiter, tol=tol)
end

"""
    henderson_method3(y::AbstractVector, X::AbstractMatrix,
                     Z::AbstractMatrix, group::AbstractVector) -> NamedTuple

Henderson's Method 3 for variance component estimation.

# Mathematical Background
Method 3 uses expected mean squares equated to observed mean squares.
It's computationally simple but can give negative estimates.

MS equations:
E[MS_A] = σ²_e + kσ²_a
MS_A = SS_A / df_A

Therefore:
σ²_a = (MS_A - MS_E) / k
σ²_e = MS_E

# Reference
Xu (2022), Section 8.1
Henderson (1953)
"""
function henderson_method3(y::AbstractVector, X::AbstractMatrix,
                           Z::AbstractMatrix, group::AbstractVector)
    n = length(y)
    p = size(X, 2)

    # Fit fixed effects only
    β = X \ y
    r = y - X * β

    # Calculate mean squares
    unique_groups = unique(group)
    k = length(unique_groups)

    # Group means
    group_means = [mean(r[group .== g]) for g in unique_groups]
    group_sizes = [sum(group .== g) for g in unique_groups]

    # Sum of squares
    grand_mean = mean(r)
    SS_A = sum(group_sizes .* (group_means .- grand_mean).^2)
    SS_E = sum((r .- [group_means[findfirst(==(g), unique_groups)] for g in group]).^2)

    # Degrees of freedom
    df_A = k - 1
    df_E = n - p - k

    # Mean squares
    MS_A = SS_A / df_A
    MS_E = SS_E / max(1, df_E)

    # Coefficient k
    n₀ = (n - sum(group_sizes.^2) / n) / (k - 1)

    # Variance components
    σ²_a = (MS_A - MS_E) / n₀
    σ²_e = MS_E

    # Can be negative, so bound
    σ²_a = max(0, σ²_a)

    h² = σ²_a / (σ²_a + σ²_e)

    return (
        σ²_a = σ²_a,
        σ²_e = σ²_e,
        h² = h²,
        MS_A = MS_A,
        MS_E = MS_E,
        k = n₀,
        method = :henderson3
    )
end
