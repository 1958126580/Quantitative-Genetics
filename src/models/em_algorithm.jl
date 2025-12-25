# ============================================================================
# EM Algorithm for Mixed Models
# From Xu (2022) Quantitative Genetics, Chapter 8
#
# The Expectation-Maximization (EM) algorithm provides a robust method
# for variance component estimation by treating random effects as missing
# data.
# ============================================================================

"""
    em_variance_components(y::AbstractVector{<:Real},
                          X::AbstractMatrix{<:Real},
                          Z::AbstractMatrix{<:Real},
                          A::AbstractMatrix{<:Real};
                          σ²_a_init::Real=0.0,
                          σ²_e_init::Real=0.0,
                          maxiter::Int=100,
                          tol::Real=1e-6,
                          verbose::Bool=false) -> NamedTuple

EM algorithm for variance component estimation.

# Arguments
- `y`: Response vector
- `X`, `Z`, `A`: Design and covariance matrices
- `σ²_a_init`, `σ²_e_init`: Initial variance values
- `maxiter`: Maximum iterations
- `tol`: Convergence tolerance
- `verbose`: Print iteration progress

# Returns
Named tuple with final estimates and convergence info

# Mathematical Background
The EM algorithm iterates between:

**E-step**: Compute conditional expectations
    E[u|y] = û (from MME)
    E[u'A⁻¹u|y] = û'A⁻¹û + σ²_a × tr(A⁻¹C₂₂)

**M-step**: Update variance components
    σ²_a = E[u'A⁻¹u|y] / q
    σ²_e = E[e'e|y] / (n - p)

Properties:
1. Monotonically increases likelihood
2. Guaranteed convergence to stationary point
3. Simple implementation
4. Slow convergence near solution (linear rate)

# Reference
Xu (2022), Section 8.2: EM Algorithm
Dempster, Laird, and Rubin (1977)
"""
function em_variance_components(y::AbstractVector{<:Real},
                                X::AbstractMatrix{<:Real},
                                Z::AbstractMatrix{<:Real},
                                A::AbstractMatrix{<:Real};
                                σ²_a_init::Real=0.0,
                                σ²_e_init::Real=0.0,
                                maxiter::Int=100,
                                tol::Real=1e-6,
                                verbose::Bool=false)
    y_f = Float64.(y)
    X_f = Float64.(X)
    Z_f = Float64.(Z)
    A_f = Float64.(A)

    n = length(y_f)
    p = size(X_f, 2)
    q = size(Z_f, 2)

    # Initialize
    if σ²_a_init > 0 && σ²_e_init > 0
        σ²_a = σ²_a_init
        σ²_e = σ²_e_init
    else
        σ²_a = var(y_f) * 0.4
        σ²_e = var(y_f) * 0.6
    end

    A_inv = inv(A_f)
    converged = false
    iter = 0

    # Storage for convergence monitoring
    history_σ²_a = [σ²_a]
    history_σ²_e = [σ²_e]

    for it in 1:maxiter
        iter = it

        # Variance ratio
        λ = σ²_e / max(σ²_a, 1e-12)

        # Build coefficient matrix (MME)
        XtX = X_f' * X_f
        XtZ = X_f' * Z_f
        ZtX = XtZ'
        ZtZ = Z_f' * Z_f

        lhs = zeros(p + q, p + q)
        lhs[1:p, 1:p] = XtX
        lhs[1:p, (p+1):end] = XtZ
        lhs[(p+1):end, 1:p] = ZtX
        lhs[(p+1):end, (p+1):end] = ZtZ + λ * A_inv

        # Right-hand side
        Xty = X_f' * y_f
        Zty = Z_f' * y_f
        rhs = vcat(Xty, Zty)

        # Solve MME
        C = inv(lhs)
        sol = C * rhs

        β = sol[1:p]
        u = sol[(p+1):end]

        # Residuals
        e = y_f - X_f * β - Z_f * u

        # Extract C₂₂ block
        C22 = C[(p+1):end, (p+1):end]

        # E-step expectations
        E_uAu = u' * A_inv * u + σ²_a * tr(A_inv * C22)
        E_ee = e' * e + σ²_e * (n - p - tr(C22 * ZtZ))

        # M-step updates
        σ²_a_new = E_uAu[1] / q
        σ²_e_new = E_ee[1] / (n - p)

        # Bound away from zero
        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        push!(history_σ²_a, σ²_a_new)
        push!(history_σ²_e, σ²_e_new)

        if verbose
            println("Iteration $it: σ²_a = $(round(σ²_a_new, digits=6)), " *
                    "σ²_e = $(round(σ²_e_new, digits=6))")
        end

        # Check convergence
        rel_change_a = abs(σ²_a_new - σ²_a) / max(σ²_a, 1e-10)
        rel_change_e = abs(σ²_e_new - σ²_e) / max(σ²_e, 1e-10)

        if max(rel_change_a, rel_change_e) < tol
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
        history_σ²_a = history_σ²_a,
        history_σ²_e = history_σ²_e,
        method = :em
    )
end

"""
    em_iteration(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix,
                A_inv::AbstractMatrix, σ²_a::Real, σ²_e::Real) -> NamedTuple

Perform a single EM iteration.

# Returns
Updated variance components after one E-M cycle.

# Reference
Xu (2022), Section 8.2
"""
function em_iteration(y::AbstractVector, X::AbstractMatrix, Z::AbstractMatrix,
                      A_inv::AbstractMatrix, σ²_a::Real, σ²_e::Real)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    λ = σ²_e / max(σ²_a, 1e-12)

    # Build MME
    XtX = X' * X
    XtZ = X' * Z
    ZtZ = Z' * Z

    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = XtX
    lhs[1:p, (p+1):end] = XtZ
    lhs[(p+1):end, 1:p] = XtZ'
    lhs[(p+1):end, (p+1):end] = ZtZ + λ * A_inv

    rhs = vcat(X' * y, Z' * y)

    C = inv(lhs)
    sol = C * rhs

    β = sol[1:p]
    u = sol[(p+1):end]
    e = y - X * β - Z * u

    C22 = C[(p+1):end, (p+1):end]

    # EM updates
    σ²_a_new = (u' * A_inv * u + σ²_a * tr(A_inv * C22))[1] / q
    σ²_e_new = (e' * e + σ²_e * (n - p - tr(C22 * ZtZ)))[1] / (n - p)

    return (σ²_a=max(1e-10, σ²_a_new), σ²_e=max(1e-10, σ²_e_new), β=β, u=u)
end

"""
    em_convergence(history::AbstractVector{<:Real};
                  window::Int=5) -> NamedTuple

Assess EM algorithm convergence.

# Arguments
- `history`: Vector of parameter values over iterations
- `window`: Window size for rate estimation

# Returns
Convergence diagnostics

# Mathematical Background
EM converges linearly near the solution:
    |θ_new - θ*| ≈ r × |θ_old - θ*|

The rate r can be estimated from the iteration history.

# Reference
Xu (2022), Section 8.2
"""
function em_convergence(history::AbstractVector{<:Real}; window::Int=5)
    n = length(history)

    if n < window + 1
        return (converged=false, rate=NaN, final_change=NaN)
    end

    # Estimate convergence rate from last few iterations
    final_value = history[end]
    rates = Float64[]

    for i in (n-window+1):n-1
        if history[i] != final_value
            r = abs(history[i+1] - final_value) / abs(history[i] - final_value)
            push!(rates, r)
        end
    end

    mean_rate = length(rates) > 0 ? mean(rates) : NaN
    final_change = abs(history[end] - history[end-1])

    return (
        converged = final_change < 1e-6,
        rate = mean_rate,
        final_change = final_change,
        n_iterations = n - 1
    )
end

"""
    accelerated_em(y::AbstractVector, X::AbstractMatrix,
                  Z::AbstractMatrix, A::AbstractMatrix;
                  maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Accelerated EM using quasi-Newton methods.

# Mathematical Background
Standard EM can be slow due to linear convergence. Acceleration
methods like SQUAREM or quasi-Newton updates can improve speed.

This implementation uses parameter expansion (PX-EM):
    σ²_a* = α × σ²_a

where α is chosen to maximize improvement.

# Reference
Xu (2022), Section 8.2
Meng and van Dyk (1997): The EM Algorithm—an Old Folk-song
"""
function accelerated_em(y::AbstractVector, X::AbstractMatrix,
                        Z::AbstractMatrix, A::AbstractMatrix;
                        maxiter::Int=100, tol::Real=1e-6)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    σ²_a = var(y) * 0.4
    σ²_e = var(y) * 0.6

    A_inv = inv(A)
    converged = false
    iter = 0

    for it in 1:maxiter
        iter = it

        # Store old values
        σ²_a_old = σ²_a
        σ²_e_old = σ²_e

        # Two EM iterations
        result1 = em_iteration(y, X, Z, A_inv, σ²_a, σ²_e)
        result2 = em_iteration(y, X, Z, A_inv, result1.σ²_a, result1.σ²_e)

        # SQUAREM acceleration
        r_a = result1.σ²_a - σ²_a
        v_a = result2.σ²_a - result1.σ²_a - r_a

        r_e = result1.σ²_e - σ²_e
        v_e = result2.σ²_e - result1.σ²_e - r_e

        # Optimal step length
        r_norm = r_a^2 + r_e^2
        v_norm = v_a^2 + v_e^2

        if v_norm > 1e-12
            α = -sqrt(r_norm / v_norm)
        else
            α = -1.0
        end

        # Accelerated update
        σ²_a_new = σ²_a - 2 * α * r_a + α^2 * v_a
        σ²_e_new = σ²_e - 2 * α * r_e + α^2 * v_e

        # Ensure positive
        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        # Fallback to standard EM if acceleration fails
        if σ²_a_new <= 0 || σ²_e_new <= 0 || σ²_a_new > 10 * var(y) || σ²_e_new > 10 * var(y)
            σ²_a_new = result2.σ²_a
            σ²_e_new = result2.σ²_e
        end

        # Check convergence
        rel_change = max(abs(σ²_a_new - σ²_a_old) / σ²_a_old,
                         abs(σ²_e_new - σ²_e_old) / σ²_e_old)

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
        converged = converged,
        iterations = iter,
        method = :accelerated_em
    )
end

"""
    parameter_expanded_em(y::AbstractVector, X::AbstractMatrix,
                         Z::AbstractMatrix, A::AbstractMatrix;
                         maxiter::Int=100, tol::Real=1e-6) -> NamedTuple

Parameter-expanded EM (PX-EM) algorithm.

# Mathematical Background
PX-EM introduces a working parameter α to expand the M-step:
    u* = α × u
    σ²_a* = α² × σ²_a

This provides faster convergence than standard EM.

# Reference
Xu (2022), Section 8.2
Liu, Rubin, and Wu (1998)
"""
function parameter_expanded_em(y::AbstractVector, X::AbstractMatrix,
                               Z::AbstractMatrix, A::AbstractMatrix;
                               maxiter::Int=100, tol::Real=1e-6)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    σ²_a = var(y) * 0.4
    σ²_e = var(y) * 0.6

    A_inv = inv(A)
    converged = false
    iter = 0

    for it in 1:maxiter
        iter = it

        λ = σ²_e / max(σ²_a, 1e-12)

        # Build and solve MME
        XtX = X' * X
        XtZ = X' * Z
        ZtZ = Z' * Z

        lhs = zeros(p + q, p + q)
        lhs[1:p, 1:p] = XtX
        lhs[1:p, (p+1):end] = XtZ
        lhs[(p+1):end, 1:p] = XtZ'
        lhs[(p+1):end, (p+1):end] = ZtZ + λ * A_inv

        rhs = vcat(X' * y, Z' * y)
        C = inv(lhs)
        sol = C * rhs

        β = sol[1:p]
        u = sol[(p+1):end]

        # Parameter expansion step
        # Find optimal α
        Zu = Z * u
        yXb = y - X * β

        α_num = yXb' * Zu
        α_den = Zu' * Zu

        α = α_den > 1e-12 ? α_num[1] / α_den[1] : 1.0
        α = clamp(α, 0.5, 2.0)  # Bound α

        # Expanded random effects
        u_star = α * u

        # Residuals
        e = y - X * β - Z * u_star

        # Update variance components
        C22 = C[(p+1):end, (p+1):end]

        σ²_a_new = (u_star' * A_inv * u_star + σ²_a * α^2 * tr(A_inv * C22))[1] / q
        σ²_e_new = (e' * e)[1] / (n - p)

        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        # Check convergence
        rel_change = max(abs(σ²_a_new - σ²_a) / σ²_a,
                         abs(σ²_e_new - σ²_e) / σ²_e)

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
        converged = converged,
        iterations = iter,
        method = :px_em
    )
end
