# ============================================================================
# Numerical Methods for Quantitative Genetics
# From Xu (2022) Quantitative Genetics
#
# Numerical algorithms for optimization, integration, and other
# computations used in quantitative genetics analyses.
# ============================================================================

"""
    newton_raphson(f::Function, df::Function, x0::Real;
                  tol::Real=1e-8, maxiter::Int=100) -> Float64

Newton-Raphson method for finding roots.

# Arguments
- `f`: Function to find root of
- `df`: Derivative of f
- `x0`: Initial guess
- `tol`: Convergence tolerance
- `maxiter`: Maximum iterations

# Returns
Root of f

# Mathematical Background
xₙ₊₁ = xₙ - f(xₙ)/f'(xₙ)

# Reference
Xu (2022), Appendix B
"""
function newton_raphson(f::Function, df::Function, x0::Real;
                        tol::Real=1e-8, maxiter::Int=100)
    x = Float64(x0)

    for iter in 1:maxiter
        fx = f(x)
        dfx = df(x)

        if abs(dfx) < 1e-15
            @warn "Newton-Raphson: zero derivative"
            return x
        end

        x_new = x - fx / dfx

        if abs(x_new - x) < tol
            return x_new
        end

        x = x_new
    end

    @warn "Newton-Raphson did not converge in $maxiter iterations"
    return x
end

"""
    brent_method(f::Function, a::Real, b::Real;
                tol::Real=1e-8, maxiter::Int=100) -> Float64

Brent's method for finding roots (combination of bisection and secant).

# Arguments
- `f`: Function to find root of
- `a`, `b`: Bracket containing root (f(a) and f(b) must have opposite signs)
- `tol`: Convergence tolerance
- `maxiter`: Maximum iterations

# Returns
Root of f
"""
function brent_method(f::Function, a::Real, b::Real;
                      tol::Real=1e-8, maxiter::Int=100)
    fa = f(a)
    fb = f(b)

    if fa * fb > 0
        error("f(a) and f(b) must have opposite signs")
    end

    if abs(fa) < abs(fb)
        a, b = b, a
        fa, fb = fb, fa
    end

    c = a
    fc = fa
    mflag = true
    d = 0.0

    for iter in 1:maxiter
        if abs(fb) < tol
            return b
        end

        if abs(b - a) < tol
            return b
        end

        # Inverse quadratic interpolation or secant
        if fa != fc && fb != fc
            # Inverse quadratic interpolation
            s = a * fb * fc / ((fa - fb) * (fa - fc)) +
                b * fa * fc / ((fb - fa) * (fb - fc)) +
                c * fa * fb / ((fc - fa) * (fc - fb))
        else
            # Secant method
            s = b - fb * (b - a) / (fb - fa)
        end

        # Conditions for bisection
        use_bisection = false

        if !((3*a + b)/4 < s < b || (b < s < (3*a + b)/4))
            use_bisection = true
        elseif mflag && abs(s - b) >= abs(b - c)/2
            use_bisection = true
        elseif !mflag && abs(s - b) >= abs(c - d)/2
            use_bisection = true
        elseif mflag && abs(b - c) < tol
            use_bisection = true
        elseif !mflag && abs(c - d) < tol
            use_bisection = true
        end

        if use_bisection
            s = (a + b) / 2
            mflag = true
        else
            mflag = false
        end

        fs = f(s)
        d = c
        c = b

        if fa * fs < 0
            b = s
            fb = fs
        else
            a = s
            fa = fs
        end

        if abs(fa) < abs(fb)
            a, b = b, a
            fa, fb = fb, fa
        end

        fc = fa
    end

    @warn "Brent's method did not converge in $maxiter iterations"
    return b
end

"""
    golden_section_search(f::Function, a::Real, b::Real;
                         tol::Real=1e-8, maxiter::Int=100,
                         minimize::Bool=true) -> Float64

Golden section search for univariate optimization.

# Arguments
- `f`: Function to optimize
- `a`, `b`: Search interval
- `tol`: Convergence tolerance
- `minimize`: If true, find minimum; if false, find maximum

# Returns
Optimal x value
"""
function golden_section_search(f::Function, a::Real, b::Real;
                               tol::Real=1e-8, maxiter::Int=100,
                               minimize::Bool=true)
    φ = (sqrt(5) - 1) / 2  # Golden ratio

    c = b - φ * (b - a)
    d = a + φ * (b - a)

    fc = minimize ? f(c) : -f(c)
    fd = minimize ? f(d) : -f(d)

    for iter in 1:maxiter
        if abs(b - a) < tol
            return (a + b) / 2
        end

        if fc < fd
            b = d
            d = c
            fd = fc
            c = b - φ * (b - a)
            fc = minimize ? f(c) : -f(c)
        else
            a = c
            c = d
            fc = fd
            d = a + φ * (b - a)
            fd = minimize ? f(d) : -f(d)
        end
    end

    return (a + b) / 2
end

"""
    grid_search(f::Function, grid::AbstractVector{<:Real};
               minimize::Bool=true) -> NamedTuple

Grid search optimization.

# Arguments
- `f`: Objective function
- `grid`: Grid of values to search
- `minimize`: If true, find minimum

# Returns
Named tuple with optimal value and index
"""
function grid_search(f::Function, grid::AbstractVector{<:Real};
                     minimize::Bool=true)
    values = [f(x) for x in grid]

    if minimize
        idx = argmin(values)
    else
        idx = argmax(values)
    end

    return (
        x_opt = grid[idx],
        f_opt = values[idx],
        index = idx,
        all_values = values
    )
end

"""
    numerical_gradient(f::Function, x::AbstractVector{<:Real};
                      h::Real=1e-6) -> Vector{Float64}

Compute numerical gradient using central differences.

# Arguments
- `f`: Scalar function of vector
- `x`: Point to evaluate gradient
- `h`: Step size

# Returns
Gradient vector
"""
function numerical_gradient(f::Function, x::AbstractVector{<:Real};
                            h::Real=1e-6)
    n = length(x)
    grad = zeros(n)
    x_f = Float64.(x)

    for i in 1:n
        x_plus = copy(x_f)
        x_minus = copy(x_f)
        x_plus[i] += h
        x_minus[i] -= h

        grad[i] = (f(x_plus) - f(x_minus)) / (2h)
    end

    return grad
end

"""
    numerical_hessian(f::Function, x::AbstractVector{<:Real};
                     h::Real=1e-4) -> Matrix{Float64}

Compute numerical Hessian using finite differences.

# Arguments
- `f`: Scalar function of vector
- `x`: Point to evaluate Hessian
- `h`: Step size

# Returns
Hessian matrix
"""
function numerical_hessian(f::Function, x::AbstractVector{<:Real};
                           h::Real=1e-4)
    n = length(x)
    H = zeros(n, n)
    x_f = Float64.(x)
    f0 = f(x_f)

    for i in 1:n
        for j in 1:n
            if i == j
                x_plus = copy(x_f)
                x_minus = copy(x_f)
                x_plus[i] += h
                x_minus[i] -= h

                H[i, i] = (f(x_plus) - 2*f0 + f(x_minus)) / h^2
            else
                x_pp = copy(x_f)
                x_pm = copy(x_f)
                x_mp = copy(x_f)
                x_mm = copy(x_f)

                x_pp[i] += h; x_pp[j] += h
                x_pm[i] += h; x_pm[j] -= h
                x_mp[i] -= h; x_mp[j] += h
                x_mm[i] -= h; x_mm[j] -= h

                H[i, j] = (f(x_pp) - f(x_pm) - f(x_mp) + f(x_mm)) / (4*h^2)
            end
        end
    end

    return H
end

"""
    gauss_legendre_quadrature(f::Function, a::Real, b::Real;
                             n_points::Int=10) -> Float64

Gauss-Legendre quadrature for numerical integration.

# Arguments
- `f`: Function to integrate
- `a`, `b`: Integration bounds
- `n_points`: Number of quadrature points

# Returns
Approximate integral ∫ₐᵇ f(x) dx
"""
function gauss_legendre_quadrature(f::Function, a::Real, b::Real;
                                   n_points::Int=10)
    # Gauss-Legendre nodes and weights for common n
    if n_points == 5
        nodes = [-0.9061798459, -0.5384693101, 0.0, 0.5384693101, 0.9061798459]
        weights = [0.2369268851, 0.4786286705, 0.5688888889, 0.4786286705, 0.2369268851]
    elseif n_points == 10
        nodes = [-0.9739065285, -0.8650633667, -0.6794095683, -0.4333953941, -0.1488743390,
                  0.1488743390,  0.4333953941,  0.6794095683,  0.8650633667,  0.9739065285]
        weights = [0.0666713443, 0.1494513492, 0.2190863625, 0.2692667193, 0.2955242247,
                   0.2955242247, 0.2692667193, 0.2190863625, 0.1494513492, 0.0666713443]
    else
        # Fall back to simple computation
        nodes, weights = gauss_legendre_nodes(n_points)
    end

    # Transform from [-1, 1] to [a, b]
    mid = (b + a) / 2
    half_length = (b - a) / 2

    result = 0.0
    for i in 1:n_points
        x = mid + half_length * nodes[i]
        result += weights[i] * f(x)
    end

    return result * half_length
end

"""
    gauss_legendre_nodes(n::Int) -> Tuple{Vector{Float64}, Vector{Float64}}

Compute Gauss-Legendre nodes and weights.
"""
function gauss_legendre_nodes(n::Int)
    nodes = zeros(n)
    weights = zeros(n)

    for i in 1:n
        # Initial guess using Chebyshev nodes
        x = cos(π * (i - 0.25) / (n + 0.5))

        # Newton iteration to refine
        for iter in 1:10
            p1 = 1.0
            p2 = 0.0

            for j in 1:n
                p3 = p2
                p2 = p1
                p1 = ((2j - 1) * x * p2 - (j - 1) * p3) / j
            end

            # Derivative
            pp = n * (x * p1 - p2) / (x^2 - 1)

            x_new = x - p1 / pp

            if abs(x_new - x) < 1e-14
                break
            end
            x = x_new
        end

        nodes[i] = x
        weights[i] = 2 / ((1 - x^2) * (n * (x * p1 - p2) / (x^2 - 1))^2)
    end

    return (nodes, weights)
end

"""
    adaptive_quadrature(f::Function, a::Real, b::Real;
                       tol::Real=1e-8, max_depth::Int=20) -> Float64

Adaptive Simpson quadrature.

# Arguments
- `f`: Function to integrate
- `a`, `b`: Integration bounds
- `tol`: Tolerance
- `max_depth`: Maximum recursion depth

# Returns
Approximate integral
"""
function adaptive_quadrature(f::Function, a::Real, b::Real;
                             tol::Real=1e-8, max_depth::Int=20)
    function simpson(f, a, b)
        c = (a + b) / 2
        h = (b - a) / 6
        return h * (f(a) + 4*f(c) + f(b))
    end

    function adaptive_step(f, a, b, eps, S, depth)
        c = (a + b) / 2
        S_left = simpson(f, a, c)
        S_right = simpson(f, c, b)
        delta = S_left + S_right - S

        if abs(delta) < 15 * eps || depth >= max_depth
            return S_left + S_right + delta / 15
        else
            return adaptive_step(f, a, c, eps/2, S_left, depth+1) +
                   adaptive_step(f, c, b, eps/2, S_right, depth+1)
        end
    end

    S = simpson(f, a, b)
    return adaptive_step(f, a, b, tol, S, 0)
end

"""
    bootstrap_ci(statistic::Function,
                data::AbstractVector{<:Real};
                n_boot::Int=1000,
                ci_level::Real=0.95,
                method::Symbol=:percentile) -> NamedTuple

Bootstrap confidence interval.

# Arguments
- `statistic`: Function computing statistic from data
- `data`: Original data
- `n_boot`: Number of bootstrap samples
- `ci_level`: Confidence level
- `method`: CI method (:percentile, :bca)

# Returns
Named tuple with point estimate and CI
"""
function bootstrap_ci(statistic::Function,
                      data::AbstractVector{<:Real};
                      n_boot::Int=1000,
                      ci_level::Real=0.95,
                      method::Symbol=:percentile)
    n = length(data)
    theta_hat = statistic(data)

    # Bootstrap samples
    theta_boot = zeros(n_boot)
    for b in 1:n_boot
        boot_idx = rand(1:n, n)
        theta_boot[b] = statistic(data[boot_idx])
    end

    alpha = 1 - ci_level

    if method == :percentile
        ci_lower = quantile(theta_boot, alpha/2)
        ci_upper = quantile(theta_boot, 1 - alpha/2)

    elseif method == :bca
        # Bias-corrected and accelerated
        z0 = quantile(Normal(), mean(theta_boot .< theta_hat))

        # Jackknife for acceleration
        jack = zeros(n)
        for i in 1:n
            jack[i] = statistic(data[setdiff(1:n, i)])
        end
        jack_mean = mean(jack)
        a = sum((jack_mean .- jack).^3) / (6 * sum((jack_mean .- jack).^2)^1.5)

        # Adjusted quantiles
        z_alpha = quantile(Normal(), alpha/2)
        z_1alpha = quantile(Normal(), 1 - alpha/2)

        alpha1 = cdf(Normal(), z0 + (z0 + z_alpha) / (1 - a*(z0 + z_alpha)))
        alpha2 = cdf(Normal(), z0 + (z0 + z_1alpha) / (1 - a*(z0 + z_1alpha)))

        ci_lower = quantile(theta_boot, alpha1)
        ci_upper = quantile(theta_boot, alpha2)
    end

    return (
        estimate = theta_hat,
        ci_lower = ci_lower,
        ci_upper = ci_upper,
        se = std(theta_boot),
        n_boot = n_boot
    )
end

"""
    likelihood_ratio_test(loglik_full::Real, loglik_reduced::Real,
                         df::Int) -> NamedTuple

Likelihood ratio test.

# Arguments
- `loglik_full`: Log-likelihood of full model
- `loglik_reduced`: Log-likelihood of reduced model
- `df`: Degrees of freedom (difference in parameters)

# Returns
Named tuple with test statistic and p-value
"""
function likelihood_ratio_test(loglik_full::Real, loglik_reduced::Real,
                               df::Int)
    LR = 2 * (loglik_full - loglik_reduced)
    p_value = 1 - cdf(Chisq(df), LR)

    return (
        LR_statistic = LR,
        df = df,
        p_value = p_value,
        significant_05 = p_value < 0.05,
        significant_01 = p_value < 0.01
    )
end
