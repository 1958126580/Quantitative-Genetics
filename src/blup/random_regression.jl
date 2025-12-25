# ============================================================================
# Random Regression Model
# From Xu (2022) Quantitative Genetics, Chapter 11
#
# Random regression models analyze traits that change over time (e.g., growth,
# lactation curves) by modeling individual trajectories as random functions.
# ============================================================================

"""
    RandomRegressionModel

Structure for random regression model results.
"""
struct RandomRegressionModel
    y::Vector{Float64}
    t::Vector{Float64}
    X::Matrix{Float64}
    Φ::Matrix{Float64}
    Z::Matrix{Float64}
    A::Matrix{Float64}
    β::Vector{Float64}
    U::Matrix{Float64}
    K::Matrix{Float64}
    σ²_e::Float64
    converged::Bool
end

"""
    legendre_polynomials(t::Real, order::Int) -> Vector{Float64}

Calculate Legendre polynomials for normalized time point.

# Arguments
- `t`: Time point (should be normalized to [-1, 1])
- `order`: Maximum polynomial order

# Returns
Vector of polynomial values [P₀(t), P₁(t), ..., Pₙ(t)]

# Mathematical Background
Legendre polynomials:
    P₀(t) = 1
    P₁(t) = t
    P₂(t) = (3t² - 1) / 2
    Pₙ(t) = ((2n-1)t × Pₙ₋₁(t) - (n-1) × Pₙ₋₂(t)) / n

Orthogonality: ∫₋₁¹ Pᵢ(t)Pⱼ(t)dt = 2δᵢⱼ/(2i+1)

# Reference
Xu (2022), Section 11.3: Random Regression
Kirkpatrick et al. (1990)
"""
function legendre_polynomials(t::Real, order::Int)
    @assert order ≥ 0 "Order must be non-negative"

    P = zeros(order + 1)
    P[1] = 1.0  # P₀ = 1

    if order ≥ 1
        P[2] = t  # P₁ = t
    end

    for n in 2:order
        P[n + 1] = ((2n - 1) * t * P[n] - (n - 1) * P[n - 1]) / n
    end

    return P
end

"""
    legendre_matrix(t::AbstractVector{<:Real}, order::Int) -> Matrix{Float64}

Build Legendre polynomial matrix for multiple time points.

# Arguments
- `t`: Vector of time points (normalized to [-1, 1])
- `order`: Maximum polynomial order

# Returns
Matrix Φ where Φ[i, j] = Pⱼ₋₁(tᵢ)
"""
function legendre_matrix(t::AbstractVector{<:Real}, order::Int)
    n = length(t)
    Φ = zeros(n, order + 1)

    for i in 1:n
        Φ[i, :] = legendre_polynomials(t[i], order)
    end

    return Φ
end

"""
    normalize_time(t::AbstractVector{<:Real}) -> Vector{Float64}

Normalize time points to [-1, 1] interval.

# Arguments
- `t`: Vector of time points

# Returns
Normalized time points
"""
function normalize_time(t::AbstractVector{<:Real})
    t_min = minimum(t)
    t_max = maximum(t)

    if t_max == t_min
        return zeros(length(t))
    end

    return 2.0 * (t .- t_min) ./ (t_max - t_min) .- 1.0
end

"""
    fit_random_regression(y::AbstractVector{<:Real},
                         t::AbstractVector{<:Real},
                         individual::AbstractVector{<:Integer},
                         pedigree::DataFrame;
                         order::Int=2,
                         fixed_effects::DataFrame=DataFrame(),
                         maxiter::Int=100,
                         tol::Real=1e-6) -> RandomRegressionModel

Fit random regression model.

# Arguments
- `y`: Phenotypic observations
- `t`: Time point for each observation
- `individual`: Individual identifier for each observation
- `pedigree`: Pedigree DataFrame
- `order`: Order of Legendre polynomials
- `fixed_effects`: Fixed effect classifications
- `maxiter`, `tol`: Estimation parameters

# Returns
RandomRegressionModel with covariance functions

# Mathematical Background
The random regression model:
    y_ij = Σₖ φₖ(t_ij)βₖ + Σₖ φₖ(t_ij)uᵢₖ + e_ij

where:
- φₖ(t) are Legendre polynomials
- uᵢₖ are random regression coefficients for individual i
- Var(u) = K ⊗ A (K is covariance of coefficients)

The genetic covariance between measurements at t₁ and t₂:
    Cov_A(t₁, t₂) = φ(t₁)' K φ(t₂)

# Reference
Xu (2022), Section 11.3
Schaeffer (2004)

# Examples
```julia
# Lactation curve modeling
model = fit_random_regression(milk, days_in_milk, cow_id, pedigree, order=3)
```
"""
function fit_random_regression(y::AbstractVector{<:Real},
                               t::AbstractVector{<:Real},
                               individual::AbstractVector{<:Integer},
                               pedigree::DataFrame;
                               order::Int=2,
                               fixed_effects::DataFrame=DataFrame(),
                               maxiter::Int=100,
                               tol::Real=1e-6)
    n_records = length(y)
    n_animals = nrow(pedigree)
    n_coef = order + 1

    y_f = Float64.(y)
    t_norm = normalize_time(t)

    # Build relationship matrix
    A = numerator_relationship_matrix(pedigree)
    A_inv = inv(A)

    # Legendre polynomial matrix for observations
    Φ = legendre_matrix(t_norm, order)

    # Fixed effects (population mean trajectory)
    if nrow(fixed_effects) > 0
        X_base = build_fixed_effects_matrix(fixed_effects)
        X = hcat(Φ, kron(X_base[:, 2:end], Φ))  # Nested in time
    else
        X = Φ
    end
    p = size(X, 2)

    # Random regression design matrix
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n_animals)
    q = n_animals * n_coef

    Z = zeros(n_records, q)
    for i in 1:n_records
        anim_idx = get(id_to_idx, individual[i], 0)
        if anim_idx > 0
            for k in 1:n_coef
                col_idx = (anim_idx - 1) * n_coef + k
                Z[i, col_idx] = Φ[i, k]
            end
        end
    end

    # Initialize covariance matrices
    K = diagm(fill(var(y_f) / n_coef * 0.3, n_coef))
    σ²_e = var(y_f) * 0.7

    converged = false

    for iter in 1:maxiter
        K_inv = inv(K)
        λ_mat = kron(K_inv, A_inv)

        # Build MME
        XtX = X' * X
        XtZ = X' * Z
        ZtZ = Z' * Z

        lhs = zeros(p + q, p + q)
        lhs[1:p, 1:p] = XtX / σ²_e
        lhs[1:p, (p+1):end] = XtZ / σ²_e
        lhs[(p+1):end, 1:p] = XtZ' / σ²_e
        lhs[(p+1):end, (p+1):end] = ZtZ / σ²_e + λ_mat

        rhs = vcat(X' * y_f, Z' * y_f) / σ²_e

        # Solve
        sol = lhs \ rhs

        β = sol[1:p]
        u = sol[(p+1):end]

        # Reshape u to matrix (animals × coefficients)
        U = reshape(u, n_coef, n_animals)'

        # Residuals
        e = y_f - X * β - Z * u

        # Update K
        K_new = zeros(n_coef, n_coef)
        for k1 in 1:n_coef
            for k2 in 1:n_coef
                u1 = U[:, k1]
                u2 = U[:, k2]
                K_new[k1, k2] = (u1' * A_inv * u2)[1] / n_animals
            end
        end

        # Update σ²_e
        σ²_e_new = (e' * e)[1] / (n_records - p)

        # Ensure positive definiteness
        K_new = 0.5 * (K_new + K_new')
        min_eig = minimum(eigvals(K_new))
        if min_eig < 1e-6
            K_new += (1e-6 - min_eig) * I(n_coef)
        end

        σ²_e_new = max(1e-10, σ²_e_new)

        # Check convergence
        change = norm(K_new - K) + abs(σ²_e_new - σ²_e)
        if change < tol
            converged = true
        end

        K = K_new
        σ²_e = σ²_e_new

        if converged
            break
        end
    end

    # Final solution
    K_inv = inv(K)
    λ_mat = kron(K_inv, A_inv)

    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = X' * X / σ²_e
    lhs[1:p, (p+1):end] = X' * Z / σ²_e
    lhs[(p+1):end, 1:p] = Z' * X / σ²_e
    lhs[(p+1):end, (p+1):end] = Z' * Z / σ²_e + λ_mat

    rhs = vcat(X' * y_f, Z' * y_f) / σ²_e
    sol = lhs \ rhs

    β = sol[1:p]
    u = sol[(p+1):end]
    U = reshape(u, n_coef, n_animals)'

    return RandomRegressionModel(y_f, t_norm, X, Φ, Z, A, β, U, K, σ²_e, converged)
end

"""
    covariance_function_rr(model::RandomRegressionModel,
                          t1::Real, t2::Real) -> Float64

Calculate genetic covariance between two time points.

# Arguments
- `model`: Fitted RandomRegressionModel
- `t1`, `t2`: Time points (in original scale)

# Returns
Genetic covariance Cov_A(t₁, t₂)

# Mathematical Background
Cov_A(t₁, t₂) = φ(t₁)' K φ(t₂)

where φ(t) is the Legendre polynomial vector and K is the
covariance matrix of random regression coefficients.
"""
function covariance_function_rr(model::RandomRegressionModel,
                                t1::Real, t2::Real)
    order = size(model.K, 1) - 1

    φ1 = legendre_polynomials(t1, order)
    φ2 = legendre_polynomials(t2, order)

    return φ1' * model.K * φ2
end

"""
    breeding_value_trajectory(model::RandomRegressionModel,
                             individual_idx::Int,
                             t_grid::AbstractVector{<:Real}) -> Vector{Float64}

Predict breeding value trajectory for an individual.

# Arguments
- `model`: Fitted RandomRegressionModel
- `individual_idx`: Index of individual in pedigree
- `t_grid`: Grid of time points for prediction

# Returns
Vector of predicted breeding values at each time point
"""
function breeding_value_trajectory(model::RandomRegressionModel,
                                   individual_idx::Int,
                                   t_grid::AbstractVector{<:Real})
    order = size(model.K, 1) - 1

    # Normalize time grid
    t_norm = normalize_time(t_grid)

    # Get individual's coefficients
    u_i = model.U[individual_idx, :]

    # Predict at each time point
    predictions = zeros(length(t_grid))
    for (j, t) in enumerate(t_norm)
        φ = legendre_polynomials(t, order)
        predictions[j] = dot(φ, u_i)
    end

    return predictions
end

"""
    heritability_trajectory(model::RandomRegressionModel,
                           t_grid::AbstractVector{<:Real}) -> Vector{Float64}

Calculate heritability at different time points.

# Returns
Vector of heritabilities h²(t) = Var_A(t) / Var_P(t)
"""
function heritability_trajectory(model::RandomRegressionModel,
                                  t_grid::AbstractVector{<:Real})
    order = size(model.K, 1) - 1
    t_norm = normalize_time(t_grid)

    h² = zeros(length(t_grid))
    for (j, t) in enumerate(t_norm)
        φ = legendre_polynomials(t, order)
        var_a = φ' * model.K * φ
        var_p = var_a + model.σ²_e
        h²[j] = var_a / var_p
    end

    return h²
end

"""
    genetic_correlation_trajectory(model::RandomRegressionModel,
                                  t_ref::Real,
                                  t_grid::AbstractVector{<:Real}) -> Vector{Float64}

Calculate genetic correlations with a reference time point.

# Arguments
- `model`: Fitted model
- `t_ref`: Reference time point
- `t_grid`: Grid of time points

# Returns
Vector of genetic correlations r_A(t_ref, t)
"""
function genetic_correlation_trajectory(model::RandomRegressionModel,
                                         t_ref::Real,
                                         t_grid::AbstractVector{<:Real})
    order = size(model.K, 1) - 1
    t_norm = normalize_time(vcat([t_ref], t_grid))

    t_ref_norm = t_norm[1]
    t_grid_norm = t_norm[2:end]

    φ_ref = legendre_polynomials(t_ref_norm, order)
    var_ref = φ_ref' * model.K * φ_ref

    r = zeros(length(t_grid))
    for (j, t) in enumerate(t_grid_norm)
        φ = legendre_polynomials(t, order)
        cov = φ_ref' * model.K * φ
        var_t = φ' * model.K * φ
        r[j] = cov / sqrt(var_ref * var_t)
    end

    return r
end
