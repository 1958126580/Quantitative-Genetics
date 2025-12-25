# ============================================================================
# Multivariate Animal Model
# From Xu (2022) Quantitative Genetics, Chapter 11
#
# The multivariate model simultaneously analyzes multiple correlated traits,
# accounting for genetic and environmental correlations between traits.
# ============================================================================

"""
    MultivariateModel

Structure for multivariate model results.
"""
struct MultivariateModel
    Y::Matrix{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    A::Matrix{Float64}
    β::Vector{Float64}
    U::Matrix{Float64}
    G0::Matrix{Float64}
    R0::Matrix{Float64}
    h²::Vector{Float64}
    r_g::Matrix{Float64}
    converged::Bool
end

"""
    fit_multivariate_model(Y::AbstractMatrix{<:Real},
                          pedigree::DataFrame;
                          fixed_effects::DataFrame=DataFrame(),
                          maxiter::Int=100,
                          tol::Real=1e-6) -> MultivariateModel

Fit multivariate animal model.

# Arguments
- `Y`: Matrix of phenotypes (individuals × traits)
- `pedigree`: Pedigree DataFrame
- `fixed_effects`: Fixed effect classifications
- `maxiter`, `tol`: Estimation parameters

# Returns
MultivariateModel with genetic (co)variances

# Mathematical Background
The multivariate model:
    y = (I_t ⊗ X)β + (I_t ⊗ Z)u + e

where:
- I_t is identity matrix for t traits
- ⊗ is Kronecker product
- y is the stacked phenotype vector

Variance structure:
- Var(u) = G₀ ⊗ A
- Var(e) = R₀ ⊗ I

G₀ = [σ²_a1  σ_a12]   R₀ = [σ²_e1  σ_e12]
     [σ_a12  σ²_a2]        [σ_e12  σ²_e2]

Genetic correlation: r_g = σ_a12 / √(σ²_a1 × σ²_a2)

# Reference
Xu (2022), Chapter 11: Multivariate Analysis
Henderson and Quaas (1976)
"""
function fit_multivariate_model(Y::AbstractMatrix{<:Real},
                                pedigree::DataFrame;
                                fixed_effects::DataFrame=DataFrame(),
                                maxiter::Int=100,
                                tol::Real=1e-6)
    n_animals = nrow(pedigree)
    n_records, n_traits = size(Y)

    Y_f = Float64.(Y)

    # Build relationship matrix
    A = numerator_relationship_matrix(pedigree)

    # Fixed effects
    if nrow(fixed_effects) > 0
        X_base = build_fixed_effects_matrix(fixed_effects)
    else
        X_base = ones(n_records, 1)
    end
    p_base = size(X_base, 2)

    # Incidence matrix for individuals
    Z_base = zeros(n_records, n_animals)
    for i in 1:min(n_records, n_animals)
        Z_base[i, i] = 1.0
    end

    # Initialize variance components
    G0 = diagm(vec(var(Y_f, dims=1)) * 0.3)
    R0 = diagm(vec(var(Y_f, dims=1)) * 0.7)

    # Stack observations
    y = vec(Y_f')  # Stack by trait

    # Kronecker products for design matrices
    X = kron(I(n_traits), X_base)
    Z = kron(I(n_traits), Z_base)

    p = n_traits * p_base
    q = n_traits * n_animals

    converged = false
    A_inv = inv(A)

    for iter in 1:maxiter
        # Build inverse of G0 and R0
        G0_inv = inv(G0)
        R0_inv = inv(R0)

        # Kronecker structure for coefficient matrix
        # [X'R⁻¹X    X'R⁻¹Z                    ] [β]   [X'R⁻¹y]
        # [Z'R⁻¹X  Z'R⁻¹Z + (G₀⁻¹⊗A⁻¹)       ] [u] = [Z'R⁻¹y]

        # For simplicity, build the full coefficient matrix
        R0_inv_kron = kron(R0_inv, I(n_records))
        G0_inv_A_inv = kron(G0_inv, A_inv)

        XtRX = X' * R0_inv_kron * X
        XtRZ = X' * R0_inv_kron * Z
        ZtRZ = Z' * R0_inv_kron * Z

        lhs = zeros(p + q, p + q)
        lhs[1:p, 1:p] = XtRX
        lhs[1:p, (p+1):end] = XtRZ
        lhs[(p+1):end, 1:p] = XtRZ'
        lhs[(p+1):end, (p+1):end] = ZtRZ + G0_inv_A_inv

        rhs = vcat(X' * R0_inv_kron * y, Z' * R0_inv_kron * y)

        # Solve
        sol = lhs \ rhs

        β = sol[1:p]
        u = sol[(p+1):end]

        # Reshape u to matrix form (animals × traits)
        U = reshape(u, n_animals, n_traits)

        # Residuals by trait
        e = y - X * β - Z * u
        E = reshape(e, n_records, n_traits)

        # Update G0 (genetic covariance)
        G0_new = zeros(n_traits, n_traits)
        for t1 in 1:n_traits
            for t2 in 1:n_traits
                u1 = U[:, t1]
                u2 = U[:, t2]
                G0_new[t1, t2] = (u1' * A_inv * u2)[1] / n_animals
            end
        end

        # Update R0 (residual covariance)
        R0_new = (E' * E) / n_records

        # Ensure positive definiteness
        G0_new = 0.5 * (G0_new + G0_new')
        R0_new = 0.5 * (R0_new + R0_new')

        # Regularize if needed
        min_eig_G = minimum(eigvals(G0_new))
        if min_eig_G < 1e-6
            G0_new += (1e-6 - min_eig_G) * I(n_traits)
        end

        min_eig_R = minimum(eigvals(R0_new))
        if min_eig_R < 1e-6
            R0_new += (1e-6 - min_eig_R) * I(n_traits)
        end

        # Check convergence
        change = norm(G0_new - G0) + norm(R0_new - R0)
        if change < tol
            converged = true
        end

        G0 = G0_new
        R0 = R0_new

        if converged
            break
        end
    end

    # Final solution
    G0_inv = inv(G0)
    R0_inv = inv(R0)
    R0_inv_kron = kron(R0_inv, I(n_records))
    G0_inv_A_inv = kron(G0_inv, A_inv)

    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = X' * R0_inv_kron * X
    lhs[1:p, (p+1):end] = X' * R0_inv_kron * Z
    lhs[(p+1):end, 1:p] = Z' * R0_inv_kron * X
    lhs[(p+1):end, (p+1):end] = Z' * R0_inv_kron * Z + G0_inv_A_inv

    rhs = vcat(X' * R0_inv_kron * y, Z' * R0_inv_kron * y)
    sol = lhs \ rhs

    β = sol[1:p]
    u = sol[(p+1):end]
    U = reshape(u, n_animals, n_traits)

    # Heritabilities
    P0 = G0 + R0
    h² = diag(G0) ./ diag(P0)

    # Genetic correlation matrix
    D_g = Diagonal(1 ./ sqrt.(diag(G0)))
    r_g = D_g * G0 * D_g

    return MultivariateModel(Y_f, X_base, Z_base, A, β, U,
                              G0, R0, h², r_g, converged)
end

"""
    multivariate_blup(model::MultivariateModel, trait::Int) -> Vector{Float64}

Extract EBVs for a specific trait.
"""
function multivariate_blup(model::MultivariateModel, trait::Int)
    return model.U[:, trait]
end

"""
    genetic_correlation_matrix(model::MultivariateModel) -> Matrix{Float64}

Get genetic correlation matrix from fitted model.
"""
function genetic_correlation_matrix(model::MultivariateModel)
    return model.r_g
end
