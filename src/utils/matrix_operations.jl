# ============================================================================
# Matrix Operations for Quantitative Genetics
# From Xu (2022) Quantitative Genetics
#
# Specialized matrix operations used throughout quantitative genetics
# computations, including efficient algorithms for large matrices.
# ============================================================================

"""
    kronecker_product(A::AbstractMatrix, B::AbstractMatrix) -> Matrix

Compute Kronecker product A ⊗ B.

# Mathematical Background
(A ⊗ B)[(i-1)*m + k, (j-1)*n + l] = A[i,j] × B[k,l]

Used extensively in multivariate models where
Var(vec(U)) = G ⊗ A

# Reference
Xu (2022), Appendix A
"""
function kronecker_product(A::AbstractMatrix, B::AbstractMatrix)
    return kron(A, B)
end

"""
    direct_sum(A::AbstractMatrix, B::AbstractMatrix) -> Matrix

Compute direct sum A ⊕ B (block diagonal).

# Mathematical Background
A ⊕ B = [A  0]
        [0  B]

Used for uncorrelated random effects.
"""
function direct_sum(A::AbstractMatrix, B::AbstractMatrix)
    m1, n1 = size(A)
    m2, n2 = size(B)

    result = zeros(m1 + m2, n1 + n2)
    result[1:m1, 1:n1] = A
    result[(m1+1):end, (n1+1):end] = B

    return result
end

"""
    block_diagonal(blocks::Vector{<:AbstractMatrix}) -> Matrix

Create block diagonal matrix from list of blocks.

# Arguments
- `blocks`: Vector of square matrices

# Returns
Block diagonal matrix
"""
function block_diagonal(blocks::Vector{<:AbstractMatrix})
    if isempty(blocks)
        return zeros(0, 0)
    end

    total_size = sum(size(B, 1) for B in blocks)
    result = zeros(total_size, total_size)

    offset = 0
    for B in blocks
        n = size(B, 1)
        result[(offset+1):(offset+n), (offset+1):(offset+n)] = B
        offset += n
    end

    return result
end

"""
    efficient_inverse(A::AbstractMatrix{<:Real};
                     method::Symbol=:auto) -> Matrix{Float64}

Compute matrix inverse with method selection.

# Arguments
- `A`: Square matrix
- `method`: :auto, :cholesky, :lu, :svd

# Returns
Matrix inverse

# Reference
Xu (2022), Appendix A
"""
function efficient_inverse(A::AbstractMatrix{<:Real};
                           method::Symbol=:auto)
    n = size(A, 1)

    if method == :auto
        # Choose method based on matrix properties
        if issymmetric(A) && isposdef(A)
            method = :cholesky
        else
            method = :lu
        end
    end

    if method == :cholesky
        C = cholesky(Symmetric(A))
        return inv(C)

    elseif method == :lu
        return inv(lu(A))

    elseif method == :svd
        F = svd(A)
        # Pseudoinverse
        tol = maximum(size(A)) * eps(maximum(F.S))
        S_inv = [s > tol ? 1/s : 0.0 for s in F.S]
        return F.V * Diagonal(S_inv) * F.U'

    else
        return inv(A)
    end
end

"""
    generalized_inverse(A::AbstractMatrix{<:Real};
                       tol::Real=1e-10) -> Matrix{Float64}

Compute Moore-Penrose generalized inverse.

# Mathematical Background
A⁺ = V × S⁺ × U'

where S⁺ has reciprocals of non-zero singular values.

Used for solving singular systems in variance component estimation.

# Reference
Xu (2022), Section 8.2
"""
function generalized_inverse(A::AbstractMatrix{<:Real};
                             tol::Real=1e-10)
    F = svd(A)

    # Threshold for "zero" singular values
    threshold = tol * maximum(F.S)

    S_inv = [s > threshold ? 1/s : 0.0 for s in F.S]

    return F.V * Diagonal(S_inv) * F.U'
end

"""
    solve_sparse_system(A::AbstractMatrix{<:Real},
                       b::AbstractVector{<:Real};
                       method::Symbol=:pcg) -> Vector{Float64}

Solve linear system Ax = b efficiently for sparse matrices.

# Arguments
- `A`: Coefficient matrix (assumed positive definite)
- `b`: Right-hand side vector
- `method`: Solution method (:pcg, :direct, :gauss_seidel)

# Returns
Solution vector x
"""
function solve_sparse_system(A::AbstractMatrix{<:Real},
                             b::AbstractVector{<:Real};
                             method::Symbol=:pcg)
    if method == :direct
        return A \ b

    elseif method == :pcg
        # Preconditioned conjugate gradient
        return pcg_solve(A, b)

    elseif method == :gauss_seidel
        return gauss_seidel_solve(A, b)

    else
        return A \ b
    end
end

"""
    pcg_solve(A::AbstractMatrix{<:Real},
             b::AbstractVector{<:Real};
             tol::Real=1e-8,
             maxiter::Int=1000) -> Vector{Float64}

Preconditioned conjugate gradient solver.

# Arguments
- `A`: Positive definite matrix
- `b`: Right-hand side
- `tol`: Convergence tolerance
- `maxiter`: Maximum iterations

# Returns
Solution vector
"""
function pcg_solve(A::AbstractMatrix{<:Real},
                   b::AbstractVector{<:Real};
                   tol::Real=1e-8,
                   maxiter::Int=1000)
    n = length(b)

    # Diagonal preconditioner
    M_inv = Diagonal(1 ./ diag(A))

    x = zeros(n)
    r = b - A * x
    z = M_inv * r
    p = copy(z)
    rz = dot(r, z)

    for iter in 1:maxiter
        Ap = A * p
        alpha = rz / dot(p, Ap)

        x = x + alpha * p
        r = r - alpha * Ap

        if norm(r) < tol
            return x
        end

        z = M_inv * r
        rz_new = dot(r, z)
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    end

    @warn "PCG did not converge in $maxiter iterations"
    return x
end

"""
    gauss_seidel_solve(A::AbstractMatrix{<:Real},
                      b::AbstractVector{<:Real};
                      tol::Real=1e-8,
                      maxiter::Int=1000) -> Vector{Float64}

Gauss-Seidel iterative solver.

Used in mixed model equations iteration.

# Reference
Xu (2022), Section 9.2
"""
function gauss_seidel_solve(A::AbstractMatrix{<:Real},
                            b::AbstractVector{<:Real};
                            tol::Real=1e-8,
                            maxiter::Int=1000)
    n = length(b)
    x = zeros(n)

    for iter in 1:maxiter
        x_old = copy(x)

        for i in 1:n
            sum_before = sum(A[i, j] * x[j] for j in 1:(i-1))
            sum_after = sum(A[i, j] * x_old[j] for j in (i+1):n)
            x[i] = (b[i] - sum_before - sum_after) / A[i, i]
        end

        if norm(x - x_old) < tol
            return x
        end
    end

    @warn "Gauss-Seidel did not converge in $maxiter iterations"
    return x
end

"""
    woodbury_inverse(A_inv::AbstractMatrix{<:Real},
                    U::AbstractMatrix{<:Real},
                    C::AbstractMatrix{<:Real},
                    V::AbstractMatrix{<:Real}) -> Matrix{Float64}

Compute (A + UCV)⁻¹ using Woodbury formula.

# Mathematical Background
(A + UCV)⁻¹ = A⁻¹ - A⁻¹U(C⁻¹ + VA⁻¹U)⁻¹VA⁻¹

Efficient when A is large and easy to invert, but U, V are low rank.

# Reference
Xu (2022), Appendix A
"""
function woodbury_inverse(A_inv::AbstractMatrix{<:Real},
                          U::AbstractMatrix{<:Real},
                          C::AbstractMatrix{<:Real},
                          V::AbstractMatrix{<:Real})
    # Inner matrix
    inner = inv(C) + V * A_inv * U
    inner_inv = inv(inner)

    return A_inv - A_inv * U * inner_inv * V * A_inv
end

"""
    sherman_morrison(A_inv::AbstractMatrix{<:Real},
                    u::AbstractVector{<:Real},
                    v::AbstractVector{<:Real}) -> Matrix{Float64}

Sherman-Morrison formula for rank-1 update of inverse.

# Mathematical Background
(A + uv')⁻¹ = A⁻¹ - (A⁻¹u × v'A⁻¹) / (1 + v'A⁻¹u)

# Reference
Xu (2022), Appendix A
"""
function sherman_morrison(A_inv::AbstractMatrix{<:Real},
                          u::AbstractVector{<:Real},
                          v::AbstractVector{<:Real})
    Au = A_inv * u
    vA = v' * A_inv
    denom = 1 + dot(v, Au)

    return A_inv - (Au * vA) / denom
end

"""
    sweep_operator(A::AbstractMatrix{<:Real}, k::Int) -> Matrix{Float64}

Apply sweep operator to row/column k.

# Mathematical Background
The sweep operator transforms:
    [A11  A12]     [A11⁻¹   A11⁻¹A12    ]
    [A21  A22]  -> [-A21A11⁻¹  A22-A21A11⁻¹A12]

Used in regression and absorption of effects.

# Reference
Goodnight (1979)
"""
function sweep_operator(A::AbstractMatrix{<:Real}, k::Int)
    B = copy(Float64.(A))
    n = size(A, 1)

    if abs(B[k, k]) < 1e-10
        error("Division by zero in sweep")
    end

    d = B[k, k]
    B[k, :] ./= d
    B[:, k] ./= -d
    B[k, k] = -1/d

    for i in 1:n
        if i != k
            for j in 1:n
                if j != k
                    B[i, j] -= A[i, k] * A[k, j] / d
                end
            end
        end
    end

    return B
end

"""
    trace_product(A::AbstractMatrix{<:Real},
                 B::AbstractMatrix{<:Real}) -> Float64

Compute tr(AB) efficiently without forming AB.

# Mathematical Background
tr(AB) = Σᵢⱼ Aᵢⱼ × Bⱼᵢ

# Reference
Xu (2022), Section 8.3
"""
function trace_product(A::AbstractMatrix{<:Real},
                       B::AbstractMatrix{<:Real})
    return sum(A .* B')
end

"""
    quadratic_form(x::AbstractVector{<:Real},
                  A::AbstractMatrix{<:Real}) -> Float64

Compute x'Ax efficiently.
"""
function quadratic_form(x::AbstractVector{<:Real},
                        A::AbstractMatrix{<:Real})
    return dot(x, A * x)
end

"""
    log_determinant(A::AbstractMatrix{<:Real};
                   method::Symbol=:cholesky) -> Float64

Compute log|A| efficiently.

# Arguments
- `A`: Positive definite matrix
- `method`: :cholesky or :lu

# Returns
Log determinant

# Reference
Xu (2022), Section 8.3
"""
function log_determinant(A::AbstractMatrix{<:Real};
                         method::Symbol=:cholesky)
    if method == :cholesky
        C = cholesky(Symmetric(A))
        return 2 * sum(log.(diag(C.L)))

    elseif method == :lu
        F = lu(A)
        return sum(log.(abs.(diag(F.U))))

    else
        return log(det(A))
    end
end

"""
    correlation_to_covariance(R::AbstractMatrix{<:Real},
                              σ::AbstractVector{<:Real}) -> Matrix{Float64}

Convert correlation matrix to covariance matrix.

# Arguments
- `R`: Correlation matrix
- `σ`: Standard deviations

# Returns
Covariance matrix Σ = diag(σ) × R × diag(σ)
"""
function correlation_to_covariance(R::AbstractMatrix{<:Real},
                                   σ::AbstractVector{<:Real})
    D = Diagonal(σ)
    return D * R * D
end

"""
    covariance_to_correlation(Σ::AbstractMatrix{<:Real}) -> Matrix{Float64}

Convert covariance matrix to correlation matrix.

# Returns
Correlation matrix R = diag(1/σ) × Σ × diag(1/σ)
"""
function covariance_to_correlation(Σ::AbstractMatrix{<:Real})
    σ = sqrt.(diag(Σ))
    D_inv = Diagonal(1 ./ σ)
    return D_inv * Σ * D_inv
end

"""
    nearest_positive_definite(A::AbstractMatrix{<:Real};
                             tol::Real=1e-8) -> Matrix{Float64}

Find nearest positive definite matrix.

# Arguments
- `A`: Input matrix (may be indefinite)
- `tol`: Minimum eigenvalue

# Returns
Nearest positive definite matrix

# Reference
Higham (2002)
"""
function nearest_positive_definite(A::AbstractMatrix{<:Real};
                                   tol::Real=1e-8)
    # Symmetrize
    B = (A + A') / 2

    # Eigendecomposition
    F = eigen(Symmetric(B))

    # Project eigenvalues
    λ_new = max.(F.values, tol)

    # Reconstruct
    return F.vectors * Diagonal(λ_new) * F.vectors'
end

"""
    sparse_pattern(A::AbstractMatrix{<:Real};
                  threshold::Real=1e-10) -> SparseMatrixCSC

Convert dense matrix to sparse, keeping only significant elements.
"""
function sparse_pattern(A::AbstractMatrix{<:Real};
                        threshold::Real=1e-10)
    m, n = size(A)
    I, J, V = Int[], Int[], Float64[]

    for j in 1:n
        for i in 1:m
            if abs(A[i, j]) > threshold
                push!(I, i)
                push!(J, j)
                push!(V, A[i, j])
            end
        end
    end

    return sparse(I, J, V, m, n)
end

"""
    band_matrix(A::AbstractMatrix{<:Real}, bandwidth::Int) -> Matrix{Float64}

Extract banded approximation of matrix.

# Arguments
- `A`: Input matrix
- `bandwidth`: Number of diagonals to keep on each side

# Returns
Banded approximation
"""
function band_matrix(A::AbstractMatrix{<:Real}, bandwidth::Int)
    n = size(A, 1)
    B = zeros(n, n)

    for i in 1:n
        for j in max(1, i-bandwidth):min(n, i+bandwidth)
            B[i, j] = A[i, j]
        end
    end

    return B
end
