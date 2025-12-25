# ============================================================================
# Validation Utilities
# From Xu (2022) Quantitative Genetics
#
# Input validation, error checking, and assertion utilities for
# quantitative genetics analyses.
# ============================================================================

"""
    validate_variance_components(σ²_a::Real, σ²_e::Real;
                                allow_zero::Bool=false) -> Bool

Validate variance component estimates.

# Arguments
- `σ²_a`: Additive genetic variance
- `σ²_e`: Residual variance
- `allow_zero`: Whether to allow zero variance

# Returns
true if valid, throws error otherwise
"""
function validate_variance_components(σ²_a::Real, σ²_e::Real;
                                      allow_zero::Bool=false)
    if allow_zero
        @assert σ²_a >= 0 "Genetic variance must be non-negative, got $σ²_a"
        @assert σ²_e >= 0 "Residual variance must be non-negative, got $σ²_e"
    else
        @assert σ²_a > 0 "Genetic variance must be positive, got $σ²_a"
        @assert σ²_e > 0 "Residual variance must be positive, got $σ²_e"
    end

    return true
end

"""
    validate_heritability(h²::Real) -> Bool

Validate heritability estimate.

# Arguments
- `h²`: Heritability estimate

# Returns
true if valid
"""
function validate_heritability(h²::Real)
    @assert 0 ≤ h² ≤ 1 "Heritability must be between 0 and 1, got $h²"
    return true
end

"""
    validate_correlation(r::Real) -> Bool

Validate correlation coefficient.
"""
function validate_correlation(r::Real)
    @assert -1 ≤ r ≤ 1 "Correlation must be between -1 and 1, got $r"
    return true
end

"""
    validate_correlation_matrix(R::AbstractMatrix{<:Real}) -> Bool

Validate correlation matrix properties.

# Checks:
- Square matrix
- Symmetric
- Diagonal elements = 1
- Off-diagonal elements in [-1, 1]
- Positive semi-definite
"""
function validate_correlation_matrix(R::AbstractMatrix{<:Real})
    n, m = size(R)
    @assert n == m "Correlation matrix must be square"

    # Symmetry
    @assert issymmetric(R) || maximum(abs.(R - R')) < 1e-10 "Matrix must be symmetric"

    # Diagonal
    for i in 1:n
        @assert abs(R[i, i] - 1.0) < 1e-10 "Diagonal elements must be 1"
    end

    # Off-diagonal bounds
    for i in 1:n
        for j in 1:n
            if i != j
                @assert -1 ≤ R[i, j] ≤ 1 "Off-diagonal elements must be in [-1, 1]"
            end
        end
    end

    # Positive semi-definite
    eigenvalues = eigvals(Symmetric(R))
    @assert all(eigenvalues .>= -1e-10) "Correlation matrix must be positive semi-definite"

    return true
end

"""
    validate_covariance_matrix(Σ::AbstractMatrix{<:Real}) -> Bool

Validate covariance matrix properties.

# Checks:
- Square matrix
- Symmetric
- Positive definite (or semi-definite)
"""
function validate_covariance_matrix(Σ::AbstractMatrix{<:Real})
    n, m = size(Σ)
    @assert n == m "Covariance matrix must be square"
    @assert issymmetric(Σ) || maximum(abs.(Σ - Σ')) < 1e-10 "Matrix must be symmetric"

    eigenvalues = eigvals(Symmetric(Σ))
    @assert all(eigenvalues .>= -1e-10) "Covariance matrix must be positive semi-definite"

    # Non-negative diagonal
    for i in 1:n
        @assert Σ[i, i] >= 0 "Diagonal (variance) elements must be non-negative"
    end

    return true
end

"""
    validate_design_matrix(X::AbstractMatrix{<:Real};
                          check_rank::Bool=true) -> Bool

Validate design matrix.

# Arguments
- `X`: Design matrix
- `check_rank`: Whether to check for full column rank

# Returns
true if valid
"""
function validate_design_matrix(X::AbstractMatrix{<:Real};
                                check_rank::Bool=true)
    n, p = size(X)
    @assert n > 0 "Design matrix must have at least one row"
    @assert p > 0 "Design matrix must have at least one column"

    @assert !any(isnan.(X)) "Design matrix contains NaN values"
    @assert !any(isinf.(X)) "Design matrix contains Inf values"

    if check_rank
        r = rank(X)
        @assert r == p "Design matrix is not full column rank (rank $r < $p columns)"
    end

    return true
end

"""
    validate_relationship_matrix(A::AbstractMatrix{<:Real}) -> Bool

Validate numerator relationship matrix.

# Checks:
- Square matrix
- Symmetric
- Positive definite
- Diagonal ≥ 1 (for non-inbred) or ≥ 1 + F (for inbred)
"""
function validate_relationship_matrix(A::AbstractMatrix{<:Real})
    n, m = size(A)
    @assert n == m "Relationship matrix must be square"
    @assert issymmetric(A) || maximum(abs.(A - A')) < 1e-10 "Matrix must be symmetric"

    # Positive definite
    eigenvalues = eigvals(Symmetric(A))
    @assert all(eigenvalues .> -1e-10) "Relationship matrix must be positive semi-definite"

    # Diagonal bounds
    for i in 1:n
        @assert A[i, i] >= 1.0 - 1e-10 "Diagonal elements must be ≥ 1"
        @assert A[i, i] <= 2.0 + 1e-10 "Diagonal elements must be ≤ 2 (fully inbred)"
    end

    # Off-diagonal bounds
    for i in 1:n
        for j in 1:n
            if i != j
                # Maximum relationship is 2 (identical twins of inbred parents)
                @assert A[i, j] <= 2.0 + 1e-10 "Off-diagonal must be ≤ 2"
                @assert A[i, j] >= 0.0 - 1e-10 "Off-diagonal must be ≥ 0"
            end
        end
    end

    return true
end

"""
    validate_genotype_matrix(G::AbstractMatrix{<:Integer}) -> Bool

Validate genotype matrix.

# Checks:
- Values in {-1, 0, 1, 2} (or {0, 1, 2} with -1 for missing)
- At least some non-missing values
"""
function validate_genotype_matrix(G::AbstractMatrix{<:Integer})
    n, m = size(G)
    @assert n > 0 "Genotype matrix must have at least one row"
    @assert m > 0 "Genotype matrix must have at least one column"

    valid_values = Set([-1, 0, 1, 2])
    unique_values = Set(G)

    @assert issubset(unique_values, valid_values) "Genotype values must be in {-1, 0, 1, 2}"

    # Check for non-missing data
    n_valid = sum(G .>= 0)
    @assert n_valid > 0 "Genotype matrix has no valid data"

    return true
end

"""
    validate_phenotype_vector(y::AbstractVector{<:Real}) -> Bool

Validate phenotype vector.
"""
function validate_phenotype_vector(y::AbstractVector{<:Real})
    @assert length(y) > 0 "Phenotype vector must not be empty"
    @assert sum(.!isnan.(y)) > 1 "Need at least 2 non-missing phenotypes"
    @assert var(filter(!isnan, y)) > 0 "Phenotypes have zero variance"

    return true
end

"""
    validate_dimensions(y::AbstractVector, X::AbstractMatrix,
                       Z::AbstractMatrix, A::AbstractMatrix) -> Bool

Validate dimension consistency for mixed model.
"""
function validate_dimensions(y::AbstractVector, X::AbstractMatrix,
                             Z::AbstractMatrix, A::AbstractMatrix)
    n = length(y)
    n_X, p = size(X)
    n_Z, q = size(Z)
    n_A, m_A = size(A)

    @assert n == n_X "y length ($n) must match X rows ($n_X)"
    @assert n == n_Z "y length ($n) must match Z rows ($n_Z)"
    @assert q == n_A "Z columns ($q) must match A dimension ($n_A)"
    @assert n_A == m_A "A must be square"

    return true
end

"""
    check_convergence(current::Real, previous::Real;
                     tol::Real=1e-6, relative::Bool=true) -> Bool

Check convergence of iterative algorithm.

# Arguments
- `current`: Current value
- `previous`: Previous value
- `tol`: Tolerance
- `relative`: Use relative or absolute difference

# Returns
true if converged
"""
function check_convergence(current::Real, previous::Real;
                           tol::Real=1e-6, relative::Bool=true)
    if relative
        if abs(previous) < 1e-10
            return abs(current - previous) < tol
        else
            return abs(current - previous) / abs(previous) < tol
        end
    else
        return abs(current - previous) < tol
    end
end

"""
    check_convergence_vector(current::AbstractVector{<:Real},
                            previous::AbstractVector{<:Real};
                            tol::Real=1e-6,
                            norm_type::Symbol=:L2) -> Bool

Check convergence for vector of parameters.

# Arguments
- `current`, `previous`: Parameter vectors
- `tol`: Tolerance
- `norm_type`: :L1, :L2, or :Linf
"""
function check_convergence_vector(current::AbstractVector{<:Real},
                                  previous::AbstractVector{<:Real};
                                  tol::Real=1e-6,
                                  norm_type::Symbol=:L2)
    diff = current - previous

    if norm_type == :L1
        return sum(abs.(diff)) < tol
    elseif norm_type == :L2
        return sqrt(sum(diff.^2)) < tol
    elseif norm_type == :Linf
        return maximum(abs.(diff)) < tol
    else
        error("Unknown norm type: $norm_type")
    end
end

"""
    validate_prior(prior_type::Symbol, params::NamedTuple) -> Bool

Validate prior specification for Bayesian methods.
"""
function validate_prior(prior_type::Symbol, params::NamedTuple)
    if prior_type == :inverse_gamma
        @assert haskey(params, :shape) "Inverse gamma prior needs shape parameter"
        @assert haskey(params, :scale) "Inverse gamma prior needs scale parameter"
        @assert params.shape > 0 "Shape must be positive"
        @assert params.scale > 0 "Scale must be positive"

    elseif prior_type == :normal
        @assert haskey(params, :mean) "Normal prior needs mean parameter"
        @assert haskey(params, :variance) "Normal prior needs variance parameter"
        @assert params.variance > 0 "Variance must be positive"

    elseif prior_type == :uniform
        @assert haskey(params, :lower) "Uniform prior needs lower bound"
        @assert haskey(params, :upper) "Uniform prior needs upper bound"
        @assert params.lower < params.upper "Lower bound must be less than upper"

    elseif prior_type == :beta
        @assert haskey(params, :alpha) "Beta prior needs alpha parameter"
        @assert haskey(params, :beta) "Beta prior needs beta parameter"
        @assert params.alpha > 0 "Alpha must be positive"
        @assert params.beta > 0 "Beta must be positive"

    else
        @warn "Unknown prior type: $prior_type"
    end

    return true
end

"""
    safe_log(x::Real; min_val::Real=1e-300) -> Float64

Safe logarithm that avoids -Inf.
"""
function safe_log(x::Real; min_val::Real=1e-300)
    return log(max(x, min_val))
end

"""
    safe_divide(a::Real, b::Real; default::Real=0.0) -> Float64

Safe division that avoids Inf/NaN.
"""
function safe_divide(a::Real, b::Real; default::Real=0.0)
    if abs(b) < 1e-300
        return default
    else
        return a / b
    end
end

"""
    clamp_variance(σ²::Real; min_val::Real=1e-10, max_val::Real=1e10) -> Float64

Clamp variance estimate to reasonable bounds.
"""
function clamp_variance(σ²::Real; min_val::Real=1e-10, max_val::Real=1e10)
    return clamp(σ², min_val, max_val)
end

"""
    validate_mcmc_params(n_iter::Int, burnin::Int, thin::Int) -> Bool

Validate MCMC parameters.
"""
function validate_mcmc_params(n_iter::Int, burnin::Int, thin::Int)
    @assert n_iter > 0 "Number of iterations must be positive"
    @assert burnin >= 0 "Burn-in must be non-negative"
    @assert thin >= 1 "Thinning must be at least 1"
    @assert burnin < n_iter "Burn-in must be less than total iterations"
    @assert (n_iter - burnin) >= thin "Must have at least one post-burnin sample"

    return true
end

"""
    print_model_summary(results::NamedTuple; digits::Int=4)

Print formatted summary of model results.
"""
function print_model_summary(results::NamedTuple; digits::Int=4)
    println("\n" * "="^60)
    println("Model Results Summary")
    println("="^60)

    for (key, value) in pairs(results)
        if value isa Real
            println("  $(rpad(string(key), 20)) = $(round(value, digits=digits))")
        elseif value isa AbstractVector && length(value) ≤ 5
            println("  $(rpad(string(key), 20)) = $(round.(value, digits=digits))")
        elseif value isa AbstractVector
            println("  $(rpad(string(key), 20)) = [$(length(value)) elements]")
        elseif value isa AbstractMatrix
            println("  $(rpad(string(key), 20)) = [$(size(value)) matrix]")
        else
            println("  $(rpad(string(key), 20)) = $(typeof(value))")
        end
    end

    println("="^60 * "\n")
end
