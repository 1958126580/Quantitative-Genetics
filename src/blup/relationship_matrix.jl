# ============================================================================
# Relationship Matrix Construction
# From Xu (2022) Quantitative Genetics, Chapter 9-10
#
# The numerator relationship matrix (A) is fundamental to BLUP-based
# genetic evaluation. It describes the expected proportion of genes
# shared identical by descent between individuals.
# ============================================================================

"""
    numerator_relationship_matrix(pedigree::DataFrame) -> Matrix{Float64}

Construct the numerator relationship matrix (A matrix) from pedigree.

# Arguments
- `pedigree`: DataFrame with columns [:id, :sire, :dam]
  - IDs should be numeric or convertible to integers
  - Unknown parents coded as 0, missing, or nothing

# Returns
Symmetric numerator relationship matrix A

# Mathematical Background
The additive relationship matrix A has elements:
- a_ii = 1 + F_i (self-relationship, where F_i is inbreeding coefficient)
- a_ij = 0.5 × (a_i,sire_j + a_i,dam_j) for i < j

The matrix satisfies: Var(a) = A × σ²_A
where a is the vector of breeding values.

# Algorithm
Uses the tabular method:
1. Process individuals in pedigree order (parents before offspring)
2. For individual i with parents s and d:
   - a_ii = 1 + 0.5 × a_sd (= 1 + F_i)
   - a_ij = 0.5 × (a_is + a_id) for j < i

# Reference
Xu (2022), Section 9.1: Relationship Matrix
Henderson (1976)

# Examples
```julia
ped = DataFrame(
    id = [1, 2, 3, 4, 5],
    sire = [0, 0, 1, 1, 3],
    dam = [0, 0, 2, 2, 4]
)
A = numerator_relationship_matrix(ped)
```
"""
function numerator_relationship_matrix(pedigree::DataFrame)
    # Validate pedigree
    required_cols = [:id, :sire, :dam]
    for col in required_cols
        if !(col in propertynames(pedigree))
            throw(ArgumentError("Pedigree must contain column: $col"))
        end
    end

    n = nrow(pedigree)
    A = zeros(n, n)

    # Create ID to index mapping
    id_to_idx = Dict{Any, Int}()
    for i in 1:n
        id_to_idx[pedigree.id[i]] = i
    end

    # Process each individual
    for i in 1:n
        # Self-relationship
        sire = pedigree.sire[i]
        dam = pedigree.dam[i]

        sire_known = !ismissing(sire) && sire != 0 && sire !== nothing
        dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

        if sire_known && dam_known
            sire_idx = get(id_to_idx, sire, 0)
            dam_idx = get(id_to_idx, dam, 0)

            if sire_idx > 0 && dam_idx > 0 && sire_idx < i && dam_idx < i
                # a_ii = 1 + F_i = 1 + 0.5 × a_sire,dam
                A[i, i] = 1.0 + 0.5 * A[sire_idx, dam_idx]

                # Relationships with ancestors
                for j in 1:(i-1)
                    A[i, j] = 0.5 * (A[j, sire_idx] + A[j, dam_idx])
                    A[j, i] = A[i, j]
                end
            else
                # One or both parents not yet processed
                A[i, i] = 1.0

                for j in 1:(i-1)
                    A[i, j] = 0.0
                    if sire_idx > 0 && sire_idx < i
                        A[i, j] += 0.5 * A[j, sire_idx]
                    end
                    if dam_idx > 0 && dam_idx < i
                        A[i, j] += 0.5 * A[j, dam_idx]
                    end
                    A[j, i] = A[i, j]
                end
            end
        elseif sire_known
            sire_idx = get(id_to_idx, sire, 0)
            A[i, i] = 1.0

            for j in 1:(i-1)
                if sire_idx > 0 && sire_idx < i
                    A[i, j] = 0.5 * A[j, sire_idx]
                else
                    A[i, j] = 0.0
                end
                A[j, i] = A[i, j]
            end
        elseif dam_known
            dam_idx = get(id_to_idx, dam, 0)
            A[i, i] = 1.0

            for j in 1:(i-1)
                if dam_idx > 0 && dam_idx < i
                    A[i, j] = 0.5 * A[j, dam_idx]
                else
                    A[i, j] = 0.0
                end
                A[j, i] = A[i, j]
            end
        else
            # Founder
            A[i, i] = 1.0
            for j in 1:(i-1)
                A[i, j] = 0.0
                A[j, i] = 0.0
            end
        end
    end

    return A
end

# Alias
const A_matrix = numerator_relationship_matrix

"""
    A_inverse(pedigree::DataFrame) -> SparseMatrixCSC{Float64, Int}

Efficiently compute the inverse of the numerator relationship matrix.

# Arguments
- `pedigree`: Pedigree DataFrame with [:id, :sire, :dam]

# Returns
Sparse A⁻¹ matrix

# Mathematical Background
Henderson's rules for building A⁻¹ directly:

For individual i with parents s and d:
- If both parents known: add to A⁻¹:
  - A⁻¹[i,i] += α_i
  - A⁻¹[i,s] -= α_i/2
  - A⁻¹[i,d] -= α_i/2
  - A⁻¹[s,s] += α_i/4
  - A⁻¹[s,d] += α_i/4
  - A⁻¹[d,d] += α_i/4

where α_i = 1 / (0.5 - 0.25 × (F_s + F_d))

This is O(n) compared to O(n³) for direct inversion.

# Reference
Xu (2022), Section 9.2: Inverse of A Matrix
Henderson (1976): Simple method for computing A⁻¹
Quaas (1976)
"""
function A_inverse(pedigree::DataFrame)
    n = nrow(pedigree)

    # Create ID to index mapping
    id_to_idx = Dict{Any, Int}()
    for i in 1:n
        id_to_idx[pedigree.id[i]] = i
    end

    # First pass: calculate inbreeding coefficients
    F = inbreeding_coefficient(pedigree)

    # Build A⁻¹ using Henderson's rules
    # Use sparse matrix for efficiency
    I_idx = Int[]
    J_idx = Int[]
    V = Float64[]

    for i in 1:n
        sire = pedigree.sire[i]
        dam = pedigree.dam[i]

        sire_known = !ismissing(sire) && sire != 0 && sire !== nothing
        dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

        sire_idx = sire_known ? get(id_to_idx, sire, 0) : 0
        dam_idx = dam_known ? get(id_to_idx, dam, 0) : 0

        # Calculate α_i (Mendelian sampling variance inverse)
        if sire_idx > 0 && dam_idx > 0
            F_s = F[sire_idx]
            F_d = F[dam_idx]
            d = 0.5 - 0.25 * (F_s + F_d)
        elseif sire_idx > 0
            F_s = F[sire_idx]
            d = 0.75 - 0.25 * F_s
        elseif dam_idx > 0
            F_d = F[dam_idx]
            d = 0.75 - 0.25 * F_d
        else
            d = 1.0
        end

        α = 1.0 / d

        # Add contributions to A⁻¹
        # Self
        push!(I_idx, i)
        push!(J_idx, i)
        push!(V, α)

        # Sire
        if sire_idx > 0
            push!(I_idx, i)
            push!(J_idx, sire_idx)
            push!(V, -0.5 * α)

            push!(I_idx, sire_idx)
            push!(J_idx, i)
            push!(V, -0.5 * α)

            push!(I_idx, sire_idx)
            push!(J_idx, sire_idx)
            push!(V, 0.25 * α)
        end

        # Dam
        if dam_idx > 0
            push!(I_idx, i)
            push!(J_idx, dam_idx)
            push!(V, -0.5 * α)

            push!(I_idx, dam_idx)
            push!(J_idx, i)
            push!(V, -0.5 * α)

            push!(I_idx, dam_idx)
            push!(J_idx, dam_idx)
            push!(V, 0.25 * α)
        end

        # Sire-Dam covariance
        if sire_idx > 0 && dam_idx > 0
            push!(I_idx, sire_idx)
            push!(J_idx, dam_idx)
            push!(V, 0.25 * α)

            push!(I_idx, dam_idx)
            push!(J_idx, sire_idx)
            push!(V, 0.25 * α)
        end
    end

    return sparse(I_idx, J_idx, V, n, n)
end

"""
    pedigree_to_A(pedigree::DataFrame;
                 return_inverse::Bool=false) -> Matrix{Float64}

Convert pedigree to relationship matrix with options.

# Arguments
- `pedigree`: Pedigree DataFrame
- `return_inverse`: Return A⁻¹ instead of A

# Returns
A or A⁻¹ matrix

# Reference
Xu (2022), Section 9.1-9.2
"""
function pedigree_to_A(pedigree::DataFrame; return_inverse::Bool=false)
    if return_inverse
        return Matrix(A_inverse(pedigree))
    else
        return numerator_relationship_matrix(pedigree)
    end
end

"""
    additive_relationship(id1::Any, id2::Any, pedigree::DataFrame) -> Float64

Calculate additive relationship between two individuals.

# Arguments
- `id1`, `id2`: Individual identifiers
- `pedigree`: Pedigree DataFrame

# Returns
Additive relationship coefficient a_ij

# Mathematical Background
The additive relationship a_ij represents:
- Expected proportion of genes shared IBD
- Twice the coefficient of coancestry: a_ij = 2θ_ij
- For self: a_ii = 1 + F_i

Common values:
- Parent-offspring: 0.5
- Full sibs: 0.5
- Half sibs: 0.25
- Identical twins: 1.0 (or 2.0 if inbred)

# Reference
Xu (2022), Section 9.1
"""
function additive_relationship(id1::Any, id2::Any, pedigree::DataFrame)
    A = numerator_relationship_matrix(pedigree)

    id_to_idx = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))
    idx1 = get(id_to_idx, id1, 0)
    idx2 = get(id_to_idx, id2, 0)

    if idx1 == 0 || idx2 == 0
        throw(ArgumentError("Individual ID not found in pedigree"))
    end

    return A[idx1, idx2]
end

"""
    dominance_relationship(id1::Any, id2::Any, pedigree::DataFrame) -> Float64

Calculate dominance relationship between two individuals.

# Arguments
- `id1`, `id2`: Individual identifiers
- `pedigree`: Pedigree DataFrame

# Returns
Dominance relationship coefficient d_ij

# Mathematical Background
The dominance relationship d_ij is the probability that both alleles
at a locus in individual i are IBD to both alleles in individual j:
    d_ij = P(both alleles IBD)

Values:
- Full sibs: 0.25
- Parent-offspring: 0
- Self: 1

# Reference
Xu (2022), Section 9.1
Henderson (1985)
"""
function dominance_relationship(id1::Any, id2::Any, pedigree::DataFrame)
    D = dominance_relationship_matrix(pedigree)

    id_to_idx = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))
    idx1 = get(id_to_idx, id1, 0)
    idx2 = get(id_to_idx, id2, 0)

    if idx1 == 0 || idx2 == 0
        throw(ArgumentError("Individual ID not found in pedigree"))
    end

    return D[idx1, idx2]
end

"""
    mendelian_sampling_variance(pedigree::DataFrame) -> Vector{Float64}

Calculate Mendelian sampling variance for each individual.

# Arguments
- `pedigree`: Pedigree DataFrame

# Returns
Vector of Mendelian sampling variances

# Mathematical Background
Mendelian sampling variance (MSV) is the variance of an individual's
breeding value around the mean of its parents:
    Var(a_i | parents) = (0.5 - 0.25(F_s + F_d)) × σ²_A

For base population individuals: MSV = 0.5 × σ²_A

# Reference
Xu (2022), Section 9.1
"""
function mendelian_sampling_variance(pedigree::DataFrame)
    n = nrow(pedigree)
    F = inbreeding_coefficient(pedigree)

    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n)
    msv = zeros(n)

    for i in 1:n
        sire = pedigree.sire[i]
        dam = pedigree.dam[i]

        sire_known = !ismissing(sire) && sire != 0 && sire !== nothing
        dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

        if sire_known && dam_known
            sire_idx = get(id_to_idx, sire, 0)
            dam_idx = get(id_to_idx, dam, 0)

            if sire_idx > 0 && dam_idx > 0
                msv[i] = 0.5 - 0.25 * (F[sire_idx] + F[dam_idx])
            else
                msv[i] = 0.5
            end
        elseif sire_known || dam_known
            parent_idx = sire_known ? get(id_to_idx, sire, 0) : get(id_to_idx, dam, 0)
            if parent_idx > 0
                msv[i] = 0.75 - 0.25 * F[parent_idx]
            else
                msv[i] = 0.75
            end
        else
            msv[i] = 1.0  # Base population
        end
    end

    return msv
end

"""
    relationship_matrix_subset(A::AbstractMatrix{<:Real},
                              include_ids::AbstractVector{<:Integer}) -> Matrix{Float64}

Extract a subset of the relationship matrix.

# Arguments
- `A`: Full relationship matrix
- `include_ids`: Indices of individuals to include

# Returns
Subset relationship matrix

# Reference
Xu (2022), Section 9.1
"""
function relationship_matrix_subset(A::AbstractMatrix{<:Real},
                                    include_ids::AbstractVector{<:Integer})
    return A[include_ids, include_ids]
end

"""
    check_relationship_matrix(A::AbstractMatrix{<:Real}) -> NamedTuple

Validate properties of a relationship matrix.

# Returns
Named tuple with validation results

# Reference
Xu (2022), Section 9.1
"""
function check_relationship_matrix(A::AbstractMatrix{<:Real})
    n = size(A, 1)

    # Check symmetry
    is_symmetric = isapprox(A, A', atol=1e-10)

    # Check positive definiteness
    try
        cholesky(A)
        is_positive_definite = true
    catch
        is_positive_definite = false
    end

    # Check diagonal (should be ≥ 1)
    diag_valid = all(diag(A) .>= 1.0 - 1e-10)

    # Check off-diagonal (should be in [-1, 2] for relationships)
    off_diag = [A[i,j] for i in 1:n for j in 1:n if i != j]
    offdiag_valid = all(-1.0 - 1e-10 .≤ off_diag .≤ 2.0 + 1e-10)

    return (
        is_symmetric = is_symmetric,
        is_positive_definite = is_positive_definite,
        diagonal_valid = diag_valid,
        offdiagonal_valid = offdiag_valid,
        n = n,
        mean_relationship = mean(off_diag),
        mean_inbreeding = mean(diag(A)) - 1
    )
end
