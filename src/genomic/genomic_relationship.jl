# ============================================================================
# Genomic Relationship Matrix
# From Xu (2022) Quantitative Genetics, Chapter 13
#
# The genomic relationship matrix (G) uses marker information to estimate
# relationships between individuals, replacing or supplementing pedigree-
# based relationships for genomic prediction.
# ============================================================================

"""
    genomic_relationship_matrix(M::AbstractMatrix{<:Integer};
                                method::Symbol=:vanraden,
                                scale::Bool=true,
                                maf_threshold::Real=0.01) -> Matrix{Float64}

Construct genomic relationship matrix from marker genotypes.

# Arguments
- `M`: Marker matrix (individuals × markers), coded as 0, 1, 2
- `method`: Construction method (:vanraden, :yang, :standard)
- `scale`: Whether to scale G
- `maf_threshold`: Minimum MAF for marker inclusion

# Returns
Genomic relationship matrix G

# Mathematical Background
The genomic relationship matrix captures realized relationships based
on shared marker alleles.

**VanRaden (2008) Method 1:**
    G = ZZ' / 2Σp_j(1-p_j)

where:
    Z_ij = M_ij - 2p_j (centered genotypes)
    p_j = frequency of allele at marker j

**Yang et al. (2010):**
    G_ik = (1/m) × Σⱼ (M_ij - 2p_j)(M_kj - 2p_j) / (2p_j(1-p_j))

# Reference
Xu (2022), Section 13.2: Genomic Relationship Matrix
VanRaden (2008), Yang et al. (2010)

# Examples
```julia
# Simulate genotypes: 100 individuals, 1000 markers
M = rand(0:2, 100, 1000)
G = genomic_relationship_matrix(M)
```
"""
function genomic_relationship_matrix(M::AbstractMatrix{<:Integer};
                                      method::Symbol=:vanraden,
                                      scale::Bool=true,
                                      maf_threshold::Real=0.01)
    n, m = size(M)
    M_f = Float64.(M)

    # Calculate allele frequencies
    p = vec(mean(M_f, dims=1)) ./ 2

    # Filter by MAF
    maf = min.(p, 1 .- p)
    valid = maf .>= maf_threshold
    M_filtered = M_f[:, valid]
    p_filtered = p[valid]
    m_valid = sum(valid)

    if m_valid == 0
        @warn "No markers passed MAF filter"
        return Matrix{Float64}(I, n, n)
    end

    if method == :vanraden
        return vanraden_G(M_filtered, p_filtered, scale=scale)
    elseif method == :yang
        return yang_G(M_filtered, p_filtered)
    elseif method == :standard
        # Simple centered and scaled
        Z = M_filtered .- 2 .* p_filtered'
        G = (Z * Z') / m_valid
        return G
    else
        throw(ArgumentError("Unknown method: $method"))
    end
end

# Alias
const G_matrix = genomic_relationship_matrix

"""
    vanraden_G(M::AbstractMatrix{<:Real}, p::AbstractVector{<:Real};
              scale::Bool=true) -> Matrix{Float64}

VanRaden (2008) Method 1 for G matrix construction.

# Mathematical Background
    G = ZZ' / 2Σp_j(1-p_j)

This scales G so that its diagonal averages approximately 1,
matching the expected value under HWE.

# Reference
Xu (2022), Section 13.2
VanRaden (2008)
"""
function vanraden_G(M::AbstractMatrix{<:Real}, p::AbstractVector{<:Real};
                    scale::Bool=true)
    n, m = size(M)

    # Center genotypes
    Z = M .- 2 .* p'

    # Scaling factor
    scaling = 2 * sum(p .* (1 .- p))

    if scaling < 1e-10
        scaling = 1.0
    end

    G = (Z * Z') / scaling

    return G
end

"""
    yang_G(M::AbstractMatrix{<:Real}, p::AbstractVector{<:Real}) -> Matrix{Float64}

Yang et al. (2010) method for G matrix construction.

# Mathematical Background
    G_ik = (1/m) × Σⱼ (M_ij - 2p_j)(M_kj - 2p_j) / (2p_j(1-p_j))

Each marker is weighted by its expected variance, giving equal
weight regardless of allele frequency.

# Reference
Xu (2022), Section 13.2
Yang et al. (2010)
"""
function yang_G(M::AbstractMatrix{<:Real}, p::AbstractVector{<:Real})
    n, m = size(M)

    # Standardize each marker
    variances = 2 .* p .* (1 .- p)
    variances[variances .< 1e-10] .= 1.0

    Z = (M .- 2 .* p') ./ sqrt.(variances')

    G = (Z * Z') / m

    return G
end

"""
    scale_G_matrix(G::AbstractMatrix{<:Real};
                  method::Symbol=:diagonal,
                  A::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0)) -> Matrix{Float64}

Scale G matrix for numerical stability and compatibility with A.

# Arguments
- `G`: Raw genomic relationship matrix
- `method`: Scaling method (:diagonal, :mean, :pedigree)
- `A`: Pedigree relationship matrix (for :pedigree method)

# Returns
Scaled G matrix

# Mathematical Background
Scaling options:
1. :diagonal - Scale so diagonal averages 1
2. :mean - Scale so mean off-diagonal matches expected
3. :pedigree - Scale to match A matrix (for blending)

# Reference
Xu (2022), Section 13.2
"""
function scale_G_matrix(G::AbstractMatrix{<:Real};
                        method::Symbol=:diagonal,
                        A::AbstractMatrix{<:Real}=Matrix{Float64}(undef, 0, 0))
    n = size(G, 1)

    if method == :diagonal
        # Scale so mean diagonal = 1
        d = mean(diag(G))
        return G / d

    elseif method == :mean
        # Scale so mean = 0 and variance matches expected
        m = mean(G)
        return G .- m

    elseif method == :pedigree
        if size(A, 1) != n
            throw(ArgumentError("A matrix must match G dimensions"))
        end

        # Scale G to match A (Christensen & Lund, 2010)
        # G* = β₀ + β₁G where β₀, β₁ minimize ||A - G*||²
        g_vec = vec(G)
        a_vec = vec(A)

        # Linear regression
        X = hcat(ones(length(g_vec)), g_vec)
        β = X \ a_vec

        G_scaled = β[1] .+ β[2] * G
        return G_scaled

    else
        throw(ArgumentError("Unknown scaling method: $method"))
    end
end

"""
    blend_matrices(G::AbstractMatrix{<:Real},
                  A::AbstractMatrix{<:Real};
                  ω::Real=0.95) -> Matrix{Float64}

Blend G and A matrices for numerical stability.

# Arguments
- `G`: Genomic relationship matrix
- `A`: Pedigree relationship matrix
- `ω`: Weight for G (default 0.95)

# Returns
Blended matrix H = ωG + (1-ω)A

# Mathematical Background
Blending with A ensures positive definiteness and can improve
estimation when marker data is limited:

    H = ωG + (1-ω)A

Typically ω = 0.95 to 0.99.

# Reference
Xu (2022), Section 13.2
VanRaden (2008)
"""
function blend_matrices(G::AbstractMatrix{<:Real},
                        A::AbstractMatrix{<:Real};
                        ω::Real=0.95)
    @assert size(G) == size(A) "G and A must have same dimensions"
    @assert 0 < ω ≤ 1 "Weight must be in (0, 1]"

    return ω * G + (1 - ω) * A
end

"""
    ensure_positive_definite(G::AbstractMatrix{<:Real};
                            min_eigenvalue::Real=0.01) -> Matrix{Float64}

Ensure G matrix is positive definite.

# Arguments
- `G`: Input matrix
- `min_eigenvalue`: Minimum eigenvalue to enforce

# Returns
Positive definite matrix

# Mathematical Background
If G has eigenvalues λ₁, λ₂, ..., λₙ with some λᵢ ≤ 0,
we adjust: λᵢ* = max(λᵢ, min_eigenvalue)

G* = V diag(λ*) V'
"""
function ensure_positive_definite(G::AbstractMatrix{<:Real};
                                  min_eigenvalue::Real=0.01)
    # Make symmetric
    G_sym = 0.5 * (G + G')

    # Eigendecomposition
    F = eigen(G_sym)
    λ = F.values
    V = F.vectors

    # Adjust negative/small eigenvalues
    λ_adjusted = max.(λ, min_eigenvalue)

    # Reconstruct
    G_pd = V * Diagonal(λ_adjusted) * V'

    return G_pd
end

"""
    genomic_inbreeding(G::AbstractMatrix{<:Real}) -> Vector{Float64}

Extract genomic inbreeding coefficients from G matrix.

# Returns
Vector of genomic inbreeding: F_g = G_ii - 1

# Mathematical Background
The diagonal of G represents self-relationships:
    G_ii = 1 + F_g

where F_g is genomic inbreeding (can differ from pedigree F).

# Reference
Xu (2022), Section 13.2
"""
function genomic_inbreeding(G::AbstractMatrix{<:Real})
    return diag(G) .- 1
end

"""
    marker_based_relationship(geno_i::AbstractVector{<:Integer},
                             geno_j::AbstractVector{<:Integer},
                             p::AbstractVector{<:Real}) -> Float64

Calculate genomic relationship between two individuals.

# Arguments
- `geno_i`, `geno_j`: Genotype vectors (0, 1, 2)
- `p`: Allele frequencies

# Returns
Genomic relationship coefficient
"""
function marker_based_relationship(geno_i::AbstractVector{<:Integer},
                                   geno_j::AbstractVector{<:Integer},
                                   p::AbstractVector{<:Real})
    @assert length(geno_i) == length(geno_j) == length(p)

    zi = geno_i .- 2 .* p
    zj = geno_j .- 2 .* p

    scaling = 2 * sum(p .* (1 .- p))

    return dot(zi, zj) / scaling
end

"""
    compare_G_A(G::AbstractMatrix{<:Real},
               A::AbstractMatrix{<:Real}) -> NamedTuple

Compare genomic and pedigree relationship matrices.

# Returns
Statistics comparing G and A

# Reference
Xu (2022), Section 13.2
"""
function compare_G_A(G::AbstractMatrix{<:Real}, A::AbstractMatrix{<:Real})
    @assert size(G) == size(A) "Matrices must have same dimensions"
    n = size(G, 1)

    # Extract upper triangular (off-diagonal relationships)
    g_off = [G[i,j] for i in 1:n for j in (i+1):n]
    a_off = [A[i,j] for i in 1:n for j in (i+1):n]

    # Diagonal (inbreeding)
    g_diag = diag(G)
    a_diag = diag(A)

    # Correlation
    r_off = cor(g_off, a_off)
    r_diag = cor(g_diag, a_diag)

    # Regression
    b = cov(g_off, a_off) / var(a_off)

    return (
        correlation_offdiag = r_off,
        correlation_diag = r_diag,
        regression_slope = b,
        mean_G_offdiag = mean(g_off),
        mean_A_offdiag = mean(a_off),
        mean_G_diag = mean(g_diag),
        mean_A_diag = mean(a_diag)
    )
end
