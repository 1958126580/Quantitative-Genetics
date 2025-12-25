# ============================================================================
# Single-Step GBLUP (ssGBLUP)
# From Xu (2022) Quantitative Genetics, Chapter 13
#
# ssGBLUP combines pedigree and genomic information in a single analysis,
# allowing evaluation of both genotyped and non-genotyped individuals.
# ============================================================================

"""
    ssGBLUP

Structure for single-step GBLUP results.
"""
struct ssGBLUP
    y::Vector{Float64}
    X::Matrix{Float64}
    H::Matrix{Float64}
    β::Vector{Float64}
    ebv::Vector{Float64}
    σ²_a::Float64
    σ²_e::Float64
    h²::Float64
    C::Matrix{Float64}
    converged::Bool
end

"""
    H_matrix(A::AbstractMatrix{<:Real},
            G::AbstractMatrix{<:Real},
            genotyped::BitVector;
            ω::Real=0.95,
            τ::Real=1.0,
            method::Symbol=:legarra) -> Matrix{Float64}

Construct the H matrix for ssGBLUP.

# Arguments
- `A`: Pedigree relationship matrix (all individuals)
- `G`: Genomic relationship matrix (genotyped only)
- `genotyped`: Indicator of which individuals are genotyped
- `ω`: Blending weight for G
- `τ`: Scaling factor
- `method`: Construction method (:legarra, :aguilar)

# Returns
Combined H matrix

# Mathematical Background
The H matrix combines A and G:

    H = A + [0    0  ] + [   0                  0           ]
            [0  G-A₂₂]   [A₁₂A₂₂⁻¹(G-A₂₂)A₂₂⁻¹A₂₁    0     ]

Or equivalently:
    H⁻¹ = A⁻¹ + [0       0                    ]
                [0  G⁻¹ - A₂₂⁻¹              ]

Partition:
- 1: non-genotyped individuals
- 2: genotyped individuals

# Reference
Xu (2022), Section 13.6: Single-Step GBLUP
Legarra et al. (2009), Aguilar et al. (2010)
"""
function H_matrix(A::AbstractMatrix{<:Real},
                  G::AbstractMatrix{<:Real},
                  genotyped::BitVector;
                  ω::Real=0.95,
                  τ::Real=1.0,
                  method::Symbol=:legarra)
    n = size(A, 1)
    n_g = sum(genotyped)
    n_ng = n - n_g

    @assert size(G, 1) == n_g "G must match number of genotyped"

    # Indices
    idx_g = findall(genotyped)
    idx_ng = findall(.!genotyped)

    # Partition A
    A_11 = A[idx_ng, idx_ng]
    A_12 = A[idx_ng, idx_g]
    A_21 = A[idx_g, idx_ng]
    A_22 = A[idx_g, idx_g]

    # Blend G with A_22 for stability
    G_star = ω * G + (1 - ω) * A_22

    # Scale G to match A_22
    if τ != 1.0
        G_star = τ * G_star + (1 - τ) * A_22
    end

    if method == :legarra
        # Direct construction of H
        A_22_inv = inv(A_22)

        # H₁₁ = A₁₁ + A₁₂A₂₂⁻¹(G* - A₂₂)A₂₂⁻¹A₂₁
        diff = G_star - A_22
        H_11 = A_11 + A_12 * A_22_inv * diff * A_22_inv * A_21

        # H₁₂ = A₁₂A₂₂⁻¹G*
        H_12 = A_12 * A_22_inv * G_star

        # H₂₂ = G*
        H_22 = G_star

        # Assemble H
        H = zeros(n, n)
        H[idx_ng, idx_ng] = H_11
        H[idx_ng, idx_g] = H_12
        H[idx_g, idx_ng] = H_12'
        H[idx_g, idx_g] = H_22

    elseif method == :aguilar
        # Use inverse directly
        H = copy(A)
        H[idx_g, idx_g] = G_star

    else
        throw(ArgumentError("Unknown method: $method"))
    end

    return H
end

"""
    H_inverse(A::AbstractMatrix{<:Real},
             G::AbstractMatrix{<:Real},
             genotyped::BitVector;
             ω::Real=0.95) -> Matrix{Float64}

Construct H⁻¹ directly (more efficient).

# Mathematical Background
H⁻¹ = A⁻¹ + [0       0         ]
            [0  G*⁻¹ - A₂₂⁻¹  ]

This is computationally efficient as it only requires
inverting G* (small) and A₂₂ (small).

# Reference
Xu (2022), Section 13.6
Aguilar et al. (2010)
"""
function H_inverse(A::AbstractMatrix{<:Real},
                   G::AbstractMatrix{<:Real},
                   genotyped::BitVector;
                   ω::Real=0.95)
    n = size(A, 1)
    n_g = sum(genotyped)

    idx_g = findall(genotyped)

    # A⁻¹
    A_inv = inv(A)

    # Partition A for A₂₂
    A_22 = A[idx_g, idx_g]
    A_22_inv = inv(A_22)

    # Blend G
    G_star = ω * G + (1 - ω) * A_22
    G_star_inv = inv(G_star)

    # Build H⁻¹
    H_inv = copy(A_inv)
    H_inv[idx_g, idx_g] += G_star_inv - A_22_inv

    return H_inv
end

"""
    fit_ssgblup(y::AbstractVector{<:Real},
               pedigree::DataFrame,
               M::AbstractMatrix{<:Integer},
               genotyped_ids::AbstractVector;
               fixed_effects::DataFrame=DataFrame(),
               maxiter::Int=100,
               tol::Real=1e-6) -> ssGBLUP

Fit single-step GBLUP model.

# Arguments
- `y`: Phenotypic values (for animals with records)
- `pedigree`: Pedigree for all animals
- `M`: Marker matrix (genotyped individuals only)
- `genotyped_ids`: IDs of genotyped individuals
- `fixed_effects`: Fixed effect classifications
- `maxiter`, `tol`: Estimation parameters

# Returns
ssGBLUP model with EBVs for all individuals

# Reference
Xu (2022), Section 13.6
"""
function fit_ssgblup(y::AbstractVector{<:Real},
                     pedigree::DataFrame,
                     M::AbstractMatrix{<:Integer},
                     genotyped_ids::AbstractVector;
                     fixed_effects::DataFrame=DataFrame(),
                     maxiter::Int=100,
                     tol::Real=1e-6)
    n_animals = nrow(pedigree)
    n_records = length(y)
    n_genotyped = size(M, 1)

    y_f = Float64.(y)

    # Build A matrix
    A = numerator_relationship_matrix(pedigree)

    # Build G matrix
    G = genomic_relationship_matrix(M)
    G = ensure_positive_definite(G)

    # Identify genotyped individuals
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:n_animals)
    genotyped = falses(n_animals)
    genotyped_order = Int[]

    for (i, gid) in enumerate(genotyped_ids)
        idx = get(id_to_idx, gid, 0)
        if idx > 0
            genotyped[idx] = true
            push!(genotyped_order, idx)
        end
    end

    # Reorder G to match pedigree order
    G_reordered = zeros(sum(genotyped), sum(genotyped))
    for (i, idx1) in enumerate(genotyped_order)
        for (j, idx2) in enumerate(genotyped_order)
            G_reordered[findfirst(==(idx1), genotyped_order),
                        findfirst(==(idx2), genotyped_order)] = G[i, j]
        end
    end

    # Build H inverse
    H_inv = H_inverse(A, G_reordered, genotyped)

    # Fixed effects
    if nrow(fixed_effects) > 0
        X = build_fixed_effects_matrix(fixed_effects)
    else
        X = ones(n_records, 1)
    end
    p = size(X, 2)

    # Incidence matrix for animals
    Z = zeros(n_records, n_animals)
    for i in 1:n_records
        Z[i, i] = 1.0  # Assumes records aligned with pedigree
    end

    # Initialize variance components
    σ²_a = var(y_f) * 0.4
    σ²_e = var(y_f) * 0.6

    converged = false

    for iter in 1:maxiter
        λ = σ²_e / max(σ²_a, 1e-10)

        # Build MME
        XtX = X' * X
        XtZ = X' * Z
        ZtZ = Z' * Z

        lhs = zeros(p + n_animals, p + n_animals)
        lhs[1:p, 1:p] = XtX
        lhs[1:p, (p+1):end] = XtZ
        lhs[(p+1):end, 1:p] = XtZ'
        lhs[(p+1):end, (p+1):end] = ZtZ + λ * H_inv

        rhs = vcat(X' * y_f, Z' * y_f)

        C = inv(lhs)
        sol = C * rhs

        β = sol[1:p]
        u = sol[(p+1):end]

        e = y_f - X * β - Z * u

        # EM updates (simplified)
        σ²_a_new = (u' * H_inv * u)[1] / n_animals
        σ²_e_new = (e' * e)[1] / (n_records - p)

        σ²_a_new = max(1e-10, σ²_a_new)
        σ²_e_new = max(1e-10, σ²_e_new)

        if abs(σ²_a_new - σ²_a) / σ²_a < tol &&
           abs(σ²_e_new - σ²_e) / σ²_e < tol
            σ²_a = σ²_a_new
            σ²_e = σ²_e_new
            converged = true
            break
        end

        σ²_a = σ²_a_new
        σ²_e = σ²_e_new
    end

    # Build H for storage
    H = H_matrix(A, G_reordered, genotyped)

    h² = σ²_a / (σ²_a + σ²_e)

    return ssGBLUP(y_f, X, H, β, u, σ²_a, σ²_e, h², C, converged)
end

"""
    single_step_breeding_values(model::ssGBLUP) -> Vector{Float64}

Extract breeding values from ssGBLUP.
"""
function single_step_breeding_values(model::ssGBLUP)
    return model.ebv
end

"""
    ssGBLUP_reliability(model::ssGBLUP, idx::Int) -> Float64

Calculate reliability for individual in ssGBLUP.
"""
function ssGBLUP_reliability(model::ssGBLUP, idx::Int)
    p = size(model.X, 2)
    pev = model.C[p + idx, p + idx] * model.σ²_e
    var_a = model.H[idx, idx] * model.σ²_a

    return max(0, 1 - pev / var_a)
end
