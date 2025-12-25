# ============================================================================
# Animal Model BLUP
# From Xu (2022) Quantitative Genetics, Chapter 10
#
# The animal model is the foundation of modern genetic evaluation.
# It uses pedigree information to predict breeding values for all
# individuals, including those without phenotypic records.
# ============================================================================

"""
    AnimalModel

Structure containing animal model specification and results.

# Fields
- `y`: Response vector (phenotypes)
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix (links phenotypes to animals)
- `A`: Numerator relationship matrix
- `pedigree`: Original pedigree DataFrame
- `β`: Fixed effects solutions (BLUE)
- `u`: Breeding value predictions (BLUP)
- `σ²_a`: Additive genetic variance
- `σ²_e`: Residual variance
- `h²`: Heritability estimate
- `C`: Coefficient matrix inverse (for accuracies)
- `converged`: Whether variance estimation converged
"""
struct AnimalModel
    y::Vector{Float64}
    X::Matrix{Float64}
    Z::Matrix{Float64}
    A::Matrix{Float64}
    pedigree::DataFrame
    β::Vector{Float64}
    u::Vector{Float64}
    σ²_a::Float64
    σ²_e::Float64
    h²::Float64
    C::Matrix{Float64}
    converged::Bool
end

"""
    fit_animal_model(y::AbstractVector{<:Real},
                    pedigree::DataFrame;
                    fixed_effects::DataFrame=DataFrame(),
                    σ²_a::Real=0.0, σ²_e::Real=0.0,
                    estimate_variance::Bool=true,
                    maxiter::Int=100,
                    tol::Real=1e-6) -> AnimalModel

Fit the animal model for genetic evaluation.

# Arguments
- `y`: Phenotypic values (same order as pedigree)
- `pedigree`: DataFrame with [:id, :sire, :dam]
- `fixed_effects`: DataFrame with fixed effect classifications
- `σ²_a`, `σ²_e`: Variance components (if known)
- `estimate_variance`: Whether to estimate variance components
- `maxiter`, `tol`: Variance estimation parameters

# Returns
AnimalModel struct with all results

# Mathematical Background
The animal model:
    y = Xβ + Za + e

where:
- y: vector of phenotypes
- β: vector of fixed effects
- a: vector of breeding values (all animals in pedigree)
- e: vector of residuals

Assumptions:
- a ~ N(0, Aσ²_a)
- e ~ N(0, Iσ²_e)
- Cov(a, e') = 0

Henderson's Mixed Model Equations:
    [X'X    X'Z      ] [β̂]   [X'y]
    [Z'X  Z'Z + λA⁻¹] [â] = [Z'y]

where λ = σ²_e/σ²_a

Solutions:
- β̂ = BLUE (Best Linear Unbiased Estimate)
- â = BLUP (Best Linear Unbiased Prediction)

# Reference
Xu (2022), Chapter 10: Animal Model
Henderson (1984)

# Examples
```julia
# Basic animal model
model = fit_animal_model(phenotypes, pedigree)
ebv = breeding_values(model)
acc = accuracy.(Ref(model), 1:length(ebv))
```
"""
function fit_animal_model(y::AbstractVector{<:Real},
                          pedigree::DataFrame;
                          fixed_effects::DataFrame=DataFrame(),
                          σ²_a::Real=0.0, σ²_e::Real=0.0,
                          estimate_variance::Bool=true,
                          maxiter::Int=100,
                          tol::Real=1e-6)
    n_animals = nrow(pedigree)
    n_records = length(y)

    @assert n_records ≤ n_animals "More records than animals in pedigree"

    # Build relationship matrix
    A = numerator_relationship_matrix(pedigree)

    # Build fixed effects design matrix
    if nrow(fixed_effects) > 0
        X = build_fixed_effects_matrix(fixed_effects)
    else
        X = ones(n_records, 1)  # Just intercept
    end

    # Build random effects design matrix
    # Assumes phenotypes are for first n_records animals
    Z = zeros(n_records, n_animals)
    for i in 1:n_records
        Z[i, i] = 1.0
    end

    # Convert to Float64
    y_f = Float64.(y)
    X_f = Float64.(X)
    Z_f = Float64.(Z)
    A_f = Float64.(A)

    # Initialize variance components
    if σ²_a ≤ 0 || σ²_e ≤ 0
        σ²_e = var(y_f) * 0.6
        σ²_a = var(y_f) * 0.4
    end

    converged = true

    # Estimate variance components if requested
    if estimate_variance
        result = em_variance_estimation(y_f, X_f, Z_f, A_f,
                                         maxiter=maxiter, tol=tol)
        σ²_a = result.σ²_a
        σ²_e = result.σ²_e
        converged = result.converged
    end

    # Solve MME with final variance components
    λ = σ²_e / σ²_a

    # Build A⁻¹
    A_inv = Matrix(A_inverse(pedigree))

    p = size(X_f, 2)
    q = n_animals

    # Build coefficient matrix
    XtX = X_f' * X_f
    XtZ = X_f' * Z_f
    ZtZ = Z_f' * Z_f

    lhs = zeros(p + q, p + q)
    lhs[1:p, 1:p] = XtX
    lhs[1:p, (p+1):end] = XtZ
    lhs[(p+1):end, 1:p] = XtZ'
    lhs[(p+1):end, (p+1):end] = ZtZ + λ * A_inv

    # Right-hand side
    rhs = vcat(X_f' * y_f, Z_f' * y_f)

    # Solve
    C = inv(lhs)
    solutions = C * rhs

    β = solutions[1:p]
    u = solutions[(p+1):end]

    h² = σ²_a / (σ²_a + σ²_e)

    return AnimalModel(y_f, X_f, Z_f, A_f, pedigree, β, u,
                       σ²_a, σ²_e, h², C, converged)
end

"""
    breeding_values(model::AnimalModel) -> Vector{Float64}

Extract estimated breeding values (EBVs) from fitted animal model.

# Returns
Vector of EBVs for all animals in pedigree

# Reference
Xu (2022), Section 10.2
"""
function breeding_values(model::AnimalModel)
    return model.u
end

# Alias
const ebv = breeding_values

"""
    prediction_error_variance(model::AnimalModel, idx::Int) -> Float64

Calculate prediction error variance for a specific animal.

# Arguments
- `model`: Fitted AnimalModel
- `idx`: Index of the animal in pedigree

# Returns
PEV = Var(a - â)

# Mathematical Background
PEV measures the uncertainty in the breeding value prediction:
    PEV_i = C_{ii} × σ²_e

where C_{ii} is the i-th diagonal element of the inverse coefficient
matrix for the random effects block.

# Reference
Xu (2022), Section 10.3
"""
function prediction_error_variance(model::AnimalModel, idx::Int)
    p = size(model.X, 2)
    return model.C[p + idx, p + idx] * model.σ²_e
end

"""
    reliability(model::AnimalModel, idx::Int) -> Float64

Calculate reliability of EBV for a specific animal.

# Arguments
- `model`: Fitted AnimalModel
- `idx`: Index of the animal in pedigree

# Returns
Reliability = 1 - PEV/(diagonal of A × σ²_a)

# Mathematical Background
Reliability (REL) measures the precision of BLUP:
    REL_i = 1 - PEV_i / (A_{ii} × σ²_a)
          = 1 - PEV_i / Var(a_i)

It ranges from 0 (no information) to 1 (perfect prediction).

REL = r²_{TBV,EBV} (squared correlation between true and estimated BV)

# Reference
Xu (2022), Section 10.3
"""
function reliability(model::AnimalModel, idx::Int)
    pev = prediction_error_variance(model, idx)
    var_a = model.A[idx, idx] * model.σ²_a
    return max(0, 1 - pev / var_a)
end

"""
    accuracy(model::AnimalModel, idx::Int) -> Float64

Calculate accuracy of EBV for a specific animal.

# Arguments
- `model`: Fitted AnimalModel
- `idx`: Index of the animal in pedigree

# Returns
Accuracy = √reliability = r_{TBV,EBV}

# Mathematical Background
Accuracy is the correlation between true and estimated breeding values:
    r = √(1 - PEV/Var(a))

Higher accuracy means more reliable genetic predictions.

# Reference
Xu (2022), Section 10.3
"""
function accuracy(model::AnimalModel, idx::Int)
    return sqrt(reliability(model, idx))
end

"""
    build_fixed_effects_matrix(fixed_effects::DataFrame) -> Matrix{Float64}

Build fixed effects design matrix from categorical variables.

# Arguments
- `fixed_effects`: DataFrame with categorical fixed effect columns

# Returns
Design matrix X with dummy coding

# Reference
Xu (2022), Section 10.1
"""
function build_fixed_effects_matrix(fixed_effects::DataFrame)
    n = nrow(fixed_effects)
    X = ones(n, 1)  # Intercept

    for col in propertynames(fixed_effects)
        levels = sort(unique(fixed_effects[!, col]))

        # Dummy coding (reference = first level)
        for lev in levels[2:end]
            dummy = Float64.(fixed_effects[!, col] .== lev)
            X = hcat(X, dummy)
        end
    end

    return X
end

"""
    parent_average(model::AnimalModel, idx::Int) -> Float64

Calculate parent average for an animal.

# Arguments
- `model`: Fitted AnimalModel
- `idx`: Index of the animal

# Returns
PA = (EBV_sire + EBV_dam) / 2

# Mathematical Background
The parent average represents the expected breeding value of an
individual based only on its parents:
    PA = 0.5 × (EBV_sire + EBV_dam)

For animals with unknown parents, the parent contribution is
assumed to be zero (base population mean).

# Reference
Xu (2022), Section 10.2
"""
function parent_average(model::AnimalModel, idx::Int)
    pedigree = model.pedigree
    id_to_idx = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))

    sire = pedigree.sire[idx]
    dam = pedigree.dam[idx]

    pa = 0.0

    sire_known = !ismissing(sire) && sire != 0 && sire !== nothing
    dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

    if sire_known
        sire_idx = get(id_to_idx, sire, 0)
        if sire_idx > 0
            pa += 0.5 * model.u[sire_idx]
        end
    end

    if dam_known
        dam_idx = get(id_to_idx, dam, 0)
        if dam_idx > 0
            pa += 0.5 * model.u[dam_idx]
        end
    end

    return pa
end

"""
    mendelian_sampling_term(model::AnimalModel, idx::Int) -> Float64

Calculate Mendelian sampling deviation for an animal.

# Arguments
- `model`: Fitted AnimalModel
- `idx`: Index of the animal

# Returns
MS = EBV - PA

# Mathematical Background
The Mendelian sampling term represents the deviation of an individual's
breeding value from its parent average:
    MS = a - PA = a - 0.5(a_sire + a_dam)

It captures the random segregation of genes from parents to offspring.

# Reference
Xu (2022), Section 10.2
"""
function mendelian_sampling_term(model::AnimalModel, idx::Int)
    return model.u[idx] - parent_average(model, idx)
end

"""
    yield_deviation(model::AnimalModel, idx::Int) -> Float64

Calculate yield deviation for an animal with records.

# Arguments
- `model`: Fitted AnimalModel
- `idx`: Index of the animal (must be ≤ number of records)

# Returns
YD = y - Xβ (phenotype adjusted for fixed effects)

# Mathematical Background
The yield deviation is the phenotype corrected for environmental
(fixed) effects:
    YD = y - Xβ̂

It represents the phenotypic performance attributable to genetic
and random environmental effects.

# Reference
Xu (2022), Section 10.2
"""
function yield_deviation(model::AnimalModel, idx::Int)
    if idx > length(model.y)
        throw(ArgumentError("Animal $idx has no phenotypic record"))
    end

    return model.y[idx] - dot(model.X[idx, :], model.β)
end

"""
    daughter_yield_deviation(model::AnimalModel, sire_idx::Int) -> Float64

Calculate daughter yield deviation for a sire.

# Arguments
- `model`: Fitted AnimalModel
- `sire_idx`: Index of the sire in pedigree

# Returns
DYD = weighted average of daughter performances

# Mathematical Background
DYD is a summarized performance measure for sire evaluation:
    DYD = Σᵢ wᵢ(YDᵢ - 0.5×EBV_dam_i) / Σᵢ wᵢ

where the sum is over all daughters with records.

# Reference
Xu (2022), Section 10.4
VanRaden and Wiggans (1991)
"""
function daughter_yield_deviation(model::AnimalModel, sire_idx::Int)
    pedigree = model.pedigree
    sire_id = pedigree.id[sire_idx]

    # Find daughters
    daughter_indices = Int[]
    for i in 1:nrow(pedigree)
        if pedigree.sire[i] == sire_id && i ≤ length(model.y)
            push!(daughter_indices, i)
        end
    end

    if isempty(daughter_indices)
        return NaN
    end

    # Calculate DYD
    dyd_sum = 0.0
    weight_sum = 0.0

    id_to_idx = Dict(pedigree.id[i] => i for i in 1:nrow(pedigree))

    for d_idx in daughter_indices
        yd = yield_deviation(model, d_idx)

        # Dam contribution
        dam = pedigree.dam[d_idx]
        dam_known = !ismissing(dam) && dam != 0 && dam !== nothing

        if dam_known
            dam_idx = get(id_to_idx, dam, 0)
            if dam_idx > 0
                yd -= 0.5 * model.u[dam_idx]
            end
        end

        # Weight (simplified: equal weights)
        w = 1.0
        dyd_sum += w * yd
        weight_sum += w
    end

    return dyd_sum / weight_sum
end

"""
    genetic_trend(model::AnimalModel;
                 birth_year::AbstractVector{<:Integer}=Int[]) -> DataFrame

Calculate genetic trend over birth years.

# Arguments
- `model`: Fitted AnimalModel
- `birth_year`: Vector of birth years for each animal

# Returns
DataFrame with mean EBV by year

# Reference
Xu (2022), Section 10.5
"""
function genetic_trend(model::AnimalModel;
                       birth_year::AbstractVector{<:Integer}=Int[])
    if isempty(birth_year)
        @warn "No birth year information provided"
        return DataFrame()
    end

    @assert length(birth_year) == length(model.u) "Birth year vector must match pedigree"

    # Group by year
    years = sort(unique(birth_year))
    mean_ebv = Float64[]
    n_animals = Int[]

    for yr in years
        idx = birth_year .== yr
        push!(mean_ebv, mean(model.u[idx]))
        push!(n_animals, sum(idx))
    end

    return DataFrame(
        year = years,
        mean_ebv = mean_ebv,
        n_animals = n_animals
    )
end

"""
    model_summary(model::AnimalModel) -> Nothing

Print summary of fitted animal model.

# Reference
Xu (2022), Chapter 10
"""
function model_summary(model::AnimalModel)
    println("=" ^ 60)
    println("Animal Model Summary")
    println("=" ^ 60)
    println()
    println("Data:")
    println("  Number of records: $(length(model.y))")
    println("  Number of animals: $(length(model.u))")
    println("  Number of fixed effects: $(size(model.X, 2))")
    println()
    println("Variance Components:")
    println("  σ²_a (additive genetic): $(round(model.σ²_a, digits=4))")
    println("  σ²_e (residual): $(round(model.σ²_e, digits=4))")
    println("  σ²_p (phenotypic): $(round(model.σ²_a + model.σ²_e, digits=4))")
    println("  h² (heritability): $(round(model.h², digits=4))")
    println()
    println("Fixed Effects (BLUE):")
    for (i, b) in enumerate(model.β)
        println("  β[$i]: $(round(b, digits=4))")
    end
    println()
    println("Breeding Values (BLUP):")
    println("  Mean EBV: $(round(mean(model.u), digits=4))")
    println("  SD EBV: $(round(std(model.u), digits=4))")
    println("  Min EBV: $(round(minimum(model.u), digits=4))")
    println("  Max EBV: $(round(maximum(model.u), digits=4))")
    println()
    println("Convergence: $(model.converged ? "Yes" : "No")")
    println("=" ^ 60)

    return nothing
end
