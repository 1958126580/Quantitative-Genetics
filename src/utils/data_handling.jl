# ============================================================================
# Data Handling Utilities
# From Xu (2022) Quantitative Genetics
#
# This module provides utilities for data import, export, validation,
# and preprocessing for quantitative genetics analyses.
# ============================================================================

"""
    load_pedigree(filepath::String;
                  id_col::Symbol=:id,
                  sire_col::Symbol=:sire,
                  dam_col::Symbol=:dam,
                  missing_code::Any=0) -> DataFrame

Load and validate pedigree data.

# Arguments
- `filepath`: Path to pedigree file (CSV, TSV, or similar)
- `id_col`, `sire_col`, `dam_col`: Column names
- `missing_code`: Value representing missing parent

# Returns
Validated pedigree DataFrame

# Reference
Xu (2022), Chapter 4
"""
function load_pedigree(filepath::String;
                       id_col::Symbol=:id,
                       sire_col::Symbol=:sire,
                       dam_col::Symbol=:dam,
                       missing_code::Any=0)
    # Load data
    df = CSV.read(filepath, DataFrame)

    # Rename columns to standard names
    rename!(df, id_col => :id, sire_col => :sire, dam_col => :dam)

    # Convert to integer IDs
    df.id = Int.(df.id)
    df.sire = replace(df.sire, missing_code => 0)
    df.dam = replace(df.dam, missing_code => 0)
    df.sire = Int.(df.sire)
    df.dam = Int.(df.dam)

    # Validate
    validate_pedigree(df)

    return df
end

"""
    validate_pedigree(pedigree::DataFrame) -> Bool

Validate pedigree structure.

# Checks performed:
- Unique IDs
- Parents before offspring
- No self-parentage
- Valid parent references
"""
function validate_pedigree(pedigree::DataFrame)
    ids = Set(pedigree.id)

    # Check unique IDs
    if length(ids) != nrow(pedigree)
        @warn "Pedigree contains duplicate IDs"
    end

    # Check parents appear before offspring
    seen = Set{Int}()
    for row in eachrow(pedigree)
        if row.sire != 0 && !(row.sire in seen) && !(row.sire in ids)
            @warn "Unknown sire $(row.sire) for individual $(row.id)"
        end
        if row.dam != 0 && !(row.dam in seen) && !(row.dam in ids)
            @warn "Unknown dam $(row.dam) for individual $(row.id)"
        end

        # Self-parentage check
        if row.id == row.sire || row.id == row.dam
            error("Self-parentage detected for individual $(row.id)")
        end

        push!(seen, row.id)
    end

    return true
end

"""
    sort_pedigree(pedigree::DataFrame) -> DataFrame

Sort pedigree so parents appear before offspring.
"""
function sort_pedigree(pedigree::DataFrame)
    n = nrow(pedigree)
    sorted_ids = Int[]
    remaining = Set(pedigree.id)

    id_to_row = Dict(row.id => row for row in eachrow(pedigree))

    while length(sorted_ids) < n
        for id in remaining
            row = id_to_row[id]

            # Check if parents are sorted (or missing)
            sire_ok = row.sire == 0 || row.sire in sorted_ids
            dam_ok = row.dam == 0 || row.dam in sorted_ids

            if sire_ok && dam_ok
                push!(sorted_ids, id)
            end
        end

        # Remove sorted IDs from remaining
        for id in sorted_ids
            delete!(remaining, id)
        end

        if isempty(remaining)
            break
        end
    end

    # Reorder DataFrame
    id_order = Dict(id => i for (i, id) in enumerate(sorted_ids))
    order = [id_order[row.id] for row in eachrow(pedigree)]
    return pedigree[sortperm(order), :]
end

"""
    load_genotypes(filepath::String;
                   format::Symbol=:matrix,
                   missing_code::Any=-9) -> Matrix{Int}

Load genotype data from file.

# Arguments
- `filepath`: Path to genotype file
- `format`: Data format (:matrix, :plink, :vcf)
- `missing_code`: Value for missing genotypes

# Returns
Genotype matrix (individuals × markers)
"""
function load_genotypes(filepath::String;
                        format::Symbol=:matrix,
                        missing_code::Any=-9)
    if format == :matrix
        # Simple space/tab delimited matrix
        df = CSV.read(filepath, DataFrame, header=false)
        geno = Matrix{Int}(df)
        geno[geno .== missing_code] .= -1
        return geno

    elseif format == :plink
        # PLINK .raw format
        df = CSV.read(filepath, DataFrame)
        # Skip first 6 columns (FID, IID, PAT, MAT, SEX, PHENOTYPE)
        geno = Matrix{Int}(df[:, 7:end])
        geno[ismissing.(geno)] .= -1
        return geno

    else
        error("Unsupported format: $format")
    end
end

"""
    load_phenotypes(filepath::String;
                   id_col::Symbol=:id,
                   trait_cols::Vector{Symbol}=Symbol[]) -> DataFrame

Load phenotype data.

# Arguments
- `filepath`: Path to phenotype file
- `id_col`: ID column name
- `trait_cols`: Trait column names (all numeric if empty)

# Returns
DataFrame with ID and trait columns
"""
function load_phenotypes(filepath::String;
                         id_col::Symbol=:id,
                         trait_cols::Vector{Symbol}=Symbol[])
    df = CSV.read(filepath, DataFrame)

    if isempty(trait_cols)
        # Use all numeric columns except ID
        trait_cols = [n for n in propertynames(df)
                      if n != id_col && eltype(df[!, n]) <: Union{Missing, Number}]
    end

    # Select columns
    cols_to_keep = vcat([id_col], trait_cols)
    return df[:, cols_to_keep]
end

"""
    scale_genotypes(genotypes::AbstractMatrix{<:Integer};
                   method::Symbol=:center) -> Matrix{Float64}

Scale genotype matrix for analysis.

# Arguments
- `genotypes`: Raw genotype matrix (0/1/2)
- `method`: Scaling method (:center, :standardize, :vanraden)

# Returns
Scaled genotype matrix
"""
function scale_genotypes(genotypes::AbstractMatrix{<:Integer};
                         method::Symbol=:center)
    n, m = size(genotypes)
    Z = Float64.(genotypes)

    # Replace missing with column mean
    for j in 1:m
        valid = genotypes[:, j] .>= 0
        if any(.!valid)
            Z[.!valid, j] .= mean(Z[valid, j])
        end
    end

    if method == :center
        # Center each column
        for j in 1:m
            Z[:, j] .-= mean(Z[:, j])
        end

    elseif method == :standardize
        # Center and scale to unit variance
        for j in 1:m
            μ = mean(Z[:, j])
            σ = std(Z[:, j])
            if σ > 0
                Z[:, j] = (Z[:, j] .- μ) ./ σ
            else
                Z[:, j] .-= μ
            end
        end

    elseif method == :vanraden
        # VanRaden scaling
        p = vec(mean(Z, dims=1)) ./ 2
        P = 2 .* p'
        Z = Z .- P

        denom = 2 * sum(p .* (1 .- p))
        if denom > 0
            Z ./= sqrt(denom)
        end
    end

    return Z
end

"""
    filter_markers(genotypes::AbstractMatrix{<:Integer};
                  maf_threshold::Real=0.01,
                  missing_threshold::Real=0.1,
                  hwe_threshold::Real=1e-6) -> Tuple{Matrix{Int}, Vector{Int}}

Filter markers based on quality control criteria.

# Arguments
- `genotypes`: Genotype matrix
- `maf_threshold`: Minimum minor allele frequency
- `missing_threshold`: Maximum missing rate
- `hwe_threshold`: HWE p-value threshold

# Returns
Tuple of (filtered genotypes, kept marker indices)
"""
function filter_markers(genotypes::AbstractMatrix{<:Integer};
                        maf_threshold::Real=0.01,
                        missing_threshold::Real=0.1,
                        hwe_threshold::Real=1e-6)
    n, m = size(genotypes)
    keep = Bool[]

    for j in 1:m
        geno = genotypes[:, j]
        valid = geno .>= 0
        n_valid = sum(valid)

        # Missing rate
        missing_rate = 1 - n_valid / n
        if missing_rate > missing_threshold
            push!(keep, false)
            continue
        end

        # MAF
        if n_valid > 0
            maf = sum(geno[valid]) / (2 * n_valid)
            maf = min(maf, 1 - maf)
        else
            maf = 0.0
        end

        if maf < maf_threshold
            push!(keep, false)
            continue
        end

        # HWE test (if sufficient data)
        if n_valid >= 30
            geno_valid = geno[valid]
            n0 = sum(geno_valid .== 0)
            n1 = sum(geno_valid .== 1)
            n2 = sum(geno_valid .== 2)

            p = (2*n0 + n1) / (2*n_valid)
            q = 1 - p

            expected = n_valid .* [p^2, 2*p*q, q^2]
            observed = [n0, n1, n2]

            if all(expected .> 0)
                chi_sq = sum((observed .- expected).^2 ./ expected)
                p_value = 1 - cdf(Chisq(1), chi_sq)

                if p_value < hwe_threshold
                    push!(keep, false)
                    continue
                end
            end
        end

        push!(keep, true)
    end

    kept_indices = findall(keep)
    return (genotypes[:, kept_indices], kept_indices)
end

"""
    impute_missing_genotypes(genotypes::AbstractMatrix{<:Integer};
                            method::Symbol=:mean) -> Matrix{Int}

Impute missing genotypes.

# Arguments
- `genotypes`: Genotype matrix with missing values (-1 or negative)
- `method`: Imputation method (:mean, :mode, :random)

# Returns
Imputed genotype matrix
"""
function impute_missing_genotypes(genotypes::AbstractMatrix{<:Integer};
                                  method::Symbol=:mean)
    n, m = size(genotypes)
    imputed = copy(genotypes)

    for j in 1:m
        valid = genotypes[:, j] .>= 0
        missing_idx = findall(.!valid)

        if isempty(missing_idx)
            continue
        end

        geno_valid = genotypes[valid, j]

        if method == :mean
            # Round mean to nearest integer
            impute_value = round(Int, mean(geno_valid))
            impute_value = clamp(impute_value, 0, 2)

        elseif method == :mode
            # Most common genotype
            counts = [sum(geno_valid .== g) for g in 0:2]
            impute_value = argmax(counts) - 1

        elseif method == :random
            # Sample from observed distribution
            for idx in missing_idx
                imputed[idx, j] = rand(geno_valid)
            end
            continue

        else
            impute_value = 1  # Default to heterozygote
        end

        imputed[missing_idx, j] .= impute_value
    end

    return imputed
end

"""
    merge_datasets(phenotypes::DataFrame,
                  genotypes::AbstractMatrix{<:Integer},
                  geno_ids::AbstractVector;
                  id_col::Symbol=:id) -> NamedTuple

Merge phenotype and genotype data.

# Arguments
- `phenotypes`: Phenotype DataFrame
- `genotypes`: Genotype matrix
- `geno_ids`: IDs corresponding to genotype rows
- `id_col`: ID column in phenotypes

# Returns
Named tuple with aligned data
"""
function merge_datasets(phenotypes::DataFrame,
                        genotypes::AbstractMatrix{<:Integer},
                        geno_ids::AbstractVector;
                        id_col::Symbol=:id)
    # Find common IDs
    pheno_ids = Set(phenotypes[!, id_col])
    geno_ids_set = Set(geno_ids)
    common_ids = intersect(pheno_ids, geno_ids_set)

    if isempty(common_ids)
        error("No common IDs between phenotype and genotype data")
    end

    @info "Found $(length(common_ids)) individuals with both phenotypes and genotypes"

    # Get indices
    geno_id_to_idx = Dict(id => i for (i, id) in enumerate(geno_ids))
    pheno_id_to_idx = Dict(row[id_col] => i for (i, row) in enumerate(eachrow(phenotypes)))

    common_ids_sorted = sort(collect(common_ids))

    geno_idx = [geno_id_to_idx[id] for id in common_ids_sorted]
    pheno_idx = [pheno_id_to_idx[id] for id in common_ids_sorted]

    return (
        phenotypes = phenotypes[pheno_idx, :],
        genotypes = genotypes[geno_idx, :],
        ids = common_ids_sorted,
        n = length(common_ids_sorted)
    )
end

"""
    split_train_test(n::Int;
                    test_fraction::Real=0.2,
                    seed::Int=42) -> Tuple{Vector{Int}, Vector{Int}}

Split data indices into training and test sets.

# Arguments
- `n`: Total number of observations
- `test_fraction`: Fraction for testing
- `seed`: Random seed

# Returns
Tuple of (training indices, test indices)
"""
function split_train_test(n::Int;
                          test_fraction::Real=0.2,
                          seed::Int=42)
    Random.seed!(seed)

    n_test = round(Int, n * test_fraction)
    n_train = n - n_test

    all_idx = randperm(n)
    train_idx = sort(all_idx[1:n_train])
    test_idx = sort(all_idx[(n_train+1):end])

    return (train_idx, test_idx)
end

"""
    standardize_phenotype(y::AbstractVector{<:Real};
                         method::Symbol=:zscore) -> Tuple{Vector{Float64}, NamedTuple}

Standardize phenotype values.

# Arguments
- `y`: Phenotype vector
- `method`: Standardization method (:zscore, :minmax, :rank)

# Returns
Tuple of (standardized values, transformation parameters)
"""
function standardize_phenotype(y::AbstractVector{<:Real};
                               method::Symbol=:zscore)
    y_f = Float64.(y)
    valid = .!isnan.(y_f)

    if method == :zscore
        μ = mean(y_f[valid])
        σ = std(y_f[valid])

        y_std = (y_f .- μ) ./ σ
        params = (μ=μ, σ=σ, method=:zscore)

    elseif method == :minmax
        y_min = minimum(y_f[valid])
        y_max = maximum(y_f[valid])

        y_std = (y_f .- y_min) ./ (y_max - y_min)
        params = (min=y_min, max=y_max, method=:minmax)

    elseif method == :rank
        # Rank-based inverse normal transformation
        ranks = tiedrank(y_f[valid])
        n_valid = sum(valid)

        y_std = copy(y_f)
        y_std[valid] = quantile.(Normal(), (ranks .- 0.5) ./ n_valid)
        params = (n=n_valid, method=:rank)

    else
        error("Unknown method: $method")
    end

    return (y_std, params)
end

"""
    tiedrank(x::AbstractVector{<:Real}) -> Vector{Float64}

Calculate tied ranks (average ranks for ties).
"""
function tiedrank(x::AbstractVector{<:Real})
    n = length(x)
    order = sortperm(x)
    ranks = zeros(n)

    i = 1
    while i <= n
        j = i
        while j < n && x[order[j+1]] == x[order[j]]
            j += 1
        end

        # Average rank for ties
        avg_rank = (i + j) / 2
        for k in i:j
            ranks[order[k]] = avg_rank
        end

        i = j + 1
    end

    return ranks
end

"""
    export_results(results::Any, filepath::String;
                  format::Symbol=:csv)

Export analysis results to file.

# Arguments
- `results`: Results to export (DataFrame, NamedTuple, etc.)
- `filepath`: Output file path
- `format`: Output format (:csv, :json)
"""
function export_results(results::Any, filepath::String;
                        format::Symbol=:csv)
    if format == :csv
        if results isa DataFrame
            CSV.write(filepath, results)
        elseif results isa NamedTuple
            df = DataFrame(pairs(results)...)
            CSV.write(filepath, df)
        else
            error("Cannot export type $(typeof(results)) to CSV")
        end

    else
        error("Unsupported format: $format")
    end
end
