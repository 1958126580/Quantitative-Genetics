# ============================================================================
# I/O Functions for Quantitative Genetics
# From Xu (2022) Quantitative Genetics
#
# Input/output utilities for reading and writing genetics data,
# results export, and report generation.
# ============================================================================

"""
    read_pedigree(filepath::String;
                 separator::Char=',',
                 header::Bool=true) -> DataFrame

Read pedigree file with flexible format handling.

# Arguments
- `filepath`: Path to pedigree file
- `separator`: Field separator
- `header`: Whether file has header row

# Returns
DataFrame with standardized pedigree columns

# Expected columns (in order if no header):
1. Animal ID
2. Sire ID (0 = unknown)
3. Dam ID (0 = unknown)
4. Optional: Sex, Generation, etc.
"""
function read_pedigree(filepath::String;
                       separator::Char=',',
                       header::Bool=true)
    if header
        df = CSV.read(filepath, DataFrame, delim=separator)
    else
        df = CSV.read(filepath, DataFrame, delim=separator, header=false)
        # Assign default column names
        ncols = ncol(df)
        if ncols >= 3
            rename!(df, 1 => :id, 2 => :sire, 3 => :dam)
        end
    end

    return df
end

"""
    read_genotypes(filepath::String;
                  format::Symbol=:matrix,
                  separator::Char=' ') -> Matrix{Int}

Read genotype data from various formats.

# Arguments
- `filepath`: Path to genotype file
- `format`: File format (:matrix, :plink_raw, :ped)
- `separator`: Field separator

# Returns
Matrix of genotypes (individuals × markers)
"""
function read_genotypes(filepath::String;
                        format::Symbol=:matrix,
                        separator::Char=' ')
    if format == :matrix
        df = CSV.read(filepath, DataFrame, delim=separator, header=false)
        return Matrix{Int}(df)

    elseif format == :plink_raw
        df = CSV.read(filepath, DataFrame)
        # Skip first 6 columns
        return Matrix{Int}(coalesce.(df[:, 7:end], -1))

    else
        error("Unsupported format: $format")
    end
end

"""
    read_phenotypes(filepath::String;
                   separator::Char=',',
                   missing_values::Vector{String}=["NA", ".", "-999"]) -> DataFrame

Read phenotype data.

# Arguments
- `filepath`: Path to phenotype file
- `separator`: Field separator
- `missing_values`: Strings representing missing values

# Returns
DataFrame with phenotype data
"""
function read_phenotypes(filepath::String;
                         separator::Char=',',
                         missing_values::Vector{String}=["NA", ".", "-999"])
    return CSV.read(filepath, DataFrame, delim=separator,
                    missingstring=missing_values)
end

"""
    write_breeding_values(filepath::String,
                         ids::AbstractVector,
                         ebv::AbstractVector{<:Real};
                         reliability::AbstractVector{<:Real}=Float64[],
                         se::AbstractVector{<:Real}=Float64[])

Write breeding values to file.

# Arguments
- `filepath`: Output file path
- `ids`: Animal IDs
- `ebv`: Estimated breeding values
- `reliability`: Optional reliability estimates
- `se`: Optional standard errors
"""
function write_breeding_values(filepath::String,
                               ids::AbstractVector,
                               ebv::AbstractVector{<:Real};
                               reliability::AbstractVector{<:Real}=Float64[],
                               se::AbstractVector{<:Real}=Float64[])
    df = DataFrame(id = ids, EBV = ebv)

    if !isempty(reliability)
        df.reliability = reliability
    end

    if !isempty(se)
        df.SE = se
    end

    # Add rank
    df.rank = sortperm(sortperm(ebv, rev=true))

    CSV.write(filepath, df)
    @info "Breeding values written to $filepath"
end

"""
    write_variance_components(filepath::String, results::NamedTuple)

Write variance component estimates to file.

# Arguments
- `filepath`: Output file path
- `results`: Named tuple with variance components
"""
function write_variance_components(filepath::String, results::NamedTuple)
    # Extract variance components
    output = DataFrame(
        Component = String[],
        Estimate = Float64[],
        SE = Float64[],
        Ratio = Float64[]
    )

    total_var = 0.0

    for (key, value) in pairs(results)
        if occursin("σ²", string(key)) || occursin("var", lowercase(string(key)))
            if value isa Real
                total_var += value
            end
        end
    end

    for (key, value) in pairs(results)
        if value isa Real
            se = haskey(results, Symbol("se_" * string(key))) ?
                 results[Symbol("se_" * string(key))] : NaN
            ratio = total_var > 0 ? value / total_var : NaN

            push!(output, (string(key), value, se, ratio))
        end
    end

    CSV.write(filepath, output)
    @info "Variance components written to $filepath"
end

"""
    write_gwas_results(filepath::String, results::GWASResult,
                       chromosomes::AbstractVector{<:Integer}=Int[],
                       positions::AbstractVector{<:Real}=Float64[];
                       threshold::Real=5e-8)

Write GWAS results to file.

# Arguments
- `filepath`: Output file path
- `results`: GWASResult from GWAS
- `chromosomes`: Chromosome assignments
- `positions`: Base pair positions
- `threshold`: Significance threshold for flagging
"""
function write_gwas_results(filepath::String, results::GWASResult,
                            chromosomes::AbstractVector{<:Integer}=Int[],
                            positions::AbstractVector{<:Real}=Float64[];
                            threshold::Real=5e-8)
    n = length(results.p_values)

    df = DataFrame(
        marker = 1:n,
        effect = results.effects,
        se = results.se,
        t_statistic = results.t_statistics,
        p_value = results.p_values,
        maf = results.maf,
        significant = results.p_values .< threshold
    )

    if !isempty(chromosomes)
        df.chromosome = chromosomes
    end

    if !isempty(positions)
        df.position = positions
    end

    # Add -log10(p)
    df.neglog10p = -log10.(results.p_values)

    CSV.write(filepath, df)
    @info "GWAS results written to $filepath"
    @info "  $(sum(df.significant)) significant markers at threshold $threshold"
end

"""
    write_qtl_results(filepath::String, results::CIMResult)

Write QTL mapping results to file.
"""
function write_qtl_results(filepath::String, results::CIMResult)
    df = DataFrame(
        position = results.positions,
        LOD = results.LOD,
        effect_a = results.effect_a,
        effect_d = results.effect_d
    )

    df.significant = results.LOD .>= results.threshold

    CSV.write(filepath, df)
    @info "QTL results written to $filepath"
end

"""
    write_mcmc_samples(filepath::String, samples::AbstractMatrix{<:Real};
                       param_names::Vector{String}=String[])

Write MCMC samples to file for further analysis.

# Arguments
- `filepath`: Output file path
- `samples`: Matrix of samples (iterations × parameters)
- `param_names`: Parameter names
"""
function write_mcmc_samples(filepath::String, samples::AbstractMatrix{<:Real};
                            param_names::Vector{String}=String[])
    n_iter, n_params = size(samples)

    if isempty(param_names)
        param_names = ["param_$i" for i in 1:n_params]
    end

    df = DataFrame(samples, param_names)
    df.iteration = 1:n_iter

    # Move iteration to first column
    select!(df, :iteration, Not(:iteration))

    CSV.write(filepath, df)
    @info "MCMC samples ($n_iter iterations, $n_params parameters) written to $filepath"
end

"""
    generate_report(filepath::String, model_type::Symbol, results::NamedTuple)

Generate analysis report in text format.

# Arguments
- `filepath`: Output file path
- `model_type`: Type of analysis (:animal_model, :gblup, :gwas, etc.)
- `results`: Analysis results
"""
function generate_report(filepath::String, model_type::Symbol, results::NamedTuple)
    open(filepath, "w") do f
        println(f, "="^70)
        println(f, "Quantitative Genetics Analysis Report")
        println(f, "Generated: $(Dates.now())")
        println(f, "="^70)
        println(f)

        println(f, "Analysis Type: $model_type")
        println(f)

        if model_type == :animal_model
            _report_animal_model(f, results)
        elseif model_type == :gblup
            _report_gblup(f, results)
        elseif model_type == :gwas
            _report_gwas(f, results)
        else
            # Generic report
            _report_generic(f, results)
        end

        println(f)
        println(f, "="^70)
        println(f, "End of Report")
        println(f, "="^70)
    end

    @info "Report generated: $filepath"
end

function _report_animal_model(f::IO, results::NamedTuple)
    println(f, "ANIMAL MODEL RESULTS")
    println(f, "-"^40)
    println(f)

    println(f, "Variance Components:")
    if haskey(results, :σ²_a)
        println(f, "  Additive genetic variance (σ²_a): $(round(results.σ²_a, digits=4))")
    end
    if haskey(results, :σ²_e)
        println(f, "  Residual variance (σ²_e):         $(round(results.σ²_e, digits=4))")
    end
    if haskey(results, :h²)
        println(f, "  Heritability (h²):                $(round(results.h², digits=4))")
    end

    println(f)

    if haskey(results, :converged)
        println(f, "Convergence: $(results.converged ? "Yes" : "No")")
    end
    if haskey(results, :iterations)
        println(f, "Iterations: $(results.iterations)")
    end

    if haskey(results, :u)
        ebv = results.u
        println(f)
        println(f, "Breeding Value Summary:")
        println(f, "  N animals:    $(length(ebv))")
        println(f, "  Mean EBV:     $(round(mean(ebv), digits=4))")
        println(f, "  Std EBV:      $(round(std(ebv), digits=4))")
        println(f, "  Min EBV:      $(round(minimum(ebv), digits=4))")
        println(f, "  Max EBV:      $(round(maximum(ebv), digits=4))")
    end
end

function _report_gblup(f::IO, results::NamedTuple)
    println(f, "GBLUP RESULTS")
    println(f, "-"^40)
    println(f)

    if haskey(results, :σ²_g)
        println(f, "Genomic variance (σ²_g): $(round(results.σ²_g, digits=4))")
    end
    if haskey(results, :σ²_e)
        println(f, "Residual variance (σ²_e): $(round(results.σ²_e, digits=4))")
    end
    if haskey(results, :h²)
        println(f, "Genomic heritability (h²_g): $(round(results.h², digits=4))")
    end

    if haskey(results, :gebv)
        gebv = results.gebv
        println(f)
        println(f, "GEBV Summary:")
        println(f, "  N individuals: $(length(gebv))")
        println(f, "  Mean GEBV:     $(round(mean(gebv), digits=4))")
        println(f, "  Std GEBV:      $(round(std(gebv), digits=4))")
    end
end

function _report_gwas(f::IO, results::NamedTuple)
    println(f, "GWAS RESULTS")
    println(f, "-"^40)
    println(f)

    if haskey(results, :n_markers)
        println(f, "Total markers tested: $(results.n_markers)")
    end

    if haskey(results, :p_values)
        p_vals = results.p_values
        n_sig_5e8 = sum(p_vals .< 5e-8)
        n_sig_1e5 = sum(p_vals .< 1e-5)

        println(f, "Significant markers:")
        println(f, "  At 5e-8: $n_sig_5e8")
        println(f, "  At 1e-5: $n_sig_1e5")
    end

    if haskey(results, :lambda_gc)
        println(f, "Genomic inflation factor (λ): $(round(results.lambda_gc, digits=3))")
    end
end

function _report_generic(f::IO, results::NamedTuple)
    println(f, "ANALYSIS RESULTS")
    println(f, "-"^40)
    println(f)

    for (key, value) in pairs(results)
        if value isa Real
            println(f, "  $key: $(round(value, digits=4))")
        elseif value isa AbstractVector && length(value) <= 10
            println(f, "  $key: $(round.(value, digits=4))")
        elseif value isa AbstractVector
            println(f, "  $key: [$(length(value)) elements]")
        elseif value isa AbstractMatrix
            println(f, "  $key: [$(size(value)) matrix]")
        elseif value isa Bool
            println(f, "  $key: $value")
        end
    end
end

"""
    summary_table(df::DataFrame, group_col::Symbol;
                 value_col::Symbol=:EBV) -> DataFrame

Create summary statistics table grouped by a factor.
"""
function summary_table(df::DataFrame, group_col::Symbol;
                       value_col::Symbol=:EBV)
    groups = unique(df[!, group_col])

    summary = DataFrame(
        group = groups,
        n = [sum(df[!, group_col] .== g) for g in groups],
        mean = [mean(df[df[!, group_col] .== g, value_col]) for g in groups],
        std = [std(df[df[!, group_col] .== g, value_col]) for g in groups],
        min = [minimum(df[df[!, group_col] .== g, value_col]) for g in groups],
        max = [maximum(df[df[!, group_col] .== g, value_col]) for g in groups]
    )

    rename!(summary, :group => group_col)
    return summary
end

"""
    format_number(x::Real; digits::Int=4, scientific::Bool=false) -> String

Format number for display.
"""
function format_number(x::Real; digits::Int=4, scientific::Bool=false)
    if isnan(x)
        return "NA"
    elseif isinf(x)
        return x > 0 ? "Inf" : "-Inf"
    elseif scientific || (abs(x) < 1e-4 && x != 0) || abs(x) > 1e6
        return @sprintf("%.$(digits)e", x)
    else
        return @sprintf("%.$(digits)f", x)
    end
end

"""
    print_progress(iteration::Int, total::Int;
                  prefix::String="Progress",
                  bar_length::Int=40)

Print progress bar for long computations.
"""
function print_progress(iteration::Int, total::Int;
                        prefix::String="Progress",
                        bar_length::Int=40)
    percent = iteration / total
    filled = round(Int, bar_length * percent)
    bar = "█"^filled * "░"^(bar_length - filled)

    print("\r$prefix: |$bar| $(round(Int, percent * 100))% ($iteration/$total)")

    if iteration == total
        println()
    end

    flush(stdout)
end
