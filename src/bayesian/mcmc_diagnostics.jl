# ============================================================================
# MCMC Diagnostics
# From Xu (2022) Quantitative Genetics, Chapter 16
#
# Proper MCMC diagnostics are essential to ensure that chains have converged
# and samples are representative of the posterior distribution.
# ============================================================================

"""
    MCMCDiagnostics

Structure for MCMC diagnostic results.
"""
struct MCMCDiagnostics
    parameter_names::Vector{String}
    mean::Vector{Float64}
    std::Vector{Float64}
    ess::Vector{Float64}          # Effective sample size
    rhat::Vector{Float64}         # Gelman-Rubin statistic
    geweke_z::Vector{Float64}     # Geweke z-score
    heidel_passed::Vector{Bool}   # Heidelberger-Welch stationarity
    mcse::Vector{Float64}         # Monte Carlo standard error
end

"""
    effective_sample_size(samples::AbstractVector{<:Real}) -> Float64

Calculate effective sample size accounting for autocorrelation.

# Arguments
- `samples`: MCMC samples for a single parameter

# Returns
Effective sample size

# Mathematical Background
ESS accounts for autocorrelation in MCMC samples:
    ESS = N / (1 + 2×Σₖ ρₖ)

where ρₖ is the autocorrelation at lag k.

# Reference
Xu (2022), Section 16.6
Geyer (1992)
"""
function effective_sample_size(samples::AbstractVector{<:Real})
    n = length(samples)

    if n < 10
        return Float64(n)
    end

    # Calculate autocorrelation
    samples_centered = samples .- mean(samples)
    var_samples = var(samples)

    if var_samples < 1e-10
        return Float64(n)
    end

    # Sum of autocorrelations
    sum_rho = 0.0
    max_lag = min(n ÷ 2, 1000)

    for k in 1:max_lag
        rho_k = mean(samples_centered[1:(n-k)] .* samples_centered[(k+1):n]) / var_samples

        if rho_k < 0.05
            break
        end

        sum_rho += rho_k
    end

    ess = n / (1 + 2 * sum_rho)
    return max(1.0, ess)
end

"""
    effective_sample_size_matrix(samples::AbstractMatrix{<:Real}) -> Vector{Float64}

Calculate ESS for each column of a samples matrix.

# Arguments
- `samples`: Matrix of MCMC samples (iterations × parameters)

# Returns
Vector of ESS values
"""
function effective_sample_size_matrix(samples::AbstractMatrix{<:Real})
    n_params = size(samples, 2)
    ess = zeros(n_params)

    for j in 1:n_params
        ess[j] = effective_sample_size(samples[:, j])
    end

    return ess
end

"""
    gelman_rubin(chains::Vector{<:AbstractMatrix{<:Real}};
                 multivariate::Bool=false) -> Union{Vector{Float64}, Float64}

Calculate Gelman-Rubin convergence diagnostic (R-hat).

# Arguments
- `chains`: Vector of MCMC chains (each chain is iterations × parameters)
- `multivariate`: If true, compute multivariate R-hat

# Returns
R-hat values (should be close to 1.0)

# Mathematical Background
R-hat compares within-chain and between-chain variance:
    R̂ = √((n-1)/n + B/(n×W))

where B is between-chain variance and W is within-chain variance.

Values close to 1 indicate convergence.

# Reference
Gelman & Rubin (1992)
"""
function gelman_rubin(chains::Vector{<:AbstractMatrix{<:Real}};
                      multivariate::Bool=false)
    n_chains = length(chains)

    if n_chains < 2
        @warn "Gelman-Rubin requires at least 2 chains"
        return fill(NaN, size(chains[1], 2))
    end

    n_iter = size(chains[1], 1)
    n_params = size(chains[1], 2)

    if !multivariate
        # Univariate R-hat for each parameter
        rhat = zeros(n_params)

        for j in 1:n_params
            chain_means = [mean(chains[m][:, j]) for m in 1:n_chains]
            overall_mean = mean(chain_means)

            # Between-chain variance
            B = n_iter * var(chain_means)

            # Within-chain variance
            W = mean([var(chains[m][:, j]) for m in 1:n_chains])

            # Pooled variance estimate
            var_plus = ((n_iter - 1) * W + B) / n_iter

            # R-hat
            rhat[j] = sqrt(var_plus / W)
        end

        return rhat
    else
        # Multivariate R-hat (simplified)
        all_samples = vcat(chains...)
        overall_cov = cov(all_samples)

        within_cov = mean([cov(c) for c in chains])

        # Generalized R-hat using eigenvalues
        try
            eigenvalues = eigvals(overall_cov, within_cov)
            return sqrt(maximum(real.(eigenvalues)))
        catch
            return NaN
        end
    end
end

"""
    geweke_diagnostic(samples::AbstractVector{<:Real};
                     frac_start::Real=0.1,
                     frac_end::Real=0.5) -> Float64

Geweke convergence diagnostic.

# Arguments
- `samples`: MCMC samples
- `frac_start`: Fraction of samples for first window
- `frac_end`: Fraction of samples for second window

# Returns
Z-score (|z| > 2 suggests non-convergence)

# Mathematical Background
Geweke's test compares means of early and late samples:
    z = (θ̄_A - θ̄_B) / √(SE²_A + SE²_B)

Under convergence, z ~ N(0,1).

# Reference
Geweke (1992)
"""
function geweke_diagnostic(samples::AbstractVector{<:Real};
                           frac_start::Real=0.1,
                           frac_end::Real=0.5)
    n = length(samples)

    n_start = floor(Int, n * frac_start)
    n_end = floor(Int, n * frac_end)

    start_samples = samples[1:n_start]
    end_samples = samples[(n - n_end + 1):n]

    mean_start = mean(start_samples)
    mean_end = mean(end_samples)

    # Spectral density at frequency 0 (approximate with variance)
    var_start = var(start_samples) / n_start
    var_end = var(end_samples) / n_end

    if var_start + var_end < 1e-10
        return 0.0
    end

    z = (mean_start - mean_end) / sqrt(var_start + var_end)
    return z
end

"""
    heidelberger_welch(samples::AbstractVector{<:Real};
                      alpha::Real=0.05) -> NamedTuple

Heidelberger-Welch stationarity and halfwidth tests.

# Arguments
- `samples`: MCMC samples
- `alpha`: Significance level

# Returns
Named tuple with stationarity and halfwidth test results

# Mathematical Background
1. Stationarity test: Cramer-von Mises test on cumulative sums
2. Halfwidth test: Check if CI halfwidth < ε × |mean|

# Reference
Heidelberger & Welch (1983)
"""
function heidelberger_welch(samples::AbstractVector{<:Real};
                            alpha::Real=0.05,
                            eps::Real=0.1)
    n = length(samples)
    sample_mean = mean(samples)

    # Stationarity test using Cramer-von Mises
    # Compute cumulative sum
    cumsum_samples = cumsum(samples .- sample_mean)
    cumsum_sq = sum((cumsum_samples ./ sqrt(n * var(samples))).^2) / n

    # Critical value (approximate)
    crit_value = 0.347  # For alpha = 0.05

    passed_stationarity = cumsum_sq < crit_value

    # Halfwidth test
    se = sqrt(var(samples) / effective_sample_size(samples))
    halfwidth = quantile(Normal(), 1 - alpha/2) * se

    passed_halfwidth = halfwidth < eps * abs(sample_mean)

    return (
        passed_stationarity = passed_stationarity,
        passed_halfwidth = passed_halfwidth,
        cramer_von_mises = cumsum_sq,
        halfwidth = halfwidth,
        mean = sample_mean
    )
end

"""
    autocorrelation(samples::AbstractVector{<:Real};
                   max_lag::Int=50) -> Vector{Float64}

Calculate autocorrelation function.

# Arguments
- `samples`: MCMC samples
- `max_lag`: Maximum lag to compute

# Returns
Vector of autocorrelations at each lag
"""
function autocorrelation(samples::AbstractVector{<:Real};
                         max_lag::Int=50)
    n = length(samples)
    max_lag = min(max_lag, n - 1)

    samples_centered = samples .- mean(samples)
    var_samples = var(samples)

    if var_samples < 1e-10
        return zeros(max_lag)
    end

    acf = zeros(max_lag)
    for k in 1:max_lag
        acf[k] = mean(samples_centered[1:(n-k)] .* samples_centered[(k+1):n]) / var_samples
    end

    return acf
end

"""
    trace_plot_data(samples::AbstractVector{<:Real}) -> DataFrame

Prepare data for trace plot.

# Arguments
- `samples`: MCMC samples

# Returns
DataFrame with iteration and value columns
"""
function trace_plot_data(samples::AbstractVector{<:Real})
    return DataFrame(
        iteration = 1:length(samples),
        value = samples
    )
end

"""
    density_plot_data(samples::AbstractVector{<:Real};
                     n_points::Int=100) -> DataFrame

Prepare data for density plot using kernel density estimation.

# Arguments
- `samples`: MCMC samples
- `n_points`: Number of grid points

# Returns
DataFrame with x and density columns
"""
function density_plot_data(samples::AbstractVector{<:Real};
                           n_points::Int=100)
    samples_f = Float64.(samples)
    x_min = minimum(samples_f)
    x_max = maximum(samples_f)

    # Add padding
    range_samples = x_max - x_min
    x_min -= 0.1 * range_samples
    x_max += 0.1 * range_samples

    x_grid = range(x_min, x_max, length=n_points)

    # Kernel density estimation (Gaussian kernel)
    h = 1.06 * std(samples_f) * length(samples_f)^(-0.2)  # Silverman's rule

    density = zeros(n_points)
    for (i, x) in enumerate(x_grid)
        density[i] = mean(exp.(-0.5 * ((samples_f .- x) ./ h).^2)) / (h * sqrt(2π))
    end

    return DataFrame(
        x = collect(x_grid),
        density = density
    )
end

"""
    mcmc_summary(samples::AbstractMatrix{<:Real};
                names::Vector{String}=String[],
                quantiles::Vector{Float64}=[0.025, 0.5, 0.975]) -> DataFrame

Summarize MCMC samples.

# Arguments
- `samples`: Matrix of samples (iterations × parameters)
- `names`: Parameter names
- `quantiles`: Quantiles to compute

# Returns
DataFrame with posterior summaries
"""
function mcmc_summary(samples::AbstractMatrix{<:Real};
                      names::Vector{String}=String[],
                      quantiles::Vector{Float64}=[0.025, 0.5, 0.975])
    n_iter, n_params = size(samples)

    if length(names) != n_params
        names = ["param_$i" for i in 1:n_params]
    end

    results = DataFrame(
        parameter = names,
        mean = [mean(samples[:, j]) for j in 1:n_params],
        std = [std(samples[:, j]) for j in 1:n_params],
        ess = effective_sample_size_matrix(samples),
        mcse = [std(samples[:, j]) / sqrt(effective_sample_size(samples[:, j]))
                for j in 1:n_params]
    )

    # Add quantiles
    for q in quantiles
        col_name = Symbol("q$(Int(q*100))")
        results[!, col_name] = [quantile(samples[:, j], q) for j in 1:n_params]
    end

    return results
end

"""
    diagnose_chain(samples::AbstractMatrix{<:Real};
                  names::Vector{String}=String[]) -> MCMCDiagnostics

Run comprehensive MCMC diagnostics.

# Arguments
- `samples`: Matrix of samples
- `names`: Parameter names

# Returns
MCMCDiagnostics structure
"""
function diagnose_chain(samples::AbstractMatrix{<:Real};
                        names::Vector{String}=String[])
    n_iter, n_params = size(samples)

    if length(names) != n_params
        names = ["param_$i" for i in 1:n_params]
    end

    means = [mean(samples[:, j]) for j in 1:n_params]
    stds = [std(samples[:, j]) for j in 1:n_params]
    ess = effective_sample_size_matrix(samples)
    mcse = stds ./ sqrt.(ess)

    geweke_z = [geweke_diagnostic(samples[:, j]) for j in 1:n_params]

    heidel_passed = Bool[]
    for j in 1:n_params
        result = heidelberger_welch(samples[:, j])
        push!(heidel_passed, result.passed_stationarity)
    end

    # R-hat requires multiple chains (placeholder)
    rhat = fill(NaN, n_params)

    return MCMCDiagnostics(
        names, means, stds, ess, rhat, geweke_z, heidel_passed, mcse
    )
end

"""
    split_chain(samples::AbstractVector{<:Real}) -> Tuple{Vector{Float64}, Vector{Float64}}

Split chain in half for split-R-hat diagnostic.
"""
function split_chain(samples::AbstractVector{<:Real})
    n = length(samples)
    mid = n ÷ 2
    return (samples[1:mid], samples[(mid+1):n])
end

"""
    split_rhat(samples::AbstractVector{<:Real}) -> Float64

Calculate split R-hat using single chain.
"""
function split_rhat(samples::AbstractVector{<:Real})
    chain1, chain2 = split_chain(samples)
    chains = [reshape(chain1, :, 1), reshape(chain2, :, 1)]
    return gelman_rubin(chains)[1]
end

"""
    convergence_summary(diagnostics::MCMCDiagnostics) -> String

Generate text summary of convergence diagnostics.
"""
function convergence_summary(diagnostics::MCMCDiagnostics)
    n_params = length(diagnostics.parameter_names)

    summary = """
    MCMC Convergence Summary
    ========================
    Number of parameters: $n_params

    Effective Sample Size (ESS):
      Minimum: $(minimum(diagnostics.ess))
      Mean: $(mean(diagnostics.ess))
      Parameters with ESS < 100: $(sum(diagnostics.ess .< 100))

    Geweke Diagnostic:
      Parameters with |z| > 2: $(sum(abs.(diagnostics.geweke_z) .> 2))

    Heidelberger-Welch:
      Parameters failing stationarity: $(sum(.!diagnostics.heidel_passed))

    Monte Carlo Standard Error (MCSE):
      Maximum relative MCSE: $(maximum(diagnostics.mcse ./ abs.(diagnostics.mean .+ 1e-10)))
    """

    return summary
end
