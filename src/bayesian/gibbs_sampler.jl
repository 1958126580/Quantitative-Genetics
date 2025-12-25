# ============================================================================
# Gibbs Sampler for Mixed Models
# From Xu (2022) Quantitative Genetics, Chapter 16
#
# Gibbs sampling is a Markov chain Monte Carlo (MCMC) method for obtaining
# samples from joint posterior distributions by iteratively sampling from
# conditional distributions.
# ============================================================================

"""
    GibbsResult

Structure for Gibbs sampling results.
"""
struct GibbsResult
    β_samples::Matrix{Float64}        # Fixed effects samples
    u_samples::Matrix{Float64}        # Random effects samples
    σ²_a_samples::Vector{Float64}     # Genetic variance samples
    σ²_e_samples::Vector{Float64}     # Residual variance samples
    β_mean::Vector{Float64}
    u_mean::Vector{Float64}
    σ²_a_mean::Float64
    σ²_e_mean::Float64
    h²_mean::Float64
    h²_samples::Vector{Float64}
    acceptance_rate::Float64
    n_iter::Int
    burnin::Int
    thin::Int
end

"""
    gibbs_animal_model(y::AbstractVector{<:Real},
                      X::AbstractMatrix{<:Real},
                      Z::AbstractMatrix{<:Real},
                      A::AbstractMatrix{<:Real};
                      n_iter::Int=10000,
                      burnin::Int=2000,
                      thin::Int=10,
                      σ²_a_prior::Tuple{Real,Real}=(0.001, 0.001),
                      σ²_e_prior::Tuple{Real,Real}=(0.001, 0.001)) -> GibbsResult

Gibbs sampler for animal model BLUP.

# Arguments
- `y`: Response vector
- `X`: Fixed effects design matrix
- `Z`: Random effects design matrix
- `A`: Numerator relationship matrix
- `n_iter`: Number of MCMC iterations
- `burnin`: Number of burn-in iterations to discard
- `thin`: Thinning interval
- `σ²_a_prior`: Inverse gamma prior (shape, rate) for σ²_a
- `σ²_e_prior`: Inverse gamma prior (shape, rate) for σ²_e

# Returns
GibbsResult with posterior samples

# Mathematical Background
The Gibbs sampler iteratively samples from conditional distributions:

1. β|y,u,σ²_e ~ N((X'X)⁻¹X'(y-Zu), σ²_e(X'X)⁻¹)
2. u|y,β,σ²_a,σ²_e ~ N(C⁻¹Z'(y-Xβ)/σ²_e, C⁻¹)
   where C = Z'Z/σ²_e + A⁻¹/σ²_a
3. σ²_a|u ~ InvGamma(ν_a/2 + q/2, S_a/2 + u'A⁻¹u/2)
4. σ²_e|y,β,u ~ InvGamma(ν_e/2 + n/2, S_e/2 + e'e/2)

# Reference
Xu (2022), Section 16.2: Gibbs Sampling for Mixed Models
Sorensen & Gianola (2002)

# Examples
```julia
result = gibbs_animal_model(y, X, Z, A, n_iter=50000, burnin=5000)
h²_estimate = result.h²_mean
```
"""
function gibbs_animal_model(y::AbstractVector{<:Real},
                            X::AbstractMatrix{<:Real},
                            Z::AbstractMatrix{<:Real},
                            A::AbstractMatrix{<:Real};
                            n_iter::Int=10000,
                            burnin::Int=2000,
                            thin::Int=10,
                            σ²_a_prior::Tuple{Real,Real}=(0.001, 0.001),
                            σ²_e_prior::Tuple{Real,Real}=(0.001, 0.001))
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    y_f = Float64.(y)

    # Pre-compute matrices
    XtX = X' * X
    XtZ = X' * Z
    ZtZ = Z' * Z
    Xty = X' * y_f
    Zty = Z' * y_f
    A_inv = inv(A)

    # Initialize parameters
    σ²_a = var(y_f) * 0.4
    σ²_e = var(y_f) * 0.6
    β = XtX \ Xty
    u = zeros(q)

    # Prior parameters
    ν_a, S_a = σ²_a_prior
    ν_e, S_e = σ²_e_prior

    # Storage for samples
    n_samples = (n_iter - burnin) ÷ thin
    β_samples = zeros(n_samples, p)
    u_samples = zeros(n_samples, q)
    σ²_a_samples = zeros(n_samples)
    σ²_e_samples = zeros(n_samples)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample β
        residual_u = y_f - Z * u
        β_var = σ²_e * inv(XtX)
        β_mean = XtX \ (X' * residual_u)
        β = rand(MvNormal(β_mean, Symmetric(β_var)))

        # Sample u
        residual_β = y_f - X * β
        C = ZtZ / σ²_e + A_inv / σ²_a
        C_inv = inv(C)
        u_mean = C_inv * (Z' * residual_β) / σ²_e
        u = rand(MvNormal(u_mean, Symmetric(C_inv)))

        # Sample σ²_a
        shape_a = (ν_a + q) / 2
        rate_a = (S_a + (u' * A_inv * u)[1]) / 2
        σ²_a = rand(InverseGamma(shape_a, rate_a))

        # Sample σ²_e
        residuals = y_f - X * β - Z * u
        shape_e = (ν_e + n) / 2
        rate_e = (S_e + sum(residuals.^2)) / 2
        σ²_e = rand(InverseGamma(shape_e, rate_e))

        # Store samples after burnin with thinning
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            β_samples[sample_idx, :] = β
            u_samples[sample_idx, :] = u
            σ²_a_samples[sample_idx] = σ²_a
            σ²_e_samples[sample_idx] = σ²_e
        end
    end

    # Calculate posterior means
    β_mean = vec(mean(β_samples, dims=1))
    u_mean = vec(mean(u_samples, dims=1))
    σ²_a_mean = mean(σ²_a_samples)
    σ²_e_mean = mean(σ²_e_samples)

    # Heritability samples and mean
    h²_samples = σ²_a_samples ./ (σ²_a_samples .+ σ²_e_samples)
    h²_mean = mean(h²_samples)

    return GibbsResult(
        β_samples, u_samples, σ²_a_samples, σ²_e_samples,
        β_mean, u_mean, σ²_a_mean, σ²_e_mean, h²_mean, h²_samples,
        1.0,  # Acceptance rate (Gibbs always accepts)
        n_iter, burnin, thin
    )
end

"""
    gibbs_multivariate(y::AbstractMatrix{<:Real},
                       X::AbstractMatrix{<:Real},
                       Z::AbstractMatrix{<:Real},
                       A::AbstractMatrix{<:Real};
                       n_iter::Int=10000,
                       burnin::Int=2000,
                       thin::Int=10) -> NamedTuple

Gibbs sampler for multivariate animal model.

# Arguments
- `y`: Response matrix (n × t traits)
- `X`, `Z`, `A`: Design matrices
- `n_iter`, `burnin`, `thin`: MCMC parameters

# Returns
Named tuple with posterior samples of G (genetic covariance) and R (residual covariance)

# Mathematical Background
For multiple traits:
    y = Xβ + Zu + e
    vec(u) ~ N(0, G ⊗ A)
    vec(e) ~ N(0, R ⊗ I)

Gibbs samples G and R from inverse Wishart distributions.

# Reference
Xu (2022), Section 16.3
"""
function gibbs_multivariate(y::AbstractMatrix{<:Real},
                            X::AbstractMatrix{<:Real},
                            Z::AbstractMatrix{<:Real},
                            A::AbstractMatrix{<:Real};
                            n_iter::Int=10000,
                            burnin::Int=2000,
                            thin::Int=10)
    n, t = size(y)
    p = size(X, 2)
    q = size(Z, 2)

    y_f = Float64.(y)

    # Pre-compute
    A_inv = inv(A)

    # Initialize
    G = Diagonal(var.(eachcol(y_f))) * 0.4
    R = Diagonal(var.(eachcol(y_f))) * 0.6
    B = zeros(p, t)
    U = zeros(q, t)

    # Prior degrees of freedom
    df_G = t + 2
    df_R = t + 2
    S_G = Matrix{Float64}(I, t, t) * 0.01
    S_R = Matrix{Float64}(I, t, t) * 0.01

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    G_samples = [zeros(t, t) for _ in 1:n_samples]
    R_samples = [zeros(t, t) for _ in 1:n_samples]

    sample_idx = 0

    for iter in 1:n_iter
        R_inv = inv(R)
        G_inv = inv(G)

        # Sample B (fixed effects for each trait)
        for trait in 1:t
            residual = y_f[:, trait] - Z * U[:, trait]
            XtX_Rinv = X' * X / R[trait, trait]
            B[:, trait] = rand(MvNormal(XtX_Rinv \ (X' * residual / R[trait, trait]),
                                        Symmetric(inv(XtX_Rinv))))
        end

        # Sample U (random effects)
        for trait in 1:t
            residual = y_f[:, trait] - X * B[:, trait]
            C = Z' * Z / R[trait, trait] + A_inv / G[trait, trait]
            C_inv = inv(C)
            u_mean = C_inv * (Z' * residual) / R[trait, trait]
            U[:, trait] = rand(MvNormal(u_mean, Symmetric(C_inv)))
        end

        # Sample G (genetic covariance matrix)
        S_u = U' * A_inv * U
        G = rand(InverseWishart(df_G + q, S_G + S_u))

        # Sample R (residual covariance matrix)
        E = y_f - X * B - Z * U
        S_e = E' * E
        R = rand(InverseWishart(df_R + n, S_R + S_e))

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            G_samples[sample_idx] = copy(G)
            R_samples[sample_idx] = copy(R)
        end
    end

    # Posterior means
    G_mean = mean(G_samples)
    R_mean = mean(R_samples)

    # Heritabilities for each trait
    h² = [G_mean[i, i] / (G_mean[i, i] + R_mean[i, i]) for i in 1:t]

    # Genetic correlations
    r_g = zeros(t, t)
    for i in 1:t
        for j in 1:t
            r_g[i, j] = G_mean[i, j] / sqrt(G_mean[i, i] * G_mean[j, j])
        end
    end

    return (
        G_samples = G_samples,
        R_samples = R_samples,
        G_mean = G_mean,
        R_mean = R_mean,
        h² = h²,
        genetic_correlations = r_g
    )
end

"""
    gibbs_threshold_model(y::AbstractVector{<:Integer},
                          X::AbstractMatrix{<:Real},
                          Z::AbstractMatrix{<:Real},
                          A::AbstractMatrix{<:Real};
                          n_iter::Int=10000,
                          burnin::Int=2000,
                          thin::Int=10) -> NamedTuple

Gibbs sampler for threshold (probit) model.

# Arguments
- `y`: Binary or categorical response (0/1 or categories)
- `X`, `Z`, `A`: Design matrices
- `n_iter`, `burnin`, `thin`: MCMC parameters

# Returns
Named tuple with liability estimates and variance components

# Mathematical Background
For binary traits, assume an underlying liability l:
    l = Xβ + Zu + e
    y = 1 if l > threshold, 0 otherwise

The liability is sampled using data augmentation from truncated normals.

# Reference
Xu (2022), Section 16.5
Albert & Chib (1993)
"""
function gibbs_threshold_model(y::AbstractVector{<:Integer},
                               X::AbstractMatrix{<:Real},
                               Z::AbstractMatrix{<:Real},
                               A::AbstractMatrix{<:Real};
                               n_iter::Int=10000,
                               burnin::Int=2000,
                               thin::Int=10)
    n = length(y)
    p = size(X, 2)
    q = size(Z, 2)

    # Pre-compute
    A_inv = inv(A)

    # Initialize
    σ²_a = 0.4
    σ²_e = 0.6
    β = zeros(p)
    u = zeros(q)
    liabilities = zeros(n)

    # Initialize liabilities
    for i in 1:n
        liabilities[i] = y[i] == 1 ? 0.5 : -0.5
    end

    # Storage
    n_samples = (n_iter - burnin) ÷ thin
    σ²_a_samples = zeros(n_samples)
    σ²_e_samples = zeros(n_samples)
    liability_samples = zeros(n_samples, n)

    sample_idx = 0

    for iter in 1:n_iter
        # Sample liabilities (data augmentation)
        μ_liability = X * β + Z * u
        for i in 1:n
            if y[i] == 1
                # Sample from truncated normal (0, ∞)
                liabilities[i] = rand(Truncated(Normal(μ_liability[i], sqrt(σ²_e)), 0, Inf))
            else
                # Sample from truncated normal (-∞, 0)
                liabilities[i] = rand(Truncated(Normal(μ_liability[i], sqrt(σ²_e)), -Inf, 0))
            end
        end

        # Sample β
        XtX = X' * X
        residual = liabilities - Z * u
        β_var = σ²_e * inv(XtX)
        β_mean = XtX \ (X' * residual)
        β = rand(MvNormal(β_mean, Symmetric(β_var)))

        # Sample u
        ZtZ = Z' * Z
        residual = liabilities - X * β
        C = ZtZ / σ²_e + A_inv / σ²_a
        C_inv = inv(C)
        u_mean = C_inv * (Z' * residual) / σ²_e
        u = rand(MvNormal(u_mean, Symmetric(C_inv)))

        # Sample σ²_a
        shape_a = (0.001 + q) / 2
        rate_a = (0.001 + (u' * A_inv * u)[1]) / 2
        σ²_a = rand(InverseGamma(shape_a, rate_a))

        # σ²_e is fixed to 1 for identifiability in probit model
        σ²_e = 1.0

        # Store samples
        if iter > burnin && (iter - burnin) % thin == 0
            sample_idx += 1
            σ²_a_samples[sample_idx] = σ²_a
            σ²_e_samples[sample_idx] = σ²_e
            liability_samples[sample_idx, :] = liabilities
        end
    end

    # Heritability on liability scale
    h²_samples = σ²_a_samples ./ (σ²_a_samples .+ σ²_e_samples)

    return (
        σ²_a_samples = σ²_a_samples,
        σ²_e_samples = σ²_e_samples,
        liability_samples = liability_samples,
        h²_liability = mean(h²_samples),
        h²_samples = h²_samples
    )
end

"""
    slice_sampler(log_posterior::Function,
                  x_init::Real;
                  width::Real=1.0,
                  n_iter::Int=1000) -> Vector{Float64}

Univariate slice sampler.

# Arguments
- `log_posterior`: Function computing log posterior
- `x_init`: Initial value
- `width`: Initial bracket width
- `n_iter`: Number of samples

# Returns
Vector of samples

# Mathematical Background
Slice sampling:
1. Sample y ~ Uniform(0, f(x))
2. Find bracket where f(x) > y
3. Sample new x uniformly from bracket

# Reference
Neal (2003)
"""
function slice_sampler(log_posterior::Function,
                       x_init::Real;
                       width::Real=1.0,
                       n_iter::Int=1000)
    samples = zeros(n_iter)
    x = x_init

    for iter in 1:n_iter
        # Log slice level
        log_y = log_posterior(x) + log(rand())

        # Stepping out
        L = x - width * rand()
        R = L + width

        while log_posterior(L) > log_y
            L -= width
        end
        while log_posterior(R) > log_y
            R += width
        end

        # Shrinkage
        while true
            x_new = L + (R - L) * rand()

            if log_posterior(x_new) > log_y
                x = x_new
                break
            else
                if x_new < x
                    L = x_new
                else
                    R = x_new
                end
            end
        end

        samples[iter] = x
    end

    return samples
end

"""
    adaptive_metropolis(log_posterior::Function,
                       x_init::AbstractVector{<:Real};
                       n_iter::Int=10000,
                       adapt_interval::Int=100,
                       target_accept::Real=0.234) -> NamedTuple

Adaptive Metropolis algorithm.

# Arguments
- `log_posterior`: Function computing log posterior
- `x_init`: Initial parameter vector
- `n_iter`: Number of iterations
- `adapt_interval`: Interval for adapting proposal
- `target_accept`: Target acceptance rate

# Returns
Named tuple with samples and acceptance rate

# Reference
Haario et al. (2001)
"""
function adaptive_metropolis(log_posterior::Function,
                             x_init::AbstractVector{<:Real};
                             n_iter::Int=10000,
                             adapt_interval::Int=100,
                             target_accept::Real=0.234)
    d = length(x_init)
    samples = zeros(n_iter, d)
    x = copy(Float64.(x_init))
    log_p = log_posterior(x)

    # Initialize proposal covariance
    Σ = Matrix{Float64}(I, d, d) * 0.1
    scale = 2.38^2 / d

    accepts = 0
    total = 0

    for iter in 1:n_iter
        # Propose
        x_prop = rand(MvNormal(x, scale * Σ))
        log_p_prop = log_posterior(x_prop)

        # Accept/reject
        total += 1
        if log(rand()) < log_p_prop - log_p
            x = x_prop
            log_p = log_p_prop
            accepts += 1
        end

        samples[iter, :] = x

        # Adapt proposal
        if iter % adapt_interval == 0 && iter > 100
            current_rate = accepts / total
            accepts = 0
            total = 0

            # Update scale
            if current_rate > target_accept
                scale *= 1.1
            else
                scale *= 0.9
            end

            # Update covariance from samples
            if iter > 2 * adapt_interval
                Σ = cov(samples[1:iter, :]) + 1e-6 * I(d)
            end
        end
    end

    return (
        samples = samples,
        acceptance_rate = accepts / total,
        final_scale = scale
    )
end
