# QuantitativeGenetics.jl

A comprehensive Julia package implementing all methods from Shizhong Xu's textbook **"Quantitative Genetics"** (ISBN: 978-3030839390).

## Overview

QuantitativeGenetics.jl provides production-ready implementations for genetic evaluation, breeding value prediction, and quantitative trait analysis. The package is designed for animal breeders, plant geneticists, and quantitative genetics researchers.

## Features

### Population Genetics
- Allele frequency estimation
- Hardy-Weinberg equilibrium testing
- Genetic drift simulation
- Inbreeding coefficient calculation
- Effective population size estimation
- Selection response prediction

### Genetic Parameter Estimation
- Heritability estimation (parent-offspring, half-sib, full-sib, REML)
- Repeatability analysis
- Genetic correlation estimation
- Variance component partitioning

### Linear Mixed Models
- Henderson's Mixed Model Equations (MME)
- REML variance component estimation
- EM algorithm and AI-REML
- Fisher scoring
- Model selection (AIC, BIC, LRT)

### BLUP (Best Linear Unbiased Prediction)
- Numerator relationship matrix (A matrix)
- A-inverse construction using Henderson's rules
- Animal model
- Sire model
- Maternal effects model
- Repeatability model
- Multivariate model
- Random regression model

### Genomic Selection
- Genomic relationship matrix (G matrix)
- VanRaden and Yang methods
- GBLUP
- Single-step GBLUP (ssGBLUP)
- SNP-BLUP
- Cross-validation methods
- Prediction accuracy measures

### QTL Mapping and GWAS
- Single-marker analysis
- Interval mapping (IM)
- Composite interval mapping (CIM)
- Genome-wide association studies (GWAS)
- Multiple testing correction (Bonferroni, FDR)
- Fine mapping (SuSiE, ABF)

### Bayesian Methods
- Gibbs sampling for mixed models
- BayesA, BayesB, BayesCπ, BayesR
- Bayesian LASSO
- MCMC diagnostics
- Posterior inference

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/your-repo/QuantitativeGenetics.jl")
```

Or in development mode:

```julia
] dev /path/to/QuantitativeGenetics
```

## Quick Start

### Basic Usage

```julia
using QuantitativeGenetics

# 1. Load data
pedigree = DataFrame(id=1:100, sire=[0; rand(1:50, 99)], dam=[0; rand(1:50, 99)])
y = randn(100)  # Phenotypes

# 2. Build relationship matrix
A = numerator_relationship_matrix(pedigree)

# 3. Fit animal model
X = ones(100, 1)  # Fixed effects
model = fit_animal_model(y, X, pedigree)

# 4. Get breeding values
ebv = model.u
reliability = model.reliability
```

### Genomic Prediction

```julia
# Load genotype data (individuals × markers)
genotypes = rand(0:2, 100, 10000)

# Build genomic relationship matrix
G = genomic_relationship_matrix(genotypes)

# Fit GBLUP
result = fit_gblup(y, X, G)
gebv = result.gebv

# Cross-validation
cv_result = k_fold_cv(y, X, G, k=5)
accuracy = cv_result.mean_correlation
```

### GWAS Analysis

```julia
# Run GWAS
gwas_result = gwas(y, genotypes, model=:linear, correction=:kinship, kinship=G)

# Multiple testing correction
sig_markers = benjamini_hochberg(gwas_result.p_values, alpha=0.05)

# Get significant SNPs
significant = gwas_result.p_values .< 5e-8
```

### Bayesian Genomic Selection

```julia
# Scale genotypes
Z = scale_genotypes(genotypes, method=:standardize)

# Fit BayesCπ
result = bayes_cpi(y, X, Z, n_iter=50000, burnin=10000)

# Get marker effects
effects = result.marker_effects
gebv = result.gebv
```

## Module Organization

```
QuantitativeGenetics/
├── src/
│   ├── population/         # Population genetics
│   │   ├── allele_frequencies.jl
│   │   ├── hardy_weinberg.jl
│   │   ├── genetic_drift.jl
│   │   ├── inbreeding.jl
│   │   ├── effective_population.jl
│   │   └── selection_response.jl
│   ├── parameters/         # Genetic parameter estimation
│   │   ├── heritability.jl
│   │   ├── repeatability.jl
│   │   ├── genetic_correlation.jl
│   │   ├── variance_components.jl
│   │   └── covariance_functions.jl
│   ├── models/             # Linear mixed models
│   │   ├── mixed_model_equations.jl
│   │   ├── variance_estimation.jl
│   │   ├── reml.jl
│   │   ├── em_algorithm.jl
│   │   └── model_selection.jl
│   ├── blup/               # BLUP methods
│   │   ├── relationship_matrix.jl
│   │   ├── animal_model.jl
│   │   ├── sire_model.jl
│   │   ├── maternal_effects.jl
│   │   ├── repeatability_model.jl
│   │   ├── multivariate_model.jl
│   │   └── random_regression.jl
│   ├── genomic/            # Genomic selection
│   │   ├── marker_effects.jl
│   │   ├── genomic_relationship.jl
│   │   ├── gblup.jl
│   │   ├── ssgblup.jl
│   │   ├── cross_validation.jl
│   │   └── accuracy.jl
│   ├── qtl/                # QTL mapping and GWAS
│   │   ├── linkage_analysis.jl
│   │   ├── interval_mapping.jl
│   │   ├── composite_interval_mapping.jl
│   │   ├── gwas.jl
│   │   ├── multiple_testing.jl
│   │   └── fine_mapping.jl
│   ├── bayesian/           # Bayesian methods
│   │   ├── gibbs_sampler.jl
│   │   ├── bayes_alphabet.jl
│   │   ├── bayesian_lasso.jl
│   │   ├── mcmc_diagnostics.jl
│   │   └── posterior_inference.jl
│   └── utils/              # Utility functions
│       ├── data_handling.jl
│       ├── matrix_operations.jl
│       ├── numerical_methods.jl
│       ├── io_functions.jl
│       └── validation.jl
├── test/
│   └── runtests.jl
├── docs/
│   └── ...
├── examples/
│   └── ...
├── Project.toml
└── README.md
```

## Mathematical Background

### Animal Model

The basic animal model is:

```
y = Xβ + Zu + e
```

where:
- `y` = vector of phenotypic observations
- `X` = design matrix for fixed effects
- `β` = vector of fixed effects
- `Z` = incidence matrix for random effects
- `u` = vector of breeding values, `u ~ N(0, Aσ²_a)`
- `e` = vector of residuals, `e ~ N(0, Iσ²_e)`
- `A` = numerator relationship matrix

### Henderson's Mixed Model Equations

```
[X'X    X'Z  ] [β̂]   [X'y]
[Z'X  Z'Z+λA⁻¹] [û] = [Z'y]
```

where `λ = σ²_e / σ²_a`

### Genomic Relationship Matrix

VanRaden (2008) method:

```
G = ZZ' / 2Σpᵢ(1-pᵢ)
```

where `Z` is centered genotype matrix and `pᵢ` is allele frequency.

### Theoretical Prediction Accuracy

Daetwyler formula:

```
r = √(nh² / (nh² + Mₑ))
```

where `n` is reference population size, `h²` is heritability, and `Mₑ` is effective number of segments.

## Dependencies

- Julia ≥ 1.9
- Distributions.jl
- DataFrames.jl
- CSV.jl
- LinearAlgebra (stdlib)
- Statistics (stdlib)
- Optim.jl
- StatsBase.jl

## Performance

The package is optimized for:
- Efficient matrix operations using BLAS/LAPACK
- Sparse matrix support for large pedigrees
- Iterative solvers for large systems
- Parallel computing support (where applicable)

## References

**Primary Reference:**
- Xu, S. (2022). *Quantitative Genetics*. Springer. ISBN: 978-3030839390

**Additional References:**
- Henderson, C. R. (1984). *Applications of Linear Models in Animal Breeding*
- Lynch, M. & Walsh, B. (1998). *Genetics and Analysis of Quantitative Traits*
- Mrode, R. A. (2014). *Linear Models for the Prediction of Animal Breeding Values*
- VanRaden, P. M. (2008). Efficient methods to compute genomic predictions
- Meuwissen, T. H. E., et al. (2001). Prediction of total genetic value using genome-wide dense marker maps

## License

MIT License

## Contributing

Contributions are welcome! Please read our contributing guidelines before submitting pull requests.
