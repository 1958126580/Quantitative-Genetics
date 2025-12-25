"""
    QuantitativeGenetics

A comprehensive Julia package implementing all methods from Shizhong Xu's
"Quantitative Genetics" textbook (ISBN: 978-3030839390).

This package provides production-ready implementations for:
- Population genetics fundamentals (allele frequencies, Hardy-Weinberg equilibrium)
- Genetic parameter estimation (heritability, genetic correlations)
- Linear mixed models for genetic evaluation
- Best Linear Unbiased Prediction (BLUP) methods
- Genomic selection (GBLUP, ssGBLUP)
- QTL mapping and marker-assisted selection
- Bayesian methods (BayesA, BayesB, BayesC, Bayesian LASSO)
- Genome-wide association studies (GWAS)

# Quick Start
```julia
using QuantitativeGenetics

# Estimate heritability from parent-offspring regression
h² = heritability_parent_offspring(parent_values, offspring_values)

# Fit animal model BLUP
model = animal_model(y, X, Z, A)
ebv = breeding_values(model)

# Genomic prediction with GBLUP
gmodel = gblup(y, X, G)
gebv = genomic_breeding_values(gmodel)
```

# Module Organization
- `Population`: Hardy-Weinberg, allele frequencies, genetic drift
- `Parameters`: Heritability, repeatability, genetic correlations
- `Models`: Linear mixed models, variance component estimation
- `BLUP`: Animal model, sire model, maternal effects
- `Genomic`: GBLUP, ssGBLUP, genomic relationship matrices
- `QTL`: Interval mapping, composite interval mapping, GWAS
- `Bayesian`: BayesA, BayesB, BayesCπ, Bayesian LASSO

# References
Xu, S. (2022). Quantitative Genetics. Springer.
ISBN-10: 3030839397, ISBN-13: 978-3030839390

# Author
Developed following best practices for scientific computing in genetics.
"""
module QuantitativeGenetics

# Standard library imports
using LinearAlgebra
using SparseArrays
using Statistics
using Random
using Printf
using Dates

# External package imports
using Distributions
using StatsBase
using StatsFuns
using SpecialFunctions
using Optim
using ForwardDiff
using PDMats
using DataFrames
using CSV

# ============================================================================
# POPULATION GENETICS MODULE
# Chapter 1-3: Fundamentals of Population and Quantitative Genetics
# ============================================================================
include("population/allele_frequencies.jl")
include("population/hardy_weinberg.jl")
include("population/genetic_drift.jl")
include("population/inbreeding.jl")
include("population/effective_population.jl")
include("population/selection_response.jl")

# ============================================================================
# GENETIC PARAMETER ESTIMATION MODULE
# Chapter 4-6: Estimation of Genetic Parameters
# ============================================================================
include("parameters/heritability.jl")
include("parameters/repeatability.jl")
include("parameters/genetic_correlation.jl")
include("parameters/variance_components.jl")
include("parameters/covariance_functions.jl")

# ============================================================================
# LINEAR MIXED MODELS MODULE
# Chapter 7-9: Linear Mixed Models for Genetic Evaluation
# ============================================================================
include("models/mixed_model_equations.jl")
include("models/variance_estimation.jl")
include("models/reml.jl")
include("models/em_algorithm.jl")
include("models/model_selection.jl")

# ============================================================================
# BLUP MODULE
# Chapter 10-12: Best Linear Unbiased Prediction
# ============================================================================
include("blup/relationship_matrix.jl")
include("blup/animal_model.jl")
include("blup/sire_model.jl")
include("blup/maternal_effects.jl")
include("blup/repeatability_model.jl")
include("blup/multivariate_model.jl")
include("blup/random_regression.jl")

# ============================================================================
# GENOMIC SELECTION MODULE
# Chapter 13-15: Genomic Selection Methods
# ============================================================================
include("genomic/marker_effects.jl")
include("genomic/genomic_relationship.jl")
include("genomic/gblup.jl")
include("genomic/ssgblup.jl")
include("genomic/cross_validation.jl")
include("genomic/accuracy.jl")

# ============================================================================
# QTL MAPPING AND GWAS MODULE
# Chapter 16-18: QTL Mapping and Association Studies
# ============================================================================
include("qtl/linkage_analysis.jl")
include("qtl/interval_mapping.jl")
include("qtl/composite_interval_mapping.jl")
include("qtl/gwas.jl")
include("qtl/multiple_testing.jl")
include("qtl/fine_mapping.jl")

# ============================================================================
# BAYESIAN METHODS MODULE
# Chapter 19-21: Bayesian Approaches
# ============================================================================
include("bayesian/gibbs_sampler.jl")
include("bayesian/bayes_alphabet.jl")
include("bayesian/bayesian_lasso.jl")
include("bayesian/mcmc_diagnostics.jl")
include("bayesian/posterior_inference.jl")

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================
include("utils/data_handling.jl")
include("utils/matrix_operations.jl")
include("utils/numerical_methods.jl")
include("utils/io_functions.jl")
include("utils/validation.jl")

# ============================================================================
# EXPORTS - Population Genetics
# ============================================================================
export
    # Allele frequencies
    allele_frequency, genotype_frequencies, minor_allele_frequency,
    expected_heterozygosity, observed_heterozygosity,

    # Hardy-Weinberg
    hardy_weinberg_frequencies, hardy_weinberg_test, hw_chi_square,
    hw_exact_test, deviation_from_hw,

    # Genetic drift
    genetic_drift_simulation, variance_allele_frequency,
    drift_effective_size, fixation_probability,

    # Inbreeding
    inbreeding_coefficient, coancestry_coefficient,
    inbreeding_from_pedigree, inbreeding_depression,

    # Effective population size
    effective_population_size, Ne_from_drift, Ne_from_inbreeding,
    Ne_from_LD, harmonic_mean_Ne,

    # Selection response
    selection_differential, selection_intensity,
    selection_response, genetic_gain, breeder_equation

# ============================================================================
# EXPORTS - Genetic Parameter Estimation
# ============================================================================
export
    # Heritability
    heritability, heritability_parent_offspring, heritability_midparent,
    heritability_half_sib, heritability_full_sib, heritability_regression,
    realized_heritability, narrow_sense_heritability, broad_sense_heritability,

    # Repeatability
    repeatability, intraclass_correlation, repeatability_anova,
    repeatability_reml, permanent_environmental_variance,

    # Genetic correlations
    genetic_correlation, phenotypic_correlation, environmental_correlation,
    genetic_covariance, correlated_response, indirect_selection,

    # Variance components
    additive_variance, dominance_variance, epistatic_variance,
    environmental_variance, phenotypic_variance, partition_variance,

    # Covariance functions
    covariance_between_relatives, relationship_covariance,
    genetic_covariance_matrix

# ============================================================================
# EXPORTS - Linear Mixed Models
# ============================================================================
export
    # Mixed model equations
    MixedModel, fit_mixed_model, mixed_model_equations,
    henderson_equations, lhs_matrix, rhs_vector,

    # Variance estimation
    estimate_variance_components, variance_component_ratio,
    sampling_variance, variance_function,

    # REML
    reml, reml_likelihood, reml_gradient, reml_hessian,
    ai_reml, em_reml, fisher_scoring,

    # EM algorithm
    em_variance_components, em_iteration, em_convergence,

    # Model selection
    aic, bic, likelihood_ratio_test, model_comparison,
    nested_model_test

# ============================================================================
# EXPORTS - BLUP
# ============================================================================
export
    # Relationship matrix
    numerator_relationship_matrix, A_matrix, A_inverse,
    pedigree_to_A, additive_relationship, dominance_relationship,

    # Animal model
    AnimalModel, fit_animal_model, breeding_values, ebv,
    prediction_error_variance, reliability, accuracy,

    # Sire model
    SireModel, fit_sire_model, sire_breeding_values,
    daughter_deviation, sire_reliability,

    # Maternal effects
    MaternalModel, fit_maternal_model, direct_effects,
    maternal_effects, permanent_environmental_effects,

    # Repeatability model
    RepeatabilityModel, fit_repeatability_model,
    repeated_records_blup,

    # Multivariate model
    MultivariateModel, fit_multivariate_model,
    multivariate_blup, genetic_correlation_matrix,

    # Random regression
    RandomRegressionModel, fit_random_regression,
    legendre_polynomials, covariance_function_rr

# ============================================================================
# EXPORTS - Genomic Selection
# ============================================================================
export
    # Marker effects
    marker_effects, snp_effects, allele_substitution_effect,
    marker_variance, proportion_variance_explained,

    # Genomic relationship
    genomic_relationship_matrix, G_matrix, vanraden_G,
    yang_G, scale_G_matrix, blend_matrices,

    # GBLUP
    GBLUP, fit_gblup, genomic_breeding_values, gebv,
    gblup_reliability, genomic_accuracy,

    # ssGBLUP
    ssGBLUP, fit_ssgblup, H_matrix, H_inverse,
    single_step_breeding_values,

    # Cross-validation
    cross_validation, k_fold_cv, leave_one_out_cv,
    forward_validation, prediction_correlation,

    # Accuracy
    genomic_prediction_accuracy, theoretical_accuracy,
    empirical_accuracy, realized_accuracy

# ============================================================================
# EXPORTS - QTL Mapping and GWAS
# ============================================================================
export
    # Linkage analysis
    recombination_fraction, map_distance, kosambi_function,
    haldane_function, linkage_map, lod_score,

    # Interval mapping
    interval_mapping, simple_interval_mapping, lod_profile,
    qtl_position, qtl_effect, support_interval,

    # Composite interval mapping
    composite_interval_mapping, cim, cofactor_selection,
    forward_regression_cim, qtl_model_cim,

    # GWAS
    gwas, single_marker_regression, mlm_gwas, mlma,
    efficient_mixed_model, emma, emmax, fasta_lmm,

    # Multiple testing
    bonferroni_correction, fdr_correction, permutation_threshold,
    suggestive_threshold, genome_wide_threshold,

    # Fine mapping
    fine_mapping, credible_set, posterior_probability,
    causal_variant_identification

# ============================================================================
# EXPORTS - Bayesian Methods
# ============================================================================
export
    # Gibbs sampler
    gibbs_sampler, mcmc_chain, burn_in, thinning,
    posterior_samples, trace_plot,

    # Bayes alphabet
    bayes_a, bayes_b, bayes_c, bayes_cpi, bayes_r,
    bayes_lasso, bayes_ridge,

    # Bayesian LASSO
    bayesian_lasso, double_exponential_prior,
    lasso_gibbs, shrinkage_factor,

    # MCMC diagnostics
    geweke_diagnostic, gelman_rubin, effective_sample_size,
    autocorrelation, heidelberg_welch,

    # Posterior inference
    posterior_mean, posterior_median, posterior_mode,
    credible_interval, highest_density_interval,
    posterior_probability_inclusion

# ============================================================================
# EXPORTS - Utility Functions
# ============================================================================
export
    # Data handling
    read_pedigree, read_genotypes, read_phenotypes,
    validate_pedigree, sort_pedigree, renumber_pedigree,

    # Matrix operations
    kronecker_product, direct_sum, generalized_inverse,
    cholesky_solve, sparse_cholesky, positive_definite_check,

    # Numerical methods
    newton_raphson, fisher_scoring_iteration,
    conjugate_gradient, pcg_solver,

    # I/O functions
    write_results, export_breeding_values, export_variance_components,
    summary_statistics, print_model_summary,

    # Validation
    validate_input, check_convergence, model_diagnostics

end # module QuantitativeGenetics
