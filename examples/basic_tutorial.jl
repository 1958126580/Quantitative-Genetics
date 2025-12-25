# ============================================================================
# QuantitativeGenetics.jl - Basic Tutorial
# ============================================================================
# This tutorial demonstrates the core functionality of the package
# following the methods from Xu (2022) Quantitative Genetics textbook.
# ============================================================================

using QuantitativeGenetics
using DataFrames
using Random
using Statistics
using LinearAlgebra

Random.seed!(12345)

println("=" ^ 70)
println("QuantitativeGenetics.jl - Basic Tutorial")
println("=" ^ 70)

# ============================================================================
# PART 1: POPULATION GENETICS
# ============================================================================
println("\n" * "=" ^ 70)
println("PART 1: POPULATION GENETICS")
println("=" ^ 70)

# 1.1 Allele Frequencies
println("\n1.1 Allele Frequency Analysis")
println("-" ^ 40)

# Simulate genotype data (0=AA, 1=Aa, 2=aa)
n_individuals = 1000
genotypes = rand([0, 0, 0, 1, 1, 2], n_individuals)  # Biased toward 0

p = allele_frequency(genotypes)
maf = minor_allele_frequency(genotypes)
Ho = observed_heterozygosity(genotypes)
He = expected_heterozygosity(genotypes)

println("Sample size: $n_individuals")
println("Allele frequency (p): $(round(p, digits=4))")
println("Minor allele frequency: $(round(maf, digits=4))")
println("Observed heterozygosity: $(round(Ho, digits=4))")
println("Expected heterozygosity: $(round(He, digits=4))")

# 1.2 Hardy-Weinberg Test
println("\n1.2 Hardy-Weinberg Equilibrium Test")
println("-" ^ 40)

hw_result = hardy_weinberg_test(genotypes)
println("Chi-square statistic: $(round(hw_result.chi_square, digits=4))")
println("P-value: $(round(hw_result.p_value, digits=4))")
println("In HW equilibrium (α=0.05): $(hw_result.p_value > 0.05)")

# 1.3 Inbreeding
println("\n1.3 Inbreeding Coefficient Calculation")
println("-" ^ 40)

# Create a simple pedigree with known structure
pedigree = DataFrame(
    id = 1:10,
    sire = [0, 0, 1, 1, 3, 3, 5, 5, 7, 7],
    dam = [0, 0, 2, 2, 4, 4, 6, 6, 8, 8]
)

F = inbreeding_coefficient(pedigree)
println("Inbreeding coefficients:")
for i in 1:10
    println("  Individual $i: F = $(round(F[i], digits=4))")
end

# 1.4 Effective Population Size
println("\n1.4 Effective Population Size")
println("-" ^ 40)

Ne_equal = effective_population_size(100, sex_ratio=0.5)
Ne_unequal = effective_population_size(100, sex_ratio=0.2)
println("Ne with equal sex ratio (50:50): $(round(Ne_equal, digits=1))")
println("Ne with unequal sex ratio (20:80): $(round(Ne_unequal, digits=1))")

# ============================================================================
# PART 2: HERITABILITY ESTIMATION
# ============================================================================
println("\n" * "=" ^ 70)
println("PART 2: HERITABILITY ESTIMATION")
println("=" ^ 70)

# 2.1 Parent-Offspring Regression
println("\n2.1 Parent-Offspring Regression")
println("-" ^ 40)

# Simulate data with known heritability
true_h2 = 0.5
n = 200

# Breeding values
bv = randn(n)

# Parent phenotypes
parent = bv + sqrt(1 - true_h2) * randn(n)

# Offspring phenotypes (inherit half of breeding value + regression to mean)
offspring = 0.5 * bv + sqrt(1 - 0.25 * true_h2) * randn(n)

h2_result = heritability_parent_offspring(parent, offspring)
println("True heritability: $(true_h2)")
println("Estimated heritability: $(round(h2_result.heritability, digits=4))")
println("Standard error: $(round(h2_result.se, digits=4))")
println("95% CI: [$(round(h2_result.ci_lower, digits=4)), $(round(h2_result.ci_upper, digits=4))]")

# 2.2 Selection Response
println("\n2.2 Selection Response (Breeder's Equation)")
println("-" ^ 40)

h2 = 0.4
S = 15.0  # Selection differential (difference between selected and population mean)
R = selection_response(h2, S)
println("Heritability (h²): $h2")
println("Selection differential (S): $S")
println("Expected response (R = h² × S): $R")

# ============================================================================
# PART 3: BLUP - ANIMAL MODEL
# ============================================================================
println("\n" * "=" ^ 70)
println("PART 3: BLUP - ANIMAL MODEL")
println("=" ^ 70)

# 3.1 Build Relationship Matrix
println("\n3.1 Numerator Relationship Matrix")
println("-" ^ 40)

pedigree_blup = DataFrame(
    id = 1:50,
    sire = [0; rand([0, 1, 2], 49)],
    dam = [0; rand([0, 1, 2], 49)]
)

# Fix invalid parents (parent must come before offspring)
for i in 2:50
    if pedigree_blup.sire[i] >= i
        pedigree_blup.sire[i] = 0
    end
    if pedigree_blup.dam[i] >= i
        pedigree_blup.dam[i] = 0
    end
end

A = numerator_relationship_matrix(pedigree_blup)
println("A matrix dimensions: $(size(A))")
println("Mean diagonal element: $(round(mean(diag(A)), digits=4))")
# Get off-diagonal elements
off_diag = [A[i,j] for i in 1:50 for j in 1:50 if i != j]
println("Mean off-diagonal element: $(round(mean(off_diag), digits=4))")

# 3.2 Fit Animal Model
println("\n3.2 Fit Animal Model")
println("-" ^ 40)

# Simulate phenotypes
n = 50
true_σ2_a = 20.0
true_σ2_e = 30.0
true_h2_model = true_σ2_a / (true_σ2_a + true_σ2_e)

# Generate breeding values
L = cholesky(A).L
true_u = sqrt(true_σ2_a) * L * randn(n)

# Generate phenotypes
y = 100.0 .+ true_u + sqrt(true_σ2_e) * randn(n)

# Design matrices
X = ones(n, 1)

model = fit_animal_model(y, X, pedigree_blup, maxiter=50)

println("True values:")
println("  σ²_a = $true_σ2_a, σ²_e = $true_σ2_e, h² = $(round(true_h2_model, digits=4))")
println("\nEstimated values:")
println("  σ²_a = $(round(model.σ²_a, digits=4))")
println("  σ²_e = $(round(model.σ²_e, digits=4))")
println("  h² = $(round(model.h², digits=4))")
println("\nConverged: $(model.converged)")

# Correlation between true and estimated BVs
cor_ebv = cor(true_u, model.u)
println("Correlation (true BV, EBV): $(round(cor_ebv, digits=4))")

# ============================================================================
# PART 4: GENOMIC SELECTION
# ============================================================================
println("\n" * "=" ^ 70)
println("PART 4: GENOMIC SELECTION")
println("=" ^ 70)

# 4.1 Genomic Relationship Matrix
println("\n4.1 Genomic Relationship Matrix")
println("-" ^ 40)

n_animals = 100
n_markers = 1000
genotypes_gs = rand(0:2, n_animals, n_markers)

G = genomic_relationship_matrix(genotypes_gs)
println("G matrix dimensions: $(size(G))")
println("Mean diagonal element: $(round(mean(diag(G)), digits=4))")
println("Min diagonal: $(round(minimum(diag(G)), digits=4))")
println("Max diagonal: $(round(maximum(diag(G)), digits=4))")

# 4.2 GBLUP
println("\n4.2 GBLUP Prediction")
println("-" ^ 40)

# Simulate phenotypes with genomic effects
true_marker_effects = randn(n_markers) .* 0.1
true_gebv = genotypes_gs * true_marker_effects
y_gs = 100.0 .+ true_gebv + randn(n_animals) .* 10

X_gs = ones(n_animals, 1)
gblup_result = fit_gblup(y_gs, X_gs, G, maxiter=30)

println("Variance components:")
println("  σ²_g = $(round(gblup_result.σ²_g, digits=4))")
println("  σ²_e = $(round(gblup_result.σ²_e, digits=4))")
println("  h² = $(round(gblup_result.h², digits=4))")

# Prediction accuracy
cor_gebv = cor(true_gebv, gblup_result.gebv)
println("\nPrediction accuracy (cor true, predicted): $(round(cor_gebv, digits=4))")

# 4.3 Theoretical Accuracy
println("\n4.3 Theoretical Prediction Accuracy")
println("-" ^ 40)

Me = 1000  # Effective number of segments
h2_th = 0.5

for n_ref in [100, 500, 1000, 5000]
    acc = theoretical_accuracy(n_ref, h2_th, Me)
    println("  n = $n_ref, h² = $h2_th: expected accuracy = $(round(acc, digits=3))")
end

# ============================================================================
# PART 5: GWAS
# ============================================================================
println("\n" * "=" ^ 70)
println("PART 5: GENOME-WIDE ASSOCIATION STUDY")
println("=" ^ 70)

# 5.1 Single Marker Analysis
println("\n5.1 Single Marker Analysis")
println("-" ^ 40)

# Create phenotype with known QTL
n_gwas = 500
m_gwas = 100
geno_gwas = rand(0:2, n_gwas, m_gwas)

# QTL at marker 10 with effect = 5
qtl_marker = 10
qtl_effect = 5.0
y_gwas = 50.0 .+ qtl_effect .* geno_gwas[:, qtl_marker] .+ randn(n_gwas) .* 10

sma_results = single_marker_analysis(y_gwas, geno_gwas)

# Find most significant marker
best_marker = argmin(sma_results.p_value)
println("True QTL marker: $qtl_marker")
println("Most significant marker: $best_marker")
println("P-value of true QTL: $(sma_results.p_value[qtl_marker])")
println("Effect estimate at true QTL: $(round(sma_results.effect_a[qtl_marker], digits=4))")
println("True effect: $qtl_effect")

# 5.2 Multiple Testing Correction
println("\n5.2 Multiple Testing Correction")
println("-" ^ 40)

# Bonferroni
bonf = bonferroni_correction(sma_results.p_value)
println("Bonferroni threshold: $(bonf.threshold)")
println("Significant markers (Bonferroni): $(length(bonf.significant))")

# Benjamini-Hochberg
bh = benjamini_hochberg(sma_results.p_value)
println("Significant markers (BH FDR 0.05): $(bh.n_significant)")

# ============================================================================
# PART 6: BAYESIAN METHODS
# ============================================================================
println("\n" * "=" ^ 70)
println("PART 6: BAYESIAN GENOMIC PREDICTION")
println("=" ^ 70)

# 6.1 BayesCπ
println("\n6.1 BayesCπ")
println("-" ^ 40)

n_bayes = 100
m_bayes = 50
Z_bayes = randn(n_bayes, m_bayes)
y_bayes = randn(n_bayes)
X_bayes = ones(n_bayes, 1)

println("Running BayesCπ (this may take a moment)...")
bayes_result = bayes_cpi(y_bayes, X_bayes, Z_bayes,
                         n_iter=500, burnin=100, thin=2)

println("Estimated π (proportion with zero effect): $(round(bayes_result.π, digits=4))")
println("Residual variance: $(round(bayes_result.σ²_e, digits=4))")
println("Number of marker effects: $(length(bayes_result.marker_effects))")

# 6.2 MCMC Diagnostics
println("\n6.2 MCMC Diagnostics")
println("-" ^ 40)

# Check effective sample size for a few markers
ess_samples = [effective_sample_size(bayes_result.samples[:u][:, j])
               for j in 1:min(5, m_bayes)]
println("Effective sample size (first 5 markers):")
for (i, ess) in enumerate(ess_samples)
    println("  Marker $i: $(round(ess, digits=1))")
end

# ============================================================================
# SUMMARY
# ============================================================================
println("\n" * "=" ^ 70)
println("TUTORIAL COMPLETED SUCCESSFULLY")
println("=" ^ 70)
println("""
This tutorial demonstrated:
  1. Population genetics: allele frequencies, HWE, inbreeding, Ne
  2. Heritability estimation: parent-offspring regression
  3. BLUP: relationship matrix, animal model
  4. Genomic selection: G matrix, GBLUP, theoretical accuracy
  5. GWAS: single marker analysis, multiple testing correction
  6. Bayesian methods: BayesCπ, MCMC diagnostics

For more advanced usage, see the package documentation.
""")
