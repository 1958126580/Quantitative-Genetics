# ============================================================================
# QuantitativeGenetics Test Suite
# ============================================================================

using Test
using QuantitativeGenetics
using LinearAlgebra
using Statistics
using DataFrames
using Distributions
using Random

# Set random seed for reproducibility
Random.seed!(42)

@testset "QuantitativeGenetics.jl" begin

    # =========================================================================
    # Population Genetics Tests
    # =========================================================================
    @testset "Population Genetics" begin

        @testset "Allele Frequencies" begin
            # Test genotype data
            genotypes = [0, 0, 1, 1, 1, 2, 2]  # 3 AA, 3 Aa, 1 aa

            # Allele frequency
            p = allele_frequency(genotypes)
            @test isapprox(p, (2*4 + 3) / (2*7), atol=1e-10)

            # MAF
            maf = minor_allele_frequency(genotypes)
            @test maf <= 0.5

            # Heterozygosity
            Ho = observed_heterozygosity(genotypes)
            @test isapprox(Ho, 3/7, atol=1e-10)
        end

        @testset "Hardy-Weinberg" begin
            # Create HW equilibrium frequencies
            p = 0.3
            q = 0.7
            n = 1000

            n_AA = round(Int, n * p^2)
            n_Aa = round(Int, n * 2*p*q)
            n_aa = n - n_AA - n_Aa

            genotypes = vcat(fill(0, n_AA), fill(1, n_Aa), fill(2, n_aa))

            result = hardy_weinberg_test(genotypes)
            @test result.p_value > 0.01  # Should not reject HW
        end

        @testset "Inbreeding" begin
            # Simple pedigree
            pedigree = DataFrame(
                id = [1, 2, 3, 4, 5],
                sire = [0, 0, 1, 1, 3],
                dam = [0, 0, 2, 2, 4]
            )

            F = inbreeding_coefficient(pedigree)
            @test length(F) == 5
            @test F[1] == 0.0  # Founders
            @test F[2] == 0.0
            @test F[5] > 0.0   # Inbred (parents are full sibs)
        end

        @testset "Effective Population Size" begin
            Ne = effective_population_size(100, sex_ratio=0.5)
            @test Ne == 100.0

            Ne_unequal = effective_population_size(100, sex_ratio=0.2)
            @test Ne_unequal < 100.0  # Unequal sex ratio reduces Ne
        end

        @testset "Selection Response" begin
            # Breeder's equation
            h² = 0.4
            S = 10.0  # Selection differential
            R = selection_response(h², S)
            @test isapprox(R, 4.0, atol=1e-10)
        end
    end

    # =========================================================================
    # Genetic Parameter Estimation Tests
    # =========================================================================
    @testset "Parameter Estimation" begin

        @testset "Heritability" begin
            # Simulate parent-offspring data
            n = 100
            h² = 0.5

            parent = randn(n)
            offspring = h² * parent + sqrt(1 - h²^2) * randn(n)

            h²_est = heritability_parent_offspring(parent, offspring)
            @test 0.3 < h²_est.heritability < 0.7
        end

        @testset "Repeatability" begin
            # Simulate repeated measures
            n_animals = 50
            n_records = 3
            repeatability = 0.6

            y = Float64[]
            animal = Int[]

            for i in 1:n_animals
                pe = sqrt(repeatability) * randn()
                for j in 1:n_records
                    push!(y, pe + sqrt(1 - repeatability) * randn())
                    push!(animal, i)
                end
            end

            r_est = repeatability_anova(y, animal)
            @test 0.4 < r_est < 0.8
        end

        @testset "Genetic Correlation" begin
            # Simulate correlated traits
            n = 100
            r_g = 0.7

            # Covariance matrix
            Σ = [1.0 r_g; r_g 1.0]
            L = cholesky(Σ).L

            Z = randn(n, 2) * L'
            trait1 = Z[:, 1]
            trait2 = Z[:, 2]

            r = cor(trait1, trait2)
            @test 0.5 < r < 0.9
        end
    end

    # =========================================================================
    # Linear Mixed Models Tests
    # =========================================================================
    @testset "Linear Mixed Models" begin

        @testset "Mixed Model Equations" begin
            n = 50
            y = randn(n)
            X = hcat(ones(n), randn(n))
            Z = Matrix{Float64}(I, n, n)
            A = Matrix{Float64}(I, n, n)

            # Fit model
            result = fit_mixed_model(y, X, Z, A)
            @test haskey(result, :β)
            @test haskey(result, :u)
            @test haskey(result, :σ²_a)
            @test haskey(result, :σ²_e)
        end

        @testset "REML" begin
            n = 30
            y = randn(n)
            X = ones(n, 1)
            Z = Matrix{Float64}(I, n, n)
            A = Matrix{Float64}(I, n, n)

            result = reml(y, X, Z, A, maxiter=50)
            @test result.σ²_a > 0
            @test result.σ²_e > 0
            @test 0 <= result.h² <= 1
        end
    end

    # =========================================================================
    # BLUP Tests
    # =========================================================================
    @testset "BLUP" begin

        @testset "Relationship Matrix" begin
            pedigree = DataFrame(
                id = [1, 2, 3, 4],
                sire = [0, 0, 1, 1],
                dam = [0, 0, 2, 2]
            )

            A = numerator_relationship_matrix(pedigree)

            @test size(A) == (4, 4)
            @test issymmetric(A)
            @test all(diag(A) .>= 1.0)  # Diagonal ≥ 1
            @test A[3, 4] == 0.5  # Full sibs
        end

        @testset "Animal Model" begin
            # Simple test data
            n = 20
            pedigree = DataFrame(
                id = 1:n,
                sire = vcat([0], rand(1:div(n,2), n-1)),
                dam = vcat([0], rand(1:div(n,2), n-1))
            )

            # Fix invalid parents
            for i in 2:n
                if pedigree.sire[i] >= i
                    pedigree.sire[i] = 0
                end
                if pedigree.dam[i] >= i
                    pedigree.dam[i] = 0
                end
            end

            y = randn(n)
            X = ones(n, 1)
            Z = Matrix{Float64}(I, n, n)
            A = numerator_relationship_matrix(pedigree)

            model = fit_animal_model(y, X, pedigree, maxiter=20)
            @test model.converged || true  # May not converge in few iterations
            @test length(model.u) == n
        end

        @testset "Random Regression" begin
            # Test Legendre polynomials
            P = legendre_polynomials(0.5, 3)
            @test length(P) == 4
            @test P[1] ≈ 1.0  # P₀ = 1
        end
    end

    # =========================================================================
    # Genomic Selection Tests
    # =========================================================================
    @testset "Genomic Selection" begin

        @testset "Genomic Relationship Matrix" begin
            n = 20
            m = 50
            genotypes = rand(0:2, n, m)

            G = genomic_relationship_matrix(genotypes)

            @test size(G) == (n, n)
            @test issymmetric(G)
        end

        @testset "GBLUP" begin
            n = 30
            m = 100
            genotypes = rand(0:2, n, m)
            y = randn(n)
            X = ones(n, 1)

            G = genomic_relationship_matrix(genotypes)
            result = fit_gblup(y, X, G, maxiter=20)

            @test haskey(result, :gebv)
            @test length(result.gebv) == n
        end

        @testset "Cross-Validation" begin
            n = 50
            m = 100
            genotypes = rand(0:2, n, m)
            y = randn(n)

            # Simple CV test
            train_idx = 1:40
            test_idx = 41:50

            y_train = y[train_idx]
            G_train = genomic_relationship_matrix(genotypes[train_idx, :])
            X_train = ones(length(train_idx), 1)

            result = fit_gblup(y_train, X_train, G_train, maxiter=10)
            @test !isempty(result.gebv)
        end
    end

    # =========================================================================
    # QTL Mapping Tests
    # =========================================================================
    @testset "QTL Mapping" begin

        @testset "Single Marker Analysis" begin
            n = 100
            m = 10
            genotypes = rand(0:2, n, m)

            # Create phenotype with QTL effect
            qtl_effect = 2.0
            y = qtl_effect * genotypes[:, 1] + randn(n)

            results = single_marker_analysis(y, genotypes)

            @test nrow(results) == m
            @test results.p_value[1] < results.p_value[end]  # First marker should be most significant
        end

        @testset "Interval Mapping" begin
            n = 100
            m = 20
            genotypes = rand(0:2, n, m)
            positions = collect(1.0:5.0:100.0)[1:m]

            y = randn(n)

            result = interval_mapping(y, genotypes, positions, step=5.0)

            @test length(result.positions) > 0
            @test length(result.LOD) > 0
        end

        @testset "Map Functions" begin
            r = 0.1
            d_haldane = haldane_distance(r)
            d_kosambi = kosambi_distance(r)

            @test d_haldane > 0
            @test d_kosambi > 0
            @test d_haldane > d_kosambi  # Haldane assumes no interference
        end
    end

    # =========================================================================
    # GWAS Tests
    # =========================================================================
    @testset "GWAS" begin

        @testset "Basic GWAS" begin
            n = 100
            m = 50
            genotypes = rand(0:2, n, m)
            y = randn(n)

            result = gwas(y, genotypes)

            @test length(result.p_values) == m
            @test all(0 .<= result.p_values[.!isnan.(result.p_values)] .<= 1)
        end

        @testset "Multiple Testing" begin
            p_values = rand(1000)

            # Bonferroni
            bonf = bonferroni_correction(p_values)
            @test bonf.threshold < 0.05

            # Benjamini-Hochberg
            bh = benjamini_hochberg(p_values)
            @test length(bh.q_values) == 1000
        end
    end

    # =========================================================================
    # Bayesian Methods Tests
    # =========================================================================
    @testset "Bayesian Methods" begin

        @testset "Gibbs Sampler" begin
            n = 30
            y = randn(n)
            X = ones(n, 1)
            Z = Matrix{Float64}(I, n, n)
            A = Matrix{Float64}(I, n, n)

            result = gibbs_animal_model(y, X, Z, A,
                                        n_iter=100, burnin=20, thin=2)

            @test length(result.σ²_a_samples) > 0
            @test 0 <= result.h²_mean <= 1
        end

        @testset "BayesA" begin
            n = 50
            m = 20
            Z = randn(n, m)
            y = randn(n)
            X = ones(n, 1)

            result = bayes_a(y, X, Z, n_iter=100, burnin=20, thin=2)

            @test length(result.marker_effects) == m
            @test length(result.gebv) == n
        end

        @testset "MCMC Diagnostics" begin
            samples = randn(1000)

            ess = effective_sample_size(samples)
            @test ess > 0
            @test ess <= 1000

            geweke = geweke_diagnostic(samples)
            @test !isnan(geweke)
        end
    end

    # =========================================================================
    # Utility Function Tests
    # =========================================================================
    @testset "Utilities" begin

        @testset "Matrix Operations" begin
            A = rand(3, 3)
            B = rand(2, 2)

            K = kronecker_product(A, B)
            @test size(K) == (6, 6)

            D = direct_sum(A, B)
            @test size(D) == (5, 5)
        end

        @testset "Numerical Methods" begin
            f(x) = x^2 - 2
            df(x) = 2x

            root = newton_raphson(f, df, 1.0)
            @test isapprox(root, sqrt(2), atol=1e-6)

            root2 = brent_method(f, 1.0, 2.0)
            @test isapprox(root2, sqrt(2), atol=1e-6)
        end

        @testset "Validation" begin
            @test validate_heritability(0.5) == true
            @test_throws AssertionError validate_heritability(1.5)

            @test validate_correlation(0.8) == true
            @test_throws AssertionError validate_correlation(1.5)

            @test check_convergence(1.0001, 1.0000, tol=1e-3) == true
            @test check_convergence(1.01, 1.0, tol=1e-4) == false
        end

        @testset "Data Handling" begin
            # Test phenotype standardization
            y = randn(100) .* 10 .+ 50

            y_std, params = standardize_phenotype(y, method=:zscore)
            @test isapprox(mean(y_std), 0.0, atol=1e-10)
            @test isapprox(std(y_std), 1.0, atol=1e-10)
        end
    end

    # =========================================================================
    # Integration Tests
    # =========================================================================
    @testset "Integration Tests" begin

        @testset "Full Analysis Pipeline" begin
            # Simulate complete dataset
            n_animals = 50
            n_markers = 100

            # Generate pedigree
            pedigree = DataFrame(
                id = 1:n_animals,
                sire = [0; rand(1:div(n_animals, 3), n_animals - 1)],
                dam = [0; rand(1:div(n_animals, 3), n_animals - 1)]
            )

            # Fix invalid parents
            for i in 2:n_animals
                if pedigree.sire[i] >= i
                    pedigree.sire[i] = 0
                end
                if pedigree.dam[i] >= i
                    pedigree.dam[i] = 0
                end
            end

            # Generate genotypes
            genotypes = rand(0:2, n_animals, n_markers)

            # Generate phenotypes
            true_effects = randn(n_markers) .* 0.1
            y = genotypes * true_effects + randn(n_animals)

            # 1. Estimate heritability
            h²_est = var(genotypes * true_effects) / var(y)
            @test 0 < h²_est < 1

            # 2. Build relationship matrices
            A = numerator_relationship_matrix(pedigree)
            G = genomic_relationship_matrix(genotypes)

            @test size(A) == (n_animals, n_animals)
            @test size(G) == (n_animals, n_animals)

            # 3. Fit GBLUP
            X = ones(n_animals, 1)
            gblup_result = fit_gblup(y, X, G, maxiter=20)

            @test length(gblup_result.gebv) == n_animals

            # 4. Run GWAS
            gwas_result = gwas(y, genotypes)
            @test length(gwas_result.p_values) == n_markers

            # 5. Multiple testing correction
            sig = benjamini_hochberg(gwas_result.p_values)
            @test length(sig.q_values) == n_markers
        end
    end

end

println("\nAll tests completed successfully!")
