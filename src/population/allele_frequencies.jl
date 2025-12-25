# ============================================================================
# Allele Frequency Calculations
# From Xu (2022) Quantitative Genetics, Chapters 1-2
#
# This module implements fundamental allele frequency calculations that form
# the basis of population genetics. These functions are essential for:
# - Describing genetic variation in populations
# - Testing Hardy-Weinberg equilibrium
# - Calculating expected genotype frequencies
# - Foundation for downstream genetic analyses
# ============================================================================

"""
    allele_frequency(genotypes::AbstractVector{<:Integer};
                     coding::Symbol=:additive) -> NamedTuple

Calculate allele frequencies from genotype data.

# Arguments
- `genotypes`: Vector of genotype codes
- `coding`: Genotype coding scheme
  - `:additive` (default): 0=AA, 1=Aa, 2=aa (counts of minor allele)
  - `:genotype`: 0=AA, 1=Aa, 2=aa (standard genotype codes)

# Returns
Named tuple containing:
- `p`: Frequency of major (reference) allele A
- `q`: Frequency of minor (alternative) allele a
- `n`: Total number of individuals
- `n_missing`: Number of missing genotypes (coded as -1 or missing)

# Mathematical Background
For a biallelic locus with alleles A and a, if we have:
- n₀ individuals with genotype AA
- n₁ individuals with genotype Aa
- n₂ individuals with genotype aa

The allele frequencies are:
    p = (2n₀ + n₁) / 2n  # frequency of A
    q = (2n₂ + n₁) / 2n  # frequency of a

where n = n₀ + n₁ + n₂ is the total sample size.

# Reference
Xu (2022), Section 1.2: Allele and Genotype Frequencies

# Examples
```julia
# Genotypes: 5 AA, 3 Aa, 2 aa
geno = [0, 0, 0, 0, 0, 1, 1, 1, 2, 2]
freq = allele_frequency(geno)
# freq.p ≈ 0.65, freq.q ≈ 0.35
```
"""
function allele_frequency(genotypes::AbstractVector{<:Integer};
                          coding::Symbol=:additive)
    # Filter missing values (coded as -1 or any negative)
    valid_geno = filter(g -> g >= 0, genotypes)
    n = length(valid_geno)
    n_missing = length(genotypes) - n

    if n == 0
        return (p=NaN, q=NaN, n=0, n_missing=n_missing)
    end

    # Count genotypes
    if coding == :additive
        # 0 = AA (0 minor alleles), 1 = Aa (1 minor allele), 2 = aa (2 minor alleles)
        n_minor_alleles = sum(valid_geno)
        q = n_minor_alleles / (2n)  # Minor allele frequency
        p = 1.0 - q                  # Major allele frequency
    else
        throw(ArgumentError("Unknown coding scheme: $coding. Use :additive"))
    end

    return (p=p, q=q, n=n, n_missing=n_missing)
end

"""
    allele_frequency(genotype_matrix::AbstractMatrix{<:Integer};
                     dim::Int=1) -> Matrix{Float64}

Calculate allele frequencies for multiple loci from a genotype matrix.

# Arguments
- `genotype_matrix`: Matrix of genotypes (individuals × loci or loci × individuals)
- `dim`: Dimension along which loci are arranged (1=rows are individuals, 2=rows are loci)

# Returns
Matrix with columns [p, q, n, maf] for each locus

# Reference
Xu (2022), Section 1.2
"""
function allele_frequency(genotype_matrix::AbstractMatrix{<:Integer}; dim::Int=1)
    if dim == 1
        # Rows are individuals, columns are loci
        n_loci = size(genotype_matrix, 2)
        results = zeros(n_loci, 4)
        for j in 1:n_loci
            freq = allele_frequency(genotype_matrix[:, j])
            results[j, :] = [freq.p, freq.q, freq.n, min(freq.p, freq.q)]
        end
    else
        # Rows are loci, columns are individuals
        n_loci = size(genotype_matrix, 1)
        results = zeros(n_loci, 4)
        for i in 1:n_loci
            freq = allele_frequency(genotype_matrix[i, :])
            results[i, :] = [freq.p, freq.q, freq.n, min(freq.p, freq.q)]
        end
    end
    return results
end

"""
    genotype_frequencies(genotypes::AbstractVector{<:Integer}) -> NamedTuple

Calculate observed genotype frequencies from genotype data.

# Arguments
- `genotypes`: Vector of genotype codes (0=AA, 1=Aa, 2=aa)

# Returns
Named tuple containing:
- `f_AA`: Frequency of homozygous AA
- `f_Aa`: Frequency of heterozygous Aa
- `f_aa`: Frequency of homozygous aa
- `counts`: Tuple of raw counts (n_AA, n_Aa, n_aa)

# Mathematical Background
Observed genotype frequencies are simply:
    f_AA = n_AA / n
    f_Aa = n_Aa / n
    f_aa = n_aa / n

where n = n_AA + n_Aa + n_aa

# Reference
Xu (2022), Section 1.2

# Examples
```julia
geno = [0, 0, 0, 1, 1, 2]
freq = genotype_frequencies(geno)
# freq.f_AA = 0.5, freq.f_Aa ≈ 0.333, freq.f_aa ≈ 0.167
```
"""
function genotype_frequencies(genotypes::AbstractVector{<:Integer})
    valid_geno = filter(g -> g >= 0, genotypes)
    n = length(valid_geno)

    if n == 0
        return (f_AA=NaN, f_Aa=NaN, f_aa=NaN, counts=(0, 0, 0), n=0)
    end

    # Count each genotype class
    n_AA = count(==(0), valid_geno)
    n_Aa = count(==(1), valid_geno)
    n_aa = count(==(2), valid_geno)

    # Calculate frequencies
    f_AA = n_AA / n
    f_Aa = n_Aa / n
    f_aa = n_aa / n

    return (f_AA=f_AA, f_Aa=f_Aa, f_aa=f_aa, counts=(n_AA, n_Aa, n_aa), n=n)
end

"""
    minor_allele_frequency(genotypes::AbstractVector{<:Integer}) -> Float64

Calculate the minor allele frequency (MAF) from genotype data.

# Arguments
- `genotypes`: Vector of genotype codes (0=AA, 1=Aa, 2=aa)

# Returns
The frequency of the less common allele, always ≤ 0.5

# Mathematical Background
MAF = min(p, q)

This is commonly used in GWAS and genomic selection to filter
markers with very low minor allele frequencies.

# Reference
Xu (2022), Section 1.2 and Chapter 13 (GWAS)

# Examples
```julia
geno = [0, 0, 0, 0, 0, 0, 0, 1, 1, 2]  # q = 0.2
maf = minor_allele_frequency(geno)  # Returns 0.2
```
"""
function minor_allele_frequency(genotypes::AbstractVector{<:Integer})
    freq = allele_frequency(genotypes)
    return min(freq.p, freq.q)
end

"""
    expected_heterozygosity(p::Real) -> Float64
    expected_heterozygosity(genotypes::AbstractVector{<:Integer}) -> Float64

Calculate expected heterozygosity under Hardy-Weinberg equilibrium.

# Arguments
- `p`: Frequency of reference allele (or genotype vector)

# Returns
Expected proportion of heterozygotes: H_e = 2pq

# Mathematical Background
Under Hardy-Weinberg equilibrium, the expected frequency of heterozygotes is:
    H_e = 2pq = 2p(1-p)

This represents the probability that two randomly sampled alleles
from the population are different.

# Reference
Xu (2022), Section 1.3: Hardy-Weinberg Equilibrium

# Examples
```julia
H_e = expected_heterozygosity(0.3)  # Returns 0.42
```
"""
function expected_heterozygosity(p::Real)
    q = 1.0 - p
    return 2.0 * p * q
end

function expected_heterozygosity(genotypes::AbstractVector{<:Integer})
    freq = allele_frequency(genotypes)
    return expected_heterozygosity(freq.p)
end

"""
    observed_heterozygosity(genotypes::AbstractVector{<:Integer}) -> Float64

Calculate observed heterozygosity from genotype data.

# Arguments
- `genotypes`: Vector of genotype codes (0=AA, 1=Aa, 2=aa)

# Returns
Observed proportion of heterozygotes: H_o = n_Aa / n

# Mathematical Background
The observed heterozygosity is simply the fraction of individuals
that are heterozygous:
    H_o = n_Aa / n

Comparison of H_o to H_e (expected heterozygosity) can indicate:
- H_o < H_e: Deficit of heterozygotes (inbreeding, Wahlund effect)
- H_o > H_e: Excess of heterozygotes (heterozygote advantage)
- H_o ≈ H_e: Population is in Hardy-Weinberg equilibrium

# Reference
Xu (2022), Section 1.3

# Examples
```julia
geno = [0, 0, 0, 1, 1, 2]
H_o = observed_heterozygosity(geno)  # Returns 0.333
```
"""
function observed_heterozygosity(genotypes::AbstractVector{<:Integer})
    valid_geno = filter(g -> g >= 0, genotypes)
    n = length(valid_geno)

    if n == 0
        return NaN
    end

    n_het = count(==(1), valid_geno)
    return n_het / n
end

"""
    allele_count(genotypes::AbstractVector{<:Integer}) -> NamedTuple

Count the number of each allele in the sample.

# Arguments
- `genotypes`: Vector of genotype codes (0=AA, 1=Aa, 2=aa)

# Returns
Named tuple with counts of reference (A) and alternative (a) alleles

# Reference
Xu (2022), Section 1.2
"""
function allele_count(genotypes::AbstractVector{<:Integer})
    valid_geno = filter(g -> g >= 0, genotypes)
    n = length(valid_geno)

    # Count alternative alleles (minor in additive coding)
    n_alt = sum(valid_geno)
    n_ref = 2n - n_alt

    return (n_ref=n_ref, n_alt=n_alt, n_total=2n)
end

"""
    allele_frequency_matrix(G::AbstractMatrix{<:Integer}; byrow::Bool=true) -> Vector{Float64}

Calculate allele frequencies for each marker in a genotype matrix.

# Arguments
- `G`: Genotype matrix
- `byrow`: If true, markers are in rows; if false, markers are in columns

# Returns
Vector of minor allele frequencies for each marker

# Reference
Xu (2022), Chapter 13: Genomic Selection
"""
function allele_frequency_matrix(G::AbstractMatrix{<:Integer}; byrow::Bool=true)
    if byrow
        n_markers = size(G, 1)
        mafs = zeros(n_markers)
        for i in 1:n_markers
            mafs[i] = minor_allele_frequency(G[i, :])
        end
    else
        n_markers = size(G, 2)
        mafs = zeros(n_markers)
        for j in 1:n_markers
            mafs[j] = minor_allele_frequency(G[:, j])
        end
    end
    return mafs
end

"""
    frequency_spectrum(genotypes::AbstractMatrix{<:Integer};
                       bins::Int=20) -> NamedTuple

Calculate the site frequency spectrum from multi-locus genotype data.

# Arguments
- `genotypes`: Matrix of genotypes (individuals × loci)
- `bins`: Number of bins for the frequency histogram

# Returns
Named tuple with:
- `frequencies`: Minor allele frequencies for all loci
- `histogram`: Binned frequency spectrum
- `bin_edges`: Edges of histogram bins

# Mathematical Background
The site frequency spectrum describes the distribution of allele
frequencies across loci and provides information about:
- Population history (bottlenecks, expansion)
- Selection (excess of rare/common variants)
- Demographic events

# Reference
Xu (2022), Chapter 2: Population Genetics Theory
"""
function frequency_spectrum(genotypes::AbstractMatrix{<:Integer}; bins::Int=20)
    n_loci = size(genotypes, 2)
    mafs = zeros(n_loci)

    for j in 1:n_loci
        mafs[j] = minor_allele_frequency(genotypes[:, j])
    end

    # Create histogram
    bin_edges = range(0, 0.5, length=bins+1)
    histogram = zeros(Int, bins)

    for maf in mafs
        if !isnan(maf) && maf <= 0.5
            bin_idx = min(bins, max(1, ceil(Int, maf * 2 * bins)))
            histogram[bin_idx] += 1
        end
    end

    return (frequencies=mafs, histogram=histogram, bin_edges=collect(bin_edges))
end
