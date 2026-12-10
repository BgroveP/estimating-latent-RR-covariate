"""
RandomRegressionCovariates

Simultaneous estimation of the environmental covariates and the parameters of a
genomic random regression model on stratified (grouped) data.

Model, for group j and individual i:

    y_ij = μ_j + φ(x_j)' a_i + e_ij,   vec(A) ~ N(0, K ⊗ Σ),   e_ij ~ N(0, σ²_e)

where φ is a Legendre basis and the group covariates x are unknown.

# Main functions
- `fit_rrc` — REML estimation of x, Σ, σ²_e and group means, with BLUP of the
  coefficients; handles missing records; x can instead be fixed with `xlocs`
- `sim_phen` — simulate phenotypes with genotype-by-environment interaction
- `grm` — genomic relationship matrix from centered genotypes

# Example
```julia
using RandomRegressionCovariates, LinearAlgebra

sim = sim_phen(g=10, o=3, n=500, m=1000, h2=0.5)
fit = fit_rrc(sim.phenotypes, 3; K = grm(sim.Z) + 1e-4I)
fit.x                     # estimated covariate per group
```
"""
module RandomRegressionCovariates

using CSV
using DataFrames
using DelimitedFiles
using Distributions
using LegendrePolynomials
using LinearAlgebra
using NLopt
using Random
using Statistics

include("utils.jl")
include("simulate.jl")
include("fit.jl")

export
    # Model fitting
    fit_rrc,
    fit_multitrait,
    grm,
    legendre_design,
    # Simulation
    sim_phen,
    sim_cov,
    sim_covar,
    sim_M,
    center_M,
    group_xlocs,
    pc1_scores,
    pc_scores,
    write_simulation,
    read_simulation,
    # Utilities
    cov2cor,
    normalize_covariate,
    polynomial_design,
    expand_covariate,
    safe_inv,
    check_singular

end # module
