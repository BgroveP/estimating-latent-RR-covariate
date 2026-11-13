"""
RandomRegressionCovariates

A Julia module for simultaneous estimation of model parameters and covariates
for random regression models on stratified data.

# Workflow
1. Simulate data with `simulate_phenotypes` / `write_simulation`
2. Estimate covariates using methods in `covariate.jl` (PCA, MDS, UMAP, grid search, random sampling, AOS)
   or `nlopt.jl` (NLopt global/local optimization with custom objective functions)
3. Fit random regression models with `fit_reml`
4. Evaluate accuracy with `compute_accuracy` / `compute_covariate_accuracy`

# Covariate Estimation Methods
- `estimate_covariate_pca` — PCA on predicted breeding values
- `estimate_covariate_mds` — MDS on covariance structure
- `estimate_covariate_umap` — UMAP with sign-aligned averaging
- `estimate_covariate_random` — random initialization
- `estimate_covariate_randsample` — random sampling with determinant criterion
- `estimate_covariate_aos` — alternating optimization (PCA-based)
- `estimate_covariate_gridsearch` — grid search over log-likelihood
- `estimate_covariate_nlopt` — NLopt global optimization
- `estimate_covariate_nlopt_local` — NLopt local refinement
- `logllopt` / `fit_reml_joint` — **joint REML estimation** of covariates x,
  fixed effects, random effects, and variance components via alternating optimization
- `logllopt_simultaneous` / `fit_reml_simultaneous` — **joint REML estimation**
  with all parameters optimized simultaneously in a single NLopt call
- `fit_reml_known_x` — **REML with known covariates** (oracle baseline):
  optimizes variance components only, with x held fixed at true values

All pure-Julia REML methods model V = X_g G X_g' + σ²_e Ψ: `Psi` gives the
between-trait residual covariance structure with only the scale σ²_e
estimated (default: Ψ = I), and `estimate_R=true` instead ESTIMATES the
residual covariance, with Ψ a correlation matrix optimized together with the
remaining variance components.

# Example
```julia
using RandomRegressionCovariates

# Simulate
sim = simulate_phenotypes(ngroups=20, order=4, nsamples=100, h2=0.25)
write_simulation(sim)

# Read back
data = read_simulation("data/raw")

# Fit with true covariates (baseline)
result = fit_reml(data.phenotypes, data.truex, 4)
a = predict_breeding_values(result.X, result.u)
Xtrue, _ = prepare_design(data.phenotypes, data.truex, 4)
atrue = predict_breeding_values(Xtrue, data.trueu')
println("Accuracy with true covariates: ", compute_accuracy(atrue, a))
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

# Needed only by the legacy estimators (covariate.jl, logllopt.jl)
using MultivariateStats
using Printf
using UMAP

# Core files (no external deps beyond stdlib + CSV/DataFrames/etc.)
include("utils.jl")
include("simulate.jl")
include("covariate.jl")

# NLopt-based covariate estimation (requires NLopt)
include("nlopt.jl")

# Joint REML estimation of covariates, fixed effects, and random effects
include("logllopt.jl")

# Model fitting requires RCall (R + lme4)
include("model.jl")

# Single entry point: REML estimation of x, Σ, σ²_e, group means and BLUPs
include("fit.jl")

# Re-export key functions
export
    # Model fitting
    fit_rrc,
    grm,
    legendre_design,
    # Simulation
    simulate_genetic_covariance,
    simulate_covariates,
    simulate_phenotypes,
    write_simulation,
    read_simulation,
    # Utilities
    cov2cor,
    normalize_covariate,
    polynomial_design,
    expand_covariate,
    safe_inv,
    check_singular,
    # Model
    prepare_design,
    fit_reml,
    predict_breeding_values,
    compute_accuracy,
    compute_covariate_accuracy,
    # Covariate estimation
    estimate_covariate_pca,
    estimate_covariate_mds,
    estimate_covariate_umap,
    estimate_covariate_random,
    estimate_covariate_gridsearch,
    estimate_covariate_randsample,
    estimate_covariate_aos,
    unflip_covariates,
    average_covariate,
    # NLopt optimization
    nlopt_objective_covmatch,
    nlopt_objective_llik,
    nlopt_objective_llik_scales,
    nlopt_objective_projection,
    nlopt_objective_residual_adj,
    estimate_covariate_nlopt,
    estimate_covariate_nlopt_local,
    # Joint REML estimation
    PhenotypeMatrix,
    build_phenotype_matrix,
    n_params,
    reml_nll,
    unpack_params,
    pack_params,
    predict_blup,
    fit_reml_joint,
    fit_reml_simultaneous,
    fit_reml_known_x,
    logllopt,
    logllopt_simultaneous

end # module
