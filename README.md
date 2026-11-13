# RandomRegressionCovariates.jl

A Julia package for simultaneous estimation of covariates and genetic merits
in random regression models on stratified data.

## Background

Random regression models are lower-rank alternatives to multi-trait models. In cases
like random regression survival models and genotype-environment (GxE) models, the
covariate is typically predefined (e.g., parity number). This package develops a
framework for **learning the covariate from the data** simultaneously with the
genetic merits.

The motivating application comes from sow survival analysis, where survival to
adjacent parities is more strongly correlated than distant ones. However, when the
life cycle is stratified differently (e.g., lactation vs. gestation periods), the
chronological ordering may not correspond to the genetic correlation structure.
This package estimates an underlying covariate that best explains the observed
genetic correlation pattern.

## Quick Start

```bash
# Run the full pipeline (simulate + estimate + compare)
julia --project=. scripts/run_all.jl

# Or step by step:
julia --project=. scripts/01_simulate.jl --ngroups=20 --nsamples=100 --h2=0.25
julia --project=. scripts/03_estimate_reml_umap.jl --method=umap --niterations=30
julia --project=. scripts/03_estimate_reml_umap.jl --method=pca --niterations=30
julia --project=. scripts/05_estimate_nlopt.jl --objective=projection --niterations=5
julia --project=. scripts/06_estimate_reml_joint.jl --ngroups=20 --nsamples=100

# Fastest demo (small dataset, PCA method):
julia --project=. scripts/quickstart.jl

# Run tests:
julia --project=. -e 'using Pkg; Pkg.test()'
```

## Package Structure

```
├── src/                              # Core Julia module
│   ├── RandomRegressionCovariates.jl # Module entry point
│   ├── simulate.jl                   # Data simulation
│   ├── model.jl                      # REML model fitting (via R lme4)
│   ├── covariate.jl                  # Covariate estimation (PCA, MDS, UMAP, grid, random, AOS)
│   ├── nlopt.jl                      # NLopt optimization with custom objective functions
│   ├── logllopt.jl                   # Joint REML: estimate x, fixed & random effects simultaneously
│   └── utils.jl                      # Utilities (cov2cor, normalize, polynomial design)
├── scripts/                          # Runnable pipeline scripts
│   ├── quickstart.jl                 # Fast demo (single script)
│   ├── 01_simulate.jl                # Step 1: Simulate phenotypes
│   ├── 02_estimate_reml_grid.jl      # Step 2: Grid search covariate estimation
│   ├── 03_estimate_reml_umap.jl      # Step 3: UMAP/PCA/MDS covariate estimation
│   ├── 04_ols_baseline.jl            # OLS baseline demonstration
│   ├── 05_estimate_nlopt.jl          # NLopt optimization covariate estimation
│   ├── 06_estimate_reml_joint.jl     # Joint REML: single-step x + effects estimation
│   ├── run_all.jl                    # Run the full pipeline
│   └── REML.R                        # Standalone R script for REML fitting
├── test/
│   └── runtests.jl                   # Unit tests
├── data/
│   ├── raw/                          # Simulated input data
│   └── output/                       # Analysis results
├── plots/                            # Generated figures
├── Project.toml                      # Julia dependencies
├── Manifest.toml                     # Julia dependency lock file
└── README.md                         # This file
```

## Covariate Estimation Methods

| Method | Function | Description |
|--------|----------|-------------|
| PCA | `estimate_covariate_pca` | First principal component of predicted breeding values |
| MDS | `estimate_covariate_mds` | Multidimensional scaling on covariance structure |
| UMAP | `estimate_covariate_umap` | UMAP with sign-aligned averaging across runs |
| Random | `estimate_covariate_random` | Random initialization in [-1, 1] |
| Random Sample | `estimate_covariate_randsample` | Random search maximizing correlation matrix determinant |
| AOS | `estimate_covariate_aos` | Alternating optimization (PCA-based single step) |
| Grid Search | `estimate_covariate_gridsearch` | Grid search over log-likelihood |
| NLopt (global) | `estimate_covariate_nlopt` | NLopt global optimization (GN_MLSL) |
| NLopt (local) | `estimate_covariate_nlopt_local` | NLopt local refinement (LN_COBYLA) |
| **Joint REML** | `logllopt` / `fit_reml_joint` | Single-step REML: optimizes x, G, σ²_e simultaneously |

### NLopt Objective Functions

| Objective | Function | Description |
|-----------|----------|-------------|
| `:covmatch` | `nlopt_objective_covmatch` | Match implied covariance to observed (variance + correlation) |
| `:llik` | `nlopt_objective_llik` | Gaussian log-likelihood of group means |
| `:llik_scales` | `nlopt_objective_llik_scales` | Log-likelihood with explicit genetic/residual scale parameters |
| `:projection` | `nlopt_objective_projection` | Log-likelihood using projection matrix T = X(X'X)^{-1}X' |
| `:residual_adj` | `nlopt_objective_residual_adj` | Log-likelihood with residual-adjusted diagonal |

## Using the Module

```julia
using RandomRegressionCovariates

# Simulate data
sim = simulate_phenotypes(ngroups=20, order=4, nsamples=100, h2=0.25)

# Fit with true covariates (baseline)
result = fit_reml(sim.phenotypes, sim.xlocs, 4)

# Estimate covariates iteratively
x = estimate_covariate_random(20)
for i in 1:10
    result = fit_reml(sim.phenotypes, x, 4)
    a = predict_breeding_values(result.X, result.u)
    sim.phenotypes.a = a
    x = estimate_covariate_pca(sim.phenotypes, :a, 20)
end
```

## Dependencies

- **Julia 1.12+** with packages in `Project.toml` (CSV, DataFrames, Distributions,
  UMAP, MultivariateStats, NLopt, Plots, RCall, etc.)
- **R** with packages: `lme4`, `tidyverse`, `data.table` (required by RCall for REML fitting)

## Method Overview

1. **Simulate** phenotypes from a random regression model with known covariates
2. **Fit** a random regression model (REML via R's lme4) to predict breeding values
3. **Infer** the covariate from the predicted breeding values using dimensionality
   reduction (PCA, MDS, UMAP), random search, or NLopt optimization
4. **Iterate**: Refit the model with the estimated covariate, re-infer, repeat
5. **Evaluate**: Compare breeding value accuracy and covariate correlation against truth

### Key Design Decisions

- Covariates are normalized to [-1, 1] for identifiability
- UMAP sign flipping is handled by averaging with alignment across iterations
- The module separates simulation, model fitting, and covariate estimation for reusability
- NLopt provides global optimization with multiple objective function options

## Known Challenges

- Only accounts for correlation structure, not variance sizes
- Similar variances may make polynomial terms less important when |x| < 1
- Would be more realistic to simulate from a true multi-trait model
- Covariate sign can flip between iterations (handled by alignment)
