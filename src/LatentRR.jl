"""
    LatentRR

Random regression on estimated (latent) environmental covariates with GEM.jl,
on data simulated with AlphaSimR.

- `load_dataset(dir)`: read a data set written by `workflow/scripts/simulate.R`
- `MethodSpec`: what to fit (model, mode, covariate, order, relationship, ...)
- `fit_method(ds, spec)`: fit with GEM; returns a [`FitResult`](@ref) with
  predicted genetic values for every animal in every environment
- `evaluate(ds, fit)`: accuracy of the predictions against the true values
"""
module LatentRR

using CSV
using DataFrames
using GEM
using JSON
using LinearAlgebra
using Printf
using Random
using Statistics

export Dataset, load_dataset, load_genotypes
export MethodSpec, FitResult, fit_method, write_fit, read_fit
export evaluate
export pca_covariate, true_covariate, scale_covariate, env_covariance

include("data.jl")
include("methods.jl")
include("gem.jl")
include("evaluate.jl")

end
