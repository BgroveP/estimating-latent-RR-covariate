"""
    GEMBench

Benchmark of GEM.jl against DMU on data simulated with AlphaSimR.

- `load_dataset(dir)`: read a data set written by `workflow/scripts/simulate.R`
- `MethodSpec`: what to fit (software, model, mode, covariate, order, ...)
- `fit_method(ds, spec)`: fit with GEM or DMU; returns a [`FitResult`](@ref)
  with predicted genetic values for every animal in every environment
- `evaluate(ds, fit)`: accuracy of the predictions against the true values
"""
module GEMBench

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
export evaluate, compare_fits
export pca_covariate, scale_covariate, env_covariance

include("data.jl")
include("methods.jl")
include("gem.jl")
include("dmu.jl")
include("evaluate.jl")

end
