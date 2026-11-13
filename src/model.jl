using CSV
using DataFrames
using DelimitedFiles
using LinearAlgebra
using RCall
using Statistics

"""
    prepare_design(phen, x_per_group, order)

Add polynomial covariate columns to the phenotype DataFrame and return
the design matrix X and the updated DataFrame.
"""
function prepare_design(phen::DataFrame, x_per_group::AbstractVector, order::Int)
    ngroups = length(unique(phen.group))
    nsamples = Int(nrow(phen) / ngroups)

    phen = copy(phen)
    phen.x0 = ones(nrow(phen))
    phen.x = repeat(x_per_group, inner = nsamples)
    for i in 2:(order-1)
        phen[!, Symbol("x$i")] = phen.x .^ i
    end
    phen.group = string.(phen.group)
    phen.individual = string.(phen.individual)

    X = Array(phen[:, 4:end])
    return X, phen
end

"""
    fit_reml(phen, x_per_group, order; fixed_group=true)

Fit a random regression model using R's lme4 via RCall.
Writes the phenotype data and covariate design to temporary files,
then calls R to fit the model.

Returns a NamedTuple with predicted random effects (u), residuals,
sigma (residual std), fixed effects (mu), covariance matrix, and log-likelihood.
"""
function fit_reml(phen::DataFrame, x_per_group::AbstractVector, order::Int;
                  fixed_group::Bool=true)
    ngroups = length(unique(phen.group))
    nsamples = Int(nrow(phen) / ngroups)

    # Write temporary files for R
    phen_file = tempname() * "_phen.csv"
    xloc_file = tempname() * "_xloc.csv"
    X, phen_prepared = prepare_design(phen, x_per_group, order)
    CSV.write(phen_file, phen)
    writedlm(xloc_file, X)

    # Build R formula string in Julia
    xterms = join(["x$i" for i in 1:(order-1)], " + ")
    fixed_part = fixed_group ? "0 + group" : "1"
    formula_str = "y ~ $(fixed_part) + ($(xterms)|individual)"

    R"""
    library(lme4)
    library(tidyverse)
    library(data.table)

    phen = fread($(phen_file))
    truex = fread($(xloc_file)) %>% data.matrix

    phen %<>%
        mutate(x0 = 1) %>%
        mutate(group = paste(group),
               individual = paste(individual))

    # Add polynomial columns dynamically
    for (i in 1:(ncol(truex)-1)) {
        phen[[paste0("x", i)]] = truex[, i+1]
    }

    lmod = lmer(as.formula($(formula_str)), data = phen)
    u = ranef(lmod)$individual
    res = sigma(lmod)
    mu = fixef(lmod)
    residuals_vec = residuals(lmod)
    llik = deviance(lmod)
    covmat = VarCorr(lmod)$individual
    """

    u = @rget u
    res = @rget res
    mu = @rget mu
    residuals_vec = @rget residuals_vec
    llik = @rget llik
    covmat = @rget covmat

    rm(phen_file, force=true)
    rm(xloc_file, force=true)

    return (
        u = Array(u),
        residual_sigma = res,
        fixed_effects = mu,
        residuals = residuals_vec,
        loglik = llik,
        covmat = covmat,
        X = X,
        phen = phen_prepared,
        nsamples = nsamples,
        ngroups = ngroups
    )
end

"""
    predict_breeding_values(X, u, ngroups)

Calculate per-observation breeding values from design matrix and random effects.
Returns a vector of predicted genetic merits (a).
"""
function predict_breeding_values(X::AbstractMatrix, u::AbstractMatrix, ngroups::Int)
    return diag(X * vcat(repeat([u], ngroups)...)')
end

"""
    predict_breeding_values(X, u_coefs)

Calculate per-observation breeding values from design matrix and random effects coefficients.
`u_coefs` is (order × nsamples), `X` is (nsamples*ngroups × order).
Data must be **group-major**: all individuals in group 1 first, then group 2, etc.
This matches the ordering produced by `simulate_phenotypes` and `prepare_design`.
"""
function predict_breeding_values(X::AbstractMatrix, u_coefs::AbstractMatrix)
    # u_coefs is (order × nsamples), X is (nsamples*ngroups × order)
    # Expand u_coefs to (order × nsamples*ngroups) by repeating per group
    ngroups = size(X, 1) ÷ size(u_coefs, 2)
    U_expanded = hcat(repeat([u_coefs], ngroups)...)
    return diag(X * U_expanded)
end

"""
    compute_accuracy(atrue, a)

Compute correlation between true and predicted breeding values.
"""
function compute_accuracy(atrue::AbstractVector, a::AbstractVector)
    return cor(atrue, a)
end

"""
    compute_covariate_accuracy(truex, estimated_x)

Compute absolute correlation between true and estimated covariates.
"""
function compute_covariate_accuracy(truex::AbstractVector, estimated_x::AbstractVector)
    return abs(cor(truex, estimated_x))
end
