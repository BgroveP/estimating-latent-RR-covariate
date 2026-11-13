using DataFrames
using LinearAlgebra
using NLopt
using Statistics

"""
    nlopt_objective_covmatch(x, K, norder)

Objective function 1: Match covariance structure.
Minimize the squared difference between the implied covariance K_hat = X*Σ*X'
and the observed covariance K, combining variance and correlation matching.
Returns a scalar to minimize (lower is better).
"""
function nlopt_objective_covmatch(x::Vector, K::AbstractMatrix, norder::Int)
    X = zeros(length(x), norder)
    X[:, 2] = x
    X[:, 2] .-= minimum(X[:, 2])
    rng = maximum(X[:, 2]) - minimum(X[:, 2])
    if rng > 0
        X[:, 2] = 2 .* X[:, 2] ./ rng
    end
    X[:, 2] = X[:, 2] .- 1
    for i in 1:norder
        X[:, i] = X[:, 2] .^ (i - 1)
    end

    Xhat = X' * X
    if check_singular(Xhat)
        return Inf
    end
    Σ_hat = inv(Xhat) * X' * K * X * inv(Xhat)
    if check_singular(Σ_hat)
        return Inf
    end
    K_hat = X * Σ_hat * X'
    n = size(K_hat, 1)
    K_adj = K_hat .+ Diagonal(fill(mean(diag(K) .- diag(K_hat)), n))
    optpar = mean((K_adj .- K) .^ 2) * mean((cov2cor(K_adj) .- cov2cor(K)) .^ 2)
    return optpar
end

"""
    nlopt_objective_llik(x, K, r, norder)

Objective function 2: Gaussian log-likelihood.
Maximize the log-likelihood of group means under the implied covariance structure.
Returns the negative log-likelihood (to minimize).
"""
function nlopt_objective_llik(x::Vector, K::AbstractMatrix, r::AbstractVector, norder::Int)
    X = zeros(length(x), norder)
    X[:, 2] = x
    for i in 1:norder
        X[:, i] = X[:, 2] .^ (i - 1)
    end

    Xhat = X' * X
    if check_singular(Xhat)
        return Inf
    end
    Σ_hat = inv(Xhat) * X' * K * X * inv(Xhat)
    if check_singular(Σ_hat)
        return Inf
    end
    K_hat = X * Σ_hat * X'
    n = size(K_hat, 1)
    K_hat = K_hat .+ Diagonal(fill(mean(diag(K) .- diag(K_hat)) ./ mean(diag(K)), n))
    if det(K_hat) <= 0.0 || any(isnan.(K_hat)) || any(isinf.(K_hat))
        return Inf
    end
    r_proj = X * inv(Xhat) * X' * r
    return 1 / 2 * logdet(K_hat) + 1 / 2 * r_proj' * inv(K_hat) * r_proj
end

"""
    nlopt_objective_llik_scales(x, K, r, norder)

Objective function 3: Log-likelihood with scale parameters.
The last two elements of x are scale factors for genetic and residual variance.
Maximize the log-likelihood with explicit variance components.
Returns the negative log-likelihood (to minimize).
"""
function nlopt_objective_llik_scales(x::Vector, K::AbstractMatrix, r::AbstractVector, norder::Int)
    xrange = 1:(length(x) - 2)
    gscale = x[end-1]
    rscale = x[end]
    X = zeros(length(xrange), norder)
    X[:, 2] = x[xrange]
    for i in 1:norder
        X[:, i] = X[:, 2] .^ (i - 1)
    end

    Xhat = X' * X
    if check_singular(Xhat)
        return Inf
    end

    n = size(K, 1)
    I_mat = Matrix{Float64}(I, n, n)
    G = gscale .* X * inv(Xhat) * X' * (K .- rscale .* I_mat) * X * inv(Xhat) * X'
    K_hat = G .+ Diagonal(fill(rscale, n))
    if det(K_hat) <= 0.0 || any(isnan.(K_hat)) || any(isinf.(K_hat))
        return Inf
    end
    return 1 / 2 * logdet(K_hat) + 1 / 2 * r' * inv(K_hat) * r
end

"""
    nlopt_objective_projection(x, K, r, norder)

Objective function 4: Log-likelihood using projection matrix T = X*(X'X)^{-1}*X'.
Uses the hat matrix to project the observed covariance and compute the likelihood.
Returns the negative log-likelihood (to minimize).
"""
function nlopt_objective_projection(x::Vector, K::AbstractMatrix, r::AbstractVector, norder::Int)
    X = zeros(length(x), norder)
    X[:, 2] = x
    for i in 1:norder
        X[:, i] = X[:, 2] .^ (i - 1)
    end

    Xhat = X' * X
    if check_singular(Xhat)
        return Inf
    end
    T = X * inv(Xhat) * X'
    mu = T * r

    K_hat = T * K * T'
    n = size(K_hat, 1)
    K_hat = K_hat .+ Diagonal(fill(mean(diag(K) .- diag(K_hat)), n))
    if check_singular(K_hat)
        return Inf
    end
    return 1 / 2 * logdet(K_hat) + 1 / 2 * (r .- mu)' * inv(K_hat) * (r .- mu)
end

"""
    nlopt_objective_residual_adj(x, K, r, norder)

Objective function 5: Log-likelihood with residual-adjusted covariance.
Projects the covariance through T, then adjusts the diagonal using the
complement of the projection (I - T*T').
Returns the negative log-likelihood (to minimize).
"""
function nlopt_objective_residual_adj(x::Vector, K::AbstractMatrix, r::AbstractVector, norder::Int)
    X = zeros(length(x), norder)
    X[:, 2] = x
    for i in 1:norder
        X[:, i] = X[:, 2] .^ (i - 1)
    end

    Xhat = X' * X
    if check_singular(Xhat)
        return Inf
    end
    T = X * inv(Xhat) * X'
    K_hat = T * K * T'
    n = size(K_hat, 1)
    I_mat = Matrix{Float64}(I, n, n)
    K_hat = K_hat .+ (I_mat .- T * T') .* mean(diag(K) .- diag(K_hat)) ./ mean(diag(I_mat .- T * T'))
    if check_singular(K_hat)
        return Inf
    end
    return 1 / 2 * logdet(K_hat) + 1 / 2 * r' * inv(K_hat) * r
end

"""
    estimate_covariate_nlopt(K, r, norder, ngroups, x0;
                               objective=:projection, maxtime=300.0)

Estimate covariates using NLopt global optimization.

# Arguments
- `K`: observed covariance matrix (ngroups x ngroups)
- `r`: vector of group means (length ngroups)
- `norder`: polynomial order for the random regression
- `ngroups`: number of groups
- `x0`: initial covariate vector (length ngroups)
- `objective`: which objective function to use (:covmatch, :llik, :llik_scales, :projection, :residual_adj)
- `maxtime`: maximum optimization time in seconds

# Returns
NamedTuple with estimated covariates `x`, objective value `f`, and return code `ret`.
"""
function estimate_covariate_nlopt(K::AbstractMatrix, r::AbstractVector, norder::Int,
                                   ngroups::Int, x0::AbstractVector;
                                   objective::Symbol=:projection,
                                   maxtime::Float64=300.0)
    x0 = Float64.(x0)

    if objective == :covmatch
        obj_fn = (x, grad) -> nlopt_objective_covmatch(x, K, norder)
        opt = NLopt.Opt(:GN_MLSL, ngroups)
        NLopt.lower_bounds!(opt, fill(-1.0, ngroups))
        NLopt.upper_bounds!(opt, fill(1.0, ngroups))
        NLopt.min_objective!(opt, obj_fn)
    elseif objective == :llik
        obj_fn = (x, grad) -> nlopt_objective_llik(x, K, r, norder)
        opt = NLopt.Opt(:GN_MLSL, ngroups)
        NLopt.lower_bounds!(opt, fill(-1.0, ngroups))
        NLopt.upper_bounds!(opt, fill(1.0, ngroups))
        NLopt.min_objective!(opt, obj_fn)
    elseif objective == :llik_scales
        # Extra parameters for scales
        nparams = ngroups + 2
        obj_fn = (x, grad) -> nlopt_objective_llik_scales(x, K, r, norder)
        opt = NLopt.Opt(:GN_MLSL, nparams)
        lb = vcat(fill(-1.0, ngroups), [0.0, 0.0])
        ub = vcat(fill(1.0, ngroups), [Inf, Inf])
        NLopt.lower_bounds!(opt, lb)
        NLopt.upper_bounds!(opt, ub)
        NLopt.min_objective!(opt, obj_fn)
        x0 = vcat(x0, [1.0, 1.0])
    elseif objective == :projection
        obj_fn = (x, grad) -> nlopt_objective_projection(x, K, r, norder)
        opt = NLopt.Opt(:GN_MLSL, ngroups)
        NLopt.lower_bounds!(opt, fill(-1.0, ngroups))
        NLopt.upper_bounds!(opt, fill(1.0, ngroups))
        NLopt.min_objective!(opt, obj_fn)
    elseif objective == :residual_adj
        obj_fn = (x, grad) -> nlopt_objective_residual_adj(x, K, r, norder)
        opt = NLopt.Opt(:GN_MLSL, ngroups)
        NLopt.lower_bounds!(opt, fill(-1.0, ngroups))
        NLopt.upper_bounds!(opt, fill(1.0, ngroups))
        NLopt.min_objective!(opt, obj_fn)
    else
        error("Unknown objective: $objective. Choose from: :covmatch, :llik, :llik_scales, :projection, :residual_adj")
    end

    NLopt.xtol_abs!(opt, 1.0)
    opt.maxtime = maxtime

    fmin, x_opt, ret = NLopt.optimize(opt, x0)

    # Extract covariate values (exclude scale params if present)
    x_cov = objective == :llik_scales ? x_opt[1:ngroups] : x_opt
    x_cov = normalize_covariate(x_cov)

    return (x=x_cov, f=fmin, ret=ret)
end

"""
    estimate_covariate_nlopt_local(K, r, norder, ngroups, x0;
                                     objective=:projection, maxtime=300.0)

Local optimization refinement using NLopt (COBYLA).
Use after global optimization for fine-tuning.
"""
function estimate_covariate_nlopt_local(K::AbstractMatrix, r::AbstractVector, norder::Int,
                                         ngroups::Int, x0::AbstractVector;
                                         objective::Symbol=:projection,
                                         maxtime::Float64=300.0)
    x0 = Float64.(x0)

    if objective == :covmatch
        obj_fn = (x, grad) -> nlopt_objective_covmatch(x, K, norder)
    elseif objective == :llik
        obj_fn = (x, grad) -> nlopt_objective_llik(x, K, r, norder)
    elseif objective == :projection
        obj_fn = (x, grad) -> nlopt_objective_projection(x, K, r, norder)
    elseif objective == :residual_adj
        obj_fn = (x, grad) -> nlopt_objective_residual_adj(x, K, r, norder)
    else
        error("Local optimization not supported for objective: $objective")
    end

    opt = NLopt.Opt(:LN_COBYLA, ngroups)
    NLopt.lower_bounds!(opt, fill(-1.0, ngroups))
    NLopt.upper_bounds!(opt, fill(1.0, ngroups))
    NLopt.min_objective!(opt, obj_fn)
    NLopt.xtol_abs!(opt, 1e-8)
    opt.maxtime = maxtime

    fmin, x_opt, ret = NLopt.optimize(opt, x0)
    x_opt = normalize_covariate(x_opt)

    return (x=x_opt, f=fmin, ret=ret)
end
