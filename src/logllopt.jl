using DataFrames
using LinearAlgebra
using NLopt
using Statistics

# ── Sufficient statistics ──────────────────────────────────────────────

"""
    PhenotypeMatrix

Pre-computed sufficient statistics from a balanced phenotype DataFrame.
Stores the phenotype matrix Y (ngroups × nsamples) and derived quantities
needed for efficient REML computation.

# Fields
- `Y`: ngroups × nsamples matrix of phenotypes (rows = groups, columns = individuals)
- `ngroups`: number of groups
- `nsamples`: number of individuals per group
- `s`: group sums (ngroups vector)
- `YtY`: Y * Y' (ngroups × ngroups scatter matrix)
- `group_labels`: unique group labels in order
- `individual_labels`: unique individual labels in order
"""
struct PhenotypeMatrix
    Y::Matrix{Float64}
    ngroups::Int
    nsamples::Int
    s::Vector{Float64}
    YtY::Matrix{Float64}
    group_labels::Vector
    individual_labels::Vector
end

"""
    build_phenotype_matrix(data, p, v)

Build a PhenotypeMatrix from a long-format DataFrame.
Assumes a balanced design: every individual appears in every group.

# Arguments
- `data`: DataFrame with columns for phenotype, group, and individual
- `p`: Symbol naming the phenotype column
- `v`: Symbol naming the group column (default: `:group`)
- `ind`: Symbol naming the individual column (default: `:individual`)
"""
function build_phenotype_matrix(data::DataFrame, p::Symbol, v::Symbol=:group;
                                 ind::Symbol=:individual)
    group_labels = unique(data[!, v])
    individual_labels = unique(data[!, ind])
    ngroups = length(group_labels)
    nsamples = length(individual_labels)

    gidx = Dict(g => i for (i, g) in enumerate(group_labels))
    iidx = Dict(ind => i for (i, ind) in enumerate(individual_labels))

    Y = zeros(ngroups, nsamples)
    for row in eachrow(data)
        gi = gidx[row[v]]
        ii = iidx[row[ind]]
        Y[gi, ii] = row[p]
    end

    s = Y * ones(nsamples)
    YtY = Y * Y'

    return PhenotypeMatrix(Y, ngroups, nsamples, s, YtY, group_labels, individual_labels)
end

# ── Parameter packing / unpacking ──────────────────────────────────────

"""
    n_params(ngroups, o)

Number of free parameters: ngroups (x values) + o(o+1)/2 (Cholesky of G) + 1 (log σ²_e).
"""
n_params(ngroups::Int, o::Int) = ngroups + o * (o + 1) ÷ 2 + 1

"""
    unpack_params(params, ngroups, o)

Unpack the parameter vector into (x, L_G, log_sigma2_e).

The Cholesky factor L_G is lower triangular with:
- Diagonal elements: exp(raw) to ensure positivity
- Off-diagonal elements: raw values (unconstrained)

So G = L_G * L_G' is always symmetric positive definite.
"""
function unpack_params(params::AbstractVector, ngroups::Int, o::Int)
    # Covariate values (normalized to [-1, 1])
    x = normalize_covariate(params[1:ngroups])

    # Cholesky factor of G (o × o lower triangular)
    L = zeros(o, o)
    idx = ngroups + 1
    for j in 1:o
        for i in j:o
            if i == j
                L[i, j] = exp(params[idx])  # diagonal: exp ensures positivity
            else
                L[i, j] = params[idx]       # off-diagonal: unconstrained
            end
            idx += 1
        end
    end

    # Residual variance (log scale)
    log_sigma2_e = params[end]

    return (x=x, L_G=L, log_sigma2_e=log_sigma2_e)
end

"""
    pack_params(x, L_G, log_sigma2_e, ngroups, o)

Pack (x, L_G, log_sigma2_e) into a parameter vector.
Inverse of `unpack_params`.
"""
function pack_params(x::AbstractVector, L_G::AbstractMatrix, log_sigma2_e::Real,
                     ngroups::Int, o::Int)
    params = Vector{Float64}(undef, n_params(ngroups, o))
    params[1:ngroups] = x
    idx = ngroups + 1
    for j in 1:o
        for i in j:o
            if i == j
                params[idx] = log(L_G[i, j])
            else
                params[idx] = L_G[i, j]
            end
            idx += 1
        end
    end
    params[end] = log_sigma2_e
    return params
end

# ── REML log-likelihood ────────────────────────────────────────────────

"""
    _residual_matrix(Psi, ngroups)

Materialize the residual structure matrix Ψ as a concrete ngroups × ngroups
matrix (a UniformScaling `I` becomes the identity matrix).
"""
function _residual_matrix(Psi, ngroups::Int)
    return Psi isa UniformScaling ? Matrix(Psi, ngroups, ngroups) : Matrix(Psi)
end

"""
    _psi_nfree(ngroups)

Number of free parameters of the correlation-matrix parameterization
`_psi_from_params`: the strictly lower-triangular entries,
ngroups*(ngroups-1)/2.
"""
_psi_nfree(ngroups::Int) = ngroups * (ngroups - 1) ÷ 2

"""
    _psi_from_params(psi_params, ngroups)

Build a correlation matrix Ψ (unit diagonal, positive definite) from the
free strictly lower-triangular entries, via the row-normalized Cholesky
factorization Ψ = L L': L[1,1] = 1 and every row of L has unit norm,
L[j,j] = sqrt(1 - Σ_{k<j} L[j,k]²). This is a bijection onto the PD
correlation matrices (Rapisarda et al. factorization).

The residual diagonal is clamped at 1e-6, so Ψ is always PD; keep the
parameters within `_psi_bounds` to stay away from the (near-singular)
boundary.
"""
function _psi_from_params(psi_params::AbstractVector, ngroups::Int)
    L = Matrix{Float64}(I, ngroups, ngroups)
    idx = 1
    for j in 2:ngroups
        sq = 0.0
        for k in 1:(j-1)
            v = psi_params[idx]
            L[j, k] = v
            sq += v * v
            idx += 1
        end
        L[j, j] = sqrt(max(1.0 - sq, 1e-6))
    end
    return L * L'   # plain Matrix (symmetric in value; Symmetric wrapper breaks cov2cor-style dual assignment)
end

"""
    _psi_bounds(ngroups)

Box bounds for the free correlation parameters used by NLopt: each strictly
lower-triangular entry in [-0.95, 0.95].
"""
function _psi_bounds(ngroups::Int)
    n = _psi_nfree(ngroups)
    return fill(-0.95, n), fill(0.95, n)
end

"""
    reml_nll_varcomp_R(params, x_fixed, ngroups, o, pm)

REML -2 log likelihood over the FULL variance parameter vector
    params = [chol(G) (o(o+1)/2); Ψ free entries (ngroups(ngroups-1)/2); log σ²_e]
with x held fixed: V = X_g G X_g' + σ²_e Ψ, where Ψ is the correlation
matrix built from the free entries (the residual covariance is ESTIMATED,
parameterized as R = σ²_e Ψ with Ψ unit-diagonal).
"""
function reml_nll_varcomp_R(params::AbstractVector, x_fixed::AbstractVector,
                            ngroups::Int, o::Int, pm::PhenotypeMatrix)
    nG = o * (o + 1) ÷ 2
    nPsi = _psi_nfree(ngroups)
    Psi = _psi_from_params(params[nG+1:nG+nPsi], ngroups)
    full = vcat(x_fixed, params)
    return reml_nll(full, pm, o, Psi)
end

"""
    pack_varcomp_R(L_G, psi_free, log_sigma2_e, o)

Pack the Cholesky factor of G, the free correlation entries of Ψ, and
log(σ²_e) into the variance parameter vector used by `reml_nll_varcomp_R`:
[chol(G); Ψ entries; log σ²_e].
"""
function pack_varcomp_R(L_G::AbstractMatrix, psi_free::AbstractVector,
                        log_sigma2_e::Real, o::Int)
    base = pack_varcomp(L_G, log_sigma2_e, o)
    return vcat(base[1:end-1], psi_free, base[end])
end

"""
    optimize_varcomp_R(x_fixed, p0, ngroups, o, pm; maxtime=30.0)

Optimize the full variance block (G via Cholesky, residual correlation Ψ,
scale σ²_e) with x held fixed, using NLopt LN_BOBYQA. The parameter vector
layout is [chol(G); Ψ entries; log σ²_e] (see `reml_nll_varcomp_R`).
"""
function optimize_varcomp_R(x_fixed::AbstractVector, p0::AbstractVector,
                            ngroups::Int, o::Int, pm::PhenotypeMatrix;
                            maxtime::Float64=30.0)
    npar = length(p0)
    nG = o * (o + 1) ÷ 2
    nPsi = _psi_nfree(ngroups)
    obj = (p, grad) -> reml_nll_varcomp_R(p, x_fixed, ngroups, o, pm)

    opt = NLopt.Opt(:LN_BOBYQA, npar)
    lb = vcat(fill(-10.0, nG), fill(-0.95, nPsi), -20.0)
    ub = vcat(fill(10.0, nG), fill(0.95, nPsi), 20.0)
    NLopt.lower_bounds!(opt, lb)
    NLopt.upper_bounds!(opt, ub)
    NLopt.min_objective!(opt, obj)
    NLopt.xtol_rel!(opt, 1e-8)
    opt.maxtime = maxtime

    fmin, p_opt, ret = NLopt.optimize(opt, p0)
    return (params=p_opt, f=fmin, ret=ret)
end

"""
    reml_nll(params, pm, o; Psi=I)

Compute the REML -2 log likelihood (up to an additive constant).

Uses the balanced-design block structure: V is block diagonal with
nsamples identical ngroups×ngroups blocks V_block = X_g G X_g' + σ²_e Ψ,
where Ψ is the (given) residual covariance structure: σ²_e I when `Psi`
is left at its default `I`, or σ²_e Ψ for a supplied matrix Ψ (e.g. a
known between-trait residual correlation matrix; only the scale σ²_e is
estimated).

Only ngroups×ngroups matrices are formed, making this efficient even
for large nsamples.

# Arguments
- `params`: parameter vector (see `unpack_params`)
- `pm`: PhenotypeMatrix with sufficient statistics
- `o`: random regression order (number of coefficients per individual)
- `Psi`: residual covariance structure (ngroups × ngroups), default `I`

# Returns
The -2 REML log likelihood (lower is better). Returns `Inf` if V_block
is not positive definite.
"""
function reml_nll(params::AbstractVector, pm::PhenotypeMatrix, o::Int, Psi=I)
    ngroups = pm.ngroups
    nsamples = pm.nsamples

    # Unpack parameters
    x, L_G, log_sigma2_e = unpack_params(params, ngroups, o)
    G = L_G * L_G'
    sigma2_e = exp(log_sigma2_e)

    # Build X_g: ngroups × o polynomial design matrix
    # X_g[j, k] = x_j^(k-1)
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end

    # V_block = X_g * G * X_g' + σ²_e Ψ
    PsiM = _residual_matrix(Psi, ngroups)
    V = Xg * G * Xg' + sigma2_e * PsiM

    # Check positive definiteness via Cholesky (throws if not PD)
    try
        F = cholesky(Symmetric(V))
        logdetV = 2 * sum(log.(diag(F.L)))
        Vinv = inv(V)

        # REML -2 log likelihood (dropping constant ngroups*log(nsamples))
        # -2 log L_R = (nsamples-1)*log|V_block| + tr(V_block^{-1} * YtY) - s'V_block^{-1}s/nsamples
        quad_y = tr(Vinv * pm.YtY)
        quad_s = (pm.s' * Vinv * pm.s) / nsamples

        return (nsamples - 1) * logdetV + quad_y - quad_s
    catch e
        if e isa PosDefException
            return Inf
        else
            rethrow(e)
        end
    end
end

# ── BLUP prediction ────────────────────────────────────────────────────

"""
    predict_blup(params, pm, o; Psi=I)

Compute BLUP of random effects and per-observation breeding values, with
residual covariance structure σ²_e Ψ (Ψ defaults to the identity).

# Returns
NamedTuple with:
- `u`: o × nsamples matrix of predicted random effects (BLUP)
- `a`: ngroups × nsamples matrix of per-observation breeding values
- `beta`: ngroups vector of fixed effect estimates (group means)
- `residuals`: ngroups × nsamples matrix of residuals (Y - beta - a)
"""
function predict_blup(params::AbstractVector, pm::PhenotypeMatrix, o::Int, Psi=I)
    ngroups = pm.ngroups
    nsamples = pm.nsamples

    x, L_G, log_sigma2_e = unpack_params(params, ngroups, o)
    G = L_G * L_G'
    sigma2_e = exp(log_sigma2_e)

    # Build X_g
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end

    PsiM = _residual_matrix(Psi, ngroups)
    V = Xg * G * Xg' + sigma2_e * PsiM
    Vinv = inv(V)

    # Fixed effects: group means
    beta = pm.s ./ nsamples

    # BLUP: û_i = G * X_g' * V_block^{-1} * (y_i - beta)
    # Compute for all individuals at once:
    # U = G * X_g' * V_block^{-1} * (Y - beta * 1')
    resid = pm.Y .- beta  # ngroups × nsamples, each column is y_i - beta
    U = G * Xg' * Vinv * resid  # o × nsamples

    # Per-observation breeding values: a_{ij} = (X_g * û_i)_j
    A = Xg * U  # ngroups × nsamples

    # Residuals
    E = resid .- A

    return (
        u = U,
        a = A,
        beta = beta,
        residuals = E,
        x = x,
        G = G,
        sigma2_e = sigma2_e,
        V_block = V,
    )
end

# ── Sub-optimizations for alternating approach ─────────────────────────

"""
    reml_nll_varcomp(LG_params, x_fixed, ngroups, o, pm)

REML -2 log likelihood as a function of variance component parameters only,
with x held fixed. `LG_params` packs the Cholesky factor of G and log(σ²_e).
`Psi` is the residual covariance structure (default: identity).
"""
function reml_nll_varcomp(LG_params::AbstractVector, x_fixed::AbstractVector,
                          ngroups::Int, o::Int, pm::PhenotypeMatrix, Psi=I)
    nsamples = pm.nsamples

    # Unpack Cholesky of G
    L = zeros(o, o)
    idx = 1
    for j in 1:o, i in j:o
        if i == j
            L[i, j] = exp(LG_params[idx])
        else
            L[i, j] = LG_params[idx]
        end
        idx += 1
    end
    G = L * L'
    sigma2_e = exp(LG_params[end])

    # Build X_g with fixed x
    x = normalize_covariate(x_fixed)
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end

    PsiM = _residual_matrix(Psi, ngroups)
    V = Xg * G * Xg' + sigma2_e * PsiM

    try
        F = cholesky(Symmetric(V))
        logdetV = 2 * sum(log.(diag(F.L)))
        Vinv = inv(V)
        quad_y = tr(Vinv * pm.YtY)
        quad_s = (pm.s' * Vinv * pm.s) / nsamples
        return (nsamples - 1) * logdetV + quad_y - quad_s
    catch e
        if e isa PosDefException
            return Inf
        else
            rethrow(e)
        end
    end
end

"""
    reml_nll_xonly(x_raw, LG_fixed, ngroups, o, pm)

REML -2 log likelihood as a function of x only, with variance components fixed.
`LG_fixed` packs the Cholesky factor of G and log(σ²_e). `Psi` is the
residual covariance structure (default: identity).
"""
function reml_nll_xonly(x_raw::AbstractVector, LG_fixed::AbstractVector,
                        ngroups::Int, o::Int, pm::PhenotypeMatrix, Psi=I)
    nsamples = pm.nsamples

    # Unpack fixed variance components
    L = zeros(o, o)
    idx = 1
    for j in 1:o, i in j:o
        if i == j
            L[i, j] = exp(LG_fixed[idx])
        else
            L[i, j] = LG_fixed[idx]
        end
        idx += 1
    end
    G = L * L'
    sigma2_e = exp(LG_fixed[end])

    # Normalize x and build X_g
    x = normalize_covariate(x_raw)
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end

    PsiM = _residual_matrix(Psi, ngroups)
    V = Xg * G * Xg' + sigma2_e * PsiM

    try
        F = cholesky(Symmetric(V))
        logdetV = 2 * sum(log.(diag(F.L)))
        Vinv = inv(V)
        quad_y = tr(Vinv * pm.YtY)
        quad_s = (pm.s' * Vinv * pm.s) / nsamples
        return (nsamples - 1) * logdetV + quad_y - quad_s
    catch e
        if e isa PosDefException
            return Inf
        else
            rethrow(e)
        end
    end
end

"""
    pack_varcomp(L_G, log_sigma2_e, o)

Pack Cholesky factor and log(σ²_e) into a parameter vector.
"""
function pack_varcomp(L_G::AbstractMatrix, log_sigma2_e::Real, o::Int)
    n = o * (o + 1) ÷ 2 + 1
    params = Vector{Float64}(undef, n)
    idx = 1
    for j in 1:o, i in j:o
        if i == j
            params[idx] = log(L_G[i, j])
        else
            params[idx] = L_G[i, j]
        end
        idx += 1
    end
    params[end] = log_sigma2_e
    return params
end

"""
    unpack_varcomp(params, o)

Unpack variance component parameter vector into (L_G, log_sigma2_e).
"""
function unpack_varcomp(params::AbstractVector, o::Int)
    L = zeros(o, o)
    idx = 1
    for j in 1:o, i in j:o
        if i == j
            L[i, j] = exp(params[idx])
        else
            L[i, j] = params[idx]
        end
        idx += 1
    end
    return (L_G=L, log_sigma2_e=params[end])
end

"""
    optimize_varcomp(x_fixed, LG0, ngroups, o, pm; maxtime)

Optimize variance components (G via Cholesky, σ²_e) with x held fixed.
Uses NLopt local optimization (LN_BOBYQA). `Psi` is the residual covariance
structure (default: identity).
"""
function optimize_varcomp(x_fixed::AbstractVector, LG0::AbstractVector,
                          ngroups::Int, o::Int, pm::PhenotypeMatrix;
                          maxtime::Float64=30.0, Psi=I)
    npar = length(LG0)
    obj = (p, grad) -> reml_nll_varcomp(p, x_fixed, ngroups, o, pm, Psi)

    opt = NLopt.Opt(:LN_BOBYQA, npar)
    lb = fill(-10.0, npar)
    lb[end] = -20.0
    ub = fill(10.0, npar)
    ub[end] = 20.0
    NLopt.lower_bounds!(opt, lb)
    NLopt.upper_bounds!(opt, ub)
    NLopt.min_objective!(opt, obj)
    NLopt.xtol_rel!(opt, 1e-8)
    opt.maxtime = maxtime

    fmin, p_opt, ret = NLopt.optimize(opt, LG0)
    return (params=p_opt, f=fmin, ret=ret)
end

"""
    optimize_x(LG_fixed, x0, ngroups, o, pm; maxtime, use_global)

Optimize covariate x with variance components held fixed.
If `use_global=true`, first runs global optimization (GN_MLSL with LN_BOBYQA
as local solver), then refines with local optimization. `Psi` is the residual
covariance structure (default: identity).
"""
function optimize_x(LG_fixed::AbstractVector, x0::AbstractVector,
                    ngroups::Int, o::Int, pm::PhenotypeMatrix;
                    maxtime::Float64=30.0, use_global::Bool=false, Psi=I)
    obj = (p, grad) -> reml_nll_xonly(p, LG_fixed, ngroups, o, pm, Psi)

    if use_global
        # Global optimization with local refinement
        local_opt = NLopt.Opt(:LN_BOBYQA, ngroups)
        NLopt.lower_bounds!(local_opt, fill(-3.0, ngroups))
        NLopt.upper_bounds!(local_opt, fill(3.0, ngroups))
        NLopt.min_objective!(local_opt, obj)
        NLopt.xtol_rel!(local_opt, 1e-8)

        opt = NLopt.Opt(:GN_MLSL, ngroups)
        NLopt.lower_bounds!(opt, fill(-3.0, ngroups))
        NLopt.upper_bounds!(opt, fill(3.0, ngroups))
        NLopt.min_objective!(opt, obj)
        NLopt.local_optimizer!(opt, local_opt)
        NLopt.xtol_rel!(opt, 1e-6)
        opt.maxtime = maxtime

        fmin, x_opt, ret = NLopt.optimize(opt, x0)

        # Local refinement
        fmin2, x_opt2, _ = NLopt.optimize(local_opt, x_opt)
        if fmin2 < fmin
            fmin, x_opt = fmin2, x_opt2
        end
    else
        opt = NLopt.Opt(:LN_BOBYQA, ngroups)
        NLopt.lower_bounds!(opt, fill(-3.0, ngroups))
        NLopt.upper_bounds!(opt, fill(3.0, ngroups))
        NLopt.min_objective!(opt, obj)
        NLopt.xtol_rel!(opt, 1e-8)
        opt.maxtime = maxtime

        fmin, x_opt, ret = NLopt.optimize(opt, x0)
    end

    return (x=normalize_covariate(x_opt), f=fmin, ret=ret)
end

# ── Main joint REML estimation (alternating optimization) ──────────────

"""
    fit_reml_joint(data, p, o; v=:group, ind=:individual,
                   x0=nothing, G0=nothing, sigma2_e0=nothing,
                   n_alternations=10, n_starts=3,
                   inner_maxtime=30.0, outer_maxtime=30.0,
                   x_algorithm=:LN_BOBYQA,
                   Psi=I,
                   estimate_R=false,
                   tol=1e-4, verbose=true)

Jointly estimate covariates (x), fixed effects, random effects, and variance
components using Restricted Maximum Likelihood (REML) with **alternating
optimization** (block coordinate descent).

The model is:
    y_{ij} = μ_j + Σ_{k=0}^{o-1} x_j^k · u_{ik} + e_{ij}
    e_i ~ N(0, σ²_e Ψ)
The residual covariance R = σ²_e Ψ is either taken as given (only the scale
σ²_e estimated; `Psi` defaults to the identity, giving the classical σ²_e I
residuals), or — with `estimate_R=true` — ESTIMATED, with Ψ a correlation
matrix (unit diagonal) whose n(n-1)/2 free entries are optimized jointly
with G and σ²_e. Note: with a single observation per individual and trait,
only V = X_g G X_g' + σ²_e Ψ enters the likelihood, and a free Ψ makes the
model saturated in V (the genetic/residual split is then only weakly
identified).

# Algorithm
Instead of optimizing all parameters simultaneously (which is high-dimensional
and prone to local optima), this function alternates between two blocks:

1. **Variance components** (G, σ²_e): Optimize with x fixed.
   Uses NLopt local optimization (LN_BOBYQA) on the Cholesky factor of G
   and log(σ²_e). This is a standard REML variance component problem.

2. **Covariate** (x): Optimize with variance components fixed.
   Uses NLopt on x (normalized to [-1, 1] internally).

These two steps are repeated for `n_alternations` iterations or until
convergence (change in -2 log L_R < `tol`).

Multiple random starts (`n_starts`) are tried, and the best result is kept.

# Arguments
- `data`: DataFrame with phenotype, group, and individual columns
- `p`: Symbol naming the phenotype column
- `o`: random regression order (number of polynomial coefficients)
- `v`: Symbol naming the group column (default: `:group`)
- `ind`: Symbol naming the individual column (default: `:individual`)
- `x0`: initial covariate values (default: random in [-1,1]; if `n_starts > 1`, first start uses x0)
- `G0`: initial genetic covariance matrix (default: identity scaled by var(y)/o)
- `sigma2_e0`: initial residual variance (default: var(y)/2)
- `n_alternations`: number of alternations between variance and covariate optimization
- `n_starts`: number of random restarts (best result kept)
- `inner_maxtime`: max time per variance component optimization (seconds)
- `outer_maxtime`: max time per covariate optimization (seconds)
- `x_global`: use global optimization (GN_MLSL) for the first x-step, then local (LN_BOBYQA) for refinement and subsequent alternations
- `Psi`: residual covariance structure (ngroups × ngroups), default `I`
- `estimate_R`: if true, estimate the residual covariance R = σ²_e Ψ with Ψ a correlation matrix (overrides the given `Psi`)
- `tol`: convergence tolerance on change in -2 log L_R
- `verbose`: print progress

# Returns
NamedTuple with:
- `x`: estimated covariate values (ngroups, normalized to [-1,1])
- `u`: o × nsamples BLUP of random effects
- `a`: ngroups × nsamples predicted breeding values
- `beta`: ngroups fixed effects (group means)
- `residuals`: ngroups × nsamples residuals
- `G`: o × o estimated genetic covariance matrix
- `sigma2_e`: estimated residual variance
- `sigma2_g`: genetic variance per observation
- `h2`: estimated heritability
- `loglik`: REML log-likelihood at optimum
- `nll`: -2 REML log likelihood (minimized value)
- `n_alternations_used`: number of alternations performed
- `converged`: whether convergence was achieved
- `pm`: PhenotypeMatrix used
"""
function fit_reml_joint(data::DataFrame, p::Symbol, o::Int;
                        v::Symbol=:group, ind::Symbol=:individual,
                        x0::Union{Nothing,AbstractVector}=nothing,
                        G0::Union{Nothing,AbstractMatrix}=nothing,
                        sigma2_e0::Union{Nothing,Real}=nothing,
                        n_alternations::Int=10,
                        n_starts::Int=3,
                        inner_maxtime::Float64=30.0,
                        outer_maxtime::Float64=30.0,
                        x_global::Bool=true,
                        Psi=I,
                        estimate_R::Bool=false,
                        tol::Float64=1e-4,
                        verbose::Bool=true)
    # Build sufficient statistics
    pm = build_phenotype_matrix(data, p, v; ind=ind)
    ngroups = pm.ngroups
    nsamples = pm.nsamples
    yvar = var(pm.Y[:])

    # Default initial variance components
    if G0 === nothing
        G0 = (yvar / o) * I(o)
    end
    if sigma2_e0 === nothing
        sigma2_e0 = yvar / 2
    end
    L0 = cholesky(Symmetric(G0)).L
    LG0 = pack_varcomp(L0, log(sigma2_e0), o)

    # Variance block layout: [chol(G); (Ψ entries, only if estimate_R); log σ²_e].
    # When estimate_R=true the residual covariance R = σ²_e Ψ is ESTIMATED,
    # with Ψ a correlation matrix (unit diagonal) built from the free entries.
    nG = o * (o + 1) ÷ 2
    nPsi = estimate_R ? _psi_nfree(ngroups) : 0
    VR0 = vcat(LG0[1:end-1], zeros(nPsi), LG0[end])
    PsiM = _residual_matrix(Psi, ngroups)   # given structure (used when !estimate_R)

    if verbose
        println("=" ^ 60)
        println("Joint REML (alternating optimization)")
        println("  Data: $ngroups groups × $nsamples individuals, order $o")
        println("  Alternations: $n_alternations, Starts: $n_starts")
        println("  Inner maxtime: $(inner_maxtime)s, Outer maxtime: $(outer_maxtime)s")
        println("  Residual structure: " *
                (estimate_R ? "σ²_e Ψ, Ψ ESTIMATED (correlation matrix)" :
                 (Psi isa UniformScaling ? "σ²_e I" : "σ²_e Ψ (given Ψ)")))
        println("=" ^ 60)
    end

    best_nll = Inf
    best_result = nothing

    for start in 1:n_starts
        # Initialize x
        if start == 1 && x0 !== nothing
            x_curr = normalize_covariate(Float64.(x0))
        else
            x_curr = 2 .* (rand(ngroups) .- 0.5)
        end

        # Initialize variance components (Ψ starts at the identity when estimated)
        VR_curr = copy(VR0)
        Psi_curr = estimate_R ? Matrix(I, ngroups, ngroups) : PsiM

        if verbose
            println("\n--- Start $start/$n_starts ---")
            println("  Initial x: $(round.(x_curr, digits=2))")
        end

        prev_nll = Inf
        converged = false
        last_alt = 0

        for alt in 1:n_alternations
            last_alt = alt
            # ── Step 1: Optimize variance components with x fixed ──
            if estimate_R
                vc_result = optimize_varcomp_R(x_curr, VR_curr, ngroups, o, pm;
                                               maxtime=inner_maxtime)
                Psi_curr = _psi_from_params(vc_result.params[nG+1:nG+nPsi], ngroups)
            else
                vc_result = optimize_varcomp(x_curr, VR_curr, ngroups, o, pm;
                                             maxtime=inner_maxtime, Psi=PsiM)
                Psi_curr = PsiM
            end
            VR_curr = vc_result.params

            # ── Step 2: Optimize x with variance components fixed ──
            # Use global optimization on first alternation, local thereafter
            LG_for_x = vcat(VR_curr[1:nG], VR_curr[end])
            x_result = optimize_x(LG_for_x, x_curr, ngroups, o, pm;
                                  maxtime=outer_maxtime,
                                  use_global=(alt == 1 && x_global), Psi=Psi_curr)
            x_curr = x_result.x

            # Compute current NLL
            params_full = vcat(x_curr, VR_curr)
            curr_nll = reml_nll(params_full, pm, o, Psi_curr)

            if verbose
                vc = unpack_varcomp(LG_for_x, o)
                h2_est = _estimate_h2(x_curr, vc.L_G * vc.L_G',
                                      exp(vc.log_sigma2_e), o, Psi_curr)
                @printf("  Alt %2d: -2logL=%.4f  h2=%.3f  x=[%s]\n",
                        alt, curr_nll, h2_est,
                        join(round.(x_curr, digits=2), ", "))
            end

            # Check convergence
            if abs(prev_nll - curr_nll) < tol
                converged = true
                if verbose
                    println("  Converged (ΔNLL < $tol)")
                end
                break
            end
            prev_nll = curr_nll
        end

        # Final NLL
        params_full = vcat(x_curr, VR_curr)
        final_nll = reml_nll(params_full, pm, o, Psi_curr)

        if verbose
            @printf("  Start %d final: -2logL=%.4f\n", start, final_nll)
        end

        if final_nll < best_nll
            best_nll = final_nll
            vc = unpack_varcomp(vcat(VR_curr[1:nG], VR_curr[end]), o)
            best_result = (
                x = x_curr,
                VR_params = copy(VR_curr),
                L_G = vc.L_G,
                G = vc.L_G * vc.L_G',
                log_sigma2_e = vc.log_sigma2_e,
                sigma2_e = exp(vc.log_sigma2_e),
                Psi = Psi_curr,
                nll = final_nll,
                n_alternations_used = last_alt,
                converged = converged,
            )
        end
    end

    # ── Extract final results ──
    result = best_result
    x = result.x
    G = result.G
    sigma2_e = result.sigma2_e
    Psi_best = result.Psi

    # Build full parameter vector for predict_blup: [x; chol(G); (Ψ); log σ²_e]
    params_full = vcat(x, result.VR_params)
    pred = predict_blup(params_full, pm, o, Psi_best)

    # Genetic variance and heritability
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end
    sigma2_g = mean(diag(Xg * G * Xg'))
    h2_est = sigma2_g / (sigma2_g + sigma2_e * mean(diag(Psi_best)))

    loglik = -0.5 * (result.nll + ngroups * log(nsamples))

    if verbose
        println("\n" * "=" ^ 60)
        @printf("Best result: -2logL=%.4f  h2=%.4f  σ²_g=%.4f  σ²_e=%.4f\n",
                result.nll, h2_est, sigma2_g, sigma2_e)
        @printf("Covariates: %s\n", join(round.(x, digits=3), ", "))
        println("=" ^ 60)
    end

    return (
        x = x,
        u = pred.u,
        a = pred.a,
        beta = pred.beta,
        residuals = pred.residuals,
        G = G,
        sigma2_e = sigma2_e,
        sigma2_g = sigma2_g,
        h2 = h2_est,
        R = sigma2_e * Psi_best,
        Psi = Psi_best,
        loglik = loglik,
        nll = result.nll,
        n_alternations_used = result.n_alternations_used,
        converged = result.converged,
        params = params_full,
        pm = pm,
    )
end

"""
    _estimate_h2(x, G, sigma2_e, o; Psi=I)

Quick heritability estimate from current parameters, using the mean
residual variance σ²_e · mean(diag(Ψ)).
"""
function _estimate_h2(x::AbstractVector, G::AbstractMatrix, sigma2_e::Real, o::Int,
                      Psi=I)
    ngroups = length(x)
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end
    sigma2_g = mean(diag(Xg * G * Xg'))
    resid_var = sigma2_e * mean(diag(_residual_matrix(Psi, ngroups)))
    return sigma2_g / (sigma2_g + resid_var)
end

# ── REML with known covariates (baseline / oracle) ─────────────────────

"""
    fit_reml_known_x(data, p, x_true, o; v=:group, ind=:individual,
                     G0=nothing, sigma2_e0=nothing,
                     Psi=I,
                     maxtime=30.0, verbose=true)

Estimate variance components (G, σ²_e), fixed effects, and random effects via
REML with the covariate `x_true` held fixed. This is the **oracle baseline**:
it shows what the joint estimation methods are trying to recover when the true
covariate is known.

The residuals are N(0, σ²_e Ψ): either the structure Ψ is given (default:
identity) with only the scale σ²_e estimated, or with `estimate_R=true` the
residual covariance is ESTIMATED, with Ψ a correlation matrix whose free
entries are optimized together with G and σ²_e.

Only the variance component parameters are optimized; x is fixed at `x_true`.

# Arguments
- `data`: DataFrame with phenotype, group, and individual columns
- `p`: Symbol naming the phenotype column
- `x_true`: known covariate values (ngroups vector)
- `o`: random regression order
- `v`: Symbol naming the group column (default: `:group`)
- `ind`: Symbol naming the individual column (default: `:individual`)
- `G0`: initial genetic covariance matrix (default: identity scaled by var(y)/o)
- `sigma2_e0`: initial residual variance (default: var(y)/2)
- `Psi`: residual covariance structure (ngroups × ngroups), default `I`
- `estimate_R`: if true, estimate the residual covariance R = σ²_e Ψ with Ψ a correlation matrix (overrides the given `Psi`)
- `maxtime`: max time for variance component optimization (seconds)
- `verbose`: print progress

# Returns
Same NamedTuple as `fit_reml_joint`.
"""
function fit_reml_known_x(data::DataFrame, p::Symbol, x_true::AbstractVector, o::Int;
                          v::Symbol=:group, ind::Symbol=:individual,
                          G0::Union{Nothing,AbstractMatrix}=nothing,
                          sigma2_e0::Union{Nothing,Real}=nothing,
                          Psi=I,
                          estimate_R::Bool=false,
                          maxtime::Float64=30.0,
                          verbose::Bool=true)
    # Build sufficient statistics
    pm = build_phenotype_matrix(data, p, v; ind=ind)
    ngroups = pm.ngroups
    nsamples = pm.nsamples
    yvar = var(pm.Y[:])

    # Default initial variance components
    if G0 === nothing
        G0 = (yvar / o) * I(o)
    end
    if sigma2_e0 === nothing
        sigma2_e0 = yvar / 2
    end
    L0 = cholesky(Symmetric(G0)).L
    LG0 = pack_varcomp(L0, log(sigma2_e0), o)

    x = normalize_covariate(Float64.(x_true))

    # Variance block: [chol(G); (Ψ entries, only if estimate_R); log σ²_e]
    nG = o * (o + 1) ÷ 2
    nPsi = estimate_R ? _psi_nfree(ngroups) : 0
    VR0 = vcat(LG0[1:end-1], zeros(nPsi), LG0[end])

    if verbose
        println("=" ^ 60)
        println("REML with known covariates (oracle baseline)")
        println("  Data: $ngroups groups × $nsamples individuals, order $o")
        println("  x fixed at true values")
        println("  Residual structure: " *
                (estimate_R ? "σ²_e Ψ, Ψ ESTIMATED (correlation matrix)" :
                 (Psi isa UniformScaling ? "σ²_e I" : "σ²_e Ψ (given Ψ)")))
        println("=" ^ 60)
    end

    # Optimize variance components only, with x fixed
    if estimate_R
        vc_result = optimize_varcomp_R(x, VR0, ngroups, o, pm; maxtime=maxtime)
        VR_opt = vc_result.params
        PsiM = _psi_from_params(VR_opt[nG+1:nG+nPsi], ngroups)
    else
        vc_result = optimize_varcomp(x, VR0, ngroups, o, pm;
                                     maxtime=maxtime, Psi=Psi)
        VR_opt = vc_result.params
        PsiM = _residual_matrix(Psi, ngroups)
    end

    # Unpack results
    vc = unpack_varcomp(vcat(VR_opt[1:nG], VR_opt[end]), o)
    L_G = vc.L_G
    G = L_G * L_G'
    log_sigma2_e = vc.log_sigma2_e
    sigma2_e = exp(log_sigma2_e)

    # Build full parameter vector for predict_blup
    params_full = vcat(x, VR_opt)
    pred = predict_blup(params_full, pm, o, PsiM)

    # Genetic variance and heritability
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end
    sigma2_g = mean(diag(Xg * G * Xg'))
    h2_est = sigma2_g / (sigma2_g + sigma2_e * mean(diag(PsiM)))

    nll = vc_result.f
    loglik = -0.5 * (nll + ngroups * log(nsamples))

    if verbose
        println("\n" * "=" ^ 60)
        @printf("REML (known x): -2logL=%.4f  h2=%.4f  σ²_g=%.4f  σ²_e=%.4f\n",
                nll, h2_est, sigma2_g, sigma2_e)
        println("=" ^ 60)
    end

    return (
        x = x,
        u = pred.u,
        a = pred.a,
        beta = pred.beta,
        residuals = pred.residuals,
        G = G,
        sigma2_e = sigma2_e,
        sigma2_g = sigma2_g,
        h2 = h2_est,
        R = sigma2_e * PsiM,
        Psi = PsiM,
        loglik = loglik,
        nll = nll,
        n_alternations_used = 0,
        converged = (vc_result.ret == :XTOL_REACHED || vc_result.ret == :FTOL_REACHED ||
                     vc_result.ret == :SUCCESS),
        params = params_full,
        pm = pm,
    )
end

# ── Main joint REML estimation (simultaneous optimization) ─────────────

"""
    fit_reml_simultaneous(data, p, o; v=:group, ind=:individual,
                          x0=nothing, G0=nothing, sigma2_e0=nothing,
                          n_starts=3, maxtime=120.0,
                          Psi=I,
                          estimate_R=false,
                          tol=1e-6, verbose=true)

Jointly estimate covariates (x), fixed effects, random effects, and variance
components using Restricted Maximum Likelihood (REML) with **simultaneous
optimization** — all parameters (x, Cholesky factor of G, log σ²_e) are
optimized together in a single NLopt call.

The model is:
    y_{ij} = μ_j + Σ_{k=0}^{o-1} x_j^k · u_{ik} + e_{ij}
    e_i ~ N(0, σ²_e Ψ)
The residual covariance R = σ²_e Ψ is either taken as given (default: Ψ = I),
or — with `estimate_R=true` — estimated, with Ψ a correlation matrix whose
free entries are part of the single optimized parameter vector.

# Algorithm
Unlike `fit_reml_joint` which alternates between optimizing variance components
and covariates, this function optimizes the full parameter vector at once.
This avoids the block-coordinate-descent approximation but is a higher-dimensional
optimization problem. Multiple random starts (`n_starts`) are tried and the
best result is kept.

# Arguments
- `data`: DataFrame with phenotype, group, and individual columns
- `p`: Symbol naming the phenotype column
- `o`: random regression order (number of polynomial coefficients)
- `v`: Symbol naming the group column (default: `:group`)
- `ind`: Symbol naming the individual column (default: `:individual`)
- `x0`: initial covariate values (default: random in [-1,1]; if `n_starts > 1`, first start uses x0)
- `G0`: initial genetic covariance matrix (default: identity scaled by var(y)/o)
- `sigma2_e0`: initial residual variance (default: var(y)/2)
- `n_starts`: number of random restarts (best result kept)
- `maxtime`: max time per optimization run (seconds)
- `Psi`: residual covariance structure (ngroups × ngroups), default `I`
- `estimate_R`: if true, estimate the residual covariance R = σ²_e Ψ with Ψ a correlation matrix (overrides the given `Psi`)
- `tol`: convergence tolerance (relative, passed to NLopt)
- `verbose`: print progress

# Returns
Same NamedTuple as `fit_reml_joint`.
"""
function fit_reml_simultaneous(data::DataFrame, p::Symbol, o::Int;
                               v::Symbol=:group, ind::Symbol=:individual,
                               x0::Union{Nothing,AbstractVector}=nothing,
                               G0::Union{Nothing,AbstractMatrix}=nothing,
                               sigma2_e0::Union{Nothing,Real}=nothing,
                               n_starts::Int=3,
                               maxtime::Float64=120.0,
                               Psi=I,
                               estimate_R::Bool=false,
                               tol::Float64=1e-6,
                               verbose::Bool=true)
    # Build sufficient statistics
    pm = build_phenotype_matrix(data, p, v; ind=ind)
    ngroups = pm.ngroups
    nsamples = pm.nsamples
    yvar = var(pm.Y[:])
    nG = o * (o + 1) ÷ 2
    nPsi = estimate_R ? _psi_nfree(ngroups) : 0
    npar = n_params(ngroups, o) + nPsi

    # Default initial variance components
    if G0 === nothing
        G0 = (yvar / o) * I(o)
    end
    if sigma2_e0 === nothing
        sigma2_e0 = yvar / 2
    end
    L0 = cholesky(Symmetric(G0)).L

    if verbose
        println("=" ^ 60)
        println("Joint REML (simultaneous optimization)")
        println("  Data: $ngroups groups × $nsamples individuals, order $o")
        println("  Parameters: $npar total ($ngroups x + $(o*(o+1)÷2) G" *
                (nPsi == 0 ? "" : " + $nPsi Ψ") * " + 1 σ²_e)")
        println("  Starts: $n_starts, Max time per start: $(maxtime)s")
        println("  Residual structure: " *
                (estimate_R ? "σ²_e Ψ, Ψ ESTIMATED (correlation matrix)" :
                 (Psi isa UniformScaling ? "σ²_e I" : "σ²_e Ψ (given Ψ)")))
        println("=" ^ 60)
    end

    # Objective: full REML NLL over all parameters.
    # Full layout: [x; chol(G); (Ψ entries, only if estimate_R); log σ²_e]
    obj = if estimate_R
        (params, grad) -> begin
            PsiM = _psi_from_params(params[ngroups+nG+1:end-1], ngroups)
            reml_nll(params, pm, o, PsiM)
        end
    else
        (params, grad) -> reml_nll(params, pm, o, _residual_matrix(Psi, ngroups))
    end

    # Bounds: x in [-3, 3], Cholesky params in [-10, 10],
    # Ψ entries in [-0.95, 0.95], log σ²_e in [-20, 20]
    lb = Vector{Float64}(undef, npar)
    ub = Vector{Float64}(undef, npar)
    lb[1:ngroups] .= -3.0
    ub[1:ngroups] .= 3.0
    lb[ngroups+1:ngroups+nG] .= -10.0
    ub[ngroups+1:ngroups+nG] .= 10.0
    lb[ngroups+nG+1:end-1] .= -0.95
    ub[ngroups+nG+1:end-1] .= 0.95
    lb[end] = -20.0
    ub[end] = 20.0

    best_nll = Inf
    best_params = nothing
    best_ret = nothing

    for start in 1:n_starts
        # Initialize full parameter vector
        if start == 1 && x0 !== nothing
            x_init = normalize_covariate(Float64.(x0))
        else
            x_init = 2 .* (rand(ngroups) .- 0.5)
        end
        p0 = pack_params(x_init, L0, log(sigma2_e0), ngroups, o)
        params0 = vcat(p0[1:end-1], zeros(nPsi), p0[end])

        if verbose
            println("\n--- Start $start/$n_starts ---")
            println("  Initial x: $(round.(x_init, digits=2))")
        end

        # Single simultaneous optimization over all parameters
        opt = NLopt.Opt(:LN_BOBYQA, npar)
        NLopt.lower_bounds!(opt, lb)
        NLopt.upper_bounds!(opt, ub)
        NLopt.min_objective!(opt, obj)
        NLopt.xtol_rel!(opt, tol)
        opt.maxtime = maxtime

        fmin, params_opt, ret = NLopt.optimize(opt, params0)

        if verbose
            x_est, L_G_est, log_s2e_est = unpack_params(params_opt, ngroups, o)
            G_est = L_G_est * L_G_est'
            PsiM = estimate_R ?
                   _psi_from_params(params_opt[ngroups+nG+1:end-1], ngroups) :
                   _residual_matrix(Psi, ngroups)
            h2_est = _estimate_h2(x_est, G_est, exp(log_s2e_est), o, PsiM)
            @printf("  Start %d: -2logL=%.4f  h2=%.3f  ret=%s\n",
                    start, fmin, h2_est, ret)
        end

        if fmin < best_nll
            best_nll = fmin
            best_params = params_opt
            best_ret = ret
        end
    end

    # ── Extract final results ──
    x, L_G, log_sigma2_e = unpack_params(best_params, ngroups, o)
    G = L_G * L_G'
    sigma2_e = exp(log_sigma2_e)
    PsiM = estimate_R ?
           _psi_from_params(best_params[ngroups+nG+1:end-1], ngroups) :
           _residual_matrix(Psi, ngroups)

    # BLUP predictions
    pred = predict_blup(best_params, pm, o, PsiM)

    # Genetic variance and heritability
    Xg = zeros(ngroups, o)
    for k in 1:o
        Xg[:, k] = x .^ (k - 1)
    end
    sigma2_g = mean(diag(Xg * G * Xg'))
    h2_est = sigma2_g / (sigma2_g + sigma2_e * mean(diag(PsiM)))

    loglik = -0.5 * (best_nll + ngroups * log(nsamples))

    if verbose
        println("\n" * "=" ^ 60)
        @printf("Best result: -2logL=%.4f  h2=%.4f  σ²_g=%.4f  σ²_e=%.4f\n",
                best_nll, h2_est, sigma2_g, sigma2_e)
        @printf("Covariates: %s\n", join(round.(x, digits=3), ", "))
        println("=" ^ 60)
    end

    return (
        x = x,
        u = pred.u,
        a = pred.a,
        beta = pred.beta,
        residuals = pred.residuals,
        G = G,
        sigma2_e = sigma2_e,
        sigma2_g = sigma2_g,
        h2 = h2_est,
        R = sigma2_e * PsiM,
        Psi = PsiM,
        loglik = loglik,
        nll = best_nll,
        n_alternations_used = 0,  # not applicable for simultaneous
        converged = (best_ret == :XTOL_REACHED || best_ret == :FTOL_REACHED ||
                     best_ret == :SUCCESS),
        params = best_params,
        pm = pm,
    )
end

# ── Convenience wrappers ───────────────────────────────────────────────

"""
    logllopt(data, p, o, v=:group; kwargs...)

Joint REML estimation of covariates, fixed effects, and random effects
using **alternating optimization** (block coordinate descent).

This is the main entry point. It builds the model matrices internally,
optimizes the REML likelihood over the covariate values `x`, the genetic
covariance `G`, and the residual variance `σ²_e`, and returns predictions.

# Example
```julia
sim = simulate_phenotypes(ngroups=20, order=4, nsamples=100, h2=0.25)
result = logllopt(sim.phenotypes, :y, 4)
println("Estimated covariates: ", result.x)
println("Heritability: ", result.h2)
println("Covariate accuracy: ", compute_covariate_accuracy(sim.xlocs, result.x))
```
"""
function logllopt(data::DataFrame, p::Symbol, o::Int, v::Symbol=:group; kwargs...)
    return fit_reml_joint(data, p, o; v=v, kwargs...)
end

"""
    logllopt_simultaneous(data, p, o, v=:group; kwargs...)

Joint REML estimation of covariates, fixed effects, and random effects
using **simultaneous optimization** — all parameters optimized together
in a single NLopt call (no alternating/block coordinate descent).

See `fit_reml_simultaneous` for details.
"""
function logllopt_simultaneous(data::DataFrame, p::Symbol, o::Int, v::Symbol=:group; kwargs...)
    return fit_reml_simultaneous(data, p, o; v=v, kwargs...)
end
