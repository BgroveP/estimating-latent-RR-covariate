# examples/examples2.jl
#
# Multitrait examples for the covariate estimation methods in
# RandomRegressionCovariates.
#
# Unlike examples/example.jl, phenotypes are NOT simulated from a random
# regression model. Instead they come from a multitrait model in which each
# group is its own trait: every individual has one breeding value per trait,
# with an (unstructured) between-trait genetic covariance matrix S and an
# (unstructured) between-trait RESIDUAL covariance matrix R.
#
# Consequently there is NO true underlying covariate x, and covariate
# accuracy (correlation with a true x) is meaningless. The methods are
# instead evaluated by:
#   1. Model fit: -2 log L_R (REML; comparable across fits, lower is better)
#   2. BV accuracy: correlation between predicted EBVs and the TRUE
#      simulated breeding values (which do exist in a multitrait simulation)
#   3. BV accuracy under cross-validation: out-of-sample EBV prediction of
#      held-out individuals vs their true breeding values
#   4. Recovery of the between-trait genetic covariance S by the implied
#      random regression covariance X_g G X_g'
#
# Two structural facts drive the examples below:
#
# (a) With order = ngroups and distinct covariate values, the Vandermonde
#     design X_g is invertible, so the random regression model can represent
#     ANY positive definite between-trait covariance: X_g G X_g' = S with
#     G = X_g^{-1} S X_g'^{-1}. At full order the random regression model is
#     exactly the unrestricted multitrait model.
#
# (b) With a single observation per individual and trait, only
#     V = S + R enters the likelihood. The LL-based methods ESTIMATE the
#     residual covariance, parameterized as R = σ²_e Ψ with Ψ a correlation
#     matrix (unit diagonal): its n(n-1)/2 correlations and the scale σ²_e
#     are optimized jointly with x and G. Consequence: with Ψ free, the
#     model V = X_g G X_g' + σ²_e Ψ can represent essentially ANY covariance,
#     so the fits are saturated in V and reach the unrestricted optimum
#     f(V_hat) — possibly below the oracle, whose true-R split may need
#     projection to stay PD. The split into (x, G, σ²_e, Ψ) is only weakly
#     identified (a manifold of equivalent fits), and the genetic/residual
#     split below is illustrative rather than estimable. The oracle benchmark
#     still splits V_hat with the TRUE R.
#
# The oracle benchmark therefore fits the unrestricted multitrait REML
# directly (closed form here: V_hat is the mean-centered sample covariance),
# and splits V_hat using the TRUE R, since the split of V into (S, R)
# cannot be estimated from these data without extra structure. This is an
# oracle in the strict sense.
#
# Only the pure-Julia joint REML methods are used (no R / lme4 required).
#
# Run with:
#   julia --project=. examples/examples2.jl

using RandomRegressionCovariates
using RandomRegressionCovariates: _psi_from_params, _psi_nfree
using Random
using Statistics
using LinearAlgebra
using DataFrames
using Distributions
using MultivariateStats
using NLopt
using Printf

# ── Setup ──────────────────────────────────────────────────────────────

rng = MersenneTwister(42)

println("=" ^ 70)
println("RandomRegressionCovariates — Multitrait Examples (no true covariate)")
println("=" ^ 70)

ngroups  = 8           # each group is a distinct trait
nsamples = 20         # individuals, each measured on every trait
h2_true  = 0.25
maxRRorder = 3                          # cap on the random regression order
order_full = min(ngroups, maxRRorder)   # order used in Sections 2–3

"""
    simulate_multitrait(; ngroups, nsamples, h2, rng)

Simulate phenotypes from a multitrait model where each group is its own
trait. Every individual has one breeding value per trait, drawn from a
multivariate normal with an unstructured between-trait genetic covariance S,
and a residual vector drawn from a multivariate normal with an unstructured
between-trait residual covariance R = σ²_e Ψ (Ψ a random correlation matrix,
scaled so mean(diag(R)) hits the target heritability on average).

Returns a NamedTuple with:
- `phenotypes`: long-format DataFrame (individual, group, y), group-major
  order (same layout as `simulate_phenotypes`), so all package functions work
- `a`: ngroups × nsamples matrix of TRUE breeding values, a[j, i] for
  trait/group j and individual i
- `S`: ngroups × ngroups true between-trait genetic covariance
- `Psi`: ngroups × ngroups true residual correlation (unit diagonal)
- `R`: ngroups × ngroups true residual covariance (= vare * Psi)
- `vare`: residual scale σ²_e (= mean(diag(R)))
"""
function simulate_multitrait(; ngroups::Int=8, nsamples::Int=200,
                             h2::Float64=0.25, rng=Random.default_rng())
    # Between-trait genetic covariance (same construction spirit as
    # simulate_genetic_covariance, but at trait level)
    coru = rand(rng, ngroups + 1, ngroups) .- 0.5
    corS = cor(coru)
    varS = 0.5 .+ rand(rng, ngroups) / 2
    S = Symmetric(Diagonal(sqrt.(varS)) * corS * Diagonal(sqrt.(varS)))

    # Between-trait residual covariance: unstructured correlation Ψ
    # (unit diagonal), scaled by σ²_e for the target heritability.
    coru_r = rand(rng, ngroups + 1, ngroups) .- 0.5
    Psi = cor(coru_r)

    # True breeding values: one column per individual
    distS = MvNormal(zeros(ngroups), S)
    a = rand(rng, distS, nsamples)   # ngroups × nsamples

    # Residuals: correlated across traits, scaled for the target heritability
    vare = mean(diag(S)) * (1 - h2) / h2
    R = vare * Psi                   # mean(diag(R)) = vare
    distR = MvNormal(zeros(ngroups), R)
    E = rand(rng, distR, nsamples)   # ngroups × nsamples
    Y = a .+ E                       # ngroups × nsamples

    # Long-format phenotypes, group-major (matches simulate_phenotypes layout):
    # vec(Y') = [Y[1,:]; Y[2,:]; ...] stacks group 1 first, individuals fastest
    phen = DataFrame(
        individual = repeat(1:nsamples, outer = ngroups),
        group      = repeat(1:ngroups, inner = nsamples),
        y          = vec(Y')
    )

    return (phenotypes = phen, a = a, S = Matrix(S), Psi = Psi, R = R,
            vare = vare, ngroups = ngroups, nsamples = nsamples, h2 = h2)
end

println("\nSimulating multitrait data: ngroups=$ngroups traits, nsamples=$nsamples, h2=$h2_true")
sim = simulate_multitrait(ngroups=ngroups, nsamples=nsamples,
                          h2=h2_true, rng=rng)

phen    = sim.phenotypes
atrue   = sim.a          # ngroups × nsamples true breeding values
S_true  = sim.S         # ngroups × ngroups true between-trait covariance
R_true  = sim.R         # ngroups × ngroups true residual covariance
Psi_true = sim.Psi      # ngroups × ngroups true residual correlation

# True per-trait heritabilities (differ across traits: diag(R) is not flat)
h2_traits = diag(S_true) ./ (diag(S_true) .+ diag(R_true))

println("Total observations: $(nrow(phen))")
@printf("True mean trait variance: %.4f, mean residual variance: %.4f\n",
        mean(diag(S_true)), mean(diag(R_true)))
println("True between-trait genetic correlations:")
println(round.(cov2cor(S_true), digits = 2))
println("True between-trait residual correlations (the fits estimate these):")
println(round.(cov2cor(R_true), digits = 2))

# ── Unrestricted multitrait REML (oracle) ───────────────────────────────

"""
    multitrait_reml_nll(S, R, Sc, n)

REML -2 log likelihood of the multitrait model (same convention as reml_nll
in the package, up to a constant): (n-1) log|S + R| + tr((S + R)^{-1} Sc),
where Sc is the mean-centered scatter matrix Y_c Y_c'.
"""
function multitrait_reml_nll(S::AbstractMatrix, R::AbstractMatrix,
                             Sc::AbstractMatrix, n::Int)
    V = Symmetric(Matrix(S) + Matrix(R))
    F = cholesky(V)
    return (n - 1) * 2 * sum(log.(diag(F.L))) + tr(inv(V) * Sc)
end

"""
    as_random_regression(S, R, pm; x)

Map a multitrait fit (S, R) onto a full-order random regression fit at
covariate values x (any distinct values work): G = X_g^{-1} S X_g'^{-1},
with the residual covariance R represented as σ²_e Ψ (scale σ²_e = mean
diagonal of R, structure Ψ = R / σ²_e).
Returns a NamedTuple with the same field names as the package's fit results
(x, u, a, beta, G, sigma2_e, h2, nll, pm), plus `R` and `Psi`, so all
evaluation helpers below work on it unchanged.
"""
function as_random_regression(S::AbstractMatrix, R::AbstractMatrix, pm::PhenotypeMatrix;
                              x::AbstractVector=collect(range(-1.0, 1.0; length=pm.ngroups)))
    m = pm.ngroups
    x = normalize_covariate(Float64.(x))
    Xg = polynomial_design(x, m)          # m × m Vandermonde, invertible (distinct x)
    G = Xg \ S / Xg'                      # = X_g^{-1} S X_g'^{-1}
    L = cholesky(Symmetric(G)).L
    vare = mean(diag(R))                  # residual scale (a convention: V is what matters)
    Psi = R ./ vare                       # residual structure: sigma2_e * Psi = R
    params = pack_params(x, L, log(vare), m, m)
    pred = predict_blup(params, pm, m, Psi)
    nll = reml_nll(params, pm, m, Psi)    # must equal the multitrait nll
    sigma2_g = mean(diag(S))
    return (x = x, u = pred.u, a = pred.a, beta = pred.beta,
            residuals = pred.residuals, G = G, sigma2_e = vare,
            R = R, Psi = Psi,
            sigma2_g = sigma2_g, h2 = sigma2_g / (sigma2_g + vare),
            nll = nll, pm = pm)
end

"""
    fit_multitrait_reml(phen_df, R; x)

Fit the unrestricted multitrait REML model
    y_i = β + a_i + e_i,   a_i ~ N(0, S),  e_i ~ N(0, R)
on a phenotype DataFrame (balanced design). For this model the REML estimate
of V = S + R is closed-form: the mean-centered sample covariance
Y_c Y_c' / (n-1) (β equals the trait means, which are absorbed by REML).

IMPORTANT: with a single observation per individual and trait, only V enters
the likelihood — the split of V into (S, R) is NOT identifiable. This
oracle uses the TRUE residual covariance `R` to split V_hat, so the EBVs and
heritability below are oracle quantities, not estimable from these data alone.

Returns the result wrapped as a full-order random regression fit at covariate
values x (see `as_random_regression`).
"""
function fit_multitrait_reml(phen_df::DataFrame, R::AbstractMatrix;
                             x::AbstractVector=collect(range(-1.0, 1.0; length=ngroups)))
    pm = build_phenotype_matrix(phen_df, :y)
    m, n = pm.ngroups, pm.nsamples
    Yc = pm.Y .- (pm.s ./ n)
    V_hat = Symmetric(Yc * Yc' ./ (n - 1))

    # Split V_hat with the true residual covariance
    S_hat = Symmetric(Matrix(V_hat) - Matrix(R))
    if !isposdef(S_hat)
        # Sampling noise pushed an eigenvalue below zero: project to the PD cone
        F = eigen(S_hat)
        S_hat = Symmetric(F.vectors * Diagonal(max.(F.values, 1e-8)) * F.vectors')
    end

    return as_random_regression(Matrix(S_hat), R, pm; x = x)
end

# ── Evaluation helpers (no true x to compare against) ───────────────────

"""
    implied_sigma(res)

Between-trait covariance implied by a fitted random regression model:
S_hat = X_g G X_g', with X_g the polynomial design at the estimated x.
For fits with a non-polynomial design (e.g. the PCA axes fit, which carries
its design matrix in `Xg`), X_g is taken from `res.Xg` instead.
"""
function implied_sigma(res)
    if haskey(res, :Xg)
        return res.Xg * res.G * res.Xg'
    end
    o = size(res.G, 1)
    Xg = reduce(hcat, [res.x .^ (k - 1) for k in 1:o])   # ngroups × o
    return Xg * res.G * Xg'
end

"""
    sigma_recovery(res)

Correlation between the vectorized entries of the implied and true
between-trait genetic correlation matrices. 1.0 means the fitted model
reproduces the multitrait covariance structure exactly.
"""
function sigma_recovery(res)
    return cor(vec(cov2cor(implied_sigma(res))), vec(cov2cor(S_true)))
end

# In-sample breeding value accuracy against the TRUE breeding values
bv_accuracy(res) = cor(vec(atrue), vec(res.a))

# Helper: print a full evaluation of a fitted result.
# Headline metric is the EBV accuracy cor(a_hat, a): the correlation between
# the predicted EBVs (res.a, ngroups × nsamples) and the TRUE simulated
# breeding values atrue. The -2logL is shown only as a model-fit diagnostic.
function evaluate(res, label)
    bv_acc = bv_accuracy(res)            # cor(a_hat, a_true)
    sig_acc = sigma_recovery(res)
    r_acc = haskey(res, :R) ?
            cor(vec(cov2cor(res.R)), vec(cov2cor(R_true))) : NaN
    @printf("  %-30s  cor(a_hat,a) = %.4f  (in-sample)\n", label, bv_acc)
    @printf("  %-30s  -2logL = %10.4f  h2 = %.4f  Sigma_acc = %.4f  R_acc = %.4f\n",
            "", res.nll, res.h2, sig_acc, r_acc)
    return (nll=res.nll, h2=res.h2, bv_acc=bv_acc, sigma_acc=sig_acc,
            r_acc=r_acc, cv_acc=NaN, x=res.x)
end

# Helper: predict EBVs for individuals that were not used in the fit.
# Takes a fitted pure-Julia REML result (fit_multitrait_reml, logllopt,
# logllopt_simultaneous) and predicts BLUPs for new individuals from their
# own phenotypes, holding the training estimates of x, G, the residual
# covariance (R if present, else σ²_e I) and the training group means β fixed:
#   û_i = G X_g' V⁻¹ (y_i - β),   a_i = X_g û_i
# Returns an ngroups × n_new matrix; columns follow phen_new individual order.
function predict_ebv_new(res, phen_new)
    pm = build_phenotype_matrix(phen_new, :y)
    o = size(res.G, 1)
    Xg = haskey(res, :Xg) ? res.Xg :
         reduce(hcat, [res.x .^ (k - 1) for k in 1:o])   # ngroups × o
    V  = Xg * res.G * Xg' + (haskey(res, :R) ? res.R : res.sigma2_e * I)
    U  = res.G * Xg' * (V \ (pm.Y .- res.beta))          # o × n_new
    return Xg * U                                        # ngroups × n_new
end

# Helper: k-fold cross-validation of EBV accuracy over individuals.
# Each fold holds out 1/nfolds of the individuals; the model is fitted on the
# training individuals only, and EBVs of the held-out individuals are
# predicted with predict_ebv_new and compared with their TRUE breeding values.
# The reported accuracy is therefore out-of-sample.
# fit_fn(train_df) must return a result with fields x, G, sigma2_e, beta.
function crossvalidate_ebv(fit_fn, label; nfolds=5)
    perm  = shuffle(rng, collect(1:nsamples))
    folds = [sort(perm[k:nfolds:end]) for k in 1:nfolds]
    A_pred = Matrix{Float64}(undef, ngroups, nsamples)
    fold_accs = Float64[]

    for (k, val) in enumerate(folds)
        train    = setdiff(1:nsamples, val)
        train_df = phen[in.(phen.individual, Ref(Set(train))), :]
        val_df   = phen[in.(phen.individual, Ref(Set(val))), :]

        res = fit_fn(train_df)
        A = predict_ebv_new(res, val_df)
        A_pred[:, val] .= A

        acc = cor(vec(A), vec(atrue[:, val]))
        push!(fold_accs, acc)
        @printf("    fold %d/%d  n_train=%d n_val=%d  cor(a_hat,a) = %.4f\n",
                k, nfolds, length(train), length(val), acc)
    end

    cv_acc = cor(vec(A_pred), vec(atrue))
    @printf("  %-30s  cor(a_hat,a) = %.4f out-of-sample  (per fold: %s)\n",
            label, cv_acc, join(round.(fold_accs, digits=3), ", "))
    return cv_acc
end

# ── PCA-axes covariate and fixed-design REML fit (Section 5) ────────────

"""
    pca_axes(phen_df, a_col, naxes)

Trait loadings on the first `naxes` principal components of the
column-centered, column-scaled phenotype matrix (same preprocessing as
`estimate_covariate_pca`, which keeps only the first axis).

Returns an ngroups × naxes matrix whose column k is PCA axis k; column 1
equals `estimate_covariate_pca` up to sign and normalization.
"""
function pca_axes(phen_df::DataFrame, a_col::Symbol, naxes::Int)
    Z = Float64.(Array(unstack(phen_df[:, [:individual, :group, a_col]],
                               :group, a_col)[:, 2:end]))
    for c in axes(Z, 2)
        Z[:, c] = Z[:, c] .- mean(Z[:, c])
        Z[:, c] = Z[:, c] / std(Z[:, c])
    end
    M = fit(PCA, Z'; maxoutdim = naxes)
    return Matrix(M.proj)
end

"""
    pack_axes_varcomp(L_G, log_sigma2_e)

Pack the Cholesky factor L_G (o × o lower triangular) and log(σ²_e) into a
parameter vector (same layout as the package's internal `pack_varcomp`).
"""
function pack_axes_varcomp(L_G::AbstractMatrix, log_sigma2_e::Real)
    o = size(L_G, 1)
    params = Vector{Float64}(undef, o * (o + 1) ÷ 2 + 1)
    idx = 1
    for j in 1:o, i in j:o
        params[idx] = (i == j) ? log(L_G[i, j]) : L_G[i, j]
        idx += 1
    end
    params[end] = log_sigma2_e
    return params
end

"""
    axes_reml_nll(LG_params, Xg, pm; Psi=I)

REML -2 log likelihood with the random regression design Xg (ngroups × o)
held FIXED (same convention as `reml_nll` in the package). `LG_params` packs
the Cholesky factor of the o × o coefficient covariance G and log(σ²_e);
the residual covariance is σ²_e Ψ (default: identity).
"""
function axes_reml_nll(LG_params::AbstractVector, Xg::AbstractMatrix,
                       pm::PhenotypeMatrix, Psi=I)
    o = size(Xg, 2)
    nsamples = pm.nsamples
    L = zeros(o, o)
    idx = 1
    for j in 1:o, i in j:o
        L[i, j] = (i == j) ? exp(LG_params[idx]) : LG_params[idx]
        idx += 1
    end
    G = L * L'
    PsiM = Psi isa UniformScaling ? Matrix(Psi, pm.ngroups, pm.ngroups) : Matrix(Psi)
    V = Xg * G * Xg' + exp(LG_params[end]) * PsiM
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
    axes_reml_nll_R(params, Xg, pm)

REML -2 log likelihood with the random regression design Xg (ngroups × o)
held FIXED and the residual covariance ESTIMATED. `params` packs
[chol(G) (o(o+1)/2); Ψ free entries (ngroups(ngroups-1)/2); log σ²_e],
with Ψ the correlation matrix built from the free entries (same
parameterization as the package's `estimate_R` methods): V = X_g G X_g' + σ²_e Ψ.
"""
function axes_reml_nll_R(params::AbstractVector, Xg::AbstractMatrix,
                         pm::PhenotypeMatrix)
    o = size(Xg, 2)
    nG = o * (o + 1) ÷ 2
    nPsi = _psi_nfree(pm.ngroups)
    Psi = _psi_from_params(params[nG+1:nG+nPsi], pm.ngroups)
    return axes_reml_nll(vcat(params[1:nG], params[end]), Xg, pm, Psi)
end

"""
    fit_reml_known_axes(phen_df, Xg; estimate_R=false, Psi=I,
                        maxtime=30.0, verbose=true)

Fit the random regression model with a FIXED design matrix Xg (ngroups × o,
here the PCA axes from `pca_axes`), then BLUPs for the EBVs. Variance
parameters optimized by REML (NLopt LN_BOBYQA):
- with `estimate_R=false`: the coefficient covariance G (o × o, via its
  Cholesky factor) and the residual scale σ²_e of R = σ²_e Ψ with Ψ given
  (default: identity);
- with `estimate_R=true`: G, σ²_e AND the residual correlation Ψ — the
  residual covariance is ESTIMATED, parameterized as R = σ²_e Ψ with Ψ
  a correlation matrix (same parameterization as the package's
  `estimate_R` methods).

This generalizes the package's `fit_reml_known_x` to arbitrary
non-polynomial designs.

Returns a NamedTuple with the same fields as the package fit results, plus
`Xg`, `R` (= σ²_e Ψ) and `Psi`; the scalar `x` field holds the first column
of Xg (normalized to [-1, 1]) purely for display in the summary table.
"""
function fit_reml_known_axes(phen_df::DataFrame, Xg::AbstractMatrix;
                             estimate_R::Bool=false, Psi=I,
                             maxtime::Float64=30.0, verbose::Bool=true)
    pm = build_phenotype_matrix(phen_df, :y)
    ngroups, nsamples = pm.ngroups, pm.nsamples
    o = size(Xg, 2)
    yvar = var(pm.Y[:])
    nG = o * (o + 1) ÷ 2
    nPsi = estimate_R ? _psi_nfree(ngroups) : 0
    PsiM = Psi isa UniformScaling ? Matrix(Psi, ngroups, ngroups) : Matrix(Psi)

    # Same default initialization as fit_reml_known_x (Ψ starts at identity)
    G0 = (yvar / o) * Matrix(I, o, o)
    LG0 = pack_axes_varcomp(cholesky(Symmetric(G0)).L, log(yvar / 2))
    p0 = vcat(LG0[1:end-1], zeros(nPsi), LG0[end])

    if verbose
        println("=" ^ 60)
        println("REML with fixed design (PCA axes), order = $o")
        println("  Data: $ngroups groups × $nsamples individuals")
        println("  Residual structure: " *
                (estimate_R ? "σ²_e Ψ, Ψ ESTIMATED (correlation matrix)" :
                 (Psi isa UniformScaling ? "σ²_e I" : "σ²_e Ψ (given Ψ)")))
        println("=" ^ 60)
    end

    # Optimize the variance block with the design held fixed:
    # [chol(G); (Ψ entries, only if estimate_R); log σ²_e]
    npar = length(p0)
    opt = NLopt.Opt(:LN_BOBYQA, npar)
    NLopt.lower_bounds!(opt, vcat(fill(-10.0, nG), fill(-0.95, nPsi), -20.0))
    NLopt.upper_bounds!(opt, vcat(fill(10.0, nG), fill(0.95, nPsi), 20.0))
    NLopt.min_objective!(opt, estimate_R ?
        (p, grad) -> axes_reml_nll_R(p, Xg, pm) :
        (p, grad) -> axes_reml_nll(p, Xg, pm, PsiM))
    NLopt.xtol_rel!(opt, 1e-8)
    opt.maxtime = maxtime
    nll, p_opt, ret = NLopt.optimize(opt, p0)

    # Unpack and predict BLUPs (same computations as predict_blup)
    L = zeros(o, o)
    idx = 1
    for j in 1:o, i in j:o
        L[i, j] = (i == j) ? exp(p_opt[idx]) : p_opt[idx]
        idx += 1
    end
    G = L * L'
    sigma2_e = exp(p_opt[end])
    PsiM = estimate_R ? _psi_from_params(p_opt[nG+1:nG+nPsi], ngroups) : PsiM

    R = sigma2_e * PsiM
    V = Xg * G * Xg' + R
    Vinv = inv(Symmetric(V))
    beta = pm.s ./ nsamples
    resid = pm.Y .- beta
    U = G * Xg' * (Vinv * resid)      # o × nsamples BLUP
    A = Xg * U                        # ngroups × nsamples EBVs
    E = resid .- A

    sigma2_g = mean(diag(Xg * G * Xg'))
    h2_est = sigma2_g / (sigma2_g + sigma2_e * mean(diag(PsiM)))

    if verbose
        println("\n" * "=" ^ 60)
        @printf("REML (fixed axes): -2logL=%.4f  h2=%.4f  σ²_g=%.4f  σ²_e=%.4f  ret=%s\n",
                nll, h2_est, sigma2_g, sigma2_e, ret)
        println("=" ^ 60)
    end

    return (
        x = normalize_covariate(Xg[:, 1]),
        u = U, a = A, beta = beta, residuals = E,
        G = G, sigma2_e = sigma2_e, sigma2_g = sigma2_g, h2 = h2_est,
        R = R, Psi = PsiM,
        loglik = -0.5 * (nll + ngroups * log(nsamples)),
        nll = nll, pm = pm, Xg = Xg,
    )
end

results = Dict{String, NamedTuple}()

# ═══════════════════════════════════════════════════════════════════════
# Section 1: Oracle — unrestricted multitrait REML (pure Julia)
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 1: Unrestricted multitrait REML (oracle benchmark, pure Julia)")
println("─" ^ 70)
println("With order = ngroups and distinct x, X_g is an invertible Vandermonde")
println("matrix, so X_g G X_g' can represent any PD covariance: this fit is")
println("exactly the standard multitrait REML with unstructured S.")
println("Only V = S + R is identifiable; the split uses the TRUE R (projected")
println("to the PD cone when V_hat - R is not positive definite).")
println("The LL-based methods below ESTIMATE the residual covariance")
println("R = σ²_e Ψ with Ψ a correlation matrix — but a free Ψ makes the")
println("model saturated in V, so their genetic/residual split is only")
println("weakly identified; the oracle split remains the honest benchmark.")

result_oracle = fit_multitrait_reml(phen, sim.R)

println("\n  Oracle (unrestricted multitrait) results:")
res_oracle = evaluate(result_oracle, "multitrait REML (oracle)")
@printf("    mean σ²_e (given) = %.6f (true: %.6f)\n",
        result_oracle.sigma2_e, sim.vare)
@printf("    h2 (mean trait) = %.4f (true: %.4f)\n",
        result_oracle.h2, mean(h2_traits))
results["oracle_multitrait"] = res_oracle

# Sanity check 1: the random-regression reml_nll of the wrapped fit equals
# the direct multitrait REML nll (the map is exact, not an approximation).
pm_full = build_phenotype_matrix(phen, :y)
Yc_full = pm_full.Y .- (pm_full.s ./ nsamples)
Sc_full = Yc_full * Yc_full'
nll_direct = multitrait_reml_nll(implied_sigma(result_oracle),
                                 result_oracle.R, Sc_full, nsamples)
@printf("  Wrapped RR nll = %.4f, direct multitrait nll = %.4f (identical map)\n",
        result_oracle.nll, nll_direct)

# Sanity check 2: at full order, x is NOT unique — a different set of distinct
# x values represents the SAME covariance with a different G.
x_alt = sort(2 .* (rand(rng, ngroups) .- 0.5))
res_alt = as_random_regression(implied_sigma(result_oracle),
                               result_oracle.R, pm_full; x = x_alt)
@printf("  Different distinct x gives same fit: -2logL = %.4f vs %.4f\n",
        res_alt.nll, result_oracle.nll)
println("  → at full order the covariate is not identified; there is no true x.")

# ═══════════════════════════════════════════════════════════════════════
# Section 2: Joint REML at high order — alternating optimization
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 2: Joint REML, order = $order_full (alternating, pure Julia)")
println("─" ^ 70)
println("x, G and the residual covariance R = σ²_e Ψ are all ESTIMATED")
println("jointly (Ψ a correlation matrix). Because Ψ is free, the model can")
println("represent any V, so the fit reaches the unrestricted optimum f(V_hat)")
println("— it can even fall BELOW the oracle, whose true-R split may need")
println("projection to stay PD — with a genetic/residual split that is only")
println("weakly identified (negative gap to oracle is expected).")

result_joint = logllopt(phen, :y, order_full;
    n_alternations = 10,
    n_starts = 2,
    inner_maxtime = 10.0,
    outer_maxtime = 10.0,
    x_global = true,
    estimate_R = true,
    verbose = true
)

println("\n  Joint REML (order $order_full) results:")
results["joint_high_order"] = evaluate(result_joint, "joint REML, order = $order_full")
@printf("    -2logL gap to oracle: %.4f\n", result_joint.nll - result_oracle.nll)

# ═══════════════════════════════════════════════════════════════════════
# Section 3: Joint REML at high order — simultaneous optimization
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 3: Joint REML, order = $order_full (simultaneous, pure Julia)")
println("─" ^ 70)
println("All parameters (x, G, σ²_e, residual correlation Ψ) optimized together")
println("in a single NLopt call.")

result_sim = logllopt_simultaneous(phen, :y, order_full;
    n_starts = 50,
    maxtime = 20.0,
    tol = 1e-6,
    estimate_R = true,
    verbose = true
)


result_sim = logllopt_simultaneous(phen, :y, order_full;
    x0 = result_sim.x,
    n_starts = 1,
    maxtime = 60.0,
    tol = 1e-6,
    estimate_R = true,
    verbose = true
)

println("\n  Joint REML simultaneous (order $order_full) results:")
results["joint_sim_high_order"] = evaluate(result_sim, "joint REML sim., order = $order_full")
@printf("    -2logL gap to oracle: %.4f\n", result_sim.nll - result_oracle.nll)

# ═══════════════════════════════════════════════════════════════════════
# Section 4: Joint REML at reduced order — the random regression constraint
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 4: Joint REML, reduced order (alternating, pure Julia)")
println("─" ^ 70)
order_reduced = 3
println("With order = $order_reduced < ngroups, X_g G X_g' has rank ≤ $order_reduced.")
println("With the residual covariance also estimated (free correlation Ψ), the")
println("likelihood no longer pins down the genetic/residual split: many")
println("(x, G, σ²_e, Ψ) give the same V. We evaluate fit, EBV accuracy and")
println("S recovery against the oracle of Section 1 — keeping in mind that the")
println("estimated split is illustrative, not estimable from these data.")

result_reduced = logllopt(phen, :y, order_reduced;
    n_alternations = 15,
    n_starts = 3,
    inner_maxtime = 10.0,
    outer_maxtime = 10.0,
    x_global = true,
    estimate_R = true,
    verbose = true
)

println("\n  Joint REML (reduced order) results:")
results["joint_reduced_order"] = evaluate(result_reduced, "joint REML, order = $order_reduced")
@printf("    -2logL gap to oracle: %.4f\n", result_reduced.nll - result_oracle.nll)
println("\n  Implied vs true between-trait genetic correlations (reduced order):")
println(round.(cov2cor(implied_sigma(result_reduced)), digits = 2))

# Even lower order, for comparison
result_low = logllopt(phen, :y, 2;
    n_alternations = 15,
    n_starts = 3,
    inner_maxtime = 5.0,
    outer_maxtime = 5.0,
    x_global = true,
    estimate_R = true,
    verbose = false
)
println("\n  Joint REML (order 2) results:")
results["joint_order2"] = evaluate(result_low, "joint REML, order = 2")
@printf("    -2logL gap to oracle: %.4f\n", result_low.nll - result_oracle.nll)

# ═══════════════════════════════════════════════════════════════════════
# Section 5: Covariate from the 1:fullorder PCA axes, then random regression
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 5: Covariate = PCA axes 1:$order_full, then RR model (pure Julia)")
println("─" ^ 70)
println("Two-step approach — the covariate is NOT optimized against the")
println("likelihood:")
println("  1. X_g = trait loadings on the FIRST $order_full principal components")
println("     of the column-centered, column-scaled phenotype matrix (same")
println("     preprocessing as estimate_covariate_pca, but keeping axes")
println("     1:$order_full instead of only the first axis)")
println("  2. Fit the random regression model with X_g held fixed")
println("     (fit_reml_known_axes): REML for the $order_full × $order_full")
println("     coefficient covariance G and the ESTIMATED residual covariance")
println("     R = σ²_e Ψ, then BLUPs for the EBVs.")
println("The basis is the PCA axes themselves — NOT polynomials of the")
println("coordinates along the first axis. The implied between-trait covariance")
println("X_g G X_g' is therefore constrained to the subspace spanned by axes")
println("1:$order_full (a rank-≤$order_full approximation of S). The fit depends")
println("only on that subspace — any rotation within it is absorbed by G — so")
println("the arbitrary axis normalization does not matter.")

Xg_pca = pca_axes(phen, :y, order_full)
println("\n  Trait loadings on the first $order_full PCA axes (rows = traits):")
println(round.(Xg_pca, digits=3))

result_pca = fit_reml_known_axes(phen, Xg_pca;
    estimate_R = true,
    maxtime = 30.0,
    verbose = true
)

println("\n  PCA axes covariate + random regression results:")
results["pca_axes_full"] = evaluate(result_pca, "PCA axes 1:$order_full")
@printf("    -2logL gap to oracle: %.4f\n", result_pca.nll - result_oracle.nll)
println("\n  Implied between-trait genetic correlations (PCA axes 1:$order_full):")
println(round.(cov2cor(implied_sigma(result_pca)), digits = 2))

# ═══════════════════════════════════════════════════════════════════════
# Summary table
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "=" ^ 70)
println("SUMMARY: Multitrait model — EBV accuracy cor(a_hat, a) vs true BVs")
println("=" ^ 70)
println("There is no true covariate x, so covariate accuracy is not reported.")
println("Residual covariance: ESTIMATED as R = σ²_e Ψ (Ψ a correlation matrix)")
println("by all LL-based methods; the oracle splits V_hat with the true R.")
println("With free Ψ the fits are saturated in V, so -2logL reaches the")
println("unrestricted optimum (possibly below the oracle's projected split)")
println("and the genetic/residual split is only weakly identified (see R_acc).")
println("Main metric: cor(a_hat, a) between predicted EBVs and TRUE breeding")
println("values (in-sample), and the same correlation out-of-sample (CV).")
@printf("%-25s  %12s  %8s  %12s  %10s  %10s  %10s\n",
        "Method", "-2logL", "h2", "cor(a_hat,a)", "cor_CV", "Sigma_acc", "R_acc")
println("-" ^ 98)

# Sort by cor(a_hat, a) descending (higher is better)
sorted = sort(collect(results), by = p -> p.second.bv_acc, rev=true)
for (name, res) in sorted
    @printf("%-25s  %12.4f  %8.4f  %12.4f  %10.4f  %10.4f  %10.4f\n",
            name, res.nll, res.h2, res.bv_acc, res.cv_acc, res.sigma_acc, res.r_acc)
end

println("\nEstimated covariates (arbitrary normalization, NO truth to compare with):")
for (name, res) in sorted
    println("$(rpad(name, 25))  $(round.(res.x, digits=3))")
end

println("\n" * "=" ^ 70)
println("Done. All multitrait examples completed.")
println("=" ^ 70)
