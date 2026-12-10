# ── Model fitting ─────────────────────────────────────────────────────────
#
# Random regression model (g groups × n individuals, every individual
# observed once in every group):
#
#     y_ij = μ_j + φ(x_j)' a_i + e_ij
#
#     φ(x)     = Legendre polynomials of degree 0 … o-1 evaluated at x ∈ [-1, 1]
#     vec(A)   ~ N(0, K ⊗ Σ)     A = [a_1 … a_n] (o × n), K = genomic relationship
#     e_ij     ~ N(0, σ²_e)
#
# Unknowns: group covariates x (g), coefficient covariance Σ (o × o), σ²_e,
# group means μ (g). The likelihood is invariant to affine maps of x, so x is
# reported on [-1, 1] (min = -1, max = 1); its sign is not identifiable.
#
# `fit_multitrait` gives the BLUP under the same model with the basis replaced
# by the identity and a KNOWN g × g genetic covariance G (oracle in simulations).
#
# REML is evaluated exactly in O(g n) per call after two rotations:
#   1. individuals by the eigenvectors U of K       (once):     Ỹ = Y U
#   2. groups by the eigenvectors Q of C = ΦΣΦ'     (per call): Z = Q' Ỹ
# after which every element Z[k, i] is independent with variance
# d_i λ_k + σ²_e and mean ν_k w_i, where w = U' 1.

"""
    legendre_design(x, o)

`length(x) × o` matrix with Legendre polynomials of degree 0 … o-1 evaluated at `x`.
Values are clamped to [-1, 1] to absorb rounding error.
"""
legendre_design(x::AbstractVector, o::Int) = [Pl(clamp(xi, -1.0, 1.0), k) for xi in x, k in 0:o-1]

"""
    grm(Z)

Genomic relationship matrix `Z Z'` scaled to mean diagonal 1, from centered
genotypes `Z` (individuals × markers).
"""
function grm(Z::AbstractMatrix)
    K = Z * Z'
    return K ./ mean(diag(K))
end

"""
    fit_rrc(data, o; y=:y, group=:group, individual=:individual, K=nothing,
            x0=nothing, xlocs=nothing, basis=nothing, nstarts=5, maxeval=20_000,
            xtol_rel=1e-8, rng)

Estimate all parameters of the random regression model

    y_ij = μ_j + φ(x_j)' a_i + e_ij,   vec(A) ~ N(0, K ⊗ Σ),   e_ij ~ N(0, σ²_e)

by REML, where φ is the Legendre basis of order `o` (degrees 0 … o-1). The
group covariates x are estimated, unless they are given with `xlocs`. Group
means μ are fixed effects; the coefficients a_i are predicted by BLUP.

Every individual must be observed exactly once in every group.

# Arguments
- `data`: long-format DataFrame
- `o`: order of the random regression (number of coefficients); must be `< g`
  when x is estimated and `≤ g` when x is given
- `y`, `group`, `individual`: column names
- `K`: `n × n` relationship matrix with rows in `sort(unique(data[!, individual]))`
  order (e.g. `grm(Z)`). `nothing` treats individuals as unrelated (K = I).
- `x0`: optional starting covariates (one per group, in sorted group order)
- `xlocs`: known covariates (one per group, in sorted group order, within [-1, 1]).
  When given, x is held fixed at these values (not rescaled) and only the other
  parameters are estimated; `nstarts` is then ignored.
- `basis`: a fixed `g × o` design matrix that replaces the Legendre basis
  altogether (e.g. an intercept plus the first o-1 PCA axes of environmental
  covariates), so the genetic value is `basis[j, :]' a_i`. Only Σ, σ²_e, the
  group means and the BLUPs are estimated; `nstarts` is ignored.
At most one of `x0`, `xlocs` and `basis` may be given.
- `nstarts`: number of optimizer starts (the first is spectral or `x0`, the rest random)
- `maxeval`, `xtol_rel`: NLopt stopping criteria per start
- `rng`: random number generator for the random starts

# Returns
NamedTuple with
- `x`: covariate per group: estimated (rescaled to [-1, 1]), equal to `xlocs`,
  or `nothing` when `basis` is given
- `basis`: the g × o basis used (Legendre of `x`, or the given `basis`)
- `groups`, `individuals`: labels in the order used by all outputs
- `Sigma`: o × o covariance of the regression coefficients
- `sigma2_e`: residual variance
- `mu`: group means
- `A`: o × n BLUP of the regression coefficients
- `u`: g × n predicted genetic values φ(x_j)' a_i
- `nll`: -2 REML log likelihood of the best start (standardized phenotypes, up to
  a constant; comparable with `fit_multitrait` on the same data and K)
- `nll_starts`: the same for every start
- `ret`: NLopt return code of the best start
"""
function fit_rrc(data::DataFrame, o::Int;
                 y::Symbol=:y, group::Symbol=:group, individual::Symbol=:individual,
                 K::Union{Nothing,AbstractMatrix}=nothing,
                 x0::Union{Nothing,AbstractVector}=nothing,
                 xlocs::Union{Nothing,AbstractVector}=nothing,
                 basis::Union{Nothing,AbstractMatrix}=nothing,
                 nstarts::Int=5, maxeval::Int=100_000, xtol_rel::Float64=1e-8,
                 rng::AbstractRNG=Random.default_rng())

    Y, groups, individuals = _rrc_phenotypes(data, y, group, individual)
    g, n = size(Y)
    o >= 1 || throw(ArgumentError("order o must be at least 1"))
    nstarts >= 1 || throw(ArgumentError("nstarts must be at least 1"))
    count(!isnothing, (x0, xlocs, basis)) <= 1 ||
        throw(ArgumentError("give at most one of x0 (starting values), xlocs (fixed x) or basis (fixed basis)"))

    # Fixed g × o basis: given directly, or Legendre polynomials of given xlocs
    xfix = nothing
    if basis !== nothing
        size(basis) == (g, o) || throw(DimensionMismatch("basis must be $g × $o, got $(size(basis))"))
        Φfix = Matrix{Float64}(basis)
    elseif xlocs !== nothing
        length(xlocs) == g || throw(DimensionMismatch("xlocs must have one value per group ($g), got $(length(xlocs))"))
        all(v -> abs(v) <= 1 + 1e-8, xlocs) || throw(ArgumentError("xlocs must lie in [-1, 1]"))
        o <= g || throw(ArgumentError("order o=$o must not exceed the number of groups g=$g"))
        xfix = clamp.(Float64.(collect(xlocs)), -1.0, 1.0)   # absorb rounding error
        Φfix = legendre_design(xfix, o)
    else
        Φfix = nothing
        o < g || throw(ArgumentError("order o=$o must be smaller than the number of groups g=$g, otherwise x is not identifiable"))
    end
    estimate_x = Φfix === nothing

    # Standardize phenotypes so that bounds and starting values are scale free
    ym, ys = mean(Y), std(Y)
    Ys = (Y .- ym) ./ ys
    s, U = _rrc_setup(Ys, K)

    # Optimized vector: [x; chol(Σ); log σ²_e] when x is estimated, otherwise
    # only [chol(Σ); log σ²_e] with the basis held fixed
    objective = estimate_x ?
        (θ -> _rrc_nll(θ, s, o, true)) :
        (θ -> (L = _chol_from(θ, 0, o); _reml_rotated(Φfix * (L * L') * Φfix', exp(θ[end]), s)))

    # Bounds: x in [-1, 1], Cholesky log-diagonal and off-diagonal, log σ²_e
    lbv = vcat(_rrc_chol_bounds(o, -15.0, -10.0), -15.0)
    ubv = vcat(_rrc_chol_bounds(o, 5.0, 10.0), 5.0)
    lb = estimate_x ? vcat(fill(-1.0, g), lbv) : lbv
    ub = estimate_x ? vcat(fill(1.0, g), ubv) : ubv

    # Starting values for the variance parameters: half genetic, half residual
    L0 = Matrix(sqrt(0.5 / o) * I, o, o)
    v0 = vcat(_rrc_pack_chol(L0), log(0.5))

    if estimate_x
        starts = Vector{Vector{Float64}}(undef, nstarts)
        starts[1] = vcat(x0 === nothing ? _rrc_spectral_x(Ys) : normalize_covariate(Float64.(x0)), v0)
        for k in 2:nstarts
            starts[k] = vcat(2 .* rand(rng, g) .- 1, v0)
        end
    else
        starts = [v0]   # random starts only vary x, so one start suffices
    end

    best = (f=Inf, θ=starts[1], ret=:NOT_RUN)
    nll_starts = fill(Inf, length(starts))
    for (k, θ0) in enumerate(starts)
        f, θ, ret = _bobyqa(objective, θ0, lb, ub; maxeval=maxeval, xtol_rel=xtol_rel)
        nll_starts[k] = f
        if f < best.f
            best = (f=f, θ=θ, ret=ret)
        end
    end

    # Estimates on the standardized scale
    if estimate_x
        x, L, σ2 = _rrc_unpack(best.θ, g, o, true)
        Φ = legendre_design(x, o)
    else
        x, L, σ2 = xfix, _chol_from(best.θ, 0, o), exp(best.θ[end])
        Φ = Φfix
    end
    Σ = L * L'
    blup = _blup_rotated(Φ, Σ, σ2, s)
    A = U === nothing ? blup.A : blup.A * U'

    # Back to the original phenotype scale
    return (
        x = x,
        groups = groups,
        individuals = individuals,
        Sigma = ys^2 .* Σ,
        sigma2_e = ys^2 * σ2,
        mu = ym .+ ys .* blup.mu,
        basis = Φ,
        A = ys .* A,
        u = ys .* (Φ * A),
        nll = best.f,
        nll_starts = nll_starts,
        ret = best.ret,
    )
end

"""
    fit_multitrait(data; G, sigma2_e, y=:y, group=:group, individual=:individual, K=nothing)

BLUP under a multitrait model with every group as a trait and KNOWN variance
components:

    y_ij = μ_j + u_ij + e_ij,   vec(U) ~ N(0, K ⊗ G),   e_ij ~ N(0, σ²_e)

`G` (g × g, groups in sorted label order) and `sigma2_e` are given, e.g. the
true values in a simulation, so nothing is estimated except the group means
(GLS). With the true values this is the best achievable prediction (oracle).

Arguments and ordering are as in `fit_rrc`; every individual must be observed
exactly once in every group.

# Returns
NamedTuple with `groups`, `individuals`, `G`, `sigma2_e`, `mu`, `u` (g × n
predicted genetic values) and `nll` (-2 REML log likelihood at `G` and
`sigma2_e`, standardized phenotypes, same constant as `fit_rrc` for the same
data and K).
"""
function fit_multitrait(data::DataFrame;
                        G::AbstractMatrix, sigma2_e::Real,
                        y::Symbol=:y, group::Symbol=:group, individual::Symbol=:individual,
                        K::Union{Nothing,AbstractMatrix}=nothing)

    Y, groups, individuals = _rrc_phenotypes(data, y, group, individual)
    g, n = size(Y)
    size(G) == (g, g) || throw(DimensionMismatch("G must be $g × $g, got $(size(G))"))

    ym, ys = mean(Y), std(Y)
    Ys = (Y .- ym) ./ ys
    s, U = _rrc_setup(Ys, K)

    Gs, σ2 = Matrix{Float64}(G) ./ ys^2, sigma2_e / ys^2
    blup = _blup_rotated(Matrix{Float64}(I, g, g), Gs, σ2, s)
    A = U === nothing ? blup.A : blup.A * U'

    return (
        groups = groups,
        individuals = individuals,
        G = Matrix{Float64}(G),
        sigma2_e = Float64(sigma2_e),
        mu = ym .+ ys .* blup.mu,
        u = ys .* A,
        nll = _reml_rotated(Gs, σ2, s),
    )
end

# ── Internals ─────────────────────────────────────────────────────────────

"""
    _rrc_phenotypes(data, y, group, individual)

Reshape long-format data into a `g × n` matrix with groups and individuals in
sorted label order. Throws unless every individual has exactly one non-missing
record in every group.
"""
function _rrc_phenotypes(data::DataFrame, y::Symbol, group::Symbol, individual::Symbol)
    groups = sort(unique(data[!, group]))
    individuals = sort(unique(data[!, individual]))
    g, n = length(groups), length(individuals)
    nrow(data) == g * n || throw(ArgumentError(
        "every individual must be observed in every group: $(nrow(data)) records for $g groups × $n individuals"))

    gi = Dict(v => k for (k, v) in enumerate(groups))
    ii = Dict(v => k for (k, v) in enumerate(individuals))
    Y = fill(NaN, g, n)
    for (gv, iv, yv) in zip(data[!, group], data[!, individual], data[!, y])
        j, i = gi[gv], ii[iv]
        isnan(Y[j, i]) || throw(ArgumentError("duplicate record for group $gv, individual $iv"))
        (ismissing(yv) || isnan(yv)) && throw(ArgumentError("missing phenotype for group $gv, individual $iv"))
        Y[j, i] = yv
    end
    return Y, groups, individuals
end

"""
    _rrc_setup(Ys, K)

Rotate individuals by the eigenvectors `U` of K. Returns `(s, U)` with
`s = (W, w, d)`; `U` is `nothing` when K is `nothing` (unrelated individuals).
"""
function _rrc_setup(Ys::AbstractMatrix, K)
    n = size(Ys, 2)
    if K === nothing
        return ((W=Ys, w=ones(n), d=ones(n)), nothing)
    end
    size(K) == (n, n) || throw(DimensionMismatch("K must be $n × $n, got $(size(K))"))
    EK = eigen(Symmetric(Matrix{Float64}(K)))
    U = EK.vectors
    return ((W=Ys * U, w=vec(sum(U; dims=1)), d=max.(EK.values, 0.0)), U)
end

"""
    _rrc_nll(θ, s, o, normx)

-2 REML log likelihood (up to a constant) of the random regression model for
`θ = [x (g); chol(Σ) (o(o+1)/2); log σ²_e]`.
"""
function _rrc_nll(θ::AbstractVector, s, o::Int, normx::Bool=true)
    x, L, σ2 = _rrc_unpack(θ, size(s.W, 1), o, normx)
    Φ = legendre_design(x, o)
    return _reml_rotated(Φ * (L * L') * Φ', σ2, s)
end

"""
    _reml_rotated(C, σ2, s)

-2 REML log likelihood (up to a constant) given the g × g genetic covariance
between groups `C` (for relationship K) and residual variance `σ2`.
"""
function _reml_rotated(C::AbstractMatrix, σ2::Real, s)
    W, w, d = s.W, s.w, s.d
    g, n = size(W)
    λ, Q = eigen(Symmetric(C))
    Z = Q' * W

    nll = 0.0
    @inbounds for k in 1:g
        λk = max(λ[k], 0.0)
        sld = 0.0; sww = 0.0; swz = 0.0; szz = 0.0
        for i in 1:n
            iv = 1.0 / (d[i] * λk + σ2)
            sld -= log(iv)
            sww += w[i]^2 * iv
            swz += w[i] * Z[k, i] * iv
            szz += Z[k, i]^2 * iv
        end
        nll += sld + szz - swz^2 / sww + log(sww)
    end
    return isfinite(nll) ? nll : Inf
end

"""
    _blup_rotated(Φ, Σ, σ2, s)

Group means and BLUP of the (K-rotated) coefficients for genetic values `Φ a_i`
with `vec(A) ~ N(0, K ⊗ Σ)`. The multitrait model is the case `Φ = I`.
"""
function _blup_rotated(Φ::AbstractMatrix, Σ::AbstractMatrix, σ2::Real, s)
    W, w, d = s.W, s.w, s.d
    λ, Q = eigen(Symmetric(Φ * Σ * Φ'))
    λ = max.(λ, 0.0)
    Z = Q' * W

    iV = 1.0 ./ (λ .* d' .+ σ2)                      # g × n
    ν = vec(sum(iV .* Z .* w'; dims=2)) ./ vec(sum(iV .* (w .^ 2)'; dims=2))
    R = (Z .- ν .* w') .* iV                          # V⁻¹(z - ν w) in Q coordinates
    A = (Σ * Φ' * Q * R) .* d'                        # o × n, rotated coefficients
    return (mu = Q * ν, A = A)
end

"""
    _bobyqa(f, θ0, lb, ub; maxeval, xtol_rel)

Minimize `f` with NLopt LN_BOBYQA within box bounds. Returns `(fmin, θ, ret)`.
"""
function _bobyqa(f, θ0::AbstractVector, lb::AbstractVector, ub::AbstractVector;
                 maxeval::Int, xtol_rel::Float64)
    opt = NLopt.Opt(:LN_BOBYQA, length(θ0))
    NLopt.lower_bounds!(opt, lb)
    NLopt.upper_bounds!(opt, ub)
    NLopt.min_objective!(opt, (θ, _) -> f(θ))
    NLopt.xtol_rel!(opt, xtol_rel)
    NLopt.maxeval!(opt, maxeval)
    return NLopt.optimize(opt, clamp.(θ0, lb, ub))
end

function _rrc_unpack(θ::AbstractVector, g::Int, o::Int, normx::Bool=true)
    x = normx ? normalize_covariate(θ[1:g]) : θ[1:g]
    return x, _chol_from(θ, g, o), exp(θ[end])
end

"""
    _chol_from(θ, offset, o)

Lower-triangular `o × o` Cholesky factor from `θ[offset+1 : offset+o(o+1)/2]`
(column-wise; diagonal on log scale).
"""
function _chol_from(θ::AbstractVector, offset::Int, o::Int)
    L = zeros(o, o)
    idx = offset + 1
    for j in 1:o, i in j:o
        L[i, j] = i == j ? exp(θ[idx]) : θ[idx]
        idx += 1
    end
    return L
end

function _rrc_pack_chol(L::AbstractMatrix)
    o = size(L, 1)
    return [i == j ? log(L[i, j]) : L[i, j] for j in 1:o for i in j:o]
end

_rrc_chol_bounds(o::Int, diag_bound, offdiag_bound) =
    [i == j ? diag_bound : offdiag_bound for j in 1:o for i in j:o]

"""
    _rrc_spectral_x(Y)

Starting covariates from the second eigenvector of the between-group
correlation matrix (the first mostly reflects the overall genetic level).
"""
function _rrc_spectral_x(Y::AbstractMatrix)
    E = eigen(Symmetric(cor(Y')))
    return normalize_covariate(E.vectors[:, end - 1])
end
