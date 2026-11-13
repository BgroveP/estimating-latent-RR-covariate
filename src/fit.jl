# ── Single entry point for estimating the random regression model ────────
#
# Model (g groups × n individuals; an individual may lack records in any groups):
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
# Two exact REML evaluators are used, chosen from the data:
#
# Complete data (every individual observed in every group): O(g n) per call
# after two rotations
#   1. individuals by the eigenvectors U of K   (once):        Ỹ = Y U
#   2. groups by the eigenvectors Q of ΦΣΦ'     (per call):    Z = Q' Ỹ
# after which every element Z[k, i] is independent with variance
# d_i λ_k + σ²_e and mean ν_k w_i, where w = U' 1.
#
# Missing records: Henderson's mixed model equations,
#     -2 log L_R = N log σ²_e + log|K ⊗ Σ| + log|C| + y'Py,
# where C is the MME coefficient matrix. With K = I the coefficients are
# absorbed individual by individual (O(n g o²) per call); with a relationship
# matrix C is a dense (g + o n) square matrix (O((o n)³) per call).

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
            x0=nothing, nstarts=5, maxeval=20_000, xtol_rel=1e-8, rng)

Estimate all parameters of the random regression model

    y_ij = μ_j + φ(x_j)' a_i + e_ij,   vec(A) ~ N(0, K ⊗ Σ),   e_ij ~ N(0, σ²_e)

by REML, where φ is the Legendre basis of order `o` (degrees 0 … o-1) and the
group covariates x are unknown. Group means μ are fixed effects; the
coefficients a_i are predicted by BLUP.

Each individual has at most one record per group. Records may be missing:
either the row is absent, or the phenotype is `missing`/`NaN`. Complete data
uses a fast exact evaluator; data with missing records uses the mixed model
equations, which is exact but slower when `K` is given (cost grows as (o n)³).

# Arguments
- `data`: long-format DataFrame
- `o`: order of the random regression (number of coefficients); must be `< g`
- `y`, `group`, `individual`: column names
- `K`: `n × n` relationship matrix with rows in `sort(unique(data[!, individual]))`
  order (e.g. `grm(Z)`). `nothing` treats individuals as unrelated (K = I).
  With missing records `K` must be positive definite (add a small ridge if needed).
- `x0`: optional starting covariates (one per group, in sorted group order)
- `nstarts`: number of optimizer starts (the first is spectral or `x0`, the rest random)
- `maxeval`, `xtol_rel`: NLopt stopping criteria per start
- `rng`: random number generator for the random starts

# Returns
NamedTuple with
- `x`: estimated covariate per group, on [-1, 1]
- `groups`, `individuals`: labels in the order used by all outputs
- `Sigma`: o × o covariance of the regression coefficients
- `sigma2_e`: residual variance
- `mu`: group means
- `A`: o × n BLUP of the regression coefficients
- `u`: g × n predicted genetic values φ(x_j)' a_i, also for missing records
- `observed`: g × n Bool matrix of which records were observed
- `nll`: -2 REML log likelihood of the best start (standardized phenotypes, up to a
  constant that differs between complete and incomplete data)
- `nll_starts`: the same for every start
- `ret`: NLopt return code of the best start
"""
function fit_rrc(data::DataFrame, o::Int;
                 y::Symbol=:y, group::Symbol=:group, individual::Symbol=:individual,
                 K::Union{Nothing,AbstractMatrix}=nothing,
                 x0::Union{Nothing,AbstractVector}=nothing,
                 nstarts::Int=5, maxeval::Int=20_000, xtol_rel::Float64=1e-8,
                 rng::AbstractRNG=Random.default_rng())

    Y, groups, individuals = _rrc_phenotypes(data, y, group, individual)
    g, n = size(Y)
    o >= 1 || throw(ArgumentError("order o must be at least 1"))
    o < g || throw(ArgumentError("order o=$o must be smaller than the number of groups g=$g, otherwise x is not identifiable"))
    nstarts >= 1 || throw(ArgumentError("nstarts must be at least 1"))
    K === nothing || size(K) == (n, n) ||
        throw(DimensionMismatch("K must be $n × $n, got $(size(K))"))

    observed = .!isnan.(Y)
    all(any(observed; dims=2)) || throw(ArgumentError("every group needs at least one observed record"))
    complete = all(observed)

    # Standardize phenotypes so that bounds and starting values are scale free
    ym, ys = mean(Y[observed]), std(Y[observed])
    Ys = (Y .- ym) ./ ys

    if complete
        # Rotate individuals by the eigenvectors of K
        if K === nothing
            U = nothing
            d = ones(n)
            W = Ys
            w = ones(n)
        else
            EK = eigen(Symmetric(Matrix{Float64}(K)))
            U = EK.vectors
            d = max.(EK.values, 0.0)
            W = Ys * U
            w = vec(sum(U; dims=1))
        end
        s = (W=W, w=w, d=d, o=o)
        objective = θ -> _rrc_nll(θ, s)
    else
        s = _rrc_mme_data(Ys, observed, K, o)
        objective = θ -> _rrc_mme(θ, s).nll
    end

    # Bounds: x in [-1, 1], Cholesky log-diagonal and off-diagonal, log σ²_e
    nL = o * (o + 1) ÷ 2
    lb = vcat(fill(-1.0, g), _rrc_chol_bounds(o, -15.0, -10.0), -15.0)
    ub = vcat(fill(1.0, g), _rrc_chol_bounds(o, 5.0, 10.0), 5.0)

    # Starting values for the variance parameters: half genetic, half residual
    L0 = Matrix(sqrt(0.5 / o) * I, o, o)
    v0 = vcat(_rrc_pack_chol(L0), log(0.5))

    starts = Vector{Vector{Float64}}(undef, nstarts)
    starts[1] = vcat(x0 === nothing ? _rrc_spectral_x(Ys, observed) : normalize_covariate(Float64.(x0)), v0)
    for k in 2:nstarts
        starts[k] = vcat(2 .* rand(rng, g) .- 1, v0)
    end

    best = (f=Inf, θ=starts[1], ret=:NOT_RUN)
    nll_starts = fill(Inf, nstarts)
    for (k, θ0) in enumerate(starts)
        opt = NLopt.Opt(:LN_BOBYQA, length(θ0))
        NLopt.lower_bounds!(opt, lb)
        NLopt.upper_bounds!(opt, ub)
        NLopt.min_objective!(opt, (θ, _) -> objective(θ))
        NLopt.xtol_rel!(opt, xtol_rel)
        NLopt.maxeval!(opt, maxeval)
        f, θ, ret = NLopt.optimize(opt, clamp.(θ0, lb, ub))
        nll_starts[k] = f
        if f < best.f
            best = (f=f, θ=θ, ret=ret)
        end
    end

    # Estimates on the standardized scale
    x, L, σ2 = _rrc_unpack(best.θ, g, o)
    Σ = L * L'
    Φ = legendre_design(x, o)
    if complete
        blup = _rrc_blup(Φ, Σ, σ2, s)
        A = U === nothing ? blup.A : blup.A * U'
    else
        blup = _rrc_mme(best.θ, s; solve=true)
        A = blup.A
    end

    # Back to the original phenotype scale
    return (
        x = x,
        groups = groups,
        individuals = individuals,
        Sigma = ys^2 .* Σ,
        sigma2_e = ys^2 * σ2,
        mu = ym .+ ys .* blup.mu,
        A = ys .* A,
        u = ys .* (Φ * A),
        observed = observed,
        nll = best.f,
        nll_starts = nll_starts,
        ret = best.ret,
    )
end

# ── Internals ─────────────────────────────────────────────────────────────

"""
    _rrc_phenotypes(data, y, group, individual)

Reshape long-format data into a `g × n` matrix with groups and individuals in
sorted label order. Missing records (absent rows, `missing` or `NaN`) are `NaN`.
Throws on duplicate records.
"""
function _rrc_phenotypes(data::DataFrame, y::Symbol, group::Symbol, individual::Symbol)
    groups = sort(unique(data[!, group]))
    individuals = sort(unique(data[!, individual]))
    g, n = length(groups), length(individuals)

    gi = Dict(v => k for (k, v) in enumerate(groups))
    ii = Dict(v => k for (k, v) in enumerate(individuals))
    Y = fill(NaN, g, n)
    seen = falses(g, n)
    for (gv, iv, yv) in zip(data[!, group], data[!, individual], data[!, y])
        j, i = gi[gv], ii[iv]
        seen[j, i] && throw(ArgumentError("duplicate record for group $gv, individual $iv"))
        seen[j, i] = true
        Y[j, i] = ismissing(yv) ? NaN : Float64(yv)
    end
    return Y, groups, individuals
end

"""
    _rrc_nll(θ, s)

-2 REML log likelihood (up to a constant) for parameters
`θ = [x (g); chol(Σ) (o(o+1)/2); log σ²_e]` and rotated data `s`.
"""
function _rrc_nll(θ::AbstractVector, s)
    W, w, d, o = s.W, s.w, s.d, s.o
    g, n = size(W)
    x, L, σ2 = _rrc_unpack(θ, g, o)
    Φ = legendre_design(x, o)
    λ, Q = eigen(Symmetric(Φ * (L * L') * Φ'))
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
    _rrc_blup(Φ, Σ, σ2, s)

Group means and BLUP of the (K-rotated) regression coefficients.
"""
function _rrc_blup(Φ::AbstractMatrix, Σ::AbstractMatrix, σ2::Real, s)
    W, w, d = s.W, s.w, s.d
    g, n = size(W)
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
    _rrc_mme_data(Y, observed, K, o)

Pre-computed quantities for the mixed-model-equation REML (`_rrc_mme`).
"""
function _rrc_mme_data(Y::AbstractMatrix, observed::AbstractMatrix{Bool}, K, o::Int)
    g, n = size(Y)
    obs = [findall(view(observed, :, i)) for i in 1:n]
    yobs = [Y[obs[i], i] for i in 1:n]
    Kinv = nothing
    if K !== nothing
        F = cholesky(Symmetric(Matrix{Float64}(K)); check=false)
        issuccess(F) || throw(ArgumentError(
            "K must be positive definite when records are missing; try K + 1e-4I"))
        Kinv = inv(F)
    end
    return (obs=obs, yobs=yobs,
            ng=vec(sum(observed; dims=2)),
            Xty=[sum(Y[j, observed[j, :]]) for j in 1:g],
            yty=sum(abs2, Y[observed]),
            N=count(observed), g=g, n=n, o=o, Kinv=Kinv)
end

"""
    _rrc_mme(θ, s; solve=false)

-2 REML log likelihood (up to a constant) from Henderson's mixed model
equations, for data with missing records. With `solve=true` also returns the
group means `mu` and the `o × n` BLUP `A`.
"""
function _rrc_mme(θ::AbstractVector, s; solve::Bool=false)
    g, n, o = s.g, s.n, s.o
    x, L, σ2 = _rrc_unpack(θ, g, o)
    Φ = legendre_design(x, o)
    FΣ = cholesky(Symmetric(L * L'); check=false)
    issuccess(FΣ) || return (nll=Inf, mu=nothing, A=nothing)
    Σi = inv(FΣ)
    logdetG = n * logdet(FΣ)          # log|K ⊗ Σ| without the constant o log|K|
    fail = (nll=Inf, mu=nothing, A=nothing)

    if s.Kinv === nothing
        # Unrelated individuals: absorb each individual's coefficients
        Cbb = Matrix(Diagonal(s.ng ./ σ2))
        rb = s.Xty ./ σ2
        ldC = 0.0
        quad = s.yty / σ2
        Ts = solve ? Vector{Matrix{Float64}}(undef, n) : nothing
        ts = solve ? Vector{Vector{Float64}}(undef, n) : nothing
        for i in 1:n
            oi = s.obs[i]
            Φi = Φ[oi, :]
            Fa = cholesky(Symmetric(Φi' * Φi ./ σ2 .+ Σi); check=false)
            issuccess(Fa) || return fail
            ldC += logdet(Fa)
            Cab = zeros(o, g)
            Cab[:, oi] = Φi' ./ σ2
            ra = Φi' * s.yobs[i] ./ σ2
            T = Fa \ Cab                  # o × g
            t = Fa \ ra
            Cbb .-= Cab' * T
            rb .-= Cab' * t
            quad -= dot(ra, t)
            if solve
                Ts[i] = T
                ts[i] = t
            end
        end
        Fb = cholesky(Symmetric(Cbb); check=false)
        issuccess(Fb) || return fail
        ldC += logdet(Fb)
        μ = Fb \ rb
        quad -= dot(rb, μ)
        nll = s.N * log(σ2) + logdetG + ldC + quad
        A = solve ? reduce(hcat, [ts[i] .- Ts[i] * μ for i in 1:n]) : nothing
        return (nll=nll, mu=μ, A=A)
    else
        # Related individuals: dense MME, unknowns [μ (g); vec(A) (o n)]
        q = o * n
        C = zeros(g + q, g + q)
        r = zeros(g + q)
        C[1:g, 1:g] = Diagonal(s.ng ./ σ2)
        r[1:g] = s.Xty ./ σ2
        for i in 1:n
            b = g + (i - 1) * o .+ (1:o)
            oi = s.obs[i]
            Φi = Φ[oi, :]
            C[oi, b] = Φi ./ σ2
            C[b, oi] = Φi' ./ σ2
            C[b, b] = Φi' * Φi ./ σ2
            r[b] = Φi' * s.yobs[i] ./ σ2
        end
        C[g+1:end, g+1:end] .+= kron(s.Kinv, Σi)
        F = cholesky!(Symmetric(C); check=false)
        issuccess(F) || return fail
        sol = F \ r
        nll = s.N * log(σ2) + logdetG + logdet(F) + s.yty / σ2 - dot(r, sol)
        return (nll=nll, mu=sol[1:g], A=reshape(sol[g+1:end], o, n))
    end
end

function _rrc_unpack(θ::AbstractVector, g::Int, o::Int)
    x = normalize_covariate(θ[1:g])
    L = zeros(o, o)
    idx = g + 1
    for j in 1:o, i in j:o
        L[i, j] = i == j ? exp(θ[idx]) : θ[idx]
        idx += 1
    end
    return x, L, exp(θ[end])
end

function _rrc_pack_chol(L::AbstractMatrix)
    o = size(L, 1)
    return [i == j ? log(L[i, j]) : L[i, j] for j in 1:o for i in j:o]
end

_rrc_chol_bounds(o::Int, diag_bound, offdiag_bound) =
    [i == j ? diag_bound : offdiag_bound for j in 1:o for i in j:o]

"""
    _rrc_spectral_x(Y, observed)

Starting covariates from the second eigenvector of the between-group
correlation matrix (the first mostly reflects the overall genetic level).
Missing records are filled with their group mean.
"""
function _rrc_spectral_x(Y::AbstractMatrix, observed::AbstractMatrix{Bool})
    Yf = copy(Y)
    for j in axes(Y, 1)
        Yf[j, .!observed[j, :]] .= mean(Y[j, observed[j, :]])
    end
    C = cor(Yf')
    E = eigen(Symmetric(C))
    v = E.vectors[:, end - 1]
    return normalize_covariate(v)
end
