

"""
    sim_cov(o, c=o+10, r=0; rng)

Sample a covariance matrix for `o` random regression coefficients.
Builds a `(c + r) × o` matrix `X` of U(-0.5, 0.5) entries, scales its rows by
weights `b`, and takes the correlation matrix of the scaled matrix. Variances are
drawn from U(0.5, 1).

Returns `(X, b, corP, covP)`.
"""
function sim_cov(o::Int, c::Int = o + 10, r::Int = 0; rng=Random.default_rng())
    X = rand(rng, c+r, o) .- 0.5
    b = [rand(rng, c); rand(rng, r)]
    corP = cor(Diagonal(b) * X)
    varP = 0.5 .+ rand(rng, o) / 2
    covP = round.(Diagonal(sqrt.(varP)) * corP * Diagonal(sqrt.(varP)), digits = 10)
    return X, b, corP, covP
end

"""
    sim_covar(g; rng)

Sample true covariate locations in [-1, 1] for `g` groups.
One group is placed at -1 and one at 1; the rest are uniform in (-1, 1).
The order of the groups is random.
"""
function sim_covar(g::Int; rng=Random.default_rng())
    return shuffle(rng, [[-1.0]; 2 .* (rand(rng, g - 2) .- 0.5); [1.0]])
end

"""
    sim_M(n, m; rng)

Simulate genotypes (0/1/2) for `n` individuals at `m` biallelic markers under
Hardy-Weinberg equilibrium. Minor allele frequencies are drawn from U(0, 0.5).

Returns `(M, p)`: the `n × m` genotype matrix and the allele frequencies.
"""
function sim_M(n::Int, m::Int; rng=Random.default_rng())
    # Allele frequencies, folded to the minor allele
    p = rand(rng, m)
    p = min.(p, 1 .- p)

    # Genotypes as the sum of two allele draws
    M = Int8.(rand(rng, n, m) .<= p') .+ Int8.(rand(rng, n, m) .<= p')
    return M, p
end

"""
    center_M(M, p)

Center genotypes by subtracting twice the allele frequency of each marker.
"""
center_M(M::AbstractMatrix, p::AbstractVector) = M .- 2 .* p'

"""
    psd_sqrt(A)

Symmetric square root `R` of a positive semi-definite matrix, `R * R' = A`.
Works for singular matrices (eigenvalues below zero are set to zero).
"""
function psd_sqrt(A::AbstractMatrix)
    E = eigen(Symmetric(Matrix{Float64}(A)))
    return E.vectors * Diagonal(sqrt.(max.(E.values, 0.0)))
end

"""
    pc_scores(S, k)

Scores of the rows of a similarity matrix `S` on its first `k` principal axes
(leading eigenvectors of the double-centered `S`), each rescaled to [-1, 1].
Returns a `size(S, 1) × k` matrix.
"""
function pc_scores(S::AbstractMatrix, k::Int)
    g = size(S, 1)
    1 <= k <= g - 1 || throw(ArgumentError("k must be between 1 and $(g - 1)"))
    C = I - fill(1 / g, g, g)
    E = eigen(Symmetric(C * S * C))
    return reduce(hcat, [normalize_covariate(E.vectors[:, end - a + 1]) for a in 1:k])
end

"""
    pc1_scores(S)

Scores of the rows of a similarity matrix `S` on its first principal axis,
rescaled to [-1, 1].
"""
pc1_scores(S::AbstractMatrix) = pc_scores(S, 1)[:, 1]

"""
    sim_phen(; g, o, c, r, m, n, h2, rng)

Simulate phenotypes for a random regression model with genotype-by-environment
interaction, where the environments (groups) are described by observed
environmental covariates of which only some are informative.

Environmental covariates:
- `covGX`: `(c + r) × g` matrix of U(-0.5, 0.5) covariates, columns are groups.
  The first `c` rows are informative, the last `r` rows are not.
- `S` (g × g): the TRUE similarity between groups, the correlation between
  groups over the weighted informative covariates only.
- `xlocs`: the TRUE covariate of each group, PC1 of `S` rescaled to [-1, 1].

In practice only `covGX` is observed, without knowing which rows are
informative, so any similarity built from it is diluted by the `r`
non-informative covariates.

Genetic model: each of `m` markers gets an `o × g` coefficient matrix `B_k` with
`vec(B_k) ~ N(0, S ⊗ covP)`, where `covP` (o × o) is the covariance between the
Legendre coefficients. The effect of marker k in group j is `φ(x_j)' B_k[:, j]`,
so the genetic covariance between groups j and l is `S[j, l] φ(x_j)' covP φ(x_l)`.
Phenotypes are scaled to unit residual variance.

Returns a NamedTuple with `phenotypes` (DataFrame), `h2`, centered genotypes `Z`,
`covP`, `covPX` (matrix used to build covP), `S`, `covGX`, `informative`
(row indices of the informative covariates), `xlocs`, and the true genetic
covariance between groups `G` (for `K = grm(Z)`) and residual variance
`sigma2_e` (= 1) on the scale of the returned phenotypes.
"""
function sim_phen(; g::Int=10, o::Int=20, c::Int=10, r::Int=10, m::Int=100, n::Int=100,
                  h2::Float64=0.25,
                  rng=Random.default_rng())

    c >= 2 || throw(ArgumentError("need at least c = 2 informative covariates"))

    # Covariance between Legendre coefficients (independent of the environments)
    covPX, covPb, corP, covP = sim_cov(o, o + 10, 0; rng=rng)

    # Observed environmental covariates: first c rows informative, last r not
    covGX = rand(rng, c + r, g) .- 0.5
    informative = 1:c

    # True similarity between groups and true covariate, from informative rows only
    w = rand(rng, c)
    S = cor(Diagonal(w) * covGX[informative, :])
    xlocs = pc1_scores(S)

    # Sample markers
    M, allfreq = sim_M(n, m; rng=rng)
    Z = center_M(M, allfreq)

    # Marker effects per group: W[k, j] = φ(x_j)' B_k[:, j], vec(B_k) ~ N(0, S ⊗ covP)
    Φ = Pl.(xlocs, (0:o-1)')                     # g × o Legendre basis
    RP, RS = psd_sqrt(covP), psd_sqrt(S)
    W = zeros(m, g)
    for k in 1:m
        Bk = RP * randn(rng, o, g) * RS'         # o × g
        W[k, :] = vec(sum(Φ' .* Bk; dims=1))
    end

    # Genetic values: individuals × groups
    U = Z * W

    # Build phenotype DataFrame (individuals within groups)
    df = DataFrame(
        individual = repeat(1:n, outer = g),
        group = repeat(1:g, inner = n),
        x = repeat(xlocs, inner = n),
        u = vec(U),
        )

    varu = var(df.u)
    vare = varu * (1 - h2) / h2
    df.e = rand(rng, Normal(0, sqrt(vare)), n * g)
    df.y = (df.u + df.e) ./ sqrt(vare)
    df.e = df.e ./ sqrt(vare)
    df.u = df.u ./ sqrt(vare)

    # True genetic covariance between groups on the returned (scaled) phenotype
    # scale, for relationship K = grm(Z): cov(U) = Z Z' ⊗ (S ∘ Φ covP Φ') and
    # Z Z' = mean(diag(Z Z')) K. The residual variance is 1 after scaling.
    G = mean(sum(abs2, Z; dims=2)) .* (S .* (Φ * covP * Φ')) ./ vare

    return (
        phenotypes = df,
        h2 = h2,
        Z = Z,
        covP = covP,
        covPX = covPX',
        S = S,
        covGX = covGX,
        informative = informative,
        xlocs = xlocs,
        G = G,
        sigma2_e = 1.0,
    )
end

"""
    write_simulation(sim; data_dir)

Write the output of `sim_phen` to CSV files in the given directory:
`phenotypes.csv`, `xlocs.csv` (true covariate per group, in group order),
`Z.csv` (centered genotypes), `covPX.csv`, `covP.csv`, `S.csv`, `covGX.csv` and `h2.csv`.
"""
function write_simulation(sim; data_dir::String="data/raw")
    mkpath(data_dir)
    CSV.write(joinpath(data_dir, "phenotypes.csv"), sim.phenotypes)
    writedlm(joinpath(data_dir, "xlocs.csv"), group_xlocs(sim.phenotypes), ",")
    writedlm(joinpath(data_dir, "Z.csv"), sim.Z, ",")
    writedlm(joinpath(data_dir, "covPX.csv"), sim.covPX, ",")
    writedlm(joinpath(data_dir, "covP.csv"), sim.covP, ",")
    writedlm(joinpath(data_dir, "S.csv"), sim.S, ",")
    writedlm(joinpath(data_dir, "covGX.csv"), sim.covGX, ",")
    writedlm(joinpath(data_dir, "h2.csv"), sim.h2, ",")
end

"""
    read_simulation(data_dir)

Read simulation data written by `write_simulation`.
Returns a NamedTuple with `phenotypes`, `truex`, `h2`, `Z`, `covPX`, `covP`, `S` and `covGX`.
"""
function read_simulation(data_dir::String="data/raw")
    phen = CSV.read(joinpath(data_dir, "phenotypes.csv"), DataFrame)
    truex = vec(readdlm(joinpath(data_dir, "xlocs.csv"), ',', Float64))
    Z = readdlm(joinpath(data_dir, "Z.csv"), ',', Float64)
    covPX = readdlm(joinpath(data_dir, "covPX.csv"), ',', Float64)
    covP = readdlm(joinpath(data_dir, "covP.csv"), ',', Float64)
    S = readdlm(joinpath(data_dir, "S.csv"), ',', Float64)
    covGX = readdlm(joinpath(data_dir, "covGX.csv"), ',', Float64)
    h2 = readdlm(joinpath(data_dir, "h2.csv"), ',', Float64)[1]
    return (phenotypes=phen, truex=truex, h2=h2, Z=Z, covPX=covPX, covP=covP, S=S, covGX=covGX)
end

"""
    group_xlocs(phen)

True covariate value of each group, ordered by group number.
"""
function group_xlocs(phen::DataFrame)
    gx = unique(phen[:, [:group, :x]])
    return gx.x[sortperm(gx.group)]
end
