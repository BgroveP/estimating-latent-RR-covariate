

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
    sim_phen(; g, o, c, m, r, n, h2, rng)

Simulate phenotypes for a random regression model with genotype-by-environment
interaction. Each of `m` markers gets `o` Legendre coefficients drawn from
MVN(0, covP); individual coefficients are `Z * b'`, and the genetic value in
environment x is the Legendre basis at x times these coefficients. Phenotypes are
scaled to unit residual variance.

Returns a NamedTuple with `phenotypes` (DataFrame), `h2`, centered genotypes `Z`,
and `covPX` (the transposed matrix used to build covP).
"""
function sim_phen(; g::Int=10, o::Int=20, c::Int=o+10, m::Int=100, r=10, n::Int=100, h2::Float64=0.25, rng=Random.default_rng())
    
    # Sample GxE
    covPX, covPb, corP, covP = sim_cov(o, c, r; rng=rng)
    xlocs = sim_covar(g; rng=rng)

    # Sample markers
    M, allfreq = sim_M(n,m)
    Z = center_M(M, allfreq)

    # Sample marker effects
    distP = MvNormal(zeros(o), covP)
    b = rand(rng, distP, m)

    # Build phenotype DataFrame
    df = DataFrame(
        individual = repeat(1:n, outer = g),
        group = repeat(1:g, inner = n),
        x = repeat(xlocs, inner = n),
        u = 0.0,
        e = 0.0
        )
        
    # Build design matrix and calculate genetic values
    X = ones(size(df, 1), o)
    for i in 1:o
        X[:, i] = repeat(Pl.(xlocs, i - 1), inner = n)
    end
    U = vcat(repeat([Z * b'], g)...)

    df.u = diag(X * U')
    varu = var(df.u)
    vare = varu * (1 - h2) / h2
    df.e = rand(rng, Normal(0, sqrt(vare)), n * g)
    df.y = (df.u + df.e) ./ sqrt(vare)
    df.e = df.e ./ sqrt(vare)
    df.u = df.u ./ sqrt(vare)

    return (
        phenotypes = df,
        h2 = h2,
        Z = Z,
        covPX = covPX'
    )
end

"""
    write_simulation(sim; data_dir)

Write the output of `sim_phen` to CSV files in the given directory:
`phenotypes.csv`, `xlocs.csv` (true covariate per group, in group order),
`Z.csv` (centered genotypes), `covPX.csv` and `h2.csv`.
"""
function write_simulation(sim; data_dir::String="data/raw")
    mkpath(data_dir)
    CSV.write(joinpath(data_dir, "phenotypes.csv"), sim.phenotypes)
    writedlm(joinpath(data_dir, "xlocs.csv"), group_xlocs(sim.phenotypes), ",")
    writedlm(joinpath(data_dir, "Z.csv"), sim.Z, ",")
    writedlm(joinpath(data_dir, "covPX.csv"), sim.covPX, ",")
    writedlm(joinpath(data_dir, "h2.csv"), sim.h2, ",")
end

"""
    read_simulation(data_dir)

Read simulation data written by `write_simulation`.
Returns a NamedTuple with `phenotypes`, `truex`, `h2`, `Z` and `covPX`.
"""
function read_simulation(data_dir::String="data/raw")
    phen = CSV.read(joinpath(data_dir, "phenotypes.csv"), DataFrame)
    truex = vec(readdlm(joinpath(data_dir, "xlocs.csv"), ',', Float64))
    Z = readdlm(joinpath(data_dir, "Z.csv"), ',', Float64)
    covPX = readdlm(joinpath(data_dir, "covPX.csv"), ',', Float64)
    h2 = readdlm(joinpath(data_dir, "h2.csv"), ',', Float64)[1]
    return (phenotypes=phen, truex=truex, h2=h2, Z=Z, covPX=covPX)
end

"""
    group_xlocs(phen)

True covariate value of each group, ordered by group number.
"""
function group_xlocs(phen::DataFrame)
    gx = unique(phen[:, [:group, :x]])
    return gx.x[sortperm(gx.group)]
end
