using CSV
using DataFrames
using DelimitedFiles
using Distributions
using LinearAlgebra
using Random

"""
    simulate_genetic_covariance(order; rng)

Sample a genetic covariance matrix for random regression coefficients.
Returns (corP, covP) where corP is the correlation matrix and covP is the covariance matrix.
"""
function sim_cov(o, c::Int = g + 1, p::Float64=1.0; rng=Random.default_rng())
    X = rand(rng, c, o) .- 0.5
    b = rand(rng, c) .* (rand(rng, c) .<= p)
    corP = cor(Diagonal(b) * X)
    varP = 0.5 .+ rand(rng, o) / 2
    covP = round.(Diagonal(sqrt.(varP)) * corP * Diagonal(sqrt.(varP)), digits = 10)
    return X, b, corP, covP
end

"""
    simulate_covariates(ngroups; rng)

Sample true covariate locations in [-1, 1].
First group is -1, last group is 1, intermediate groups are random.
"""
function sim_covar(g::Int; rng=Random.default_rng())
    return sample([[-1.0]; 2 * (rand(rng, g - 2) .- 0.5); [1.0]], g, replace = false)
end

"""
    simulate_phenotypes(; ngroups, order, nsamples, h2, rng)

Simulate phenotypes for a random regression model.
Returns a NamedTuple with phenotypes DataFrame, true covariates, true breeding values,
genetic correlation matrix, and genetic covariance matrix.
"""

function sim_M(n,m)

    o = zeros(Int8, n, m)
    
    # Allele frequencies
    p = rand(m)
    p = (1 .- p) .* (p .>= 0.5) + p .* (p .< 0.5)

    # Genotypes
    for i in 1:n
        o[i,:] = (rand(m) .<= p) + (rand(m) .<= p)
    end
    
    return o, p
end

function center_M(M, p)

    Z = zeros(size(M))
    for i in axes(M, 2)
        Z[:,i] = M[:,i] .- 2*p[i]
    end
    return Z
end

function sim_phen(; g::Int=10, o::Int=20, c::Int=10*o, m::Int=100, p= 0.5, n::Int=100, h2::Float64=0.25, pmissing = 0.3, rng=Random.default_rng())
    
    # Sample GxE
    covPX, covPb, corP, covP = sim_cov(o, c, p; rng=rng)
    xlocs = sim_covar(g; rng=rng)

    # Sample markers
    M, allfreq = sim_M(n,m)

    # Genetic similarity matrix
    Z = center_M(M, allfreq)
    G = Z * Z'
    G = 1/mean(diag(G)) * G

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
    X = zeros(size(df, 1), o)
    for i in 1:o
        X[:, i] = repeat(Pl.(xlocs, i), inner = n)
    end
    U = vcat(repeat([M * b'], g)...)

    df.u = diag(X * U')
    varu = var(df.u)
    vare = varu * (1 - h2) / h2
    df.e = rand(rng, Normal(0, sqrt(vare)), n * g)
    df.y = (df.u + df.e) ./ sqrt(vare)
    df.e = df.e ./ sqrt(vare)
    df.u = df.u ./ sqrt(vare)

    return (
        phenotypes = df,
        xlocs = xlocs,
        corP = corP,
        covP = covP,
        h2 = h2,
        M = M,
        covPX = covPX
    )
end

"""
    write_simulation(sim; data_dir)

Write simulation results to CSV files in the given directory.
"""
function write_simulation(sim; data_dir::String="data/raw")
    mkpath(data_dir)
    CSV.write(joinpath(data_dir, "phenotypes.csv"), sim.phenotypes)
    writedlm(joinpath(data_dir, "correlations.csv"), sim.corP, ",")
    writedlm(joinpath(data_dir, "xlocs.csv"), sim.xlocs, ",")
    writedlm(joinpath(data_dir, "u.csv"), sim.u, ",")
end

"""
    read_simulation(data_dir)

Read simulation data from CSV files.
Returns a NamedTuple with phenotypes, truex, trueu, corP.
"""
function read_simulation(data_dir::String="data/raw")
    phen = CSV.read(joinpath(data_dir, "phenotypes.csv"), DataFrame)
    truex = CSV.read(joinpath(data_dir, "xlocs.csv"), DataFrame, header=false).Column1
    trueu = Array(CSV.read(joinpath(data_dir, "u.csv"), DataFrame, header=false))'
    corP = readdlm(joinpath(data_dir, "correlations.csv"), ',', Float64)
    return (phenotypes=phen, truex=truex, trueu=trueu, corP=corP)
end
