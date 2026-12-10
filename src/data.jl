# Reading the data sets written by workflow/scripts/simulate.R

"""
    Dataset

One simulated data set (see `workflow/scripts/simulate.R` for the files).

- `params`: simulation parameters, plus the realised `sigma2_e`
- `pedigree`: id, sire, dam, gen (0 = unknown parent)
- `individuals`: id, gen, genotyped, phenotyped, validation
- `records`: rec, id, env, herd, sex, y
- `envs`: env, x_true, w1..wC (observed environmental covariates)
- `truth`: id, env, tbv
- `G0`: true genetic covariance between environments
"""
struct Dataset
    dir::String
    params::Dict{String,Any}
    pedigree::DataFrame
    individuals::DataFrame
    records::DataFrame
    envs::DataFrame
    truth::DataFrame
    G0::Matrix{Float64}
end

nenv(ds::Dataset) = nrow(ds.envs)
sigma2_e(ds::Dataset) = Float64(ds.params["sigma2_e"])

function load_dataset(dir::AbstractString)
    rd(f; kw...) = CSV.read(joinpath(dir, f), DataFrame; kw...)
    params = JSON.parsefile(joinpath(dir, "params.json"))
    ped = rd("pedigree.csv")
    ind = rd("individuals.csv")
    rec = rd("records.csv"; types = Dict(:sex => String))
    envs = rd("envs.csv")
    truth = rd("truth.csv")
    G0 = Matrix{Float64}(CSV.read(joinpath(dir, "G0.csv"), DataFrame; header = false))
    return Dataset(String(dir), params, ped, ind, rec, envs, truth, G0)
end

"""
    load_genotypes(dir) -> (ids, M)

Genotypes from `genotypes.txt` (one line per animal: id, then a string of
0/1/2 codes); `M` is animals × markers, `Int8`.
"""
function load_genotypes(dir::AbstractString)
    lines = readlines(joinpath(dir, "genotypes.txt"))
    n = length(lines)
    ids = Vector{Int}(undef, n)
    first_codes = split(lines[1])[2]
    m = length(first_codes)
    M = Matrix{Int8}(undef, n, m)
    for (i, l) in enumerate(lines)
        idstr, codes = split(l)
        ids[i] = parse(Int, idstr)
        length(codes) == m || error("genotypes.txt: line $i has $(length(codes)) markers, expected $m")
        @inbounds for (j, c) in enumerate(codeunits(codes))
            M[i, j] = Int8(c - UInt8('0'))
        end
    end
    return ids, M
end

"""
    scale_covariate(x) -> z

Map `x` linearly onto [-1, 1] by its range (as GEM does for `leg(x, k)`).
"""
function scale_covariate(x::AbstractVector{<:Real})
    lo, hi = extrema(x)
    hi > lo || return zeros(length(x))
    return @. -1 + 2 * (x - lo) / (hi - lo)
end

"""
    pca_covariate(ds) -> x

Covariate per environment from the observed environmental covariates: the
first principal component of the correlation between environments over all
covariates `w*` (informative and noise alike), scaled to [-1, 1].
"""
function pca_covariate(ds::Dataset)
    wcols = filter(c -> startswith(c, "w"), names(ds.envs))
    isempty(wcols) && error("the data set has no environmental covariates (w1, w2, ...)")
    W = Matrix{Float64}(ds.envs[:, wcols])        # environments × covariates
    S = cor(permutedims(W))                        # environments × environments
    v = eigen(Symmetric(S)).vectors[:, end]        # leading eigenvector
    return scale_covariate(v)
end

"""
    true_covariate(ds) -> x

The true latent covariate per environment, scaled to [-1, 1].
"""
true_covariate(ds::Dataset) = scale_covariate(Float64.(ds.envs.x_true))
