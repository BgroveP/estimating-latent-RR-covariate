# 04_ols_baseline.jl
# OLS baseline: demonstrate covariate estimation with known random effects.
# For each group, find the covariate value that minimizes the residual sum of squares.
#
# Usage:
#   julia --project=. scripts/04_ols_baseline.jl
#   julia --project=. scripts/04_ols_baseline.jl --ngroups=8 --nsamples=100

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Distributions
using Plots
using Statistics
using Random

function parse_args()
    defaults = Dict(
        "ngroups" => 8,
        "nsamples" => 100,
        "seed" => 42,
        "output_dir" => joinpath(@__DIR__, "..", "plots")
    )
    for arg in ARGS
        if occursin("=", arg)
            key, val = split(arg, "="; limit=2)
            key = replace(key, "--" => "")
            if haskey(defaults, key)
                defaults[key] = defaults[key] isa String ? val : parse(typeof(defaults[key]), val)
            end
        end
    end
    return defaults
end

args = parse_args()
rng = MersenneTwister(args["seed"])
ngroups = args["ngroups"]
nsamples = args["nsamples"]
ntotal = ngroups * nsamples

# Simulate simple OLS data with known random effects
adist = Normal(0, 1)
a1 = rand(rng, adist, ntotal)
a2 = rand(rng, adist, ntotal)
a3 = rand(rng, adist, ntotal)
e1 = rand(rng, adist, ntotal)

# True covariate
x = 2 * (rand(rng, ngroups) .- 0.5)
x1 = repeat(x, inner=nsamples)

# Phenotype
y = x1 .* a1 + x1 .^ 2 .* a2 + x1 .^ 3 .* a3 .+ e1

mkpath(args["output_dir"])

# For each group, find the covariate that minimizes RSS
xvec = collect(-1:0.01:1)
estimates = Float64[]
truths = Float64[]

for g in 1:ngroups
    idx = repeat([i == g for i in 1:ngroups], inner=nsamples)
    yvec = [mean((y[idx] .- (xv .* a1[idx] .+ xv^2 .* a2[idx] .+ xv^3 .* a3[idx]))' *
                 (y[idx] .- (xv .* a1[idx] .+ xv^2 .* a2[idx] .+ xv^3 .* a3[idx])))
            for xv in xvec]

    x_est = xvec[argmin(yvec)]
    push!(estimates, x_est)
    push!(truths, x[g])

    p = plot(xvec, yvec, label="RSS curve", xlabel="Covariate value", ylabel="RSS")
    plot!(p, [x[g], x[g]], [0.0, maximum(yvec)], label="True", line=:dash)
    plot!(p, [x_est, x_est], [0.0, maximum(yvec)], label="Estimate", line=:dot)
    savefig(p, joinpath(args["output_dir"], "baseline_$(g).png"))
end

println("OLS baseline results:")
println("  Correlation(true, estimated) = $(round(cor(truths, estimates), digits=4))")
for g in 1:ngroups
    println("  Group $g: true=$(round(x[g], digits=3)), estimated=$(round(estimates[g], digits=3))")
end
