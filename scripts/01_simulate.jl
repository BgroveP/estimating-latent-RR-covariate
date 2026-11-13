# 01_simulate.jl
# Simulate phenotypes for random regression with known covariates.
#
# Usage:
#   julia --project=. scripts/01_simulate.jl
#   julia --project=. scripts/01_simulate.jl --ngroups=30 --nsamples=500 --h2=0.4 --seed=42

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Random

# Parse command-line arguments
function parse_args()
    defaults = Dict(
        "ngroups" => 20,
        "order" => 4,
        "nsamples" => 100,
        "h2" => 0.25,
        "seed" => 123,
        "output" => joinpath(@__DIR__, "..", "data", "raw")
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
println("Simulation parameters:")
for (k, v) in args
    println("  $k = $v")
end

rng = MersenneTwister(args["seed"])

sim = simulate_phenotypes(
    ngroups = args["ngroups"],
    order = args["order"],
    nsamples = args["nsamples"],
    h2 = args["h2"],
    rng = rng
)

write_simulation(sim; data_dir = args["output"])

println("\nSimulation written to $(args["output"])")
println("  phenotypes.csv  ($(nrow(sim.phenotypes)) rows)")
println("  correlations.csv ($(size(sim.corP)) genetic correlation matrix)")
println("  xlocs.csv       ($(length(sim.xlocs)) true covariate values)")
println("  u.csv           ($(size(sim.u)) true breeding values)")
println("\nTrue covariate range: [$(minimum(sim.xlocs)), $(maximum(sim.xlocs))]")
