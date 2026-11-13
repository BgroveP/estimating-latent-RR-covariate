# 05_estimate_nlopt.jl
# Estimate covariates using NLopt global optimization with custom objective functions.
# Iteratively: fit model -> NLopt optimize covariates -> refit model.
#
# Usage:
#   julia --project=. scripts/05_estimate_nlopt.jl
#   julia --project=. scripts/05_estimate_nlopt.jl --niterations=5 --objective=projection --maxtime=60

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Random
using DelimitedFiles
using LinearAlgebra
using Statistics
using DataFrames

function parse_args()
    defaults = Dict(
        "niterations" => 5,
        "order" => 4,
        "seed" => 42,
        "objective" => "projection",   # covmatch, llik, llik_scales, projection, residual_adj
        "maxtime" => 60.0,
        "data_dir" => joinpath(@__DIR__, "..", "data", "raw"),
        "output_dir" => joinpath(@__DIR__, "..", "data", "output")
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

# Read simulation data
data = read_simulation(args["data_dir"])
phen = data.phenotypes
truex = data.truex
trueu = data.trueu
ngroups = length(unique(phen.group))
nsamples = Int(nrow(phen) / ngroups)
order = args["order"]
niterations = args["niterations"]
objective = Symbol(args["objective"])

println("Loaded data: $ngroups groups, $nsamples samples per group")
println("NLopt objective: $objective, $niterations iterations, maxtime=$(args["maxtime"])s")

# Prepare true design matrix for baseline
Xtrue, _ = prepare_design(phen, truex, order)
atrue = predict_breeding_values(Xtrue, trueu')

# --- Baseline: fit with true covariates ---
println("\n=== Baseline (true covariates) ===")
result_true = fit_reml(phen, truex, order; fixed_group=false)
a_true = predict_breeding_values(result_true.X, result_true.u, ngroups)
acc_true = compute_accuracy(atrue, a_true)
println("Accuracy with true covariates: $(round(acc_true, digits=4))")

# --- Initial random covariates ---
println("\n=== Initial (random covariates) ===")
x = estimate_covariate_random(ngroups; rng=rng)
result = fit_reml(phen, x, order)
a = predict_breeding_values(result.X, result.u, ngroups)
acc_init = compute_accuracy(atrue, a)
cov_acc_init = compute_covariate_accuracy(truex, x)
println("Breeding value accuracy: $(round(acc_init, digits=4))")
println("Covariate accuracy:      $(round(cov_acc_init, digits=4))")

# --- Iterative NLopt estimation ---
println("\n=== Iterative NLopt estimation ($niterations iterations, objective=$objective) ===")
o_log = Float64[]       # breeding value accuracy per iteration
ox_log = Float64[]      # covariate accuracy per iteration
avgx = zeros(ngroups, niterations)

for iter in 1:niterations
    # Compute observed covariance K and group means r from current predictions
    phen_a = copy(phen)
    phen_a.a = a
    Z = Array(unstack(phen_a[:, [:individual, :group, :a]], :group, :a)[:, 2:end])
    K = cov(Z)
    r = combine(groupby(phen, :group), :y => mean => :y).y

    # NLopt global optimization
    nlopt_result = estimate_covariate_nlopt(K, r, order, ngroups, x;
                                             objective=objective,
                                             maxtime=args["maxtime"])
    x = nlopt_result.x

    # Optional: local refinement
    nlopt_local = estimate_covariate_nlopt_local(K, r, order, ngroups, x;
                                                   objective=objective,
                                                   maxtime=args["maxtime"] / 10)
    if nlopt_local.f < nlopt_result.f
        x = nlopt_local.x
    end

    # Refit model with new covariates
    result = fit_reml(phen, x, order)
    a = predict_breeding_values(result.X, result.u, ngroups)

    acc = compute_accuracy(atrue, a)
    cov_acc = compute_covariate_accuracy(truex, x)

    push!(o_log, acc)
    push!(ox_log, cov_acc)
    avgx[:, iter] = x

    println("Iter $iter: BV accuracy = $(round(acc, digits=4)), Covariate accuracy = $(round(cov_acc, digits=4))")
end

# --- Final averaged covariate ---
println("\n=== Final (averaged covariate) ===")
x_final = average_covariate(avgx, niterations)
result_final = fit_reml(phen, x_final, order)
a_final = predict_breeding_values(result_final.X, result_final.u, ngroups)
acc_final = compute_accuracy(atrue, a_final)
cov_acc_final = compute_covariate_accuracy(truex, x_final)
println("Breeding value accuracy: $(round(acc_final, digits=4))")
println("Covariate accuracy:      $(round(cov_acc_final, digits=4))")

# --- Save results ---
mkpath(args["output_dir"])
prefix = joinpath(args["output_dir"], "nlopt_$(args["objective"])")
writedlm("$(prefix)_o.csv", o_log, ",")
writedlm("$(prefix)_x.csv", ox_log, ",")
writedlm("$(prefix)_xlocs_estimated.csv", x_final, ",")
writedlm("$(prefix)_xlocs_all_iterations.csv", avgx, ",")

println("\nResults saved to $(args["output_dir"]) with prefix 'nlopt_$(args["objective"])'")
println("Summary:")
println("  True covariates:  BV acc = $(round(acc_true, digits=4))")
println("  Random init:      BV acc = $(round(acc_init, digits=4)), Cov acc = $(round(cov_acc_init, digits=4))")
println("  After $niterations iters: BV acc = $(round(acc_final, digits=4)), Cov acc = $(round(cov_acc_final, digits=4))")
