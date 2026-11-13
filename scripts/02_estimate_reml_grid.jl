# 02_estimate_reml_grid.jl
# Estimate covariates using REML with grid search over the log-likelihood.
# Iteratively: fit model -> grid search covariates -> refit model.
#
# Usage:
#   julia --project=. scripts/02_estimate_reml_grid.jl
#   julia --project=. scripts/02_estimate_reml_grid.jl --niterations=10

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Random
using DelimitedFiles

function parse_args()
    defaults = Dict(
        "niterations" => 10,
        "order" => 4,
        "seed" => 42,
        "data_dir" => joinpath(@__DIR__, "..", "data", "raw"),
        "output_dir" => joinpath(@__DIR__, "..", "data", "output"),
        "grid_step" => 0.2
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

println("Loaded data: $ngroups groups, $nsamples samples per group")
println("True covariates: $(round.(truex, digits=3))")

# Prepare true design matrix for baseline
Xtrue, phen_true = prepare_design(phen, truex, order)
atrue = predict_breeding_values(Xtrue, trueu')

# --- Baseline: fit with true covariates ---
println("\n=== Baseline (true covariates) ===")
result_true = fit_reml(phen, truex, order; fixed_group=false)
a_true = predict_breeding_values(result_true.X, result_true.u, ngroups)
acc_true = compute_accuracy(atrue, a_true)
println("Accuracy with true covariates: $(round(acc_true, digits=4))")

# --- Initial random covariates ---
println("\n=== Initial (random covariates) ===")
x_init = estimate_covariate_random(ngroups; rng=rng)
result_init = fit_reml(phen, x_init, order)
a_init = predict_breeding_values(result_init.X, result_init.u, ngroups)
acc_init = compute_accuracy(atrue, a_init)
cov_acc_init = compute_covariate_accuracy(truex, x_init)
println("Breeding value accuracy: $(round(acc_init, digits=4))")
println("Covariate accuracy:      $(round(cov_acc_init, digits=4))")

# --- Iterative grid search ---
println("\n=== Iterative estimation ($niterations iterations) ===")
x = copy(x_init)
o_log = Float64[]       # breeding value accuracy per iteration
ox_log = Float64[]      # covariate accuracy per iteration
avgx = zeros(ngroups, niterations)

for iter in 1:niterations
    # Grid search for better covariates
    x_new = estimate_covariate_gridsearch(
        phen, result_init.u, result_init.residual_sigma, result_init.fixed_effects,
        order, ngroups, nsamples;
        grid_range = -1.0:args["grid_step"]:1.0
    )
    x = normalize_covariate(x_new)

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
writedlm(joinpath(args["output_dir"], "o.csv"), o_log, ",")
writedlm(joinpath(args["output_dir"], "x.csv"), ox_log, ",")
writedlm(joinpath(args["output_dir"], "xlocs_estimated.csv"), x_final, ",")

println("\nResults saved to $(args["output_dir"])")
println("Summary:")
println("  True covariates:  BV acc = $(round(acc_true, digits=4))")
println("  Random init:      BV acc = $(round(acc_init, digits=4)), Cov acc = $(round(cov_acc_init, digits=4))")
println("  After $niterations iters: BV acc = $(round(acc_final, digits=4)), Cov acc = $(round(cov_acc_final, digits=4))")
