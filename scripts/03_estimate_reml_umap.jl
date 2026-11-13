# 03_estimate_reml_umap.jl
# Estimate covariates using REML with UMAP-based covariate inference.
# Iteratively: fit model -> UMAP on breeding values -> refit model.
#
# Usage:
#   julia --project=. scripts/03_estimate_reml_umap.jl
#   julia --project=. scripts/03_estimate_reml_umap.jl --niterations=30 --method=umap

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Random
using DelimitedFiles

function parse_args()
    defaults = Dict(
        "niterations" => 30,
        "order" => 4,
        "seed" => 42,
        "method" => "umap",       # umap, pca, mds
        "umap_neighbors" => 15,
        "umap_iterations" => 10,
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
method = args["method"]

println("Loaded data: $ngroups groups, $nsamples samples per group")
println("Method: $method, $niterations iterations")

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
x = estimate_covariate_random(ngroups; rng=rng)
result = fit_reml(phen, x, order)
a = predict_breeding_values(result.X, result.u, ngroups)

# --- Iterative estimation ---
println("\n=== Iterative estimation ($niterations iterations, method=$method) ===")
o_log = Float64[]       # breeding value accuracy per iteration
ox_log = Float64[]      # covariate accuracy per iteration
avgx = zeros(ngroups, niterations)
avgpred = zeros(ngroups * nsamples)

for iter in 1:niterations
    # Add predicted breeding values to phenotype DataFrame
    phen_a = copy(phen)
    phen_a.a = a

    # Estimate new covariates based on method
    if method == "umap"
        x_new = estimate_covariate_umap(phen_a, :a, ngroups;
            n_neighbors=min(ngroups - 1, args["umap_neighbors"]),
            n_iterations=args["umap_iterations"])
    elseif method == "pca"
        x_new = estimate_covariate_pca(phen_a, :a, ngroups)
    elseif method == "mds"
        x_new = estimate_covariate_mds(phen_a, :a, ngroups)
    else
        error("Unknown method: $method. Choose from: umap, pca, mds")
    end

    x = normalize_covariate(x_new)

    # Refit model with new covariates
    result = fit_reml(phen, x, order)
    a = predict_breeding_values(result.X, result.u, ngroups)

    acc = compute_accuracy(atrue, a)
    cov_acc = compute_covariate_accuracy(truex, x)

    push!(o_log, acc)
    push!(ox_log, cov_acc)
    avgx[:, iter] = x
    avgpred .+= a

    if iter % 5 == 0 || iter == 1
        println("Iter $iter: BV accuracy = $(round(acc, digits=4)), Covariate accuracy = $(round(cov_acc, digits=4))")
    end
end

# --- Final averaged results ---
println("\n=== Final results ===")
avgpred ./= niterations
acc_avg = compute_accuracy(atrue, avgpred)
println("Averaged prediction accuracy: $(round(acc_avg, digits=4))")

x_final = average_covariate(avgx, niterations)
result_final = fit_reml(phen, x_final, order)
a_final = predict_breeding_values(result_final.X, result_final.u, ngroups)
acc_final = compute_accuracy(atrue, a_final)
cov_acc_final = compute_covariate_accuracy(truex, x_final)
println("Final model - BV accuracy: $(round(acc_final, digits=4))")
println("Final covariate accuracy:  $(round(cov_acc_final, digits=4))")

# --- Save results ---
mkpath(args["output_dir"])
output_prefix = joinpath(args["output_dir"], method)
writedlm("$(output_prefix)_o.csv", o_log, ",")
writedlm("$(output_prefix)_x.csv", ox_log, ",")
writedlm("$(output_prefix)_xlocs_estimated.csv", x_final, ",")
writedlm("$(output_prefix)_xlocs_all_iterations.csv", avgx, ",")

println("\nResults saved to $(args["output_dir"]) with prefix '$method'")
println("Summary:")
println("  True covariates:       BV acc = $(round(acc_true, digits=4))")
println("  Averaged predictions:  BV acc = $(round(acc_avg, digits=4))")
println("  Final model:           BV acc = $(round(acc_final, digits=4)), Cov acc = $(round(cov_acc_final, digits=4))")
