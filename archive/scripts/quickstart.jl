# quickstart.jl
# Quick-start prototype: simulate data and estimate covariates in one script.
# This is the fastest way to see the method in action.
#
# Usage:
#   julia --project=. scripts/quickstart.jl
#   julia --project=. scripts/quickstart.jl --ngroups=10 --nsamples=50 --niterations=10

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Random
using Printf

function parse_args()
    defaults = Dict{String,Any}(
        "ngroups" => 10,
        "nsamples" => 50,
        "order" => 4,
        "h2" => 0.25,
        "niterations" => 10,
        "seed" => 42,
        "method" => "pca"    # pca is fastest; use umap for better results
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

println("=" ^ 55)
println("Quick Start: Covariate Estimation for Random Regression")
println("=" ^ 55)
println("Parameters: $(args)")

# 1. Simulate
println("\n[1/4] Simulating data...")
sim = simulate_phenotypes(
    ngroups = args["ngroups"],
    order = args["order"],
    nsamples = args["nsamples"],
    h2 = args["h2"],
    rng = rng
)
phen = sim.phenotypes
truex = sim.xlocs
trueu = sim.u  # order × nsamples
ngroups = args["ngroups"]
nsamples = args["nsamples"]
order = args["order"]
println("  Generated $(nrow(phen)) observations across $ngroups groups")

# 2. Baseline with true covariates
println("\n[2/4] Fitting model with TRUE covariates (baseline)...")
Xtrue, _ = prepare_design(phen, truex, order)
atrue = predict_breeding_values(Xtrue, trueu)

result_true = fit_reml(phen, truex, order; fixed_group=false)
a_true = predict_breeding_values(result_true.X, result_true.u, ngroups)
acc_true = compute_accuracy(atrue, a_true)
@printf("  Breeding value accuracy: %.4f\n", acc_true)

# 3. Random initialization
println("\n[3/4] Fitting model with RANDOM covariates...")
x = estimate_covariate_random(ngroups; rng=rng)
result = fit_reml(phen, x, order)
a = predict_breeding_values(result.X, result.u, ngroups)
acc_rand = compute_accuracy(atrue, a)
cov_acc_rand = compute_covariate_accuracy(truex, x)
@printf("  Breeding value accuracy: %.4f\n", acc_rand)
@printf("  Covariate accuracy:      %.4f\n", cov_acc_rand)

# 4. Iterative estimation
println("\n[4/4] Iterative estimation (method=$(args["method"]), $(args["niterations"]) iterations)...")
for iter in 1:args["niterations"]
    phen_a = copy(phen)
    phen_a.a = a

    if args["method"] == "pca"
        x_new = estimate_covariate_pca(phen_a, :a, ngroups)
    elseif args["method"] == "mds"
        x_new = estimate_covariate_mds(phen_a, :a, ngroups)
    elseif args["method"] == "umap"
        x_new = estimate_covariate_umap(phen_a, :a, ngroups;
            n_neighbors=min(ngroups - 1, 15), n_iterations=5)
    else
        error("Unknown method: $(args["method"])")
    end

    x = normalize_covariate(x_new)
    result = fit_reml(phen, x, order)
    a = predict_breeding_values(result.X, result.u, ngroups)

    acc = compute_accuracy(atrue, a)
    cov_acc = compute_covariate_accuracy(truex, x)
    @printf("  Iter %2d: BV acc = %.4f, Cov acc = %.4f\n", iter, acc, cov_acc)
end

println("\n" * "=" ^ 55)
println("Summary:")
@printf("  True covariates:  BV accuracy = %.4f\n", acc_true)
@printf("  Random init:      BV accuracy = %.4f (cov acc = %.4f)\n", acc_rand, cov_acc_rand)
@printf("  After iteration:  BV accuracy = %.4f (cov acc = %.4f)\n", acc, cov_acc)
println("=" ^ 55)
println("\nDone. For full results, run: julia --project=. scripts/run_all.jl")
