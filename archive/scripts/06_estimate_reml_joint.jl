# 06_estimate_reml_joint.jl
# Joint REML estimation: simultaneously estimate covariates x, fixed effects,
# random effects, and variance components via alternating optimization.
#
# The REML likelihood is optimized by alternating between:
#   1. Variance components (G, σ²_e) with x fixed
#   2. Covariate x with variance components fixed
#
# Usage:
#   julia --project=. scripts/06_estimate_reml_joint.jl
#   julia --project=. scripts/06_estimate_reml_joint.jl --ngroups=20 --nsamples=100 --order=4
#   julia --project=. scripts/06_estimate_reml_joint.jl --nstarts=5 --inner-maxtime=30 --outer-maxtime=30

include(joinpath(@__DIR__, "..", "src", "RandomRegressionCovariates.jl"))
using .RandomRegressionCovariates
using Random
using DelimitedFiles
using LinearAlgebra
using Statistics
using Printf

function parse_args()
    defaults = Dict{String, Any}(
        "ngroups" => 20,
        "nsamples" => 100,
        "order" => 4,
        "h2" => 0.25,
        "seed" => 42,
        "n-alternations" => 10,
        "n-starts" => 3,
        "inner-maxtime" => 30.0,
        "outer-maxtime" => 30.0,
        "x-global" => true,
        "data_dir" => joinpath(@__DIR__, "..", "data", "raw"),
        "output_dir" => joinpath(@__DIR__, "..", "data", "output"),
        "skip-simulate" => false,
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

# ── Simulate or load data ──
if args["skip-simulate"]
    println("Loading data from $(args["data_dir"])...")
    data = read_simulation(args["data_dir"])
    phen = data.phenotypes
    truex = data.truex
    trueu = data.trueu'  # read_simulation returns nsamples×order; transpose to order×nsamples
else
    println("Simulating data: ngroups=$(args["ngroups"]), nsamples=$(args["nsamples"]), order=$(args["order"]), h2=$(args["h2"])")
    sim = simulate_phenotypes(
        ngroups=args["ngroups"],
        order=args["order"],
        nsamples=args["nsamples"],
        h2=args["h2"],
        rng=rng
    )
    write_simulation(sim; data_dir=args["data_dir"])
    phen = sim.phenotypes
    truex = sim.xlocs
    trueu = sim.u  # already order×nsamples
end

ngroups = length(unique(phen.group))
nsamples = Int(nrow(phen) / ngroups)
order = args["order"]

println("\n=== Joint REML Estimation (alternating optimization) ===")
println("Data: $ngroups groups × $nsamples individuals, order $order")
println("Alternations: $(args["n-alternations"]), Starts: $(args["n-starts"])")
println("Inner maxtime: $(args["inner-maxtime"])s, Outer maxtime: $(args["outer-maxtime"])s")

# ── True breeding values for evaluation ──
# atrue is a flat vector in group-major order (matching phen row order)
Xtrue, _ = prepare_design(phen, truex, order)
atrue = predict_breeding_values(Xtrue, trueu)
# Also as ngroups × nsamples matrix for comparison with result.a
atrue_mat = reshape(atrue, nsamples, ngroups)'  # atrue_mat[j,i] = BV for (grp j, ind i)

# ── Run joint REML ──
result = fit_reml_joint(
    phen, :y, order;
    x0 = copy(truex),  # first start from true x
    n_alternations = args["n-alternations"],
    n_starts = args["n-starts"],
    inner_maxtime = args["inner-maxtime"],
    outer_maxtime = args["outer-maxtime"],
    x_global = args["x-global"],
    verbose = true
)

# ── Final results ──
println("\n=== Final Results ===")
@printf("REML -2 log likelihood: %.4f\n", result.nll)
@printf("Estimated heritability: %.4f (true: %.4f)\n", result.h2, args["h2"])
@printf("Genetic variance (σ²_g): %.6f\n", result.sigma2_g)
@printf("Residual variance (σ²_e): %.6f\n", result.sigma2_e)

cov_acc = compute_covariate_accuracy(truex, result.x)
bv_acc = cor(vec(atrue_mat), vec(result.a))
@printf("\nCovariate accuracy (|cor|): %.4f\n", cov_acc)
@printf("Breeding value accuracy (cor): %.4f\n", bv_acc)

# ── Print estimated vs true covariates ──
println("\n=== Covariate estimates ===")
println("Group  True      Estimated   |diff|")
for j in 1:ngroups
    @printf("%5d  %8.4f  %8.4f   %8.4f\n", j, truex[j], result.x[j], abs(truex[j] - result.x[j]))
end

# ── Save results ──
mkpath(args["output_dir"])
writedlm(joinpath(args["output_dir"], "joint_reml_x_estimated.csv"), result.x, ",")
writedlm(joinpath(args["output_dir"], "joint_reml_a.csv"), result.a, ",")
writedlm(joinpath(args["output_dir"], "joint_reml_u.csv"), result.u, ",")
writedlm(joinpath(args["output_dir"], "joint_reml_G.csv"), result.G, ",")
writedlm(joinpath(args["output_dir"], "joint_reml_beta.csv"), result.beta, ",")

println("\nResults saved to $(args["output_dir"]) with prefix 'joint_reml_'")
println("Done.")
