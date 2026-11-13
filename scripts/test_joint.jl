using RandomRegressionCovariates
using Random
using Statistics
using LinearAlgebra
using Printf

rng = MersenneTwister(42)

ngroups  = 10
order    = 4
nsamples = 100
h2_true  = 0.25

println("Simulating: ngroups=$ngroups, order=$order, nsamples=$nsamples, h2=$h2_true")
sim = simulate_phenotypes(ngroups=ngroups, order=order, nsamples=nsamples,
                          h2=h2_true, rng=rng)

phen  = sim.phenotypes
truex = sim.xlocs
trueu = sim.u   # order × nsamples

# True breeding values as ngroups × nsamples matrix
# atrue_mat[j,i] = BV for group j, individual i
Xg_true = zeros(ngroups, order)
for k in 1:order
    Xg_true[:, k] = truex .^ (k - 1)
end
atrue_mat = Xg_true * trueu

println("True covariates: $(round.(truex, digits=3))")

# Helper to evaluate
function eval_result(result, label)
    cov_acc = compute_covariate_accuracy(truex, result.x)
    bv_acc = cor(vec(atrue_mat), vec(result.a))
    @printf("  %-30s  cov_acc=%.4f  BV_acc=%.4f  h2=%.4f\n", label, cov_acc, bv_acc, result.h2)
    return (cov_acc=cov_acc, bv_acc=bv_acc)
end

# ── Test 1: Joint REML from true x start ──
println("\n" * "=" ^ 60)
println("Test 1: Joint REML from true x start")
println("=" ^ 60)

result1 = logllopt(phen, :y, order;
    x0 = copy(truex),
    n_alternations = 5,
    n_starts = 1,
    inner_maxtime = 10.0,
    outer_maxtime = 10.0,
    x_global = false,
    verbose = true
)
eval_result(result1, "true x start")

# ── Test 2: Joint REML from random start with global x ──
println("\n" * "=" ^ 60)
println("Test 2: Joint REML from random start (global x, 3 starts)")
println("=" ^ 60)

result2 = logllopt(phen, :y, order;
    n_alternations = 5,
    n_starts = 3,
    inner_maxtime = 10.0,
    outer_maxtime = 15.0,
    x_global = true,
    verbose = true
)
eval_result(result2, "random start (global)")

# ── Test 3: BLUP sanity check with true x and estimated G ──
println("\n" * "=" ^ 60)
println("Test 3: predict_blup with true x (sanity check)")
println("=" ^ 60)

pm = build_phenotype_matrix(phen, :y, :group)
G_est = cov(trueu')
sigma2_e_est = var(phen.y) * (1 - h2_true)
L_test = cholesky(Symmetric(G_est)).L
params_test = pack_params(truex, L_test, log(sigma2_e_est), ngroups, order)
pred = predict_blup(params_test, pm, order)
bv_acc_test = cor(vec(atrue_mat), vec(pred.a))
@printf("  BV_acc (true x, est G): %.4f\n", bv_acc_test)

println("\nDone.")
