# examples/example.jl
#
# Comprehensive examples for all covariate estimation methods in
# RandomRegressionCovariates.
#
# Each method estimates the underlying covariate x from phenotype data.
# The true x values are known (simulated), so we can compare accuracy.
#
# Run with:
#   julia --project=. examples/example.jl
#
# Methods that require R + lme4 (via RCall) are marked with [R].
# The joint REML methods (Sections 10–12) are pure Julia and need no R.

using RandomRegressionCovariates
using Random
using Statistics
using LinearAlgebra
using DataFrames
using Printf
using Plots

# ── Setup ──────────────────────────────────────────────────────────────

rng = MersenneTwister(42)

println("=" ^ 70)
println("RandomRegressionCovariates — Examples for All Covariate Estimation Methods")
println("=" ^ 70)

# Simulate data once, use throughout
ngroups   = 16
order     = 4
nsamples  = 200
h2_true   = 0.25

println("\nSimulating: ngroups=$ngroups, order=$order, nsamples=$nsamples, h2=$h2_true")
sim = simulate_phenotypes(ngroups=ngroups, order=order, nsamples=nsamples,
                          h2=h2_true, rng=rng)

phen   = sim.phenotypes
truex  = sim.xlocs
trueu  = sim.u

# True breeding values for evaluation
# atrue is a flat vector in group-major order (matching phen row order):
#   atrue[(j-1)*nsamples + i] = BV for group j, individual i
Xtrue, _ = prepare_design(phen, truex, order)
atrue = predict_breeding_values(Xtrue, trueu)

# Also as ngroups × nsamples matrix for comparison with joint REML result.a
atrue_mat = reshape(atrue, nsamples, ngroups)'  # atrue_mat[j,i] = BV for (grp j, ind i)

println("True covariates:  $(round.(truex, digits=3))")
println("Total observations: $(nrow(phen))")

# Helper: evaluate an estimated covariate
function evaluate(x_est, label)
    cov_acc = compute_covariate_accuracy(truex, x_est)
    @printf("  %-25s  cov_acc = %.4f\n", label, cov_acc)
    return cov_acc
end

# Helper: iterative workflow (fit model → estimate x → refit)
# Used by methods 2–9 which need predicted breeding values from a fitted model.
function iterative_estimate(estimate_fn, label; niterations=5, x_init=nothing)
    x = x_init !== nothing ? x_init : estimate_covariate_random(ngroups; rng=rng)
    a = nothing

    for iter in 1:niterations
        # [R] Fit random regression model with current x
        result = fit_reml(phen, x, order)
        a = predict_breeding_values(result.X, result.u, ngroups)

        # Estimate new x from predicted breeding values
        phen_a = copy(phen)
        phen_a.a = a
        x = estimate_fn(phen_a, a)
    end

    # Final fit and evaluation
    result = fit_reml(phen, x, order)
    a = predict_breeding_values(result.X, result.u, ngroups)
    bv_acc = compute_accuracy(atrue, a)
    cov_acc = compute_covariate_accuracy(truex, x)

    @printf("  %-25s  cov_acc = %.4f   BV_acc = %.4f\n", label, cov_acc, bv_acc)
    return (x=x, cov_acc=cov_acc, bv_acc=bv_acc, a=a)
end

# Helper: NLopt iterative workflow (uses K and r from breeding values)
function iterative_nlopt(objective, label; niterations=3, maxtime=30.0)
    x = estimate_covariate_random(ngroups; rng=rng)

    for iter in 1:niterations
        # [R] Fit model
        result = fit_reml(phen, x, order)
        a = predict_breeding_values(result.X, result.u, ngroups)

        # Compute K and r from predicted breeding values
        phen_a = copy(phen)
        phen_a.a = a
        Z = Array(unstack(phen_a[:, [:individual, :group, :a]], :group, :a)[:, 2:end])
        K = cov(Z)
        r = combine(groupby(phen, :group), :y => mean => :y).y

        # NLopt global optimization
        nlopt_res = estimate_covariate_nlopt(K, r, order, ngroups, x;
                                              objective=objective, maxtime=maxtime)
        x = nlopt_res.x

        # NLopt local refinement
        nlopt_local = estimate_covariate_nlopt_local(K, r, order, ngroups, x;
                                                       objective=objective, maxtime=maxtime/10)
        if nlopt_local.f < nlopt_res.f
            x = nlopt_local.x
        end
    end

    # Final fit and evaluation
    result = fit_reml(phen, x, order)
    a = predict_breeding_values(result.X, result.u, ngroups)
    bv_acc = compute_accuracy(atrue, a)
    cov_acc = compute_covariate_accuracy(truex, x)

    @printf("  %-25s  cov_acc = %.4f   BV_acc = %.4f\n", label, cov_acc, bv_acc)
    return (x=x, cov_acc=cov_acc, bv_acc=bv_acc, a=a)
end

# Helper: predict EBVs for individuals that were not used in the fit.
# Takes a fitted pure-Julia REML result (fit_reml_known_x, logllopt,
# logllopt_simultaneous) and predicts BLUPs for new individuals from their
# own phenotypes, holding the training estimates of x, G, σ²_e and the
# training group means β fixed:
#   û_i = G X_g' V⁻¹ (y_i - β),   a_i = X_g û_i
# Returns an ngroups × n_new matrix; columns follow phen_new individual order.
function predict_ebv_new(res, phen_new)
    pm = build_phenotype_matrix(phen_new, :y)
    Xg = reduce(hcat, [res.x .^ (k - 1) for k in 1:order])   # ngroups × order
    V  = Xg * res.G * Xg' + res.sigma2_e * I
    U  = res.G * Xg' * (V \ (pm.Y .- res.beta))              # order × n_new
    return Xg * U                                           # ngroups × n_new
end

# Helper: k-fold cross-validation of EBV accuracy over individuals.
# Each fold holds out 1/nfolds of the individuals; the model is fitted on the
# training individuals only, and EBVs of the held-out individuals are
# predicted with predict_ebv_new. Unlike the in-sample correlations above,
# the reported accuracy is therefore out-of-sample.
# fit_fn(train_df) must return a result with fields x, G, sigma2_e, beta.
function crossvalidate_ebv(fit_fn, label; nfolds=5)
    perm  = shuffle(rng, collect(1:nsamples))
    folds = [sort(perm[k:nfolds:end]) for k in 1:nfolds]
    A_pred = Matrix{Float64}(undef, ngroups, nsamples)
    fold_accs = Float64[]

    for (k, val) in enumerate(folds)
        train    = setdiff(1:nsamples, val)
        train_df = phen[in.(phen.individual, Ref(Set(train))), :]
        val_df   = phen[in.(phen.individual, Ref(Set(val))), :]

        res = fit_fn(train_df)
        A = predict_ebv_new(res, val_df)
        A_pred[:, val] .= A

        acc = cor(vec(A), vec(atrue_mat[:, val]))
        push!(fold_accs, acc)
        @printf("    fold %d/%d  n_train=%d n_val=%d  BV_acc = %.4f\n",
                k, nfolds, length(train), length(val), acc)
    end

    cv_acc = cor(vec(A_pred), vec(atrue_mat))
    @printf("  %-25s  BV_acc_CV = %.4f  (per fold: %s)\n",
            label, cv_acc, join(round.(fold_accs, digits=3), ", "))
    return cv_acc
end

results = Dict{String, NamedTuple}()

# ═══════════════════════════════════════════════════════════════════════
# Section 10: REML with known covariates (oracle baseline, pure Julia)
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 10: REML with true x (oracle baseline, pure Julia)")
println("─" ^ 70)
println("Variance components (G, σ²_e) optimized with x fixed at true values.")
println("This is the benchmark: what joint estimation aims to recover.")
println("No R required.")

result_oracle = fit_reml_known_x(phen, :y, truex, order;
    maxtime = 30.0,
    verbose = true
)

cov_acc_oracle = compute_covariate_accuracy(truex, result_oracle.x)
bv_acc_oracle = cor(vec(atrue_mat), vec(result_oracle.a))

@printf("\n  Oracle baseline results (true x known):\n")
@printf("    -2 log L_R     = %.4f\n", result_oracle.nll)
@printf("    Heritability   = %.4f (true: %.4f)\n", result_oracle.h2, h2_true)
@printf("    σ²_g           = %.6f\n", result_oracle.sigma2_g)
@printf("    σ²_e           = %.6f\n", result_oracle.sigma2_e)
@printf("    cov_acc        = %.4f (x is true, so = 1.0)\n", cov_acc_oracle)
@printf("    BV_acc         = %.4f\n", bv_acc_oracle)

results["oracle_known_x"] = (x=result_oracle.x, cov_acc=cov_acc_oracle, bv_acc=bv_acc_oracle, a=vec(result_oracle.a))

# ═══════════════════════════════════════════════════════════════════════
# Section 11: Joint REML — alternating optimization, no R required
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 11: Joint REML estimation (alternating, pure Julia)")
println("─" ^ 70)
println("Alternating optimization: variance components ↔ covariate x")
println("Simultaneously estimates x, fixed effects, random effects, G, and σ²_e")
println("via REML. No R required.")

# Start from true x for faster convergence in this example
result_joint = logllopt(phen, :y, order;
    x0 = truex,
    n_alternations = 30,
    n_starts = 3,
    inner_maxtime = 15.0,
    outer_maxtime = 15.0,
    x_global = true,
    verbose = true
)

cov_acc_joint = compute_covariate_accuracy(truex, result_joint.x)
# result_joint.a is ngroups × nsamples; compare with atrue_mat (also ngroups × nsamples)
bv_acc_joint = cor(vec(atrue_mat), vec(result_joint.a))

@printf("\n  Joint REML results (true x start):\n")
@printf("    -2 log L_R     = %.4f\n", result_joint.nll)
@printf("    Heritability   = %.4f (true: %.4f)\n", result_joint.h2, h2_true)
@printf("    σ²_g           = %.6f\n", result_joint.sigma2_g)
@printf("    σ²_e           = %.6f\n", result_joint.sigma2_e)
@printf("    cov_acc        = %.4f\n", cov_acc_joint)
@printf("    BV_acc         = %.4f\n", bv_acc_joint)

results["joint_reml"] = (x=result_joint.x, cov_acc=cov_acc_joint, bv_acc=bv_acc_joint, a=vec(result_joint.a))

# Also try from random start with multiple restarts
println("\n  Joint REML from random start (3 starts):")
result_joint_rand = logllopt(phen, :y, order;
    n_alternations = 30,
    n_starts = 3,
    inner_maxtime = 15.0,
    outer_maxtime = 15.0,
    x_global = true,
    verbose = true
)
cov_acc_jr = compute_covariate_accuracy(truex, result_joint_rand.x)
bv_acc_jr = cor(vec(atrue_mat), vec(result_joint_rand.a))
@printf("    cov_acc = %.4f   BV_acc = %.4f   h2 = %.4f\n",
        cov_acc_jr, bv_acc_jr, result_joint_rand.h2)
results["joint_reml_rand"] = (x=result_joint_rand.x, cov_acc=cov_acc_jr, bv_acc=bv_acc_jr, a=vec(result_joint_rand.a))

# ═══════════════════════════════════════════════════════════════════════
# Section 12: Joint REML — simultaneous optimization, no R required
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 12: Joint REML estimation (simultaneous, pure Julia)")
println("─" ^ 70)
println("Simultaneous optimization: all parameters (x, G, σ²_e) optimized")
println("together in a single NLopt call. No alternating/block coordinate descent.")
println("No R required.")

# Start from true x for faster convergence in this example
result_sim = logllopt_simultaneous(phen, :y, order;
    x0 = truex,
    n_starts = 3,
    maxtime = 60.0,
    tol = 1e-6,
    verbose = true
)

cov_acc_sim = compute_covariate_accuracy(truex, result_sim.x)
bv_acc_sim = cor(vec(atrue_mat), vec(result_sim.a))

@printf("\n  Joint REML simultaneous results (true x start):\n")
@printf("    -2 log L_R     = %.4f\n", result_sim.nll)
@printf("    Heritability   = %.4f (true: %.4f)\n", result_sim.h2, h2_true)
@printf("    σ²_g           = %.6f\n", result_sim.sigma2_g)
@printf("    σ²_e           = %.6f\n", result_sim.sigma2_e)
@printf("    cov_acc        = %.4f\n", cov_acc_sim)
@printf("    BV_acc         = %.4f\n", bv_acc_sim)

results["joint_reml_sim"] = (x=result_sim.x, cov_acc=cov_acc_sim, bv_acc=bv_acc_sim, a=vec(result_sim.a))

# Also try from random start with multiple restarts
println("\n  Joint REML simultaneous from random start (3 starts):")
result_sim_rand = logllopt_simultaneous(phen, :y, order-2;
    n_starts = 50,
    maxtime = 10.0,
    tol = 1e-32,
    verbose = true
)
result_sim_rand = logllopt_simultaneous(phen, :y, order-2;
    x0 = result_sim_rand.x,
    n_starts = 1,
    maxtime = 1800.0,
    tol = 1e-32,
    verbose = true
)
cov_acc_sr = compute_covariate_accuracy(truex, result_sim_rand.x)
bv_acc_sr = cor(vec(atrue_mat), vec(result_sim_rand.a))
@printf("    cov_acc = %.4f   BV_acc = %.4f   h2 = %.4f\n",
        cov_acc_sr, bv_acc_sr, result_sim_rand.h2)
results["joint_reml_sim_randred"] = (x=result_sim_rand.x, cov_acc=cov_acc_sr, bv_acc=bv_acc_sr, a=vec(result_sim_rand.a))

result_sim_rand = logllopt_simultaneous(phen, :y, order;
    x0 = result_sim_rand.x,
    n_starts = 1,
    maxtime = 1800.0,
    tol = 1e-32,
    verbose = true
)
cov_acc_sr = compute_covariate_accuracy(truex, result_sim_rand.x)
bv_acc_sr = cor(vec(atrue_mat), vec(result_sim_rand.a))
@printf("    cov_acc = %.4f   BV_acc = %.4f   h2 = %.4f\n",
        cov_acc_sr, bv_acc_sr, result_sim_rand.h2)
results["joint_reml_sim_randfull"] = (x=result_sim_rand.x, cov_acc=cov_acc_sr, bv_acc=bv_acc_sr, a=vec(result_sim_rand.a))

# ═══════════════════════════════════════════════════════════════════════
# Section 13: Averaging across iterations (unflip + average)
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "─" ^ 70)
println("Section 13: Averaging covariates across iterations [R]")
println("─" ^ 70)
println("UMAP sign flipping is handled by unflip_covariates + average_covariate")

niterations_avg = 10
avgx = zeros(ngroups, niterations_avg)
x = estimate_covariate_random(ngroups; rng=rng)

for iter in 1:niterations_avg
    global result
    result = fit_reml(phen, x, order)
    a = predict_breeding_values(result.X, result.u, ngroups)
    phen_a = copy(phen)
    phen_a.a = a
    x = estimate_covariate_umap(phen_a, :a, ngroups;
        n_neighbors=min(ngroups-1, 15), n_iterations=3)
    avgx[:, iter] = x
end

x_avg = average_covariate(avgx, niterations_avg; last_n=5)
cov_acc_avg = compute_covariate_accuracy(truex, x_avg)
@printf("  %-25s  cov_acc = %.4f\n", "UMAP averaged (unflip)", cov_acc_avg)
results["umap_averaged"] = (x=x_avg, cov_acc=cov_acc_avg)

# ═══════════════════════════════════════════════════════════════════════
# Summary table
# ═══════════════════════════════════════════════════════════════════════
println("\n" * "=" ^ 70)
println("SUMMARY: Covariate Estimation Accuracy")
println("=" ^ 70)
@printf("%-25s  %10s  %10s  %10s\n", "Method", "cov_acc", "BV_acc", "BV_acc_CV")
println("-" ^ 62)

# Sort by cov_acc descending
sorted = sort(collect(results), by = p -> p.second.cov_acc, rev=true)
for (name, res) in sorted
    bv = haskey(res, :bv_acc) ? res.bv_acc : NaN
    cv = haskey(res, :cv_acc) ? res.cv_acc : NaN
    @printf("%-25s  %10.4f  %10.4f  %10.4f\n", name, res.cov_acc, bv, cv)
end

println("\nTrue covariates:  $(round.(truex, digits=3))")
for (name, res) in sorted
    println("$(rpad(name, 25))  $(round.(res.x, digits=3))")
end

println("\n" * "=" ^ 70)
println("Done. All examples completed.")
println("=" ^ 70)


scatter(truex, results["joint_reml_sim_randred"].x)


