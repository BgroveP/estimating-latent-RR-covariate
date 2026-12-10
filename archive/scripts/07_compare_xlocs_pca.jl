#!/usr/bin/env julia
#
# Compare methods for predicting genetic values across groups (environments):
#
#   estimated  : random regression (fit_rrc), x estimated by REML together with
#                the other parameters
#   pca        : random regression (fit_rrc) on a fixed basis [1, PC1, …, PC(o-1)]:
#                an intercept plus the first o-1 principal axes of the similarity
#                between groups computed from ALL observed environmental
#                covariates (c informative + r not); same number of coefficients
#                (o) as the Legendre model
#   pca_true   : as pca, but the axes come from the TRUE similarity between groups
#                S (informative covariates only, true weights); PC1 then equals
#                the true x. Shows the best case for the PCA approach.
#   oracle     : multitrait BLUP with the TRUE genetic covariance between groups
#                and the true residual variance (fit_multitrait); nothing is
#                estimated, so this is the upper bound on accuracy
#
# In sim_phen the environments are described by covGX, a (c + r) × g matrix of
# covariates whose first c rows are informative. The true group similarity S and
# the true x (PC1 of S) come from the informative rows only. In practice the
# informative rows are unknown, so the PCA approach uses cor(covGX) over all
# rows, which is diluted as r grows. REML estimation of x uses only the
# phenotypes and does not depend on r.
#
# Note: the Legendre coefficients also depend on the group (vec(B_k) ~ N(0, S ⊗ covP)),
# while fit_rrc assumes the same coefficients in every group, so fit_rrc is
# deliberately simpler than the simulated model.
#
# Usage: julia --project=. --threads=auto scripts/07_compare_xlocs_pca.jl
#        (or set JULIA_NUM_THREADS; replicates run in parallel over threads)

using RandomRegressionCovariates
using DataFrames
using LinearAlgebra
using Printf
using Random
using Statistics

const R = RandomRegressionCovariates

# ── Settings ──────────────────────────────────────────────────────────────
const NREP   = parse(Int, get(ENV, "NREP", "15"))   # replicates (override: NREP=1 julia ...)
const G      = [15, 25, 35]         # groups
const C      = 20               # informative environmental covariates
const RROWS  = [0, 30]      # non-informative environmental covariates
const O      = [3, 5]           # simulated and fitted order
const N      = 100              # individuals
const M      = 1000             # markers
const H2     = 0.25
const NSTART = 30                # starts when x is estimated

"""
    pca_basis(covGX, o)

`g × o` basis [1, PC1, …, PC(o-1)] from the similarity between groups estimated
from all observed environmental covariates (`covGX`, covariates × groups); each
axis rescaled to [-1, 1].
"""
pca_basis(covGX::AbstractMatrix, o::Int) = similarity_basis(cor(covGX), o)

"""
    similarity_basis(S, o)

`g × o` basis [1, PC1, …, PC(o-1)] from a g × g similarity matrix `S`.
"""
similarity_basis(S::AbstractMatrix, o::Int) =
    o == 1 ? ones(size(S, 1), 1) : hcat(ones(size(S, 1)), pc_scores(S, o - 1))

"""
    accuracy(fit, phen)

Accuracy of the predicted genetic values `fit.u` (g × n) against the true values
`phen.u`, as a NamedTuple:
- `overall`: correlation over all g × n cells (includes between-group differences)
- `within`: correlation within each group (across individuals), averaged over groups
"""
function accuracy(fit, phen)
    gi = Dict(v => k for (k, v) in enumerate(fit.groups))
    ii = Dict(v => k for (k, v) in enumerate(fit.individuals))
    U = fill(NaN, size(fit.u))                    # true values, aligned with fit.u
    for (gv, iv, uv) in zip(phen.group, phen.individual, phen.u)
        U[gi[gv], ii[iv]] = uv
    end
    acc_global = cor(vec(fit.u), vec(U))
    acc_within = mean(cor(fit.u[j, :], U[j, :]) for j in axes(U, 1))
    return (overall=acc_global, within=acc_within)
end

# ── Valid settings ────────────────────────────────────────────────────────
# A setting (g, o, r) is run only if o < g: x is not identifiable when
# estimated otherwise (fit_rrc requires it)
settings = [(g=g, o=o, r=r) for g in G for o in O for r in RROWS if o < g]
skipped  = [(g=g, o=o, r=r) for g in G for o in O for r in RROWS if !(o < g)]
println("Running $(length(settings)) settings × $NREP replicates; skipping $(length(skipped)) invalid settings:")
for s in skipped
    println("  g=$(s.g), o=$(s.o), r=$(s.r)  (o ≥ g)")
end

rows = DataFrame(g=Int[], o=Int[], r=Int[], rep=Int[], method=String[],
                 abs_cor_x=Float64[], acc_global=Float64[], acc_within=Float64[],
                 nll=Float64[], time_s=Float64[])

out = joinpath(@__DIR__, "..", "data", "results", "compare_xlocs_pca.csv")
mkpath(dirname(out))

# ── Run: one task per (setting, replicate), spread over Julia threads ─────
# Every task seeds its own RNGs, so results do not depend on the number of
# threads or on scheduling. BLAS is set to one thread when Julia threads are
# used, to avoid oversubscribing the cores with nested threading.
Threads.nthreads() > 1 && BLAS.set_num_threads(1)
println("Using $(Threads.nthreads()) Julia thread(s), $(BLAS.get_num_threads()) BLAS thread(s)")

tasks = [(k, rep) for k in eachindex(settings) for rep in 1:NREP]
results = Vector{Vector{NamedTuple}}(undef, length(tasks))
reslock = ReentrantLock()
ndone = Ref(0)

Threads.@threads :dynamic for i in eachindex(tasks)
    k, rep = tasks[i]
    s = settings[k]
    g, o, r = s.g, s.o, s.r
    begin
        rng = MersenneTwister(rep)
        sim = R.sim_phen(g=g, o=o, c=C, r=r, n=N, m=M, h2=H2, rng=rng)
        phen = sim.phenotypes
        truex = R.group_xlocs(phen)
        K = R.grm(sim.Z) + 1e-4I

        Φpca  = pca_basis(sim.covGX, o)       # observed covariates only, no knowledge of S
        Φtrue = similarity_basis(sim.S, o)    # true similarity between groups

        methods = (
            ("estimated",  () -> fit_rrc(phen, o; K=K, nstarts=NSTART, rng=MersenneTwister(1000 + rep))),
            ("pca",        () -> fit_rrc(phen, o; K=K, basis=Φpca)),
            ("pca_true",   () -> fit_rrc(phen, o; K=K, basis=Φtrue)),
            ("oracle",     () -> fit_multitrait(phen; K=K, G=sim.G, sigma2_e=sim.sigma2_e)),
        )
        local_rows = NamedTuple[]
        for (name, f) in methods
            t = @elapsed fit = f()
            # |cor| with the true x: estimated x, PC1 for the pca methods, none for the oracle
            corx = name == "estimated" ? abs(cor(fit.x, truex)) :
                   name == "pca" && o > 1 ? abs(cor(Φpca[:, 2], truex)) :
                   name == "pca_true" && o > 1 ? abs(cor(Φtrue[:, 2], truex)) : NaN
            acc = accuracy(fit, phen)
            push!(local_rows, (g=g, o=o, r=r, rep=rep, method=name, abs_cor_x=corx,
                               acc_global=acc.overall, acc_within=acc.within,
                               nll=fit.nll, time_s=t))
        end
        results[i] = local_rows
        lock(reslock) do
            append!(rows, local_rows)
            ndone[] += 1
            @printf("[%d/%d] setting %d/%d (g=%d, o=%d, r=%d): rep %d/%d done (thread %d)\n",
                    ndone[], length(tasks), k, length(settings), g, o, r, rep, NREP, Threads.threadid())
            # Save after every task so partial results survive an interrupted run
            R.CSV.write(out, rows)
        end
    end
end

# Rebuild in deterministic (setting, rep, method) order, independent of scheduling
rows = DataFrame(reduce(vcat, results))
R.CSV.write(out, rows)
println("Per-replicate results written to ", normpath(out))

# ── Summary: mean and sd over replicates, separately per grid cell ───────
# Every statistic below is computed within one (g, o, r[, method]) cell.
sd(v) = length(v) > 1 ? std(v) : NaN
rd(v) = round(v; digits=3)

println("\nMean and sd over replicates within each grid cell; c=$C, n=$N, m=$M, h2=$H2")
summary = combine(groupby(rows, [:g, :o, :r, :method]),
    nrow => :nrep,
    :abs_cor_x => (v -> rd(mean(v))) => :mean_abs_cor_x,
    :abs_cor_x => (v -> rd(sd(v)))   => :sd_abs_cor_x,
    :acc_global => (v -> rd(mean(v))) => :mean_acc_global,
    :acc_global => (v -> rd(sd(v)))   => :sd_acc_global,
    :acc_within => (v -> rd(mean(v))) => :mean_acc_within,
    :acc_within => (v -> rd(sd(v)))   => :sd_acc_within,
    :time_s    => (v -> round(mean(v); digits=1)) => :mean_time_s)
show(stdout, summary; allrows=true, summary=false, eltypes=false)
println()

# Likelihood relative to the oracle, i.e. the REML likelihood at the TRUE
# parameters (same data and evaluator, so comparable). Negative values mean the
# fitted model reaches a higher likelihood than the truth (expected from fitting).
wide = unstack(rows, [:g, :o, :r, :rep], :method, :nll)
dnll = combine(groupby(wide, [:g, :o, :r]),
    [:estimated, :oracle] => ((e, t) -> rd(mean(e .- t))) => :mean_estimated_minus_oracle,
    [:estimated, :oracle] => ((e, t) -> rd(sd(e .- t)))   => :sd_estimated_minus_oracle,
    [:pca, :oracle]       => ((p, t) -> rd(mean(p .- t))) => :mean_pca_minus_oracle,
    [:pca, :oracle]       => ((p, t) -> rd(sd(p .- t)))   => :sd_pca_minus_oracle,
    [:pca_true, :oracle]  => ((p, t) -> rd(mean(p .- t))) => :mean_pca_true_minus_oracle,
    [:pca_true, :oracle]  => ((p, t) -> rd(sd(p .- t)))   => :sd_pca_true_minus_oracle)
println("\n-2 REML logL minus oracle (true parameters) per grid cell (lower = better fit):")
show(stdout, dnll; allrows=true, summary=false, eltypes=false)
println()

out_summary = joinpath(dirname(out), "compare_xlocs_pca_summary.csv")
R.CSV.write(out_summary, leftjoin(summary, dnll; on=[:g, :o, :r]))
println("Per-cell summary written to ", normpath(out_summary))
