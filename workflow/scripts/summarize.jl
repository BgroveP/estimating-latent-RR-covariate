#!/usr/bin/env julia
#
# Collect the fits of one study, evaluate them against the true genetic values
# and compare GEM with DMU.
#
#   julia --project=. workflow/scripts/summarize.jl --study NAME \
#         --scenarios '<json: scenario -> simulation parameters>' --out DIR \
#         [--methods '<json: list of method names>']
#
# With --methods, only fits of those methods are read: folders of methods
# no longer in the configuration (fitted to older data) are left out.
# Fits that have not finished (no fit.json) are skipped, so it can be run
# on a study whose fits are still running.
#
# Reads data/<study>/<scenario>/rep<r>/ and results/fits/<study>/<scenario>/rep<r>/<method>/.
# Writes to DIR:
#   fits.csv       one row per fit: method, run time, memory, log-likelihood,
#                  convergence, error, scenario parameters, |cor(x, x_true)|.
#                  Memory (MB, Linux only): mem_peak_mb = peak resident
#                  memory during the fit, comparable between programs (GEM:
#                  the Julia process during the timed fit, after the
#                  warm-up; DMU: its modules, DMU1 and DMUAI/DMU4/DMU5);
#                  for GEM also mem_before_mb (Julia runtime, packages,
#                  compiled code, data) and mem_fit_mb = mem_peak_mb -
#                  mem_before_mb. maxrss_mb: GEM's whole process including
#                  the warm-up; mem_alloc_fit_mb: bytes GEM allocated;
#                  job_max_rss_mb: Snakemake benchmark of the whole job
#   metrics.csv    fits.csv × evaluation set (validation, unobserved, observed):
#                  accuracy (global and within environment), slope, RMSE
#   agreement.csv  pairs of fits that should agree (same model, covariate,
#                  order, prediction relationship): GEM vs DMU in the same
#                  mode (kind gem_vs_dmu) and PCG vs direct solver within a
#                  software (kind pcg_vs_direct): correlation and largest
#                  difference of the predictions, relative difference of the
#                  covariances, log-likelihoods, times, iterations

using CSV
using DataFrames
using GEMBench
using JSON
using Statistics

getarg(args, flag) = args[findfirst(==(flag), args)+1]

const SCEN_KEYS = ["n_env", "n_per_gen", "n_envcov_noise", "n_envcov_informative", "order_true",
                   "records_per_ind", "h2", "nugget"]

function fit_row(study, scen, rep, fit::FitResult, ds, params)
    s = fit.spec
    info = fit.info
    g(k, d = missing) = something(get(info, k, d), d)
    absx = missing
    if haskey(info, "x") && ds !== nothing && length(info["x"]) == nrow(ds.envs) && nrow(ds.envs) > 2
        absx = abs(cor(Float64.(info["x"]), Float64.(ds.envs.x_true)))
    end
    row = Dict{String,Any}(
        "study" => study, "scenario" => scen, "rep" => rep, "method" => s.name,
        "software" => s.software, "model" => s.model, "mode" => s.mode,
        "covariate" => s.model == "rr" ? s.covariate : (s.model == "latent" ? "estimated" : ""),
        "relationship" => s.relationship,
        "order" => s.model in ("rr", "latent") ? s.order : missing,
        "time_fit" => g("time_fit"), "time_warmup" => g("time_warmup"),
        "time_reml" => g("time_reml"), "time_predict" => g("time_predict"),
        "logL" => g("logL"), "converged" => g("converged"), "iterations" => g("iterations"),
        "sigma2_e" => g("sigma2_e"), "abs_cor_x" => absx,
        "mem_peak_mb" => g("mem_peak_mb"), "mem_before_mb" => g("mem_before_mb"),
        "mem_fit_mb" => g("mem_fit_mb"),
        "maxrss_mb" => g("maxrss_mb"), "mem_alloc_fit_mb" => g("mem_alloc_fit_mb"),
        "maxrss_dmu1_mb" => g("maxrss_dmu1_mb"), "maxrss_dmu2_mb" => g("maxrss_dmu2_mb"),
        "nthreads" => g("nthreads"), "error" => g("error", ""),
        "n_records" => ds === nothing ? missing : nrow(ds.records),
        "n_animals" => ds === nothing ? missing : nrow(ds.pedigree))
    for k in SCEN_KEYS
        row[k] = get(params, k, missing)
    end
    merge!(row, read_benchmark(joinpath("results", "benchmarks", study, scen, "rep$rep", "$(s.name).tsv")))
    return row
end

"""
Snakemake benchmark of the whole fit job (Julia + DMU child processes): wall
time, peak resident and virtual memory (MB), CPU time (s).
"""
function read_benchmark(file)
    out = Dict{String,Any}("job_s" => missing, "job_max_rss_mb" => missing,
                           "job_max_vms_mb" => missing, "job_cpu_time_s" => missing)
    isfile(file) || return out
    b = CSV.read(file, DataFrame; delim = '\t', missingstring = ["-", "NA", ""])
    nrow(b) == 0 && return out
    get1(c) = c in names(b) ? b[end, c] : missing
    out["job_s"] = get1("s")
    out["job_max_rss_mb"] = get1("max_rss")
    out["job_max_vms_mb"] = get1("max_vms")
    out["job_cpu_time_s"] = get1("cpu_time")
    return out
end

function main(args)
    study = getarg(args, "--study")
    scen = JSON.parse(getarg(args, "--scenarios"))
    out = getarg(args, "--out")
    methods = "--methods" in args ? Set(String.(JSON.parse(getarg(args, "--methods")))) : nothing
    mkpath(out)
    fitsroot = joinpath("results", "fits", study)

    fitrows = Dict{String,Any}[]
    metrics = DataFrame()
    agreement = DataFrame()
    for (sname, params) in sort(collect(scen); by = first)
        sdir = joinpath(fitsroot, sname)
        isdir(sdir) || continue
        for repdir in sort(readdir(sdir))
            rep = parse(Int, replace(repdir, "rep" => ""))
            ds = load_dataset(joinpath("data", study, sname, repdir))
            fitsd = Dict{String,FitResult}()
            for m in sort(readdir(joinpath(sdir, repdir)))
                methods === nothing || m in methods || continue
                f = joinpath(sdir, repdir, m)
                isfile(joinpath(f, "fit.json")) || continue
                fit = read_fit(f)
                fitsd[m] = fit
                row = fit_row(study, sname, rep, fit, ds, params)
                push!(fitrows, row)
                ev = evaluate(ds, fit)
                for k in ("study", "scenario", "rep", "method")
                    ev[!, k] .= row[k]
                end
                metrics = vcat(metrics, ev; cols = :union)
            end
            # pairs that should give the same answer: same model, covariate,
            # order and prediction relationship, and either
            #   gem_vs_dmu     same mode, GEM vs DMU
            #   pcg_vs_direct  same software, PCG vs the direct solver (blup)
            key(f) = (f.spec.model, f.spec.model == "rr" ? f.spec.covariate : "",
                      f.spec.model in ("rr", "latent") ? f.spec.order : 0, f.spec.relationship)
            fl = sort(collect(values(fitsd)); by = f -> f.spec.name)
            for a in fl, b in fl
                key(a) == key(b) || continue
                kind = if a.spec.software == "gem" && b.spec.software == "dmu" && a.spec.mode == b.spec.mode
                    "gem_vs_dmu"
                elseif a.spec.software == b.spec.software && a.spec.mode == "pcg" && b.spec.mode == "blup"
                    "pcg_vs_direct"
                else
                    continue
                end
                c = compare_fits(a, b)
                num(f, k) = something(get(f.info, k, NaN), NaN)
                push!(agreement, merge((study = study, scenario = sname, rep = rep, kind = kind,
                                        model = a.spec.model, covariate = key(a)[2],
                                        relationship = a.spec.relationship,
                                        method_a = a.spec.name, method_b = b.spec.name,
                                        software_a = a.spec.software, software_b = b.spec.software,
                                        mode_a = a.spec.mode, mode_b = b.spec.mode,
                                        logL_a = num(a, "logL"), logL_b = num(b, "logL"),
                                        time_a = num(a, "time_fit"), time_b = num(b, "time_fit"),
                                        iterations_a = num(a, "iterations"),
                                        iterations_b = num(b, "iterations")), c);
                      cols = :union)
            end
        end
    end
    fits = DataFrame(fitrows)
    if nrow(fits) > 0
        front = ["study", "scenario", "rep", "method", "software", "model", "mode", "covariate", "order",
                 "relationship"]
        select!(fits, front, Not(front))
    end
    if nrow(metrics) > 0
        info = select(fits, Not(["study"]))
        metrics = leftjoin(metrics, info; on = ["scenario", "rep", "method"])
        front = ["study", "scenario", "rep", "method", "set"]
        select!(metrics, front, Not(front))
    end
    CSV.write(joinpath(out, "fits.csv"), fits)
    CSV.write(joinpath(out, "metrics.csv"), metrics)
    CSV.write(joinpath(out, "agreement.csv"), agreement)
    nfail = nrow(fits) > 0 ? count(!isempty, fits.error) : 0
    println("study $study: $(nrow(fits)) fits ($nfail failed), $(nrow(metrics)) metric rows, ",
            "$(nrow(agreement)) comparison pairs -> $out")
end

main(ARGS)
