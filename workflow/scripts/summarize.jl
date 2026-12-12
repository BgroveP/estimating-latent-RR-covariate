#!/usr/bin/env julia
#
# Collect the fits of one study and evaluate them against the true genetic
# values.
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
#                  convergence, REML iterations used (iterations) and their
#                  limit (maxiter), starts for the covariates (nstarts,
#                  latent only), error, scenario parameters, |cor(x, x_true)|
#                  of the covariate used (rr, latent). Memory (MB, Linux
#                  only): mem_peak_mb = peak resident memory of the Julia
#                  process during the timed fit (after the warm-up),
#                  mem_before_mb (Julia runtime, packages, compiled code,
#                  data), mem_fit_mb = mem_peak_mb - mem_before_mb;
#                  job_max_rss_mb: Snakemake benchmark of the whole job
#   metrics.csv    fits.csv × evaluation set (validation, unobserved, observed):
#                  accuracy (global and within environment), slope, RMSE

using CSV
using DataFrames
using LatentRR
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
        "model" => s.model, "mode" => s.mode,
        "covariate" => s.model == "rr" ? s.covariate : (s.model == "latent" ? "estimated" : ""),
        "relationship" => s.relationship,
        "order" => s.model in ("rr", "latent") ? s.order : missing,
        "time_fit" => g("time_fit"), "time_warmup" => g("time_warmup"),
        "time_reml" => g("time_reml"), "time_predict" => g("time_predict"),
        "logL" => g("logL"), "converged" => g("converged"), "iterations" => g("iterations"),
        # settings of the fit, from its method (fits made before they were
        # written to fit.json have them only there): REML iteration limit,
        # and for latent covariates the number of starts
        "maxiter" => LatentRR.reml_maxiter(s), "nstarts" => LatentRR.latent_starts(s),
        "sigma2_e" => g("sigma2_e"), "abs_cor_x" => absx,
        "mem_peak_mb" => g("mem_peak_mb"), "mem_before_mb" => g("mem_before_mb"),
        "mem_fit_mb" => g("mem_fit_mb"),
        "maxrss_mb" => g("maxrss_mb"), "mem_alloc_fit_mb" => g("mem_alloc_fit_mb"),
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
Snakemake benchmark of the whole fit job: wall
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
    for (sname, params) in sort(collect(scen); by = first)
        sdir = joinpath(fitsroot, sname)
        isdir(sdir) || continue
        for repdir in sort(readdir(sdir))
            rep = parse(Int, replace(repdir, "rep" => ""))
            ds = load_dataset(joinpath("data", study, sname, repdir))
            for m in sort(readdir(joinpath(sdir, repdir)))
                methods === nothing || m in methods || continue
                f = joinpath(sdir, repdir, m)
                isfile(joinpath(f, "fit.json")) || continue
                fit = read_fit(f)
                row = fit_row(study, sname, rep, fit, ds, params)
                push!(fitrows, row)
                ev = evaluate(ds, fit)
                for k in ("study", "scenario", "rep", "method")
                    ev[!, k] .= row[k]
                end
                metrics = vcat(metrics, ev; cols = :union)
            end
        end
    end
    fits = DataFrame(fitrows)
    if nrow(fits) > 0
        front = ["study", "scenario", "rep", "method", "model", "mode", "covariate", "order", "relationship"]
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
    nfail = nrow(fits) > 0 ? count(!isempty, fits.error) : 0
    println("study $study: $(nrow(fits)) fits ($nfail failed), $(nrow(metrics)) metric rows -> $out")
end

main(ARGS)
