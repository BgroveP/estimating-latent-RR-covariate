#!/usr/bin/env julia
#
# Fit one method to one simulated data set and write the result.
#
#   julia --project=. -t 4 workflow/scripts/fit.jl --data DIR --out DIR \
#         --method '<json>' [--dmu '<json>'] [--threads 4]
#
# --method: {"name": ..., "software": "gem"|"dmu", "model": ..., "mode": ..., ...}
#           (see `MethodSpec` and config/config.yaml)
# --dmu:    {"bindir": "", "path_prepend": [], "workdir": ""}
#
# Writes <out>/fit.json (run time, log-likelihood, variance components, ...)
# and <out>/pred.csv (predicted genetic value of every animal in every
# environment). A fit that fails still writes fit.json, with an "error" field,
# so that the rest of the pipeline can report it.

using GEMBench
using JSON

function getarg(args, flag, default = nothing)
    i = findfirst(==(flag), args)
    i === nothing && (default === nothing ? error("missing argument $flag") : return default)
    return args[i+1]
end

function main(args)
    datadir = getarg(args, "--data")
    outdir = getarg(args, "--out")
    spec = MethodSpec(JSON.parse(getarg(args, "--method")))
    dmucfg = JSON.parse(getarg(args, "--dmu", "{}"))
    threads = parse(Int, getarg(args, "--threads", string(Threads.nthreads())))

    dmu = (; bindir = string(get(dmucfg, "bindir", "")),
             path_prepend = String.(get(dmucfg, "path_prepend", String[])),
             workdir = string(get(dmucfg, "workdir", "")),
             threads)

    @info "fitting" method = spec.name data = datadir threads
    ds = load_dataset(datadir)
    fit = fit_method(ds, spec; dmu)
    fit.info["data"] = datadir
    write_fit(outdir, fit)
    if haskey(fit.info, "error")
        @warn "fit failed; error written to fit.json" spec.name
    else
        @info "done" time_fit = fit.info["time_fit"] logL = get(fit.info, "logL", NaN)
    end
end

main(ARGS)
