#!/usr/bin/env julia
#
# Fit one method to one simulated data set and write the result.
#
#   julia --project=. -t 4 workflow/scripts/fit.jl --data DIR --out DIR --method '<json>'
#
# --method: {"name": ..., "model": ..., "mode": ..., ...}
#           (see `MethodSpec` and config/config.yaml)
#
# Writes <out>/fit.json (run time, log-likelihood, variance components, ...)
# and <out>/pred.csv (predicted genetic value of every animal in every
# environment). A fit that fails still writes fit.json, with an "error" field,
# so that the rest of the pipeline can report it.

using LatentRR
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

    @info "fitting" method = spec.name data = datadir threads = Threads.nthreads()
    ds = load_dataset(datadir)
    fit = fit_method(ds, spec)
    fit.info["data"] = datadir
    write_fit(outdir, fit)
    if haskey(fit.info, "error")
        @warn "fit failed; error written to fit.json" spec.name
    else
        @info "done" time_fit = fit.info["time_fit"] logL = get(fit.info, "logL", NaN)
    end
end

main(ARGS)
