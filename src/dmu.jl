# Fitting the models with DMU
#
#   reml : DMU1 + DMUAI with the pedigree (A), starting from GEM's default
#          starting values (gem_start_values); predictions from DMUAI's
#          solutions, or, with relationship G, a second run DMU1 + DMU4 with G
#          and the variances estimated by DMUAI
#   blup : DMU1 + DMU4 (direct solver) with the true variances
#   pcg  : DMU1 + DMU5 (PCG, iteration on data) with the true variances
#
# Every run uses its own working directory, because the DMU modules write
# fixed file names (MODINF, SOL, PAROUT, ...).
#
# Random regressions: DMU's intercept is the class effect itself (covariate 1),
# and further coefficients are regressions nested within it. To fit exactly
# GEM's model, the covariates given to DMU are GEM's normalized Legendre
# polynomials divided by φ₀ = 1/√2, so that DMU's basis is Φ/φ₀. Then the
# coefficients are a_DMU = φ₀ a_GEM and Σ_DMU = φ₀² Σ_GEM; predictions and the
# implied covariance between environments are the same.

const DMU_MISSING = -9999.0
const PHI0 = 1 / sqrt(2)

# integer columns of the DMU data file
const DMU_INT = (id = 1, env = 2, herd = 3, sex = 4, mu = 5)

dmu_exe(bindir::AbstractString, name::AbstractString) =
    isempty(bindir) ? something(Sys.which(name), name) : joinpath(bindir, Sys.iswindows() ? "$name.exe" : name)

"""
    fit_dmu(ds, spec; bindir = "", threads = 1, path_prepend = String[],
            workdir = "", keep = false) -> FitResult

Fit with DMU. `bindir` is the folder with dmu1, dmuai, dmu4 and dmu5 (default:
on PATH); `threads` sets MKL_NUM_THREADS/OMP_NUM_THREADS; `path_prepend`
folders are put first on PATH (e.g. for runtime libraries on Windows); working
directories are created under `workdir` (default: system temp) and removed
unless `keep`.
"""
function fit_dmu(ds::Dataset, spec::MethodSpec; bindir::AbstractString = "", threads::Integer = 1,
                 path_prepend = String[], workdir::AbstractString = "", keep::Bool = false)
    check_model(ds, spec)
    env = copy(ENV)
    env["MKL_NUM_THREADS"] = string(threads)
    env["OMP_NUM_THREADS"] = string(threads)
    if !isempty(path_prepend)
        env["PATH"] = join(vcat(path_prepend, get(env, "PATH", "")), Sys.iswindows() ? ";" : ":")
    end
    run1(task, rel, priors) = _dmu_run(ds, spec, task, rel, priors; bindir, env, workdir, keep)

    info = Dict{String,Any}("time_warmup" => 0.0, "nthreads" => threads, "software_version" => "DMU v6")
    if spec.mode == "reml"
        # step 1: estimate the variances with the pedigree, from GEM's
        # starting values (in DMU's parameterization)
        G0, R0 = gem_start_values(ds, spec)
        spec.model == "rr" && (G0 = PHI0^2 .* G0)
        info["start_G"] = G0
        info["start_R"] = R0
        r1 = run1(:reml, "A", (G0, R0))
        merge!(info, r1.info)
        info["time_reml"] = r1.time
        Gd, R = r1.G, r1.R
        if spec.relationship == "A"
            res = r1
        else
            # step 2: predict with G, using the estimated variances
            res = run1(:blup, "G", (Gd, R))
            info["time_predict"] = res.time
        end
        info["time_fit"] = r1.time + (res === r1 ? 0.0 : res.time)
        # peak resident memory of the DMU modules (GNU time, Linux only)
        info["mem_peak_mb"] = max(r1.maxrss, res.maxrss)
    else
        v = true_variances(ds, spec)
        Gd = spec.model == "rr" ? PHI0^2 .* v.G : v.G
        nt = spec.model == "mt" ? size(Gd, 1) : 1          # traits
        R = Matrix(v.R * I, nt, nt)
        res = run1(spec.mode == "blup" ? :blup : :pcg, spec.relationship, (Gd, R))
        merge!(info, res.info)
        info["time_fit"] = res.time
        info["mem_peak_mb"] = res.maxrss
        info["logL"] = NaN
        info["iterations"] = get(res.info, "iterations", 0)
        info["converged"] = get(res.info, "converged", true)
    end
    info["sigma2_e"] = mean(diag(R))
    pred = dmu_predictions(ds, spec, res.sol, res.lay, Gd, info)
    return FitResult(spec, pred, info)
end

"""
One DMU run (DMU1 + DMUAI/DMU4/DMU5) in its own working directory. `priors`:
`(G, R)` in DMU's parameterization: known variances, or REML starting values. Returns solutions, layout, (co)variances, times and memory.
"""
function _dmu_run(ds, spec, task::Symbol, rel::String, priors; bindir, env, workdir, keep)
    wd = isempty(workdir) ? mktempdir(; cleanup = false) : (mkpath(workdir); mktempdir(workdir; cleanup = false))
    ok = false
    try
        lay = dmu_write(wd, ds, spec, task, rel, priors)
        second = task == :reml ? "dmuai" : task == :blup ? "dmu4" : "dmu5"
        lst = joinpath(wd, "run.lst")
        t1 = @elapsed open(lst, "w") do io
            run(pipeline(setenv(_timed_cmd(dmu_exe(bindir, "dmu1"), joinpath(wd, "mem_dmu1")), env; dir = wd);
                         stdin = joinpath(wd, "run.DIR"), stdout = io, stderr = io); wait = true)
        end
        isfile(joinpath(wd, "MODINF")) || error("DMU1 failed:\n" * _tail(lst, 40))
        t2 = @elapsed open(lst, "a") do io
            run(pipeline(setenv(_timed_cmd(dmu_exe(bindir, second), joinpath(wd, "mem_dmu2")), env; dir = wd);
                         stdout = io, stderr = io))
        end
        solf = joinpath(wd, "SOL")
        isfile(solf) || error("DMU wrote no solutions (SOL):\n" * _tail(lst, 60))
        sol = read_sol(solf)
        info = Dict{String,Any}()
        G = R = nothing
        if task == :reml
            isfile(joinpath(wd, "PAROUT")) || error("DMUAI wrote no PAROUT:\n" * _tail(lst, 60))
            par = read_parout(joinpath(wd, "PAROUT"))
            ll = read_llik(joinpath(wd, "LLIK"))
            # DMU's "Log(lh)" is -2 logL + constant (checked: differences between
            # nested models are -2 × GEM's); report -½ of it, so that differences
            # between models are comparable with GEM's log-likelihood
            info["dmu_loglh"] = get(ll, "logL", NaN)
            info["logL"] = -0.5 * get(ll, "logL", NaN)
            info["iterations"] = Int(get(ll, "evaluations", 0))
            info["dmu_gradient"] = get(ll, "gradient", NaN)
            info["dmu_delta"] = get(ll, "delta", NaN)
            # DMUAI prints "at convergence" even when it stops at the maximum
            # number of rounds, so look for that message instead
            info["converged"] = !occursin(r"(?i)maximum number of iteration rounds reached", read(lst, String)) &&
                                get(ll, "gradient", Inf) < 1e-3
            G, R = par[1], par[lay.nfactors + 1]
        elseif task == :pcg
            # last round of DMU5's "ITERATION STATISTICS" table
            txt = read(lst, String)
            k = findfirst("ITERATION STATISTICS", txt)
            if k !== nothing
                rounds = [parse(Int, m.captures[1]) for m in eachmatch(r"(?m)^\s*(\d+)\s+-?\d*\.\d", txt[first(k):end])]
                if !isempty(rounds)
                    info["iterations"] = maximum(rounds)
                    info["converged"] = maximum(rounds) < Int(get(spec.options, "dmu5_maxit", 10000))
                end
            end
        end
        info["time_dmu1"] = get(info, "time_dmu1", 0.0) + t1
        m1, m2 = _read_maxrss(joinpath(wd, "mem_dmu1")), _read_maxrss(joinpath(wd, "mem_dmu2"))
        info["maxrss_dmu1_mb"] = m1
        info["maxrss_dmu2_mb"] = m2
        ok = true
        return (; sol, lay, G, R, info, time = t1 + t2, maxrss = max(m1, m2))
    finally
        if keep || !ok
            @info "DMU working directory kept for inspection" wd
        else
            rm(wd; recursive = true, force = true)
        end
    end
end

_tail(f, n) = isfile(f) ? join(last(readlines(f), n), "\n") : "(no listing)"

# GNU time, which can report the peak resident memory of a child process
const GNU_TIME = Sys.islinux() && isfile("/usr/bin/time") ? "/usr/bin/time" : ""

"Command for `exe`, wrapped in GNU time (peak RSS in KB to `memfile`) when available."
_timed_cmd(exe, memfile) = isempty(GNU_TIME) ? Cmd([exe]) : Cmd([GNU_TIME, "-f", "%M", "-o", memfile, exe])

"Peak resident memory (MB) written by GNU time, NaN if not measured."
function _read_maxrss(file)
    isfile(file) || return NaN
    v = tryparse(Float64, strip(last(readlines(file))))
    return v === nothing ? NaN : v / 1024
end

"Layout of the DMU run: which class variables, reals and random factors."
struct DMULayout
    ntraits::Int
    nreal::Int
    realnames::Vector{String}
    genetic_dim::Int        # dimension of the genetic covariance matrix
    nfactors::Int           # random factors excluding the residual
    ids::Vector{Int}        # animals in the relationship structure
    Φdmu::Matrix{Float64}   # rr: environments × coefficients basis used by DMU
    x::Vector{Float64}      # rr: covariate per environment on [-1, 1]
end

"""
    dmu_write(wd, ds, spec, task, rel, priors) -> DMULayout

Write data, relationship and driver files for one DMU run. `task`: `:reml`
(DMUAI), `:blup` (DMU4) or `:pcg` (DMU5); `rel`: `"A"` (pedigree) or `"G"`
(GREL); `priors`: `(G, R)` in DMU's
parameterization: known variances, or REML starting values.
"""
function dmu_write(wd::AbstractString, ds::Dataset, spec::MethodSpec, task::Symbol, rel::String, priors)
    g = nenv(ds)
    r = ds.records
    k = spec.order
    fixed = fixed_terms(ds)
    sexcode = Dict("F" => 1, "M" => 2)

    # ── reals ─────────────────────────────────────────────────────────────
    x = Float64[]
    Φd = zeros(0, 0)
    if spec.model == "rr"
        x = env_covariate(ds, spec)
        Φd = GEM.legendre(x, k) ./ PHI0               # first column is 1
        reals = hcat(Float64.(r.y), Φd[r.env, 2:end])
        realnames = vcat("y", ["L$j" for j in 1:k])
    elseif spec.model == "mt"
        reals = fill(DMU_MISSING, nrow(r), g)
        for (i, e) in enumerate(r.env)
            reals[i, e] = r.y[i]
        end
        realnames = ["y$j" for j in 1:g]
    else
        reals = reshape(Float64.(r.y), :, 1)
        realnames = ["y"]
    end

    # ── data file: integers then reals ────────────────────────────────────
    open(joinpath(wd, "data.txt"), "w") do io
        for i in 1:nrow(r)
            print(io, r.id[i], ' ', r.env[i], ' ', r.herd[i], ' ', sexcode[r.sex[i]], " 1")
            for v in view(reals, i, :)
                print(io, ' ', v == DMU_MISSING ? "-9999" : @sprintf("%.8g", v))
            end
            print(io, '\n')
        end
    end

    # ── relationship structure ────────────────────────────────────────────
    if rel == "A"
        ped = ds.pedigree
        open(joinpath(wd, "ped.txt"), "w") do io
            for i in 1:nrow(ped)
                println(io, ped.id[i], ' ', ped.sire[i], ' ', ped.dam[i], ' ', ped.gen[i] + 1)
            end
        end
        varstr = "\$VAR_STR 1 PED 1 ASCII ped.txt"
        ids = Int.(ped.id)
    else
        gids, M = load_genotypes(ds.dir)
        Gcs = relationships(genotypes = Genotypes(gids, M))
        ids = Int.(Gcs.ids)
        write_grel(joinpath(wd, "ginv.txt"), ids, Gcs.inverse, -Gcs.logdetinv)
        varstr = "\$VAR_STR 1 GREL ASCII ginv.txt"
    end

    # ── model directives ──────────────────────────────────────────────────
    I_ = DMU_INT
    fixints = [getfield(I_, Symbol(f)) for f in fixed]
    if spec.model in ("rr", "across")
        pushfirst!(fixints, I_.env)
    end
    isempty(fixints) && push!(fixints, I_.mu)
    lines = String[]
    if spec.model == "mt"
        ntraits = g
        push!(lines, string(g))
        append!(lines, fill("0", g))                              # absorb
        for j in 1:g
            cls = vcat(fixints, I_.id)
            push!(lines, join(vcat(j, 0, length(cls), cls), " "))
        end
        append!(lines, fill("1 1", g))                            # random
        append!(lines, fill("0", g))                              # regressions
        pairs_ = [(a, b) for a in 1:g for b in a+1:g]
        push!(lines, string(length(pairs_)))                      # no residual covariances
        append!(lines, ["$a $b" for (a, b) in pairs_])
        gdim, nfac = g, 1
    else
        ntraits = 1
        push!(lines, "1", "0")
        cls = vcat(fixints, I_.id)
        push!(lines, join(vcat(1, 0, length(cls), cls), " "))
        push!(lines, "1 1")
        if spec.model == "rr"
            pos = length(cls)                                     # position of id on the model line
            push!(lines, join(vcat(k, ["$(1 + j)($pos)" for j in 1:k]), " "))
        else
            push!(lines, "0")
        end
        nfac = 1
        push!(lines, "0")                                         # no residual covariances missing
        gdim = spec.model == "rr" ? k + 1 : 1
    end

    # ── priors: known variances (BLUP), or REML starting values (GEM's) ────
    priors === nothing && error("DMU needs (G, R): known variances or REML starting values")
    prior = String[]
    Gp, Rp = priors
    _prior!(prior, 1, Gp)
    _prior!(prior, nfac + 1, Rp)

    opt = spec.options
    task_no, method = task == :reml ? (1, get(opt, "dmu_method", 1)) :
                      task == :blup ? (11, get(opt, "dmu4_method", 9)) :
                                      (12, 2)
    nint = length(DMU_INT)
    dir = """
    \$COMMENT
    GEMBench $(spec.name) ($task, $rel)
    \$ANALYSE $task_no $method 0 0
    \$DATA ASCII ($nint,$(size(reals, 2)),-9000) data.txt
    \$VARIABLE
    id env herd sex mu
    $(join(realnames, " "))
    \$MODEL
    $(join(lines, "\n"))
    $varstr
    \$PRIOR
    $(join(prior, "\n"))
    """
    if task == :reml
        dir *= """
        \$DMUAI
        $(get(opt, "dmu_emstep", 10))
        $(get(opt, "dmu_conv_ndelta", "1.0d-7"))
        $(get(opt, "dmu_conv_gnorm", "1.0d-6"))
        1
        0
        0
        """
    elseif task == :pcg
        # maximum rounds and convergence criterion, then RAM (MB)
        dir *= """
        \$DMU5
        $(get(opt, "dmu5_maxit", 10000)) $(get(opt, "dmu5_conv", "1.0e-9"))
        $(get(opt, "dmu5_ram_mb", 4000))
        """
    end
    write(joinpath(wd, "run.DIR"), dir)
    return DMULayout(ntraits, size(reals, 2), realnames, gdim, nfac, ids, Φd, x)
end

function _prior!(lines, factor, V)
    for i in axes(V, 1), j in 1:i
        (i == j || V[i, j] != 0) && push!(lines, @sprintf("%d %d %d %.10g", factor, i, j, V[i, j]))
    end
end

"""
    write_grel(file, ids, Ginv, logdetG)

Inverse relationship matrix for DMU's GREL/COR structure: first line
`0 0 log|G|`, then `id_i id_j value` for the upper triangle (i ≤ j).
"""
function write_grel(file::AbstractString, ids::AbstractVector{<:Integer}, Ginv::AbstractMatrix, logdetG::Real)
    n = length(ids)
    open(file, "w") do io
        @printf(io, "0 0 %.12g\n", logdetG)
        for i in 1:n, j in i:n
            v = Ginv[i, j]
            v == 0 && i != j && continue
            print(io, ids[i], ' ', ids[j], ' ')
            @printf(io, "%.12g\n", v)
        end
    end
end

"Read PAROUT into one matrix per random factor (residual last)."
function read_parout(file::AbstractString)
    entries = [split(l) for l in readlines(file) if !isempty(strip(l))]
    mats = Dict{Int,Matrix{Float64}}()
    dims = Dict{Int,Int}()
    for e in entries
        f, i, j = parse.(Int, e[1:3])
        dims[f] = max(get(dims, f, 0), i, j)
    end
    for (f, d) in dims
        mats[f] = zeros(d, d)
    end
    for e in entries
        f, i, j = parse.(Int, e[1:3])
        v = parse(Float64, replace(e[4], r"[dD]" => "E"))
        mats[f][i, j] = v
        mats[f][j, i] = v
    end
    return mats
end

"Read LLIK: log-likelihood, number of evaluations, norms of the last step and gradient."
function read_llik(file::AbstractString)
    out = Dict{String,Float64}()
    isfile(file) || return out
    for l in readlines(file)
        m = match(r"^\s*([^:]+):\s*(\S+)", l)
        m === nothing && continue
        key = strip(m.captures[1])
        v = tryparse(Float64, replace(m.captures[2], r"[dD]" => "E"))
        v === nothing && continue
        key == "Log(lh)" && (out["logL"] = v)
        key == "Evaluation" && (out["evaluations"] = v)
        key == "||Delta||" && (out["delta"] = v)
        key == "||Gradient||" && (out["gradient"] = v)
    end
    return out
end

"""
    read_sol(file) -> DataFrame

DMU solution file: `code` (1 regression, 2 fixed, 3 random, 4 genetic),
`trait`, `rnum` (random effect number within the covariance matrix), `effect`,
`level` (original class code), `nobs`, `estimate`.
"""
function read_sol(file::AbstractString)
    rows = [split(l) for l in readlines(file)[2:end] if !isempty(strip(l))]
    pf(s) = parse(Float64, replace(s, r"[dD]" => "E"))
    return DataFrame(code = [parse(Int, r[1]) for r in rows], trait = [parse(Int, r[2]) for r in rows],
                     rnum = [parse(Int, r[3]) for r in rows], effect = [parse(Int, r[4]) for r in rows],
                     level = [parse(Int, r[5]) for r in rows], nobs = [parse(Int, r[6]) for r in rows],
                     estimate = [pf(r[8]) for r in rows])
end

"Predicted genetic values per animal and environment from DMU's solutions; adds env_cov (and x, coef_cov) to `info`."
function dmu_predictions(ds::Dataset, spec::MethodSpec, sol::DataFrame, lay::DMULayout, Gd, info)
    g = nenv(ds)
    # genetic solutions: the first random effect on the model line (SOL column 4
    # = 1); DMU codes it 4 with a pedigree (PED) and 3 with GREL
    gs = sol[(sol.code .>= 3) .& (sol.effect .== 1), :]
    ids = lay.ids
    if spec.model in ("am", "gblup")
        a = Dict(zip(gs.level, gs.estimate))
        pred = DataFrame(id = ids, env = 1, pred = [get(a, i, 0.0) for i in ids])
        info["env_cov"] = Gd
    elseif spec.model == "mt"
        a = Dict((t, l) => v for (t, l, v) in zip(gs.trait, gs.level, gs.estimate))
        pred = DataFrame(id = repeat(ids, outer = g), env = repeat(1:g, inner = length(ids)))
        pred.pred = [get(a, (e, i), 0.0) for (i, e) in zip(pred.id, pred.env)]
        info["env_cov"] = Gd
    elseif spec.model == "across"
        a = Dict(zip(gs.level, gs.estimate))
        pred = DataFrame(id = repeat(ids, outer = g), env = repeat(1:g, inner = length(ids)))
        pred.pred = [get(a, i, 0.0) for i in pred.id]
        info["env_cov"] = fill(Gd[1, 1], g, g)
    else # rr
        nc = spec.order + 1
        A = zeros(length(ids), nc)
        idx = Dict(i => n for (n, i) in enumerate(ids))
        for row in eachrow(gs)
            haskey(idx, row.level) && 1 <= row.rnum <= nc && (A[idx[row.level], row.rnum] = row.estimate)
        end
        pred = DataFrame(id = repeat(ids, outer = g), env = repeat(1:g, inner = length(ids)),
                         pred = vec(A * lay.Φdmu'))
        info["coef_cov"] = Gd ./ PHI0^2               # on GEM's scale
        info["env_cov"] = env_covariance(Gd, lay.Φdmu)
        info["x"] = lay.x
    end
    return pred
end
