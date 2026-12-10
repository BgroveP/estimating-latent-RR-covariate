# Fitting the models with GEM.jl
#
#   reml : AI-REML with the pedigree (A); predictions from that fit, or, with
#          relationship G, BLUP with G using the estimated variances (and, for
#          `latent`, the estimated covariates held fixed)
#   blup : BLUP with the true variances, sparse Cholesky (direct)
#   pcg  : BLUP with the true variances, preconditioned conjugate gradients

"Relationship structure: pedigree (A) or genomic (G)."
function gem_covstr(ds::Dataset, rel::String)
    if rel == "A"
        ped = GEM.Pedigree(ds.pedigree.id, ds.pedigree.sire, ds.pedigree.dam)
        return (; A = relationships(ped))
    else
        ids, M = load_genotypes(ds.dir)
        return (; G = relationships(genotypes = Genotypes(ids, M)))
    end
end

"Data in the layout GEM needs: integer columns are factors, Float64 covariates."
function gem_data(ds::Dataset, spec::MethodSpec)
    r = ds.records
    df = DataFrame(id = Int.(r.id), env = Int.(r.env), herd = Int.(r.herd),
                   sex = String.(r.sex), y = Float64.(r.y))
    if spec.model == "rr"
        x = env_covariate(ds, spec)
        df.x = Float64[x[e] for e in df.env]
    elseif spec.model == "mt"
        for j in 1:nenv(ds)
            df[!, Symbol("y$j")] = [e == j ? v : missing for (e, v) in zip(df.env, df.y)]
        end
    end
    return df
end

function _fixed_rhs(ds::Dataset, extra::Vector{String} = String[])
    t = vcat(extra, fixed_terms(ds))
    return isempty(t) ? "1" : join(t, " + ")
end

"GEM formula(s) and the label of the genetic term, for relationship `K`."
function gem_formula(ds::Dataset, spec::MethodSpec, K::String)
    k = spec.order
    if spec.model in ("am", "gblup")
        return "y = $(_fixed_rhs(ds)) + (id|$K)", "id|$K"
    elseif spec.model == "rr"
        return "y = $(_fixed_rhs(ds, ["env"])) + (id|$K|leg(x,$k))", "id|$K|leg(x,$k)"
    elseif spec.model == "latent"
        return "y = $(_fixed_rhs(ds, ["env"])) + (id|$K|leg(latent(env),$k))", "id|$K|leg(latent(env),$k)"
    elseif spec.model == "across"
        return "y = $(_fixed_rhs(ds, ["env"])) + (id|$K)", "id|$K"
    elseif spec.model == "mt"
        return ["y$j = $(_fixed_rhs(ds)) + (id|$K)" for j in 1:nenv(ds)], "id|$K"
    end
    error("unknown model $(spec.model)")
end

"Known variances in the form `estimate` takes: G genetic (co)variance, R residual (variance or matrix)."
function _variances_kw(spec::MethodSpec, term::String, G::AbstractMatrix, R)
    if spec.model in ("am", "gblup", "across")
        return [G[1, 1], R isa AbstractMatrix ? R[1, 1] : R]
    end
    Rm = R isa AbstractMatrix ? R : Matrix(R * I, spec.model == "mt" ? size(G, 1) : 1,
                                                  spec.model == "mt" ? size(G, 1) : 1)
    return Dict(term => Matrix(G), "residual" => Matrix(Rm))
end

"Keyword arguments for `estimate` that do not depend on the variances."
function _base_kw(ds::Dataset, spec::MethodSpec; warmup::Bool = false)
    kw = Dict{Symbol,Any}()
    g = nenv(ds)
    if spec.model == "mt" && g > 1
        kw[:omit] = (; e = [(Symbol("y$a"), Symbol("y$b")) for a in 1:g for b in a+1:g])
    end
    if spec.model == "latent"
        kw[:latent_starts] = warmup ? 1 : spec.starts
    end
    haskey(spec.options, "maxiter") && (kw[:maxiter] = Int(spec.options["maxiter"]))
    if spec.mode == "pcg"
        kw[:solver] = :pcg
        haskey(spec.options, "pcg_tol") && (kw[:pcg_tol] = Float64(spec.options["pcg_tol"]))
        haskey(spec.options, "pcg_maxiter") && (kw[:pcg_maxiter] = Int(spec.options["pcg_maxiter"]))
    end
    return kw
end

"Estimated genetic (co)variance matrix and residual (co)variance of a fit."
function _estimates(fit, term::String)
    if fit isa GEM.MultiTraitFit
        cv = covariances(fit)
        return cv[term], cv["residual"]
    else
        vc = varcomp(fit)
        return fill(vc.estimate[1], 1, 1), fill(vc.estimate[end], 1, 1)
    end
end

"""
    gem_start_values(ds, spec) -> (G, R)

GEM's default REML starting values for the model of `spec` fitted with the
pedigree: per trait, the residual variance after an OLS fit of the fixed
effects, divided equally between the genetic term and the residual (for a
random regression, the coefficient variances are further divided by the mean
squared covariate of each coefficient); covariances start at zero. Returned in
GEM's parameterization: `G` genetic (co)variance matrix, `R` residual matrix.
DMU gets the same values (converted to its parameterization), so both
programs start REML from the same point.

Uses GEM internals (`build_model`, `MMESystem`, `_initial_values`,
`build_multitrait`, `_mt_initial`, `_unpack`), as GEM has no public function
for its starting values.
"""
function gem_start_values(ds::Dataset, spec::MethodSpec)
    data = gem_data(ds, spec)
    f, _ = gem_formula(ds, spec, "A")
    cs = (; A = gem_covstr(ds, "A").A)
    if spec.model in ("am", "gblup", "across")
        θ = GEM._initial_values(GEM.MMESystem(GEM.build_model(f, data, cs)))
        return fill(θ[1], 1, 1), fill(θ[end], 1, 1)
    end
    spec.model == "latent" && error("no DMU counterpart for latent covariates")
    formulas = f isa AbstractVector ? f : [f]
    omit = get(_base_kw(ds, spec), :omit, (;))
    sys = GEM.build_multitrait(formulas, data, cs, omit)
    G0, R0 = GEM._unpack(sys, GEM._mt_initial(sys))
    return G0[1], R0[1]
end

"Covariate per environment (on [-1, 1]) used by an rr/latent fit."
function _fit_covariate(ds::Dataset, spec::MethodSpec, fit)
    g = nenv(ds)
    if spec.model == "latent"
        lc = latent_covariates(fit)[:env]
        xl = Dict(Int(l) => v for (l, v) in zip(lc.level, lc.x))
        return Float64[xl[e] for e in 1:g]
    else
        x = env_covariate(ds, spec)
        lo, hi = fit.rr_ranges[:x]
        return @. -1 + 2 * (x - lo) / (hi - lo)
    end
end

"""
Run the fit(s) of a method on `data`: returns the fit used for the parameters
(REML or BLUP), the fit used for the predictions (the same, or BLUP with G),
and their times.
"""
function _gem_run(ds::Dataset, spec::MethodSpec, data, cs; warmup::Bool = false)
    kw = _base_kw(ds, spec; warmup)
    if spec.mode == "reml"
        f1, term1 = gem_formula(ds, spec, "A")
        s1 = @timed estimate(f1; data, covstr = (; A = cs.A), kw...)
        fit1 = s1.value
        if spec.relationship == "A"
            return (; est = fit1, pred = fit1, term = term1, t_est = s1.time, t_pred = 0.0,
                    bytes = s1.bytes, x = spec.model in ("rr", "latent") ? _fit_covariate(ds, spec, fit1) : nothing)
        end
        # predict with G, using the estimated variances (and covariates)
        G, R = _estimates(fit1, term1)
        f2, term2 = gem_formula(ds, spec, "G")
        kw2 = copy(kw)
        delete!(kw2, :latent_starts)
        kw2[:variances] = _variances_kw(spec, term2, G, R)
        x = spec.model in ("rr", "latent") ? _fit_covariate(ds, spec, fit1) : nothing
        spec.model == "latent" && (kw2[:latent_init] = Dict(:env => x))
        s2 = @timed estimate(f2; data, covstr = (; G = cs.G), kw2...)
        return (; est = fit1, pred = s2.value, term = term2, t_est = s1.time, t_pred = s2.time,
                bytes = s1.bytes + s2.bytes, x)
    else
        K = spec.relationship
        f, term = gem_formula(ds, spec, K)
        v = true_variances(ds, spec)
        kw[:variances] = _variances_kw(spec, term, v.G, v.R)
        s = @timed estimate(f; data, covstr = (; Symbol(K) => getfield(cs, Symbol(K))), kw...)
        x = spec.model == "rr" ? _fit_covariate(ds, spec, s.value) : nothing
        return (; est = s.value, pred = s.value, term, t_est = s.time, t_pred = 0.0, bytes = s.bytes, x)
    end
end

# ── memory (Linux: /proc) ────────────────────────────────────────────────

"A field of /proc/self/status in MB (VmRSS: resident now, VmHWM: peak), NaN elsewhere."
function _proc_status_mb(field::AbstractString)
    Sys.islinux() || return NaN
    for l in eachline("/proc/self/status")
        if startswith(l, field * ":")
            return parse(Float64, split(l)[2]) / 1024     # kB -> MB
        end
    end
    return NaN
end

"""
Collect garbage, give free memory back to the system, reset the peak
resident memory (VmHWM) to the current resident memory and return it (MB).
NaN where the peak cannot be reset (not Linux).
"""
function _release_and_reset_peak!()
    GC.gc(true)
    Sys.islinux() || return NaN
    try
        ccall(:malloc_trim, Cint, (Csize_t,), 0)
    catch
    end
    try
        write("/proc/self/clear_refs", "5")               # resets VmHWM
    catch
        return NaN
    end
    return _proc_status_mb("VmRSS")
end

"Peak resident memory (MB) since the last reset, NaN where unavailable."
_peak_rss_mb() = _proc_status_mb("VmHWM")

"""
    fit_gem(ds, spec) -> FitResult

Fit with GEM. With `spec.warmup`, the same fit(s) are first run on a subset of
the data (about a fifth of the animals with records), so that the timed fit
does not include Julia's compilation; `time_warmup` reports that run.
"""
function fit_gem(ds::Dataset, spec::MethodSpec)
    check_model(ds, spec)
    need_G = spec.relationship == "G"
    need_A = spec.relationship == "A" || spec.mode == "reml"
    t_rel = @elapsed cs = (; A = need_A ? gem_covstr(ds, "A").A : nothing,
                             G = need_G ? gem_covstr(ds, "G").G : nothing)
    data = gem_data(ds, spec)

    t_warm = 0.0
    if spec.warmup
        ids = unique(data.id)
        keep = Set(ids[1:max(50, length(ids) ÷ 5)])
        sub = data[in.(data.id, Ref(keep)), :]
        t_warm = @elapsed try
            _gem_run(ds, spec, sub, cs; warmup = true)
        catch err
            @warn "GEM warm-up fit failed (ignored)" err
        end
    end

    # memory of the timed fit, comparable with DMU's (peak resident memory of
    # its modules): free what the warm-up left, note the resident memory, and
    # reset the process's peak so that it covers the timed fit only (Linux)
    rss_before = _release_and_reset_peak!()
    r = _gem_run(ds, spec, data, cs)
    peak = _peak_rss_mb()
    pred, info = gem_extract(ds, spec, r)
    info["time_fit"] = r.t_est + r.t_pred
    info["time_reml"] = spec.mode == "reml" ? r.t_est : 0.0
    info["time_predict"] = r.t_pred
    # memory (MB):
    #   mem_peak_mb    peak resident memory during the timed fit: what the
    #                  program needs, as DMU's mem_peak_mb (Linux only)
    #   mem_before_mb  resident before the fit: Julia runtime, packages,
    #                  compiled code, data and relationship matrices
    #   mem_fit_mb     mem_peak_mb - mem_before_mb: what the fit itself adds
    #   maxrss_mb      peak of the whole Julia process (incl. the warm-up)
    #   mem_alloc_fit_mb  bytes allocated by the timed fit (not a peak)
    info["mem_peak_mb"] = peak
    info["mem_before_mb"] = rss_before
    info["mem_fit_mb"] = peak - rss_before
    info["mem_alloc_fit_mb"] = r.bytes / 2^20
    info["maxrss_mb"] = Sys.maxrss() / 2^20
    info["time_warmup"] = t_warm
    info["time_relationships"] = t_rel
    info["software_version"] = string(pkgversion(GEM))
    info["nthreads"] = Threads.nthreads()
    return FitResult(spec, pred, info)
end

function _termindex(fit, term)
    k = findfirst(==(term), fit.term_labels)
    k === nothing && error("term $term not in the fit: $(fit.term_labels)")
    return k
end

"Solutions of a genetic term: ids and a levels × components matrix."
function _solutions(fit, term)
    if fit isa GEM.MultiTraitFit
        k = _termindex(fit, term)
        return Int.(fit.random_ids[k]), fit.u[k], fit.term_components[k]
    else
        r = ranef(fit, term)
        return Int.(r.id), reshape(r.estimate, :, 1), [:y]
    end
end

"Predicted genetic values per animal and environment, and fit information."
function gem_extract(ds::Dataset, spec::MethodSpec, r)
    g = nenv(ds)
    est = r.est
    term_est = spec.mode == "reml" ? gem_formula(ds, spec, "A")[2] : r.term
    G, R = _estimates(est, term_est)
    info = Dict{String,Any}("logL" => loglikelihood(est), "converged" => est.converged,
                            "iterations" => est.iterations, "method_fit" => string(est.method),
                            "sigma2_e" => mean(diag(R)))
    ids, U, comps = _solutions(r.pred, r.term)
    if spec.model in ("am", "gblup")
        pred = DataFrame(id = ids, env = 1, pred = U[:, 1])
        info["env_cov"] = G
    elseif spec.model == "across"
        pred = DataFrame(id = repeat(ids, outer = g), env = repeat(1:g, inner = length(ids)),
                         pred = repeat(U[:, 1], outer = g))
        info["env_cov"] = fill(G[1, 1], g, g)
    elseif spec.model == "mt"
        cols = g == 1 ? [1] : [findfirst(==(Symbol("y$j")), comps) for j in 1:g]
        pred = DataFrame(id = repeat(ids, outer = g), env = repeat(1:g, inner = length(ids)),
                         pred = vec(U[:, cols]))
        info["env_cov"] = G
    else # rr, latent
        Φ = GEM.legendre(r.x, spec.order)     # environments × coefficients
        pred = DataFrame(id = repeat(ids, outer = g), env = repeat(1:g, inner = length(ids)),
                         pred = vec(U * Φ'))
        info["coef_cov"] = G
        info["env_cov"] = env_covariance(G, Φ)
        info["x"] = r.x
    end
    return pred, info
end
