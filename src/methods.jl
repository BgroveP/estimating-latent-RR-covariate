# What to fit, and what a fit returns

const MODELS = ("am", "gblup", "rr", "latent", "mt", "across")

"""
    MethodSpec

A method = software + model + mode + relationship matrix (+ options).

- `software`: `"gem"` or `"dmu"`
- `model` (K is the relationship matrix, A or G):
    * `"am"`: single environment, `y = herd + sex + (id|A)`
    * `"gblup"`: single environment, `y = herd + sex + (id|G)` (BLUP only)
    * `"rr"`: random regression on a KNOWN covariate per environment,
      `y = env + herd + sex + (id|K|leg(x, order))`; `covariate` says which:
      `"true"` (the simulated latent covariate), `"pca_cov"` or `"pca_cor"`
      (first principal component of the observed environmental covariates,
      centred only or also standardized)
    * `"latent"`: random regression with the covariate ESTIMATED by REML (GEM only),
      `(id|A|leg(latent(env), order))`, `starts` starting points
    * `"mt"`: multitrait model, one trait per environment, unstructured genetic
      covariance, no residual covariances
    * `"across"`: no GxE, one genetic value per animal for all environments,
      `y = env + herd + sex + (id|K)`. (An animal × environment term is not
      identifiable when animals have at most one record per environment.)
- `mode`:
    * `"reml"`: estimate the variances (AI-REML), then BLUP
    * `"blup"`: BLUP with the TRUE variances of the simulation, solved directly
      (GEM: sparse Cholesky; DMU: DMU4). `mt` + `blup` is the oracle.
    * `"pcg"`: as `blup`, solved by preconditioned conjugate gradients
      (GEM: `solver = :pcg`, matrix-free, also with G; DMU: DMU5, iteration
      on data, pedigree only)
- `relationship`: the relationship matrix used to PREDICT breeding values,
  `"A"` (pedigree, the default) or `"G"` (genomic). Parameters are never
  estimated with genomic information: `reml` always estimates with A; with
  `G` the estimates (variances, and for `latent` the covariates) are then used
  in a BLUP with G. `blup` with `G` uses the true variances.
- `options`: extra settings, e.g. `dmu_method` (the DMU \$ANALYSE method),
  `maxiter` (GEM REML), `pcg_tol` (GEM), `dmu5_maxit`, `dmu5_conv`, `dmu5_ram_mb`
"""
Base.@kwdef struct MethodSpec
    name::String
    software::String
    model::String
    mode::String = "reml"
    covariate::String = "true"
    order::Int = 2
    starts::Int = 5
    relationship::String = "A"
    warmup::Bool = true
    options::Dict{String,Any} = Dict{String,Any}()
end

function MethodSpec(d::AbstractDict)
    s = Dict{Symbol,Any}(Symbol(k) => v for (k, v) in d)
    opts = Dict{String,Any}(string(k) => v for (k, v) in get(s, :options, Dict()))
    model = string(s[:model])
    rel = string(get(s, :relationship, model == "gblup" ? "G" : "A"))
    spec = MethodSpec(; name = string(s[:name]), software = string(s[:software]), model,
                      mode = string(get(s, :mode, "reml")), covariate = string(get(s, :covariate, "true")),
                      order = Int(get(s, :order, 2)), starts = Int(get(s, :starts, 5)),
                      relationship = rel, warmup = Bool(get(s, :warmup, true)), options = opts)
    validate(spec)
    return spec
end

function validate(s::MethodSpec)
    s.software in ("gem", "dmu") || error("$(s.name): software must be gem or dmu, got $(s.software)")
    s.model in MODELS || error("$(s.name): model must be one of $(join(MODELS, ", ")), got $(s.model)")
    s.mode in ("reml", "blup", "pcg") || error("$(s.name): mode must be reml, blup or pcg, got $(s.mode)")
    s.covariate in ("true", "pca_cov", "pca_cor") ||
        error("$(s.name): covariate must be true, pca_cov or pca_cor, got $(s.covariate)")
    s.relationship in ("A", "G") || error("$(s.name): relationship must be A or G, got $(s.relationship)")
    s.model == "am" && s.relationship != "A" && error("$(s.name): model am uses the pedigree (A)")
    s.model == "gblup" && s.relationship != "G" && error("$(s.name): model gblup uses G")
    s.mode == "pcg" && s.relationship == "G" && s.software == "dmu" &&
        error("$(s.name): DMU's PCG (DMU5) is only run with the pedigree; use relationship A")
    s.model == "latent" && s.software != "gem" && error("$(s.name): only GEM estimates latent covariates")
    s.model == "latent" && s.mode != "reml" && error("$(s.name): latent covariates need mode reml")
    return s
end

"""
    FitResult

- `spec`: the method
- `pred`: DataFrame `id, env, pred`: predicted genetic value of every animal in
  the relationship matrix in every environment
- `info`: run time (`time_fit`, `time_warmup`, s), `logL`, `converged`,
  `iterations`, `sigma2_e`, the genetic covariance between environments
  implied by the fit (`env_cov`), the covariate per environment (`x`), and
  `error` if the fit failed
"""
struct FitResult
    spec::MethodSpec
    pred::DataFrame
    info::Dict{String,Any}
end

failed(f::FitResult) = haskey(f.info, "error")

function write_fit(dir::AbstractString, f::FitResult)
    mkpath(dir)
    CSV.write(joinpath(dir, "pred.csv"), f.pred)
    info = copy(f.info)
    for (k, v) in info
        v isa AbstractMatrix && (info[k] = [collect(r) for r in eachrow(v)])
    end
    info["method"] = Dict(string(fn) => getfield(f.spec, fn) for fn in fieldnames(MethodSpec))
    open(joinpath(dir, "fit.json"), "w") do io
        JSON.print(io, _json_safe(info), 2)
    end
    return dir
end

# NaN and Inf are not valid JSON
_json_safe(x::AbstractFloat) = isfinite(x) ? x : nothing
_json_safe(x::AbstractDict) = Dict(k => _json_safe(v) for (k, v) in x)
_json_safe(x::AbstractVector) = [_json_safe(v) for v in x]
_json_safe(x) = x

function read_fit(dir::AbstractString)
    info = JSON.parsefile(joinpath(dir, "fit.json"))
    spec = MethodSpec(info["method"])
    pf = joinpath(dir, "pred.csv")
    pred = isfile(pf) && filesize(pf) > 0 ? CSV.read(pf, DataFrame) :
           DataFrame(id = Int[], env = Int[], pred = Float64[])
    for k in ("env_cov", "coef_cov")
        v = get(info, k, nothing)
        v isa AbstractVector && !isempty(v) && (info[k] = _tomatrix(v))
    end
    return FitResult(spec, pred, info)
end

_tomatrix(rows) = Float64[something(r[j], NaN) for r in rows, j in eachindex(rows[1])]

"""
    fit_method(ds, spec; dmu = (;)) -> FitResult

Fit `spec` to data set `ds` with GEM or DMU. Errors are caught and returned in
`info["error"]` so that one failing fit does not stop a pipeline.
"""
function fit_method(ds::Dataset, spec::MethodSpec; dmu = (;), rethrow_errors::Bool = false)
    try
        if spec.software == "gem"
            return fit_gem(ds, spec)
        else
            return fit_dmu(ds, spec; dmu...)
        end
    catch err
        rethrow_errors && rethrow()
        msg = sprint(showerror, err, catch_backtrace())
        @error "fit $(spec.name) failed" exception = (err, catch_backtrace())
        return FitResult(spec, DataFrame(id = Int[], env = Int[], pred = Float64[]),
                         Dict{String,Any}("error" => first(msg, 4000)))
    end
end

# ── Shared model ingredients ─────────────────────────────────────────────

uses_pedigree(spec::MethodSpec) = spec.relationship == "A"
multienv(spec::MethodSpec) = spec.model in ("rr", "latent", "mt", "across")

"Covariate per environment (on [-1, 1]) for a random regression."
function env_covariate(ds::Dataset, spec::MethodSpec)
    spec.covariate == "true" && return true_covariate(ds)
    return pca_covariate(ds; standardize = spec.covariate == "pca_cor")
end

"Fixed effects in the model: herd and sex when they have more than one level."
function fixed_terms(ds::Dataset)
    t = String[]
    length(unique(ds.records.herd)) > 1 && push!(t, "herd")
    length(unique(ds.records.sex)) > 1 && push!(t, "sex")
    return t
end

function check_model(ds::Dataset, spec::MethodSpec)
    g = nenv(ds)
    multienv(spec) && spec.model != "mt" && g < 2 && error("$(spec.model) needs several environments, the data set has $g")
    !multienv(spec) && g > 1 && error("$(spec.model) is a single-environment model, the data set has $g environments")
    if !uses_pedigree(spec)
        geno = Set(ds.individuals.id[ds.individuals.genotyped])
        miss = count(i -> !(i in geno), unique(ds.records.id))
        miss == 0 || error("$miss animals with records are not genotyped; genomic prediction needs n_gen_geno > n_gen_pheno")
    end
    if spec.model == "latent" && g < 2 * (spec.order + 1)
        error("latent covariates of order $(spec.order) need at least $(2 * (spec.order + 1)) environments, got $g")
    end
    if spec.model == "rr" && g < spec.order + 1
        error("a random regression of order $(spec.order) needs at least $(spec.order + 1) environments, got $g")
    end
    return nothing
end

"""
    true_variances(ds, spec)

The simulated (co)variances in the form the model needs (for mode `"blup"`):
`(G = genetic covariance, R = residual variance, ...)`.
"""
function true_variances(ds::Dataset, spec::MethodSpec)
    G0, s2e = ds.G0, sigma2_e(ds)
    g = nenv(ds)
    if spec.model in ("am", "gblup")
        return (G = G0[1:1, 1:1], R = s2e)
    elseif spec.model == "mt"
        return (G = G0, R = s2e)
    elseif spec.model == "across"
        # one genetic value per animal: the genetic covariance shared by all
        # environments; the rest of the genetic variance acts as residual
        off = g > 1 ? mean(G0[i, j] for i in 1:g, j in 1:g if i != j) : G0[1, 1]
        va = max(off, 1e-4)
        return (G = fill(va, 1, 1), R = s2e + max(mean(diag(G0)) - va, 0.0))
    elseif spec.model == "rr"
        # least-squares coefficient covariance: Φ Σ Φ' ≈ G0, made positive definite
        Φ = GEM.legendre(env_covariate(ds, spec), spec.order)
        Φp = pinv(Φ)
        Σ = Symmetric(Φp * G0 * Φp')
        λ, V = eigen(Σ)
        Σ = V * Diagonal(max.(λ, 1e-6 * maximum(λ))) * V'
        return (G = Matrix(Symmetric(Σ)), R = s2e)
    end
    error("no true variances for model $(spec.model)")
end

"""
    env_covariance(Σ, Φ)

Genetic covariance between environments implied by a random regression with
coefficient covariance `Σ` and basis `Φ` (environments × coefficients).
"""
env_covariance(Σ::AbstractMatrix, Φ::AbstractMatrix) = Φ * Σ * Φ'
