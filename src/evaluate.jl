# Accuracy of predictions, and agreement between two fits

_cor(a, b) = length(a) > 2 && std(a) > 0 && std(b) > 0 ? cor(a, b) : NaN

"""
    evaluate(ds, fit) -> DataFrame

Accuracy of the predicted genetic values against the true ones, for three sets
of animal × environment cells:

- `validation`: the last generation (no records), every environment
- `unobserved`: animals with records, in the environments where they have no
  record (only with several environments)
- `observed`: animals with records, in the environments where they have one

Columns: `set`, `ncells`, `acc_global` (correlation over all cells of the set),
`acc_within` (correlation within each environment, averaged over
environments), `slope` (regression of true on predicted values; 1 = no
over/under-dispersion), `rmse`.
"""
function evaluate(ds::Dataset, fit::FitResult)
    out = DataFrame(set = String[], ncells = Int[], acc_global = Float64[], acc_within = Float64[],
                    slope = Float64[], rmse = Float64[])
    failed(fit) && return out
    d = innerjoin(ds.truth, fit.pred; on = [:id, :env])
    ind = ds.individuals
    valid = Set(ind.id[ind.validation])
    pheno = Set(ind.id[ind.phenotyped])
    observed = Set(zip(ds.records.id, ds.records.env))
    g = nenv(ds)
    cellset = map(zip(d.id, d.env)) do (i, e)
        i in valid ? "validation" : !(i in pheno) ? "" : (i, e) in observed ? "observed" : "unobserved"
    end
    for s in ("validation", "unobserved", "observed")
        sub = d[cellset .== s, :]
        nrow(sub) == 0 && continue
        within = [_cor(sub.tbv[sub.env .== e], sub.pred[sub.env .== e]) for e in 1:g]
        within = filter(!isnan, within)
        vp = var(sub.pred)
        push!(out, (s, nrow(sub), _cor(sub.tbv, sub.pred),
                    isempty(within) ? NaN : mean(within),
                    vp > 0 ? cov(sub.tbv, sub.pred) / vp : NaN,
                    sqrt(mean(abs2, sub.tbv .- sub.pred))))
    end
    return out
end

"""
    compare_fits(a, b) -> NamedTuple

Agreement between two fits of the same model (e.g. GEM and DMU): correlation
and largest absolute difference of the predictions, relative difference of the
implied genetic covariance between environments (Frobenius norm) and of the
residual variance, and the difference in log-likelihood.
"""
function compare_fits(a::FitResult, b::FitResult)
    nanres = (cor_pred = NaN, maxabs_pred = NaN, reldiff_envcov = NaN, reldiff_sigma2e = NaN,
              diff_logL = NaN, ncells = 0)
    (failed(a) || failed(b)) && return nanres
    d = innerjoin(rename(a.pred, :pred => :pa), rename(b.pred, :pred => :pb); on = [:id, :env])
    nrow(d) == 0 && return nanres
    Ga, Gb = a.info["env_cov"], b.info["env_cov"]
    rel(x, y) = norm(x - y) / max(norm(x), norm(y), eps())
    la, lb = get(a.info, "logL", NaN), get(b.info, "logL", NaN)
    return (cor_pred = _cor(d.pa, d.pb), maxabs_pred = maximum(abs.(d.pa .- d.pb)),
            reldiff_envcov = size(Ga) == size(Gb) ? rel(Ga, Gb) : NaN,
            reldiff_sigma2e = rel([a.info["sigma2_e"]], [b.info["sigma2_e"]]),
            diff_logL = something(la, NaN) - something(lb, NaN), ncells = nrow(d))
end
