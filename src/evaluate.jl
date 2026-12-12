# Accuracy of the predictions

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
