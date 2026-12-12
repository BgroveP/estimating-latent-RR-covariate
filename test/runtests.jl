# Checks of the covariates and of every model on a small simulated data set.
#
#   julia --project=. -e 'using Pkg; Pkg.test()'
#
# The model fits are skipped when Rscript (with AlphaSimR) is missing.

using LatentRR
using JSON
using Statistics
using Test

const ROOT = dirname(@__DIR__)
const SIM = joinpath(ROOT, "workflow", "scripts", "simulate.R")

const BASE = Dict(
    "n_founders" => 100, "n_chr" => 5, "seg_sites" => 500, "n_snp_per_chr" => 200,
    "n_qtl_per_chr" => 50, "n_gen" => 3, "n_per_gen" => 200, "n_gen_pheno" => 2, "n_gen_geno" => 3,
    "n_env" => 8, "order_true" => 2, "coef_decay" => 0.5, "nugget" => 0.05, "records_per_ind" => 2,
    "h2" => 0.3, "n_herds" => 5, "var_herd" => 0.2, "sex_effect" => 0.5, "var_env_mean" => 1.0,
    "n_envcov_informative" => 5, "n_envcov_noise" => 5, "n_envcov_factors" => 3,
    "envcov_unique" => 0.5, "envcov_log_sd" => 1.0, "envcov_noise_sd" => 0.3)

function simulate(dir; seed = 1)
    run(pipeline(`Rscript $SIM --params $(JSON.json(BASE)) --seed $seed --out $dir`; stdout = devnull))
    return load_dataset(dir)
end

@testset "LatentRR" begin
    @testset "covariates" begin
        @test scale_covariate([2.0, 4.0, 3.0]) ≈ [-1.0, 1.0, 0.0]
        @test_throws ErrorException MethodSpec(Dict("name" => "x", "software" => "dmu", "model" => "rr"))
    end

    if Sys.which("Rscript") === nothing
        @warn "Rscript not found: model fits skipped"
        return
    end

    mktempdir() do tmp
        ds = simulate(joinpath(tmp, "gxe"))
        @testset "PCA covariates" begin
            for std in (false, true)
                x = pca_covariate(ds; standardize = std)
                @test length(x) == 8
                @test extrema(x) == (-1.0, 1.0)
            end
        end

        # (model, mode, covariate, relationship used for prediction)
        cases = [("latent", "reml", "true", "A"), ("latent", "reml", "true", "G"),
                 ("rr", "reml", "pca_cov", "A"), ("rr", "reml", "pca_cor", "A"),
                 ("rr", "reml", "true", "A"), ("rr", "reml", "true", "G"),
                 ("across", "reml", "true", "A"),
                 ("mt", "blup", "true", "A"), ("mt", "pcg", "true", "G")]
        for (model, mode, cov, rel) in cases
            @testset "$model $mode $cov $rel" begin
                spec = MethodSpec(name = "$model", model = model, mode = mode, covariate = cov,
                                  relationship = rel, starts = 1, warmup = false)
                fit = fit_method(ds, spec; rethrow_errors = true)
                @test size(fit.pred, 1) > 0
                ev = evaluate(ds, fit)
                @test all(isfinite, ev.acc_global)
                if model in ("rr", "latent")
                    @test length(fit.info["x"]) == 8
                    r = abs(cor(fit.info["x"], true_covariate(ds)))
                    @test isfinite(r)
                    # a known true covariate is used as given; estimated and
                    # PCA covariates need not match it on this small data set
                    model == "rr" && cov == "true" && @test r > 0.999
                end
            end
        end
    end
end
