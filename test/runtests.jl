# Checks that GEM and DMU fit the same models: small data sets are simulated
# with AlphaSimR, every model is fitted by both programs, and the predictions
# and (co)variances are compared.
#
#   julia --project=. -e 'using Pkg; Pkg.test()'
#
# Skipped when Rscript or DMU is missing. GEMBENCH_DMU_PATH_PREPEND adds folders
# (separated by the PATH separator) to PATH for DMU, e.g. for a runtime library.

using GEMBench
using JSON
using Test

const ROOT = dirname(@__DIR__)
const SIM = joinpath(ROOT, "workflow", "scripts", "simulate.R")

const BASE = Dict(
    "n_founders" => 100, "n_chr" => 5, "seg_sites" => 500, "n_snp_per_chr" => 200,
    "n_qtl_per_chr" => 50, "n_gen" => 3, "n_per_gen" => 200, "n_gen_pheno" => 2, "n_gen_geno" => 3,
    "n_env" => 1, "order_true" => 2, "coef_decay" => 0.5, "nugget" => 0.05, "records_per_ind" => 1,
    "h2" => 0.3, "n_herds" => 5, "var_herd" => 0.2, "sex_effect" => 0.5, "var_env_mean" => 1.0,
    "n_envcov_informative" => 5, "n_envcov_noise" => 5, "n_envcov_factors" => 3,
    "envcov_unique" => 0.5, "envcov_log_sd" => 1.0, "envcov_noise_sd" => 0.3)

function simulate(dir, overrides; seed = 1)
    p = merge(BASE, overrides)
    run(pipeline(`Rscript $SIM --params $(JSON.json(p)) --seed $seed --out $dir`; stdout = devnull))
    return load_dataset(dir)
end

dmu_prepend() = filter(!isempty, split(get(ENV, "GEMBENCH_DMU_PATH_PREPEND", ""), Sys.iswindows() ? ';' : ':'))

function have_dmu()
    Sys.which("dmu1") !== nothing && return true
    return any(isfile(joinpath(d, Sys.iswindows() ? "dmu1.exe" : "dmu1")) for d in dmu_prepend())
end

@testset "GEMBench" begin
    @testset "covariates" begin
        @test GEMBench.scale_covariate([2.0, 4.0, 3.0]) ≈ [-1.0, 1.0, 0.0]
        Φ = GEMBench.GEM.legendre([0.3], 2)
        @test Φ[1, 1] ≈ GEMBench.PHI0
    end

    if Sys.which("Rscript") === nothing || !have_dmu()
        @warn "Rscript or DMU not found: GEM vs DMU tests skipped"
        return
    end
    dmu = (; path_prepend = String.(dmu_prepend()), threads = 1)

    mktempdir() do tmp
        single = simulate(joinpath(tmp, "single"), Dict("n_env" => 1, "records_per_ind" => 1))
        multi = simulate(joinpath(tmp, "multi"), Dict("n_env" => 6, "records_per_ind" => 3); seed = 2)

        # (data, model, mode, relationship used for prediction); reml always
        # estimates with A; reml + G then predicts with G
        cases = [(single, "am", "blup", "A"), (single, "am", "reml", "A"), (single, "am", "pcg", "A"),
                 (single, "gblup", "blup", "G"), (single, "gblup", "reml", "G"),
                 (multi, "rr", "blup", "A"), (multi, "rr", "reml", "A"), (multi, "rr", "reml", "G"),
                 (multi, "rr", "pcg", "A"),
                 (multi, "across", "blup", "A"), (multi, "across", "reml", "A"),
                 (multi, "mt", "blup", "A"), (multi, "mt", "pcg", "A")]
        for (ds, model, mode, rel) in cases
            @testset "$model $mode $rel" begin
                spec(sw) = MethodSpec(name = sw, software = sw, model = model, mode = mode,
                                      relationship = rel, warmup = false)
                a = fit_method(ds, spec("gem"); rethrow_errors = true)
                b = fit_method(ds, spec("dmu"); dmu, rethrow_errors = true)
                c = compare_fits(a, b)
                if mode in ("blup", "pcg")
                    @test c.cor_pred > 0.99999
                    @test c.maxabs_pred < 1e-3
                else
                    @test c.cor_pred > 0.999
                    @test c.reldiff_envcov < 1e-2
                    @test c.reldiff_sigma2e < 1e-2
                end
                if mode == "pcg"   # PCG vs the direct solver
                    d = fit_method(ds, MethodSpec(name = "direct", software = "gem", model = model,
                                                  mode = "blup", relationship = rel, warmup = false);
                                   rethrow_errors = true)
                    @test compare_fits(a, d).maxabs_pred < 1e-4
                end
                ev = evaluate(ds, a)
                @test all(isfinite, ev.acc_global)
            end
        end
    end
end
