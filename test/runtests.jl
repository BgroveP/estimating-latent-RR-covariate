using RandomRegressionCovariates
using Test
using LinearAlgebra
using Statistics
using Random
using DataFrames

@testset "RandomRegressionCovariates" begin

    @testset "Utilities" begin
        # cov2cor
        K = [4.0 2.0; 2.0 9.0]
        R = cov2cor(K)
        @test R[1,1] ≈ 1.0
        @test R[2,2] ≈ 1.0
        @test R[1,2] ≈ R[2,1] ≈ 2.0 / sqrt(4.0 * 9.0)

        # normalize_covariate
        x = [3.0, 1.0, 2.0, 5.0]
        xn = normalize_covariate(x)
        @test minimum(xn) ≈ -1.0
        @test maximum(xn) ≈ 1.0

        # polynomial_design
        xd = [0.0, 1.0, 2.0]
        X = polynomial_design(xd, 3)
        @test X[:, 1] == [1.0, 1.0, 1.0]
        @test X[:, 2] == [0.0, 1.0, 2.0]
        @test X[:, 3] == [0.0, 1.0, 4.0]

        # expand_covariate
        xe = expand_covariate([0.5, -0.5], 3)
        @test length(xe) == 6
        @test xe[1:3] == [0.5, 0.5, 0.5]
        @test xe[4:6] == [-0.5, -0.5, -0.5]

        # safe_inv
        M = [1.0 0.0; 0.0 1.0]
        @test safe_inv(M) ≈ I
        M_bad = [0.0 0.0; 0.0 0.0]
        @test safe_inv(M_bad) ≈ I

        # check_singular
        @test !check_singular(M)
        @test check_singular(M_bad)
    end

    @testset "Simulation" begin
        rng = MersenneTwister(42)

        # simulate_genetic_covariance
        corP, covP = simulate_genetic_covariance(4; rng=rng)
        @test size(corP) == (4, 4)
        @test size(covP) == (4, 4)
        @test all(diag(corP) .≈ 1.0)
        @test issymmetric(covP)

        # simulate_covariates
        xlocs = simulate_covariates(10; rng=rng)
        @test length(xlocs) == 10
        @test xlocs[1] == -1.0
        @test xlocs[end] == 1.0
        @test all(-1.0 .<= xlocs .<= 1.0)

        # simulate_phenotypes
        sim = simulate_phenotypes(ngroups=5, order=4, nsamples=20, h2=0.3; rng=rng)
        @test nrow(sim.phenotypes) == 100
        @test length(sim.xlocs) == 5
        @test size(sim.u) == (4, 20)
        @test sim.ngroups == 5
        @test sim.nsamples == 20
        @test sim.order == 4
        @test sim.h2 == 0.3
        @test all(in.(unique(sim.phenotypes.group), Ref(1:5)))
    end

    @testset "Simulation roundtrip" begin
        rng = MersenneTwister(99)
        sim = simulate_phenotypes(ngroups=5, order=3, nsamples=10, h2=0.25; rng=rng)

        tmpdir = mktempdir()
        write_simulation(sim; data_dir=tmpdir)
        @test isfile(joinpath(tmpdir, "phenotypes.csv"))
        @test isfile(joinpath(tmpdir, "correlations.csv"))
        @test isfile(joinpath(tmpdir, "xlocs.csv"))
        @test isfile(joinpath(tmpdir, "u.csv"))

        data = read_simulation(tmpdir)
        @test nrow(data.phenotypes) == nrow(sim.phenotypes)
        @test length(data.truex) == length(sim.xlocs)
        @test size(data.trueu) == reverse(size(sim.u))
        @test data.corP ≈ sim.corP
    end

    @testset "Model utilities (no R required)" begin
        rng = MersenneTwister(7)
        sim = simulate_phenotypes(ngroups=5, order=4, nsamples=20, h2=0.25; rng=rng)

        # prepare_design
        X, phen_prepared = prepare_design(sim.phenotypes, sim.xlocs, 4)
        @test size(X, 2) == 4
        @test size(X, 1) == nrow(sim.phenotypes)
        @test X[1, 1] ≈ 1.0  # intercept
        @test X[1, 2] ≈ sim.xlocs[1]  # first covariate for first obs

        # predict_breeding_values
        a = predict_breeding_values(X, sim.u)
        @test length(a) == nrow(sim.phenotypes)

        # compute_accuracy
        @test compute_accuracy(a, a) ≈ 1.0

        # compute_covariate_accuracy
        @test compute_covariate_accuracy(sim.xlocs, sim.xlocs) ≈ 1.0
        @test compute_covariate_accuracy(sim.xlocs, -sim.xlocs) ≈ 1.0  # abs correlation
    end

    @testset "Covariate estimation (no R required)" begin
        rng = MersenneTwister(123)
        sim = simulate_phenotypes(ngroups=8, order=4, nsamples=30, h2=0.25; rng=rng)

        # Create a phenotype DataFrame with breeding values for covariate estimation
        Xtrue, _ = prepare_design(sim.phenotypes, sim.xlocs, 4)
        atrue = predict_breeding_values(Xtrue, sim.u)
        phen_a = copy(sim.phenotypes)
        phen_a.a = atrue

        # estimate_covariate_random
        x_rand = estimate_covariate_random(8; rng=rng)
        @test length(x_rand) == 8
        @test all(-1.0 .<= x_rand .<= 1.0)

        # estimate_covariate_pca
        x_pca = estimate_covariate_pca(phen_a, :a, 8)
        @test length(x_pca) == 8
        @test minimum(x_pca) ≈ -1.0
        @test maximum(x_pca) ≈ 1.0

        # estimate_covariate_randsample
        x_rs = estimate_covariate_randsample(phen_a, :a, 4, 8; n_inner=100, rng=rng)
        @test length(x_rs) == 8
        @test minimum(x_rs) ≈ -1.0
        @test maximum(x_rs) ≈ 1.0

        # estimate_covariate_aos
        x_aos = estimate_covariate_aos(phen_a, :a, 4, 8; rng=rng)
        @test length(x_aos) == 8

        # Correlation with true covariates should be positive for good methods
        @test abs(cor(sim.xlocs, x_pca)) > 0.3
    end

    @testset "NLopt objectives" begin
        rng = MersenneTwister(55)
        sim = simulate_phenotypes(ngroups=6, order=3, nsamples=20, h2=0.25; rng=rng)

        # Compute K and r from the true breeding values
        Xtrue, _ = prepare_design(sim.phenotypes, sim.xlocs, 3)
        atrue = predict_breeding_values(Xtrue, sim.u)
        phen_a = copy(sim.phenotypes)
        phen_a.a = atrue

        Z = Array(unstack(phen_a[:, [:individual, :group, :a]], :group, :a)[:, 2:end])
        K = cov(Z)
        r = combine(groupby(sim.phenotypes, :group), :y => mean => :y).y

        x_test = copy(sim.xlocs)

        # Test that objectives return finite values for valid input
        @test isfinite(nlopt_objective_covmatch(x_test, K, 3))
        @test isfinite(nlopt_objective_llik(x_test, K, r, 3))
        @test isfinite(nlopt_objective_projection(x_test, K, r, 3))
        @test isfinite(nlopt_objective_residual_adj(x_test, K, r, 3))

        # Test with scale parameters
        x_scales = vcat(x_test, [1.0, 1.0])
        @test isfinite(nlopt_objective_llik_scales(x_scales, K, r, 3))

        # Test that singular inputs return Inf
        x_bad = fill(0.0, 6)
        @test nlopt_objective_covmatch(x_bad, K, 3) == Inf
    end

    @testset "Unflip and average" begin
        # Create a simple iteration matrix
        avgx = rand(5, 10)
        # Flip some columns
        avgx[:, 6:end] .*= -1

        x_avg = average_covariate(avgx, 10; last_n=5)
        @test length(x_avg) == 5
        @test minimum(x_avg) ≈ -1.0
        @test maximum(x_avg) ≈ 1.0
    end

    @testset "Joint REML: PhenotypeMatrix" begin
        rng = MersenneTwister(42)
        sim = simulate_phenotypes(ngroups=5, order=3, nsamples=10, h2=0.3; rng=rng)

        pm = build_phenotype_matrix(sim.phenotypes, :y)
        @test pm.ngroups == 5
        @test pm.nsamples == 10
        @test size(pm.Y) == (5, 10)
        @test size(pm.YtY) == (5, 5)
        @test length(pm.s) == 5
        # Group sums should match
        for (j, g) in enumerate(pm.group_labels)
            @test pm.s[j] ≈ sum(sim.phenotypes.y[sim.phenotypes.group .== g])
        end
    end

    @testset "Joint REML: parameter packing" begin
        ngroups, o = 5, 3
        x = normalize_covariate(rand(ngroups))
        L = [1.0 0.0 0.0; 0.5 1.5 0.0; -0.3 0.2 2.0]
        G = L * L'
        log_s2e = log(0.5)

        params = pack_params(x, L, log_s2e, ngroups, o)
        @test length(params) == n_params(ngroups, o)

        x2, L2, log_s2e2 = unpack_params(params, ngroups, o)
        @test x2 ≈ x atol=1e-10
        @test L2 ≈ L atol=1e-10
        @test log_s2e2 ≈ log_s2e atol=1e-10
    end

    @testset "Joint REML: nll is finite and positive" begin
        rng = MersenneTwister(42)
        sim = simulate_phenotypes(ngroups=5, order=3, nsamples=20, h2=0.3; rng=rng)
        pm = build_phenotype_matrix(sim.phenotypes, :y)
        o = 3
        ngroups = pm.ngroups

        # Use true x and reasonable variance components
        x0 = normalize_covariate(sim.xlocs)
        G0 = sim.covP[1:o, 1:o]
        # Use a larger residual variance to ensure V is PD
        sigma2_e0 = var(sim.phenotypes.y)
        L0 = cholesky(Symmetric(G0)).L

        params0 = pack_params(x0, L0, log(sigma2_e0), ngroups, o)
        nll = reml_nll(params0, pm, o)
        @test isfinite(nll)
        @test nll > 0

        # nll with extreme parameters should be Inf (non-PD V)
        params_bad = copy(params0)
        params_bad[end] = -50.0  # extremely small sigma2_e → V may not be PD
        nll_bad = reml_nll(params_bad, pm, o)
        @test nll_bad == Inf || nll_bad > nll
    end

    @testset "Joint REML: predict_blup" begin
        rng = MersenneTwister(42)
        sim = simulate_phenotypes(ngroups=5, order=3, nsamples=20, h2=0.3; rng=rng)
        pm = build_phenotype_matrix(sim.phenotypes, :y)
        o = 3
        ngroups = pm.ngroups

        x0 = normalize_covariate(sim.xlocs)
        G0 = sim.covP[1:o, 1:o]
        sigma2_e0 = var(sim.phenotypes.y)
        L0 = cholesky(Symmetric(G0)).L
        params0 = pack_params(x0, L0, log(sigma2_e0), ngroups, o)

        pred = predict_blup(params0, pm, o)
        @test size(pred.u) == (o, pm.nsamples)
        @test size(pred.a) == (ngroups, pm.nsamples)
        @test length(pred.beta) == ngroups
        @test size(pred.residuals) == (ngroups, pm.nsamples)
        @test pred.x ≈ x0 atol=1e-10

        # beta should be group means
        @test pred.beta ≈ pm.s ./ pm.nsamples
    end

    @testset "Joint REML: fit_reml_joint (small, fast)" begin
        rng = MersenneTwister(42)
        sim = simulate_phenotypes(ngroups=5, order=3, nsamples=20, h2=0.3; rng=rng)

        # Use true x as starting point for speed
        result = fit_reml_joint(
            sim.phenotypes, :y, 3;
            x0 = sim.xlocs,
            n_alternations = 3,
            n_starts = 1,
            inner_maxtime = 5.0,
            outer_maxtime = 5.0,
            x_global = false,
            verbose = false
        )

        @test isfinite(result.nll)
        @test length(result.x) == 5
        @test minimum(result.x) ≈ -1.0 atol=1e-6
        @test maximum(result.x) ≈ 1.0 atol=1e-6
        @test size(result.u) == (3, 20)
        @test size(result.a) == (5, 20)
        @test size(result.G) == (3, 3)
        @test result.sigma2_e > 0
        @test 0 < result.h2 < 1

        # Covariate should be reasonably correlated with truth
        # (starting from truth, should stay close)
        cov_acc = compute_covariate_accuracy(sim.xlocs, result.x)
        @test cov_acc > 0.5
    end

    @testset "Joint REML: logllopt wrapper" begin
        rng = MersenneTwister(42)
        sim = simulate_phenotypes(ngroups=4, order=2, nsamples=15, h2=0.3; rng=rng)

        result = logllopt(sim.phenotypes, :y, 2;
                         x0 = sim.xlocs,
                         n_alternations = 3,
                         n_starts = 1,
                         inner_maxtime = 5.0,
                         outer_maxtime = 5.0,
                         x_global = false,
                         verbose = false)

        @test isfinite(result.nll)
        @test length(result.x) == 4
        @test result.sigma2_e > 0
    end

end
