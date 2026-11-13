using DataFrames
using LinearAlgebra
using Random
using Statistics

"""
    estimate_covariate_pca(phen, a_col, ngroups)

Estimate per-group covariates using PCA on the matrix of predicted breeding values.
Returns a normalized covariate vector of length ngroups.
"""
function estimate_covariate_pca(phen::DataFrame, a_col::Symbol, ngroups::Int)
    Z = Float64.(Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end]))
    for c in axes(Z, 2)
        Z[:, c] = Z[:, c] .- mean(Z[:, c])
        Z[:, c] = Z[:, c] * std(Z[:, c])
    end
    M = fit(PCA, Z'; maxoutdim=1)
    x = vec(M.proj)
    return normalize_covariate(x)
end

"""
    estimate_covariate_mds(phen, a_col, ngroups)

Estimate per-group covariates using MDS on the covariance of predicted breeding values.
Returns a normalized covariate vector of length ngroups.
"""
function estimate_covariate_mds(phen::DataFrame, a_col::Symbol, ngroups::Int)
    Z = cov(Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end]))
    Z = Float64.(Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end]))
    for c in axes(Z, 2)
        Z[:, c] = Z[:, c] .- mean(Z[:, c])
        Z[:, c] = Z[:, c] * std(Z[:, c])
    end
    M = fit(MDS, Z; maxoutdim=1, distances=false)
    x = vec(predict(M))
    return normalize_covariate(x)
end

"""
    estimate_covariate_umap(phen, a_col, ngroups; n_neighbors, n_iterations)

Estimate per-group covariates using UMAP on the covariance of predicted breeding values.
Averages over multiple UMAP runs with sign alignment to handle flipping.
Returns a normalized covariate vector of length ngroups.
"""
function estimate_covariate_umap(phen::DataFrame, a_col::Symbol, ngroups::Int;
                                  n_neighbors::Int=min(ngroups - 1, 15),
                                  n_iterations::Int=10)
    Z = cov(Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end]))
    Z = Float64.(Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end]))
    for c in axes(Z, 2)
        Z[:, c] = Z[:, c] .- mean(Z[:, c])
        Z[:, c] = Z[:, c] * std(Z[:, c])
    end

    x = nothing
    for j in 1:n_iterations
        K = UMAP.fit(Z, 1, n_neighbors=n_neighbors, min_dist=0.0001)
        emb = vec(hcat(K.embedding...)')
        if j == 1
            x = emb
        else
            if cor(x, emb) >= 0.0
                x += emb
            else
                x += -1.0 .* emb
            end
        end
    end
    return normalize_covariate(x ./ n_iterations)
end

"""
    estimate_covariate_random(ngroups; rng)

Generate random initial covariate locations in [-1, 1].
"""
function estimate_covariate_random(ngroups::Int; rng=Random.default_rng())
    return 2 * (rand(rng, ngroups) .- 0.5)
end

"""
    estimate_covariate_gridsearch(phen, u, res, mu, order, ngroups, nsamples;
                                   grid_range, grid_step)

Estimate covariates by grid search over the log-likelihood.
Searches over a grid of possible covariate values for each group.
"""
function estimate_covariate_gridsearch(phen::DataFrame, u::AbstractMatrix,
                                       res::Real, mu::AbstractVector,
                                       order::Int, ngroups::Int, nsamples::Int;
                                       grid_range=-1.0:0.2:1.0)
    loopranges = repeat([collect(grid_range)], ngroups)
    maxll = -Inf
    x_best = zeros(ngroups)

    U = zeros(order, ngroups)
    for i in 1:ngroups, j in 1:order
        U[j, i] = sum(u[j, :])
    end

    phengroup = combine(groupby(phen, :group), :y => sum => :y)
    V = nsamples * (I * res)
    iV = inv(V)

    X = zeros(ngroups, order)
    for indices in Iterators.product(loopranges...)
        if length(unique(indices)) == ngroups
            X[:, 2] = collect(indices)
            for i in 2:order
                X[:, i] = X[:, 2] .^ (i - 1)
            end

            r = phengroup.y - diag(X * U) - nsamples .* mu
            thisll = -1/2 * r' * iV * r

            if thisll > maxll
                maxll = thisll
                x_best = X[:, 2]
            end
        end
    end
    return x_best
end

"""
    unflip_covariates(avgx, niterations)

Align covariate estimates across iterations to handle sign flipping.
Uses UMAP on the iteration matrix to determine which iterations to flip.
Returns the unfipped matrix.
"""
function unflip_covariates(avgx::AbstractMatrix, niterations::Int)
    Z = avgx
    K = UMAP.fit(Z, 1, n_neighbors=min(niterations - 1, 15))
    x = vec(hcat(K.embedding...)')
    x .-= mean(x)
    x = 2 * x / (maximum(x) - minimum(x))
    x = x .- minimum(x) .- 1

    avgx_unflipped = copy(avgx)
    for i in Int(round(2 * niterations / 3, digits=0)):niterations
        if x[i] >= 0
            avgx_unflipped[:, i] = -1 .* avgx_unflipped[:, i]
        end
    end
    return avgx_unflipped
end

"""
    average_covariate(avgx, niterations; last_n=5)

Compute the average covariate across the last n iterations after unfipping.
"""
function average_covariate(avgx::AbstractMatrix, niterations::Int; last_n::Int=5)
    avgx_unflipped = unflip_covariates(avgx, niterations)
    x = mean.(eachrow(avgx_unflipped[:, (end-last_n+1):end]))
    return normalize_covariate(x)
end

"""
    estimate_covariate_randsample(phen, a_col, norder, ngroups;
                                   n_inner=3000, rng)

Estimate covariates by random sampling: draw random covariate vectors,
compute the implied genetic correlation matrix, and keep the one with
the highest determinant (maximum volume / positive definiteness).

# Arguments
- `phen`: DataFrame with individual, group, and the breeding value column
- `a_col`: Symbol naming the column with predicted breeding values
- `norder`: polynomial order
- `ngroups`: number of groups
- `n_inner`: number of random samples to try
- `rng`: random number generator
"""
function estimate_covariate_randsample(phen::DataFrame, a_col::Symbol, norder::Int,
                                        ngroups::Int; n_inner::Int=3000,
                                        rng=Random.default_rng())
    KL = Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end])
    K = cor(KL)

    # Compute determinant for current (placeholder) to initialize
    tmpX = zeros(ngroups, norder)
    tmpX[:, 2] = collect(range(-1.0, 1.0, length=ngroups))
    for i in 1:norder
        tmpX[:, i] = tmpX[:, 2] .^ (i - 1)
    end
    Σ_hat = inv(tmpX' * tmpX) * tmpX' * K * tmpX * inv(tmpX' * tmpX)
    maxdet = det(cov2cor(Σ_hat))
    x_best = copy(tmpX[:, 2])

    for _ in 1:n_inner
        tx = rand(rng, ngroups)
        tx .-= minimum(tx)
        rng_val = maximum(tx) - minimum(tx)
        if rng_val > 0
            tx = 2 .* tx ./ rng_val
        end
        tx = tx .- 1

        tmpX[:, 2] = tx
        for i in 1:norder
            tmpX[:, i] = tmpX[:, 2] .^ (i - 1)
        end
        Xhat = tmpX' * tmpX
        if check_singular(Xhat)
            continue
        end
        Σ_hat = inv(Xhat) * tmpX' * K * tmpX * inv(Xhat)
        if check_singular(Σ_hat)
            continue
        end
        d = det(cov2cor(Σ_hat))
        if d > maxdet
            maxdet = d
            x_best = copy(tx)
        end
    end
    return normalize_covariate(x_best)
end

"""
    estimate_covariate_aos(phen, a_col, norder, ngroups; rng)

AOS (Alternating Optimization Strategy) for covariate estimation.
Uses PCA on the predicted breeding value matrix as the covariate estimate.
This is a simplified single-step version of the AOS approach.
"""
function estimate_covariate_aos(phen::DataFrame, a_col::Symbol, norder::Int, ngroups::Int;
                                 rng=Random.default_rng())
    Z = Float64.(Array(unstack(phen[:, [:individual, :group, a_col]], :group, a_col)[:, 2:end]))
    for c in axes(Z, 2)
        Z[:, c] = Z[:, c] .- mean(Z[:, c])
        Z[:, c] = Z[:, c] * std(Z[:, c])
    end
    M = fit(PCA, Z'; maxoutdim=1)
    x = vec(M.proj)
    return normalize_covariate(x)
end
