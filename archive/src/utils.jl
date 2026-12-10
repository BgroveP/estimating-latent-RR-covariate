"""
    cov2cor(K)

Convert a covariance matrix to a correlation matrix.
"""
function cov2cor(K::AbstractMatrix)
    P = copy(K)
    for i in axes(K, 1), j in axes(K, 1)
        if i <= j
            P[i, j] = P[j, i] = K[j, i] / sqrt(K[i, i] * K[j, j])
        end
    end
    return P
end

"""
    normalize_covariate(x)

Normalize a covariate vector to the range [-1, 1]:
1. Center by subtracting the mean
2. Scale to span [-1, 1]
3. Shift so minimum is -1
"""
function normalize_covariate(x::AbstractVector)
    x = copy(x)
    x .-= mean(x)
    rng = maximum(x) - minimum(x)
    if rng > 0
        x = 2 * x / rng
    end
    x = x .- minimum(x) .- 1
    return x
end

"""
    polynomial_design(x, order)

Build a polynomial design matrix from covariate vector x with given order.
Column 1 is the intercept (all ones), column 2 is x, column 3 is x^2, etc.
"""
function polynomial_design(x::AbstractVector, order::Int)
    X = zeros(length(x), order)
    for i in 1:order
        X[:, i] = x .^ (i - 1)
    end
    return X
end

"""
    expand_covariate(x_per_group, nsamples)

Expand per-group covariate values to per-observation by repeating
each group's value nsamples times.
"""
function expand_covariate(x_per_group::AbstractVector, nsamples::Int)
    return repeat(x_per_group, inner = nsamples)
end

"""
    safe_inv(M)

Compute the inverse of a matrix, returning the identity if singular.
Checks for NaN, Inf, non-positive diagonal, and non-positive determinant.
"""
function safe_inv(M::AbstractMatrix)
    issingular = any(isinf.(M)) || any(isnan.(M)) ||
                 any(diag(M) .<= 0.0) || (det(M) <= 0.0)
    return issingular ? Matrix{eltype(M)}(I, size(M)) : inv(M)
end

"""
    check_singular(M)

Check if a matrix is singular (NaN, Inf, non-positive diagonal, or non-positive determinant).
"""
function check_singular(M::AbstractMatrix)
    return any(isinf.(M)) || any(isnan.(M)) ||
           any(diag(M) .<= 0.0) || (det(M) <= 0.0)
end
