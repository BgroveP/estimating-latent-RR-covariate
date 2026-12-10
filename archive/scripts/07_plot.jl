#!/usr/bin/env julia
#
# Raincloud plots of the accuracy of predicted genetic values from
# 07_compare_xlocs_pca.jl, for both accuracy measures:
#   acc_global : correlation over all groups × individuals
#   acc_within : correlation within each group, averaged over groups
#
# Usage: julia --project=. scripts/07_plot.jl

using AlgebraOfGraphics
using CSV
using DataFrames
using CairoMakie

results = CSV.read("data/results/compare_xlocs_pca.csv", DataFrame)
mkpath("plots")

metrics = [
    (col = :acc_global, label = "Global accuracy",              tag = "global"),
    (col = :acc_within, label = "Mean within-group accuracy",   tag = "within"),
]

"""
    drop_single(df, cols, y)

Drop the rows of plotted groups (one per combination of `cols`) that have only
one non-missing, non-NaN observation of `y`; a raincloud needs more than one.
"""
function drop_single(df::DataFrame, cols, y::Symbol)
    ok = filter(y => v -> !ismissing(v) && !isnan(v), df)
    kept = filter(:n => >(1), transform(groupby(ok, cols), nrow => :n))
    ndrop = nrow(df) - nrow(kept)
    ndrop > 0 && println("$y by $(join(cols, ", ")): dropped $ndrop row(s) ",
                         "(missing/NaN or groups with a single observation)")
    return select(kept, Not(:n))
end

for m in metrics
    # Split by r (columns), g (rows) and o
    d = drop_single(results, [:method, :r, :g, :o], m.col)
    plt = data(d) *
          mapping(:method, m.col => m.label, color = :method, col = :r, row = :g) *
          visual(RainClouds) |> draw
    save("plots/full_split_rainclouds_$(m.tag).png", plt)

    # Pooled over r; split by o (columns) and g (rows)
    d = drop_single(results, [:method, :o, :g], m.col)
    plt = data(d) *
          mapping(:method, m.col => m.label, color = :method, col = :o, row = :g) *
          visual(RainClouds) |> draw
    save("plots/no_r_split_rainclouds_$(m.tag).png", plt)
end
