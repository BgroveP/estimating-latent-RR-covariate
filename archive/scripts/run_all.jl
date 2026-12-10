# run_all.jl
# Run the full pipeline: simulate -> estimate with multiple methods -> compare.
#
# Usage:
#   julia --project=. scripts/run_all.jl
#   julia --project=. scripts/run_all.jl --ngroups=20 --nsamples=100 --h2=0.25 --niterations=30
#   julia --project=. scripts/run_all.jl --skip-ols=true --skip-mds=true

println("=" ^ 60)
println("Random Regression Covariate Estimation Pipeline")
println("=" ^ 60)

function parse_args()
    defaults = Dict{String,Any}(
        "ngroups" => 20,
        "order" => 4,
        "nsamples" => 100,
        "h2" => 0.25,
        "seed" => 123,
        "niterations" => 30,
        "skip-simulate" => false,
        "skip-ols" => false,
        "skip-grid" => false,
        "skip-umap" => false,
        "skip-pca" => true,
        "skip-mds" => true
    )
    for arg in ARGS
        if occursin("=", arg)
            key, val = split(arg, "="; limit=2)
            key = replace(key, "--" => "")
            if haskey(defaults, key)
                if defaults[key] isa Bool
                    defaults[key] = val == "true"
                else
                    defaults[key] = parse(typeof(defaults[key]), val)
                end
            end
        end
    end
    return defaults
end

args = parse_args()
project_dir = abspath(joinpath(@__DIR__, ".."))

# Step 1: Simulate
if !args["skip-simulate"]
    println("\n--- Step 1: Simulate data ---")
    run(`julia --project=$project_dir $(joinpath(@__DIR__, "01_simulate.jl"))
         --ngroups=$(args["ngroups"])
         --order=$(args["order"])
         --nsamples=$(args["nsamples"])
         --h2=$(args["h2"])
         --seed=$(args["seed"])`)
end

# Step 2: OLS baseline
if !args["skip-ols"]
    println("\n--- Step 2: OLS baseline ---")
    run(`julia --project=$project_dir $(joinpath(@__DIR__, "04_ols_baseline.jl"))
         --ngroups=$(min(args["ngroups"], 8))
         --nsamples=$(args["nsamples"])
         --seed=$(args["seed"])`)
end

# Step 3: REML grid search
if !args["skip-grid"]
    println("\n--- Step 3: REML grid search ---")
    run(`julia --project=$project_dir $(joinpath(@__DIR__, "02_estimate_reml_grid.jl"))
         --niterations=$(args["niterations"])
         --order=$(args["order"])
         --seed=$(args["seed"])`)
end

# Step 4: UMAP-based estimation
if !args["skip-umap"]
    println("\n--- Step 4: UMAP-based estimation ---")
    run(`julia --project=$project_dir $(joinpath(@__DIR__, "03_estimate_reml_umap.jl"))
         --niterations=$(args["niterations"])
         --order=$(args["order"])
         --seed=$(args["seed"])
         --method=umap`)
end

# Step 5: PCA-based estimation
if !args["skip-pca"]
    println("\n--- Step 5: PCA-based estimation ---")
    run(`julia --project=$project_dir $(joinpath(@__DIR__, "03_estimate_reml_umap.jl"))
         --niterations=$(args["niterations"])
         --order=$(args["order"])
         --seed=$(args["seed"])
         --method=pca`)
end

# Step 6: MDS-based estimation
if !args["skip-mds"]
    println("\n--- Step 6: MDS-based estimation ---")
    run(`julia --project=$project_dir $(joinpath(@__DIR__, "03_estimate_reml_umap.jl"))
         --niterations=$(args["niterations"])
         --order=$(args["order"])
         --seed=$(args["seed"])
         --method=mds`)
end

println("\n" * "=" ^ 60)
println("Pipeline complete.")
println("Results in: $(joinpath(project_dir, "data", "output"))")
println("Plots in:   $(joinpath(project_dir, "plots"))")
println("=" ^ 60)
