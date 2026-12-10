# Simulation of the data sets with AlphaSimR


rule simulate:
    output:
        "data/{study}/{scenario}/rep{rep}/params.json",
    params:
        sim=lambda w: json.dumps(SCENARIOS[w.study][w.scenario]),
        seed=lambda w: config["seed_base"] + int(w.rep),
        outdir=lambda w, output: os.path.dirname(output[0]),
        rscript=config["rscript"],
    log:
        "logs/simulate/{study}/{scenario}/rep{rep}.log",
    benchmark:
        "results/benchmarks/{study}/{scenario}/rep{rep}/simulate.tsv"
    conda:
        "../envs/r.yaml"
    resources:
        mem_mb=lambda w: study_resources(w.study, "sim_mem_mb", 8000),
        runtime=lambda w: study_resources(w.study, "sim_runtime", 60),
    shell:
        "{params.rscript} workflow/scripts/simulate.R --params '{params.sim}' "
        "--seed {params.seed} --out {params.outdir} > {log} 2>&1"
