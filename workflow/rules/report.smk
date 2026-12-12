# Evaluation, summaries and figures per study


rule summarize:
    input:
        fits=lambda w: fit_outputs(w.study),
        julia=".snakemake/julia_setup.done",
    output:
        metrics="results/summary/{study}/metrics.csv",
        fits="results/summary/{study}/fits.csv",
        agreement="results/summary/{study}/agreement.csv",
    params:
        scenarios=lambda w: json.dumps(SCENARIOS[w.study]),
        methods=lambda w: json.dumps(STUDIES[w.study]["methods"]),
        julia=config["julia"],
    log:
        "logs/summarize/{study}.log",
    resources:
        mem_mb=16000,
        runtime=60,
    shell:
        "{params.julia} --project=. workflow/scripts/summarize.jl --study {wildcards.study} "
        "--scenarios '{params.scenarios}' --methods '{params.methods}' --out results/summary/{wildcards.study} > {log} 2>&1"


rule figures:
    input:
        metrics="results/summary/{study}/metrics.csv",
        fits="results/summary/{study}/fits.csv",
        agreement="results/summary/{study}/agreement.csv",
    output:
        touch("results/figures/{study}/done"),
    params:
        rscript=config["rscript"],
    log:
        "logs/figures/{study}.log",
    conda:
        "../envs/r.yaml"
    shell:
        "{params.rscript} workflow/scripts/figures.R --summary results/summary/{wildcards.study} "
        "--out results/figures/{wildcards.study} > {log} 2>&1"
