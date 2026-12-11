# Fitting the methods with GEM.jl or DMU


# Install and precompile the Julia environment once (GEM.jl from GitHub)
rule julia_setup:
    output:
        touch(".snakemake/julia_setup.done"),
    input:
        "Project.toml",
    params:
        julia=config["julia"],
    log:
        "logs/julia_setup.log",
    localrule: True
    shell:
        "{params.julia} --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()' > {log} 2>&1"


rule fit:
    input:
        data="data/{study}/{scenario}/rep{rep}/params.json",
        julia=".snakemake/julia_setup.done",
    output:
        "results/fits/{study}/{scenario}/rep{rep}/{method}/fit.json",
        "results/fits/{study}/{scenario}/rep{rep}/{method}/pred.csv",
    params:
        spec=lambda w: json.dumps(method_spec(w.method)),
        dmu=json.dumps(config["dmu"]),
        datadir=lambda w, input: os.path.dirname(input.data),
        outdir=lambda w, output: os.path.dirname(output[0]),
        julia=config["julia"],
        # stop the fit a little before the job's time limit, so that a fit that
        # does not finish is recorded as failed instead of blocking the summary
        limit=lambda w: int(study_resources(w.study, "runtime", 120, w.method, w.scenario) * 60 * 0.9),
    threads: config["threads"]
    log:
        "logs/fit/{study}/{scenario}/rep{rep}/{method}.log",
    benchmark:
        "results/benchmarks/{study}/{scenario}/rep{rep}/{method}.tsv"
    resources:
        mem_mb=lambda w, attempt: fit_mem_mb(w.study, w.scenario, w.method, attempt),
        runtime=lambda w: study_resources(w.study, "runtime", 120, w.method, w.scenario),
    shell:
        """
        set +e
        mkdir -p {params.outdir}
        timeout {params.limit} {params.julia} --project=. -t {threads} workflow/scripts/fit.jl \
            --data {params.datadir} --out {params.outdir} --threads {threads} \
            --method '{params.spec}' --dmu '{params.dmu}' > {log} 2>&1
        status=$?
        if [ ! -f {output[0]} ]; then
            msg="fit did not finish (exit status $status; 124 = time limit of {params.limit} s)"
            echo "$msg" >> {log}
            printf '{{"error": "%s", "method": %s}}\\n' "$msg" '{params.spec}' > {output[0]}
            : > {output[1]}
        fi
        """
