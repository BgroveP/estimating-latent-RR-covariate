# Random regression on estimated environmental covariates (GEM.jl)

A Snakemake pipeline that studies random regression on *estimated* (latent)
environmental covariates with [GEM.jl](https://github.com/BgroveP/GEM.jl),
on data simulated with
[AlphaSimR](https://cran.r-project.org/package=AlphaSimR). It asks how
accurately a random regression on covariates estimated by REML
(`leg(latent(env), k)`) predicts genetic values across environments,
compared with:

- a random regression on a covariate derived from observed environmental
  covariates (first principal component, `pca_cov` or `pca_cor`);
- a random regression on the true covariate (the best a known covariate can do);
- a model without GxE (`across`);
- the oracle: a multitrait BLUP with the true genetic covariances between
  environments.

All models are fitted with GEM.jl. Parameters are always estimated with the
pedigree; genomic information (G) is only used to predict breeding values.

The comparison of GEM.jl with DMU (agreement of the estimates and
predictions, run time and memory) was split from this repository into its
own, [GEM.jl-DMU-comparison](https://github.com/BgroveP/GEM.jl-DMU-comparison). Both use the same simulation
(`workflow/scripts/simulate.R`) and pipeline layout.

The earlier exploratory code (the `RandomRegressionCovariates` package and
scripts 01–07) is kept in [archive/](archive/).

## Layout

```
config/config.yaml        studies, scenarios, methods, simulation settings
config/test.yaml          small settings for a quick end-to-end check
profiles/genomedk/        Snakemake profile for GenomeDK (Slurm)
profiles/local/           Snakemake profile for a workstation
workflow/Snakefile        the pipeline
workflow/rules/           simulate, fit, report rules
workflow/scripts/         simulate.R (AlphaSimR), fit.jl, summarize.jl, figures.R
workflow/envs/            conda environments (R + AlphaSimR; Snakemake itself)
src/                      LatentRR.jl: data loading, GEM interface, evaluation
test/runtests.jl          fits every model on a small simulated data set
archive/                  previous exploratory work
```

Outputs:

```
data/{study}/{scenario}/rep{r}/                      simulated data
results/fits/{study}/{scenario}/rep{r}/{method}/     fit.json, pred.csv
results/summary/{study}/fits.csv                     one row per fit
results/summary/{study}/metrics.csv                  accuracy per fit and set of cells
results/figures/{study}/*.png
logs/
```

## Simulation

`workflow/scripts/simulate.R` simulates, per data set:

- a genome with MaCS (`runMacs`), a SNP chip and QTL;
- `n_gen` generations of random mating with `n_per_gen` animals each
  (pedigree from AlphaSimR);
- `n_env` environments, simulated as AlphaSimR traits. Their genetic
  covariance is `G0 = Φ Σ Φ'`, plus a nugget, where Φ holds normalized Legendre
  polynomials (order `order_true`) of a latent covariate `x` per environment.
  So the true covariates, and the true genetic value of every animal in every
  environment, are known;
- records: animals in the `n_gen_pheno` generations before the last are each
  recorded in `records_per_ind` random environments, with herd, sex and
  environment effects and residual variance set by `h2`;
- observed environmental covariates (think temperature, humidity, soil,
  precipitation), used by the PCA approach: `n_envcov_informative` relevant
  and `n_envcov_noise` irrelevant covariates, correlated through
  `n_envcov_factors` shared factors (`envcov_unique` of each covariate's
  variance is its own), each on its own scale (log-SD `envcov_log_sd`) and
  measured with error `envcov_noise_sd`. The latent `x` is a random weighted
  sum of the true relevant covariates, scaled to [-1, 1]. The PCA covariate
  is the first principal component of the covariates, either centred only
  (`pca_cov`: covariance, so covariates with more variance weigh more) or
  also standardized (`pca_cor`: correlation, all covariates weigh the same).

The last generation is genotyped but has no records: it is the validation set.

## Methods

Defined in `config/config.yaml` under `methods`. Each one is a model, a mode
and the relationship matrix used to predict breeding values (`relationship`:
`A`, the default, or `G`). K below is that matrix:

| model | formula (GEM notation) |
|---|---|
| `latent` | `y = env + herd + sex + (id\|K\|leg(latent(env),k))`, x estimated by REML from `starts` starting points |
| `rr` | `y = env + herd + sex + (id\|K\|leg(x,k))`, x known: `true`, `pca_cov` or `pca_cor` |
| `mt` | one trait per environment, unstructured genetic covariance |
| `across` | `y = env + herd + sex + (id\|K)`: no GxE |

Modes:

- `reml`: estimate the parameters by AI-REML, **always with the pedigree
  (A)**. Genomic information is never used to estimate parameters. With
  `relationship: G`, the estimates (variances, and for `latent` the
  estimated covariates) are then used in a BLUP with G; the run time is
  split into `time_reml` and `time_predict`.
- `blup`: BLUP with the true simulated variances, sparse Cholesky.
- `pcg`: the same BLUP, solved by GEM's matrix-free preconditioned conjugate
  gradients (`solver = :pcg`).

The `oracle` method is the multitrait BLUP with the true covariances between
environments. `oracle_G` is the same with G, solved by PCG: the direct
solver would hold G₀⁻¹ ⊗ G⁻¹ (n_env² × n_genotyped² values) in memory, which
is not feasible with 40 environments and 3000 genotyped animals.

Animals with records in several environments have one record per row, so
multitrait models have no residual covariances (GEM's `omit`).

Method names keep the `gem_` prefix of the combined GEM/DMU pipeline, so that
fits made before the split are found under the same names.

## Evaluation

For each fit (`summarize.jl`), predictions of every animal in every
environment are compared with the true genetic values in three sets of cells:
`validation` (last generation, no records), `unobserved` (animals with
records, in environments without their record) and `observed`. Measures are:

- the correlation over all cells (`acc_global`);
- the mean correlation within environments (`acc_within`);
- the regression of true on predicted values (`slope`);
- `rmse`.

The summary also reports:

- for `rr`/`latent`, |cor(x, x_true)| of the covariate used (`abs_cor_x`);
- run time, REML log-likelihood and convergence;
- memory (Linux only): `mem_peak_mb`, the peak resident memory of the Julia
  process during the timed fit, and `mem_fit_mb`, what the fit adds to the
  memory held before it (Julia runtime, packages, data).

Run time is the wall time of the fit. The same fit(s) are first run on a fifth
of the animals (`warmup`, reported as `time_warmup`), so that Julia's
compilation is not part of `time_fit`. Building G is timed separately
(`time_relationships`).

Fits that do not finish within 90% of the study's `runtime` are stopped. They
are recorded as failed (`error` in `fits.csv`), so one slow fit does not block
the summary.

Figures (`figures.R`): accuracy in the validation and unobserved cells, run
time, memory, and |cor(x, x_true)|, coloured by approach (estimated, PCA or
true covariate, no GxE, oracle).

## Running on GenomeDK

1. Get the code and create the conda environment with Snakemake and Julia:

   ```sh
   git clone https://github.com/BgroveP/estimating-latent-RR-covariate
   cd estimating-latent-RR-covariate
   conda env create -f workflow/envs/snakemake.yaml
   conda activate gembench-snakemake
   julia --version     # Julia 1.13 from conda-forge
   ```

2. Run everything below from this activated environment. The Slurm jobs
   inherit it, so they use the conda Julia (`julia: julia` in
   `config/config.yaml`). The pipeline always runs Julia with `--project=.`,
   so it uses this repository's `Project.toml`/`Manifest.toml` whatever
   default project the conda activation sets.

3. Set `slurm_account` in `profiles/genomedk/config.yaml` to your project.

4. Check the plan, run a small test, then run everything:

   ```sh
   snakemake -n --profile profiles/genomedk
   snakemake --profile profiles/genomedk --configfile config/test.yaml
   snakemake --profile profiles/genomedk
   ```

   or, with `run.sh` (activates the conda environment and runs Snakemake in
   the background with `nohup`, logging to `logs/snakemake/<date_time>.txt`):

   ```sh
   ./run.sh -n          # dry run
   ./run.sh --test      # small test
   ./run.sh             # everything
   ./run.sh status      # unfinished fits
   ```

   The first job (`julia_setup`) installs GEM.jl from GitHub and precompiles
   the Julia environment. The R environment (data.table, jsonlite, ggplot2
   and AlphaSimR's dependencies) is built by conda from
   `workflow/envs/r.yaml`. AlphaSimR is not on conda-forge or bioconda, so
   `workflow/envs/r.post-deploy.sh` then installs it from CRAN (version
   2.1.0, compiled with the conda compilers). Both happen once, on the node
   running Snakemake, which needs internet access.

The fit rule changed with the split (no DMU arguments), so Snakemake would
rerun fits made before it. To keep them, add `--rerun-triggers mtime`.

Choose the studies with `studies_to_run`, the replicates and grids in each
study, and memory and run time per fit job under `resources` (per study) and
`method_resources` (per method within a study, e.g. the latent-covariate
fits; its `scenarios` entry overrides them in the scenarios whose name
contains the key, e.g. `n_env-40_`). Memory doubles on each Slurm retry, so
a fit killed for lack of memory gets twice as much on its next attempt, up
to `max_mem_mb` (150 GB); fits whose `mem_mb` is above `max_mem_mb` are
left out of the study (at present the oracle with 40 environments). The
values in `config/config.yaml` are rough estimates for GenomeDK with 4
threads per fit:

| methods | per fit job | resources |
|---|---|---|
| across, rr, oracle_G | minutes to ~1 h at 40 environments | 8 h, 16 GB |
| oracle (n_env-trait BLUP, direct, A) | minutes; memory ~ n_env²: 4–10 GB at 10, 20–31 GB at 20 environments | 12 h; 32 / 64 GB at 10 / 20 environments; left out at 40 (~190 GB > `max_mem_mb`) |
| gem_latent, gem_latent_G (40 covariates, 5 starts) | several hours (a guess) | 48 h, 32 GB |

A fit that runs out of time is stopped at 90% of its `runtime` and recorded as
failed, so the rest of the study still finishes. To see what has not
finished (it can run while the pipeline runs):

```sh
snakemake status --cores 1 --nolock
```

It prints per study how many fits are `done`, `timeout`, `failed`,
`started` (log but no result: still running, or killed by Slurm, e.g. out
of memory) and `missing`, and per method the resources they had. Details go
to `results/status/unfinished.tsv`, and the timed-out and failed fits to
`results/status/rerun.txt`. To rerun only those, raise their `runtime` or
`mem_mb` (e.g. under `method_resources`), then:

```sh
snakemake --profile profiles/genomedk --rerun-triggers mtime \
          --forcerun $(cat results/status/rerun.txt)
```

(`--rerun-triggers mtime` stops Snakemake from rerunning finished fits whose
resources changed.)

## Running locally

On Linux, WSL or macOS, with R (AlphaSimR, data.table, jsonlite, ggplot2)
and Julia on PATH:

```sh
snakemake --profile profiles/local --configfile config/test.yaml
```

On Windows, Snakemake's shell commands need a POSIX shell. Running the pieces
by hand works:

```sh
Rscript workflow/scripts/simulate.R --params '<json>' --seed 1 --out data/x/base/rep1
julia --project=. -t 4 workflow/scripts/fit.jl --data data/x/base/rep1 --out results/x \
      --method '{"name":"gem_latent","model":"latent","order":2}'
```

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

`test/runtests.jl` simulates a small data set with 8 environments and fits
every model (latent, rr on PCA and true covariates, across, oracle), with A
and with G. The fits are skipped when Rscript is not available.
