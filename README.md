# GEM.jl vs DMU: a benchmark pipeline

A Snakemake pipeline that compares [GEM.jl](https://github.com/BgroveP/GEM.jl)
with [DMU](http://dmu.agrsci.dk) on data simulated with
[AlphaSimR](https://cran.r-project.org/package=AlphaSimR). It answers three
questions:

1. **Agreement:** do GEM and DMU give the same variance components,
   log-likelihoods and breeding values when they fit the same model, and do
   the iterative (PCG) solvers give the same breeding values as the direct
   ones?
2. **GxE prediction:** how accurately does GEM's random regression on
   *estimated* environmental covariates (`leg(latent(env), k)`) predict
   genetic values across environments, compared with what standard software
   can fit: a random regression on a known or PCA-derived covariate, a
   multitrait model, or a model without GxE?
3. **Scaling:** how do run time and memory grow with the size of the data?

Parameters are always estimated with the pedigree; genomic information (G) is
only used to predict breeding values.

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
src/                      GEMBench.jl: data loading, GEM and DMU interfaces, evaluation
test/runtests.jl          checks that GEM and DMU agree on small data
archive/                  previous exploratory work
```

Outputs:

```
data/{study}/{scenario}/rep{r}/                      simulated data
results/fits/{study}/{scenario}/rep{r}/{method}/     fit.json, pred.csv
results/summary/{study}/fits.csv                     one row per fit
results/summary/{study}/metrics.csv                  accuracy per fit and set of cells
results/summary/{study}/agreement.csv                GEM vs DMU, PCG vs direct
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

Defined in `config/config.yaml` under `methods`. Each one is a software
(`gem` or `dmu`), a model, a mode and the relationship matrix used to predict
breeding values (`relationship`: `A`, the default, or `G`). K below is that
matrix:

| model | formula (GEM notation) | in GEM | in DMU |
|---|---|---|---|
| `am` | `y = herd + sex + (id\|A)` (pedigree) | ✓ | ✓ |
| `gblup` | `y = herd + sex + (id\|G)` | ✓ | ✓ (GREL) |
| `rr` | `y = env + herd + sex + (id\|K\|leg(x,k))`, x known: `true`, `pca_cov` or `pca_cor` | ✓ | ✓ |
| `latent` | `y = env + herd + sex + (id\|K\|leg(latent(env),k))`, x estimated | ✓ | – |
| `mt` | one trait per environment, unstructured genetic covariance | ✓ | ✓ |
| `across` | `y = env + herd + sex + (id\|K)`: no GxE | ✓ | ✓ |

Modes:

- `reml`: estimate the parameters by AI-REML (DMUAI in DMU), **always with the
  pedigree (A)**. Genomic information is never used to estimate parameters.
  With `relationship: G`, the estimates (variances, and for `latent` the
  estimated covariates) are then used in a BLUP with G (DMU4 in DMU); the
  run time is split into `time_reml` and `time_predict`. `gblup` + `reml`
  is therefore "REML with A, GBLUP with G".
  Both programs start REML from the same values: GEM's defaults (per trait,
  the residual variance after an OLS fit of the fixed effects, split equally
  between the genetic term and the residual; covariances zero), which are
  written into DMU's `$PRIOR` (converted to DMU's parameterization for `rr`).
- `blup`: BLUP with the true simulated variances, direct solver (GEM: sparse
  Cholesky; DMU: DMU4).
- `pcg`: the same BLUP, solved iteratively (GEM: `solver = :pcg`; DMU: DMU5,
  iteration on data). Used to compare the iterative solvers with each other
  and with the direct solvers, with the pedigree (A). GEM's PCG is
  matrix-free and also works with G.

The `oracle` method is the multitrait BLUP with the true covariances between
environments. `oracle_G` is the same with G, solved by GEM's PCG: the direct
solver would hold G₀⁻¹ ⊗ G⁻¹ (n_env² × n_genotyped² values) in memory, which
is not feasible with 40 environments and 3000 genotyped animals.

Both programs get exactly the same model:

- GEM builds G (VanRaden, 0.99G + 0.01I), and its inverse is passed to DMU as
  a GREL file, together with log|G|. A is built by both programs from the
  same pedigree file.
- DMU's random-regression intercept is the class effect itself (covariate 1).
  So DMU gets GEM's normalized Legendre polynomials divided by φ₀ = 1/√2, and
  the coefficient covariances are converted back (Σ_GEM = 2 Σ_DMU).
  Predictions and the implied covariance between environments are directly
  comparable.
- Animals with records in several environments have one record per row.
  Multitrait models therefore have no residual covariances (DMU's NOCOV,
  GEM's `omit`).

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

- run time;
- REML log-likelihood;
- convergence;
- for `rr`/`latent`, |cor(x, x_true)| of the covariate used.

`agreement.csv` pairs fits that should give the same answer (same model,
covariate, order and prediction relationship):

- `gem_vs_dmu`: GEM and DMU in the same mode;
- `pcg_vs_direct`: PCG and the direct solver within one program.

For each pair it gives the correlation and largest difference of the
predictions, the relative difference of the genetic and residual
covariances, log-likelihoods, run times and iterations (for PCG: GEM's PCG
iterations, DMU5's rounds of iteration on data).

Log-likelihoods: DMU's `Log(lh)` (in LLIK) is −2 logL plus a constant. The
pipeline reports −½ × `Log(lh)` as DMU's `logL` and keeps the raw value as
`dmu_loglh`. Differences between models are then the same in both programs:
checked on the test data, for example random regression vs the
across-environment model. The constants still differ, so compare differences,
not the values themselves.

Fits that do not finish within 90% of the study's `runtime` are stopped. They
are recorded as failed (`error` in `fits.csv`), so one slow fit does not block
the summary. GEM's multitrait REML can be slow: on the test data (6
environments, 600 genotyped animals) it took about 12 s per iteration, and its
EM fallback steps raise the log-likelihood only slowly. So multitrait REML is
compared in its own study, `agreement_mt`, with 1, 2 and 3 traits (1 trait is
GBLUP through the multitrait code), and limited to `max_n_env: 3`. The GxE
study uses multitrait models only as the oracle (BLUP with the true
covariances).

Memory is compared as the **peak resident memory during the fit**
(`mem_peak_mb` in `fits.csv`), measured the same way for both programs:

- **DMU:** the peak of its modules (DMU1 and DMUAI/DMU4/DMU5, the larger of
  them; for REML + G over both runs), from GNU `/usr/bin/time`
  (`maxrss_dmu1_mb`, `maxrss_dmu2_mb` per module).
- **GEM:** the peak of the Julia process during the timed fit. After the
  warm-up, garbage is collected, free memory is returned to the system and
  the process's peak counter is reset (`/proc/self/clear_refs`), so the peak
  covers the timed fit only, not loading, compilation or the warm-up.

Both are measured on Linux only (NaN elsewhere); `memory.png` shows only
these measurements. GEM's peak includes the Julia runtime, the loaded
packages and their compiled code (several hundred MB that do not grow with
the data). So `fits.csv` also has `mem_before_mb`, GEM's resident memory
just before the fit, and `mem_fit_mb = mem_peak_mb − mem_before_mb`, what
the fit itself adds; `memory.png` shows both. Memory freed after the warm-up
but not returned to the system can be reused by the fit, so `mem_fit_mb` is
a lower bound. DMU gets G⁻¹ ready-made (computed by GEM), so building G is
not in either program's peak.

Other columns: `maxrss_mb` (GEM's whole process, including the warm-up),
`mem_alloc_fit_mb` (bytes GEM allocated during the fit, not a peak), and
`job_max_rss_mb`, `job_cpu_time_s` from Snakemake's `benchmark` files (the
whole job; how child processes are counted depends on the platform).

Run time is the wall time of the fit, with the same number of threads for both
programs: Julia threads for GEM, and `MKL_NUM_THREADS`/`OMP_NUM_THREADS` for
DMU. For GEM, the same fit(s) are first run on a fifth of the animals (`warmup`,
reported as `time_warmup`): Julia compiles code the first time it runs, and
this warm-up triggers that compilation, so the timed fit on the full data
excludes it. `time_warmup` is thus compilation plus a small fit, and is not
part of `time_fit`. For
DMU it includes DMU1 (reading and recoding the data and relationship files).
Building G is timed separately for GEM (`time_relationships`), and is not part
of DMU's time.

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

3. Put the Linux DMU binaries (`dmu1`, `dmuai`, `dmu4`, `dmu5`) in a folder and set
   `dmu.bindir` in `config/config.yaml`, or put them on PATH.

4. Set `slurm_account` in `profiles/genomedk/config.yaml` to your project.

5. Check the plan, run a small test, then run everything:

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

Choose the studies with `studies_to_run`, the replicates and grids in each
study, and memory and run time per fit job under `resources` (per study) and
`method_resources` (per method within a study, e.g. the latent-covariate
fits; its `scenarios` entry overrides them in the scenarios whose name
contains the key, e.g. `n_env-40_`). Memory doubles on each Slurm retry, so
a fit killed for lack of memory gets twice as much on its next attempt, up
to `max_mem_mb` (150 GB); fits whose `mem_mb` is above `max_mem_mb` are
left out of the study (at present the oracle with 40 environments). The values in `config/config.yaml` are rough estimates for GenomeDK
with 4 threads per fit:

| study | per fit job | resources |
|---|---|---|
| agreement_single, agreement_multi, agreement_mt | 1–10 min (measured at full size: 1–4 min; 3–5 min of it is Julia start-up and compilation) | 1–2 h, 8 GB |
| scaling (up to 100,000 animals) | minutes to < 1 h; at 100,000: DMU AM REML > 3.6 h, GEM AM REML > 32 GB | 4 h, 32 GB; at 100,000: dmu_am_reml 48 h, gem_am_reml 128 GB |
| gxe: across, rr, oracle_G | minutes to ~1 h at 40 environments | 8 h, 16 GB |
| gxe: oracle (n_env-trait BLUP, direct, A) | minutes; memory ~ n_env²: 4–10 GB at 10, 20–31 GB at 20 environments | 12 h; 32 / 64 GB at 10 / 20 environments; left out at 40 (~190 GB > `max_mem_mb`) |
| gxe: gem_latent, gem_latent_G (40 covariates, 5 starts) | several hours (a guess) | 48 h, 32 GB |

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

On Linux, WSL or macOS, with R (AlphaSimR, data.table, jsonlite, ggplot2),
Julia and DMU on PATH:

```sh
snakemake --profile profiles/local --configfile config/test.yaml
```

On Windows, Snakemake's shell commands need a POSIX shell. Running the pieces
by hand works:

```sh
Rscript workflow/scripts/simulate.R --params '<json>' --seed 1 --out data/x/base/rep1
julia --project=. -t 4 workflow/scripts/fit.jl --data data/x/base/rep1 --out results/x \
      --method '{"name":"gem_latent","software":"gem","model":"latent","order":2}'
```

The Windows DMU build needs Intel's OpenMP runtime (`libiomp5md.dll`). If it is
missing, point `dmu.path_prepend` to a folder that has it, for example the
`bin` folder of a Julia `IntelOpenMP_jll` artifact.

## Tests

```sh
julia --project=. -e 'using Pkg; Pkg.test()'
```

`test/runtests.jl` simulates small data sets and checks that GEM and DMU agree
for each model. It is skipped when DMU or Rscript is not available
(`GEMBENCH_DMU_PATH_PREPEND` adds a folder to PATH for DMU).
