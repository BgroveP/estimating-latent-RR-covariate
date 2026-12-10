#!/usr/bin/env bash
# Run by Snakemake once, inside the new environment, after creating it from
# r.yaml. Installs AlphaSimR from CRAN, pinned to the version the pipeline
# was tested with (2.1.0; dependencies come from conda).
set -euo pipefail
Rscript -e '
  remotes::install_version("AlphaSimR", version = "2.1.0", repos = "https://cloud.r-project.org",
                           dependencies = FALSE, upgrade = "never", Ncpus = 4)
  library(AlphaSimR)
  cat("AlphaSimR", as.character(packageVersion("AlphaSimR")), "installed\n")
'
