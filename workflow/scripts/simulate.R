#!/usr/bin/env Rscript
#
# Simulate one data set with AlphaSimR: a random-mating population with
# pedigree, SNP genotypes and true genetic values in `n_env` environments.
#
# The environments are the "traits" of AlphaSimR: their additive genetic
# covariance is G0 = Phi Sigma Phi' (+ a nugget), where Phi holds normalized
# Legendre polynomials of a latent covariate x per environment. So the true
# covariates are known, and a random regression on x of order `order_true` is
# the true model (up to the nugget).
#
# Usage:
#   Rscript simulate.R --params '<json>' --seed <int> --out <dir>
#
# <json> holds the simulation parameters (see config/config.yaml,
# `simulation_defaults`). Files written to <dir>:
#   params.json       parameters used, plus realised sigma2_e and the seed
#   pedigree.csv      id, sire, dam, gen (0 = unknown parent)
#   individuals.csv   id, gen, genotyped, phenotyped, validation
#   genotypes.txt     one line per genotyped animal: "<id> <0/1/2 string>"
#   records.csv       rec, id, env, herd, sex, y
#   truth.csv         id, env, tbv (true genetic value of every animal in every env)
#   envs.csv          env, x_true, w1..wC (observed environmental covariates;
#                     x_true is a weighted sum of the first n_envcov_informative)
#   G0.csv            true genetic covariance between environments (founders)

suppressPackageStartupMessages({
  library(AlphaSimR)
  library(jsonlite)
  library(data.table)
})

args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag) {
  i <- match(flag, args)
  if (is.na(i) || i == length(args)) stop("missing argument ", flag)
  args[i + 1]
}
p    <- fromJSON(getarg("--params"))
seed <- as.integer(getarg("--seed"))
out  <- getarg("--out")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
set.seed(seed)

# Normalized Legendre polynomials phi_j(x) = sqrt((2j+1)/2) P_j(x), j = 0..k,
# as in GEM.legendre
legendre <- function(x, k) {
  P <- matrix(0, length(x), k + 1)
  P[, 1] <- 1
  if (k >= 1) P[, 2] <- x
  if (k >= 2) for (j in 1:(k - 1)) P[, j + 2] <- ((2 * j + 1) * x * P[, j + 1] - j * P[, j]) / (j + 1)
  sweep(P, 2, sqrt((2 * (0:k) + 1) / 2), `*`)
}

# ── Environments: observed covariates, latent covariate, genetic covariance ─
g <- p$n_env
k <- p$order_true

# Observed environmental covariates (only with 3 or more environments), such
# as temperature, humidity, soil and precipitation. On a unit-variance scale
# (Z) they are correlated through `n_envcov_factors` shared factors, with a
# covariate-specific share `envcov_unique` of the variance. The first
# `n_envcov_informative` are relevant for the trait, the next `n_envcov_noise`
# are not, but are correlated with the relevant ones through the factors. They
# are observed with measurement error (SD `envcov_noise_sd` on the Z scale) and
# each on its own scale (SD log-normal with log-SD `envcov_log_sd`, as for
# covariates measured in different units); centred, not scaled.
c_inf <- if (g >= 3) p$n_envcov_informative else 0
c_noi <- if (g >= 3) p$n_envcov_noise else 0
n_cov <- c_inf + c_noi
W <- NULL
if (n_cov > 0) {
  n_f <- p$n_envcov_factors
  u   <- if (n_f > 0) p$envcov_unique else 1
  Z <- sqrt(u) * matrix(rnorm(g * n_cov), g, n_cov)        # covariate-specific parts
  if (n_f > 0) {
    Fac <- matrix(rnorm(g * n_f), g, n_f)                   # factor scores per environment
    L   <- matrix(rnorm(n_cov * n_f), n_cov, n_f)
    L   <- L / sqrt(rowSums(L^2))                           # unit-length loadings
    Z   <- Z + sqrt(1 - u) * Fac %*% t(L)                   # each covariate has variance 1
  }
  s <- exp(rnorm(n_cov, sd = p$envcov_log_sd))              # covariate scales
  W <- sweep(Z + p$envcov_noise_sd * matrix(rnorm(g * n_cov), g, n_cov), 2, s, `*`)
  W <- scale(W, center = TRUE, scale = FALSE)
  colnames(W) <- paste0("w", seq_len(n_cov))
}

if (g == 1) {
  x  <- 0
  G0 <- matrix(1, 1, 1)
} else {
  if (c_inf > 0) {
    # latent covariate: random weighted sum of the true relevant covariates on
    # the Z scale (so the weights do not depend on units), scaled to [-1, 1]
    x <- as.vector(Z[, seq_len(c_inf), drop = FALSE] %*% rnorm(c_inf))
    x <- -1 + 2 * (x - min(x)) / (max(x) - min(x))
  } else {
    # one environment at each end of [-1, 1], the rest uniform, in random order
    x <- sample(c(-1, 1, runif(g - 2, -1, 1)))
  }
  # coefficient covariance: random correlations, variances decaying with order
  A <- matrix(rnorm((k + 1)^2), k + 1)
  C <- cov2cor(crossprod(A) + diag(k + 1))
  d <- sqrt(p$coef_decay^(0:k))
  Sigma <- C * outer(d, d)
  Phi <- legendre(x, k)
  G0 <- Phi %*% Sigma %*% t(Phi)
  G0 <- G0 / mean(diag(G0))                       # mean genetic variance 1
  G0 <- (1 - p$nugget) * G0 + p$nugget * diag(g)  # part not explained by x
}

envs <- data.table(env = seq_len(g), x_true = x)
if (!is.null(W)) envs <- cbind(envs, as.data.table(W))

# ── Genome, founders and trait ────────────────────────────────────────────
founders <- runMacs(nInd = p$n_founders, nChr = p$n_chr, segSites = p$seg_sites,
                    species = "GENERIC")
SP <- SimParam$new(founders)
SP$setSexes("yes_sys")
SP$addSnpChip(p$n_snp_per_chr)
if (g == 1) {
  SP$addTraitA(nQtlPerChr = p$n_qtl_per_chr, mean = 0, var = 1)
} else {
  SP$addTraitA(nQtlPerChr = p$n_qtl_per_chr, mean = rep(0, g), var = diag(G0),
               corA = cov2cor(G0))
}

# ── Random mating over generations ────────────────────────────────────────
gens <- vector("list", p$n_gen + 1)
gens[[1]] <- newPop(founders, simParam = SP)
for (t in seq_len(p$n_gen)) {
  gens[[t + 1]] <- randCross(gens[[t]], nCrosses = p$n_per_gen, nProgeny = 1, simParam = SP)
}
gen_of <- rep(0:p$n_gen, times = sapply(gens, nInd))
pop <- mergePops(gens)

ped <- data.table(id = as.integer(pop@id), sire = as.integer(pop@father),
                  dam = as.integer(pop@mother), gen = gen_of)

# Who is genotyped, phenotyped and in the validation set:
#   validation : the last generation (no records)
#   phenotyped : the n_gen_pheno generations before it
#   genotyped  : the last n_gen_geno generations
last <- p$n_gen
ped[, validation := gen == last]
ped[, phenotyped := gen < last & gen >= last - p$n_gen_pheno]
ped[, genotyped  := gen > last - p$n_gen_geno]
ped[, sex := pop@sex]

fwrite(ped[, .(id, sire, dam, gen)], file.path(out, "pedigree.csv"))
fwrite(ped[, .(id, gen, genotyped, phenotyped, validation)], file.path(out, "individuals.csv"))

# ── Genotypes ─────────────────────────────────────────────────────────────
gsel <- which(ped$genotyped)
M <- pullSnpGeno(pop[gsel], simParam = SP)
storage.mode(M) <- "integer"
geno_lines <- paste(ped$id[gsel], apply(M, 1, paste, collapse = ""))
writeLines(geno_lines, file.path(out, "genotypes.txt"))

# ── True genetic values and records ───────────────────────────────────────
TBV <- matrix(gv(pop), ncol = g)   # animals x environments
truth <- data.table(id = rep(ped$id, times = g), env = rep(seq_len(g), each = nrow(ped)),
                    tbv = as.vector(TBV))
fwrite(truth, file.path(out, "truth.csv"))

psel <- which(ped$phenotyped)
nrec <- min(p$records_per_ind, g)
rec <- rbindlist(lapply(psel, function(i) {
  data.table(row = i, env = if (g == 1) 1L else sort(sample.int(g, nrec)))
}))
# residual variance from the heritability, using the mean genetic variance of
# the phenotyped animals over environments
vg <- mean(apply(TBV[psel, , drop = FALSE], 2, var))
sigma2_e <- vg * (1 - p$h2) / p$h2

env_mean  <- rnorm(g, sd = sqrt(p$var_env_mean))
herd_eff  <- rnorm(p$n_herds, sd = sqrt(p$var_herd))
sex_eff   <- c(F = 0, M = p$sex_effect)
rec[, id   := ped$id[row]]
rec[, herd := sample.int(p$n_herds, .N, replace = TRUE)]
rec[, sex  := ped$sex[row]]
rec[, y := env_mean[env] + herd_eff[herd] + sex_eff[sex] + TBV[cbind(row, env)] +
          rnorm(.N, sd = sqrt(sigma2_e))]
rec[, rec := .I]
fwrite(rec[, .(rec, id, env, herd, sex, y)], file.path(out, "records.csv"))

fwrite(envs, file.path(out, "envs.csv"))
fwrite(as.data.table(G0), file.path(out, "G0.csv"), col.names = FALSE)

p$seed <- seed
p$sigma2_e <- sigma2_e
p$vg_phenotyped <- vg
write_json(p, file.path(out, "params.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)
cat(sprintf("simulated %d animals (%d genotyped, %d phenotyped), %d records, %d environments -> %s\n",
            nrow(ped), length(gsel), length(psel), nrow(rec), g, out))
