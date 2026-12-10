#!/usr/bin/env Rscript
#
# Figures for one study from its summary tables.
#
#   Rscript figures.R --summary results/summary/<study> --out results/figures/<study>
#
# Writes (when the data are there):
#   accuracy_validation.png   accuracy in the validation generation, per method
#   accuracy_unobserved.png   accuracy in unobserved animal x environment cells
#   time.png                  run time per method (log scale)
#   memory.png                peak memory per method (log scale)
#   agreement.png             GEM vs DMU and PCG vs direct: predictions, covariances
#   covariate.png             |cor(x, x_true)| for estimated and PCA covariates

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag) args[match(flag, args) + 1]
sdir <- getarg("--summary")
out  <- getarg("--out")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

read <- function(f) {
  p <- file.path(sdir, f)
  if (!file.exists(p) || file.size(p) == 0) return(data.table())
  d <- fread(p)
  # an all-empty error column (no failed fits) is read as NA, not ""
  if ("error" %in% names(d)) d[, error := fifelse(is.na(error), "", as.character(error))]
  d
}
metrics   <- read("metrics.csv")
fits      <- read("fits.csv")
agreement <- read("agreement.csv")

theme_set(theme_bw(base_size = 11))
save <- function(p, name, w = 9, h = 6) {
  ggsave(file.path(out, name), p, width = w, height = h, dpi = 150)
  cat("wrote", file.path(out, name), "\n")
}

# Scenario label: the parameters that vary within the study
label_scenarios <- function(d) {
  if (nrow(d) == 0) return(d)
  d[, scenario_label := gsub("__", "\n", gsub("-", " = ", scenario))]
  d
}

# Method order: GEM methods first, then DMU, oracle last
order_methods <- function(d) {
  if (nrow(d) == 0) return(d)
  m <- unique(d$method)
  key <- ifelse(m == "oracle", 3, ifelse(grepl("^gem", m), 1, 2))
  d[, method := factor(method, levels = m[order(key, m)])]
  d
}

if (nrow(metrics) > 0) {
  metrics <- order_methods(label_scenarios(metrics))
  long <- melt(metrics, id.vars = c("scenario_label", "rep", "method", "software", "set"),
               measure.vars = c("acc_global", "acc_within"), variable.name = "measure",
               value.name = "accuracy")
  long[, measure := factor(measure, c("acc_global", "acc_within"),
                           c("global (all cells)", "within environment"))]
  for (s in intersect(c("validation", "unobserved"), unique(long$set))) {
    d <- long[set == s & is.finite(accuracy)]
    if (nrow(d) == 0) next
    p <- ggplot(d, aes(method, accuracy, fill = software)) +
      geom_boxplot(outlier.size = 0.6) +
      facet_grid(measure ~ scenario_label) +
      labs(x = NULL, y = "Accuracy (correlation with true genetic value)",
           title = sprintf("Accuracy of predicted genetic values: %s cells", s)) +
      theme(axis.text.x = element_text(angle = 50, hjust = 1))
    save(p, sprintf("accuracy_%s.png", s), w = max(9, 2 + 2.2 * length(unique(d$scenario_label))))
  }
}

if (nrow(fits) > 0) {
  fits <- order_methods(label_scenarios(fits))
  d <- fits[is.finite(time_fit) & error == ""]
  if (nrow(d) > 0) {
    if ("n_animals" %in% names(d) && length(unique(d$n_animals)) > 1 && all(d$n_env == 1)) {
      # scaling: time against the number of animals
      agg <- d[, .(time = median(time_fit)), by = .(method, software, mode, n_animals)]
      p <- ggplot(agg, aes(n_animals, time, colour = software, linetype = mode)) +
        geom_line() + geom_point() +
        scale_x_log10() + scale_y_log10() +
        labs(x = "Animals in the pedigree", y = "Run time (s, median over replicates)",
             title = "Run time against data size")
    } else {
      p <- ggplot(d, aes(method, time_fit, fill = software)) +
        geom_boxplot(outlier.size = 0.6) + scale_y_log10() +
        facet_wrap(~scenario_label) +
        labs(x = NULL, y = "Run time (s, log scale)", title = "Run time per fit") +
        theme(axis.text.x = element_text(angle = 50, hjust = 1))
    }
    save(p, "time.png")
  }
  # memory: peak resident memory during the fit, measured the same way for
  # both programs (Linux only; no fallback to other measures): GEM's Julia
  # process during the timed fit, DMU's modules. For GEM also the part above
  # the memory it held before the fit (Julia runtime, packages, data).
  for (col in c("mem_peak_mb", "mem_fit_mb")) if (!col %in% names(fits)) fits[, (col) := NA_real_]
  ml <- rbind(
    fits[error == "", .(method, software, mode, scenario_label, n_animals, n_env,
                        measure = "peak during the fit", mem_mb = as.numeric(mem_peak_mb))],
    fits[error == "" & software == "gem", .(method, software, mode, scenario_label, n_animals, n_env,
                        measure = "GEM: above memory before the fit", mem_mb = as.numeric(mem_fit_mb))])
  ml <- ml[is.finite(mem_mb) & mem_mb > 0]
  if (nrow(ml) == 0) {
    cat("no memory measurements (they need Linux): memory.png not drawn\n")
  } else {
    ml[, measure := factor(measure, c("peak during the fit", "GEM: above memory before the fit"))]
    if (length(unique(ml$n_animals)) > 1 && all(ml$n_env == 1)) {
      agg <- ml[, .(mem = median(mem_mb)), by = .(method, software, mode, n_animals, measure)]
      p <- ggplot(agg, aes(n_animals, mem, colour = software, linetype = mode)) +
        geom_line() + geom_point() + scale_x_log10() + scale_y_log10() +
        facet_wrap(~measure) +
        labs(x = "Animals in the pedigree", y = "Memory (MB, median)",
             title = "Peak memory against data size")
    } else {
      p <- ggplot(ml, aes(method, mem_mb, fill = software)) +
        geom_boxplot(outlier.size = 0.6) + scale_y_log10() +
        facet_grid(measure ~ scenario_label) +
        labs(x = NULL, y = "Memory (MB, log scale)", title = "Peak memory per fit") +
        theme(axis.text.x = element_text(angle = 50, hjust = 1))
    }
    save(p, "memory.png", h = 8)
  }

  dx <- fits[!is.na(abs_cor_x)]
  if (nrow(dx) > 0) {
    p <- ggplot(dx, aes(method, abs_cor_x, fill = covariate)) +
      geom_boxplot(outlier.size = 0.6) + facet_wrap(~scenario_label) +
      labs(x = NULL, y = "|cor(covariate, true covariate)|",
           title = "How well the covariate used matches the true latent covariate") +
      theme(axis.text.x = element_text(angle = 50, hjust = 1))
    save(p, "covariate.png")
  }
}

if (nrow(agreement) > 0) {
  agreement <- label_scenarios(agreement)
  agreement[, comparison := paste0(model, ifelse(covariate == "", "", paste0(" ", covariate)),
                                   " ", relationship, ": ", mode_a, " ", software_a, " vs ",
                                   mode_b, " ", software_b)]
  agreement[, maxabs_pred := pmax(maxabs_pred, 1e-12)]
  long <- melt(agreement, id.vars = c("scenario_label", "rep", "kind", "comparison"),
               measure.vars = c("cor_pred", "maxabs_pred", "reldiff_envcov", "reldiff_sigma2e"),
               variable.name = "measure")
  long[, measure := factor(measure, c("cor_pred", "maxabs_pred", "reldiff_envcov", "reldiff_sigma2e"),
                           c("correlation of predictions", "max |difference| of predictions",
                             "rel. difference genetic covariance", "rel. difference residual variance"))]
  long[, kind := factor(kind, c("gem_vs_dmu", "pcg_vs_direct"), c("GEM vs DMU", "PCG vs direct"))]
  p <- ggplot(long[is.finite(value)], aes(comparison, value, colour = kind)) +
    geom_point(position = position_jitter(width = 0.15, height = 0), alpha = 0.7) +
    facet_wrap(~measure, scales = "free_y") +
    labs(x = NULL, y = NULL, colour = NULL,
         title = "Agreement between fits of the same model (GEM vs DMU, PCG vs direct solver)") +
    theme(axis.text.x = element_text(angle = 40, hjust = 1), legend.position = "top")
  save(p, "agreement.png", w = 12, h = 8)
}
