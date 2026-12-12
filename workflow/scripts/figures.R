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
#   memory.png                peak memory per method (log scale, Linux only)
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
  if ("covariate" %in% names(d)) d[, covariate := fifelse(is.na(covariate), "", as.character(covariate))]
  d
}
metrics <- read("metrics.csv")
fits    <- read("fits.csv")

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

# Approach of a method (the colour in the figures), and the method order:
# estimated covariate, PCA covariates, true covariate, no GxE, oracle
APPROACHES <- c("estimated covariate", "PCA covariate", "true covariate",
                "no GxE (across)", "oracle (true covariances)")
# One colour per approach in every figure, whichever approaches it shows
# (Okabe-Ito palette, readable with colour-vision deficiency)
APPROACH_COLOURS <- setNames(c("#D55E00", "#0072B2", "#009E73", "#999999", "#CC79A7"), APPROACHES)
fill_approach <- scale_fill_manual(values = APPROACH_COLOURS, drop = TRUE)
add_approach <- function(d) {
  if (nrow(d) == 0) return(d)
  d[, approach := fifelse(model == "latent", APPROACHES[1],
                  fifelse(model == "rr" & grepl("^pca", covariate), APPROACHES[2],
                  fifelse(model == "rr", APPROACHES[3],
                  fifelse(model == "across", APPROACHES[4], APPROACHES[5]))))]
  d[, approach := factor(approach, APPROACHES)]
  m <- unique(d[, .(method, approach)])
  setorder(m, approach, method)
  d[, method := factor(method, levels = m$method)]
  d
}

if (nrow(metrics) > 0) {
  metrics <- add_approach(label_scenarios(metrics))
  long <- melt(metrics, id.vars = c("scenario_label", "rep", "method", "approach", "set"),
               measure.vars = c("acc_global", "acc_within"), variable.name = "measure",
               value.name = "accuracy")
  long[, measure := factor(measure, c("acc_global", "acc_within"),
                           c("global (all cells)", "within environment"))]
  for (s in intersect(c("validation", "unobserved"), unique(long$set))) {
    d <- long[set == s & is.finite(accuracy)]
    if (nrow(d) == 0) next
    p <- ggplot(d, aes(method, accuracy, fill = approach)) + fill_approach +
      geom_boxplot(outlier.size = 0.6) +
      facet_grid(measure ~ scenario_label) +
      labs(x = NULL, y = "Accuracy (correlation with true genetic value)", fill = NULL,
           title = sprintf("Accuracy of predicted genetic values: %s cells", s)) +
      theme(axis.text.x = element_text(angle = 50, hjust = 1), legend.position = "top")
    save(p, sprintf("accuracy_%s.png", s), w = max(9, 2 + 2.2 * length(unique(d$scenario_label))))
  }
}

if (nrow(fits) > 0) {
  fits <- add_approach(label_scenarios(fits))
  d <- fits[is.finite(time_fit) & error == ""]
  if (nrow(d) > 0) {
    p <- ggplot(d, aes(method, time_fit, fill = approach)) + fill_approach +
      geom_boxplot(outlier.size = 0.6) + scale_y_log10() +
      facet_wrap(~scenario_label) +
      labs(x = NULL, y = "Run time (s, log scale)", fill = NULL, title = "Run time per fit") +
      theme(axis.text.x = element_text(angle = 50, hjust = 1), legend.position = "top")
    save(p, "time.png")
  }
  # memory: peak resident memory of the Julia process during the timed fit,
  # and the part above the memory it held before the fit (Linux only)
  for (col in c("mem_peak_mb", "mem_fit_mb")) if (!col %in% names(fits)) fits[, (col) := NA_real_]
  ml <- rbind(
    fits[error == "", .(method, approach, scenario_label,
                        measure = "peak during the fit", mem_mb = as.numeric(mem_peak_mb))],
    fits[error == "", .(method, approach, scenario_label,
                        measure = "above memory before the fit", mem_mb = as.numeric(mem_fit_mb))])
  ml <- ml[is.finite(mem_mb) & mem_mb > 0]
  if (nrow(ml) == 0) {
    cat("no memory measurements (they need Linux): memory.png not drawn\n")
  } else {
    ml[, measure := factor(measure, c("peak during the fit", "above memory before the fit"))]
    p <- ggplot(ml, aes(method, mem_mb, fill = approach)) + fill_approach +
      geom_boxplot(outlier.size = 0.6) + scale_y_log10() +
      facet_grid(measure ~ scenario_label) +
      labs(x = NULL, y = "Memory (MB, log scale)", fill = NULL, title = "Peak memory per fit") +
      theme(axis.text.x = element_text(angle = 50, hjust = 1), legend.position = "top")
    save(p, "memory.png", h = 8)
  }

  dx <- fits[!is.na(abs_cor_x)]
  if (nrow(dx) > 0) {
    p <- ggplot(dx, aes(method, abs_cor_x, fill = approach)) + fill_approach +
      geom_boxplot(outlier.size = 0.6) + facet_wrap(~scenario_label) +
      labs(x = NULL, y = "|cor(covariate, true covariate)|", fill = NULL,
           title = "How well the covariate used matches the true latent covariate") +
      theme(axis.text.x = element_text(angle = 50, hjust = 1), legend.position = "top")
    save(p, "covariate.png")
  }
}
