#!/usr/bin/env Rscript
#
# Figures for the latent_tuning study: latent-covariate fits with different
# numbers of starts and REML iteration limits, per number of environments.
#
#   Rscript figures_tuning.R --summary results/summary/latent_tuning --out results/figures/latent_tuning
#
# Each panel is one number of environments (columns) and iteration limit
# (rows); x is the number of starts GEM used (the requested number, but at
# most n_env - 1: GEM's starts are deterministic and distinct); a line joins the fits of one replicate
# (the same data set), so the effect of more starts is seen within a data set.
# Open symbols: fits that did not converge.
#
# Writes:
#   tuning_logL.png        log-likelihood below the best fit of the same data set
#   tuning_covariate.png   |cor(estimated covariate, true covariate)|
#   tuning_accuracy.png    accuracy in the validation generation (global, within environment)
#   tuning_unobserved.png  accuracy in unobserved animal x environment cells
#   tuning_time.png        run time per fit
#   tuning_overview.png    all measures, mean over replicates (± 1 SE), and .csv

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
})

args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag) args[match(flag, args) + 1]
sdir <- getarg("--summary")
out  <- getarg("--out")
dir.create(out, recursive = TRUE, showWarnings = FALSE)

fits    <- fread(file.path(sdir, "fits.csv"))
metrics <- fread(file.path(sdir, "metrics.csv"))
if ("error" %in% names(fits)) fits <- fits[is.na(error) | error == ""]
fits[, converged := converged %in% c(TRUE, "true")]

theme_set(theme_bw(base_size = 11))
save <- function(p, name, w = 9, h = 5.5) {
  ggsave(file.path(out, name), p, width = w, height = h, dpi = 150)
  cat("wrote", file.path(out, name), "\n")
}

# replicate colours (Okabe-Ito)
REP_COLOURS <- c("#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#999999", "#000000")
prep <- function(d) {
  # starts GEM can use: at most n_env - 1 (it reduces latent_starts beyond)
  d[, starts_used := pmin(nstarts, n_env - 1L)]
  d[, starts := factor(starts_used, sort(unique(starts_used)))]
  d[, env_label := factor(paste(n_env, "environments"), paste(sort(unique(n_env)), "environments"))]
  d[, maxiter_label := factor(paste("maxiter", maxiter), paste("maxiter", sort(unique(maxiter))))]
  d[, rep := factor(rep)]
  d
}
fits <- prep(fits)

panel <- function(d, y, ylab, title, trans = "identity") {
  ggplot(d, aes(starts, .data[[y]], group = rep, colour = rep)) +
    geom_line(alpha = 0.7) +
    geom_point(aes(shape = converged), size = 2.2, stroke = 0.9) +
    scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 1), breaks = c(TRUE, FALSE),
                       labels = c("converged", "not converged"), drop = FALSE) +
    scale_colour_manual(values = REP_COLOURS) +
    scale_y_continuous(trans = trans) +
    facet_grid(maxiter_label ~ env_label, scales = "free_x") +
    labs(x = "Starts used for the covariates (at most environments - 1)", y = ylab, colour = "replicate", shape = NULL, title = title)
}

# log-likelihood below the best fit of the same data set (all settings)
fits[, logL_gap := max(logL) - logL, by = .(n_env, rep)]
save(panel(fits, "logL_gap", "log-likelihood below the best fit of the data set",
           "REML log-likelihood: distance to the best of all settings (0 = best)",
           trans = "log1p") +
       scale_y_continuous(trans = "log1p", breaks = c(0, 1, 3, 10, 30, 100)),
     "tuning_logL.png")

save(panel(fits, "abs_cor_x", "|cor(estimated covariate, true covariate)|",
           "How well the estimated covariate matches the true covariate") +
       coord_cartesian(ylim = c(0, 1)),
     "tuning_covariate.png")

acc <- prep(merge(metrics[, .(scenario, rep, method, set, acc_global, acc_within)],
                  fits[, .(scenario, rep = as.integer(as.character(rep)), method, n_env, nstarts, maxiter, converged)],
                  by = c("scenario", "rep", "method")))
for (s in c("validation", "unobserved")) {
  d <- melt(acc[set == s], measure.vars = c("acc_global", "acc_within"), variable.name = "measure",
            value.name = "accuracy")
  if (nrow(d) == 0) next
  d[, measure := factor(measure, c("acc_global", "acc_within"), c("global", "within environment"))]
  p <- ggplot(d, aes(starts, accuracy, group = interaction(rep, measure), colour = rep, linetype = measure)) +
    geom_line(alpha = 0.7) +
    geom_point(aes(shape = converged), size = 2, stroke = 0.9) +
    scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 1), breaks = c(TRUE, FALSE),
                       labels = c("converged", "not converged"), drop = FALSE) +
    scale_colour_manual(values = REP_COLOURS) +
    facet_grid(maxiter_label ~ env_label, scales = "free_x") +
    labs(x = "Starts used for the covariates (at most environments - 1)", y = "Accuracy (correlation with true genetic value)",
         colour = "replicate", shape = NULL, linetype = NULL,
         title = sprintf("Accuracy of predicted genetic values: %s cells", s))
  save(p, sprintf("tuning_%s.png", if (s == "validation") "accuracy" else s))
}

save(panel(fits, "time_fit", "Run time (s, log scale)", "Run time per fit", trans = "log10"),
     "tuning_time.png")

# Overview across replicates: per number of environments, starts used and
# iteration limit, the mean over replicates (± 1 SE; replicates faint)
ov <- merge(fits[, .(scenario, rep = as.integer(as.character(rep)), method, n_env, env_label, starts,
                     maxiter_label, logL_gap, converged, abs_cor_x, time_fit)],
            dcast(metrics[set %in% c("validation", "unobserved")], scenario + rep + method ~ set,
                  value.var = "acc_global"),
            by = c("scenario", "rep", "method"))
MEASURES <- c(best = "found the best optimum (%)", logL_gap = "logL below the best",
              converged = "converged (%)", abs_cor_x = "|cor(x, x_true)|",
              validation = "accuracy, validation", unobserved = "accuracy, unobserved cells",
              time = "log10 run time (s)")
ov[, best := 100 * (logL_gap < 0.01)]
ov[, converged := 100 * converged]
ov[, time := log10(time_fit)]
long <- melt(ov, id.vars = c("n_env", "env_label", "starts", "maxiter_label", "rep"),
             measure.vars = names(MEASURES), variable.name = "measure")
long[, measure := factor(MEASURES[as.character(measure)], MEASURES)]
agg <- long[, .(mean = mean(value), se = if (.N > 1) sd(value) / sqrt(.N) else NA_real_, n = .N),
            by = .(env_label, starts, maxiter_label, measure)]
dodge <- position_dodge(width = 0.4)
p <- ggplot(agg, aes(starts, mean, colour = maxiter_label, group = maxiter_label)) +
  geom_point(data = long, aes(y = value), position = position_jitterdodge(jitter.width = 0.08, dodge.width = 0.4),
             alpha = 0.25, size = 1) +
  geom_errorbar(aes(ymin = mean - se, ymax = mean + se), width = 0.15, position = dodge) +
  geom_line(position = dodge) +
  geom_point(position = dodge, size = 2) +
  scale_colour_manual(values = c("#0072B2", "#D55E00")) +
  facet_grid(measure ~ env_label, scales = "free", switch = "y") +
  labs(x = "Starts used for the covariates (at most environments - 1)", y = NULL, colour = NULL,
       title = "Latent covariate: starts and iteration limit, mean over replicates (± 1 SE)") +
  theme(strip.placement = "outside", strip.text.y.left = element_text(angle = 0), legend.position = "top")
save(p, "tuning_overview.png", w = 10, h = 12)

# the same as a table
tab <- dcast(agg, env_label + starts + maxiter_label + n ~ measure, value.var = "mean")
fwrite(tab, file.path(out, "tuning_overview.csv"))
cat("wrote", file.path(out, "tuning_overview.csv"), "\n")
