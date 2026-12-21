# Endemic-epidemic (hhh4) forecasts for the NVSC panel, one model per diagnosis.
# Called by src/nvsc_hhh4.py:  Rscript src/r/nvsc_hhh4.R <workdir> <split_period>
#
# Reads  <workdir>/panel.csv          savivaldybe, diagnosis, period, count (full grid)
#        resources/lt_municipality_adjacency.csv
# Writes <workdir>/predictions.csv    savivaldybe, diagnosis, period, mean, median, logopt
#        <workdir>/fits.csv           one row per diagnosis: status, coefficients, timing
#
# Model (Paul & Held 2011; R package surveillance), per diagnosis over all municipalities:
#   mu[t, i] = exp(end) + exp(ar) * y[t-1, i] + exp(ne) * sum_j w[i, j] * y[t-1, j]
#   end = random municipality intercept (iid) + sin/cos seasonality (period 12)
#   w   = row-normalised first-order adjacency ("Lietuva" has no neighbours)
#   y[t, i] ~ NegBin1(mu, overdispersion psi)
# Parameters are estimated on the training months only (periods < split). Test months are
# forecast one step ahead from the observed previous month with the parameters fixed.
# Observed months are treated as consecutive (the panel skips month 24254), like lag1 in
# the Python pipelines.
#
# Point forecasts from the fitted negative binomial:
#   mean    mu
#   median  qnbinom(0.5)                         (minimises absolute error)
#   logopt  expm1(E[log1p(Y)])                   (minimises squared error on log1p, i.e. RMSLE)
#
# Fallbacks, recorded in fits.csv$status, tried in order until one converges:
#   "full"         the model above;
#   "no_ne"        without the neighbour part. When the data do not support a neighbour
#                  effect, its log-coefficient runs to the boundary (about -40, exp(ne) ~ 0)
#                  and the optimiser stops without converging; dropping it is the usual remedy;
#   "simple"       end = intercept + season (no random effects), ar, no neighbour part;
#   "persistence"  when all fail or the diagnosis has no training cases.

suppressPackageStartupMessages(library(surveillance))

args <- commandArgs(trailingOnly = TRUE)
workdir <- args[1]
split <- as.integer(args[2])

panel <- read.csv(file.path(workdir, "panel.csv"), fileEncoding = "UTF-8", stringsAsFactors = FALSE)
adj <- read.csv("resources/lt_municipality_adjacency.csv", fileEncoding = "UTF-8", stringsAsFactors = FALSE)

periods <- sort(unique(panel$period))
units <- sort(unique(panel$savivaldybe))
diagnoses <- sort(unique(panel$diagnosis))
n_train <- sum(periods < split)
n_time <- length(periods)
test_idx <- (n_train + 1):n_time
adj <- adj[adj$savivaldybe %in% units & adj$neighbour %in% units, ]

A <- matrix(0, length(units), length(units), dimnames = list(units, units))
A[cbind(match(adj$savivaldybe, units), match(adj$neighbour, units))] <- 1
W <- A / pmax(rowSums(A), 1)  # rows without neighbours stay 0

season <- function(f) addSeason2formula(f, S = 1, period = 12)
controls <- list(
  full = list(end = list(f = season(~ -1 + ri(type = "iid", corr = "none"))),
              ar = list(f = ~ 1), ne = list(f = ~ 1, weights = W, normalize = FALSE),
              family = "NegBin1", subset = 2:n_train),
  no_ne = list(end = list(f = season(~ -1 + ri(type = "iid", corr = "none"))),
               ar = list(f = ~ 1), family = "NegBin1", subset = 2:n_train),
  simple = list(end = list(f = season(~ 1)), ar = list(f = ~ 1),
                family = "NegBin1", subset = 2:n_train)
)

log_optimal <- function(mu, size) {
  # expm1(E[log1p(Y)]) for Y ~ NegBin(mu, size), elementwise
  out <- numeric(length(mu))
  for (i in seq_along(mu)) {
    if (mu[i] <= 0) next
    kmax <- qnbinom(1 - 1e-9, size = size[i], mu = mu[i])
    k <- 0:kmax
    p <- dnbinom(k, size = size[i], mu = mu[i])
    out[i] <- expm1(sum(log1p(k) * p) / sum(p))
  }
  out
}

coef_or_na <- function(cf, name) if (name %in% names(cf)) unname(cf[name]) else NA_real_

pred_rows <- list()
fit_rows <- list()
for (diag in diagnoses) {
  t0 <- Sys.time()
  d <- panel[panel$diagnosis == diag, ]
  Y <- matrix(0, n_time, length(units), dimnames = list(periods, units))
  Y[cbind(match(d$period, periods), match(d$savivaldybe, units))] <- d$count
  n_train_cases <- sum(Y[1:n_train, ])
  status <- "persistence"
  fit <- NULL
  if (n_train_cases > 0) {
    s <- sts(observed = Y, frequency = 12)
    for (name in names(controls)) {
      fit <- tryCatch(hhh4(s, controls[[name]]), error = function(e) NULL)
      if (!is.null(fit) && isTRUE(fit$convergence) && all(is.finite(coef(fit)))) {
        status <- name
        break
      }
      fit <- NULL
    }
  }
  y_prev <- Y[test_idx - 1, , drop = FALSE]
  if (is.null(fit)) {
    mu <- y_prev
    med <- y_prev
    lopt <- y_prev
    cf <- numeric(0)
    endemic_share <- NA_real_
  } else {
    mu <- predict(fit, newSubset = test_idx, type = "response")
    size <- surveillance:::psi2size.hhh4(fit, subset = test_idx)
    size <- matrix(size, nrow = nrow(mu), ncol = ncol(mu))
    med <- matrix(qnbinom(0.5, size = size, mu = mu), nrow = nrow(mu))
    lopt <- matrix(log_optimal(as.vector(mu), as.vector(size)), nrow = nrow(mu))
    cf <- coef(fit)
    endemic_share <- sum(predict(fit, newSubset = test_idx, type = "endemic")) / sum(mu)
  }
  pred_rows[[diag]] <- data.frame(
    savivaldybe = rep(units, each = length(test_idx)), diagnosis = diag,
    period = rep(periods[test_idx], times = length(units)),
    mean = as.vector(mu), median = as.vector(med), logopt = as.vector(lopt))
  fit_rows[[diag]] <- data.frame(
    diagnosis = diag, status = status, n_train_cases = n_train_cases,
    ar = coef_or_na(cf, "ar.1"), ne = coef_or_na(cf, "ne.1"), overdisp = coef_or_na(cf, "overdisp"),
    endemic_share = endemic_share, seconds = round(as.numeric(Sys.time() - t0, units = "secs"), 1))
  cat(sprintf("%-60s %-11s %6.1fs\n", substr(diag, 1, 60), status, fit_rows[[diag]]$seconds))
}

write.csv(do.call(rbind, pred_rows), file.path(workdir, "predictions.csv"), row.names = FALSE, fileEncoding = "UTF-8")
write.csv(do.call(rbind, fit_rows), file.path(workdir, "fits.csv"), row.names = FALSE, fileEncoding = "UTF-8")
cat("wrote predictions.csv and fits.csv\n")
