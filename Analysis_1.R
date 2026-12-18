# =============================================================================
# Analysis 1
# Total effect of age on the 2024 vote in an LLM-simulated electorate
#
# Sections follow the portfolio:
#   1 Data                          6 Diagnostics and posterior checks
#   2 DAGs and local tests          7 Model comparison (LOO)
#   3 Model data                    8 Effects of age on the probability scale
#   4 Priors and prior check        9 b_cat written in Stan, compared with brms
#   5 Initial models               10 Fake-data check
#
# Fitted models are saved in fits/; brms reloads them instead of refitting
# (delete the .rds file to refit).
# =============================================================================

library(tidyverse)
library(readxl)
library(dagitty)
library(brms)
library(cmdstanr)
library(posterior)
library(bayesplot)

dir.create("fits", showWarnings = FALSE)

# ---- 1. Data ------------------------------------------------------------------
dat <- read_xlsx("data/AI_voting_responses_latest.xlsx")
glimpse(dat)

# Counts and proportions of each outcome
dat |>
  count(vote2024) |>
  mutate(prop = n / sum(n))

# ---- 2. DAGs and local tests ----------------------------------------------------
# Three candidate DAGs. Latent (unobserved) variables are marked [latent].
dag_main_txt <- 'dag {
bb="0,0,1,1"
age_bins [pos="0.159,0.507"]
college_grad [pos="0.745,0.077"]
ethnicity [pos="0.953,0.462"]
gender [pos="0.924,0.351"]
hh_income [pos="0.530,0.368"]
parental_ses [latent,pos="0.137,0.151"]
region [pos="0.179,0.254"]
religiosity [latent,pos="0.249,0.861"]
stable_partisanship [latent,pos="0.413,0.038"]
state_abbreviation [pos="0.119,0.380"]
urbanicity [latent,pos="0.854,0.186"]
vote2020 [pos="0.101,0.751"]
vote2022 [pos="0.876,0.735"]
vote2024 [pos="0.507,0.892"]
age_bins -> hh_income
age_bins -> vote2020
age_bins -> vote2022
age_bins -> vote2024
college_grad -> hh_income
college_grad -> vote2020
college_grad -> vote2022
college_grad -> vote2024
ethnicity -> hh_income
ethnicity -> vote2020
ethnicity -> vote2022
ethnicity -> vote2024
gender -> hh_income
gender -> vote2020
gender -> vote2022
gender -> vote2024
hh_income -> vote2020
hh_income -> vote2022
hh_income -> vote2024
parental_ses -> college_grad
parental_ses -> hh_income
parental_ses -> stable_partisanship
religiosity -> vote2020
religiosity -> vote2022
religiosity -> vote2024
stable_partisanship -> vote2020
stable_partisanship -> vote2022
stable_partisanship -> vote2024
state_abbreviation -> hh_income
state_abbreviation -> region
state_abbreviation -> vote2020
state_abbreviation -> vote2022
state_abbreviation -> vote2024
urbanicity -> hh_income
urbanicity -> vote2020
urbanicity -> vote2022
urbanicity -> vote2024
vote2020 -> vote2022
vote2020 -> vote2024
vote2022 -> vote2024
}
'
dag_main <- dagitty(dag_main_txt)

# Each alternative adds one arrow to the main DAG
add_arrow <- function(txt, arrow) sub("}\\s*$", paste0(arrow, "\n}"), txt)
dag_alternate1 <- dagitty(add_arrow(dag_main_txt, "age_bins -> religiosity"))
dag_alternate2 <- dagitty(add_arrow(dag_main_txt, "state_abbreviation -> college_grad"))

# Markov-equivalent versions of the main DAG
equivalentDAGs(dag_main) |> walk(plot)
length(equivalentDAGs(dag_main))

# Independencies each DAG implies
impliedConditionalIndependencies(dag_main)
impliedConditionalIndependencies(dag_alternate1)
impliedConditionalIndependencies(dag_alternate2)

# Local tests: chi-squared test of each implied independence, using only the
# observed variables and treating every variable as categorical
run_local_tests <- function(dag) {
  vars <- setdiff(names(dag), latents(dag))
  dat_test <- na.omit(dat[, vars])
  dat_test[] <- lapply(dat_test, factor)
  localTests(dag, data = as.data.frame(dat_test), type = "cis.chisq")
}
run_local_tests(dag_main)
run_local_tests(dag_alternate1)
run_local_tests(dag_alternate2)

# Adjustment sets. Income: none exist, because unobserved variables (urbanicity,
# parental_ses) affect both income and the vote. Age: the empty set.
adjustmentSets(dag_main,       exposure = "hh_income", outcome = "vote2024")
adjustmentSets(dag_alternate1, exposure = "hh_income", outcome = "vote2024")
adjustmentSets(dag_alternate2, exposure = "hh_income", outcome = "vote2024")
adjustmentSets(dag_alternate2, exposure = "age_bins",  outcome = "vote2024")

# ---- 3. Model data ----------------------------------------------------------------
# Outcome with four unordered categories; "home" (stayed home) is the reference.
# K and the other minor candidates are merged into "other".
age_levels <- c("18-24", "25-34", "35-44", "45-54", "55-64", "65+")

dat_m <- dat |>
  filter(!is.na(vote2024), !is.na(age_bins)) |>
  mutate(
    vote2024 = fct_recode(factor(vote2024), home = "stay home"),
    vote2024 = fct_other(vote2024, keep = c("home", "D", "R"), other_level = "other"),
    vote2024 = fct_relevel(vote2024, "home"),
    age_f    = factor(age_bins, levels = age_levels),  # unordered: effects are differences from 18-24
    age_num  = as.integer(age_f) - 1L                  # 0 = 18-24, ..., 5 = 65+
  )
stopifnot(!anyNA(dat_m$age_f))   # stops if an age label does not match age_levels
count(dat_m, vote2024)

# ---- 4. Priors and prior predictive check ---------------------------------------
# A categorical model has one linear predictor per non-reference category
# (log-odds of D, R and other relative to home), so priors are set per category.
dpars <- paste0("mu", levels(dat_m$vote2024)[-1])   # "muD" "muR" "muother"

# normal(0, 1.5) on every intercept, and the given prior on the age effects
cat_priors <- function(b_prior) {
  Reduce(`+`, lapply(dpars, \(d)
                     prior_string("normal(0, 1.5)", class = "Intercept", dpar = d) +
                       prior_string(b_prior, class = "b", dpar = d)
  ))
}
# b_cat:     each b is a full difference from 18-24          -> normal(0, 1)
# b_lin:     each b is the change per step between age bins  -> normal(0, 0.5)
# b_skeptic: as b_cat, but pulled towards no age differences -> normal(0, 0.25)

# Prior predictive check: simulate outcome counts from the priors alone
b_cat_prior <- brm(
  vote2024 ~ 1 + age_f,
  data = dat_m, family = categorical(),
  prior = cat_priors("normal(0, 1)"),
  sample_prior = "only",
  seed = 46, refresh = 0
)
pp_check(b_cat_prior, type = "bars", ndraws = 50) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))

# ---- 5. Initial models ---------------------------------------------------------------
# b_cat: each age bin has its own vote probabilities
b_cat <- brm(
  vote2024 ~ 1 + age_f,
  data = dat_m, family = categorical(),
  prior = cat_priors("normal(0, 1)"),
  iter = 2000, warmup = 1000, chains = 4, cores = 4,
  seed = 46, refresh = 0, file = "fits/b_cat"
)

# b_lin: the log-odds change by the same amount at every step up in age
b_lin <- brm(
  vote2024 ~ 1 + age_num,
  data = dat_m, family = categorical(),
  prior = cat_priors("normal(0, 0.5)"),
  iter = 2000, warmup = 1000, chains = 4, cores = 4,
  seed = 46, refresh = 0, file = "fits/b_lin"
)

# b_skeptic: same formula as b_cat, with a sceptical prior on the age effects
b_skeptic <- brm(
  vote2024 ~ 1 + age_f,
  data = dat_m, family = categorical(),
  prior = cat_priors("normal(0, 0.25)"),
  iter = 2000, warmup = 1000, chains = 4, cores = 4,
  seed = 46, refresh = 0, file = "fits/b_skeptic"
)

# ---- 6. Diagnostics and posterior predictive checks ------------------------------
diag_row <- function(fit) {
  s <- posterior::summarise_draws(as_draws_df(fit), "rhat", "ess_bulk", "ess_tail")
  tibble(
    divergences  = sum(subset(nuts_params(fit), Parameter == "divergent__")$Value),
    max_rhat     = max(s$rhat, na.rm = TRUE),      # want < 1.01
    min_ess_bulk = min(s$ess_bulk, na.rm = TRUE),  # want > 400
    min_ess_tail = min(s$ess_tail, na.rm = TRUE)   # want > 400
  )
}
bind_rows(b_cat = diag_row(b_cat), b_lin = diag_row(b_lin),
          b_skeptic = diag_row(b_skeptic), .id = "model")

summary(b_cat, prob = 0.9)

mcmc_plot(b_cat, type = "trace")
mcmc_plot(b_lin, type = "trace")
mcmc_plot(b_skeptic, type = "trace")

# Observed vs simulated votes within each age bin
pp_check(b_cat, type = "bars_grouped", group = "age_f", ndraws = 100) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))
pp_check(b_lin, type = "bars_grouped", group = "age_f", ndraws = 100) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))
pp_check(b_skeptic, type = "bars_grouped", group = "age_f", ndraws = 100) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))

# ---- 7. Model comparison (LOO) ---------------------------------------------------
b_cat     <- add_criterion(b_cat, "loo")
b_lin     <- add_criterion(b_lin, "loo")
b_skeptic <- add_criterion(b_skeptic, "loo")
loo_compare(b_cat, b_lin, b_skeptic, criterion = "loo")

# Pareto k diagnostics for each model
loo(b_cat)
loo(b_lin)
loo(b_skeptic)

# ---- 8. Effects of age on the probability scale --------------------------------
# The adjustment set is empty, so the predicted probability in each age bin is
# already P(vote | do(age bin)); no averaging over other variables is needed.
nd <- tibble(age_f = factor(age_levels, levels = age_levels),
             age_num = seq_along(age_levels) - 1L)

# Change in the probability of each outcome between two age bins (default: 65+ minus 18-24)
age_contrast <- function(fit, from = 1, to = length(age_levels)) {
  ep <- posterior_epred(fit, newdata = nd)   # draws x age bins x outcomes
  d  <- ep[, to, ] - ep[, from, ]
  colnames(d) <- levels(dat_m$vote2024)
  as_tibble(d) |>
    pivot_longer(everything(), names_to = "category", values_to = "diff") |>
    group_by(category) |>
    summarise(
      mean = mean(diff),
      q5   = quantile(diff, 0.05),
      q95  = quantile(diff, 0.95),
      mcse = posterior::mcse_mean(matrix(diff, ncol = 4))  # one column per chain
    )
}

age_contrast(b_cat)
age_contrast(b_lin)
age_contrast(b_skeptic)

# ---- 9. b_cat written in Stan, compared with brms --------------------------------
# For reference: the Stan code brms generates for b_cat
stancode(
  vote2024 ~ 1 + age_f,
  data = dat_m, family = categorical(),
  prior = cat_priors("normal(0, 1)")
)

# Data for the hand-written model (Appendix B)
X <- model.matrix(~ age_f, data = dat_m)[, -1, drop = FALSE]   # age dummies, 18-24 as reference
stan_data <- list(
  N = nrow(dat_m),
  K = nlevels(dat_m$vote2024),
  P = ncol(X),
  y = as.integer(dat_m$vote2024),
  X = X
)

mod <- cmdstan_model("b_cat.stan")

# Fit once and save the chains; later runs reload them instead of refitting
stan_dir <- "fits/stan_csv"
dir.create(stan_dir, recursive = TRUE, showWarnings = FALSE)
stan_files <- list.files(stan_dir, pattern = "\\.csv$", full.names = TRUE)
if (length(stan_files) == 0) {
  fit <- mod$sample(
    data = stan_data, chains = 4, parallel_chains = 4,
    iter_warmup = 1000, iter_sampling = 1000, seed = 46, refresh = 0,
    output_dir = stan_dir
  )
} else {
  fit <- as_cmdstan_fit(stan_files)
}

fit$diagnostic_summary()

# Posterior summary, labelled by option (k) and age term (j)
opts <- levels(dat_m$vote2024)[-1]          # "D", "R", "other"
bins <- sub("^age_f", "", colnames(X))      # "25-34", ..., "65+"
ref  <- levels(dat_m$age_f)[1]              # "18-24"

s <- fit$summary(
  variables = c("alpha_0", "beta"),
  "mean", "mcse_mean", ~quantile2(.x, probs = c(0.05, 0.95)),
  "rhat", "ess_bulk", "ess_tail"
)
idx <- strsplit(sub(".*\\[(.*)\\]", "\\1", s$variable), ",")   # "1" or c("1", "1")
s <- s |>
  mutate(
    k      = sapply(idx, \(p) as.integer(p[length(p)])),     # 1 = D, 2 = R, 3 = other
    j      = sapply(idx, \(p) if (length(p) == 2) as.integer(p[1]) else NA_integer_),
    option = opts[k],
    term   = ifelse(is.na(j), paste0("Intercept (", ref, ")"), bins[j])
  )

# Estimates, one column per option, and the worst diagnostics
s |>
  mutate(est = sprintf("%.2f [%.2f, %.2f]", mean, q5, q95)) |>
  select(term, option, est) |>
  pivot_wider(names_from = option, values_from = est) |>
  knitr::kable()

s |>
  summarise(max_rhat = max(rhat), min_ess_bulk = min(ess_bulk), min_ess_tail = min(ess_tail))

# Posterior predictive checks from the Stan model's y_rep
y_rep <- fit$draws("y_rep", format = "matrix")   # draws x personas
y_obs <- stan_data$y                             # observed votes as 1-4

ppc_bars(y_obs, y_rep[1:50, ]) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))
ppc_bars_grouped(y_obs, y_rep[1:100, ], group = dat_m$age_f) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))

# brms estimates for b_cat, numbered the same way as the Stan output
brms_tab <- fixef(b_cat, probs = c(0.05, 0.95)) |>
  as.data.frame() |>
  rownames_to_column("brms_name") |>
  mutate(
    option = sub("^mu([^_]+)_.*", "\\1", brms_name),
    is_int = grepl("_Intercept$", brms_name)
  ) |>
  group_by(option) |>
  mutate(j = ifelse(is_int, NA_integer_, cumsum(!is_int))) |>
  ungroup()

# Stan and brms side by side
comp <- s |>
  select(option, term, j, stan_mean = mean, stan_q5 = q5, stan_q95 = q95, mcse_mean) |>
  left_join(
    brms_tab |>
      select(option, j, brms_name, brms_mean = Estimate, brms_q5 = Q5, brms_q95 = Q95),
    by = c("option", "j")
  ) |>
  mutate(
    diff         = stan_mean - brms_mean,
    diff_in_mcse = diff / mcse_mean
  )

# Safety check: each age row is matched to the brms term for the same age group
age_rows <- !is.na(comp$j)
stopifnot(
  !anyNA(comp$brms_mean),
  all(gsub("\\D", "", comp$term[age_rows]) ==
        gsub("\\D", "", sub(".*age_f", "", comp$brms_name[age_rows])))
)

comp |>
  summarise(max_abs_diff = max(abs(diff)), max_abs_diff_in_mcse = max(abs(diff_in_mcse)))

comp |>
  transmute(
    option, term,
    Stan = sprintf("%.2f [%.2f, %.2f]", stan_mean, stan_q5, stan_q95),
    brms = sprintf("%.2f [%.2f, %.2f]", brms_mean, brms_q5, brms_q95),
    difference = round(diff, 3)
  ) |>
  knitr::kable()

# Key estimate from the Stan fit: change in P(R) from 18-24 to 65+.
# Home is the reference (log-odds 0), so it contributes exp(0) = 1.
d <- fit$draws(c("alpha_0", "beta"), format = "draws_df")
p_R <- function(eD, eR, eO) exp(eR) / (1 + exp(eD) + exp(eR) + exp(eO))

p_young <- p_R(d$`alpha_0[1]`, d$`alpha_0[2]`, d$`alpha_0[3]`)
p_old   <- p_R(d$`alpha_0[1]` + d$`beta[5,1]`,
               d$`alpha_0[2]` + d$`beta[5,2]`,
               d$`alpha_0[3]` + d$`beta[5,3]`)
key <- p_old - p_young

key_chains <- matrix(key, ncol = 4)   # one column per chain, for the MCSE
c(mean = mean(key),
  quantile(key, c(0.05, 0.95)),
  mcse = posterior::mcse_mean(key_chains),
  ess  = posterior::ess_bulk(key_chains))

# ---- 10. Fake-data check ----------------------------------------------------------
# Simulate votes from b_cat with known parameters (same personas and age bins
# as the real data), refit the Stan model, and check that the values come back.
alpha_true <- c(D = log(1.5), R = log(1), other = log(0.15))

beta_true <- cbind(
  D     = log(c(0.9, 0.7, 0.6, 0.5, 0.4)),
  R     = log(c(1.1, 1.4, 1.5, 1.5, 1.6)),
  other = log(c(1,   1,   1,   1,   1))
)
rownames(beta_true) <- c("25-34", "35-44", "45-54", "55-64", "65+")
beta_true   # matches the parameter table in the portfolio

set.seed(2026)
lin    <- X %*% beta_true + matrix(alpha_true, nrow(X), 3, byrow = TRUE)
eta    <- cbind(0, lin)
prob   <- exp(eta) / rowSums(exp(eta))
y_fake <- apply(prob, 1, \(p) sample.int(4, 1, prob = p))

round(prop.table(table(dat_m$age_f, y_fake), 1), 2)

fake_data   <- stan_data
fake_data$y <- y_fake

fake_dir   <- "fits/stan_csv_fake"
dir.create(fake_dir, recursive = TRUE, showWarnings = FALSE)
fake_files <- list.files(fake_dir, pattern = "\\.csv$", full.names = TRUE)

if (length(fake_files) == 0) {
  fit_fake <- mod$sample(
    data = fake_data, chains = 4, parallel_chains = 4,
    iter_warmup = 1000, iter_sampling = 1000, seed = 46, refresh = 0,
    output_dir = fake_dir
  )
} else {
  fit_fake <- as_cmdstan_fit(fake_files)
}

fit_fake$diagnostic_summary()

truth <- c(alpha_true, as.vector(beta_true))

labels <- tibble(
  option = c("D", "R", "other", rep(c("D", "R", "other"), each = 5)),
  term   = c(rep("Intercept (18-24)", 3), rep(rownames(beta_true), times = 3))
)

rec <- fit_fake$summary(
  c("alpha_0", "beta"), "mean",
  ~posterior::quantile2(.x, probs = c(0.05, 0.95)),
  "rhat", "ess_bulk", "ess_tail"
) |>
  mutate(true = truth, covered = q5 <= true & true <= q95)

rec <- bind_cols(labels, rec)

print(rec, n = Inf, width = Inf)
sum(rec$covered)   # how many of the 18 intervals contain the true value

# Plots: estimates against the true values, and estimation errors
# Order of the rows and panels
term_levels <- c("Intercept (18-24)", "25-34", "35-44", "45-54", "55-64", "65+")
rec_plot <- rec |>
  mutate(
    term   = factor(term, levels = rev(term_levels)),   # intercept at the top
    option = factor(option, levels = c("D", "R", "other"))
  )

est_lab  <- "Estimate (mean and 90% interval)"
true_lab <- "True value you chose"

# Plot 1: estimates next to the true values
p_recovery <- ggplot(rec_plot, aes(y = term)) +
  geom_vline(xintercept = 0, colour = "grey80", linewidth = 0.4) +
  geom_linerange(aes(xmin = q5, xmax = q95), colour = "#257de0",
                 linewidth = 0.9, show.legend = FALSE) +
  geom_point(aes(x = mean, colour = est_lab, shape = est_lab), size = 2.4) +
  geom_point(aes(x = true, colour = true_lab, shape = true_lab),
             size = 3, stroke = 1.2) +
  scale_colour_manual(NULL, values = setNames(c("#257de0", "#f47230"),
                                              c(est_lab, true_lab))) +
  scale_shape_manual(NULL, values = setNames(c(16, 4), c(est_lab, true_lab))) +
  facet_wrap(~ option, scales = "free_x") +
  labs(
    title = "Fake-data check: estimates against the true values",
    subtitle = "Log-odds of each option vs. staying home; age rows are differences from 18-24",
    x = "Log-odds", y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "top",
    legend.justification = "left",
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", hjust = 0),
    panel.spacing.x = unit(2, "lines")
  )

# Plot 2: how far each estimate is from the truth
p_error <- rec_plot |>
  mutate(err = mean - true, err_lo = q5 - true, err_hi = q95 - true) |>
  ggplot(aes(x = err, y = term)) +
  geom_vline(xintercept = 0, colour = "grey40", linewidth = 0.5,
             linetype = "dashed") +
  geom_linerange(aes(xmin = err_lo, xmax = err_hi), colour = "#257de0",
                 linewidth = 0.9) +
  geom_point(colour = "#257de0", size = 2.4) +
  facet_wrap(~ option) +
  labs(
    title = "All 18 true values fall inside their 90% intervals",
    subtitle = "Estimate minus true value; an interval crossing the dashed line means the value was recovered",
    x = "Estimate minus true value (log-odds)", y = NULL
  ) +
  theme_minimal(base_size = 12) +
  theme(
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", hjust = 0),
    panel.spacing.x = unit(2, "lines")
  )

p_recovery
p_error

# ---- Software versions ------------------------------------------------------------
sessionInfo()