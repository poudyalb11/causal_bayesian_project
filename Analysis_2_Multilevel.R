# =============================================================================
# Analysis 2: Multi-level model (b_state)
# Total effect of age on the 2024 vote, with varying state intercepts
#
# Can be run after sections 1, 3 and 4 of the first script, which create dat_m, dpars and
# cat_priors(). b_cat is loaded from fits/b_cat.rds.
#
# Why this is still a total-effect model: age has no causes in the DAG, so its
# adjustment set is empty. State enters only as a grouping variable. Assumption:
# age does not cause which state a persona lives in, so holding state fixed
# leaves the effect of age unchanged.
# =============================================================================

library(tidyverse)
library(brms)
dir.create("fits", showWarnings = FALSE)

# ---- 1. Add state -------------------------------------------------------------
dat_m <- dat_m |>
  mutate(state = factor(state_abbreviation)) |>
  filter(!is.na(state)) |>
  mutate(state = droplevels(state))

n_distinct(dat_m$state)                              # number of states
count(dat_m, state, sort = TRUE) |> print(n = Inf)   # personas per state

cats            <- levels(dat_m$vote2024)            # "home" "D" "R" "other"
age_levels_used <- levels(dat_m$age_f)
young           <- first(age_levels_used)            # 18-24
old             <- last(age_levels_used)             # 65+

# ---- 2. Priors ----------------------------------------------------------------
# Same intercept and age priors as b_cat, plus a prior on the state SD
# for each equation (muD, muR, muother). normal(0, 0.5) on an SD is
# automatically half-normal: most states within about 1 log-odds unit of each
# other, with room for larger differences if the data call for them.
sd_priors <- Reduce(`+`, lapply(dpars, \(d)
                                prior_string("normal(0, 0.5)", class = "sd", dpar = d)
))
ml_priors <- cat_priors("normal(0, 1)") + sd_priors

# ---- 3. Prior predictive check on state-level shares -------------------------
ml_prior <- brm(
  vote2024 ~ 1 + age_f + (1 | state),
  data = dat_m, family = categorical(),
  prior = ml_priors,
  sample_prior = "only",
  chains = 2, iter = 1000, seed = 46, refresh = 0
)

# Share of each state's personas choosing category k in one simulated dataset.
# posterior_predict() codes categories 1-4 in the order of levels(vote2024).
state_share <- function(yrep_row, k) tapply(yrep_row == k, dat_m$state, mean)

yrep_prior <- posterior_predict(ml_prior, ndraws = 100)   # draws x personas

prior_shares <- map_dfr(seq_along(cats), \(k) {
  s <- apply(yrep_prior, 1, state_share, k = k)           # states x draws
  tibble(category = cats[k], share = as.vector(s))
}) |>
  mutate(category = factor(category, levels = cats))

ggplot(prior_shares, aes(share)) +
  geom_histogram(binwidth = 0.02, fill = "grey", colour = "white") +
  facet_wrap(~ category) +
  labs(x = "Share of a state choosing this option, simulated from the priors",
       y = "Count", title = "Prior predictive check: state-level shares")

# How often does one option take more than 90% of a state? Want this small.
prior_shares |>
  group_by(category) |>
  summarise(over_90 = mean(share > 0.9))

# ---- 4. Fit -------------------------------------------------------------------
# Takes longer than b_cat. adapt_delta = 0.95 reduces divergent transitions,
# which are more common in multilevel models.
# Careful: with file = ..., brms reloads the saved fit. Delete fits/b_state.rds
# if you change the model.
b_state <- brm(
  vote2024 ~ 1 + age_f + (1 | state),
  data = dat_m, family = categorical(),
  prior = ml_priors,
  iter = 2000, warmup = 1000, chains = 4, cores = 4,
  control = list(adapt_delta = 0.95),
  seed = 46, refresh = 0, file = "fits/b_state"
)

# ---- 5. Can we trust the chains? ---------------------------------------------
diag_row <- function(fit) {
  s <- posterior::summarise_draws(as_draws_df(fit), "rhat", "ess_bulk", "ess_tail")
  tibble(
    divergences  = sum(subset(nuts_params(fit), Parameter == "divergent__")$Value),
    max_rhat     = max(s$rhat, na.rm = TRUE),      # want < 1.01
    min_ess_bulk = min(s$ess_bulk, na.rm = TRUE),  # want > 400
    min_ess_tail = min(s$ess_tail, na.rm = TRUE)   # want > 400
  )
}
diag_row(b_state)

# The state SDs, sd(muD_Intercept) etc., are in the group-level section
summary(b_state, prob = 0.9)

# ---- 6. Posterior predictive checks ------------------------------------------
# (a) Same check as for b_cat: votes within each age bin
pp_check(b_state, type = "bars_grouped", group = "age_f", ndraws = 100) +
  scale_x_continuous(breaks = 1:4, labels = levels(dat_m$vote2024))
# (b) New check, for every outcome: can the model reproduce how much the
# states differ?
obs_share <- function(k) tapply(as.integer(dat_m$vote2024) == k, dat_m$state, mean)

state_ppc <- function(fit, ndraws = 500) {
  yrep <- posterior_predict(fit, newdata = dat_m, ndraws = ndraws)
  res <- map(seq_along(cats), \(k) {
    rep    <- apply(yrep, 1, state_share, k = k)      # states x draws
    obs    <- obs_share(k)[rownames(rep)]
    sd_rep <- apply(rep, 2, sd)                       # spread across states, per draw
    list(
      by_state = tibble(category = cats[k], state = rownames(rep), obs = obs,
                        lo = apply(rep, 1, quantile, 0.05),
                        hi = apply(rep, 1, quantile, 0.95)),
      spread   = tibble(category = cats[k],
                        sd_obs = sd(obs),
                        rep_q5 = quantile(sd_rep, 0.05),
                        rep_q95 = quantile(sd_rep, 0.95),
                        p = mean(sd_rep >= sd(obs)))  # near 0 or 1 means misfit
    )
  })
  list(by_state = map_dfr(res, "by_state"), spread = map_dfr(res, "spread"))
}

ppc_state <- state_ppc(b_state)

# Spread across states, observed vs replicated (the "county gap" check)
ppc_state$spread

# Share of states outside their 90% range: around 0.10 is what you'd expect
ppc_state$by_state |>
  group_by(category) |>
  summarise(outside_90 = mean(obs < lo | obs > hi))

# Observed state shares against the model's 90% range, one option at a time
plot_state_check <- function(ppc, option) {
  ppc$by_state |>
    filter(category == option) |>
    ggplot(aes(x = reorder(state, obs))) +
    geom_linerange(aes(ymin = lo, ymax = hi), colour = "grey50") +
    geom_point(aes(y = obs), colour = "#fa5577") +
    coord_flip() +
    labs(x = NULL, y = paste0("Share choosing '", option, "'"),
         title = "Observed (red) vs replicated 90% range, by state")
}
plot_state_check(ppc_state, "home")
plot_state_check(ppc_state, "R")

# Contrast: the same check on b_cat, which has no state term.
# If it fails here while b_state passes, that's the case for adding (1 | state).
b_cat   <- readRDS("fits/b_cat.rds")
ppc_cat <- state_ppc(b_cat)
ppc_cat$spread


# (c) Does the age pattern differ across states more than the model allows?
# (1 | state) assumes the same age effect in every state on the log-odds scale.
# If these checks fail, the next step is (1 + age_num | state).

# Grouped bars by age, for the five largest states (small states are too noisy)
big_states <- count(dat_m, state, sort = TRUE) |> slice_head(n = 5) |> pull(state)
for (s in big_states) {
  print(
    pp_check(b_state, type = "bars_grouped", group = "age_f", ndraws = 100,
             newdata = filter(dat_m, state == s)) +
      scale_x_continuous(breaks = 1:4, labels = cats) +
      ggtitle(s)
  )
}

# Age gap in each state: share choosing an option among 55+ minus among 18-34.
# Broader age groups and a minimum of 20 personas per group keep the noise down.
age_grp <- case_when(
  dat_m$age_f %in% age_levels_used[1:2] ~ "young",   # 18-24, 25-34
  dat_m$age_f %in% age_levels_used[5:6] ~ "old"      # 55-64, 65+
)
grp_counts <- table(dat_m$state, factor(age_grp, levels = c("young", "old")))
keep <- rownames(grp_counts)[grp_counts[, "young"] >= 20 & grp_counts[, "old"] >= 20]
length(keep)   # number of states in the check

state_age_gap <- function(y, k) {
  in_k  <- y == k
  is_o  <- age_grp %in% "old"
  is_y  <- age_grp %in% "young"
  old   <- tapply(in_k[is_o], dat_m$state[is_o], mean)
  young <- tapply(in_k[is_y], dat_m$state[is_y], mean)
  (old - young)[keep]
}

y_obs     <- as.integer(dat_m$vote2024)
yrep_main <- posterior_predict(b_state, ndraws = 500)   # rows match dat_m

# Spread of the state age gaps: observed vs replicated, for every outcome
gap_check <- map_dfr(seq_along(cats), \(k) {
  obs_gap <- state_age_gap(y_obs, k)
  rep_sd  <- apply(yrep_main, 1, \(yr) sd(state_age_gap(yr, k)))
  tibble(category = cats[k],
         sd_obs  = sd(obs_gap),
         rep_q5  = quantile(rep_sd, 0.05),
         rep_q95 = quantile(rep_sd, 0.95),
         p       = mean(rep_sd >= sd(obs_gap)))   # near 0 or 1 means misfit
})
gap_check

# State-by-state age gaps against the model's 90% range, one option at a time
plot_gap_check <- function(option) {
  k    <- which(cats == option)
  reps <- apply(yrep_main, 1, state_age_gap, k = k)   # states x draws
  tibble(state = keep,
         obs   = state_age_gap(y_obs, k),
         lo    = apply(reps, 1, quantile, 0.05),
         hi    = apply(reps, 1, quantile, 0.95)) |>
    ggplot(aes(x = reorder(state, obs))) +
    geom_linerange(aes(ymin = lo, ymax = hi), colour = "grey50") +
    geom_point(aes(y = obs), colour = "#fa5577") +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "grey40") +
    coord_flip() +
    labs(x = NULL, y = paste0("Age gap in share choosing '", option, "' (55+ minus 18-34)"),
         title = "Observed (red) vs replicated 90% range, by state")
}
plot_gap_check("R")
plot_gap_check("home")
plot_gap_check("D")

# ---- 7. Total effect of age on the probability scale -------------------------
# Average the predictions over states, weighted by how many personas each state
# has, so the result describes the sample as a whole.
# (Named nd_state so it doesn't overwrite nd from Appendix A.)
state_n <- count(dat_m, state)
nd_state <- expand_grid(state = state_n$state, age_f = age_levels_used) |>
  mutate(age_f = factor(age_f, levels = age_levels_used))
w <- state_n$n[match(nd_state$state, state_n$state)]

ep <- posterior_epred(b_state, newdata = nd_state, ndraws = 1000)   # draws x rows x categories

# National probability of each outcome at one age bin, for every posterior draw
national_at <- function(age) {
  idx <- nd_state$age_f == age
  p <- apply(ep[, idx, , drop = FALSE], c(1, 3), \(x) sum(x * w[idx]) / sum(w[idx]))
  colnames(p) <- cats
  p                                                          # draws x categories
}

# Age profile: national probability of each outcome in every age bin
profile <- map_dfr(age_levels_used, \(a) {
  p <- national_at(a)
  tibble(age_f = a, category = cats,
         mean = colMeans(p),
         lo   = apply(p, 2, quantile, 0.05),
         hi   = apply(p, 2, quantile, 0.95))
}) |>
  mutate(age_f = factor(age_f, levels = age_levels_used))

ggplot(profile, aes(age_f, mean, colour = category, group = category)) +
  geom_line() +
  geom_pointrange(aes(ymin = lo, ymax = hi)) +
  labs(x = "Age group", y = "Probability, averaged over states", colour = NULL,
       title = "b_state: predicted vote by age (90% intervals)") +
  scale_colour_manual(values = c(home = "grey50", D = "#257de0",
                                 R = "#ec4647", other = "#00b894"),
                      breaks = c("home", "D", "R", "other"))


# The main contrast: oldest minus youngest bin, in percentage points
effect_state <- national_at(old) - national_at(young)

summarise_effect <- function(eff, model) {
  tibble(model = model, category = cats,
         effect_pts = 100 * colMeans(eff),
         lo         = 100 * apply(eff, 2, quantile, 0.05),
         hi         = 100 * apply(eff, 2, quantile, 0.95))
}

# ---- 8. Compare with b_cat (no state term) -------------------------------------
ep_cat <- posterior_epred(
  b_cat,
  newdata = tibble(age_f = factor(c(young, old), levels = age_levels_used)),
  ndraws = 1000
)
effect_cat <- ep_cat[, 2, ] - ep_cat[, 1, ]

bind_rows(summarise_effect(effect_cat, "b_cat"),
          summarise_effect(effect_state, "b_state")) |>
  arrange(factor(category, levels = cats), model)

# ---- 9. Optional: does state improve prediction? -----------------------------
# Not run for the portfolio. Memory-heavy with many rows. Both fits must use exactly the same rows, so
# skip this if b_cat was fitted on a subsample or before dropping missing states.
# b_state <- add_criterion(b_state, "loo")
# b_cat   <- add_criterion(b_cat, "loo")
# loo_compare(b_cat, b_state)
