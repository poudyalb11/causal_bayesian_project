// =============================================================================
// b_cat written directly in Stan (b_cat.stan)
// Categorical model of the 2024 vote with age bins as the only predictor.
//
// Same likelihood and priors as the brms model b_cat: "home" is the reference
// option, alpha ~ normal(0, 1.5) on the intercepts and beta ~ normal(0, 1) on
// the age effects. .
// =============================================================================

data {
  int<lower=1> N;                      // number of respondents
  int<lower=2> K;                      // number of vote options (4)
  int<lower=1> P;                      // number of age-bin dummy columns
  array[N] int<lower=1, upper=K> y;    // vote: 1 = home, 2 = D, 3 = R, 4 = other
  matrix[N, P] X;                      // age-bin dummies (18-24 is the reference)
}

transformed data {
  // Centre the dummies, as brms does, so that the prior on alpha
  // refers to a respondent with the average value of every dummy column.
  vector[P] means_X;
  matrix[N, P] Xc;
  for (j in 1:P) {
    means_X[j] = mean(col(X, j));
  }
  Xc = X - rep_matrix(means_X', N);
}

parameters {
  vector[K - 1] alpha;                 // intercepts for D, R, other (vs home)
  matrix[P, K - 1] beta;               // age effects: one column per option
}

model {
  // One linear predictor per person and non-reference option
  matrix[N, K - 1] eta = Xc * beta + rep_matrix(alpha', N);
  alpha ~ normal(0, 1.5);
  to_vector(beta) ~ normal(0, 1);
  for (i in 1:N) {
    y[i] ~ categorical_logit(append_row(0, eta[i]'));
  }
}

generated quantities {
  // Intercepts for the uncentred dummies (the 18-24 group), comparable to
  // b_muD_Intercept, b_muR_Intercept and b_muother_Intercept in brms
  vector[K - 1] alpha_0 = alpha - beta' * means_X;
  vector[N] log_lik;                   // pointwise log-likelihood
  array[N] int y_rep;                  // replicated votes for posterior predictive checks
  for (i in 1:N) {
    vector[K] eta_i = append_row(0, (Xc[i] * beta)' + alpha);
    log_lik[i] = categorical_logit_lpmf(y[i] | eta_i);
    y_rep[i] = categorical_logit_rng(eta_i);
  }
}
