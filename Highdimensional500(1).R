# Install required packages the first time
#install.packages(c("lme4", "REEMtree", "caTools", "LongituRF", "lqmm", "quantregForest", "xgboost", "purrr", "ald"), dependencies = TRUE)

# Load packages used
library(lme4)
library(REEMtree)
library(caTools)
library(LongituRF)
library(lqmm)
library(quantregForest)
library(xgboost)
library(purrr)
library(ald)

# Select one of the twelve intercept/error distribution combinations below.
# Standalone runs default to scenario 1; the orchestrator sets scenario_id explicitly.
if (!exists("scenario_id", inherits = TRUE)) {
  scenario_id <- 1
}

scenario_list <- list(
  list(intercept = "normal", error = list(dist = "normal")),
  list(intercept = "normal", error = list(dist = "ald", shape = 0.5)),
  list(intercept = "normal", error = list(dist = "t")),
  list(intercept = "normal", error = list(dist = "ald", shape = 0.25)),
  list(intercept = "normal", error = list(dist = "ald", shape = 0.75)),
  list(intercept = "normal", error = list(dist = "lognormal")),
  list(intercept = "ald", error = list(dist = "normal")),
  list(intercept = "ald", error = list(dist = "ald", shape = 0.5)),
  list(intercept = "ald", error = list(dist = "t")),
  list(intercept = "ald", error = list(dist = "ald", shape = 0.75)),
  list(intercept = "ald", error = list(dist = "ald", shape = 0.25)),
  list(intercept = "ald", error = list(dist = "lognormal"))
)


current_scenario <- scenario_list[[scenario_id]]

# Distributions
draw_random_intercept <- function(n, dist) {
  if (dist == "normal") return(rnorm(n, 0, 1))
  if (dist == "ald") {
    # ALD(p = 0.5) has variance 8 * sigma^2; this scale makes variance 1.
    return(ald::rALD(n, mu = 0, sigma = 1 / sqrt(8), p = 0.5))
  }
  stop("Unsupported intercept distribution: ", dist)
}

draw_error <- function(n, error_spec) {
  dist <- error_spec$dist
  if (dist == "normal") return(rnorm(n, 0, 1))
  if (dist == "ald") {
    shape <- error_spec$shape

    # Center and scale the ALD distribution to mean zero and variance one.
    ald_mean <- (1 - 2 * shape) / (shape * (1 - shape))
    ald_sd <- sqrt((1 - 2 * shape + 2 * shape^2) /
      (shape^2 * (1 - shape)^2))
    ald_draw <- ald::rALD(n, mu = 0, sigma = 1, p = shape)
    return((ald_draw - ald_mean) / ald_sd)
  }
  if (dist == "t") return(rt(n, df = 4) / sqrt(2))
  if (dist == "lognormal") {
    lognormal_mean <- exp(0.5)
    lognormal_sd <- sqrt((exp(1) - 1) * exp(1))
    return((rlnorm(n, meanlog = 0, sdlog = 1) - lognormal_mean) / lognormal_sd)
  }
  stop("Unsupported error distribution: ", dist)
}

# Match estimated subject effects back to prediction rows by subject ID.
expand_random_effect <- function(random_effect, id) {
  if (is.matrix(random_effect) || is.data.frame(random_effect)) {
    values <- random_effect[, 1]
  } else {
    values <- unlist(random_effect)
  }

  row_names <- rownames(random_effect)
  value_names <- names(values)

  if (is.null(row_names) && !is.null(value_names)) row_names <- value_names
  if (is.null(row_names)) {
    row_names <- as.character(seq_along(values))
  }

  row_names <- sub(".*:(.*)$", "\\1", row_names)
  lookup <- setNames(as.numeric(values), row_names)
  as.numeric(lookup[as.character(id)])
}
# Define number of replications and constants
r <- 100
n <- 500
m <- 6
p <- 0.8
tau <- 0.5
mtry <- 24/3
# Tune depth and learning rate on a validation timepoint, with early stopping for rounds.
xgb_tuning_grid <- expand.grid(
  max_depth = c(2L, 4L, 6L),
  learning_rate = c(0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20, 0.30)
)
xgb_max_rounds <- 300L
xgb_early_stopping_rounds <- 20L
# Derive row counts from the same time-based split used inside each iteration.
train_timepoints <- round(p * m)
train_n <- n * train_timepoints
test_n <- n * (m - train_timepoints)

# Generate covariates once so iterations compare models on the same subjects and predictors.
set.seed(53216)
ID <- rep(seq_len(n), each = m)
X1 <- rep(c(0, 1), each = m * n / 2, length.out = m * n)
X2 = rgamma(m*n, 30, 1) ##BMI averaged yet varied across the same subject
X3 = rep(1:m, length.out = m*n) ##timepoints
X4 = 0.25*X2+rnorm(m*n, mean = 0, sd = 1) ##correlated with X2
X5 = rt(m*n,10,0)
X6 = rnorm(m*n,10,5)
X7 = runif(m*n,5,10)
X8 = rt(m*n,25,5)
X9 = rnorm(n*m,100,20)
X10 = rchisq(n*m,15,5) 
X11 = cos(X7)+rnorm(m*n,mean=0,sd=1)
X12 = rlnorm(m*n,mean=0,sd=1)
Z_1 = runif(m*n, 0, 1) 
Z_2 = rnorm(m*n, mean = 30, sd = 4.2)
Z_3 = 2*Z_1 + rnorm(m*n, mean = 0, sd = 2) ##correlated with Z_1
Z_4 = log(Z_2)+rnorm(m*n, mean = 0, sd = 1) ##correlated with Z_2
Z_5 = rchisq(m*n,10,0)
Z_6 = rnorm(m*n, mean = 0, sd = 1)
Z_7 = rt(m*n,20,0)
Z_8 = rexp(m*n,12)  
Z_9 = Z_5+0.25*Z_6+rnorm(m*n, mean = 0, sd = 1)
Z_10 = 2*Z_1 +rnorm(m*n, mean = 0, sd = 2)
Z_11 = X5+2*X6+rnorm(m*n, mean = 0, sd = 1)
Z_12 = log(pmax(Z_9, .Machine$double.eps)) + runif(m*n,0,1)

# Keep a single explicit feature list to avoid accidentally including outcomes or IDs in ML inputs.
predictor_names <- c(
  paste0("X", 1:12),
  paste0("Z_", 1:12)
)

# Define the true fixed-effects coefficients in this order:
# intercept, X1-X12, Z_1-Z_12.
b = as.vector(c(10,5,3.5,1.25,5,7.5,2,-2.5,-0.25,
                1,4,8,6,4.2,-3,-0.25,2.5,1.75,4.25,-4,-1,1.5,-0.45,10,1.75))

# Construct the fixed-effects matrix in the same order as predictor_names.
fixed_predictors <- do.call(cbind, mget(predictor_names, envir = .GlobalEnv))
fixed_X <- cbind(1, fixed_predictors)

# Allocate test predictions
predict_LMM <- matrix(NA_real_, r, test_n)
predict_REEM <- matrix(NA_real_, r, test_n)
predict_ME <- matrix(NA_real_, r, test_n)
predict_QLMM <- matrix(NA_real_, r, test_n)
predict_QRF <- matrix(NA_real_, r, test_n)
predict_XGB <- matrix(NA_real_, r, test_n)

# Store one metric per iteration and model 
train_MSE <- matrix(NA_real_, r, 6)
test_MSE <- matrix(NA_real_, r, 6)
test_MAE <- matrix(NA_real_, r, 6)
fixed_RMSE <- matrix(NA_real_, r, 6)

xgb_selected_depth <- integer(r)
xgb_selected_learning_rate <- numeric(r)
xgb_selected_rounds <- integer(r)
xgb_validation_mae <- numeric(r)
xgb_selected_min_child_weight <- numeric(r)
xgb_selected_subsample <- numeric(r)
xgb_selected_colsample_bytree <- numeric(r)

fixed_effect_lmm <- matrix(NA_real_, r, length(predictor_names) + 1)
random_effect_lmm <- list()
random_effect_reem <- list()
random_effect_me <- list()
random_effect_qlmm <- list()

# Store fitted models for each iteration and model type
models_LMM <- list()
models_REEM <- list()
models_ME <- list()
models_QLMM <- list()
models_QRF <- list()
models_XGB <- list()

pc <- proc.time()

# Redraw subject effects and errors per iteration while holding the covariates fixed.
for (i in seq_len(r)) {
  u_i <- draw_random_intercept(n, current_scenario$intercept)
  u <- rep(u_i, each = m)
  e <- draw_error(n * m, current_scenario$error)

  # Construct the response from a named intercept plus the 24 simulated predictors.
Y <- as.vector(fixed_X %*% b + u + e)


data <- data.frame(
  Y,
  X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12,
  Z_1, Z_2, Z_3, Z_4, Z_5, Z_6, Z_7, Z_8, Z_9, Z_10, Z_11, Z_12,
  ID = factor(ID),
  Time = X3
)

  # Split by time within each subject, retaining the final timepoints as the test set.
  train <- subset(data, Time <= train_timepoints)
  test <- subset(data, Time > train_timepoints)

  # Retain known simulated components to assess fixed-part recovery on held-out rows.
  test_u <- u[data$Time > train_timepoints]
  test_e <- e[data$Time > train_timepoints]
  test_fixed_part <- test$Y - test_u - test_e

  cat(sprintf("Iteration: %d\n", i))
fixed_formula <- reformulate(
  termlabels = predictor_names,
  response = "Y"
)
lmm_formula <- as.formula(paste(
  deparse(fixed_formula, width.cutoff = 500),
  "+ (1 | ID)"
))
  models_LMM[[i]] <- lmer(
    lmm_formula,
    data = train,
    REML = TRUE
  )
  fixed_effect_lmm[i, ] <- fixef(models_LMM[[i]])
  random_effect_lmm[[i]] <- ranef(models_LMM[[i]])$ID
  predict_LMM[i, ] <- predict(models_LMM[[i]], newdata = test, allow.new.levels = FALSE)

  train_MSE[i, 1] <- mean(residuals(models_LMM[[i]])^2)

  # Fit RE-EM on training rows; pass one test subject ID per test row when predicting.
  models_REEM[[i]] <- REEMtree::REEMtree(
    fixed_formula,
    data = train,
    random = ~ 1 | ID
  )
  random_effect_reem[[i]] <- ranef.REEMtree(models_REEM[[i]])
  predict_REEM[i, ] <- predict.REEMtree(
    models_REEM[[i]],
    newdata = test,
    id = test$ID
  )
  train_MSE[i, 2] <- mean(models_REEM[[i]][["residuals"]]^2)

  # Prepare predictor columns for all forest/boosting models.
  train_X <- as.matrix(train[predictor_names])
  test_X <- as.matrix(test[predictor_names])
  train_ID <- as.integer(as.character(train$ID))
  test_ID <- as.integer(as.character(test$ID))

  # MERF 
  models_ME[[i]] <- MERF(
    X = train_X,
    Y = train$Y,
    id = train_ID,
    Z = matrix(1, nrow = nrow(train), ncol = 1),
    time = train_ID,
    sto = "none",
    mtry = mtry
  )
  random_effect_me[[i]] <- models_ME[[i]]$random_effects
  predict_ME[i, ] <- predict(
    models_ME[[i]],
    X = test_X,
    Y = test$Y,
    id = test_ID,
    Z = matrix(1, nrow = nrow(test), ncol = 1),
    time = test_ID
  )
  train_MSE[i, 3] <- models_ME[[i]]$forest$mse[models_ME[[i]]$forest$ntree]

  # Fit the median quantile mixed model
  models_QLMM[[i]] <- lqmm(
    fixed_formula,
    ~ 1,
    group = ID,
    data = train,
    tau = tau
  )
  random_effect_qlmm[[i]] <- ranef.lqmm(models_QLMM[[i]])
  predict_QLMM[i, ] <- predict(models_QLMM[[i]], newdata = test)
  train_MSE[i, 4] <- mean(resid(models_QLMM[[i]])^2)

  models_QRF[[i]] <- quantregForest(
    x = train_X,
    y = train$Y,
    keep.inbag = TRUE,
    mtry = mtry
  )
  predict_QRF[i, ] <- predict(models_QRF[[i]], newdata = test_X, what = tau)
  train_MSE[i, 5] <- models_QRF[[i]]$mse[models_QRF[[i]]$forest$ntree]

# 1. Temporal split for tuning (keeping held-out test timepoints untouched)
tuning_train <- subset(train, Time < train_timepoints)
tuning_valid <- subset(train, Time == train_timepoints)

dtrain_tuning <- xgb.DMatrix(
  data = as.matrix(tuning_train[predictor_names]),
  label = tuning_train$Y
)
dvalid_tuning <- xgb.DMatrix(
  data = as.matrix(tuning_valid[predictor_names]),
  label = tuning_valid$Y
)

eval_xgb_candidate <- function(lr, depth, min_child = 1, subsample = 1, colsample = 1) {
  params <- list(
    objective = "reg:quantileerror",
    quantile_alpha = tau, # 0.50
    tree_method = "hist",
    eval_metric = "mae",
    learning_rate = lr,
    max_depth = depth,
    min_child_weight = min_child,
    subsample = subsample,
    colsample_bytree = colsample
  )
  
  model <- xgb.train(
    params = params,
    data = dtrain_tuning,
    nrounds = xgb_max_rounds,
    evals = list(validation = dvalid_tuning),
    early_stopping_rounds = xgb_early_stopping_rounds,
    verbose = 0
  )
  
  log_df <- attr(model, "evaluation_log")
  val_col <- grep("validation.*mae", names(log_df), ignore.case = TRUE, value = TRUE)
  scores <- log_df[[val_col]]
  best_iter <- which.min(scores)
  
  list(
    score = scores[best_iter],
    rounds = best_iter
  )
}

# STEP 1: Isolate & Tune Learning Rate First (Default/Baseline Tree Structure)
lr_candidates <- sort(unique(xgb_tuning_grid$learning_rate)) 

best_step1_mae <- Inf
best_learning_rate <- NA_real_

for (lr in lr_candidates) {
  res <- eval_xgb_candidate(   
    lr = lr,
    depth = 6,
    min_child = 1,
    subsample = 1,
    colsample = 1
  )
  if (res$score < best_step1_mae) {
    best_step1_mae <- res$score
    best_learning_rate <- lr
  }
}

# Step 2: tune reduced tree parameter grid
step2_grid <- expand.grid(
  max_depth = c(2L, 4L, 6L),
  min_child_weight = c(1, 3, 5),
  subsample = c(0.8, 1.0),
  colsample_bytree = c(0.8, 1.0)
)

best_validation_mae <- Inf
best_depth <- NA_integer_
best_min_child_weight <- NA_real_
best_subsample <- NA_real_
best_colsample_bytree <- NA_real_
best_rounds <- NA_integer_

for (row in seq_len(nrow(step2_grid))) {
  res <- eval_xgb_candidate(
    lr = best_learning_rate,
    depth = step2_grid$max_depth[row],
    min_child = step2_grid$min_child_weight[row],
    subsample = step2_grid$subsample[row],
    colsample = step2_grid$colsample_bytree[row]
  )

  if (res$score < best_validation_mae) {
    best_validation_mae <- res$score
    best_depth <- step2_grid$max_depth[row]
    best_min_child_weight <- step2_grid$min_child_weight[row]
    best_subsample <- step2_grid$subsample[row]
    best_colsample_bytree <- step2_grid$colsample_bytree[row]
    best_rounds <- res$rounds
  }
}

# Store selected hyperparameters
xgb_selected_depth[i] <- best_depth
xgb_selected_learning_rate[i] <- best_learning_rate
xgb_selected_rounds[i] <- best_rounds
xgb_validation_mae[i] <- best_validation_mae
xgb_selected_min_child_weight[i] <- best_min_child_weight
xgb_selected_subsample[i] <- best_subsample
xgb_selected_colsample_bytree[i] <- best_colsample_bytree
  
# FINALIZE: Refit Selected Configuration on All Training Rows Before Testing
dtrain <- xgb.DMatrix(data = train_X, label = train$Y)
dtest <- xgb.DMatrix(data = test_X, label = test$Y)

xgb_params <- list(
  objective = "reg:quantileerror",
  quantile_alpha = tau,
  tree_method = "hist",
  eval_metric = "mae",
  learning_rate = best_learning_rate,
  max_depth = best_depth,
  min_child_weight = best_min_child_weight,
  subsample = best_subsample,
  colsample_bytree = best_colsample_bytree
)

models_XGB[[i]] <- xgb.train(
  params = xgb_params,
  data = dtrain,
  nrounds = best_rounds,
  verbose = 0
)

predict_XGB[i, ] <- predict(models_XGB[[i]], dtest)
train_XGB_pred <- predict(models_XGB[[i]], dtrain)
train_MSE[i, 6] <- mean((train$Y - train_XGB_pred)^2)

  # Keep predictions in model-name order 
  test_predictions <- list(
    predict_LMM[i, ],
    predict_REEM[i, ],
    predict_ME[i, ],
    predict_QLMM[i, ],
    predict_QRF[i, ],
    predict_XGB[i, ]
  )

  # Reduce over every held-out observation
  test_residual_vectors <- lapply(test_predictions, function(pred) test$Y - pred)
  test_MSE[i, ] <- vapply(test_residual_vectors, function(resid) mean(resid^2), numeric(1))
  test_MAE[i, ] <- vapply(test_residual_vectors, function(resid) mean(abs(resid)), numeric(1))

  # Remove estimated subject intercepts only for models that include random effects.
  re_lmm <- expand_random_effect(random_effect_lmm[[i]], test_ID)
  re_reem <- expand_random_effect(random_effect_reem[[i]], test_ID)
  re_me <- expand_random_effect(random_effect_me[[i]], test_ID)
  re_qlmm <- expand_random_effect(random_effect_qlmm[[i]], test_ID)

  # Compare fixed-part predictions with the simulated fixed component, excluding true u and error.
  fixed_rmse_predictions <- c(
    sqrt(mean((test_predictions[[1]] - re_lmm - test_fixed_part)^2)),
    sqrt(mean((test_predictions[[2]] - re_reem - test_fixed_part)^2)),
    sqrt(mean((test_predictions[[3]] - re_me - test_fixed_part)^2)),
    sqrt(mean((test_predictions[[4]] - re_qlmm - test_fixed_part)^2)),
    sqrt(mean((test_predictions[[5]] - test_fixed_part)^2)),
    sqrt(mean((test_predictions[[6]] - test_fixed_part)^2))
  )
  fixed_RMSE[i, ] <- fixed_rmse_predictions
}

# Summarize iteration-level test metrics and retain per-model fixed-effect distributions.
elapsed <- proc.time() - pc
model_names <- c("LMM", "REEM tree", "MERF", "QLMM", "QRF", "XGBoost quantile")

MSE_results <- t(vapply(seq_len(6), function(j) {
  unname(summary(test_MSE[, j]))
}, numeric(6)))
colnames(MSE_results) <- c("Min", "1st Qu", "Median", "Mean", "3rd Qu", "Max")
rownames(MSE_results) <- model_names

MAE_results <- t(vapply(seq_len(6), function(j) {
  unname(summary(test_MAE[, j]))
}, numeric(6)))
colnames(MAE_results) <- c("Min", "1st Qu", "Median", "Mean", "3rd Qu", "Max")
rownames(MAE_results) <- model_names

trainMSE_results <- colMeans(train_MSE)
names(trainMSE_results) <- model_names

fixedRMSE_results <- t(vapply(seq_len(6), function(j) {
  unname(summary(fixed_RMSE[, j]))
}, numeric(6)))
colnames(fixedRMSE_results) <- c("Min", "1st Qu", "Median", "Mean", "3rd Qu", "Max")
rownames(fixedRMSE_results) <- model_names

# Keep each iteration's model metrics 
iteration_metrics <- data.frame(
  Scenario = scenario_id,
  Iteration = rep(seq_len(r), times = length(model_names)),
  Model = rep(model_names, each = r),
  Train_MSE = as.vector(train_MSE),
  Test_MSE = as.vector(test_MSE),
  Test_MAE = as.vector(test_MAE),
  Fixed_RMSE = as.vector(fixed_RMSE),
  XGB_Max_Depth = ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_selected_depth, times = length(model_names)),
    NA_real_
  ),
  XGB_Learning_Rate = ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_selected_learning_rate, times = length(model_names)),
    NA_real_
  ),
  XGB_Rounds = ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_selected_rounds, times = length(model_names)),
    NA_real_
  ),
  XGB_Validation_MAE = ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_validation_mae, times = length(model_names)),
    NA_real_
  ),
  XGB_Min_Child_Weight= ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_selected_min_child_weight, times = length(model_names)),
    NA_real_
  ),
  XGB_Subsample=ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_selected_subsample, times = length(model_names)),
    NA_real_
  ),
  XGB_Colsample_ByTree=ifelse(
    rep(model_names == "XGBoost quantile", each = r),
    rep(xgb_selected_colsample_bytree, times = length(model_names)),
    NA_real_
  )
)


output_prefix <- sprintf("scenario%d_highdim_%d_%d",
                         scenario_id, n, m)
write.csv(t(as.matrix(MSE_results)), paste0(output_prefix, "_MSE_results.csv"), row.names = TRUE)
write.csv(fixedRMSE_results, paste0(output_prefix, "_fixedRMSE_results.csv"), row.names = TRUE)
write.csv(t(as.matrix(MAE_results)), paste0(output_prefix, "_MAE_results.csv"), row.names = TRUE)
write.csv(
  iteration_metrics,
  paste0(output_prefix, "_iteration_metrics.csv"),
  row.names = FALSE
)
