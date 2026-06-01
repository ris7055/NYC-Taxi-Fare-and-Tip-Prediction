library(data.table)
library(caret)

# caret automatically calls glmnet and rpart backends internally when training
required_packages <- c("data.table", "caret", "glmnet", "rpart")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if (length(new_packages)) {
  install.packages(new_packages, repos = "https://cloud.r-project.org")
}

# Load the ingestion output
file <- "data/processed_data/nyc_taxi_sample_1percent.csv"
if (!file.exists(file)) {
  stop("Error: '", file, "' not found. Execute the ingestion script first.")
}
dt <- fread(file)

# Model bundle path (directory created if missing)
model_dir <- file.path("model", "fare_pred_model")
model_path <- file.path(model_dir, "fare_pred_model.rds")
if (!dir.exists(model_dir)) {
  dir.create(model_dir, recursive = TRUE)
}

# Explicit feature filter containing variables known at booking stage
relevant_cols <- c(
  "PULocationID", "DOLocationID", "tpep_pickup_datetime", 
  "trip_distance", "RatecodeID", "passenger_count", "is_holiday", "fare_amount"
)
dt <- dt[, ..relevant_cols]

# =========================================================================
# FEATURE ENGINEERING
# =========================================================================
if ("tpep_pickup_datetime" %in% names(dt)) {
  dt[, pickup_dt := as.POSIXct(tpep_pickup_datetime, tz = "UTC")]
  dt[, pickup_hour := as.numeric(format(pickup_dt, "%H"))]
  dt[, day_of_week := as.numeric(format(pickup_dt, "%u"))]
} else {
  stop("Error: tpep_pickup_datetime column missing from file source.")
}

# Map categorical codes to factors so caret expands them to dummy matrix layouts
dt[, PULocationID := as.factor(PULocationID)]
dt[, DOLocationID := as.factor(DOLocationID)]
dt[, RatecodeID   := as.factor(RatecodeID)]
dt[, is_holiday   := as.numeric(is_holiday)]

# Strip out raw datetimes to completely insulate against matrix conversions failures
dt[, c("tpep_pickup_datetime", "pickup_dt") := NULL]
dt <- na.omit(dt)

# =========================================================================
# VALIDATION SPLIT & DUMMY ENCODING (ONE-HOT)
# =========================================================================
set.seed(42)
train_idx <- createDataPartition(dt$fare_amount, p = 0.8, list = FALSE)

train_df <- dt[train_idx, ]
test_df  <- dt[-train_idx, ]

y_train <- train_df$fare_amount
y_test  <- test_df$fare_amount

model_bundle <- NULL
if (file.exists(model_path)) {
  cat("Loading existing model bundle...\n")
  model_bundle <- readRDS(model_path)
  dummies <- model_bundle$dummies
  model_ridge <- model_bundle$models$ridge
  model_lasso <- model_bundle$models$lasso
  model_tree  <- model_bundle$models$tree
} else {
  # Expand categoricals using caret's formula engine
  dummies <- dummyVars(fare_amount ~ ., data = train_df)

  X_train_mat <- predict(dummies, newdata = train_df)
  X_test_mat  <- predict(dummies, newdata = test_df)

  # =========================================================================
  # MODEL TRAINING WITH HYPERPARAMETER TUNING
  # =========================================================================
  cat("=== TRAINING AND TUNING MODELS ===\n")
  cv_control <- trainControl(method = "cv", number = 3)

  cat("Tuning Ridge Regression (L2 Penalty)...\n")
  ridge_grid <- expand.grid(alpha = 0, lambda = c(0.01, 0.1, 1, 10))
  model_ridge <- train(x = X_train_mat, y = y_train, method = "glmnet", tuneGrid = ridge_grid, trControl = cv_control)

  cat("Tuning Lasso Regression (L1 Penalty)...\n")
  lasso_grid <- expand.grid(alpha = 1, lambda = c(0.001, 0.01, 0.1, 1))
  model_lasso <- train(x = X_train_mat, y = y_train, method = "glmnet", tuneGrid = lasso_grid, trControl = cv_control)

  cat("Tuning Decision Tree (Complexity Parameter)...\n")
  tree_grid <- expand.grid(cp = c(0.001, 0.01, 0.05))
  model_tree <- train(x = X_train_mat, y = y_train, method = "rpart", tuneGrid = tree_grid, trControl = cv_control)

  model_bundle <- list(
    models = list(ridge = model_ridge, lasso = model_lasso, tree = model_tree),
    dummies = dummies
  )
  saveRDS(model_bundle, model_path)
  cat("Model bundle saved to: ", model_path, "\n")
}

if (!exists("X_test_mat")) {
  X_train_mat <- predict(dummies, newdata = train_df)
  X_test_mat  <- predict(dummies, newdata = test_df)
}

preds_ridge <- predict(model_ridge, newdata = X_test_mat)
preds_lasso <- predict(model_lasso, newdata = X_test_mat)
preds_tree  <- predict(model_tree, newdata = X_test_mat)

# =========================================================================
# EVALUATION METRICS SUMMARY
# =========================================================================
calc_metrics <- function(preds, actual, model_name) {
  mae  <- mean(abs(preds - actual))
  rmse <- sqrt(mean((preds - actual)^2))
  r2   <- cor(preds, actual)^2
  return(data.frame(
    Model = model_name, 
    MAE   = paste0("$", round(mae, 2)), 
    RMSE  = paste0("$", round(rmse, 2)), 
    R2    = round(r2, 4)
  ))
}

summary_table <- rbind(
  calc_metrics(preds_ridge, y_test, "Ridge Regression"),
  calc_metrics(preds_lasso, y_test, "Lasso Regression"),
  calc_metrics(preds_tree, y_test, "Decision Tree (rpart)")
)

cat("\n=== FINAL MODEL PERFORMANCE SUMMARY ===\n")
print(summary_table)