# ===============================================================
# CLASSIFICATION.R
# Target  : Predict tipping_level (No Tip / Low / Medium / High)
# Models  : Multinomial Logistic Regression | Random Forest | XGBoost
# ===============================================================

# ===============================================================
# LIBRARIES
# ===============================================================
packages <- c("readr", "dplyr", "tidyr", "ggplot2",
              "caret", "nnet", "ranger", "xgboost",
              "scales", "reshape2")

for (pkg in packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) install.packages(pkg)
  library(pkg, character.only = TRUE)
}

# ===============================================================
# LOAD DATA
# ===============================================================
df <- read_csv("taxi_cleaned.csv", show_col_types = FALSE)

cat("Loaded:", nrow(df), "rows,", ncol(df), "columns\n")

# ===============================================================
# RESTORE TYPES AFTER CSV ROUND-TRIP
# ===============================================================
df <- df %>%
  mutate(
    tipping_level      = factor(tipping_level,
                                levels = c("No Tip", "Low", "Medium", "High")),
    # NOTE: VendorID and store_and_fwd_flag removed here —
    # both columns were dropped during cleaning in Data Cleaning.R
    RatecodeID         = as.factor(RatecodeID),
    PU_Borough         = as.factor(PU_Borough),
    DO_Borough         = as.factor(DO_Borough),
    PU_service_zone    = as.factor(PU_service_zone),
    DO_service_zone    = as.factor(DO_service_zone),
    pickup_hour        = as.factor(pickup_hour),
    # Convert ordered factors to plain factors so model.matrix
    # uses dummy contrasts instead of polynomial contrasts
    pickup_day_of_week = factor(as.character(pickup_day_of_week)),
    pickup_month       = factor(as.character(pickup_month)),
    is_weekend         = as.factor(is_weekend),
    is_rush_hour       = as.factor(is_rush_hour)
  )

# ===============================================================
# CLASS DISTRIBUTION CHECK
# ===============================================================
class_dist <- as.data.frame(table(df$tipping_level)) %>%
  rename(Level = Var1, Count = Freq) %>%
  mutate(Percent = round(Count / sum(Count) * 100, 1))

cat("\nClass distribution:\n")
print(class_dist)
cat("Imbalance ratio (max/min):",
    round(max(class_dist$Count) / min(class_dist$Count), 2), "\n")

# ===============================================================
# FEATURE SELECTION
# ===============================================================

model_df <- df %>%
  select(
    tipping_level,
    trip_distance, fare_amount, trip_duration_mins,
    passenger_count, tolls_amount, congestion_surcharge, airport_fee,
    RatecodeID,
    PU_Borough, DO_Borough,
    PU_service_zone, DO_service_zone,
    pickup_hour, pickup_day_of_week, pickup_month,
    is_weekend, is_rush_hour
  ) %>%
  na.omit()

cat("\nModeling dataset:", nrow(model_df), "rows,",
    ncol(model_df) - 1, "features\n")

# ===============================================================
# TRAIN / TEST SPLIT  (80 / 20, stratified on target)
# ===============================================================
set.seed(42)

split_idx  <- createDataPartition(model_df$tipping_level, p = 0.8, list = FALSE)
train_data <- model_df[ split_idx, ]
test_data  <- model_df[-split_idx, ]

cat("Train rows:", nrow(train_data),
    "| Test rows:", nrow(test_data), "\n")

# ===============================================================
# IMBALANCE HANDLING — PER-SAMPLE WEIGHTS
# ===============================================================
# Each model handles class imbalance through its own native
# mechanism — no resampling is applied.
#
# MLR  : case weights passed to multinom() — scales each
#         observation's contribution to the log-likelihood.
# RF   : class.weights in ranger — adjusts bootstrap sampling
#         probability so minority classes are drawn more often.
# XGBoost : sample weights in xgb.DMatrix — scales gradient
#         contributions so minority-class errors matter more.
#
# All weights are inverse class frequency, normalised so the
# mean weight equals 1 (keeps the effective sample size stable).

compute_sample_weights <- function(y) {
  freq <- prop.table(table(y))
  w    <- as.numeric(1 / freq[as.character(y)])
  w / mean(w)
}

train_weights <- compute_sample_weights(train_data$tipping_level)

cat("\nSample weight summary by class:\n")
weight_summary <- tapply(train_weights, train_data$tipping_level, mean)
print(round(weight_summary, 2))

# ===============================================================
# HELPER — PRINT & RETURN EVALUATION METRICS
# ===============================================================
get_metrics <- function(actual, predicted, model_name) {
  cm      <- confusionMatrix(predicted, actual)
  acc     <- as.numeric(cm$overall["Accuracy"])
  macro_f1 <- mean(cm$byClass[, "F1"], na.rm = TRUE)

  cat(sprintf("\n=== %s ===\n", model_name))
  cat(sprintf("  Accuracy  : %.4f\n", acc))
  cat(sprintf("  Macro F1  : %.4f\n", macro_f1))
  cat("  Per-class F1:\n")
  print(round(cm$byClass[, "F1"], 4))

  list(cm = cm, accuracy = acc, macro_f1 = macro_f1, name = model_name)
}

# ===============================================================
# MODEL 1 — MULTINOMIAL LOGISTIC REGRESSION  (baseline)
# ===============================================================
# Parametric model — class weights scale each observation's
# contribution to the log-likelihood directly. This is more
# principled than resampling for a linear model because it
# adjusts the loss without distorting the feature distribution.
# ===============================================================
cat("\n--- Training: Multinomial Logistic Regression ---\n")

train_mlr <- train_data %>%
  mutate(PU_Borough = relevel(PU_Borough, ref = "Manhattan"),
         DO_Borough = relevel(DO_Borough, ref = "Manhattan"),
         RatecodeID = relevel(RatecodeID, ref = "1"))

test_mlr <- test_data %>%
  mutate(PU_Borough = relevel(PU_Borough, ref = "Manhattan"),
         DO_Borough = relevel(DO_Borough, ref = "Manhattan"),
         RatecodeID = relevel(RatecodeID, ref = "1"))

model_mlr <- multinom(
  tipping_level ~ .,
  data    = train_mlr,
  weights = train_weights,   # inverse-frequency case weights
  MaxNWts = 30000,
  maxit   = 300,
  trace   = FALSE
)

pred_mlr    <- predict(model_mlr, newdata = test_mlr)
results_mlr <- get_metrics(test_mlr$tipping_level, pred_mlr,
                            "Multinomial Logistic Regression")

# ===============================================================
# MODEL 2 — RANDOM FOREST  (bagging ensemble)
# ===============================================================
# class.weights is ranger's native mechanism — it adjusts the
# probability of each class being sampled during bootstrap,
# so minority classes appear in more trees. No resampling
# needed; the ensemble handles the rest.
# ===============================================================
cat("\n--- Training: Random Forest ---\n")

class_freq    <- prop.table(table(train_data$tipping_level))
class_weights <- as.numeric(1 / class_freq)
names(class_weights) <- names(class_freq)

model_rf <- ranger(
  tipping_level ~ .,
  data          = train_data,
  num.trees     = 500,
  mtry          = floor(sqrt(ncol(train_data) - 1)),
  importance    = "impurity",
  class.weights = class_weights,
  seed          = 42
)

pred_rf    <- predict(model_rf, data = test_data)$predictions
results_rf <- get_metrics(test_data$tipping_level, pred_rf, "Random Forest")

# ===============================================================
# MODEL 3 — XGBOOST  (gradient boosting ensemble)
# ===============================================================
# XGBoost has no native multiclass class-weight parameter, so
# per-sample weights are passed directly to xgb.DMatrix. This
# scales each observation's gradient contribution — the
# boosting algorithm then amplifies the signal from minority
# classes at the gradient level.
# ===============================================================
cat("\n--- Training: XGBoost ---\n")

encode_matrix <- function(data) {
  y   <- as.integer(data$tipping_level) - 1L
  X   <- data %>% select(-tipping_level)
  mat <- model.matrix(~ . - 1, data = X)
  list(X = mat, y = y)
}

train_enc <- encode_matrix(train_data)
test_enc  <- encode_matrix(test_data)

# Align columns — test set may miss levels seen only in train
train_cols      <- colnames(train_enc$X)
missing_in_test <- setdiff(train_cols, colnames(test_enc$X))

if (length(missing_in_test) > 0) {
  pad <- matrix(0, nrow = nrow(test_enc$X), ncol = length(missing_in_test),
                dimnames = list(NULL, missing_in_test))
  test_enc$X <- cbind(test_enc$X, pad)
}
test_enc$X <- test_enc$X[, train_cols, drop = FALSE]

# Pass sample weights to DMatrix — scales gradient contributions
dtrain <- xgb.DMatrix(data   = train_enc$X,
                      label  = train_enc$y,
                      weight = train_weights)
dtest  <- xgb.DMatrix(data  = test_enc$X,
                      label = test_enc$y)

n_classes <- nlevels(train_data$tipping_level)

xgb_params <- list(
  objective         = "multi:softmax",
  num_class         = n_classes,
  eval_metric       = "mlogloss",
  eta               = 0.1,
  max_depth         = 6,
  min_child_weight  = 5,
  subsample         = 0.8,
  colsample_bytree  = 0.8
)

model_xgb <- xgb.train(
  params                  = xgb_params,
  data                    = dtrain,
  nrounds                 = 500,
  watchlist               = list(train = dtrain, test = dtest),
  early_stopping_rounds   = 30,
  verbose                 = 0
)

cat("Best iteration:", model_xgb$best_iteration, "\n")

tip_levels   <- levels(train_data$tipping_level)
pred_xgb_raw <- predict(model_xgb, dtest)
pred_xgb     <- factor(tip_levels[pred_xgb_raw + 1], levels = tip_levels)

results_xgb <- get_metrics(test_data$tipping_level, pred_xgb, "XGBoost")

# ===============================================================
# MODEL COMPARISON TABLE
# ===============================================================
comparison <- data.frame(
  Model               = c("Multinomial Logistic Regression",
                           "Random Forest", "XGBoost"),
  Imbalance_Handling  = c("Case weights (log-likelihood)",
                           "Class weights (bootstrap sampling)",
                           "Sample weights (gradient scaling)"),
  Accuracy = round(c(results_mlr$accuracy,
                     results_rf$accuracy,
                     results_xgb$accuracy), 4),
  Macro_F1 = round(c(results_mlr$macro_f1,
                     results_rf$macro_f1,
                     results_xgb$macro_f1), 4)
)

cat("\n=== Model Comparison ===\n")
print(comparison)

best_model <- comparison$Model[which.max(comparison$Macro_F1)]
cat("\nBest model (Macro F1):", best_model, "\n")

# ===============================================================
# SAVE OUTPUTS
# ===============================================================
# Creates an outputs/ folder and saves:
#   - model_comparison.csv   : accuracy & F1 table
#   - metrics_summary.txt    : all console metrics
#   - plot_01 to plot_05.png : all 5 charts

dir.create("outputs", showWarnings = FALSE)

# -- Save comparison table --
write.csv(comparison, "outputs/model_comparison.csv", row.names = FALSE)
cat("\nSaved: outputs/model_comparison.csv\n")

# -- Save all console metrics to a text file --
sink("outputs/metrics_summary.txt")
cat("=== Classification Results — WQD7004 ===\n\n")

cat("Class Distribution:\n")
print(class_dist)

cat("\n--- Multinomial Logistic Regression ---\n")
print(results_mlr$cm)

cat("\n--- Random Forest ---\n")
print(results_rf$cm)

cat("\n--- XGBoost ---\n")
print(results_xgb$cm)

cat("\n=== Model Comparison ===\n")
print(comparison)
cat("\nBest model (Macro F1):", best_model, "\n")
sink()   # stop capturing — must call this to close the file
cat("Saved: outputs/metrics_summary.txt\n")

# ===============================================================
# VISUALISATION 1 — CONFUSION MATRIX HEATMAPS
# ===============================================================
plot_confusion_matrix <- function(cm_obj, title) {
  cm_df <- as.data.frame(cm_obj$table) %>%
    rename(Predicted = Prediction, Actual = Reference)

  ggplot(cm_df, aes(x = Actual, y = Predicted, fill = Freq)) +
    geom_tile(color = "white", linewidth = 0.8) +
    geom_text(aes(label = comma(Freq)), fontface = "bold", size = 4.5) +
    scale_fill_gradient(low = "#ecf0f1", high = "#2ecc71") +
    theme_minimal() +
    theme(
      plot.title   = element_text(face = "bold", size = 13),
      axis.title   = element_text(face = "bold", size = 11),
      legend.title = element_text(face = "bold"),
      axis.text    = element_text(size = 10)
    ) +
    labs(title = title, x = "Actual", y = "Predicted", fill = "Count")
}

p1 <- plot_confusion_matrix(results_mlr$cm,
                             "Confusion Matrix — Multinomial Logistic Regression")
p2 <- plot_confusion_matrix(results_rf$cm,
                             "Confusion Matrix — Random Forest")
p3 <- plot_confusion_matrix(results_xgb$cm,
                             "Confusion Matrix — XGBoost")
print(p1); print(p2); print(p3)

ggsave("outputs/plot_01_cm_mlr.png",  p1, width = 7, height = 5, dpi = 150)
ggsave("outputs/plot_02_cm_rf.png",   p2, width = 7, height = 5, dpi = 150)
ggsave("outputs/plot_03_cm_xgb.png",  p3, width = 7, height = 5, dpi = 150)

# ===============================================================
# VISUALISATION 2 — MODEL COMPARISON BAR CHART
# ===============================================================
comparison_long <- comparison %>%
  select(Model, Accuracy, Macro_F1) %>%
  pivot_longer(cols      = c(Accuracy, Macro_F1),
               names_to  = "Metric",
               values_to = "Score")

p4 <- ggplot(comparison_long,
             aes(x = reorder(Model, Score), y = Score, fill = Metric)) +
  geom_bar(stat = "identity", position = "dodge", color = "white") +
  geom_text(aes(label = round(Score, 3)),
            position = position_dodge(width = 0.9),
            vjust = -0.35, fontface = "bold", size = 3.5) +
  scale_fill_manual(values = c("Accuracy" = "#3498db", "Macro_F1" = "#2ecc71")) +
  scale_y_continuous(limits = c(0, 1.05),
                     labels = percent_format(accuracy = 1)) +
  coord_flip() +
  theme_minimal() +
  theme(
    plot.title   = element_text(face = "bold", size = 13),
    axis.title   = element_text(face = "bold", size = 11),
    legend.title = element_text(face = "bold")
  ) +
  labs(title = "Model Comparison — Accuracy and Macro F1",
       x = "Model", y = "Score", fill = "Metric")

print(p4)
ggsave("outputs/plot_04_model_comparison.png", p4, width = 9, height = 5, dpi = 150)

# ===============================================================
# VISUALISATION 3 — FEATURE IMPORTANCE: RANDOM FOREST
# ===============================================================
rf_imp <- data.frame(
  Feature    = names(model_rf$variable.importance),
  Importance = model_rf$variable.importance
) %>%
  arrange(desc(Importance)) %>%
  head(15)

p5 <- ggplot(rf_imp, aes(x = reorder(Feature, Importance),
                          y = Importance, fill = Importance)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(Importance, 0)),
            hjust = -0.15, fontface = "bold", size = 3.5) +
  scale_fill_gradient(low = "#f39c12", high = "#e74c3c") +
  coord_flip() +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title      = element_text(face = "bold", size = 13),
    axis.title      = element_text(face = "bold", size = 11)
  ) +
  labs(title = "Top 15 Feature Importance — Random Forest",
       x = "Feature", y = "Impurity Reduction")

print(p5)
ggsave("outputs/plot_05_importance_rf.png", p5, width = 9, height = 6, dpi = 150)

# ===============================================================
# VISUALISATION 4 — FEATURE IMPORTANCE: XGBOOST
# ===============================================================
xgb_imp <- xgb.importance(model = model_xgb) %>% head(15)

p6 <- ggplot(xgb_imp, aes(x = reorder(Feature, Gain), y = Gain, fill = Gain)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(Gain, 3)),
            hjust = -0.15, fontface = "bold", size = 3.5) +
  scale_fill_gradient(low = "#3498db", high = "#9b59b6") +
  coord_flip() +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title      = element_text(face = "bold", size = 13),
    axis.title      = element_text(face = "bold", size = 11)
  ) +
  labs(title = "Top 15 Feature Importance — XGBoost (Gain)",
       x = "Feature", y = "Gain")

print(p6)
ggsave("outputs/plot_06_importance_xgb.png", p6, width = 9, height = 6, dpi = 150)

# ===============================================================
# VISUALISATION 5 — PER-CLASS F1 COMPARISON
# ===============================================================
extract_f1 <- function(results_obj) {
  f1 <- results_obj$cm$byClass[, "F1"]
  data.frame(
    Class = sub("Class: ", "", names(f1)),
    F1    = round(as.numeric(f1), 4),
    Model = results_obj$name
  )
}

f1_all <- bind_rows(
  extract_f1(results_mlr),
  extract_f1(results_rf),
  extract_f1(results_xgb)
) %>%
  mutate(Class = factor(Class, levels = c("No Tip", "Low", "Medium", "High")))

p7 <- ggplot(f1_all, aes(x = Class, y = F1, fill = Model)) +
  geom_bar(stat = "identity", position = "dodge", color = "white") +
  geom_text(aes(label = round(F1, 3)),
            position = position_dodge(width = 0.9),
            vjust = -0.35, fontface = "bold", size = 3.2) +
  scale_fill_manual(values = c(
    "Multinomial Logistic Regression" = "#e74c3c",
    "Random Forest"                   = "#3498db",
    "XGBoost"                         = "#2ecc71"
  )) +
  scale_y_continuous(limits = c(0, 1.05)) +
  theme_minimal() +
  theme(
    plot.title      = element_text(face = "bold", size = 13),
    axis.title      = element_text(face = "bold", size = 11),
    legend.title    = element_text(face = "bold"),
    legend.position = "bottom"
  ) +
  labs(title = "Per-Class F1 Score by Model",
       x = "Tipping Level", y = "F1 Score", fill = "Model")

print(p7)
ggsave("outputs/plot_07_perclass_f1.png", p7, width = 9, height = 6, dpi = 150)

cat("\nAll plots saved to outputs/ folder.\n")
cat("Done.\n")
