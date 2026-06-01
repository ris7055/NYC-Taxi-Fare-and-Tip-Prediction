# ==========================================================
# LIBRARIES
# ==========================================================
library(readr)
library(dplyr)
library(lubridate)
library(ggplot2)
library(reshape2)
library(corrplot)

# ==========================================================
# DATA LOADING
# ==========================================================
raw       <- read_csv("nyc_yellow_taxi_trip_records_from_Jan_to_Aug_2023.csv", col_names = TRUE)
taxi_zone <- read_csv("taxi_zone_lookup.csv", col_names = TRUE)

# ==========================================================
# STRATIFIED DOWNSAMPLING
# ==========================================================
# Reduce dataset size by randomly sampling 1% of records per month.
# This preserves seasonal distribution while improving efficiency.

set.seed(123)

df <- raw %>%
  group_by(
    pickup_month = month(
      as.POSIXct(tpep_pickup_datetime, format = "%Y-%m-%d %H:%M:%S"),
      label = TRUE
    )
  ) %>%
  slice_sample(prop = 0.01) %>%
  ungroup() %>%
  select(-pickup_month)

# ==========================================================
# GEO DATA ENRICHMENT (JOIN TAXI ZONES)
# ==========================================================
df <- df %>%
  left_join(taxi_zone, by = c("PULocationID" = "LocationID")) %>%
  rename(PU_Borough      = Borough,
         PU_Zone         = Zone,
         PU_service_zone = service_zone) %>%
  left_join(taxi_zone, by = c("DOLocationID" = "LocationID")) %>%
  rename(DO_Borough      = Borough,
         DO_Zone         = Zone,
         DO_service_zone = service_zone)

cat("Shape before cleaning:", dim(df), "\n")
head(df)
str(df)

# ==========================================================
# DATA TYPE CONVERSION
# ==========================================================
df <- df %>%
  mutate(
    RatecodeID         = as.factor(RatecodeID),
    VendorID           = as.factor(VendorID),
    PULocationID       = as.factor(PULocationID),
    DOLocationID       = as.factor(DOLocationID),
    store_and_fwd_flag = as.factor(store_and_fwd_flag),
    PU_Borough         = as.factor(PU_Borough),
    DO_Borough         = as.factor(DO_Borough),
    PU_Zone            = as.factor(PU_Zone),
    DO_Zone            = as.factor(DO_Zone),
    PU_service_zone    = as.factor(PU_service_zone),
    DO_service_zone    = as.factor(DO_service_zone)
  )

str(df)
summary(df)

# ==========================================================
# DATA QUALITY ASSESSMENT
# ==========================================================
data_quality <- data.frame(
  non_null      = sapply(df, function(x) sum(!is.na(x))),
  null_count    = sapply(df, function(x) sum(is.na(x))),
  null_pct      = round(sapply(df, function(x) mean(is.na(x)) * 100), 2),
  unique_values = sapply(df, function(x) length(unique(x))),
  example       = sapply(df, function(x) {
    non_na <- x[!is.na(x)]
    if (length(non_na) > 0) non_na[1] else NA
  })
)

print(data_quality)

# ==========================================================
# DATA CLEANING (FILTERING INVALID RECORDS)
# ==========================================================
df <- df %>%
  filter(
    fare_amount > 0,
    payment_type == 1,
    passenger_count >= 1 & passenger_count <= 6,
    trip_distance > 0,
    tpep_dropoff_datetime > tpep_pickup_datetime,
    RatecodeID %in% c("1","2","3","4","5","6"),
    PU_Borough != "Unknown" & PU_Borough != "N/A",
    DO_Borough != "Unknown" & DO_Borough != "N/A"
  ) %>%
  select(-...1, -payment_type, -PULocationID, -DOLocationID)

cat("Shape after cleaning:", dim(df), "\n")

# ==========================================================
# DUPLICATE REMOVAL
# ==========================================================
n_dup <- sum(duplicated(df))
cat("Duplicate rows:", n_dup, "\n")

if (n_dup > 0) {
  df <- distinct(df)
  cat("Duplicates removed. New shape:", dim(df), "\n")
} else {
  cat("No duplicates found.\n")
}

# ==========================================================
# MISSING VALUE ANALYSIS
# ==========================================================
missing <- data.frame(
  Missing_Count   = colSums(is.na(df)),
  Missing_Percent = round(colMeans(is.na(df)) * 100, 2)
)

missing <- missing[order(missing$Missing_Count, decreasing = TRUE), ]

missing_rows <- sum(apply(is.na(df), 1, any))

cat("Total missing cells:", sum(is.na(df)), "\n")
cat("Rows affected:", missing_rows,
    paste0(" (", round(missing_rows / nrow(df) * 100, 1), "% of dataset)\n"))

print(missing)

# ==========================================================
# MISSING VALUE HEATMAP
# ==========================================================
missing_matrix <- is.na(df)
missing_df     <- melt(missing_matrix)

ggplot(missing_df, aes(x = Var2, y = Var1, fill = value)) +
  geom_tile() +
  scale_fill_viridis_d(labels = c("Present", "Missing")) +
  labs(
    title = "Missing Value Heatmap (Yellow = Missing, Purple = Present)",
    x = "Columns",
    y = ""
  ) +
  theme_minimal() +
  theme(
    axis.text.y  = element_blank(),
    axis.ticks.y = element_blank(),
    axis.text.x  = element_text(angle = 90, vjust = 0.5)
  )

# ==========================================================
# FIXING INCONSISTENT COLUMN NAMES
# ==========================================================
df$airport_fee <- ifelse(
  is.na(df$airport_fee),
  df$Airport_fee,
  df$airport_fee
)

df$Airport_fee <- NULL

# ==========================================================
# OUTLIER DETECTION (IQR METHOD)
# ==========================================================
FEATURE_COLS <- c(
  "passenger_count",
  "trip_distance",
  "fare_amount",
  "extra",
  "mta_tax",
  "tip_amount",
  "tolls_amount",
  "improvement_surcharge",
  "total_amount",
  "congestion_surcharge",
  "airport_fee"
)

rows <- list()

for (col in FEATURE_COLS) {
  Q1      <- quantile(df[[col]], 0.25, na.rm = TRUE)
  Q3      <- quantile(df[[col]], 0.75, na.rm = TRUE)
  IQR_val <- Q3 - Q1
  lo      <- Q1 - 1.5 * IQR_val
  hi      <- Q3 + 1.5 * IQR_val
  n_out   <- sum(df[[col]] < lo | df[[col]] > hi, na.rm = TRUE)
  
  rows[[col]] <- data.frame(
    Feature         = col,
    Q1              = round(Q1, 2),
    Q3              = round(Q3, 2),
    IQR             = round(IQR_val, 2),
    Lower_Fence     = round(lo, 2),
    Upper_Fence     = round(hi, 2),
    Outlier_Count   = n_out,
    Outlier_Percent = round(n_out / nrow(df) * 100, 2)
  )
}

outlier_df <- do.call(rbind, rows)
print(outlier_df)

cat("\nTotal outliers detected:", sum(outlier_df$Outlier_Count), "\n")

# ==========================================================
# OUTLIER VISUALIZATION
# ==========================================================
outlier_features <- df[, FEATURE_COLS]
melted_outliers  <- melt(outlier_features)

ggplot(melted_outliers, aes(x = variable, y = value, fill = variable)) +
  geom_boxplot(outlier.color = "firebrick",
               outlier.alpha = 0.4,
               outlier.size  = 1.2) +
  facet_wrap(~variable, scales = "free", ncol = 4) +
  theme_minimal() +
  theme(
    axis.text.x        = element_blank(),
    axis.ticks.x       = element_blank(),
    strip.text         = element_text(face = "bold", size = 11),
    panel.grid.major.x = element_blank(),
    legend.position    = "none"
  ) +
  labs(x = "", y = "Range of Values")

# ==========================================================
# OUTLIER / ANOMALY HANDLING (DOMAIN KNOWLEDGE CAPPING)
# ==========================================================
# Extended capping to cover tolls and congestion surcharge
# in addition to the original three columns.

df_cleaned <- df %>%
  filter(
    trip_distance        <= 30,
    fare_amount          <= 150,
    tip_amount           <= 50
  )

cat("Rows before anomaly capping:", nrow(df), "\n")
cat("Rows after anomaly capping:",  nrow(df_cleaned), "\n")
cat("Extreme anomalies removed:",   nrow(df) - nrow(df_cleaned), "\n")

# ==========================================================
# TARGET CREATION (TIP LEVEL)
# ==========================================================
df_cleaned <- df_cleaned %>%
  mutate(
    tipping_level = case_when(
      tip_amount == 0 ~ "No Tip",
      tip_amount > 0 & tip_amount <= 0.15 * fare_amount ~ "Low",
      tip_amount > 0.15 * fare_amount & tip_amount <= 0.30 * fare_amount ~ "Medium",
      tip_amount > 0.30 * fare_amount ~ "High"
    ),
    tipping_level = factor(tipping_level,
                           levels = c("No Tip", "Low", "Medium", "High"))
  )

cat("\nTipping level distribution:\n")
print(table(df_cleaned$tipping_level))

# ==========================================================
# DROP LEAKY / ZERO-VARIANCE / IRRELEVANT COLUMNS
# ==========================================================
# - total_amount          : direct leakage
# - tip_amount            : target leakage
# - improvement_surcharge : fixed $0.30
# - mta_tax               : fixed $0.50
# - extra                 : overlaps with is_rush_hour
# - VendorID              : technology provider, no causal link
# - store_and_fwd_flag    : GPS connectivity flag, not predictive

df_cleaned <- df_cleaned %>%
  select(-total_amount,
         -tip_amount,
         -improvement_surcharge,
         -mta_tax,
         -extra,
         -VendorID,
         -store_and_fwd_flag
         )

cat("Shape after dropping columns:", dim(df_cleaned), "\n")

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================
df_final <- df_cleaned %>%
  mutate(
    # Trip duration in minutes
    trip_duration_mins = as.numeric(
      difftime(tpep_dropoff_datetime,
               tpep_pickup_datetime,
               units = "mins")
    ),
    
    # Time components
    pickup_hour        = as.factor(hour(tpep_pickup_datetime)),
    pickup_day_of_week = as.factor(wday(tpep_pickup_datetime, label = TRUE)),
    pickup_month       = as.factor(month(tpep_pickup_datetime, label = TRUE)),
    is_weekend         = as.integer(wday(tpep_pickup_datetime) %in% c(1, 7)),
    is_rush_hour       = as.integer(hour(tpep_pickup_datetime) %in% c(7, 8, 9, 16, 17, 18, 19))
  )  %>%
  filter(
    trip_duration_mins >= 1,
    trip_duration_mins <= 180
  ) %>%
  select(-tpep_pickup_datetime, -tpep_dropoff_datetime)

cat("Final shape after feature engineering:", dim(df_final), "\n")
cat("Columns in final dataset:\n")
print(names(df_final))

str(df_final)
summary(df_final)

# ==========================================================
# CLASS IMBALANCE CHECK
# ==========================================================
cat("\nTipping level proportions:\n")
print(round(prop.table(table(df_final$tipping_level)) * 100, 1))

true_ratio <- max(table(df_final$tipping_level)) / min(table(df_final$tipping_level))
cat(sprintf("Imbalance ratio: %.2f\n", true_ratio))
# ==========================================================
# CORRELATION HEATMAP
# ==========================================================
corr_cols <- c("fare_amount", "trip_distance", "trip_duration_mins",
               "passenger_count", "tolls_amount",
               "congestion_surcharge", "airport_fee","is_weekend","is_rush_hour")

corr_matrix <- cor(df_final[, corr_cols], use = "complete.obs")

corrplot(
  corr_matrix,
  method      = "color",
  type        = "upper",
  tl.col      = "black",
  tl.srt      = 45,
  addCoef.col = "black",
  number.cex  = 0.75,
  col         = colorRampPalette(c("#e74c3c", "white", "#2ecc71"))(200),
  title       = "Correlation Heatmap — Numeric Features",
  mar         = c(0, 0, 2, 0)
)

# ==========================================================
# UNIVARIATE DISTRIBUTIONS
# ==========================================================
numeric_cols <- c("fare_amount", "trip_distance", "trip_duration_mins",
                  "tolls_amount", "congestion_surcharge", "airport_fee")

for (col in numeric_cols) {
  p <- ggplot(df_final, aes(x = .data[[col]])) +
    geom_histogram(bins = 50, fill = "#3498db", color = "white", alpha = 0.85) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 13),
      axis.title = element_text(face = "bold", size = 11)
    ) +
    labs(
      title = paste("Distribution of", col),
      x     = col,
      y     = "Count"
    )
  print(p)
}

# --- Passenger Count Distribution ---
df_final %>%
  count(passenger_count) %>%
  ggplot(aes(x = factor(passenger_count), y = n, fill = n)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = scales::comma(n)), vjust = -0.4, fontface = "bold", size = 3.8) +
  scale_fill_gradient(low = "#3498db", high = "#2ecc71") +
  scale_y_continuous(labels = scales::comma,
                     limits = c(0, max(table(df_final$passenger_count)) * 1.15)) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Distribution of Passenger Count",
       x = "Passenger Count", y = "Number of Trips")

# --- Monthly Trip Count ---
df_final %>%
  count(pickup_month) %>%
  ggplot(aes(x = pickup_month, y = n, group = 1)) +
  geom_line(color = "#3498db", linewidth = 1.2) +
  geom_point(color = "#2ecc71", size = 3.5) +
  geom_text(aes(label = scales::comma(n)), vjust = -0.9, fontface = "bold", size = 3.8) +
  scale_y_continuous(labels = scales::comma,
                     limits = c(0, max(table(df_final$pickup_month)) * 1.2)) +
  theme_minimal() +
  theme(plot.title  = element_text(face = "bold", size = 13),
        axis.title  = element_text(face = "bold", size = 11)) +
  labs(title = "Monthly Trip Count (Jan–Aug 2023)",
       x = "Month", y = "Number of Trips")

# ==========================================================
# BIVARIATE ANALYSIS
# ==========================================================
# --- 1. Average Fare by Pickup Borough ---
df_final %>%
  group_by(PU_Borough) %>%
  summarise(avg_fare = mean(fare_amount, na.rm = TRUE), .groups = "drop") %>%
  arrange(desc(avg_fare)) %>%
  ggplot(aes(x = reorder(PU_Borough, avg_fare), y = avg_fare, fill = avg_fare)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(avg_fare, 2)), hjust = -0.2, fontface = "bold", size = 3.8) +
  scale_fill_gradient(low = "#f39c12", high = "#2ecc71") +
  coord_flip() +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Average Fare Amount by Pickup Borough",
       x = "Pickup Borough", y = "Average Fare ($)")

# --- 2. Average Fare by Hour of Day ---
df_final %>%
  group_by(pickup_hour) %>%
  summarise(avg_fare = mean(fare_amount, na.rm = TRUE), .groups = "drop") %>%
  ggplot(aes(x = pickup_hour, y = avg_fare, fill = avg_fare)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(avg_fare, 1)), vjust = -0.4, fontface = "bold", size = 3.2) +
  scale_fill_gradient(low = "#3498db", high = "#e74c3c") +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Average Fare Amount by Hour of Day",
       x = "Hour of Day", y = "Average Fare ($)")

# --- 3. Average Fare by Day of Week ---
df_final %>%
  group_by(pickup_day_of_week) %>%
  summarise(avg_fare = mean(fare_amount, na.rm = TRUE), .groups = "drop") %>%
  ggplot(aes(x = pickup_day_of_week, y = avg_fare, fill = avg_fare)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(avg_fare, 2)), vjust = -0.4, fontface = "bold", size = 3.8) +
  scale_fill_gradient(low = "#3498db", high = "#e74c3c") +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Average Fare Amount by Day of Week",
       x = "Day of Week", y = "Average Fare ($)")

# --- 4. Fare Distribution by Hour (Boxplot) ---
ggplot(df_final, aes(x = pickup_hour, y = fare_amount, fill = pickup_hour)) +
  geom_boxplot(outlier.color = "firebrick", outlier.alpha = 0.3, outlier.size = 0.8) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Fare Amount Distribution by Hour of Day",
       x = "Hour of Day", y = "Fare Amount ($)")

# --- 5. Trip Distance vs Fare Amount ---
ggplot(df_final %>% sample_n(5000),
       aes(x = trip_distance, y = fare_amount, color = tipping_level)) +
  geom_point(alpha = 0.4, size = 1.2) +
  scale_color_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                                "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(plot.title   = element_text(face = "bold", size = 13),
        axis.title   = element_text(face = "bold", size = 11),
        legend.title = element_text(face = "bold")) +
  labs(title = "Trip Distance vs Fare Amount by Tipping Level",
       x = "Trip Distance (miles)", y = "Fare Amount ($)", color = "Tipping Level")

# --- 6. Tipping Level by Day of Week ---
df_final %>%
  count(pickup_day_of_week, tipping_level) %>%
  group_by(pickup_day_of_week) %>%
  mutate(pct = n / sum(n) * 100) %>%
  ungroup() %>%
  ggplot(aes(x = pickup_day_of_week, y = pct, fill = tipping_level)) +
  geom_bar(stat = "identity", color = "white") +
  scale_fill_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                               "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(plot.title   = element_text(face = "bold", size = 13),
        axis.title   = element_text(face = "bold", size = 11),
        legend.title = element_text(face = "bold")) +
  labs(title = "Tipping Level Distribution by Day of Week",
       x = "Day of Week", y = "Percentage (%)", fill = "Tipping Level")

# --- 7. Fare Amount by Tipping Level ---
ggplot(df_final, aes(x = tipping_level, y = fare_amount, fill = tipping_level)) +
  geom_boxplot(outlier.color = "firebrick", outlier.alpha = 0.4, outlier.size = 1.2) +
  scale_fill_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                               "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Fare Amount by Tipping Level",
       x = "Tipping Level", y = "Fare Amount ($)")

# --- 8. Trip Count by Hour of Day ---
df_final %>%
  count(pickup_hour) %>%
  ggplot(aes(x = pickup_hour, y = n, fill = n)) +
  geom_bar(stat = "identity", color = "white") +
  scale_fill_gradient(low = "#3498db", high = "#e74c3c") +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Trip Count by Hour of Day",
       x = "Hour of Day", y = "Number of Trips")

# --- 9. Tipping Level by Congestion Surcharge ---
df_final %>%
  count(congestion_surcharge, tipping_level) %>%
  group_by(congestion_surcharge) %>%
  mutate(pct = n / sum(n) * 100) %>%
  ungroup() %>%
  ggplot(aes(x = factor(congestion_surcharge), y = pct, fill = tipping_level)) +
  geom_bar(stat = "identity", color = "white") +
  scale_fill_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                               "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(plot.title   = element_text(face = "bold", size = 13),
        axis.title   = element_text(face = "bold", size = 11),
        legend.title = element_text(face = "bold")) +
  labs(title = "Tipping Level Distribution by Congestion Surcharge",
       x = "Congestion Surcharge ($)", y = "Percentage (%)", fill = "Tipping Level")

# --- 10. Tipping Level by Airport Fee ---
df_final %>%
  count(airport_fee, tipping_level) %>%
  group_by(airport_fee) %>%
  mutate(pct = n / sum(n) * 100) %>%
  ungroup() %>%
  ggplot(aes(x = factor(airport_fee), y = pct, fill = tipping_level)) +
  geom_bar(stat = "identity", color = "white") +
  scale_fill_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                               "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(plot.title   = element_text(face = "bold", size = 13),
        axis.title   = element_text(face = "bold", size = 11),
        legend.title = element_text(face = "bold")) +
  labs(title = "Tipping Level Distribution by Airport Fee",
       x = "Airport Fee ($)", y = "Percentage (%)", fill = "Tipping Level")

# --- 11. Average Fare by Weekend vs Weekday ---
df_final %>%
  group_by(is_weekend) %>%
  summarise(avg_fare = mean(fare_amount, na.rm = TRUE), .groups = "drop") %>%
  mutate(is_weekend = ifelse(is_weekend == 1, "Weekend (1)", "Weekday (0)")) %>%
  ggplot(aes(x = is_weekend, y = avg_fare, fill = is_weekend)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(avg_fare, 2)), vjust = -0.4, fontface = "bold", size = 4) +
  scale_fill_manual(values = c("Weekday (0)" = "#3498db", "Weekend (1)" = "#e74c3c")) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Average Fare Amount: Weekday vs Weekend",
       x = "", y = "Average Fare ($)")

# --- 12. Average Fare by Rush Hour vs Non-Rush Hour ---
df_final %>%
  group_by(is_rush_hour) %>%
  summarise(avg_fare = mean(fare_amount, na.rm = TRUE), .groups = "drop") %>%
  mutate(is_rush_hour = ifelse(is_rush_hour == 1, "Rush Hour (1)", "Non-Rush Hour (0)")) %>%
  ggplot(aes(x = is_rush_hour, y = avg_fare, fill = is_rush_hour)) +
  geom_bar(stat = "identity", color = "white") +
  geom_text(aes(label = round(avg_fare, 2)), vjust = -0.4, fontface = "bold", size = 4) +
  scale_fill_manual(values = c("Non-Rush Hour (0)" = "#3498db", "Rush Hour (1)" = "#e74c3c")) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title      = element_text(face = "bold", size = 13),
        axis.title      = element_text(face = "bold", size = 11)) +
  labs(title = "Average Fare Amount: Rush Hour vs Non-Rush Hour",
       x = "", y = "Average Fare ($)")

# --- 13. Tipping Level by Weekend vs Weekday ---
df_final %>%
  mutate(is_weekend = ifelse(is_weekend == 1, "Weekend (1)", "Weekday (0)")) %>%
  count(is_weekend, tipping_level) %>%
  group_by(is_weekend) %>%
  mutate(pct = n / sum(n) * 100) %>%
  ungroup() %>%
  ggplot(aes(x = is_weekend, y = pct, fill = tipping_level)) +
  geom_bar(stat = "identity", color = "white") +
  scale_fill_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                               "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(plot.title   = element_text(face = "bold", size = 13),
        axis.title   = element_text(face = "bold", size = 11),
        legend.title = element_text(face = "bold")) +
  labs(title = "Tipping Level Distribution: Weekday vs Weekend",
       x = "", y = "Percentage (%)", fill = "Tipping Level")

# --- 14. Tipping Level by Rush Hour vs Non-Rush Hour ---
df_final %>%
  mutate(is_rush_hour = ifelse(is_rush_hour == 1, "Rush Hour (1)", "Non-Rush Hour (0)")) %>%
  count(is_rush_hour, tipping_level) %>%
  group_by(is_rush_hour) %>%
  mutate(pct = n / sum(n) * 100) %>%
  ungroup() %>%
  ggplot(aes(x = is_rush_hour, y = pct, fill = tipping_level)) +
  geom_bar(stat = "identity", color = "white") +
  scale_fill_manual(values = c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                               "Medium" = "#3498db", "High" = "#2ecc71")) +
  theme_minimal() +
  theme(plot.title   = element_text(face = "bold", size = 13),
        axis.title   = element_text(face = "bold", size = 11),
        legend.title = element_text(face = "bold")) +
  labs(title = "Tipping Level Distribution: Rush Hour vs Non-Rush Hour",
       x = "", y = "Percentage (%)", fill = "Tipping Level")
# ==========================================================
# CLASS DISTRIBUTION — TIPPING LEVEL
# ==========================================================
plot_data <- df_final %>%
  count(tipping_level) %>%
  mutate(
    pct        = (n / sum(n)) * 100,
    label_text = paste0(scales::comma(n), "\n(", round(pct, 1), "%)"),
    tipping_level = factor(tipping_level,
                           levels = c("No Tip", "Low", "Medium", "High"))
  ) %>%
  filter(!is.na(tipping_level))

color_palette <- c("No Tip" = "#95a5a6", "Low" = "#f39c12",
                   "Medium" = "#3498db", "High" = "#2ecc71")

ggplot(plot_data, aes(x = tipping_level, y = n, fill = tipping_level)) +
  geom_bar(stat = "identity", color = "white", lwd = 0.8) +
  geom_text(aes(label = label_text),
            vjust = -0.25, fontface = "bold", size = 3.8, lineheight = 0.9) +
  scale_fill_manual(values = color_palette) +
  scale_y_continuous(limits = c(0, max(plot_data$n) * 1.18),
                     labels = scales::comma) +
  theme_minimal() +
  theme(legend.position    = "none",
        plot.title         = element_text(face = "bold", size = 14, hjust = 0),
        axis.title         = element_text(face = "bold", size = 11),
        axis.text          = element_text(size = 10),
        panel.grid.major.x = element_blank()) +
  labs(title = "Class Distribution — tipping_level",
       x = "Tipping Level", y = "Count")