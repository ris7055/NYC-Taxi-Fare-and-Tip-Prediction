library(data.table)
library(ggplot2)

required_packages <- c("data.table", "ggplot2")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if (length(new_packages)) {
  install.packages(new_packages, repos = "https://cloud.r-project.org")
}

# =========================================================================
# DIRECTORY SETUP
# =========================================================================
output_dir = "data/eda_output"
if (!dir.exists(output_dir)) {
  dir.create(output_dir)
}

# Load the ingestion output
file <- "data/processed_data/nyc_taxi_sample_1percent.csv"
if (!file.exists(file)) {
  stop("Error: '", file, "' not found. Execute the ingestion script first.")
}
sample_dt <- fread(file)

# =========================================================================
# TAXI ZONE LOOKUP MAPPING
# =========================================================================
lookup_file <- "data/raw_data/taxi_zone_lookup.csv"
if (file.exists(lookup_file)) {
  lookup <- fread(lookup_file)
  
  # Map human-readable names to the categorical Location IDs using update-on-join
  sample_dt[lookup, on = .(PULocationID = LocationID), c("PU_Borough", "PU_Zone") := .(i.Borough, i.Zone)]
  sample_dt[lookup, on = .(DOLocationID = LocationID), c("DO_Borough", "DO_Zone") := .(i.Borough, i.Zone)]
  
  # Fallback to character conversion of IDs if lookup names are blank
  sample_dt[is.na(PU_Zone), PU_Zone := as.character(PULocationID)]
  sample_dt[is.na(DO_Zone), DO_Zone := as.character(DOLocationID)]
} else {
  warning("Warning: 'taxi_zone_lookup.csv' not found. Defaulting to raw Location IDs for plotting labels.")
  sample_dt[, PU_Zone := as.character(PULocationID)]
  sample_dt[, DO_Zone := as.character(DOLocationID)]
}

# =========================================================================
# FEATURE PREPARATION FOR PLOTTING
# =========================================================================
# Binary identifier created to split macro pricing types
if ("airport_fee" %in% names(sample_dt)) {
  sample_dt[, is_airport_trip := fifelse(airport_fee > 0, "Airport Trip", "Standard Trip")]
} else {
  sample_dt[, is_airport_trip := "Standard Trip"]
}

# Extract temporal components from the raw pickup timestamp
if ("tpep_pickup_datetime" %in% names(sample_dt)) {
  sample_dt[, pickup_dt := as.POSIXct(tpep_pickup_datetime, tz = "UTC")]
  sample_dt[, pickup_hour := as.numeric(format(pickup_dt, "%H"))]
  sample_dt[, day_of_week := as.numeric(format(pickup_dt, "%u"))]
  sample_dt[, day_type := fifelse(day_of_week %in% c(6, 7), "Weekend", "Weekday")]
} else {
  stop("Error: tpep_pickup_datetime missing. Temporal charts cannot be generated.")
}

# Establish factor ordering for the concurrent tip classification target
if ("tip_class" %in% names(sample_dt)) {
  sample_dt[, tip_class := factor(tip_class, levels = c("No_Tip", "Low_Tip", "Medium_Tip", "High_Tip"))]
} else {
  stop("Error: tip_class missing from sample data. Run Ingestion script again.")
}

# =========================================================================
# GENERATE EDA VISUALIZATIONS
# =========================================================================
cat("=== GENERATING ALL 6 EDA PLOTS ===\n")

# --- CHART 1: Correlation Matrix Heatmap ---
modeling_features <- c(
  "passenger_count", "trip_distance", "fare_amount", "extra", "tip_amount", 
  "tolls_amount", "total_amount", "congestion_surcharge", "airport_fee"
)
focused_dt <- sample_dt[, ..modeling_features]

cor_matrix <- cor(focused_dt, use = "complete.obs")
melted_cor <- as.data.frame(as.table(cor_matrix))
names(melted_cor) <- c("Feature_A", "Feature_B", "Correlation")

p1 <- ggplot(melted_cor, aes(x = Feature_A, y = Feature_B, fill = Correlation)) +
  geom_tile(color = "white") +
  geom_text(aes(label = round(Correlation, 2)), color = "black", size = 4) +
  scale_fill_gradient2(low = "#4575b4", mid = "#ffffbf", high = "#d73027", midpoint = 0, limit = c(-1,1)) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1)) +
  labs(title = "Feature Correlation Matrix Heatmap", x = "", y = "")

ggsave(file.path(output_dir, "pipeline_eda_correlation_heatmap.png"), plot = p1, width = 6, height = 5)


# --- CHART 2: Temporal Surge Analysis Faceted by Airport Structure ---
hourly_summary <- sample_dt[, .(avg_fare = mean(fare_amount)), by = .(pickup_hour, day_type, is_airport_trip)]

p2 <- ggplot(hourly_summary, aes(x = pickup_hour, y = avg_fare, color = day_type, group = day_type)) +
  geom_line(linewidth = 1.2) +
  geom_point(size = 2) +
  scale_x_continuous(breaks = seq(0, 23, by = 2)) +
  scale_color_manual(values = c("Weekday" = "#0072B2", "Weekend" = "#D55E00")) +
  facet_wrap(~ is_airport_trip, scales = "free_y") + 
  theme_minimal() +
  theme(strip.text = element_text(size = 12, face = "bold"), legend.position = "bottom") +
  labs(
    title = "Temporal Surge Analysis: Hourly Fares Split by Destination Profile",
    x = "Hour of Day (0 - 23)", y = "Average Fare Amount ($)", color = "Day Type"
  )

ggsave(file.path(output_dir, "pipeline_eda_hourly_surge_patterns.png"), plot = p2, width = 9, height = 5)


# --- CHART 3: Target Variable Distribution ---
p3 <- ggplot(sample_dt, aes(x = fare_amount)) +
  geom_histogram(bins = 50, fill = "midnightblue", color = "white") +
  geom_density(aes(y = after_stat(count) * (150/50)), color = "red", linewidth = 1) + 
  theme_minimal() +
  labs(title = "Distribution of Target Variable (Fare Amount)", x = "Fare Amount ($)", y = "Frequency")

ggsave(file.path(output_dir, "pipeline_eda_target_distribution.png"), plot = p3, width = 7, height = 4)


# --- CHART 4: Faceted Linearity Analysis (Pricing Structures) ---
p4 <- ggplot(sample_dt, aes(x = trip_distance, y = fare_amount)) +
  geom_point(alpha = 0.1, size = 0.8, color = "darkgreen") +
  geom_smooth(method = "lm", color = "red", se = FALSE, linetype = "solid") +
  facet_wrap(~ is_airport_trip) +
  theme_minimal() +
  labs(
    title = "Faceted Linearity Analysis: Standard vs. Airport Pricing Structures",
    x = "Trip Distance (Miles)", y = "Fare Amount ($)"
  )

ggsave(file.path(output_dir, "pipeline_eda_faceted_distance_vs_fare.png"), plot = p4, width = 9, height = 4)


# --- CHART 5: Geographic Tipping Elasticity (Top 10 High-Volume Zones) ---
top_zones <- sample_dt[, .N, by = PU_Zone][order(-N)][1:10, PU_Zone]
zone_dt <- sample_dt[PU_Zone %in% top_zones]
zone_dt[, PU_Zone := factor(PU_Zone, levels = top_zones)]

p5 <- ggplot(zone_dt, aes(x = PU_Zone, fill = tip_class)) +
  geom_bar(position = "fill", color = "white", alpha = 0.85) +
  scale_fill_brewer(palette = "YlGnBu") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 30, hjust = 1, vjust = 1)) +
  labs(
    title = "Geographic Tip Stratification across Top 10 High-Volume Pickup Zones",
    x = "Pickup Zone Name (Sorted by Volume)", y = "Proportion of Trips", fill = "Tip Category"
  )

ggsave(file.path(output_dir, "pipeline_eda_tipping_geography.png"), plot = p5, width = 8, height = 4.5)


# --- CHART 6: Passenger Group Size & Distance Volatility Boxplot ---
p6 <- ggplot(sample_dt[passenger_count > 0 & passenger_count <= 6], aes(x = tip_class, y = trip_distance, fill = tip_class)) +
  geom_boxplot(outlier.alpha = 0.05, outlier.size = 0.5) +
  scale_fill_brewer(palette = "RdPu") +
  facet_wrap(~ passenger_count, labeller = label_both) +
  theme_minimal() +
  theme(legend.position = "none", axis.text.x = element_text(angle = 30, hjust = 1)) +
  labs(
    title = "Tip Class Threshold Analysis: Trip Distance vs. Passenger Payload Counts",
    x = "", y = "Trip Distance (Miles)"
  )

ggsave(file.path(output_dir, "pipeline_eda_tipping_demographics.png"), plot = p6, width = 9, height = 5.5)

cat("EDA execution finished. All 6 strategic plots saved to folder '", output_dir, "'.\n", sep = "")