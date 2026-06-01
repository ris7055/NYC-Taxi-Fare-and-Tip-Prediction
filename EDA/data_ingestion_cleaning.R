library(data.table)
library(timeDate)

required_packages <- c("data.table", "timeDate")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if (length(new_packages)) {
  install.packages(new_packages, repos = "https://cloud.r-project.org")
}

# =========================================================================
# PHASE 1: LOAD RAW DATA
# =========================================================================
#if processed file already exists, skip the rest of the script and stop the execution
processed_file <- "data/processed_data/nyc_taxi_sample_1percent.csv"
if (file.exists(processed_file)) {
  cat("Processed file loaded. Stopping execution.")
  quit(status = 1)
} else {
  file <- "data/raw_data/nyc_yellow_taxi_trip_records_from_Jan_to_Aug_2023.csv"
  if (!file.exists(file)) {
    stop("Error: Raw data file '", file, "' not found.")
  }
  dt <- fread(file)
}


# =========================================================================
# PHASE 2: BEFORE CLEANING STATS
# =========================================================================
cat("=== BEFORE CLEANING ===\n")
before_rows <- nrow(dt)
before_distinct <- uniqueN(dt)
before_na <- sum(is.na(dt))

cat("Rows:", before_rows, "\n")
cat("Distinct rows:", before_distinct, "\n")
cat("Total NA:", before_na, "\n\n")

# =========================================================================
# PHASE 3: CLEANING & FILTERING
# =========================================================================
# 3.1 Remove exact duplicate rows
dt <- unique(dt)
cat("Removed duplicates:", before_rows - nrow(dt), "\n\n")

# 3.2 Fix airport fee column notation variations
if ("Airport_fee" %in% names(dt)) {
  if (!"airport_fee" %in% names(dt)) {
    dt[, airport_fee := NA_real_]
  }
  dt[, airport_fee := fcoalesce(as.numeric(airport_fee), as.numeric(Airport_fee))]
  dt[, Airport_fee := NULL]
}

# 3.3 Fix data types for numeric fields
num_cols <- c(
  "passenger_count", "trip_distance", "fare_amount", "extra", "mta_tax",
  "tip_amount", "tolls_amount", "improvement_surcharge", "total_amount",
  "congestion_surcharge", "airport_fee"
)
num_cols <- num_cols[num_cols %in% names(dt)]
if (length(num_cols) > 0) {
  dt[, (num_cols) := lapply(.SD, as.numeric), .SDcols = num_cols]
}

# 3.4 Filter to credit card payments only
if ("payment_type" %in% names(dt)) {
  pt_int <- suppressWarnings(as.integer(as.character(dt$payment_type)))
  dt <- dt[pt_int == 1]
}

# 3.5 Fix datetime formatting
parse_dt_multi <- function(x) {
  if (inherits(x, "POSIXct")) {
    return(x)
  }
  x <- as.character(x)
  out <- as.POSIXct(x, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  if (anyNA(out)) {
    out2 <- as.POSIXct(x, format = "%Y-%m-%dT%H:%M:%SZ", tz = "UTC")
    out[is.na(out)] <- out2[is.na(out)]
  }
  if (anyNA(out)) {
    out3 <- as.POSIXct(x, format = "%m/%d/%Y %H:%M:%S", tz = "UTC")
    out[is.na(out)] <- out3[is.na(out)]
  }
  return(out)
}

if ("tpep_pickup_datetime" %in% names(dt)) {
  dt[, tpep_pickup_datetime := parse_dt_multi(tpep_pickup_datetime)]
}
if ("tpep_dropoff_datetime" %in% names(dt)) {
  dt[, tpep_dropoff_datetime := parse_dt_multi(tpep_dropoff_datetime)]
}

# 3.6 Remove unreasonable outliers
if ("trip_distance" %in% names(dt)) {
  dt <- dt[trip_distance > 0 & trip_distance <= 60]
}
if ("fare_amount" %in% names(dt)) {
  dt <- dt[fare_amount > 0 & fare_amount <= 150]
}
if ("tip_amount" %in% names(dt)) {
  dt <- dt[tip_amount >= 0 & tip_amount <= 200]
}

# 3.7 Handle structural target missingness early
if ("tip_amount" %in% names(dt)) {
  dt <- dt[!is.na(tip_amount)]
}
if ("airport_fee" %in% names(dt)) {
  dt[is.na(airport_fee), airport_fee := 0]
}
if (all(c("PULocationID", "DOLocationID", "RatecodeID") %in% names(dt))) {
  dt <- dt[!is.na(PULocationID) & !is.na(DOLocationID) & !is.na(RatecodeID)]
}

# 3.8 Add Binary Is_Holiday Column
if ("tpep_pickup_datetime" %in% names(dt)) {
  holiday_dates <- as.Date(holidayNYSE(2023))
  dt[, is_holiday := fifelse(as.Date(tpep_pickup_datetime) %in% holiday_dates, 1, 0)]
} else {
  dt[, is_holiday := 0]
}

# =========================================================================
# PHASE 4: STRATIFIED 1% SAMPLING VIA TIP CLASS
# =========================================================================
dt[, tip_class := fifelse(tip_amount == 0, "No_Tip",
                  fifelse(tip_amount <= 2, "Low_Tip",
                  fifelse(tip_amount <= 10, "Medium_Tip", "High_Tip")))]

cat("=== TIP CLASS DISTRIBUTION (BEFORE SAMPLING) ===\n")
before_class_dist <- dt[, .N, by = tip_class][order(-N)]
before_class_dist[, proportion := round(N / sum(N) * 100, 4)]
print(before_class_dist)
cat("\n")

set.seed(123)
sample_dt <- dt[, .SD[sample(.N, max(1, ceiling(0.01 * .N)))], by = tip_class]

cat("=== TIP CLASS DISTRIBUTION (AFTER SAMPLING) ===\n")
after_class_dist <- sample_dt[, .N, by = tip_class][order(-N)]
after_class_dist[, proportion := round(N / sum(N) * 100, 4)]
print(after_class_dist)
cat("\n")

# =========================================================================
# SAVE CLEANED MASTER SAMPLE FILE
# =========================================================================
# Create the target directory path if it does not exist
target_dir <- "data/processed_data"
if (!dir.exists(target_dir)) {
  dir.create(target_dir, recursive = TRUE)
}

# Now write the file safely
fwrite(sample_dt, file.path(target_dir, "nyc_taxi_sample_1percent.csv"))
cat("Ingestion complete. File saved as 'data/processed_data/nyc_taxi_sample_1percent.csv'\n")