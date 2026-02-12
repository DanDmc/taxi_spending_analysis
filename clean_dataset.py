"""
clean_dataset.py

Purpose:
- Incrementally clean raw monthly taxi TripReport CSVs from data_raw/
- Only clean NEW files each run (tracked via a small manifest)
- Cleaning Processes: 1. Standardize col names, correct typos 2. Standardize NA values 3. Convert relevant cols to numeric 4. Flag inconsistent/invalid/outlier data
- Write cleaned monthly parts into data_processed/cleaned_parts/
- Produce a single analysis-ready CSV: data_processed/trips_clean.csv

Outputs:
- data_processed/cleaned_parts/TripReport_YYYYMM_clean.csv  (one per raw file)
- data_processed/clean_manifest.json                        (tracks cleaned raw filenames)
- data_processed/trips_clean.csv                            (combined cleaned dataset)
"""

import json
import re
from pathlib import Path

import pandas as pd

# Match filenames like TripReport_201501.csv
PATTERN = re.compile(r"^TripReport_(\d{6})\.csv$", re.IGNORECASE)

# To help standardize all possible NA values
NA_VALUES = {"", " ", "NA", "N/A", "na", "NIL", "nil", "Nil", "NULL", "null", "Null"}


# Helper functions
# helper to standardize column names
def standardize_colname(col: str) -> str:
    c = col.strip().lower()
    c = re.sub(r"[^a-z0-9]+", "_", c)
    c = re.sub(r"_+", "_", c).strip("_")
    return c

# helper to conver to numeric
def coerce_numeric(series: pd.Series) -> pd.Series:
    if series.dtype.name == "string" or series.dtype == object:
        cleaned = (
            series.astype("string")
            .str.replace(",", "", regex=False)
            .str.replace("$", "", regex=False)
            .str.strip()
        )
        return pd.to_numeric(cleaned, errors="coerce")
    return pd.to_numeric(series, errors="coerce")

# helper to split and process travel date/time raw columns
def split_range_field(s: pd.Series, sep: str = " TO ") -> tuple[pd.Series, pd.Series]:
    s = s.astype("string").str.strip()
    parts = s.str.split(sep, n=1, expand=True)
    start = parts[0].astype("string").str.strip()
    end = parts[1].astype("string").str.strip() if parts.shape[1] > 1 else pd.Series([pd.NA] * len(s), dtype="string")
    return start, end


# helpers for manifest to track already cleaned
def load_manifest(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        return set(json.load(f))


def save_manifest(path: Path, processed: set[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(sorted(processed), f, indent=2)

def discover_raw_csvs(raw_dir: Path) -> list[Path]:
    files = []
    for p in raw_dir.glob("TripReport_*.csv"):
        if PATTERN.match(p.name):
            files.append(p)
    files.sort(key=lambda p: PATTERN.match(p.name).group(1))
    return files


# Cleaning one file

def clean_one_file(csv_path: Path) -> pd.DataFrame:
    # Robust read: handle comma/tab etc.
    df = pd.read_csv(csv_path, sep=None, engine="python")

    # 1) Standardize column names
    df.columns = [standardize_colname(c) for c in df.columns]

    # Fix longtitude typo if present
    rename_map = {}
    for c in df.columns:
        if "longtitude" in c:
            rename_map[c] = c.replace("longtitude", "longitude")

    # Normalize admin and distance column names
    if "admin" in df.columns and "admin_fee" not in df.columns:
        rename_map["admin"] = "admin_fee"

    if "distance_run_km" in df.columns and "distance_km" not in df.columns:
        rename_map["distance_run_km"] = "distance_km"

    if rename_map:
        df = df.rename(columns=rename_map)
    
    # fix for card number column (some files become cardno, others become card_no)
    if "card_no" in df.columns and "cardno" in df.columns:
        df["card_no"] = df["card_no"].fillna(df["cardno"])
        df = df.drop(columns=["cardno"])
    elif "cardno" in df.columns and "card_no" not in df.columns:
        df = df.rename(columns={"cardno": "card_no"})


    # 2) Standardize NA 
    for col in df.columns:
        if df[col].dtype == object or df[col].dtype.name == "string":
            df[col] = (
                df[col]
                .astype("string")
                .str.strip()
                .replace(NA_VALUES, pd.NA)
            )

    # 3) Parse travel date/time into trip_start_dt and trip_end_dt
    if "travel_date" in df.columns and "travel_time" in df.columns:
        date_start_str, date_end_str = split_range_field(df["travel_date"])
        time_start_str, time_end_str = split_range_field(df["travel_time"])

        start_date = pd.to_datetime(date_start_str, format="%d/%m/%Y", errors="coerce")
        end_date = pd.to_datetime(date_end_str, format="%d/%m/%Y", errors="coerce")

        start_time = pd.to_datetime(time_start_str, format="%H:%M:%S", errors="coerce").dt.strftime("%H:%M:%S")
        end_time = pd.to_datetime(time_end_str, format="%H:%M:%S", errors="coerce").dt.strftime("%H:%M:%S")

        df["trip_start_dt"] = pd.to_datetime(
            start_date.dt.strftime("%Y-%m-%d") + " " + start_time,
            errors="coerce",
        )

        df["trip_end_dt"] = pd.to_datetime(
            end_date.dt.strftime("%Y-%m-%d") + " " + end_time,
            errors="coerce",
        )

        df["duration_min"] = (df["trip_end_dt"] - df["trip_start_dt"]).dt.total_seconds() / 60.0
    else:
        df["trip_start_dt"] = pd.NaT
        df["trip_end_dt"] = pd.NaT
        df["duration_min"] = pd.NA
    


    # 4) Convert numeric columns
    for col in [
        "taxi_fare", "admin_fee", "distance_km",
        "pickup_latitude", "pickup_longitude", "destination_latitude", "destination_longitude",
        "pickup_x", "pickup_y", "destination_x", "destination_y"
    ]:
        if col in df.columns:
            df[col] = coerce_numeric(df[col])

    # Make sure key money columns exist (so downstream logic doesn't crash)
    if "taxi_fare" not in df.columns:
        df["taxi_fare"] = pd.NA
    if "admin_fee" not in df.columns:
        df["admin_fee"] = pd.NA

    # create total_cost column for easy computation
    df["total_cost"] = coerce_numeric(df["taxi_fare"]) + coerce_numeric(df["admin_fee"])

    # 5) Flags
    required_for_analysis = ["trip_start_dt", "trip_end_dt", "taxi_fare", "admin_fee"]
    missing_required = pd.Series(False, index=df.index)
    for c in required_for_analysis:
        missing_required = missing_required | df[c].isna()
    df["is_incomplete_trip"] = missing_required

    # Individual logical error flags
    df["error_negative_duration"] = pd.Series(False, index=df.index)
    df["error_negative_fare"] = pd.Series(False, index=df.index)
    df["error_negative_admin"] = pd.Series(False, index=df.index)
    df["error_negative_distance"] = pd.Series(False, index=df.index)
    df["error_invalid_pickup_lat"] = pd.Series(False, index=df.index)
    df["error_invalid_pickup_lon"] = pd.Series(False, index=df.index)
    df["error_invalid_dest_lat"] = pd.Series(False, index=df.index)
    df["error_invalid_dest_lon"] = pd.Series(False, index=df.index)

    # Duration must be >0 if start/end exist
    df["error_negative_duration"] = (
        df["trip_start_dt"].notna() & df["trip_end_dt"].notna() &
        (pd.to_numeric(df["duration_min"], errors="coerce") <= 0)
    )

    # Money should not be negative
    df["error_negative_fare"] = coerce_numeric(df["taxi_fare"]) < 0
    df["error_negative_admin"] = coerce_numeric(df["admin_fee"]) < 0
    
    # Distance should not be negative (only check if column exists)
    if "distance_km" in df.columns:
        df["error_negative_distance"] = coerce_numeric(df["distance_km"]) < 0

    # Lat/long sanity check
    if "pickup_latitude" in df.columns:
        df["error_invalid_pickup_lat"] = (
            df["pickup_latitude"].notna() &
            ((df["pickup_latitude"] < -90) | (df["pickup_latitude"] > 90))
        )
    if "pickup_longitude" in df.columns:
        df["error_invalid_pickup_lon"] = (
            df["pickup_longitude"].notna() &
            ((df["pickup_longitude"] < -180) | (df["pickup_longitude"] > 180))
        )
    if "destination_latitude" in df.columns:
        df["error_invalid_dest_lat"] = (
            df["destination_latitude"].notna() &
            ((df["destination_latitude"] < -90) | (df["destination_latitude"] > 90))
        )
    if "destination_longitude" in df.columns:
        df["error_invalid_dest_lon"] = (
            df["destination_longitude"].notna() &
            ((df["destination_longitude"] < -180) | (df["destination_longitude"] > 180))
        )

    # Combined logical error flag (any error)
    df["has_logical_error"] = (
        df["error_negative_duration"] |
        df["error_negative_fare"] |
        df["error_negative_admin"] |
        df["error_negative_distance"] |
        df["error_invalid_pickup_lat"] |
        df["error_invalid_pickup_lon"] |
        df["error_invalid_dest_lat"] |
        df["error_invalid_dest_lon"]
    )

    # Duplicate flag using (taxi_no, trip_start_dt) as composite key
    if "taxi_no" in df.columns:
        key_mask = df["taxi_no"].notna() & df["trip_start_dt"].notna()
        df["is_duplicate"] = False
        df.loc[key_mask, "is_duplicate"] = df.loc[key_mask].duplicated(
            subset=["taxi_no", "trip_start_dt"], keep="first"
        )
    else:
        df["is_duplicate"] = False

    df["is_valid_trip"] = (
        ~df["is_incomplete_trip"] &
        ~df["has_logical_error"] &
        ~df["is_duplicate"]
    )

    return df


# Main incremental processing pipeline

def main(raw_dir: Path, processed_dir: Path) -> None:
    raw_dir = raw_dir.resolve()
    processed_dir = processed_dir.resolve()

    if not raw_dir.exists():
        raise FileNotFoundError(f"raw_dir not found: {raw_dir}")

    parts_dir = processed_dir / "cleaned_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = processed_dir / "clean_manifest.json"
    cleaned_files = load_manifest(manifest_path)

    raw_files = discover_raw_csvs(raw_dir)
    new_files = [p for p in raw_files if p.name not in cleaned_files]

    if not new_files:
        print("[info] no new raw files to clean.")
    else:
        for csv_path in new_files:
            cleaned = clean_one_file(csv_path)

            out_name = csv_path.name.replace(".csv", "_clean.csv")
            out_path = parts_dir / out_name
            cleaned.to_csv(out_path, index=False)

            cleaned_files.add(csv_path.name)
            print(f"[ok] cleaned {csv_path.name} -> {out_name}")

        save_manifest(manifest_path, cleaned_files)
        print(f"[done] cleaned {len(new_files)} new file(s).")

    # Rebuild combined dataset from cleaned parts 
    part_files = sorted(parts_dir.glob("*_clean.csv"))
    if not part_files:
        raise FileNotFoundError(f"no cleaned parts found in: {parts_dir}")

    df_all = pd.concat([pd.read_csv(p) for p in part_files], ignore_index=True)

    # Parse datetime columns back from CSV
    for col in ["trip_start_dt", "trip_end_dt"]:
        if col in df_all.columns:
            df_all[col] = pd.to_datetime(df_all[col], errors="coerce")

    #global >95th percentile cost outlier flag after combining 
    df_all["total_cost"] = pd.to_numeric(df_all["total_cost"], errors="coerce")

    df_all["is_outlier"] = False
    cost_nonnull = df_all["total_cost"].notna()

    if cost_nonnull.any():
        cutoff_95 = df_all.loc[cost_nonnull, "total_cost"].quantile(0.95)
        df_all.loc[cost_nonnull, "is_outlier"] = df_all.loc[cost_nonnull, "total_cost"] >= cutoff_95
    else:
        cutoff_95 = None
    

    combined_path = processed_dir / "trips_clean.csv"
    df_all.to_csv(combined_path, index=False)

    print(f"[done] wrote combined dataset: {combined_path}")



    # calculate dataset time coverage 
    if "trip_start_dt" in df_all.columns:
        start_dt = df_all["trip_start_dt"].min()
        end_dt = df_all["trip_start_dt"].max()

        if pd.notna(start_dt) and pd.notna(end_dt):
            duration_days = (end_dt - start_dt).days

            print("\n[dataset coverage]")
            print(f"start date: {start_dt.date()}")
            print(f"end date:   {end_dt.date()}")
            print(f"span:       {duration_days} days")
    
    # some summary stats
    n = len(df_all)
    n_incomplete = int(df_all["is_incomplete_trip"].sum())
    n_logical = int(df_all["has_logical_error"].sum())
    n_dup = int(df_all["is_duplicate"].sum())
    n_outlier = int(df_all["is_outlier"].sum())
    n_valid = int(df_all["is_valid_trip"].sum())

    print("\n[summary]")
    print(f"total rows: {n}")
    print(f"valid trips: {n_valid}")
    print(f"incomplete trips: {n_incomplete}")
    print(f"logical errors: {n_logical}")
    
    # Breakdown of logical error types
    if n_logical > 0:
        print("\n[logical error breakdown]")
        print(f"  negative duration: {int(df_all['error_negative_duration'].sum())}")
        print(f"  negative fare: {int(df_all['error_negative_fare'].sum())}")
        print(f"  negative admin fee: {int(df_all['error_negative_admin'].sum())}")
        print(f"  negative distance: {int(df_all['error_negative_distance'].sum())}")
        print(f"  invalid pickup latitude: {int(df_all['error_invalid_pickup_lat'].sum())}")
        print(f"  invalid pickup longitude: {int(df_all['error_invalid_pickup_lon'].sum())}")
        print(f"  invalid destination latitude: {int(df_all['error_invalid_dest_lat'].sum())}")
        print(f"  invalid destination longitude: {int(df_all['error_invalid_dest_lon'].sum())}")
    
    print(f"\nduplicates: {n_dup}")
    print(f"outliers (95th pct total_cost): {n_outlier}")

    if cutoff_95 is not None:
        print(f"outlier cutoff value: {cutoff_95:.2f}")

# Run the pipeline
main(
    Path("data_raw"),
    Path("data_processed")
)