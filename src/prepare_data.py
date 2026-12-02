"""Prepare DFW departures from BTS monthly flight archives."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "results" / "tables"

PERIODS = (
    [(2025, month) for month in range(10, 13)]
    + [(2026, month) for month in range(1, 10)]
)

# Retain predictors, identifiers, descriptions, and outcome audit fields.
# This is a storage selection, NOT the model's feature list.
KEEP_COLUMNS = [
    "Year",
    "Month",
    "DayofMonth",
    "DayOfWeek",
    "FlightDate",
    "Reporting_Airline",
    "DOT_ID_Reporting_Airline",
    "Flight_Number_Reporting_Airline",
    "OriginAirportID",
    "Origin",
    "DestAirportID",
    "Dest",
    "DestCityName",
    "DestState",
    "CRSDepTime",
    "CRSArrTime",
    "CRSElapsedTime",
    "Distance",
    "ArrDelay",
    "ArrDel15",
    "Cancelled",
    "CancellationCode",
    "Diverted",
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "SecurityDelay",
    "LateAircraftDelay",
]

def load_month(year, month):
    """Load selected columns for DFW departures from one monthly ZIP."""
    filename = (
        "On_Time_Reporting_Carrier_On_Time_Performance_"
        f"1987_present_{year}_{month}.zip"
    )
    path = RAW_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(f"Missing monthly archive: {path}")

    dfw_chunks = []
    source_rows = 0

    with ZipFile(path) as archive:
        csv_names = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if len(csv_names) != 1:
            raise ValueError(f"Expected exactly one CSV in {filename}")

        with archive.open(csv_names[0]) as csv_file:
            for chunk in pd.read_csv(
                csv_file,
                usecols=KEEP_COLUMNS,
                dtype={
                    "Origin": "string",
                    "Dest": "string",
                    "Reporting_Airline": "string",
                    "CancellationCode": "string",
                },
                chunksize=100_000,
                low_memory=False,
            ):
                source_rows += len(chunk)
                dfw_chunks.append(
                    chunk.loc[chunk["Origin"].eq("DFW")].copy()
                )

    dfw = pd.concat(dfw_chunks, ignore_index=True)

    if dfw.empty:
        raise ValueError(f"No DFW departures found in {filename}")

    dfw["FlightDate"] = pd.to_datetime(
        dfw["FlightDate"], errors="raise"
    )

    correct_period = (
        dfw["FlightDate"].dt.year.eq(year)
        & dfw["FlightDate"].dt.month.eq(month)
        & dfw["Year"].eq(year)
        & dfw["Month"].eq(month)
    )

    if not correct_period.all():
        raise ValueError(f"Unexpected flight dates in {filename}")

    # Preserve the source filename for traceability.
    dfw["source_file"] = filename

    summary = {
        "year": year,
        "month": month,
        "source_rows": source_rows,
        "dfw_rows": len(dfw),
    }

    return dfw, summary

def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    monthly_data = []
    summaries = []

    for year, month in PERIODS:
        print(f"Processing {year}-{month:02d}...", flush=True)

        dfw, summary = load_month(year, month)
        monthly_data.append(dfw)
        summaries.append(summary)

        print(f"  DFW departures: {len(dfw):,}")

    combined = pd.concat(monthly_data, ignore_index=True)
    combined = combined.sort_values(
        ["FlightDate", "CRSDepTime"],
        kind="stable",
    ).reset_index(drop=True)

    output_path = PROCESSED_DIR / "dfw_departures.parquet"
    combined.to_parquet(output_path, index=False)

    summary_table = pd.DataFrame(summaries)
    summary_table.to_csv(
        TABLES_DIR / "monthly_loading_summary.csv",
        index=False,
    )

    print("\nMonthly loading summary:")
    print(summary_table.to_string(index=False))
    print(f"\nTotal DFW departures: {len(combined):,}")
    print(f"Saved: {output_path.name}")


if __name__ == "__main__":
    main()