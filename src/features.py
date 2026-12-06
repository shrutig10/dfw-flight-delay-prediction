"""Construct pre-departure predictors for flight-delay classification."""

import numpy as np
import pandas as pd


CATEGORICAL_FEATURES = [  # will use one hot encoding to represent these as binary features
    "Reporting_Airline",
    "Dest",
]

NUMERIC_FEATURES = [
    "Distance",
    "CRSElapsedTime",
    "departure_sin",
    "departure_cos",
    "arrival_sin",
    "arrival_cos",
    "month_sin",
    "month_cos",
    "weekday_sin",
    "weekday_cos",
]

REQUIRED_COLUMNS = [
    "Reporting_Airline",
    "Dest",
    "Distance",
    "CRSElapsedTime",
    "CRSDepTime",
    "CRSArrTime",
    "Month",
    "DayOfWeek",
]


def hhmm_to_minutes(series):
    """Convert valid HHMM values into minutes after midnight."""
    values = pd.to_numeric(series, errors="raise")

    valid = (
        values.notna()
        & values.mod(1).eq(0)
        & (
            (
                values.between(0, 2359)
                & values.mod(100).lt(60)
            )
            | values.eq(2400)
        )
    )

    if not valid.all():
        raise ValueError(
            f"Invalid scheduled times in {series.name}: "
            f"{values.loc[~valid].head().tolist()}"
        )

    # Treat 2400 as midnight for clock-time features.
    return ((values // 100) * 60 + values % 100) % 1440


def add_cyclical_features(output, values, period, prefix):
    """Add sine and cosine columns to the supplied feature dataframe."""
    angle = 2 * np.pi * values / period
    output[f"{prefix}_sin"] = np.sin(angle)
    output[f"{prefix}_cos"] = np.cos(angle)


def build_features(data):
    """Return an explicit set of predictors without modifying source data."""
    missing = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Construct a new dataframe, preventing audit/outcome columns
    # from accidentally entering the model.
    features = pd.DataFrame(index=data.index)

    for column in CATEGORICAL_FEATURES:
        features[column] = data[column].astype("string")

    for column in ["Distance", "CRSElapsedTime"]:
        values = pd.to_numeric(data[column], errors="raise")

        if (
            not np.isfinite(values.to_numpy(dtype=float)).all()
            or values.le(0).any()
        ):
            raise ValueError(f"Invalid values in {column}")

        features[column] = values.astype(float)

    departure_minutes = hhmm_to_minutes(data["CRSDepTime"])
    arrival_minutes = hhmm_to_minutes(data["CRSArrTime"])

    add_cyclical_features(
        features, departure_minutes, 1440, "departure"
    )
    add_cyclical_features(
        features, arrival_minutes, 1440, "arrival"
    )

    for column, maximum in [("Month", 12), ("DayOfWeek", 7)]:
        values = pd.to_numeric(data[column], errors="raise")

        if not (
            values.notna()
            & values.mod(1).eq(0)
            & values.between(1, maximum)
        ).all():
            raise ValueError(f"Invalid values in {column}")

        # Shift the first category to position zero in its cycle.
        prefix = "month" if column == "Month" else "weekday"
        add_cyclical_features(
            features, values - 1, maximum, prefix
        )

    return features[CATEGORICAL_FEATURES + NUMERIC_FEATURES]