"""Shared data preparation for the Uber customer-cancellation project.

Used by notebooks 03, 04 and baseline_ablation_pcallah2, and by
reports/make_baseline_figures.py. It has two functions:

1. prepare_data() filters the raw bookings, creates the target and builds the
   time features.
2. create_preprocessor() builds the imputing, scaling and encoding steps that go
   in front of a model in a scikit-learn Pipeline.

The preprocessor is returned unfitted. Split the data first, then fit the whole
pipeline on the training rows so nothing is learned from validation or test data.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_data(df, features=None):
    """Turn the raw bookings table into model-ready features and a binary target.

    Keeps only "Completed" and "Cancelled by Customer" bookings; every other
    status is dropped. Adds Hour, DayOfWeek and Month from the booking date and
    time. The input DataFrame is not modified.

    Args:
        df: Raw bookings, with at least the "Booking Status", "Date" and "Time"
            columns plus any raw columns named in `features`.
        features: Columns to return in X. Can be raw columns or the derived
            Hour, DayOfWeek and Month. None uses the six default booking-time
            features, which do not include Avg VTAT.

    Returns:
        (X, y): X is a DataFrame of the chosen features. y is an integer Series
        (0 = completed, 1 = cancelled by customer). Both keep the row index from
        `df`, so they can be matched back to the raw data.
    """
    # Work on a copy so the caller's DataFrame stays unchanged.
    df = df.copy()

    target_map = {
        "Completed": 0,
        "Cancelled by Customer": 1
    }

    # Statuses not in target_map become NaN, so dropping rows with a missing
    # target also filters out every other booking outcome.
    df["target"] = df["Booking Status"].map(target_map)
    df = df.dropna(subset=["target"]).copy()
    # The NaNs made this column float; with them gone, convert back to int.
    df["target"] = df["target"].astype(int)

    # Derive the time features. errors="coerce" turns unreadable dates or times
    # into missing values, which the preprocessor's imputer can fill later.
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Hour"] = pd.to_datetime(
        df["Time"], format="%H:%M:%S", errors="coerce"
    ).dt.hour
    # pandas numbers the days Monday = 0 to Sunday = 6.
    df["DayOfWeek"] = df["Date"].dt.dayofweek
    df["Month"] = df["Date"].dt.month

    # By default, use only details from the booking itself. Payment Method,
    # Ride Distance and Booking Value are left out because they leak the target:
    # in this dataset they are always missing for customer cancellations and
    # never missing for completed rides.
    if features is None:
        features = [
            "Vehicle Type",
            "Pickup Location",
            "Drop Location",
            "Hour",
            "DayOfWeek",
            "Month"
        ]

    X = df[features].copy()
    y = df["target"].copy()

    return X, y


def create_preprocessor(features=None):
    """Build an unfitted preprocessor for the chosen features.

    Numeric columns get median imputation and standard scaling. Categorical
    columns get most-frequent imputation and one-hot encoding.

    Args:
        features: Names of the columns to process. None uses the same six
            defaults as prepare_data(). Names missing from the numeric and
            categorical lists below are ignored without an error, so a new
            feature must be added to one of those lists to reach the model.

    Returns:
        An unfitted ColumnTransformer. Use it as the first step of a Pipeline
        with the model, so its statistics and categories are learned only from
        the data passed to the pipeline's fit().
    """
    # Keep these defaults in sync with the ones in prepare_data().
    if features is None:
        features = [
            "Vehicle Type",
            "Pickup Location",
            "Drop Location",
            "Hour",
            "DayOfWeek",
            "Month"
        ]

    # Sort the requested columns by type. These lists cover every supported
    # column, not just the ones in use: they include the leaky columns excluded
    # from the defaults, so being listed here does not make a column safe to use.
    numeric_features = [
        col for col in features
        if col in [
            "Hour", "DayOfWeek", "Month",
            "Avg VTAT", "Ride Distance", "Booking Value"
        ]
    ]

    categorical_features = [
        col for col in features
        if col in ["Vehicle Type", "Pickup Location",
                   "Drop Location", "Payment Method"]
    ]

    # Scaling puts numeric features on a similar scale, which helps logistic
    # regression. Tree-based models such as random forest don't need it.
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # handle_unknown="ignore" encodes a category not seen during fitting (such
    # as a new location) as all zeros instead of raising an error.
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # ColumnTransformer drops any column not assigned to a transformer
    # (remainder="drop" is its default).
    return ColumnTransformer([
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ])