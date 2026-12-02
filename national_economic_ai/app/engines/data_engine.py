"""
data_engine.py - "Government data collection and validation".

Job: take raw data (CSV from DCS, CBSL, ministries ...), check it is clean,
and give back a tidy pandas table.  Nothing in here talks to the database
or the web, so it is easy to read and test.
"""
import pandas as pd

from app.config import SECTORS

REQUIRED_COLUMNS = ["sector", "year", "gdp_value", "source"]
MIN_YEARS = 6        # the forecast back-test needs some history


class DataValidationError(Exception):
    """Raised when incoming data is not good enough to use."""


def load_csv(path) -> pd.DataFrame:
    """Read a CSV file and validate it."""
    df = pd.read_csv(path)
    return validate(df)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check columns, missing values, negative numbers and unknown sectors."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Missing columns: {missing_cols}")

    if df[REQUIRED_COLUMNS].isnull().any().any():
        raise DataValidationError("Data contains empty cells.")

    df = df.copy()
    df["sector"] = df["sector"].str.lower().str.strip()

    unknown = set(df["sector"]) - set(SECTORS)
    if unknown:
        raise DataValidationError(f"Unknown sectors: {sorted(unknown)}")

    if (df["gdp_value"] < 0).any():
        raise DataValidationError("gdp_value cannot be negative.")

    if df.duplicated(subset=["sector", "year"]).any():
        raise DataValidationError("Duplicate (sector, year) rows found.")

    missing_sectors = set(SECTORS) - set(df["sector"])
    if missing_sectors:
        raise DataValidationError(f"No data for sectors: {sorted(missing_sectors)}")

    # Growth maths needs unbroken yearly history, the same years for every sector.
    year_sets = {s: sorted(g["year"].astype(int)) for s, g in df.groupby("sector")}
    for sector, years in year_sets.items():
        if len(years) < MIN_YEARS:
            raise DataValidationError(f"'{sector}' has {len(years)} years; at least {MIN_YEARS} are needed.")
        if years != list(range(years[0], years[-1] + 1)):
            raise DataValidationError(f"'{sector}' has gaps in its years.")
    if len({tuple(y) for y in year_sets.values()}) > 1:
        raise DataValidationError("Every sector must cover the same years.")

    return df.sort_values(["sector", "year"]).reset_index(drop=True)
