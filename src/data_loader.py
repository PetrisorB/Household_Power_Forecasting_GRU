from pathlib import Path
import urllib.request
import zipfile
import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

BASE_FEATURES = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def download_uci_dataset(data_dir: str = "data") -> Path:
    """Download and extract the official UCI household power dataset if missing."""
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    zip_path = data_path / "household_power_consumption.zip"
    txt_path = data_path / "household_power_consumption.txt"

    if not txt_path.exists():
        if not zip_path.exists():
            print(f"Downloading UCI archive to {zip_path}...")
            urllib.request.urlretrieve(UCI_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_path)

    return txt_path


def load_hourly_raw(data_dir: str = "data") -> pd.DataFrame:
    """Load raw minute-level CSV, parse timestamps, and resample to hourly means."""
    txt_path = download_uci_dataset(data_dir)

    df_raw = pd.read_csv(
        txt_path,
        sep=";",
        na_values=["?", "nan", "NaN", ""],
        low_memory=False,
    )

    df_raw["datetime"] = pd.to_datetime(
        df_raw["Date"].astype(str) + " " + df_raw["Time"].astype(str),
        format="%d/%m/%Y %H:%M:%S",
    )
    df = df_raw.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()

    for col in BASE_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[BASE_FEATURES].resample("h").mean()


def impute_missing_hours_causal(df_hourly: pd.DataFrame) -> pd.DataFrame:
    """
    Fill completely missing hours without future leakage:
    1. Iterative weekly seasonal lag (168h, up to 4 weeks back)
    2. Daily seasonal lag fallback (24h)
    3. Forward fill for any leading edge gaps
    """
    df_clean = df_hourly.copy()
    for _ in range(4):
        df_clean = df_clean.fillna(df_clean.shift(168))
    df_clean = df_clean.fillna(df_clean.shift(24)).ffill()

    remaining_nans = int(df_clean.isna().sum().sum())
    if remaining_nans != 0:
        raise ValueError(f"Causal imputation left {remaining_nans} NaN values.")

    return df_clean


def load_clean_hourly_data(data_dir: str = "data") -> pd.DataFrame:
    """End-to-end loader returning a gap-free hourly DataFrame."""
    df_hourly = load_hourly_raw(data_dir)
    return impute_missing_hours_causal(df_hourly)


if __name__ == "__main__":
    df_clean = load_clean_hourly_data()
    print(f"Clean hourly dataset: {df_clean.shape}")
    print(f"Range: {df_clean.index.min()} -> {df_clean.index.max()}")
    print(f"Remaining NaNs: {int(df_clean.isna().sum().sum())}")