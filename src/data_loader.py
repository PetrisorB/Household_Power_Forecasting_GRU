import os
import urllib.request
import zipfile
import pandas as pd

UCI_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)

COLS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]


def fetch_dataset(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "household_power_consumption.zip")
    txt_path = os.path.join(data_dir, "household_power_consumption.txt")

    # download and unzip only if the txt file isn't already there
    if not os.path.exists(txt_path):
        if not os.path.exists(zip_path):
            print("Downloading UCI dataset...")
            urllib.request.urlretrieve(UCI_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(data_dir)

    return txt_path


def get_hourly_data(data_dir="data"):
    txt_path = fetch_dataset(data_dir)

    # raw UCI file uses ';' as separator and '?' for missing sensor readings
    raw_df = pd.read_csv(
        txt_path,
        sep=";",
        na_values="?",
        low_memory=False,
    )

    # merge Date and Time columns into a proper datetime index
    timestamps = pd.to_datetime(
        raw_df["Date"] + " " + raw_df["Time"],
        format="%d/%m/%Y %H:%M:%S",
    )
    df = raw_df.drop(columns=["Date", "Time"])
    df.index = timestamps
    df = df.sort_index()

    # ensure all power/voltage columns are numeric
    for c in COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # downsample from 1-minute intervals to 1-hour averages
    hourly_df = df[COLS].resample("h").mean()
    return hourly_df


if __name__ == "__main__":
    df_h = get_hourly_data()
    n_missing = df_h["Global_active_power"].isna().sum()
    print("Hourly shape:", df_h.shape)
    print("Missing hours:", n_missing)