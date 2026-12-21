import numpy as np
from sklearn.preprocessing import MinMaxScaler
from src.data_loader import BASE_FEATURES, load_clean_hourly_data

TARGET = "Global_active_power"

ENRICHED_COLS = BASE_FEATURES + [
    "gap_roll_mean_6h",
    "gap_roll_std_6h",
    "gap_roll_mean_24h",
    "gap_roll_std_24h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def add_features(hourly_df):
    df = hourly_df.copy()

    # backward-looking rolling stats (no future values used)
    df["gap_roll_mean_6h"] = df[TARGET].rolling(6, min_periods=6).mean()
    df["gap_roll_std_6h"] = df[TARGET].rolling(6, min_periods=6).std()
    df["gap_roll_mean_24h"] = df[TARGET].rolling(24, min_periods=24).mean()
    df["gap_roll_std_24h"] = df[TARGET].rolling(24, min_periods=24).std()

    # cyclical encodings so 23:00 -> 00:00 and Sun -> Mon stay continuous
    hour = df.index.hour
    dow = df.index.dayofweek
    df["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)

    # drop first 23 warm-up rows where 24h rolling window is incomplete
    return df.dropna().copy()


def build_windows(arr, lookback=72, horizon=24, target_idx=0):
    n_samples = len(arr) - lookback - horizon + 1
    X = np.empty((n_samples, lookback, arr.shape[1]), dtype=np.float32)
    y = np.empty((n_samples, horizon), dtype=np.float32)

    for i in range(n_samples):
        X[i] = arr[i : i + lookback]
        y[i] = arr[i + lookback : i + lookback + horizon, target_idx]

    return X, y


def prepare_splits(df_feat, lookback=72, horizon=24, seasonal_m=24):
    n = len(df_feat)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = df_feat.iloc[:train_end]
    val_df = df_feat.iloc[train_end:val_end]
    test_df = df_feat.iloc[val_end:]

    # seasonal naive denominator computed strictly on training set
    train_y = train_df[TARGET].values
    mase_scale = float(np.mean(np.abs(train_y[seasonal_m:] - train_y[:-seasonal_m])))

    # fit scalers on train only to prevent data leakage
    scaler_base = MinMaxScaler()
    X_tr_b = scaler_base.fit_transform(train_df[BASE_FEATURES].values)
    X_va_b = scaler_base.transform(val_df[BASE_FEATURES].values)
    X_te_b = scaler_base.transform(test_df[BASE_FEATURES].values)

    scaler_enr = MinMaxScaler()
    X_tr_e = scaler_enr.fit_transform(train_df[ENRICHED_COLS].values)
    X_va_e = scaler_enr.transform(val_df[ENRICHED_COLS].values)
    X_te_e = scaler_enr.transform(test_df[ENRICHED_COLS].values)

    target_scaler = MinMaxScaler()
    target_scaler.fit(train_df[[TARGET]].values)

    X_train_base, y_train = build_windows(X_tr_b, lookback, horizon)
    X_val_base, y_val = build_windows(X_va_b, lookback, horizon)
    X_test_base, y_test = build_windows(X_te_b, lookback, horizon)

    X_train_enr, _ = build_windows(X_tr_e, lookback, horizon)
    X_val_enr, _ = build_windows(X_va_e, lookback, horizon)
    X_test_enr, _ = build_windows(X_te_e, lookback, horizon)

    # unscaled ground truth in kW for test evaluation
    _, y_test_kw = build_windows(test_df[[TARGET]].values, lookback, horizon)
    test_dates = test_df.index[lookback : len(test_df) - horizon + 1]

    return {
        "X_train_base": X_train_base,
        "X_val_base": X_val_base,
        "X_test_base": X_test_base,
        "X_train_enr": X_train_enr,
        "X_val_enr": X_val_enr,
        "X_test_enr": X_test_enr,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "y_test_kw": y_test_kw,
        "test_dates": test_dates,
        "target_scaler": target_scaler,
        "mase_scale": mase_scale,
    }


if __name__ == "__main__":
    hourly = load_clean_hourly_data()
    feat_df = add_features(hourly)
    splits = prepare_splits(feat_df)
    print("Base train shape:", splits["X_train_base"].shape)
    print("Enriched train shape:", splits["X_train_enr"].shape)
    print("Test shape:", splits["X_test_enr"].shape)
    print("MASE scale (kW):", round(splits["mase_scale"], 6))