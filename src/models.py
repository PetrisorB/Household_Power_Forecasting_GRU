from tensorflow.keras import layers, models, optimizers


def predict_seasonal_naive(X_scaled, horizon=24):
    # col 0 is Global_active_power; last 24h of the 72h input = same hours yesterday
    return X_scaled[:, -horizon:, 0]


def build_lstm_baseline(input_shape, horizon=24, units=64, dropout=0.2, lr=1e-3):
    inp = layers.Input(shape=input_shape)
    x = layers.LSTM(units, return_sequences=False)(inp)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(horizon)(x)

    model = models.Model(inputs=inp, outputs=out, name="lstm_multistep_base")
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model


if __name__ == "__main__":
    from src.data_loader import load_clean_hourly_data
    from src.features import add_features, prepare_splits
    from src.metrics import inverse_target, evaluate_predictions

    df = add_features(load_clean_hourly_data())
    data = prepare_splits(df)

    naive_scaled = predict_seasonal_naive(data["X_test_base"])
    naive_kw = inverse_target(naive_scaled, data["target_scaler"])
    scores = evaluate_predictions(data["y_test_kw"], naive_kw, data["mase_scale"])

    print(
        f"Seasonal Naive (24h) -> RMSE: {scores['rmse']:.4f} kW | "
        f"MAE: {scores['mae']:.4f} kW | MASE: {scores['mase']:.4f}"
    )