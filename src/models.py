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


def build_gru_1layer(input_shape, horizon=24, units=64, dropout=0.2, lr=1e-3, name="gru_1l"):
    inp = layers.Input(shape=input_shape)
    x = layers.GRU(units, return_sequences=False)(inp)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(horizon)(x)

    model = models.Model(inputs=inp, outputs=out, name=name)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_gru_stacked(input_shape, horizon=24, u1=64, u2=32, dropout=0.2, lr=1e-3, name="gru_2l_stacked"):
    inp = layers.Input(shape=input_shape)
    x = layers.GRU(u1, return_sequences=True)(inp)
    x = layers.Dropout(dropout)(x)
    x = layers.GRU(u2, return_sequences=False)(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(horizon)(x)

    model = models.Model(inputs=inp, outputs=out, name=name)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss="mse",
        metrics=["mae"],
    )
    return model