import os
import time
import random
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import callbacks

from src.data_loader import load_clean_hourly_data
from src.features import add_features, prepare_splits
from src.metrics import inverse_target, evaluate_predictions
from src.models import (
    predict_seasonal_naive,
    build_lstm_baseline,
    build_gru_1layer,
    build_gru_stacked,
)

SEED = 42
BATCH_SIZE = 128
MAX_EPOCHS = 40
RESULTS_DIR = "results"
ARTIFACTS_DIR = "artifacts"


def set_seeds(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def run_model(name, feat_desc, build_fn, X_tr, y_tr, X_va, y_va, X_te, data):
    print(f"\n--- Training {name} | input={X_tr.shape[1:]} ---")
    set_seeds(SEED)

    model = build_fn(input_shape=X_tr.shape[1:])
    os.makedirs(os.path.join(ARTIFACTS_DIR, "models"), exist_ok=True)
    ckpt_path = os.path.join(ARTIFACTS_DIR, "models", f"{model.name}.keras")

    cb = [
        callbacks.EarlyStopping(
            monitor="val_loss", patience=7, restore_best_weights=True, verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=ckpt_path, monitor="val_loss", save_best_only=True, verbose=0
        ),
    ]

    t0 = time.perf_counter()
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb,
        shuffle=True,
        verbose=1,
    )
    elapsed = round(time.perf_counter() - t0, 2)

    preds_scaled = model.predict(X_te, batch_size=256, verbose=0)
    preds_kw = inverse_target(preds_scaled, data["target_scaler"])
    scores = evaluate_predictions(data["y_test_kw"], preds_kw, data["mase_scale"])

    row = {
        "Model": name,
        "Features": feat_desc,
        "Params": int(model.count_params()),
        "Epochs": len(hist.history["loss"]),
        "Train_Time_s": elapsed,
        "RMSE_kW": round(scores["rmse"], 4),
        "MAE_kW": round(scores["mae"], 4),
        "MASE_m24": round(scores["mase"], 4),
    }
    return row, scores, preds_kw, hist.history


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    df_clean = load_clean_hourly_data()
    df_feat = add_features(df_clean)
    data = prepare_splits(df_feat)

    summary_rows = []
    horizon_rows = []
    predictions = {}
    histories = {}

    # M1: Seasonal Naive (24h)
    naive_scaled = predict_seasonal_naive(data["X_test_base"])
    naive_kw = inverse_target(naive_scaled, data["target_scaler"])
    naive_scores = evaluate_predictions(data["y_test_kw"], naive_kw, data["mase_scale"])
    predictions["M1_Seasonal_Naive_24h"] = naive_kw

    summary_rows.append({
        "Model": "M1: Seasonal Naive (24h)",
        "Features": "1 (Target lag 24h)",
        "Params": 0,
        "Epochs": 0,
        "Train_Time_s": 0.0,
        "RMSE_kW": round(naive_scores["rmse"], 4),
        "MAE_kW": round(naive_scores["mae"], 4),
        "MASE_m24": round(naive_scores["mase"], 4),
    })
    horizon_rows.append({
        "Model": "M1: Seasonal Naive (24h)",
        **{f"RMSE_t+{h}h": round(float(naive_scores["horizon_rmse"][h - 1]), 4) for h in [1, 6, 12, 18, 24]},
    })

    # M2 - M5 neural ablation suite
    experiments = [
        ("M2_LSTM_MultiStep_Base", "M2: LSTM Multi-Step (1L, 64)", "7 (Base)",
         build_lstm_baseline, data["X_train_base"], data["X_val_base"], data["X_test_base"]),
        ("M3_GRU_1L_Base", "M3: GRU Simple (1L, 64)", "7 (Base)",
         lambda input_shape: build_gru_1layer(input_shape, name="gru_1l_base"),
         data["X_train_base"], data["X_val_base"], data["X_test_base"]),
        ("M4_GRU_1L_Rolling", "M4: GRU (1L, 64) + Rolling", "15 (Base + Rolling + Cyclical)",
         lambda input_shape: build_gru_1layer(input_shape, name="gru_1l_rolling"),
         data["X_train_enr"], data["X_val_enr"], data["X_test_enr"]),
        ("M5_GRU_2L_Stacked_Rolling", "M5: GRU Stacked (2L, 64->32) + Rolling", "15 (Base + Rolling + Cyclical)",
         lambda input_shape: build_gru_stacked(input_shape, name="gru_2l_stacked_rolling"),
         data["X_train_enr"], data["X_val_enr"], data["X_test_enr"]),
    ]

    for key, label, feat_desc, fn, X_tr, X_va, X_te in experiments:
        row, sc, pred_kw, hist = run_model(
            label, feat_desc, fn, X_tr, data["y_train"], X_va, data["y_val"], X_te, data
        )
        summary_rows.append(row)
        horizon_rows.append({
            "Model": label,
            **{f"RMSE_t+{h}h": round(float(sc["horizon_rmse"][h - 1]), 4) for h in [1, 6, 12, 18, 24]},
        })
        predictions[key] = pred_kw
        histories[key] = hist

    df_summary = pd.DataFrame(summary_rows)
    naive_rmse = df_summary.loc[0, "RMSE_kW"]
    df_summary["RMSE_Gain_vs_Naive_%"] = ((naive_rmse - df_summary["RMSE_kW"]) / naive_rmse * 100).round(2)
    df_horizon = pd.DataFrame(horizon_rows)

    df_summary.to_csv(os.path.join(RESULTS_DIR, "test_results_summary.csv"), index=False)
    df_horizon.to_csv(os.path.join(RESULTS_DIR, "horizon_rmse_checkpoints.csv"), index=False)
    joblib.dump({"predictions": predictions, "histories": histories}, os.path.join(ARTIFACTS_DIR, "run_outputs.joblib"))

    print("\n=== Final Test Summary ===")
    print(df_summary.to_string(index=False))


if __name__ == "__main__":
    main()