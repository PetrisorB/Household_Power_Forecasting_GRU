import numpy as np


def inverse_target(y_scaled, target_scaler):
    return target_scaler.inverse_transform(
        y_scaled.reshape(-1, 1)
    ).reshape(y_scaled.shape)


def evaluate_predictions(y_true_kw, y_pred_kw, mase_scale):
    err = y_true_kw - y_pred_kw
    sq_err = err ** 2
    abs_err = np.abs(err)

    rmse = float(np.sqrt(np.mean(sq_err)))
    mae = float(np.mean(abs_err))
    mase = float(mae / mase_scale)

    # error per forecast step (t+1 .. t+24)
    horizon_rmse = np.sqrt(np.mean(sq_err, axis=0))
    horizon_mae = np.mean(abs_err, axis=0)
    horizon_mase = horizon_mae / mase_scale

    return {
        "rmse": rmse,
        "mae": mae,
        "mase": mase,
        "horizon_rmse": horizon_rmse,
        "horizon_mae": horizon_mae,
        "horizon_mase": horizon_mase,
    }