import numpy as np
import logging

from diagnostics import compute_all_diagnostics

logger = logging.getLogger("ts_forecast")


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def mse(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)


def rmse(y_true, y_pred):
    return np.sqrt(mse(y_true, y_pred))


def mape(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / np.clip(y_true, a_min=1e-10, a_max=None))) * 100.0


def smape(y_true, y_pred):
    return 100.0 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred)))


def mase(y_true, y_pred, naive_mae):
    if naive_mae == 0:
        return np.inf
    return mae(y_true, y_pred) / naive_mae


def compute_all_metrics(y_true, y_pred, naive_mae=None):
    result = {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE": mape(y_true, y_pred) if np.any(y_true != 0) else np.inf,
        "sMAPE": smape(y_true, y_pred),
    }
    if naive_mae is not None:
        result["MASE"] = mase(y_true, y_pred, naive_mae)

    # Диагностика остатков (Ljung-Box, Durbin-Watson, Jarque-Bera, KPSS и др.)
    try:
        diag = compute_all_diagnostics(y_true, y_pred)
        result.update(diag)
        lbox_passed = diag.get("ljung_box_passed", False)
        dw_passed = diag.get("dw_passed", False)
        kpss_passed = diag.get("kpss_passed", False)
        logger.info(
            f"Диагностика остатков: Ljung-Box={'OK' if lbox_passed else 'FAIL'}, "
            f"DW={'OK' if dw_passed else 'FAIL'}, "
            f"JB={'OK' if diag.get('jb_passed') else 'FAIL'}, "
            f"KPSS={'OK' if kpss_passed else 'FAIL'}"
        )
    except Exception as e:
        logger.warning(f"Не удалось вычислить диагностики остатков: {e}")

    return result
