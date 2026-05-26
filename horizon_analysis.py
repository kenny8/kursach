import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import logging

from metrics import mae, mse, rmse, mape, smape, mase as mase_metric

logger = logging.getLogger("ts_forecast")


def evaluate_progressive(model, test_df, scaler=None, step=10, naive_mae=None):
    """
    Анализ деградации качества прогноза по горизонту.

    Делает один прогноз на весь тест, затем вычисляет все метрики
    на каждом шаге h = step, 2*step, ..., len(test_df).

    Параметры:
        model: обученная модель с методом predict(horizon)
        test_df: DataFrame тестовых данных с колонкой "y"
        scaler: TimeSeriesScaler для обратного преобразования (NN модели)
        step: шаг анализа
        naive_mae: MAE наивного прогноза для MASE

    Возвращает:
        pd.DataFrame с колонками ["horizon", "mae", "mse", "rmse", "mape", "smape", "mase"]
    """
    full_horizon = len(test_df)
    full_preds = model.predict(full_horizon)
    preds = np.asarray(full_preds).ravel()

    if scaler is not None:
        preds = scaler.inverse_transform_y(preds)

    actuals = test_df["y"].values

    horizons = list(range(step, full_horizon + 1, step))
    rows = []
    for h in horizons:
        y_true_h = actuals[:h]
        y_pred_h = preds[:h]
        row = {
            "horizon": h,
            "mae": mae(y_true_h, y_pred_h),
            "mse": mse(y_true_h, y_pred_h),
            "rmse": rmse(y_true_h, y_pred_h),
            "mape": mape(y_true_h, y_pred_h),
            "smape": smape(y_true_h, y_pred_h),
        }
        if naive_mae is not None:
            row["mase"] = mase_metric(y_true_h, y_pred_h, naive_mae)
        rows.append(row)

    return pd.DataFrame(rows)


def find_breakpoint(horizon_df, threshold_ratio=0.25):
    """
    Поиск первого горизонта, где MAE превышает порог.

    Порог = mean(MAE первых 10 значений) * (1 + threshold_ratio).

    Параметры:
        horizon_df: DataFrame с колонками horizon, mae
        threshold_ratio: допустимое превышение базовой MAE (0.25 = 25%)

    Возвращает:
        (break_horizon, break_mae) или (None, None) если превышения нет
    """
    mae_values = horizon_df["mae"].values
    n_baseline = min(10, len(mae_values))
    if n_baseline == 0:
        return None, None

    baseline_mae = np.mean(mae_values[:n_baseline])
    threshold = baseline_mae * (1 + threshold_ratio)

    for i, m in enumerate(mae_values):
        if m > threshold:
            return int(horizon_df["horizon"].iloc[i]), float(m)

    return None, None


def plot_horizon_analysis(horizon_df, break_horizon, model_name, save_path):
    """
    Строит график MAE vs горизонт с отметкой точки отказа.
    """
    try:
        plt.figure(figsize=(12, 6))

        horizons = horizon_df["horizon"].values
        mae_values = horizon_df["mae"].values

        plt.plot(horizons, mae_values, color="#2E86AB", linewidth=2, label="MAE")

        # Порог отказа
        n_baseline = min(10, len(mae_values))
        if n_baseline > 0:
            baseline_mae = np.mean(mae_values[:n_baseline])
            threshold = baseline_mae * 1.25
            plt.axhline(y=threshold, color="red", linestyle="--", linewidth=1.5,
                       label=f"Порог отказа (+25%): {threshold:.4f}")

        # Точка отказа
        if break_horizon is not None:
            break_mae = horizon_df.loc[horizon_df["horizon"] == break_horizon, "mae"].values
            if len(break_mae) > 0:
                plt.axvline(x=break_horizon, color="orange", linestyle=":", linewidth=1.5)
                plt.scatter([break_horizon], [break_mae[0]], color="red", s=80, zorder=5,
                           label=f"Отказ на {break_horizon} шаге (MAE={break_mae[0]:.4f})")

        plt.title(f"Анализ деградации качества — {model_name}", fontsize=13)
        plt.xlabel("Горизонт прогнозирования (шагов)", fontsize=11)
        plt.ylabel("MAE", fontsize=11)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"График анализа горизонта сохранён: {save_path}")
    except Exception as e:
        logger.error(f"Ошибка при построении графика для {model_name}: {e}")