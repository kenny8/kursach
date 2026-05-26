import matplotlib.pyplot as plt
import numpy as np
import os
import logging

logger = logging.getLogger("ts_forecast")

def plot_training_history(loss_history, model_name, save_path):
    """Строит график train_loss / val_loss по эпохам."""
    train_loss = loss_history.get("train_loss", [])
    val_loss = loss_history.get("val_loss", [])
    if not train_loss and not val_loss:
        logger.warning(f"[{model_name}] Нет истории обучения для визуализации")
        return

    plt.figure(figsize=(10, 6))

    if train_loss:
        epochs = range(1, len(train_loss) + 1)
        plt.plot(epochs, train_loss, label="Ошибка на обучении", color="#2E86AB", linewidth=2)

    if val_loss:
        epochs_val = range(1, len(val_loss) + 1)
        plt.plot(epochs_val, val_loss, label="Ошибка на валидации", color="#F18F01", linestyle="--", linewidth=2)

    plt.title(f"История обучения — {model_name}", fontsize=13)
    plt.xlabel("Эпоха", fontsize=11)
    plt.ylabel("Ошибка (Loss)", fontsize=11)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"График обучения сохранён: {save_path}")


def plot_forecast(train_df, test_df, forecast, model_name, save_path, max_train_points=1000, max_test_points=500):
    """Строит график прогноза модели: обучающие данные, фактические тестовые и прогноз."""
    try:
        plt.figure(figsize=(14, 7))

        train_y = train_df["y"] if hasattr(train_df, "columns") else train_df
        test_y = test_df["y"] if hasattr(test_df, "columns") else test_df

        train_plot = train_y.iloc[-max_train_points:] if len(train_y) > max_train_points else train_y
        test_plot = test_y.iloc[:max_test_points] if len(test_y) > max_test_points else test_y
        forecast_plot = forecast[:max_test_points] if len(forecast) > max_test_points else forecast

        train_idx = np.arange(len(train_plot))
        test_idx = np.arange(len(train_plot), len(train_plot) + len(test_plot))

        plt.plot(train_idx, train_plot.values, label="Обучающие данные", color="blue", linewidth=1.5, alpha=0.8)
        plt.plot(test_idx, test_plot.values, label="Тестовые (фактические)", color="green", linewidth=1.5, alpha=0.8)
        plt.plot(test_idx, forecast_plot, label="Прогноз", color="red", linestyle="--", linewidth=2, alpha=0.9)

        plt.title(f"Прогноз: {model_name}", fontsize=12)
        plt.xlabel("Временные шаги")
        plt.ylabel("Значение")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        plt.close()
        logger.info(f"График прогноза сохранён: {save_path}")
    except Exception as e:
        logger.error(f"Ошибка при построении графика для {model_name}: {e}")
