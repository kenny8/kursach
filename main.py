import sys
import os
import numpy as np
import pandas as pd
import logging
import traceback
import time
import torch
torch.set_float32_matmul_precision('medium')

from config import (
    GROUP_PATHS,
    GROUP_FREQUENCIES,
    GROUP_LABELS,
    MODEL_NAMES,
    TRAIN_RATIO,
    RANDOM_SEED,
    REPORTS_DIR,
    ensure_reports_dirs,
    MODEL_CACHE_CONFIG,
    CACHE_GLOBAL_ENABLED,
    ensure_cache_dirs,
    MAX_TRAIN_POINTS,
    HORIZON_ANALYSIS_ENABLED,
    HORIZON_ANALYSIS_STEP,
    VAL_RATIO,
    TEST_RATIO
)
from logger_setup import init_logger
from data_loader import load_group
from preprocessing import TimeSeriesScaler, split_train_test, split_train_val_test
from metrics import compute_all_metrics, mae as mae_metric
from reporting import generate_report
from predictions import save_predictions
from hyperparameter_search import grid_search_arima
from ts_analysis import analyze_time_series, suggest_initial_params
from bayesian_optimizer import BayesianOptimizer
from cache_manager import save_best_params, load_best_params
from models.factory import get_model
from model_cache import save_weights, load_weights
from visualization import plot_forecast, plot_training_history
from horizon_analysis import evaluate_progressive, find_breakpoint, plot_horizon_analysis



PARAM_GRIDS = {
    "lstm": {
        "input_len": [48, 72, 96, 120],
        "hidden_size": [64, 128, 256],
        "num_layers": [2, 3, 4],
        "dropout": [0.0, 0.1, 0.2, 0.3],
        "output_len": [6, 12, 24],
        "lr": [1e-2, 1e-3, 5e-4, 1e-4],
        "batch_size": [16, 32, 64],
        "epochs": [100, 150],
    },
    "deepar": {
        "input_chunk_length": [48, 72, 96],
        "hidden_dim": [64, 128, 256],
        "n_rnn_layers": [2, 3],
        "dropout": [0.0, 0.1, 0.2],
        "lr": [1e-3, 5e-4, 1e-4],
        "batch_size": [16, 32, 64],
        "n_epochs": [100, 150],
    },
    "nbeats": {
        "input_chunk_length": [48, 72, 96],
        "output_chunk_length": [6, 12, 24],
        "num_stacks": [3, 4],
        "num_blocks": [2, 3],
        "layer_widths": [64, 128, 256],
        "n_epochs": [100, 150],
    },
    "nhits": {
        "input_chunk_length": [48, 72, 96],
        "output_chunk_length": [6, 12, 24],
        "num_stacks": [3, 4],
        "num_blocks": [2, 3],
        "layer_widths": [64, 128, 256],
        "n_epochs": [100, 150],
    },
    "tft": {
        "input_chunk_length": [48, 72, 96],
        "output_chunk_length": [6, 12, 24],
        "hidden_size": [64, 128, 256],
        "num_attention_heads": [2, 4],
        "dropout": [0.0, 0.1, 0.2],
        "n_epochs": [100, 150],
        "lr": [1e-3, 5e-4, 1e-4],
    },
    "tide": {
        "input_chunk_length": [48, 72, 96],
        "output_chunk_length": [6, 12, 24],
        "hidden_size": [64, 128, 256],
        "num_encoder_layers": [2, 3],
        "num_decoder_layers": [2, 3],
        "dropout": [0.0, 0.1, 0.2],
        "n_epochs": [100, 150],
    },
    "tcn": {
        "input_chunk_length": [48, 72, 96],
        "output_chunk_length": [6, 12, 24],
        "num_filters": [32, 64, 128],
        "num_layers": [3, 4, 5],
        "kernel_size": [3, 5],
        "dropout": [0.0, 0.1, 0.2],
        "n_epochs": [100, 150],
    },
}


def main():
    ensure_reports_dirs()
    ensure_cache_dirs()
    logger = init_logger()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    for group in GROUP_PATHS:
        logger.info(f"\n{'='*50}")
        logger.info(f"Обработка группы: {group}")
        logger.info(f"{'='*50}")

        try:
            df = load_group(group)
            train_df, val_df, test_df = split_train_val_test(df, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)

            if len(train_df) > MAX_TRAIN_POINTS:
                logger.info(f"Ограничиваем train до {MAX_TRAIN_POINTS} точек (было {len(train_df)})")
                train_df = train_df.iloc[-MAX_TRAIN_POINTS:].copy()

                max_val = int(MAX_TRAIN_POINTS * VAL_RATIO / TRAIN_RATIO)
                max_test = int(MAX_TRAIN_POINTS * TEST_RATIO / TRAIN_RATIO)

                if len(val_df) > max_val:
                    logger.info(f"Ограничиваем val до {max_val} точек (было {len(val_df)})")
                    val_df = val_df.iloc[:max_val].copy()

                if len(test_df) > max_test:
                    logger.info(f"Ограничиваем test до {max_test} точек (было {len(test_df)})")
                    test_df = test_df.iloc[:max_test].copy()

            logger.info(f"Итоговые размеры: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")


            train_y = train_df["y"].values
            def get_naive_mae(y, grp):
                if grp == "group_a":
                    season = 48
                else:
                    season = 1
                if len(y) <= season:
                    return mae_metric(y, np.roll(y, 1))
                return mae_metric(y[season:], y[:-season])
            naive_mae_val = get_naive_mae(train_y, group)

            scaler = TimeSeriesScaler(method="minmax")
            train_scaled = scaler.fit_transform(train_df)
            val_scaled = scaler.transform(val_df)
            test_scaled = scaler.transform(test_df)

            results = []

            for model_name in MODEL_NAMES:
                logger.info(f"\n--- Модель: {model_name} ---")
                try:
                    cfg = MODEL_CACHE_CONFIG.get(model_name, {})
                    force_retrain = cfg.get("force_retrain", False) or not CACHE_GLOBAL_ENABLED
                    model = get_model(model_name, device=device)
                    best_params = {}

                    if model_name == "arima":
                        is_seasonal = (group == "group_a")
                        seasonal_period = 48 if is_seasonal else 1
                        train_arima = train_df 
                        best_params = grid_search_arima(
                            train_arima["y"].values,
                            max_p=3, max_d=2, max_q=3,
                            seasonal=is_seasonal, m=seasonal_period,
                            search_sample=1000,
                        )
                        if is_seasonal and not best_params.get("seasonal_order"):
                            best_params["seasonal_order"] = (1, 0, 1, seasonal_period)
                        train_start = time.perf_counter()
                        model.fit(train_arima, **best_params, seasonal=is_seasonal, seasonal_period=seasonal_period)
                        train_time = time.perf_counter() - train_start
                        inference_start = time.perf_counter()
                        preds = model.predict(len(test_df))
                        inference_time = time.perf_counter() - inference_start
                        preds_final = np.array(preds)

                    elif model_name == "baseline":
                        seasonal_period_baseline = 48 if group == "group_a" else 1
                        train_start = time.perf_counter()
                        model.fit(train_df, seasonal_period=seasonal_period_baseline)
                        train_time = time.perf_counter() - train_start
                        inference_start = time.perf_counter()
                        preds = model.predict(len(test_df))
                        inference_time = time.perf_counter() - inference_start
                        preds_final = np.array(preds)

                    elif model_name in PARAM_GRIDS:
                        cached_params = load_best_params(group, model_name) if not force_retrain else None
                        if cached_params is not None:
                            best_params = cached_params
                            logger.info(f"Загружены кэшированные параметры для {model_name}: {best_params}")
                        else:
                            sample_y = train_scaled["y"].values[-5000:]
                            features = analyze_time_series(sample_y)
                            logger.info(f"Характеристики ряда: {features}")

                            initial_params = suggest_initial_params(features, model_type=model_name)
                            logger.info(f"Стартовые параметры: {initial_params}")

                            param_grid = PARAM_GRIDS[model_name]
                            param_bounds = {}
                            for pname, values in param_grid.items():
                                if pname in ('dropout', 'lr'):
                                    param_bounds[pname] = [min(values), max(values)]
                                else:
                                    param_bounds[pname] = [values, values]

                            def objective_short(params):
                                full_params = initial_params.copy()
                                full_params.update(params)
                                if 'epochs' in full_params:
                                    full_params['epochs'] = min(full_params['epochs'], 10)
                                if 'n_epochs' in full_params:
                                    full_params['n_epochs'] = min(full_params['n_epochs'], 10)
                                try:
                                    model_tmp = get_model(model_name, device=device)
                                    model_tmp.fit(train_scaled, val_data=val_scaled, **full_params)
                                    preds = model_tmp.predict(len(val_scaled))
                                    return float(np.mean(np.abs(val_scaled["y"].values - preds)))
                                except Exception as e:
                                    logger.warning(f"Ошибка при оценке: {e}")
                                    return 1e6

                            optimizer = BayesianOptimizer(param_bounds, n_init=8, n_iter=15, xi=0.01)
                            best_params_bo, best_val_mae = optimizer.optimize(objective_short, verbose=True)
                            logger.info(f"Найденные параметры: {best_params_bo}, MAE={best_val_mae:.4f}")

                            best_params = {**initial_params, **best_params_bo}
                            save_best_params(group, model_name, best_params)

                        weights_loaded = False
                        cached_train_time = None
                        if not force_retrain and cfg.get("cache_weights", False):
                            weights_loaded, cached_train_time = load_weights(group, model_name, model)

                        if weights_loaded:
                            train_time = cached_train_time if cached_train_time is not None else 0.0
                            best_params = model.params
                            logger.info(f"[{model_name}] Веса загружены из кэша (train_time={train_time}s)")
                        else:
                            final_params = best_params.copy()
                            if 'epochs' in final_params:
                                final_params['epochs'] = 150
                            if 'n_epochs' in final_params:
                                final_params['n_epochs'] = 150
                            train_start = time.perf_counter()
                            model.fit(train_scaled, val_data=val_scaled, **final_params)
                            train_time = time.perf_counter() - train_start
                            if not force_retrain and cfg.get("cache_weights", False):
                                save_weights(group, model_name, model, train_time_sec=train_time)

                        inference_start = time.perf_counter()
                        preds = model.predict(len(test_df))
                        inference_time = time.perf_counter() - inference_start
                        preds_final = scaler.inverse_transform_y(np.array(preds))

                    else:
                        train_start = time.perf_counter()
                        model.fit(train_df)
                        train_time = time.perf_counter() - train_start
                        inference_start = time.perf_counter()
                        preds = model.predict(len(test_df))
                        inference_time = time.perf_counter() - inference_start
                        preds_final = np.array(preds)

                    test_y = test_df["y"].values
                    metrics = compute_all_metrics(test_y, preds_final, naive_mae=naive_mae_val)
                    metrics["model"] = model_name
                    metrics["params"] = str(best_params)
                    metrics["train_time_sec"] = round(train_time, 2)
                    metrics["inference_time_sec"] = round(inference_time, 2)

                    if HORIZON_ANALYSIS_ENABLED and model_name != "baseline":
                        try:
                            horizon_df = evaluate_progressive(
                                model, test_df,
                                scaler if model_name in PARAM_GRIDS else None,
                                step=HORIZON_ANALYSIS_STEP,
                                naive_mae=naive_mae_val,
                            )
                            break_horizon, break_mae = find_breakpoint(horizon_df, threshold_ratio=0.25)

                            horizon_df.to_csv(REPORTS_DIR / group / f"{model_name}_horizon.csv", index=False)
                            plot_horizon_analysis(horizon_df, break_horizon, model_name,
                                                  REPORTS_DIR / group / f"{model_name}_horizon.png")

                            metrics['break_horizon'] = int(break_horizon) if break_horizon else -1
                            metrics['break_mae'] = round(float(break_mae), 6) if break_mae else -1
                        except Exception as e:
                            logger.warning(f"Анализ горизонта для {model_name} не удался: {e}")

                    results.append(metrics)

                    plot_path = REPORTS_DIR / group / f"{model_name}.png"
                    plot_forecast(train_df, test_df, preds_final, model_name, plot_path, max_train_points=1000, max_test_points=len(test_df))
                    save_predictions(group, model_name, train_df, test_df, preds_final, REPORTS_DIR)

                    if hasattr(model, "loss_history") and (model.loss_history.get("train_loss") or model.loss_history.get("val_loss")):
                        training_plot_path = REPORTS_DIR / group / f"{model_name}_training.png"
                        plot_training_history(model.loss_history, model_name, training_plot_path)

                except Exception as e:
                    logger.error(f"Ошибка в модели {model_name}: {e}")
                    logger.debug(traceback.format_exc())
                    results.append({
                        "model": model_name,
                        "MAE": "FAILED",
                        "MSE": "FAILED",
                        "RMSE": "FAILED",
                        "MAPE": "FAILED",
                        "sMAPE": "FAILED",
                        "MASE": "FAILED",
                        "train_time_sec": "FAILED",
                        "inference_time_sec": "FAILED",
                        "params": str(e),
                    })

            horizon_data = {}
            for mn in MODEL_NAMES:
                csv_path = REPORTS_DIR / group / f"{mn}_horizon.csv"
                if csv_path.exists():
                    horizon_data[mn] = pd.read_csv(csv_path)

            generate_report(results, group, REPORTS_DIR, horizon_data=horizon_data)
            logger.info(f"Группа {group} обработана.")

        except Exception as e:
            logger.error(f"Критическая ошибка для группы {group}: {e}")
            logger.debug(traceback.format_exc())

    logger.info("\nВсе группы обработаны.")


if __name__ == "__main__":
    main()
