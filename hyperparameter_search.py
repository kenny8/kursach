import numpy as np
import pandas as pd
import random
import time
from typing import Dict, Any, Type
from config import RANDOM_SEED
import logging

logger = logging.getLogger("ts_forecast")
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)


def grid_search_arima(train_y, max_p=3, max_d=2, max_q=3, seasonal=False, m=1,
                      search_sample=3000):
    import warnings
    from statsmodels.tsa.arima.model import ARIMA as SmARIMA

    train_y = pd.Series(train_y)

    # Подвыборка для быстрого GridSearch
    if len(train_y) > search_sample:
        y_search = train_y.iloc[-search_sample:].values
        logger.info(f"ARIMA GridSearch: обрезаем до последних {search_sample} точек ({len(train_y)} -> {len(y_search)})")
    else:
        y_search = train_y.values

    best_aic = float("inf")
    best_order = (1, 0, 1)
    best_seasonal = None
    total_models = 0
    done_models = 0

    for d in range(max_d + 1):
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                if p == 0 and q == 0:
                    continue
                if seasonal and m > 1:
                    for P in range(0, 3):
                        for Q in range(0, 3):
                            for D in range(0, 2):
                                total_models += 1
                else:
                    total_models += 1

    logger.info(f"ARIMA GridSearch: начинаем перебор {total_models} моделей (seasonal={seasonal}, m={m}), dataset_len={len(y_search)}")

    current = 0
    start_time = time.time()
    for d in range(max_d + 1):
        for p in range(max_p + 1):
            for q in range(max_q + 1):
                if p == 0 and q == 0:
                    continue
                if seasonal and m > 1:
                    for P in range(0, 3):
                        for Q in range(0, 3):
                            for D in range(0, 2):
                                current += 1
                                try:
                                    model = SmARIMA(y_search, order=(p, d, q), seasonal_order=(P, D, Q, m))
                                    with warnings.catch_warnings():
                                        warnings.simplefilter("ignore")
                                        result = model.fit(disp=False)
                                    if result.aic < best_aic:
                                        best_aic = result.aic
                                        best_order = (p, d, q)
                                        best_seasonal = (P, D, Q, m)
                                except Exception:
                                    continue
                else:
                    current += 1
                    try:
                        model = SmARIMA(y_search, order=(p, d, q))
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            result = model.fit(disp=False)
                        if result.aic < best_aic:
                            best_aic = result.aic
                            best_order = (p, d, q)
                    except Exception:
                        continue
                # Лог каждые ~10%
                if total_models > 0 and (current % max(1, total_models // 10) == 0):
                    logger.info(f"ARIMA GridSearch: {current}/{total_models} моделей проверено...")

    elapsed = time.time() - start_time
    logger.info(f"ARIMA GridSearch завершён: {current}/{total_models} моделей, {elapsed:.1f}s, best_order={best_order}, best_seasonal={best_seasonal}, AIC={best_aic:.2f}")
    return {"order": best_order, "seasonal_order": best_seasonal}


def random_search_nn(model_cls: Type, train_df, param_grid: Dict[str, list], num_trials=10,
                     val_split=0.2, group=None, device="cpu", subsample_size=10000):
    # subsample для group_a (оптимизация скорости)
    if group == "group_a" and len(train_df) > subsample_size:
        train_df = train_df.iloc[-subsample_size:].copy()
        logger.info(f"[{group}] Subsample: используем последние {subsample_size} точек для подбора гиперпараметров")

    best_val_mae = float("inf")
    best_params = {}

    n = len(train_df)
    val_idx = int(n * (1 - val_split))

    # Защита от слишком коротких рядов
    if val_idx >= n or val_idx == 0:
        logger.warning(f"Слишком короткий ряд ({n} точек) для валидации, используем 20% от хвоста")
        val_idx = max(1, int(n * 0.8))
        if val_idx >= n:
            val_idx = n - 1

    train_part = train_df.iloc[:val_idx].copy()
    val_part = train_df.iloc[val_idx:].copy()
    if len(val_part) == 0:
        logger.warning("Валидационная выборка пуста, пропускаем random search")
        return {}, float("inf")

    for trial in range(num_trials):
        params = {k: random.choice(v) for k, v in param_grid.items()}

        search_params = params.copy()

        # Добавляем early stopping параметры
        if "epochs" in search_params:
            search_params["epochs"] = min(search_params["epochs"], 150)
        if "n_epochs" in search_params:
            search_params["n_epochs"] = min(search_params["n_epochs"], 150)

        logger.info(f"RandomSearch trial {trial+1}/{num_trials}: {params}")
        try:
            model = model_cls(device=device)
            # Pass validation data explicitly
            model.fit(train_part, val_data=val_part, **search_params)
            preds = model.predict(len(val_part))
            val_mae = np.mean(np.abs(val_part["y"].values - preds))
            logger.info(f"  MAE={val_mae:.4f}")
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                best_params = params
        except Exception as e:
            logger.warning(f"  trial {trial+1} failed: {e}")
            continue

    logger.info(f"Best params: {best_params}, best_val_mae={best_val_mae:.4f}")
    return best_params, best_val_mae
