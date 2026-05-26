# Конвейер прогнозирования временных рядов

Комплексный Python-конвейер для прогнозирования **трёх групп временных рядов** различной природы: метеоданные (погода Воронеж), энергопотребление (PJME) и финансовая доходность (USD/RUB). Конвейер объединяет **классические статистические модели** и **современные методы глубокого обучения** в единую модульную систему с автоматическим подбором гиперпараметров, диагностикой остатков и анализом деградации качества прогноза по горизонту.

---

## Содержание

- [Конвейер прогнозирования временных рядов](#конвейер-прогнозирования-временных-рядов)
  - [Содержание](#содержание)
  - [Обзор системы](#обзор-системы)
  - [Архитектура конвейера](#архитектура-конвейера)
  - [Поток данных (пошагово)](#поток-данных-пошагово)
    - [Шаг 1. Загрузка данных](#шаг-1-загрузка-данных)
    - [Шаг 2. Разделение данных](#шаг-2-разделение-данных)
    - [Шаг 3. Ограничение размера](#шаг-3-ограничение-размера)
    - [Шаг 4. Масштабирование](#шаг-4-масштабирование)
    - [Шаг 5. Выбор и настройка модели](#шаг-5-выбор-и-настройка-модели)
    - [Шаг 6. Обучение / Инференс](#шаг-6-обучение--инференс)
    - [Шаг 7. Оценка](#шаг-7-оценка)
    - [Шаг 8. Сохранение результатов](#шаг-8-сохранение-результатов)
  - [Детальное описание модулей](#детальное-описание-модулей)
    - [config.py](#configpy)
    - [data\_loader.py](#data_loaderpy)
    - [preprocessing.py](#preprocessingpy)
    - [logger\_setup.py](#logger_setuppy)
    - [metrics.py](#metricspy)
    - [diagnostics.py](#diagnosticspy)
    - [ts\_analysis.py](#ts_analysispy)
    - [hyperparameter\_search.py](#hyperparameter_searchpy)
    - [bayesian\_optimizer.py](#bayesian_optimizerpy)
    - [cache\_manager.py](#cache_managerpy)
    - [model\_cache.py](#model_cachepy)
    - [horizon\_analysis.py](#horizon_analysispy)
    - [visualization.py](#visualizationpy)
    - [reporting.py](#reportingpy)
    - [predictions.py](#predictionspy)
    - [math\_utils.py](#math_utilspy)
    - [main.py](#mainpy)
  - [Модели: подробное описание](#модели-подробное-описание)
    - [BaseModel (models/base.py)](#basemodel-modelsbasepy)
    - [BaselineModel (models/baseline.py)](#baselinemodel-modelsbaselinepy)
    - [ArimaModel (models/arima\_model.py)](#arimamodel-modelsarima_modelpy)
    - [LSTMModel (models/lstm\_model.py)](#lstmmodel-modelslstm_modelpy)
    - [DeepARModel (models/deepar\_model.py)](#deeparmodel-modelsdeepar_modelpy)
    - [NBeatsModel (models/nbeats\_model.py)](#nbeatsmodel-modelsnbeats_modelpy)
    - [NHiTSModel (models/nhits\_model.py)](#nhitsmodel-modelsnhits_modelpy)
    - [TFTModel (models/tft\_model.py)](#tftmodel-modelstft_modelpy)
    - [TiDEModel (models/tide\_model.py)](#tidemodel-modelstide_modelpy)
    - [TCNModel (models/tcn\_model.py)](#tcnmodel-modelstcn_modelpy)
  - [Сравнительная таблица моделей](#сравнительная-таблица-моделей)
  - [Графики и визуализация](#графики-и-визуализация)
    - [1. Прогноз модели — `{model_name}.png`](#1-прогноз-модели--model_namepng)
    - [2. История обучения — `{model_name}_training.png`](#2-история-обучения--model_name_trainingpng)
    - [3. Анализ горизонта — `{model_name}_horizon.png`](#3-анализ-горизонта--model_name_horizonpng)
  - [Отчёты](#отчёты)
    - [CSV-сводка (`summary.csv`)](#csv-сводка-summarycsv)
    - [Текстовый отчёт (`report.txt`)](#текстовый-отчёт-reporttxt)
    - [Предсказания (`predictions/{model_name}.csv`)](#предсказания-predictionsmodel_namecsv)
  - [Обработка ошибок и частные случаи](#обработка-ошибок-и-частные-случаи)
    - [На уровне данных](#на-уровне-данных)
    - [На уровне моделей](#на-уровне-моделей)
    - [На уровне конвейера](#на-уровне-конвейера)
  - [Воспроизводимость](#воспроизводимость)
  - [Расширение конвейера](#расширение-конвейера)
    - [Новая модель](#новая-модель)
    - [Новый набор данных](#новый-набор-данных)
    - [Новая метрика](#новая-метрика)
    - [Изменение разбиения](#изменение-разбиения)
  - [Установка и запуск](#установка-и-запуск)
    - [Что произойдёт после запуска](#что-произойдёт-после-запуска)
  - [Дизайн-решения](#дизайн-решения)
  - [Лицензия](#лицензия)

---

## Обзор системы

Система решает задачу **прогнозирования временных рядов** (time series forecasting) для трёх различных предметных областей:

| Группа | Описание | Частота | Сезонность | Размер данных |
|--------|----------|---------|------------|---------------|
| **group_a** | Погодные данные (Воронеж) | Каждые 30 минут | Суточная (48 шагов) | ~150 000+ точек |
| **group_b** | Энергопотребление (PJME) | Ежедневно | Годовая (365 шагов) | ~15 000+ точек |
| **group_c** | Доходность USD/RUB | Ежедневно | Слабая | ~5 000+ точек |

Конвейер автоматически:
1. Загружает и предобрабатывает данные
2. Выполняет тройное разделение (train / val / test)
3. Масштабирует признаки
4. Подбирает гиперпараметры (полный перебор, random search или байесовская оптимизация)
5. Обучает до 9 различных моделей
6. Вычисляет 6 метрик точности + 4 статистические диагностики остатков
7. Анализирует деградацию качества по горизонту прогноза
8. Сохраняет графики, CSV-сводки и текстовые отчёты

---

## Архитектура конвейера

```mermaid
flowchart TD
    subgraph Data["📂 Данные (datasets/)"]
        GA[group_a: Погода Воронеж<br/>30min] 
        GB[group_b: Энергопотребление<br/>Daily]
        GC[group_c: USD/RUB<br/>Daily]
    end

    subgraph Load["1. Загрузка (data_loader.py)"]
        LG[load_group<br/>CSV → DataFrame<br/>парсинг ds<br/>ffill / bfill]
    end

    subgraph Preproc["2. Предобработка (preprocessing.py)"]
        SPLIT[split_train_val_test<br/>70% / 5% / 25%]
        SCALER[TimeSeriesScaler<br/>MinMax / Standard]
    end

    subgraph Models["3. Модели (models/)"]
        direction TB
        FACTORY[factory.py → get_model]
        B[Baseline]
        A[ARIMA]
        L[LSTM]
        D[DeepAR]
        N[N-Beats]
        NH[N-HiTS]
        TFT[TFT]
        TDE[TiDE]
        TCN[TCN]
    end

    subgraph HP["4. Гиперпараметры"]
        direction TB
        HP_SEARCH[hyperparameter_search.py<br/>GridSearch / RandomSearch]
        TS[t_s_analysis.py<br/>ACF / PACF анализ]
        BO[bayesian_optimizer.py<br/>GP + Expected Improvement]
        CACHE[cache_manager.py<br/>JSON-кэш параметров]
    end

    subgraph Train["5. Обучение + Кэширование"]
        MC[model_cache.py<br/>Кэш весов .pt + JSON]
        EARLY[Early Stopping<br/>Checkpointing]
    end

    subgraph Eval["6. Оценка качества"]
        MET[metrics.py<br/>MAE / MSE / RMSE / MAPE / sMAPE / MASE]
        DIAG[diagnostics.py<br/>Ljung-Box / DW / JB / KPSS]
        HA[horizon_analysis.py<br/>Деградация по горизонту]
    end

    subgraph Out["7. Визуализация + Отчёты"]
        VIS[visualization.py<br/>model.png / training.png / horizon.png]
        PRED[predictions.py<br/>predictions/model.csv]
        REP[reporting.py<br/>summary.csv + report.txt]
    end

    %% Поток данных
    GA & GB & GC --> LG
    LG --> SPLIT
    SPLIT --> SCALER
    SCALER --> FACTORY
    FACTORY --> B & A & L & D & N & NH & TFT & TDE & TCN
    
    %% Гиперпараметры для статистических моделей
    B & A --> HP_SEARCH --> CACHE
    
    %% Гиперпараметры для ML моделей
    L & D & N & NH & TFT & TDE & TCN --> TS --> BO --> CACHE
    
    %% Обучение с кэшированием
    CACHE --> Train
    Train --> MC
    MC --> EARLY
    EARLY --> B & A & L & D & N & NH & TFT & TDE & TCN
    
    %% Оценка всех моделей
    B & A & L & D & N & NH & TFT & TDE & TCN --> MET
    MET --> DIAG
    MET --> HA
    
    %% Результаты
    DIAG --> VIS & PRED & REP
    HA --> VIS & REP
    
    %% Связи для horizon_analysis
    HA -.-> |вход| PRED
```

---

## Поток данных (пошагово)

### Шаг 1. Загрузка данных
Функция `load_group()` из [data_loader.py](data_loader.py):
- Читает CSV-файл группы из папки `datasets/`
- Парсит колонку `ds` в формат `datetime`
- Сортирует по дате, сбрасывает индекс
- Проверяет наличие обязательной колонки `y` (целевая переменная)
- Создаёт полный временной ряд через `pd.date_range()` с ожидаемой частотой (`30min` для group_a, `D` для group_b/group_c)
- **Заполняет пропуски** — обнаруженные отсутствующие метки времени заполняются через `ffill().bfill()`

### Шаг 2. Разделение данных
Функция `split_train_val_test()` из [preprocessing.py](preprocessing.py):
- **Тройной сплит**: 70% train / 5% val / 25% test
- При наличии экзогенных переменных (колонки `x*`) они сохраняются

### Шаг 3. Ограничение размера
Для **честного сравнения моделей** все модели используют не более `MAX_TRAIN_POINTS=50000` последних точек обучения. Val и test пропорционально урезаются.

### Шаг 4. Масштабирование
`TimeSeriesScaler` (по умолчанию MinMax):
- Обучается на train-части
- Трансформирует train, val и test
- Для нейросетевых моделей прогнозы обратно масштабируются через `inverse_transform_y()`

### Шаг 5. Выбор и настройка модели
- Модели создаются через `get_model()` из [factory.py](models/factory.py)
- Для ARIMA — `grid_search_arima()` (полный перебор по AIC)
- Для нейросетей — `ts_analysis()` + `suggest_initial_params()` + `BayesianOptimizer()`
- Результаты кэшируются в `hyperparam_cache/` (JSON)

### Шаг 6. Обучение / Инференс
- Статистические модели (Baseline, ARIMA) работают с необработанными данными
- Нейросети работают с масштабированными данными через `darts.TimeSeries` или собственный PyTorch
- Веса сохраняются в `model_weights/` для повторного использования

### Шаг 7. Оценка
`compute_all_metrics()`:
- Вычисляет MAE, MSE, RMSE, MAPE, sMAPE, MASE
- Запускает диагностику остатков (Ljung-Box, DW, JB, KPSS)
- Анализирует деградацию по горизонту (`HORIZON_ANALYSIS_ENABLED`)

### Шаг 8. Сохранение результатов
- PNG-графики прогнозов и обучения
- CSV с предсказаниями (факт vs прогноз)
- CSV-сводка метрик (`summary.csv`)
- Текстовый отчёт с ранжированием (`report.txt`)

---

## Детальное описание модулей

### config.py

Центральный конфигурационный файл. Определяет:

| Параметр | Значение | Описание |
|----------|----------|----------|
| `BASE_DIR` | `Path(__file__).parent` | Корень проекта |
| `DATA_DIR` | `BASE_DIR / "datasets"` | Папка с CSV-файлами |
| `REPORTS_DIR` | `BASE_DIR / "reports"` | Папка для отчётов |
| `GROUP_PATHS` | Словарь {group: Path} | Пути к CSV для каждой группы |
| `GROUP_FREQUENCIES` | `{"group_a": "30min", ...}` | Частота временных рядов |
| `GROUP_LABELS` | Словарь | Человекочитаемые названия групп |
| `TRAIN_RATIO` | `0.70` | Доля обучающей выборки |
| `VAL_RATIO` | `0.05` | Доля валидационной выборки |
| `TEST_RATIO` | `0.25` | Доля тестовой выборки |
| `RANDOM_SEED` | `42` | Сид для воспроизводимости |
| `MODEL_NAMES` | Список | Порядок моделей для запуска |
| `CACHE_GLOBAL_ENABLED` | `True` | Глобальный выключатель кэша |
| `WEIGHTS_CACHE_DIR` | `BASE_DIR / "model_weights"` | Папка для весов моделей |
| `MODEL_CACHE_CONFIG` | Словарь | Настройки кэша per-model (cache_weights, force_retrain) |
| `MAX_TRAIN_POINTS` | `50000` | Лимит точек обучения для честного сравнения |
| `HORIZON_ANALYSIS_ENABLED` | `True` | Включить анализ горизонта |
| `HORIZON_ANALYSIS_STEP` | `10` | Шаг анализа горизонта |
| `HORIZON_ZONES` | Словарь | Диапазоны для ранжирования по горизонту |

Функции:
- `ensure_reports_dirs()` — создаёт структуру папок `reports/<group>/`
- `ensure_cache_dirs()` — создаёт папку `model_weights/`

### data_loader.py

Единственная функция `load_group(group)`:
1. Получает путь к CSV из `GROUP_PATHS`
2. Читает CSV через `pd.read_csv()`
3. Парсит `ds` → datetime, сортирует
4. Проверяет наличие колонки `y`
5. **Восстанавливает пропущенные даты**: создаёт полный диапазон дат через `pd.date_range()` с частотой из `GROUP_FREQUENCIES`, затем делает `reindex` и заполняет пропуски `ffill().bfill()`
6. Логирует количество загруженных записей

**Edge cases**:
- Отсутствие файла → `FileNotFoundError`
- Отсутствие колонки `y` → `ValueError`
- Пропуски во временных метках → автоматическое восстановление

### preprocessing.py

**`TimeSeriesScaler`**:
- Методы: `"minmax"` (по умолчанию) или `"standard"`
- Отдельные scaler для `y` и колонок `x*`
- `fit_transform(df)` → обучается на train и трансформирует
- `transform(df)` → трансформирует val/test
- `inverse_transform_y(values)` → обратное преобразование для нейросетей

**`split_train_test(df, train_ratio)`** — бинарный сплит train/test.

**`split_train_val_test(df, train_ratio, val_ratio, test_ratio)`** — тройной сплит с фиксированными пропорциями.

### logger_setup.py

`init_logger()`:
- Два хендлера: консоль (INFO) и файл `reports/pipeline.log` (DEBUG)
- Формат: `время - уровень - [функция] сообщение`
- Защита от дублирования: если хендлеры уже есть, возвращает существующий логгер

### metrics.py

Шесть метрик качества прогноза:

| Метрика | Формула | Особенности |
|---------|---------|-------------|
| **MAE** | `mean(|y_true - y_pred|)` | Средняя абсолютная ошибка |
| **MSE** | `mean((y_true - y_pred)²)` | Среднеквадратичная ошибка |
| **RMSE** | `sqrt(MSE)` | Корень из MSE (в единицах целевой) |
| **MAPE** | `mean(|(y_true - y_pred) / y_true|) × 100` | Процентная ошибка (защита от деления на 0) |
| **sMAPE** | `mean(2|y_true - y_pred| / (|y_true| + |y_pred|)) × 100` | Симметричная MAPE |
| **MASE** | `MAE / naive_MAE` | Масштабированная ошибка (если передан naive_mae) |

**`compute_all_metrics(y_true, y_pred, naive_mae=None)`** — вычисляет все метрики + запускает диагностику остатков из `diagnostics.py`.

### diagnostics.py

Четыре статистических теста для **анализа остатков** (y_true — y_pred):

| Тест | Что проверяет | H₀ | Хорошее значение |
|------|--------------|-----|-----------------|
| **Ljung-Box** | Автокорреляция остатков на нескольких лагах | Остатки независимы | p-value > 0.05 |
| **Durbin-Watson** | Автокорреляция на лаге 1 | Нет автокорреляции | 1.5 < DW < 2.5 |
| **Jarque-Bera** | Нормальность распределения остатков | Остатки нормальны | p-value > 0.05 |
| **KPSS** | Стационарность остатков | Остатки стационарны | p-value > 0.05 |

Дополнительно:
- **Базовые статистики**: mean, std, skewness, kurtosis, min/max, квартили
- **Сводный флаг**: `all_tests_passed` = все тесты (Ljung-Box + DW + KPSS) пройдены

Функция: `compute_all_diagnostics(y_true, y_pred)` → плоский словарь с префиксными ключами.

### ts_analysis.py

Анализ временного ряда для **интеллектуального подбора начальных гиперпараметров**:

**`analyze_time_series(y, max_lag=200)`**:
1. **Сезонность** — поиск первого значимого пика ACF (автокорреляционной функции) после лага 1
2. **Оптимальный лаг** — последний значимый пик PACF (95% доверительный интервал)
3. **Сила тренда** — `1 - var(остатки) / var(y)` после скользящего среднего
4. **Сложность** — нормированная ошибка наивного прогноза

**`suggest_initial_params(features, model_type)`**:
- На основе анализа генерирует начальные гиперпараметры для каждой модели:
  - `input_len` / `input_chunk_length` — на основе сезонности и оптимального лага
  - `hidden_size` / `layer_widths` — комбинация сезонности, лага, тренда и сложности
  - `num_layers` — 1 для простых рядов, 2 для сложных
  - `dropout` — от 0.1 до 0.5 в зависимости от сложности
  - `lr` — адаптируется под силу тренда

### hyperparameter_search.py

**`grid_search_arima(train_y, max_p=3, max_d=2, max_q=3, seasonal, m, search_sample=3000)`**:
- Полный перебор комбинаций (p,d,q) + (P,D,Q,m) для SARIMA
- Оптимизация по AIC (Akaike Information Criterion)
- Подвыборка для ускорения (последние `search_sample` точек)
- Прогресс-логирование каждые ~10%

**`random_search_nn(model_cls, train_df, param_grid, num_trials=10, ...)`**:
- Случайный перебор гиперпараметров для нейросетей
- Валидация на отложенной выборке (20%)
- Subsample для group_a (последние 10000 точек)
- Выбор лучшей конфигурации по MAE на валидации

### bayesian_optimizer.py

Реализация **байесовской оптимизации** с нуля (без внешних библиотек):

**`GaussianProcess`**:
- RBF-ядро (Radial Basis Function)
- Cholesky-разложение для численной устойчивости
- predict возвращает mean ± std

**`BayesianOptimizer`**:
- **Acquisition function**: Expected Improvement (EI) с параметром xi=0.01
- **Initial design**: n_init=8 случайных точек
- **Итерации**: n_iter=15 с 1000 случайных кандидатов на каждой
- Поддержка категориальных параметров (дискретные значения из списка)
- Поддержка непрерывных параметров (авто-масштабирование в [0, 1])
- Ранняя остановка при EI < 1e-6

Использует `math_utils.py` для:
- `norm_pdf()` / `norm_cdf()` — аппроксимация Abramowitz & Stegun
- `pairwise_sqeuclidean()` — попарные евклидовы расстояния

### cache_manager.py

Кэширование лучших гиперпараметров в JSON-файлы:
- `save_best_params(group, model_name, best_params)` — сохраняет в `hyperparam_cache/{group}_{model_name}.json`
- `load_best_params(group, model_name)` — загружает, если файл существует

Экономит время при повторных запусках — модели используют лучшие найденные параметры.

### model_cache.py

Кэширование весов обученных моделей:
- `save_weights(group, model_name, model, train_time_sec)` — сохраняет веса в `model_weights/{group}_{model_name}.pt` и мета-информацию (train_time) в `.json`
- `load_weights(group, model_name, model)` — загружает веса, возвращает `(успех, train_time)`
- Работает только для моделей с методами `save()`/`load()`

### horizon_analysis.py

Анализ **деградации качества прогноза** по мере увеличения горизонта:

**`evaluate_progressive(model, test_df, scaler, step, naive_mae)`**:
- Делает один прогноз на весь тестовый период
- Вычисляет все метрики на каждом шаге h = step, 2×step, ..., len(test)
- Возвращает DataFrame с колонками `[horizon, mae, mse, rmse, mape, smape, mase]`

**`find_breakpoint(horizon_df, threshold_ratio=0.25)`**:
- Ищет первый горизонт, где MAE превышает `baseline_MAE × (1 + threshold_ratio)`
- baseline_MAE = среднее MAE первых 10 значений
- Возвращает `(break_horizon, break_mae)` или `(None, None)`

**`plot_horizon_analysis(horizon_df, break_horizon, model_name, save_path)`**:
- График MAE vs горизонт
- Отметка порога отказа (+25% красным пунктиром)
- Отметка точки отказа (оранжевая вертикаль + красная точка)

### visualization.py

**`plot_forecast(train_df, test_df, forecast, model_name, save_path, max_train_points=1000, max_test_points=500)`**:
- Синий график — последние точки обучения
- Зелёный график — фактические тестовые данные
- Красный пунктир — прогноз модели

**`plot_training_history(loss_history, model_name, save_path)`**:
- Синий график — train_loss по эпохам
- Оранжевый пунктир — val_loss по эпохам (если есть)

### reporting.py

**`rank_models(df)`**:
- Для каждой метрики — сортировка и назначение ранга (0 = лучшая)
- Средний ранг = сумма рангов / количество метрик
- Финальная сортировка по среднему рангу

**`rank_models_by_zone(horizon_data, zones)`**:
- Разделяет горизонт на зоны: short (1-50), medium (51-200), long (201+)
- Для каждой зоны вычисляет средние метрики по всем моделям
- Сортирует по MAE внутри зоны

**`generate_report(results, group, reports_dir, horizon_data)`**:
- Сохраняет `summary.csv` с метриками, рангами и диагностиками
- Сохраняет `report.txt` с:
  - Топ-3 модели по среднему рангу
  - Ранжирование по зонам горизонта (с таблицей метрик)
  - Точка отказа (break_horizon) для каждой модели
  - Полная таблица метрик с рангами
  - Детальная информация по каждой модели (метрики, диагностики, параметры, время)

### predictions.py

**`save_predictions(group, model_name, train_df, test_df, preds, reports_dir)`**:
- Сохраняет CSV в `reports/<group>/predictions/{model_name}.csv`
- Колонки: `ds`, `y` (факт), `split` (train/test), `prediction` (прогноз)

### math_utils.py

Вспомогательные математические функции:
- `norm_pdf(x)` — PDF стандартного нормального распределения
- `norm_cdf(x)` — CDF через аппроксимацию Abramowitz & Stegun (погрешность < 1e-7)
- `pairwise_sqeuclidean(X, Y)` — попарные квадраты евклидовых расстояний
- `acf(x, nlags, unbiased)` — автокорреляционная функция
- `pacf(x, nlags)` — частная автокорреляционная функция (через рекурсию Durbin-Levinson)

### main.py

Основной оркестратор. Функция `main()`:

```
для каждой группы в GROUP_PATHS:
    try:
        1. Загрузить данные (load_group)
        2. Тройной сплит (split_train_val_test)
        3. Ограничить размер до MAX_TRAIN_POINTS
        4. Вычислить naive_mae для MASE
        5. Масштабировать (TimeSeriesScaler)
        
        6. для каждой модели в MODEL_NAMES:
            try:
                a. Создать модель (get_model)
                b. Получить/подобрать гиперпараметры
                c. Загрузить/обучить модель
                d. Получить прогноз
                e. Вычислить метрики
                f. Анализ горизонта (если включён)
                g. Сохранить графики
                h. Сохранить предсказания
            except: логировать ошибку, продолжить
        
        7. Сгенерировать отчёт (generate_report)
    except: логировать критическую ошибку, продолжить
```

**Ключевые решения**:
- Per-model try/except — одна упавшая модель не ломает весь конвейер
- Per-group try/except — одна упавшая группа не ломает остальные
- Выбор между `grid_search_arima()`, `BayesianOptimizer` и прямым обучением

---

## Модели: подробное описание

### BaseModel (models/base.py)

Абстрактный базовый класс для всех моделей. Определяет интерфейс:

```python
class BaseModel(ABC):
    def __init__(self, name: str):         # имя модели
    @abstractmethod
    def fit(self, train_data, **kwargs):   # обучение
    @abstractmethod
    def predict(self, horizon: int):        # прогноз на horizon шагов
    def get_params(self):                   # получить параметры
    def set_params(self, **params):         # установить параметры
```

Все модели в системе наследуют `BaseModel` и гарантируют единый интерфейс, что позволяет `main.py` работать без условных веток по типу модели.

### BaselineModel (models/baseline.py)

Простейшая модель — три стратегии с автоматическим выбором лучшей:

1. **Naive** (наивная) — повтор последнего известного значения: `y(t+1) = y(t)`
2. **Mean** (средняя) — среднее всех обучающих данных: `y(t+1) = mean(y_train)`
3. **Seasonal** (сезонная) — повтор последнего сезонного паттерна (если `seasonal_period > 1`)

Выбор стратегии: на этапе `fit()` модель вычисляет in-sample MAE для каждой стратегии и выбирает лучшую. Для group_a (погода) сезонный период = 48 шагов (сутки), для group_b/group_c = 1 (сезонность не используется).

**Параметры**: `strategy` (выбранная стратегия), `seasonal_period`.

### ArimaModel (models/arima_model.py)

SARIMA (Seasonal ARIMA) из библиотеки `statsmodels`.

- Поддерживает несезонный ARIMA(p,d,q) и сезонный SARIMA(p,d,q)(P,D,Q,m)
- Гиперпараметры подбираются через `grid_search_arima()` по AIC
- Для group_a (сезонность с периодом 48) — полный сезонный перебор
- Для group_b/group_c — только несезонный ARIMA

**Параметры**: `order`, `seasonal_order`, `seasonal_period`.

**Особенности**:
- Работает с необработанными (не масштабированными) данными
- Использует `result.forecast(steps=horizon)` для прогноза
- Подавление предупреждений statsmodels

### LSTMModel (models/lstm_model.py)

Собственная реализация LSTM на PyTorch.

**Архитектура (`_LSTMNet`)**:
```
Input → LSTM(., hidden_size, num_layers, dropout) → BatchNorm1d → Linear(hidden_size, output_len) → Output
```

**Ключевые особенности**:
- Поддержка экзогенных переменных (колонки `x*`) — конкатенация с целевой
- Скользящее окно: `_make_datasets()` создаёт последовательности длины `input_len`
- Прогноз на несколько шагов вперёд через `output_len`
- **Итеративный predict**: на каждом шаге подаёт последние `input_len` точек на вход, получает блок прогноза, добавляет к истории, повторяет до достижения `horizon`
- **Early stopping**: по валидационной loss с patience=10, min_delta=1e-4
- **Clipping градиентов**: `max_norm=1.0`
- **Weight decay**: 1e-5
- **Best weights restoration**: после остановки восстанавливаются веса с минимальной val_loss

**Гиперпараметры**:
| Параметр | Диапазон поиска |
|----------|-----------------|
| `input_len` | 48, 72, 96, 120 |
| `hidden_size` | 64, 128, 256 |
| `num_layers` | 2, 3, 4 |
| `dropout` | 0.0, 0.1, 0.2, 0.3 |
| `output_len` | 6, 12, 24 |
| `lr` | 1e-2, 1e-3, 5e-4, 1e-4 |
| `batch_size` | 16, 32, 64 |
| `epochs` | 100, 150 |

**Кэш весов**: да (save/load через state_dict + torch.save/load)

### DeepARModel (models/deepar_model.py)

Вероятностная авторегрессионная модель на основе Darts `RNNModel` с `GaussianLikelihood`.

**Особенности**:
- Вероятностный прогноз (100 сэмплов на шаг)
- Использует `GaussianLikelihood` для оценки неопределённости
- LSTM-based RNN с настраиваемой глубиной и скрытым размером
- Интеграция с PyTorch Lightning: EarlyStopping, ModelCheckpoint
- Восстановление лучших весов из чекпоинта

**Важно**: при отсутствии Darts — fallback-класс, возвращающий нулевой прогноз.

**Кэш весов**: да (save/load через Darts)

### NBeatsModel (models/nbeats_model.py)

Реализация архитектуры N-BEATS (Neural Basis Expansion Analysis) через Darts.

**Архитектура**:
- Стэки базисных MLP-блоков (до 4 стэков)
- Каждый блок состоит из fully-connected слоёв
- Без использования рекуррентных или свёрточных слоёв
- Разложение ряда на тренд и сезонность на уровне архитектуры

**Гиперпараметры**:
| Параметр | Диапазон |
|----------|----------|
| `input_chunk_length` | 48, 72, 96 |
| `output_chunk_length` | 6, 12, 24 |
| `num_stacks` | 3, 4 |
| `num_blocks` | 2, 3 |
| `layer_widths` | 64, 128, 256 |
| `n_epochs` | 100, 150 |

### NHiTSModel (models/nhits_model.py)

N-HiTS (Neural Hierarchical Interpolation for Time Series) — улучшенная версия N-BEATS.

**Отличия от N-BEATS**:
- Иерархическая интерполяция между стэками
- Более эффективное обучение за счёт понижения частоты на верхних уровнях
- Лучшая работа с длинными горизонтами прогноза

**Гиперпараметры** — те же, что у N-BEATS.

### TFTModel (models/tft_model.py)

Temporal Fusion Transformer — гибридная архитектура Transformer.

**Архитектура**:
- LSTM-кодировщик входной последовательности
- Механизм самовнимания (multi-head attention) для выявления долгосрочных зависимостей
- Механизм внимания к экзогенным переменным (variable selection network)
- Quantile-выход (регрессия квантилей)

**Гиперпараметры**:
| Параметр | Диапазон |
|----------|----------|
| `input_chunk_length` | 48, 72, 96 |
| `output_chunk_length` | 6, 12, 24 |
| `hidden_size` | 64, 128, 256 |
| `num_attention_heads` | 2, 4 |
| `dropout` | 0.0, 0.1, 0.2 |
| `n_epochs` | 100, 150 |
| `lr` | 1e-3, 5e-4, 1e-4 |

### TiDEModel (models/tide_model.py)

Time-Distributed Encoder — архитектура энкодер-декодер на MLP.

**Архитектура**:
- Энкодер сжимает входную последовательность в скрытое представление
- Декодер восстанавливает прогноз из скрытого представления
- Без механизма внимания — простое и эффективное решение

**Гиперпараметры**:
| Параметр | Диапазон |
|----------|----------|
| `input_chunk_length` | 48, 72, 96 |
| `output_chunk_length` | 6, 12, 24 |
| `hidden_size` | 64, 128, 256 |
| `num_encoder_layers` | 2, 3 |
| `num_decoder_layers` | 2, 3 |
| `dropout` | 0.0, 0.1, 0.2 |
| `n_epochs` | 100, 150 |

### TCNModel (models/tcn_model.py)

Temporal Convolutional Network — свёрточная сеть с расширяющимися свёртками.

**Архитектура**:
- 1D dilated convolutions (расширяющиеся свёртки)
- Cascaded dilated layers для захвата различных временных масштабов
- Residual connections для стабильного обучения

**Гиперпараметры**:
| Параметр | Диапазон |
|----------|----------|
| `input_chunk_length` | 48, 72, 96 |
| `output_chunk_length` | 6, 12, 24 |
| `num_filters` | 32, 64, 128 |
| `num_layers` | 3, 4, 5 |
| `kernel_size` | 3, 5 |
| `dropout` | 0.0, 0.1, 0.2 |
| `n_epochs` | 100, 150 |

---

## Сравнительная таблица моделей

| Модель | Библиотека | Архитектура | Сезонность | Кэш весов | Вероятност. | Экзоген. | Сложность |
|--------|-----------|-------------|:-----------:|:---------:|:-----------:|:--------:|:---------:|
| **Baseline** | Native (numpy) | Naive/Mean/Seasonal | Да | Нет | Нет | Нет | Низкая |
| **ARIMA** | statsmodels | SARIMA | Да | Нет | Нет | Нет | Средняя |
| **LSTM** | PyTorch | LSTM+BN+FC | Нет | Да | Нет | Да | Высокая |
| **DeepAR** | Darts (PyTorch) | RNN+GaussianLikelihood | Нет | Да | **Да** | Да | Высокая |
| **N-BEATS** | Darts (PyTorch) | MLP Stacks | Нет | Да | Нет | Да | Средняя |
| **N-HiTS** | Darts (PyTorch) | Hierarchical MLP | Нет | Да | Нет | Да | Средняя |
| **TFT** | Darts (PyTorch) | Transformer+Attention | Нет | Да | **Quantile** | Да | Высокая |
| **TiDE** | Darts (PyTorch) | Encoder-Decoder MLP | Нет | Да | Нет | Да | Средняя |
| **TCN** | Darts (PyTorch) | Dilated Conv1D | Нет | Да | Нет | Да | Средняя |

---

## Графики и визуализация

Конвейер создаёт три типа PNG-графиков для каждой модели (при успешном обучении):

### 1. Прогноз модели — `{model_name}.png`

Показывает:
- **Синий** — последние 1000 точек обучения
- **Зелёный** — фактические тестовые данные (первые 500)
- **Красный пунктир** — прогноз модели

Файлы: `reports/<group>/{model_name}.png` и `reports_full/<group>/{model_name}.png`

### 2. История обучения — `{model_name}_training.png`

Показывает динамику loss по эпохам (только для нейросетевых моделей):
- **Синий** — ошибка на обучающей выборке
- **Оранжевый пунктир** — ошибка на валидации

Позволяет оценить: переобучение (train падает, val растёт), скорость сходимости, эффективность early stopping.

Файлы: `reports/<group>/{model_name}_training.png`

### 3. Анализ горизонта — `{model_name}_horizon.png`

Показывает деградацию MAE по мере увеличения горизонта прогноза:
- **Синий график** — MAE(h) для h = step, 2×step, ...
- **Красный пунктир** — порог отказа (+25% от baseline MAE)
- **Оранжевая вертикаль** — точка отказа (первый шаг, где MAE превысила порог)

Файлы: `reports/<group>/{model_name}_horizon.png`

---

## Отчёты

### CSV-сводка (`summary.csv`)

Колонки:
- `model` — имя модели
- `MAE`, `MSE`, `RMSE`, `MAPE`, `sMAPE`, `MASE` — метрики
- `train_time_sec`, `inference_time_sec` — время
- `params` — гиперпараметры
- `break_horizon`, `break_mae` — точка отказа (если анализ включён)
- `Rank` — итоговое место
- `residual_*`, `ljung_box_*`, `durbin_watson`, `jarque_bera_*`, `kpss_*` — диагностики

### Текстовый отчёт (`report.txt`)

Содержит:
1. **Топ-3 модели** по среднему рангу (по всем 6 метрикам)
2. **Ранжирование по зонам горизонта**: short (1-50), medium (51-200), long (201+)
3. **Точка отказа** для каждой модели
4. **Полная таблица** моделей с метриками и рангами
5. **Детальная информация** по каждой модели: метрики, диагностики остатков, гиперпараметры, время обучения/инференса

### Предсказания (`predictions/{model_name}.csv`)

Колонки: `ds`, `y` (факт), `split` (train/test), `prediction` (прогноз)

---

## Обработка ошибок и частные случаи

### На уровне данных
| Проблема | Обработка | Файл |
|----------|-----------|------|
| CSV-файл не найден | `FileNotFoundError` с описанием | data_loader.py |
| Отсутствует колонка `y` | `ValueError` | data_loader.py |
| Пропуски во временных метках | Авто-восстановление: reindex → ffill().bfill() | data_loader.py |
| Пропуски в данных (NaN) | ffill + bfill (forward/backward fill) | data_loader.py |
| Ноль в y_true (MAPE) | `np.clip(y_true, 1e-10, None)` для защиты от деления на 0 | metrics.py |

### На уровне моделей
| Проблема | Обработка | Файл |
|----------|-----------|------|
| Недостаточно данных для обучения (LSTM) | `logger.warning` + return | models/lstm_model.py |
| Недостаточно данных для валидации (LSTM) | Fallback на внутренний сплит 90/10 | models/lstm_model.py |
| Слишком короткий ряд (ARIMA) | Подвыборка: `search_sample=3000` | hyperparameter_search.py |
| Слишком короткий ряд (RandomSearch) | Fallback на 80/20 сплит | hyperparameter_search.py |
| Отсутствует Darts (DeepAR, NBEATS, etc.) | Fallback-класс с нулевым прогнозом | models/*.py |
| Ошибка обучения модели | `try/except` с логированием — конвейер продолжает работу | main.py |
| Модель не обучена при predict | `RuntimeError("... не обучен")` | models/*.py |

### На уровне конвейера
| Проблема | Обработка | Файл |
|----------|-----------|------|
| Ошибка в одной модели | Per-model try/except — другие продолжают работу | main.py |
| Критическая ошибка в группе | Per-group try/except — другие группы продолжают | main.py |
| Отсутствие GPU | `device = "cuda" if torch.cuda.is_available() else "cpu"` | main.py |
| Повреждённый кэш | `force_retrain=True` в MODEL_CACHE_CONFIG | config.py |

---

## Воспроизводимость

Система обеспечивает воспроизводимость результатов через:

1. **Фиксированный seed**: `RANDOM_SEED = 42` в `config.py`, применяется через `np.random.seed()` и `random.seed()`
2. **Кэширование гиперпараметров**: `hyperparam_cache/{group}_{model}.json` — найденные параметры не теряются
3. **Кэширование весов**: `model_weights/{group}_{model}.pt` — повторное обучение не требуется
4. **Ограничение данных**: `MAX_TRAIN_POINTS = 50000` — все модели видят одинаковый объём данных
5. **Фиксация версий**: `requirements.txt` с замороженными версиями всех зависимостей
6. **Детерминированное разделение**: `split_train_val_test()` — строго по индексам, без случайности

---

## Расширение конвейера

### Новая модель
1. Создайте файл `models/<your_model>_model.py` с классом, наследующим `BaseModel`
2. Реализуйте методы `fit()` и `predict()`
3. Добавьте импорт и запись в `MODEL_REGISTRY` в `models/factory.py`
4. Добавьте название модели в список `MODEL_NAMES` в `config.py`
5. (Опционально) Добавьте параметры в `PARAM_GRIDS` в `main.py`

### Новый набор данных
1. Поместите CSV-файл в `datasets/` (обязательные колонки: `ds`, `y`; опционально: `x1`, `x2`, ...)
2. Обновите словари `GROUP_PATHS`, `GROUP_FREQUENCIES` и `GROUP_LABELS` в `config.py`

### Новая метрика
1. Добавьте функцию в `metrics.py`
2. Включите её в `compute_all_metrics()` и `RANK_COLS` в `reporting.py`

### Изменение разбиения
- Поменяйте коэффициенты `TRAIN_RATIO`, `VAL_RATIO`, `TEST_RATIO` в `config.py`

---

## Установка и запуск

```bash
# 1. Клонировать репозиторий
git clone <repo-url>
cd kursach

# 2. Создать и активировать виртуальное окружение
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# 3. Установить зависимости (Windows — предварительно установить PyTorch с CUDA)
pip install -r requirements.txt

# 4. Запустить конвейер
python main.py
```

### Что произойдёт после запуска

1. Создадутся папки `reports/`, `reports_full/`, `model_weights/`, `hyperparam_cache/`
2. Для каждой группы:
   - Загрузятся и предобработаются данные
   - Для каждой модели: подбор гиперпараметров → обучение → прогноз → оценка
3. Сохранятся:
   - `reports/pipeline.log` — полный лог выполнения
   - `reports/<group>/summary.csv` — сводка метрик
   - `reports/<group>/report.txt` — текстовый отчёт
   - `reports/<group>/{model}.png` — графики прогнозов
   - `reports/<group>/{model}_training.png` — графики обучения
   - `reports/<group>/{model}_horizon.png` — графики деградации по горизонту
   - `reports/<group>/predictions/{model}.csv` — предсказания

> **Примечание**: Полные версии графиков (без обрезания) сохраняются в `reports_full/`.

---

## Дизайн-решения

- **Модульность** — каждый шаг (загрузка, предобработка, обучение, оценка) изолирован, что упрощает тестирование, отладку и замену компонентов
- **Единый интерфейс** — `BaseModel` гарантирует наличие `fit()` и `predict()`, позволяя `main.py` работать без условных веток по типу модели
- **Многоуровневое кэширование** — гиперпараметры (JSON) + веса (PyTorch) + мета-информация
- **Автоматический подбор гиперпараметров** — комбинация анализа временного ряда (ACF/PACF), байесовской оптимизации (GP+EI) и полного перебора (ARIMA)
- **Честное сравнение** — все модели видят одинаковый объём данных (`MAX_TRAIN_POINTS`)
- **Диагностика остатков** — 4 статистических теста для верификации качества модели
- **Анализ горизонта** — автоматическое определение точки, после которой прогноз становится ненадёжным
- **Устойчивость к ошибкам** — per-model и per-group try/except, fallback-классы при отсутствии зависимостей
- **GPU/CPU** — автоматическое определение CUDA, fallback на CPU

---

## Лицензия

Этот проект лицензирован под лицензией MIT.