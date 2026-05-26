import numpy as np
from math_utils import acf, pacf


def analyze_time_series(y, max_lag=200):
    y = np.asarray(y)
    n = len(y)
    if n < 10:
        return {
            'seasonal_period': 1,
            'optimal_lag': 1,
            'trend_strength': 0.0,
            'complexity': 0.5
        }

    # 1. Сезонность через ACF: ищем первый значимый пик после лага 1
    nlags = min(max_lag, n // 2)
    acf_vals = acf(y, nlags=nlags)[1:]
    if len(acf_vals) < 2:
        seasonal_period = 1
    else:
        peak_idx = int(np.argmax(acf_vals[1:])) + 2
        seasonal_period = peak_idx if acf_vals[peak_idx - 1] > 0.2 else 1

    # 2. Оптимальный лаг через PACF: последний значимый (95% дов. интервал)
    pacf_vals = pacf(y, nlags=nlags)[1:]
    threshold = 1.96 / np.sqrt(n)
    significant = np.abs(pacf_vals) > threshold
    if np.any(significant):
        optimal_lag = int(np.max(np.where(significant)[0])) + 1
    else:
        optimal_lag = min(10, max(1, n // 10))

    # 3. Сила тренда: дисперсия остатков после скользящего среднего
    window = max(3, seasonal_period if seasonal_period > 1 else 5)
    trend = np.convolve(y, np.ones(window) / window, mode='same')
    residuals = y - trend
    var_res = np.var(residuals)
    var_y = np.var(y)
    trend_strength = 1 - var_res / (var_y + 1e-8)

    # 4. Сложность: нормированная ошибка наивного прогноза
    naive_errors = np.abs(y[1:] - y[:-1])
    complexity = np.mean(naive_errors) / (np.std(y) + 1e-8)
    complexity = float(np.clip(complexity, 0, 2))

    return {
        'seasonal_period': int(seasonal_period),
        'optimal_lag': int(optimal_lag),
        'trend_strength': float(np.clip(trend_strength, 0, 1)),
        'complexity': complexity
    }


def suggest_initial_params(features, model_type='lstm'):
    P = features['seasonal_period']
    L = features['optimal_lag']
    T = features['trend_strength']
    C = features['complexity']

    window = min(L, max(2 * P, 10)) if P > 1 else min(L, 50)
    units = int(np.clip(P + L * T + C * 20, 16, 256))
    layers = 1 if (C < 0.3 and T < 0.4) else 2
    dropout = float(np.clip(0.1 + C * 0.2, 0.0, 0.5))
    lr = 0.001 * (1 - T) + 1e-5

    base = {'batch_size': 32, 'dropout': dropout, 'lr': lr}

    if model_type == 'lstm':
        return {
            'input_len': window, 'hidden_size': units,
            'num_layers': layers, 'epochs': 100, **base
        }
    elif model_type == 'deepar':
        return {
            'input_chunk_length': window, 'hidden_dim': units,
            'n_rnn_layers': layers, 'n_epochs': 100, **base
        }
    elif model_type == 'nbeats':
        return {
            'input_chunk_length': window, 'output_chunk_length': 1,
            'num_stacks': 3, 'num_blocks': 2,
            'layer_widths': units, 'n_epochs': 100, **base
        }
    elif model_type == 'nhits':
        return {
            'input_chunk_length': window, 'output_chunk_length': 1,
            'num_stacks': 3, 'num_blocks': 2,
            'layer_widths': units, 'n_epochs': 100, **base
        }
    elif model_type == 'tft':
        return {
            'input_chunk_length': window, 'output_chunk_length': 1,
            'hidden_size': units, 'num_attention_heads': 4,
            'n_epochs': 100, **base
        }
    elif model_type == 'tide':
        return {
            'input_chunk_length': window, 'output_chunk_length': 1,
            'hidden_size': units,
            'num_encoder_layers': layers, 'num_decoder_layers': layers,
            'n_epochs': 100, **base
        }
    elif model_type == 'tcn':
        return {
            'input_chunk_length': window, 'output_chunk_length': 1,
            'num_filters': units, 'num_layers': layers,
            'kernel_size': 3, 'n_epochs': 100, **base
        }
    return {}