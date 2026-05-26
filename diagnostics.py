import numpy as np
import logging
from scipy import stats as scipy_stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.tsa.stattools import kpss

logger = logging.getLogger("ts_forecast")


def residual_basic_stats(residuals):
    """Базовые статистики остатков."""
    return {
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals)),
        "residual_skew": float(scipy_stats.skew(residuals)),
        "residual_kurtosis": float(scipy_stats.kurtosis(residuals)),
        "residual_min": float(np.min(residuals)),
        "residual_max": float(np.max(residuals)),
        "residual_q25": float(np.percentile(residuals, 25)),
        "residual_q50": float(np.percentile(residuals, 50)),
        "residual_q75": float(np.percentile(residuals, 75)),
    }


def ljung_box_diagnostic(residuals, lags=None):
    """
    Ljung-Box test: H0 — residuals are independently distributed.
    p-value > 0.05 => нет значимой автокорреляции (хорошо).
    Возвращает средний p-value по всем лагам и флаг "passed".
    """
    if lags is None:
        n = len(residuals)
        lags = [min(10, n // 5), min(20, n // 3), min(30, n // 2)]
        lags = [lag for lag in lags if lag >= 1]

    result = {}
    try:
        lb = acorr_ljungbox(residuals, lags=lags, return_df=True)
        # lb has index = lag, columns = lb_stat, lb_pvalue
        p_values = lb["lb_pvalue"].values
        result["ljung_box_min_pvalue"] = float(np.min(p_values))
        result["ljung_box_mean_pvalue"] = float(np.mean(p_values))
        result["ljung_box_passed"] = bool(np.all(p_values > 0.05))
        # Доля лагов, где p < 0.05 (автокорреляция есть)
        result["ljung_box_autocorr_ratio"] = float(np.mean(p_values < 0.05))
    except Exception as e:
        logger.warning(f"Ljung-Box test failed: {e}")
        result["ljung_box_min_pvalue"] = float("nan")
        result["ljung_box_mean_pvalue"] = float("nan")
        result["ljung_box_passed"] = False
        result["ljung_box_autocorr_ratio"] = float("nan")

    return result


def durbin_watson_diagnostic(residuals):
    """
    Durbin-Watson: проверка автокорреляции на лаге 1.
    DW ≈ 2  → нет автокорреляции
    DW < 1  → положительная автокорреляция
    DW > 3  → отрицательная автокорреляция
    """
    result = {}
    try:
        dw = durbin_watson(residuals)
        result["durbin_watson"] = float(dw)
        result["dw_passed"] = bool(1.5 < dw < 2.5)
    except Exception as e:
        logger.warning(f"Durbin-Watson test failed: {e}")
        result["durbin_watson"] = float("nan")
        result["dw_passed"] = False
    return result


def jarque_bera_diagnostic(residuals):
    """
    Jarque-Bera test: H0 — residuals follow normal distribution.
    p-value > 0.05 => residuals are normal (often NOT the case for forecasts,
    but useful to report).
    """
    result = {}
    try:
        jb_stat, jb_pvalue, jb_skew, jb_kurt = jarque_bera(residuals)
        result["jarque_bera_stat"] = float(jb_stat)
        result["jarque_bera_pvalue"] = float(jb_pvalue)
        result["jb_passed"] = bool(jb_pvalue > 0.05)
    except Exception as e:
        logger.warning(f"Jarque-Bera test failed: {e}")
        result["jarque_bera_stat"] = float("nan")
        result["jarque_bera_pvalue"] = float("nan")
        result["jb_passed"] = False
    return result


def kpss_diagnostic(residuals, regression="c"):
    """
    KPSS test: H0 — residuals are stationary.
    p-value > 0.05 => residuals are stationary (good).
    """
    result = {}
    try:
        kpss_stat, kpss_pvalue, kpss_lag, kpss_crit = kpss(
            residuals, regression=regression, nlags="auto"
        )
        result["kpss_stat"] = float(kpss_stat)
        result["kpss_pvalue"] = float(min(kpss_pvalue, 0.1))
        result["kpss_passed"] = bool(kpss_pvalue > 0.05)
    except Exception as e:
        logger.warning(f"KPSS test failed: {e}")
        result["kpss_stat"] = float("nan")
        result["kpss_pvalue"] = float("nan")
        result["kpss_passed"] = False
    return result


def compute_all_diagnostics(y_true, y_pred):
    """
    Полный набор диагностик остатков y_true - y_pred.
    Возвращает плоский словарь с ключами-префиксами.
    """
    residuals = np.asarray(y_true, dtype=np.float64) - np.asarray(
        y_pred, dtype=np.float64
    )

    n = len(residuals)
    if n < 4:
        logger.warning(
            f"Слишком мало точек ({n}) для диагностики остатков"
        )
        return {}

    diagnostics = {}

    # 1. Базовые статистики
    diagnostics.update(residual_basic_stats(residuals))

    # 2. Ljung-Box (автокорреляция остатков)
    diagnostics.update(ljung_box_diagnostic(residuals))

    # 3. Durbin-Watson (автокорреляция лаг 1)
    diagnostics.update(durbin_watson_diagnostic(residuals))

    # 4. Jarque-Bera (нормальность)
    diagnostics.update(jarque_bera_diagnostic(residuals))

    # 5. KPSS (стационарность)
    diagnostics.update(kpss_diagnostic(residuals))

    # 6. Сводный флаг: все тесты пройдены
    passed_flags = [
        diagnostics.get("ljung_box_passed", False),
        diagnostics.get("dw_passed", False),
        diagnostics.get("kpss_passed", False),
    ]
    diagnostics["all_tests_passed"] = bool(all(passed_flags))

    return diagnostics