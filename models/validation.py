import logging

logger = logging.getLogger("ts_forecast")


def validate_positive_int(value, name: str):
    """Проверяет, что value — положительное целое число."""
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} должен быть положительным целым числом, получено {value}")


def validate_horizon(horizon: int):
    """Проверяет горизонт прогноза."""
    validate_positive_int(horizon, "horizon")


def validate_non_empty(data, name: str):
    """Проверяет, что данные не пусты."""
    if data is None or (hasattr(data, "__len__") and len(data) == 0):
        raise ValueError(f"{name} не может быть пустым")