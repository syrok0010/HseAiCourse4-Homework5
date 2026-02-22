import numpy as np


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray, epsilon: float = 1.0) -> float:
    """Вычисляет среднюю абсолютную процентную ошибку (MAPE).

    Args:
        y_true: Истинные значения целевой переменной формы (n_samples,).
        y_pred: Предсказанные значения формы (n_samples,).
        epsilon: Малая константа для избежания деления на ноль (по умолчанию 1.0).

    Returns:
        MAPE в процентах (0-100).
    """
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + epsilon))) * 100)
