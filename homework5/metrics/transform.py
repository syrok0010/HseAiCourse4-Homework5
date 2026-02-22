import numpy as np


def inverse_log_transform(y_log: np.ndarray) -> np.ndarray:
    """Преобразует значения из log-пространства обратно в исходное.

    Args:
        y_log: Массив значений в log-пространстве (результат np.log1p).

    Returns:
        Массив значений в исходном пространстве.
    """
    return np.expm1(y_log)
