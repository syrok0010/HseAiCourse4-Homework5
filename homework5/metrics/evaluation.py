import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)

from homework5.metrics.container import RegressionMetrics
from homework5.metrics.transform import inverse_log_transform
from homework5.metrics.mape import calculate_mape
from homework5.core.protocols import RegressorProtocol


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    inverse_log_transform_metrics: bool = False,
) -> RegressionMetrics:
    """Вычисляет метрики качества регрессии по истинным и предсказанным значениям.

    Args:
        y_true: Истинные значения целевой переменной формы (n_samples,).
        y_pred: Предсказанные значения формы (n_samples,).
        inverse_log_transform_metrics: Если True, дополнительно вычисляет метрики в исходном 
            пространстве после обратного log-преобразования.

    Returns:
        RegressionMetrics: Объект с вычисленными метриками.
    """
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have same shape. "
            f"Got y_true: {y_true.shape}, y_pred: {y_pred.shape}"
        )

    r2 = float(r2_score(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))

    mse_rub = None
    rmse_rub = None
    mae_rub = None
    mape = None

    if inverse_log_transform_metrics:
        y_true_original = inverse_log_transform(y_true)
        y_pred_original = inverse_log_transform(y_pred)

        mse_rub = float(mean_squared_error(y_true_original, y_pred_original))
        rmse_rub = float(root_mean_squared_error(y_true_original, y_pred_original))
        mae_rub = float(mean_absolute_error(y_true_original, y_pred_original))
        mape = calculate_mape(y_true_original, y_pred_original)

    return RegressionMetrics(
        r2=r2,
        mse=mse,
        rmse=rmse,
        mae=mae,
        mse_rub=mse_rub,
        rmse_rub=rmse_rub,
        mae_rub=mae_rub,
        mape=mape,
    )


def evaluate_model(
    model: RegressorProtocol,
    X: np.ndarray,
    y: np.ndarray,
    inverse_log_transform_metrics: bool = False,
) -> RegressionMetrics:
    """Вычисляет метрики качества модели на заданных данных.

    Args:
        model: Обученная модель с методом predict.
        X: Матрица признаков формы (n_samples, n_features).
        y: Истинные значения целевой переменной формы (n_samples,).
        inverse_log_transform_metrics: Если True, дополнительно вычисляет метрики в исходном 
            пространстве после обратного log-преобразования.

    Returns:
        RegressionMetrics: Объект с вычисленными метриками.
    """
    y_pred = model.predict(X)
    return evaluate_predictions(y, y_pred, inverse_log_transform_metrics=inverse_log_transform_metrics)
