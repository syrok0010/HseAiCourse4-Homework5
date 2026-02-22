from dataclasses import asdict, dataclass
from typing import Any, Union
import json
from pathlib import Path


@dataclass
class RegressionMetrics:
    """Контейнер для хранения метрик качества регрессии.

    Attributes:
        r2: Коэффициент детерминации R² (от -∞ до 1, где 1 - идеальная модель).
        mse: Среднеквадратичная ошибка (Mean Squared Error) в log-пространстве.
        rmse: Корень из среднеквадратичной ошибки (Root Mean Squared Error) в log-пространстве.
        mae: Средняя абсолютная ошибка (Mean Absolute Error) в log-пространстве.
        mse_rub: Среднеквадратичная ошибка в рублях (если применено обратное преобразование).
        rmse_rub: Корень из среднеквадратичной ошибки в рублях (если применено обратное преобразование).
        mae_rub: Средняя абсолютная ошибка в рублях (если применено обратное преобразование).
        mape: Средняя абсолютная процентная ошибка в процентах (если применено обратное преобразование).
    """

    r2: float
    mse: float
    rmse: float
    mae: float
    mse_rub: float | None = None
    rmse_rub: float | None = None
    mae_rub: float | None = None
    mape: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4)

    def __str__(self) -> str:
        base = (
            f"R²: {self.r2:.4f}, MSE (log): {self.mse:.2f}, "
            f"RMSE (log): {self.rmse:.2f}, MAE (log): {self.mae:.2f}"
        )
        if self.mse_rub is not None:
            base += (
                f"\nMSE (RUB): {self.mse_rub:,.0f}, RMSE (RUB): {self.rmse_rub:,.0f}, "
                f"MAE (RUB): {self.mae_rub:,.0f}, MAPE: {self.mape:.2f}%"
            )
        return base
