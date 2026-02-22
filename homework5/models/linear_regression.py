from typing import Any

from sklearn.linear_model import LinearRegression

from homework5.core.base_model import BaseModel
from homework5.core.registry import register_model


@register_model("linear")
class LinearRegressionModel(BaseModel):
    """Модель обычной линейной регрессии без регуляризации."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)

    def _build_model(self) -> LinearRegression:
        return LinearRegression()

    def get_hyperparameter_grid(self) -> dict[str, list[Any]]:
        return {}
