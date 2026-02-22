from typing import Any, Optional

from sklearn.ensemble import GradientBoostingRegressor

from homework5.core.base_model import BaseModel
from homework5.core.registry import register_model


@register_model("gradient_boosting")
class GradientBoostingModel(BaseModel):
    """Модель Gradient Boosting для регрессии."""

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        if not (0 < learning_rate <= 1.0):
            raise ValueError(f"learning_rate must be in (0, 1], got {learning_rate}")

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _build_model(self) -> GradientBoostingRegressor:
        return GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_seed,
            verbose=0,
        )

    def get_hyperparameter_grid(self) -> dict[str, list[Any]]:
        return {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "max_depth": [3, 5, 7, 10],
            "min_samples_leaf": [1, 5, 10],
        }
