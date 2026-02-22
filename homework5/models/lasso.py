from typing import Any

from sklearn.linear_model import Lasso

from homework5.core.base_model import BaseModel
from homework5.core.registry import register_model


@register_model("lasso")
class LassoRegressionModel(BaseModel):
    """Модель Lasso регрессии с L1-регуляризацией."""

    def __init__(self, alpha: float = 1.0, **kwargs: Any):
        super().__init__(**kwargs)
        if alpha <= 0:
            raise ValueError(f"alpha must be positive, got {alpha}")
        self.alpha = alpha

    def _build_model(self) -> Lasso:
        return Lasso(alpha=self.alpha, random_state=self.random_seed, max_iter=10000)

    def get_hyperparameter_grid(self) -> dict[str, list[Any]]:
        return {"alpha": [0.001, 0.01, 0.1, 1.0, 10.0]}
