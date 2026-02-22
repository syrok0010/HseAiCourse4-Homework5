from typing import Any, Optional

from sklearn.ensemble import RandomForestRegressor

from homework5.core.base_model import BaseModel
from homework5.core.registry import register_model


@register_model("random_forest")
class RandomForestModel(BaseModel):
    """Модель Random Forest для регрессии."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = 10,
        max_features: Optional[str] = "sqrt",
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        n_jobs: int = -1,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.n_jobs = n_jobs

    def _build_model(self) -> RandomForestRegressor:
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_features=self.max_features,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            n_jobs=self.n_jobs,
            random_state=self.random_seed,
            verbose=0,
        )

    def get_hyperparameter_grid(self) -> dict[str, list[Any]]:
        return {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, 15, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        }
