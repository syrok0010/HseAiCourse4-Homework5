from typing import Optional
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Конфигурация гиперпараметров моделей."""

    alpha: Optional[float] = Field(1.0, gt=0, description="Ridge regularization strength")
    n_estimators: Optional[int] = Field(100, ge=10, le=1000, description="Number of trees/estimators")
    max_depth: Optional[int] = Field(10, ge=1, le=50, description="Maximum tree depth")
    learning_rate: Optional[float] = Field(0.1, gt=0, le=1.0, description="Learning rate for boosting")
    min_samples_split: Optional[int] = Field(2, ge=2, description="Min samples to split internal node")
    min_samples_leaf: Optional[int] = Field(1, ge=1, description="Min samples at leaf node")
