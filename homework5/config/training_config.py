from pydantic import BaseModel, Field, ValidationInfo, field_validator


class TrainingConfig(BaseModel):
    """Конфигурация параметров обучения модели."""

    model_name: str = Field(..., description="Model name from registry")
    train_ratio: float = Field(0.8, ge=0.1, le=0.9, description="Training data ratio")
    test_ratio: float = Field(0.2, ge=0.1, le=0.9, description="Test data ratio")
    random_seed: int = Field(42, ge=0, description="Random seed")
    tune_hyperparams: bool = Field(True, description="Enable hyperparameter tuning")
    cv_folds: int = Field(5, ge=2, le=10, description="Cross-validation folds")

    @field_validator("test_ratio")
    @classmethod
    def validate_ratios(cls, v: float, info: ValidationInfo) -> float:
        data = info.data
        if "train_ratio" in data:
            total = data["train_ratio"] + v
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"train_ratio + test_ratio must equal 1.0, got {total:.4f}")
        return v
