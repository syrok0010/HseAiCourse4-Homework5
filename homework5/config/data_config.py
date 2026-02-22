from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class DataConfig(BaseModel):
    """Конфигурация путей к файлам данных."""

    x_data_path: Path
    y_data_path: Optional[Path] = None

    @field_validator("x_data_path")
    @classmethod
    def validate_x_path(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"X data file not found: {v}")
        if v.suffix != ".npy":
            raise ValueError(f"X data file must be .npy format, got: {v.suffix}")
        return v

    @field_validator("y_data_path")
    @classmethod
    def validate_y_path(cls, v: Optional[Path]) -> Optional[Path]:
        if v is not None:
            if not v.exists():
                raise ValueError(f"Y data file not found: {v}")
            if v.suffix != ".npy":
                raise ValueError(f"Y data file must be .npy format, got: {v.suffix}")
        return v
