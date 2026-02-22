"""Модуль глобальных настроек проекта.

Определяет константы для путей к директориям и значения по умолчанию для параметров обучения.
Автоматически создаёт необходимые директории при импорте модуля.
"""

from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).parent.parent.parent


RESOURCES_DIR: Final[Path] = PROJECT_ROOT / "resources"
MODELS_DIR: Final[Path] = RESOURCES_DIR / "models"
METRICS_DIR: Final[Path] = RESOURCES_DIR / "metrics"
PLOTS_DIR: Final[Path] = RESOURCES_DIR / "plots"


for dir_path in [MODELS_DIR, METRICS_DIR, PLOTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)


DEFAULT_SEED: Final[int] = 42
DEFAULT_MODEL: Final[str] = "ridge"
DEFAULT_TRAIN_RATIO: Final[float] = 0.8
DEFAULT_TEST_RATIO: Final[float] = 0.2
