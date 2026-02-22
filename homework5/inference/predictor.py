from pathlib import Path
from typing import Union

import numpy as np

from homework5.core.base_model import BaseModel
from homework5.inference.model_loader import ModelLoader
from homework5.utils.logging import setup_logger


class Predictor:
    """Класс для генерации предсказаний с использованием обученных моделей.

    Загружает сохранённую модель из файла и использует её для предсказаний
    на новых данных.

    Attributes:
        model_path: Путь к файлу модели.
        model: Загруженная модель (None до вызова load_model).
        loader: Экземпляр ModelLoader для загрузки моделей.
    """

    def __init__(self, model_path: Union[str, Path, None] = None):
        """Инициализирует предсказатель.

        Args:
            model_path: Путь к файлу модели (опционально). Можно загрузить позже через load_model().
        """
        self.model_path = Path(model_path)if model_path else None
        self.model: Union[BaseModel, None] = None
        self.loader = ModelLoader()
        self.logger = setup_logger("Predictor")

    def load_model(self, model_path: Union[str, Path, None] = None) -> None:
        """Загружает модель из указанного файла.

        Args:
            model_path: Путь к файлу модели. Если None, используется путь из конструктора.

        Raises:
            ValueError: Если путь к модели не указан ни в конструкторе, ни в аргументе.
        """
        path = Path(model_path)if model_path else self.model_path

        if path is None:
            raise ValueError("No model path provided")

        self.model = self.loader.load(path)
        self.model_path = path
        self.logger.info(f"Model loaded: {self.model.__class__.__name__}")

    def load_model_from_dir(self, models_dir: Union[str, Path]) -> None:
        """Загружает последнюю сохранённую модель из указанной директории.

        Args:
            models_dir: Путь к директории с моделями.
        """
        latest_model_path = self.loader.find_latest_model(models_dir)
        self.load_model(latest_model_path)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Генерирует предсказания для входных данных.

        Args:
            X: Матрица признаков формы (n_samples, n_features).

        Returns:
            Массив предсказаний формы (n_samples,).

        Raises:
            RuntimeError: Если модель не загружена.
            ValueError: Если X не является 2D массивом.
        """
        if self.model is None:
            raise RuntimeError(
                "Model not loaded. Call load_model() or load_model_from_dir() first."
            )

        if X.ndim != 2:
            raise ValueError(
                f"X must be 2D array (samples, features), got shape {
                    X.shape}")

        self.logger.info(f"Generating predictions for {X.shape[0]} samples")
        predictions = self.model.predict(X)

        return predictions

    def predict_and_format(self, X: np.ndarray) -> list[float]:
        """Генерирует предсказания и форматирует их в список.

        Args:
            X: Матрица признаков формы (n_samples, n_features).

        Returns:
            Список предсказаний в виде чисел с плавающей точкой.

        Raises:
            RuntimeError: Если модель не загружена.
            ValueError: Если X не является 2D массивом.
        """
        predictions = self.predict(X)
        return predictions.flatten().tolist()
