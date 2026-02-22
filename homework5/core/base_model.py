from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
from sklearn.base import BaseEstimator
from typing_extensions import Self


class BaseModel(ABC):
    """Абстрактный базовый класс для моделей регрессии.

    Предоставляет общий интерфейс для всех моделей регрессии, включая
    методы обучения, предсказания и получения сетки гиперпараметров.

    Attributes:
        random_seed: Зерно для генератора случайных чисел.
        model: Обученная модель scikit-learn.
    """

    def __init__(self, random_seed: int = 42, **kwargs: Any) -> None:
        """Инициализирует базовую модель.

        Args:
            random_seed: Зерно для генератора случайных чисел (по умолчанию 42).
            **kwargs: Дополнительные параметры модели.
        """
        self.random_seed = random_seed
        self.model: Optional[BaseEstimator] = None
        self._is_fitted: bool = False
        self._kwargs = kwargs

    @abstractmethod
    def _build_model(self) -> BaseEstimator:
        """Создает экземпляр модели scikit-learn.

        Должен быть реализован в подклассах.

        Returns:
            BaseEstimator: Созданная модель scikit-learn.
        """
        pass

    @abstractmethod
    def get_hyperparameter_grid(self) -> dict[str, list[Any]]:
        """Возвращает сетку гиперпараметров для настройки модели.

        Должен быть реализован в подклассах.

        Returns:
            dict: Словарь с названиями гиперпараметров и списками значений для перебора.
        """
        pass

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """Обучает модель на предоставленных данных.

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Целевые значения формы (n_samples,).

        Returns:
            Self: Возвращает экземпляр обученной модели.

        Raises:
            ValueError: Если X и y имеют разное количество сэмплов.
        """
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples. "
                f"Got X: {X.shape[0]}, y: {y.shape[0]}"
            )

        if self.model is None:
            self.model = self._build_model()

        self.model.fit(X, y)
        self._is_fitted = True

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Генерирует предсказания для входных данных.

        Args:
            X: Матрица признаков формы (n_samples, n_features).

        Returns:
            ndarray: Предсказанные значения формы (n_samples,).

        Raises:
            RuntimeError: Если модель не обучена (не вызван fit).
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted before making predictions. "
                f"Call fit() first."
            )

        predictions: np.ndarray = self.model.predict(X)
        return predictions

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Вычисляет коэффициент детерминации R² для модели.

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Истинные целевые значения формы (n_samples,).

        Returns:
            float: Коэффициент детерминации R².

        Raises:
            RuntimeError: Если модель не обучена (не вызван fit).
        """
        if not self._is_fitted or self.model is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before scoring. Call fit() first.")

        r2_score: float = self.model.score(X, y)
        return r2_score

    @property
    def is_fitted(self) -> bool:
        """Проверяет, обучена ли модель.

        Returns:
            bool: True если модель обучена, False в противном случае.
        """
        return self._is_fitted
