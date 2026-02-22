"""Модуль протоколов для типизации моделей и сериализаторов.

Определяет Protocol классы для обеспечения совместимости типов без жёсткого наследования.
"""

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class RegressorProtocol(Protocol):
    """Протокол для регрессионных моделей.

    Определяет интерфейс, который должны реализовывать все регрессионные модели.
    Используется для type hints и проверки совместимости во время выполнения.

    Note:
        Любой класс, реализующий методы fit, predict и score, удовлетворяет этому протоколу,
        даже без явного наследования.
    """

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegressorProtocol":
        """Обучает модель на данных.

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Вектор целевых значений формы (n_samples,).

        Returns:
            Ссылка на обученную модель (self).
        """
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Генерирует предсказания для входных данных.

        Args:
            X: Матрица признаков формы (n_samples, n_features).

        Returns:
            Массив предсказаний формы (n_samples,).
        """
        ...

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Вычисляет метрику качества модели на данных.

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Истинные значения целевой переменной формы (n_samples,).

        Returns:
            Значение метрики качества (обычно R² для регрессии).
        """
        ...


@runtime_checkable
class SerializerProtocol(Protocol):
    """Протокол для сериализаторов моделей.

    Определяет интерфейс для классов, выполняющих сохранение и загрузку моделей.

    Note:
        Используется для обеспечения единообразия работы с различными способами
        сериализации (pickle, joblib и т.д.).
    """

    def save(self, model: RegressorProtocol, path: Path) -> None:
        """Сохраняет модель в файл.

        Args:
            model: Модель для сохранения.
            path: Путь к файлу для сохранения.
        """
        ...

    def load(self, path: Path) -> RegressorProtocol:
        """Загружает модель из файла.

        Args:
            path: Путь к файлу с моделью.

        Returns:
            Загруженная модель.
        """
        ...
