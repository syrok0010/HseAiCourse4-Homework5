from dataclasses import dataclass

import numpy as np

from homework5.utils.logging import setup_logger


@dataclass
class DataSplit:
    """Контейнер для хранения разделённых данных.

    Attributes:
        x_train: Матрица признаков обучающей выборки формы (n_train_samples, n_features).
        y_train: Вектор целевых значений обучающей выборки формы (n_train_samples,).
        x_test: Матрица признаков тестовой выборки формы (n_test_samples, n_features).
        y_test: Вектор целевых значений тестовой выборки формы (n_test_samples,).
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray


class TrainTestSplitter:
    """Класс для разделения данных на обучающую и тестовую выборки.

    Разделяет данные на две части в соответствии с заданными пропорциями.
    Поддерживает перемешивание данных для случайного разделения.

    Attributes:
        train_ratio: Доля данных для обучающей выборки (должна быть в диапазоне (0, 1)).
        test_ratio: Доля данных для тестовой выборки (должна быть в диапазоне (0, 1)).
        shuffle: Флаг перемешивания данных перед разделением.
        random_seed: Seed для генератора случайных чисел для воспроизводимости.
    """

    def __init__(
        self,
        train_ratio: float = 0.8,
        test_ratio: float = 0.2,
        shuffle: bool = True,
        random_seed: int = 42,
    ):
        """Инициализирует разделитель данных.

        Args:
            train_ratio: Доля данных для обучения (по умолчанию 0.8).
            test_ratio: Доля данных для тестирования (по умолчанию 0.2).
            shuffle: Перемешивать ли данные перед разделением (по умолчанию True).
            random_seed: Seed для воспроизводимости (по умолчанию 42).

        Raises:
            ValueError: Если сумма train_ratio и test_ratio не равна 1.0 или если какой-либо 
                ratio находится вне диапазона (0, 1).
        """

        total = train_ratio + test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + test_ratio must equal 1.0, got {total:.4f}")

        if train_ratio <= 0 or train_ratio >= 1:
            raise ValueError(
                f"train_ratio must be in (0, 1), got {train_ratio}")

        if test_ratio <= 0 or test_ratio >= 1:
            raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")

        self.train_ratio = train_ratio
        self.test_ratio = test_ratio
        self.shuffle = shuffle
        self.random_seed = random_seed
        self.logger = setup_logger("TrainTestSplitter")

    def split(self, X: np.ndarray, y: np.ndarray) -> DataSplit:
        """Разделяет данные на обучающую и тестовую выборки.

        Args:
            X: Матрица признаков формы (n_samples, n_features).
            y: Вектор целевых значений формы (n_samples,).

        Returns:
            DataSplit: Объект с разделёнными данными (x_train, y_train, x_test, y_test).

        Raises:
            ValueError: Если количество образцов в X и y не совпадает.
        """
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X and y must have same number of samples. "
                f"Got X: {X.shape[0]}, y: {y.shape[0]}"
            )

        n_samples = X.shape[0]
        indices = np.arange(n_samples)

        if self.shuffle:
            rng = np.random.default_rng(self.random_seed)
            rng.shuffle(indices)

        train_end = int(n_samples * self.train_ratio)

        train_idx = indices[:train_end]
        test_idx = indices[train_end:]

        self.logger.info(
            f"Split data: {
                len(train_idx)} train samples, {
                len(test_idx)} test samples")

        return DataSplit(
            x_train=X[train_idx],
            y_train=y[train_idx],
            x_test=X[test_idx],
            y_test=y[test_idx],
        )
