from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from homework5.utils.logging import setup_logger


class DataLoader:
    """Загрузчик данных из .npy файлов.

    Загружает признаки (X) и целевые значения (y) из numpy файлов
    с валидацией формата и размерностей.

    Attributes:
        data_dir: Путь к директории с данными.
        x_filename: Имя файла с признаками (по умолчанию 'x_data.npy').
        y_filename: Имя файла с целевыми значениями (по умолчанию 'y_data.npy').
    """

    def __init__(self,
                 data_dir: Union[str,
                                 Path],
                 x_filename: str = "x_data.npy",
                 y_filename: str = "y_data.npy"):
        """Инициализирует загрузчик данных.

        Args:
            data_dir: Путь к директории с данными.
            x_filename: Имя файла с признаками (по умолчанию 'x_data.npy').
            y_filename: Имя файла с целевыми значениями (по умолчанию 'y_data.npy').
        """
        self.data_dir = Path(data_dir)
        self.x_filename = x_filename
        self.y_filename = y_filename
        self.logger = setup_logger("DataLoader")

        self._X: Optional[np.ndarray] = None
        self._y: Optional[np.ndarray] = None

    def load(self,
             load_y: bool = True) -> Union[Tuple[np.ndarray,
                                                 np.ndarray],
                                           np.ndarray]:
        """Загружает данные из .npy файлов.

        Args:
            load_y: Если True, загружает и возвращает целевые значения (по умолчанию True).

        Returns:
            Если load_y=True: кортеж (X, y) с признаками и целевыми значениями.
            Если load_y=False: только массив признаков X.

        Raises:
            FileNotFoundError: Если файлы данных не найдены.
            ValueError: Если размерности данных некорректны или X и y имеют разное количество сэмплов.
        """

        x_path = self.data_dir / self.x_filename
        if not x_path.exists():
            raise FileNotFoundError(f"Feature data not found: {x_path}")

        self._X = np.load(x_path)
        self.logger.info(
            f"Loaded X from {x_path}: shape={
                self._X.shape}, dtype={
                self._X.dtype}")

        if self._X.ndim != 2:
            raise ValueError(
                f"X must be 2D array (samples, features), got shape {
                    self._X.shape}")

        if load_y:

            y_path = self.data_dir / self.y_filename
            if not y_path.exists():
                raise FileNotFoundError(f"Target data not found: {y_path}")

            self._y = np.load(y_path)
            self.logger.info(
                f"Loaded y from {y_path}: shape={
                    self._y.shape}, dtype={
                    self._y.dtype}")

            if self._y.ndim == 2 and self._y.shape[1] == 1:
                self._y = self._y.flatten()
            elif self._y.ndim != 1:
                raise ValueError(
                    f"y must be 1D array, got shape {
                        self._y.shape}")

            if self._X.shape[0] != self._y.shape[0]:
                raise ValueError(
                    f"X and y must have same number of samples. "
                    f"Got X: {self._X.shape[0]}, y: {self._y.shape[0]}"
                )

            return self._X, self._y
        else:
            return self._X

    @property
    def x(self) -> np.ndarray:
        """Возвращает загруженные признаки.

        Returns:
            Массив признаков формы (n_samples, n_features).

        Raises:
            RuntimeError: Если данные не были загружены. Необходимо сначала вызвать load().
        """
        if self._X is None:
            raise RuntimeError("Data not loaded. Call load() first.")
        return self._X

    @property
    def y(self) -> np.ndarray:
        """Возвращает загруженные целевые значения.

        Returns:
            Массив целевых значений формы (n_samples,).

        Raises:
            RuntimeError: Если целевые значения не были загружены. 
                Необходимо сначала вызвать load(load_y=True).
        """
        if self._y is None:
            raise RuntimeError(
                "Target data not loaded. Call load(load_y=True) first.")
        return self._y

    @property
    def n_samples(self) -> int:
        """Возвращает количество образцов в загруженных данных.

        Returns:
            Количество образцов (строк) в массиве признаков.

        Raises:
            RuntimeError: Если данные не были загружены.
        """
        return self.x.shape[0]

    @property
    def n_features(self) -> int:
        """Возвращает количество признаков в загруженных данных.

        Returns:
            Количество признаков (столбцов) в массиве признаков.

        Raises:
            RuntimeError: Если данные не были загружены.
        """
        return self.x.shape[1]
