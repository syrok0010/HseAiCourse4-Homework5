import pickle
from pathlib import Path
from typing import Union

from homework5.core.base_model import BaseModel
from homework5.utils.logging import setup_logger


class ModelLoader:
    """Класс для сохранения и загрузки обученных моделей.

    Использует библиотеку pickle для сериализации моделей в файлы
    и загрузки их обратно.

    Attributes:
        logger: Логгер для вывода информационных сообщений.
    """

    def __init__(self):
        """Инициализирует загрузчик моделей.

        Создаёт логгер для отслеживания операций сохранения и загрузки.
        """
        self.logger = setup_logger("ModelLoader")

    def save(self, model: BaseModel, path: Union[str, Path]) -> None:
        """Сохраняет обученную модель в файл.

        Args:
            model: Обученная модель (экземпляр BaseModel).
            path: Путь к файлу для сохранения.

        Raises:
            RuntimeError: Если модель не обучена (не вызван метод fit).
            Exception: При ошибках записи в файл.

        Note:
            Родительские директории создаются автоматически, если их не существует.
        """
        if not model.is_fitted:
            raise RuntimeError("Cannot save unfitted model. Call fit() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(path, "wb")as f:
                pickle.dump(model, f)
            self.logger.info(f"Model saved to {path}")
        except Exception as e:
            self.logger.error(f"Failed to save model: {e}")
            raise

    def load(self, path: Union[str, Path]) -> BaseModel:
        """Загружает модель из файла.

        Args:
            path: Путь к файлу с моделью.

        Returns:
            Загруженная модель (экземпляр BaseModel).

        Raises:
            FileNotFoundError: Если файл не найден.
            RuntimeError: При ошибках десериализации модели.
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        try:
            with open(path, "rb")as f:
                model: BaseModel = pickle.load(f)
            self.logger.info(f"Model loaded from {path}")
            return model
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise RuntimeError(f"Failed to load model from {path}: {e}")

    def find_latest_model(self, models_dir: Union[str, Path]) -> Path:
        """Находит последний сохранённый файл модели в директории.

        Args:
            models_dir: Путь к директории с моделями.

        Returns:
            Путь к файлу модели с самой поздней датой модификации.

        Raises:
            FileNotFoundError: Если директория не существует или в ней нет .pkl файлов.
        """
        models_dir = Path(models_dir)

        if not models_dir.exists():
            raise FileNotFoundError(
                f"Models directory not found: {models_dir}")

        model_files = list(models_dir.glob("*.pkl"))

        if not model_files:
            raise FileNotFoundError(
                f"No model files (*.pkl) found in {models_dir}")

        latest = max(model_files, key=lambda p: p.stat().st_mtime)
        self.logger.info(f"Found latest model: {latest.name}")
        return latest
