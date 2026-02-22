from pathlib import Path
from typing import Union
import numpy as np


def save_predictions(
    y_pred: np.ndarray, save_path: Union[str, Path], model_name: str
) -> None:
    """Сохраняет предсказания модели в numpy файл.

    Args:
        y_pred: Массив предсказаний формы (n_samples,).
        save_path: Путь к директории для сохранения.
        model_name: Имя модели (используется в имени файла).
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    filename = f"{model_name}_predictions.npy"
    np.save(save_path / filename, y_pred)
