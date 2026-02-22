"""Модуль реестра моделей машинного обучения.

Реализует паттерн Registry для централизованного управления доступными моделями.
"""

from typing import Callable, Dict, Optional, Type


class ModelRegistry:
    """Реестр для регистрации и получения классов моделей.

    Реализует паттерн Singleton для обеспечения единственного экземпляра реестра
    во всём приложении. Позволяет регистрировать модели по имени и получать их классы.

    Attributes:
        _instance: Единственный экземпляр реестра (Singleton).
        _models: Словарь зарегистрированных моделей {имя: класс}.

    Examples:
        >>> registry = ModelRegistry()
        >>> registry.register("my_model", MyModelClass)
        >>> model_cls = registry.get("my_model")
        >>> model = model_cls()
    """

    _instance: Optional["ModelRegistry"] = None
    _models: Dict[str, Type] = {}

    def __new__(cls) -> "ModelRegistry":
        """Создаёт или возвращает существующий экземпляр реестра (Singleton).

        Returns:
            Единственный экземпляр ModelRegistry.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def register(self, name: str, model_cls: Type) -> None:
        """Регистрирует класс модели в реестре под указанным именем.

        Args:
            name: Уникальное имя для регистрации модели.
            model_cls: Класс модели для регистрации.

        Raises:
            ValueError: Если модель с таким именем уже зарегистрирована.
        """
        if name in self._models:
            raise ValueError(
                f"Model '{name}' is already registered. "
                f"Existing: {self._models[name]}, New: {model_cls}"
            )
        self._models[name] = model_cls

    def get(self, name: str) -> Type:
        """Получает класс модели по имени из реестра.

        Args:
            name: Имя зарегистрированной модели.

        Returns:
            Класс модели.

        Raises:
            ValueError: Если модель с указанным именем не найдена в реестре.
        """
        if name not in self._models:
            available = list(self._models.keys())
            raise ValueError(f"Model '{name}' not found in registry. Available models: {available}")
        return self._models[name]

    def list_models(self) -> list[str]:
        """Возвращает список имён всех зарегистрированных моделей.

        Returns:
            Отсортированный список имён моделей.
        """
        return sorted(self._models.keys())

    def is_registered(self, name: str) -> bool:
        """Проверяет, зарегистрирована ли модель с указанным именем.

        Args:
            name: Имя модели для проверки.

        Returns:
            True, если модель зарегистрирована, иначе False.
        """
        return name in self._models


def register_model(name: str) -> Callable:
    """Декоратор для регистрации класса модели в реестре.

    Args:
        name: Имя, под которым модель будет зарегистрирована.

    Returns:
        Функция-декоратор, регистрирующая класс в реестре.
    """

    def decorator(cls: Type) -> Type:
        ModelRegistry().register(name, cls)
        return cls

    return decorator
