import logging

from rich.logging import RichHandler


def setup_logger(logger_name: str, log_level: str = "INFO") -> logging.Logger:
    """Создаёт и настраивает логгер с форматированием через rich.

    Args:
        logger_name: Имя логгера (используется для идентификации источника сообщений).
        log_level: Уровень логирования ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL', 
            по умолчанию 'INFO').

    Returns:
        Настроенный объект Logger с RichHandler для красивого вывода в консоль.

    Note:
        Если логгер с таким именем уже существует и настроен, возвращается существующий.
        Логгер настраивается с трассировкой ошибок, временными метками и без отображения пути к файлу.
    """
    logger = logging.getLogger(logger_name)

    if logger.handlers:
        return logger

    level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(level)

    handler = RichHandler(
        rich_tracebacks=True,
        show_time=True,
        show_level=True,
        show_path=False,
        markup=True,
    )

    formatter = logging.Formatter(
        "%(message)s",
        datefmt="[%Y-%m-%d %H:%M:%S]",
    )

    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False

    return logger


default_logger = setup_logger("homework5")
