#!/usr/bin/env python3
"""Модуль для выполнения инференса моделей регрессии зарплат.

Этот модуль предоставляет CLI-интерфейс для загрузки обученных моделей
и генерации предсказаний зарплат на основе входных данных.
"""

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console

from homework5.config import MODELS_DIR
from homework5.data import DataLoader
from homework5.inference import Predictor
from homework5.utils.logging import setup_logger


def create_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки для приложения инференса.

    Returns:
        ArgumentParser: Настроенный парсер аргументов с опциями для инференса.
    """
    parser = argparse.ArgumentParser(
        description="Generate salary predictions using trained models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python app.py ../Homework4/x_data.npy
    python app.py ../Homework4/x_data.npy --model ridge
    python app.py ../Homework4/x_data.npy --format json
    python app.py ../Homework4/x_data.npy --output predictions.txt
        """,
    )

    parser.add_argument(
        "x_data_path",
        type=str,
        help="Path to x_data.npy file containing features",
    )

    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use (default: latest trained model)",
    )

    parser.add_argument(
        "--models-dir",
        type=str,
        default=str(MODELS_DIR),
        help=f"Directory containing trained models (default: {MODELS_DIR})",
    )

    parser.add_argument(
        "--format",
        type=str,
        choices=["list", "json"],
        default="list",
        help="Output format (default: list)",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output file path (default: print to stdout)",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    return parser


def format_predictions_list(predictions: list[float]) -> str:
    """Форматирует предсказания в виде списка (каждое значение на новой строке).

    Args:
        predictions: Список предсказанных значений зарплат.

    Returns:
        Строка с форматированными предсказаниями, по одному на строку.
    """
    return "\n".join(f"{pred:.2f}"for pred in predictions)


def format_predictions_json(
    predictions: list[float], model_name: str
) -> str:
    """Форматирует предсказания в JSON формат.

    Args:
        predictions: Список предсказанных значений зарплат.
        model_name: Название модели, использованной для предсказаний.

    Returns:
        JSON-строка с метаданными и предсказаниями.
    """
    data = {
        "model": model_name,
        "count": len(predictions),
        "predictions": [round(pred, 2)for pred in predictions],
    }
    return json.dumps(data, indent=2)


def main() -> None:
    """Главная функция приложения инференса.

    Выполняет следующие шаги:
    1. Парсинг аргументов командной строки
    2. Загрузка входных данных (x_data.npy)
    3. Загрузка обученной модели
    4. Генерация предсказаний
    5. Вывод результатов в консоль или файл

    Raises:
        FileNotFoundError: Если файлы данных или модели не найдены.
        Exception: При других ошибках выполнения.
    """
    console = Console()
    parser = create_parser()
    args = parser.parse_args()

    logger = setup_logger("App", log_level=args.log_level)

    try:
        console.print("\n[bold cyan]═══ Salary Prediction ═══[/bold cyan]\n")

        x_data_path = Path(args.x_data_path)
        if not x_data_path.exists():
            raise FileNotFoundError(f"Input file not found: {x_data_path}")

        console.print(f"[bold]Loading data from {x_data_path}...[/bold]")
        data_dir = x_data_path.parent
        x_filename = x_data_path.name

        loader = DataLoader(data_dir, x_filename=x_filename)
        X = loader.load(load_y=False)
        console.print(
            f"[green]✓[/green] Loaded {X.shape[0]} samples with {X.shape[1]} features\n"
        )

        console.print("[bold]Loading model...[/bold]")
        predictor = Predictor()

        models_dir = Path(args.models_dir)
        if args.model:

            model_path = models_dir / f"{args.model}.pkl"
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")
            predictor.load_model(model_path)
            model_name = args.model
        else:

            predictor.load_model_from_dir(models_dir)
            model_name = predictor.model_path.stem if predictor.model_path else "unknown"

        console.print(f"[green]✓[/green] Model loaded: {model_name}\n")

        console.print("[bold]Generating predictions...[/bold]")
        predictions = predictor.predict_and_format(X)
        console.print(
            f"[green]✓[/green] Generated {len(predictions)} predictions\n")

        if args.format == "json":
            output = format_predictions_json(predictions, model_name)
        else:
            output = format_predictions_list(predictions)

        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8")as f:
                f.write(output)
            console.print(
                f"[green]✓ Predictions saved to {output_path}[/green]\n")
        else:
            console.print("[bold]Predictions:[/bold]")
            print(output)

        console.print(
            "\n[bold green]✓ Prediction completed successfully![/bold green]\n")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        console.print(f"[bold red]✗ Error: {e}[/bold red]")
        sys.exit(2)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        console.print(f"[bold red]✗ Unexpected error: {e}[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
