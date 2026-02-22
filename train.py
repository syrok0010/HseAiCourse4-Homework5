#!/usr/bin/env python3
"""Модуль для обучения моделей регрессии зарплат.

Этот модуль предоставляет CLI-интерфейс для обучения различных моделей
регрессии на данных HeadHunter с опциональной настройкой гиперпараметров.
"""

import argparse
import sys
from pathlib import Path

from rich.console import Console


import homework5.models
from homework5.config import DEFAULT_MODEL, DEFAULT_SEED, MODELS_DIR, METRICS_DIR
from homework5.core.registry import ModelRegistry
from homework5.data import DataLoader, TrainTestSplitter
from homework5.inference import ModelLoader
from homework5.metrics import save_predictions
from homework5.training import Trainer
from homework5.utils.logging import setup_logger


def create_parser() -> argparse.ArgumentParser:
    """Создает парсер аргументов командной строки для обучения моделей.

    Returns:
        ArgumentParser: Настроенный парсер с опциями обучения.
    """

    registry = ModelRegistry()
    available_models = registry.list_models()

    parser = argparse.ArgumentParser(
        description="Train regression models on Head Hunter salary dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train.py --data-dir ../Homework4
    python train.py --data-dir ../Homework4 --models ridge random_forest
    python train.py --data-dir ../Homework4 --models all --no-tune
    python train.py --data-dir ../Homework4 --train-ratio 0.7 --test-ratio 0.3
        """,
    )

    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory containing x_data.npy and y_data.npy files",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[DEFAULT_MODEL],
        choices=available_models + ["all"],
        help=f"Models to train (default: {DEFAULT_MODEL})",
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Training data ratio (default: 0.8)",
    )

    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Test data ratio (default: 0.2)",
    )

    parser.add_argument(
        "--random-seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducibility (default: {DEFAULT_SEED})",
    )

    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Disable hyperparameter tuning (use default parameters)",
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds for tuning (default: 5)",
    )

    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    return parser


def main() -> None:
    """Главная функция обучения моделей.

    Выполняет следующие этапы:
    1. Парсинг аргументов командной строки
    2. Загрузка данных из указанной директории
    3. Разделение данных на обучающую и тестовую выборки
    4. Обучение выбранных моделей с опциональной настройкой гиперпараметров
    5. Сохранение обученных моделей, метрик и предсказаний

    Raises:
        FileNotFoundError: Если директория с данными не найдена.
        ValueError: Если соотношения train/test некорректны.
        Exception: При других ошибках обучения.
    """
    console = Console()
    parser = create_parser()
    args = parser.parse_args()

    logger = setup_logger("Train", log_level=args.log_level)

    try:
        console.print(
            "\n[bold cyan]═══ Salary Prediction Model Training ═══[/bold cyan]\n")

        data_dir = Path(args.data_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")

        total_ratio = args.train_ratio + args.test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(
                f"train_ratio + test_ratio must equal 1.0, got {total_ratio:.4f}"
            )

        console.print(f"[bold]Loading data from {data_dir}...[/bold]")
        loader = DataLoader(data_dir)
        X, y = loader.load(load_y=True)
        console.print(
            f"[green]✓[/green] Loaded {X.shape[0]} samples with {X.shape[1]} features\n"
        )

        console.print("[bold]Splitting data...[/bold]")
        splitter = TrainTestSplitter(
            train_ratio=args.train_ratio,
            test_ratio=args.test_ratio,
            shuffle=True,
            random_seed=args.random_seed,
        )
        data_split = splitter.split(X, y)
        console.print(
            f"[green]✓[/green] Train: {data_split.x_train.shape[0]} samples, "
            f"Test: {data_split.x_test.shape[0]} samples\n"
        )

        registry = ModelRegistry()
        models_to_train = (
            registry.list_models()if "all" in args.models else args.models
        )

        console.print(
            f"[bold]Models to train:[/bold] {', '.join(models_to_train)}\n")

        model_saver = ModelLoader()

        for i, model_name in enumerate(models_to_train, 1):
            console.print(
                f"\n[bold magenta]{'═' * 70}[/bold magenta]"
            )
            console.print(
                f"[bold magenta]Model {i}/{len(models_to_train)}: {model_name}[/bold magenta]"
            )
            console.print(f"[bold magenta]{'═' * 70}[/bold magenta]\n")

            model_cls = registry.get(model_name)
            model = model_cls(random_seed=args.random_seed)

            trainer = Trainer(
                model=model,
                tune_hyperparams=not args.no_tune,
                cv_folds=args.cv_folds,
                scoring="r2",
                inverse_log_transform_metrics=True,
            )

            metrics = trainer.train(
                data_split.x_train,
                data_split.y_train,
                data_split.x_test,
                data_split.y_test,
            )

            model_path = MODELS_DIR / f"{model_name}.pkl"
            model_saver.save(model, model_path)
            console.print(f"\n[green]✓ Model saved to {model_path}[/green]")

            metrics_path = METRICS_DIR / f"{model_name}_metrics.json"
            metrics["test"].to_json(metrics_path)
            console.print(f"[green]✓ Metrics saved to {metrics_path}[/green]")

            y_pred = model.predict(data_split.x_test)
            save_predictions(y_pred, METRICS_DIR, model_name)
            console.print(
                f"[green]✓ Predictions saved to {METRICS_DIR}/{model_name}_predictions.npy[/green]")

        console.print(
            f"\n[bold green]{'═' * 70}[/bold green]"
        )
        console.print(
            "[bold green]✓ Training completed successfully![/bold green]")
        console.print(f"[bold green]{'═' * 70}[/bold green]\n")

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        console.print(f"[bold red]✗ Error: {e}[/bold red]")
        sys.exit(2)
    except ValueError as e:
        logger.error(f"Invalid value: {e}")
        console.print(f"[bold red]✗ Error: {e}[/bold red]")
        sys.exit(2)
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        console.print(f"[bold red]✗ Unexpected error: {e}[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
