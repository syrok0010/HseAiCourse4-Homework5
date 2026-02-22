from typing import Any, Dict, Optional

import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.model_selection import GridSearchCV

from homework5.core.base_model import BaseModel
from homework5.metrics import RegressionMetrics, evaluate_model
from homework5.utils.logging import setup_logger


class Trainer:
    """Класс для обучения и оценки моделей машинного обучения.

    Обеспечивает обучение моделей с автоматической настройкой гиперпараметров
    через GridSearchCV и оценкой качества на обучающей и тестовой выборках.

    Attributes:
        model: Модель для обучения (наследник BaseModel).
        tune_hyperparams: Флаг включения настройки гиперпараметров.
        cv_folds: Количество фолдов для кросс-валидации.
        scoring: Метрика для оценки качества модели ('r2', 'neg_mean_squared_error' и т.д.).
        n_jobs: Количество параллельных процессов (-1 для использования всех ядер).
        best_params_: Лучшие найденные гиперпараметры (заполняется после обучения).
        best_score_: Лучший score на кросс-валидации (заполняется после обучения).
    """

    def __init__(
        self,
        model: BaseModel,
        tune_hyperparams: bool = True,
        cv_folds: int = 5,
        scoring: str = "r2",
        n_jobs: int = -1,
        inverse_log_transform_metrics: bool = False,
    ):
        """Инициализирует тренер моделей.

        Args:
            model: Модель для обучения (экземпляр BaseModel).
            tune_hyperparams: Включить настройку гиперпараметров через GridSearchCV (по умолчанию True).
            cv_folds: Количество фолдов для кросс-валидации (по умолчанию 5).
            scoring: Метрика для оценки ('r2', 'neg_mean_squared_error' и т.д., по умолчанию 'r2').
            n_jobs: Количество параллельных процессов (по умолчанию -1 - все ядра).
            inverse_log_transform_metrics: Если True, дополнительно вычисляет метрики в исходном пространстве 
                после обратного log-преобразования (для целевой переменной, прошедшей np.log1p).
        """
        self.model = model
        self.tune_hyperparams = tune_hyperparams
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.inverse_log_transform_metrics = inverse_log_transform_metrics
        self.console = Console()
        self.logger = setup_logger("Trainer")
        self.best_params_: Optional[Dict[str, Any]] = None
        self.best_score_: Optional[float] = None

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
    ) -> Dict[str, RegressionMetrics]:
        """Обучает модель и оценивает её качество.

        Args:
            X_train: Матрица признаков обучающей выборки формы (n_samples, n_features).
            y_train: Вектор целевых значений обучающей выборки формы (n_samples,).
            X_test: Матрица признаков тестовой выборки (опционально).
            y_test: Вектор целевых значений тестовой выборки (опционально).

        Returns:
            Словарь с метриками качества. Ключ 'train' всегда присутствует,
            ключ 'test' добавляется если переданы X_test и y_test.

        Note:
            Если tune_hyperparams=True, выполняется поиск гиперпараметров через GridSearchCV.
            Результаты сохраняются в self.best_params_ и self.best_score_.
        """
        self.console.print(
            f"\n[bold cyan]Training {
                self.model.__class__.__name__}...[/bold cyan]")

        if self.tune_hyperparams:
            self._train_with_tuning(X_train, y_train)
        else:
            self._train_without_tuning(X_train, y_train)

        self.console.print("\n[bold]Evaluating on training set...[/bold]")
        train_metrics = evaluate_model(self.model, X_train, y_train, 
                                      inverse_log_transform_metrics=self.inverse_log_transform_metrics)
        self._display_metrics(train_metrics, "Training Set")

        metrics_dict = {"train": train_metrics}

        if X_test is not None and y_test is not None:
            self.console.print("\n[bold]Evaluating on test set...[/bold]")
            test_metrics = evaluate_model(self.model, X_test, y_test,
                                         inverse_log_transform_metrics=self.inverse_log_transform_metrics)
            self._display_metrics(test_metrics, "Test Set")
            metrics_dict["test"] = test_metrics

        return metrics_dict

    def _train_with_tuning(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray) -> None:
        """Обучает модель с настройкой гиперпараметров через GridSearchCV.

        Args:
            X_train: Матрица признаков обучающей выборки.
            y_train: Вектор целевых значений обучающей выборки.

        Note:
            Сохраняет лучшую модель в self.model.model и параметры в self.best_params_.
        """
        self.console.print(
            f"[yellow]Performing hyperparameter tuning with {
                self.cv_folds}-fold CV...[/yellow]")

        param_grid = self.model.get_hyperparameter_grid()
        self.logger.info(f"Hyperparameter grid: {param_grid}")

        base_estimator = self.model._build_model()

        grid_search = GridSearchCV(
            estimator=base_estimator,
            param_grid=param_grid,
            cv=self.cv_folds,
            scoring=self.scoring,
            n_jobs=self.n_jobs,
            verbose=0,
            return_train_score=True,
        )

        grid_search.fit(X_train, y_train)

        self.model.model = grid_search.best_estimator_
        self.model._is_fitted = True
        self.best_params_ = grid_search.best_params_
        self.best_score_ = grid_search.best_score_

        self.console.print(
            f"[green]Best CV Score ({
                self.scoring}): {
                self.best_score_:.4f}[/green]")
        self._display_best_params()

    def _train_without_tuning(
            self,
            X_train: np.ndarray,
            y_train: np.ndarray) -> None:
        """Обучает модель с параметрами по умолчанию без настройки гиперпараметров.

        Args:
            X_train: Матрица признаков обучающей выборки.
            y_train: Вектор целевых значений обучающей выборки.
        """
        self.console.print(
            "[yellow]Training with default hyperparameters...[/yellow]")
        self.model.fit(X_train, y_train)
        self.console.print("[green]Training complete![/green]")

    def _display_best_params(self) -> None:
        """Отображает таблицу с лучшими найденными гиперпараметрами.

        Выводит таблицу в консоль через библиотеку rich, если гиперпараметры были найдены.
        """
        if self.best_params_ is None:
            return

        table = Table(title="Best Hyperparameters", show_header=True)
        table.add_column("Parameter", style="cyan")
        table.add_column("Value", style="magenta")

        for param, value in self.best_params_.items():
            table.add_row(param, str(value))

        self.console.print(table)

    def _display_metrics(
            self,
            metrics: RegressionMetrics,
            dataset_name: str) -> None:
        """Отображает таблицу с метриками качества модели.

        Args:
            metrics: Объект с метриками регрессии (R², MSE, RMSE, MAE, опционально RUB-метрики).
            dataset_name: Название набора данных для заголовка таблицы.
        """
        table = Table(title=f"{dataset_name} Metrics", show_header=True)
        table.add_column("Metric", style="cyan", justify="left")
        table.add_column("Value", style="magenta", justify="right")

        table.add_row(
            "R² (Coefficient of Determination)", f"{
                metrics.r2:.4f}")
        table.add_row("MSE (Mean Squared Error, log-space)", f"{metrics.mse:.4f}")
        table.add_row(
            "RMSE (Root Mean Squared Error, log-space)", f"{
                metrics.rmse:.4f}")
        table.add_row("MAE (Mean Absolute Error, log-space)", f"{metrics.mae:.4f}")

        if metrics.mse_rub is not None:
            table.add_row("", "")
            table.add_row(
                "[green]MSE (Mean Squared Error, RUB)[/green]", 
                f"[green]{metrics.mse_rub:,.0f}[/green]")
            table.add_row(
                "[green]RMSE (Root Mean Squared Error, RUB)[/green]", 
                f"[green]{metrics.rmse_rub:,.0f}[/green]")
            table.add_row(
                "[green]MAE (Mean Absolute Error, RUB)[/green]", 
                f"[green]{metrics.mae_rub:,.0f}[/green]")
            table.add_row(
                "[yellow]MAPE (Mean Absolute Percentage Error)[/yellow]", 
                f"[yellow]{metrics.mape:.2f}%[/yellow]")

        self.console.print(table)
