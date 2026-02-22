# Документация Homework 5

## Архитектура

Модульная архитектура с разделением на слои по принципу SRP (Single Responsibility Principle):

```
homework5/
├── config/          # Конфигурация (Pydantic-схемы)
├── core/            # Базовые абстракции
├── data/            # Загрузка и разделение данных
├── models/          # Модели регрессии (5 файлов)
├── metrics/         # Метрики качества (5 файлов)
├── training/        # Обучение с GridSearchCV
├── inference/       # Инференс
└── utils/           # Утилиты
```

## Слои

### config/
- `settings.py` — пути к директориям, константы
- `data_config.py` — DataConfig (Pydantic)
- `training_config.py` — TrainingConfig (Pydantic)
- `model_config.py` — ModelConfig (Pydantic)

### core/
- `base_model.py` — абстрактный класс BaseModel (fit, predict, score)
- `registry.py` — ModelRegistry (Singleton) + @register_model decorator
- `protocols.py` — RegressorProtocol, SerializerProtocol

### data/
- `loader.py` — DataLoader: загрузка .npy файлов
- `splitter.py` — DataSplit (dataclass) + TrainTestSplitter

### models/
Каждая модель в отдельном файле (SRP):
- `linear_regression.py` — LinearRegressionModel
- `ridge.py` — RidgeRegressionModel (L2)
- `lasso.py` — LassoRegressionModel (L1)
- `random_forest.py` — RandomForestModel
- `gradient_boosting.py` — GradientBoostingModel

### metrics/
Разбито по функциям (SRP):
- `container.py` — RegressionMetrics (dataclass)
- `mape.py` — calculate_mape()
- `transform.py` — inverse_log_transform()
- `evaluation.py` — evaluate_predictions(), evaluate_model()
- `save.py` — save_predictions()

### training/
- `trainer.py` — Trainer с GridSearchCV

### inference/
- `model_loader.py` — ModelLoader (save/load .pkl)
- `predictor.py` — Predictor

## Модели

| Модель | Тип | Гиперпараметры |
|--------|-----|----------------|
| LinearRegression | Линейная | — |
| Ridge | Линейная + L2 | alpha |
| Lasso | Линейная + L1 | alpha |
| RandomForest | Ансамбль | n_estimators, max_depth, max_features |
| GradientBoosting | Бустинг | n_estimators, learning_rate, max_depth |

## Метрики

| Метрика | Файл | Формула |
|---------|------|---------|
| R² | evaluation.py | 1 - SS_res/SS_tot |
| MSE | evaluation.py | mean((y_true - y_pred)²) |
| RMSE | evaluation.py | sqrt(MSE) |
| MAE | evaluation.py | mean(|y_true - y_pred|) |
| MAPE | mape.py | mean(|y_true - y_pred| / y_true) * 100 |

## CLI

### train.py

```bash
python train.py --data-dir <path> [options]

Options:
  --models <names>      Модели: ridge, lasso, linear, random_forest, gradient_boosting, all
  --train-ratio <float> Доля обучающей выборки (default: 0.8)
  --test-ratio <float>  Доля тестовой выборки (default: 0.2)
  --no-tune            Без настройки гиперпараметров
  --cv-folds <int>     Фолдов для кросс-валидации (default: 5)
  --random-seed <int>  Seed для воспроизводимости (default: 42)
```

### app.py

```bash
python app.py --model <name> --input <file.json>
```

## Зависимости

| Пакет | Назначение |
|-------|------------|
| numpy | Массивы данных |
| pandas | DataFrame |
| scikit-learn | Модели, метрики, GridSearchCV |
| pydantic | Валидация конфигурации |
| rich | CLI-форматирование |

## Зависимости между ДЗ

- **Homework 4** → x_data.npy, y_data.npy (признаки и целевая переменная)
- **Homework 5** → загрузка данных из HW4, обучение моделей регрессии
- **Homework 6** → классификация уровня (junior/middle/senior)
