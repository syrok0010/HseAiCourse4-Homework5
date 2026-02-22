# Homework 5 — Обучение моделей регрессии зарплат

Обучение и сравнение моделей машинного обучения для предсказания зарплат IT-разработчиков.

## Структура проекта

```
Homework5/
├── homework5/                  # Основной пакет
│   ├── config/                 # Настройки и схемы
│   │   ├── settings.py         # Пути, параметры
│   │   ├── data_config.py      # Конфигурация данных
│   │   ├── training_config.py  # Конфигурация обучения
│   │   └── model_config.py     # Гиперпараметры моделей
│   ├── core/                   # Базовые абстракции
│   │   ├── base_model.py       # ABC для всех моделей
│   │   ├── registry.py         # Singleton-реестр моделей
│   │   └── protocols.py        # Protocol-типы
│   ├── data/                   # Загрузка и разделение данных
│   │   ├── loader.py           # Загрузчик .npy файлов
│   │   └── splitter.py         # Train/test split
│   ├── models/                 # Модели регрессии (SRP)
│   │   ├── linear_regression.py
│   │   ├── ridge.py
│   │   ├── lasso.py
│   │   ├── random_forest.py
│   │   └── gradient_boosting.py
│   ├── metrics/                # Метрики качества
│   │   ├── container.py        # RegressionMetrics dataclass
│   │   ├── mape.py             # calculate_mape()
│   │   ├── transform.py        # inverse_log_transform()
│   │   ├── evaluation.py       # evaluate_predictions()
│   │   └── save.py             # save_predictions()
│   ├── training/               # Обучение
│   │   └── trainer.py          # Trainer с GridSearchCV
│   ├── inference/              # Инференс
│   │   ├── model_loader.py     # Загрузка .pkl
│   │   └── predictor.py        # Предсказания
│   └── utils/
│       └── logging.py          # Логирование
├── docs/                       # Документация
├── resources/                  # Данные и результаты
│   ├── models/                 # Сохранённые .pkl модели
│   └── metrics/                # JSON метрики
├── app.py                      # CLI для инференса
├── train.py                    # Обучение моделей
├── requirements.txt            # Зависимости
└── .gitignore
```

## Использование

### Обучение

```bash
python train.py --data-dir ../Homework4 --models all --no-tune
python train.py --data-dir ../Homework4 --models random_forest ridge --cv-folds 5
```

### Инференс

```bash
python app.py --model random_forest --input data.json
```

## Модели

| Модель | Файл | Описание |
|--------|------|----------|
| LinearRegression | `linear_regression.py` | Линейная регрессия (OLS) |
| Ridge | `ridge.py` | L2-регуляризация |
| Lasso | `lasso.py` | L1-регуляризация |
| RandomForest | `random_forest.py` | Ансамбль деревьев |
| GradientBoosting | `gradient_boosting.py` | Бустинг деревьев |

## Метрики

| Метрика | Описание |
|---------|----------|
| R² | Коэффициент детерминации |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| MAPE | Mean Absolute Percentage Error |

## Зависимости

- numpy
- pandas
- scikit-learn
- rich
- pydantic
