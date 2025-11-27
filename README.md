**Разработка мини-модуля для предсказания ADMET-свойства Caco-2 (Wang)**

Данный модуль реализует ML-пайплайн для предсказания ADMET-свойства Caco-2 по датасету Wang.


*Модуль включает*:
* обработку химических данных;
* генерацию молекулярных признаков;
* два типа разбиения данных (Random, Lo-Hi);
* обучение моделей различных семейств;
* выбор лучшей модели для каждого сплита;
* CLI-предсказания по SMILES.


*Архитектура проекта*:

```
project/
│
├── README.md
├── pyproject.toml
├── artifacts/
│   ├── best_random_model.joblib
    └── best_lohi_model.joblib
├── data/
│   └── caco2_wang.csv
│
└── src/
    └── admet_caco2/
        ├── data.py
        ├── featurize.py
        ├── split.py
        ├── models.py
        ├── train.py
        ├── predict.py
        └── tune.py
```

**1. Data processing (data.py)**:

* загрузку данных Wang Caco-2;
* стандартизацию колонок (smiles, y);
* очистку SMILES через datamol:
* стандартизацию SMILES,
* удаление дубликатов;
* удаление выбросов (>3σ);
* приведение целевой переменной к float.

Итоговый размер: 906 молекул.

**2. Featurization (featurize.py)**:

Используются четыре фингерпринта из molfeat:

* ECFP	        512	    
* MACCS	        166	    
* Avalon	    512	    
* Topological	1024

Выходная матрица признаков: (906, 2215).

**3. Data Split (split.py)**: 

*3.1 Random split*

* train 72%
* val 8%
* test 20%

*3.2 Lo-Hi split:*

* формирует chemical-space-aware разбиение,
* тест состоит из структурно новых молекул,
* улучшенная оценка обобщающей способности модели.

**4. Модели МО (models.py)**: 

Выбраны четыре модели из разных семейств (с использованием lazypredict):

| Модель                     | Семейство              | Причина     выбора             |
|----------------------------|------------------|---------------------------|
| GradientBoostingRegressor  | Boosting         | лучший для Random split  |
| BayesianRidge              | Bayesian Linear  | лучший для Lo-Hi split   |
| RandomForestRegressor      | Tree ensemble    | baseline                 |
| ElasticNetCV               | Linear Sparse    | стабильно работает в обоих сценарииях |

Гиперпараметры были подобраны отдельно через Optuna (в tune.py) и уже зафиксированы в коде models.py.

**5. Обучение моделей (train.py)**:

Запуск выполняется командой:
```
uv run src/admet_caco2/train.py
```

Пайплайн:
* загрузка и подготовка данных;
* генерация признаков;
* выполнение двух сплитов (random и lohi);
* обучение 4 моделей на каждом сплите;
* выбор лучшей модели;
* сохранение итогов в папку artifacts/

Результаты обучения:

| Сплит   | Лучшая модель    | Test RMSE | Test MAE | R²      |
|---------|-------------------|-----------|----------|---------|
| Random  | GBR              | 0.3718    | 0.2899   | 0.7798  |
| Lo-Hi   | BayesianRidge     | 0.6262    | 0.5436   | 0.7189  |


Выводы:
* Random split даёт более оптимистичную оценку моделям.
* Lo-Hi split показывает более низкую оценку.
BayesianRidge линейная модель обобщает лучше всех.

**6. Предсказание (predict.py)**:

Использует сохранённые в train.py лучшие модели. При этом модель на Random split используется по умолчанию по команде:
```
uv run src/admet_caco2/predict.py -s "CCO"
```

А модель с LOHI-split с дополнительным флагом:
```
uv run src/admet_caco2/predict.py -s "CCO" --split lohi
```
