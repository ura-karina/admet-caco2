from dataclasses import dataclass
import numpy as np

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, ElasticNetCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def get_model(
    name,
    random_state=42,
    extra_params=None,
):
    name = name.lower()

    if name == "rf":
        params = dict(
            n_estimators=734,
            max_depth=21,
            min_samples_split=3,
            min_samples_leaf=2,
            max_features=None,
            n_jobs=-1,
            random_state=random_state,
        )

    elif name == "gbr":
        params = dict(
            n_estimators=1034,
            learning_rate=0.017933319707949553,
            max_depth=5,
            subsample=0.7729830199732638,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            random_state=random_state,
        )

    elif name == "bayesian":
        params = dict(
            alpha_1=7.792784493564651e-07,
            alpha_2=9.569878809687159e-04,
            lambda_1=6.446633595237549e-07,
            lambda_2=2.689248998083683e-07,
        )

    elif name == "elasticnet":
        params = dict(
            l1_ratio=0.06230376430722539,
            n_alphas=157,
            cv=4,
            max_iter=5000,
            n_jobs=-1,
            random_state=random_state,
        )

    else:
        raise ValueError(f"Неизвестное имя модели")

    if extra_params:
        params.update(extra_params)

    if name == "rf":
        return RandomForestRegressor(**params)
    if name == "gbr":
        return GradientBoostingRegressor(**params)
    if name == "bayesian":
        return BayesianRidge(**params)
    if name == "elasticnet":
        return ElasticNetCV(**params)

    raise ValueError(f"Неизвестное имя модели: {name}")


def evaluate_regression(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {"mae": mae, "rmse": rmse, "r2": r2}


def train_and_evaluate(
    model,
    X_train,
    y_train,
    X_val=None,
    y_val=None,
    X_test=None,
    y_test=None,
):
    metrics = {}

    model.fit(X_train, y_train)

    if X_val is not None and y_val is not None:
        y_val_pred = model.predict(X_val)
        metrics["val"] = evaluate_regression(y_val, y_val_pred)

    if X_test is not None and y_test is not None:
        y_test_pred = model.predict(X_test)
        metrics["test"] = evaluate_regression(y_test, y_test_pred)

    return metrics
