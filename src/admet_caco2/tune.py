import numpy as np
import optuna
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge, ElasticNetCV


def _cv_rmse(model, X, y, n_splits=5):
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    rmses = []

    for train_idx, val_idx in kf.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        model.fit(X_tr, y_tr)
        pred = model.predict(X_val)
        mse = mean_squared_error(y_val, pred) 
        rmse = float(np.sqrt(mse))
        rmses.append(rmse)

    return float(np.mean(rmses))



# 1. RandomForestRegressor
def _objective_rf(trial, X, y):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
        "max_depth": trial.suggest_int("max_depth", 4, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        ),
    }

    model = RandomForestRegressor(
        n_jobs=-1,
        random_state=42,
        **params,
    )

    return _cv_rmse(model, X, y, n_splits=5)


def tune_rf(
    X,
    y,
    n_trials=40,
):
    study = optuna.create_study(direction="minimize", study_name="rf_tuning")
    study.optimize(lambda t: _objective_rf(t, X, y), n_trials=n_trials)

    print("RF best params:", study.best_params)
    print("RF best RMSE:", study.best_value)
    return study.best_params, study.best_value


# 2. GradientBoostingRegressor
def _objective_gbr(trial, X, y):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.2, log=True
        ),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical(
            "max_features", ["sqrt", "log2", None]
        ),
    }

    model = GradientBoostingRegressor(
        random_state=42,
        **params,
    )

    return _cv_rmse(model, X, y, n_splits=5)


def tune_gbr(
    X,
    y,
    n_trials=40,
):
    study = optuna.create_study(direction="minimize", study_name="gbr_tuning")
    study.optimize(lambda t: _objective_gbr(t, X, y), n_trials=n_trials)

    print("GBR best params:", study.best_params)
    print("GBR best RMSE:", study.best_value)
    return study.best_params, study.best_value


# 3. BayesianRidge
def _objective_bayesian(trial, X, y):
    alpha_1 = trial.suggest_float("alpha_1", 1e-8, 1e-3, log=True)
    alpha_2 = trial.suggest_float("alpha_2", 1e-8, 1e-3, log=True)
    lambda_1 = trial.suggest_float("lambda_1", 1e-8, 1e-3, log=True)
    lambda_2 = trial.suggest_float("lambda_2", 1e-8, 1e-3, log=True)

    model = BayesianRidge(
        alpha_1=alpha_1,
        alpha_2=alpha_2,
        lambda_1=lambda_1,
        lambda_2=lambda_2,
    )

    return _cv_rmse(model, X, y, n_splits=5)


def tune_bayesian(
    X,
    y,
    n_trials=30,
):
    study = optuna.create_study(
        direction="minimize", study_name="bayesian_tuning"
    )
    study.optimize(lambda t: _objective_bayesian(t, X, y), n_trials=n_trials)

    print("BayesianRidge best params:", study.best_params)
    print("BayesianRidge best RMSE:", study.best_value)
    return study.best_params, study.best_value


# 4. ElasticNetCV
def _objective_elasticnet(
    trial, X, y
):
    l1_ratio = trial.suggest_float("l1_ratio", 0.0, 1.0)
    n_alphas = trial.suggest_int("n_alphas", 50, 300)
    cv_inner = trial.suggest_int("cv", 3, 8)

    model = ElasticNetCV(
        l1_ratio=[l1_ratio],
        n_alphas=n_alphas,
        cv=cv_inner,
        max_iter=5000,
        n_jobs=-1,
        random_state=42,
    )

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    model.fit(X_tr, y_tr)
    pred = model.predict(X_val)
    mse = mean_squared_error(y_val, pred)
    rmse = float(np.sqrt(mse))


    return float(rmse)


def tune_elasticnet(
    X,
    y,
    n_trials=40,
):
    study = optuna.create_study(
        direction="minimize", study_name="elasticnet_tuning"
    )
    study.optimize(lambda t: _objective_elasticnet(t, X, y), n_trials=n_trials)

    print("ElasticNetCV best params:", study.best_params)
    print("ElasticNetCV best RMSE:", study.best_value)
    return study.best_params, study.best_value
