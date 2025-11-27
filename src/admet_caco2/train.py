import sys
from pathlib import Path
import json
import joblib
import numpy as np
import typer

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from admet_caco2.data import load_and_clean_data
from admet_caco2.featurize import build_featurizer, featurize_smiles
from admet_caco2.split import random_split, lohi_split
from admet_caco2.models import get_model, train_and_evaluate

app = typer.Typer(help="Обучение моделей")


@app.command()
def main(
    dataset: Path = typer.Option(
        Path("data/caco2_wang.csv"),
        "--dataset",
        "-d",
        help="Путь к датасету",
    ),
    output_dir: Path = typer.Option(
        Path("artifacts"),
        "--output-dir",
        "-o",
        help="Куда сохранять лучшие модели",
    ),
):
    df = load_and_clean_data(str(dataset))
    print("Молекул после очистки:", len(df))

    featurizer = build_featurizer()
    X = featurize_smiles(df.smiles, featurizer)
    y = df.y
    print("Размер:", X.shape)

    models = ["rf", "gbr", "bayesian", "elasticnet"]
    results = {"random": {}, "lohi": {}}


    print("\nДля RANDOM Split:")
    splits_random = random_split(
        X, y, df.smiles,
        test_size=0.2,
        val_size=0.15,
    )

    X_train_r = splits_random["train"]["X"]
    y_train_r = splits_random["train"]["y"]
    X_val_r = splits_random["val"]["X"]
    y_val_r = splits_random["val"]["y"]
    X_test_r = splits_random["test"]["X"]
    y_test_r = splits_random["test"]["y"]

    print("train:", X_train_r.shape, "val:", X_val_r.shape, "test:", X_test_r.shape)

    for name in models:
        print(f"\n Модель: {name}")
        model = get_model(name)

        metrics = train_and_evaluate(
            model,
            X_train_r, y_train_r,
            X_val=X_val_r, y_val=y_val_r,
            X_test=X_test_r, y_test=y_test_r,
        )
        print(metrics)
        results["random"][name] = {"metrics": metrics, "model": model}


    print("\nДля LO-HI Split")
    splits_lohi = lohi_split(df.smiles, X, y)

    X_train_l = splits_lohi["train"]["X"]
    y_train_l = splits_lohi["train"]["y"]
    X_val_l = splits_lohi["val"]["X"]
    y_val_l = splits_lohi["val"]["y"]
    X_test_l = splits_lohi["test"]["X"]
    y_test_l = splits_lohi["test"]["y"]

    print("train:", X_train_l.shape, "val:", X_val_l.shape, "test:", X_test_l.shape)

    for name in models:
        print(f"\nMODEL (LO-HI): {name}")
        model = get_model(name)

        metrics = train_and_evaluate(
            model,
            X_train_l, y_train_l,
            X_val=X_val_l, y_val=y_val_l,
            X_test=X_test_l, y_test=y_test_l,
        )
        print(metrics)
        results["lohi"][name] = {"metrics": metrics, "model": model}
    output_dir.mkdir(exist_ok=True, parents=True)

    best_random = min(
        results["random"].items(),
        key=lambda x: x[1]["metrics"]["test"]["rmse"],
    )
    best_random_name, best_random_data = best_random
    best_random_model = best_random_data["model"]
    best_random_metrics = best_random_data["metrics"]

    print(f"Лучшая модель на Random Split: {best_random_name.upper()}")
    print(best_random_metrics)

    joblib.dump(best_random_model, output_dir / "best_random_model.joblib")
    with open(output_dir / "best_random_model.json", "w") as f:
        json.dump(best_random_metrics, f, indent=2)

    best_lohi = min(
        results["lohi"].items(),
        key=lambda x: x[1]["metrics"]["test"]["rmse"],
    )
    best_lohi_name, best_lohi_data = best_lohi
    best_lohi_model = best_lohi_data["model"]
    best_lohi_metrics = best_lohi_data["metrics"]

    print(f"\nЛучшая модель на LOHI Split: {best_lohi_name.upper()}")
    print(best_lohi_metrics)

    joblib.dump(best_lohi_model, output_dir / "best_lohi_model.joblib")
    with open(output_dir / "best_lohi_model.json", "w") as f:
        json.dump(best_lohi_metrics, f, indent=2)

    print("\nМодели сохранены в:", output_dir)


if __name__ == "__main__":
    app()
