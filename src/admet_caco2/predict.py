import sys
from pathlib import Path
from typing import Optional
import joblib
import typer

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from admet_caco2.data import _clean_smiles_datamol
from admet_caco2.featurize import build_featurizer, featurize_smiles

app = typer.Typer(help="CLI для предсказания Caco-2 (Wang) по SMILES.")


@app.command()
def main(
    smiles: str = typer.Option(
        ...,
        "--smiles",
        "-s",
        help="SMILES",
    ),
    split: str = typer.Option(
        "random",
        "--split",
        "-p",
        help="Модель сплита",
    ),
    model_dir: Path = typer.Option(
        Path("artifacts"),
        "--model-dir",
        "-m",
        help="Директория модели МО",
    ),
):
    split = split.lower()
    if split not in ("random", "lohi"):
        typer.echo("Ошибка параметра split")
        raise typer.Exit(code=1)

    typer.echo(f"Входной SMILES: {smiles}")

    # 1. Очистка / стандартизация SMILES
    smiles_clean: Optional[str] = _clean_smiles_datamol(smiles)
    if smiles_clean is None:
        typer.echo("Ошибка в SMILES.")
        raise typer.Exit(code=1)

    typer.echo(f"Стандартизованный SMILES: {smiles_clean}")

    # 2. Выбор и загрузка модели МО
    if split == "random":
        model_path = model_dir / "best_random_model.joblib"
    else:
        model_path = model_dir / "best_lohi_model.joblib"

    if not model_path.exists():
        typer.echo(f"Ошибка: модель не найдена: {model_path}")
        raise typer.Exit(code=1)

    typer.echo(f"\nЗагружаю модель из: {model_path}")
    model = joblib.load(model_path)

    # 3. Фичерайзинг SMILES
    featurizer = build_featurizer()
    X = featurize_smiles([smiles_clean], featurizer) 

    # 4. Предсказание
    y_pred = model.predict(X)
    value = float(y_pred[0])
    typer.echo(f"Предсказанное значение Caco-2 (Wang): {value:.4f}")


if __name__ == "__main__":
    app()
