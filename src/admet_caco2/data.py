from dataclasses import dataclass
import numpy as np
import pandas as pd
import datamol as dm
from rdkit import Chem

SMILES_COL = "smiles"
TARGET_COL = "caco2"


@dataclass
class Caco2Dataset:
    df: pd.DataFrame

    def __len__(self):
        return len(self.df)

    @property
    def smiles(self):
        return self.df[SMILES_COL].tolist()

    @property
    def y(self):
        return self.df[TARGET_COL].values


def load_and_clean_data(
    filepath,
    use_datamol=False,
    drop_outliers=False,
    z_thresh=3.0,
):
    df = pd.read_csv(filepath)

    df = _standardize_column_names(df)
    _validate_required_columns(df)

    df = df.dropna(subset=[SMILES_COL, TARGET_COL])

    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL])

    df[SMILES_COL] = (
        df[SMILES_COL]
        .astype(str)
        .str.strip()
        .str.strip('"')
        .str.strip("'")
    )

    df = df[df[SMILES_COL].apply(_is_valid_smiles)].copy()

    if use_datamol:
        df["smiles_std"] = df[SMILES_COL].apply(_clean_smiles_datamol)
        df = df.dropna(subset=["smiles_std"]).copy()
        df = df.drop(columns=[SMILES_COL]).rename(columns={"smiles_std": SMILES_COL})

    df = (
        df.groupby(SMILES_COL, as_index=False)
        .agg({TARGET_COL: "mean"})
    )

    if drop_outliers:
        df = _drop_target_outliers(df, TARGET_COL, z_thresh=z_thresh)

    return Caco2Dataset(df=df)


def explore_dataset(filepath):
    df = pd.read_csv(filepath)

    # print("Shape:", df.shape)
    # print("Columns:", df.columns.tolist())
    # print("\nDtypes:\n", df.dtypes)
    # print("\nHead:\n", df.head())
    # print("\nMissing values per column:\n", df.isnull().sum())

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print("\nNumeric statistics:\n", df[numeric_cols].describe())
    else:
        print("\nNo numeric columns detected.")


def _standardize_column_names(df):
    df = df.copy()

    cols_lower = {col.lower(): col for col in df.columns}
    rename_map = {}

    if "drug" in cols_lower:
        rename_map[cols_lower["drug"]] = SMILES_COL  

    if "y" in cols_lower:
        rename_map[cols_lower["y"]] = TARGET_COL  

    df = df.rename(columns=rename_map)
    if "drug_id" in cols_lower:
        df = df.drop(columns=[cols_lower["drug_id"]], errors="ignore")

    return df


def _validate_required_columns(df):
    missing = [c for c in [SMILES_COL, TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns not found after standardization: {missing}"
        )


def _is_valid_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        return mol is not None
    except Exception:
        return False


def _clean_smiles_datamol(smiles):
    try:
        if pd.isna(smiles):
            return None
        mol = dm.to_mol(str(smiles))
        if mol is None:
            return None
        mol = dm.standardize_mol(mol)
        mol = dm.sanitize_mol(mol)
        return dm.to_smiles(mol)
    except Exception:
        return None


def _drop_target_outliers(df, target_col, z_thresh=3.0):
    vals = df[target_col].values.astype(float)
    mean = vals.mean()
    std = vals.std()
    if std == 0:
        return df
    z = (vals - mean) / std
    mask = np.abs(z) <= z_thresh
    return df.loc[mask].copy()
