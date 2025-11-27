import numpy as np
from molfeat.trans.fp import FPVecTransformer
from molfeat.trans.concat import FeatConcat


def build_featurizer():
    fp_ecfp = FPVecTransformer("ecfp", length=512, dtype=np.float32)
    fp_maccs = FPVecTransformer("maccs", dtype=np.float32)
    fp_avalon = FPVecTransformer("avalon", length=512, dtype=np.float32)
    fp_topological = FPVecTransformer("topological", length=1024, dtype=np.float32)

    featurizer = FeatConcat(
        [
            fp_ecfp,
            fp_maccs,
            fp_avalon,
            fp_topological,
        ],
        dtype=np.float32,
    )

    return featurizer


def featurize_smiles(smiles, featurizer):
    X = featurizer(smiles)
    X = np.asarray(X, dtype=np.float32)
    return X
