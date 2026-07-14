import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from config import DATASET_DIR, BASE_DIR
from models.fusion1 import Fusion1Model, FEATURE_COUNT, REGRESSOR_NAMES
from utils.logger import logger

MODELS_DIR = os.path.join(BASE_DIR, "saved_models")


def main():
    parser = argparse.ArgumentParser(description="Train the Fusion-1 haemoglobin prediction model.")
    parser.add_argument(
        "--features-csv",
        default=os.path.join(DATASET_DIR, "features.csv"),
        help="CSV produced by build_dataset.py (98 feature columns + 'hb' target column).",
    )
    parser.add_argument(
        "--model-out",
        default=os.path.join(MODELS_DIR, "fusion1.joblib"),
        help="Where to save the trained Fusion-1 model.",
    )
    parser.add_argument("--folds", type=int, default=10, help="Number of CV folds (paper uses 10-fold).")
    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    feature_cols = [c for c in df.columns if c not in ("hb", "video")]
    if len(feature_cols) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} feature columns in {args.features_csv}, found {len(feature_cols)}")

    X = df[feature_cols].to_numpy()
    y = df["hb"].to_numpy()

    if len(y) < args.folds:
        raise ValueError(
            f"Only {len(y)} labelled samples in {args.features_csv}, need at least "
            f"--folds ({args.folds}) to cross-validate. Add more videos via build_dataset.py."
        )

    model = Fusion1Model(n_folds=args.folds)
    oof = model.fit(X, y)

    logger.info("=== Out-of-fold performance (approximates paper's Table 4) ===")
    for i, name in enumerate(REGRESSOR_NAMES):
        rmse = np.sqrt(mean_squared_error(y, oof["oof_R"][:, i]))
        logger.info(f"{name:>15}: RMSE={rmse:.3f}")
    rmse_m = np.sqrt(mean_squared_error(y, oof["oof_M"]))
    rmse_i = np.sqrt(mean_squared_error(y, oof["oof_I"]))
    rmse_fused = np.sqrt(mean_squared_error(y, oof["oof_fused"]))
    logger.info(f"{'Feature-MLP (M)':>15}: RMSE={rmse_m:.3f}")
    logger.info(f"{'Regression-MLP (I)':>15}: RMSE={rmse_i:.3f}")
    logger.info(f"{'Fusion-1':>15}: RMSE={rmse_fused:.3f}  <-- final model")

    os.makedirs(MODELS_DIR, exist_ok=True)
    model.save(args.model_out)


if __name__ == "__main__":
    main()
