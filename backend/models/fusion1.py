import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import ElasticNet, BayesianRidge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold, cross_val_predict
from lightgbm import LGBMRegressor

from utils.logger import logger

# Feature vector layout produced by pipeline.pcc_analyzer.extract_features
# (Section 3.4.1): 6 timing/slope + 10 FR1 + 20*4 FR2-FR5 + 2 demographics.
FEATURE_COUNT = 98

# Section 3.4.2 (Methodology-1): the five regression models used for
# Fusion-1's "Regression-based-MLP" branch (Fig. 6), chosen in the paper as
# the best five individual regressors: GBR, SVR, LGBMR, Elastic-net, BRR.
REGRESSOR_NAMES = ["gbr", "svr", "lgbm", "elasticnet", "bayesian_ridge"]


def _build_regressors():
    return {
        "gbr": GradientBoostingRegressor(random_state=42),
        "svr": SVR(),
        "lgbm": LGBMRegressor(random_state=42, verbosity=-1),
        "elasticnet": ElasticNet(random_state=42),
        "bayesian_ridge": BayesianRidge(),
    }


def _build_feature_mlp():
    # Feature-based-MLP (Section 4.2): 98-150-75-120-1, sigmoid activation.
    # The paper reports the three hidden-layer variant as the best
    # performer (Table 4), so that is the only variant implemented here.
    #
    # The paper's literal solver='sgd', learning_rate_init=0.9 diverges here
    # (verified: OOF RMSE in the trillions instead of ~0.7-0.9 g/dL) -- their
    # custom implementation must have used a different weight
    # initialization/update scheme that tolerated that rate. sklearn's Adam
    # optimizer with its default learning rate is the stable substitute;
    # early_stopping guards against the paper's fixed 20000-iteration budget
    # overfitting a small dataset.
    return MLPRegressor(
        hidden_layer_sizes=(150, 75, 120),
        activation="logistic",
        solver="adam",
        max_iter=20000,
        early_stopping=True,
        random_state=42,
    )


def _build_regression_mlp():
    # Regression-based-MLP (Section 4.2): 5-20-12-24-1, sigmoid activation.
    # Same solver substitution as _build_feature_mlp() and for the same reason.
    return MLPRegressor(
        hidden_layer_sizes=(20, 12, 24),
        activation="logistic",
        solver="adam",
        max_iter=10000,
        early_stopping=True,
        random_state=42,
    )


class Fusion1Model:
    """
    Implements Methodology-3 (Fusion-1) from Section 3.4.2 / Fig. 6:

        M = Feature-based-MLP(features)                         (98 -> 1)
        R1..R5 = {GBR, SVR, LGBMR, ElasticNet, BayesianRidge}(features)
        I = Regression-based-MLP(R1..R5)                        (5 -> 1)
        weighted_sum = w * I + (1 - w) * M,  w = I / (I + M)     (Eq. 1)

    R1..R5 and M are generated out-of-fold (via cross_val_predict) before
    training the meta-learners, since fitting them on in-sample predictions
    would let the meta-learners memorize the base learners' training error
    instead of learning to correct for it -- the paper does not specify how
    it avoided this, so out-of-fold stacking is the standard/defensible
    choice here.
    """

    def __init__(self, n_folds=10):
        self.n_folds = n_folds
        self.scaler = MinMaxScaler()
        self.regressors = _build_regressors()
        self.feature_mlp = _build_feature_mlp()
        self.regression_mlp = _build_regression_mlp()
        self.is_fitted = False

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.shape[1] != FEATURE_COUNT:
            raise ValueError(f"Expected {FEATURE_COUNT} features, got {X.shape[1]}")

        X_scaled = self.scaler.fit_transform(X)
        cv = KFold(n_splits=min(self.n_folds, len(y)), shuffle=True, random_state=42)

        logger.info("Fusion-1: generating out-of-fold predictions for the 5 base regressors...")
        oof_R = np.column_stack([
            cross_val_predict(self.regressors[name], X_scaled, y, cv=cv)
            for name in REGRESSOR_NAMES
        ])

        logger.info("Fusion-1: generating out-of-fold predictions for the Feature-based-MLP...")
        oof_M = cross_val_predict(self.feature_mlp, X_scaled, y, cv=cv)

        logger.info("Fusion-1: training Regression-based-MLP on out-of-fold R1..R5...")
        self.regression_mlp.fit(oof_R, y)
        oof_I = self.regression_mlp.predict(oof_R)

        logger.info("Fusion-1: refitting base regressors and Feature-based-MLP on the full training set...")
        for name in REGRESSOR_NAMES:
            self.regressors[name].fit(X_scaled, y)
        self.feature_mlp.fit(X_scaled, y)

        self.is_fitted = True

        fused = self._fuse(oof_I, oof_M)
        return {"oof_R": oof_R, "oof_M": oof_M, "oof_I": oof_I, "oof_fused": fused}

    def _fuse(self, I, M):
        I = np.asarray(I, dtype=np.float64)
        M = np.asarray(M, dtype=np.float64)
        denom = I + M
        # Eq. 1's w = I / (I + M) is undefined when I + M == 0; fall back to
        # an equal-weight blend for those samples rather than dividing by zero.
        w = np.divide(I, denom, out=np.full_like(I, 0.5), where=denom != 0)
        return w * I + (1 - w) * M

    def predict(self, X):
        if not self.is_fitted:
            raise RuntimeError("Fusion1Model.predict() called before fit()")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        R = np.column_stack([
            self.regressors[name].predict(X_scaled) for name in REGRESSOR_NAMES
        ])
        I = self.regression_mlp.predict(R)
        M = self.feature_mlp.predict(X_scaled)
        return self._fuse(I, M)

    def save(self, path):
        joblib.dump(self, path)
        logger.info(f"Fusion-1 model saved to {path}")

    @staticmethod
    def load(path):
        return joblib.load(path)
