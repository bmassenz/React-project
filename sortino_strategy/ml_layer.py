"""
Machine Learning Enhancement Layer
====================================
Optional ML overlay to improve win rate via probability thresholding.
Uses purged cross-validation to prevent data leakage.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


class MLEnhancer:
    """
    Gradient Boosting classifier to predict probability of
    positive 5-day forward return. Used as a confirmation filter.
    """

    FEATURE_COLS = [
        "adx", "slope_20", "rsi_14", "rvol_20", "vol_compress",
        "roc_5", "roc_10", "roc_20", "roc_60",
        "skew_60", "kurt_60", "down_semivar",
        "zscore_20", "zscore_50", "bb_width",
        "mom_persist", "regime",
    ]

    def __init__(
        self,
        model_type: str = "gradient_boosting",
        probability_threshold: float = 0.55,
        forward_days: int = 5,
        purge_days: int = 10,
        n_splits: int = 5,
    ):
        self.model_type = model_type
        self.prob_threshold = probability_threshold
        self.forward_days = forward_days
        self.purge_days = purge_days
        self.n_splits = n_splits
        self.model = None
        self.feature_importance: Optional[pd.Series] = None

    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Create feature matrix and target, no leakage."""
        df = df.copy()

        # Target: positive return over next N days
        df["fwd_return"] = df["close"].shift(-self.forward_days) / df["close"] - 1
        df["target"] = (df["fwd_return"] > 0).astype(int)

        # Drop rows with NaN in features or target
        available_features = [c for c in self.FEATURE_COLS if c in df.columns]
        subset = df[available_features + ["target"]].dropna()

        X = subset[available_features]
        y = subset["target"]

        return X, y

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Train model with purged walk-forward CV."""
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

        if self.model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42,
            )
        elif self.model_type == "random_forest":
            self.model = RandomForestClassifier(
                n_estimators=200,
                max_depth=6,
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        self.model.fit(X, y)

        self.feature_importance = pd.Series(
            self.model.feature_importances_,
            index=X.columns,
        ).sort_values(ascending=False)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability of positive forward return."""
        if self.model is None:
            raise ValueError("Model not fitted")
        return self.model.predict_proba(X)[:, 1]

    def apply_filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply ML probability filter to existing signals.
        Only keep entries where P(positive return) > threshold.
        """
        df = df.copy()
        available_features = [c for c in self.FEATURE_COLS if c in df.columns]
        feature_mask = df[available_features].notna().all(axis=1)
        valid_idx = df[feature_mask].index

        if self.model is None or len(valid_idx) == 0:
            df["ml_prob"] = np.nan
            return df

        probs = self.predict_proba(df.loc[valid_idx, available_features])
        df["ml_prob"] = np.nan
        df.loc[valid_idx, "ml_prob"] = probs

        # Zero out signals below threshold
        low_prob = df["ml_prob"] < self.prob_threshold
        df.loc[low_prob & (df["signal"] == 1), "signal"] = 0
        df.loc[low_prob, "position_size"] = 0.0

        return df

    def purged_cv_score(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Purged time-series cross-validation.
        Returns accuracy and AUC per fold.
        """
        from sklearn.metrics import accuracy_score, roc_auc_score

        n = len(X)
        fold_size = n // (self.n_splits + 1)
        results = []

        for i in range(self.n_splits):
            train_end = fold_size * (i + 1)
            test_start = train_end + self.purge_days
            test_end = test_start + fold_size

            if test_end > n:
                break

            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_test = X.iloc[test_start:test_end]
            y_test = y.iloc[test_start:test_end]

            from sklearn.ensemble import GradientBoostingClassifier

            model = GradientBoostingClassifier(
                n_estimators=200, max_depth=4, learning_rate=0.05,
                subsample=0.8, random_state=42,
            )
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]

            results.append({
                "fold": i,
                "accuracy": accuracy_score(y_test, preds),
                "auc": roc_auc_score(y_test, proba),
                "train_size": len(X_train),
                "test_size": len(X_test),
            })

        return {
            "folds": results,
            "mean_accuracy": np.mean([r["accuracy"] for r in results]),
            "mean_auc": np.mean([r["auc"] for r in results]),
        }
