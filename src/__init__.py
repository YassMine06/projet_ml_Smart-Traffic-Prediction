"""Package source du projet Smart Traffic Prediction (régression linéaire from scratch)."""

from .linear_regression import (
    LinearRegressionFromScratch,
    StandardScalerFromScratch,
    OneHotEncoderFromScratch,
    engineer_features,
    build_feature_matrix,
    train_test_split_scratch,
    regression_metrics_scratch,
    k_fold_cross_validation_scratch,
    feature_label,
    DAY_NAMES,
    INTERACTION_FEATURES,
)

__all__ = [
    "LinearRegressionFromScratch",
    "StandardScalerFromScratch",
    "OneHotEncoderFromScratch",
    "engineer_features",
    "build_feature_matrix",
    "train_test_split_scratch",
    "regression_metrics_scratch",
    "k_fold_cross_validation_scratch",
    "feature_label",
    "DAY_NAMES",
    "INTERACTION_FEATURES",
]
