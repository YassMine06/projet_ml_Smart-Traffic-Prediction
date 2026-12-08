"""Package source du projet Smart Traffic Prediction (régression linéaire from scratch)."""

from .linear_regression import (
    LinearRegressionFromScratch,
    StandardScalerFromScratch,
    OneHotEncoderFromScratch,
    engineer_features,
    build_feature_matrix,
    fit_preprocessor,
    split_indices,
    prepare_training,
    regression_metrics_scratch,
    k_fold_cross_validation_scratch,
    feature_label,
    NUMERIC_FEATURES,
    INTERACTION_FEATURES,
    CATEGORICAL_FEATURES,
    DAY_NAMES,
)

__all__ = [
    "LinearRegressionFromScratch",
    "StandardScalerFromScratch",
    "OneHotEncoderFromScratch",
    "engineer_features",
    "build_feature_matrix",
    "fit_preprocessor",
    "split_indices",
    "prepare_training",
    "regression_metrics_scratch",
    "k_fold_cross_validation_scratch",
    "feature_label",
    "NUMERIC_FEATURES",
    "INTERACTION_FEATURES",
    "CATEGORICAL_FEATURES",
    "DAY_NAMES",
]
