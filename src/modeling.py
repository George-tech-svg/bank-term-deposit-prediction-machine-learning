"""Shared feature preparation and model pipeline definitions."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET_COLUMN = "y"

REQUIRED_FIELDS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "balance",
    "housing",
    "loan",
    "contact",
    "day",
    "month",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome",
    "age_group",
    "balance_category",
]

NUMERICAL_FEATURES = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous",
    "campaign_previous",
    "multiple_contacts",
    "high_balance",
]

MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Validate customer data and create the model's pre-call features."""
    missing = [field for field in REQUIRED_FIELDS if field not in data.columns]
    if missing:
        raise ValueError(f"Missing required fields: {', '.join(missing)}")

    features = data.loc[:, REQUIRED_FIELDS].copy()
    numeric_fields = [
        "age",
        "balance",
        "day",
        "campaign",
        "pdays",
        "previous",
    ]
    for field in numeric_fields:
        try:
            features[field] = pd.to_numeric(features[field], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{field}' must be numeric") from exc

        values = features[field].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Field '{field}' must contain finite numbers")

    for field in set(REQUIRED_FIELDS) - set(numeric_fields):
        if features[field].isna().any():
            raise ValueError(f"Field '{field}' cannot be empty")
        if not features[field].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(f"Field '{field}' must be a non-empty string")

    features["age_group"] = pd.cut(
        features["age"],
        bins=[-np.inf, 25, 35, 45, 55, 65, np.inf],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )
    features["balance_category"] = pd.cut(
        features["balance"],
        bins=[-np.inf, 0, 500, 2000, 5000, np.inf],
        labels=[
            "Negative",
            "Low (0-500)",
            "Medium (500-2k)",
            "High (2k-5k)",
            "Very High (5k+)",
        ],
    )
    features["campaign_previous"] = features["campaign"] * features["previous"]
    features["multiple_contacts"] = (features["campaign"] > 2).astype(int)
    features["high_balance"] = (features["balance"] > 2000).astype(int)

    return features.loc[:, MODEL_FEATURES]


def create_preprocessor() -> ColumnTransformer:
    """Create preprocessing that is fitted only on each model's training rows."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def create_pipeline(classifier) -> Pipeline:
    """Combine the fitted-at-training-time preprocessor and classifier."""
    return Pipeline(
        [
            ("preprocessor", create_preprocessor()),
            ("classifier", classifier),
        ]
    )
