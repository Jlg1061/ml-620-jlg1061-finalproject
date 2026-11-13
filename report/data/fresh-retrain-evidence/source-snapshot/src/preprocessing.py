"""Leakage-safe, fixed preprocessing for the CICIDS2017 stream."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class FixedBootstrapPreprocessor:
    """Fit once on the labeled bootstrap prefix and transform later chunks.

    The class intentionally has no refit/update operation.  It accepts only
    the declared model-feature columns, turns numeric infinities into missing
    values, and learns every imputation/scaling/encoding parameter during
    ``fit_bootstrap``.  Later unknown categorical levels are ignored rather
    than causing the encoder to learn from a future chunk.
    """

    def __init__(self, feature_columns: list[str]) -> None:
        if not feature_columns:
            raise ValueError("feature_columns must not be empty")
        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError("feature_columns must not contain duplicates")
        self.feature_columns = list(feature_columns)
        self.transformer_: ColumnTransformer | None = None
        self.numeric_columns_: list[str] | None = None
        self.categorical_columns_: list[str] | None = None
        self.bootstrap_rows_: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self.transformer_ is not None

    def _check_schema(self, features: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.feature_columns if column not in features.columns]
        unexpected = [column for column in features.columns if column not in self.feature_columns]
        if missing or unexpected:
            raise ValueError(f"feature schema mismatch; missing={missing}, unexpected={unexpected}")
        return features.loc[:, self.feature_columns].copy()

    def _prepare(self, features: pd.DataFrame) -> pd.DataFrame:
        prepared = self._check_schema(features)
        numeric_columns = self.numeric_columns_
        if numeric_columns is None:
            numeric_columns = [
                column for column in self.feature_columns if pd.api.types.is_numeric_dtype(prepared[column])
            ]
        for column in numeric_columns:
            numeric = pd.to_numeric(prepared[column], errors="raise").astype("float64")
            prepared[column] = numeric.replace([np.inf, -np.inf], np.nan)
        return prepared

    def fit_bootstrap(self, bootstrap_features: pd.DataFrame) -> "FixedBootstrapPreprocessor":
        """Fit exactly once using the already-isolated labeled bootstrap prefix."""
        if self.is_fitted:
            raise RuntimeError("preprocessing is fixed after bootstrap fitting")

        checked = self._check_schema(bootstrap_features)
        self.numeric_columns_ = [
            column for column in self.feature_columns if pd.api.types.is_numeric_dtype(checked[column])
        ]
        self.categorical_columns_ = [
            column for column in self.feature_columns if column not in self.numeric_columns_
        ]
        prepared = self._prepare(checked)

        transformers: list[tuple[str, Pipeline, list[str]]] = []
        if self.numeric_columns_:
            transformers.append(
                (
                    "numeric",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    self.numeric_columns_,
                )
            )
        if self.categorical_columns_:
            transformers.append(
                (
                    "categorical",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            (
                                "encode",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ),
                        ]
                    ),
                    self.categorical_columns_,
                )
            )

        self.transformer_ = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
        self.transformer_.fit(prepared)
        self.bootstrap_rows_ = len(prepared)
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        """Apply bootstrap-fitted state without observing or fitting future data."""
        if self.transformer_ is None:
            raise RuntimeError("fit_bootstrap must run before transform")
        transformed = self.transformer_.transform(self._prepare(features))
        return np.asarray(transformed)

    def save(self, path: Path) -> None:
        """Save fitted state plus a compact human-readable run-sidecar."""
        if not self.is_fitted:
            raise RuntimeError("cannot save an unfitted preprocessor")
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        metadata_path = path.with_suffix(path.suffix + ".metadata.json")
        metadata = {
            "fit_scope": "labeled_bootstrap_prefix_only",
            "updates_after_bootstrap": "disabled",
            "bootstrap_rows": self.bootstrap_rows_,
            "feature_columns": self.feature_columns,
            "numeric_columns": self.numeric_columns_,
            "categorical_columns": self.categorical_columns_,
            "non_finite": "replace_plus_or_minus_infinity_with_missing_before_bootstrap_fitted_imputation",
            "feature_selection": "none",
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FixedBootstrapPreprocessor":
        """Restore a saved run state and reject unrelated artifacts."""
        loaded = joblib.load(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"{path} is not a {cls.__name__} artifact")
        return loaded
