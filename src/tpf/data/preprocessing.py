"""Preprocesamiento ajustado solo sobre train."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.compose import make_column_selector as selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

NUM = selector(dtype_include="number")
CAT = selector(dtype_exclude="number")


def tabpfn_view() -> ColumnTransformer:
    """Vista para TabPFN: numéricas intactas y categóricas ordinales."""
    ordinal = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )
    ct = ColumnTransformer(
        [("num", "passthrough", NUM), ("cat", ordinal, CAT)],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")


def aux_view() -> ColumnTransformer:
    """Vista imputada, escalada y con one-hot para modelos clásicos y distancias."""
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ct = ColumnTransformer(
        [("num", num, NUM), ("cat", onehot, CAT)],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")


def cat_indices(view: ColumnTransformer) -> list[int]:
    """Índices de las columnas categóricas en la salida de tabpfn_view."""
    n_num = len(view.transformers_[0][2])
    n_total = len(view.get_feature_names_out())
    return list(range(n_num, n_total))
