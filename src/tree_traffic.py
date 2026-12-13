"""Completed-trip predictors from the verified revision of the annual panel."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer

from .data import SERVICES
from .trees import inputs, matrix, read_training

TRAIN_SHA = "f294c9de0e1449f5bede78932ba4010085a3017d769ed3acd0a4eb1c32ae6ee9"


def traffic_columns(scope):
    base = inputs(scope)
    return [
        f"{signal}_roll_3_{service}"
        for service in SERVICES
        if f"lag_1_{service}" in base
        for signal in ("minutes", "mph")
    ]


def read_revision(path):
    if "2024" in Path(path).name:
        raise ValueError("Only the 2023 training panel is eligible")
    with open(path, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("Use Stephen's verified corrected 2023 panel")
    d = read_training(path)
    cols = traffic_columns("combined")
    traffic = pd.read_parquet(path, columns=["zone", "hour", *cols])
    if not d[["zone", "hour"]].equals(traffic[["zone", "hour"]]):
        raise ValueError("Traffic keys must align exactly")
    for c in cols:
        values = traffic[c].to_numpy(dtype=np.float32)
        if np.isinf(values).any():
            raise ValueError(f"Unexpected infinity in {c}")
        d[c] = values
    return d


def build_pair(train, valid, scope, forest):
    cols = traffic_columns(scope)
    encoder = None
    if forest:
        encoder = SimpleImputer(
            strategy="median", add_indicator=True, keep_empty_features=True
        )
        encoder.fit(train[cols])

    def transform(frame):
        extra = (
            encoder.transform(frame[cols])
            if encoder is not None
            else frame[cols].to_numpy(dtype=np.float32)
        )
        return np.column_stack([matrix(frame, scope), extra]).astype(
            np.float32, copy=False
        )

    return transform(train), transform(valid)
