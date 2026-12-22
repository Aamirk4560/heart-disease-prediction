"""Heart disease risk model trained on data/heart_data.csv.

Run `python model.py` to print its cross-validated scores.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "data" / "heart_data.csv"
TARGET = "HeartDisease"
NUMERIC = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
CATEGORICAL = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    data = pd.read_csv(DATA_FILE)
    # A blood pressure or cholesterol of 0 means that it was not measured.
    measured = ["RestingBP", "Cholesterol"]
    data[measured] = data[measured].replace(0, np.nan)
    return data[NUMERIC + CATEGORICAL], data[TARGET]


def build_model() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    forest = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=20)
    return Pipeline([("preprocess", preprocess), ("classifier", forest)])


def train_model() -> Pipeline:
    return build_model().fit(*load_data())


def evaluate() -> dict[str, float]:
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = ["accuracy", "precision", "recall", "roc_auc"]
    result = cross_validate(build_model(), *load_data(), cv=folds, scoring=scores)
    return {name: float(result[f"test_{name}"].mean()) for name in scores}


if __name__ == "__main__":
    for name, value in evaluate().items():
        print(f"{name}: {value:.3f}")
