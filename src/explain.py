"""Group encoded SHAP contributions back into the original customer fields."""
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression

from src.data import CHOICES, NUMBERS


def explain(model, background, customers):
    prep = model.named_steps["prep"]
    classifier = model.named_steps["model"]
    inputs = prep.transform(customers)
    if isinstance(classifier, LogisticRegression):
        engine = shap.LinearExplainer(classifier, prep.transform(background))
        values = engine(inputs).values
        unit = "log-odds"
    else:
        engine = shap.TreeExplainer(classifier)
        values = engine(inputs).values
        if values.ndim == 3:  # scikit-learn trees return one array per class
            values = values[:, :, 1]
            unit = "probability"
        else:  # binary XGBoost explains the raw margin
            unit = "log-odds"

    grouped = pd.DataFrame(values[:, :len(NUMBERS)], columns=NUMBERS, index=customers.index)
    start = len(NUMBERS)
    encoder = prep.named_transformers_["category"]
    for name, categories in zip(CHOICES, encoder.categories_):
        end = start + len(categories)
        grouped[name] = values[:, start:end].sum(axis=1)
        start = end
    base = float(np.asarray(engine.expected_value).reshape(-1)[-1])
    return grouped, base, unit
