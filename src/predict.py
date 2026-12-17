import numpy as np
import pandas as pd

from src.data import clean_inputs


def score_customers(model, frame, threshold):
    probability = model.predict_proba(clean_inputs(frame))[:, 1]
    # Two action tiers use the same cutoff as our reported confusion matrix.
    result = pd.DataFrame({
        "churn_probability": probability,
        "risk_group": np.where(probability >= threshold, "Higher", "Lower"),
    }, index=frame.index)
    if "customerID" in frame:
        result.insert(0, "customerID", frame["customerID"])
    return result
