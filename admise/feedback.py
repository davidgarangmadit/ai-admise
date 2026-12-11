"""Officer feedback loop and audit trail.

Officers record the outcome of each verification visit. Once enough verified cases exist
(with both outcomes), a small supervised model (logistic regression) learns from them and is
blended with the Isolation Forest score. This is how confirmed cases "improve the model"
(slide 9) while the unsupervised detector keeps working for patterns nobody has confirmed yet.

The supervised layer learns, for example, that a refugee-hosting school with a big jump but
normal attendance is usually legitimate, and down-weights that pattern in the next round.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import AUDIT_FILE, FEEDBACK_BLEND, FEEDBACK_FILE, MIN_FEEDBACK_LABELS
from .features import FEATURES

OUTCOMES = {
    "Confirmed inflation": 1,
    "Partly inflated (some ghost/duplicate learners)": 1,
    "Legitimate change (explained)": 0,
    "No issue found": 0,
}
FEEDBACK_COLS = ["timestamp", "school_id", "outcome", "label", "verified_enrolment", "officer", "notes"]


def load_feedback(path=FEEDBACK_FILE) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=FEEDBACK_COLS)


def save_feedback(school_id: str, outcome: str, officer: str, notes: str = "",
                  verified_enrolment: int | None = None, path=FEEDBACK_FILE) -> None:
    fb = load_feedback(path)
    row = {"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "school_id": school_id,
           "outcome": outcome, "label": OUTCOMES[outcome], "verified_enrolment": verified_enrolment,
           "officer": officer, "notes": notes}
    pd.concat([fb, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


def audit(user: str, role: str, action: str, detail: str = "", path=AUDIT_FILE) -> None:
    row = pd.DataFrame([{"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "user": user,
                         "role": role, "action": action, "detail": detail}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def latest_labels(fb: pd.DataFrame) -> pd.Series:
    """Most recent verified label per school."""
    if fb.empty:
        return pd.Series(dtype=int)
    return fb.sort_values("timestamp").groupby("school_id").label.last().astype(int)


def _design(Z: pd.DataFrame, anomaly: np.ndarray) -> np.ndarray:
    return np.column_stack([Z[list(FEATURES)].to_numpy(), anomaly])


def train_supervised(Z: pd.DataFrame, anomaly: np.ndarray, labels: pd.Series):
    """labels: index aligned with Z rows (positions), values 0/1. Returns model or None."""
    if len(labels) < MIN_FEEDBACK_LABELS or labels.nunique() < 2:
        return None
    X = _design(Z, anomaly)[labels.index.to_numpy()]
    return LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000).fit(X, labels.to_numpy())


def blend(Z: pd.DataFrame, anomaly: np.ndarray, labels: pd.Series, w: float = FEEDBACK_BLEND):
    """Return (blended score in 0-100, supervised probability or None, fitted model or None)."""
    if_pct = pd.Series(anomaly).rank(pct=True).to_numpy()
    clf = train_supervised(Z, anomaly, labels)
    if clf is None:
        return if_pct * 100, None, None
    prob = clf.predict_proba(_design(Z, anomaly))[:, 1]
    prob_pct = pd.Series(prob).rank(pct=True).to_numpy()
    return ((1 - w) * if_pct + w * prob_pct) * 100, prob, clf
