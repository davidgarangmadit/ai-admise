"""Anomaly detection, risk scoring and explanations (CRISP-DM: modelling).

Main model: Isolation Forest (Liu, Ting & Zhou, 2008) on peer-normalised indicators.
Isolation Forest is unsupervised, so it needs no labelled fraud cases to start -- which matches
the Ugandan situation, where confirmed inflation cases are few and scattered across audit reports.

Explanations: for each school we measure how much its anomaly score drops when one indicator is
reset to the peer-group median ("what if this indicator were normal?"). The indicators with the
biggest drop are the reasons shown to officers, in plain language with the actual numbers.

The output is a *ranked inspection list*. A high score means "verify first", never "guilty".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .config import PROCESSED, RANDOM_SEED, TIER_HIGH_PCT, TIER_MEDIUM_PCT
from .features import FEATURES


def fit_isolation_forest(Z: pd.DataFrame, seed: int = RANDOM_SEED) -> IsolationForest:
    model = IsolationForest(n_estimators=500, max_samples=256, contamination="auto",
                            random_state=seed, n_jobs=-1)
    return model.fit(Z[list(FEATURES)].to_numpy())


def anomaly_score(model: IsolationForest, Z: pd.DataFrame) -> np.ndarray:
    """Higher = more anomalous."""
    return -model.score_samples(Z[list(FEATURES)].to_numpy())


def contributions(model: IsolationForest, Z: pd.DataFrame) -> pd.DataFrame:
    """Occlusion explanation: score drop when each indicator is set to its peer median (z = 0)."""
    base = anomaly_score(model, Z)
    C = pd.DataFrame(index=Z.index)
    for f in FEATURES:
        Zf = Z.copy()
        Zf[f] = np.minimum(Zf[f], 0.0)  # only remove the suspicious side
        C[f] = base - anomaly_score(model, Zf)
    return C.clip(lower=0)


def _fmt(f: str, v: float) -> str:
    if f in ("growth_1y", "trend_deviation", "ptr_change", "exam_class_share_change"):
        return f"{v:+.0%}"
    if f in ("attendance_ratio", "uneb_ratio", "duplicate_share", "missing_lin_share",
             "invalid_lin_share", "age_mismatch_share"):
        return f"{v:.0%}"
    if f == "attendance_ratio_change":
        return f"{v * 100:+.0f} pts"
    return f"{v:.0f}"


def reason_text(row: pd.Series, f: str) -> str:
    label = FEATURES[f][1]
    v, m = row[f], row[f + "_peer_median"]
    extra = ""
    if f == "duplicate_share":
        extra = f" ({int(row.duplicate_records)} records)"
    if f == "growth_1y":
        extra = f" ({int(row.enrolment_prev)} -> {int(row.enrolment)})"
    if f == "uneb_ratio":
        extra = f" ({int(row.uneb_candidates)} candidates vs {int(row.final_class_enrolment)} in exam class)"
    return f"{label}: {_fmt(f, v)}{extra}; similar schools: {_fmt(f, m)}"


def score_schools(df: pd.DataFrame, Z: pd.DataFrame, seed: int = RANDOM_SEED, top_reasons: int = 3,
                  min_share: float = 0.12) -> tuple[pd.DataFrame, IsolationForest, pd.DataFrame]:
    model = fit_isolation_forest(Z, seed)
    s = anomaly_score(model, Z)
    C = contributions(model, Z)
    out = df.copy()
    out["anomaly_score"] = s
    out["risk_score"] = (pd.Series(s).rank(pct=True) * 100).round(1).to_numpy()
    out["risk_tier"] = np.select([out.risk_score >= TIER_HIGH_PCT * 100, out.risk_score >= TIER_MEDIUM_PCT * 100],
                                 ["High", "Medium"], "Low")
    reasons, keys = [], []
    for i, row in out.iterrows():
        c = C.loc[i]
        total = c.sum()
        top = c.sort_values(ascending=False)
        top = [f for f in top.index[:top_reasons] if total > 0 and c[f] / total >= min_share and Z.at[i, f] > 1]
        keys.append("; ".join(top))
        reasons.append(" | ".join(reason_text(row, f) for f in top))
    out["reason_keys"] = keys
    out["reasons"] = reasons
    # estimated learners at stake if the school's attendance matched its peers (indicative only)
    expected_enrol = out.attendance / out.attendance_ratio_peer_median
    out["est_excess_learners"] = (out.enrolment - expected_enrol).clip(lower=0).round()
    C = C.add_prefix("contrib_").assign(school_id=out.school_id)
    return out.sort_values("anomaly_score", ascending=False).reset_index(drop=True), model, C


def run(seed: int = RANDOM_SEED) -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "school_features.csv")
    Z = pd.read_csv(PROCESSED / "school_features_z.csv").drop(columns="school_id")
    scored, _, C = score_schools(df, Z, seed)
    C.to_csv(PROCESSED / "contributions.csv", index=False)
    scored.insert(0, "rank", np.arange(1, len(scored) + 1))
    scored.to_csv(PROCESSED / "risk_scores.csv", index=False)
    return scored


if __name__ == "__main__":
    r = run()
    print(r[["rank", "school_id", "district", "risk_score", "risk_tier", "reasons"]].head(10).to_string())
