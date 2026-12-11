"""Feature engineering (CRISP-DM: data preparation).

Builds one row per school for the current year with indicators linked to inflated enrolment,
then compares each school with *similar* schools (peer groups found by k-means clustering)
so that a big rural northern primary school is judged against its peers, not against Kampala.

Indicator families
  Time series   : one-year growth, deviation from the school's own 2021-2024 trend
  Cross-source  : attendance vs enrolment, teachers vs enrolment (PTR), classrooms vs enrolment,
                  UNEB candidates vs exam-class enrolment, exam-class share vs own history
  Learner-level : duplicate learners, missing / invalid LIN, age implausible for class
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .config import CURRENT_YEAR, PROCESSED, RANDOM_SEED, RAW, YEARS

# feature -> (direction that is suspicious: +1 high is suspicious, -1 low is suspicious, label)
FEATURES = {
    "growth_1y": (+1, "Enrolment growth since last year"),
    "trend_deviation": (+1, "Enrolment above the school's own 4-year trend"),
    "attendance_ratio": (-1, "Average attendance as a share of reported enrolment"),
    "attendance_ratio_change": (-1, "Change in attendance share vs the school's own history"),
    "pupil_teacher_ratio": (+1, "Learners per teacher on payroll"),
    "ptr_change": (+1, "Change in learners per teacher vs own history"),
    "pupils_per_classroom": (+1, "Learners per classroom"),
    "uneb_ratio": (-1, "UNEB candidates as a share of exam-class enrolment"),
    "exam_class_share_change": (+1, "Exam-class share of enrolment vs own history"),
    "duplicate_share": (+1, "Learners also found in another school's register"),
    "missing_lin_share": (+1, "Learners without a Learner ID (LIN)"),
    "invalid_lin_share": (+1, "Learner IDs that fail the check digit"),
    "age_mismatch_share": (+1, "Learners whose age is implausible for their class"),
}
CONTEXT = ["level", "location", "region", "refugee_hosting_district"]
N_PEER_GROUPS = 8
Z_CLIP = (-1.5, 15.0)  # one-sided: the non-suspicious direction is capped so it cannot raise risk


def _trend_forecast(values: np.ndarray) -> float:
    x = np.arange(len(values))
    b, a = np.polyfit(x, values, 1)
    return a + b * len(values)


def school_indicators(schools: pd.DataFrame, sy: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    sy = sy.sort_values(["school_id", "year"]).copy()
    sy["attendance_ratio"] = sy.avg_daily_attendance / sy.enrolment_reported
    sy["pupil_teacher_ratio"] = sy.enrolment_reported / sy.teachers_on_payroll
    sy["pupils_per_classroom"] = sy.enrolment_reported / sy.classrooms
    sy["uneb_ratio"] = sy.uneb_candidates / sy.final_class_enrolment.clip(lower=1)
    sy["exam_class_share"] = sy.final_class_enrolment / sy.enrolment_reported

    cur = sy[sy.year == CURRENT_YEAR].set_index("school_id")
    prev = sy[sy.year == CURRENT_YEAR - 1].set_index("school_id")
    hist = sy[sy.year < CURRENT_YEAR].groupby("school_id")

    out = pd.DataFrame(index=cur.index)
    out["enrolment"] = cur.enrolment_reported
    out["enrolment_prev"] = prev.enrolment_reported
    out["growth_1y"] = cur.enrolment_reported / prev.enrolment_reported - 1
    fc = hist.enrolment_reported.apply(lambda s: _trend_forecast(s.to_numpy(dtype=float)))
    out["trend_forecast"] = fc
    out["trend_deviation"] = cur.enrolment_reported / fc - 1
    out["attendance_ratio"] = cur.attendance_ratio
    out["attendance_ratio_change"] = cur.attendance_ratio - hist.attendance_ratio.median()
    out["pupil_teacher_ratio"] = cur.pupil_teacher_ratio
    out["ptr_change"] = cur.pupil_teacher_ratio / hist.pupil_teacher_ratio.median() - 1
    out["pupils_per_classroom"] = cur.pupils_per_classroom
    out["uneb_ratio"] = cur.uneb_ratio
    out["exam_class_share_change"] = cur.exam_class_share / hist.exam_class_share.median() - 1
    out["teachers"] = cur.teachers_on_payroll
    out["classrooms"] = cur.classrooms
    out["attendance"] = cur.avg_daily_attendance
    out["uneb_candidates"] = cur.uneb_candidates
    out["final_class_enrolment"] = cur.final_class_enrolment
    out["capitation_grant_ugx"] = cur.capitation_grant_ugx
    out["enrolment_2021"] = sy[sy.year == YEARS[0]].set_index("school_id").enrolment_reported

    out = out.reset_index().merge(quality, on="school_id", how="left")
    for c in ["duplicate_share", "missing_lin_share", "invalid_lin_share", "age_mismatch_share"]:
        out[c] = out[c].fillna(0.0)
    out["duplicate_records"] = out["duplicate_records"].fillna(0).astype(int)
    return schools.merge(out, on="school_id")


def assign_peer_groups(df: pd.DataFrame, k: int = N_PEER_GROUPS, seed: int = RANDOM_SEED) -> pd.Series:
    """Clustering step: group schools by context only (never by suspicious indicators)."""
    ctx = pd.get_dummies(df[CONTEXT].astype(str), dtype=float)
    ctx["log_size_2021"] = np.log(df.enrolment_2021)  # baseline size, before the scored year
    X = StandardScaler().fit_transform(ctx)
    # level dominates comparability, so weight it strongly
    lvl_cols = [i for i, c in enumerate(ctx.columns) if c.startswith("level_")]
    X[:, lvl_cols] *= 3
    km = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X)
    return pd.Series(km.labels_, index=df.index, name="peer_group")


def peer_z(df: pd.DataFrame) -> pd.DataFrame:
    """Robust, direction-aware z-score of each indicator within its peer group."""
    Z = pd.DataFrame(index=df.index)
    for f, (sign, _) in FEATURES.items():
        g = df.groupby("peer_group")[f]
        med = g.transform("median")
        mad = g.transform(lambda s: (s - s.median()).abs().median())
        scale = (1.4826 * mad).clip(lower=df[f].std() * 0.05 + 1e-6)
        z = sign * (df[f] - med) / scale
        Z[f] = z.clip(*Z_CLIP)
        df[f + "_peer_median"] = med
    return Z


def build(raw=RAW, processed=PROCESSED, seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    schools = pd.read_csv(raw / "schools.csv")
    sy = pd.read_csv(raw / "school_years.csv")
    quality = pd.read_csv(processed / "learner_quality.csv")
    df = school_indicators(schools, sy, quality)
    df["peer_group"] = assign_peer_groups(df, seed=seed)
    Z = peer_z(df)
    df.to_csv(processed / "school_features.csv", index=False)
    Z.assign(school_id=df.school_id).to_csv(processed / "school_features_z.csv", index=False)
    return df, Z


if __name__ == "__main__":
    d, z = build()
    print(d.shape, z.describe().T[["mean", "50%", "max"]].round(2))
