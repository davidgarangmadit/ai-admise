"""Learner-level checks: duplicate-learner matching and record-quality flags.

Duplicate matching (record linkage):
  1. Exact match on Learner Identification Number (LIN) across different schools.
  2. Fuzzy match on name within blocks of identical (date of birth, sex), across different schools.
     Names are compared with a token-sort similarity, so "Okello John" == "John Okello" and small
     spelling slips still match.
  A pair whose two records carry *different valid* LINs is treated as a probable namesake and kept
  only as low confidence.

Record-quality flags per learner:
  - missing LIN, LIN failing its check digit, age implausible for the class.

Outputs (data/processed/):
  duplicate_pairs.csv   one row per suspected duplicate pair, with confidence and reason
  learner_quality.csv   per-school aggregates used as model features
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process

from .config import CURRENT_YEAR, PROCESSED, RAW
from .generate import CLASS_ENTRY_AGE, lin_is_valid

NAME_THRESHOLD = 88  # token-sort similarity (0-100) required for a fuzzy name match


def _norm(name: str) -> str:
    return " ".join(sorted(str(name).lower().replace(".", " ").split()))


def find_duplicates(learners: pd.DataFrame) -> pd.DataFrame:
    L = learners.copy()
    L["lin_valid"] = L["lin"].map(lin_is_valid)
    pairs = []

    # 1) exact LIN matches across schools
    with_lin = L[L.lin.notna()]
    for lin, g in with_lin.groupby("lin"):
        if g.school_id.nunique() < 2:
            continue
        rows = g.to_dict("records")
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                a, b = rows[i], rows[j]
                if a["school_id"] == b["school_id"]:
                    continue
                pairs.append((a["learner_row"], b["learner_row"], 100.0, 0.99, "Same LIN in two schools"))

    # 2) fuzzy names within (dob, sex) blocks
    L["name_key"] = L.full_name.map(_norm)
    for (_, _), g in L.groupby(["dob", "sex"], sort=False):
        if len(g) < 2:
            continue
        names = g.name_key.tolist()
        sim = process.cdist(names, names, scorer=fuzz.token_sort_ratio, score_cutoff=NAME_THRESHOLD,
                            dtype=np.uint8)
        ii, jj = np.nonzero(np.triu(sim, k=1))
        if len(ii) == 0:
            continue
        sch = g.school_id.to_numpy()
        rows_ = g.learner_row.to_numpy()
        lins = g.lin.to_numpy()
        valid = g.lin_valid.to_numpy()
        for i, j in zip(ii, jj):
            if sch[i] == sch[j]:
                continue
            if isinstance(lins[i], str) and lins[i] == lins[j]:
                continue  # already captured by exact LIN rule
            s = float(sim[i, j])
            if valid[i] and valid[j]:
                conf, why = 0.25, "Same name and DOB but different valid LINs (possible namesake)"
            else:
                conf = 0.6 + 0.35 * (s - NAME_THRESHOLD) / (100 - NAME_THRESHOLD)
                why = "Same DOB and sex, matching name" + (" (exact)" if s == 100 else f" (similarity {s:.0f})")
            pairs.append((rows_[i], rows_[j], s, round(conf, 3), why))

    P = pd.DataFrame(pairs, columns=["learner_row_a", "learner_row_b", "name_similarity", "confidence", "reason"])
    look = L.set_index("learner_row")[["school_id", "full_name", "dob", "sex", "class", "lin"]]
    P = P.join(look.add_suffix("_a"), on="learner_row_a").join(look.add_suffix("_b"), on="learner_row_b")
    return P.sort_values("confidence", ascending=False).reset_index(drop=True)


def quality_flags(learners: pd.DataFrame, pairs: pd.DataFrame, min_conf: float = 0.5) -> pd.DataFrame:
    L = learners.copy()
    ref = dt.date(CURRENT_YEAR, 2, 1)
    age = L.dob.map(lambda d: (ref - d).days / 365.25)
    entry = L["class"].map(CLASS_ENTRY_AGE)
    L["age_mismatch"] = (age < entry - 1.5) | (age > entry + 7)
    L["lin_missing"] = L.lin.isna()
    L["lin_invalid"] = L.lin.notna() & ~L.lin.map(lin_is_valid)

    strong = pairs[pairs.confidence >= min_conf]
    dup_rows = set(strong.learner_row_a) | set(strong.learner_row_b)
    L["dup_flag"] = L.learner_row.isin(dup_rows)

    agg = L.groupby("school_id").agg(
        register_count=("learner_row", "size"),
        missing_lin_share=("lin_missing", "mean"),
        invalid_lin_share=("lin_invalid", "mean"),
        age_mismatch_share=("age_mismatch", "mean"),
        duplicate_share=("dup_flag", "mean"),
        duplicate_records=("dup_flag", "sum"),
    ).reset_index()
    return agg


def run(raw=RAW, out=PROCESSED) -> tuple[pd.DataFrame, pd.DataFrame]:
    out.mkdir(parents=True, exist_ok=True)
    learners = pd.read_csv(raw / "learners_2025.csv", parse_dates=["dob"])
    learners["dob"] = learners.dob.dt.date
    pairs = find_duplicates(learners)
    flags = quality_flags(learners, pairs)
    pairs.to_csv(out / "duplicate_pairs.csv", index=False)
    flags.to_csv(out / "learner_quality.csv", index=False)
    return pairs, flags


if __name__ == "__main__":
    import time
    t = time.time()
    p, f = run()
    print(f"{len(p)} pairs, {time.time() - t:.1f}s")
    print(p.reason.str.split("(").str[0].value_counts())
