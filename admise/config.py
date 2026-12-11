"""Central configuration. Every number marked ASSUMPTION is a placeholder for the synthetic
prototype and should be replaced with official MoES / EMIS values when real data is available."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FEEDBACK_FILE = PROCESSED / "officer_feedback.csv"
AUDIT_FILE = PROCESSED / "audit_log.csv"

YEARS = [2021, 2022, 2023, 2024, 2025]
CURRENT_YEAR = YEARS[-1]

# ASSUMPTION: annual capitation grant per learner in UGX (illustrative, not official rates).
CAPITATION_UGX = {"Primary": 20_000, "Secondary": 141_000}

# Final (examination) class per level: P7 sits PLE, S4 sits UCE (UNEB).
FINAL_CLASS = {"Primary": "P7", "Secondary": "S4"}

# Risk tiers by percentile of the anomaly score.
TIER_HIGH_PCT = 0.95    # top 5%   -> High: schedule verification visit
TIER_MEDIUM_PCT = 0.85  # next 10% -> Medium: desk review / phone check

# Feedback loop: minimum verified cases (with both outcomes) before the supervised layer is used.
MIN_FEEDBACK_LABELS = 20
FEEDBACK_BLEND = 0.5  # weight of the supervised probability in the blended risk score

RANDOM_SEED = 42
