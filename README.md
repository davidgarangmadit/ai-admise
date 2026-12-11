# AI-ADMISE

**AI-based anomaly detection for inflated student enrolment in government-funded schools in Uganda.**
Group 7, System Analysis and Design, Master of Information Systems.

AI-ADMISE ranks UPE/USE schools by how unusual their reported enrolment looks compared with similar
schools and with their own history, explains each flag in plain language, and gives inspection officers
a prioritised list to verify. **It flags schools for verification. It never accuses a school or withholds
funds automatically.**

> **Data notice.** Real EMIS, UNEB and capitation-grant data were not available, so this prototype runs on a
> realistic *synthetic* dataset with planted, labelled inflation cases (`admise/generate.py`). All results
> describe the method on that data, not real-world performance. Swap in real extracts with the same columns
> (see *Data dictionary*) to run it for real.

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py --regenerate   # build data, run checks, score schools (~3 min)
python -m admise.evaluate             # evaluation report + figures (~10 min; --quick skips robustness)
streamlit run app.py                  # dashboard at http://localhost:8501
```

The zip ships with scored results, so `streamlit run app.py` works straight away. The 47 MB learner register is left out
and is rebuilt identically (fixed random seed) by `run_pipeline.py --regenerate`.

## What is in the box

| Slide 9 function | Where it is built |
|---|---|
| Data integration (EMIS, census, grants, UNEB, learner IDs) | `admise/generate.py` (synthetic sources), `admise/features.py` (integration) |
| Anomaly models: Isolation Forest, clustering, time series | `admise/model.py` (Isolation Forest), `features.assign_peer_groups` (k-means peer groups), `growth_1y` and `trend_deviation` (time series) |
| Duplicate detection (names, DOB, IDs) | `admise/duplicates.py` (exact LIN + fuzzy name within DOB/sex blocks) |
| Risk scoring that shows why | `model.contributions` + `model.reason_text` |
| Inspection priority, ranked list | `data/processed/risk_scores.csv`, dashboard *Inspection list* |
| Dashboards, district and national | `app.py` *Overview* |
| Feedback loop | `admise/feedback.py`, dashboard *School profile* and *Model & feedback loop* |
| Audit and role-based access | `feedback.audit`, roles in the dashboard sidebar (simulated in the prototype) |

## How it works

1. **Learner-level checks** (`duplicates.py`). Each learner record is checked for a missing Learner ID (LIN),
   a LIN that fails its check digit, and an age that is implausible for the class. Records are linked across
   schools by identical LIN, or by the same date of birth and sex with a near-identical name
   (token-sort similarity ≥ 88, so "Okello John" matches "Jhon Okello"). Pairs with two *different valid*
   LINs are kept as low-confidence namesakes.
2. **Indicators** (`features.py`), 13 per school for the current year:
   growth and break from own trend; attendance share of enrolment and its change; learners per teacher and its
   change; learners per classroom; UNEB candidates vs exam-class enrolment; exam-class share change; share of
   duplicate learners, missing LIN, invalid LIN, implausible age.
3. **Peer groups** (k-means, 8 groups) on context only: level, urban/rural, region, refugee-hosting district,
   baseline size. Each indicator becomes a robust z-score against the peer median, one-sided so only the
   direction consistent with inflation can raise risk.
4. **Isolation Forest** (500 trees) scores every school. Risk score = percentile (0-100).
   Tiers: **High** = top 5% (visit), **Medium** = next 10% (desk review), **Low** = rest.
5. **Explanations.** Each indicator is reset to the peer median and the drop in anomaly score is measured; the
   biggest drops become the reasons, e.g. *"Learners per teacher on payroll: 107; similar schools: 50"*.
6. **Feedback loop.** Officers record outcomes. After 20 verified schools with both outcomes, a logistic
   regression learns from them and is blended 50/50 with the Isolation Forest score.

## Results on synthetic data (1,000 schools, 10% planted inflation)

See `reports/evaluation.md` for the full report and figures. Headline (main dataset, top 100 = 10% inspected):

| Method | ROC-AUC | Avg. precision | Precision in top 100 |
|---|---|---|---|
| **AI-ADMISE** (IF + peer groups) | 0.99 | 0.90 | 0.83 |
| Rule checklist (8 fixed thresholds) | 0.98 | 0.92 | 0.84 |
| Growth only | 0.88 | 0.42 | 0.58 |
| Local Outlier Factor | 0.68 | 0.52 | 0.47 |

Honest reading: a well-tuned rule checklist does about as well **on this data**, but its thresholds were
written by us knowing exactly which patterns were planted. Isolation Forest got there with no thresholds and
no labelled cases, which is the realistic starting position in Uganda. With simulated officer feedback,
inflating schools found in the first 100 inspections rose from 83 to 94. Gradual inflation is the weakest
pattern and refugee-hosting schools with real influx are the main false alarms; both are discussed in the
write-up.

## Data dictionary (what real data must provide)

| File | Key columns |
|---|---|
| `schools.csv` | school_id (EMIS no.), school_name, district, region, level, location, ownership, refugee_hosting_district |
| `school_years.csv` | school_id, year, enrolment_reported, boys, girls, final_class_enrolment, avg_daily_attendance, teachers_on_payroll, classrooms, uneb_candidates, capitation_grant_ugx |
| `learners_2025.csv` | learner_row, school_id, class, sex, full_name, dob, lin |
| `districts.csv` | district, region, refugee_hosting, school_age_population (census projection) |
| `ground_truth.csv` | *synthetic only*: planted pattern per school, used only by `evaluate.py` |

## Assumptions to replace with official values

* Capitation rates (UGX 20,000 primary, 141,000 secondary per learner per year) in `admise/config.py` are placeholders.
* The LIN format (`UL` + 9 digits + Luhn check digit) is invented for the prototype; use the real LIN validation rule.
* Attendance is a term average from registers or head counts; real sources may be patchier.
* Tier cut-offs (5% / 10%) assume inspection capacity of about 15% of schools a cycle.

## Project layout

```
admise/   config, generate, duplicates, features, model, feedback, evaluate
app.py    Streamlit dashboard
run_pipeline.py
data/raw/        input tables (synthetic)
data/processed/  learner_quality, school_features, risk_scores, duplicate_pairs, feedback, audit log
reports/         evaluation.md, metrics.json, figures/
docs/            write-up and screenshots
```
