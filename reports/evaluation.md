# AI-ADMISE evaluation report

All results use **synthetic data with planted inflation cases** (see `admise/generate.py`). They show that the method works as designed; they are not an estimate of performance on real EMIS data, which will be noisier. Re-run this report once real data is available.

Inspection capacity assumed: **top 100 of 1000 schools (10%)**. Planted inflating schools: 100 (10%).

## 1. Model comparison (main dataset)

|                              |   roc_auc |   avg_precision |   precision_at_50 |   precision_at_100 |   recall_at_100 |   legit_changes_in_top_100 |
|:-----------------------------|----------:|----------------:|------------------:|-------------------:|----------------:|---------------------------:|
| AI-ADMISE (IF + peer groups) |      0.99 |            0.9  |              0.9  |               0.83 |            0.83 |                         17 |
| IF, no peer groups           |      0.99 |            0.86 |              0.88 |               0.85 |            0.85 |                         15 |
| Local Outlier Factor         |      0.67 |            0.52 |              0.88 |               0.47 |            0.47 |                          6 |
| Rule checklist               |      0.98 |            0.92 |              1    |               0.84 |            0.84 |                         15 |
| Growth only                  |      0.88 |            0.42 |              0.42 |               0.58 |            0.58 |                         32 |

* ROC-AUC / average precision: ranking quality over the whole list (1.0 = perfect).
* precision_at_100: share of the top 100 schools that really inflate.
* legit_changes_in_top_100: honest schools with real but unusual change (refugee influx, expansion) that reached the top list. These are expected false alarms a visit would clear.

![PR curves](figures/pr_curves.png)

## 2. Detection by type of inflation

| pattern              |   schools |   flagged_in_top_100 |   detection_rate |
|:---------------------|----------:|---------------------:|-----------------:|
| covered_jump         |        20 |                   20 |             1    |
| duplicate_learners   |        20 |                   18 |             0.9  |
| exam_class_inflation |        15 |                   13 |             0.87 |
| expansion            |        12 |                    4 |             0.33 |
| ghost_learners       |        30 |                   28 |             0.93 |
| gradual_inflation    |        15 |                    4 |             0.27 |
| normal               |       868 |                    0 |             0    |
| refugee_influx       |        20 |                   13 |             0.65 |

![By pattern](figures/detection_by_pattern.png)

## 3. Duplicate-learner matching

* Planted duplicate learner records: 2569
* Found (recall): 99.8%
* Pair precision (flagged pairs that involve a planted duplicate): 73.8%
* Low-confidence namesake pairs set aside (different valid LINs): 3175

## 4. Simulated feedback loop

Officers inspect 25 schools per round from the top of the list and record outcomes. From round 2 a supervised layer learns from verified cases and is blended with the Isolation Forest score.

|   round |   schools_inspected |   static_hits |   feedback_hits |   static_cumulative |   feedback_cumulative | supervised_layer_active   |
|--------:|--------------------:|--------------:|----------------:|--------------------:|----------------------:|:--------------------------|
|       1 |                  25 |            24 |              24 |                  24 |                    24 | False                     |
|       2 |                  50 |            21 |              25 |                  45 |                    49 | True                      |
|       3 |                  75 |            23 |              25 |                  68 |                    74 | True                      |
|       4 |                 100 |            15 |              20 |                  83 |                    94 | True                      |
|       5 |                 125 |            12 |               6 |                  95 |                   100 | True                      |
|       6 |                 150 |             4 |               0 |                  99 |                   100 | True                      |

![Feedback](figures/feedback_loop.png)

## 5. Robustness across three further synthetic datasets

Each dataset uses a different random seed (different schools, patterns and noise).

| method                       |   roc_auc mean |   roc_auc std |   avg_precision mean |   avg_precision std |   precision_at_100 mean |   precision_at_100 std |
|:-----------------------------|---------------:|--------------:|---------------------:|--------------------:|------------------------:|-----------------------:|
| AI-ADMISE (IF + peer groups) |          0.992 |         0.001 |                0.922 |               0.017 |                   0.847 |                  0.015 |
| Growth only                  |          0.892 |         0.019 |                0.513 |               0.062 |                   0.667 |                  0.038 |
| IF, no peer groups           |          0.991 |         0.003 |                0.911 |               0.018 |                   0.837 |                  0.04  |
| Local Outlier Factor         |          0.675 |         0.024 |                0.341 |               0.06  |                   0.4   |                  0.06  |
| Rule checklist               |          0.989 |         0.001 |                0.934 |               0.01  |                   0.827 |                  0.038 |
