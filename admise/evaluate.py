"""Evaluation (CRISP-DM: evaluation; DSRM: demonstration + evaluation).

Compares AI-ADMISE with simpler alternatives on the planted ground truth:
  * AI-ADMISE         Isolation Forest on peer-normalised indicators (the proposed model)
  * IF, no peer groups Isolation Forest on standardised raw indicators (ablation: value of clustering)
  * LOF               Local Outlier Factor on the same indicators (alternative anomaly model)
  * Rule checklist    count of fixed-threshold breaches, like a manual desk review
  * Growth only       rank by enrolment growth alone (what a simple trend check would do)
Also: duplicate-matcher accuracy, per-pattern detection, false alarms on legitimate changes,
a simulated officer feedback loop, and robustness across several random datasets.

Writes reports/evaluation.md, reports/metrics.json and figures in reports/figures/.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import duplicates, features, feedback, generate, model  # noqa: E402
from .config import FIGURES, PROCESSED, RANDOM_SEED, RAW, REPORTS  # noqa: E402
from .features import FEATURES  # noqa: E402

K_INSPECT = 100  # inspection capacity used for precision/recall@K (10% of schools)
LEGIT = ("refugee_influx", "expansion")
# palette (dataviz reference instance)
C_MAIN, C_ALT, C_ALT2, C_GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"


# ---------------------------------------------------------------------------------------------
def method_scores(df: pd.DataFrame, Z: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    feats = list(FEATURES)
    out = {}
    m = model.fit_isolation_forest(Z, seed)
    out["AI-ADMISE (IF + peer groups)"] = model.anomaly_score(m, Z)

    raw = df[feats].to_numpy()
    signs = np.array([FEATURES[f][0] for f in feats])
    raw_s = StandardScaler().fit_transform(raw) * signs
    out["IF, no peer groups"] = -IsolationForest(n_estimators=500, random_state=seed).fit(raw_s).score_samples(raw_s)

    lof = LocalOutlierFactor(n_neighbors=35).fit(Z[feats].to_numpy())
    out["Local Outlier Factor"] = -lof.negative_outlier_factor_

    lvl_ptr = df.groupby("level").pupil_teacher_ratio.transform("median")
    rules = ((df.growth_1y > 0.20).astype(int) + (df.attendance_ratio < 0.70) + (df.pupil_teacher_ratio > 1.5 * lvl_ptr)
             + (df.uneb_ratio < 0.85) + (df.duplicate_share > 0.05) + (df.missing_lin_share > 0.15)
             + (df.invalid_lin_share > 0.03) + (df.age_mismatch_share > 0.03))
    out["Rule checklist"] = rules.to_numpy() + 0.01 * df.growth_1y.rank(pct=True).to_numpy()
    out["Growth only"] = df.growth_1y.to_numpy()
    return out


def metrics(y: np.ndarray, s: np.ndarray, pattern: np.ndarray, k: int = K_INSPECT) -> dict:
    order = np.argsort(-s)
    top = order[:k]
    return {
        "roc_auc": roc_auc_score(y, s),
        "avg_precision": average_precision_score(y, s),
        "precision_at_50": y[order[:50]].mean(),
        f"precision_at_{k}": y[top].mean(),
        f"recall_at_{k}": y[top].sum() / y.sum(),
        f"legit_changes_in_top_{k}": int(np.isin(pattern[top], LEGIT).sum()),
    }


def load(raw: Path, processed: Path):
    df = pd.read_csv(processed / "school_features.csv")
    Z = pd.read_csv(processed / "school_features_z.csv").drop(columns="school_id")
    truth = pd.read_csv(raw / "ground_truth.csv").set_index("school_id").loc[df.school_id].reset_index()
    return df, Z, truth


def duplicate_matcher_metrics(raw: Path, processed: Path) -> dict:
    p = pd.read_csv(processed / "duplicate_pairs.csv")
    t = pd.read_csv(raw / "learner_truth.csv").set_index("learner_row").record_kind
    s = p[p.confidence >= 0.5]
    flagged = set(s.learner_row_a) | set(s.learner_row_b)
    dups = set(t[t == "duplicate"].index)
    pair_ok = s.learner_row_a.map(t).eq("duplicate") | s.learner_row_b.map(t).eq("duplicate")
    return {"planted_duplicate_records": len(dups), "recall": len(dups & flagged) / max(len(dups), 1),
            "pair_precision": float(pair_ok.mean()), "pairs_flagged": int(len(s)),
            "low_confidence_namesake_pairs": int((p.confidence < 0.5).sum())}


def simulate_feedback(Z, anomaly, y, rounds: int = 6, batch: int = 25) -> pd.DataFrame:
    """Officers inspect `batch` schools per round from the top of the current list; their verified
    outcomes are fed back. Compare with a static list that never learns."""
    n = len(y)
    static_order = np.argsort(-anomaly)
    inspected = []
    rows = []
    static_found = learn_found = 0
    for r in range(1, rounds + 1):
        labels = pd.Series(y[inspected], index=inspected) if inspected else pd.Series(dtype=int)
        score, prob, clf = feedback.blend(Z, anomaly, labels)
        cand = [i for i in np.argsort(-score) if i not in set(inspected)][:batch]
        learn_hits = int(y[cand].sum())
        learn_found += learn_hits
        inspected += cand
        st = static_order[(r - 1) * batch: r * batch]
        static_hits = int(y[st].sum())
        static_found += static_hits
        rows.append({"round": r, "schools_inspected": r * batch, "static_hits": static_hits,
                     "feedback_hits": learn_hits, "static_cumulative": static_found,
                     "feedback_cumulative": learn_found, "supervised_layer_active": clf is not None})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
def _style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT2)
    ax.set_ylabel(ylabel, color=TEXT2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#cccccc")
    ax.tick_params(colors=TEXT2)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def figures(y, scores: dict, pattern, fb: pd.DataFrame, scored: pd.DataFrame):
    FIGURES.mkdir(parents=True, exist_ok=True)
    # 1. precision-recall curves
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {"AI-ADMISE (IF + peer groups)": C_MAIN, "Rule checklist": C_ALT, "Growth only": C_ALT2}
    for name, col in colors.items():
        p, r, _ = precision_recall_curve(y, scores[name])
        ax.plot(r, p, color=col, linewidth=2, label=f"{name} (AP {average_precision_score(y, scores[name]):.2f})")
    ax.axhline(y.mean(), color=C_GRAY, linewidth=1, linestyle="--", label=f"Random ({y.mean():.2f})")
    _style(ax, "Precision vs recall on planted inflation cases", "Recall (share of inflating schools found)",
           "Precision (share of flags that are real)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGURES / "pr_curves.png", dpi=150)
    plt.close(fig)

    # 2. detection rate in top-K by pattern
    sc = scores["AI-ADMISE (IF + peer groups)"]
    top = np.zeros(len(y), bool)
    top[np.argsort(-sc)[:K_INSPECT]] = True
    order = ["ghost_learners", "covered_jump", "duplicate_learners", "exam_class_inflation", "gradual_inflation",
             "refugee_influx", "expansion", "normal"]
    labels = {"ghost_learners": "Ghost learners", "covered_jump": "Jump + inflated attendance",
              "duplicate_learners": "Duplicate learners", "exam_class_inflation": "Exam-class (UNEB) mismatch",
              "gradual_inflation": "Gradual inflation", "refugee_influx": "Refugee influx (legitimate)",
              "expansion": "Expansion (legitimate)", "normal": "Normal schools"}
    rates = [top[pattern == p].mean() for p in order]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    cols = [C_MAIN] * 5 + [C_ALT] * 2 + [C_GRAY]
    bars = ax.barh([labels[p] for p in order][::-1], rates[::-1], color=cols[::-1], height=0.6)
    for b, v in zip(bars, rates[::-1]):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"{v:.0%}", va="center", fontsize=9, color=TEXT)
    _style(ax, f"Share of each school type in the top {K_INSPECT} inspection list", "Share flagged", "")
    ax.grid(axis="x", color="#eeeeee")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.12)
    fig.tight_layout()
    fig.savefig(FIGURES / "detection_by_pattern.png", dpi=150)
    plt.close(fig)

    # 3. feedback loop
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(fb.schools_inspected, fb.feedback_cumulative, color=C_MAIN, linewidth=2, marker="o", markersize=6,
            label="With officer feedback")
    ax.plot(fb.schools_inspected, fb.static_cumulative, color=C_GRAY, linewidth=2, marker="o", markersize=6,
            label="Static ranking (no feedback)")
    _style(ax, "Inflating schools found as inspections proceed", "Schools inspected", "Inflating schools found")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "feedback_loop.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def evaluate_dataset(raw: Path, processed: Path, seed: int):
    df, Z, truth = load(raw, processed)
    y = truth.is_inflated.to_numpy()
    pattern = truth.pattern.to_numpy()
    scores = method_scores(df, Z, seed)
    return df, Z, y, pattern, scores, {k: metrics(y, v, pattern) for k, v in scores.items()}


def robustness(seeds=(7, 123, 2024), n_schools: int = 1000) -> pd.DataFrame:
    rows = []
    for s in seeds:
        tmp = Path(tempfile.mkdtemp(prefix=f"admise_{s}_"))
        raw, proc = tmp / "raw", tmp / "processed"
        generate.generate(n_schools, s, raw)
        duplicates.run(raw, proc)
        features.build(raw, proc, seed=s)
        *_, m = evaluate_dataset(raw, proc, s)
        for meth, v in m.items():
            rows.append({"seed": s, "method": meth, **v})
        shutil.rmtree(tmp)
        print(f"  seed {s} done")
    return pd.DataFrame(rows)


def main(robust: bool = True):
    REPORTS.mkdir(exist_ok=True)
    df, Z, y, pattern, scores, m = evaluate_dataset(RAW, PROCESSED, RANDOM_SEED)
    table = pd.DataFrame(m).T
    dup = duplicate_matcher_metrics(RAW, PROCESSED)
    main_score = scores["AI-ADMISE (IF + peer groups)"]
    fb = simulate_feedback(Z, main_score, y)
    scored = pd.read_csv(PROCESSED / "risk_scores.csv")
    figures(y, scores, pattern, fb, scored)

    top = np.zeros(len(y), bool)
    top[np.argsort(-main_score)[:K_INSPECT]] = True
    by_pattern = pd.DataFrame({"pattern": pattern, "in_top": top}).groupby("pattern").agg(
        schools=("in_top", "size"), flagged_in_top_100=("in_top", "sum"), detection_rate=("in_top", "mean"))

    rob_file = REPORTS / "robustness.csv"
    if robust and not rob_file.exists():
        robustness().to_csv(rob_file, index=False)
    rob = pd.read_csv(rob_file) if rob_file.exists() else None
    result = {"main_dataset": table.to_dict(orient="index"), "duplicate_matcher": dup,
              "by_pattern": by_pattern.to_dict(orient="index"), "feedback_simulation": fb.to_dict(orient="records")}
    if rob is not None:
        ra = rob.groupby("method")[["roc_auc", "avg_precision", f"precision_at_{K_INSPECT}"]].agg(["mean", "std"])
        ra.columns = [f"{a}_{b}" for a, b in ra.columns]
        result["robustness"] = ra.round(3).to_dict(orient="index")
    (REPORTS / "metrics.json").write_text(json.dumps(result, indent=2, default=float))

    fmt = table.copy()
    for c in fmt.columns:
        if c.startswith("legit"):
            fmt[c] = fmt[c].astype(int).astype(str)
        else:
            fmt[c] = fmt[c].map(lambda v: f"{v:.2f}")
    md = ["# AI-ADMISE evaluation report", "",
          "All results use **synthetic data with planted inflation cases** (see `admise/generate.py`). "
          "They show that the method works as designed; they are not an estimate of performance on real "
          "EMIS data, which will be noisier. Re-run this report once real data is available.", "",
          f"Inspection capacity assumed: **top {K_INSPECT} of {len(y)} schools (10%)**. "
          f"Planted inflating schools: {int(y.sum())} ({y.mean():.0%}).", "",
          "## 1. Model comparison (main dataset)", "", fmt.to_markdown(), "",
          "* ROC-AUC / average precision: ranking quality over the whole list (1.0 = perfect).",
          f"* precision_at_{K_INSPECT}: share of the top {K_INSPECT} schools that really inflate.",
          f"* legit_changes_in_top_{K_INSPECT}: honest schools with real but unusual change (refugee influx, expansion) "
          "that reached the top list. These are expected false alarms a visit would clear.", "",
          "![PR curves](figures/pr_curves.png)", "",
          "## 2. Detection by type of inflation", "", by_pattern.round(2).to_markdown(), "",
          "![By pattern](figures/detection_by_pattern.png)", "",
          "## 3. Duplicate-learner matching", "",
          f"* Planted duplicate learner records: {dup['planted_duplicate_records']}",
          f"* Found (recall): {dup['recall']:.1%}",
          f"* Pair precision (flagged pairs that involve a planted duplicate): {dup['pair_precision']:.1%}",
          f"* Low-confidence namesake pairs set aside (different valid LINs): {dup['low_confidence_namesake_pairs']}", "",
          "## 4. Simulated feedback loop", "",
          "Officers inspect 25 schools per round from the top of the list and record outcomes. From round 2 "
          "a supervised layer learns from verified cases and is blended with the Isolation Forest score.", "",
          fb.to_markdown(index=False), "", "![Feedback](figures/feedback_loop.png)", ""]
    if rob is not None:
        agg = rob.groupby("method")[["roc_auc", "avg_precision", f"precision_at_{K_INSPECT}"]].agg(["mean", "std"])
        agg.columns = [f"{a} {b}" for a, b in agg.columns]
        md += ["## 5. Robustness across three further synthetic datasets", "",
               "Each dataset uses a different random seed (different schools, patterns and noise).", "",
               agg.round(3).to_markdown(), ""]
    (REPORTS / "evaluation.md").write_text("\n".join(md))
    print(table.round(3).to_string())
    print(fb.to_string())
    return result


if __name__ == "__main__":
    import sys
    main(robust="--quick" not in sys.argv)
