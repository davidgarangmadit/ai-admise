"""Run the full AI-ADMISE pipeline: data -> learner checks -> features -> model -> evaluation.

    python run_pipeline.py              # use existing data/raw if present, else generate it
    python run_pipeline.py --regenerate # rebuild the synthetic dataset first
    python run_pipeline.py --evaluate   # also run the evaluation report (slower)
"""
import argparse
import time

from admise import duplicates, features, generate, model
from admise.config import RAW


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--schools", type=int, default=1000)
    ap.add_argument("--evaluate", action="store_true")
    a = ap.parse_args()
    t = time.time()
    if a.regenerate or not (RAW / "learners_2025.csv").exists():
        print("1/4 generating synthetic EMIS-like data ...")
        generate.generate(a.schools)
    print("2/4 learner-level checks (duplicates, LIN, age) ...")
    duplicates.run()
    print("3/4 feature engineering + peer groups ...")
    features.build()
    print("4/4 Isolation Forest scoring + explanations ...")
    r = model.run()
    print(r.risk_tier.value_counts().to_string())
    if a.evaluate:
        from admise import evaluate
        evaluate.main()
    print(f"done in {time.time() - t:.0f}s -> data/processed/risk_scores.csv")


if __name__ == "__main__":
    main()
