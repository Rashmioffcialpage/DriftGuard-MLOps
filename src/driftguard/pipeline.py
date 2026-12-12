from pathlib import Path
import argparse
import hashlib
import json
import uuid

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from driftguard.validate_data import validate_data

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PROCESSED = ROOT / "data/processed"

NUMERIC = [
    "distance_km",
    "package_weight_kg",
    "warehouse_load",
    "promised_delivery_days",
]
CATEGORICAL = ["carrier", "shipping_mode"]
FEATURES = NUMERIC + CATEGORICAL

MIN_AUC = 0.85
MIN_F1 = 0.75


def build_model(kind):
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            CATEGORICAL,
        ),
    ])

    if kind == "logistic":
        classifier = LogisticRegression(max_iter=1000, random_state=42)
    elif kind == "forest":
        classifier = RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )
    else:
        classifier = DummyClassifier(strategy="prior")

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier),
    ])


def evaluate(model, data):
    actual = data["is_late"]
    probabilities = model.predict_proba(data[FEATURES])[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "roc_auc": float(roc_auc_score(actual, probabilities)),
        "f1": float(f1_score(actual, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(actual, predictions)),
    }


def promotion_allowed(candidate, champion=None):
    values = list(candidate.values())
    if not all(np.isfinite(value) for value in values):
        return False

    if candidate["roc_auc"] < MIN_AUC or candidate["f1"] < MIN_F1:
        return False

    if champion is not None:
        # Reject a regression in either gated metric.
        if candidate["roc_auc"] < champion["roc_auc"]:
            return False
        if candidate["f1"] < champion["f1"]:
            return False

    return True


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=["forest", "dummy"],
                        default="forest")
    args = parser.parse_args()

    for directory in [MODELS, REPORTS, PROCESSED]:
        directory.mkdir(parents=True, exist_ok=True)

    source = ROOT / "data/raw/deliveries.csv"
    data = pd.read_csv(source)
    validation = validate_data(data)

    if not validation["passed"]:
        raise SystemExit(f"Data rejected: {validation['errors']}")

    data["order_date"] = pd.to_datetime(data["order_date"], utc=True)
    data = data.sort_values(["order_date", "order_id"]).reset_index(drop=True)

    first = int(len(data) * 0.70)
    second = int(len(data) * 0.85)

    train = data.iloc[:first].copy()
    valid = data.iloc[first:second].copy()
    test = data.iloc[second:].copy()

    if min(len(train), len(valid), len(test)) < 10:
        raise SystemExit("Insufficient rows for three dataset splits.")

    if train["order_date"].max() >= valid["order_date"].min():
        raise SystemExit("Training and validation timestamps overlap.")
    if valid["order_date"].max() >= test["order_date"].min():
        raise SystemExit("Validation and test timestamps overlap.")

    for name, frame in [("train", train), ("validation", valid), ("test", test)]:
        if frame["is_late"].nunique() != 2:
            raise SystemExit(f"{name} must contain both target classes.")
        frame.to_csv(PROCESSED / f"{name}.csv", index=False)

    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    pointer = MODELS / "champion.json"

    if pointer.exists():
        current = json.loads(pointer.read_text(encoding="utf-8"))

        if current["source_sha256"] != source_hash:
            raise SystemExit(
                "Source changed. Refusing to reuse potentially overlapping "
                "splits. Keep this dataset fixed for the initial demo."
            )

        champion = joblib.load(MODELS / current["artifact"])
    else:
        print("Training initial logistic-regression champion...")
        champion = build_model("logistic")
        champion.fit(train[FEATURES], train["is_late"])
        initial_metrics = evaluate(champion, valid)

        if not promotion_allowed(initial_metrics):
            raise SystemExit(
                f"Initial model failed minimum quality: {initial_metrics}"
            )

        artifact = f"logistic-{uuid.uuid4().hex}.joblib"
        joblib.dump(champion, MODELS / artifact)
        current = {
            "model_type": "logistic",
            "artifact": artifact,
            "source_sha256": source_hash,
        }
        write_json(pointer, current)

    champion_metrics = evaluate(champion, valid)

    print(f"Training {args.candidate} challenger...")
    candidate = build_model(args.candidate)
    candidate.fit(train[FEATURES], train["is_late"])
    candidate_metrics = evaluate(candidate, valid)

    approved = promotion_allowed(candidate_metrics, champion_metrics)
    candidate_artifact = f"{args.candidate}-{uuid.uuid4().hex}.joblib"
    joblib.dump(candidate, MODELS / candidate_artifact)

    if approved:
        previous = current
        current = {
            "model_type": args.candidate,
            "artifact": candidate_artifact,
            "source_sha256": source_hash,
        }
        write_json(MODELS / "previous_champion.json", previous)
        write_json(pointer, current)

    report = {
        "source_sha256": source_hash,
        "split_rows": {
            "train": len(train),
            "validation": len(valid),
            "test": len(test),
        },
        "features": FEATURES,
        "threshold": 0.5,
        "minimum_roc_auc": MIN_AUC,
        "minimum_f1": MIN_F1,
        "champion_validation": champion_metrics,
        "candidate_validation": candidate_metrics,
        "candidate_type": args.candidate,
        "candidate_artifact": candidate_artifact,
        "promoted": approved,
        "active_champion": current,
        "final_test_evaluated": False,
    }

    write_json(REPORTS / f"promotion_{args.candidate}.json", report)

    print("\nVALIDATION RESULTS")
    print("Champion:", json.dumps(champion_metrics, indent=2))
    print("Candidate:", json.dumps(candidate_metrics, indent=2))
    print("\nPROMOTED" if approved else "\nBLOCKED — Champion retained")
    print("Active champion:", current["model_type"])
    print(f"Splits: {len(train)} / {len(valid)} / {len(test)}")
    print("Final test set saved; not used for model selection.")

    # A rejected candidate returns failure for future CI deployment gating.
    if not approved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
