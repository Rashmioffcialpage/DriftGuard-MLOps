# DriftGuard MLOps

[![DriftGuard CI](https://github.com/Rashmioffcialpage/DriftGuard-MLOps/actions/workflows/ci.yaml/badge.svg)](https://github.com/Rashmioffcialpage/DriftGuard-MLOps/actions/workflows/ci.yaml)

A delivery-delay prediction project demonstrating data validation,
champion–challenger evaluation, drift monitoring, retraining, model tracking,
and containerized inference.

Built with Python, scikit-learn, MLflow, Evidently, FastAPI, Docker,
and GitHub Actions.

## What it demonstrates

- Reproducible generation of 10,000 synthetic delivery records.
- Data-contract validation and 29 unit tests.
- Chronological training, validation, and final-test splits.
- Model promotion requiring minimum ROC AUC and F1 scores.
- Challenger rejection when either selection metric regresses.
- Feature drift monitoring with machine-readable decisions.
- Retraining after labeled incoming data becomes available.
- Duplicate-batch detection to avoid repeated training.
- MLflow tracking of models, metrics, provenance, and gate decisions.
- A Docker API with model artifact identity checks.

## Workflow

1. Generate and validate delivery data.
2. Train an initial champion and evaluate challengers.
3. Monitor incoming features against training data.
4. Wait for outcomes before retraining.
5. Train a challenger on historical and new training rows.
6. Compare both models on historical and incoming validation sets.
7. Retain the champion if either gate fails.
8. Record the attempt in MLflow.

The demo explicitly generates synthetic outcomes for incoming data.
These labels do not represent real delivery observations.

## Observed results

Initial chronological split: 7,000 training, 1,500 validation,
and 1,500 final-test rows.

| Initial model | Validation ROC AUC | Validation F1 | Decision |
|---|---:|---:|---|
| Logistic regression | 0.960877 | 0.876827 | Initial champion |
| Random forest | 0.955056 | 0.878322 | Rejected |
| Dummy classifier | 0.500000 | 0.000000 | Rejected |

The drift demonstration identified changes in distance and warehouse load.
Retraining used 7,700 rows: 7,000 historical and 700 incoming rows.

| Validation set | Champion AUC | Challenger AUC | Gate |
|---|---:|---:|---|
| Historical: 1,500 rows | 0.960877 | 0.960916 | Passed |
| Incoming: 300 rows | 0.961019 | 0.960961 | Failed |

The retrained challenger was rejected and recorded as MLflow version 5
in the development environment. Registry version numbers vary across runs.

The final test set was not used for model selection.

## Local setup

Requires Python 3.12. Docker Desktop is required for container checks.

```bash
python3.12 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements-serving.txt
python -m pip install -e ".[dev]"
python -m pip install "mlflow>=3,<4" evidently "pandas==2.3.3" httpx

export PYTHONPATH="$PWD/src"
```

## Generate data and verify model safety

```bash
python -m driftguard.generate_data
python -m driftguard.validate_data
python -m pytest -q
python scripts/check_release_safety.py
```

The safety script bootstraps an initial local champion when needed and
checks that a rejected dummy challenger cannot replace it.

## Run the synthetic drift cycle

```bash
python scripts/run_drift_cycle.py
```

Outputs include:

- `reports/drift_normal.html`
- `reports/drift_shifted.html`
- `reports/drift_normal.json`
- `reports/drift_shifted.json`
- `reports/labeled_batch_manifest.json`
- `reports/retraining_latest.json`

The JSON decisions use explicit project thresholds. Evidently HTML uses
its own default drift methods and dataset-level threshold, so its headline
may differ from the project's retraining decision.

Feature drift indicates changed inputs; it does not prove accuracy loss.



<img width="1470" height="852" alt="Screenshot 2026-12-12 at 12 11 17 AM" src="https://github.com/user-attachments/assets/72e7551f-d1d6-485f-b109-18079776ef51" />

<img width="1470" height="852" alt="Screenshot 2026-12-12 at 12 11 43 AM" src="https://github.com/user-attachments/assets/63ce45fa-3d7d-493e-aff8-1dae8cbe78ad" />
<img width="1470" height="852" alt="Screenshot 2026-12-12 at 12 11 56 AM" src="https://github.com/user-attachments/assets/40aaff60-ccdd-4214-b30b-db29f51a4af3" />




## Serve predictions

```bash
python -m uvicorn driftguard.api:app \
  --host 127.0.0.1 --port 8010
```

Open http://127.0.0.1:8010/docs.

Available endpoints:

- `GET /health`
- `GET /model`
- `POST /predict`

## Docker

```bash
python scripts/export_release.py
docker build -t driftguard:local .
docker run --rm --name driftguard-api \
  -p 127.0.0.1:8011:8000 driftguard:local
```

In another terminal:

```bash
.venv/bin/python scripts/smoke_container.py
```

The smoke check verifies health, prediction consistency, exported model
identity, and rejection of invalid input.

## Continuous integration

GitHub Actions runs:

1. Unit tests.
2. Synthetic data generation and validation.
3. Weak-challenger rejection checks.
4. Minimum-quality checks on the retained champion.
5. Docker image build.
6. Container health, prediction, artifact, and input-validation checks.

CI bootstraps its own demo champion. It does not compare against a shared
production registry or deploy to a cloud service.

## Current scope

This is a local MLOps demonstration using synthetic data.

The API serves an exported local champion artifact. MLflow records model
versions; retraining tracking does not automatically change its champion
alias. The drift cycle runs when invoked and uses a fixed demonstration
batch.

Scheduled orchestration, DVC integration, automated registry-to-serving
promotion, and cloud deployment remain future work.


## Architecture

```mermaid
flowchart TD
    A["Synthetic delivery data"] --> B["Data validation and DVC versioning"]
    B --> C["Initial training and champion selection"]
    C --> D["Local champion artifact"]
    E["Incoming demo features"] --> F["Drift monitoring"]
    F --> G{"Drift detected?"}
    G -->|No| H["Retain champion"]
    G -->|Yes| I["Wait for labels"]
    I --> J["Train challenger"]
    J --> K{"Pass both validation gates?"}
    K -->|No| L["Record rejection in MLflow"]
    K -->|Yes| M["Update local champion"]
    M --> N["Register and synchronize MLflow alias"]
    N --> O["Explicit release gate"]
    D --> P["Export and Docker build"]
    O --> P
    P --> Q["FastAPI predictions"]
```

Dagster orchestrates the demonstration from monitoring through registry
synchronization. Container export, build, and startup are explicit commands.

## Local deployment

This project runs locally using open-source tools. No paid cloud account
or LLM API is required.

| Component | Local access |
|---|---|
| Containerized prediction API | http://127.0.0.1:8011/docs |
| Dagster | http://127.0.0.1:3000 |
| Drift reports | Generated HTML files in `reports/` |
| MLflow metadata | SQLite database in `storage/` |
| DVC remote | User-configured local directory |

