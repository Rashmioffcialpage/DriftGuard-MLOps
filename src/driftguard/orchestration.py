"""Orchestrate the fixed synthetic drift demonstration."""

from pathlib import Path
import json
import os
import subprocess
import sys

from dagster import (
    DefaultScheduleStatus,
    Definitions,
    RetryPolicy,
    ScheduleDefinition,
    job,
    op,
)

ROOT = Path(__file__).resolve().parents[2]


def run_module(context, module):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    context.log.info(f"Running {module}")
    subprocess.run(
        [sys.executable, "-m", module],
        cwd=ROOT,
        env=env,
        check=True,
    )


@op(retry_policy=RetryPolicy(max_retries=1, delay=5))
def monitor_demo(context) -> bool:
    run_module(context, "driftguard.monitor")
    report = json.loads(
        (ROOT / "reports/drift_shifted.json").read_text()
    )
    detected = bool(report["drift_detected"])
    context.log.info(f"Drift detected: {detected}")
    return detected


@op
def prepare_demo_labels(context, drift_detected: bool) -> bool:
    if not drift_detected:
        context.log.info("No drift; demo labeling skipped.")
        return False

    run_module(context, "driftguard.label_demo_batch")
    return True


@op
def retrain_and_gate(context, labels_ready: bool) -> bool:
    if not labels_ready:
        context.log.info("No labeled drift batch; training skipped.")
        return False

    run_module(context, "driftguard.retrain")
    report = json.loads(
        (ROOT / "reports/retraining_latest.json").read_text()
    )
    context.log.info(f"Promotion approved: {report['promoted']}")
    return True


@op
def record_attempt(context, evaluated: bool) -> bool:
    if not evaluated:
        context.log.info("No retraining attempt to record.")
        return False

    run_module(context, "driftguard.track_retraining")
    context.log.info("Retraining attempt recorded or already present.")
    return True


@op
def synchronize_registry(context, recorded: bool):
    if not recorded:
        context.log.info("No recorded attempt; registry sync skipped.")
        return

    run_module(context, "driftguard.sync_registry")


@job
def drift_demo_job():
    synchronize_registry(
        record_attempt(
            retrain_and_gate(
                prepare_demo_labels(monitor_demo())
            )
        )
    )


daily_demo = ScheduleDefinition(
    name="daily_drift_demo",
    job=drift_demo_job,
    cron_schedule="0 9 * * *",
    execution_timezone="America/New_York",
    default_status=DefaultScheduleStatus.STOPPED,
)

defs = Definitions(
    jobs=[drift_demo_job],
    schedules=[daily_demo],
)
