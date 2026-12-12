import pytest

from driftguard.pipeline import promotion_allowed


CHAMPION = {
    "roc_auc": 0.95,
    "f1": 0.85,
    "accuracy": 0.87,
}


def metrics(auc=0.96, f1=0.86, accuracy=0.88):
    return {"roc_auc": auc, "f1": f1, "accuracy": accuracy}


def test_better_candidate_passes():
    assert promotion_allowed(metrics(), CHAMPION)


def test_equal_candidate_passes_current_policy():
    assert promotion_allowed(CHAMPION.copy(), CHAMPION)


def test_auc_regression_blocks_even_when_f1_improves():
    assert not promotion_allowed(
        metrics(auc=0.94, f1=0.90),
        CHAMPION,
    )


def test_f1_regression_blocks_even_when_auc_improves():
    assert not promotion_allowed(
        metrics(auc=0.97, f1=0.84),
        CHAMPION,
    )


@pytest.mark.parametrize(
    "candidate",
    [
        metrics(auc=0.84),
        metrics(f1=0.74),
        metrics(auc=0.50, f1=0.0),
    ],
)
def test_minimum_quality_required_for_initial_model(candidate):
    assert not promotion_allowed(candidate)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
@pytest.mark.parametrize("metric", ["roc_auc", "f1", "accuracy"])
def test_nonfinite_candidate_metrics_block(metric, value):
    candidate = metrics()
    candidate[metric] = value
    assert not promotion_allowed(candidate, CHAMPION)


def test_acceptable_initial_model_passes():
    assert promotion_allowed(metrics())
