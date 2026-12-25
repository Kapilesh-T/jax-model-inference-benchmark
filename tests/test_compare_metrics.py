"""Regression tests for the experiment report integrity gate."""
import copy
import json
from pathlib import Path

import pytest

from scripts.compare_metrics import compare


@pytest.fixture
def reference():
    path = Path(__file__).resolve().parents[1] / "docs/results/robustness.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_recorded_results_pass(reference):
    compare(copy.deepcopy(reference), reference)


@pytest.mark.parametrize("key,value", [
    ("norm", "L2"),
    ("threat", "different threat model"),
    ("pgd_steps", 11),
    ("pgd_restarts", 3),
])
def test_configuration_drift_rejected(reference, key, value):
    actual = copy.deepcopy(reference)
    actual[key] = value
    with pytest.raises(ValueError, match=key):
        compare(actual, reference)


@pytest.mark.parametrize("key,value", [
    ("fgsm_mean", 0.0),
    ("pgd_std", 0.5),
    ("fgsm_mean", float("nan")),
])
def test_inconsistent_aggregate_rejected(reference, key, value):
    actual = copy.deepcopy(reference)
    actual["summary"][0][key] = value
    with pytest.raises(ValueError, match=key):
        compare(actual, reference)


def test_tampered_reference_rejected(reference):
    expected = copy.deepcopy(reference)
    expected["summary"][0]["pgd_mean"] = 0.5
    with pytest.raises(ValueError, match="pgd_mean"):
        compare(reference, expected)


def test_empty_report_rejected(reference):
    actual = copy.deepcopy(reference)
    actual["trials"] = []
    with pytest.raises(ValueError, match="trials"):
        compare(actual, reference)


def test_duplicate_trial_rejected(reference):
    actual = copy.deepcopy(reference)
    actual["trials"].append(copy.deepcopy(actual["trials"][0]))
    with pytest.raises(ValueError, match="seed"):
        compare(actual, reference)


def test_missing_row_rejected(reference):
    actual = copy.deepcopy(reference)
    actual["trials"][0]["rows"].pop()
    with pytest.raises(ValueError, match="grid"):
        compare(actual, reference)


def test_invalid_accuracy_rejected(reference):
    actual = copy.deepcopy(reference)
    actual["trials"][0]["baseline"]["train_accuracy"] = True
    with pytest.raises(ValueError, match="train_accuracy"):
        compare(actual, reference)


def test_epsilon_zero_rejected(reference):
    actual = copy.deepcopy(reference)
    actual["trials"][0]["rows"][0]["pgd"] = 0.0
    with pytest.raises(ValueError, match="epsilon zero"):
        compare(actual, reference)
