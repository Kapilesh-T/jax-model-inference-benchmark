"""Compare independently generated robustness metrics against recorded results."""
import argparse
from itertools import pairwise
import json
import math
import statistics
from pathlib import Path


def _unit_interval(value, name):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a finite number in [0, 1]")


def _validate_report(report):
    """Check that a report's summary is derived from its own nonempty trials."""
    trials, summary = report["trials"], report["summary"]
    if not trials or not summary:
        raise ValueError("report must contain trials and summary rows")
    epsilons = [row["epsilon"] for row in summary]
    for epsilon in epsilons:
        _unit_interval(epsilon, "epsilon")
    if epsilons[0] != 0 or any(a >= b for a, b in pairwise(epsilons)):
        raise ValueError("epsilon grid must start at zero and increase strictly")

    seeds = set()
    for trial in trials:
        baseline = trial["baseline"]
        if type(baseline["seed"]) is not int or baseline["seed"] in seeds:
            raise ValueError("duplicate or invalid trial seed")
        seeds.add(baseline["seed"])
        if baseline["epochs"] != report["epochs"]:
            raise ValueError("inconsistent trial epoch count")
        for key in ("clean_accuracy", "train_accuracy"):
            _unit_interval(baseline[key], key)
        if [r["epsilon"] for r in trial["rows"]] != epsilons:
            raise ValueError("trial and summary epsilon grids do not match")
        for row in trial["rows"]:
            _unit_interval(row["epsilon"], "epsilon")
            for attack in ("fgsm", "pgd"):
                _unit_interval(row[attack], attack)
                if row["epsilon"] == 0 and row[attack] != baseline["clean_accuracy"]:
                    raise ValueError("epsilon zero must match clean accuracy")

    for i, row in enumerate(summary):
        for attack in ("fgsm", "pgd"):
            values = [trial["rows"][i][attack] for trial in trials]
            for suffix, measured in (("mean", statistics.fmean(values)),
                                     ("std", statistics.pstdev(values))):
                key = f"{attack}_{suffix}"
                _unit_interval(row[key], key)
                if not math.isclose(row[key], measured, rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"{key} does not match trials at epsilon={row['epsilon']}")


def compare(actual, expected, tolerance=0.02):
    _unit_interval(tolerance, "tolerance")
    for key in ("pgd_steps", "epochs", "norm", "threat"):
        if actual[key] != expected[key]:
            raise ValueError(f"experiment configuration changed: {key}")
    actual_restarts = actual.get("pgd_restarts", 1)
    expected_restarts = expected.get("pgd_restarts", 1)
    if (type(actual_restarts) is not int or not 1 <= actual_restarts <= 20
            or actual_restarts != expected_restarts):
        raise ValueError("experiment configuration changed: pgd_restarts")
    _validate_report(actual)
    _validate_report(expected)
    for new, old in zip(actual["trials"], expected["trials"], strict=True):
        if new["baseline"]["seed"] != old["baseline"]["seed"]:
            raise ValueError("seed mismatch")
        for name in ("train_n", "test_n"):
            if new["baseline"][name] != old["baseline"][name]:
                raise ValueError("dataset split changed")
        for key in ("clean_accuracy", "train_accuracy"):
            if not abs(new["baseline"][key] - old["baseline"][key]) <= tolerance:
                raise ValueError(f"{key} drift beyond tolerance")
        for row, reference in zip(new["rows"], old["rows"], strict=True):
            if row["epsilon"] != reference["epsilon"]:
                raise ValueError("epsilon mismatch")
            for key in ("fgsm", "pgd"):
                if not abs(row[key] - reference[key]) <= tolerance:
                    raise ValueError(f"{key} drift beyond tolerance at epsilon={row['epsilon']}")
            if row["epsilon"] == 0 and (row["fgsm"] != new["baseline"]["clean_accuracy"]
                                        or row["pgd"] != new["baseline"]["clean_accuracy"]):
                raise ValueError("epsilon zero must match clean accuracy")
    print(f"All per-seed metrics match within {tolerance:.3f} absolute accuracy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("expected", type=Path)
    args = parser.parse_args()
    compare(json.loads(args.actual.read_text()), json.loads(args.expected.read_text()))


if __name__ == "__main__":
    main()
