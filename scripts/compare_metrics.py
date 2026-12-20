"""Compare independently generated robustness metrics against recorded results."""
import argparse
import json
from pathlib import Path


def compare(actual, expected, tolerance=0.02):
    if actual["pgd_steps"] != expected["pgd_steps"] or actual["epochs"] != expected["epochs"]:
        raise ValueError("experiment configuration changed")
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
