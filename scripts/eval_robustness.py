"""Offline, white-box robustness experiment against owned educational weights."""
import argparse
import json
import math
import numbers
from pathlib import Path

import jax
import numpy as np

from jax_model_inference_benchmark.attacks import fgsm, pgd
from jax_model_inference_benchmark.model import accuracy
from scripts.train_baseline import run

EPSILONS = (0., .05, .10, .15, .20, .30)
SEEDS = (42, 43, 44, 45, 46)


def _validate_experiment(seeds, epsilons, epochs, steps):
    """Reject malformed experiment plans before training or attack execution."""
    if isinstance(seeds, (str, bytes)):
        raise ValueError("seeds must be a non-empty sequence of unique integers")
    try:
        seed_values = tuple(seeds)
    except TypeError as exc:
        raise ValueError("seeds must be a non-empty sequence of unique integers") from exc
    if (not seed_values
            or any(not isinstance(seed, numbers.Integral) or isinstance(seed, bool)
                   for seed in seed_values)):
        raise ValueError("seeds must be a non-empty sequence of unique integers")
    seed_values = tuple(int(seed) for seed in seed_values)
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")

    if isinstance(epsilons, (str, bytes)):
        raise ValueError("epsilons must be a non-empty increasing sequence in [0, 1]")
    try:
        epsilon_values = tuple(epsilons)
    except TypeError as exc:
        raise ValueError("epsilons must be a non-empty increasing sequence in [0, 1]") from exc
    if (not epsilon_values or epsilon_values[0] != 0
            or any(not isinstance(value, numbers.Real) or isinstance(value, bool)
                   or not math.isfinite(float(value)) or not 0 <= value <= 1
                   for value in epsilon_values)
            or any(left >= right for left, right in zip(epsilon_values, epsilon_values[1:], strict=False))):
        raise ValueError("epsilons must start at zero and increase strictly within [0, 1]")
    epsilon_values = tuple(float(value) for value in epsilon_values)

    if not isinstance(epochs, numbers.Integral) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError("epochs must be a positive integer")
    if not isinstance(steps, numbers.Integral) or isinstance(steps, bool) or not 1 <= steps <= 100:
        raise ValueError("steps must be an integer in [1, 100]")
    return seed_values, epsilon_values, int(epochs), int(steps)


def evaluate(seeds=SEEDS, epsilons=EPSILONS, epochs=160, steps=10):
    seeds, epsilons, epochs, steps = _validate_experiment(seeds, epsilons, epochs, steps)
    trials = []
    for seed in seeds:
        metrics, weights, x, labels = run(seed, epochs)
        rows = []
        for epsilon in epsilons:
            fast = fgsm(weights, x, labels, epsilon)
            iterative = pgd(weights, x, labels, epsilon, jax.random.PRNGKey(seed), steps)
            rows.append({"epsilon": epsilon, "fgsm": accuracy(weights, fast, labels),
                         "pgd": accuracy(weights, iterative, labels)})
        trials.append({"baseline": metrics, "rows": rows})
    summary = []
    for i, epsilon in enumerate(epsilons):
        row = {"epsilon": epsilon}
        for attack in ("fgsm", "pgd"):
            values = [trial["rows"][i][attack] for trial in trials]
            row.update({f"{attack}_mean": float(np.mean(values)),
                        f"{attack}_std": float(np.std(values))})
        summary.append(row)
    return {"trials": trials, "summary": summary, "pgd_steps": steps,
            "norm": "L-infinity", "threat": "untargeted white-box", "epochs": epochs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/robustness.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    result = evaluate((42,), (0., .15), epochs=5, steps=10) if args.smoke else evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
