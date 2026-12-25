"""Offline, white-box robustness experiment against owned educational weights."""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from jax_model_inference_benchmark.attacks import fgsm, pgd
from jax_model_inference_benchmark.model import accuracy
from scripts.train_baseline import run

EPSILONS = (0., .05, .10, .15, .20, .30)
SEEDS = (42, 43, 44, 45, 46)


def evaluate(seeds=SEEDS, epsilons=EPSILONS, epochs=160, steps=10, restarts=1):
    if type(restarts) is not int or not 1 <= restarts <= 20:
        raise ValueError("restarts must be an integer in [1, 20]")
    trials = []
    for seed in seeds:
        metrics, weights, x, labels = run(seed, epochs)
        rows = []
        for epsilon in epsilons:
            fast = fgsm(weights, x, labels, epsilon)
            iterative = pgd(weights, x, labels, epsilon, jax.random.PRNGKey(seed),
                            steps, restarts)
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
            "pgd_restarts": restarts, "norm": "L-infinity",
            "threat": "untargeted white-box", "epochs": epochs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/robustness.json"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--restarts", type=int, choices=range(1, 21), default=1,
                        help="PGD random starts per epsilon (default: 1; maximum: 20)")
    args = parser.parse_args()
    result = (evaluate((42,), (0., .15), epochs=5, steps=10, restarts=args.restarts)
              if args.smoke else evaluate(restarts=args.restarts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
