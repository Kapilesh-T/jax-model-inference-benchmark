"""Paired follow-up robustness study with independent split/init/attack streams."""
import argparse
import json
import platform
from pathlib import Path

import jax
import numpy as np
import sklearn

from jax_model_inference_benchmark.attacks import pgd
from jax_model_inference_benchmark.model import accuracy
from scripts.train_baseline import run

EPSILONS = (0.10, 0.15, 0.20)
REPLICATES = 20
MASTER_SEED = 20261225


def independent_seed_streams(replicates=REPLICATES, master_seed=MASTER_SEED):
    """Create independent deterministic streams for split, init and attack seeds."""
    if type(replicates) is not int or replicates < 2:
        raise ValueError("replicates must be an integer >= 2")
    if type(master_seed) is not int or master_seed < 0:
        raise ValueError("master_seed must be a non-negative integer")
    split_stream, init_stream, attack_stream = np.random.SeedSequence(
        master_seed
    ).spawn(3)
    return {
        "split": split_stream.generate_state(replicates).astype(np.uint32).tolist(),
        "initialization": init_stream.generate_state(replicates).astype(np.uint32).tolist(),
        "attack": attack_stream.generate_state(replicates).astype(np.uint32).tolist(),
    }


def evaluate(replicates=REPLICATES, master_seed=MASTER_SEED,
             epsilons=EPSILONS, epochs=160, steps=10):
    streams = independent_seed_streams(replicates, master_seed)
    trials = []
    for index in range(replicates):
        split_seed = int(streams["split"][index])
        init_seed = int(streams["initialization"][index])
        attack_seed = int(streams["attack"][index])
        metrics, weights, x_test, labels = run(
            split_seed, epochs, init_seed=init_seed
        )
        rows = []
        key = jax.random.PRNGKey(attack_seed)
        for epsilon in epsilons:
            one = pgd(weights, x_test, labels, epsilon, key, steps, restarts=1)
            five = pgd(weights, x_test, labels, epsilon, key, steps, restarts=5)
            one_accuracy = accuracy(weights, one, labels)
            five_accuracy = accuracy(weights, five, labels)
            rows.append({
                "epsilon": float(epsilon),
                "pgd_1_accuracy": one_accuracy,
                "pgd_5_accuracy": five_accuracy,
                "paired_difference_pp": 100.0 * (one_accuracy - five_accuracy),
            })
        trials.append({
            "replicate": index + 1,
            "split_seed": split_seed,
            "initialization_seed": init_seed,
            "attack_seed": attack_seed,
            "clean_accuracy": metrics["clean_accuracy"],
            "rows": rows,
        })

    summary = []
    for epsilon_index, epsilon in enumerate(epsilons):
        differences = np.asarray([
            trial["rows"][epsilon_index]["paired_difference_pp"]
            for trial in trials
        ], dtype=np.float64)
        summary.append({
            "epsilon": float(epsilon),
            "pgd_1_mean_accuracy": float(np.mean([
                trial["rows"][epsilon_index]["pgd_1_accuracy"] for trial in trials
            ])),
            "pgd_5_mean_accuracy": float(np.mean([
                trial["rows"][epsilon_index]["pgd_5_accuracy"] for trial in trials
            ])),
            "mean_paired_difference_pp": float(np.mean(differences)),
            "sd_paired_difference_pp": float(np.std(differences, ddof=1)),
            "replicates_with_positive_difference": int(np.sum(differences > 0)),
            "replicates": replicates,
        })
    return {
        "study": "paired PGD-1 vs PGD-5 with independent split/init/attack streams",
        "master_seed": master_seed,
        "seed_streams": streams,
        "replicates": replicates,
        "epochs": epochs,
        "pgd_steps": steps,
        "pgd_step_size": "epsilon/4",
        "epsilons": [float(value) for value in epsilons],
        "dataset": "scikit-learn load_digits",
        "model": "64-32-10 tanh MLP",
        "split": "stratified 80/20; independent split seed",
        "initialization": "independent JAX initialization seed",
        "attack_randomness": "independent JAX attack seed; shared within each paired PGD-1/PGD-5 comparison",
        "python": platform.python_version(),
        "jax": jax.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "backend": jax.default_backend(),
        "trials": trials,
        "summary": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--master-seed", type=int, default=MASTER_SEED)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--output", type=Path,
                        default=Path("results/research/independent-streams-20-replicates.json"))
    args = parser.parse_args()
    result = evaluate(args.replicates, args.master_seed, epochs=args.epochs, steps=args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
