"""Controlled random-noise and PGD sensitivity sweeps for the toy digits model.

This script records exploratory measurements; it does not certify robustness.
"""
import argparse
import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sklearn

from jax_model_inference_benchmark.attacks import pgd
from jax_model_inference_benchmark.model import accuracy, logits
from scripts.train_baseline import run

SEEDS = (42, 43, 44, 45, 46)
EPSILONS = (0.05, 0.10, 0.20)
STEP_COUNTS = (5, 10, 20)
RESTART_COUNTS = (1, 3, 5)
RANDOM_DRAWS = 5
RESTART_STEPS = 10


def random_noise(
    x: jax.Array, epsilon: float, key: jax.Array
) -> jax.Array:
    """Return independently sampled, clipped L-infinity random-noise inputs."""
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    noise = jax.random.uniform(
        key, x.shape, minval=-epsilon, maxval=epsilon
    )
    return jnp.clip(x + noise, 0.0, 1.0)


def worst_restart(
    weights: object,
    x: jax.Array,
    labels: jax.Array,
    candidates: list[jax.Array],
) -> jax.Array:
    """Select the highest per-example cross-entropy candidate across restarts."""
    if not candidates:
        raise ValueError("at least one candidate is required")
    best = candidates[0]
    rows = jnp.arange(x.shape[0])
    best_loss = -jax.nn.log_softmax(logits(weights, best))[rows, labels]
    for candidate in candidates[1:]:
        candidate_loss = -jax.nn.log_softmax(
            logits(weights, candidate)
        )[rows, labels]
        choose = candidate_loss > best_loss
        best = jnp.where(choose[:, None], candidate, best)
        best_loss = jnp.maximum(best_loss, candidate_loss)
    return best


def evaluate(
    seeds: tuple[int, ...] = SEEDS,
    epsilons: tuple[float, ...] = EPSILONS,
    step_counts: tuple[int, ...] = STEP_COUNTS,
    restart_counts: tuple[int, ...] = RESTART_COUNTS,
    random_draws: int = RANDOM_DRAWS,
    epochs: int = 160,
) -> dict:
    """Run matched random-noise, PGD-step and PGD-restart evaluations."""
    if not seeds or not epsilons or not step_counts or not restart_counts:
        raise ValueError("experiment grids must not be empty")
    if random_draws < 1:
        raise ValueError("random_draws must be positive")

    trials = []
    for seed in seeds:
        baseline, weights, x_test, y_test = run(seed, epochs)
        seed_key = jax.random.PRNGKey(seed)
        random_rows = []
        step_rows = []
        restart_rows = []

        for epsilon in epsilons:
            draw_accuracies = []
            for draw in range(random_draws):
                key = jax.random.fold_in(seed_key, draw)
                noisy = random_noise(x_test, epsilon, key)
                draw_accuracies.append(accuracy(weights, noisy, y_test))
            random_rows.append({
                "epsilon": epsilon,
                "draws": random_draws,
                "accuracy_mean": float(np.mean(draw_accuracies)),
                "accuracy_std": float(np.std(draw_accuracies)),
                "per_draw_accuracy": draw_accuracies,
            })

            for steps in step_counts:
                candidate = pgd(
                    weights, x_test, y_test, epsilon,
                    jax.random.fold_in(seed_key, 0), steps,
                )
                step_rows.append({
                    "epsilon": epsilon,
                    "steps": steps,
                    "step_size": epsilon / 4,
                    "restarts": 1,
                    "accuracy": accuracy(weights, candidate, y_test),
                })

            for restarts in restart_counts:
                candidates = [
                    pgd(
                        weights, x_test, y_test, epsilon,
                        jax.random.fold_in(
                            jax.random.fold_in(seed_key, RESTART_STEPS), restart
                        ),
                        RESTART_STEPS,
                    )
                    for restart in range(restarts)
                ]
                selected = worst_restart(weights, x_test, y_test, candidates)
                restart_rows.append({
                    "epsilon": epsilon,
                    "steps": RESTART_STEPS,
                    "step_size": epsilon / 4,
                    "restarts": restarts,
                    "accuracy": accuracy(weights, selected, y_test),
                })

        trials.append({
            "seed": seed,
            "baseline": baseline,
            "random_noise": random_rows,
            "pgd_step_sweep": step_rows,
            "pgd_restart_sweep": restart_rows,
        })

    return {
        "experiment": "random-noise-and-pgd-sensitivity-sweeps",
        "environment": {
            "python": platform.python_version(),
            "jax": jax.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "backend": jax.default_backend(),
        },
        "configuration": {
            "seeds": list(seeds),
            "epsilons": list(epsilons),
            "step_counts": list(step_counts),
            "restart_counts": list(restart_counts),
            "random_draws": random_draws,
            "epochs": epochs,
            "norm": "L-infinity",
            "threat_model": "untargeted white-box PGD; clipped random-noise baseline",
            "restart_selection": "maximum per-example cross-entropy across starts",
            "step_sweep_initialization": "matched random start across step counts",
        },
        "trials": trials,
        "limitations": [
            "Educational digits classifier and dataset only.",
            "Empirical attacks do not certify robustness.",
            "Random noise is a baseline, not an adversarial attack.",
            "One fixed PGD step size epsilon/4 is used across step-count sweeps.",
            "Results depend on the specified model, split, seeds and software stack.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/attack-sweeps.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        result = evaluate(
            seeds=(42,),
            epsilons=(0.05, 0.20),
            step_counts=(2,),
            restart_counts=(1,),
            random_draws=1,
            epochs=5,
        )
    else:
        result = evaluate()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "seeds": result["configuration"]["seeds"],
        "trials": len(result["trials"]),
        "status": "completed",
    }, indent=2))


if __name__ == "__main__":
    main()
