"""Exploratory full-batch PGD adversarial training for the toy digits classifier.

This is a learning experiment, not a robustness guarantee. Evaluation uses
PGD and should be supplemented with diverse, independent attacks.
"""
import argparse
import json
from pathlib import Path

import jax
import numpy as np

from jax_model_inference_benchmark.attacks import pgd
from jax_model_inference_benchmark.model import accuracy, initialize, train_step
from scripts.train_baseline import dataset


def run_adversarial_training(
    seed: int = 42,
    epochs: int = 20,
    epsilon: float = 0.10,
    attack_steps: int = 5,
) -> dict:
    """Train on PGD examples and report clean plus PGD test accuracy."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    if not 1 <= attack_steps <= 100:
        raise ValueError("attack_steps must be in [1, 100]")

    x_train, x_test, y_train, y_test = dataset(seed)
    weights = initialize(seed)
    root_key = jax.random.PRNGKey(seed)

    for epoch in range(epochs):
        attack_key = jax.random.fold_in(root_key, epoch)
        adversarial_train = pgd(
            weights, x_train, y_train, epsilon, attack_key, attack_steps
        )
        weights = train_step(weights, adversarial_train, y_train)

    clean_accuracy = accuracy(weights, x_test, y_test)
    evaluation_key = jax.random.fold_in(root_key, epochs)
    adversarial_test = pgd(
        weights, x_test, y_test, epsilon, evaluation_key, attack_steps
    )
    adversarial_accuracy = accuracy(weights, adversarial_test, y_test)

    return {
        "experiment": "full-batch-pgd-adversarial-training",
        "seed": seed,
        "epochs": epochs,
        "epsilon": epsilon,
        "norm": "L-infinity",
        "attack": "untargeted white-box PGD",
        "attack_steps": attack_steps,
        "step_size": epsilon / 4,
        "train_examples": int(x_train.shape[0]),
        "test_examples": int(x_test.shape[0]),
        "clean_test_accuracy": clean_accuracy,
        "pgd_test_accuracy": adversarial_accuracy,
        "limitations": [
            "Educational scikit-learn digits dataset and toy classifier only.",
            "Full-batch training is a simple baseline, not a tuned training recipe.",
            "Evaluation uses the same PGD family as training and may overestimate robustness.",
            "This empirical result is not a robustness certificate.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--attack-steps", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/adversarial-training.json"))
    args = parser.parse_args()

    result = run_adversarial_training(
        seed=args.seed,
        epochs=args.epochs,
        epsilon=args.epsilon,
        attack_steps=args.attack_steps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
