"""Train and measure a real classifier on the local scikit-learn digits dataset."""
import argparse
import json
import platform
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from jax_model_inference_benchmark.artifact import save_weights
from jax_model_inference_benchmark.model import accuracy, train


def dataset(seed):
    digits = load_digits()
    x = np.asarray(digits.data, dtype=np.float32) / 16.0
    y = np.asarray(digits.target, dtype=np.int32)
    parts = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    return tuple(jnp.asarray(part) for part in parts)


def run(seed, epochs, output=None, init_seed=None):
    """Train on split seed; optionally use a separately controlled init seed."""
    x_train, x_test, y_train, y_test = dataset(seed)
    effective_init_seed = seed if init_seed is None else init_seed
    weights = train(x_train, y_train, effective_init_seed, epochs)
    metrics = {"seed": seed, "split_seed": seed,
               "initialization_seed": effective_init_seed,
               "epochs": epochs, "train_n": len(x_train), "test_n": len(x_test),
               "clean_accuracy": accuracy(weights, x_test, y_test),
               "train_accuracy": accuracy(weights, x_train, y_train),
               "python": platform.python_version(), "jax": jax.__version__,
               "numpy": np.__version__, "scikit_learn": sklearn.__version__,
               "backend": jax.default_backend()}
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        save_weights(output.with_suffix(".npz"), weights)
        output.write_text(json.dumps(metrics, indent=2) + "\\n", encoding="utf-8")
    return metrics, weights, x_test, y_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--output", type=Path, default=Path("results/baseline.json"))
    args = parser.parse_args()
    metrics, *_ = run(args.seed, args.epochs, args.output)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
