# PGD adversarial-training experiment

This is an exploratory full-batch adversarial-training baseline for the repository's
small scikit-learn digits classifier. It is intended for learning and reproducibility,
not as a claim of certified robustness.

## Run

From the repository root, with the locked project environment installed:

```sh
python -m scripts.train_adversarial --seed 42 --epochs 20 --epsilon 0.10 --attack-steps 5 --output results/adversarial-training.json
```

The script trains on PGD-generated examples, then reports clean test accuracy and
accuracy under a fresh PGD evaluation run. It records the seed, threat-model
parameters, dataset sizes, and limitations in JSON.

## Interpretation

- The perturbation constraint is L-infinity with inputs clipped to [0, 1].
- The attack step size is epsilon / 4, as implemented by this repository's PGD helper.
- Training and evaluation both use the PGD family. This can overestimate robustness
  against other attacks and does not establish a worst-case guarantee.
- Compare against the clean baseline and the separate random-noise / PGD sweeps.
- Do not publish a robustness claim from one seed or one attack configuration.
  Repeat across seeds and add an independent evaluation attack before drawing conclusions.
- This full-batch implementation is a simple educational baseline, not a tuned
  adversarial-training recipe.

## Smoke test

```sh
python -m pytest tests/test_adversarial_training.py -q
```

The test checks execution and output validity; it is not a scientific result.
