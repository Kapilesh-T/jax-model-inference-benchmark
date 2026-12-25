# CPU digits classifier and robustness study

This educational, AI-assisted experiment trains a 64→32→10 dense classifier with a tanh hidden layer, cross-entropy and full-batch gradient descent (160 steps, fixed rate 0.2). The bundled scikit-learn digits dataset provides 1,797 grayscale 8×8 images. Input pixels are normalized to [0, 1]. Each of five seeds (42–46) uses a stratified 80/20 train/test split, no test-set optimization. Seeds vary both split and weights, so variability includes both sources. The experiment is separate from the synthetic HTTP demo.

Threat model: untargeted white-box perturbations with L-infinity budget epsilon and clipping to valid normalized pixels. FGSM takes one gradient-sign step; PGD uses a seeded random start and 10 projected steps of epsilon/4. These are scoped probes against this repository's owned educational classifier only, not a general security assessment. The method is not a novel attack or defense.

## One-start reference results

Python 3.12.16, JAX 0.12.1, NumPy 2.5.5, scikit-learn 1.10.0, one logical CPU affinity. Two fresh runs with seed 42 gave identical JSON metrics (93.06% held-out accuracy). Across five seeds clean mean accuracy was 93.89% (population standard deviation 1.44 percentage points).

| Epsilon | FGSM mean ± population SD | PGD-1 mean ± population SD |
|---:|---:|---:|
| 0.00 | 93.89% ± 1.44 pp | 93.89% ± 1.44 pp |
| 0.05 | 81.94% ± 2.30 pp | 81.72% ± 2.40 pp |
| 0.10 | 61.06% ± 3.21 pp | 60.00% ± 3.47 pp |
| 0.15 | 32.67% ± 3.70 pp | 27.67% ± 4.14 pp |
| 0.20 | 9.22% ± 2.30 pp | 5.22% ± 1.72 pp |
| 0.30 | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp |

![Accuracy versus epsilon](results/robustness.svg)

Raw per-seed metrics and configuration: [baseline JSON](results/baseline.json) and [one-start robustness JSON](results/robustness.json). The accuracy drops under the specified probes and does not imply vulnerability rates for other models.

## Paired five-start PGD evaluation

A corrected rerun compared one-start PGD with five-start PGD on the same trained models, test splits, epsilon values and seeds. The supplied PRNG key is the first restart in both configurations; the five-start run adds four deterministic starts. For each example, candidate selection now considers the clean input, every random-start candidate and every post-update PGD iterate across all restarts, retaining the candidate with the highest cross-entropy. Selection is per example, not batch-wide. This includes the original one-start trajectory in the five-start candidate set and prevents a sampled attack from returning a higher-loss result than the clean input or an earlier iterate.

| Epsilon | FGSM mean ± SD | PGD-1 mean ± SD | PGD-5 mean ± SD | PGD-1 − PGD-5 |
|---:|---:|---:|---:|---:|
| 0.00 | 93.89% ± 1.44 pp | 93.89% ± 1.44 pp | 93.89% ± 1.44 pp | 0.00 ± 0.00 pp |
| 0.05 | 81.94% ± 2.30 pp | 81.72% ± 2.40 pp | 81.50% ± 2.43 pp | 0.22 ± 0.11 pp |
| 0.10 | 61.06% ± 3.21 pp | 60.00% ± 3.47 pp | 59.61% ± 3.46 pp | 0.39 ± 0.28 pp |
| 0.15 | 32.67% ± 3.70 pp | 27.67% ± 4.14 pp | 25.94% ± 3.95 pp | 1.72 ± 0.62 pp |
| 0.20 | 9.22% ± 2.30 pp | 5.22% ± 1.72 pp | 3.94% ± 1.55 pp | 1.28 ± 0.87 pp |
| 0.30 | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp | 0.00 ± 0.00 pp |

The final column is the paired per-seed accuracy difference, PGD-1 minus PGD-5, averaged across five seeds; its standard deviation is the population standard deviation of those five paired differences. A positive value means lower accuracy under PGD-5.

Per-seed paired differences, in percentage points, for seeds 42, 43, 44, 45 and 46:

| Epsilon | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.28 | 0.28 | 0.00 | 0.28 | 0.28 |
| 0.10 | 0.83 | 0.56 | 0.28 | 0.00 | 0.28 |
| 0.15 | 1.94 | 1.67 | 2.22 | 2.22 | 0.56 |
| 0.20 | 1.39 | 2.78 | 0.28 | 0.56 | 1.39 |

For this model and configuration, five-start PGD produced lower mean accuracy than one-start PGD at epsilon 0.05–0.20. The paired result was lower in four of five seeds at epsilon 0.05 and 0.10, and all five seeds at epsilon 0.15 and 0.20. At epsilon 0.30, both configurations reached 0% accuracy, so the additional restarts did not change the measured result. The largest mean paired difference was 1.72 percentage points at epsilon 0.15. These are modest, descriptive differences, not evidence of a new attack or a general robustness property.

Cross-entropy maximization is not identical to maximizing the 0/1 misclassification indicator; a higher-loss candidate does not mathematically guarantee lower classification accuracy. Five seeds are insufficient for broad statistical claims. Fixed-step PGD with five starts is still a limited empirical probe, not a worst-case guarantee or certified robustness evaluation. AutoAttack combines diverse attacks and addresses failure modes that this small study does not; this experiment must not be described as equivalent to AutoAttack.

### Reproduction provenance

- Date: 2026-12-25.
- Git commit: `97718263e2823f71e385bd447c2f0833f6fd46e9`.
- Corrected implementation commit: `e5ae16b7d3ff90f6ac17ed579138796546041882`.
- GitHub Actions validation run: [51813290512](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51813290512).
- Runtime: Python 3.12.16, JAX/JAXlib 0.12.1, NumPy 2.5.5, scikit-learn 1.10.0, CPU backend.
- Runner: AMD EPYC 9V45 virtualized CPU; the research process was pinned to one logical CPU and BLAS/OpenMP thread counts were set to one.
- CI: CPU test, dependency audit and fresh-container reproduction jobs passed.
- GitHub Actions artifact ZIP SHA-256: `ee067b619ad5da54703bc8828e651be183c40acf29a65fe57da9e44e2b8b2e07`.
- Extracted five-start report SHA-256 in the artifact manifest: `ba16ec3c7b433df6bab897b00a7bf30966821fcdf236709fc5bd290915d34023`.
- The five-start per-seed report is preserved in [robustness-5-restarts.json](results/robustness-5-restarts.json); the one-start reference remains unchanged in [robustness.json](results/robustness.json).

The corrected run passed 77 tests with 97% branch coverage; Ruff, strict mypy, pip-audit (no known vulnerabilities reported), the CPU benchmark reproduction, and fresh Ubuntu-container reproduction also passed. New PGD regression tests verify clean-input inclusion, per-example selection, retention of intermediate iterates, deterministic behavior and perturbation constraints. The corrected five-start report SHA-256 is `ba16ec3c7b433df6bab897b00a7bf30966821fcdf236709fc5bd290915d34023`. The measured per-seed report and aggregate table are unchanged by the correction for this fixed experiment; the correction strengthens the candidate-selection invariant, but does not imply that these attacks find worst-case examples. To reproduce the one-start baseline: `bash scripts/repro.sh`. To run the five-start evaluation: `python -m scripts.eval_robustness --restarts 5 --output results/research/robustness-5-restarts.json`.

Method references: [Goodfellow et al., Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572), [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083), and [Croce & Hein, Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks](https://proceedings.mlr.press/v119/croce20b.html).
