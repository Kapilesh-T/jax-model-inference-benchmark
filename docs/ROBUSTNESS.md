# CPU digits classifier and robustness study

This educational, AI-assisted experiment trains a 64→32→10 dense classifier with a tanh hidden layer, cross-entropy and full-batch gradient descent (160 steps, fixed rate 0.2). The bundled scikit-learn digits dataset provides 1,797 grayscale 8×8 images. Input pixels are normalized to [0, 1]. Each of five seeds (42–46) uses a stratified 80/20 train/test split, no test-set optimization. Seeds vary both split and weights, so variability includes both sources. The experiment is separate from the synthetic HTTP demo.

Threat model: untargeted white-box perturbations with L-infinity budget epsilon and clipping to valid normalized pixels. FGSM takes one gradient-sign step; PGD uses a seeded random start and 10 projected steps of epsilon/4. These are scoped probes against this repository's owned educational classifier only, not a general security assessment. The method is not a novel attack or defense.

## Measured CPU results

Python 3.12.16, JAX 0.12.1, NumPy 2.5.5, scikit-learn 1.10.0, one logical CPU affinity. Two fresh runs with seed 42 gave identical JSON metrics (93.06% held-out accuracy). Across five seeds clean mean accuracy was 93.89% (population standard deviation 1.44 percentage points).

| Epsilon | FGSM mean ± std | PGD mean ± std |
|---:|---:|---:|
| 0.00 | 93.89% ± 1.44 pp | 93.89% ± 1.44 pp |
| 0.05 | 81.94% ± 2.30 pp | 81.72% ± 2.40 pp |
| 0.10 | 61.06% ± 3.21 pp | 60.00% ± 3.47 pp |
| 0.15 | 32.67% ± 3.70 pp | 27.67% ± 4.14 pp |
| 0.20 | 9.22% ± 2.30 pp | 5.22% ± 1.72 pp |
| 0.30 | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp |

![Accuracy versus epsilon](results/robustness.svg)

Raw per-seed metrics and configuration: [baseline JSON](results/baseline.json) and [robustness JSON](results/robustness.json). The accuracy drops under the specified probes and does not imply vulnerability rates for other models. The epsilon-zero values match clean accuracy for every seed; the random-start PGD run is a single restart per seed, not a certificate of worst-case robustness. Small dataset, no independent replication, no GPU results, no adversarial training or claims about unseen attacks.

The tests verify perturbation budgets, valid range, epsilon zero, a finite-difference check of the input gradient, deterministic seeded training and rejection of modified weights. To reproduce: `bash scripts/repro.sh`. CI compares per-seed accuracies to the recorded results with 2 percentage-point absolute tolerance. The SHA-256 artifact digest must arrive through a trusted channel; a checksum does not identify a signer.

Method references: [Goodfellow et al., Explaining and Harnessing Adversarial Examples](https://arxiv.org/abs/1412.6572), [Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks](https://arxiv.org/abs/1706.06083).
