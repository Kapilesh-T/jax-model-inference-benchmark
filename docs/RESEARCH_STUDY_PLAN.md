# Research study plan: paired FGSM and multi-restart PGD evaluation

**Status:** Corrected five-start experiment and the predeclared 20-repetition independent-stream follow-up completed in GitHub Actions. External independent reproduction remains pending. This is an exploratory, small-scale case study, not a peer-reviewed result.

## Working title

A Reproducibility-Focused Case Study of FGSM and Multi-Restart PGD Against a Small JAX Digit Classifier

## Research questions

- RQ1: How does held-out accuracy vary with the perturbation budget for FGSM and single-start PGD on the repository's small digits classifier?
- RQ2: How does five-start PGD change held-out accuracy relative to a paired one-start PGD evaluation using the same first random start?
- RQ3: How consistent are these measurements across the five existing split/initialization seeds?

This is an empirical reproducibility case study. It does not propose a new attack, defense, certified bound or general robustness claim.

## Pre-run hypotheses

- H1 (selection invariant): the selected five-start PGD candidate has per-example cross-entropy at least as high as the candidate from its shared first restart, within floating-point tolerance. This is guaranteed by the selection rule and is checked by tests.
- H2 (empirical expectation): at positive epsilon, five-start PGD is expected to produce equal or lower mean held-out accuracy than one-start PGD. This is not guaranteed because cross-entropy maximization is not the same objective as maximizing the 0/1 misclassification indicator.
- H3 (epsilon trend): accuracy is expected to decline as epsilon increases for this model and these attacks. This is a hypothesis about this experiment, not a universal statement.

## Fixed experimental configuration

| Item | Configuration |
|---|---|
| Dataset | scikit-learn `load_digits`, 1,797 grayscale 8×8 images, 10 classes |
| Input | 64 features, normalized from [0,16] to [0,1] |
| Split | Stratified 80/20 train/test split |
| Seeds | 42, 43, 44, 45, 46 |
| Seed handling | Each seed changes both split and model initialization; these effects are not separated |
| Model | Dense 64→32→10 network, tanh hidden activation |
| Training | Cross-entropy, full-batch gradient descent, 160 steps, learning rate 0.2 |
| Threat model | Untargeted white-box L-infinity perturbations; clip inputs to [0,1] |
| FGSM | One gradient-sign step |
| PGD | 10 projected steps, step size epsilon/4 |
| Epsilon grid | 0, 0.05, 0.10, 0.15, 0.20, 0.30 |
| PGD comparison | 1 restart versus 5 restarts |
| Restart pairing | Supplied PRNG key is the first restart in both runs; four additional starts are deterministic |
| Candidate selection | Highest cross-entropy candidate independently for each example, considering clean input, all random starts and every PGD iterate |
| Primary metric | Held-out accuracy per seed and epsilon |
| Summary | Mean and population standard deviation across five seeds; paired per-seed accuracy differences |
| CI controls | JAX CPU backend; one logical CPU affinity; BLAS/OpenMP thread counts set to one |

## Run record

- Date: 2026-12-25.
- Commit: `97718263e2823f71e385bd447c2f0833f6fd46e9`.
- Corrected implementation commit: `e5ae16b7d3ff90f6ac17ed579138796546041882`.
- Corrected GitHub Actions run: [51813290512](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51813290512).
- Python 3.12.16; JAX/JAXlib 0.12.1; NumPy 2.5.5; scikit-learn 1.10.0.
- CPU runner: AMD EPYC 9V45 virtualized CPU; process pinned to one logical CPU.
- CI CPU tests, dependency audit and fresh-container reproduction completed successfully.
- Artifact ZIP SHA-256: `ee067b619ad5da54703bc8828e651be183c40acf29a65fe57da9e44e2b8b2e07`.
- Corrected five-start report SHA-256: `ba16ec3c7b433df6bab897b00a7bf30966821fcdf236709fc5bd290915d34023`.
- Validation: 77 tests passed, 97% branch coverage, Ruff, strict mypy, pip-audit and fresh-container reproduction passed.
- Extracted raw report SHA-256: `ba16ec3c7b433df6bab897b00a7bf30966821fcdf236709fc5bd290915d34023`.
- Committed report: [docs/results/robustness-5-restarts.json](results/robustness-5-restarts.json).

## Results and analysis

The paired difference is defined as:

`delta_accuracy = accuracy(PGD-1) - accuracy(PGD-5)`

A positive value means PGD-5 produced lower accuracy. Mean and population standard deviation of paired differences across the five seeds were:

| Epsilon | Mean paired difference | Population SD |
|---:|---:|---:|
| 0.00 | 0.00 pp | 0.00 pp |
| 0.05 | 0.22 pp | 0.11 pp |
| 0.10 | 0.39 pp | 0.28 pp |
| 0.15 | 1.72 pp | 0.62 pp |
| 0.20 | 1.28 pp | 0.87 pp |
| 0.30 | 0.00 pp | 0.00 pp |

PGD-5 produced lower accuracy than PGD-1 in four of five seeds at epsilon 0.05 and 0.10, and all five seeds at epsilon 0.15 and 0.20. At epsilon 0.30, both attacks reached 0% accuracy. The mean paired difference was largest at epsilon 0.15. The detailed FGSM, PGD-1 and PGD-5 results and per-seed deltas are in [ROBUSTNESS.md](ROBUSTNESS.md).

H1 is supported by the implementation and regression test: the one-start trajectory is included among the five-start candidates and the selected per-example loss is no lower. A post-run code review identified and corrected the omission of the clean input and intermediate iterates from candidate selection; the corrected implementation now checks all these candidates. The preregistered H1 wording above is preserved as originally written. H2 is supported for epsilon 0.05–0.20 in this run, but it is an empirical result, not a guarantee. H3 is observed for this model and attack configuration. No statistical-significance claim is made from five seeds.

## Known limitations

- The dataset is small, low-resolution and not representative of contemporary large-scale vision systems.
- Only one small MLP architecture is evaluated.
- Five seeds jointly vary the split and initialization, so their contributions cannot be isolated.
- PGD is limited to 10 steps and five random starts in this comparison.
- The study does not use AutoAttack, black-box attacks, transfer attacks, adversarial training or certified robustness.
- The experiment runs on CPU; it makes no GPU performance or cross-hardware claim.
- The five-start result is a reproducible run on the same software and code path, not independent scientific replication.
- Five seeds are insufficient for broad statistical claims.
- AI assistance was used in the software and writing workflow; the author must independently inspect and verify the final manuscript.


## Predeclared independent-stream follow-up (completed)

The follow-up uses master seed 20261225 to spawn separate deterministic NumPy SeedSequence child streams for split, initialization and attack seeds. It evaluates 20 paired repetitions at epsilon 0.10, 0.15 and 0.20; each PGD-1/PGD-5 pair shares the model, split, epsilon and first attack key. The raw report records every seed and per-repetition result.

| Epsilon | PGD-1 mean accuracy | PGD-5 mean accuracy | Mean paired difference | Sample SD | PGD-5 lower |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 60.60% | 60.08% | 0.51 pp | 0.43 pp | 17/20 |
| 0.15 | 28.14% | 26.19% | 1.94 pp | 0.92 pp | 20/20 |
| 0.20 | 5.15% | 3.49% | 1.67 pp | 0.56 pp | 20/20 |

At epsilon 0.10, two repetitions tied and one showed a negative paired difference. The repeated splits all reuse the same finite digits dataset and overlap; 20 repetitions do not equal 20 independently sampled datasets. These summaries are descriptive, with no significance test or population-level confidence claim.

- GitHub Actions run: [51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005).
- Evaluated commit: `a3c57f74d5a5ff502e5ba5324bcd1db48a9c65f1`.
- Raw JSON SHA-256: `b768d7243e7d818e253e1bd57da936f89200abc8d366dd4dfcc4da4adf09caf9`.
- Artifact ZIP SHA-256: `216e49eb84a55b7fdf60c4fc3d07fa0af68f3b34b8e8327c0de4425b4e47de57`.

The follow-up is a same-code-path CI reproduction, not an independent external replication. A separate researcher or team must reproduce it before stronger claims are made.

## Literature to cite and compare against

1. Goodfellow, Shlens and Szegedy, “Explaining and Harnessing Adversarial Examples,” ICLR 2015. https://arxiv.org/abs/1412.6572
2. Madry et al., “Towards Deep Learning Models Resistant to Adversarial Attacks,” ICLR 2018. https://arxiv.org/abs/1706.06083
3. Croce and Hein, “Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks,” ICML 2020. https://proceedings.mlr.press/v119/croce20b.html
4. scikit-learn, `load_digits` dataset documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

The study's PGD evaluation is narrower than AutoAttack and must not be described as equivalent to it.


## Post-run correction and validation record

A code review after the initial five-start run found that the selector compared only final restart outputs and did not initialize its best candidate from the clean input. The implementation was corrected to compare the clean input, each random start and every post-update iterate, independently per example. The preregistered hypotheses above have not been rewritten.

The corrected five-start run completed in GitHub Actions on 2026-12-25 (run [51813290512](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51813290512), commit `e5ae16b7d3ff90f6ac17ed579138796546041882`). The per-seed report hash is `ba16ec3c7b433df6bab897b00a7bf30966821fcdf236709fc5bd290915d34023`. The corrected report produced the same per-seed measurements as the earlier report for this fixed configuration; this does not establish that the attack finds worst-case examples.

The corrected CI run passed 77 tests with 97% branch coverage, Ruff, strict mypy, pip-audit and fresh-container reproduction. No confidence interval is reported for the five paired seeds: resampling such a small set would produce unstable uncertainty estimates. A larger, predeclared follow-up experiment is required before making inferential claims.
