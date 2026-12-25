# Research study plan: paired FGSM and multi-restart PGD evaluation

**Status:** Five-start experiment completed in GitHub Actions. This remains an exploratory, small-scale case study, not a peer-reviewed result or independent replication.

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
| Candidate selection | Highest cross-entropy candidate independently for each example |
| Primary metric | Held-out accuracy per seed and epsilon |
| Summary | Mean and population standard deviation across five seeds; paired per-seed accuracy differences |
| CI controls | JAX CPU backend; one logical CPU affinity; BLAS/OpenMP thread counts set to one |

## Run record

- Date: 2026-12-25.
- Commit: `97718263e2823f71e385bd447c2f0833f6fd46e9`.
- GitHub Actions run: [51805983923](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51805983923).
- Python 3.12.16; JAX/JAXlib 0.12.1; NumPy 2.5.5; scikit-learn 1.10.0.
- CPU runner: AMD EPYC 9V45 virtualized CPU; process pinned to one logical CPU.
- CI CPU tests, dependency audit and fresh-container reproduction completed successfully.
- Artifact SHA-256: `e3c53451f615cf537079e89fb49abdac8852fad81784b1a34df7b2e8e7aef0e7`.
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

H1 is supported by the implementation and regression test: the one-start candidate is included among the five candidates and the selected per-example loss is no lower. H2 is supported for epsilon 0.05–0.20 in this run, but it is an empirical result, not a guarantee. H3 is observed for this model and attack configuration. No statistical-significance claim is made from five seeds.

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

## Literature to cite and compare against

1. Goodfellow, Shlens and Szegedy, “Explaining and Harnessing Adversarial Examples,” ICLR 2015. https://arxiv.org/abs/1412.6572
2. Madry et al., “Towards Deep Learning Models Resistant to Adversarial Attacks,” ICLR 2018. https://arxiv.org/abs/1706.06083
3. Croce and Hein, “Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks,” ICML 2020. https://proceedings.mlr.press/v119/croce20b.html
4. scikit-learn, `load_digits` dataset documentation. https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html

The study's PGD evaluation is narrower than AutoAttack and must not be described as equivalent to it.
