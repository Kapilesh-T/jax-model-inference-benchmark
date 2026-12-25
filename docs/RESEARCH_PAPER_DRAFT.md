# A Reproducibility-Focused Case Study of FGSM and Multi-Restart PGD Against a Small JAX Digit Classifier

**Author:** Kapilesh T  
**Affiliation:** Department of Computer Science and Engineering (Internet of Things and Cyber Security including Blockchain Technology), SNS College of Technology, Coimbatore, Tamil Nadu, India  
**Manuscript status:** Working draft; not ready for submission or public preprint  
**Version:** 0.3

> **Research-integrity notice:** This is a small exploratory case study, not a novel attack or defense. Results are limited to the model, dataset, threat model and attack settings below. AI assistance was used in the software and writing workflow; the author must independently verify the code, numerical results, references and final manuscript.

## Abstract

Adversarial examples expose a limitation of standard neural-network accuracy: small, deliberately optimized input perturbations can change a model's prediction. This study presents a reproducibility-focused case study of gradient-based robustness evaluation in JAX using a small fully connected classifier trained on scikit-learn's 8×8 handwritten-digits dataset. It compares the one-step Fast Gradient Sign Method (FGSM) with Projected Gradient Descent (PGD) under an untargeted white-box L-infinity threat model, and evaluates one-start against paired five-start PGD. Five stratified split/initialization seeds and six perturbation budgets are used. The supplied random key is retained as the first start in the five-start configuration. The corrected selector compares the clean input, all random starts and every post-update PGD iterate, retaining the highest-cross-entropy candidate independently for each example. Across five seeds, clean mean accuracy was 93.89%. Relative to one-start PGD, five-start PGD reduced mean held-out accuracy by 0.22, 0.39, 1.72 and 1.28 percentage points at epsilon values 0.05, 0.10, 0.15 and 0.20, respectively; both configurations reached 0% accuracy at epsilon 0.30. A predeclared 20-repetition follow-up with separate split, initialization and attack seed streams found mean paired accuracy differences of 0.51, 1.94 and 1.67 percentage points at epsilon 0.10, 0.15 and 0.20, respectively. All repetitions reused the same finite dataset, so these results characterize seed and split variability rather than generalization across independently sampled datasets. All findings are descriptive, not a general robustness claim or a certified evaluation.

**Keywords:** adversarial machine learning; FGSM; projected gradient descent; JAX; model robustness; reproducibility

## 1. Introduction

Deep neural networks can misclassify inputs after small, intentionally constructed perturbations. The Fast Gradient Sign Method (FGSM) uses the sign of the input gradient to construct a one-step perturbation [1]. Projected Gradient Descent (PGD) applies repeated gradient-based updates while projecting the candidate back into a specified perturbation set [2].

This work documents a small, reproducible JAX implementation and asks how the selected attack configuration changes held-out accuracy for one educational classifier. The objective is not to introduce a new attack or defense. Instead, the study makes the threat model, data split, random seeds, perturbation budget, restart policy and result artifacts explicit.

The dense inference timing benchmark in the same repository is a separate workload. Its latency measurements are not used as evidence about classifier robustness.

## 2. Related work

Goodfellow, Shlens and Szegedy introduced FGSM as a fast gradient-based method for constructing adversarial examples [1]. Madry and colleagues framed adversarial robustness through robust optimization and established PGD as a central first-order adversary in this setting [2]. Croce and Hein later proposed AutoAttack, an ensemble of diverse attacks intended to make robustness evaluation more reliable [3]. They also discuss failure modes of fixed-step PGD and cross-entropy-based objectives. The present study uses only FGSM and a limited fixed-step PGD configuration; it is not an implementation of AutoAttack and does not claim equivalent evaluation strength.

The scikit-learn digits dataset contains 1,797 samples represented as 8×8 images with 64 pixel features and ten classes [4]. It is useful for a small CPU experiment, but its scale and resolution sharply limit external validity.

## 3. Research questions and hypotheses

- **RQ1:** How does held-out accuracy vary with epsilon for FGSM and one-start PGD?
- **RQ2:** How does paired five-start PGD change held-out accuracy relative to one-start PGD?
- **RQ3:** How consistent are the results across the five existing split/initialization seeds?

The five-start selection rule produces per-example cross-entropy no lower than its shared first restart. This is an implementation invariant, not an empirical discovery. It does not guarantee lower classification error because cross-entropy maximization and the 0/1 misclassification indicator are different objectives. The empirical expectation that five-start PGD will reduce or maintain accuracy is tested without changing the selection rule after observing results.

## 4. Methods

### 4.1 Dataset and preprocessing

The experiment uses scikit-learn's bundled `load_digits` dataset: 1,797 grayscale images, each represented by 64 pixel values corresponding to an 8×8 image. Pixel values are divided by 16 and represented as float32 values in [0,1]. Each seed uses a stratified 80/20 train/test split, yielding 1,437 training and 360 test examples.

### 4.2 Classifier

The model is a fully connected 64→32→10 network with a tanh hidden activation. It is trained using cross-entropy and full-batch gradient descent for 160 update steps with a learning rate of 0.2. The five seeds (42–46) control both the train/test split and weight initialization; these two sources of variability are therefore not independently estimated.

### 4.3 Threat model and attacks

The threat model is untargeted, white-box evasion under an L-infinity perturbation budget. Inputs are clipped to [0,1]. The evaluated epsilon values are 0, 0.05, 0.10, 0.15, 0.20 and 0.30.

FGSM applies one gradient-sign step. PGD applies ten projected gradient-sign steps with step size epsilon/4 and a uniform random start. The one-start and five-start configurations use the same supplied PRNG key as the first random start. Four additional starts are deterministically derived for the five-start configuration. Candidate selection compares the clean input, each random start and every post-update iterate across all restarts; the highest cross-entropy candidate is retained independently for each example.

### 4.4 Metrics and analysis

The primary outcome is held-out classification accuracy. Results are reported per seed and epsilon, followed by the mean and population standard deviation across five seeds. The paired accuracy difference is defined as:

`accuracy(PGD-1) - accuracy(PGD-5)`

A positive difference indicates lower accuracy under the five-start configuration. Five seeds are insufficient to support broad statistical claims; the analysis is descriptive, with no significance test or generalization claim. No confidence interval is reported: with only five paired seed-level observations, a bootstrap interval would be unstable and a normal-theory interval would rest on unverified assumptions. A larger, predeclared follow-up study was then run with 20 separate split, initialization and attack seed streams; its design and limitations are reported in Section 5.3. The five-seed analysis remains descriptive, and the 20-repetition follow-up does not support population-level inference because it repeatedly partitions the same finite dataset. The full per-seed JSON reports are retained.

### 4.5 Reproducibility

The reference environment is Python 3.12.16, JAX/JAXlib 0.12.1, NumPy 2.5.5 and scikit-learn 1.10.0 on CPU. The five-start run was executed in GitHub Actions on an AMD EPYC 9V45 virtualized CPU runner, with the process pinned to one logical CPU and BLAS/OpenMP thread counts set to one. The repository contains a hash-locked dependency setup, regression tests and a one-command reproduction script.

The corrected implementation was committed as `e5ae16b7d3ff90f6ac17ed579138796546041882` and validated in GitHub Actions run [51813290512](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51813290512). The uploaded artifact ZIP SHA-256 is `ee067b619ad5da54703bc8828e651be183c40acf29a65fe57da9e44e2b8b2e07`; the extracted five-start report SHA-256 is `ba16ec3c7b433df6bab897b00a7bf30966821fcdf236709fc5bd290915d34023`. The corrected run passed 77 tests with 97% branch coverage, Ruff, strict mypy, dependency audit and fresh-container reproduction.


### 4.6 Predeclared independent-stream follow-up

A follow-up evaluated 20 paired repetitions using three independently spawned deterministic NumPy `SeedSequence` child streams (master seed 20261225): one for stratified train/test split seeds, one for JAX weight-initialization seeds and one for attack PRNG seeds. Each repetition compared PGD-1 and PGD-5 on the same model, test split, epsilon and first attack key. The epsilon grid was 0.10, 0.15 and 0.20. The repeated partitions all came from the same fixed scikit-learn digits dataset; this is not a study over 20 independently sampled datasets. The full protocol and seed record are in [INDEPENDENT_STREAMS_FOLLOWUP.md](INDEPENDENT_STREAMS_FOLLOWUP.md).

## 5. Results

### 5.1 One-start reference and five-start evaluation

The existing five-seed reference reports clean mean accuracy of 93.89% (population standard deviation 1.44 percentage points). Table 1 compares FGSM, one-start PGD and five-start PGD. Values are mean ± population standard deviation across five seeds.

| Epsilon | FGSM | PGD-1 | PGD-5 |
|---:|---:|---:|---:|
| 0.00 | 93.89% ± 1.44 pp | 93.89% ± 1.44 pp | 93.89% ± 1.44 pp |
| 0.05 | 81.94% ± 2.30 pp | 81.72% ± 2.40 pp | 81.50% ± 2.43 pp |
| 0.10 | 61.06% ± 3.21 pp | 60.00% ± 3.47 pp | 59.61% ± 3.46 pp |
| 0.15 | 32.67% ± 3.70 pp | 27.67% ± 4.14 pp | 25.94% ± 3.95 pp |
| 0.20 | 9.22% ± 2.30 pp | 5.22% ± 1.72 pp | 3.94% ± 1.55 pp |
| 0.30 | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp | 0.00% ± 0.00 pp |

### 5.2 Paired per-seed differences

Table 2 reports PGD-1 accuracy minus PGD-5 accuracy in percentage points. Positive values mean lower accuracy under PGD-5.

| Epsilon | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 | Mean ± population SD |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.28 | 0.28 | 0.00 | 0.28 | 0.28 | 0.22 ± 0.11 |
| 0.10 | 0.83 | 0.56 | 0.28 | 0.00 | 0.28 | 0.39 ± 0.28 |
| 0.15 | 1.94 | 1.67 | 2.22 | 2.22 | 0.56 | 1.72 ± 0.62 |
| 0.20 | 1.39 | 2.78 | 0.28 | 0.56 | 1.39 | 1.28 ± 0.87 |

Five-start PGD produced lower accuracy than one-start PGD in four of five seeds at epsilon 0.05 and 0.10, and in all five seeds at epsilon 0.15 and 0.20. At epsilon 0.30, both configurations reached 0% accuracy. The largest mean paired difference was 1.72 percentage points at epsilon 0.15.


### 5.3 Independent-stream 20-repetition follow-up

The follow-up used independent split, initialization and attack seed streams while retaining paired PGD-1/PGD-5 comparisons within each repetition. Table 3 reports means across 20 repetitions; paired-difference SD is the sample standard deviation.

| Epsilon | PGD-1 mean accuracy | PGD-5 mean accuracy | Mean paired difference | Sample SD | Positive paired differences |
|---:|---:|---:|---:|---:|---:|
| 0.10 | 60.60% | 60.08% | 0.51 pp | 0.43 pp | 17/20 |
| 0.15 | 28.14% | 26.19% | 1.94 pp | 0.92 pp | 20/20 |
| 0.20 | 5.15% | 3.49% | 1.67 pp | 0.56 pp | 20/20 |

At epsilon 0.10, two repetitions tied and one had a negative paired difference. At epsilon 0.15 and 0.20, all 20 repetitions had lower accuracy under PGD-5. Mean clean accuracy across the 20 repetitions was 93.85% (sample SD 1.15 pp). These results are descriptive; no significance test or inferential confidence interval is reported. The 20 repetitions reuse the same finite dataset and overlapping stratified splits, so they must not be interpreted as 20 independent dataset samples.

The raw report was generated in GitHub Actions run [51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005), commit `a3c57f74d5a5ff502e5ba5324bcd1db48a9c65f1`. Its SHA-256 is `b768d7243e7d818e253e1bd57da936f89200abc8d366dd4dfcc4da4adf09caf9`; the artifact ZIP SHA-256 is `216e49eb84a55b7fdf60c4fc3d07fa0af68f3b34b8e8327c0de4425b4e47de57`.

## 6. Discussion

The paired experiment shows that adding four deterministic random starts produced a modest additional reduction in held-out accuracy for this classifier at epsilon 0.05–0.20. The effect was small at epsilon 0.05 and 0.10, larger at epsilon 0.15 and 0.20, and absent at epsilon 0.30 because both configurations already reached zero measured accuracy. The same model weights, test split, epsilon and first random start were used in each paired comparison, so the observed differences are attributable to the additional PGD candidates within this implementation and run.

This result does not establish that five-start PGD finds worst-case adversarial examples. Selecting the candidate with the highest cross-entropy does not guarantee that its 0/1 classification error is greater for every example. Fixed-step PGD can also be sensitive to step size and objective choice; AutoAttack addresses a broader evaluation problem using diverse attacks [3]. The 20-repetition follow-up shows the same directional pattern at epsilon 0.15 and 0.20, while the result at epsilon 0.10 is less consistent. However, repeated random partitions of one fixed dataset are not independent population samples. Accordingly, both analyses should be interpreted as controlled educational comparisons, not a defense evaluation or security certification.

## 7. Limitations and threats to validity

The dataset is small and low-resolution; only one small MLP is evaluated. In the original five-seed experiment, split and initialization were coupled. The follow-up separates those random streams but still reuses the same finite dataset with overlapping stratified splits; it is not 20 independent datasets. PGD uses ten steps and only five random starts. No AutoAttack, black-box, transfer, adaptive, or certified evaluation is performed. No adversarial training or defense is studied. CPU measurements do not establish GPU behavior. The experiment is reproducible on one software stack, but no external independent implementation or reproduction has yet been obtained. The original five seeds are insufficient for broad statistical claims; the 20-repetition follow-up remains limited by repeated splits of the same dataset. AI assistance was used in the software and writing workflow; the author remains responsible for checking the code, results, citations and final text.

## 8. Conclusion

For the specified 8×8 digits dataset and small JAX classifier, five-start PGD produced slightly lower held-out accuracy than paired one-start PGD in the original five-seed comparison and the 20-repetition independent-stream follow-up. In the follow-up, mean paired differences were 0.51, 1.94 and 1.67 percentage points at epsilon 0.10, 0.15 and 0.20. The results demonstrate why random-start policy and random-stream design should be documented in empirical attack evaluations, but they are limited to one model and one fixed dataset. It does not establish a new attack, a defense, general model vulnerability or certified robustness.

## Data and code availability

Source code, experiment protocol, one-start reference and five-start per-seed report are available at: https://github.com/Kapilesh-T/jax-model-inference-benchmark. The 20-repetition follow-up report is retained as an artifact of [GitHub Actions run 51815142005](https://github.com/Kapilesh-T/jax-model-inference-benchmark/actions/runs/51815142005).

## References

1. I. J. Goodfellow, J. Shlens and C. Szegedy, “Explaining and Harnessing Adversarial Examples,” ICLR, 2015. https://arxiv.org/abs/1412.6572
2. A. Madry, A. Makelov, L. Schmidt, D. Tsipras and A. Vladu, “Towards Deep Learning Models Resistant to Adversarial Attacks,” ICLR, 2018. https://arxiv.org/abs/1706.06083
3. F. Croce and M. Hein, “Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks,” Proceedings of the 37th International Conference on Machine Learning, PMLR 119, 2020. https://proceedings.mlr.press/v119/croce20b.html
4. scikit-learn developers, “`load_digits` dataset documentation.” https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
