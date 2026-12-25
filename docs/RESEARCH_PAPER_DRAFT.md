# A Reproducibility-Focused Case Study of FGSM and Multi-Restart PGD Against a Small JAX Digit Classifier

**Author:** Kapilesh T  
**Affiliation:** To be confirmed by the author  
**Manuscript status:** Internal working draft; not ready for submission or public preprint  
**Version:** 0.1

> **Research-integrity notice:** This draft distinguishes previously recorded one-start measurements from the planned five-start experiment. The five-start results section must not be completed until the CI run has finished and its raw JSON has been inspected. This work does not claim a novel attack, defense, or certified robustness result.

## Abstract

Adversarial examples expose a limitation of standard neural-network accuracy: small, deliberately optimized input perturbations can change a model's prediction. This study is designed as a reproducibility-focused case study of gradient-based robustness evaluation in JAX. It examines a small fully connected classifier trained on scikit-learn's 8×8 handwritten-digits dataset and compares the one-step Fast Gradient Sign Method (FGSM) with Projected Gradient Descent (PGD) under an untargeted white-box L-infinity threat model. The planned extension compares one-start PGD with a paired five-start configuration that retains the original random start and selects the highest-cross-entropy candidate independently for each example. Five stratified split/initialization seeds and six perturbation budgets are used. **The five-start experiment and paired analysis are pending; no conclusion about their effect is made in this draft.** The study is limited to a small educational model and is not a general robustness benchmark.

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

The five-start selection rule is expected to produce per-example cross-entropy no lower than its shared first restart. This is an implementation invariant. It does not guarantee lower classification accuracy. The empirical expectation that five-start PGD will reduce or maintain accuracy is tested and reported without changing the selection rule after observing results.

## 4. Methods

### 4.1 Dataset and preprocessing

The experiment uses scikit-learn's bundled `load_digits` dataset: 1,797 grayscale images, each represented by 64 pixel values corresponding to an 8×8 image. Pixel values are divided by 16 and represented as float32 values in [0,1]. Each seed uses a stratified 80/20 train/test split.

### 4.2 Classifier

The model is a fully connected 64→32→10 network with a tanh hidden activation. It is trained using cross-entropy and full-batch gradient descent for 160 update steps with a learning rate of 0.2. The five existing seeds (42–46) control both the train/test split and weight initialization; these two sources of variability are therefore not independently estimated.

### 4.3 Threat model and attacks

The threat model is untargeted, white-box evasion under an L-infinity perturbation budget. Inputs are clipped to [0,1]. The evaluated epsilon values are 0, 0.05, 0.10, 0.15, 0.20 and 0.30.

FGSM applies one gradient-sign step. PGD applies ten projected gradient-sign steps with step size epsilon/4 and a uniform random start. The planned multi-start configuration uses five starts. The supplied PRNG key is the first start in both one-start and five-start runs; four additional starts are derived deterministically. For each example, the candidate with the highest cross-entropy loss is retained.

### 4.4 Metrics and analysis

The primary outcome is held-out classification accuracy. Results are reported per seed and epsilon, followed by the mean and population standard deviation across five seeds. The paired accuracy difference is defined as:

`accuracy(PGD-1) - accuracy(PGD-5)`

A positive difference indicates lower accuracy under the five-start configuration. Five seeds are insufficient to support broad statistical claims; the analysis is descriptive. The full per-seed JSON reports are retained.

### 4.5 Reproducibility

The reference environment is Python 3.12, JAX 0.12.1, NumPy 2.5.5 and scikit-learn 1.10.0 on CPU. The repository contains a hash-locked dependency setup, regression tests and a one-command reproduction script. The exact commit, workflow run and artifact checksum must accompany the new five-start report.

## 5. Results

### 5.1 Existing one-start reference

The repository's existing five-seed reference reports a clean mean accuracy of 93.89% (population standard deviation 1.44 percentage points). The recorded one-start attack results are:

| Epsilon | FGSM mean accuracy | PGD-1 mean accuracy |
|---:|---:|---:|
| 0.00 | 93.89% | 93.89% |
| 0.05 | 81.94% | 81.72% |
| 0.10 | 61.06% | 60.00% |
| 0.15 | 32.67% | 27.67% |
| 0.20 | 9.22% | 5.22% |
| 0.30 | 0.00% | 0.00% |

These are previously committed measurements, not results newly generated for this manuscript.

### 5.2 Five-start PGD and paired comparison

**Pending.** Insert the exact per-seed five-start results, aggregate accuracy, paired differences, environment metadata and artifact reference only after inspecting the completed CI artifact. Do not estimate or fabricate these values.

## 6. Discussion

**Pending the five-start experiment.** The discussion must distinguish changes in cross-entropy from changes in classification accuracy. It must also explain any epsilon values where the five-start result does not reduce accuracy and avoid treating five-start PGD as a worst-case guarantee.

## 7. Limitations and threats to validity

The dataset is small and low-resolution; only one small MLP is evaluated. The five seeds jointly vary split and initialization, so their effects cannot be separated. PGD uses ten steps and a limited number of random starts. No AutoAttack, black-box, transfer, adaptive, or certified evaluation is performed. No adversarial training or defense is studied. CPU measurements do not establish GPU behavior. The experiment is a reproducible run on one software stack, not independent replication. AI assistance was used in the software and writing workflow; the author remains responsible for checking the code, results, citations and final text.

## 8. Conclusion

**Pending.** Write only after the five-start results and paired analysis have been verified. The conclusion must remain limited to this dataset, model, threat model and attack configuration.

## Data and code availability

Source code, experiment protocol and the existing one-start reference are available at: https://github.com/Kapilesh-T/jax-model-inference-benchmark

## References

1. I. J. Goodfellow, J. Shlens and C. Szegedy, “Explaining and Harnessing Adversarial Examples,” ICLR, 2015. https://arxiv.org/abs/1412.6572
2. A. Madry, A. Makelov, L. Schmidt, D. Tsipras and A. Vladu, “Towards Deep Learning Models Resistant to Adversarial Attacks,” ICLR, 2018. https://arxiv.org/abs/1706.06083
3. F. Croce and M. Hein, “Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks,” Proceedings of the 37th International Conference on Machine Learning, PMLR 119, 2020. https://proceedings.mlr.press/v119/croce20b.html
4. scikit-learn developers, “`load_digits` dataset documentation.” https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
