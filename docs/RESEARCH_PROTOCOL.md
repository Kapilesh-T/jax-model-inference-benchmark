# Research protocol and experiment log template

## Purpose

This document defines a cautious, repeatable way to extend the repository's existing educational benchmark and adversarial-robustness experiment. It is a protocol, not a claim that new experiments have been run or that the current project contains a novel attack or defense.

## 1. Separate the research questions

### A. Dense inference performance

Question: how do NumPy, eager JAX and compiled JAX behave for the same synthetic dense operation on a specified machine and software stack?

- Independent variables: batch size, input width, output width, backend and (only in a separately controlled study) hardware.
- Primary measurements: median latency, p95 latency, IQR, raw samples and rows per second.
- Secondary observations: initialization, placement and compilation intervals.
- Correctness: compare outputs with the float64 reference before interpreting timing.
- Controls: identical input arrays, dtype, workload shape, repeat count, precision setting and CPU availability where applicable.

Do not combine the synthetic benchmark with classifier training or attack evaluation. A faster matrix multiplication does not imply a more robust classifier.

### B. Classifier robustness

Question: how does the documented small digits classifier's held-out accuracy change under the specified untargeted FGSM and PGD perturbations, and how does a paired five-start PGD evaluation compare with the one-start baseline?

- Dataset: the bundled scikit-learn 8×8 digits dataset.
- Model: the repository's documented 64→32→10 dense classifier.
- Split: stratified train/test split as implemented by the training script.
- Threat model: white-box, untargeted, L-infinity-bounded perturbations with input clipping to [0, 1].
- Attacks: FGSM and seeded random-start PGD.
- Independent variables: attack method, epsilon, PGD restart count and random seed.
- Primary measurement: held-out classification accuracy.
- Reproducibility: retain configuration, per-seed metrics and raw machine-readable reports.

The default PGD configuration uses one random start per seed to preserve the recorded baseline. The evaluator also supports 2–20 deterministic random starts with `python -m scripts.eval_robustness --restarts 5`. The supplied PRNG key is the first restart for every configuration; additional starts are derived deterministically from that key. This makes the one-start trajectory an exact member of the multi-start candidate set. The corrected evaluator compares the clean input, each random start and every post-update iterate, retaining the highest per-example cross-entropy candidate across all of them. It does not select one batch-wide candidate. The report records `pgd_restarts`; comparisons reject a different restart count. More restarts can strengthen this empirical probe but increase compute cost. Higher cross-entropy does not mathematically guarantee lower 0/1 accuracy, and even multiple restarts are not a proof of worst-case robustness or a certified robustness measurement. A post-run code review found that the initial implementation omitted the clean input and intermediate iterates from candidate selection. The corrected implementation and rerun are recorded in `docs/ROBUSTNESS.md`; the original pre-run hypotheses below are retained unchanged rather than rewritten after observing results.

## 2. Hypotheses must be written before running

For the paired one-start versus five-start comparison, record these expectations before inspecting the new results:

- H1 (selection invariant, preregistered): for each evaluated example, the selected five-start PGD candidate has cross-entropy no lower than the candidate from the shared first restart, up to floating-point tolerance. This is an implementation invariant, not an empirical discovery.

After the initial run, a code review strengthened the implementation invariant: the corrected selector must also return per-example loss no lower than the clean input, every random start and every intermediate iterate evaluated across all restarts. This post-run correction is a code-quality improvement, not a retroactive change to the preregistered hypothesis.
- H2 (empirical expectation): at positive epsilon, five-start PGD is expected to produce equal or lower held-out accuracy than one-start PGD on average. This is not guaranteed because maximizing cross-entropy is not identical to maximizing the 0/1 misclassification indicator. Report any contrary result without changing the selection rule after observing it.
- H3 (epsilon trend): held-out accuracy is expected to decline as epsilon increases for the specified model and attack configurations. This is an expectation for this experiment, not a universal law.

Do not rewrite a hypothesis after seeing the output and present it as pre-registered.

## 3. Minimum experiment record

For every run, preserve:

- Run identifier and UTC timestamp.
- Git commit SHA and working-tree cleanliness.
- Python, JAX, NumPy and scikit-learn versions as applicable.
- Operating system, CPU/GPU model, driver and device identifier.
- Dataset source/version and split seed.
- Model architecture and training configuration.
- Attack name, epsilon, step count, step size, random-start policy and seed.
- Batch size and evaluation sample count.
- Raw per-seed/per-run metrics and the exact command used.
- Any failures, exclusions or deviations from the planned protocol.

Never replace raw results with only a chart or average. Keep generated reports out of source control unless they are intentionally reviewed, reproducible project evidence.

## 4. Analysis rules

- Report the number of seeds and evaluation examples.
- Report mean and standard deviation with the convention stated (the existing report uses population standard deviation).
- Show per-seed values where practical; aggregate metrics can hide instability.
- Compare epsilon-zero attack output with clean evaluation as an implementation sanity check.
- Check that perturbations remain within the declared L-infinity budget and valid input range.
- For the one-start/five-start comparison, pair the same model, split, epsilon and initial PRNG key.
- Report per-seed differences as well as aggregate means; do not rely on averages alone.
- Do not compare results across different data splits, model versions or hardware as if only one variable changed.
- Do not infer causality from a single run.
- Include negative, inconclusive and failed results.
- State whether results are exploratory, replicated locally, or independently reproduced.

## 5. Proposed extension sequence

1. Reproduce the current baseline and robustness report without changing code.
2. Verify each result against the existing reference and inspect per-seed outputs.
3. Compare the existing one-start PGD baseline with a predeclared five-start configuration that includes the original start plus four additional deterministic starts.
4. Add tests for per-example selection, paired-start inclusion, determinism and perturbation constraints.
5. Run the same seeds and evaluation split for baseline and modified configuration.
6. Compare paired per-seed results and report limitations.
7. Only then decide whether a larger dataset, stronger model, additional attack or defense is justified.

Do not introduce adversarial training, a new dataset or a new model architecture merely to make the project look larger. Each extension should answer a clearly stated question and fit the available compute budget.

## 6. Experiment log template

Copy this section for each new experiment.

### Identification

- Run ID:
- Date/time (UTC):
- Git commit:
- Research question:
- Pre-run hypothesis:

### Environment

- OS/kernel:
- CPU:
- GPU and driver (or “not used”):
- Python:
- JAX:
- NumPy:
- Other dependencies:

### Configuration

- Dataset and version:
- Split seed(s):
- Model and training settings:
- Attack/configuration:
- Epsilon values:
- Steps/restarts:
- Exact command:

### Results

- Number of runs/seeds:
- Per-run raw metrics location:
- Aggregate metric and definition:
- Failed or excluded runs:
- Correctness/constraint checks:

### Interpretation

- What the evidence supports:
- What it does not support:
- Deviations and confounders:
- Reproduction status:
- Next experiment:

## 7. Publication and claim discipline

A repository experiment is not automatically a peer-reviewed research contribution. Before describing work as novel, compare it with relevant literature, identify a defensible research gap, design an appropriate baseline and obtain independent review. Cite datasets, methods and external code. Disclose AI assistance and do not describe AI-generated prose as independent scientific validation.

The current project is an educational engineering and research-learning platform. Its existing results are limited to the model, dataset, attacks, software versions and CPU conditions documented in [ROBUSTNESS](ROBUSTNESS.md) and [METHODOLOGY](METHODOLOGY.md).
