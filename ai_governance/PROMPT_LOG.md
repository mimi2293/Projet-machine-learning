# PROMPT_LOG – High-stakes AI interactions

Target: 4–6 entries, at least one per student, showing how each prompt constrained the LLM (schema, leakage
boundaries, assumptions, fallback).

---

## P-M4-1 – Myriam Khouja – Reproducibility of the data audit script (2026-12-08)

**Tool:** Claude (Anthropic)

**Prompt (iteration 1, bare):** pasted the M1 data audit script with no instruction.
→ The AI reviewed the script and suggested improvements, but did not flag that the CSV path depended on the
folder from which Python is launched.

**Prompt (iteration 2, constrained):** "Will this code run for every person we send the zip with the dataset to?"
then "We have to submit the zip to our professor; the code must be reproducible."
→ The constraint (another machine, another working folder, a fresh environment) made the AI check paths, pinned
dependencies, random seeds and the archive layout.

**Decision taken:** project root resolved from `data/ai4i2020.csv` (`src/data.find_project_root`), pinned
`requirements.txt`, seed 42 everywhere, final test in a fresh virtual environment.

---

## P-M4-2 – Myriam Khouja – Choice and implementation of the M4 model (2026-12-09)

**Tool:** Claude (Anthropic)

**Context given:** the project guidelines PDF and governance brief, and the M2/M3 notebooks in the group repository.

**Prompt (bare):** "Choose what seems simplest to implement and finish the project."
→ The AI proposed TabNet, an MLP or an EBM, chose an MLP (scikit-learn only, no new dependency) and drafted the M4
notebook.

**Constraints that framed the output** (from the brief and the existing M2/M3 protocol):
- same six raw inputs; failure-mode flags kept outside `X` (leakage);
- same 80/20 stratified split and 5-fold CV with seed 42, with asserts on class counts;
- scaling and resampling inside the pipeline, fitted on training folds only;
- Average Precision as primary metric, threshold chosen on out-of-fold scores only;
- no use of the holdout set (`RUN_HOLDOUT = False`).

**What I verified myself:** <!-- MYRIAM: write what you checked line by line and what you changed -->

---

## P-M1 – Elie – <!-- to complete -->

## P-M2 – Yves – <!-- to complete -->

## P-M3-1 – Thomas Rasolofondraibe – Fair comparison of the initial M3 models

**Tool.** Codex (OpenAI)

**Prompt (paraphrased).** Implement the initial Random Forest and Gradient Boosting experiments and compare
them with the M2 baselines.

**Constraints added in the same request.**
- Use the six raw features, the existing development set and the same five validation folds for both models.
- Fit preprocessing inside each training fold. Leave the holdout out of the comparison.
- Use a 0.5 cutoff for class metrics and positive-class scores for Average Precision. Keep the initial models
  unweighted and untuned.

**Decision taken.** Use a fresh pipeline for each fold and report the saved M2 scores with their training
settings. This makes the comparison easier to interpret because the M2 Logistic Regression and Decision Tree
used balanced class weights.

**Verification.** Codex ran the initial experiments in two clean kernels. The fold scores matched, and a
check confirmed that the scaler saw only the training rows of each fold.
