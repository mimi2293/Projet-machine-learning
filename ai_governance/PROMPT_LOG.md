# PROMPT_LOG – High-stakes AI interactions

**Project:** Predictive Maintenance on AI4I 2020 (ESILV A4, 2026)
**Group:** Elie Dutheil de la Rochère (M1), Yves Arthur Dougueli (M2), Thomas Rasolofondraibe (M3), Myriam Khouja (M4)

Requirement: 4–6 entries, at least one per student, showing how each prompt constrained the LLM (schema, leakage
boundaries, assumptions, fallback). Verified error corrections are recorded separately in `AI_AUDIT.md`.

## Summary

| ID | Module | Student | AI tool | Date | Topic | Prompt type |
|---|---|---|---|---|---|---|
| P-M1-1 | M1 | [elie] | [claude] | 2026-12-08 | Step 2 dataset description | Bare, then constrained by the governance brief |
| P-M1-2 | M1 | [elie] | [claude] | 2026-12-08 | Reproducible audit code | Specific output, then iterated constraints |
| P-M1-3 | M1 | [elie] | [claude] | 2026-12-08 | Understanding the code before the defense | Explanation request |
| P-M2-1 | M2 | Yves Arthur Dougueli | ChatGPT | 2026-12-08 | Leakage-safe baseline implementation | Constrained (10 explicit constraints) |
| P-M2-2 | M2 | Yves Arthur Dougueli | ChatGPT | 2026-12-08 | Training-only AutoML and final evaluation | Retrospective summary (to confirm) |
| P-M3-1 | M3 | Thomas Rasolofondraibe | ChatGPT (OpenAI) | [08-12-2026] | Fair comparison of the initial M3 models | Constrained |
| P-M4-1 | M4 | Myriam Khouja | Claude (Anthropic) | 2026-12-08 | Reproducibility of the data audit script | Bare, then constrained |
| P-M4-2 | M4 | Myriam Khouja | Claude (Anthropic) | 2026-12-09 | Portability fix of the M2 notebook (Colab dependencies) | Bare, with reproducibility constraints |

---

## M1 – Data audit (Step 2)

### Disclosure summary (what the LLM produced)

| Deliverable | LLM contribution | Human verification |
|---|---|---|
| Step 2 dataset description (report text) | First draft of the text and the table | Figures re-computed with the audit notebook; one wrong figure found (see `AI_AUDIT.md`) |
| `code_step2_elie_myriam_thomas_yves.ipynb` | First version of the audit script | Run on our machine, path fixed, outputs compared with the report |
| Explanations of the code and of the project rules | Explanatory text for study purposes | Read and checked against the course material and the project brief |

### P-M1-1 – Step 2: dataset description

**Student:** [elie] · **Date:** 2026-12-08

**Goal:** write the "Dataset Identification and Collection" part of the project specification.

**Prompt used (translated from French):** "With my group we are at step 2 of the Machine Learning project. We chose
the AI4I 2020 dataset (Kaggle link). Let's do step 2, I think I gave you the information you need."
Attached: the lab brief (LAB4.pdf) and `ai4i2020.csv`.

**Type of prompt:** bare prompt. No schema, no leakage boundary, no required metric.

**What the LLM did well:** it opened the CSV, computed size, types, missing values and class balance, and
spontaneously flagged the five failure-mode columns as a leakage risk.

**What was wrong or missing:** an unverified licence statement and a wrong count of rows with failure-mode flags
(357 instead of 348). See `AI_AUDIT.md`, entry 1.

**Follow-up prompt (translated):** "For the format, make sure to respect the grading scheme and what the teachers
expect." Attached: the "Project Brief & Governance Policy".

**Effect of the constraint:** the LLM re-computed its figures on the data, announced and corrected its own error, and
added the points the rubric rewards: leakage guardrail, imbalance-aware metrics, label inconsistencies, uncertainty
reporting, fixed seeds, pinned dependencies and AI disclosure.

**Result kept:** corrected Step 2 text in the report.

### P-M1-2 – Reproducible audit code

**Student:** [thomas] · **Date:** 2026-12-08

**Goal:** get code that recomputes every figure quoted in Step 2.

**Prompt used (translated):** "I need code that finds what you found, this is what is expected of me for this part."

**Type of prompt:** short but specific about the output: code that reproduces each reported figure.

**Result:** a Python script with five blocks (structure and quality, features, target and imbalance, failure modes and
label consistency, final feature set) and an `assert` that stops the code if a failure-mode column, an identifier or
the target is used as a feature.

**Iterations driven by us (constraints added after testing):**
1. The first version took the file path from `sys.argv`, which does not work in Jupyter, and used an absolute Windows
   path on our side. We asked what to change for Anaconda/Jupyter.
2. We then stated the real constraint: the notebook must run on the teacher's computer, with the CSV inside the zip.
   The LLM replaced absolute paths with a relative path (`Path("ai4i2020.csv")`) and gave a test procedure (unzip in
   an empty folder, Restart & Run All).
3. Our run printed `False` for `CSV_PATH.exists()` because the CSV was not yet copied next to the notebook. We pasted
   the full error message to get a diagnosis.

**Verification by us:** the script was run on our machine and the printed values were compared with the report.

### P-M1-3 – Understanding the code before the defense

**Student:** [thomas] · **Date:** 2026-12-08

**Goal:** make sure each member can explain the code line by line (individual defense, code ownership).

**Prompt used (translated):** "Now I want to understand the code we wrote for step 2."

**Result:** block-by-block explanation (what each pandas call does and why it is in the report), plus three
statistical ideas to be able to explain: why accuracy is misleading with imbalanced classes, what data leakage is,
and why identifiers are useless.

---

## M2 – Baseline & AutoML v0.1

**Module owner:** Yves Arthur Dougueli · **AI tool:** ChatGPT · **Date:** 2026-12-08

### P-M2-1 – Leakage-safe baseline implementation

**Submitted prompt (preserved from the contemporaneous M2 log):**

> Help me continue the implementation of the M2 – Baseline & AutoML v0.1 module for the AI4I 2020 Predictive
> Maintenance dataset.
>
> Respect the following constraints:
>
> 1. Use only the six raw operational features and Machine failure as the binary target.
> 2. Exclude identifiers and all five failure-mode labels from model training.
> 3. Preserve the existing stratified 80/20 train/test split and five-fold stratified cross-validation with
>    random_state=42, pending confirmation of the shared group split.
> 4. Fit StandardScaler and OneHotEncoder exclusively within training folds using a ColumnTransformer and an imblearn
>    Pipeline.
> 5. Implement a majority-class Dummy Classifier, a class-weighted Logistic Regression and a Decision Tree with maximum
>    depth of 4.
> 6. Use Average Precision as the primary PR performance metric, and report Recall, Precision, F2-score and ROC-AUC.
> 7. Optimize hyperparameters and classification thresholds using training data only. Keep the test set untouched
>    until final evaluation.
> 8. Include automated validation checks. Stop execution if any critical assumption fails.
> 9. Explain every technical choice and identify methodological limitations.
> 10. Follow the PROJECT BRIEF & GOVERNANCE POLICY. Do not fabricate experimental results or AI audit entries.
>
> Provide the implementation step by step, with code and comments in English and explanations in French.

**AI response and implementation:** ChatGPT provided scaffolding for feature selection, stratified splitting,
preprocessing, baseline pipelines and evaluation. The notebook implements these in cells [4]–[25]. The six allowed
inputs are Type, Air temperature, Process temperature, Rotational speed, Torque and Tool wear. The target is Machine
failure. Identifiers and TWF/HDF/PWF/OSF/RNF are excluded from training.

**Verification and statistical rationale:**
- Cells [6], [8] and [11] check schema, missing values, index disjointness, alignment and unfitted preprocessing.
- Preprocessing is inside each model pipeline; cross-validation fits it on the training portion of each fold.
- The dataset has 339 positive observations out of 10,000. Majority-class accuracy is therefore misleading; Average
  Precision (AP) is the primary ranking metric.
- Baseline CV AP: Dummy 0.0339, Logistic Regression 0.4409, Decision Tree 0.5063 (rounded recorded results).
- Stratification assumes that a random observation-level split is appropriate; it does not establish temporal or
  machine-level independence. The shared group split has not been independently verified here.

### P-M2-2 – Training-only AutoML and final evaluation

**Prompt refinement (retrospective summary, not a verbatim transcript).** The following summarizes the optimization
requirements applied during the AI-assisted continuation of P-M2-1. It must not be represented as a separately
verified exact submitted prompt.

> Continue the baseline implementation with GridSearchCV using stratified five-fold CV and Average Precision. Search
> Logistic Regression C and shallow Decision Tree hyperparameters (maximum depth 4). Generate out-of-fold scores on
> training data only. Select a threshold satisfying Recall >= 0.85 and Precision >= 0.50; if none exists, maximize F2
> and report the unmet targets. Prioritize eligible models, then rank by AP and F2. Freeze the model and threshold
> before test evaluation. Report confusion matrices, uncertainty and failure-mode recall without using failure-mode
> labels for training. Do not invent results or claim that unmet targets were achieved.

**AI response and implementation:** cells [26]–[29] implement grid search, out-of-fold threshold selection, ranking
and model export. Cells [30]–[33] implement final test evaluation, stratified bootstrap (2,000 replicates) and
failure-mode analysis. Cell [35] checks saved-model score equivalence and key constraints.

**Recorded outcome and limitations:**
- Neither optimized candidate satisfied both development targets; the fallback selected the Decision Tree, threshold
  0.8528 (rounded).
- Final test: AP 0.5004, Recall 0.8529, Precision 0.4173, F2 0.7056; 58 true positives, 10 false negatives,
  81 false positives and 1,851 true negatives.
- Recall met the point-estimate target; Precision did not. The 95% bootstrap Recall interval was [0.7647, 0.9268].
  Tool wear failure recall was 3/10.
- Hyperparameters and thresholds were selected using the same development data; development scores may be
  optimistic. Nested CV or separate development validation would improve the protocol. No post-test tuning is
  justified.
- Bootstrap uncertainty is conditional on the fixed model and class counts and assumes independent observations. It
  does not quantify all training or deployment uncertainty.
- The notebook uses a manual shared-split confirmation flag; it is not evidence that another student's split is
  identical.

---

## M3 – Advanced models & ensembles (AutoML v0.2)

### P-M3-1 – Fair comparison of the initial M3 models

**Student:** Thomas Rasolofondraibe · **AI tool:** ChatGPT (OpenAI)

**Prompt (paraphrased):** Implement the initial Random Forest and Gradient Boosting experiments and compare them with
the M2 baselines.

**Constraints added in the same request:**
- Use the six raw features, the existing development set and the same five validation folds for both models.
- Fit preprocessing inside each training fold. Leave the holdout out of the comparison.
- Use a 0.5 cutoff for class metrics and positive-class scores for Average Precision. Keep the initial models
  unweighted and untuned.

**Decision taken:** use a fresh pipeline for each fold and report the saved M2 scores with their training settings.
This makes the comparison easier to interpret because the M2 Logistic Regression and Decision Tree used balanced class
weights.

**Verification:** The initial experiments ran in two clean kernels. The fold scores matched, and a check
confirmed that the scaler saw only the training rows of each fold.

---

## M4 – Out-of-course model & explainability

### P-M4-1 – Reproducibility of the data audit script

**Student:** Myriam Khouja · **AI tool:** Claude (Anthropic) · **Date:** 2026-12-08

**Prompt (iteration 1, bare):** pasted the M1 data audit script with no instruction.
→ The AI reviewed the script and suggested improvements, but did not flag that the CSV path depended on the folder
from which Python is launched.

**Prompt (iteration 2, constrained):** "Will this code run for every person we send the zip with the dataset to?"
then "We have to submit the zip to our professor; the code must be reproducible."
→ The constraint (another machine, another working folder, a fresh environment) made the AI check paths, pinned
dependencies, random seeds and the archive layout.

**Decision taken:** project root resolved from `data/ai4i2020.csv` (`src/data.find_project_root`), pinned
`requirements.txt`, seed 42 everywhere, final test in a fresh virtual environment.

### P-M4-2 – Portability fix of the M2 notebook (Colab dependencies)

**Student:** Myriam Khouja · **AI tool:** Claude (Anthropic) · **Date:** 2026-12-09

**Context:** while reviewing the group repository, the AI found that the M2 notebook could not run on the
professor's machine: it installed packages with `!pip install`, downloaded the data from the Internet with
`fetch_ucirepo` instead of using `data/ai4i2020.csv`, imported `google.colab` (crashes outside Colab), wrote
outputs to paths relative to the launch folder, and overwrote the project's `requirements.txt`.

**Prompt (translated from French, bare):** "Fix Yves' thing."

**Constraints applied to the fix** (from our earlier requirement that the zip must be reproducible):
- change only portability code (data loading, paths, Colab-only cells); never touch the modelling code;
- read the local CSV through the shared loader `src/data.load_ai4i`, which checks 10,000 rows and 339 failures;
- the fixed notebook must give exactly the same outputs as Yves' original run.

**Result:** 5 changes (no `!pip install`; local CSV instead of `ucimlrepo`; outputs in `results/m2/` and
`models/m2/`; package versions printed instead of overwriting `requirements.txt`; Colab download cell removed),
plus a `.gitignore` for generated folders.

**Verification by me:** re-ran the notebook from a fresh clone in a new virtual environment (Windows,
Python 3.13.17, pinned `requirements.txt`): no error, and the Decision Tree CV AP is 0.5063 ± 0.0421, identical to
Yves' original output. The `KeyError` messages printed after execution come from `joblib`'s temporary-file cleanup
on Windows (`n_jobs=-1`) and do not affect results. Yves was informed of the change.
**What I verified myself:**
- Re-ran all four modules (M1 script, M2, M3, M4 notebooks) from a fresh clone of the repository, in a new
  virtual environment on Windows with Python 3.13.17 and the pinned `requirements.txt`. Every key number was
  identical to the committed outputs (M2 tree CV AP 0.5063, M3 pooled OOF AP 0.9147, M4 threshold 0.2749).
- Walked through the M4 notebook section by section: the leakage `assert` on `X` (Section 2), the split and
  fold checks (Section 3), the pipeline and out-of-fold function (Section 4), and every output table and plot
  (imbalance strategies, grid search, comparison with M2/M3, permutation importance, PDP/ICE, recall by failure
  mode, local explanations).
- Checked that model comparison and threshold selection use Average Precision, recall, precision and F2 on
  out-of-fold predictions, not accuracy, and that the test set is never used (`RUN_HOLDOUT = False`).
---

## AI disclosure

- **M1:** [Claude] assisted with the Step 2 text, the audit script and code explanations (see the disclosure
  summary above).
- **M2:** ChatGPT assisted with code scaffolding, debugging, metric interpretation, documentation, reproducibility
  packaging and oral preparation. The module owner remains responsible for understanding and validating all code and
  claims. This log is based on the retained M2 documentation and supplied notebook, not a fresh execution. P-M2-2 is
  a reconstructed refinement of the documented interaction; the owner should confirm it against the original chat or
  replace it with an actual distinct submitted prompt.
- **M3:** ChatGPT (OpenAI) assisted with the initial model experiments.
- **M4:** Claude (Anthropic) generated the M4 notebook (`notebooks/M4_MLP_Explainability_Myriam.ipynb`: MLP,
  grid search, threshold, permutation importance, PDP/ICE, error analysis, local explanations), the shared `src/`
  modules, `requirements.txt` and `README.md`, the portability fixes to the M1 script and the M2 notebook, the first
  drafts of the M4 governance entries. Flaws caught are recorded in `AI_AUDIT.md`
  (A-M4-1 to A-M4-3). What I verified myself:
    - Re-ran all four modules (M1 script, M2, M3, M4 notebooks) from a fresh clone of the repository, in a new
      virtual environment on Windows with Python 3.13.17 and the pinned `requirements.txt`. Every key number was
      identical to the committed outputs (M2 tree CV AP 0.5063, M3 pooled OOF AP 0.9147, M4 threshold 0.2749).
    - Walked through the M4 notebook section by section: the leakage `assert` on `X` (Section 2), the split and
      fold checks (Section 3), the pipeline and out-of-fold function (Section 4), and every output table and plot.
    - Checked that model comparison and threshold selection use Average Precision, recall, precision and F2 on
      out-of-fold predictions, not accuracy, and that the test set is never used (`RUN_HOLDOUT = False`).
