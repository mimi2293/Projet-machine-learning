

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



## P-M3 – Thomas – <!-- to complete -->
# PROMPT_LOG — M2: Baseline & AutoML v0.1

**Project:** Predictive Maintenance on AI4I 2020  
**Module owner:** Yves Arthur Dougueli  
**AI tool:** ChatGPT  
**Development date:** 2026-12-08  
**Scope:** Individual contribution to the group prompt log (two entries). Owner review required before submission.

## Interaction 01 — Leakage-safe baseline implementation

### Submitted prompt (preserved from the contemporaneous M2 log)

Help me continue the implementation of the M2 – Baseline & AutoML v0.1 module for the AI4I 2020 Predictive Maintenance dataset.

Respect the following constraints:

1. Use only the six raw operational features and Machine failure as the binary target.
2. Exclude identifiers and all five failure-mode labels from model training.
3. Preserve the existing stratified 80/20 train/test split and five-fold stratified cross-validation with random_state=42, pending confirmation of the shared group split.
4. Fit StandardScaler and OneHotEncoder exclusively within training folds using a ColumnTransformer and an imblearn Pipeline.
5. Implement a majority-class Dummy Classifier, a class-weighted Logistic Regression and a Decision Tree with maximum depth of 4.
6. Use Average Precision as the primary PR performance metric, and report Recall, Precision, F2-score and ROC-AUC.
7. Optimize hyperparameters and classification thresholds using training data only. Keep the test set untouched until final evaluation.
8. Include automated validation checks. Stop execution if any critical assumption fails.
9. Explain every technical choice and identify methodological limitations.
10. Follow the PROJECT BRIEF & GOVERNANCE POLICY. Do not fabricate experimental results or AI audit entries.

Provide the implementation step by step, with code and comments in English and explanations in French.

### AI response and implementation
ChatGPT provided scaffolding for feature selection, stratified splitting, preprocessing, baseline pipelines and evaluation. The notebook implements these in cells [4]–[25]. The six allowed inputs are Type, Air temperature, Process temperature, Rotational speed, Torque and Tool wear. The target is Machine failure. Identifiers and TWF/HDF/PWF/OSF/RNF are excluded from training.

### Verification and statistical rationale
- Cells [6], [8] and [11] check schema, missing values, index disjointness, alignment and unfitted preprocessing.
- Preprocessing is inside each model pipeline; cross-validation fits it on the training portion of each fold.
- The dataset has 339 positive observations out of 10,000. Majority-class accuracy is therefore misleading; Average Precision (AP) is the primary ranking metric.
- Baseline CV AP: Dummy 0.0339, Logistic Regression 0.4409, Decision Tree 0.5063 (rounded recorded results).
- Stratification assumes that a random observation-level split is appropriate; it does not establish temporal or machine-level independence. The shared group split has not been independently verified here.

## Interaction 02 — Training-only AutoML and final evaluation

### Prompt refinement (retrospective summary, not a verbatim transcript)
The following summarizes the optimization requirements applied during the AI-assisted continuation of Interaction 01. It must not be represented as a separately verified exact submitted prompt.

> Continue the baseline implementation with GridSearchCV using stratified five-fold CV and Average Precision. Search Logistic Regression C and shallow Decision Tree hyperparameters (maximum depth 4). Generate out-of-fold scores on training data only. Select a threshold satisfying Recall >= 0.85 and Precision >= 0.50; if none exists, maximize F2 and report the unmet targets. Prioritize eligible models, then rank by AP and F2. Freeze the model and threshold before test evaluation. Report confusion matrices, uncertainty and failure-mode recall without using failure-mode labels for training. Do not invent results or claim that unmet targets were achieved.

### AI response and implementation
Cells [26]–[29] implement grid search, out-of-fold threshold selection, ranking and model export. Cells [30]–[33] implement final test evaluation, stratified bootstrap (2,000 replicates) and failure-mode analysis. Cell [35] checks saved-model score equivalence and key constraints.

### Recorded outcome and limitations
- Neither optimized candidate satisfied both development targets; the fallback selected the Decision Tree, threshold 0.8528 (rounded).
- Final test: AP 0.5004, Recall 0.8529, Precision 0.4173, F2 0.7056; 58 true positives, 10 false negatives, 81 false positives and 1,851 true negatives.
- Recall met the point-estimate target; Precision did not. The 95% bootstrap Recall interval was [0.7647, 0.9268]. Tool wear failure recall was 3/10.
- Hyperparameters and thresholds were selected using the same development data; development scores may be optimistic. Nested CV or separate development validation would improve the protocol. No post-test tuning is justified.
- Bootstrap uncertainty is conditional on the fixed model and class counts and assumes independent observations. It does not quantify all training or deployment uncertainty.
- The notebook uses a manual shared-split confirmation flag; it is not evidence that another student's split is identical.

<<<<<<< HEAD
---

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
=======
## AI disclosure and submission notes
ChatGPT assisted with code scaffolding, debugging, metric interpretation, documentation, reproducibility packaging and oral preparation. The module owner remains responsible for understanding and validating all code and claims. This log is based on the retained M2 documentation and supplied notebook, not a fresh execution. The second entry is a reconstructed refinement of the documented interaction; the owner should confirm it against the original chat or replace it with an actual distinct submitted prompt before counting it toward the required 4–6 group interactions. Merge with the other students' entries in `ai_governance/PROMPT_LOG.md`. Keep substantive verified error corrections in `AI_AUDIT.md` separately.
>>>>>>> c9531f09cb09eab96d97010dc3ce916f2642e499
**Yves**
>>>>>>> ## Interaction 01 — Leakage-safe baseline implementation

### Submitted prompt (preserved from the contemporaneous M2 log)

Help me continue the implementation of the M2 – Baseline & AutoML v0.1 module for the AI4I 2020 Predictive Maintenance dataset.

Respect the following constraints:

1. Use only the six raw operational features and Machine failure as the binary target.
2. Exclude identifiers and all five failure-mode labels from model training.
3. Preserve the existing stratified 80/20 train/test split and five-fold stratified cross-validation with random_state=42, pending confirmation of the shared group split.
4. Fit StandardScaler and OneHotEncoder exclusively within training folds using a ColumnTransformer and an imblearn Pipeline.
5. Implement a majority-class Dummy Classifier, a class-weighted Logistic Regression and a Decision Tree with maximum depth of 4.
6. Use Average Precision as the primary PR performance metric, and report Recall, Precision, F2-score and ROC-AUC.
7. Optimize hyperparameters and classification thresholds using training data only. Keep the test set untouched until final evaluation.
8. Include automated validation checks. Stop execution if any critical assumption fails.
9. Explain every technical choice and identify methodological limitations.
10. Follow the PROJECT BRIEF & GOVERNANCE POLICY. Do not fabricate experimental results or AI audit entries.

Provide the implementation step by step, with code and comments in English and explanations in French.

### AI response and implementation
ChatGPT provided scaffolding for feature selection, stratified splitting, preprocessing, baseline pipelines and evaluation. The notebook implements these in cells [4]–[25]. The six allowed inputs are Type, Air temperature, Process temperature, Rotational speed, Torque and Tool wear. The target is Machine failure. Identifiers and TWF/HDF/PWF/OSF/RNF are excluded from training.

### Verification and statistical rationale
- Cells [6], [8] and [11] check schema, missing values, index disjointness, alignment and unfitted preprocessing.
- Preprocessing is inside each model pipeline; cross-validation fits it on the training portion of each fold.
- The dataset has 339 positive observations out of 10,000. Majority-class accuracy is therefore misleading; Average Precision (AP) is the primary ranking metric.
- Baseline CV AP: Dummy 0.0339, Logistic Regression 0.4409, Decision Tree 0.5063 (rounded recorded results).
- Stratification assumes that a random observation-level split is appropriate; it does not establish temporal or machine-level independence. The shared group split has not been independently verified here.

## Interaction 02 — Training-only AutoML and final evaluation

### Prompt refinement (retrospective summary, not a verbatim transcript)
The following summarizes the optimization requirements applied during the AI-assisted continuation of Interaction 01. It must not be represented as a separately verified exact submitted prompt.

> Continue the baseline implementation with GridSearchCV using stratified five-fold CV and Average Precision. Search Logistic Regression C and shallow Decision Tree hyperparameters (maximum depth 4). Generate out-of-fold scores on training data only. Select a threshold satisfying Recall >= 0.85 and Precision >= 0.50; if none exists, maximize F2 and report the unmet targets. Prioritize eligible models, then rank by AP and F2. Freeze the model and threshold before test evaluation. Report confusion matrices, uncertainty and failure-mode recall without using failure-mode labels for training. Do not invent results or claim that unmet targets were achieved.

### AI response and implementation
Cells [26]–[29] implement grid search, out-of-fold threshold selection, ranking and model export. Cells [30]–[33] implement final test evaluation, stratified bootstrap (2,000 replicates) and failure-mode analysis. Cell [35] checks saved-model score equivalence and key constraints.

### Recorded outcome and limitations
- Neither optimized candidate satisfied both development targets; the fallback selected the Decision Tree, threshold 0.8528 (rounded).
- Final test: AP 0.5004, Recall 0.8529, Precision 0.4173, F2 0.7056; 58 true positives, 10 false negatives, 81 false positives and 1,851 true negatives.
- Recall met the point-estimate target; Precision did not. The 95% bootstrap Recall interval was [0.7647, 0.9268]. Tool wear failure recall was 3/10.
- Hyperparameters and thresholds were selected using the same development data; development scores may be optimistic. Nested CV or separate development validation would improve the protocol. No post-test tuning is justified.
- Bootstrap uncertainty is conditional on the fixed model and class counts and assumes independent observations. It does not quantify all training or deployment uncertainty.
- The notebook uses a manual shared-split confirmation flag; it is not evidence that another student's split is identical.

## AI disclosure and submission notes
ChatGPT assisted with code scaffolding, debugging, metric interpretation, documentation, reproducibility packaging and oral preparation. The module owner remains responsible for understanding and validating all code and claims. This log is based on the retained M2 documentation and supplied notebook, not a fresh execution. The second entry is a reconstructed refinement of the documented interaction; the owner should confirm it against the original chat or replace it with an actual distinct submitted prompt before counting it toward the required 4–6 group interactions. Merge with the other students' entries in `ai_governance/PROMPT_LOG.md`. Keep substantive verified error corrections in `AI_AUDIT.md` separately.

