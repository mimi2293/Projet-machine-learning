# AI_AUDIT – Catch & Correct report

At least 4 concrete flaws caught in AI outputs, at least one per student, each with root cause and verified fix.

---

## A-M4-1 – Myriam Khouja – Working-directory-dependent data path

**Flaw.** The data audit script loaded `Path("ai4i2020.csv")`. The AI's first review only suggested raising an error if
the file was missing; it did not flag that a relative path depends on the folder Python is launched from, not on where
the script is.

**Root cause.** The review assumed the script is always launched from the folder containing the CSV.

**Impact.** The script fails on the professor's machine as soon as it is launched from another folder, or when the zip
creates a sub-folder (Reproducibility criterion).

**Fix.** `src/data.find_project_root()` walks up from the current folder until it finds `data/ai4i2020.csv`.

**Verification.** M4 notebook executed both from the project root and from `notebooks/` in a fresh copy of the project.

---

## A-M4-2 – Myriam Khouja – Local explanation computed with a model that had seen the row

**Flaw.** In the first M4 draft, the "missed tool-wear failure" (UID 1764) was explained with the final model, fitted on
the whole development set. That model gave P(failure) = 0.825, above the threshold 0.275, although the same row had been
missed out-of-fold.

**Root cause.** The final model was trained on that row, so it explained a memorised answer instead of the prediction
being analysed (a form of evaluation leakage).

**Fix.** Each case is now explained with the fold model that produced its out-of-fold score
(`model_that_never_saw`), and an `assert` checks that this model reproduces the out-of-fold probability.

**Verification.** The assert passes; the missed case now has a probability below the threshold.

---

## A-M4-3 – Myriam Khouja – Conclusions written before the results

**Flaw.** The AI drafted the M4 conclusions before running the notebook. One claim ("the train/validation gap is large
for the bigger networks") did not match the output: the gap is 0.17–0.24 for every configuration. The draft also
omitted that the MLP does not reach the recall ≥ 0.85 / precision ≥ 0.50 target.

**Root cause.** Generic expectations about neural networks presented as findings.

**Fix.** Conclusions rewritten from the printed tables (AP, recall, precision, F2, gap, recall per mode).

**Verification.** Every number in Section 9 was checked against the notebook outputs.

---

## A-M1 – Elie – 
Wrong count of rows with a failure-mode flag

In its first Step 2 draft, the AI stated that "357 rows have at least one failure-mode flag"
(TWF, HDF, PWF, OSF, RNF). The correct figure is 348. The same draft also described the label
inconsistency only as "18 RNF rows with Machine failure = 0" and missed 9 failures that have no
mode flag at all.

**Root cause.** The AI derived 357 as 10,000 minus the 9,643 rows whose six binary columns sum to 0.
That sum included `Machine failure` itself, so it counted rows with a mode flag or a failure,
not rows with a mode flag. The number was written in the report text before being computed on
the real CSV.

**Impact.** A wrong figure in the dataset description, and an incomplete picture of the label
inconsistencies (an incorrect claim in the report, graded as an unverified AI output).

**Fix.** Every figure is now produced by the audit code with explicit boolean masks:
`any_mode = df[MODES].sum(axis=1) > 0` and `fail = df["Machine failure"] == 1`.
Corrected values: 348 rows with a mode flag, 339 failures, 18 rows with a flag but no failure
(all RNF), 9 failures without any mode flag.

**Verification.** The audit script was re-run on `ai4i2020.csv`; the printed counts
(348 / 339 / 18 / 9) replaced the draft values in the report.


## A-M2 – Yves 
# AI Audit — M2: Baseline & AutoML v0.1

**Project:** Predictive Maintenance on AI4I 2020  
**Module owner:** Yves Arthur Dougueli  
**AI assistant:** ChatGPT  
**Audit review date:** 2026-12-11  
**Scope:** Individual contribution to the group AI audit.

## M2-A01 — Confusion between Average Precision and PR-AUC

**Severity:** Medium — metric definition and model selection.

**AI flaw:** The retained development audit records earlier AI guidance referring to PR-AUC while using `average_precision_score`. Average Precision (AP) and trapezoidal area under the precision-recall curve are not generally identical.

**Root cause:** Ambiguous terminology for precision-recall metrics.

**Impact:** Inconsistent metric definitions could make comparisons between group modules misleading and obscure the actual optimization objective.

**Correction implemented:** Explicitly use Average Precision as the primary metric, with `scoring="average_precision"` in cross-validation and grid search, and `average_precision_score(y_test, probabilities)` in final evaluation.

**Verification evidence:** Inspection of the supplied `M2_Baseline_AutoML_Yves.ipynb` confirms these calls and the final output explicitly labels Average Precision. Recorded test AP: Logistic Regression 0.3798; Decision Tree 0.5004. The retained development audit (`M2_documentation_v06.zip`, `ai_governance/AI_AUDIT.md`) documents the earlier terminology issue; the original AI message was not independently recovered in this review.

**Status:** Correction verified by notebook inspection; student confirmation of the original interaction and group-wide metric consistency pending.

## M2-A02 — Optimistic interpretation of out-of-fold development scores

**Severity:** High — statistical validity.

**AI flaw:** The AI-assisted workflow uses grid search to select hyperparameters on the training set, then generates out-of-fold predictions on that same training set to select and assess thresholds. These development estimates are not independent estimates of generalization performance.

**Root cause:** Hyperparameter selection and threshold selection reuse development labels. Cross-validation alone does not remove selection bias.

**Impact:** Reporting the selected out-of-fold scores as unbiased performance could overstate the model's ability to generalize.

**Correction implemented:** Distinguish development scores from held-out test results. Report unmet development targets explicitly, freeze the selected configuration and threshold before test evaluation, and do not tune again on the test results. Nested cross-validation or a separate development validation set would be a stronger future protocol; neither is claimed to have been implemented.

**Verification evidence:** Notebook inspection confirms `GridSearchCV.fit(X_train, y_train)` followed by `cross_val_predict(..., X_train, y_train, ...)`. The recorded Decision Tree development results are AP 0.5718, Recall 0.8376 and Precision 0.3894, with status `Targets not achieved`. The final test output reports AP 0.5004, Recall 0.8529 and Precision 0.4173 at the frozen threshold 0.8528 (rounded). The precision target of 0.50 was not achieved. The notebook separates development and test calculations; historical test access cannot be independently established from static inspection.

**Status:** Reporting correction documented and supported by notebook outputs; residual selection bias remains in development estimates. Student review pending.

## M2-A03 — Manual shared-split confirmation is not an identity check

**Severity:** High — reproducibility and fair comparison.

**AI flaw:** The AI-assisted notebook uses `SHARED_SPLIT_CONFIRMED = True` followed by an assertion of that same flag. This does not verify that all group members use identical training and test observations.

**Root cause:** A manual declaration was substituted for an automated cross-module identity check.

**Impact:** Different splits could make comparisons across modules invalid, even if all students use the same split ratio and random seed.

**Required correction:** Compare stable observation identifiers for both partitions with the M1 owner, using the same canonical dataset and identifier convention. For example, compute SHA-256 fingerprints of sorted original UIDs for the train and test partitions, then assert equality with the group's reference fingerprints. UIDs must remain excluded from model features. A mismatch must stop evaluation in future runs.

**Verification evidence:** Static inspection of the final evaluation cell confirms the hard-coded flag. No matching group fingerprints were supplied for this audit. The proposed identity check has not been executed or verified across modules.

**Status:** Open — do not count as a verified correction until the group confirms identical partitions. Do not retune the already evaluated model on the existing test set.

## Review and group integration

- This audit is based on the retained development audit and the supplied notebook's code and saved outputs, not a fresh execution.
- M2-A01 and M2-A02 have notebook-supported corrections or reporting safeguards; M2-A03 remains open.
- The module owner must personally review the findings, confirm the original AI interactions and verify the corrections before claiming student-verified audit credit.
- Merge these entries into the existing group `ai_governance/AI_AUDIT.md` without deleting other members' contributions. The group must document at least four substantive caught AI flaws, with at least one per student, under the governance policy.
- No fabricated AI quotations, student sign-offs or experimental results are claimed.

## A-M3-1 – Thomas Rasolofondraibe – Root detection tied to the notebook name

**Flaw.** The AI-written root finder looked for the original M3 filename. Reusing it unchanged for the renamed
standalone notebook made it fail, even with the CSV in the right folder.

**Root cause.** The root finder used the notebook filename as a project marker. That filename changed when M3
was packaged as a standalone notebook.

**Impact.** The notebook could stop before loading the data, so the results could not be reproduced in that layout.

**Fix.** Update `NOTEBOOK_NAME` for the standalone copy and use the original name again when integrating it
into `notebooks/`.

**Verification.** Codex reproduced the old failure in a temporary standalone folder. It checked the corrected
standalone layout and the integrated version from both the project root and `notebooks/`.


### M3 – Methodological risks checked

The available M3 versions and development history did not show any of the three issues below as past errors.

- **Accuracy on imbalanced data.** A model can score well on accuracy while missing failures. M3 ranks
  models by Average Precision and reports recall and precision to show how well they detect failures.
  Accuracy is a secondary metric.
- **Inconsistent validation folds.** Different folds can make model scores less comparable. M3 reuses
  the same stratified `cv_folds` for its models. The exact historical M2 fold assignments are still
  unverified, so its saved results are used as a reference.
- **Threshold selection on the holdout.** Tuning on the holdout would bias the final assessment. M3
  selects thresholds from out-of-fold predictions on the development set and keeps
  `RUN_FINAL_TEST = False`. The development scores can still be optimistic because the same data
  helped select the model and threshold.
