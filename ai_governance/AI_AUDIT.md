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

## A-M1 – Elie – <!-- to complete -->

## A-M2 – Yves – <!-- to complete -->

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
