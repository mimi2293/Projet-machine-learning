# Predictive Maintenance on AI4I 2020 – ML Project (ESILV A4, 2026)

Group: Elie Dutheil de la Rochère, Yves Arthur Dougueli, Thomas Rasolofondraibe, Myriam Khouja

Binary classification of machine failures (`Machine failure`, 3.39 % positives) from six operating inputs of the
synthetic AI4I 2020 dataset (UCI id 601).

## Structure

```
data/ai4i2020.csv          dataset (UCI AI4I 2020, unmodified)
src/                       shared code used by the notebooks
  data.py                  loading, column harmonisation, schema checks
  features.py              physical features (row-wise, no fitting)
  evaluation.py            metrics and threshold rule shared by M2-M4
notebooks/                 one notebook per module (see ai_governance/CONTRIBUTIONS.md)
results/, models/          created when the notebooks run (tables, figures, fitted models); not versioned
report/Report_Group_XX.pdf final report
ai_governance/             CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
```

## How to reproduce

Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/<notebook>.ipynb
```

Notebooks can be run from the project root or from `notebooks/`: paths are resolved by looking for
`data/ai4i2020.csv` in the current folder and its parents. Every random component uses seed 42.

## Shared protocol

- Inputs: `Type`, air and process temperature, rotational speed, torque, tool wear. Identifiers and the five failure-mode
  flags (TWF, HDF, PWF, OSF, RNF) are never inputs (target leakage).
- Split: 80/20 stratified holdout, `random_state=42`; 5-fold stratified CV (`shuffle=True`, seed 42) on the 80 %.
- Preprocessing (scaling, encoding, resampling) is fitted inside pipelines, on training folds only.
- Primary metric: Average Precision; decision threshold chosen on out-of-fold scores with the rule in
  `src/evaluation.py` (recall ≥ 0.85 and precision ≥ 0.50, otherwise maximum F2).
- The holdout test set is evaluated once, for all models together.
