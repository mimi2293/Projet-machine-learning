# CONTRIBUTIONS – Ownership matrix

| Module | Owner | Scope | Files |
|---|---|---|---|
| M1 – Data audit & EDA | Elie Dutheil de la Rochère | Data quality, target imbalance, failure-mode leakage analysis, feature set | `Code_step2` (to rename `notebooks/M1_Data_Audit_Elie.py`) |
| M2 – Baseline & AutoML v0.1 | Yves Arthur Dougueli | Split and CV protocol, Dummy / Logistic Regression / Decision Tree, tuning, threshold, first holdout evaluation | `notebooks/M2_Baseline_AutoML_Yves.ipynb` |
| M3 – Advanced models & ensembles (AutoML v0.2) | Thomas Rasolofondraibe | Random Forest, Gradient Boosting, physical features, imbalance strategies, tuning, soft voting | `notebooks/M3_Advanced_Models_Thomas.ipynb` |
| M4 – Out-of-course model & explainability | Myriam Khouja | MLP (neural network), comparison with M2/M3, permutation importance, partial dependence, error analysis by failure mode, local explanations; shared `src/` modules and repository structure | `notebooks/M4_MLP_Explainability_Myriam.ipynb`, `src/` |

Each owner must have at least one entry in `PROMPT_LOG.md` and one in `AI_AUDIT.md`.
