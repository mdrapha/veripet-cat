# Colab Workflow

Use these notebooks in order:

1. `00_bootstrap_and_drive_check.ipynb`
2. `01_data_and_splits_audit.ipynb`
3. `02_classification_workflow.ipynb`
4. `02b_classification_optuna_workflow.ipynb`
5. `03_verification_workflow.ipynb`
6. `04_verification_followup_full_sample.ipynb`

Practical split:

- `00`: bootstrap, repo access, Drive validation
- `01`: audit of manifests, sample and verification pairs
- `02`: cat breed classification baseline
- `02b`: Optuna search for cat breed classification hyperparameters
- `03`: low-sample verification sweep for triage
- `04`: larger-sample follow-up of the best verification candidates

The previous fragmented notebook series was moved to `archive/` for reference.
