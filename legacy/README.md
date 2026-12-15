# Code of the original submission

These files are the drivers and notebooks of the original submission (fixed sampling, active learning, Optuna
tuning and plotting). They are kept for reference and are not used by the revised analyses. The exact submitted
state of the whole repository is the branch `submitted-v1`.

The modules import the shared code from the repository root; run them from the root with `PYTHONPATH=.`
(for example `PYTHONPATH=. python legacy/fixed.py`). They expect intermediate files (`*.pkl`) that the original
notebooks create and that are not included.
