# SEIG: MATLAB Code

MATLAB code for **Sparse Environment-Invariant Generalized Linear Model: From Statistics to Optimization**.

## Contents

- `seig/`: SEIG optimization solver and linear/logistic loss functions.
- `baselines/`: comparison methods, data generation and shared utilities, including CoCo, EILLS, IRMv1, FILM, pooled regression and Oracle.
- `data/yeast/`: yeast gene knockout data and associated data records.
- `run_all_methods.m`: shared driver for synthetic experiments.

## Experiment Scripts

| Script | Purpose |
| --- | --- |
| `run_linear_simulation.m` | Synthetic linear regression experiments |
| `run_logistic_simulation.m` | Synthetic logistic regression experiments |
| `run_linear_sensitivity.m` | SEIG parameter sensitivity for linear regression |
| `run_logistic_sensitivity.m` | SEIG parameter sensitivity for logistic regression |
| `run_logistic_sensitivity_pooled_init.m` | Logistic sensitivity with pooled initialization |
| `run_yeast_cross_validation.m` | Five-fold cross-validation on yeast gene knockout data |

## Plotting Scripts

- `plot_simulation_results.m`: coefficient estimation error, running time and classification accuracy.
- `plot_support_recovery.m`: support recovery precision.
- `plot_sensitivity_results.m`: parameter sensitivity plots.

## Running the Code

Open this folder in MATLAB and run an experiment script. Edit `CFG`, `RUN` and the method-specific parameter structures in the script to configure the experiment. Entry scripts add the required subfolders to the MATLAB path. Results are saved under `output/`; plotting scripts read the saved results.

For the SEIG solver, `l1` is the invariance weight, `l2` is the hidden-coordinate penalty weight, `mu` is the sharp-peak penalty weight, and `s` is the sparsity budget.
