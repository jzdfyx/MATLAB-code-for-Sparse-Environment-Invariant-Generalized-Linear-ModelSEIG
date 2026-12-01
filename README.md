# SEIG: MATLAB companion code

Sparse Environment-Invariant Generalized Linear Model: From Statistics to Optimization

## Scope
This package contains the MATLAB code for synthetic linear regression, synthetic logistic regression, hyperparameter sensitivity, support recovery, and yeast gene knockout experiments. Education, Amazon, temporary drafts, and old experiment outputs are excluded because they are not reported in the current manuscript.

## Getting started
Open this folder in MATLAB and run an entry script:

- `run_linear_simulation.m`: synthetic linear regression and comparison methods.
- `run_logistic_simulation.m`: synthetic logistic regression and comparison methods.
- `run_linear_sensitivity.m`, `run_logistic_sensitivity.m`: one-factor sensitivity experiments.
- `run_logistic_sensitivity_pooled_init.m`: optional pooled-initialization sensitivity experiment.
- `run_yeast_cross_validation.m`: five-fold yeast experiment.
- `plot_simulation_results.m`, `plot_support_recovery.m`, `plot_sensitivity_results.m`: plot saved results after running experiments.

The local environment has MATLAB R2025b. This is not a claim of compatibility testing on older releases. Keep the package directories `seig` and `baselines` under this root; entry scripts add the root and both subfolders to the path. No Python installation is needed for these MATLAB scripts.

## Parameters and manuscript notation
Edit CFG, RUN and the method-specific parameter structures in each entry script.
For the SEIG solver, `pars.l1` means the invariance weight lambda (NOT an L1 norm penalty), `pars.l2` means the hidden-coordinate penalty eta, `pars.mu` is the sharp-peak penalty weight, and `pars.s` is the sparsity budget. These historical field names are retained for compatibility. Comparison methods use their own penalty definitions.
The numerical update order, step sizes, stopping rules, objective calculations and seeds were retained from the local source files.

## Reproducing the experimental settings
The scripts contain the latest local working configurations, not a frozen archive of every table entry. For simulation comparisons, vary CFG.n_per_env over [50,150,300,500] with CFG.p=500; vary CFG.p over [50,200,500,1000,10000] with CFG.n_per_env=150. Check the manuscript for method-specific settings before comparing numerical results.
The yeast entry defaults to YMR103C. Set CFG.target_genes={'YMR103C','YMR321C','YCL042W','YLL020C'} for all four targets. It retains five-fold splitting, training-only standardization and a shared unpenalized intercept.

## Data and outputs
The included data/yeast/yeast_local_raw.mat contains the existing local WT/KO data used by the yeast script; its existing provenance and verification JSON files are included. The original study is Kemmeren et al. (2014), Cell 157(3), 740–752. Check the original data terms before redistributing this package publicly.
New results are written under output/ inside this folder. CSV files are readable tables; MAT files retain numerical arrays and configurations. Plot scripts require the experiment CSV files first. Files with the same experimental name can be overwritten by another run.

## Interpretation of outputs
Historical result labels use EIGLM for the proposed SEIG method; this package preserves those labels so plotting and table fields remain compatible.
The synthetic driver reports the best coefficient-error run as well as the run selected by its stored objective score. A choice using the known true coefficient is a simulation diagnostic, not a deployable model-selection rule. In the current solver Out.obj is H + 0.01*phi, whereas the iteration objective uses the current mu. This inherited distinction is preserved and should be considered when interpreting minimum-loss selection.
A failed Armijo search in the inherited solver accepts the final trial point; this package does not change that behavior or certify descent after failed searches.

## Organization and comments
The ordinary folders seig and baselines replace the original package folders. Entry scripts add both folders to the MATLAB path, and calls use ordinary function names. File headers explain purpose; mathematical and parameter comments are retained, while obsolete migration notes were removed. Some internal explanatory comments remain in Chinese. Original local files are unchanged. source_manifest.json records source paths and checksums for provenance; it can be omitted from a public release if local paths should not be exposed.
