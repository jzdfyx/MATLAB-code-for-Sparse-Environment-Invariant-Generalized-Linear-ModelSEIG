addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% RUN_LOGISTIC_SENSITIVITY_POOLED_INIT  Logistic sensitivity analysis using pooled initialization.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% SEIG logistic sensitivity analysis with pooled L1 initialization.
% Vary l1, l2 and s separately, fixing the other two at BASE values.
% Use the SEIG solver, save results and generate the three-panel figure.
root = fileparts(mfilename('fullpath'));
addpath(root,'-begin');

%% 1. Data, repeated fits and plotting options.
CFG = struct();
CFG.num_envs = 3;
CFG.n_per_env = 150;
CFG.p = 500;
CFG.beta_inv = [3;4;5];
CFG.k_run = 1;
CFG.seed = 73;
CFG.test_seed = 100;
CFG.data_file = '';
CFG.save_output = true;
CFG.plot_after_search = true;
CFG.figure_visible = 'on';
CFG.initialization = 'pooled_l1';
CFG.support_selection = 'min_error';
CFG.l1_init_C = 5;

%% 2. Fixed baseline parameter values.
BASE = struct();
BASE.show = false;
BASE.l1 = 5;
BASE.l2 = 0.01;
BASE.mu = 0.001;
BASE.a0_a = 1;
BASE.eta_a = 0.5;
BASE.ia = 20;
BASE.sa = 1e-08;
BASE.a0_b = 1;
BASE.eta_b = 0.5;
BASE.ib = 25;
BASE.sb = 1e-05;
BASE.K = 10000;
BASE.tol = 1e-06;
BASE.binary_tol = 1e-12; % Binary-gate tolerance used only by the stopping criterion.
BASE.iter_check = 10;
BASE.s = 4;
BASE.k0 = 10;
BASE.r = 1.5;
BASE.eps_mu = 1e-08;
BASE.nu = 0.5;

%% 3. One-factor sensitivity grids.
GRID = struct();
GRID.l1 = [0 0.001 0.01 0.1 0.5 1 2 5 10 20 30 40 50 70 100];
GRID.l2 = [0 1e-05 0.0001 0.001 0.01 0.1 0.5 1 5 10];
GRID.s = [2 3 4 6 8 10 12 20 50 100];

%% 4. Run sensitivity analysis, save results and plot.
[result_table,search_details,files] = hyperparameter_search(root,'logistic',CFG,BASE,GRID);
