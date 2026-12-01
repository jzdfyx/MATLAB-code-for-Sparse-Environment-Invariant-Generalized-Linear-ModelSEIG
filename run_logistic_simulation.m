addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% RUN_LOGISTIC_SIMULATION  Compare estimators on synthetic multi-environment logistic regression.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Entry script for the logistic regression comparison.
% Run this script after editing CFG, RUN and the method-specific parameters below.
% result_table stores summary statistics; details stores individual fit outputs.
root = fileparts(mfilename('fullpath'));
addpath(root,'-begin');

%% 1. Data and experiment settings: seed controls data; k_run controls repeated fits.
CFG = struct();
CFG.num_envs = 3;
CFG.n_per_env = 150;
CFG.p = 10000;
CFG.beta_inv = [3;4;5];
CFG.k_run = 10;
CFG.seed = 73;
CFG.test_seed = 100;
CFG.data_file = '';
CFG.save_output = true;


% 2. Method switches: true enables a method; false skips it.
% RUN = struct();
% RUN.COCO = true;
% RUN.EILLS = true;
% RUN.IRMV1 = true;
% RUN.ORACLE = true;
% RUN.EIGLM = true;
% RUN.FILM = true;
% RUN.POOLED = true;


RUN = struct();
RUN.COCO = false;
RUN.EILLS = false;
RUN.IRMV1 = false;
RUN.ORACLE = false;
RUN.EIGLM = true;
RUN.FILM = false;
RUN.POOLED = false;


%% 3. Method-specific parameters.
coco_pars = struct();
coco_pars.fit_intercept = false;
coco_pars.scale_step = true;
coco_pars.backtrack_factor = 0.5;
coco_pars.backtrack_max = 25;
coco_pars.armijo_sigma = 1e-5;
coco_pars.step_max = 1;
coco_pars.show = false;
coco_pars.lrs = 1;
coco_pars.max_iter = 10000;
coco_pars.l1_alpha = 0.06;
coco_pars.invariance_weight = 50;           % Invariance weight held fixed throughout optimization.
coco_pars.iter_check = 10;
coco_pars.print_check = 200;
coco_pars.tol = 1e-5;

eills_pars = struct();
eills_pars.fit_intercept = false;
eills_pars.show = false;
eills_pars.tol = 1e-5;
eills_pars.iter_check = 50;
eills_pars.gamma = 1e-05;
eills_pars.lr = 0.001;
eills_pars.max_iter = 40000;
eills_pars.batch_size = 32;
eills_pars.t0 = 0.5;
eills_pars.t1 = 0.05;
eills_pars.save_step = 100;

irmv1_pars = struct();
irmv1_pars.fit_intercept = false;
irmv1_pars.scale_step = true;
irmv1_pars.backtrack_factor = 0.5;
irmv1_pars.backtrack_max = 25;
irmv1_pars.armijo_sigma = 1e-5;
irmv1_pars.step_max = 1;
irmv1_pars.show = false;
irmv1_pars.lr = 1;
irmv1_pars.max_iter = 10000;
irmv1_pars.lmbd = 0.1;
irmv1_pars.l1_alpha = 0.01;
irmv1_pars.iter_check = 10;
irmv1_pars.print_check = 200;
irmv1_pars.tol = 1e-5;

eiglm_pars = struct();
eiglm_pars.show = false;
eiglm_pars.l1 = 5;
eiglm_pars.l2 = 0.0004;
eiglm_pars.mu = 1e-08;
eiglm_pars.a0_a = 1;
eiglm_pars.eta_a = 0.5;
eiglm_pars.ia = 20;
eiglm_pars.sa = 1e-8;
eiglm_pars.a0_b = 1;
eiglm_pars.eta_b = 0.5;
eiglm_pars.ib = 20;
eiglm_pars.sb = 1e-6;
eiglm_pars.K = 10000;
eiglm_pars.tol = 1e-4;
eiglm_pars.binary_tol = 1e-8; % Binary-gate tolerance used only by the stopping criterion.
eiglm_pars.iter_check = 10;
eiglm_pars.s = 4;
eiglm_pars.k0 = 50;
eiglm_pars.r = 2;
eiglm_pars.eps_mu = 1e-8;
eiglm_pars.nu = 1;

film_pars = struct();
film_pars.fit_intercept = false;
film_pars.show = false;
film_pars.lambda1 = 30;
film_pars.lambda2 = 0.001;
film_pars.alpha_a = 1;
film_pars.alpha_b = 0.5;
film_pars.eta = 0.5;
film_pars.sigma = 1e-6;
film_pars.K = 10000;
film_pars.tol = 1e-4;
film_pars.iter_check = 10;
film_pars.s = 4;

oracle_pars = struct('show',false,'max_iter',10000); % Enable or disable Oracle progress messages.

pooled_pars = struct();
pooled_pars.fit_intercept = false;
pooled_pars.show = false;
pooled_pars.l1_alpha = 0.17685569433;
pooled_pars.max_iter = 10000;


%% 4. Run the experiment and save results.
options = struct('cfg',CFG,'run',RUN,'coco',coco_pars, ...
    'eills',eills_pars,'irmv1',irmv1_pars,'eiglm',eiglm_pars, ...
    'film',film_pars,'pooled',pooled_pars,'oracle',oracle_pars);
[result_table,details] = run_all_methods('logistic',options);

