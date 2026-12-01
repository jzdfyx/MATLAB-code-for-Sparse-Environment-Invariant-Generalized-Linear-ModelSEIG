function [result_table,details] = run_all_methods(task,options)
addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% RUN_ALL_METHODS  Shared synthetic experiment driver; edit settings in the run_* entry scripts.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Shared simulation driver. Configure experiments using these entry scripts:
% Linear regression: run_linear_simulation.m
% Logistic regression: run_logistic_simulation.m
% Call run_all_methods(task,options) to override settings programmatically.
if nargin<1; task = 'linear'; end
if nargin<2; options = struct(); end
root = fileparts(mfilename('fullpath'));
addpath(root,'-begin');

%% 1. Experiment settings: seed controls training data; k_run controls repeated fits.
CFG = struct('num_envs',3,'n_per_env',50,'p',500,'beta_inv',[3;4;5], ...
    'k_run',5,'seed',73,'test_seed',100, ...
    'data_file','','save_output',true);

%% 2. Method switches: true enables a method; false skips it.
RUN = struct('COCO',false,'EILLS',false,'IRMV1',false,'ORACLE',false, ...
    'EIGLM',true,'FILM',false,'POOLED',false);

coco_pars = struct('lrs',1e-2,'max_iter',50000,'l1_alpha',0.1, ...
    'invariance_weight',1, ...
    'iter_check',10,'tol',5e-4,'show',false,'print_check',200, ...
    'backtrack_factor',0.5,'backtrack_max',40,'step_max',1);
eills_pars = struct('gamma',5,'lr',1e-2,'max_iter',50000,'batch_size',32, ...
    't0',0.5,'t1',0.05,'save_step',200,'show',false,'tol',5e-4,'iter_check',50);
irmv1_pars = struct('lr',1e-2,'max_iter',50000,'lmbd',1,'l1_alpha',1, ...
    'iter_check',10,'tol',5e-4,'show',false,'print_check',200, ...
    'backtrack_factor',0.5,'backtrack_max',40,'step_max',1);
eiglm_pars = struct('l1',1,'l2',0.1,'mu',1e-3, ...
    'a0_a',1,'eta_a',0.5,'ia',20,'sa',1e-8, ...
    'a0_b',10,'eta_b',0.5,'ib',20,'sb',1e-6, ...
    'K',10000,'tol',1e-4,'binary_tol',1e-12,'iter_check',10,'s',4, ...
    'k0',10,'r',1.5,'eps_mu',1e-8,'nu',1,'show',false);
film_pars = struct('lambda1',5,'lambda2',0.1,'alpha_a',1,'alpha_b',1, ...
    'eta',0.5,'sigma',1e-6,'K',10000,'tol',1e-5,'iter_check',5,'s',4,'show',false);
pooled_pars = struct('l1_alpha',[],'show',false);  % [] selects the penalty by five-fold CV; a scalar fixes its value.

switch task
    case 'linear'
        func = @least_squares;
    case 'logistic'
        CFG.n_per_env = 300;
        CFG.k_run = 10;
        coco_pars.lrs = 5e-2; coco_pars.max_iter = 40000; coco_pars.l1_alpha = 10;
        % EILLS uses a fixed budget of 40000 iterations.
        eills_pars.gamma = 100; eills_pars.lr = 5e-2;
        eills_pars.max_iter = 40000; eills_pars.save_step = 100;
        irmv1_pars.lr = 1e-3; irmv1_pars.max_iter = 40000;
        irmv1_pars.lmbd = 0.5; irmv1_pars.l1_alpha = 0.1;
        eiglm_pars.l2 = 5; eiglm_pars.tol = 5e-4; eiglm_pars.k0 = 50; eiglm_pars.r = 2;
        film_pars.lambda1 = 10; film_pars.K = 10000;
        % FILM uses tol=1e-4 and iter_check=10.
        film_pars.tol = 1e-4; film_pars.iter_check = 10;
        func = @logistic_regression;
    otherwise
        error('task 必须为 ''linear'' 或 ''logistic''。');
end

% Optional overrides; otherwise edit the configuration above.
if isfield(options,'cfg'); CFG = merge_fields(CFG,options.cfg); end
if isfield(options,'run'); RUN = merge_fields(RUN,options.run); end
if isfield(options,'coco'); coco_pars = merge_fields(coco_pars,options.coco); end
if isfield(options,'eills'); eills_pars = merge_fields(eills_pars,options.eills); end
if isfield(options,'irmv1'); irmv1_pars = merge_fields(irmv1_pars,options.irmv1); end
if isfield(options,'eiglm'); eiglm_pars = merge_fields(eiglm_pars,options.eiglm); end
if isfield(options,'film'); film_pars = merge_fields(film_pars,options.film); end
if isfield(options,'pooled'); pooled_pars = merge_fields(pooled_pars,options.pooled); end
oracle_pars = struct('show',false);
if isfield(options,'oracle'); oracle_pars = merge_fields(oracle_pars,options.oracle); end
parameters = struct('CoCo',coco_pars,'EILLS',eills_pars,'IRMv1',irmv1_pars, ...
    'EIGLM',eiglm_pars,'FILM',film_pars,'Pooled',pooled_pars,'Oracle',oracle_pars);

%% 4. Use the same training data for all methods.
if isempty(CFG.data_file)
    [envs,beta_true,true_support,Xtest,ytest] = generate_data(CFG,task);
else
    shared = load(CFG.data_file);
    envs = shared.envs; beta_true = shared.beta_true(:); true_support = shared.true_support(:)';
    Xtest = shared.Xtest; ytest = shared.ytest(:);
    CFG.num_envs = numel(envs.X); CFG.n_per_env = size(envs.X{1},1); CFG.p = size(envs.X{1},2);
end
Xtrain = vertcat(envs.X{:}); ytrain = vertcat(envs.y{:});
fprintf('\n===== %s: all selected methods =====\n',task);
fprintf('envs=%d, n_per_env=%d, p=%d, seed=%d, k_run=%d\n', ...
    CFG.num_envs,CFG.n_per_env,CFG.p,CFG.seed,CFG.k_run);

names = {'CoCo','EILLS','IRMv1','Oracle','EIGLM','FILM','Pooled'};
flags = [RUN.COCO,RUN.EILLS,RUN.IRMV1,RUN.ORACLE,RUN.EIGLM,RUN.FILM,RUN.POOLED];
rows = {}; details = struct();
for method_index = find(flags)
    name = names{method_index};
    if strcmp(name,'Oracle') || strcmp(name,'Pooled')
        run_count = 1;  % Fit deterministic baselines once.
    else
        run_count = CFG.k_run;
    end
    outputs = cell(run_count,1);
    for k = 1:run_count
        rng(CFG.seed+k-1,'twister');
        initial = 1+0.2*randn(CFG.p,1);
        switch name
            case 'CoCo'
                out = coco_irm(envs,task,coco_pars,initial,'CoCo');
            case 'EILLS'
                if k==1
                    % Initialize the first gate logits at -2 and use the common coefficient initialization.
                    out = eills(envs,task,eills_pars,-2,-2*ones(CFG.p,1),initial);
                else
                    % For subsequent runs, perturb gate logits around offset=-2.
                    out = eills(envs,task,eills_pars,-2,[],initial);
                end
            case 'IRMv1'
                out = coco_irm(envs,task,irmv1_pars,initial,'IRMv1');
            case 'Oracle'
                out = oracle(envs,task,true_support,initial(true_support),oracle_pars);
            case 'EIGLM'
                pars = eiglm_pars;
                if strcmp(task,'linear')
                    pars.a0 = 0.5*ones(CFG.p,1);
                else
                    pars.a0 = ones(CFG.p,1);
                end
                pars.b0 = initial;
                out = eiglm_optimize(envs,func,pars);
                out.final_loss = out.obj;
            case 'FILM'
                if strcmp(task,'linear')
                    a = 0.5*ones(CFG.p,1);
                else
                    a = ones(CFG.p,1);
                end
                out = film(envs,film_pars,a,initial,func);
            case 'Pooled'
                out = pooled(envs,task,pooled_pars,initial);
        end
        out.beta = double(out.beta(:));
        out.err = norm(out.beta-beta_true);  % Absolute coefficient L2 error, without normalization.
        outputs{k} = out;
        if parameters.(name).show; fprintf('%-7s %2d/%2d  iter=%-6d time=%9.5f s  beta_L2=%9.3e\n', ...
            name,k,run_count,out.iter,out.time,out.err); end;
    end
    details.(name) = outputs;
    errors = cellfun(@(x)x.err,outputs); losses = cellfun(@(x)x.final_loss,outputs);
    times = cellfun(@(x)x.time,outputs);
    [minimum,ibest] = min(errors); [~,iloss] = min(losses);
    best_beta = outputs{ibest}.beta; loss_beta = outputs{iloss}.beta;
    selected = find(best_beta~=0);
    row = struct('n_per_env',CFG.n_per_env,'p',CFG.p,'Method',string(name), ...
        'Beta_L2_Err_Min',minimum,'Beta_L2_Err_At_MinLoss',errors(iloss), ...
        'Avg_Time_s',mean(times),'Runs',run_count);
    if strcmp(name,'Pooled')
        if strcmp(task,'linear'); row.Method = "PooledLasso";
        else; row.Method = "Pooled Logistic Regression"; end
    end
    if strcmp(task,'logistic')
        row.Best_Beta_Train_Acc = mean((Xtrain*best_beta>=0)==ytrain);
        row.Best_Beta_Test_Acc = mean((Xtest*best_beta>=0)==ytest);
        row.MinLoss_Train_Acc = mean((Xtrain*loss_beta>=0)==ytrain);
        row.MinLoss_Test_Acc = mean((Xtest*loss_beta>=0)==ytest);
    end
    row.True_Support = string(mat2str(true_support));
    row.Selected_Index = string(mat2str(selected'));
    row.Selected_Beta = string(mat2str(round(best_beta(selected)',4)));
    if isfield(parameters,name); row.Hyper_Params = string(jsonencode(parameters.(name)));
    else; row.Hyper_Params = "No hyperparameters"; end
    rows{end+1} = row; %#ok<AGROW>
end
if isempty(rows); result_table = table(); return; end
result_table = struct2table(vertcat(rows{:}));
result_table = renamevars(result_table,'Avg_Time_s','Avg_Time(s)');
disp(result_table);

%% 6. Save results, effective settings and generated data.
if CFG.save_output
    directory = fullfile(root,'output',['simulation_',task]);
    if ~exist(directory,'dir'); mkdir(directory); end
    stem = sprintf('all_methods_%s_n%d_p%d',task,CFG.num_envs*CFG.n_per_env,CFG.p);
    writetable(result_table,fullfile(directory,[stem,'.csv']),'Encoding','UTF-8');
    save(fullfile(directory,[stem,'.mat']),'result_table','details','CFG','parameters', ...
        'envs','beta_true','true_support','Xtest','ytest');
    fprintf('Saved to: %s\n',fullfile(directory,[stem,'.csv']));
end
end

function out = merge_fields(out,in)
names = fieldnames(in);
for k = 1:numel(names); out.(names{k}) = in.(names{k}); end
end
