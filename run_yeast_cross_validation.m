addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% RUN_YEAST_CROSS_VALIDATION  Five-fold grouped cross-validation on yeast WT and KO environments.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Yeast regression with WT/KO environments, grouped five-fold CV and pooled initialization.
root = fileparts(mfilename('fullpath')); addpath(root,'-begin');
CFG = struct();
CFG.target_genes = {'YMR103C'}; % Use {'YMR103C','YMR321C','YCL042W','YLL020C'} for all four targets.
CFG.fit_intercept = true; % All methods use a shared intercept excluded from sparsity penalties.
CFG.protocol = 'paper_two_env'; % 'python_original' selects the legacy pooled-environment/strong-intervention holdout protocol.
CFG.n_splits = 5;
CFG.fold_ids = 1:5;            % Use 1 for a trial run; use 1:5 for the full experiment.
CFG.k_run = 1;                 % One fit per fold with pooled initialization.
CFG.seed = 73;
CFG.save_output = true;
CFG.data_file = fullfile(root,'data','yeast','yeast_local_raw.mat');
CFG.output_dir = fullfile(root,'output','yeast_intercept');
% Method switches.
RUN = struct();
RUN.COCO = true;
RUN.EILLS = true;
RUN.IRMV1 = true;
RUN.EIGLM = true;
RUN.FILM = true;
RUN.POOLED = true;


% RUN = struct();
% RUN.COCO = true;
% RUN.EILLS = false;
% RUN.IRMV1 = false;
% RUN.EIGLM = false;
% RUN.FILM = false;
% RUN.POOLED = false;

% Pooled-initialization experiment settings; no tuning on test data.

%% CoCo
CoCo_pars = struct();
CoCo_pars.lrs = 1;
CoCo_pars.step_max = 1;
CoCo_pars.backtrack_factor = 0.5;
CoCo_pars.backtrack_max = 25;
CoCo_pars.armijo_sigma = 1e-5;
CoCo_pars.show = false;
CoCo_pars.max_iter = 20000;
CoCo_pars.l1_alpha = 0.07;
CoCo_pars.tol = 1e-5;
CoCo_pars.iter_check = 10;
CoCo_pars.print_check = 200;
CoCo_pars.invariance_weight = 5;

%% EILLS
EILLS_pars = struct();
EILLS_pars.show = false;
EILLS_pars.tol = 5e-4;
EILLS_pars.iter_check = 50;
EILLS_pars.gamma = 5;
EILLS_pars.lr = 0.001;
EILLS_pars.max_iter = 20000;
EILLS_pars.batch_size = 32;
EILLS_pars.t0 = 0.5;
EILLS_pars.t1 = 0.05;
EILLS_pars.save_step = 100;

%% IRMv1
IRMv1_pars = struct();
IRMv1_pars.lr = 1;
IRMv1_pars.step_max = 1;
IRMv1_pars.backtrack_factor = 0.5;
IRMv1_pars.backtrack_max = 25;
IRMv1_pars.armijo_sigma = 1e-5;
IRMv1_pars.show = false;
IRMv1_pars.max_iter = 20000;
IRMv1_pars.lmbd = 5;
IRMv1_pars.l1_alpha = 0.08;
IRMv1_pars.tol = 1e-5;
IRMv1_pars.iter_check = 10;
IRMv1_pars.print_check = 200;

%% EIGLM
EIGLM_pars = struct();
EIGLM_pars.show = false;
EIGLM_pars.l1 = 1;
EIGLM_pars.l2 = 0.1;
EIGLM_pars.mu = 0.001;
EIGLM_pars.a0_a = 1;
EIGLM_pars.eta_a = 0.5;
EIGLM_pars.a0_b = 1;
EIGLM_pars.eta_b = 0.5;
EIGLM_pars.sa = 1e-07;
EIGLM_pars.sb = 1e-05;
EIGLM_pars.K = 10000;
EIGLM_pars.tol = 1e-4;
EIGLM_pars.binary_tol = 1e-8; % Binary-gate tolerance used only by the stopping criterion.
EIGLM_pars.s = 10;
EIGLM_pars.k0 = 10;
EIGLM_pars.r = 1.5;
EIGLM_pars.eps_mu = 1e-08;
EIGLM_pars.nu = 0.5;

%% FILM
FILM_pars = struct();
FILM_pars.show = false;
FILM_pars.lambda1 = 1;
FILM_pars.lambda2 = 0.1;
FILM_pars.alpha_a = 1;
FILM_pars.alpha_b = 1;
FILM_pars.eta = 0.5;
FILM_pars.sigma = 1e-06;
FILM_pars.K = 10000;
FILM_pars.s = 10;
FILM_pars.tol = 1e-4;
FILM_pars.iter_check = 10;

%% PooledLasso
PooledLasso_pars = struct();
PooledLasso_pars.show = false;
PooledLasso_pars.l1_alpha = 0.05;

%% Pooled initialization.
init_pooled_pars = struct();
init_pooled_pars.l1_alpha = 0.05;
init_pooled_pars.fit_intercept = CFG.fit_intercept;

%% Collect method-specific parameters.
parameters = struct();
parameters.CoCo = CoCo_pars;
parameters.EILLS = EILLS_pars;
parameters.IRMv1 = IRMv1_pars;
parameters.EIGLM = EIGLM_pars;
parameters.FILM = FILM_pars;
parameters.PooledLasso = PooledLasso_pars;
for method_name = fieldnames(parameters)'
    parameters.(method_name{1}).fit_intercept = CFG.fit_intercept;
end

D = load(CFG.data_file);
assert(ismember(CFG.protocol,{'paper_two_env','python_original'}),'未知protocol。');
assert(all(CFG.fold_ids>=1 & CFG.fold_ids<=CFG.n_splits),'fold_ids 超出折数。');
names = {'CoCo','EILLS','IRMv1','EIGLM','FILM','PooledLasso'};
flags = [RUN.COCO,RUN.EILLS,RUN.IRMV1,RUN.EIGLM,RUN.FILM,RUN.POOLED];
for target_index = 1:numel(CFG.target_genes)
    target = string(CFG.target_genes{target_index});
    rows = {}; run_rows = {}; details = struct(); preprocessing = cell(1,CFG.n_splits);
    support_records = struct();
    for fold = CFG.fold_ids
        [train,test,feature_names,prep] = make_yeast_fold(D,CFG,target,fold);
        preprocessing{fold} = prep; p = numel(feature_names);
        fprintf('\nTarget=%s fold=%d/%d protocol=%s p=%d train_env_n=%s test_n=%d\n', ...
            char(target),fold,CFG.n_splits,CFG.protocol,p,mat2str(cellfun(@numel,train.y)),numel(test.y{1}));
        % Compute the shared deterministic pooled initialization once, without forming a p-by-p Gram matrix.
        init = pooled(train,'linear',init_pooled_pars);
        pooled_beta = init.beta;
        for method_index = find(flags)
            name = names{method_index}; pars = parameters.(name);
            pars.intercept0 = init.intercept;
            if isfield(pars,'s'); pars.s = min(pars.s,p); end
            if strcmp(name,'PooledLasso'); count = 1; else; count = CFG.k_run; end
            outputs = cell(count,1); losses = inf(count,1);
            for k = 1:count
                rng(CFG.seed+k-1,'twister');
                switch name
                    case {'CoCo','IRMv1'}
                        out = coco_irm(train,'linear',pars,pooled_beta,name);
                    case 'EILLS'
                        logits = -8*ones(p,1); logits(pooled_beta~=0) = 8;
                        out = eills(train,'linear',pars,-2,logits,pooled_beta);
                    case 'EIGLM'
                        pars.a0 = double(pooled_beta~=0); pars.b0 = pooled_beta;
                        out = eiglm_optimize(train,@least_squares,pars);
                    case 'FILM'
                        out = film(train,pars,double(pooled_beta~=0),pooled_beta,@least_squares);
                    case 'PooledLasso'
                        if pars.l1_alpha==init_pooled_pars.l1_alpha; out = init;
                        else; out = pooled(train,'linear',pars); end
                end
                outputs{k} = out; losses(k) = out.final_loss;
                stop_reason = "not_reported";
                if isfield(out,'status'); stop_reason = string(out.status); end
                run_rows{end+1} = struct('Target_Y',target,'Method',string(name),'Fold',fold, ...
                    'Run',k,'Seed',CFG.seed+k-1,'Solver_Time_s',out.time, ...
                    'Train_Objective',out.final_loss,'Iterations',out.iter,'Stop_Reason',stop_reason); %#ok<AGROW>
                if pars.show; fprintf('%-12s run=%d/%d iter=%d solver_time=%.3fs\n',name,k,count,out.iter,out.time); end;
            end
            losses(~isfinite(losses)) = inf; [loss,best] = min(losses);
            if ~isfinite(loss); error('%s 所有运行的目标值均非有限。',name); end
            beta = double(outputs{best}.beta(:)); intercept = double(outputs{best}.intercept);
            train_mse = score_yeast(train,beta,intercept); test_mse = score_yeast(test,beta,intercept);
            selected = find(beta~=0);
            times = cellfun(@(o)o.time,outputs);
            if strcmp(name,'PooledLasso'); init_time = 0; else; init_time = init.time; end
            pred = test.X{1}*beta+intercept;
            ordinary = prep.test_kind=="ordinary"; partner = prep.test_kind=="partner"; direct = prep.test_kind=="target";
            rows{end+1} = struct('Target_Y',target,'Method',string(name),'Protocol',string(CFG.protocol), ...
                'Fold',fold,'P',p,'Train_N',prep.train_n,'Test_N',numel(pred),'Train_Envs',numel(train.X), ...
                'Runs',count,'Selected_Run',best,'Avg_Time_s',mean(times), ...
                'Pooled_Init_Time_s',init_time,'Avg_Total_Time_s',mean(times)+init_time, ...
                'Train_MSE',train_mse,'Test_MSE',test_mse,'Intercept',intercept, ...
                'Ordinary_KO_MSE',subset_mse(pred,test.y{1},ordinary), ...
                'Partner_KO_MSE',subset_mse(pred,test.y{1},partner), ...
                'Target_KO_MSE',subset_mse(pred,test.y{1},direct), ...
                'Selected_Feat_Num',numel(selected),'Selected_Features',strjoin(feature_names(selected),", "), ...
                'Selected_Betas',string(mat2str(beta(selected)',6))); %#ok<AGROW>
            record = struct('outputs',{outputs},'selected_run',best,'beta',beta, ...
                'intercept',intercept,'raw_scale_beta',beta./prep.scale(:), ...
                'raw_scale_offset',intercept-prep.center*(beta./prep.scale(:)), ...
                'test_predictions',pred,'test_responses',test.y{1},'selected_features',feature_names(selected));
            if ~isfield(details,name); details.(name) = cell(1,CFG.n_splits); end
            details.(name){fold} = record;
            if ~isfield(support_records,name); support_records.(name) = zeros(p,1); end
            support_records.(name)(selected) = support_records.(name)(selected)+1;
            if pars.show; fprintf('%s train_MSE=%.6g test_MSE=%.6g selected=%d\n',name,train_mse,test_mse,numel(selected)); end;
        end
        if CFG.save_output
            if ~isfolder(CFG.output_dir); mkdir(CFG.output_dir); end
            prefix = fullfile(CFG.output_dir,['yeast_intercept_poolinit_' CFG.protocol '_' char(target)]);
            fold_table = struct2table(vertcat(rows{:})); run_table = struct2table(vertcat(run_rows{:}));
            writetable(fold_table,[prefix '_folds.csv']); writetable(run_table,[prefix '_runs.csv']);
            save([prefix '.mat'],'fold_table','run_table','details','preprocessing', ...
                'CFG','RUN','parameters','init_pooled_pars','feature_names','-v7.3');
        end
    end
    fold_table = struct2table(vertcat(rows{:}));
    summary_rows = {}; frequency_rows = {};
    for method_index = find(flags)
        name = names{method_index}; t = fold_table(fold_table.Method==string(name),:);
        summary_rows{end+1} = struct('Target_Y',target,'Method',string(name),'Folds',height(t), ...
            'Train_MSE',mean(t.Train_MSE),'Test_MSE',mean(t.Test_MSE),'Std_Test_MSE',std(t.Test_MSE,1), ...
            'Avg_Selected_Feat_Num',mean(t.Selected_Feat_Num),'Mean_Intercept',mean(t.Intercept), ...
            'Avg_Time_s',mean(t.Avg_Time_s), ...
            'Avg_Total_Time_s',mean(t.Avg_Total_Time_s),'Hyper_Params',string(jsonencode(parameters.(name)))); %#ok<AGROW>
        counts = support_records.(name); selected = find(counts>0);
        for j = selected(:)'
            frequency_rows{end+1} = struct('Target_Y',target,'Method',string(name),'Gene',feature_names(j), ...
                'Selected_Folds',counts(j),'Selection_Frequency',counts(j)/numel(CFG.fold_ids)); %#ok<AGROW>
        end
    end
    result_table = struct2table(vertcat(summary_rows{:})); disp(result_table);
    if CFG.save_output
        writetable(result_table,[prefix '.csv']);
        if isempty(frequency_rows)
            frequency_table = table(strings(0,1),strings(0,1),strings(0,1), ...
                zeros(0,1),zeros(0,1),'VariableNames', ...
                {'Target_Y','Method','Gene','Selected_Folds','Selection_Frequency'});
        else
            frequency_table = struct2table(vertcat(frequency_rows{:}));
        end
        % Write an empty table if all coefficients are zero, replacing any previous selection frequencies.
        writetable(frequency_table,[prefix '_support_frequency.csv']);
        save([prefix '.mat'],'result_table','support_records','-append');
    end
end

function [train,test,feature_names,info] = make_yeast_fold(D,cfg,target,fold)
genes = string(D.gene_names(:)); labels = string(D.delete_gene(:));
target_id = find(genes==target); assert(isscalar(target_id),'目标基因不存在或不唯一。');
feature_ids = find(genes~=target); feature_names = genes(feature_ids)';
t = find(string(D.target_names(:))==target); partner = "";
if ~isempty(t); partner = string(D.partner_names{t}); end
if strcmp(cfg.protocol,'paper_two_env'); valid = labels~=target;
else; valid = labels~=target & labels~=partner; end
if cfg.n_splits==5 && ~isempty(t)
    if strcmp(cfg.protocol,'paper_two_env'); folds = double(D.folds_paper(:,t));
    else; folds = double(D.folds_python(:,t)); end
else
    % For other fold counts, group by knockout gene and assign larger groups to the smallest fold first.
    folds = zeros(numel(labels),1); ids = find(valid); [groups,~,group_id] = unique(labels(ids));
    sizes = accumarray(group_id,1); assert(numel(groups)>=cfg.n_splits,'分组数不足。');
    [~,order] = sort(sizes,'descend'); loads = zeros(cfg.n_splits,1);
    for j = order(:)'; [~,f] = min(loads); folds(ids(group_id==j)) = f; loads(f)=loads(f)+sizes(j); end
end
train_ko = find(valid & folds~=fold); test_ko = find(valid & folds==fold);
if strcmp(cfg.protocol,'python_original')
    test_ko = [test_ko;find(~valid)]; % The legacy protocol adds target and designated partner knockouts to every test fold.
end
assert(isempty(intersect(labels(train_ko),labels(test_ko))),'训练与测试存在相同敲除基因。');
assert(~any(labels(train_ko)==target),'禁止目标基因KO进入训练。');
raw_wt = double(D.WT(:,feature_ids)); raw_ko = double(D.KO(train_ko,feature_ids));
raw = [raw_wt;raw_ko]; center = mean(raw,1); scale = std(raw,1,1); scale(scale==0)=1;
xw = (raw_wt-center)./scale; xk = (raw_ko-center)./scale;
yw = double(D.WT(:,target_id)); yk = double(D.KO(train_ko,target_id));
if strcmp(cfg.protocol,'paper_two_env'); train = struct('X',{{xw,xk}},'y',{{yw,yk}});
else; train = struct('X',{{[xw;xk]}},'y',{{[yw;yk]}}); end
xt = (double(D.KO(test_ko,feature_ids))-center)./scale;
test = struct('X',{{xt}},'y',{{double(D.KO(test_ko,target_id))}});
kind = repmat("ordinary",numel(test_ko),1); kind(labels(test_ko)==partner)="partner"; kind(labels(test_ko)==target)="target";
info = struct('center',center,'scale',scale,'feature_ids',feature_ids, ...
    'train_ko_rows',train_ko,'test_ko_rows',test_ko,'test_kind',kind, ...
    'train_sample_ids',{{string(D.wt_sample_ids(:)),string(D.ko_sample_ids(train_ko))}}, ...
    'test_sample_ids',string(D.ko_sample_ids(test_ko)),'train_n',size(raw,1), ...
    'excluded_target_ko_n',sum(labels==target),'partner_gene',partner);
end

function value = score_yeast(envs,beta,intercept)
sse = 0; n = 0;
for e = 1:numel(envs.X); residual = envs.X{e}*beta+intercept-envs.y{e}; sse=sse+sum(residual.^2); n=n+numel(residual); end
value = sse/n;
end
function value = subset_mse(pred,y,mask)
if any(mask); value = mean((pred(mask)-y(mask)).^2); else; value = NaN; end
end
