function [result_table,search_details,files] = hyperparameter_search(root,task,CFG,BASE,GRID)
% HYPERPARAMETER_SEARCH  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
if ~isfield(BASE,'show'); BASE.show=false; end
% SEIG one-factor sensitivity analysis for l1, l2 and s, with other values fixed at BASE.
if isempty(CFG.data_file)
    [envs,beta_true,support,Xtest,ytest] = generate_data(CFG,task);
else
    shared = load(CFG.data_file);
    envs = shared.envs; beta_true = shared.beta_true(:); support = shared.true_support(:)';
    Xtest = shared.Xtest; ytest = shared.ytest(:);
    CFG.num_envs = numel(envs.X); CFG.n_per_env = size(envs.X{1},1); CFG.p = size(envs.X{1},2);
end
Xtrain = vertcat(envs.X{:}); ytrain = vertcat(envs.y{:});
if strcmp(task,'linear'); func = @least_squares;
else; func = @logistic_regression; end

pool_a = []; pool_b = [];
if strcmp(CFG.initialization,'pooled_l1')
    pool_b = fit_logistic(Xtrain,ytrain,1/CFG.l1_init_C,zeros(CFG.p,1));
    pool_a = ones(CFG.p,1);
    if BASE.show; fprintf('Pooled L1 initialization: C=%g, nonzero=%d\n',CFG.l1_init_C,nnz(pool_b)); end;
end
if strcmp(CFG.initialization,'pooled_l1')
    stem = sprintf('EIGLM_%s_poolinit_hyper_search_l1_l2_s_n%d_p%d',task,CFG.num_envs*CFG.n_per_env,CFG.p);
    figure_stem = ['hyper_',task,'_poolinit_trend'];
else
    stem = sprintf('EIGLM_%s_hyper_search_l1_l2_s_n%d_p%d',task,CFG.num_envs*CFG.n_per_env,CFG.p);
    figure_stem = ['hyper_',task,'_trend'];
end
files = struct('csv','','mat','','figure_base','');
if CFG.save_output
    directory = fullfile(root,'output',['simulation_',task]);
    if ~exist(directory,'dir'); mkdir(directory); end
    files.csv = fullfile(directory,[stem,'.csv']);
    files.mat = fullfile(directory,[stem,'.mat']);
    progress_csv = fullfile(directory,['progress_',stem,'.csv']);
end

fields = {'l1','l2','s'};
tags = {'Search_l1_fix_l2_s','Search_l2_fix_l1_s','Search_s_fix_l1_l2'};
total = numel(GRID.l1)+numel(GRID.l2)+numel(GRID.s);
rows = cell(total,1); search_details = cell(total,1); index = 0;
if BASE.show; fprintf('Hyperparameter sensitivity: %s, settings=%d, repeats=%d\n',task,total,CFG.k_run); end;
for group = 1:3
    field = fields{group}; values = GRID.(field);
    for value = values(:)'
        index = index+1;
        parameters = BASE; parameters.(field) = value; 
        runs = cell(CFG.k_run,1);
        for k = 1:CFG.k_run
            pars = parameters;
            if strcmp(CFG.initialization,'pooled_l1')
                rng(CFG.seed+k-1,'twister'); pars.a0 = pool_a; pars.b0 = pool_b;
            elseif strcmp(task,'linear')
                rng(10*k,'twister'); pars.a0 = 0.5*ones(CFG.p,1); pars.b0 = rand(1)*ones(CFG.p,1);
            else
                rng(k,'twister'); pars.a0 = ones(CFG.p,1); pars.b0 = rand(1)*ones(CFG.p,1);
            end
            out = eiglm_optimize(envs,func,pars);
            out.err = norm(out.beta-beta_true); % Absolute coefficient L2 error.
            runs{k} = out;
        end
        errors = cellfun(@(x)x.err,runs); losses = cellfun(@(x)x.obj,runs);
        times = cellfun(@(x)x.time,runs);
        [minimum,ibest] = min(errors); [~,iloss] = min(losses);
        best_beta = runs{ibest}.beta; loss_beta = runs{iloss}.beta;
        if strcmp(CFG.support_selection,'min_loss'); selected_beta = loss_beta;
        else; selected_beta = best_beta; end
        selected = find(selected_beta~=0);
        row = struct('n_per_env',CFG.n_per_env,'p',CFG.p,'Method',"EIGLM", ...
            'Search_Type',string(tags{group}),'l1',parameters.l1,'l2',parameters.l2,'s',parameters.s, ...
            'Beta_L2_Err_Min',minimum,'Beta_L2_Err_At_MinLoss',errors(iloss), ...
            'Avg_Time_s',mean(times),'Runs',CFG.k_run);
        if strcmp(task,'logistic')
            row.Best_Beta_Train_Acc = mean((Xtrain*best_beta>=0)==ytrain);
            row.Best_Beta_Test_Acc = mean((Xtest*best_beta>=0)==ytest);
            row.MinLoss_Train_Acc = mean((Xtrain*loss_beta>=0)==ytrain);
            row.MinLoss_Test_Acc = mean((Xtest*loss_beta>=0)==ytest);
        end
        row.True_Support = string(mat2str(support(:)'));
        row.Selected_Index = string(mat2str(selected'));
        row.Selected_Beta = string(mat2str(round(selected_beta(selected)',4)));
        row.Hyper_Params = string(jsonencode(parameters));
        rows{index} = row; search_details{index} = runs;
        if BASE.show; fprintf('[%2d/%2d] %-2s=%-9g beta_L2=%10.4e time=%9.5f s\n', ...
            index,total,field,value,minimum,mean(times)); end;
        if CFG.save_output
            partial = make_table(rows(1:index));
            writetable(round_for_csv(partial),progress_csv,'Encoding','UTF-8');
        end
    end
end
result_table = make_table(rows);
columns = {'Search_Type','l1','l2','s','Beta_L2_Err_Min','Avg_Time(s)','Runs'};
if strcmp(task,'logistic'); columns{end+1} = 'Best_Beta_Test_Acc'; end
disp(result_table(:,columns));
if CFG.save_output
    writetable(round_for_csv(result_table),files.csv,'Encoding','UTF-8');
    true_support = support;
    save(files.mat,'result_table','search_details','CFG','BASE','GRID', ...
        'envs','beta_true','true_support','Xtest','ytest','pool_a','pool_b');
    if BASE.show; fprintf('Results saved: %s\n',files.csv); end;
    if CFG.plot_after_search
        files.figure_base = fullfile(directory,'figures',figure_stem);
        plot_hyperparameter(files.csv,files.figure_base,task,CFG.figure_visible,BASE.show);
    end
end
end

function T = make_table(rows)
T = struct2table(vertcat(rows{:}));
T = renamevars(T,'Avg_Time_s','Avg_Time(s)');
end

function T = round_for_csv(T)
names = T.Properties.VariableNames;
for k = 1:numel(names)
    if isnumeric(T.(names{k})); T.(names{k}) = round(T.(names{k}),6); end
end
end
