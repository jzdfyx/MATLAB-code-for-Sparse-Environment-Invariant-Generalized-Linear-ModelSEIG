addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% PLOT_SIMULATION_RESULTS  Plot estimation error, computational time and classification accuracy from saved CSV files.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Read local experiment CSV files and average repeated settings within each method.
clear; clc;
folder = fileparts(mfilename('fullpath'));
% root contains output/simulation_linear and output/simulation_logistic.
root = folder;
CFG.show = true;
CFG.error_column = 'Beta_L2_Err_Min';
CFG.file_suffix = '';
CFG.linear_files = {};
CFG.logistic_files = {};
CFG.fixed_p = 500;
CFG.fixed_n_per_env = 150;
colors = [88 132 176;142 188 222;224 237 247;191 203 222; ...
          245 201 201;231 150 150;210 101 117]/255;
methods = ["Oracle","Pooled","IRMv1","CoCo","EILLS","FILM","EIGLM"];
names = {'Oracle','PLogistic','IRMv1-$\ell_1$','CoCo-$\ell_1$', ...
         'EILLS','FILM-$\ell_0$','EIGLM'};
tasks = ["linear_regression","logistic_regression","logistic_regression"];
outputs = ["linear_error_time","logistic_error_time","logistic_accuracy"];
for k = 1:3
    task = 'logistic';
    explicit = CFG.logistic_files;
    if k == 1
        task = 'linear';
        explicit = CFG.linear_files;
    end
    input_dir = fullfile(root,'output',['simulation_',task]);
    [A,sources] = read_results(input_dir,task,explicit,CFG);
    if isempty(A)
        warning('未找到数据：%s。请将本脚本放在实验代码根目录，或修改 root。',input_dir);
        continue
    end
    data = table(A.ne,A.p,A.method,A.err,A.runtime,A.trainacc,A.testacc, ...
        'VariableNames',{'n_e','p','Method','Error','Time','Train','Test'});
    figure_dir = fullfile(input_dir,'figures');
    if ~isfolder(figure_dir)
        mkdir(figure_dir);
    end
    f = figure('Color','w','Units','pixels','Position',[100 100 1000 630]);
    labels = names;
    if k == 1
        labels{2} = 'PLasso';
    end
    if k < 3
        metrics = ["Error","Error","Time","Time"];
        ylabels = ["Estimation error","Estimation error","Running time (s)","Running time (s)"];
    else
        metrics = ["Train","Train","Test","Test"];
        ylabels = ["Train accuracy","Train accuracy","Test accuracy","Test accuracy"];
    end
    positions = [0.08 0.54 0.395 0.345;0.575 0.54 0.395 0.345; ...
                 0.08 0.10 0.395 0.345;0.575 0.10 0.395 0.345];
    for panel = 1:4
        ax = axes(f,'Position',positions(panel,:));
        subset = data;
        if mod(panel,2) == 1
            subset = subset(subset.p == CFG.fixed_p,:);
            xvalues = sort(unique(subset.n_e(isfinite(subset.n_e))))';
            xfield = "n_e";
            heading = 'Fixed $p=500$';
            xname = 'Number of samples per environment ($n_e$)';
        else
            subset = subset(subset.n_e == CFG.fixed_n_per_env,:);
            xvalues = sort(unique(subset.p(isfinite(subset.p))))';
            xfield = "p";
            heading = 'Fixed $n_e=150$';
            xname = 'Feature dimension ($p$)';
        end
        values = nan(numel(xvalues),numel(methods));
        for i = 1:numel(xvalues)
            for j = 1:numel(methods)
                selected = subset.(xfield) == xvalues(i) & subset.Method == methods(j);
                values(i,j) = mean(subset.(metrics(panel))(selected),'omitnan');
            end
        end
        if k < 3
            values(values <= 0) = NaN;
        end
        if isempty(xvalues)
            text(ax,0.5,0.5,'No matching data','Units','normalized', ...
                'HorizontalAlignment','center');
            continue
        end
        bars = bar(ax,1:numel(xvalues),values,0.84,'grouped','EdgeColor','none');
        for j = 1:numel(methods)
            bars(j).FaceColor = colors(j,:);
        end
        set(ax,'FontName','Times New Roman','FontSize',10,'LineWidth',0.6, ...
            'Box','on','TickDir','in','XTick',1:numel(xvalues), ...
            'XTickLabel',string(xvalues),'YGrid','on','GridLineStyle',':', ...
            'GridAlpha',0.22,'Layer','top');
        xlim(ax,[0.45 numel(xvalues)+0.55]);
        if k < 3
            set(ax,'YScale','log','YMinorGrid','on','MinorGridAlpha',0.10);
        elseif panel <= 2
            ylim(ax,[0.88 1.01]); yticks(ax,0.88:0.02:1);
        else
            ylim(ax,[0.50 1]); yticks(ax,0.5:0.1:1);
        end
        title(ax,heading,'Interpreter','latex','FontWeight','normal');
        xlabel(ax,xname,'Interpreter','latex');
        ylabel(ax,ylabels(panel));
        if panel == 1
            lg = legend(ax,bars,labels,'Interpreter','latex','Orientation','horizontal', ...
                'Box','off','FontSize',9);
            lg.Units = 'normalized';
            lg.Position = [0.13 0.935 0.79 0.035];
        end
    end
    drawnow;
    save(fullfile(figure_dir,outputs(k)+"_source.mat"),'sources','CFG');
    savefig(f,fullfile(figure_dir,outputs(k)+".fig"));
    exportgraphics(f,fullfile(figure_dir,outputs(k)+".eps"),'ContentType','vector');
    exportgraphics(f,fullfile(figure_dir,outputs(k)+".png"),'Resolution',300);
end

function [A,sources] = read_results(directory,task,explicit,cfg)
if isempty(explicit)
    files = dir(fullfile(directory,['all_methods_',task,'_n*_p*.csv']));
    paths = strings(0,1);
    for j = 1:numel(files)
        [~,stem] = fileparts(files(j).name);
        if isempty(cfg.file_suffix) || endsWith(stem,cfg.file_suffix)
            paths(end+1,1) = string(fullfile(files(j).folder,files(j).name)); %#ok<AGROW>
        end
    end
else
    paths = string(explicit(:));
end
A = table();
for j = 1:numel(paths)
    path = char(paths(j)); info = dir(path);
    if isempty(info); error('找不到CSV文件：%s',path); end
    T = readtable(path,'VariableNamingRule','preserve','TextType','string');
    required = {'n_per_env','p','Method',cfg.error_column,'Avg_Time(s)'};
    if ~all(ismember(required,T.Properties.VariableNames))
        warning('跳过缺少必需列的文件：%s',path); continue;
    end
    if strcmp(cfg.error_column,'Beta_L2_Err_At_MinLoss')
        train_column='MinLoss_Train_Acc'; test_column='MinLoss_Test_Acc';
    else
        train_column='Best_Beta_Train_Acc'; test_column='Best_Beta_Test_Acc';
    end
    n = height(T); method = strtrim(string(T.Method));
    method(ismember(method,["PooledLasso","PooledLogistic","Pooled","Pooled Logistic Regression","Pooled Lasso"])) = "Pooled";
    B = table(number_column(T,'n_per_env'),number_column(T,'p'),method, ...
        number_column(T,cfg.error_column),number_column(T,'Avg_Time(s)'), ...
        number_column(T,train_column),number_column(T,test_column), ...
        repmat(string(path),n,1),repmat(info(1).datenum,n,1), ...
        'VariableNames',{'ne','p','method','err','runtime','trainacc','testacc','source','stamp'});
    A = [A;B]; %#ok<AGROW>
end
sources = strings(0,1);
if isempty(A); return; end
% Use one latest file per configuration; do not combine methods from different parameter versions.
keys = unique([A.ne,A.p],'rows'); keep = false(height(A),1);
for j = 1:size(keys,1)
    rows = find(A.ne==keys(j,1) & A.p==keys(j,2));
    [~,latest] = max(A.stamp(rows)); source = A.source(rows(latest));
    selected = rows(A.source(rows)==source); keep(selected) = true;
    if numel(unique(A.method(selected)))~=numel(selected)
        error('同一(n_e,p)配置内存在重复方法行，请先整理CSV：%s',char(source));
    end
end
A = A(keep,:); sources = unique(A.source,'stable');
if strcmp(task,'logistic') && ~any(isfinite(A.testacc))
    warning('所选逻辑回归CSV缺少准确率；对应面板会注明无可用数据。');
end
end

function x = number_column(T,name)
if ~ismember(name,T.Properties.VariableNames); x = nan(height(T),1); return; end
v = T.(name);
if isnumeric(v); x=double(v); else; x=str2double(string(v)); end
x=x(:);
end

