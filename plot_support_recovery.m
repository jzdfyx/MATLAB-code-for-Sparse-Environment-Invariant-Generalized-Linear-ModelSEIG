addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% PLOT_SUPPORT_RECOVERY  Plot support recovery from saved simulation CSV files.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
%% Support recovery precision using the solution saved in each configuration's CSV file.
% Run from the experiment root; read output/simulation_linear and output/simulation_logistic.
% Check how Selected_Index was selected by the driver; set CFG.selected_column if needed.
clear; clc;
root = fileparts(mfilename('fullpath'));
CFG.true_column = 'True_Support';
CFG.selected_column = 'Selected_Index';
CFG.index_base = 1; % MATLAB indices range from 1 to p; use 0 for zero-based input indices.
CFG.file_suffix = '';
CFG.linear_files = {};
CFG.logistic_files = {};
CFG.fixed_p = 500;
CFG.fixed_n_per_env = 150;
colors = [88 132 176;142 188 222;224 237 247;191 203 222; ...
          245 201 201;231 150 150;210 101 117]/255;
methods = ["Oracle","Pooled","IRMv1","CoCo","EILLS","FILM","EIGLM"];
labels = {'Oracle','PLasso','IRMv1-$\ell_1$','CoCo-$\ell_1$', ...
          'EILLS','FILM-$\ell_0$','EIGLM'};
tasks = {'linear','logistic'};
for task_id = 1:2
    task = tasks{task_id};
    explicit = CFG.linear_files;
    labels{2} = 'PLasso';
    if task_id == 2
        explicit = CFG.logistic_files;
        labels{2} = 'PLogistic';
    end
    input_dir = fullfile(root,'output',['simulation_',task]);
    [A,sources] = read_results(input_dir,task,explicit,CFG);
    if isempty(A)
        warning('未找到数据：%s，请检查 root 或手动指定文件。',input_dir);
        continue
    end
    figure_dir = fullfile(input_dir,'figures');
    if ~isfolder(figure_dir), mkdir(figure_dir); end
    f = figure('Color','w','Position',[100 100 1000 360]);
    positions = [0.08 0.19 0.395 0.61;0.575 0.19 0.395 0.61];
    for panel = 1:2
        ax = axes(f,'Position',positions(panel,:));
        if mod(panel,2)==1
            subset = A(A.p==CFG.fixed_p,:);
            xfield = 'ne';
            heading = sprintf('Fixed $p=%g$',CFG.fixed_p);
            xname = 'Number of samples per environment ($n_e$)';
        else
            subset = A(A.ne==CFG.fixed_n_per_env,:);
            xfield = 'p';
            heading = sprintf('Fixed $n_e=%g$',CFG.fixed_n_per_env);
            xname = 'Feature dimension ($p$)';
        end
        metric = 'precision'; ylabel_text = 'Precision';
        xvalues = sort(unique(subset.(xfield)(isfinite(subset.(xfield)))));
        values = nan(numel(xvalues),numel(methods));
        for i = 1:numel(xvalues)
            for j = 1:numel(methods)
                selected = subset.(xfield)==xvalues(i) & subset.method==methods(j);
                if any(selected)
                    values(i,j) = subset.(metric)(selected);
                end
            end
        end
        if isempty(xvalues)
            text(ax,0.5,0.5,'No matching data','Units','normalized', ...
                'HorizontalAlignment','center');
            continue
        end
        bars = bar(ax,1:numel(xvalues),values,0.84,'grouped','EdgeColor','none');
        for j=1:numel(methods), bars(j).FaceColor=colors(j,:); end
        set(ax,'FontName','Times New Roman','FontSize',10,'LineWidth',0.6, ...
            'Box','on','TickDir','in','YGrid','on','GridLineStyle',':', ...
            'GridAlpha',0.22,'Layer','top');
        ylim(ax,[0 1.05]); yticks(ax,0:0.2:1);
        title(ax,heading,'Interpreter','latex','FontWeight','normal');
        xlabel(ax,xname,'Interpreter','latex'); ylabel(ax,ylabel_text);
        xticks(ax,1:numel(xvalues)); xticklabels(ax,string(xvalues));
        xlim(ax,[0.45 numel(xvalues)+0.55]);
        if panel==1
            lg=legend(ax,bars,labels,'Interpreter','latex','Orientation','horizontal', ...
                'Box','off','FontSize',9);
            lg.Units='normalized'; lg.Position=[0.13 0.93 0.79 0.045];
        end
    end
    base=fullfile(figure_dir,['support_recovery_',task]);
    drawnow;
    exportgraphics(f,[base,'.eps'],'ContentType','vector');
    exportgraphics(f,[base,'.png'],'Resolution',300);
    savefig(f,[base,'.fig']);
    writetable(A(:,{'ne','p','method','recall','precision','covered','source'}),[base,'_data.csv']);
    save([base,'_source.mat'],'CFG','sources');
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
    required = {'n_per_env','p','Method',cfg.true_column,cfg.selected_column};
    if ~all(ismember(required,T.Properties.VariableNames))
        warning('跳过缺少必需列的文件：%s',path); continue;
    end
    n = height(T); method = strtrim(string(T.Method));
    method(ismember(method,["PooledLasso","PooledLogistic","Pooled","Pooled Logistic Regression","Pooled Lasso"])) = "Pooled";
    recall = nan(n,1); precision = nan(n,1); covered = false(n,1);
    for row = 1:n
        truth = parse_support(T.(cfg.true_column)(row,:),path,row);
        chosen = parse_support(T.(cfg.selected_column)(row,:),path,row);
        dimension = number_column(T,'p');
        assert(~isempty(truth),'真实支撑为空：%s，第%d行。',path,row);
        assert(all(truth>=cfg.index_base & truth<dimension(row)+cfg.index_base) && ...
               all(chosen>=cfg.index_base & chosen<dimension(row)+cfg.index_base), ...
               '支撑索引超出范围，请检查 CFG.index_base：%s，第%d行。',path,row);
        recall(row) = numel(intersect(chosen,truth))/numel(truth);
        precision(row) = numel(intersect(chosen,truth))/max(numel(chosen),1);
        covered(row) = all(ismember(truth,chosen));
    end
    B = table(number_column(T,'n_per_env'),number_column(T,'p'),method, ...
        recall,precision,covered,repmat(string(path),n,1),repmat(info(1).datenum,n,1), ...
        'VariableNames',{'ne','p','method','recall','precision','covered','source','stamp'});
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
end

function x = number_column(T,name)
v=T.(name);
if isnumeric(v), x=double(v); else, x=str2double(string(v)); end
x=x(:);
end

function indices = parse_support(value,path,row)
if iscell(value), value=value{1}; end
if isnumeric(value)
    indices=double(value(:)');
else
    text=strtrim(string(value));
    assert(~ismissing(text) && strlength(text)>0, ...
        '支撑字段缺失：%s，第%d行。空支撑请写 []。',path,row);
    text=regexprep(text,'[\[\](),;]',' ');
    tokens=split(strtrim(text));
    tokens=tokens(strlength(tokens)>0);
    indices=str2double(tokens)';
end
assert(all(isfinite(indices) & indices==fix(indices)), ...
    '支撑字段必须是整数索引列表：%s，第%d行。',path,row);
indices=unique(indices);
end
