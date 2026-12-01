function fig = plot_hyperparameter(csv_file,save_base,task,visibility,show)
% PLOT_HYPERPARAMETER  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
if nargin<5; show=false; end
% Create a three-panel sensitivity figure and export PNG, EPS, PDF and FIG files.
% Use a symmetric-log coordinate transform with linthresh=1e-5 for grids containing zero.
% Plot Beta_L2_Err_Min directly, without squaring or normalization.
T = readtable(csv_file,'VariableNamingRule','preserve');
tags = {'Search_l1_fix_l2_s','Search_l2_fix_l1_s','Search_s_fix_l1_l2'};
fields = {'l1','l2','s'}; markers = {'o','s','^'};
colors = [31,119,180;255,127,14;44,160,44]/255;
series = cell(1,3);
for k = 1:3
    series{k} = sortrows(T(string(T.Search_Type)==tags{k},:),fields{k});
    if isempty(series{k})
        error('plot_hyperparameter:MissingSearch','CSV 缺少 %s，请等待搜索完成或选择完整 CSV。',tags{k});
    end
end
fig = figure('Color','w','Units','inches','Position',[1,1,6.8,2.5], ...
    'Visible',visibility,'Name',['EIGLM ',task,' hyperparameters'],'NumberTitle','off');
layout = tiledlayout(fig,1,3,'TileSpacing','compact','Padding','compact');
for k = 1:3
    ax = nexttile(layout,k); values = series{k}.(fields{k});
    if k<3; coordinates = symlog_values(values,1e-5); else; coordinates = values; end
    plot(ax,coordinates,series{k}.Beta_L2_Err_Min,'Color',colors(k,:), ...
        'Marker',markers{k},'LineWidth',1.8,'MarkerSize',3.5);
    span = max(coordinates)-min(coordinates);
    if span==0; span = max(1,abs(coordinates(1))); end
    xlim(ax,[min(coordinates)-0.05*span,max(coordinates)+0.05*span]);
    set(ax,'FontName','Times New Roman','FontSize',9,'LineWidth',0.8, ...
        'TickDir','out','Box','off','GridLineStyle','--','GridColor',[0.78,0.78,0.78],'GridAlpha',1);
    grid(ax,'on');
    if k<3
        positive = values(values>0);
        if isempty(positive); exponents = [];
        else; exponents = floor(log10(min(positive))):ceil(log10(max(positive))); end
        ticks = [0,10.^exponents];
        labels = [{'0'},arrayfun(@(e)sprintf('10^{%d}',e),exponents,'UniformOutput',false)];
        xticks(ax,symlog_values(ticks,1e-5)); xticklabels(ax,labels);
        ax.TickLabelInterpreter = 'tex';
    end
    if k==1
        xlabel(ax,'\lambda','FontSize',12);
        ylabel(ax,'$\|\hat{\beta}-\beta^{*}\|_2$','Interpreter','latex','FontSize',12);
        caption = sprintf('Fix \\eta=%g, s=%g',series{k}.l2(1),series{k}.s(1));
    elseif k==2
        xlabel(ax,'\eta','FontSize',12);
        caption = sprintf('Fix \\lambda=%g, s=%g',series{k}.l1(1),series{k}.s(1));
    else
        xlabel(ax,'s','FontSize',12);
        caption = sprintf('Fix \\lambda=%g, \\eta=%g',series{k}.l1(1),series{k}.l2(1));
    end
    title(ax,caption,'Interpreter','tex','FontName','Times New Roman','FontSize',11,'FontWeight','normal');
end
directory = fileparts(save_base);
if ~exist(directory,'dir'); mkdir(directory); end
exportgraphics(fig,[save_base,'.png'],'Resolution',300);
exportgraphics(fig,[save_base,'.pdf'],'ContentType','vector');
print(fig,[save_base,'.eps'],'-depsc','-vector');
savefig(fig,[save_base,'.fig']);
save([save_base,'_source.mat'],'csv_file','series','task');
if show; fprintf('Figure source: %s\nFigures saved: %s.[png/pdf/eps/fig]\n',csv_file,save_base); end;
end

function z = symlog_values(x,threshold)
% Symmetric-log transform with base=10 and linscale=1, omitting the overall threshold scaling.
linear_scale = 1/(1-1/10);
z = zeros(size(x)); small = abs(x)<=threshold;
z(small) = x(small)/threshold*linear_scale;
z(~small) = sign(x(~small)).*(linear_scale+log10(abs(x(~small))/threshold));
end
