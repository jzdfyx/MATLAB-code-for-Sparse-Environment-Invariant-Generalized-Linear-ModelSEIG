addpath(fullfile(fileparts(mfilename('fullpath')),'seig'), ...
        fullfile(fileparts(mfilename('fullpath')),'baselines'));
% PLOT_SENSITIVITY_RESULTS  Plot saved one-factor sensitivity results.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Replot saved linear and logistic sensitivity results.
% Read standard search CSV files from output/simulation_linear or output/simulation_logistic.
% If MATLAB search results are unavailable, try existing files in reference_results.
% To select a CSV manually, replace the empty string below with its full path.
root = fileparts(mfilename('fullpath'));
CFG = struct();
CFG.show = false; % Controls messages only; plotting and saving are unaffected.
addpath(root,'-begin');
CSV_LINEAR = '';
CSV_LOGISTIC = '';
FIGURE_VISIBLE = 'on';

CSV_LINEAR = choose_csv(CSV_LINEAR,root,'linear',CFG.show);
CSV_LOGISTIC = choose_csv(CSV_LOGISTIC,root,'logistic',CFG.show);
linear_figure = plot_hyperparameter(CSV_LINEAR, ...
    fullfile(root,'output','simulation_linear','figures','hyper_linear_trend'),'linear',FIGURE_VISIBLE,CFG.show);
logistic_figure = plot_hyperparameter(CSV_LOGISTIC, ...
    fullfile(root,'output','simulation_logistic','figures','hyper_logistic_trend'),'logistic',FIGURE_VISIBLE,CFG.show);

function path = choose_csv(path,root,task,show)
if ~isempty(path); return; end
pattern = sprintf('EIGLM_%s_hyper_search_l1_l2_s_n*_p*.csv',task);
files = dir(fullfile(root,'output',['simulation_',task],pattern));
% Also search the legacy output location.
if isempty(files); files = dir(fullfile(root,'output',pattern)); end
if ~isempty(files)
    [~,index] = max([files.datenum]);
    path = fullfile(files(index).folder,files(index).name);
else
    path = fullfile(root,'reference_results', ...
        sprintf('EIGLM_%s_hyper_search_l1_l2_s_n450_p500-2.csv',task));
    if show; fprintf('Using existing Python reference results: %s\n',path); end;
end
end
