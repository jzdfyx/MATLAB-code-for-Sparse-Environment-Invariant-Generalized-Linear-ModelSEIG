function out = oracle(envs,task,support,initial,pars)
% ORACLE  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
X = vertcat(envs.X{:}); y = vertcat(envs.y{:});
p = size(X,2); XS = X(:,support); beta = zeros(p,1);
timer = tic;
if strcmp(task,'linear')
    coefficients = lsqminnorm(XS,y);
else
    if nargin<4; initial = zeros(numel(support),1); end
    max_iter = [];
    if nargin>=5 && isfield(pars,'max_iter'); max_iter = pars.max_iter; end
    coefficients = fit_logistic(XS,y,0,initial,max_iter);
end
elapsed = toc(timer);
beta(support) = coefficients;
if strcmp(task,'linear')
    value = mean((y-X*beta).^2);
else
    value = glm_eval(X,y,beta,task);
end
out = struct('beta',beta,'final_loss',value,'time',elapsed,'iter',1);
end
