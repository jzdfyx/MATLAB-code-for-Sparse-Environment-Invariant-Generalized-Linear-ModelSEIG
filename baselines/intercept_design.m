function [envs,theta,index] = intercept_design(envs,pars,theta)
% INTERCEPT_DESIGN  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Optional shared intercept: append a constant column and track its index outside sparse selection.
index = [];
if ~isfield(pars,'fit_intercept') || ~pars.fit_intercept; return; end
index = size(envs.X{1},2)+1;
if isfield(pars,'intercept0'); intercept = pars.intercept0;
else; intercept = mean(vertcat(envs.y{:})); end
for e = 1:numel(envs.X)
    envs.X{e} = [envs.X{e},ones(size(envs.X{e},1),1,'like',envs.X{e})];
end
theta = [theta(:);cast(intercept,'like',theta)];
end
