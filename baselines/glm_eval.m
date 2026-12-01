function [value,g,w,z,r] = glm_eval(X,y,beta,task)
% GLM_EVAL  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Mean GLM loss: 0.5*MSE for linear regression and BCE for logistic regression.
z = X*beta;
n = size(X,1);
if strcmp(task,'linear')
    r = z-y;
    value = (r'*r)/(2*n);
    w = ones(size(z),'like',z);
else
    probability = 1./(1+exp(-z));
    r = probability-y;
    value = mean(max(z,0)+log1p(exp(-abs(z)))-y.*z);
    w = probability.*(1-probability);
end
g = X'*r/n;
end
