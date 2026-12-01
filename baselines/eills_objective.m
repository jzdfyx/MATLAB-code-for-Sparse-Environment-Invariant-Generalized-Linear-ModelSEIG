function [value,gb,gg,fit,regularizer] = eills_objective(xs,ys,b,gate,task,gamma,intercept_index)
% EILLS_OBJECTIVE  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% EILLS objective and analytic gradient; skip gradients for value-only requests.
if nargin<7; intercept_index=[]; end
fit = zeros(1,'like',b); regularizer = fit;
need_gradient = nargout>1;
if need_gradient; gb = zeros(size(b),'like',b); gg = gb;
else; gb = []; gg = []; end
for e = 1:numel(xs)
    X = xs{e}; y = ys{e}; n = size(X,1);
    z = X*(gate.*b);
    if strcmp(task,'linear')
        r = z-y;
        fit = fit+mean(r.^2);
    else
        probability = 1./(1+exp(-z));
        r = probability-y;
        fit = fit+mean(max(z,0)+log1p(exp(-abs(z)))-y.*z);
    end
    h = X'*(-r)/n;
    if ~isempty(intercept_index); h(intercept_index) = 0; end % Exclude the intercept from variable-selection moment conditions.
    regularizer = regularizer+sum(h.^2.*gate);
    if need_gradient
        if strcmp(task,'linear')
            dz_fit = 2*r/n;
            dz_regularizer = -2*(X*(gate.*h))/n;
        else
            dz_fit = r/n;
            dz_regularizer = -2*(probability.*(1-probability)).*(X*(gate.*h))/n;
        end
        dz = dz_fit+gamma*dz_regularizer;
        xd = X'*dz;
        gb = gb+gate.*xd;
        gg = gg+b.*xd+gamma*h.^2;
    end
end
value = fit+gamma*regularizer;
end
