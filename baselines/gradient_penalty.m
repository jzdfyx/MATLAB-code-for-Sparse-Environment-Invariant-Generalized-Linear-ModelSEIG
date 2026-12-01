function [value,gradient,parts] = gradient_penalty(envs,theta,task,method,pars,need_gradient)
% GRADIENT_PENALTY  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% CoCo/IRMv1 objective and analytic gradient; skip derivatives in value-only evaluations.
if nargin<6; need_gradient = nargout>1; end
penalized_theta = theta;
if isfield(pars,'intercept_index') && ~isempty(pars.intercept_index)
    penalized_theta(pars.intercept_index) = 0;
end
penalty = zeros(1,'like',theta); fit = penalty;
if need_gradient
    gradient = zeros(size(theta),'like',theta); risk_gradient = gradient;
else
    gradient = [];
end
is_coco = strcmp(method,'CoCo');
for e = 1:numel(envs.X)
    X = envs.X{e}; y = envs.y{e}; n = size(X,1);
    if need_gradient || is_coco
        [loss,g,w,z,r] = glm_eval(X,y,theta,task);
    else
        % IRMv1 value evaluation requires predictions and residuals, but not X'*r.
        z = X*theta;
        if strcmp(task,'linear')
            r = z-y; loss = (r'*r)/(2*n);
        else
            r = 1./(1+exp(-z))-y;
            loss = mean(max(z,0)+log1p(exp(-abs(z)))-y.*z);
        end
    end
    fit = fit+loss;
    if is_coco
        u = penalized_theta.*g;
        q = norm(u); penalty = penalty+q;
        if need_gradient
            risk_gradient = risk_gradient+g;
            % Use a zero subgradient at q=0; backtracking rejects objective increases.
            if q>0
                hv = X'*(w.*(X*(penalized_theta.^2.*g)))/n;
                gradient = gradient+(penalized_theta.*g.^2+hv)/q;
            end
        end
    else
        q = (z'*r)/n; penalty = penalty+q^2;
        if need_gradient
            dq = X'*(r+w.*z)/n;
            gradient = gradient+g+2*pars.lmbd*q*dq;
        end
    end
end
if is_coco
    risk_value = fit/numel(envs.X);
    invariance_value = pars.invariance_weight*penalty/numel(envs.X);
    if need_gradient
        gradient = (risk_gradient+pars.invariance_weight*gradient)/numel(envs.X);
    end
else
    risk_value = fit;
    invariance_value = pars.lmbd*penalty;
end
l1_value = pars.l1_alpha*sum(abs(penalized_theta));
value = risk_value+invariance_value+l1_value;
if need_gradient
    gradient = gradient+pars.l1_alpha*sign(penalized_theta);
end
if nargout>2
    parts = struct('risk',double(risk_value),'invariance',double(invariance_value), ...
        'l1',double(l1_value));
end
end
