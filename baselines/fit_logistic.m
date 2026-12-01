function [b,iteration] = fit_logistic(X,y,lambda,initial,max_iter)
% FIT_LOGISTIC  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Logistic regression without an intercept: sum(BCE) + lambda*||b||_1.
% Use lambda=1/C as in liblinear; this coefficient multiplies a summed-loss objective.
% Native MATLAB proximal Newton and coordinate descent; no Statistics or Optimization Toolbox required.
b = initial;
z = X*b;
if nargin<5 || isempty(max_iter); max_iter = 1000; end
for iteration = 1:max_iter
    probability = 1./(1+exp(-z));
    gradient = X'*(probability-y);
    violation = max(abs(gradient)-lambda,0);
    nz = b~=0;
    violation(nz) = abs(gradient(nz)+lambda*sign(b(nz)));
    if max(violation)<1e-6; break; end
    active = find(nz | abs(gradient)>lambda);
    XA = X(:,active);
    weights = max(probability.*(1-probability),1e-12);
    H = XA'*(weights.*XA);
    diagonal = max(diag(H),1e-12);
    candidate = b(active);
    original = candidate;
    quadratic_gradient = gradient(active);
    for inner = 1:100
        max_change = 0;
        for j = 1:numel(active)
            old = candidate(j);
            t = old-quadratic_gradient(j)/diagonal(j);
            candidate(j) = sign(t)*max(abs(t)-lambda/diagonal(j),0);
            delta = candidate(j)-old;
            quadratic_gradient = quadratic_gradient+H(:,j)*delta;
            max_change = max(max_change,abs(delta));
        end
        if max_change<1e-8*(1+max(abs(candidate))); break; end
    end
    direction = zeros(size(b)); direction(active) = candidate-original;
    old_value = sum(max(z,0)+log1p(exp(-abs(z)))-y.*z)+lambda*sum(abs(b));
    slope = gradient'*direction+lambda*(sum(abs(b+direction))-sum(abs(b)));
    step = 1;
    for trial = 1:30
        next_b = b+step*direction;
        next_z = X*next_b;
        value = sum(max(next_z,0)+log1p(exp(-abs(next_z)))-y.*next_z)+lambda*sum(abs(next_b));
        if value<=old_value+1e-4*step*slope; break; end
        step = step/2;
    end
    b = next_b; z = next_z;
end
end
