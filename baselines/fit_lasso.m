function [b,intercept,iteration] = fit_lasso(X,y,alpha,initial,fit_intercept)
% FIT_LASSO  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Lasso objective: ||y-X*b-intercept||^2/(2*n) + alpha*||b||_1.
% Optional unpenalized intercept; cyclic coordinate descent with tol=1e-4 and max_iter=10000.
if nargin<5; fit_intercept=false; end
center_x = zeros(1,size(X,2)); center_y = 0;
if fit_intercept
    center_x = mean(X,1); center_y = mean(y);
    X = X-center_x; y = y-center_y;
end
n = size(X,1); p = size(X,2);
b = initial;
use_residual = p>n; % Avoid forming a p-by-p Gram matrix in high dimensions.
if use_residual
    residual = y-X*b; diagonal = sum(X.^2,1)'/n;
else
    G = X'*X/n; c = X'*y/n; diagonal = diag(G);
    residual_gradient = c-G*b;
end
tolerance = 1e-4*(y'*y);
for iteration = 1:10000
    max_change = 0;
    for j = 1:p
        if diagonal(j)==0; continue; end
        old = b(j);
        if use_residual
            rho = (X(:,j)'*residual)/n+diagonal(j)*old;
        else
            rho = residual_gradient(j)+diagonal(j)*old;
        end
        b(j) = sign(rho)*max(abs(rho)-alpha,0)/diagonal(j);
        delta = b(j)-old;
        if delta~=0
            if use_residual; residual = residual-X(:,j)*delta;
            else; residual_gradient = residual_gradient-G(:,j)*delta; end
        end
        max_change = max(max_change,abs(delta));
    end
    largest = max(abs(b));
    if largest==0 || max_change<1e-4*largest || iteration==10000
        residual = y-X*b;
        dual_norm = max(abs(X'*residual));
        constant = min(1,alpha*n/max(dual_norm,realmin));
        gap = 0.5*(residual'*residual)*(1+constant^2) ...
            + alpha*n*sum(abs(b))-constant*(residual'*y);
        if gap<tolerance || (gap==0 && tolerance==0); break; end
    end
end
intercept = center_y-center_x*b;
end
