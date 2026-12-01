function [out,g,H] = logistic_regression(X,y,S1,S2,beta,key)
% LOGISTIC_REGRESSION  SEIG solver and loss evaluation.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
%
%  [loss,gT,H] = logistic_regression(X,y,T,[],beta,'joint')
%  All three outputs share one linear predictor z and one probability vector.
%  H.grad(R)    -> gradient(R), computed only if needed;
%  H.mv(v,S,R)  -> Hessian(R,S)*v, without forming a dense matrix;
%  H.block(S,R)-> Hessian(R,S), only for requested rows/columns.
%
%  The original one-output 'loss', 'gradient', 'hessian' interface is kept.

n = size(X,1);
y = y(:);

if nargin<6 || isempty(key)
    key = 'joint';
end

T = find(beta~=0);
if isempty(T)
    z = zeros(n,1);
else
    z = X(:,T)*beta(T);
end

% Same stabilized logistic likelihood as in the uploaded source.
prob = 1./(1+exp(-z));

switch key
    case 'loss'
        ell = max(z,0)+log1p(exp(-abs(z)))-y.*z;
        out = mean(ell);
        g   = [];
        H   = [];
    case 'gradient'
        out = ((prob-y)'*X)'/n;
        g   = [];
        H   = [];
    case 'hessian'
        w   = prob.*(1-prob);
        out = X(:,S2)'*bsxfun(@times,X(:,S1),w)/n;
        g   = [];
        H   = [];
    case 'joint'
        ell     = max(z,0)+log1p(exp(-abs(z)))-y.*z;
        r       = prob-y;
        w       = prob.*(1-prob);
        out     = mean(ell);
        g       = (r'*X(:,S1))'/n;
        H.grad  = @(R) (r'*X(:,R))'/n;
        H.mv    = @(v,S,R) ((bsxfun(@times,X(:,S)*v(:),w))'*X(:,R))'/n;
        H.block = @(S,R) X(:,R)'*bsxfun(@times,X(:,S),w)/n;
    otherwise
        error('logistic_regression:UnknownKey','Unknown key: %s',key);
end
end
