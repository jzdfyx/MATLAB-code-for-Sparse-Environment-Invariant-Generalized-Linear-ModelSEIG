function [out,g,H] = least_squares(X,y,S1,S2,beta,key)
% LEAST_SQUARES  SEIG solver and loss evaluation.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
%
%  [loss,gT,H] = least_squares(X,y,T,[],beta,'joint')
%    loss              scalar least-squares value;
%    gT                gradient on index T;
%    H.grad(R)         gradient on any R from SAME residual;
%    H.mv(v,S,R)       Hessian(R,S)*v (matrix-free);
%    H.block(S,R)      Hessian(R,S) submatrix.
%
%  Original one-output keys 'loss', 'gradient', 'hessian' remain supbaselines.
%  For the 'hessian' key, S1 denotes columns and S2 denotes rows.

n = size(X,1);
y = y(:);

if nargin<6 || isempty(key)
    key = 'joint';
end

if strcmp(key,'hessian') 
    out = X(:,S2)'*X(:,S1)/n;
    g   = [];
    H   = [];
    return;
end

T = find(beta~=0);
if isempty(T)
    z = zeros(n,1);
else
    z = X(:,T)*beta(T);
end
r = z-y;

switch key
    case 'loss'
        out = (r'*r)/(2*n);
        g   = [];
        H   = [];
    case 'gradient'
        out = (r'*X)'/n;
        g   = [];
        H   = [];
    case 'joint'
        out     = (r'*r)/(2*n);
        g       = (r'*X(:,S1))'/n;
        H.grad  = @(R) (r'*X(:,R))'/n;
        H.mv    = @(v,S,R) ((X(:,S)*v(:))'*X(:,R))'/n;
        H.block = @(S,R) X(:,R)'*X(:,S)/n;
    otherwise
        error('least_squares:UnknownKey','Unknown key: %s',key);
end
end
