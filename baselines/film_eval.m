function [Q,g,state] = film_eval(envs,a,b,pars,func,mode,state)
% FILM_EVAL  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Joint FILM objective/gradient evaluation; reuse the caller's cache at an unchanged point.
% Omit state after changing a or b; no elementwise equality checks or explicit Hessian construction.
if nargin<7 || isempty(state)
    T = find(a~=0); p = numel(a); E = numel(envs.X);
    beta = zeros(p,1); beta(T) = a(T).*b(T);
    state.T = T; state.p = p; state.E = E;
    state.M = cell(E,1);
    Q = 0;
    for e = 1:E
        [loss,gT,Hops] = func(envs.X{e},envs.y{e},T,[],beta,'joint');
        state.M{e}.gT = gT;
        state.M{e}.Hops = Hops;
        u = a(T).*gT;
        if ~isempty(pars.intercept_index); u(T==pars.intercept_index) = 0; end
        Q = Q+loss+pars.lambda1*(u'*u);
    end
    state.Q = Q/E+pars.lambda2*sum(a(T).*(1-a(T)));
end
Q = state.Q;
g = [];
T = state.T; p = state.p; E = state.E;
switch mode
    case 'value'
        return;
    case 'a'
        g = zeros(p,1);
        for e = 1:E
            M = state.M{e};
            gL = M.Hops.grad(1:p);
            term = b.*gL;
            if ~isempty(T)
                u = a(T).*M.gT;
                if ~isempty(pars.intercept_index); u(T==pars.intercept_index) = 0; end
                hv = M.Hops.mv(a(T).*u,T,1:p);
                direct = zeros(p,1); direct(T) = M.gT.*u;
                term = term+2*pars.lambda1*(direct+b.*hv);
            end
            g = g+term;
        end
        g = g/E+pars.lambda2*(1-2*a);
        if ~isempty(pars.intercept_index); g(pars.intercept_index) = 0; end
    case 'b'
        g = zeros(p,1);
        if ~isempty(T)
            for e = 1:E
                M = state.M{e};
                u = a(T).*M.gT;
                if ~isempty(pars.intercept_index); u(T==pars.intercept_index) = 0; end
                hv = M.Hops.mv(a(T).*u,T,T);
                g(T) = g(T)+a(T).*M.gT+2*pars.lambda1*a(T).*hv;
            end
        end
        g = g/E;
    otherwise
        error('film_eval:UnknownMode','Unknown mode: %s',mode);
end
end
