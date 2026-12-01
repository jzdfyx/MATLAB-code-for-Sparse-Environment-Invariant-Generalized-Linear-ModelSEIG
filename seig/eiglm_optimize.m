function Out = eiglm_optimize(envs,funcF,pars)
% EIGLM_OPTIMIZE  SEIG solver and loss evaluation.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
%  pars.fit_intercept optionally adds a free, always-on intercept coordinate;
%  its default is false, preserving existing no-intercept callers.
%  pars.binary_tol controls only the binary-penalty stopping threshold;
%  default 1e-12 preserves the original criterion and mu updates are unchanged.
%  The numerical parameters, b->a->mu order, backtracking rules and
%  The objective, gradients and Hessian-vector products reuse the same
%  environment evaluation at each (a,b) point.
%
%  Out = eiglm_optimize(envs,@least_squares,pars)
%  Out = eiglm_optimize(envs,@logistic_regression,pars)
%
%  NOTE: As in the uploaded original, a failed Armijo search uses its last
%  trial point. No new stopping or parameter-adaptation rule is introduced.

warning off;
t0 = tic;

if nargin<2
    disp('No enough inputs. No problem will be solved!');
    Out = [];
    return;
end
if nargin<3
    pars = [];
end

p       = size(envs.X{1},2);
pars    = setparameters(p,pars);
[envs,pars.b0,pars.intercept_index] = intercept_design(envs,pars,pars.b0);
if ~isempty(pars.intercept_index); pars.a0 = [pars.a0;1]; end
p = size(envs.X{1},2);
P       = make_problem(envs,funcF);
a       = pars.a0;
b       = pars.b0;

Qhist   = zeros(pars.K+1,1);
[Qcur,~,state] = eiglm_eval(P,a,b,pars,'value',[]);
Qhist(1) = Qcur;
beta_old = zeros(p,1);
flag     = 0;

if pars.show
    fprintf(' Start to run EIGLM alternating minimization\n');
    fprintf(' --------------------------------------------------------------------\n');
    fprintf(' Iter     Objective     RelErr         mu         Binary    Sparsity \n');
    fprintf(' --------------------------------------------------------------------\n');
end

%% Main loop: ORIGINAL order b -> a -> mu.
for iter = 1:pars.K

    % Step 1. Gradient b from cached residuals/curvature weights.
    [Qcur,gb]        = eiglm_eval(P,a,b,pars,'b',state);
    [b,Qab,stateB]   = update_b(P,a,b,gb,Qcur,pars);

    % Step 2. Gradient a from accepted b-trial; no second prediction.
    [~,ga]           = eiglm_eval(P,a,b,pars,'a',stateB);
    [a,Qan,stateA]   = update_a(P,a,b,ga,Qab,pars);

    % Same Q history convention as original: record before mu update.
    Qcur             = Qan;
    Qhist(iter+1)    = Qcur;
    phival           = stateA.phi;

    % Step 3. ORIGINAL mu update (based on Qab-Qan).
    if mod(iter,pars.k0)==0 && phival>pars.eps_mu
        delta        = Qab-Qan;
        inc          = pars.nu*delta/(2*phival+pars.eps_mu);
        inc          = min((pars.r-1)*pars.mu,1e-3+max(inc,0));
        pars.mu      = pars.mu+inc;  
        %pars.mu     = pars.r*pars.mu;
    end

    % Reuse the accepted candidate in the next iteration.
    % Mu only changes the scalar penalty; the GLM state is unchanged.
    state = stateA;

    % Step 4. ORIGINAL periodic relative-beta stopping rule.
    beta   = a.*b;
    relerr = norm(beta-beta_old)/(norm(beta_old)+1e-12);
    if ~isempty(beta_old)
        relerr = norm(beta-beta_old)/(norm(beta_old)+1e-12);
    end

    if pars.show && (mod(iter,pars.iter_check)==0 || iter < pars.iter_check)
        fprintf('%4d      %8.2e     %8.2e     %8.2e     %8.2e    %4d \n', ...
                iter,Qcur,relerr,pars.mu,phival,nnz(beta)-nnz(beta(pars.intercept_index)));
    end

    if ~isempty(beta_old) && relerr<pars.tol && phival<pars.binary_tol 
        if  norm(a(setdiff(1:numel(a),pars.intercept_index)))>0
            break;
        else
            % pars.mu = pars.mu/1.1; 
            % [~,T]   = mink(ga,pars.s,'ComparisonMethod','abs'); 
            % a(T)    = rand(pars.s,1); 
            a     = rand(p,1); 
        end
    end    

    if relerr<pars.tol/10 && phival>1e-12 && iter-flag>20
        pars.mu = pars.mu*10; 
        flag    = iter; 
    end
   
    beta_old = beta;
end

if pars.show &&  mod(iter,pars.iter_check)~=0  
    fprintf('%4d      %8.2e     %8.2e     %8.2e     %8.2e    %4d \n', ...
            iter,Qcur,relerr,pars.mu,phival,nnz(a)-nnz(a(pars.intercept_index)));
end

%% Output: same public fields and same fixed-mu=0.01 ranking score.
Out.time       = toc(t0);
Out.iter       = iter;
Out.a          = a;
Out.b          = b;
Out.beta       = beta;
Out.sparsity   = nnz(beta);
Out.Qhist      = Qhist(1:iter+1);
Out.obj        = state.H+0.01*state.phi;
Out.final_loss = Out.obj;
Out.intercept = 0;
if ~isempty(pars.intercept_index)
    Out.intercept = beta(end);
    Out.beta = beta(1:end-1); Out.a = a(1:end-1); Out.b = b(1:end-1);
    Out.sparsity = nnz(Out.beta);
end

if pars.show
    fprintf(' --------------------------------------------------------------------\n');
    fprintf(' EIGLM finished: iter=%d, time=%.3f sec\n',Out.iter,Out.time);
end
end


function P = make_problem(envs,funcF)
%  The joint GLM model evaluates loss, score on T, and a Hessian operator
%  from ONE prediction. Heavy full gradients/Hessian products are lazy.

P.E     = numel(envs.X);
P.p     = size(envs.X{1},2);
P.model = cell(P.E,1);

for e = 1:P.E
    X = envs.X{e};
    y = envs.y{e};
    P.model{e} = @(beta,T) funcF(X,y,T,[],beta,'joint');
end
end


function [Q,g,state] = eiglm_eval(P,a,b,pars,mode,state)
%EIGLM_EVAL  Joint objective/partial gradient and reusable GLM state.
%
%  In each environment, [loss,gT,Hops] is evaluated just once.
%  Hops.grad(R) returns requested gradient coordinates using cached residual;
%  Hops.mv(v,S,R) returns Hessian(S rows R, columns S)*v without forming
%  a dense p-by-p Hessian; Hops.block(S,R) exposes a Hessian submatrix.
%
%  mode='value': only objective + state; 'a' or 'b': corresponding gradient.
%  Passing the state of the SAME (a,b) skips all GLM reevaluation.

if nargin<6 || isempty(state)
    T          = find(a~=0);
    p          = P.p;
    beta       = zeros(p,1);
    beta(T)    = a(T).*b(T);
    state.T    = T;
    state.beta = beta;
    state.M    = cell(P.E,1);

    lossSum    = 0;
    invSum     = 0;

    for e = 1:P.E
        [loss,gT,Hops]  = P.model{e}(beta,T);
        state.M{e}.gT   = gT;
        state.M{e}.Hops = Hops;
        lossSum         = lossSum+loss;
        u               = a(T).*gT;
        if ~isempty(pars.intercept_index); u(T==pars.intercept_index) = 0; end
        invSum          = invSum+(u'*u);
    end

    state.H   = lossSum/P.E + pars.l1*invSum/P.E ...
              + pars.l2*sum(((1-a).*b).^2);
    state.phi = phi_fun(a(T));
end

Q = state.H+pars.mu*state.phi;
g = [];

switch mode
    case 'value'
        return;

    case 'a'
        g = -2*pars.l2*(1-a).*(b.^2);
        T = state.T;

        for e = 1:P.E
            M       = state.M{e};
            gFull   = M.Hops.grad(1:P.p);
            term    = b.*gFull;

            if ~isempty(T)
                u      = a(T).*M.gT;
                if ~isempty(pars.intercept_index); u(T==pars.intercept_index) = 0; end
                d      = a(T).*u;
                hvFull = M.Hops.mv(d,T,1:P.p);
                direct = zeros(P.p,1);
                direct(T) = M.gT.*u;
                term   = term+2*pars.l1*(direct+b.*hvFull);
            end

            g = g+term/P.E;
        end
        if ~isempty(pars.intercept_index); g(pars.intercept_index) = 0; end

    case 'b'
        T = state.T;
        g = 2*pars.l2*((1-a).^2).*b;

        if ~isempty(T)
            for e = 1:P.E
                M      = state.M{e};
                u      = a(T).*M.gT;
                if ~isempty(pars.intercept_index); u(T==pars.intercept_index) = 0; end
                d      = a(T).*u;
                hvT    = M.Hops.mv(d,T,T);
                g(T)   = g(T)+(a(T).*M.gT+2*pars.l1*a(T).*hvT)/P.E;
            end
        end

    otherwise
        error('eiglm_eval:UnknownMode','Unknown mode: %s',mode);
end
end


function [anew,Qnew,stateNew] = update_a(P,a,b,ga,Qcur,pars)
    %UPDATE_A  Original 25-trial Top-s proximal Armijo search.
    %  A failed search keeps the LAST trial, exactly as in the original.
    
    anew     = a;
    Qnew     = Qcur;
    stateNew = [];
    
    for i = 0:(pars.ia-1)
        step = pars.a0_a*(pars.eta_a^i);
        cand = prox_top(a-step*ga,step,pars);
        [fnew,~,trialState] = eiglm_eval(P,cand,b,pars,'value',[]);
        gap  = norm(cand-a)^2;
    
        anew     = cand;
        Qnew     = fnew;
        stateNew = trialState;
    
        if fnew<=Qcur-(pars.sa/2)*gap
            break;
        end
    end

end


function [bnew,Qnew,stateNew] = update_b(P,a,b,gb,Qcur,pars)
    %UPDATE_B  Original 20-trial gradient Armijo search.
    %  A failed search keeps the LAST trial, exactly as in the original.
    
    bnew     = b;
    Qnew     = Qcur;
    stateNew = [];
    
    for i = 0:(pars.ib-1)
        step = pars.a0_b*(pars.eta_b^i);
        cand = b-step*gb;
        [fnew,~,trialState] = eiglm_eval(P,a,cand,pars,'value',[]);
        gap  = norm(cand-b)^2;
    
        bnew     = cand;
        Qnew     = fnew;
        stateNew = trialState;
    
        if fnew<=Qcur-(pars.sb/2)*gap
            break;
        end
    end
 
end


function a = prox_top(z,t,pars)
    %PROX_TOP  Unchanged Top-s selection and SPF prox.
    a = zeros(length(z),1);
    features = 1:length(z);
    if ~isempty(pars.intercept_index)
        features(pars.intercept_index) = []; a(pars.intercept_index) = 1;
    end
    if pars.s<=0 || pars.s>numel(features); return; end
    [~,order] = maxk(z(features),pars.s); T = features(order);
    a(T) = prox_phi(z(T),t*pars.mu);
end


function val = phi_fun(x)
    %PHI_FUN  Original sharp-peak penalty.
    I1  = (x<=0.5);
    I2  = ~I1;
    val = sum(((2*x(I1)+5).^2-25)/20) ...
        + sum(((2*x(I2)-7).^2-25)/20);
end


function x = prox_phi(z,tau)
    %PROX_PHI  Original closed-form sharp-peak proximal map.
    x = zeros(size(z));
    if tau<0
        error('tau must be a positive scalar.');
    elseif tau>=0.5
        x(z>=0.5) = 1;
    else
        den   = 5+2*tau;
        I1    = (z>tau & z<=0.5);
        I2    = (z>0.5 & z<1-tau);
        x(I1) = (5/den)*z(I1)-5*tau/den;
        x(I2) = (5/den)*z(I2)+7*tau/den;
        x(z>=1-tau) = 1;
    end
end


function pars = setparameters(p,pars)
%SETPARAMETERS  Original defaults and initialization; DO NOT modify.
if isempty(pars)
    pars = struct();
end
if ~isfield(pars,'l1');         pars.l1 = 50; end
if ~isfield(pars,'l2');         pars.l2 = 1e-5; end
if ~isfield(pars,'mu');         pars.mu = 1e-3; end
if ~isfield(pars,'a0_a');       pars.a0_a = 1; end
if ~isfield(pars,'eta_a');      pars.eta_a = 0.5; end
if ~isfield(pars,'sa');         pars.sa = 1e-8; end
if ~isfield(pars,'ia');         pars.ia = 20; end
if ~isfield(pars,'a0_b');       pars.a0_b = 10; end
if ~isfield(pars,'eta_b');      pars.eta_b = 0.5; end
if ~isfield(pars,'ib');         pars.ib = 25; end
if ~isfield(pars,'sb');         pars.sb = 1e-6; end

if ~isfield(pars,'K');          pars.K = 300; end
if ~isfield(pars,'tol');        pars.tol = 1e-4; end
if ~isfield(pars,'binary_tol'); pars.binary_tol = 1e-12; end
if ~isfield(pars,'iter_check'); pars.iter_check = 10; end
if ~isfield(pars,'s');          pars.s = 6; end
if ~isfield(pars,'k0');         pars.k0 = 10; end
if ~isfield(pars,'r');          pars.r = 1.25; end
if ~isfield(pars,'eps_mu');     pars.eps_mu = 1e-8; end
if ~isfield(pars,'nu');         pars.nu = 1; end
if ~isfield(pars,'show');       pars.show = false; end
if ~isfield(pars,'a0')
    pars.a0 = ones(p,1);
else
    pars.a0 = pars.a0(:);
end
if ~isfield(pars,'b0')
    pars.b0 = zeros(p,1);
else
    pars.b0 = pars.b0(:);
end
if length(pars.a0)~=p || length(pars.b0)~=p
    error('eiglm_optimize:BadInitialization', ...
          'pars.a0 and pars.b0 must both have length p.');
end
end
