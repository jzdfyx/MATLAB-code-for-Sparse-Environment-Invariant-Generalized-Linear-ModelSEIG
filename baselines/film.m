function out = film(envs,pars,a,b,func)
% FILM  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
if ~isfield(pars,'show'); pars.show=false; end
% FILM with joint evaluation and accepted-point caching; retain b-to-a updates and stopping rules.
[envs,b,pars.intercept_index] = intercept_design(envs,pars,b);
if ~isempty(pars.intercept_index); a = [a(:);1]; end
[Q,~,state] = film_eval(envs,a,b,pars,func,'value');
Qhist = zeros(pars.K+1,1); Qhist(1) = Q; previous = [];
timer = tic;
for iteration = 1:pars.K
    % Reuse the objective and cached predictions at the previous accepted point.
    [~,gb] = film_eval(envs,a,b,pars,func,'b',state);
    for trial = 0:19
        candidate = b-pars.alpha_b*pars.eta^trial*gb;
        [next,~,stateB] = film_eval(envs,a,candidate,pars,func,'value');
        if next-Q <= -0.5*pars.sigma*sum((candidate-b).^2); break; end
    end
    b = candidate;
    Q = next;

    % Evaluate the a gradient using residuals, probabilities and curvature at the accepted b candidate.
    [~,ga] = film_eval(envs,a,b,pars,func,'a',stateB);
    for trial = 0:24
        z = a-pars.alpha_a*pars.eta^trial*ga;
        clipped = min(max(z,0),1);
        score = z.^2-(z-clipped).^2;
        candidate = zeros(size(a));
        features = 1:numel(a);
        if ~isempty(pars.intercept_index)
            features(pars.intercept_index) = []; candidate(pars.intercept_index) = 1;
        end
        if pars.s>0 && pars.s<=numel(features)
            [~,order] = maxk(score(features),pars.s); T = features(order);
            candidate(T) = clipped(T);
        end
        [next,~,stateA] = film_eval(envs,candidate,b,pars,func,'value');
        if next-Q <= -0.5*pars.sigma*sum((candidate-a).^2); break; end
    end
    a = candidate;
    Q = next;
    state = stateA;
    Qhist(iteration+1) = Q;
    beta = a.*b;
    if mod(iteration,pars.iter_check)==0
        if pars.show; fprintf('FILM iter=%d, Q=%g, support=%d\n',iteration,Q,nnz(a)-nnz(a(pars.intercept_index))); end
        if ~isempty(previous) && norm(beta-previous)/(norm(previous)+1e-12)<pars.tol
            break;
        end
        previous = beta;
    end
end
elapsed = toc(timer);
out = struct('beta',a.*b,'final_loss',Q,'time',elapsed,'iter',iteration, ...
    'Qhist',Qhist(1:iteration+1),'a',a,'b',b,'intercept',0);
if ~isempty(pars.intercept_index)
    out.intercept = b(end); out.beta = out.beta(1:end-1);
    out.a = a(1:end-1); out.b = b(1:end-1);
end
end
