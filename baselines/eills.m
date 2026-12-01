function out = eills(envs,task,pars,offset,init_a,init_b)
% EILLS  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
if ~isfield(pars,'show'); pars.show=false; end
% EILLS with two Gumbel draws and an optional ungated shared intercept; periodically check relative batch-objective changes.
% The logistic version extends the linear method; use the parameters configured by the entry script.
if ~isfield(pars,'iter_check'); pars.iter_check=50; end
if ~isfield(pars,'tol'); pars.tol=5e-4; end
if nargin<4; offset = -2; end  % Default gate-logit offset.
p = size(envs.X{1},2); E = numel(envs.X);
if nargin>=6 && ~isempty(init_b); b=single(init_b(:));
else; b = (2*rand(p,1,'single')-1)/sqrt(p); end
if nargin>=5 && ~isempty(init_a)
    logits = single(init_a(:));
else
    logits = (rand(p,1,'single')-0.5)*1e-5+single(offset);
end
[envs,b,intercept_index] = intercept_design(envs,pars,b);
for e = 1:E
    envs.X{e} = single(envs.X{e});
    envs.y{e} = single(envs.y{e}(:));
end
mb = zeros(size(b),'single'); vb = mb;
mg = zeros(p,1,'single'); vg = mg;
pointers = zeros(E,1);
tau = pars.t0; xs = cell(E,1); ys = cell(E,1);
previous_value = [];
timer = tic;
for iteration = 1:pars.max_iter
    if mod(iteration,100)==0; tau = max(pars.t1,tau*0.993); end
    for e = 1:E
        n = size(envs.X{e},1);
        % Reshuffle when fewer than one batch remains; sample without replacement within each pass.
        if pointers(e)+pars.batch_size>n
            order = randperm(n);
            envs.X{e} = envs.X{e}(order,:);
            envs.y{e} = envs.y{e}(order);
            pointers(e) = 0;
        end
        first = pointers(e)+1;
        last = min(n,pointers(e)+pars.batch_size);
        pointers(e) = pointers(e)+pars.batch_size;
        xs{e} = envs.X{e}(first:last,:); ys{e} = envs.y{e}(first:last);
    end
    U1 = rand(p,1,'single'); U2 = rand(p,1,'single');
    noise1 = -log(-log(U1+1e-20)+1e-20);
    noise2 = -log(-log(U2+1e-20)+1e-20);
    gate = 1./(1+exp(-(logits+noise1-noise2)/tau));
    if ~isempty(intercept_index); gate = [gate;single(1)]; end
    [value,gb,gg,fit,regularizer] = eills_objective(xs,ys,b,gate,task,pars.gamma,intercept_index);
    gl = gg(1:p).*gate(1:p).*(1-gate(1:p))/tau;
    [b,mb,vb] = adam_step(b,gb,mb,vb,iteration,pars.lr);
    [logits,mg,vg] = adam_step(logits,gl,mg,vg,iteration,pars.lr);
    if mod(iteration,pars.save_step)==0 && pars.show
        fprintf('EILLS iter=%d, batch_fit=%g, batch_reg=%g\n',iteration,fit,regularizer);
    end
    % Reuse the objective on the current random batch and gates, without a full-data evaluation.
    current_value = double(value);
    if mod(iteration,pars.iter_check)==0 && ~isempty(previous_value)
        relative_change = abs(current_value-previous_value)/(abs(previous_value)+1e-12);
        if relative_change<pars.tol
            break;
        end
    end
    previous_value = current_value;

end
elapsed = toc(timer);
% Recompute returned coefficients and the full-data objective at the final iterate, outside the timed fit.
saved_gate = 1./(1+exp(-min(max(logits,-30),30)));
if ~isempty(intercept_index); saved_gate = [saved_gate;single(1)]; end
beta = b.*saved_gate;
record_iter = iteration;
final_value = eills_objective(envs.X,envs.y,b,saved_gate,task,pars.gamma,intercept_index);
intercept = 0;
if ~isempty(intercept_index)
    intercept = double(beta(end)); beta = beta(1:end-1); saved_gate = saved_gate(1:end-1);
end
out = struct('beta',double(beta),'intercept',intercept,'gate',double(saved_gate),...
    'final_loss',double(final_value),'time',elapsed,'iter',iteration,'record_iter',record_iter);
end
