function out = coco_irm(envs,task,pars,initial,method)
% COCO_IRM  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% CoCo/IRMv1 with L1 soft-thresholding proximal updates and Armijo backtracking.
% Check F_k against F_(k-1) every iter_check iterations; return the last accepted point without averaging.
if ~isfield(pars,'show'); pars.show=false; end
if ~isfield(pars,'iter_check'); pars.iter_check=10; end
if ~isfield(pars,'tol'); pars.tol=5e-4; end
if ~isfield(pars,'print_check'); pars.print_check=200; end
if ~isfield(pars,'backtrack_factor'); pars.backtrack_factor=0.5; end
if ~isfield(pars,'backtrack_max'); pars.backtrack_max=40; end
if ~isfield(pars,'step_max'); pars.step_max=1; end
if ~isfield(pars,'armijo_sigma'); pars.armijo_sigma=1e-5; end
assert(ismember(method,{'CoCo','IRMv1'}),'method必须为CoCo或IRMv1。');
assert(pars.l1_alpha>=0 && pars.backtrack_factor>0 && pars.backtrack_factor<1, ...
    'L1系数必须非负，回溯缩放系数必须介于0和1之间。');
[envs,initial,pars.intercept_index] = intercept_design(envs,pars,initial);
% Use double precision to reduce rounding errors near the backtracking threshold.
for e = 1:numel(envs.X)
    envs.X{e} = double(envs.X{e});
    envs.y{e} = double(envs.y{e}(:));
end
theta = double(initial(:)); alpha = pars.l1_alpha;
step_weights = ones(size(theta));
if isfield(pars,'scale_step') && pars.scale_step
    % Diagonal scaling changes the direction and soft threshold only; backtracking uses the original objective.
    feature_scale = max(std(vertcat(envs.X{:}),0,1),1);
    step_weights = 1./(feature_scale(:).^2);
end
features = true(size(theta));
if ~isempty(pars.intercept_index); features(pars.intercept_index) = false; end
if strcmp(method,'CoCo'); step = pars.lrs; else; step = pars.lr; end
assert(step>0 && pars.step_max>0 && pars.backtrack_max>=1 && pars.max_iter>=1, ...
    '试探步长、回溯次数和最大迭代次数必须为正。');
initial_step = min(step,pars.step_max);
assert(isfinite(pars.armijo_sigma) && pars.armijo_sigma>0,'Armijo下降系数必须为有限正数。');
base_pars = pars; base_pars.l1_alpha = 0; % Handle L1 only through the proximal map, excluding it from the smooth gradient.
history = nan(pars.max_iter+1,1);
accepted_iterations = 0; total_backtracks = 0; last_step = NaN;
status = 'max_iter'; relative_decrease = NaN;
timer = tic;
[f,gradient,parts] = gradient_penalty(envs,theta,task,method,base_pars);
parts.l1 = alpha*sum(abs(theta(features)));
value = double(f)+parts.l1; initial_value = value; history(1) = value;
assert(isfinite(value) && all(isfinite(gradient)),'初始目标或梯度非有限，请检查数据与参数。');
for iteration = 1:pars.max_iter
    if iteration>1
        [~,gradient] = gradient_penalty(envs,theta,task,method,base_pars);
    end
    previous_value = value;
    accepted = false;
    step = initial_step;
    for trial = 1:pars.backtrack_max
        coordinate_step = step*step_weights;
        z = theta-coordinate_step.*gradient;
        candidate = z;
        candidate(features) = sign(z(features)).*max( ...
            abs(z(features))-alpha*coordinate_step(features),0);
        delta = candidate-theta;
        [candidate_f,~,candidate_parts] = gradient_penalty( ...
            envs,candidate,task,method,base_pars,false);
        candidate_parts.l1 = alpha*sum(abs(candidate(features)));
        candidate_value = double(candidate_f)+candidate_parts.l1;
        sufficient_decrease = (pars.armijo_sigma/2)*sum(delta.^2);
        if isfinite(candidate_value) && candidate_value<=previous_value-sufficient_decrease
            accepted = true;
            break;
        end
        step = step*pars.backtrack_factor;
        total_backtracks = total_backtracks+1;
    end
    if ~accepted
        status = 'line_search_failed';
        break; % Keep the previous accepted point and reject the increasing candidate.
    end
    theta = candidate; value = candidate_value; parts = candidate_parts;
    accepted_iterations = iteration; last_step = step; history(iteration+1) = value;
    relative_decrease = (previous_value-value)/(abs(previous_value)+1e-12);
    if pars.show && mod(iteration,pars.print_check)==0
        fprintf('%s-prox iter=%d, obj=%.9g, risk=%.6g, inv=%.6g, L1=%.6g, step=%.3e, nonzero=%d\n', ...
            method,iteration,value,parts.risk,parts.invariance,parts.l1,step,nnz(theta(features)));
    end
    if mod(iteration,pars.iter_check)==0 && relative_decrease>=0 && relative_decrease<pars.tol
        status = 'objective_tolerance';
        break;
    end
end
elapsed = toc(timer);
intercept = 0;
if ~isempty(pars.intercept_index); intercept = theta(pars.intercept_index); end
beta = theta(features);
if pars.show
    fprintf('%s-prox finished: iter=%d, obj=%.9g, status=%s, backtracks=%d\n', ...
        method,accepted_iterations,value,status,total_backtracks);
end
if strcmp(status,'line_search_failed')
    warning('coco_irm:LineSearchFailed', ...
        '%s回溯未找到下降步，返回最后接受点；这不代表已经收敛。',method);
end
out = struct('beta',beta,'intercept',intercept,'final_loss',value,'time',elapsed, ...
    'iter',accepted_iterations,'status',status,'solver','proximal_backtracking', ...
    'step',last_step,'backtracks',total_backtracks,'relative_decrease',relative_decrease, ...
    'initial_loss',initial_value,'obj_history',history(1:accepted_iterations+1), ...
    'objective_parts',parts);
end
