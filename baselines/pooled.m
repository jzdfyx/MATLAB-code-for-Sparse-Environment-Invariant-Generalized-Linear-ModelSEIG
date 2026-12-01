function out = pooled(envs,task,pars,initial)
% POOLED  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Separate five-fold CV from refitting; out.time measures the final fit only.
fit_intercept = isfield(pars,'fit_intercept') && pars.fit_intercept;
assert(~fit_intercept || strcmp(task,'linear'),'当前 Pooled 截距选项用于线性回归。');
X = vertcat(envs.X{:}); y = vertcat(envs.y{:});
n = size(X,1); p = size(X,2);
if nargin<4; initial = zeros(p,1); end
max_iter = [];
if isfield(pars,'max_iter'); max_iter = pars.max_iter; end
folds = zeros(n,1);
if strcmp(task,'linear')
    % Unshuffled KFold allocation; the first rem(n,5) folds receive one extra sample.
    first = 1;
    for k = 1:5
        count = floor(n/5)+(k<=mod(n,5));
        folds(first:first+count-1) = k; first = first+count;
    end
else
    % Unshuffled stratified folds with class-specific allocation.
    classes = unique(y,'stable');
    sorted_classes = [];
    for c = 1:numel(classes)
        sorted_classes = [sorted_classes; repmat(c,sum(y==classes(c)),1)]; %#ok<AGROW>
    end
    for c = 1:numel(classes)
        labels = [];
        for k = 1:5
            count = sum(sorted_classes(k:5:end)==c);
            labels = [labels;repmat(k,count,1)]; %#ok<AGROW>
        end
        folds(y==classes(c)) = labels;
    end
end
cv_timer = tic;
if isempty(pars.l1_alpha)
    if strcmp(task,'linear')
        if fit_intercept
            maximum = max(abs((X-mean(X,1))'*(y-mean(y))))/n;
        else
            maximum = max(abs(X'*y))/n;
        end
        grid = max(maximum,eps)*logspace(0,-3,50);
    else
        grid = logspace(-4,4,20);  % Candidate inverse regularization strengths C.
    end
    scores = zeros(5,numel(grid));
    for fold = 1:5
        train = folds~=fold; test = ~train;
        coefficients = initial;
        for j = 1:numel(grid)
            if strcmp(task,'linear')
                [coefficients,intercept] = fit_lasso(X(train,:),y(train),grid(j),coefficients,fit_intercept);
                scores(fold,j) = mean((y(test)-X(test,:)*coefficients-intercept).^2);
            else
                coefficients = fit_logistic(X(train,:),y(train),1/grid(j),coefficients,max_iter);
                scores(fold,j) = glm_eval(X(test,:),y(test),coefficients,task);
            end
        end
    end
    [~,best] = min(mean(scores,1));
    if strcmp(task,'linear'); alpha = grid(best); else; alpha = 1/grid(best); end
else
    alpha = pars.l1_alpha;
end
cv_elapsed = toc(cv_timer);
timer = tic;
if strcmp(task,'linear')
    [beta,intercept,iteration] = fit_lasso(X,y,alpha,initial,fit_intercept);
else
    [beta,iteration] = fit_logistic(X,y,alpha,initial,max_iter);
    intercept = 0;
end
elapsed = toc(timer);
if strcmp(task,'linear')
    fit_loss = mean((y-X*beta-intercept).^2);
    value = 0.5*fit_loss+alpha*sum(abs(beta));
else
    fit_loss = glm_eval(X,y,beta,task);
    value = n*fit_loss+alpha*sum(abs(beta));
end
out = struct('beta',beta,'final_loss',value,'time',elapsed,'iter',iteration, ...
    'alpha',alpha,'intercept',intercept,'cv_time',cv_elapsed,'fit_loss',fit_loss);
end
