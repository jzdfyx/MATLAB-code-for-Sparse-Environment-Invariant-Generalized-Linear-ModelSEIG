function [envs,beta,support,Xtest,ytest] = generate_data(cfg,task)
% GENERATE_DATA  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% cfg.seed controls training data; cfg.test_seed independently controls logistic test data.
rng(cfg.seed,'twister');
support = 1:numel(cfg.beta_inv);
spurious = numel(support)+1; redundant = spurious+1:cfg.p;
beta = zeros(cfg.p,1); beta(support) = cfg.beta_inv(:);
if cfg.num_envs==3
    gammas = [2,3,5];  % Fixed coupling coefficients for the three environments in order.
else
    gammas = 2:6; gammas = gammas(randperm(5,cfg.num_envs));
end
envs.X = cell(cfg.num_envs,1); envs.y = cell(cfg.num_envs,1);
for e = 1:cfg.num_envs
    X = zeros(cfg.n_per_env,cfg.p);
    X(:,support) = randn(cfg.n_per_env,numel(support));
    z = X(:,support)*cfg.beta_inv(:);
    if strcmp(task,'linear')
        y = z+randn(cfg.n_per_env,1);
    else
        y = double(rand(cfg.n_per_env,1)<1./(1+exp(-z)));
    end
    X(:,spurious) = gammas(e)*y+randn(cfg.n_per_env,1);
    X(:,redundant) = randn(cfg.n_per_env,numel(redundant));
    envs.X{e} = X; envs.y{e} = y;
end
Xtest = []; ytest = [];
if strcmp(task,'logistic')
    rng(cfg.test_seed,'twister');
    Xtest = zeros(500,cfg.p);
    Xtest(:,support) = randn(500,numel(support));
    z = Xtest(:,support)*cfg.beta_inv(:);
    ytest = double(rand(500,1)<1./(1+exp(-z)));
    Xtest(:,spurious) = -2*ytest+randn(500,1);
    Xtest(:,redundant) = randn(500,numel(redundant));
end
end
