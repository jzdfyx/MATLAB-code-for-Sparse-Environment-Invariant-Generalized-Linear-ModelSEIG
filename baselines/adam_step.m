function [x,m,v] = adam_step(x,g,m,v,iteration,learning_rate)
% ADAM_STEP  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Adam with beta=(0.9,0.999), eps=1e-8 and no weight decay.
m = m+0.1*(g-m);
v = 0.999*v+0.001*(g.^2);
denominator = sqrt(v)/sqrt(1-0.999^iteration)+1e-8;
x = x-(learning_rate/(1-0.9^iteration))*(m./denominator);
end
