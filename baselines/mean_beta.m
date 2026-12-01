function beta = mean_beta(buffer,iteration,current)
% MEAN_BETA  Comparison estimators and shared experiment utilities.
% Companion code for Sparse Environment-Invariant Generalized Linear Model:
% From Statistics to Optimization.
% See README.md for entry points, parameters, dependencies and output files.
% Maintain the trailing average in chronological order without storing the full history.
window = size(buffer,2);
if iteration < window
    beta = current;
else
    position = mod(iteration-1,window)+1;
    order = [position+1:window,1:position];
    beta = mean(buffer(:,order),2);
end
end
