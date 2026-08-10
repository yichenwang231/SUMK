function [outG0] = sumk(inXCell, inG0, sp, Zc)

maxIter = 25;
numView = length(inXCell);
n = size(inXCell{1},2);
thresh = 1e-3;
% initialize weights
alpha = ones(numView,1)/numView;

% initialize cluster indicator
F = inG0;
c = size(F,2);

% initialize cluster centroids
Mv = cell(numView,1);
% initialize permutation matrices
Pv = cell(numView,1);
for k = 1:numView
    Pv{k} = speye(n);
end

obj = zeros(maxIter,1);

for t = 1:maxIter
   
    % -------------------------------
    % Step 1: Update Mv
    
    for k = 1:numView
        M = F'*F  + eps * eye(c);
        N = inXCell{k}*Pv{k}*F;
        Mv{k} = N / M;
    end
    
    % -------------------------------
    % Step 2: Update F (common indicator) with weighted distances (除权)
    
    Dist = zeros(n,c);
    for k = 1:numView
        TempX = inXCell{k}*Pv{k};  
        Dist = Dist + pdist2(TempX', Mv{k}')/alpha(k);  % 除权
    end
    [~,ind] = min(Dist,[],2);
    F = ind2vec(ind', c)';
    
    % -------------------------------
    % Step 3: Update Pv (permutation matrices)
   
    for k = 1:numView
        if k == Zc
            continue;
        end
        % T = Mv{k}' * inXCell{k};       % c×n
        % A = T(ind, :);               % n×n (dense)
        
        T = Mv{k}' * inXCell{k};
        Pv{k} = solve_sumk(T, ind, sp);

       
        
    end
   
    % -------------------------------
    % % Step 4: Update alpha adaptivelytic
    
    h = zeros(numView,1);
    for k = 1:numView
        
        E = inXCell{k}*Pv{k} - Mv{k}*F';
        h(k) = sum(sum(E.^2));   % H_v = ||E||_F^2
    end
    
    alpha = sqrt(h) ./ sum( sqrt(h) );
    
    % -------------------------------
    % Step 5: Calculate objective with weights (除权)
    obj(t) = sum(h ./ alpha);
    
    if t > 1 && abs(obj(t-1)-obj(t)) < thresh
        break;
    end
    
end

outG0 = F;

end
