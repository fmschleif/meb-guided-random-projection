%%%%%%%%%%%%
%
% Algorithm to calculate the meb of a set of points (psd kernel function)
% with probabilistic sampling
%
%
% 
% IN:
%
% - fKPtr   - pointer to a kernel function e.g. fKPtr = @(X,Y)K(X,Y) - for a kernel matrix K
% - epsilon - eps of the minimum enclosing ball problem (MEB)
% - vDiags  - pre-calculated K(x,x) values for each x
% --- here only for shift invariant kernels ---
%
% OUT:
% - S - set of core set points 
% - R - radius of the core set
% - vAlpha - loadings of the QP solution for S
%
% Note:
% 
% implemented by Frank-M. Schleif <frank-michael.schleif@thws.de>
% 2026
%
%% 
function [S, R, vAlpha] = find_meb(fKPtr,epsilon,vDiags )
vDiags  = vDiags(:);
[n] = numel( vDiags );
iProbSampleSize = 1000;
% check input arguments
if(~exist('epsilon','var') || epsilon <= 0)% || epsilon > 1)
    epsilon = 0.1;   
end

fDissFull    = @(X,Y)max(0,bsxfun(@minus,bsxfun(@plus,vDiags(X),vDiags(Y)'),2*max(0,fKPtr(X,Y))));
fMEBDistance = @(vDiags,vAlpha,mK,mKSS)(vDiags' -2 * vAlpha' * mK + vAlpha' * mKSS * vAlpha);  
dTolerance   = (1+epsilon); % for the epsilon problem

% #########  init  #########
% pick random point xi and add to set
i = round(rand(1)*n);        % random index i
j = argmax(fDissFull(i,1:n)'); % take point furthest away (squared distance - does not matter here)
S = [i, j];
S = sort(S);
SFull = 1:n; 
SFull = SFull(SFull~=S(1) & SFull~=S(2));
Rold  = 0;
while( ~isempty(SFull) ) 
    [R, vAlpha]   = MinimalEnclosingBall(fKPtr, S );
    % clean up results to remove spurious points
    vCrispPts     = find(vAlpha>(min(1e-10,min(sort(vAlpha))+eps)));
    vAlpha        = vAlpha(vCrispPts);
    vAlpha        = vAlpha./sum(vAlpha);
    S             = S(vCrispPts);
    SFull         = setxor(1:n,S);
    % ---
    m             = length(SFull);
    vRandSampling = randsample(m,min(m,iProbSampleSize));
    mK            = fKPtr(S,SFull(vRandSampling));                           % kernel of core points to all out of radius points
    mKSS          = fKPtr(S,S);                                              % SFull is without S    
    vDistances    = sqrt(fMEBDistance(vDiags(SFull(vRandSampling)),vAlpha, mK, mKSS)); % get distances for MEB
    vOutOfRadius  = find(vDistances > dTolerance * R);                       % identify points out of MEB
    if(isempty(vOutOfRadius))                                                % if there are not to many it is still ok
         break;
    end     
    if(abs(Rold - R)<1e-6)
         numel(S)
         break;
    end     
    Rold = R;    
    [~,I]            = max(vDistances(vOutOfRadius));                        % largest point away - original core-set heuristic
    iNewCoreIndex    = SFull(vRandSampling(vOutOfRadius(I)));                % identify new coreset point   
    S                = [S, iNewCoreIndex];                                   % add to core-set
    S                = sort(S);
    SFull            = SFull(SFull~=iNewCoreIndex);                          % remove new added entry from SFull and all which are in the circle        
end


function [R,alphas] = MinimalEnclosingBall(K,S)
    mK = K(S,S);                                                                    
    N = size(mK,1);
    if(1)
        %opts = optimoptions('quadprog','Algorithm','active-set');
        alphas = quadprog(2*mK,-diag(mK),[],[], ones(1,N),1, zeros(N,1),ones(N,1), []);%, opts); 
    elseif(0)
        [~,alphas]=iqp(2*mK,-diag(mK),[-ones(1,N);ones(1,N);-diag(ones(N,1))],[1,1,zeros(1,N)]');
        alphas =-alphas;
    else
        [~,alphas]=iqp(2*mK,diag(mK),[-ones(1,N);ones(1,N);diag(ones(N,1))],[1,1,zeros(1,N)]');
    end    
    R = sqrt(alphas' * diag(mK) -alphas' * mK * alphas);                            
    
