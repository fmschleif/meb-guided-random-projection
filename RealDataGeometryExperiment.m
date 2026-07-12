function Res = RealDataGeometryExperiment(X,L,dataName,geometryKind,opts)
%REALDATAGEOMETRYEXPERIMENT Compact real-data Euclidean/RBF RP experiment.
%
% The MEB estimate is computed in the selected geometry. Prediction and
% distance-distortion curves are then evaluated after sparse ternary
% Johnson-Lindenstrauss random projection. For the RBF case, the kernel geometry is represented explicitly
% by random Fourier features for RP, while the MEB itself uses the exact lazy
% RBF kernel.
%
% Required external dependency: find_meb from the argmaxmin directory.

if nargin < 5 || isempty(opts), opts = struct(); end
opts = setDefaultOpts(opts);

if ~isempty(opts.rngSeed)
    rng(opts.rngSeed,'twister');
end

addpath('argmaxmin/')

[X,L,prepInfo] = prepareData(X,L);
[n,dimD] = size(X);

if n < 2
    error('After preprocessing, fewer than two samples remain.');
end
if dimD < 1
    error('After preprocessing, no usable features remain.');
end
if numel(unique(L)) < 2
    error('At least two classes are required.');
end

% Unsupervised standardisation of the representation used for MEB/RP.
if opts.standardize
    mu = mean(X,1);
    sd = std(X,0,1);
    sd(sd==0) = 1;
    X0 = bsxfun(@rdivide,bsxfun(@minus,X,mu),sd);
else
    X0 = X;
end

% Geometry-specific representation and MEB kernel.
sigma = NaN;
gamma = NaN;

switch lower(geometryKind)
    case {'euc','euclidean','linear'}
        geomName = 'Euclidean';
        Z = X0;
        featDim = size(Z,2);
        fKPtr = @(I,J) X0(I,:) * X0(J,:)';
        vDiags = sum(X0.^2,2)';

    case {'rbf','gaussian'}
        geomName = 'RBF';
        if isempty(opts.sigma) || isnan(opts.sigma)
            sigma = estimateMedianSigma(X0,opts.sigmaSubsample);
        else
            sigma = opts.sigma;
        end
        gamma = 1.0/(2*sigma^2);
        Z = randomFourierFeatures(X0,opts.rffDim,gamma,opts.rffSeed);
        featDim = size(Z,2);
        fKPtr = @(I,J) exp(-gamma .* sqdistRows(X0(I,:),X0(J,:)));
        vDiags = ones(1,n);

    otherwise
        error('Unknown geometryKind=%s. Use ''euclidean'' or ''rbf''.',geometryKind);
end

% MEB estimate in the selected geometry.
[S,mebRadius,vAlphas] = find_meb(fKPtr,opts.epsilon,vDiags);
kMEB = numel(S);

% Spectral reference estimate in the explicit representation. This can be
% costly for very large datasets, therefore it is computed only once and can
% be disabled via opts.computeSpectral=false.
if opts.computeSpectral
    kSpec = spectralEstimate(Z,opts.spectralEnergy,opts.maxSpectralRows);
else
    kSpec = NaN;
end

% Target dimensions for random projection.
kUpper = min(featDim,opts.kMax);
kUpper = max(kUpper,1);
kMEBeval = min(max(kMEB,1),kUpper);
if isnan(kSpec)
    kSpeceval = NaN;
else
    kSpeceval = min(max(kSpec,1),kUpper);
end

base = [1 2 3 4 5 8 12 16 24 32 48 64 96 128 192 256 384 512 768 1024 1536 2048];
base = base(base <= kUpper);
nearMEB = unique(round(kMEBeval .* [0.5 0.75 1.0 1.25 1.5 2.0]));
if isnan(kSpeceval)
    nearSpec = [];
else
    nearSpec = unique(round(kSpeceval .* [0.5 0.75 1.0 1.25 1.5 2.0]));
end
k_list = unique([1 base nearMEB nearSpec kUpper]);
k_list = k_list(k_list >= 1 & k_list <= kUpper);
k_list = unique(k_list(:))';

% Fixed CV folds and fixed distance subset.
foldId = makeStratifiedFolds(L,min(opts.nFolds,n));
idxDist = chooseSubset(n,opts.maxDistancePoints);
Zref = Z(idxDist,:);
Dhigh = pdist(Zref,'euclidean');

% Full-space baseline in the explicit representation. The standard
% deviation is computed over CV folds, because there is no RP randomness.
[fullScore,fullScoreStd] = evaluateCentroidCV(Z,L,foldId,[],opts.score);

score_runs = zeros(numel(k_list),opts.nRuns);
dist_runs = zeros(numel(k_list),opts.nRuns);

% Projection curves for the representative figure. By default this is the
% ordinary one-block projection. If opts.rpBlocksPlot is set to 5, the curve
% shows the effective dimension of a five-block representation.
for ii = 1:numel(k_list)
    k = k_list(ii);
    for rr = 1:opts.nRuns
        RP = makeBlockRPMatrix(featDim,k,opts.rpBlocksPlot,opts);

        score_runs(ii,rr) = evaluateCentroidCV(Z,L,foldId,RP,opts.score);

        Zlow = Zref * RP;
        Dlow = pdist(Zlow,'euclidean');
        relErr = abs(Dlow - Dhigh) ./ (max(Dlow,Dhigh) + 1e-12);
        dist_runs(ii,rr) = median(relErr);
    end
end

score_mean = mean(score_runs,2);
score_std  = std(score_runs,0,2);
dist_mean  = mean(dist_runs,2);
dist_std   = std(dist_runs,0,2);
k_plot_list = opts.rpBlocksPlot .* k_list;

% Explicit table evaluations. These are independent of the plotting option
% and always include both B=1 and B=5 at the MEB base scale.
mebWithinTestRange = (kMEB <= kUpper);
[scoreAtMEBMean,scoreAtMEBStd,distAtMEB,distAtMEBStd] = ...
    evaluateProjectionRepeats(Z,L,foldId,Zref,Dhigh,featDim,kMEBeval,1,opts);
[scoreAt5MEBMean,scoreAt5MEBStd,distAt5MEB,distAt5MEBStd] = ...
    evaluateProjectionRepeats(Z,L,foldId,Zref,Dhigh,featDim,kMEBeval,5,opts);
retAtMEB = scoreAtMEBMean / max(fullScore,eps);
retAt5MEB = scoreAt5MEBMean / max(fullScore,eps);

% Score at spectral estimate, evaluated at the nearest tested k and with a
% one-block projection. The spectral reference is intentionally conservative
% and is not repeated as a multi-sketch representation.
if isnan(kSpec)
    kSpecEval = NaN;
    scoreAtSpecMean = NaN;
    scoreAtSpecStd = NaN;
    retAtSpec = NaN;
    distAtSpec = NaN;
    distAtSpecStd = NaN;
else
    kSpecEval = min(max(kSpec,1),kUpper);
    [scoreAtSpecMean,scoreAtSpecStd,distAtSpec,distAtSpecStd] = ...
        evaluateProjectionRepeats(Z,L,foldId,Zref,Dhigh,featDim,kSpecEval,1,opts);
    retAtSpec = scoreAtSpecMean / max(fullScore,eps);
end

% Performance-safe dimension.
safeIdx = find(score_mean >= opts.safePerfFrac * fullScore,1,'first');
if isempty(safeIdx)
    kSafe = max(k_plot_list);
    safeReached = false;
else
    kSafe = k_plot_list(safeIdx);
    safeReached = true;
end
safeOverMEB = kSafe / max(kMEB,1);

% Distortion-safe dimension, purely geometric validation.
deltaIdx = find(dist_mean <= opts.distortionThreshold,1,'first');
if isempty(deltaIdx)
    kDelta = max(k_plot_list);
    deltaReached = false;
else
    kDelta = k_plot_list(deltaIdx);
    deltaReached = true;
end
deltaOverMEB = kDelta / max(kMEB,1);

Res = struct();
Res.dataName = dataName;
Res.geomName = geomName;
Res.N = n;
Res.dimD = dimD;
Res.featDim = featDim;
Res.nClasses = numel(unique(L));
Res.k_list = k_list;
Res.k_plot_list = k_plot_list;
Res.rpBlocksPlot = opts.rpBlocksPlot;
Res.score_mean = score_mean;
Res.score_std = score_std;
Res.dist_mean = dist_mean;
Res.dist_std = dist_std;
Res.fullScore = fullScore;
Res.fullScoreStd = fullScoreStd;
Res.k_meb = kMEB;
Res.k_meb_eval = kMEBeval;
Res.mebWithinTestRange = mebWithinTestRange;
Res.k_spec = kSpec;
Res.k_spec_eval = kSpecEval;
Res.scoreAtMEBMean = scoreAtMEBMean;
Res.scoreAtMEBStd = scoreAtMEBStd;
Res.scoreAt5MEBMean = scoreAt5MEBMean;
Res.scoreAt5MEBStd = scoreAt5MEBStd;
Res.retAt5MEB = retAt5MEB;
Res.distAt5MEB = distAt5MEB;
Res.distAt5MEBStd = distAt5MEBStd;
Res.scoreAtSpecMean = scoreAtSpecMean;
Res.scoreAtSpecStd = scoreAtSpecStd;
Res.retAtSpec = retAtSpec;
Res.distAtSpec = distAtSpec;
Res.distAtSpecStd = distAtSpecStd;
Res.k_safe = kSafe;
Res.safeReached = safeReached;
Res.safeOverMEB = safeOverMEB;
Res.retAtMEB = retAtMEB;
Res.distAtMEB = distAtMEB;
Res.distAtMEBStd = distAtMEBStd;
Res.k_delta = kDelta;
Res.deltaReached = deltaReached;
Res.deltaOverMEB = deltaOverMEB;
Res.mebRadius = mebRadius;
Res.coreSet = S;
Res.coreSetAlphas = vAlphas;
Res.sigma = sigma;
Res.gamma = gamma;
Res.foldId = foldId;
Res.idxDist = idxDist;
Res.prepInfo = prepInfo;
Res.opts = opts;
end

function opts = setDefaultOpts(opts)
if ~isfield(opts,'epsilon'),             opts.epsilon = 0.01; end
if ~isfield(opts,'nRuns'),               opts.nRuns = 5; end
if ~isfield(opts,'nFolds'),              opts.nFolds = 5; end
if ~isfield(opts,'score'),               opts.score = 'balancedAccuracy'; end
if ~isfield(opts,'standardize'),         opts.standardize = true; end
if ~isfield(opts,'rngSeed'),             opts.rngSeed = 1; end
if ~isfield(opts,'rffSeed'),             opts.rffSeed = 17; end
if ~isfield(opts,'rffDim'),              opts.rffDim = 512; end
if ~isfield(opts,'sigma'),               opts.sigma = NaN; end
if ~isfield(opts,'sigmaSubsample'),      opts.sigmaSubsample = 1500; end
if ~isfield(opts,'maxDistancePoints'),   opts.maxDistancePoints = 800; end
if ~isfield(opts,'maxSpectralRows'),     opts.maxSpectralRows = 2000; end
if ~isfield(opts,'computeSpectral'),     opts.computeSpectral = true; end
if ~isfield(opts,'spectralEnergy'),      opts.spectralEnergy = 0.95; end
if ~isfield(opts,'safePerfFrac'),        opts.safePerfFrac = 0.95; end
if ~isfield(opts,'distortionThreshold'), opts.distortionThreshold = 0.10; end
if ~isfield(opts,'kMax'),                opts.kMax = 512; end
if ~isfield(opts,'rpDistribution'),      opts.rpDistribution = 'achlioptas'; end
if ~isfield(opts,'rpBlocksPlot'),        opts.rpBlocksPlot = 1; end
if ~isfield(opts,'rpBlocksTable'),       opts.rpBlocksTable = [1 5]; end
end

function [X,L,prepInfo] = prepareData(X,L)
X = double(full(X));
L = L(:);
prepInfo = struct();
prepInfo.N_original = size(X,1);
prepInfo.d_original = size(X,2);

if size(X,1) ~= numel(L)
    error('X and L have inconsistent numbers of samples.');
end

if isnumeric(L) || islogical(L)
    labelGood = isfinite(double(L));
else
    L = string(L);
    labelGood = ~ismissing(L);
end

rowGood = all(isfinite(X),2) & labelGood;
X = X(rowGood,:);
L = L(rowGood);
prepInfo.nRowsRemoved = sum(~rowGood);

[rawClasses,~,L] = unique(L);
prepInfo.rawClasses = rawClasses;

colGood = all(isfinite(X),1);
X = X(:,colGood);
prepInfo.nNonFiniteColsRemoved = sum(~colGood);

colStd = std(X,0,1);
colGood2 = colStd > 0;
X = X(:,colGood2);
prepInfo.nConstantColsRemoved = sum(~colGood2);
end

function idx = chooseSubset(n,maxPoints)
if n > maxPoints
    idx = randperm(n,maxPoints)';
else
    idx = (1:n)';
end
end

function sigma = estimateMedianSigma(X,maxPoints)
idx = chooseSubset(size(X,1),maxPoints);
Xs = X(idx,:);
D = pdist(Xs,'euclidean');
D = D(D > 0 & isfinite(D));
if isempty(D)
    sigma = 1;
else
    sigma = median(D);
end
sigma = max(sigma,eps);
end

function Z = randomFourierFeatures(X,D,gamma,seed)
oldState = rng;
rng(seed,'twister');
d = size(X,2);
W = sqrt(2*gamma) .* randn(d,D);
b = 2*pi*rand(1,D);
Z = sqrt(2/D) .* cos(bsxfun(@plus,X*W,b));
rng(oldState);
end

function D2 = sqdistRows(A,B)
D2 = bsxfun(@plus,sum(A.^2,2),sum(B.^2,2)') - 2*(A*B');
D2(D2 < 0) = 0;
end

function kSpec = spectralEstimate(Z,energyFrac,maxRows)
idx = chooseSubset(size(Z,1),maxRows);
Zs = Z(idx,:);
Zs = bsxfun(@minus,Zs,mean(Zs,1));
if isempty(Zs) || all(Zs(:) == 0)
    kSpec = 1;
    return
end

% Compute the non-zero eigenvalue spectrum using the smaller of the
% covariance and Gram matrices. This is usually cheaper than a full SVD for
% high-dimensional datasets such as Gisette.
[n,p] = size(Zs);
if p <= n
    C = (Zs' * Zs) ./ max(n-1,1);
else
    C = (Zs * Zs') ./ max(n-1,1);
end
ev = eig((C+C')/2);
ev = sort(real(ev),'descend');
ev = ev(ev > max(ev)*1e-12);
if isempty(ev) || sum(ev) <= 0
    kSpec = 1;
else
    kSpec = find(cumsum(ev)./sum(ev) >= energyFrac,1,'first');
end
if isempty(kSpec), kSpec = numel(ev); end
end

function foldId = makeStratifiedFolds(L,nFolds)
classes = unique(L);
n = numel(L);
foldId = zeros(n,1);
for cc = 1:numel(classes)
    idx = find(L == classes(cc));
    idx = idx(randperm(numel(idx)));
    for jj = 1:numel(idx)
        foldId(idx(jj)) = mod(jj-1,nFolds) + 1;
    end
end
emptyFolds = setdiff(1:nFolds,unique(foldId));
for ii = 1:numel(emptyFolds)
    counts = histcounts(foldId,0.5:1:(nFolds+0.5));
    [~,largestFold] = max(counts);
    moveIdx = find(foldId == largestFold,1,'first');
    foldId(moveIdx) = emptyFolds(ii);
end
end


function [scoreMean,scoreStd,distMean,distStd] = evaluateProjectionRepeats(Z,L,foldId,Zref,Dhigh,featDim,kBase,B,opts)
if isnan(kBase) || kBase < 1
    scoreMean = NaN;
    scoreStd = NaN;
    distMean = NaN;
    distStd = NaN;
    return
end
kBase = max(1,round(kBase));
B = max(1,round(B));
scores = zeros(opts.nRuns,1);
dists = zeros(opts.nRuns,1);
for rr = 1:opts.nRuns
    RP = makeBlockRPMatrix(featDim,kBase,B,opts);
    scores(rr) = evaluateCentroidCV(Z,L,foldId,RP,opts.score);
    Zlow = Zref * RP;
    Dlow = pdist(Zlow,'euclidean');
    relErr = abs(Dlow - Dhigh) ./ (max(Dlow,Dhigh) + 1e-12);
    dists(rr) = median(relErr);
end
scoreMean = mean(scores);
scoreStd = std(scores,0,1);
distMean = mean(dists);
distStd = std(dists,0,1);
end

function RP = makeBlockRPMatrix(D,k,B,opts)
B = max(1,round(B));
k = max(1,round(k));
RP = zeros(D,B*k);
for bb = 1:B
    cols = (bb-1)*k + (1:k);
    RP(:,cols) = makeRPMatrix(D,k,opts) ./ sqrt(B);
end
end

function RP = makeRPMatrix(D,k,opts)
if ~isfield(opts,'rpDistribution') || isempty(opts.rpDistribution)
    opts.rpDistribution = 'achlioptas';
end
switch lower(opts.rpDistribution)
    case {'achlioptas','sparse','sparse_ternary','ternary'}
        U = rand(D,k);
        RP = zeros(D,k);
        RP(U < 1/6) =  sqrt(3/k);
        RP(U > 5/6) = -sqrt(3/k);

    case {'gaussian','normal'}
        RP = randn(D,k) ./ sqrt(k);

    otherwise
        error('Unknown RP distribution: %s',opts.rpDistribution);
end
end

function [score,scoreStd,foldScores] = evaluateCentroidCV(Z,L,foldId,RP,scoreName)
nFolds = max(foldId);
classes = unique(L);
accFolds = zeros(nFolds,1);
balFolds = zeros(nFolds,1);
for ff = 1:nFolds
    tr = foldId ~= ff;
    te = foldId == ff;
    Ztr = Z(tr,:);
    Zte = Z(te,:);
    Ltr = L(tr);
    Lte = L(te);
    if ~isempty(RP)
        Ztr = Ztr * RP;
        Zte = Zte * RP;
    end
    pred = predictCentroid(Ztr,Ltr,Zte);
    accFolds(ff) = mean(pred == Lte);
    balFolds(ff) = balancedAccuracy(Lte,pred,classes);
end
switch lower(scoreName)
    case {'accuracy','acc'}
        foldScores = accFolds;
    otherwise
        foldScores = balFolds;
end
score = mean(foldScores);
scoreStd = std(foldScores,0,1);
end

function pred = predictCentroid(Ztr,Ltr,Zte)
classes = unique(Ltr);
C = zeros(numel(classes),size(Ztr,2));
for cc = 1:numel(classes)
    C(cc,:) = mean(Ztr(Ltr == classes(cc),:),1);
end
D = bsxfun(@plus,sum(Zte.^2,2),sum(C.^2,2)') - 2*(Zte*C');
[~,idx] = min(D,[],2);
pred = classes(idx);
end

function balAcc = balancedAccuracy(Ltrue,Lpred,classes)
rec = zeros(numel(classes),1);
for cc = 1:numel(classes)
    idx = Ltrue == classes(cc);
    if any(idx)
        rec(cc) = mean(Lpred(idx) == classes(cc));
    else
        rec(cc) = NaN;
    end
end
balAcc = mean(rec(isfinite(rec)));
end
