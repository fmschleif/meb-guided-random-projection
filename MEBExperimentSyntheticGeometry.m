function Res = MEBExperimentSyntheticGeometry(dataKind, geometryKind, opts)
% MEBExperimentSyntheticGeometry
% Synthetic RP experiment for Gaussian / Swiss-roll data under Euclidean
% and RBF geometry.
%
% The MEB estimate is computed in the chosen geometry. For the RBF case,
% sigma can be selected by an exact kernel-centroid validation step, while
% RP and prediction are carried out on an explicit random Fourier feature map.

if nargin < 3
    opts = struct();
end

addpath('argmaxmin/');

opts = setDefault(opts,'epsilon',0.01);
opts = setDefault(opts,'nRuns',10);
opts = setDefault(opts,'nSamples',2000);
opts = setDefault(opts,'ambientDim',20);
opts = setDefault(opts,'rffDim',512);
opts = setDefault(opts,'sigma',[]);
opts = setDefault(opts,'sigmaMode','grid');
opts = setDefault(opts,'sigmaSubsample',800);
opts = setDefault(opts,'sigmaGridFactors',[0.03 0.05 0.075 0.10 0.15 0.22 0.33 0.50 0.75 1.00 1.50 2.20 3.30]);
opts = setDefault(opts,'sigmaTuneTrainFrac',0.70);
opts = setDefault(opts,'varThreshold',0.95);
opts = setDefault(opts,'safePerfFrac',0.95);
opts = setDefault(opts,'trainFrac',0.70);
opts = setDefault(opts,'maxDistPoints',350);
opts = setDefault(opts,'noiseOrth',0.01);

Data = makeSyntheticGeometryData(dataKind, opts);
XAmbient = Data.X;
y = Data.y;
n = size(XAmbient,1);
kTrue = Data.trueDim;

% Fixed train/test split. For RBF bandwidth tuning, only the training part
% is split further into tune-train and validation subsets.
[idxTrain, idxTest] = stratifiedHoldout(y, opts.trainFrac);

% ---------- feature representation used for RP / prediction ----------
switch lower(geometryKind)
    case {'euc','euclid','euclidean','linear'}
        XFeat = XAmbient;
        geomName = 'Euclidean';
        sigma = NaN;
        gamma = NaN;
        sigmaInfo = 'none';

    case {'rbf','gaussian'}
        if ~isempty(opts.sigma)
            sigma = opts.sigma;
            sigmaInfo = 'fixed';
        else
            sigma0 = estimateSigmaMedian(XAmbient, opts.sigmaSubsample);

            switch lower(opts.sigmaMode)
                case {'median','med'}
                    sigma = sigma0;
                    sigmaInfo = 'median';

                case {'grid','validation','val'}
                    [idxTuneRel, idxValRel] = stratifiedHoldout(y(idxTrain), opts.sigmaTuneTrainFrac);
                    idxTune = idxTrain(idxTuneRel);
                    idxVal  = idxTrain(idxValRel);

                    sigmaGrid = sigma0 .* opts.sigmaGridFactors(:)';
                    sigmaGrid = sigmaGrid(sigmaGrid > 0);

                    scores = zeros(numel(sigmaGrid),1);
                    for ss = 1:numel(sigmaGrid)
                        gammaTmp = 1.0 / (2.0 * sigmaGrid(ss)^2);
                        scores(ss) = kernelCentroidAccuracyRBF( ...
                            XAmbient(idxTune,:), y(idxTune), ...
                            XAmbient(idxVal,:),  y(idxVal), gammaTmp);
                    end

                    bestScore = max(scores);
                    bestIdx = find(scores == bestScore);

                    % Tie-break: choose the candidate closest to the
                    % median-distance heuristic.
                    [~,localIdx] = min(abs(log(sigmaGrid(bestIdx) ./ sigma0)));
                    bestIdx = bestIdx(localIdx);

                    sigma = sigmaGrid(bestIdx);
                    sigmaInfo = sprintf('grid, val=%.3f', bestScore);

                otherwise
                    error('Unknown opts.sigmaMode: %s', opts.sigmaMode);
            end
        end

        gamma = 1.0 / (2.0 * sigma^2);
        XFeat = randomFourierFeatures(XAmbient, opts.rffDim, gamma);
        geomName = 'RBF';

    otherwise
        error('Unknown geometryKind: %s', geometryKind);
end

featDim = size(XFeat,2);

% ---------- MEB estimate in chosen geometry ----------
switch lower(geometryKind)
    case {'euc','euclid','euclidean','linear'}
        fKPtr  = @(I,J) XAmbient(I,:) * XAmbient(J,:)';
        vDiags = sum(XAmbient.^2, 2);

    case {'rbf','gaussian'}
        fKPtr  = @(I,J) exp(-gamma .* sqdist_rows(XAmbient(I,:), XAmbient(J,:)));
        vDiags = ones(n,1);
end

[S,mebRadius,~] = find_meb(fKPtr, opts.epsilon, vDiags);
kMEB = numel(S);

% ---------- spectral estimate on explicit feature representation ----------
kSpec = estimateSpectralDim(XFeat, opts.varThreshold);

% ---------- choose RP target dimensions ----------
% Evaluate up to the full explicit representation dimension. This avoids
% undefined safe-dimension annotations when the performance curve has not yet
% recovered within the smaller diagnostic range.
kUpper = featDim;
baseK = [1 2 3 4 5 8 12 16 24 32 48 64 96 128 192 256 384 512 768 1024];

stepSpec = max(1, round(max(1,kSpec)/8));
stepMEB  = max(1, round(max(1,min(kMEB,featDim))/8));

kLocal = unique([ ...
    max(1,kSpec-4):stepSpec:min(kUpper,kSpec+4), ...
    max(1,min(kMEB,featDim)-4):stepMEB:min(kUpper,min(kMEB,featDim)+4), ...
    max(1,kTrue-1):1:min(kUpper,kTrue+3)]);

k_list = unique([baseK(baseK <= kUpper), kLocal]);
k_list = k_list(k_list >= 1 & k_list <= kUpper);

% ---------- fixed distortion subset ----------
idxDist = randperm(n, min(n, opts.maxDistPoints));
XDist = XFeat(idxDist,:);
DisHigh = pdist(XDist, 'euclidean');

fullAcc = centroidAccuracy(XFeat(idxTrain,:), y(idxTrain), XFeat(idxTest,:), y(idxTest));

acc_mean  = zeros(numel(k_list),1);
acc_std   = zeros(numel(k_list),1);
dist_mean = zeros(numel(k_list),1);
dist_std  = zeros(numel(k_list),1);

for ii = 1:numel(k_list)
    k = k_list(ii);
    accRuns  = zeros(opts.nRuns,1);
    distRuns = zeros(opts.nRuns,1);

    for rr = 1:opts.nRuns
        G = makeRPMatrix(featDim,k,opts) ./ sqrt(k);

        Xtr = XFeat(idxTrain,:) * G;
        Xte = XFeat(idxTest,:)  * G;
        accRuns(rr) = centroidAccuracy(Xtr, y(idxTrain), Xte, y(idxTest));

        Xlow = XDist * G;
        DisLow = pdist(Xlow, 'euclidean');
        relErr = abs(DisLow - DisHigh) ./ (max([DisLow; DisHigh],[],1) + 1e-12);
        distRuns(rr) = median(relErr);
    end

    acc_mean(ii)  = mean(accRuns);
    acc_std(ii)   = std(accRuns);
    dist_mean(ii) = mean(distRuns);
    dist_std(ii)  = std(distRuns);
end

% ---------- summary indicators ----------
[~, idxMEB] = min(abs(k_list - min(kMEB, max(k_list))));
retAtMEB = acc_mean(idxMEB) / max(fullAcc, 1e-12);

safeIdx = find(acc_mean >= opts.safePerfFrac * fullAcc, 1, 'first');
if isempty(safeIdx)
    % If the tested range does not yet reach the requested retention level,
    % report the largest tested dimension as a lower bound instead of NaN.
    kSafe = max(k_list);
    safeOverMEB = kSafe / max(kMEB,1);
    safeReached = false;
else
    kSafe = k_list(safeIdx);
    safeOverMEB = kSafe / max(kMEB,1);
    safeReached = true;
end

Res = struct();
Res.dataName = Data.name;
Res.geomName = geomName;
Res.dataKind = dataKind;
Res.geometryKind = geometryKind;
Res.k_true = kTrue;
Res.k_spec = kSpec;
Res.k_meb = kMEB;
Res.k_safe = kSafe;
Res.safeOverMEB = safeOverMEB;
Res.safeReached = safeReached;
Res.retAtMEB = retAtMEB;
Res.fullAcc = fullAcc;
Res.sigma = sigma;
Res.gamma = gamma;
Res.sigmaInfo = sigmaInfo;
Res.k_list = k_list(:);
Res.acc_mean = acc_mean;
Res.acc_std = acc_std;
Res.dist_mean = dist_mean;
Res.dist_std = dist_std;
Res.nSamples = n;
Res.ambientDim = size(XAmbient,2);
Res.featureDim = featDim;
Res.mebRadius = mebRadius;
Res.mebCoreset = S(:);
Res.opts = opts;
end

function sigma = estimateSigmaMedian(X, nMax)
n = size(X,1);
idx = randperm(n, min(n, nMax));
D = pdist(X(idx,:), 'euclidean');
D = D(D > 0);
if isempty(D)
    sigma = 1.0;
else
    sigma = median(D);
end
end

function acc = kernelCentroidAccuracyRBF(Xtr, ytr, Xte, yte, gamma)
classes = unique(ytr(:)');
nClasses = numel(classes);
D = zeros(size(Xte,1), nClasses);

for cc = 1:nClasses
    idx = find(ytr == classes(cc));
    Xc = Xtr(idx,:);

    Ktc = exp(-gamma .* sqdist_rows(Xte, Xc));
    Kcc = exp(-gamma .* sqdist_rows(Xc, Xc));

    nC = numel(idx);
    centroidNorm = sum(Kcc(:)) / (nC^2);

    % For RBF, K(x,x)=1.
    D(:,cc) = 1 - 2 .* mean(Ktc,2) + centroidNorm;
end

[~,best] = min(D, [], 2);
yp = classes(best(:));
acc = mean(yp(:) == yte(:));
end

function Phi = randomFourierFeatures(X, Dphi, gamma)
d = size(X,2);
W = sqrt(2*gamma) .* randn(d, Dphi);
b = 2*pi .* rand(1, Dphi);
Phi = sqrt(2/Dphi) .* cos(X * W + repmat(b, size(X,1), 1));
end

function D2 = sqdist_rows(A,B)
AA = sum(A.^2,2);
BB = sum(B.^2,2)';
D2 = bsxfun(@plus, AA, BB) - 2*(A*B');
D2 = max(D2, 0);
end

function k = estimateSpectralDim(X, thresh)
Xc = bsxfun(@minus, X, mean(X,1));
s = svd(Xc, 'econ').^2;
if isempty(s) || sum(s) <= 0
    k = 1;
    return;
end
cumv = cumsum(s) ./ sum(s);
k = find(cumv >= thresh, 1, 'first');
if isempty(k)
    k = numel(s);
end
end

function [idxTrain, idxTest] = stratifiedHoldout(y, trainFrac)
cls = unique(y(:)');
idxTrain = [];
idxTest = [];
for c = cls
    idx = find(y == c);
    idx = idx(randperm(numel(idx)));
    nTrain = max(1, floor(trainFrac * numel(idx)));
    if numel(idx) > 1
        nTrain = min(nTrain, numel(idx)-1);
    end
    idxTrain = [idxTrain; idx(1:nTrain)]; 
    idxTest  = [idxTest; idx(nTrain+1:end)]; 
end
idxTrain = idxTrain(randperm(numel(idxTrain)));
idxTest  = idxTest(randperm(numel(idxTest)));
end

function acc = centroidAccuracy(Xtr, ytr, Xte, yte)
classes = unique(ytr(:)');
C = zeros(numel(classes), size(Xtr,2));
for i = 1:numel(classes)
    C(i,:) = mean(Xtr(ytr == classes(i),:), 1);
end
D2 = sqdist_rows(Xte, C);
[~, idx] = min(D2, [], 2);
yp = classes(idx(:));
acc = mean(yp(:) == yte(:));
end

function s = setDefault(s, field, value)
if ~isfield(s, field) || isempty(s.(field))
    s.(field) = value;
end
end
