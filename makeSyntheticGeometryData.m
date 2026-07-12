function Data = makeSyntheticGeometryData(dataKind, opts)
% makeSyntheticGeometryData  Synthetic 2D Gaussian / 2D Swiss-roll data
% embedded into a higher-dimensional observation space.
%
% Both datasets have intrinsic dimension two. The Gaussian data are linearly
% two-dimensional; the Swiss roll is a nonlinear two-dimensional manifold
% first represented in 3D and then embedded into ambientDim dimensions.

if nargin < 2
    opts = struct();
end

opts = setDefault(opts,'nSamples',2000);
opts = setDefault(opts,'ambientDim',20);
opts = setDefault(opts,'noiseOrth',0.01);
opts = setDefault(opts,'gaussSep',2.5);
opts = setDefault(opts,'gaussSigma',0.65);
opts = setDefault(opts,'swissNoise',0.01);
opts = setDefault(opts,'swissHeightScale',8.0);

n = opts.nSamples;
dimD = opts.ambientDim;

switch lower(dataKind)
    case {'gauss','gaussian','gaussianblob','blob'}
        n1 = floor(n/2);
        n2 = n - n1;

        mu1 = [-opts.gaussSep, 0];
        mu2 = [ opts.gaussSep, 0];

        Z1 = opts.gaussSigma .* randn(n1,2) + repmat(mu1,n1,1);
        Z2 = opts.gaussSigma .* randn(n2,2) + repmat(mu2,n2,1);

        Xbase = [Z1; Z2];
        y = [ones(n1,1); 2*ones(n2,1)];

        baseDim = 2;
        trueDim = 2;
        name = 'Gaussian';

    case {'swiss','swissroll','swiss-role','swiss_role','swissrole'}
        t = (3*pi/2) * (1 + 2*rand(n,1));
        h = opts.swissHeightScale * rand(n,1);

        Xbase = [t .* cos(t), h, t .* sin(t)];
        Xbase = Xbase + opts.swissNoise .* randn(size(Xbase));

        % The class is simple in the unrolled coordinate but nonlinear in
        % the rolled observation geometry.
        y = ones(n,1);
        y(t > median(t)) = 2;

        baseDim = 3;       % linear span before the ambient embedding
        trueDim = 2;       % nonlinear manifold dimension
        name = 'Swiss roll';

    otherwise
        error('Unknown dataKind: %s', dataKind);
end

% Center before embedding.
Xbase = bsxfun(@minus, Xbase, mean(Xbase,1));

% Embed into the observation space with orthonormal columns.
A = randn(dimD, baseDim);
[Q,~] = qr(A,0);
X = Xbase * Q';

if opts.noiseOrth > 0
    X = X + opts.noiseOrth .* randn(size(X));
end

% Center and globally scale, but do not z-score each coordinate separately,
% because that would distort the orthonormal embedding geometry.
X = bsxfun(@minus, X, mean(X,1));
scale = std(X(:));
if scale > 1e-12
    X = X ./ scale;
end

Data = struct();
Data.X = X;
Data.y = y(:);
Data.trueDim = trueDim;
Data.baseDim = baseDim;
Data.name = name;
Data.dataKind = dataKind;
Data.nSamples = n;
Data.ambientDim = dimD;
end

function s = setDefault(s, field, value)
if ~isfield(s, field) || isempty(s.(field))
    s.(field) = value;
end
end
