function [X,L,meta] = loadBenchmarkDataForRP(spec,dataDir)
%LOADBENCHMARKDATAFORRP Load a benchmark dataset for RP/MEB experiments.
%
% Usage:
%   [X,L,meta] = loadBenchmarkDataForRP('Iris','data')
%   [X,L,meta] = loadBenchmarkDataForRP(struct('name','Sonar','file','data/sonar.csv'),'data')
%
% Supported by default:
%   - Iris via built-in fisheriris or iris_dataset.mat if available.
%   - Any local .mat file containing X/data/features and optionally y/L/labels.
%   - Any local .csv/.txt/.dat file where the label is the last column by default.
%
% For real benchmark data, place files such as sonar.csv, pima.csv,
% ionosphere.csv, madelon.csv, isolet.csv, cnae9.csv, musk1.csv, musk2.csv
% into dataDir, or provide explicit spec.file entries in RunnerRealData.m.

if nargin < 2 || isempty(dataDir)
    dataDir = fullfile(pwd,'data');
end

if ischar(spec) || isstring(spec)
    tmp = struct();
    tmp.name = char(spec);
    spec = tmp;
end

if ~isfield(spec,'name')
    error('Dataset spec must contain a name field.');
end
if ~isfield(spec,'labelColumn')
    spec.labelColumn = 'last';
end

name = spec.name;
id = lower(regexprep(name,'[^a-zA-Z0-9]',''));

meta = struct();
meta.name = name;
meta.id = id;
meta.source = '';

% ---------- built-in / toolbox Iris fallback ----------
if strcmp(id,'iris')
    [X,L,meta] = loadIris(meta);
    return
end

% ---------- determine file path ----------
if isfield(spec,'file') && ~isempty(spec.file)
    filePath = spec.file;
else
    candidates = {fullfile(dataDir,[id '.mat']), ...
                  fullfile(dataDir,[id '.csv']), ...
                  fullfile(dataDir,[id '.txt']), ...
                  fullfile(dataDir,[id '.dat'])};
    filePath = '';
    for ii = 1:numel(candidates)
        if exist(candidates{ii},'file')
            filePath = candidates{ii};
            break
        end
    end
end

if isempty(filePath) || ~exist(filePath,'file')
    error('Dataset file not found for %s. Expected local file in %s or explicit spec.file.',name,dataDir);
end

meta.source = filePath;
[~,~,ext] = fileparts(filePath);

switch lower(ext)
    case '.mat'
        [X,L] = loadMatDataset(filePath);
    otherwise
        [X,L] = loadTableDataset(filePath,spec.labelColumn);
end

meta.N = size(X,1);
meta.dimD = size(X,2);

end

function [X,L,meta] = loadIris(meta)
try
    S = load('fisheriris');
    X = S.meas;
    [~,~,L] = unique(S.species);
    meta.source = 'MATLAB fisheriris';
catch
    S = load('iris_dataset.mat');
    X = S.irisInputs';
    [~,L] = find(S.irisTargets');
    meta.source = 'iris_dataset.mat';
end
meta.N = size(X,1);
meta.dimD = size(X,2);
end

function [X,L] = loadMatDataset(filePath)
S = load(filePath);
vars = fieldnames(S);

% Special case for MATLAB Neural Network iris format.
if isfield(S,'irisInputs') && isfield(S,'irisTargets')
    X = S.irisInputs';
    [~,L] = find(S.irisTargets');
    return
end

X = [];
L = [];

xNames = {'X','data','Data','features','Features','inputs','Inputs'};
yNames = {'y','Y','L','labels','Labels','target','Target','targets','Targets'};

for ii = 1:numel(xNames)
    if isfield(S,xNames{ii})
        X = S.(xNames{ii});
        break
    end
end

for ii = 1:numel(yNames)
    if isfield(S,yNames{ii})
        L = S.(yNames{ii});
        break
    end
end

% If there is exactly one table in the .mat file, use that.
if isempty(X)
    for ii = 1:numel(vars)
        if istable(S.(vars{ii}))
            [X,L] = tableToXY(S.(vars{ii}),'last');
            return
        end
    end
end

if isempty(X)
    error('Could not find data matrix in %s. Expected X/data/features or a table.',filePath);
end

if istable(X)
    [X,L] = tableToXY(X,'last');
else
    X = double(full(X));
end

if isempty(L)
    L = nan(size(X,1),1);
else
    L = encodeLabels(L);
end
end

function [X,L] = loadTableDataset(filePath,labelColumn)
T = readtable(filePath,'FileType','text');
[X,L] = tableToXY(T,labelColumn);
end

function [X,L] = tableToXY(T,labelColumn)
nVars = width(T);

if ischar(labelColumn) || isstring(labelColumn)
    labelColumn = char(labelColumn);
    if strcmpi(labelColumn,'last')
        labelIdx = nVars;
    elseif strcmpi(labelColumn,'first')
        labelIdx = 1;
    else
        labelIdx = find(strcmp(T.Properties.VariableNames,labelColumn),1);
        if isempty(labelIdx)
            error('Label column %s not found.',labelColumn);
        end
    end
else
    labelIdx = labelColumn;
end

Lraw = T{:,labelIdx};
L = encodeLabels(Lraw);
T(:,labelIdx) = [];
X = tableToNumericMatrix(T);
end

function X = tableToNumericMatrix(T)
X = [];
for jj = 1:width(T)
    v = T{:,jj};
    if isnumeric(v) || islogical(v)
        X = [X,double(v)]; 
    else
        D = oneHotEncode(v);
        X = [X,D]; 
    end
end
end

function L = encodeLabels(Lraw)
if isnumeric(Lraw) || islogical(Lraw)
    L = double(Lraw(:));
else
    [~,~,L] = unique(string(Lraw(:)));
end
end

function D = oneHotEncode(v)
s = string(v(:));
[cats,~,ic] = unique(s);
D = zeros(numel(s),numel(cats));
idx = sub2ind(size(D),(1:numel(s))',ic);
D(idx) = 1;
end
