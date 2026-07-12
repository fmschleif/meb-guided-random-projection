% RunnerRealDataCompact.m
% Compact real-data benchmark for Euclidean/RBF MEB projection estimates.
%
% Output:
%   RP_realdata_compact_2x2.pdf          representative plot for two datasets
%   RP_realdata_compact_summary.csv      compact result table
%   RP_realdata_compact_summary.tex      LaTeX table body
%   RP_realdata_compact_results.mat      full curves and diagnostics

clear; clc;

dataDir = fullfile(pwd,'data');

opts = struct();
opts.epsilon = 0.01;
opts.nRuns = 5;
opts.nFolds = 5;
opts.score = 'balancedAccuracy';
opts.standardize = true;
opts.rngSeed = 1;
opts.rffSeed = 17;
opts.rffDim = 512;
opts.sigma = NaN;                  % NaN -> unsupervised median heuristic
opts.sigmaSubsample = 1500;
opts.maxDistancePoints = 800;
opts.maxSpectralRows = 2000;      % row cap for spectral estimate
opts.computeSpectral = true;      % set false to skip costly spectral estimate
opts.spectralEnergy = 0.95;
opts.safePerfFrac = 0.95;
opts.distortionThreshold = 0.10;
opts.kMax = 512;                   % increase for a more exhaustive run
opts.rpDistribution = 'achlioptas';   % sparse ternary JL projection
opts.rpBlocksPlot = 1;                % use 1 or 5 for the representative figure
opts.rpBlocksTable = [1 5];           % report both single and five-block MEB projections


datasetSpecs = { ...
    struct('name','Iris'), ...
    struct('name','Pima',       'file',fullfile(dataDir,'pima.csv'),       'labelColumn','last'), ...
    struct('name','Sonar',      'file',fullfile(dataDir,'sonar.csv'),      'labelColumn','last'), ...
    struct('name','Ionosphere', 'file',fullfile(dataDir,'ionosphere.csv'), 'labelColumn','last'), ...
    struct('name','Isolet',     'file',fullfile(dataDir,'isolet.csv'),     'labelColumn','last'), ...
    struct('name','Gisette',    'file',fullfile(dataDir,'gisette.csv'),    'labelColumn','last') ...
};

% Only these datasets are shown in the 2x2 plot. Edit as needed.
plotDatasetNames = {'Iris','Gisette'};
geometries = {'euclidean','rbf'};

resCount = 0;

for ds = 1:numel(datasetSpecs)
    spec = datasetSpecs{ds};
    try
        [X,L,meta] = loadBenchmarkDataForRP(spec,dataDir);
    catch ME
        warning('Skipping dataset %s: %s',spec.name,ME.message);
        continue
    end

    for gg = 1:numel(geometries)
        try
            fprintf('Running %s / %s ...\n',meta.name,geometries{gg});
            R = RealDataGeometryExperiment(X,L,meta.name,geometries{gg},opts);
            R.source = meta.source;
            resCount = resCount + 1;
            Results(resCount) = R; 
        catch ME
            warning('Skipping %s / %s: %s',meta.name,geometries{gg},ME.message);
        end
    end
end

Summary = buildSummaryTable(Results);
writetable(Summary,'RP_realdata_compact_summary.csv');
writeLatexSummaryTable(Summary,'RP_realdata_compact_summary.tex');
save('RP_realdata_compact_results.mat','Results','Summary','datasetSpecs','opts');

makeCompactPlot(Results,plotDatasetNames);

function Summary = buildSummaryTable(Results)
if isempty(Results)
    Summary = table();
    return
end
n = numel(Results);
Dataset = strings(n,1);
Geometry = strings(n,1);
N = zeros(n,1);
d = zeros(n,1);
Drep = zeros(n,1);
Classes = zeros(n,1);
MEB = zeros(n,1);
MEB_eval = zeros(n,1);
Spectral = zeros(n,1);
Full = zeros(n,1);
FullStd = zeros(n,1);
AccMEB = zeros(n,1);
AccMEBStd = zeros(n,1);
Acc5MEB = zeros(n,1);
Acc5MEBStd = zeros(n,1);
AccSpec = zeros(n,1);
AccSpecStd = zeros(n,1);
RetMEB = zeros(n,1);
RetSpec = zeros(n,1);
Safe = zeros(n,1);
SafeReached = false(n,1);
SafeOverMEB = zeros(n,1);
DistMEB = zeros(n,1);
DistMEBStd = zeros(n,1);
Dist5MEB = zeros(n,1);
Dist5MEBStd = zeros(n,1);
DistSpec = zeros(n,1);
DistSpecStd = zeros(n,1);
KDelta = zeros(n,1);
DeltaReached = false(n,1);
DeltaOverMEB = zeros(n,1);
Sigma = zeros(n,1);

for ii = 1:n
    R = Results(ii);
    Dataset(ii) = string(R.dataName);
    Geometry(ii) = string(R.geomName);
    N(ii) = R.N;
    d(ii) = R.dimD;
    Drep(ii) = R.featDim;
    Classes(ii) = R.nClasses;
    MEB(ii) = R.k_meb;
    MEB_eval(ii) = R.k_meb_eval;
    Spectral(ii) = R.k_spec;
    Full(ii) = R.fullScore;
    FullStd(ii) = R.fullScoreStd;
    AccMEB(ii) = R.scoreAtMEBMean;
    AccMEBStd(ii) = R.scoreAtMEBStd;
    if isfield(R,'scoreAt5MEBMean'), Acc5MEB(ii) = R.scoreAt5MEBMean; else, Acc5MEB(ii) = NaN; end
    if isfield(R,'scoreAt5MEBStd'), Acc5MEBStd(ii) = R.scoreAt5MEBStd; else, Acc5MEBStd(ii) = NaN; end
    AccSpec(ii) = R.scoreAtSpecMean;
    AccSpecStd(ii) = R.scoreAtSpecStd;
    RetMEB(ii) = R.retAtMEB;
    RetSpec(ii) = R.retAtSpec;
    Safe(ii) = R.k_safe;
    SafeReached(ii) = R.safeReached;
    SafeOverMEB(ii) = R.safeOverMEB;
    DistMEB(ii) = R.distAtMEB;
    if isfield(R,'distAtMEBStd'), DistMEBStd(ii) = R.distAtMEBStd; else, DistMEBStd(ii) = NaN; end
    if isfield(R,'distAt5MEB'), Dist5MEB(ii) = R.distAt5MEB; else, Dist5MEB(ii) = NaN; end
    if isfield(R,'distAt5MEBStd'), Dist5MEBStd(ii) = R.distAt5MEBStd; else, Dist5MEBStd(ii) = NaN; end
    if isfield(R,'distAtSpec'), DistSpec(ii) = R.distAtSpec; else, DistSpec(ii) = NaN; end
    if isfield(R,'distAtSpecStd'), DistSpecStd(ii) = R.distAtSpecStd; else, DistSpecStd(ii) = NaN; end
    KDelta(ii) = R.k_delta;
    DeltaReached(ii) = R.deltaReached;
    DeltaOverMEB(ii) = R.deltaOverMEB;
    Sigma(ii) = R.sigma;
end

Summary = table(Dataset,Geometry,N,d,Drep,Classes,MEB,MEB_eval,Spectral, ...
    Full,FullStd,AccMEB,AccMEBStd,Acc5MEB,Acc5MEBStd,AccSpec,AccSpecStd,RetMEB,RetSpec, ...
    Safe,SafeReached,SafeOverMEB,DistMEB,DistMEBStd,Dist5MEB,Dist5MEBStd,DistSpec,DistSpecStd,KDelta,DeltaReached, ...
    DeltaOverMEB,Sigma);
end

function makeCompactPlot(Results,plotDatasetNames)
if isempty(Results)
    warning('No results available for plotting.');
    return
end

fig = figure('Color','w','Units','pixels','Position',[50 50 1500 950]);
tl = tiledlayout(numel(plotDatasetNames),2,'Padding','compact','TileSpacing','loose');
fontSize = 10.5;
labelFont = 11.0;
legendFont = 8.6;
lineWidth = 2.0;
markerSize = 5.2;

accColor  = [0.000 0.447 0.741];
distColor = [0.850 0.325 0.098];
trueColor = [0.200 0.600 0.200]; 
specColor = [0.250 0.250 0.250];
mebColor  = [0.850 0.150 0.150];
safeColor = [0.494 0.184 0.556];

for rr = 1:numel(plotDatasetNames)
    for cc = 1:2
        geomName = {'Euclidean','RBF'};
        idx = find(strcmpi({Results.dataName},plotDatasetNames{rr}) & ...
                   strcmpi({Results.geomName},geomName{cc}),1);
        nexttile
        if isempty(idx)
            axis off
            text(0.5,0.5,sprintf('%s / %s not available',plotDatasetNames{rr},geomName{cc}), ...
                'HorizontalAlignment','center','FontSize',fontSize);
            continue
        end

        R = Results(idx);
        if isfield(R,'k_plot_list')
            k = R.k_plot_list;
        else
            k = R.k_list;
        end

        yyaxis left
        hAcc = errorbar(k,100*R.score_mean,100*R.score_std,'o-', ...
            'LineWidth',lineWidth, ...
            'MarkerSize',markerSize, ...
            'Color',accColor, ...
            'MarkerFaceColor',accColor, ...
            'MarkerEdgeColor',accColor);
        ylabel('Balanced accuracy (%)','FontSize',labelFont)
        ylim([0 100])
        ax = gca;
        ax.YColor = accColor;
        
        yyaxis right
        hDist = errorbar(k,R.dist_mean,R.dist_std,'s--', ...
            'LineWidth',lineWidth, ...
            'MarkerSize',markerSize, ...
            'Color',distColor, ...
            'MarkerFaceColor',distColor, ...
            'MarkerEdgeColor',distColor);
        ylabel('Median dist. err.','FontSize',labelFont)
        ax.YColor = distColor;

        hold on
        xMax = max(k);
        xSpec = min(R.k_spec,xMax);
        if isfield(R,'rpBlocksPlot') && R.rpBlocksPlot > 1
            xMEB = min(R.rpBlocksPlot * R.k_meb,xMax);
            mebLegend = sprintf('%d*MEB',R.rpBlocksPlot);
        else
            xMEB = min(R.k_meb,xMax);
            mebLegend = 'MEB';
        end
        xSafe = min(R.k_safe,xMax);
        hSpec = xline(xSpec,'-.', ...
            'LineWidth',1.4, ...
            'Color',specColor);
        
        hMEB = xline(xMEB,'--', ...
            'LineWidth',1.6, ...
            'Color',mebColor);
        
        hSafe = xline(xSafe,'-', ...
            'LineWidth',1.4, ...
            'Color',safeColor);
        set(gca,'XScale','log','FontSize',fontSize)
        grid on
        xlabel('RP dimension k','FontSize',labelFont)
        title(sprintf('%s / %s',R.dataName,R.geomName), ...
            'FontWeight','bold','FontSize',labelFont)

        if R.safeReached
            safeStr = sprintf('%d',R.k_safe);
            ratioStr = sprintf('%.2f',R.safeOverMEB);
        else
            safeStr = sprintf('>%d',R.k_safe);
            ratioStr = sprintf('>%.2f',R.safeOverMEB);
        end
        if R.mebWithinTestRange
            mebStr = sprintf('%d',R.k_meb);
        else
            mebStr = sprintf('>%d',xMax);
        end
        ann = sprintf('MEB=%s, safe=%s\nfull=%.2f, ret=%.2f\nsafe/MEB=%s', ...
            mebStr,safeStr,R.fullScore,R.retAtMEB,ratioStr);
        text(0.03,0.07,ann,'Units','normalized','FontSize',fontSize-0.2, ...
            'BackgroundColor','w','Margin',3,'EdgeColor',[0.8 0.8 0.8]);

        lgd = legend([hAcc,hDist,hSpec,hMEB,hSafe], ...
            {'Accuracy','Distortion','Spectral',mebLegend,'Safe'}, ...
            'Location','best','FontSize',legendFont,'Box','on');
        lgd.ItemTokenSize = [14 10];
    end
end

title(tl,'Real-data RP performance and distance distortion','FontWeight','bold','FontSize',12);
set(fig,'Renderer','painters');
drawnow; pause(0.2);
exportgraphics(fig,'RP_realdata_compact_2x2.pdf','ContentType','vector');
end

function writeLatexSummaryTable(T,filename)
fid = fopen(filename,'w');
if fid < 0
    warning('Could not open %s for writing.',filename);
    return
end
fprintf(fid,'\\begin{tabular}{llrrrrrrrrrrr}\n');
fprintf(fid,'\\toprule\n');
fprintf(fid,'Dataset & G & $N$ & $d$ & MEB & Spec. & Full & $A_M$ & $\\Delta_M$ & $A_{5M}$ & $\\Delta_{5M}$ & $A_S$ & $\\Delta_S$ \\\\ \n');
fprintf(fid,'\\midrule\n');
for ii = 1:height(T)
    specStr = intOrDash(T.Spectral(ii));
    fullStr = pmStr(T.Full(ii),T.FullStd(ii));
    mebStr = pmStr(T.AccMEB(ii),T.AccMEBStd(ii));
    meb5Str = pmStr(T.Acc5MEB(ii),T.Acc5MEBStd(ii));
    specAccStr = pmStr(T.AccSpec(ii),T.AccSpecStd(ii));
    distMebStr = pmStr(T.DistMEB(ii),T.DistMEBStd(ii));
    dist5MebStr = pmStr(T.Dist5MEB(ii),T.Dist5MEBStd(ii));
    distSpecStr = pmStr(T.DistSpec(ii),T.DistSpecStd(ii));
    geomStr = geomAbbrev(T.Geometry(ii));
    fprintf(fid,'%s & %s & %d & %d & %d & %s & %s & %s & %s & %s & %s & %s & %s \\\\ \n', ...
        char(T.Dataset(ii)),geomStr,T.N(ii),T.d(ii), ...
        T.MEB(ii),specStr,fullStr,mebStr,distMebStr,meb5Str,dist5MebStr,specAccStr,distSpecStr);
end
fprintf(fid,'\\bottomrule\n');
fprintf(fid,'\\end{tabular}\n');
fclose(fid);
end


function g = geomAbbrev(x)
if strcmpi(char(x),'RBF')
    g = 'R';
else
    g = 'E';
end
end

function s = pmStr(mu,sd)
if isnan(mu)
    s = '--';
else
    if isnan(sd)
        s = sprintf('%.2f',mu);
    else
        s = sprintf('%.2f$\\pm$%.2f',mu,sd);
    end
end
end

function s = intOrDash(x)
if isnan(x)
    s = '--';
else
    s = sprintf('%d',round(x));
end
end
