function Results = RunnerSyntheticGeometry()
% RunnerSyntheticGeometry
% Compact 2x2 figure for Gaussian vs Swiss-roll and Euclidean vs RBF.
%
% Output:
%   RP_synthetic_geometry_2x2.pdf
%   RP_synthetic_geometry_results.mat

close all;
rng(1,'twister');

opts = struct();
opts.nSamples      = 2000;
opts.ambientDim    = 20;
opts.rffDim        = 512;
opts.nRuns         = 10;
opts.epsilon       = 0.01;
opts.varThreshold  = 0.95;
opts.safePerfFrac  = 0.95;
opts.trainFrac     = 0.70;
opts.maxDistPoints = 350;
opts.noiseOrth     = 0.01;
opts.sigma         = [];
opts.sigmaMode     = 'grid';
opts.sigmaSubsample = 800;
opts.sigmaGridFactors = [0.03 0.05 0.075 0.10 0.15 0.22 0.33 0.50 0.75 1.00 1.50 2.20 3.30];

cases = {
    'gauss',     'euclidean';
    'gauss',     'rbf';
    'swissroll', 'euclidean';
    'swissroll', 'rbf'
    };

for ii = 1:size(cases,1)
    Results(ii) = MEBExperimentSyntheticGeometry(cases{ii,1}, cases{ii,2}, opts); 
end

allK = cell2mat(arrayfun(@(R) R.k_list(:)', Results, 'UniformOutput', false));
xMin = max(1, min(allK));
xMax = max(allK);

accColor  = [0.000 0.447 0.741];
distColor = [0.850 0.325 0.098];
trueColor = [0.200 0.600 0.200];
specColor = [0.250 0.250 0.250];
mebColor  = [0.850 0.150 0.150];
safeColor = [0.494 0.184 0.556];

fig = figure('Color','w', ...
    'Units','normalized', ...
    'OuterPosition',[0 0 1 1]);
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');


fontSize   = 10.5;   % tick labels
labelFont  = 11.0;   % axis labels
legendFont = 8.8;    % subplot legends
titleFont  = 11.0;   % subplot titles

lineWidth  = 2.1;
markerSize = 5.5;

for ii = 1:numel(Results)
    R = Results(ii);
    nexttile;

    yyaxis left;
    hAcc = errorbar(R.k_list, R.acc_mean, R.acc_std, '-o', ...
        'Color', accColor, 'LineWidth', lineWidth, 'MarkerSize', markerSize, ...
        'MarkerFaceColor', accColor, 'CapSize', 0);
    hold on;
    ylabel('Accuracy','FontSize',labelFont);
    ylim([0.45 1.02]);
    ax = gca;
    ax.YColor = accColor;

    yyaxis right;
    hDist = errorbar(R.k_list, R.dist_mean, R.dist_std, '--s', ...
        'Color', distColor, 'LineWidth', lineWidth, 'MarkerSize', markerSize-1, ...
        'MarkerFaceColor', distColor, 'CapSize', 0);
    ylabel('Median dist. err.','FontSize',labelFont);
    ax = gca;
    ax.YColor = distColor;

    yyaxis left;
    hTrue = xline(R.k_true, ':', 'Color', trueColor, 'LineWidth', 1.6);
    hSpec = xline(R.k_spec, '-.', 'Color', specColor, 'LineWidth', 1.6);
    hMEB  = xline(R.k_meb, '--', 'Color', mebColor, 'LineWidth', 1.9);
    hSafe = xline(R.k_safe, '-', 'Color', safeColor, 'LineWidth', 1.7);

    set(gca, 'XScale', 'log', 'FontSize', fontSize, 'LineWidth', 1.0, 'Box', 'on');
    xlim([max(1,min(R.k_list)), max(R.k_list)]);
    grid on;

    title(sprintf('%s / %s', R.dataName, R.geomName), ...
    'FontWeight','bold','FontSize',titleFont);
    xlabel('RP dimension k','FontSize',labelFont);

    ann = sprintf('MEB=%d, safe=%g\nfull=%.2f, ret=%.2f\nsafe/MEB=%.2f', ...
        R.k_meb, R.k_safe, R.fullAcc, R.retAtMEB, R.safeOverMEB);
    text(0.03, 0.07, ann, 'Units', 'normalized', ...
        'FontSize', fontSize-0.4, 'BackgroundColor', [1 1 1], ...
        'EdgeColor', [0.75 0.75 0.75], 'Margin', 3, 'VerticalAlignment', 'bottom');

    lgd = legend([hAcc, hDist, hTrue, hSpec, hMEB, hSafe], ...
        {'Accuracy', 'Distortion', 'True dim.', 'Spectral', 'MEB', 'Safe dim.'}, ...
        'Location','best', ...
        'FontSize',legendFont, ...
        'Box','on');

    lgd.ItemTokenSize = [16, 12];    
end

sgtitle(sprintf('Synthetic data: Gaussian vs. Swiss-roll in Euclidean/RBF geometry (n=%d, d=%d, RFF=%d)', ...
    opts.nSamples, opts.ambientDim, opts.rffDim), 'FontWeight', 'bold', 'FontSize', 10);

drawnow;
pause(0.2);
exportgraphics(fig, 'RP_synthetic_geometry_2x2.pdf', 'ContentType', 'vector');
save('RP_synthetic_geometry_results.mat', 'Results', 'opts');
end
