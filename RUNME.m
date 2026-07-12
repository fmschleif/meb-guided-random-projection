% RUNME.m
% Convenience script for reproducing the main experiments.

clear; clc;

addpath(genpath('meb_coreset'));

fprintf('Running synthetic experiments...\n');
RunnerSyntheticGeometry;

fprintf('Running real-data experiments...\n');
RunnerRealDataCompact;

fprintf('Done.\n');
