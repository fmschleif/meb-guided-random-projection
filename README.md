# MEB-Guided Random Projection Experiments

This repository contains the MATLAB code used for the experiments on
data-dependent target dimensions for random projection. The main idea is to
estimate a compact projection scale from the geometry of the data using a
Minimum Enclosing Ball (MEB) coreset. The estimate is evaluated for Euclidean
and RBF-induced representations and compared with a spectral reference
estimate.

The code supports:

- synthetic Gaussian and Swiss-roll experiments,
- real-world benchmark experiments,
- Euclidean and RBF-induced geometries,
- sparse Achlioptas random projections,
- MEB-based projection estimates,
- spectral reference estimates,
- optional multi-sketch projections at the MEB scale.

## Repository structure

```text
.
├── RunnerSyntheticGeometry.m          # main script for synthetic experiments
├── MEBExperimentSyntheticGeometry.m   # synthetic experiment routine
├── makeSyntheticGeometryData.m        # synthetic data generator
├── RunnerRealDataCompact.m            # main script for real-data experiments
├── RealDataGeometryExperiment.m       # real-data experiment routine
├── loadBenchmarkDataForRP.m           # benchmark data loader
├── makeRPMatrix.m                     # sparse Achlioptas / Gaussian RP matrices
├── meb_coreset/                       # MEB solver and helper routines
└── data/                              # local benchmark data, not part of the code
