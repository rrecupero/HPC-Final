# Parallel K-Means Clustering for Housing Affordability Analysis

EECE 5640 – High Performance Computing Final Project
Northeastern University, Spring 2026

## Overview
Parallel implementations of K-means clustering applied to U.S. census tract housing affordability data. Compares multi-threaded CPU (OpenMP) and GPU (CUDA) performance across varying dataset sizes, cluster counts, and thread configurations.

## Files
- `kmeans_openmp.cpp` — OpenMP CPU implementation
- `kmeans_cuda.cu` — CUDA GPU implementation

## Build
g++ -O3 -fopenmp -std=c++17 kmeans_openmp.cpp -o kmeans_openmp
nvcc kmeans_cuda.cu -o kmeans_cuda

## Usage
./kmeans_openmp <input_csv> <k> <max_iters> <threads> [max_rows]
./kmeans_cuda <input_csv> <k> <max_iters>

## Platform
- CPU: Intel Xeon Gold 5318Y (48 cores, dual-socket)
- GPU: NVIDIA Tesla P100-PCIE-12GB
- Cluster: Northeastern Explorer HPC
