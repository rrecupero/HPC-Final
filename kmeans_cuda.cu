#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

struct KMeansResult {
    double runtime_sec;
    double inertia;
    int iterations;
};

static void check_cuda(cudaError_t err, const char *msg) {
    if (err != cudaSuccess) {
        std::cerr << "cuda error: " << msg << " -> " << cudaGetErrorString(err) << "\n";
        std::exit(1);
    }
}

static std::vector<float> load_csv_features_flat(const std::string &filename, int &n, int &dim) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("failed to open input file");
    }

    std::string line;
    std::getline(file, line); //skip header

    std::vector<float> data;
    dim = 7;
    n = 0;

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::stringstream ss(line);
        std::string token;
        std::vector<float> row;
        row.reserve(dim);

        while (std::getline(ss, token, ',')) {
            row.push_back(std::stof(token));
        }

        if ((int)row.size() < dim) {
            continue;
        }

        for (int i = 0; i < dim; i++) {
            data.push_back(row[i]);
        }
        n++;
    }

    return data;
}

__global__ void assign_clusters_kernel(
    const float *data,
    const float *centroids,
    int *labels,
    float *point_min_dists,
    int n,
    int dim,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }

    const float *point = &data[idx * dim];

    int best_cluster = 0;
    float best_dist = 0.0f;

    for (int d = 0; d < dim; d++) {
        float diff = point[d] - centroids[d];
        best_dist += diff * diff;
    }

    for (int c = 1; c < k; c++) {
        float dist = 0.0f;
        const float *centroid = &centroids[c * dim];

        for (int d = 0; d < dim; d++) {
            float diff = point[d] - centroid[d];
            dist += diff * diff;
        }

        if (dist < best_dist) {
            best_dist = dist;
            best_cluster = c;
        }
    }

    labels[idx] = best_cluster;
    point_min_dists[idx] = best_dist;
}

static KMeansResult run_kmeans_cuda(
    const std::vector<float> &h_data,
    int n,
    int dim,
    int k,
    int max_iters
) {
    std::vector<float> h_centroids(k * dim);
    std::vector<int> h_labels(n, -1);
    std::vector<float> h_point_min_dists(n, 0.0f);

    for (int c = 0; c < k; c++) {
        for (int d = 0; d < dim; d++) {
            h_centroids[c * dim + d] = h_data[c * dim + d];
        }
    }

    float *d_data = nullptr;
    float *d_centroids = nullptr;
    int *d_labels = nullptr;
    float *d_point_min_dists = nullptr;

    check_cuda(cudaMalloc(&d_data, sizeof(float) * h_data.size()), "malloc d_data");
    check_cuda(cudaMalloc(&d_centroids, sizeof(float) * h_centroids.size()), "malloc d_centroids");
    check_cuda(cudaMalloc(&d_labels, sizeof(int) * n), "malloc d_labels");
    check_cuda(cudaMalloc(&d_point_min_dists, sizeof(float) * n), "malloc d_point_min_dists");

    check_cuda(cudaMemcpy(d_data, h_data.data(), sizeof(float) * h_data.size(), cudaMemcpyHostToDevice), "copy data");
    check_cuda(cudaMemcpy(d_centroids, h_centroids.data(), sizeof(float) * h_centroids.size(), cudaMemcpyHostToDevice), "copy centroids");

    int iterations = 0;
    double inertia = 0.0;

    auto start = std::chrono::high_resolution_clock::now();

    const int block_size = 256;
    const int grid_size = (n + block_size - 1) / block_size;

    for (int iter = 0; iter < max_iters; iter++) {
        iterations = iter + 1;

        assign_clusters_kernel<<<grid_size, block_size>>>(
            d_data,
            d_centroids,
            d_labels,
            d_point_min_dists,
            n,
            dim,
            k
        );
        check_cuda(cudaGetLastError(), "launch assign_clusters_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync after assignment");

        check_cuda(cudaMemcpy(h_labels.data(), d_labels, sizeof(int) * n, cudaMemcpyDeviceToHost), "copy labels back");
        check_cuda(cudaMemcpy(h_point_min_dists.data(), d_point_min_dists, sizeof(float) * n, cudaMemcpyDeviceToHost), "copy dists back");

        std::vector<float> new_centroids(k * dim, 0.0f);
        std::vector<int> counts(k, 0);

        inertia = 0.0;
        for (int i = 0; i < n; i++) {
            int cluster = h_labels[i];
            counts[cluster]++;
            inertia += h_point_min_dists[i];

            const float *point = &h_data[i * dim];
            for (int d = 0; d < dim; d++) {
                new_centroids[cluster * dim + d] += point[d];
            }
        }

        for (int c = 0; c < k; c++) {
            if (counts[c] > 0) {
                for (int d = 0; d < dim; d++) {
                    new_centroids[c * dim + d] /= static_cast<float>(counts[c]);
                }
            } else {
                for (int d = 0; d < dim; d++) {
                    new_centroids[c * dim + d] = h_centroids[c * dim + d];
                }
            }
        }

        bool changed = false;
        for (int i = 0; i < k * dim; i++) {
            if (std::fabs(new_centroids[i] - h_centroids[i]) > 1e-6f) {
                changed = true;
                break;
            }
        }

        h_centroids.swap(new_centroids);
        check_cuda(cudaMemcpy(d_centroids, h_centroids.data(), sizeof(float) * h_centroids.size(), cudaMemcpyHostToDevice), "copy updated centroids");

        if (!changed) {
            break;
        }
    }

    check_cuda(cudaDeviceSynchronize(), "final sync");

    auto end = std::chrono::high_resolution_clock::now();
    double runtime_sec = std::chrono::duration<double>(end - start).count();

    check_cuda(cudaFree(d_data), "free d_data");
    check_cuda(cudaFree(d_centroids), "free d_centroids");
    check_cuda(cudaFree(d_labels), "free d_labels");
    check_cuda(cudaFree(d_point_min_dists), "free d_point_min_dists");

    KMeansResult result;
    result.runtime_sec = runtime_sec;
    result.inertia = inertia;
    result.iterations = iterations;
    return result;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <input_csv> <k> <max_iters>\n";
        return 1;
    }

    std::string input_csv = argv[1];
    int k = std::stoi(argv[2]);
    int max_iters = std::stoi(argv[3]);

    try {
        int n = 0;
        int dim = 0;
        std::vector<float> data = load_csv_features_flat(input_csv, n, dim);

        if (n == 0) {
            std::cerr << "no data loaded\n";
            return 1;
        }

        if (k <= 0 || k > n) {
            std::cerr << "invalid k\n";
            return 1;
        }

        KMeansResult result = run_kmeans_cuda(data, n, dim, k, max_iters);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "rows: " << n << "\n";
        std::cout << "features: " << dim << "\n";
        std::cout << "k: " << k << "\n";
        std::cout << "max_iters: " << max_iters << "\n";
        std::cout << "iterations: " << result.iterations << "\n";
        std::cout << "inertia: " << result.inertia << "\n";
        std::cout << "runtime_sec: " << result.runtime_sec << "\n";
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
