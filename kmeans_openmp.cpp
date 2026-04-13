#include <omp.h>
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

static std::vector<std::vector<double>> load_csv_features(const std::string &filename, int max_rows = 0) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("failed to open input file");
    }

    std::string line;
    std::getline(file, line); //skip header

    std::vector<std::vector<double>> data;
    data.reserve(70000);

    while (std::getline(file, line)) {
        if (line.empty()) {
            continue;
        }

        std::vector<std::string> tokens;
        std::stringstream ss(line);
        std::string token;

        while (std::getline(ss, token, ',')) {
            tokens.push_back(token);
        }

        //numeric-only csv should have exactly 7 columns
        if (tokens.size() < 7) {
            continue;
        }

        std::vector<double> row(7);
        row[0] = std::stod(tokens[0]);
        row[1] = std::stod(tokens[1]);
        row[2] = std::stod(tokens[2]);
        row[3] = std::stod(tokens[3]);
        row[4] = std::stod(tokens[4]);
        row[5] = std::stod(tokens[5]);
        row[6] = std::stod(tokens[6]);
        data.push_back(row);

        if (max_rows > 0 && static_cast<int>(data.size()) >= max_rows) {
            break;
        }
    }

    return data;
}

static inline double squared_distance(const std::vector<double> &a, const std::vector<double> &b) {
    double sum = 0.0;
    for (size_t d = 0; d < a.size(); d++) {
        double diff = a[d] - b[d];
        sum += diff * diff;
    }
    return sum;
}

static KMeansResult run_kmeans_openmp(
    const std::vector<std::vector<double>> &data,
    int k,
    int max_iters,
    int num_threads
) {
    const int n = static_cast<int>(data.size());
    const int dim = static_cast<int>(data[0].size());

    std::vector<std::vector<double>> centroids(k, std::vector<double>(dim, 0.0));
    std::vector<int> labels(n, -1);

    //simple deterministic initialization: first k points
    for (int c = 0; c < k; c++) {
        centroids[c] = data[c];
    }

    int iterations = 0;
    double inertia = 0.0;

    omp_set_num_threads(num_threads);

    double start = omp_get_wtime();

    for (int iter = 0; iter < max_iters; iter++) {
        iterations = iter + 1;
        int changed = 0;
        inertia = 0.0;

        //assignment step
        #pragma omp parallel for reduction(+:changed,inertia) schedule(static)
        for (int i = 0; i < n; i++) {
            int best_cluster = 0;
            double best_dist = squared_distance(data[i], centroids[0]);

            for (int c = 1; c < k; c++) {
                double dist = squared_distance(data[i], centroids[c]);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_cluster = c;
                }
            }

            if (labels[i] != best_cluster) {
                changed++;
                labels[i] = best_cluster;
            }

            inertia += best_dist;
        }

        //thread-local accumulators
        int actual_threads = num_threads;
        std::vector<std::vector<std::vector<double>>> local_sums(
            actual_threads,
            std::vector<std::vector<double>>(k, std::vector<double>(dim, 0.0))
        );
        std::vector<std::vector<int>> local_counts(
            actual_threads,
            std::vector<int>(k, 0)
        );

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();

            #pragma omp for schedule(static)
            for (int i = 0; i < n; i++) {
                int cluster = labels[i];
                local_counts[tid][cluster]++;

                for (int d = 0; d < dim; d++) {
                    local_sums[tid][cluster][d] += data[i][d];
                }
            }
        }

        //combine accumulators
        std::vector<std::vector<double>> new_centroids(k, std::vector<double>(dim, 0.0));
        std::vector<int> counts(k, 0);

        for (int t = 0; t < actual_threads; t++) {
            for (int c = 0; c < k; c++) {
                counts[c] += local_counts[t][c];
                for (int d = 0; d < dim; d++) {
                    new_centroids[c][d] += local_sums[t][c][d];
                }
            }
        }

        for (int c = 0; c < k; c++) {
            if (counts[c] > 0) {
                for (int d = 0; d < dim; d++) {
                    new_centroids[c][d] /= static_cast<double>(counts[c]);
                }
            } else {
                //keep old centroid if cluster becomes empty
                new_centroids[c] = centroids[c];
            }
        }

        centroids.swap(new_centroids);

        if (changed == 0) {
            break;
        }
    }

    double end = omp_get_wtime();

    KMeansResult result;
    result.runtime_sec = end - start;
    result.inertia = inertia;
    result.iterations = iterations;
    return result;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        std::cerr << "usage: " << argv[0]
                  << " <input_csv> <k> <max_iters> <threads> [max_rows]\n";
        return 1;
    }

    std::string input_csv = argv[1];
    int k = std::stoi(argv[2]);
    int max_iters = std::stoi(argv[3]);
    int threads = std::stoi(argv[4]);

    int max_rows = 0; //0 = use all
    if (argc >= 6) {
        max_rows = std::stoi(argv[5]);
    }

    try {
        std::vector<std::vector<double>> data = load_csv_features(input_csv, max_rows);

        if (data.empty()) {
            std::cerr << "no data loaded\n";
            return 1;
        }

        if (k <= 0 || k > static_cast<int>(data.size())) {
            std::cerr << "invalid k\n";
            return 1;
        }

        KMeansResult result = run_kmeans_openmp(data, k, max_iters, threads);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "rows: " << data.size() << "\n";
        std::cout << "features: " << data[0].size() << "\n";
        std::cout << "k: " << k << "\n";
        std::cout << "max_iters: " << max_iters << "\n";
        std::cout << "threads: " << threads << "\n";
        std::cout << "iterations: " << result.iterations << "\n";
        std::cout << "inertia: " << result.inertia << "\n";
        std::cout << "runtime_sec: " << result.runtime_sec << "\n";
    } catch (const std::exception &e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
