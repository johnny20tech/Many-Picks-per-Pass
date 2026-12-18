// Adversarial input for the pool (task N1): C tight clusters of S points each in D dimensions, written in the
// column-major .bin format of fps_gpu / fps_cpu (int32 N, int32 D, then X[k*N + i]).
// Cluster centers are uniform in [0,1)^D; each point adds uniform noise in [-eps, eps) per coordinate. When S > K,
// the K+1 farthest points of a round all lie in the farthest cluster, the first pick drops the rest of that cluster
// to almost 0, and the round certifies one pick: the pool's worst case.
//
// Build: g++ -O2 -std=c++17 gen_clusters.cpp -o gen_clusters
// Usage: gen_clusters OUT.bin [C=4096] [S=300] [D=128] [eps=1e-3] [seed=1]
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: gen_clusters OUT.bin [C] [S] [D] [eps] [seed]\n"); return 2; }
    int C = argc > 2 ? atoi(argv[2]) : 4096, S = argc > 3 ? atoi(argv[3]) : 300, D = argc > 4 ? atoi(argv[4]) : 128;
    double eps = argc > 5 ? atof(argv[5]) : 1e-3;
    unsigned seed = argc > 6 ? (unsigned)atoi(argv[6]) : 1;
    long N = (long)C * S;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u(0, 1), e(-eps, eps);
    std::vector<float> cen((size_t)C * D), X((size_t)N * D);
    for (auto& v : cen) v = (float)u(rng);
    // point i belongs to cluster i % C, so clusters are interleaved in index order
    for (long i = 0; i < N; i++) {
        long c = i % C;
        for (int k = 0; k < D; k++) X[(size_t)k * N + i] = (float)(cen[(size_t)c * D + k] + e(rng));
    }
    FILE* f = fopen(argv[1], "wb");
    if (!f) { perror(argv[1]); return 1; }
    int hd[2] = {(int)N, D};
    fwrite(hd, 4, 2, f);
    fwrite(X.data(), 4, X.size(), f);
    fclose(f);
    fprintf(stderr, "wrote %s: N=%ld D=%d (%d clusters of %d, eps=%g)\n", argv[1], N, D, C, S, eps);
    return 0;
}
