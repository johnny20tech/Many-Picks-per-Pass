// N3/I: GPU cost of converting row-major data to the column-major layout fps_gpu reads.
// Reads a fps .bin file (int32 N, D, then column-major floats), builds the row-major matrix on the device
// (untimed), then times a tiled shared-memory transpose row-major -> column-major: one warm-up, median of REPS,
// each between cudaEvents. Checks the result against the file.
//   transpose_cost FILE.bin [REPS]
// Output: one line "name N D median_s GB/s(read+write)".
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <string>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
constexpr int T = 32, R = 8;
// in: rows x cols (row-major), out: cols x rows (row-major), i.e. out = in^T
__global__ void transposeK(const float* __restrict__ in, float* __restrict__ out, long rows, int cols) {
    __shared__ float tile[T][T + 1];
    long r0 = (long)blockIdx.y * T; int c0 = blockIdx.x * T;
    for (int j = threadIdx.y; j < T; j += R) {
        long r = r0 + j; int c = c0 + threadIdx.x;
        if (r < rows && c < cols) tile[j][threadIdx.x] = in[r * cols + c];
    }
    __syncthreads();
    for (int j = threadIdx.y; j < T; j += R) {
        int c = c0 + j; long r = r0 + threadIdx.x;
        if (r < rows && c < cols) out[(long)c * rows + r] = tile[threadIdx.x][j];
    }
}
static void launch(const float* in, float* out, long rows, int cols) {
    dim3 b(T, R), g((cols + T - 1) / T, (unsigned)((rows + T - 1) / T));
    transposeK<<<g, b>>>(in, out, rows, cols);
}
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: transpose_cost FILE.bin [REPS]\n"); return 1; }
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    FILE* f = fopen(argv[1], "rb"); if (!f) { perror(argv[1]); return 1; }
    int hd[2]; if (fread(hd, 4, 2, f) != 2) return 1;
    long N = hd[0]; int D = hd[1];
    std::vector<float> X((size_t)N * D);
    if (fread(X.data(), 4, X.size(), f) != X.size()) { fprintf(stderr, "short file\n"); return 1; }
    fclose(f);
    float *col0, *row, *col;
    size_t bytes = X.size() * 4;
    CK(cudaMalloc(&col0, bytes)); CK(cudaMalloc(&row, bytes)); CK(cudaMalloc(&col, bytes));
    CK(cudaMemcpy(col0, X.data(), bytes, cudaMemcpyHostToDevice));
    launch(col0, row, D, (int)N);  // column-major (D x N) -> row-major (N x D), untimed
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    launch(row, col, N, D);  // warm-up
    CK(cudaDeviceSynchronize());
    std::vector<float> t;
    for (int i = 0; i < reps; i++) {
        CK(cudaMemset(col, 0, bytes));
        CK(cudaEventRecord(a)); launch(row, col, N, D); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms / 1000.f);
    }
    CK(cudaGetLastError());
    std::vector<float> Y(X.size());
    CK(cudaMemcpy(Y.data(), col, bytes, cudaMemcpyDeviceToHost));
    if (Y != X) { fprintf(stderr, "MISMATCH\n"); return 1; }
    std::sort(t.begin(), t.end());
    double med = t[t.size() / 2];
    std::string name = argv[1]; name = name.substr(name.find_last_of('/') + 1);
    printf("%s %ld %d %.6f %.1f\n", name.c_str(), N, D, med, 2.0 * bytes / med / 1e9);
    return 0;
}
