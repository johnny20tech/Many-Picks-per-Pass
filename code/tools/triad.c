// STREAM-style memory bandwidth test (task N1): read-only sum (what an FPS pass does), copy and triad on three double arrays far larger than the L3,
// OpenMP static schedule, best of R repetitions. Bytes counted as in STREAM (read 8, copy 16, triad 24 per element; no
// write-allocate traffic).
// Build: gcc -O3 -fopenmp -march=native triad.c -o triad
// Usage: OMP_NUM_THREADS=8 taskset -c 0,2,...,14 ./triad [n=1<<26] [reps=20]
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    long n = argc > 1 ? atol(argv[1]) : (1L << 26);
    int reps = argc > 2 ? atoi(argv[2]) : 20;
    double *a = malloc(n * sizeof(double)), *b = malloc(n * sizeof(double)), *c = malloc(n * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "out of memory\n"); return 1; }
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) { a[i] = 1; b[i] = 2; c[i] = 0; }
    double bestCopy = 1e30, bestTriad = 1e30, bestRead = 1e30, s = 3.0, sum = 0;
    for (int r = 0; r < reps; r++) {
        double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; i++) c[i] = a[i];
        double t1 = omp_get_wtime();
#pragma omp parallel for schedule(static)
        for (long i = 0; i < n; i++) a[i] = b[i] + s * c[i];
        double t2 = omp_get_wtime();
        double rs = 0;
#pragma omp parallel for schedule(static) reduction(+ : rs)
        for (long i = 0; i < n; i++) rs += b[i];
        double t3 = omp_get_wtime();
        sum += rs;
        if (t3 - t2 < bestRead) bestRead = t3 - t2;
        if (t1 - t0 < bestCopy) bestCopy = t1 - t0;
        if (t2 - t1 < bestTriad) bestTriad = t2 - t1;
    }
    printf("threads=%d n=%ld read=%.1f GB/s copy=%.1f GB/s triad=%.1f GB/s (check %.1f %.1f)\n",
           omp_get_max_threads(), n, 8.0 * n / bestRead / 1e9, 16.0 * n / bestCopy / 1e9, 24.0 * n / bestTriad / 1e9,
           a[n / 2], sum);
    return 0;
}
