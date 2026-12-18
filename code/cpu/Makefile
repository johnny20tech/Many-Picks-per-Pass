# Build: make        Needs GCC with OpenMP and a CPU with AVX2 + FMA.
# -ffp-contract=off keeps the compiler from fusing other multiply-adds, so every distance uses
# exactly the operation order written in the source (same as the GPU kernels).
CXX ?= g++
CXXFLAGS ?= -O3 -march=native -mavx2 -mfma -std=c++17 -fopenmp -ffp-contract=off -Wall -Wextra

fps_cpu: fps_cpu.cpp ../prune_prefix.h
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f fps_cpu

.PHONY: clean
