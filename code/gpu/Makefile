# make            build fps_gpu
# make test       quick self-check on a small dataset (needs DATA=path/to/file.bin)
NVCC ?= nvcc
NVFLAGS ?= -O3 -std=c++17 -allow-unsupported-compiler
# CUDA 12.4 cannot target sm_120 (RTX 5080) directly; the default PTX is JIT-compiled by the driver.

fps_gpu: fps_gpu.cu ../prune_prefix.h
	$(NVCC) $(NVFLAGS) $< -o $@

test: fps_gpu
	@for m in base prune pool pool+prune; do ./fps_gpu --data $(DATA) --M 1024 --K 256 --method $$m --reps 1 --verify --stats || exit 1; done

clean:
	rm -f fps_gpu

.PHONY: test clean
