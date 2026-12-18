# N3：審稿 v7 後補做的實驗（12/04 下午，RTX 5080 工作站 + Nano5 H100）

腳本：`scripts/n3_fused.sh`、`n3_h100.sbatch`（PART=J、K）、`n3_ncu.sh`、`n3_maxdiv.py`、`n3_summary.py`；程式：`code/gpu/fps_gpu.cu` 新增 `--fused`，`code/gpu/transpose_cost.cu`。

| 目錄 | 內容 | 結果 |
|---|---|---|
| `fused/`、`fused.log`、`fused16k.log` | J：base 加 `--fused`（argmax 併進 update kernel，64-bit atomicMax，pick 留在 device，每 pick 不同步 host），RTX 5080，M=1024/4096/16384 | 序列全相同；fused 是 base 的 0.93–1.13×；對兩者中較快者，pool 14.4–28.5× |
| `h100/fused/`、`h100/n3-n3-h100-516537.log` | J：同上，H100（Nano5 job 516537） | fused 比 base 快 1.46–1.74×（GIST 1.09×）；pool 對 fused 4.6–8.8×（固定 K=256、BT=16：4.0–8.5×） |
| `h100/h100k/`、`h100/n3-n3-h100-516538.log` | K：H100，M=4096，exact pool（ppt 1/2/4 × BT 16/32/64）與 SGEMM、TF32、dot flush（BT=32），`--radius`、序列 | SGEMM 1.5–2.9×、TF32 1.9–5.6×、dot 1.06–1.10× 快於 exact；TF32 在第 28–147 個 pick 分歧，半徑差 ≤2e-4；ppt>1 最佳設定慢 9–25% |
| `ncu/` | G：Nsight Compute 2026.4，RTX 5080，GIST（K=1024）、SIFT（K=256），BT=16/32，及 base | SIFT：IPC 2.8/4（70%），FP32 pipe ~50%；GIST BT=16 DRAM 92%，BT=32 DRAM 73%、issue 53%；主要 stall 是 long scoreboard，occupancy 65%（暫存器限制） |
| `transpose/` | I：row-major→column-major 轉置（GPU，tiled smem），M 無關 | 0.46–9.6 ms（~800 GB/s）；佔 pool 時間 M=4096 0.8–1.4%、M=256 7.5–21%、M=64 14–56% |
| `maxdiv/` | H：MAX-DIV 0.21.8 FPS 初始化（單執行緒，pin 在 1 個 P-core）vs 我們的 CPU pool（1 核、8 P-core），K=256/1024，M=1024/4096 | 20 組設定輪數全與我們相同；我們 1 核快 2.5–5.3×、8 核快 17.9–36.4×；17/20 和循序 FPS 分歧：NYTimes、SIFT、GIST 是重複點、Fashion 是整數距離相等（exact tie），GloVe 是 fastmath 重排加總造成的 near-tie（`scripts/n3_maxdiv_ties.py`） |
