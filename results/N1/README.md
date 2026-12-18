# N1：審稿後補做的實驗（12/04 過夜，RTX 5080 工作站）

`scripts/overnight_n1.sh`（stage 0–8）與 `scripts/n1_dot.sh`（dot flush）。所有序列檢查都通過。`logs/` 是各 stage 的完整輸出。

| 目錄 | 內容 | 結果 |
|---|---|---|
| `e3cert/`、`e4b/` | 用修正後（certified）的 pruning 程式重跑 GPU prune、pool+prune 與 CPU 全部方法 | GPU prune 差 <0.1%，CPU ±2%；pool+prune 在 BT=32 快 7–34%（sm_90 暫存器 64，舊版 96；`regs-*.txt`），BT=64 慢 3–5%。已複製到 `results/E3`、`results/E4b`，`make_figures.py` 會用新檔（newest wins） |
| `c3/` | adaptive K 對固定 K = 64, 128, 256, 512, 1024 | K=128 從不是最快的固定 K；adaptive 贏 25/30，10% 內 28/30，幾何平均 0.986（固定 K=256 為 1.028） |
| `smallm/` | M = 64、256 | GPU M=64 4.6–15.7×，M=256 9.6–24.0×；CPU M=256 14.1–29.7× |
| `adv/` | 對抗性資料：4096 群 × 300 點，D=128，eps=1e-6（`code/tools/gen_clusters.cpp`） | K≤256 每輪約 1 點：GPU 0.71–0.73×，CPU 0.98–1.00×；K=1024 GPU 1.8×、CPU 3.6× |
| `gemm/` | cuBLAS SGEMM（norm expansion）flush，`fps_gpu_gemm --flush gemm/tf32` | 相對 exact 0.36–1.25×；TF32 時間與序列和 FP32 相同（不報告） |
| `dot/` | 同一個 tiled kernel 改成 norm expansion（`--flush dot`） | 比 exact 快 1.02–1.20×；第一個不同的 pick：GIST 244、Fashion 453、NYTimes 762、GloVe 1393、SIFT 無；covering radius 只在 M=16384 的 Fashion、NYTimes 差 ≤3e-5（相對） |
| `logs/stage6.log` | STREAM 式頻寬（`code/tools/triad.c`） | 8 P-core 只讀 43.5 GB/s（單條 DDR5-5600，峰值 44.8） |
| `logs/stage7.log` | crosscheck + M=16384 CPU 對 7 種 GPU 設定 | crosscheck 通過（200 + 830）；M=16384 35/35 相同 |
| `advauto/` | 對抗性資料上的 adaptive K（M=1024、4096，BT=16、32） | 卡在 K=64（約 99% 的輪），和固定 K=64 一樣 0.73×；序列和 base 相同（`seqcheck.txt`） |
