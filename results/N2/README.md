# N2：審稿 v6 後補做的實驗（12/04 中午，RTX 5080 工作站）

所有 pool 序列都和同起點的 base 相同。腳本：`scripts/n2_highd.sh`、`n2_start.sh`、`n2_probe.sh`、`n2_ppt.sh`。

| 目錄 | 內容 | 結果 |
|---|---|---|
| `highd.log`、`highd/` | 合成資料 D=1536（N=1M）、D=4096（N=250k），100 群，eps=0.1（`code/tools/gen_clusters.cpp`），M=4096 | base 904/874 GB/s；pool 22.6×、22.2×（K=1024，BT=32） |
| `start/` | `--start`：每個資料集 3 個起點，K=256、BT=32、M=4096 | 加速和從 0 開始差 ≤4%，15/15 相同 |
| `c3probe/`、`advprobe/` | adaptive K 加 `--Kprobe 16`（新預設）：連 16 輪 ≤2 個 pick 就試 Kmax 一次 | 一般資料：和舊版差 ≤1.6%，贏 24/30，10% 內 29/30，幾何平均 0.986；對抗性資料：從 0.73× 變成 1.72–1.78× |
| `ppt/` | `--ppt 2/4`：flush 每個 thread 處理 2 或 4 個點 | 序列相同（30/30，M=1024），但最快設定比 1 個點慢 7–16% |
| `regs-sm120*.txt` | 用 Triton 的 ptxas-blackwell（CUDA 12.9）讀 sm_120 暫存器 | pool+prune BT=32：76（修正前 95）；不含 pruning：48/64/96 |
