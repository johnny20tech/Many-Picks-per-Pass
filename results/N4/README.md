# N4：rebuttal 補做的實驗（12/08，完成）

起因：OpenReview 五份審稿（6、6、7、8、8）。三個共同問題：確切性（exactness）實際有什麼用、演算法加速與平行加速要分開、
CPU 結果是否只因工作站單通道記憶體（44.8 GB/s）而偏高。腳本：`scripts/sweep_cpu.sh`（沿用，改環境變數）、
`scripts/n4_nano5_cpu.sbatch`、`scripts/n4_overlap.py`。

| 目錄 | 內容 | 回應哪位審稿人 | 狀態 |
|---|---|---|---|
| `onecore/` | 實驗 1：工作站 1 個 P-core（`PCORES=0`，device `i7-14700-P1`），五個 data set，M=4096，base、prune、pool K=64/256/1024，3 次取中位數，設定同 E4b / Table 5 | 2NMJ MW2（演算法 vs 平行加速）、hvQb Q2（1 核是否為 sequential SOTA） | 完成（12/08 14:00–16:33，0 failures） |
| `nano5-cpu/` | 實驗 2：Nano5 H100 節點的 CPU（Xeon Platinum 8480+，2 socket × 56 核，每 socket 8 通道 DDR5），8 執行緒、記憶體綁同一 NUMA node；設定同 Table 5，另加 SIFT M=1024 K=256 的 1/2/4/8 執行緒擴展（同 Figure 5） | 2NMJ MW3、Beed W2、bZGG（硬體相依、單通道） | 完成（job 521519，hgpn06，0 failures） |
| `overlap/` | 實驗 3：已存的非確切序列（RTX 5080 的 dot、SGEMM、TF32 設定；H100 的 dot、SGEMM、TF32）與同設定 exact 序列比較：第一個不同的 pick、之後逐位置相同的比例、子集重疊比例 | 2NMJ MW1、4rbB、Beed、hvQb Q1（確切性的實際影響） | 完成 |
| `cml18-cpu/` | 實驗 2b：cml18（Xeon Gold 6242R，2 socket × 20 核，每 socket 6 通道 DDR4-2933）一個 socket，SIFT、GloVe，M=4096，base 與 pool K=1024，8/16/20 執行緒，3 次中位數（`scripts/n4_cml18_cpu.sh`） | 同實驗 2：伺服器 CPU 用更多核時 pool 是否仍快於 GPU base | 完成（12/08 16:50–17:01，0 failures） |

注意事項：
- Nano5 分割區規定每張 GPU 最多 12 CPU，所以 job 要 1 張 GPU（不使用）＋12 CPU。節點與其他 job 共用（load ~13），
  其他 job 的記憶體流量無法控制，Xeon 的數字要帶這個但書。
- 帳號只在 `sbatch -A` 指令上給，不寫進腳本。

## 實驗 3 結果（`overlap/overlap.csv`，168 條序列，123 條與 exact 不同）

- FP32 的非確切 flush（dot、SGEMM，RTX 5080 與 H100）：分歧只是近似平手的點互換順序，**最後的子集與 exact 100% 相同**；
  分歧後逐位置相同的比例 M=1024 為 0.96–0.99、M=4096 為 0.93–0.99、M=16384 為 0.78–0.96。
- H100 的 TF32：子集本身不同。M=4096 時與 exact 子集重疊 GloVe 9%（第 28 個 pick 起分歧）、NYTimes 25%（48）、
  GIST 98%（65、147）；SIFT 不分歧。
- 所以論文引言「one changed pick changes every later pick」對 FP32 的 near-tie 不精確：順序會再對齊、子集不變。
  rebuttal 與 camera-ready 要改成：FP32 改的是順序（依賴順序或前綴的用途才受影響），低精度（TF32）改的是子集。

## 實驗 1 結果（`onecore/`，完成，全部 IDENTICAL）

M=4096，工作站 1 個 P-core 對照 8 P-core（Table 5 / E4b，6 次中位數）。pool 取各自最快 K（單核與 8 核的 K* 相同）。

| Data set | base₁ (s) | prune₁ | pool₁ (s, K) | 演算法加速 pool₁/base₁ | base 8 核擴展 | pool 8 核擴展 | 8 核總加速（Table 5） | pool₈ vs 最佳單核（base₁/prune₁） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fashion | 45.90 | 1.63× | 5.748 (256) | 7.98× | 2.96× | 7.29× | 19.7× | 35.7×（vs prune₁） |
| NYTimes | 89.97 | 1.01× | 8.915 (1024) | 10.09× | 3.33× | 7.53× | 22.9× | 75.0×（vs prune₁） |
| GloVe | 119.02 | 0.91× | 12.258 (1024) | 9.71× | 2.65× | 7.58× | 27.7× | 73.6×（vs base₁） |
| SIFT | 137.16 | 0.88× | 13.817 (1024) | 9.93× | 2.85× | 7.62× | 26.7× | 75.6×（vs base₁） |
| GIST | 981.82 | 1.25× | 109.0 (1024) | 9.01× | 2.67× | 7.84× | 26.4× | 56.5×（vs prune₁） |

- 分解：8 核總加速 = 演算法加速（8.0–10.1×）× pool 擴展（7.3–7.8×）÷ base 擴展（2.65–3.33×）。
  單通道上 base 8 核只擴展 2.7–3.3×（記憶體受限），pool 幾乎線性；Table 5 的 19.7–27.7× 裡約 8–10× 是演算法本身，
  其餘約 2.5× 來自 pool 能用到 base 用不到的核心。Nano5 多通道上 base 擴展 7.0×，總加速就回到演算法的 8.8–13.3×（實驗 2）。
- 單核時 pool 對最佳 sequential（base 或 prune 取快者）仍快 4.9–10.0×（Fashion 最低，因 prune 在 Fashion 有效）。
- MAX-DIV（Table S10）另外比較，不在此表。

## 實驗 2 結果（`nano5-cpu/`，完成，全部 IDENTICAL）

M=4096，8 執行緒（Xeon 8480+）對照工作站 8 P-core（Table 5）：

| Data set | Xeon base (s) | Xeon prune | Xeon pool 最快 (s, K) | Xeon 加速 | 工作站加速 | Xeon pool / RTX 5080 base |
|---|---:|---:|---:|---:|---:|---:|
| Fashion | 11.80 | 1.75× | 1.338 (256) | 8.8× | 19.7× | 1.38× 慢 |
| NYTimes | 22.77 | 0.99× | 2.043 (1024) | 11.2× | 22.9× | 1.38× 慢 |
| GloVe | 36.84 | 0.89× | 2.777 (1024) | 13.3× | 27.7× | 1.21× 慢 |
| SIFT | 40.56 | 1.01× | 3.113 (1024) | 13.0× | 26.7× | 1.27× 慢 |
| GIST | 273.04 | 1.27× | 24.84 (1024) | 11.0× | 26.4× | 1.43× 慢 |

- 多通道下 base 只比工作站快 1.19–1.35×，pool 卻慢 1.70–1.80×（計算受限，Xeon 單核時脈較低、AVX2 吞吐較低），
  所以加速從 19.7–27.7× 降到 8.8–13.3×；輪數與工作站相同（批次只取決於資料）。
- SIFT M=1024 K=256 擴展（1/2/4/8 執行緒）：base 71.29 / 35.63 / 19.14 / 10.20 s，8 執行緒 6.99×（工作站只有 2.8×，
  被單通道卡住）；pool 7.49 / 3.75 / 1.91 / 0.973 s，7.70×。pool 對 base 在 1 執行緒 9.5×、8 執行緒 10.5×：
  多通道機器上，加速幾乎全是演算法本身（少掃資料），平行化對兩者一樣好。
- 結論給 rebuttal：審稿人說的對，工作站的 CPU 加速有一半來自 base 被單通道卡住；在伺服器 CPU 上 pool 仍快 8.8–13.3×、
  輸出相同，但「8 核 CPU pool 快於 RTX 5080 base」只在工作站成立。

## 實驗 2b 結果（`cml18-cpu/`，完成，全部 IDENTICAL）

cml18 socket 1（核心 20–39，`OMP_PLACES=cores`，記憶體靠 first touch 留在同 socket；機器沒有 numactl）。
共用機器，跑步期間 load 11–28，其他使用者的負載無法控制。RTX 5080 base 取 E3 的中位數（SIFT 2.450 s、GloVe 2.296 s）。

| Data set | 執行緒 | base (s) | pool K=1024 (s) | 加速 | pool vs RTX 5080 base |
|---|---:|---:|---:|---:|---:|
| SIFT | 8 | 49.94 | 2.812 | 17.8× | 1.15× 慢 |
| SIFT | 16 | 32.92 | 1.549 | 21.3× | 1.58× 快 |
| SIFT | 20 | 30.84 | 1.296 | 23.8× | 1.89× 快 |
| GloVe | 8 | 45.66 | 2.663 | 17.2× | 1.16× 慢 |
| GloVe | 16 | 28.73 | 1.426 | 20.2× | 1.61× 快 |
| GloVe | 20 | 27.61 | 1.271 | 21.7× | 1.81× 快 |

- 同樣 8 核，伺服器 CPU 的 pool 比 RTX 5080 base 慢（cml18 1.15×、Nano5 1.21–1.27×），因為單核比 14700 P-core 慢。
- 用滿一個 socket（20 核），pool 比 RTX 5080 base 快 1.8–1.9×，加速 21.7–23.8×。
- 8→20 執行緒：pool 擴展 2.10–2.17×（理想 2.5×），base 只擴展 1.62–1.65×；base 在 20 核讀 68–70 GB/s
  （理論 140.8 GB/s），已接近記憶體上限，pool 仍受計算限制。
- 給 rebuttal：「CPU pool 快於 GPU base」不是單通道工作站特有，但需要的核心數取決於單核速度：工作站 8 P-core 就夠，
  伺服器 CPU 要約 10 核以上（cml18 16 核已快 1.6×）。
