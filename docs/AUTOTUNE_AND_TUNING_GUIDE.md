# Weave 成本模型自动选参与调优指南（Cost Model v3）

---

## 1. 核心结论

**Weave 的运行参数不是按全局 Token 数 `S` 分桶黑盒搜索出来的，而是由“一次性实测硬件常数（L0） + 每个已编译 variant 的实测算子成本（L1） + 本步实时路由特征（L2）”在线直接算出来的。**

传统的按 `S` 分桶静态配置之所以不够，是因为在同一个全局 Token 数 `S` 下，路由分布的偏斜度与跨卡命中率会大幅改变活跃专家数、GEMM 的 M-tile 总数（即专家权重从 HBM 流式读取的遍数）以及暴露在关键路径上的跨卡流量，从而直接翻转最优的 GEMM 分块元组与通信配置。例如在 B300 EP1 `qwen3.8-2.4t` 实测中（来源：`agent_logs/fetched/val_q38_ep1_v2.json`），同样是 `S=1024`，`uniform` 路由最优为 `bm32`，而 `skew` 路由最优翻转为 `bm96`（比编译默认快 **14.5%**，`model/compiled_default = 0.85514`），`zipf:1.5` 则选 `bm128`（快 **16.0%**，`0.84030`）。这些差异只能从当步路由特征在线算出，无法靠 `S` 分桶表预先静态指定。

---

## 2. 三层输入（L0 硬件常数 → L1 算子成本 → L2 每步路由特征）

整套成本模型（`deep_gemm/mega/costmodel.py`）将物理机制解耦为职责清晰的三层输入：

### 2.1 L0：硬件常数（`deep_gemm/mega/hwprobe.py`，每种 GPU × EP 测一次，与模型无关）

`hwprobe.py` 自动调用 `nvcc` 编译微基准 `deep_gemm/mega/hwprobe/mb.cu`，在目标 GPU 组上直接实测底层存储与跨卡互连原语，归约为 `HwProfile`（schema `weave_costmodel_hw/v1`）：

| 字段 | 测量原语（`mb.cu`） | 单位 | 物理含义与用途 |
|---|---|---|---|
| `b_hbm_gbps` | `hbm_read`（每 SM 16 warp × 4 KiB 在途，扫 SM 数取峰值） | GB/s | 全卡流式 HBM 读带宽，直接决定单专家一遍权重读取的物理时间下界 $t_{w,\min} = W_e / B_{\text{hbm}}$ |
| `b_copy_gbps` | `copy`（`fan=1`，计读 + 写总字节） | GB/s | 本地 HBM→HBM 拷贝带宽（片外重排 / 去重扇出的带宽上界） |
| `l_peer_us` | `lat`（L2 驻留跨卡指针追逐链第二遍） | µs | 跨卡依赖读单跳延迟 |
| `l_flag_us` | `flag`（`st.release.sys` → `ld.acquire.sys` 往返除 2 中位数） | µs | 跨卡系统级屏障 / 信号单程延迟 |
| `b_w_gbps` | `p2p_read`（32 SM × 1 warp 延迟受限区吞吐 / 32） | GB/s / warp | 单 warp 跨卡拉取带宽随每 warp 在途字节 $q \in \{512, 1024, 2048, 4096, 8192\}$ 的变化 |
| `b_in_gbps` | `a2a_read`（全卡并发互拉，按 `(warps/SM, active_SMs)` 归约） | GB/s | 单卡入向（Dispatch 拉取）带宽曲线 $B_{\text{in}}(D, w)$，给出远端拉取下界 $\text{row}_{\text{in}} / B_{\text{in}}$ |
| `b_out_gbps` | `a2a_write`（全卡并发 posted-store，同口径归约） | GB/s | 单卡出向（FC2 Scatter 写回）带宽曲线 $B_{\text{out}}(K, w)$ |

> **关键物理事实（读写不对称）**：跨卡拉取（load）受 Little 定律“在途字节 / 跨卡延迟”约束，需要大量并发 warp 与足够的单 warp 在途字节 $q$ 才能打满链路；而跨卡写回（posted store）无需等待返回，少量 SM 即可打满出向带宽。

#### 三款 NVIDIA 硬件实测 L0 常数对照

| 指标 | B300 EP4（`mail-25`，sm_103a，148 SM）¹ | B300 EP1（`mail-25`，sm_103a，148 SM）² | B200 节点 / L20A EP2（`mail-22`，sm_100，152 SM）³ | H20 EP4（`mail-19`，sm_90，78 SM）⁴ |
|---|---:|---:|---:|---:|
| `b_hbm_gbps` (GB/s) | **6602.99** | **6620.16** | **6848.67** | **2663.41**⁵ |
| `b_copy_gbps` (GB/s) | **6121.38** | **6195.67** | **6397.86** | **3076.62** |
| `l_peer_us` (µs) | **1.5322** | NaN（单卡） | **1.8018** | **0.8121** |
| `l_flag_us` (µs) | **2.5434** | NaN（单卡） | **2.1388** | **1.3567** |
| `b_w` @ `512 / 1024 B` (GB/s) | `0.5291 / 0.5528` | – | `0.5116 / 0.5244` | `1.0700 / 0.8844` |
| `b_w` @ `2048 / 4096 / 8192 B` (GB/s) | **`1.0950` / `1.1075` / `1.1138`** | – | **`1.0459` / `1.0537` / `1.0566`** | `1.1094 / 1.1144 /` **`2.1791`** |
| 全 SM `B_in` @ `w=2 / 4 / 8` (GB/s) | `298.67 /` **`554.76`** `/ 639.79`⁶ | – | `307.75 /` **`583.55`** `/ 643.62`⁷ | `166.59 /` **`286.30`** `/ 304.50`⁸ |
| 全 SM `B_out` @ `w=2 / 4 / 8` (GB/s) | `690.95 /` **`696.73`** `/ 698.07` | – | `695.31 /` **`699.01`** `/ 699.79` | `341.10 /` **`342.37`** `/ 344.34`⁹ |

*数据来源注释*：
- ¹ `agent_logs/fixtures/hw_b300_ep4.json`（由 `autotune_logic_20261126/data/b300_{pass1,sweep}.jsonl` 按设计固定 `U=4` 归约）；B300 EP2（`hw_b300_ep2.json`）待 TASK G 完成后补充。
- ² `agent_logs/fetched/hw_ep1.json` 及 `agent_logs/fetched/hw_raw_ep1.jsonl`（25 行）。
- ³ `agent_logs/fetched_H/hw_ep2.json` 及 `agent_logs/fetched_H/hw_raw_ep2.jsonl`（442 行；主机实测设备名为 `NVIDIA L20A`，CC 10.0，152 SM）。
- ⁴ `autotune_logic_20261126/data/h20_{pass1,sweep}.jsonl` 经 `hwprobe.reduce` 归约。
- ⁵ H20 在每 SM 16 warp × 4 KiB（64 KiB/SM）在途字节下读带宽为 `2663.41 GB/s`，尚未完全触及 HBM 物理峰值（`copy` 读写合计达 `3076.62 GB/s`）。
- ⁶ B300 EP4 在 128 SM、`w=8` 时 `B_in` 达 `915.09 GB/s`（148 SM 全开时静态切分存在慢 SM 拖尾，回落至 `639.79 GB/s`）。
- ⁷ L20A EP2 在 128 SM 时 `B_in(w=4)=596.75 GB/s`、`B_in(w=8)=1685.64 GB/s`。
- ⁸ H20 EP4 若固定 `U=4`，`B_in(64, w=4)=257.07 GB/s`、`B_in(78, w=4)=254.20 GB/s`（64 SM 即已饱和）；全 `U` 取优时 64 SM `w=8` 峰值为 `331.42 GB/s`。
- ⁹ H20 EP4 在 64 SM `w=4` 时 `B_out=357.76 GB/s`，且仅用 16 SM × 8 warp 即达 `354.44 GB/s`。

---

### 2.2 L1：每个 Variant 的算子成本系数（`deep_gemm/mega/costmodel_calibrate.py`）

针对特定模型形状 `(E, K, H, I, mma_type)` 与 EP 并行度，标定器在受控合成路由上测量每个候选 variant $v$ 的真实 Kernel 耗时，拟合成统一的 v3 线性成本模型（跨 EP 组取瓶颈最慢卡 $\max_j$）：

$$T_v = T_{0,v} + \max_{j \in [0, \text{EP})} \Big[ \tau_v \cdot \text{experts}_j + \tau_{x1,v} \cdot (k_{1,j} - \text{experts}_j) + \tau_{x2,v} \cdot (k_{2,j} - \text{experts}_j) + \gamma_v \cdot \text{rows}_j + \pi_v \cdot r_{\text{in},j} + \psi_v \cdot u_{\text{in},j} \Big]$$

#### 各项系数的物理含义与 L0 下界对照

| 系数 | 单位 | 物理含义 | L0 物理下界 / 参照值与实测核对 |
|---|---|---|---|
| $T_0$ | µs | 与路由工作量无关的每步固定成本（Kernel 启动、Grid 同步屏障、尾部 Combine 底噪） | 小负载空转下限（`qwen3.5-35b` EP1 实测约 `30.7–33.9 µs`） |
| $\tau$ | µs / 活跃专家 | 活跃专家**首个 M-tile** 成本：GEMM1 + GEMM2 各从 HBM 流式读一遍该专家权重 + 首块 MMA | **下界** $t_{w,\min} = W_e / B_{\text{hbm}}$（Blackwell FP4+UE8M0：$W_e = 3HI(0.5 + 1/32)$）。<br>• B300 EP1 `qwen3.8-2.4t`（$W_e=26.74\text{ MB}$）：下界 **`4.039 µs`**，v2 实测 `bm16..bm128` 为 **`4.126–4.593 µs`**（下界的 `1.02x–1.14x`，来源：`agent_logs/profiles/op_q38_ep1_v2.json`）。<br>• B300 EP1 `qwen3.5-35b`（$W_e=1.67\text{ MB}$）：下界 **`0.2524 µs`**，v2 实测 `bm16..bm128` 为 **`0.402–0.422 µs`**（下界的 `1.59x–1.67x`，小专家受流水填充下限主导，来源：`agent_logs/fetched/op_q35_ep1_v2.json`）。 |
| $\tau_{x1}, \tau_{x2}$ | µs / 后续块 | 同一专家第 2 个及后续 GEMM1 / GEMM2 M-tile 的边际成本（权重部分驻留 L2 Cache，故小于 $\tau$） | 当 `BM1 == BM2` 时 $k_1 \equiv k_2$，$\tau_{x2}$ 自动并入 $\tau_{x1}$（对应 EP1 v2 的 4 项模型 `tau_extra_us`）。例如 B300 EP1 `bm64`：q38 上 $\tau=4.354\text{ µs} > \tau_{x1}=3.428\text{ µs}$；q35 上 $\tau=0.404\text{ µs} > \tau_{x1}=0.301\text{ µs}$。 |
| $\gamma$ | µs / 行 | 每条本地路由 slot 行的激活搬运、量化/反量化与尾声开销 | B300 EP1 v2 实测：q38（`H=8192`）`bm32..bm128` 为 `10.9–13.8 ns/row`；q35（`H=2048`）为 `1.4–2.9 ns/row`。 |
| $\pi, \psi$ | µs / 远端行 | 每个收到的远端 slot $r_{\text{in}}$（含 Dispatch 拉取 + FC2 远端写回）与去重远端 token $u_{\text{in}}$ 的**暴露（exposed）**通信成本 | L0 裸链路参照为 $\text{row}_{\text{in}} / B_{\text{in}}(D,w) + \text{row}_{\text{out}} / B_{\text{out}}$。若跨卡通信被本地 GEMM 完全掩盖则 $\pi, \psi \approx 0$；若通信在关键路径上则趋近 L0 参照值。（B300 / B200 EP2 实测 $\pi$ 对照待 TASK G / H3 完成后填入第 5.2 节。） |

#### 标定路由设计（正交可辨识，绝不使用验证/生产路由）

1. **单卡/本地分集 `grid_topk(E, K, world, a, r)`**：令每卡恰好激活 $a$ 个专家、每个活跃专家精确收到 $r$ 行。通过改变活跃专家档位（全满 $a_{\text{hi}}$、`0.5·a_hi`、`0.25·a_hi`）将 $T_0$ 与专家项分离；通过扫描 $r \in \{1, 2, 4, \dots, 512\}$ 跨越各候选 `BM` 的整除边界，将首块 $\tau$、后续块 $\tau_x$ 与每行 $\gamma$ 分离。
2. **多卡通信分集 `grid_topk_comm(E, K, world, a, tokens_per_rank, k_remote)`（`--design comm`）**：每卡 $a$ 个活跃专家、每卡 $T$ 个输入 token，每个 token 精确将 $k_{\text{remote}}$ 个 slot 发往其他 rank、其余 $K - k_{\text{remote}}$ 个留在本卡，各活跃专家行数近似相等。此时每卡总行数 $\text{rows} = T \cdot K$ 与 `k_remote` 无关，而 $r_{\text{in}} = T \cdot k_{\text{remote}}$，且 $k_{\text{remote}} = 0 \Rightarrow u_{\text{in}} = 0$，从而在不改变本地 GEMM 工作量的前提下独立测量暴露通信成本 $\pi, \psi$。
3. **自条件化加权拟合（`fit_variant_features`）**：采用相对误差权重 $w_i = 1 / y_i^2$（使小 `S` 与大 `S` 具有同等相对权重），并在加权空间执行贪心 Gram-Schmidt 正交化，自动剔除全零或数值共线的列（例如 EP1 下自动剔除 `pi`、`psi`；对称元组自动剔除 `tau_x2`，记录于 `fit.dropped`）。每个候选在标定前先过编译与 FP32 参考余弦门（`cos > 0.99`）。

---

### 2.3 L2：每步路由特征（在线精确统计）

每步推理根据当前 `topk_idx` 对每个 rank $j \in [0, \text{EP})$ 提取 6 个标量/短字典特征：

| 特征名 | 定义 | 对应成本项 |
|---|---|---|
| `experts` | 本 rank 本地专家中命中行数 $m_e > 0$ 的活跃专家数 | $\tau \cdot \text{experts}$ |
| `k1`, `k2` | $\sum_{e} \lceil m_e / \text{BM}_1 \rceil$、$\sum_{e} \lceil m_e / \text{BM}_2 \rceil$（本地 GEMM1 / GEMM2 的 M-tile 总数） | $\tau_{x1}(k_1 - \text{experts}) + \tau_{x2}(k_2 - \text{experts})$ |
| `rows` | $\sum_{e} m_e$（本 rank 本地专家处理的 slot 总行数） | $\gamma \cdot \text{rows}$ |
| `r_in` | 本 rank 从其他 rank 收到的远端 slot 总数（不去重时需拉取的行数，也等于 FC2 需跨卡写回的行数） | $\pi \cdot r_{\text{in}}$ |
| `u_in` | 去重后命中本 rank 的唯一远端 `(src_rank, token)` 对数 | $\psi \cdot u_{\text{in}}$ |

---

## 3. 选择空间：完整 GEMM 元组 + 通信配置均随路由变化

在 v3 成本模型中，`OpProfile.base_env` 置为空 `{}`，候选空间中的每一个 **variant** 都是一个自包含的“计算 + 通信”完整配置：

$$\text{variant} = \underbrace{\texttt{WEAVE\_GEMM1\_CONFIG}}_{\text{BM}_1:\text{STORE}_1:\text{BK}_1:\text{STAGES}_1:\text{EPI}_1} + \underbrace{\texttt{WEAVE\_GEMM2\_CONFIG}}_{\text{BM}_2:\text{STORE}_2:\text{BK}_2:\text{STAGES}_2:\text{EPI}_2} + \underbrace{\text{通信旋钮组合}}_{\texttt{REG\_PULL / SCATTER / DISPATCH\_SMS / WARPS / V\_HEAD}}$$

1. **GEMM1 / GEMM2 完整元组（支持不对称解耦 envelope）**：
   - **Blackwell（SM100 / SM103）**：覆盖对称阶梯（如 `16:8:256`、`32:16:128`、`64:16:128`、`80:8:128:0:2`、`128:32:128:0:1`、`192:32`）、同 `BM` 不同流水/存储切分（如 `g128_s16e2 = 128:16:128:0:2`、`g128_bk256 = 128:32:256:0:1`），以及 **GEMM1 ≠ GEMM2 不对称组合**（如 `bm96 = 96:16 × 96:8`、`bm240 = 240:24 × 240:8`、`g64x128 = 64:16:128 × 128:32:128`、`g96x128 = 96:16 × 128:32`）。
   - **Hopper（SM90）**：使用裸 `BM` 元组（如 `h16`、`h32`、`h32x64`、`h64`、`h128`）。
2. **通信配置也是按步路由选择的候选（而非只由硬件静态决定）**：
   - 候选集同时包含不同通信通路变体（例如 Blackwell v3 在 `bm128` 上展开 `rp2048`、`rp1024`、`comm_smem`（`WEAVE_SCATTER_OWNER=comm_only, WEAVE_SCATTER_STAGING=smem`）、`d50`（`WEAVE_DISPATCH_ACTIVE_SMS=50%`）；Hopper v3 在 `h64` 上展开 `epi`、`comm`、`dw8`、`d85`、`vh10n`）。
   - **物理原因**：是否值得分配更多寄存器给 `REG_PULL_BYTES`、切换异步 `comm_only + smem` Scatter、或腾出部分 SM 提前起算 GEMM1（`DISPATCH_ACTIVE_SMS`），不仅取决于硬件拓扑，更取决于**本步实际有多少远端流量（`r_in`、`u_in`）以及这些流量是否暴露在本地 GEMM 之外**。不同配置拟合出不同的 $(T_0, \tau, \gamma, \pi, \psi)$，在线 `argmin` 自然会在高本地计算偏斜与高跨卡流量场景之间切换最优通信配置。

### 实测案例：同一 `S`、不同路由动态切换配置

- **已验证（B300 EP1，GEMM 元组随路由翻转）**：
  - `qwen3.8-2.4t`（来源：`agent_logs/fetched/val_q38_ep1_v2.json`）：
    - `S=256`：`uniform / concentrated / spread` 选 `bm16`，`skew` 选 `bm32`，`zipf:1.0 / zipf:1.5` 选 `bm80`（`zipf:1.5` 下比编译默认快 **12.6%**）。
    - `S=1024`：`uniform / concentrated / spread` 选 `bm32`，`zipf:1.0` 选 `bm80`，`skew` 选 `bm96`（快 **14.5%**），`zipf:1.5` 选 `bm128`（快 **16.0%**）。
    - `S=4096`：`uniform / concentrated / spread` 选不对称尾声的 `bm96`（`96:16 × 96:8`），而热点集中的 `skew / zipf:1.0 / zipf:1.5` 全部翻转为 `bm128`（全部精准命中实测 oracle，`regret = 0`）。
    - `S=8192`：`uniform / concentrated / spread` 选 `bm192`，而 `skew / zipf:1.0 / zipf:1.5` 全部翻转为 `bm240`。
  - `qwen3.5-35b`（来源：`agent_logs/fetched/val_q35_ep1_v2.json`）：
    - `S=256`：`uniform / concentrated / spread` 选 `bm16`，`skew / zipf:1.0` 选 `bm64`，`zipf:1.5` 选 `bm80`（快 **16.2%**，`0.83790`）。
    - `S=1024`：`uniform / concentrated / spread` 选 `bm64`，`zipf:1.0` 选 `bm96`，`skew / zipf:1.5` 选 `bm128`（快 **6.8%–7.2%**）。
- **EP2 跨路由切换通信配置实测案例（待回填）**：
  > **[PENDING — TASK G (`mail-25` B300 EP2) & TASK H3 (`mail-22` B200/L20A EP2) 执行中]**
  > 待 `val_q38_ep2_v3.json` / `val_q35_ep2_v3.json` 产出后，在此填入同一 `S` 下不同路由（如 `concentrated` 低跨卡流量 vs `spread / uniform / skew` 高跨卡流量）选用不同通信变体（`g128` 默认 vs `g128+rp2048` / `g128+rp1024` / `g128+comm_smem` / `g128+d50`）的具体格点与收益数据。

---

## 4. 运行时流程、CUDA Graph 行为与选择器开销

### 4.1 在线调用链路

```text
weave_mega_moe(y, l1_weights, l2_weights, sym_buffer)
  └─► autotune.select_launch_env(sym_buffer, y, mma_type, ...)
        ├─► [Eager 模式] feat_fn(prof.block_ms())
        │     └─► _gpu_routing_features(sym_buffer, tokens, bms)
        │           • GPU 端一次移位 bincount（clamp_min(-1)+1 避免布尔索引流同步）
        │           • world > 1 时一次 dist.all_reduce(SUM)
        │           • 向量化计算全部候选 BM 的 tiles = (h + bm - 1) // bm
        │           • torch.stack 合并归约后仅做 1 次 .tolist() 拷回 Host
        ├─► [CUDA Graph Capture 模式] 读取 _sticky 缓存或按期望均匀直方图估算（零流同步）
        └─► RuntimeSelector.select(...)
              └─► costmodel.select_features(prof, feats)  ──► argmin_v T_v
                    └─► scoped_env(selection.env) 注入 WEAVE_* 并启动 Kernel
```

### 4.2 双层缓存与 CUDA Graph 行为

- **版本化双层缓存**：`select_launch_env` 读取 `sym_buffer.topk_idx._version`。`RuntimeSelector` 以 `(buffer_key, s_global, version)` 为键直接缓存完整的 `Selection` 对象；`_stats_cache` 以 `(id(sym_buffer), tokens, version, tuple(bms))` 缓存特征字典。同一 `topk_idx` 版本重复调用时完全不触碰 GPU。
- **CUDA Graph 捕获与重放**：当 `torch.cuda.is_current_stream_capturing()` 为真时，选择器绝不调用 `_gpu_routing_features`（避免 `.tolist()` 破坏图捕获），而是优先复用同一 `(buffer_key, s_global)` 最近一次 eager 运行记录的 `_sticky` 最优配置；若尚无 eager 历史（直接冷启动捕图），则用均匀期望直方图 $m_e = \text{round}(S_{\text{global}} \cdot K / E)$ 选出静态最优 variant。**CUDA Graph 重放阶段完全在设备端执行，Host 选择开销严格为 0 µs。**

### 4.3 选择器实测开销与零同步改进方向

在 `mail-25`（B300 EP1，`qwen3.8-2.4t`，`S=4096 uniform`，20 次预热 + 200 次正式调用取中位数，来源：`agent_logs/fetched/selector_overhead.json`）上的实测分解如下：

| 路径 / 子阶段 | 中位数耗时 (µs) | 对比与说明 |
|---|---:|---|
| 旧选择器基线（`WEAVE_COSTMODEL=0`，`cold_start`） | **32.587** | 无 GPU 直方图读取的纯 Host 基线 |
| **新成本模型路径（缓存命中，`cached`）** | **39.676** | **达标（`< 50 µs`）**；端到端验证跨格中位数 q38 为 `42.745 µs`、q35 为 `42.721 µs`（较 v1 Python 逐专家循环的 `413.630 µs` / `245.445 µs` 提速 **6–10×**） |
| **新成本模型路径（每步版本失效，`invalidated`）** | **377.448** | 未达 `< 200 µs` 目标（端到端跨格中位数 q38 `379.754 µs`、q35 `370.420 µs`） |
| └─ 拆解：纯 Python `costmodel.select_features` | **15.732** | 8 个候选 variant 的成本评估与排序本身极快 |
| └─ 拆解：原 histogram-only GPU 调用（含 `.tolist()`） | **172.076** | `bincount` + Host-Device 同步底噪 |
| └─ 拆解：独立 `_gpu_routing_features`（含 `.tolist()`） | **242.569** | 含多 BM tile 归约与单次 `.tolist()` 同步（selector 内封装后为 `277.714 µs`） |

**下一步改进方向（零同步异步流水 / 设备端内联）**：
拆解数据证明，纯 Python 选参仅占 **`15.7 µs`**，95% 以上的失效态耗时来自等待当前流完成 `topk_idx` 统计的 `.tolist()` 同步屏障。后续通过两条路径消除同步：
1. **上一步路由异步拷贝（Async Prev-Step Features）**：利用连续解码/批处理相邻步路由统计高度相关的性质，在步 $t$ 用独立辅助流将特征 `cudaMemcpyAsync` 拷入 Pinned Host Buffer，步 $t+1$ 直接非阻塞读取步 $t$ 已就绪的特征执行 `select_features`，实现**零流同步**（Host 开销降至 `~16 µs`）。
2. **设备端 `CTA0` 在线选档**：对无需重编译 envelope 的参数，直接由 Kernel 内 `CTA0` 读取设备端路由统计并写入全局 policy 字（CUDA Graph 重放内亦可逐帧自适应）。

---

## 5. 端到端验证结果

### 5.1 各硬件 × EP × 模型验证汇总表

验证工具 `tests/bench_costmodel_e2e.py` 在 6 种分布迥异的测试路由（`uniform, skew, zipf:1.0, zipf:1.5, concentrated, spread`）上使用同一组回文窗口同时实测全部候选 variant 与默认基线，检验精度（`cos > 0.99`）与在线选择器一致性：

| 硬件（节点） | EP | 模型（Profile） | 格子数 | `geomean(模型/oracle)` | 最大 regret | 选中最优 variant 比例（含 default oracle 比例） | `geomean(模型/编译默认)` | 预测相对误差中位数（P90） | Spearman 秩相关中位数 | 来源文件 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **B300** (`mail-25`, sm_103a) | 1 | `qwen3.8-2.4t` (**v2 4-term**) | **30** | **1.00364** | **4.041%** (`0.04041`) | **80.0%** (`60.0%`) | **0.96597** | **2.139%** (`10.931%`) | **0.9762** | `agent_logs/fetched/val_q38_ep1_v2.json` |
| **B300** (`mail-25`, sm_103a) | 1 | `qwen3.5-35b` (**v2 4-term**) | **24** | **1.00168** | **2.266%** (`0.02266`) | **87.5%** (`62.5%`) | **0.97773** | **1.605%** (`4.332%`) | **0.9643** | `agent_logs/fetched/val_q35_ep1_v2.json` |
| B300 (`mail-25`, sm_103a) | 1 | `qwen3.8-2.4t` (v1 3-term 基线) | 30 | 1.00362 | 3.991% (`0.03991`) | 83.3% (`60.0%`) | 0.96658 | 3.469% (`10.540%`) | 0.9881 | `agent_logs/fetched/val_q38_ep1.json` |
| B300 (`mail-25`, sm_103a) | 1 | `qwen3.5-35b` (v1 3-term 基线) | 24 | 1.00215 | 3.472% (`0.03472`) | 87.5% (`66.7%`) | 0.97780 | 1.567% (`4.793%`) | 0.9524 | `agent_logs/fetched/val_q35_ep1.json` |
| **B200 / L20A** (`mail-22`, sm_100) | 1 | `qwen3.5-35b` (冷启动冒烟) | **1** (`S=1024`) | **0.99995** (`auto/oracle`) | **0.000%** | 8 arms 全通过 (`cos=0.996847`) | **1.00022** (`auto/default`) | – | – | `agent_logs/fetched_H/smoke_q35_ep1.json` |
| **B300** (`mail-25`, sm_103a) | 2 | `qwen3.8-2.4t` (**v3 comm**) | *[PENDING: 24]* | *[PENDING: TASK G]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | `val_q38_ep2_v3.json` *(运行中)* |
| **B300** (`mail-25`, sm_103a) | 2 | `qwen3.5-35b` (**v3 comm**) | *[PENDING: 24]* | *[PENDING: TASK G]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | `val_q35_ep2_v3.json` *(可选/运行中)* |
| **B200 / L20A** (`mail-22`, sm_100) | 2 | `qwen3.8-2.4t` (**v3 comm**) | *[PENDING: 24]* | *[PENDING: TASK H3]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | `val_q38_ep2_v3.json` *(运行中)* |
| **B200 / L20A** (`mail-22`, sm_100) | 2 | `qwen3.5-35b` (**v3 comm**) | *[PENDING: 24]* | *[PENDING: TASK H3]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | `val_q35_ep2_v3.json` *(可选/运行中)* |
| **H20** (`mail-12/19`, sm_90) | 2 | `qwen3.5-35b` / `qwen3.8-2.4t` (**v3 hopper**) | *[BLOCKED]* | *[待节点恢复]* | – | Hopper 10 候选离线预检已过 | – | – | – | `TASK_I_RESULT.md` |

> **关键观察**：在已完成的全部 54 个 B300 EP1 v2 验证格点（432 次 variant 预测）中，`runtime_check_failures = 0`（在线 `select_launch_env` 与离线模型 100% 一致），所有格余弦相似度 `> 0.99`；模型几何平均耗时距离全知 oracle 仅差 **0.17%–0.36%**，预测相对误差中位数仅 **1.61%–2.14%**，并在偏斜路由下相对编译默认取得最高 **16.0%–16.2%** 的单步加速。

### 5.2 B300 vs B200（L20A）EP2 v3 跨硬件系数对照（待回填）

> **[PENDING — 待 TASK G (`mail-25`) 与 TASK H3 (`mail-22`) GPU 运行完成后直接填入]**

| Variant（GEMM1 × GEMM2 + 通信配置） | B300 EP2 $\tau$ (µs) | B200/L20A EP2 $\tau$ (µs) | B300 EP2 $\pi$ (µs/slot) | B200/L20A EP2 $\pi$ (µs/slot) | 与 L0 下界 $\text{row}_{\text{in}} / B_{\text{in}}$ 对照 |
|---|---:|---:|---:|---:|---|
| `g64` / `g96` / `g128` / `g128_s16e2` / `g128_bk256` | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* |
| `g64x128` / `g96x128`（不对称解耦） | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* |
| `g128+rp2048` / `g128+rp1024` / `g128+comm_smem` / `g128+d50` | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* | *[PENDING]* |

---

## 6. 使用方法与开关优先级

### 6.1 标准三步流程

```bash
# 1) L0 硬件微基准探针（每台机器 × 目标 EP 并行度运行一次，约 15–30 秒）
python -m deep_gemm.mega.hwprobe --ep 2 --raw hw_raw_ep2.jsonl
# 默认保存至 ~/.deep_gemm/weave_costmodel/hw__<hw_id>.json（亦可用 --out 指定路径）

# 2) L1 算子成本标定（每个模型形状 × EP 运行一次，约 1–5 分钟）
# 单卡 EP1：
python -m deep_gemm.mega.costmodel_calibrate --model qwen3.8-2.4t --num-processes 1 \
    --hw-profile ~/.deep_gemm/weave_costmodel/hw__<hw_id>.json --buffer-s 8192
# 多卡 EP>=2（v3 完整 GEMM 元组 + 通信配置联合标定）：
python -m deep_gemm.mega.costmodel_calibrate --model qwen3.8-2.4t --num-processes 2 \
    --design comm --hw-profile ~/.deep_gemm/weave_costmodel/hw__<hw_id>.json --buffer-s 16384
# 默认保存至 ~/.deep_gemm/weave_costmodel/op__<hw_id>__E<E>_K<K>_H<H>_I<I>_S<shared>_<mma>.json
```

```python
# 3) 在线推理自动生效（无需修改业务调用代码）
from deep_gemm.mega import weave_mega_moe
weave_mega_moe(y, l1_weights, l2_weights, sym_buffer)
```

> *环境提示*：若部分容器环境导入 `deep_gemm` 时提示 `undefined symbol: nvrtc...`，启动前设置 `LD_PRELOAD=/usr/local/cuda/lib64/libnvrtc.so` 即可。

### 6.2 环境变量开关与运行时优先级

`RuntimeSelector.select`（`deep_gemm/mega/autotune.py`）每次调用严格按以下从高到低的优先级决策：

1. **总开关禁用（`WEAVE_AUTOTUNE=0`）**：设为 `0 / off / false / no` 时跳过一切自动选参，直接使用编译期默认配置（`Selection.source = "disabled"`）。
2. **手动调参变量最高优先（`WEAVE_*`）**：只要环境中存在任意非空的调参变量（如 `WEAVE_GEMM1_CONFIG`、`WEAVE_GEMM2_CONFIG`、`WEAVE_REG_PULL_BYTES`、`WEAVE_SCATTER_OWNER`、`WEAVE_DISPATCH_ACTIVE_SMS` 等），选择器立即让路（`Selection.source = "manual"`），**手动指定始终优先**。
   - 注：控制类变量 `WEAVE_PRECISION_MODE`、`WEAVE_COSTMODEL`、`WEAVE_COSTMODEL_DIR`、`WEAVE_COSTMODEL_FILE`、`WEAVE_AUTOTUNE*`、`WEAVE_REPO_ROOT` 已列入 `_NON_TUNING_ENV`，不会误触发手动覆盖。
3. **成本模型在线选参（默认 `WEAVE_COSTMODEL=1`）**：
   - `WEAVE_COSTMODEL_FILE=<path>`：强制指定单个 `op_*.json` 配置文件路径（仍会校验 `hw_id` 与模型维度，不匹配或文件损坏时仅打印一次告警并安全回退，绝不中断推理）。
   - `WEAVE_COSTMODEL_DIR=<dir>`：指定配置文件查找目录（默认 `~/.deep_gemm/weave_costmodel`）。
   - 命中有效 `OpProfile` 时按当步路由特征计算 `argmin` 并注入对应 `env`（`Selection.source = "costmodel"`，可通过 `autotune.get_runtime_selector().last` 查看选中的 `variant` 与 `predicted_us`）。
4. **回退路径（`WEAVE_COSTMODEL=0` 或无对应 `OpProfile`）**：若存在旧版分桶搜索文件（`WEAVE_AUTOTUNE_FILE` / `WEAVE_AUTOTUNE_DIR`）则回退至 `source = "profile"`；否则使用架构安全冷启动默认值（`source = "cold_start"`）。

---

## 7. 已知局限与注意事项

1. **`bm192` / `bm240` 在极小每专家行数（$r \le 8$）下的非线性跃变**：
   - 在 B300 EP1 `qwen3.8-2.4t` 标定中（来源：`agent_logs/fetched/calib_q38.log`、`agent_logs/profiles/op_q38_ep1_v2.json`），当 $a=510, r \in \{1,2,4,8\}$ 时，`bm192` / `bm240` 实测耗时高达 `3428–3584 µs`，而到 $r=16$ 时反而骤降至 `2743–2771 µs`，导致这两档大块高的全量程线性拟合残差较高（RMS 分别为 `9.228%` 与 `9.700%`，而 `bm32..bm128` 仅为 `2.304%–3.330%`）。由于小 `S` 下真实最优恒为小块高（`bm16..bm80`），该局部非线性不影响小 `S` 决策，但在 `S=8192 uniform` 边界格点可能带来约 `4.04%` 的 regret。
   - 此外，早期 3 项模型（`op_q38_ep1.json`）因未拆分首块 HBM 权重流与后续块 L2 命中，在 `bm16/bm32` 上曾拟合出轻微负 $\gamma$；升级为 4 项/v3 模型（引入 `tau_extra`）后全部恢复为物理正值。
2. **GPU 计时噪声与平局拐点（约 1%–4%）**：
   - 尽管标定与验证均采用 CUDA Graph 重放、L2 清刷及多轮回文窗口取中位数，相邻块高（如 `bm80` vs `bm96`、`bm192` vs `bm240`）在切换拐点处的真实性能差往往不足 `1%–2%`，处于 `1.6%–3.5%` 的测量与预测噪声带内，因此平局附近可能选中次优邻档，但端到端实际损失极小（`geomean(model/oracle) ≤ 1.0036`）。
3. **预览版 PyTorch / 驱动下的 `hw_id` 设备名拼写异常**：
   - 在 `mail-25`（CC 10.3）与 `mail-22`（CC 10.0）的当前驱动及 PyTorch 环境（如 `2.14.1+cu132`）下，`torch.cuda.get_device_properties` 返回的设备名分别为带尾部空格的 `"NVIDIA L20D        "` 与 `"NVIDIA L20A"`，且 `gcnArchName` 非空，使 `query_fingerprint` 生成形如 `nvidia_l20d_nvidia_l20d_148cu_ep1` 与 `nvidia_l20a_nvidia_l20a_152cu_ep2` 的 `hw_id`（来源：`hw_ep1.json`、`fetched_H/hw_ep2.json`）。同一软件栈内标定与运行完全自洽；若跨驱动或跨 PyTorch 版本复用 Profile，需核对 `hw_id` 字段。
4. **Eager 缓存失效态的同步开销（`377.4 µs`）**：
   - 未启用 CUDA Graph 且每步 `topk_idx` 原地更新时，`_gpu_routing_features` 的 `.tolist()` 会触发一次流同步（实测中位数 `377.448 µs`），对单层仅百余微秒的小模型（如 `qwen3.5-35b`）在纯 eager 模式下占比偏高。生产部署应启用 CUDA Graph，或等待第 4.3 节所述的异步上一步特征方案合入。
5. **小专家数形状的多卡标定需保证多档活跃专家数 `a`（来自 `TASK_I_RESULT.md` §3.7）**：
   - 当 $E / \text{world}$ 较小且 `rows/expert` 被全部候选 `BM` 整除时（例如 `qwen3.5-35b` EP2 下 $E/\text{world}=128$，若仅取单一 $a=128$，则 `experts` 与常数项共线、`k_tiles` 与 `rows` 共线，`fit_variant_features` 会将 $\tau$ 当作共线列置零），标定网格必须同时包含至少两个不同的合法活跃专家数（如 $a \in \{125, 128\}$），并将 `k_remote` 上限裁剪至 $\le K$。
6. **AMD MI308X（`gfx942` / CDNA3）尚未接入成本模型运行时（来自 `TASK_J_RESULT.md`）**：
   - **旋钮均为编译期宏，运行期 `env` 静默失效**：MI308X 的 EP8（`build_one.sh`）与 EP16（`build_port.py`）把全部 `WEAVE_*` 编译成 `-D` 宏，一组参数对应一个独立的 `P.co` 镜像；现有的 `scoped_env(selection.env)` 在 MI308X 上是空操作，接入时必须改为按 `Selection.variant` 索引预编译 `.co` 镜像。
   - **参数合法集存在入口差异**：`WEAVE_REG_PULL_BYTES=8192` **仅在 EP16 合法**，EP8 构建器只接受 `{0, 1024, 2048, 4096}`（传 `8192` 会直接报错退出）；同时 EP8 中 `WEAVE_BLOCK_M_L1/L2` 只是块高上限（cap），固定 BM 标定必须同步传入运行期 `--block-m` 且显式设置 `WEAVE_ADAPT_BM=0`。
   - **运行时组件与探针待补**：当前仓库 Python `weave_mega_moe` / `MoEWorkload` 仅支持 CUDA（ROCm 无 `_C` 扩展），EP8/EP16 运行真实形状尚缺仓外 `frozen_host_launcher.so`、`libc406_ipc_driver.so` 及 `ep_common` 等宿主模块，L0 探针亦需补充 HIP 端口（`hwprobe_hip`）。目前已在 `mail-21`（8×MI308X，ROCm 7.2）走通 EP8 `.co` 编译（0 VGPR spill）与 `hipModuleLoad` 符号解析冒烟。
