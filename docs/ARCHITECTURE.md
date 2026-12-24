# pico-thor 架构文档

面向 **NVIDIA DRIVE Thor / Jetson Thor（Blackwell `sm_110a`，64 GiB 统一内存）** 的双引擎本地推理栈。
纯 C++20 + CUDA / PTX，零 PyTorch、零 Python 运行时依赖（含 HTTP/SSE 服务、Web UI 与 C++ tokenizer）。

同一仓库通过 `make` 产出两个独立单二进制：

| 引擎 | 源码 / 二进制 | 启动脚本 | 模型 | 默认上下文 | 核心特性 |
|---|---|---|---|---|---|
| `pico-qwen4` | `src/` → `build/pico-qwen4` | `serve-qwen4.sh` | Qwen4-35B-A3B-NVFP4 (MoE 3B act) | `4×262144` | GDN + QSA 稀疏注意力 + HC4 + 27L ViT + DFlash2 P0–P3 + 连续批处理 + Web 控制台 |
| `pico-muse` | `muse/` → `build/pico-muse` | `serve-muse.sh` | Muse-Glimmer-1.5-30B-NVFP4 (30B Dense) | `1×1048576` | 39L SWA + 13L Full GQA + 100% BF16 KV + 5L DFlash-2 Pairwise-DDTree + 免 LoRA 正交消融 |

两套引擎都直接加载原始 Hugging Face Safetensors，权重精度不做量化降级（各自官方 NVFP4 权重），暴露同一套 OpenAI / Anthropic HTTP 协议。

---

# 一、Qwen4 引擎（`src/`）

## 1.1 模型结构（Qwen4-35B-A3B）

40 层 decoder，混合架构：

| 组件 | 数量 | 位置 | 说明 |
|---|---|---|---|
| GDN (Gated DeltaNet) | 30 层 | `i % 4 != 3` | 线性注意力，替代大部分全注意力层 |
| QSA (Qwen Sparse Attention) | 10 层 | `i % 4 == 3` (3,7,11,…,39) | 稀疏注意力 + cuBLAS Tensor Core indexer |
| MoE (NVFP4) | 每层 | 全部 40 层 | 256 专家，top-8 路由，FF=512，另加 shared expert |
| HC4 (Hyper-Connection) | 每层 | 全部 40 层 | Qwen4MoeTextGatedResidual，4-stream (8192 = 4×2048) |
| PLE (Per-Layer N-gram Embedding) | 仅 Layer-1 | `l == 1` | n-gram 嵌入 + dilated-3 conv1d，权重从磁盘按需查 |
| Vision (ViT) | 27 层 | `model.visual.*` | 27L ViT (1152 hidden, 16 heads) + 2×2 spatial merger，BF16，851.8 MiB |

常量（`src/common.cuh`）：

- `kHidden = 2048`，`kHC = 4`，`kHCDim = 8192`，`kHCRank = 256`
- `kVocab = 248320`
- GDN: `kGdnKHeads=16`、`kGdnVHeads=32`、`kGdnHeadDim=128`、conv-k=4
- QSA: Q heads=16 / KV heads=2 / head dim=256；indexer 4Q/1KV/128，压缩比 4，预算 2048，top-512 blocks
- MoE: 256 experts，top-8，FF=512，shared FF=512
- PLE: trigram，16 heads × 128 = 2048 维，conv state 长度 9（`kPleConvK=4, kPleConvDil=3`），128 个磁盘 shard
- Vision: 27 层、hidden 1152、16 heads、head dim 72、patch 16×2×16、merger 2×2、pos embed 48×48、每请求最多 32 图；`build_qwen4_mrope_positions` 生成 3 维 M-RoPE 位置
- DFlash2 drafter: 5 层、16Q/2KV、head dim 128、FF 6144、窗口 2048（ring 2064）、block=8（1 anchor + 7 draft）、mask token 248077、2-tap group-16 conv、selector rank 256 / top-16、target taps 层 `{19,23,27,31,35}`
- 运行时限制：`kMaxSlots=8`、`kMaxTreeNodes=16`、`kMaxVerifyToks=64`（`B*N ≤ 64`）、`kMaxChunk=20480`

### 前向顺序（每层）

```
embed_lookup_bf16: token → [T, 4, 2048] HC stream (vision token 散入)
for l in 0..39:
    [l==1]  ple_forward            # 在 HC4/attention 之前（与 HF/SGLang 一致）
    [GDN层]  gdn_forward
    [QSA层]  qsa_forward
    [MoE层]  moe_nvfp4_forward
    hc4_mix + hc4_inject_add       # 混合 + 残差注入
[仅末尾] compute_logits → lm_head
```

## 1.2 目录结构

```
src/
  main.cu                  # 入口：CLI 解析、self-test、serve 启动
  engine.cuh / engine.cu   # Engine 类（~10.5k 行）：slot 调度、prefill/decode、DFlash2
  common.cuh               # 模型常量、共享 workspace 类型
  weights.cuh / weights.cu # ModelWeights、safetensors 加载、LoRA 消融投影加载
  safetensors.cpp/hpp      # 权重文件解析
  kv_l2_cache.cu/hpp       # GPU RAM 前缀 KV offload 缓存
  spec_tree.hpp            # P1 动态 draft vocab + P2 后缀自动机 + P3 动态树宽
  antiloop.hpp             # 反循环护栏（DRY + ThinkLoopGuard）
  kernels/                 # 各层 CUDA kernel
    gdn.cu (12.7k)         # GDN：T<64 寄存器递推 / T>=64 chunk-64 并行 WY
    qsa.cu (21.9k)         # QSA + indexer + FP8/BF16 KV
    moe_nvfp4.cu (8.8k)    # NVFP4 MoE
    hc4.cu (8.2k)          # HC4 mix / inject / 消融投影
    dense.cu (6.6k)        # 普通 dense 投影
    dflash2.cu (1.8k)      # DFlash2 drafter（5 层滑窗 + conv + 候选选择）
    ple.cu (858)           # PLE forward / commit
    vision.cu (809)        # 27 层 ViT + 2x2 spatial merger
  http/
    http_server.cpp/hpp    # 纯 C++20 HTTP/SSE server (httplib 单文件) + Web UI 托管
    qwen4_chat.cpp/hpp     # ChatML 组装、OpenAI/Anthropic/Responses 协议、思考档位
    pico_engine_runner.cu  # HTTP ↔ Engine CUDA 桥
    tokenizer.cpp/hpp      # C++ tokenizer（unicode_tables.hpp）
    vision_prep.cpp/hpp    # 图像编码预处理
    metrics_store.cpp/hpp  # 指标统计
tests/                     # host-only 单测 + API 测试（见第 4 节）
muse/                      # Muse 引擎（见第 3 节）
web/                       # Web UI（zh/en/es/ru i18n）、monitor、bench、logs
```

## 1.3 推理流程

### 总览流程图

```mermaid
flowchart TB
    subgraph HTTP["HTTP/SSE 服务层"]
        A["客户端请求 (OpenAI / Anthropic / Responses 协议)"] --> B["http_server.cpp 路由 + 鉴权 + Web UI"]
        B --> C["qwen4_chat.cpp: ChatML 组装 + tokenize + vision prep"]
    end
    C --> D["pico_engine_runner.cu: 分配 slot / 创建 session"]

    subgraph PREFILL["1. Prefill (分块前向)"]
        D --> E["chunk0 = 2048 tok → dense 路径"]
        E --> F["chunk1+ ≤ 20480 tok → sparse (QSA) 路径\n(并发时按 mixed 预算压到 1280/2048/4096/6144)"]
        G["PLE n-gram 磁盘预取 (CPU 线程, 双缓冲)\n重叠于 GPU 计算"]
        E -.重叠.-> G
        G -.H2D.-> F
        F --> H["最后一块 compute_logits → 采样 first_token"]
        F -.仅最后 2048 tok 滑窗.-> I["DFlash2 ctx KV 物化"]
    end

    H --> J["slot.pending_token = first_token"]
    J --> K{DFlash2 启用?}

    subgraph DECODE1["2a. 普通 decode (no-dflash)"]
        K -->|否| L["CUDA Graph: 1 token forward"]
        L --> M["H2D 取 token → 下一轮"]
    end

    subgraph DECODE2["2b. DFlash2 投机 decode"]
        K -->|是| N["kick_tree_draft\nDFlash2 drafter (5 层滑窗 + conv)\n每步 lm_head top-16 候选 → DDTree"]
        N --> O["P1: 动态 draft vocab 子集\nP2: 后缀自动机 + Empirical-Bayes 接受模型\n融合高频后缀进树 (N≤16, 深度≤15)"]
        O --> P["P3: pick_dynamic_tree_width\n按历史 AL 裁剪树宽 B∈{4,6,8,10,12,16}"]
        P --> Q["target 模型一次 forward 验证整棵树\n(tree_N 个 token, batched)"]
        Q --> R["walk_ddtree_accept: 沿树最长匹配\n接受 n_accept + bonus_tok"]
        R --> S["commit: GDN/PLE conv_state 按 commit_path 恢复\nDFlash2 KV ring 更新"]
        S --> T{stop / max_tokens / context 满?}
        T -->|否| N
        T -->|是| U["完成"]
    end

    L --> T
    U --> V["on_token 回调 → SSE 流式返回"]

    subgraph CONC["多 slot 并发 (continuous batching)"]
        W["step_mixed_batch(prefills, decs)"] --> X["每个 prefill session 每次推一个 chunk"]
        W --> Y["decs: 按 ema_al 自适应 blk (1/4/6/8)"]
    end
    D -.并发调度.-> W

    subgraph CACHE["缓存"]
        V --> Z["prefix cache 命中 → 跳过对应 prefill chunk"]
        Z -.可选.-> AA["L2 RAM cache: 长前缀 KV offload"]
    end
    D --> Z
```

### 请求入口

```
HTTP/SSE 请求
  → http_server.cpp            (路由、鉴权、CORS、Web UI)
  → qwen4_chat.cpp             (ChatML 组装 + tokenize + vision prep)
  → pico_engine_runner.cu      (CUDA 流管理、session 生命周期)
  → Engine::generate_one()     (单请求)
  → Engine::run_concurrent_batch()  (多 slot 并发)
```

支持的协议端点：

- OpenAI: `/v1/chat/completions`、`/v1/completions`、`/v1/responses`、`/v1/models`、`/v1/models/{id}`
- Anthropic: `/v1/messages`、`/v1/messages/count_tokens`
- Token 计数: `/v1/responses/input_tokens`
- 观测/SGLang 兼容: `/health`、`/health_generate`、`/get_model_info`、`/get_server_info`、`/metrics`、`/status`、`/slots`、`/tokenize`、`/detokenize`、`/flush_cache`
- 实时流/控制台: `/api/state/stream`、`/api/logs`、`/api/logs/stream`、`/api/monitor`、`/api/pricing`、`POST /api/bench`（SSE 基准，含单连接 Pi Agent 并发与 4 档思考 `off/low/high/xhigh`）
- 鉴权：`Authorization: Bearer` 或 `x-api-key`；Web UI 由 `--web-dir`（默认 `web/`）静态托管

### Prefill（分块前向）

1. Prompt 分块：**chunk0 默认 2048 token 走 dense 路径**（全注意力），**后续 chunk 默认 ≤ 20480 token 走 sparse 路径**（QSA）——sparse 路径减半权重读取与 MoE 启动。`PICO_CHUNK0` / `PICO_MAX_CHUNK` 可调。并发解码同时进行时，`step_mixed_batch` 按预算把 prefill chunk 压到约 1280/2048/4096/6144，避免拖慢 decode。
2. **PLE 磁盘预取重叠**：PLE 权重不在显存，按 n-gram 从磁盘查表。当前 chunk 的 GPU 计算进行时，CPU 线程并行查下一个 chunk 到 pinned buffer（双缓冲）；Layer-0 的 GPU 命令在 Layer-1 前才 join，实现全重叠。
3. **DFlash2 context KV**：只对最后 2048 token 滑窗物化 drafter 用 KV（`df2_materialize_ctx_kv`），前缀不占显存。
4. 最后一块才 `compute_logits=true`，采样出 **第一个 token** 作为 `pending_token`。

### Decode

#### 普通模式（`--no-dflash`）

每步 1 token：CUDA Graph（`launch_target_batch_graph`）launch → H2D 取结果 → 下一轮。

#### DFlash2 投机模式（默认）

每步一次 **draft → verify → accept**：

```
1. kick_tree_draft()
   - DFlash2 drafter（5 因果滑窗层 + 2-tap group-16 conv）自回归 7 步
   - 每步取 target lm_head top-16 候选 → 构建 DDTree
   - [P1] 动态 draft vocab 子集：按语言/内容选择 128 行对齐的词表分块
          (EN_CORE/EN_FULL/CJK_CORE/CJK_FULL/TAIL)，减少 draft 词表开销
   - [P2] fuse_lookup_into_ddtree：在线后缀自动机（Prompt+输出）+ Empirical-Bayes
          接受模型，将历史高频后缀融合进树（树可扩至 16 节点 / 深度 15）
   - [P3] pick_dynamic_tree_width：按历史接受率选期望收益最优树宽
          N ∈ {4,6,8,10,12,16}，受 B*N ≤ kMaxVerifyToks(64) 限制

2. launch_target_tree_batch_graph()
   - target 模型一次 forward 验证整棵树（tree_N 个 token，batched）

3. walk_ddtree_accept()
   - 从锚点沿树走：greedy 逐位精确 / 随机采样走 reordered-CDF 无损树接受
   - 输出 n_accept + bonus_tok（断点处 target 采样出的新 token）

4. commit
   - GDN / PLE conv_state 按 commit_path 恢复（verify 时不更新状态）
   - DFlash2 KV ring 用接受路径更新
```

**AL（acceptance length）** = 每步平均接受的 token 数，目标 4–8。`ema_al` 维护每 session 的 EMA 接受率，用于自适应选择 block 大小与树宽。

### DDTree（Draft Decision Tree）

候选 token 的组织结构（`DfTreePack` / `tree_parent/tree_depth/tree_anc_mask`）：

```
node 0: anchor token (parent=-1, depth=0, prob=1.0)
node i: tok / parent / depth (DFlash draft ≤7；后缀融合可到 ≤15) / node_prob
```

- 根到任一节点的路径 = 一条完整候选序列；`tree_anc_mask` 为 uint16 位掩码
- 一次 target forward 验证多条分支，**最长匹配前缀全部接受**（zero-loss，greedy 逐位一致、随机采样重排 CDF 分布一致）
- 树大小由 P0/P1 词表与 `pick_ddtree_N` / `PICO_DDTREE={4,6,8,10,12,16}` 决定，受 `B*N ≤ 64` 限制

**循环层状态处理**：GDN 和 PLE 的状态取决于父链，`fill_tree_topology_meta` 为每个节点预计算 tap 索引（`tree_gdn_tap` 沿父链回溯 4 步 conv state / 祖先节点、`tree_ple_tap` 回溯 9 步），verify 时各节点取自己祖先的正确 recurrent state；verify 后按 `commit_path` 一次性恢复状态。

### 并发调度（continuous batching）

```
step_mixed_batch(prefills, decs):
  - 每个 prefill session 每次推一个 chunk（剩余 ≤512 直接完成）
  - decs → step_decode_batch：按 ema_al 自适应选 blk (1/4/6/8)
      阈值随并发数 K 变化：K≤4 low 1.55 / high 6.50，K≤6 low 1.85 / high 4.60，K>6 low 2.15 / high 4.30
      PICO_BATCH_BLK 可覆盖；Varlen packed prefill+decode 共享一次 forward
  - 纯 prefill 单 session 走 fast path（零额外开销）
  - PLE 预取线程跨 slot 复用
```

`PICO_MIXED_BATCH=0` 可回退到非混合模式（prefill 与 decode 串行）。

### 缓存

| 缓存 | 说明 |
|---|---|
| Prefix cache | `start_session` 检查已有 KV 前缀可复用（Tip + Anchor + Cancel-Resume + sticky system Tip），命中跳过对应 prefill chunk；每 slot 2 Tip + 4 Anchor checkpoint |
| L2 RAM cache | `kv_l2_cache.cu`，把长前缀 KV 压缩到 GPU RAM（`--kv-ram-cache-gb`），`--kv-ram-min-tokens` 控制最小 checkpoint 长度（默认 4096） |
| PLE 磁盘缓存 | 128 shard × 1250028 行 n-gram 表，`warm_cache_roots` 预热 |
| Vision buffer | 仅 prefill 期间驻留，prefill 结束后释放（decode VRAM 为 0） |

### 采样、护栏与思考档位

- `sample_one_from_logits`：支持 greedy / temperature / top-p / top-k
- **Penalty**：repetition / presence / frequency penalty；`</think>` 边界处重置 completion 计数，防止抑制工具调用中的 verbatim 拷贝
- **DRY + ThinkLoopGuard**（`antiloop.hpp`）：低多样性循环检测、精确周期/枚举循环检测、`reasoning_budget` 硬上限与 answer reserve 预留
- **思考档位**：`off / low / high / xhigh`（兼容 `enable_thinking`），按档位解析默认 `reasoning_budget`（low 6144 / high 16384 / xhigh 32768，可用 `PICO_EFFORT_BUDGET_*` 覆盖）
- **Qwen4 消融 LoRA**（`--lora DIR`）：加载 OpenUncensored Rank-2 均匀正交子空间 LoRA，转为每层 FP32 投影向量 `u0/u1 + alpha`（约 416 KiB 显存），在 HC4 注入/残差处执行 `x -> x - α (uᵀ x) u`，不修改原权重

### 主要 CLI 选项（`pico-qwen4`）

| 选项 | 说明 |
|---|---|
| `--model DIR` | HF Qwen4-35B-A3B-NVFP4 safetensors 目录（必需） |
| `--dflash2 DIR` | DFlash2 权重目录（可选） |
| `--lora DIR` | 消融 LoRA 适配器目录或 safetensors 文件（可选） |
| `--no-dflash` | 禁用投机解码 |
| `--no-vision` | 纯文本模式，跳过 ViT 权重 |
| `--dense-dtype bf16\|fp8` | Dense 投影显存精度（默认 bf16；`serve-qwen4.sh` 默认 fp8） |
| `--max-slots N` | 并发 slot 数 1..8（默认 4） |
| `--max-context N` | 每 slot 最大 context（默认 262144） |
| `--kv-dtype fp8\|bf16` | QSA KV cache dtype（默认 fp8） |
| `--kv-ram-cache-gb F` | L2 RAM 前缀缓存大小（默认 0=关闭） |
| `--kv-ram-min-tokens N` | L2-RAM offload 最小 checkpoint token 数（默认 4096） |
| `--serve-http` / `--host` / `--port` / `--alias` / `--web-dir` / `--api-key` | 内置 HTTP/SSE server 配置 |
| `--serve-sock PATH` | 旧版 Unix socket IPC 守护模式 |
| `--test-kernels` | sm_110a 内核自测（含 DFlash2 注意力 FP32 reference 对比） |
| `--test-prefix-cache` | 100% bit-exact GPU 前缀缓存（Tip + Anchor + Cancel-Resume） |
| `--test-parity` | DFlash2 ON vs OFF greedy token 位级一致 |
| `--test-batch4` / `--test-batch8` / `--test-mixed-agent` | 多 slot 批处理一致性 + 吞吐 / varlen 混合批验证 |
| `--bench` / `--max-tokens N` / `--prompt-ids` / `--prompt-file` | 生成基准（tok/s + AL） |
| `--profile` | 各组件 CUDA event 时序分解 |

---

# 二、Muse-Glimmer-1.5-30B 引擎（`muse/`）

## 2.1 模型结构

Meta Muse-Glimmer-1.5-30B-NVFP4，52 层全稠密（无 MoE）。常量（`muse/common.cuh`）：

- `kVocab = 202048`，`kHidden = 6656`，`kInter = 19968`，`kLayers = 52`
- Attention: `kQHeads = 32`、`kKVHeads = 2`（GQA 16:1）、`kHeadDim = 128`，`kQDim = 4096`
- 融合投影 `kQkvgDim = 8704 = [Q(4096), K(256), V(256), Gate(4096)]`（fused QKVGate，共享 scale2）
- 层类型：`is_full_layer(l) = (l & 3) == 3`
  - **Full 层 13 个**：layers 3,7,11,…,51，NoPE，全上下文 GQA
  - **SWA 层 39 个**：其余层，NeoX RoPE（`kRopeTheta = 500000`），滑动窗口 2048
- 归一化/注意力参数：输入 RMSNorm 与 pre-FFN `eps=1e-5`，post-attn / post-FFN RMSNorm `eps=1e-8`（sandwich post-norm），QK 无权重 RMSNorm；`kQkScaleFactor=3.87`（attn scale = `3.87/sqrt(128) = 0.34206`），输出门控 `kOutputMult = 0.196116`，logits softcap `20.0`
- 权重格式：NVFP4（`e2m1` codes × `e4m3` scales × FP32 scale2）；Attention 路径 W4A16（M=1 GEMV / M≤64 mma split-K，预填充大 M 走 tcgen05 W4A4 或精确 BF16 缓存），MLP 路径 W4A4（`w4a4_mlp_` 默认开启）
- KV Cache：**100% BF16**（零量化损失）
  - SWA: `[39, 4096, 2, 128]` 环形缓冲（cap 4096 > 2048+16，避免被拒 DFlash 写入覆盖活跃槽）
  - Full: `[13, max_ctx, 2, 128]` 线性缓冲（仅 Full 层随上下文线性增长）
  - 总 KV（含 SWA + DFlash）：`1M ≈ 13.19 GiB` / `512K ≈ 6.69 GiB` / `262K ≈ 3.39 GiB`
  - 引擎总显存（含 8.79 GiB BF16 预填充缓存）：`1M ≈ 41.10 GiB` / `512K ≈ 34.60 GiB` / `262K ≈ 31.30 GiB`
- 工作区 `kMaxChunk = 4096`（prefill 默认分块，`MUSE_PREFILL_CHUNK` 可调）

### 前向顺序（每层）

```
embed_lookup (NVFP4, RMSNorm + 融合 Layer-0 输入 norm)
for l in 0..51:
    x_norm = rmsnorm(x_res, input_ln, 1e-5)
    [QKVGate 投影 8704] → Q / K / V / Gate
    QK 无权重 RMSNorm (1e-5)
    [SWA 层] NeoX RoPE；[Full 层] 无 RoPE
    GQA 32Q/2KV 注意力（SWA: 环窗 2048；Full: 全上下文）
    out = attn_out * sigmoid(Gate)
    o_proj 输出（W4A16）
    x_res += rmsnorm(attn_out, post_attn_ln, 1e-8)      # sandwich post-norm
    x_norm = rmsnorm(x_res, pre_ffn_ln, 1e-5)
    SwiGLU MLP (gate/up/down, W4A4) →
    x_res += rmsnorm(mlp_out, post_ffn_ln, 1e-8)
final: rmsnorm(final_norm) → lm_head → logits (B=1 时融合 greedy argmax，避免 38.8MB logits 落 DRAM)
```

## 2.2 DFlash-2 草稿器

`Muse-Glimmer-1.5-30B-NVFP4-assistant`，5 层因果滑窗草稿模型：

- 结构：5 层、32Q/8KV、head dim 128、FF 19968、窗口 2048（ring cap 2048）
- 输入：目标模型 5 个 tap 层的隐藏态拼接（captured **after** target layers `{1,13,25,37,49}`，`kDfNumTaps=5`），经 `fc [6656, 33280]` 投影
- 每块 16 个位置（`kDfBlock=16`，mask token `201818`），单次前向产出 15 个 draft（`kDfDrafts=15`）
- 每层有 2-tap group-16 卷积（`kDfConvTaps=2, kDfConvGroupSize=16`）
- **Pairwise selector**：rank-256 hidden 投影 + `pred/succ` 词表码本 `[202048, 256]`，每步给出 top-16 候选及深度 0 单点概率 `p0` 与相邻位置 16×16 转移概率 `ptrans`（14×16×16）
- DFlash KV：`[5, 2048, 8, 128]` BF16 环形
- 支持 `--test-ablation`、可选 tap shift / embed norm / unary transform 诊断开关

## 2.3 Prefill & Decode 流程

### Prefill

1. 按 `prefill_chunk_`（默认 4096）分块前向；prefix cache 仅当 `cached_ids_` 是 prompt 的精确前缀且 SWA 环未回绕时复用。
2. M>64 的 GEMM 走 `sm_110a tcgen05` cuBLASLt W4A4 NVFP4（MLP）或精确 BF16（Attention 路径；若空闲显存 ≥11 GiB 会预先将 `qkvg_proj/o_proj/df.fc/df.layers[*].kv_proj` 反量化为 BF16 精确缓存，加速 prefill）。
3. DFlash-2 context KV 只对最后 2048 token 物化（`df_ingest_ctx`）；最后一块可异步提交到低优先级 `df_stream_`，与后缀自动机 CPU 初始化及采样重叠。
4. Greedy 采样用零 logits DRAM 的融合 argmax；随机采样走 `sample_one`（temp/top-p/top-k）。

### Decode

- **无 DFlash**：裸 M=1 decode（CUDA Graph `graph_m1_`），greedy 走融合 argmax。
- **DFlash-2 投机（默认）**：
  1. `df_propose_pairwise` 在 DFlash-2 上一次产出 15×16 候选、`p0`、`ptrans`
  2. `build_pairwise_ddtree` 由神经 Pairwise 转移矩阵构建最佳优先树
  3. `fuse_suffix_into_muse_tree` 用在线后缀自动机 + Empirical-Bayes `LookupAcceptanceModel` 融合历史高频后缀（根到节点路径构成候选序列）
  4. `pick_muse_tree_width` 按校准的 Thor 耗时（B=16/32/48 默认 78.0 / 86.0 / 91.3 ms，`MUSE_TREE_COST*` 可覆盖）选期望增益最优 B ∈ {16,32,48}
  5. `forward_target_tree` 一次验证整棵树（anc_mask 精确祖先掩码），持久 CUDA Graph `graph_tree16/32/48`
  6. `verify_tree_greedy` / `verify_tree_stochastic` 无损接受（greedy 逐位一致；随机采样为精确 reordered-CDF，与裸采样同分布）
  7. `compact_tree_kv_and_aux` 把非连续接受分支压缩为连续 KV 槽，再 `df_ingest_ctx` 更新草稿器上下文

DDTree 与草稿器常量：

- `kMaxTreeNodes = 48`，`kMaxTreeDepth = 31`（DFlash draft ≤15），`MUSE_TREE_MAX_N`（16/32/48）
- 支持 `MUSE_TREE_MODE=linear` 关闭 DDTree 退回线性 block-16 投机
- `MUSE_TREE_SUFFIX=0/1`、`MUSE_TREE_DYNAMIC=0/1` 可开关后缀融合/动态树宽

## 2.4 免 LoRA 正交消融（OpenUncensored）

两种等价入口，全部零权重修改、纯运行时投影：

| 格式 | 说明 |
|---|---|
| `abliteration_edit.safetensors` | OpenUncensored 官方单文件（6.7 MB）；含 52 层 × {attn, mlp} 的 `V`（6656 维单位向量）与 `s` 强度；加载为 FP32 `[52*2*6656]` + `[52*2]`，约 2.64 MiB 显存 |
| `.bin`（magic `MABL`） | 通用 rank-1/2 正交残差子空间文件：`SubspaceHeader{rank, hidden, layer_beg, layer_end, src_layer, def_alpha}` + `[rank*hidden]` 单位向量 |

- 投影位置：每层 `o_proj` 与 MLP `down_proj` 输出经 **post-layernorm 之前** 做 `x -> x - alpha * s_l * (v_lᵀ x) v_l`
- 默认 `--subspace` 加载 OpenUncensored 单文件时 `alpha=1.0` 全程开启；`--subspace-alpha` 可调
- 单请求动态开关：请求 JSON 传 `"ablate": false` 还原原厂权重，`"ablate": true` 或 `"ablate_alpha": <float>` 控制强度（无需重启或重录 CUDA Graph；alpha 变化时重置 prefix cache）
- `--calibrate-subspace <pairs.json|builtin> <out.bin>`：用对比句对收集 52 层残差并拟合 rank-1/2 子空间（含 MABL 文件输出）
- `--test-ablation`：关闭/开启消融的贪心速度与输出对比

## 2.5 Tokenizer、Chat Template 与思考档位

- `muse/tokenizer.cpp`：纯 C++20 HuggingFace `tokenizer.json` ByteLevel BPE（o200k，`ignore_merges=true` 整片直查 + 增量 UTF-8 解码）
- `muse/chat_template.hpp`：精确复刻 Muse-Glimmer-1.5 `chat_template.jinja` 渲染
  - 角色/通道控制 token：`<|start|>`、`<|message|>`、`<|eom|>`、`<|eot|>`、`<|begin_of_text|>`
  - 工具调用：原生 `<atem:function_calls><atem:invoke name="...">` 并行多工具调用，`MuseChannelParser` 解析流式输出
  - 支持 `tools` / `tool_choice` / `response_format (json_schema)` / namespace 延迟加载工具定义
  - 思考档位 `reasoning_effort` / `--effort`：`low`→strength 8（默认）、`medium`→32、`high`→256、`xhigh|max`→512；请求也可用 `reasoning.effort`、`chat_template_kwargs.reasoning_effort` 或 Anthropic `thinking.budget_tokens` 映射

## 2.6 HTTP API（`pico-muse`）

内嵌同一套 httplib C++20 HTTP/SSE server（无 Web UI）：

- `GET /health`：返回 `engine/model/dflash2/ddtree/suffix_automaton/tree_max_n/tree_dynamic/orthogonal_subspace/subspace_recipe/subspace_rank/subspace_alpha/default_effort/max_context/vram_*`
- `GET /api/hello`、`POST /api/event_logging/batch`
- OpenAI 兼容：`GET /v1/models`、`GET /v1/models/{id}`、`POST /v1/chat/completions`、`POST /v1/completions`
- Anthropic 兼容：`POST /v1/messages`、`POST /v1/messages/count_tokens`
- Token 计数：`POST /v1/responses/input_tokens`
- 鉴权：`x-api-key` 或 `Authorization: Bearer`；CORS 全开放；TCP_NODELAY 与长 keep-alive（100000 次 / 180s）
- 生成参数：`max_tokens`、`temperature`（默认 1.0；0 = greedy）、`top_p`（0.95）、`top_k`（64）、`seed`、`stop`、`use_dflash`、`ablate` / `ablate_alpha`、`reasoning_effort`、`tools` / `tool_choice`、`response_format`、`stream`

### 目录结构（`muse/`）

```
muse/
  main.cu               # CLI、HTTP/SSE server、benchmark/profile/calibrate
  engine.cuh / engine.cu# MuseEngine：init/generate/prefill/投机/DDTree/CUDA Graph
  kernels.cuh / .cu     # sm_110a 内核：NVFP4 linear、GQA、DFlash-2、pairwise selector、fused MLP
  weights.cuh / .cu     # NVFP4 权重加载（含 BF16 prefill 缓存）、DFlash 权重
  common.cuh            # 模型常量、NVFP4/UE4M3 PTX 解码、CUDA_CHECK
  muse_tree.hpp         # Pairwise-DDTree、后缀自动机、动态树宽、无损 verify
  abliterate.hpp        # OpenUncensored safetensors / MABL 子空间加载与对比拟合
  chat_template.hpp     # ChatML/Jinja 渲染、<atem:function_calls>、思考档位
  tokenizer.hpp/.cpp    # ByteLevel BPE (o200k)
  unicode_o200k.hpp     # o200k 预分词表
```

### CLI 选项（`pico-muse`）

| 选项 | 说明 |
|---|---|
| `--model DIR` | Muse-Glimmer-1.5-30B-NVFP4 目录（必需） |
| `--dflash2 DIR`（别名 `--draft`） | DFlash-2 assistant 目录（可选，强烈推荐） |
| `--subspace PATH`（别名 `--ablate-subspace`） | OpenUncensored `abliteration_edit.safetensors` 或 MABL `.bin` |
| `--subspace-alpha F` | 消融投影强度（默认 1.0；`serve-muse.sh` 映射 `PICO_MUSE_SUBSPACE_ALPHA`） |
| `--subspace-rank N`（`--ablate-rank`） | 校准输出子空间 rank 1/2（默认 1） |
| `--calibrate-subspace IN OUT` | 对比句对校准并写出 MABL 子空间文件 |
| `--effort low\|medium\|high\|xhigh` | 默认思考强度（默认 `low`） |
| `--max-context N` | 最大上下文（CLI 默认 65536；`serve-muse.sh` 默认 1048576） |
| `--max-tokens N` / `--temp F` | 默认生成长度 / 温度 |
| `--serve-http` / `--host` / `--port` / `--alias` / `--api-key` | HTTP/SSE 服务配置（默认 alias `muse-glimmer-1.5-30b`，port 8000） |
| `--test-forward` / `--test-ablation` / `--bench` / `--bench-prefill` / `--profile` | 自测/基准/性能分解 |

### 主要环境变量

- 模型/服务：`PICO_MUSE_ROOT`、`PICO_MUSE_MODEL_DIR`、`PICO_MUSE_DFLASH2_DIR`、`PICO_MUSE_SUBSPACE`、`PICO_MUSE_SUBSPACE_ALPHA`、`PICO_EFFORT`、`PICO_MAX_CONTEXT`、`PICO_ALIAS`、`PICO_HOST`、`PICO_PORT`、`PICO_API_KEY`、`PICO_EXTRA_ARGS`
- 引擎诊断：`MUSE_W4A4_MLP`、`MUSE_CUDA_GRAPH`、`MUSE_PREFILL_CHUNK`、`MUSE_PRECACHE_W4A16`、`MUSE_TREE_MODE`、`MUSE_TREE_MAX_N`、`MUSE_TREE_SUFFIX`、`MUSE_TREE_DYNAMIC`、`MUSE_TREE_COST16/32/48`、`MUSE_DF_TAP_SHIFT`、`MUSE_DF_EMBED_NORM`、`MUSE_DF_UNARY_XFORM`、`MUSE_DEFAULT_EFFORT`、`MUSE_SUBSPACE_PATH`、`MUSE_SUBSPACE_ALPHA`

---

# 三、编译、部署与测试

## 3.1 Makefile

```make
NVCC     ?= cuda13/rt/bin/nvcc  (回退系统 nvcc)
GENCODE  := -gencode arch=compute_110a,code=sm_110a
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Wno-unused-parameter -pthread -ffile-prefix-map=$(CURDIR)=.
NVFLAGS  := -ccbin $(CXX) -O3 -std=c++20 $(GENCODE) --use_fast_math $(LINEINFO) ... -Xptxas -v
LDFLAGS  := -lcublas -lcublasLt -lcuda -lcudart -lpthread -lgomp
```

- `make`（`all: qwen4 muse`）同时编译两个二进制：`build/pico-qwen4` 与 `build/pico-muse`
- `make qwen4` / `make muse` 单独构建；`make clean` 清理 `build/`
- host-only 单测：`make test-loader`、`make test-antiloop`、`make test-spec-tree`、`make test-muse`（ASan+UBSan）

## 3.2 部署脚本

| 脚本 | 说明 |
|---|---|
| `scripts/setup_cuda13_thor.sh` | 拉取用户态 CUDA 13.5.1 + cuBLAS 运行时与预编译 `pico-qwen4` / `pico-muse`（`--with-toolkit` 可选拉离线 nvcc） |
| `ensure_hugepages.sh` | 配置 HugePages（`PICO_HUGEPAGES`，如 1×1M = 24870 页） |
| `serve-qwen4.sh` | 前台启动 `pico-qwen4`（默认 `PICO_MAX_SLOTS=4`、`262144`、fp8 dense/KV） |
| `serve-muse.sh` | 前台启动 `pico-muse`（默认 `1M` 上下文，自动探测模型/草稿/消融文件） |
| `install_service.sh [--engine qwen4\|muse]` | 写入并启动 `qwen4.service` 或 `muse.service`，自动停用另一服务（互斥），屏蔽原厂分区清理守护 |

## 3.3 测试矩阵

| 测试 | 引擎 | 说明 |
|---|---|---|
| `pico-qwen4 --test-kernels` | Qwen4 | sm_110a 内核自测（含 DFlash2 注意力 FP32 reference 对比） |
| `pico-qwen4 --test-prefix-cache` | Qwen4 | 100% bit-exact GPU 前缀缓存（Tip + Anchor + Cancel-Resume） |
| `pico-qwen4 --test-parity` | Qwen4 | DFlash2 ON vs OFF greedy token 位级一致 |
| `pico-qwen4 --test-batch4/8` | Qwen4 | 多 slot 批处理一致性 + 聚合 tok/s |
| `pico-qwen4 --test-mixed-agent` | Qwen4 | varlen 混合批 prefill+decode 一致性 |
| `pico-qwen4 --bench` / `--profile` | Qwen4 | tok/s + AL / 组件时序分解 |
| `pico-muse --test-forward` | Muse | 前向一致性与速度 |
| `pico-muse --test-ablation` | Muse | 消融开关对比 |
| `pico-muse --bench` / `--bench-prefill` / `--profile` | Muse | 解码/预填充基准与组件时序 |
| `make test-loader` | Qwen4 | safetensors index + PLE n-gram 磁盘读（host-only） |
| `make test-antiloop` | Qwen4 | DRY + ThinkLoopGuard（host-only，ASan+UBSan） |
| `make test-spec-tree` | Qwen4 | P1 draft vocab + P2 后缀自动机 + P3 动态树宽（host-only） |
| `make test-muse` | Muse | tokenizer / chat_template / muse_tree / 子空间（host-only，ASan+UBSan） |
| `tests/test_cpp_tokenizer.cpp` | Qwen4 | C++ tokenizer 对照（需指定模型目录，手动编译） |
| `tests/test_sglang_api.py` | Qwen4 | 与 sglang API 兼容性测试（需运行中的 HTTP 服务） |

## 3.4 Web UI（`web/`，仅 `pico-qwen4` 托管）

- `index.html` + `app.js`：实时 Decode/Prefill 仪表、GPU/请求/Slot/日志面板，4 语言 i18n（`zh/en/es/ru`）
- `bench.js`：SSE 并发/前缀/上下文基准与 Pi Agent 单连接并发任务，4 档思考强度 `off/low/high/xhigh`
- `monitor.html` / `monitor.js`：逐请求输入/输出/推理明细
- `logs.js`：服务端日志流（`/api/logs/stream`）
