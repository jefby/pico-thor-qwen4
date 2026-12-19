# pico-thor-qwen4 架构文档

针对 **NVIDIA Thor (sm_110a)** 的 Qwen4-35B-A3B-NVFP4 本地推理引擎。
纯 C++20 + CUDA，零 Python 运行时依赖（含 HTTP/SSE 服务与 Web UI）。

---

## 1. 模型结构（Qwen4-35B-A3B）

40 层 decoder，混合架构：

| 组件 | 数量 | 位置 | 说明 |
|---|---|---|---|
| GDN (Gated DeltaNet) | 30 层 | `i % 4 != 3` | 线性注意力，替代大部分全注意力层 |
| QSA (Qwen Sparse Attention) | 10 层 | `i % 4 == 3` (3,7,11,…,39) | 稀疏注意力 + cuBLAS Tensor Core indexer |
| MoE (NVFP4) | 每层 | 全部 40 层 | 256 专家，top-8 路由，FF=512，另加 shared expert |
| HC4 (Hyper-Connection) | 每层 | 全部 40 层 | Qwen4MoeTextGatedResidual，4-stream (8192 = 4×2048) |
| PLE (Per-Layer N-gram Embedding) | 仅 Layer-1 | `l == 1` | n-gram 嵌入 + dilated-3 conv1d，权重从磁盘按需查 |

常量（`src/common.cuh`）：

- `kHidden = 2048`，`kHC = 4`，`kHCDim = 8192`
- `kVocab = 248320`
- GDN: `kGdnKHeads=16`、`kGdnVHeads=32`、`kGdnHeadDim=128`、conv-k=4
- QSA: Q heads=16 / KV heads=2 / head dim=256；indexer 预算 2048，top-512 blocks
- MoE: 256 experts，top-8，FF=512
- PLE: trigram，16 heads × 128 = 2048 维，conv state 长度 9，128 个磁盘 shard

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

---

## 2. 目录结构

```
src/
  main.cu                  # 入口：CLI 解析、self-test、serve 启动
  engine.cuh / engine.cu   # Engine 类（11k 行）：slot 调度、prefill/decode、DFlash2
  weights.cuh / weights.cu # ModelWeights、safetensors 加载
  safetensors.cpp/hpp      # 权重文件解析
  kv_l2_cache.cu/hpp       # GPU RAM 前缀 KV offload 缓存
  spec_tree.hpp            # P0-P3 投机栈：draft vocab、后缀自动机、动态树宽
  antiloop.hpp             # 反循环护栏（DRY + ThinkLoopGuard）
  kernels/                 # 各层 CUDA kernel
    gdn.cu (12.7k)         # GDN：T<64 寄存器递推 / T>=64 chunk-64 并行 WY
    qsa.cu (21.9k)         # QSA + indexer + FP8/BF16 KV
    moe_nvfp4.cu (8.8k)    # NVFP4 MoE
    hc4.cu (8.2k)          # HC4 mix / inject
    dense.cu (6.6k)        # 普通 dense 投影
    dflash2.cu (1.8k)      # DFlash2 drafter（5 层滑窗 + conv + 候选选择）
    ple.cu (858)           # PLE forward / commit
    vision.cu (809)        # 27 层 ViT + 2x2 spatial merger
  http/
    http_server.cpp/hpp    # 纯 C++20 HTTP/SSE server (httplib 单文件)
    qwen4_chat.cpp/hpp     # ChatML 组装、OpenAI/Agent 协议
    pico_engine_runner.cu  # HTTP ↔ Engine CUDA 桥
    tokenizer.cpp/hpp      # C++ tokenizer
    vision_prep.cpp/hpp    # 图像编码预处理
    metrics_store.cpp/hpp  # 指标统计
tests/                     # host-only 单测（loader / antiloop / spec-tree）
web/                       # Web UI（4 语言 i18n）、monitor、bench
Makefile                   # nvcc 编译，gencode compute_110a
```

---

## 3. 推理流程

### 3.0 总览流程图

```mermaid
flowchart TB
    subgraph HTTP["HTTP/SSE 服务层"]
        A["客户端请求 (OpenAI / Agent 协议)"] --> B["http_server.cpp 路由 + 鉴权"]
        B --> C["qwen4_chat.cpp: ChatML 组装 + tokenize + vision prep"]
    end
    C --> D["pico_engine_runner.cu: 分配 slot / 创建 session"]

    subgraph PREFILL["1. Prefill (分块前向)"]
        D --> E["chunk0 = 2048 tok → dense 路径"]
        E --> F["chunk1+ = 4096 tok → sparse (QSA) 路径"]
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
        N --> O["P2: 后缀自动机 + 接受模型\n融合高频后缀进树 (N≤16, 深度≤15)"]
        O --> P["P3: pick_dynamic_tree_width\n按历史 AL 裁剪树宽"]
        P --> Q["target 模型一次 forward 验证整棵树\n(tree_N 个 token, batched)"]
        Q --> R["walk_ddtree_accept: 沿树最长匹配\n接受 n_accept + bonus_tok"]
        R --> S["commit: PLE conv_state 按 n_accept 恢复\nDFlash2 KV ring 更新"]
        S --> T{"stop / max_tokens /\ncontext 满?"]}
        T -->|否| N
        T -->|是| U["完成"]
    end

    L --> T
    U --> V["on_token 回调 → SSE 流式返回"]

    subgraph CONC["多 slot 并发 (continuous batching)"]
        W["step_mixed_batch(prefills, decs)"] --> X["每个 prefill session 每次推一个 chunk"]
        W --> Y["decs: 按 ema_al 自适应 blk (1/4/8)"]
    end
    D -.并发调度.-> W

    subgraph CACHE["缓存"]
        V --> Z["prefix cache 命中 → 跳过对应 prefill chunk"]
        Z -.可选.-> AA["L2 RAM cache: 长前缀 KV offload"]
    end
    D --> Z
```

### 3.2 请求入口

```
HTTP/SSE 请求
  → http_server.cpp            (路由、鉴权)
  → qwen4_chat.cpp             (ChatML 组装 + tokenize + vision prep)
  → pico_engine_runner.cu      (CUDA 流管理、session 生命周期)
  → Engine::generate_one()     (单请求)
  → Engine::run_concurrent_batch()  (多 slot 并发)
```

### 3.3 Prefill（分块前向）

1. Prompt 分块：**chunk0 = 2048 token 走 dense 路径**（全注意力），**chunk1+ = 4096 token 走 sparse 路径**（QSA）——sparse 路径减半权重读取与 MoE 启动。
2. **PLE 磁盘预取重叠**：PLE 权重不在显存，按 n-gram 从磁盘查表。当前 chunk 的 GPU 计算进行时，CPU 线程并行查下一个 chunk 到 pinned buffer（双缓冲）；Layer-0 的 GPU 命令在 Layer-1 前才 join，实现全重叠。
3. **DFlash2 context KV**：只对最后 2048 token 滑窗物化 drafter 用 KV（`df2_materialize_ctx_kv`），前缀不占显存。
4. 最后一块才 `compute_logits=true`，采样出 **第一个 token** 作为 `pending_token`。

### 3.4 Decode

#### 普通模式（`--no-dflash`）

每步 1 token：CUDA Graph（`launch_target_batch_graph`）launch → H2D 取结果 → 下一轮。

#### DFlash2 投机模式（默认）

每步一次 **draft → verify → accept**：

```
1. kick_tree_draft()
   - DFlash2 drafter（5 因果滑窗层 + 2-tap group-16 conv）自回归 7 步
   - 每步取 target lm_head top-16 候选 → 构建 DDTree
   - [P2] fuse_lookup_into_ddtree：后缀自动机 + Empirical-Bayes 接受模型
         将历史高频后缀融合进树（树可扩至 16 节点 / 深度 15）
   - [P3] pick_dynamic_tree_width：按历史接受率动态裁剪树宽

2. launch_target_tree_batch_graph()
   - target 模型一次 forward 验证整棵树（tree_N 个 token，batched）

3. walk_ddtree_accept()
   - 从锚点沿树走：目标采样 token 匹配 child 则接受，否则停止
   - 输出 n_accept + bonus_tok（断点处 target 采样出的新 token）

4. commit
   - PLE conv_state 按 n_accept 恢复（verify 时不更新状态）
   - DFlash2 KV ring 用接受路径更新
```

**AL（acceptance length）** = 每步平均接受的 token 数，目标 4-8。`ema_al` 维护每 session 的 EMA 接受率，用于自适应选择 block 大小。

### 3.5 DDTree（Draft Decision Tree）

候选 token 的组织结构（`DfTreePack`，每 slot 160 字节）：

```
node 0: anchor token (parent=-1, depth=0, prob=1.0)
node i: tok / parent / depth (≤15) / node_prob (= exp(Σ logp 沿父链))
```

- 根到任一节点的路径 = 一条完整候选序列
- 一次 target forward 验证多条分支，**最长匹配前缀全部接受**
- 树大小由 `df2_draft_build_N` / `df2_max_fuse_N` 决定，允许值 {4,6,8,10,12,16}，受 `B * N ≤ kMaxVerifyToks (64)` 限制

**循环层状态处理**：GDN 和 PLE 的状态取决于父链，`fill_tree_topology_meta` 为每个节点预计算 tap 索引（`walk_back` 沿父链走 0..3 步 / 0,3,6,9 步），verify 时各节点取自己祖先的正确 recurrent state。

### 3.6 并发调度（continuous batching）

```
step_mixed_batch(prefills, decs):
  - 每个 prefill session 每次推一个 chunk（剩余 ≤512 直接完成）
  - decs → step_decode_batch：按 ema_al 自适应选 blk
      K≤2 → 8；mean_al 低 → 1；高 → 8；中间 → 4
      （阈值随 K 变化：K≤4 low 1.55 / high 6.50，K≤6 low 1.85 / high 4.60，K>6 low 2.15 / high 4.30）
  - 纯 prefill 单 session 走 fast path（零额外开销）
  - PLE 预取线程跨 slot 复用
```

`PICO_MIXED_BATCH=0` 可回退到非混合模式（prefill 与 decode 串行）。

### 3.7 缓存

| 缓存 | 说明 |
|---|---|
| Prefix cache | `start_session` 检查已有 KV 前缀可复用（Tip + Anchor + Cancel-Resume），命中跳过对应 prefill chunk |
| L2 RAM cache | `kv_l2_cache.cu`，把长前缀 KV 压缩到 GPU RAM（`--kv-ram-cache-gb`），`--kv-ram-min-tokens` 控制最小 checkpoint 长度（默认 4096） |
| PLE 磁盘缓存 | 128 shard × 1250028 行 n-gram 表，`warm_cache_roots` 预热 |
| Vision buffer | 仅 prefill 期间驻留，prefill 结束后释放（decode VRAM 为 0） |

### 3.8 采样与护栏

- `sample_one_from_logits`：支持 greedy / temperature / top-p / top-k
- **Penalty**：repetition / presence / frequency penalty；`</think>` 边界处重置，防止抑制工具调用中的 verbatim 拷贝
- **DRY + ThinkLoopGuard**（`antiloop.hpp`）：低多样性循环检测与推理预算控制

---

## 4. 编译与部署

```make
# Makefile 关键变量
NVCC     := nvcc (或 ./cuda13/rt/bin/nvcc)
GENCODE  := -gencode arch=compute_110a,code=sm_110a
CXXFLAGS := -O3 -std=c++20 -pthread
NVFLAGS  := -O3 --use_fast_math -lineinfo
LDFLAGS  := -lcublas -lcublasLt -lcuda -lcudart -lgomp
```

- `make` → `build/pico-qwen4`
- `make test-loader` / `test-antiloop` / `test-spec-tree` → host-only 单测
- `./build/pico-qwen4 --model DIR --serve-http --port 8000` 启动服务
- `serve-qwen4.sh` / `install_service.sh` / `ensure_hugepages.sh`：部署脚本
- `scripts/setup_cuda13_thor.sh`：CUDA 13.5.1 环境安装

### 主要 CLI 选项

| 选项 | 说明 |
|---|---|
| `--model DIR` | HF Qwen4-35B-A3B-NVFP4 safetensors 目录（必需） |
| `--dflash2 DIR` | DFlash2 权重目录（可选） |
| `--no-dflash` | 禁用投机解码 |
| `--no-vision` | 纯文本模式，跳过 ViT 权重 |
| `--max-slots N` | 并发 slot 数 1..8（默认 4） |
| `--max-context N` | 每 slot 最大 context（默认 262144） |
| `--kv-dtype fp8\|bf16` | QSA KV cache dtype（默认 fp8） |
| `--kv-ram-cache-gb F` | L2 RAM 前缀缓存大小（默认 0=关闭） |
| `--serve-http` | 启用内置 HTTP/SSE server |
| `--test-parity` | DFlash2 开/关 token 级对齐验证 |
| `--test-batch4` / `--test-batch8` | 4/8 路并发批处理对齐 + 吞吐测量 |
| `--profile` | 各组件 CUDA event 时序分解 |

---

## 5. 测试

| 测试 | 说明 |
|---|---|
| `--test-kernels` | sm_110a 内核自测（含 DFlash2 注意力 FP32 reference 对比） |
| `--test-prefix-cache` | 100% bit-exact GPU 前缀缓存（Tip + Anchor + Cancel-Resume） |
| `--test-parity` | DFlash2 ON vs OFF greedy token 位级一致 |
| `--test-batch4` / `--test-batch8` | 多 slot 批处理一致性 + 聚合 tok/s |
| `--test-bench` | 生成基准（tok/s + AL） |
| `make test-loader` | safetensors index + PLE n-gram 磁盘读（host-only） |
| `make test-antiloop` | 反循环护栏（DRY + ThinkLoopGuard） |
| `make test-spec-tree` | P1 draft vocab + P2 suffix automaton + P3 动态树宽 |
| `tests/test_sglang_api.py` | 与 sglang API 兼容性测试 |
