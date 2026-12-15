# CSA2 多卡低精训练设计：复用现有 Attention 与并行流程

# 1. 需求背景

## 1.1 为什么需要低精训练与低精缓存

**容量问题：**CSA2 已通过 Full、Reindex、Reuse 复用全局 Main KV、Indexer K 和部分 Top-K，但长上下文仍需保存大量 KV。论文进一步对全局缓存使用 FP4，以降低 HBM 和持久化缓存占用；局部 SWA KV 则保留 FP8。论文还明确提到训练阶段使用 FP4 全局 KV 缓存。[论文引言及 §2.4.4](https://arxiv.org/html/2609.19969)。

**精度问题：**直接将 BF16 模型的激活存成 FP4/FP8，可能改变索引 Top-K 和注意力结果。量化感知训练（QAT）让训练前向经历目标量化误差，使模型有机会适应随后使用的低精推理路径；是否减小质量损失仍需同条件对照验证。

**数据边界：**完整路径是“量化并保存数据与 scale → 从低精缓存读取 → 按消费者需要反量化或直接低精计算”。因此，**注意力计算使用 BF16 或内部 FP32，不妨碍缓存以 FP4 保存**；决定存储收益的是缓存里的物理表示。只做 QDQ 并把反量化结果保存为 BF16，不会获得这一收益。

## 1.2 四个缓存/检索低精节点

| 节点 | 目标与收益 | 当前训练消费方式 |
| --- | --- | --- |
| Indexer Q | **检索计算：**本层临时 MXFP4 操作数；训练前向经历评分及 Top-K 变化，不计入缓存容量。 | 原生 MXFP4 QDQ 后恢复 BF16，参考评分转 FP32 计算；尚无低精评分算子接入。 |
| Indexer K | **跨层索引缓存：**Full 生产的 MXFP4 可缩小共享状态，Reindex 复用同一量化结果；低精评分仍待接入。 | OCP E2M1/E8M0 block32 packed 缓存，评分前反量化。 |
| Main KV | **全局注意力缓存：**E2M1 数据配 E4M3 或 E8M7 scale，group16，缩小跨层共享状态；训练前向暴露所选格式的反量化误差。 | Full 保存 packed；主注意力入口恢复所需 BF16 库，原 Top-K 与 attention 代码负责选择和计算。 |
| SWA KV | **局部窗口缓存：**E4M3 数据配 E8M0 或 E8M7 scale，group32，缩小本层局部 KV；训练前向暴露局部量化误差。 | 本层保存 packed；主注意力入口恢复 BF16，原窗口规则负责可见性。 |

主注意力接收**本层 Main Q + 本层局部 SWA KV + Top-K 选中的 Main KV**。Indexer Q/K 只决定 Top-K，不作为主注意力的 K/V。量化后的缓存值反量化为 BF16 参与注意力是符合目标的；收益取决于其此前是否真的以低精字节存储。**CSA2 低精只覆盖上述三个缓存/索引格式，不覆盖 CSA2 内部 Linear 投影**：`dtype_schemes` 里的 W/A scheme 由 MoE expert / Dense replacement 消费，CSA2 attention replacement 不接收 `linear_dtype_scheme`/`linear_allowlist`。[论文 §2.4.4](https://arxiv.org/html/2609.19969)、[FlashMLA 参考量化](https://github.com/deepseek-ai/FlashMLA/blob/main/tests/quant.py)。

## 1.3 本次目标与边界

**低精写入：**沿用现有格式和 `CSA2CacheTensor`。以 D=512 为例，Full 的 Main KV 每行保存 288/320 字节，Indexer K（D=128）每行 68 字节；本层 SWA KV 每行保存 528/544 字节。本设计覆盖多卡写入、CP 字节传输、TP 评分汇总、跨层读取及浮点梯度回传；量化边界使用 STE，支持范围见第 9 章。

**原样计算：**Indexer Q/K 按现有逻辑量化或解包后进入原评分；Main/SWA 在各自 attention 调用前恢复为 BF16。`use_fused_ops=true` 继续调用现有 SMLA，`false` 继续调用现有 `reference_sparse_attention`。不因开启低精切换到 FA v2、选中行分块 attention、掩码预算或另一套 sink 处理。

**收益边界：**共享状态确实保存 packed 字节，前向也真实经历量化误差；现有 attention 都要求 BF16 KV，故消费时仍有 BF16 临时副本。`false` 路径还会构造原有的整库拼接和稠密分数，长序列/大 batch 可能显存不足；仅凭缓存行宽不能承诺峰值显存或吞吐改善。Indexer 评分也仍在 BF16/FP32 路径中进行。

---

# 2. 前提与实现基础

## 2.1 一个 token 怎样完成一次 CSA2 attention

### 2.1.1 先看 attention 理论流程

把 token `t` 想成正在处理的一个词：它能直接看附近，也可能需要更远处的信息。**核心是先由 Indexer 找到远处条目的位置，再由主注意力读取近处和选中的远处内容。**从图顶端的 `t` 开始读；蓝色是普通流程，黄色是临时低精 QDQ，橙色是低精 packed KV 缓存（见 §2.1.2）。

```mermaid
graph TB
    subgraph S1 ["① 当前 token：准备提问和近邻"]
        H["token t：本层输入 H"] --> MQ["Main Q：真正阅读时的问题"]
        H -->|加入近邻窗口| SW["SWA KV：附近可读的内容"]
        H -->|仅 Full / Reindex| IQ["Indexer Q：找远处的线索"]
    end
    subgraph S2 ["② Full：预先整理远处内容"]
        SRC["Full 的压缩输入：待整理内容"] --> COMP["每 r 个 token 压成 1 条"]
        COMP --> IK["Indexer K：每条的检索标签"]
        COMP --> MAIN["Main KV：每条的可读内容"]
    end
    subgraph S3 ["③ Indexer：只选位置，不读内容"]
        SCORE["评分 + 因果界：只查可见条目"] --> TOP["Top-K：选中的条目位置"]
    end
    subgraph S4 ["④ 主注意力：读取并汇总"]
        READ["按位置选 Main KV 内容"] --> ATTN["主注意力：算权重并汇总内容"]
        ATTN --> OUT["token t 的新表示"]
    end
    IQ -->|检索线索| SCORE
    IK -->|检索标签| SCORE
    TOP -->|条目位置| READ
    MAIN -->|条目内容| READ
    MQ -->|正式提问| ATTN
    SW -->|近处内容| ATTN
    classDef normal fill:#eaf2ff,stroke:#4276c2,color:#172b4d
    classDef qdq fill:#fff4b8,stroke:#a88600,stroke-width:2px,color:#302700
    classDef packed fill:#ffe0bd,stroke:#bd5c00,stroke-width:2px,color:#3d2100
    class H,SRC,COMP,MQ,SCORE,TOP,READ,ATTN,OUT normal
    class IQ qdq
    class SW,MAIN,IK packed
```

例如，同一样本的第 100 个 token 需要第 20 个 token 附近的线索（数字仅用于说明）：

1. **① 准备：**`t` 进入本层后，`Main Q` 留给最后真正读内容时使用，`SWA KV` 提供能直接看的近邻；Full/Reindex 层还会生成用于找远处的 `Indexer Q`。
2. **② 整理：**Full 已把它负责的内容每 `r` 个 token 压成一条。每条都有供查找的 `Indexer K`（标签）和供阅读的 `Main KV`（内容）；后续层复用这份结果。
3. **③ 找位置：**`Indexer Q` 与各条 `Indexer K` 匹配，先排除未来和其他样本，再由 `Top-K` 选出若干条目；其中可能有包含第 20 个 token 附近线索的一条。**此时只确定了位置，还没有用这些内容计算主注意力。**
4. **④ 读内容：**主注意力把近邻 `SWA KV` 和选中的远处 `Main KV` 放进同一次计算：用 `Main Q·K` 算相关度，一次 softmax 得到关注权重，再加权汇总 `V`，得到 `t` 的新表示。若没有可见的远处条目，仍可看近邻。

Reuse 层直接沿用已选位置，Reindex 层重新查找；候选池只影响第③步查找的范围，层间分工见 §2.1.3。训练时的 Indexer KL 另用于优化查找。

### 2.1.2 低精对应图中哪些节点

对照图中的颜色和节点名：黄色标出第①步生成、第③步评分时使用的临时查询；橙色标出第①步的本层窗口 KV 和第②步的共享 KV。以下按三项缓存/检索低精均开启说明；未启用的项保持 BF16。CSA2 低精只覆盖这三条缓存/索引路径，内部投影保持原精度，不改动数据流节点，也不改变 `Top-K` 的因果规则。

| 图中节点 | 保存方式 | 在图中何处使用 |
| --- | --- | --- |
| 黄色 `Indexer Q` | 临时 MXFP4 QDQ，不落缓存。 | 第③步用恢复的 Q 参与 BF16/FP32 参考评分。 |
| 橙色 `Indexer K` | Full 以 MXFP4 packed 跨层共享。 | 第③步先解包 K，再与 Q 评分。 |
| 橙色 `Main KV` | Full 以 FP4 packed 跨层共享。 | 第④步调用现有主注意力前解包为 BF16；原 Top-K 逻辑决定可见条目。 |
| 橙色 `SWA KV` | 每层以 FP8 packed 保存自己的窗口，不跨层共享。 | 第④步调用现有主注意力前解包为 BF16；原窗口逻辑决定可见条目。 |

蓝色 `Main Q` 保持 BF16，`Top-K` 是位置索引。橙色 packed 缓存的训练反向经 STE 返回逻辑 BF16 梯度。`r` 决定**多少原始 token 压成一个 KV 条目**；FP4/FP8 决定**每个条目占多少字节**。格式与可选项见 §2.2，物理字节数见 §2.3。

### 2.1.3 层间复用与多样本边界

| 层角色 | 图中的路径 |
| --- | --- |
| Full | 生产 Main KV、Indexer K、本层 Top-K；可发布候选池。 |
| Reindex | 复用 Full 的 KV，用本层 Indexer Q 重选 Top-K。 |
| Reuse | 复用 Full 的 Main KV 和最近一次 Top-K，不运行 Indexer。 |

- **普通 batch：**`B` 是同时处理的独立序列数；`B>1` 时每行各有自己的 KV，不跨行。
- **packed 样本：**一行内串接多个样本，累计边界 `cu_seq_lens` 标出各样本起止；每条样本单独压缩。CP（上下文并行，即把序列切到多卡）仍沿用这些边界。
- **当前限制：**一行内打包只支持 `B=1`，且不接收常规的稠密注意力掩码。本次 `micro_batch_size=8` 保持每行一个文档的普通 `[8,1024]` 输入，CP2 后为 `[8,512]`；候选池与压缩对齐边界见 §6.8。

## 2.2 论文约束与当前工程选择

### 2.2.1 三项低精格式与依据

| 数据 | 当前可选格式与边界 | 实现依据 |
| --- | --- | --- |
| Indexer Q/K | 固定 OCP E2M1 数据 + E8M0 scale，block32；K 保存 packed，Q 做 QDQ；不提供 BF16 scale 选项。 | `torch_npu.npu_dynamic_mx_quant(scale_alg=0)` 与 `npu_anti_mx_quant`；Q/K 采用同一量化配方。 |
| Main KV | E2M1 数据，group16；每组 scale 可选 E4M3 或 E8M7/BF16，均按工程规则 `amax/6` 估计，无第二级 global scale。 | 按 [FlashMLA 参考代码](https://github.com/deepseek-ai/FlashMLA/blob/main/tests/quant.py) 组合 `torch_npu.npu_dtype_cast` 和 PyTorch 分组归约；没有匹配两种 scale 布局的一体化已安装 torch_npu 算子。 |
| SWA KV | E4M3 数据，group32；scale 可选 E8M0（向上二次幂）或 E8M7/BF16（`amax/448`）。 | E8M0 用 `npu_dynamic_mx_quant(scale_alg=1)` / `npu_anti_mx_quant`；BF16 scale 用分组 FP32 归约和 E4M3 cast。布局参考 [FlashMLA 缓存格式](https://github.com/deepseek-ai/FlashMLA#fp8--fp4-kv-cache-format)。 |

Indexer 的 block32/E8M0 来自 [OCP MXFP4 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，Main KV 的 group16/E4M3 来自[论文 §2.4.4](https://arxiv.org/html/2609.19969)，不能混为同一种 FP4。论文要求 SWA 保留 FP8，其 group32/E8M0 布局参考 [DeepSeek V4.1 FlashMLA](https://github.com/deepseek-ai/FlashMLA#fp8--fp4-kv-cache-format)。Main/SWA 的 `e8m7` 是当前训练实现另行开放的 BF16 scale 选择，不是论文规定的 Main E4M3 scale；分组、非对齐 token 数及 BF16 scale 路径的验证范围见[测试报告](../../../hyper-parallel-dev/docs/design/CSA2低精训练测试报告.md)。

这里的 `mxfp4` 是**完整格式名**，不是只指定 4-bit 数据宽度：它同时规定每个元素为 E2M1、每 32 个元素共享一个 E8M0 scale。当前 Indexer 的写入和 QDQ 都调用相同的 OCP MX 算子配方，不能通过 YAML 独立改变其中的 scale 或块宽；若开放 `scale_format: e4m3/e8m7`，那将是另一套格式和打分数值路径，不能继续称为当前的 OCP MXFP4。Main KV 虽也用 E2M1 数据，但采用 group16 与可选 E4M3/E8M7 scale，所以用 `fp4_e2m1` 加独立的 `scale_format` 表示，不能与 Indexer 的 `mxfp4` 混用。SWA 的 FP8 数据与 scale 也分别配置。**配置只暴露当前确实有不同实现路径的选择；固定配方由格式名和实现共同确定。**

[SGLang V4.1 缓存格式定义](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh)提供另一份推理侧数据参照：压缩 KV 用 E2M1 + E4M3/group16，SWA KV 用 E4M3 + E8M0/group32；可选的 FP4 Indexer K 用 E2M1 + E8M0/group32。它支持这里的**窄 scale 格式选择**，但不能据此认定两端缓存字节可直接互换；页内排列见 §2.3.3。

### 2.2.2 训练 / 推理算子对照

| 缓存 | 训练算子（torch_npu） | 推理算子（vllm-ascend） |
| --- | --- | --- |
| Indexer K | `npu_dynamic_mx_quant(scale_alg=0)` + `npu_anti_mx_quant` | Triton `quantize_mxfp4_indexer`（`_ceil_e8m0_scale_byte`） |
| Main KV | `npu_dtype_cast(float4_e2m1fn_x2)` + 分组 E4M3 或 BF16 scale | `kv_compress_epilog_v2(quant_mode="mxfp4_bf16", group_size=16)` |
| SWA KV | E8M0：`npu_dynamic_mx_quant` / `npu_anti_mx_quant`；BF16：分组归约 + E4M3 cast / 乘 scale 解码 | `kv_compress_epilog_v2(quant_mode="mxfp8_bf16", group_size=32)` |

Main/SWA 训练端各自可选 1 字节的窄 scale 或 2 字节的 E8M7/BF16 scale，Indexer 仍固定 E8M0。这里 `e8m7` 是 YAML 值，代码实际使用 `torch.bfloat16`；`scale_format: bf16` 不是可解析选项。推理 `kv_compress_epilog_v2` 输出 BF16 scale；格式差异与对应行宽见 §2.3 和 §2.4。

## 2.3 当前物理布局

### 2.3.1 训练端物理布局

| 对象 | BF16 字节/条目 | packed 字节/条目 | 计算方式 |
| --- | ---: | ---: | --- |
| Main KV（D=512，E4M3 scale） | 1024 | 288 | 256 个 FP4 数据字节 + 32 组 × 1 字节 scale。 |
| Main KV（D=512，E8M7/BF16 scale） | 1024 | 320 | 256 个 FP4 数据字节 + 32 组 × 2 字节 scale。 |
| Indexer K（D=128） | 256 | 68 | 64 个 FP4 数据字节 + 4 个 E8M0 scale 字节。 |
| SWA KV（D=512，E8M0 scale） | 1024 | 528 | 512 个 FP8 数据字节 + 16 组 × 1 字节 scale。 |
| SWA KV（D=512，E8M7/BF16 scale） | 1024 | 544 | 512 个 FP8 数据字节 + 16 组 × 2 字节 scale。 |

表中是当前各选项的**物理缓存行宽**，不含 allocator 对齐、临时反量化值、梯度和参数；E8M7 路径的行宽在代码中按 32 字节对齐，这里的 512 维数据恰好已对齐。Main/Indexer packed 状态跨层共享；SWA packed 仅供本层注意力消费，不发布到跨层共享状态，其实际释放时机取决于反向图与 allocator。主注意力内部可用 BF16/FP32，不要求 FP4 attention GEMM。当前多卡整训、融合补测及性能口径统一见第 10 章；历史版本含不同 attention 消费者的数据不能混用。

一般宽度 `D` 下，Main 行宽为 `D/2 + D/16`（E4M3）或 `align32(D/2 + 2D/16)`（E8M7）；SWA 为 `D + 2×ceil((D/32)/2)`（E8M0 scale 槽成对补齐）或 `align32(D + 2D/32)`（E8M7）。Indexer K 为 `D/2 + 2×ceil((D/32)/2)`。Main 要求 `D` 为 16 的正倍数，SWA/Indexer 要求 32 的正倍数，行与行之间不共用分组或补齐通道。

这里的 256 个 FP4 字节由 Main KV 的 512 通道、每字节打包两个 E2M1 值直接得到；它与[性能与正确性问题分析](../../../hyper-parallel-dev/docs/design/CSA2低精训练性能与正确性问题分析及优化方案.md)中的执行分块上限 256 个 query、稠密掩码上限 256 MiB 是三种不同量。行宽随 scale 格式确定，不是调优参数。

### 2.3.2 vllm-ascend 推理端物理布局

| 对象 | BF16 字节/条目 | packed 字节/条目 | 计算方式 |
| --- | ---: | ---: | --- |
| Main KV（D=512） | 1024 | 320 | 256 个 FP4 数据字节 + 32 组 × 2 字节 BF16 scale。 |
| Indexer K（D=128） | 256 | 68 | 64 个 FP4 数据字节 + 4 个 E8M0 scale 字节。 |
| SWA KV（D=512） | 1024 | 544 | 512 个 FP8 数据字节 + 16 组 × 2 字节 BF16 scale。 |

推理侧 `kv_compress_epilog_v2` 把 Main KV / SWA KV 的 scale 内联为 BF16（2 字节），故行宽变为 320 / 544 字节；Indexer K 沿用 E8M0，仍为 68 字节。训练端现在可在 YAML 选择同样的 scale 类型与行宽；量化算法和字节值仍需 golden 对照，不能只凭行宽断言 ABI 完全兼容。

### 2.3.3 SGLang V4.1 推理缓存布局参考

这里只比较**缓存的数据类型、scale 和排列**，不分析 SGLang 算子。SGLang 的 `V41` 对应 SWA 缓存，`V41_FP4` 对应部分压缩 KV 缓存；FP4 Indexer K 是可选路径。以 KV 宽度 512、Indexer K 宽度 128 为例：

| 对象与 SGLang 布局 | 每 token 的编码 | 与本训练实现的关系 |
| --- | --- | --- |
| 压缩 KV：`V41_FP4` | 256B E2M1 数据 + 32B E4M3 scale，group16，共 288B | 对应 Main KV 的 `e4m3` 选项；不对应 `e8m7` 的 320B。 |
| SWA KV：`V41` | 512B E4M3 数据 + 16B E8M0 scale，group32，共 528B | 对应 SWA KV 的 `e8m0` 选项；不对应 `e8m7` 的 544B。 |
| Indexer K：可选 FP4 缓存 | 64B E2M1 数据 + 4B E8M0 scale，group32，共 68B | 数据类型、分组和逻辑行宽与当前 Indexer K 对应。 |

这些行宽来自 SGLang 的 [KV 布局定义](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/kernels/jit/include/sgl_kernel/deepseek_v4/kv_layout.cuh)及 [Indexer 缓存定义](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py)。源码将无符号 E8M0 scale 写作 `UE8M0`。量化规则也可作为数据级参照：

- 压缩 KV：E4M3 scale = `E4M3(clamp(amax/6, 2^-9, 448))`；FP4 每字节打包两个通道，偶数通道在低 4 位。
- SWA KV：E8M0 scale = `2^ceil(log2(max(amax/448, 1e-4)))`。
- 可选 FP4 Indexer K：E8M0 scale = `2^ceil(log2(max(amax/6, 1e-4)))`；舍入方式另有实现选项。

前两项见 [KV 数据参考实现](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/test/kernels/deepseek_v4/dsv41_kv_quant_reference.py)，Indexer 见其[量化代码](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/kernels/ops/quantization/fp4_indexer_quant.py)。类型与行宽相同仍不能推定舍入和编码字节一致。

**行宽相同，页内地址不一定相同。** SGLang 的 `V41` / `V41_FP4` 先存一页所有 token 的数据，再存这一页所有 scale，页尾还可能按 512B / 256B 对齐；`V41_NEW` / `V41_FP4_NEW` 则按每个 token 的“数据 → scale”交错存放，无页尾填充。

本训练的 packed 张量也是逐 token 的“数据 → scale”，因此更接近 `_NEW` 的**行内排列**，但没有复用 SGLang 的分页地址约定；不能直接把整块缓存当成对方格式读取。可选 FP4 Indexer K 在 SGLang 的 CUDA 缓存中也采用[页内数据区与 scale 区分开存放](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/kernels/ops/kvcache/dsv4_fp4_index_k_cache.py)。

SGLang 的 V4.1 `V41` / `V41_FP4` 定义中没有 BF16 scale；旧 `V4` 布局中的 BF16 字节是 **RoPE 数据**，不能当成 V4.1 的 BF16 scale 证据。其[压缩 KV 的 `auto` 规则](https://github.com/sgl-project/sglang/blob/a93e89fd4a4eefb52c3ce73a609317d716d2a6ab/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py)在压缩比 1/2 时选 FP4，在 4/128 时选 FP8；这是推理缓存策略，不引入本训练 YAML 的新格式选项。

## 2.4 训练/部署推理格式一致性（论文 / 训练实现 / 推理框架参考）

> 训练端保留 Main KV 的论文 E4M3 scale 与 SWA KV 的工程 E8M0 scale，并提供 BF16 scale 的 `e8m7` 选项；是否与部署算子逐字节兼容仍需 golden 核验。

**重点对比** —— 先对照论文、本训练与 vllm-ascend 的格式规定：

| 缓存 | 论文 §2.4.4 | CSA2 训练实现 | vllm-ascend 推理 | 一致性 |
| --- | --- | --- | --- | --- |
| Indexer K（D=128） | OCP MXFP4（E8M0，block32） | E2M1 + E8M0，68B | E2M1 + E8M0，68B | 布局一致；ceil/floor 舍入字节仍待 golden |
| Main KV（D=512） | E2M1 + E4M3 scale，group16 | E4M3：288B；E8M7/BF16：320B | E2M1 + BF16 scale，group16，320B | 论文配方与部署配方均可选；字节值待核 |
| SWA KV（D=512） | FP8（未规定 scale） | E8M0：528B；E8M7/BF16：544B | FP8 + BF16，group32，544B | 两种 scale 均可选；字节值待核 |

上表的每条目字节数：Indexer K 均为 68B；Main KV 窄 scale 288B、BF16 scale 320B；SWA KV 窄 scale 528B、BF16 scale 544B。训练配置选 `e8m7` 时，物理行宽与该部署端相同。SGLang V4.1 是另一种部署参照：其 Main/SWA 窄 scale 的类型、分组和 288/528B 行宽与本训练的 `e4m3` / `e8m0` 选项对应，BF16 scale 则应以 vllm-ascend 为参照；两者的缓存页布局与逐字节兼容性还需分别核验（见 §2.3.3）。

**重点依据**：

- 论文 §2.4.4（已核 PDF）：Main KV = E2M1 + 每 16 通道一个 E4M3 scale（遵循 NVFP4、省略第二级 global scale、RoPE 后统一量化，动态范围 448×6=2688）；SWA KV 因对量化敏感保留 FP8；Indexer 沿用 OCP MXFP4。
- 训练 `quantize_main_kv` / `quantize_swa_kv` / `quantize_indexer_k`：Main 的 E4M3 路径按 `amax/6` 估计 scale；SWA 的 E8M0 路径使用原生 MX 算子。`e8m7` 路径以 BF16 存 scale，分别按 `amax/6`、`amax/448` 计算。
- 推理 `kv_compress_epilog_v2`（`mxfp4_bf16`/`mxfp8_bf16`）：scale 内联为 BF16（2 字节），512 元素行固定 320/544 字节。

**重点分析** —— 差异根源：

- **为什么出现差距**：scale 类型改变会改变行宽，也可能改变数据部分的量化舍入；不能推断数据字节相同。论文 Main 使用 1 字节 E4M3，vllm-ascend 使用 2 字节 BF16；SGLang V4.1 使用 1 字节 E4M3。
- **vllm-ascend 的 BF16 格式**：Titan 的 `kv_compress_epilog_v2` 路径把 BF16 scale 内联在缓存行，代价是每 scale 多 1 字节；训练端现可显式选择 `e8m7`，实际存 BF16 scale，同时保留论文 Main 的 E4M3 配方。[统一设计证据矩阵](../../../hyper-parallel-dev/docs/design/CSA_CSA2_Indexer_QK_MXFP4_QAT_统一设计.md) 中的格式差异仍成立。
- 注意 V4 论文（2606.19348）的 KV 仍是“RoPE 维度 BF16 + 其余 FP8”，Main KV 尚未 FP4 化；推理偏离的是 V4.1 的 E4M3，不是沿用 V4 的 RoPE-BF16。

**重点结论** —— 后果与处置：

- **是否保持一致：必须通过 golden。** 对接 vllm-ascend 时，`e8m7` 已解决 scale 类型、分组和行宽选择；对接 SGLang V4.1 时，`e4m3` / `e8m0` 对应其窄 scale 行宽。两种目标都还需核对量化字节和物理排列。
- 后果：
  - ①选择窄 scale 时，行宽 288/528 与 vllm-ascend 的 320/544 不同，需要转换；与 SGLang V4.1 行宽相同，但整块缓存组织方式需对齐；
  - ②选择 `e8m7` 时，训练实际用 BF16 scale 量化并解码，但未完成 vllm-ascend 的逐字节 golden；
  - ③BF16 scale 使 Main KV 多 32B、SWA 多 16B，容量收益应按实际选项计算。
- 处置建议：
  - 训练端保留 Main 的论文 E4M3 scale 与 SWA 的工程 E8M0 scale；
  - 若目标是 vllm-ascend 的 BF16-scale 部署，训练配置选择 `e8m7` 并完成 golden 核验；
  - 若目标是 SGLang V4.1 的窄 scale 缓存，选择 Main `e4m3`、SWA `e8m0`，并核验字节与页布局；
  - Indexer ceil/floor golden 核验另议。


---

# 3. 总体架构

## 3.1 用户使用示例（黑盒视图）

在 DeepSeek-V4.1-Flash 的现有 `plan_overrides` 中保留 attention replacement，只增加 `training.low_precision` 格式声明：

```yaml
training:
  low_precision:
    enabled: true
    dtype_schemes:
      indexer_qk:
        act_format: mxfp4 # 仅支持mxfp4
      main_kv:
        act_format: fp4_e2m1 # 仅支持fp4_e2m1
        scale_format: e4m3 # 可选 e4m3、e8m7；e8m7 即 BF16 scale
        group: 16  # 仅支持16
      swa_kv:
        act_format: fp8_e4m3 # 仅支持fp8_e4m3
        scale_format: e8m0 # 可选 e8m0、e8m7；e8m7 即 BF16 scale
        group: 32 # 仅支持32

plan_overrides:
  - match: "model.layers.*.self_attn"
    replace:
      kind: module
      implementation:
        _target_: hyper_parallel.components.modules.CompressedSparseAttention2
        use_fused_ops: false # 切换 Indexer/KL/Attention；true 当前要求 TP=1 且关闭候选池
        # indexer_load_balance: none # 可选 none/zigzag/greedy/hybrid；TP>1 时须为 none
        # main_kv_comm: all_gather # 可选 all_gather/all_to_all_v；CP 下 Main KV 的 gather 方式
```

若要使用 BF16 scale，只需把示例中的 `main_kv.scale_format` 和/或 `swa_kv.scale_format` 改为 `e8m7`；两项可以独立选择。`e8m7` 在代码中对应 `torch.bfloat16` scale，不能在 YAML 中直接写 `bf16`。Indexer K 的 E8M0 scale 不随这两项改变；Main/SWA 的 FP4/FP8 数据格式也不变。

`use_fused_ops` 只选择现有 V4.1 计算路径，不是 CSA2 低精的 backend 开关。`false` 使用参考 Indexer/KL/attention；`true` 的无候选池 Indexer 用 LI V2、KL 用融合实现、主注意力用 SMLA，候选池 Full/Reindex 在当前实现中显式报不支持，不自动回退。是否使用候选池由模型的候选来源决定。三个低精子项可以各自省略；未配置时对应边界为 identity。`enabled: false` 时不注入这些格式。配置生效的前提是现有 attention replacement 确实匹配目标层；格式字段本身不会创建另一条 replacement。

| 用户可见 | 行为 |
| --- | --- |
| 输入 | 原模型、现有 attention replacement、`training.low_precision` 三项格式 |
| 内部 | 配置转 typed dataclass 并进入统一构建上下文；family 把解析后的 `LowPrecisionConfig` 传进 `QuantizeCompressedSparseAttention2Module` 构造器，在构建阶段注册 Main/SWA 策略与 Indexer QK policy；Full 写入 packed Main/Indexer K，本层 SWA 也打包。 |
| 输出 | 注意力结果及模型 Parameter/state_dict 键保持原契约；低精缓存读出后以 BF16 参加计算。 |
| 明确失败 | 不支持的格式值、显式 replacement 规则未匹配模型模块、实际执行 Indexer Q/K 时非 NPU 或算子缺失、通道组宽不整除、TP>1 且启用 fused 或 Indexer balance |

## 3.2 总体类图

```mermaid
classDiagram
    class LowPrecisionConfig {
        +enabled
        +dtype_schemes
        +indexer_qk
        +main_kv
        +swa_kv
        +active_direct_formats()
    }
    class CompressedSparseAttention2 {
        +low_precision_formats
        +build_family(...)
    }
    class CompressedSparseAttention2Module {
        +forward(...)
        +_run_sparse_attention(...)
    }
    class QuantizeCompressedSparseAttention2Module {
        +_main_kv_qat_strategy
        +_swa_kv_qat_strategy
        +_apply_swa_kv_qat(...)
        +_apply_main_kv_qat(...)
    }
    class _TPCompressedSparseAttention2 {
        +_reduce_scores(...)
        +head_reducer()
    }
    class CPCompressedSparseAttention2 {
        +exchange_raw(...)
        +exchange_main(...)
        +_launch_compressed_bank(...)
    }
    class SharedCompressedAttentionState {
        +publish_compressed_kv(...)
        +require_compressed_kv(...)
        +publish_index_key(...)
    }
    class CSA2Indexer {
        +set_qk_policy(...)
        +_project_index_query(...)
        +_project_index_key(...)
    }
    class CSA2CacheQuantizer {
        +quantize(value)
        +dequantize(cache)
        +dequantize_selected(cache, indices)
    }
    class MainKVQATStrategy {
        +quantize(kv)
    }
    class SWAKVQATStrategy {
        +quantize(kv)
    }
    class IndexerQATPolicy {
        +quantize_query(q)
        +pack_owned_key(k)
    }
    LowPrecisionConfig ..> CompressedSparseAttention2 : context["low_precision"]
    CompressedSparseAttention2 ..> QuantizeCompressedSparseAttention2Module : 构造器注入 low_precision
    CompressedSparseAttention2Module <|-- QuantizeCompressedSparseAttention2Module : 继承
    QuantizeCompressedSparseAttention2Module <|-- _TPCompressedSparseAttention2 : 继承
    _TPCompressedSparseAttention2 <|-- CPCompressedSparseAttention2 : 继承
    QuantizeCompressedSparseAttention2Module *-- CSA2Indexer : Full/Reindex
    QuantizeCompressedSparseAttention2Module *-- MainKVQATStrategy : 持有
    QuantizeCompressedSparseAttention2Module *-- SWAKVQATStrategy : 持有
    CSA2Indexer *-- IndexerQATPolicy : 持有
    MainKVQATStrategy ..> CSA2CacheQuantizer : 打包 main_kv
    SWAKVQATStrategy ..> CSA2CacheQuantizer : 打包 swa_kv
    IndexerQATPolicy ..> CSA2CacheQuantizer : Full K 打包 indexer_k
    SharedCompressedAttentionState o-- CSA2CacheTensor : 跨层保存
    QuantizeCompressedSparseAttention2Module ..> SharedCompressedAttentionState : 发布/读取
```

只使用已有 `CompressedSparseAttention2` replacement；family 把格式解析成策略注入量化继承层，`CSA2CacheTensor` 表示物理字节缓存，attention 决定生产和消费时机。自定义 autograd 写入/读取边界（`quantizers/csa2/csa2_cache.py` 的 `_WriteCSA2Cache`/`_ReadCSA2Cache`）把梯度按原浮点逻辑形状送回生产者，模型参数和 checkpoint 键不变。

## 3.3 全流程与修改边界

### 3.3.1 CSA2 全流程与本次修改节点

沿 §2.1.1 的①～④看一次多卡前向：**CP 把序列分给不同卡，TP 把注意力头分给不同卡**。因此，本卡既要拿到其他 CP 卡拥有的 KV，又要在选点前汇齐各 TP 分片的评分。低精就在这个完整流程中接入：生产端先打包，CP 搬运字节，消费端等待完成后解包，TP 继续汇总解包后的浮点评分。

图中橙色为新增低精读写，紫色为改成字节载荷的 CP 交换，蓝色为沿用的 TP 分片/汇总。**TP 的改动是放行纯 CSA2 低精配置并接入原归约流程，不是把 TP 归约改为 FP4/FP8。**图按三项低精全开绘制；未开启的项保持浮点。`S_cp` 表示本卡持有的序列长度，`C_owner` 表示本卡生产的压缩行数。

```mermaid
flowchart TD
    CFG["配置绑定：CSA2 三项低精<br/>允许 TP/CP；保留原融合能力限制"]
    subgraph S1 ["① 当前 CP 分片：准备查询和近邻"]
        X["本层输入 H：B × S_cp × D"] --> TI["TP 按原布局准备输入与头分片"]
        TI --> QR["q_a_proj → norm：query_residual"]
        QR --> MQ["主 q_b_proj → RoPE<br/>本 TP 分片的 Main Q"]
        QR --> IQ["Indexer q_b_proj → RoPE"]
        IQ --> QQ["新增：Indexer Q MXFP4 QDQ"]
        TI --> SW["kv_proj → norm → RoPE"]
        SW --> SWQ["新增：本层 SWA KV 打包 FP8"]
        SWQ --> CS["修改：CP 交换邻窗所需的字节行<br/>等待完成，保留原窗口位置"]
    end
    subgraph S2 ["② Full：生产并共享远处内容"]
        FH["Full 的本地压缩输入"] --> CB["原 CP 压缩边界交换<br/>先补齐跨分片的压缩组"]
        CB --> L["compressor：得到本卡 latent<br/>B × C_owner × 512"]
        L --> KM["Main KV RoPE"] --> MP["新增：Main KV 打包 FP4"]
        MP --> CM["修改：CP 按文档前缀分发或聚集字节"]
        CM --> MS["等待完成：发布共享 packed Main KV"]
        L --> IK["Indexer wk → norm → RoPE"]
        IK --> KP["新增：Indexer K 打包 MXFP4"]
        KP --> CK["修改：CP 按序聚集 Indexer K 字节"]
        CK --> KS["等待完成：发布共享 packed Indexer K"]
    end
    subgraph S3 ["③ Full/Reindex 选点；Reuse 复用位置"]
        KS --> KD["新增：Indexer K 解包"]
        KD --> SCORE["本 TP 分片的 Q/K 评分"]
        QQ --> SCORE
        SCORE --> TSUM["原 TP：先汇总各头评分"]
        TSUM --> TOP["因果/候选约束 → Top-K<br/>发布整数位置，Reuse 直接读取"]
    end
    subgraph S4 ["④ 本卡查询读取内容，得到本层输出"]
        MS --> MD["新增：Main KV 入口解包"]
        CS --> SD["新增：SWA KV 入口解包"]
        TOP --> A["原主注意力<br/>参考计算或 SMLA"]
        MD --> A
        SD --> A
        MQ --> A
        A --> OP["o_a_proj → o_b_proj"]
        OP --> TO["原 TP 输出汇总/布局恢复"] --> OUT["本 CP 分片的层输出"]
    end
    CFG -.-> QQ
    CFG -.-> SWQ
    CFG -.-> MP
    CFG -.-> KP
    QQ -.-> KL["训练辅助 KL：学生为 Indexer Q/K/权重<br/>TP 汇总学生得分和 teacher 贡献后归一化"]
    KD -.-> KL
    TOP -.-> KL
    MS -.->|"teacher，停止梯度"| KL
    MQ -.->|"teacher，停止梯度"| KL
    KL -.-> AUX["随模型 loss 反传，训练 Indexer"]
    classDef quant fill:#ffb300,stroke:#9a3412,color:#111827;
    classDef cp fill:#eadcff,stroke:#7040a0,color:#26133b;
    classDef tp fill:#eaf2ff,stroke:#4276c2,color:#172b4d;
    class QQ,SWQ,MP,KP,KD,MD,SD quant;
    class CS,CM,CK cp;
    class TI,TSUM,TO tp;
```

| 修改位置 | 为什么在这里改 | 改完后保持什么 |
| --- | --- | --- |
| ①② 生产端 QDQ/缓存打包 | 让训练经历量化误差，并在跨卡发送前缩小 KV 载荷。 | Q 只做临时 QDQ；三种 KV 保存实际数据与 scale 字节。 |
| ②→③④ CP 交换 | 接收端也必须复用生产者的同一份量化结果，不能先传 BF16 再各自量化。 | 原文档顺序、来源层和窗口/前缀路由；等待通信完成才发布和读取。 |
| ③ TP 评分、KL 汇总 | 每卡只持部分头，局部评分不足以决定全局 Top-K 和 KL 分布。 | 先 SUM 再选点/归一化，沿用原浮点归约；量化格式不改变 TP 语义。 |
| ④ 消费端解包 | 现有注意力算子接收浮点 KV。 | 继续使用原 attention 及其 backward，不因低精开关切换计算算法。 |
| 反向对应 CP 交换 | 一行缓存可能被其他卡、多个后续层消费，梯度必须回到真正的生产者。 | 梯度按逻辑浮点形状逆向传输并求和，不对字节或 scale 求导。 |

Full 的 Main KV 和 Indexer K 都从 `latent` 分别生成，各自做 RoPE；Reindex 只生成新 Query 并复用来源 K，Reuse 直接复用已有 Top-K。辅助 KL 不向主注意力前向提供输入，其梯度分工见第 4 章。Indexer/KL、KV 消费和跨卡细节分别放在第 6、7、8 章。

## 3.4 多卡前向总体时序

```mermaid
sequenceDiagram
    participant P as 本 CP 卡的生产端
    participant C as 原 CP 通信组
    participant I as 本卡 Indexer / TP 组
    participant S as 按 Full 来源组织的共享状态
    participant A as 本卡主注意力
    P->>P: 生成 SWA，打包后提交邻窗交换
    P->>C: SWA 字节发送
    P->>P: 补齐压缩边界，生成并打包 Main/Indexer K
    P->>C: 先提交 Indexer K 聚集，再提交 Main 传输
    C-->>I: 等待 Indexer K 完成，解包评分
    I->>I: Q QDQ；TP 汇总评分后选 Top-K
    I->>S: 发布 packed Indexer K 和整数 Top-K
    C-->>S: Main 传输完成，发布 packed Main KV
    C-->>A: SWA 交换完成，取得本卡所需窗口
    S-->>A: Main KV 与 Top-K
    A->>A: 解包 → 原注意力 → 原 TP 输出汇总
    Note over I,A: KL 独立训练 Indexer；teacher 停止梯度
    Note over S,A: Reindex/Reuse 继续读同一 Full 缓存，不重新量化
```

低精只改变缓存表示和通信载荷；集合提交顺序、消费前等待、文档可见性和跨层共享关系沿用原流程。反向把这些消费关系倒过来，见第 4 章与 §8.4。

## 3.5 公共流程与关键接口

| 接口 | 职责 |
| --- | --- |
| [`config.py`](../../hyper_parallel/components/quantization/config.py) | 在既有 `dtype_schemes` 中解析三项具名 CSA2 格式，与 W/A scheme 共用 `enabled` 总开关。 |
| [`parallelism.py`](../../hyper_parallel/trainer/config/parallelism.py) | 沿用现有 YAML replacement 归一化；旧 W/A 规则仍在此绑定 dtype scheme，不要求每个 CSA2 格式都有 YAML 消费者。 |
| [`module_build.py`](../../hyper_parallel/models/module_build.py) | 将同一个 `LowPrecisionConfig` 放入统一构建上下文；具名格式目录允许未被消费，旧式隐式低精配置仍沿用目标校验。 |
| [`replacement.py`](../../hyper_parallel/models/replacement.py) | 消费 `LowPrecisionConfig.supported_parallel_axes`：仅纯 CSA2 direct-format 目录放行 TP/CP；W/A 或混合目录保留原限制。family 另检查 TP 与 fused/balance 的互斥，EP/PP 不在交付范围。 |
| [`compressed_sparse_attention2.py`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) | 既有 Full/Reindex/Reuse、CP 和复算生命周期；在原 attention 分发前接入低精打包与 BF16 读出。 |
| [`tensor/csa2_cache_tensor.py`](../../hyper_parallel/components/quantization/tensor/csa2_cache_tensor.py) + [`quantizers/csa2/csa2_cache.py`](../../hyper_parallel/components/quantization/quantizers/csa2/csa2_cache.py) | 前者定义 packed `uint8` 物理存储 `CSA2CacheTensor`；后者提供整块/选中行解包与 identity STE（`_ReadCSA2Cache` / `_ReadSelectedCSA2Cache` / `_WriteCSA2Cache`）。 |

不新增独立 CSA2 replacement：生产者、共享状态、Top-K 和 CP 生命周期已归属于同一个 attention replacement，拆出另一个会重复维护所有权关系。



# 4. 反向总体设计：让多卡低精前向真正可训练

前向算出 loss 还不够，训练必须把“本次读到的内容对 loss 的影响”传回产生它的参数。CSA2 有三道需要明确的边界：**整数 Top-K 不能求位置梯度，量化字节不能直接求导，跨卡收到的 KV 还属于远端生产者。**本章说明整体梯度去向，各缓存与通信的实现分别在第 6～8 章展开。

## 4.1 与前向四个区域对应的梯度图

主 loss 训练“如何利用选中的内容”；Indexer KL 训练“如何选择位置”。两条支路使用同一份量化后的 Q/K 数值，但不混淆训练目标。

```mermaid
flowchart TD
    LOSS["模型 loss"] --> O["④ 输出投影与原 TP 边界反向"]
    O --> A["④ 原 attention backward<br/>参考 autograd 或 SMLA 梯度算子"]
    A --> MQ["① Main Q、sink 的浮点梯度"]
    A --> R["①② SWA/Main 解包读取 STE"]
    R --> CP["CP 逆向：把浮点行梯度送回来源卡并累加"]
    CP --> W["缓存写入 STE"]
    W --> OWNER["① 本层 KV 投影 / ② Full compressor"]
    LOSS -.->|辅助 loss 缩放| KL["③ Indexer KL 学生梯度"]
    KL --> IQ["本层 Q QDQ STE → Q 投影"]
    KL --> IW["本层选点权重投影"]
    KL --> KR["共享 Indexer K 读取 STE"]
    KR --> KCP["CP 梯度汇回 Full 来源卡"]
    KCP --> KW["写入 STE → Full K 投影"]
    MQ --> TP["沿原 TP 参数/激活规则汇合梯度"]
    OWNER --> TP
    IQ --> TP
    IW --> TP
    KW --> TP
    TP --> UPDATE["优化器更新参数"]
    STOP["不求导：整数 Top-K、掩码、物理字节与 scale<br/>KL teacher 停止梯度；主 attention 的 Main 梯度仍保留"]
    classDef quant fill:#ffe0bd,stroke:#bd5c00,color:#3d2100;
    classDef cp fill:#eadcff,stroke:#7040a0,color:#26133b;
    classDef stop fill:#eeeeee,stroke:#888,color:#333;
    class R,W,IQ,KR,KW quant;
    class CP,KCP cp;
    class STOP stop;
```

多个消费层、多个 CP 卡读到同一 Main/Indexer K 时，各自产生的梯度必须相加后回到同一 Full。TP 的分片梯度遵守原参数布局；不会因为增加低精而多做一次求和或平均。

## 4.2 哪些地方需要自定义反向，为什么

| 边界 | 普通自动求导为什么不够 | 本设计的处理 |
| --- | --- | --- |
| QDQ、缓存写入和读取 | 取整、打包、解包不能提供普通训练所需的连续导数。 | 用恒等 STE：前向保留量化误差，反向把消费端浮点梯度传回量化前张量；字节和 scale 不作为参数。 |
| CP 字节通信 | 直接传递 `uint8` 无法表达“这个收到的行属于哪个浮点生产者”。 | 通信输出保留逻辑梯度边，反向按原路由发送浮点梯度；聚集对应求和后分发，前缀/邻窗分发对应逆向汇回。 |
| 融合主注意力 | 原生融合算子内部不由 PyTorch 逐算子建图。 | 继续调用原有 SMLA backward，先得到 Q/KV/sink 的浮点梯度，再进入缓存 STE 和 CP 反向。 |
| Indexer KL | Top-K 本身不能训练选点器；参考 KL 还要避免保存庞大的逐块求导图。 | 由 KL 单独训练学生 Q/K/权重；参考实现分块预计算三份梯度，融合实现使用原生梯度接口。teacher 停止梯度。 |

没有给 Attention 模块重写一套总 backward。原投影、RoPE、参考 attention 和 TP 布局变换继续使用原求导；新增工作集中在量化读写与字节通信的连接处。

## 4.3 梯度正确性要守住什么

- **值和归属正确：**STE 传逻辑浮点梯度；CP 按原始行号送回来源卡；重复消费做 SUM，不能漏传、重复归约或改为平均。
- **两条训练支路独立：**主 attention 更新 Main Q、SWA/Main KV、sink；KL 更新 Indexer Q/K 和权重，不能穿过整数 Top-K，也不能经 teacher 更新 Main 分支。
- **空行与重计算正确：**零行来源仍按路由参与集合；每次通信的等待句柄只消费一次；重计算不得覆盖首遍发布的共享缓存。

| 详细问题 | 对应设计 |
| --- | --- |
| Indexer Q/K 经过哪些 STE、KL 在哪里停止梯度 | §6.6；teacher 读取优化见 §6.7 |
| Main/SWA 梯度怎样回到压缩器和本层投影 | §7.7；Q、sink 和输入梯度见 §7.8 |
