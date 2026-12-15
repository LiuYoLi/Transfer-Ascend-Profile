

| 详细问题 | 对应设计 |
| --- | --- |
| Indexer Q/K 经过哪些 STE、KL 在哪里停止梯度 | §6.6；teacher 读取优化见 §6.7 |
| Main/SWA 梯度怎样回到压缩器和本层投影 | §7.7；Q、sink 和输入梯度见 §7.8 |
| CP 为什么必须逆向传输、TP 为什么先汇总再选点 | §8.3～§8.4 |

---

# 5. 配置与调度详细设计

## 5.1 配置字段

| 字段 | 可选项 / 默认 | 控制内容 |
| --- | --- | --- |
| `training.low_precision.enabled` | `true` / `false`，默认 `false` | 总开关；为 `false` 时三项 CSA2 格式不注入 |
| `dtype_schemes.indexer_qk.act_format` | 仅 `mxfp4`；整个子项可省略 | Indexer Q 做 OCP MXFP4 QDQ，Full K 保存 packed。 |
| `dtype_schemes.main_kv.act_format` | 仅 `fp4_e2m1`；整个子项可省略 | Main KV 数据格式。 |
| `dtype_schemes.main_kv.scale_format` | `e4m3` 或 `e8m7`；配置 Main KV 时必填、无隐式默认 | 每 16 通道一个 scale；`e8m7` 映射为 `torch.bfloat16`（1 符号位、8 指数位、7 尾数位）。 |
| `dtype_schemes.main_kv.group` | 仅 `16`，默认 `16` | 主 KV 通道分组。 |
| `dtype_schemes.swa_kv.act_format` | 仅 `fp8_e4m3`；整个子项可省略 | 本层 SWA KV 的 FP8 数据格式。 |
| `dtype_schemes.swa_kv.scale_format` | `e8m0` 或 `e8m7`，默认 `e8m0` | 每 32 通道一个 scale；`e8m7` 映射为 `torch.bfloat16`。 |
| `dtype_schemes.swa_kv.group` | 仅 `32`，默认 `32` | SWA KV 通道分组。 |
| `dtype_schemes` 中其他名字 / `default_dtype_scheme` | 保留既有 W/A 语义 | 供 Experts/Dense replacement 使用（`when: low_precision` + `low_precision_dtype_scheme`）；CSA2 attention replacement 不消费 W/A scheme。三个 CSA2 缓存格式仍由 attention 直接识别。 |

`indexer_qk.act_format: mxfp4` 已指定 **E2M1 数据 + E8M0 scale + block32 + OCP 量化规则**：[`CSA2IndexerQKFormat`](../../hyper_parallel/components/quantization/config.py) 只有 `act_format`，[`quantizers/csa2/indexer_qk.py`](../../hyper_parallel/components/quantization/quantizers/csa2/indexer_qk.py) 在 Q QDQ 和 K 打包时固定 `block_size=32, scale_alg=OCP`，解包时读取同一 E8M0 scale。这里不另写 `scale_format` 或 `group`，因为当前没有第二种合法取值；省略字段不等于不保存 scale。若将来支持不同 scale，必须先定义新格式名称、物理布局、评分数值和对应算子，再决定是否扩展配置，不能只给 `mxfp4` 加一个与其定义冲突的字段。

Main KV 的 E2M1 数据配 group16，scale 有 `e4m3`/`e8m7` 两条实际量化与解码路径，所以 `scale_format` 必填；SWA 的 E4M3 数据配 group32，scale 有 `e8m0`/`e8m7` 两条路径，默认 `e8m0`。Main KV group16 来自论文；SWA group32 是当前实现的分组。两处 `group` 在 YAML 中显式可写但目前只能取固定值；`scale_format: bf16` 不是合法值，BF16 scale 必须写作 `e8m7`。这只改变 scale 的表示和相应量化/解码算法，不把 FP4/FP8 数据改成 BF16，也不意味着与部署 packed 字节逐项一致。不增加 `backend` 或 `training_mode` 字段。`weight_format` 对三条缓存/索引激活路径不适用。

## 5.2 替换时序

```mermaid
sequenceDiagram
    autonumber
    participant Resolver as 配置解析器
    participant Low as LowPrecisionConfig
    participant Normalizer as normalize_distributed_setup_overrides
    participant Entry as PlanOverride
    participant Spec as ModuleReplacementSpec
    participant Plan as ModuleReplacementPlan
    participant Module as CompressedSparseAttention2 Family
    participant Ctor as 变体构造器
    participant QDQ as QuantizeCompressedSparseAttention2Module
    participant Indexer as CSA2 Indexer

    Resolver->>Low: 解析 CSA2 三个保留名与普通 W/A dtype_schemes
    Low->>Low: 将保留名转为 CSA2 格式对象，其余名称转为 W/A scheme
    Resolver->>Normalizer: 传入 training + plan_overrides
    Normalizer->>Entry: 归一化已有 module replacement
    Entry-->>Normalizer: attention target 与匹配规则
    Normalizer->>Spec: 生成模块替换规格
    Spec->>Plan: 与模型默认规则合并，按目标层编译
    Plan->>Module: 命中目标并传入构建上下文（context["low_precision"]）
    Module->>Module: _validate 校验并行形态：TP>1 且 fused / load_balance≠none 时拒绝
    Module->>Ctor: _build_local / _build_cp 传 _active_low_precision_config(context)
    Ctor->>QDQ: 构造 QuantizeCompressedSparseAttention2Module(low_precision=...)
    QDQ->>QDQ: 构造器注册 MainKVQATStrategy / SWAKVQATStrategy / IndexerQATPolicy
    QDQ->>Indexer: set_qk_policy 绑定 Indexer QK 策略
    Indexer-->>QDQ: 记录 _qk_policy
    QDQ-->>Module: 返回已绑定策略的变体（local 且 TP=1 时为 QDQ 层本体）
    Module-->>Plan: 返回 CSA2 attention replacement
```

这条通路只在配置归一化、计划编译和模块构建时读取 YAML；训练 forward 只调用已经绑定策略的模块，不查 YAML 或格式字符串。`parallelism.py` 将启用的 `LowPrecisionConfig` 放入 replacement 构建上下文；`module_build.py` 把上下文传给命中的 replacement。CSA2 family 的 `_active_low_precision_config` 只在该策略是已启用的 `LowPrecisionConfig` 时返回；四个并行变体（`_build_local` 的 reference/fused、`_build_cp` 的 cp_reference/cp_fused）各自把该配置作为 `low_precision=` 传进对应构造器。QDQ 层在构造器内注册缓存策略与 Indexer QK 策略（`set_qk_policy`）——没有 binder/mixin/函数包装层，绑定结果随继承自动覆盖 base 的 identity 钩子（`_apply_swa_kv_qat`/`_apply_main_kv_qat`），local/TP/CP 变体共用同一套策略判定点。`low_precision_formats` 是 CSA2 replacement 声明可消费的三个直接格式名（`indexer_qk`/`main_kv`/`swa_kv`），不是 YAML 字段，也不包含普通 W/A scheme。

## 5.3 配置与调度类图

```mermaid
classDiagram
    class TrainingConfig {
        +LowPrecisionConfig low_precision
    }
    class LowPrecisionConfig {
        +enabled
        +dtype_schemes
        +default_dtype_scheme
        +main_kv / swa_kv / indexer_qk
        +active_direct_formats()
        +resolve_dtype_scheme(name)
    }
    class LowPrecisionDtypeScheme {
        +weight_format
        +act_format
        +block_size
        +is_fake_quantize
    }
    class CSA2IndexerQKFormat {
        +act_format = mxfp4
    }
    class CSA2MainKVFormat {
        +act_format = fp4_e2m1
        +scale_format = e4m3 or e8m7
        +group = 16
    }
    class CSA2SWAKVFormat {
        +act_format = fp8_e4m3
        +scale_format = e8m0 or e8m7
        +group = 32
    }
    class PlanOverride {
        +match
        +replace
    }
    class ModuleReplacementSpec
    class ModuleReplacementPlan
    class CompressedSparseAttention2 {
        +low_precision_formats
    }
    class CompressedSparseAttention2Module {
        +_apply_swa_kv_qat(value)  identity
        +_apply_main_kv_qat(value)  identity
    }
    class QuantizeCompressedSparseAttention2Module {
        +_main_kv_qat_strategy
        +_swa_kv_qat_strategy
        +indexer._qk_policy
    }
    class _TPCompressedSparseAttention2
    class CPCompressedSparseAttention2
    class MainKVQATStrategy {
        +quantize(compressed_kv)
    }
    class SWAKVQATStrategy {
        +quantize(kv)
    }
    class IndexerQATPolicy {
        +quantize_query(query)
        +pack_owned_key(key)
    }
    class CSA2CacheQuantizer {
        +quantize(value)
        +dequantize(cache) static
        +dequantize_selected(cache, indices) static
    }

    TrainingConfig *-- LowPrecisionConfig : 持有
    LowPrecisionConfig *-- CSA2IndexerQKFormat : 可选
    LowPrecisionConfig *-- CSA2MainKVFormat : 可选
    LowPrecisionConfig *-- CSA2SWAKVFormat : 可选
    LowPrecisionConfig *-- LowPrecisionDtypeScheme : 命名 W/A 方案
    PlanOverride ..> ModuleReplacementSpec : 编译 replacement 规则
    ModuleReplacementSpec ..> ModuleReplacementPlan : 加入计划
    LowPrecisionConfig ..> CompressedSparseAttention2 : 构建上下文
    CompressedSparseAttention2 ..> CompressedSparseAttention2Module : 构造 local/TP/CP 变体（构造器注入 low_precision）
    CompressedSparseAttention2Module <|-- QuantizeCompressedSparseAttention2Module : 继承（QDQ 层覆盖两钩子）
    QuantizeCompressedSparseAttention2Module <|-- _TPCompressedSparseAttention2 : 继承
    QuantizeCompressedSparseAttention2Module <|-- CPCompressedSparseAttention2 : 继承
    QuantizeCompressedSparseAttention2Module *-- MainKVQATStrategy : 构造器注册
    QuantizeCompressedSparseAttention2Module *-- SWAKVQATStrategy : 构造器注册
    QuantizeCompressedSparseAttention2Module *-- IndexerQATPolicy : indexer._qk_policy
    MainKVQATStrategy ..> CSA2CacheQuantizer : 绑定 main_kv 格式
    SWAKVQATStrategy ..> CSA2CacheQuantizer : 绑定 swa_kv 格式
    IndexerQATPolicy ..> CSA2CacheQuantizer : 绑定 indexer_k 格式
```

`dtype_schemes` 同时容纳 W/A scheme 与三个 CSA2 保留名；解析后各由对应 replacement 消费，不引入 backend 选择。三个低精格式只决定 Indexer Q/K 与 KV 缓存，不触碰 CSA2 内部投影的 W/A。缓存策略状态由 QDQ 层在构造器内注册（`_main_kv_qat_strategy`/`_swa_kv_qat_strategy`/`indexer._qk_policy`），所有 local/TP/CP 变体经继承自动获得 SWA 产出行与 Main KV 发布行两个钩子判定点（base 的 identity passthrough 被 QDQ 层覆盖）；构造器注入不改变模块类型，`_parallel_spec` 的 isinstance 判定不受影响。

## 5.4 当前 dispatch / 支持矩阵

| 配置项 | Full | Reindex | Reuse | 可选格式与固定分组 |
| --- | --- | --- | --- | --- |
| `indexer_qk` | 本层 Q QDQ；K 打包一次、解包评分并共享 packed | 本层 Q QDQ；读取 Full packed K | 无 Indexer | OCP E2M1/E8M0 block32；NPU 原生量化。 |
| `main_kv` | 产生并打包一次 | 读取 Full packed KV | 读取 Full packed KV | E2M1 数据 + E4M3 或 E8M7 scale，group16；解码后按 Top-K 掩码计算。 |
| `swa_kv` | 本层打包、计算时解码 | 本层打包、计算时解码 | 本层打包、计算时解码 | E4M3 数据 + E8M0 或 E8M7 scale，group32；窗口掩码控制可见性。 |
| 子项缺失 | 对应边界 identity | 对应边界 identity | 对应边界 identity | 其他项独立生效。 |

`enabled: true` 但没有任一 CSA2 保留名，不会隐式使能 CSA2；若同时未配置 W/A scheme，则既有未具名 W/A 路径仍按 `format`/`scaling` 回退。三项格式仍在 YAML 中显式声明。

## 5.5 互斥与共存

三个缓存格式可分别开启，也可同时开启；W/A `dtype_schemes` 默认仍供其他 replacement 消费。CSA2 的低精范围就是三条缓存/索引激活路径（Indexer Q/K、Main KV、SWA KV），内部投影（`q_a_proj`/`q_b_proj`/`kv_proj`/`compressor.wkv`/`compressor.wgate`/`o_b_proj` 等 Linear）一律保持原精度计算——`linear_dtype_scheme`/`linear_allowlist` 轴已随实现移除，不参与任何 dispatch。`use_fused_ops` 是已有 LI/SMLA/KL 路径选择，不是量化 backend，不改变低精格式、写入时机和 STE。

### 5.5.1 三条路径的边界与论文依据

DeepSeek-V4 论文 §5.2.1 报告的是 MoE expert 权重和 CSA Indexer 的 QK 激活使用 MXFP4 QAT；V4.1-Flash 论文 §2.4.4 又扩展到 Main KV FP4 缓存，并保留 SWA KV FP8。本实现把这三条路径固化为三个具名格式：

| 路径 | 格式 | 论文依据 |
| --- | --- | --- |
| Indexer Q/K | OCP MXFP4（E2M1 数据 + E8M0 scale，block32） | V4 §5.2.1 Indexer QK 激活 |
| Main KV | FP4 E2M1 数据 + E4M3/E8M7 scale，group16 | V4.1-Flash §2.4.4 Main KV FP4 缓存 |
| SWA KV | FP8 E4M3 数据 + E8M0/E8M7 scale，group32 | V4.1-Flash 保留的 SWA KV FP8 |

两篇论文没有把 CSA2 的普通 Q/KV/输出/压缩器 Linear 投影列为这组 CSA2 低精方案的一部分，实现也不提供投影层 W/A 量化入口。因此，三个具名格式之外的任何 `dtype_schemes` 名字都不被 CSA2 attention replacement 消费（`low_precision_formats` 只含 `indexer_qk`/`main_kv`/`swa_kv`）。

### 5.5.2 与 use_fused_ops、并行形态的互斥

- **`use_fused_ops` 与低精正交**：`true`/`false` 两行的低精缓存格式、写入时机和 STE 相同，只改变 Indexer/KL/主 attention 的实现与反向，见 §5.6。
- **TP 与 fused / Indexer balance 互斥**：`_validate` 在 `member.axis_sizes["tp"] > 1` 且启用了 `use_fused_ops` 或 `indexer_load_balance != "none"` 时直接 `NotImplementedError`——不是降级，是构建期显式拒绝。TP 的 Indexer 评分与 KL 贡献求和（`_reduce_scores` = `all_reduce` `"sum"`）独立于低精字节传输，二者互不影响。
- **并行能力由格式目录声明**：非空且只含 CSA2 direct formats 的 `LowPrecisionConfig` 支持 `tp`/`cp`，包括 TP+CP；legacy W/A、混合 W/A+CSA2 目录仍保留原并行限制，CSA2 的 EP/PP 也不放行。W/A 与缓存格式可共存的配置能力不等于混合目录已经通过多卡支持。
- **三条路径内部无互斥**：`main_kv` 与 `swa_kv` 同时启用时各按自己的 codec 打包；`indexer_qk` 的 Indexer K 用固定 `indexer_k` 缓存格式独立打包（OCP MXFP4 block32），与 Main KV 的 FP4 字节是两套物理布局，可同时启用。Indexer QK 策略在 `self.is_index_source` 的 Full/Reindex 层绑定；Reindex 只量化本层 Q 并读取来源 K，Reuse 不运行 Indexer。

### 5.5.3 为什么是构造器注入（关键约束）

**一句话：plan 机制不允许"嵌套 target"——不能在同一 plan 里同时选中一个模块和它的后代。** 这一条就把"CSA2 与它的内部件各自独立配置"在机制上全部堵死。因果链：

1. **CSA2 只有一个入口：整节点替换。** CSA2 规则本身替换 `model.layers.*.self_attn` 整节点（源 = 完整 attention，含全部投影）——一次 plan 就把整个 attention 节点交给 CSA2 包装器接管。
2. **任何针对其内部的规则都是"嵌套 target"**，与 YAML 是嵌套还是并列无关：`_validate_non_nested_targets`（[replacement.py](../../hyper_parallel/models/replacement.py)）检查的是解析后源模块的**树关系**。凡是"`self_attn` → CSA2"与"`self_attn.<内部件>` → 独立目标"同时出现的 plan，后者源是前者源的**后代**，编译期直接 ValueError。所以"像独立 Linear 那样逐个写 `match` + `_target_`"对 CSA2 内部**在机制上不成立**。
3. **没有"先换内部、再包 CSA2"的分步路。** [module_build.py](../../hyper_parallel/models/module_build.py) 对一次构建只编译并应用**一个** plan，快照一次、整体应用一次；守卫又在编译期一次性拒绝模块+后代的组合。当前构建流程不提供分两阶段替换。

**因此 CSA2 的全部内部低精关切只能经 CSA2 规则自身的构造参数注入**：策略类（`MainKVQATStrategy`/`SWAKVQATStrategy`/`IndexerQATPolicy`）是策略对象，**不是模块、不在模块树里**——target 机制只能替换模块，无法替换策略。family 的 `_active_low_precision_config(context)` 把启用的 `LowPrecisionConfig` 作为 `low_precision=` 传入变体构造器，QDQ 层在构造器内注册缓存策略槽并绑定 Indexer QK 策略（`set_qk_policy`）。这就是实现只能长成现在这个形状的原因——不是选型偏窄，而是框架不变量决定了"这一个人口"就是合法通道的全部。

### 5.5.4 三个 QDQ 点与共享字节关系

三个输出侧 QDQ 点全部发生在投影/压缩**输出**之后的量化缓存边界——不存在输入侧 Linear W/A 轴，也就没有"同一张量双重 QDQ"问题。量化结果包成 `CSA2CacheTensor`（对外形状/dtype 仍是原浮点、物理存储只有 `.packed` 字节），CP 传输直接搬字节，消费端解码还原浮点。

| QDQ 点 | 位置 | 代码 |
| --- | --- | --- |
| Indexer Q | 评分 Query 在 RoPE 后 | [`IndexerQATPolicy.quantize_query`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/quantize_compressed_sparse_attention2.py) 调用 [`indexer_qk.py`](../../hyper_parallel/components/quantization/quantizers/csa2/indexer_qk.py) 的 `_MXFP4QDQFunction`（恒等 STE） |
| Indexer K | 拥有 Key 的层打包一次 | `IndexerQATPolicy.pack_owned_key` → `CSA2CacheQuantizer("indexer_k").quantize`（`_WriteCSA2Cache`）；Full 评分解码值、Reindex 读同一份字节 |
| Main KV | 压缩 KV 发布前 | [`_publish_compressed_kv`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 末行 `self._apply_main_kv_qat(compressed)` → `MainKVQATStrategy.quantize`（`_WriteCSA2Cache`） |
| SWA KV | 原始 KV 产出行、RoPE 之后 | [`_project_raw_kv`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 末行 `self._apply_swa_kv_qat(...)` → `SWAKVQATStrategy.quantize`（`_WriteCSA2Cache`） |

共享字节关系：Indexer K 与 Main KV 是两套独立字节布局（`indexer_qk` codec 与 `main_kv` codec）；CP 下共享 Main KV 以打包字节过线。参考 KL teacher 按 §6.7 在有界整库解码与 `dequantize_selected` 之间选择，融合 KL 整库 `dequantize`；两者均不产生 teacher 梯度，见 [`indexer_kl_loss.py`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/indexer_kl_loss.py)。student（Indexer 的 `index_key`）始终消费同一次量化后的浮点 K。

## 5.6 `use_fused_ops` 与低精的关系

| 取值 | Indexer / KL | 主注意力及其反向 | 低精如何进入 |
| --- | --- | --- | --- |
| `true` | 无候选池用 LI V2；候选池 Full/Reindex 仍报不支持；KL 保持融合。 | 原 SMLA 的 BSND/TND 前反向；不支持的调用继续报错。 | Indexer K 在评分前、Main/SWA 在 SMLA 前恢复 BF16。 |
| `false` | 原参考 Indexer / 参考 KL。 | 原 `reference_sparse_attention` 与 PyTorch 自动求导。 | Indexer K 在评分前、Main/SWA 在 `_build_sparse_indices` 前恢复 BF16。 |

两行的低精缓存格式、写入时机和 STE 相同；候选池 Full/Reindex 仍受仓库基线的支持范围限制。任何一行都不因 packed KV 自动进入 FA v2、选中行 attention 或新的掩码预算。融合路径仍要求可用设备、shape 和空前缀契约。两种路径都临时恢复 BF16 KV，因此缓存压缩率不能直接当作峰值显存压缩率。

**前反向生效点：**本章的 YAML 解析、replacement 匹配和策略绑定都在模块构建时完成，不进入训练计算图，也没有“配置的反向”。运行时只有已绑定的策略才在第 6、7 章所述位置插入 QDQ 或缓存打包/读取节点；`use_fused_ops` 仍只决定原有 Indexer、KL 和主 attention 的实现及反向。

---

# 6. Indexer Q/K MXFP4 详细设计

## 6.1 Indexer Q/K 时序图

本图放大总体图的① `Indexer Q`、② `Indexer K` 和③ `Top-K`；Full 生产并发布 K，Reindex 读取同一份 K，Reuse 直接沿用已选位置。§6.6.2 的反向图使用与 §2.1.1 相同的黄色 QDQ、橙色 packed K，便于沿相同节点反向阅读。

```mermaid
sequenceDiagram
    autonumber
    participant Full as Full Indexer
    participant Reindex as Reindex Indexer
    participant Ops as torch_npu MX 算子
    participant CP as CP 通信组
    participant TP as TP 评分汇总
    participant State as 共享状态
    participant Select as Top-K

    Full->>Ops: Q 做 OCP MXFP4 QDQ；K 只打包一次
    Ops-->>Full: Q_hat BF16、K packed E2M1/E8M0
    Full->>CP: 发送本卡 packed K
    CP-->>Full: 等待聚集完成，按原顺序解包 K_hat
    Full->>TP: Q_hat + K_hat 的各头评分
    TP->>Select: 汇总评分后选 Top-K
    Full->>State: 发布同一份 packed K
    Reindex->>State: 读取同一份 packed K 并解包
    Reindex->>Ops: 本层 Q 量化后解包
    Reindex->>TP: 新 Q_hat + 共享 K_hat 评分
    TP->>Select: 汇总评分后重新选 Top-K
```

Indexer K 的物理共享与数值共享由 Full 负责；Reindex 不重新量化 K。K 从压缩后的未旋转 `latent.detach()` 投影、归一化并施加 RoPE，Main KV 则由 `latent` 直接施加 RoPE；两者不是先后投影关系。训练且启用辅助 loss 时，Full/Reindex 的 Top-K 参与 KL，再经主 Q 注入辅助梯度。参考评分内部使用 FP32；融合路径在 TP=1 时由 LI V2 消费解包后的 BF16 Q/K。两者都未接入 FP4 评分计算。

## 6.2 Indexer Q/K 类图

```mermaid
classDiagram
    class CSA2Indexer {
        +set_qk_policy(policy)
        +_project_index_query(...)
        +_project_worker_index_query(...)
        +_project_index_key(...)
        +prepare_key(...)
    }
    class IndexerQATPolicy {
        +quantize_query(query)
        +pack_owned_key(key)
    }
    class CSA2CacheQuantizer {
        +quantize(value)
        +dequantize(cache) static
    }
    CSA2Indexer *-- IndexerQATPolicy : _qk_policy 持有
    IndexerQATPolicy ..> CSA2CacheQuantizer : 绑定 indexer_k 格式
```

只存在一个 OCP MXFP4 策略，所以具体类 `IndexerQATPolicy` 即策略本身；config 与 Indexer 之间没有协议/工厂抽象。策略不注册 Parameter；物理缓存进入已有共享状态。

`IndexerQATPolicy` 与 Main/SWA 策略统一定义在 `quantize_compressed_sparse_attention2.py`，由量化层构造器注入。`indexer.py` 仅在 `TYPE_CHECKING` 下导入策略类型，并保留延迟类型注解；运行时不反向导入量化层，避免 `quantize → attention → indexer → quantize` 的循环依赖。

## 6.3 模块与文件职责

| 文件 | 职责 |
| --- | --- |
| [`quantize_compressed_sparse_attention2.py`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/quantize_compressed_sparse_attention2.py) | 定义并注入 `IndexerQATPolicy`；绑定固定格式的缓存 quantizer，Q 做 QDQ，Full K 打包一次并解码同一份缓存。 |
| [`indexer.py`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/indexer.py) | 执行 Indexer 投影与选择，在 Q/Full K 边界调用注入的策略；Reindex 读取共享 K。 |
| [`quantizers/csa2/indexer_qk.py`](../../hyper_parallel/components/quantization/quantizers/csa2/indexer_qk.py) | 直接调用 `torch_npu` 的 OCP MXFP4 量化/反量化；实现 Q 的 `_MXFP4QDQFunction` 与 K 的 E2M1/E8M0 block32 行编解码。 |
| [`quantizers/csa2/npu_utils.py`](../../hyper_parallel/components/quantization/quantizers/csa2/npu_utils.py) | 按需导入 `torch_npu`、反量化 dtype 协议码与局部缓存分配作用域；不再经过独立 ops 包装层。 |

现有 `npu_w4a8.py` 面向专家 GMM 的权重与矩阵乘布局，不提供 Indexer 的动态 Q/K 缓存契约；复用其量化类型定义会错误耦合两条路径。

## 6.4 NPU 能力与数值约束

生产输入为 NPU 张量，最后一维必须是 32 的正倍数；每个 Query head/Key row 独立分组，不能跨头或跨 token 填块。codec 直接调用 `npu_dynamic_mx_quant(dst_type=float4_e2m1fn_x2, block_size=32, round_mode="rint", scale_alg=OCP)` 与 `npu_anti_mx_quant`，按输入浮点 dtype 选择解码协议码。形状、dtype 与空分片契约仍在原边界校验。

`_get_torch_npu()` 只负责缓存式按需导入，避免通用模块导入时强制加载可选 NPU 依赖。新增低精 codec 不设置 CPU/NPU 分流、`require_npu`、`hasattr` 能力探测或 `CSACacheCapabilityError`；原生导入或算子错误直接传播。CPU UT 显式注入 codec/双 Fill 状态替身，只验证契约，不是生产计算路径；上游既有融合算子输入校验不属于这些新增分支。

## 6.5 CANN 算子选择与备选

| 选择 | 能力与限制 | 当前决策 |
| --- | --- | --- |
| `torch_npu.npu_dynamic_mx_quant` + `npu_anti_mx_quant` | 已安装、OCP block32、输出 E2M1 packed + E8M0 scale。 | 用于 Q QDQ、K packed 写入与读取；无需新依赖。 |
| `aclnnQuantLightningIndexerV2` | CANN 有 MXFP4 推理 Top-K，但当前 `torch_npu` 无 Python V2 绑定，且不覆盖候选池及训练 KL。 | 保留为后续低精评分备选，不声称已接通。[接口](https://github.com/hicann/ops-transformer/blob/master/attention/quant_lightning_indexer_v2/docs/aclnnQuantLightningIndexerV2.md)。 |
| `torch_npu.npu_quant_matmul` | 可做部分 MXFP4 乘法，但还需 ReLU、加权、因果/候选可见性与 KL，且有形状限制。 | 不以单个 GEMM 取代完整 Indexer。 |

`aclnnIndexerQuantCache` 是推理页式缓存的原位写入算子，不符合当前可微训练状态的布局；不引入 `cann-recipes` 或额外 CANN 扩展。

## 6.6 Indexer Q/K 前向与反向实现

### 6.6.1 前向：同一份 K 供本层评分和后续重选

| 层型 | 具体调用与数据流 | 留下的状态 |
| --- | --- | --- |
| Full | K 从 `latent.detach()` 经 `wk → k_norm → RoPE` 生成；Q 从 `query_residual.detach()` 经 `q_b_proj → RoPE` 生成并做 QDQ。CP 的 `prepare_key` 在聚集前用 `CSA2CacheQuantizer("indexer_k")` **只打包 K 一次**，等待完成再解码。没有 CP 交换的分支由同格式的 `pack_owned_key` 完成打包与读出。 | `Q_hat/K_hat` 供评分和 KL；`index_key_cache` 的 packed 字节进入共享状态，Top-K 整数索引另行发布。 |
| Reindex | 从共享状态 `require_index_key` 读取 Full 的 packed K 并解码；只对本层新 Q 做 QDQ，再用 `Q_hat` 和共享 `K_hat` 重选。 | 发布本层新 Top-K；不再次打包或覆盖 Full 的 K。 |
| Reuse | 不调用 Indexer，也不生成新的 Q/K。 | 直接读取最近一次 Top-K。 |

`_run_selection` 使用 Q/K 评分、应用因果与候选约束，最后只返回位置。QDQ 改变评分数值，可能改变 Top-K；它不会让整数 Top-K 变成可导值。未配置 `indexer_qk` 时，Q/K 保持原浮点张量。更多选点业务流程见 §2.1，通用的“选位置不可导”原因见第 4 章。

### 6.6.2 反向：由 KL 训练学生，不穿过 Top-K

这是 §4.1 图中③向①②回传的放大图。训练且 `loss_coeff > 0` 时，第⑥步的 KL 返回学生 Q、K 和 `merge_weight` 梯度；参考 KL 在前向分块预计算梯度，融合 KL 使用原生梯度接口，具体原因见 §4.2。

```mermaid
graph LR
    subgraph I3 ["③ Indexer KL：学生梯度"]
        KL["KL backward<br/>参考或融合实现"]
    end
    subgraph I1 ["① 本层 Indexer Q 与权重"]
        QDQ["QDQ STE<br/>_MXFP4QDQFunction.backward"] --> QPROJ["q_b_proj"]
        WPROJ["weights_proj"]
    end
    subgraph I2 ["② Full 共享 Indexer K"]
        READ["缓存读取 STE<br/>_ReadCSA2Cache.backward"] --> KCP["CP 求和分发回来源行"]
        KCP --> WRITE["缓存写入 STE<br/>_WriteCSA2Cache.backward"]
        WRITE --> KPROJ["wk / k_norm"]
    end
    KL --> QDQ
    KL --> READ
    KL --> WPROJ
    classDef normal fill:#eaf2ff,stroke:#4276c2,color:#172b4d
    classDef qdq fill:#fff4b8,stroke:#a88600,stroke-width:2px,color:#302700
    classDef packed fill:#ffe0bd,stroke:#bd5c00,stroke-width:2px,color:#3d2100
    class KL,QPROJ,WPROJ,KPROJ normal
    class QDQ qdq
    class READ,WRITE packed
```

图中黄色、橙色节点仅在配置 `indexer_qk` 时存在；未配置时，浮点 Q/K 梯度直接回投影。Full 的 K 在来源卡打包一次，Reindex 的读取梯度经 CP 求和分发回这个 Full；TP 的学生梯度基于汇总后的评分分布，仍回到本分片的头参数。

| KL 梯度 | 经过的低精边界 | 更新的参数与停止处 |
| --- | --- | --- |
| Indexer Q | [`_MXFP4QDQFunction.backward`](../../hyper_parallel/components/quantization/quantizers/csa2/indexer_qk.py) 恒等 STE。 | 本层 `q_b_proj`；`query_residual.detach()` 阻止这条 KL 支路继续回到 Main Q 投影。 |
| Indexer K | Full 本层的 `CSA2CacheQuantizer.dequantize()` 或 Reindex 的 `require_index_key()` 读边 → [`_ReadCSA2Cache.backward`、`_WriteCSA2Cache.backward`](../../hyper_parallel/components/quantization/quantizers/csa2/csa2_cache.py)。 | 经 CP 梯度归约回来源 Full 的 `wk/k_norm`；`latent.detach()` 阻止 KL 通过 Indexer K 更新 compressor。多次读取的梯度汇于同一 Full 来源。 |
| `merge_weight` | 无 CSA2 低精节点。 | 本层 `weights_proj`；`hidden_states.detach()` 阻止这条 KL 支路继续回到主干。 |

没有 KL 时，Indexer Q/K 不从第⑦步主 attention 的整数 Top-K 获得梯度；主 attention 的 Main Q/KV 仍由自己的支路训练。缓存读取与 QDQ 的 STE 只解决量化边界，不能替代 KL 对选点器的监督。

## 6.7 KL teacher 的读取优化

Indexer KL 用 Main Q/Main KV 的打分分布指导学生，但不更新这些 teacher 值。参考实现按 Query 块计算 KL；若每块都重复解码相同的 packed Main，低精反而会增加解码和无效行清零的开销。

```mermaid
flowchart LR
    M["CP 通信完成后的 packed Main"] --> B{"本次 teacher bank 满足预算？"}
    B -->|是| D["按原 BF16/FP16 dtype 解码一次<br/>转 FP32，前后各补一行零"]
    D --> C["各 Query 块按 Top-K 读取<br/>无效位置指向零行"]
    B -->|否| S["各块只解码选中行"]
    C --> T["停止梯度的 teacher 分布"]
    S --> T
    T --> KL["训练学生 Q/K/权重"]
```

这项优化只用于逻辑 dtype 为 BF16/FP16、形状为 `[B,K,D]` 的非空 packed Main。含两个零行的 FP32 bank 同时满足：

- `B × (K+2) × D × 4 ≤ 128 MiB`；
- 严格小于一块原低精选中行临时量 `B × min(Q, chunk_size) × TopK × D × element_size`。

先按原 dtype 解码，再转 FP32，保留 codec 的舍入结果。索引 `clamp(-1,K)+1` 将负值/正越界指向首尾零行，合法和重复索引保持原义。预算不满足、逻辑 FP32 或空 bank 时走原选行读取；原浮点 teacher 路径不变。

**128 MiB 只约束保留的 teacher bank**，不含解码、转换、补零瞬间的临时量和评分工作区。bank 只在本次 KL 前向内复用，不跨层或跨步保存，CP 前缀和行偏移仍由原调用方对齐。融合 KL 则按其原接口消费整份浮点 teacher，不套用此优化。

融合路径在本层 CP 通信完成后，将 Main KV 解码一次，供 KL teacher 与主 attention 共用：teacher 读取 `detach()` 视图，主 attention 保留读取 STE。这样消除同一层的重复解码；共享状态仍保存 packed Main，不跨层额外保存 BF16 bank。

## 6.8 候选池和融合路径的边界

候选池先由 Full 发布候选块，再由 Reindex 在候选范围重选；低精只改变 Q/K 评分输入，不改变候选和文档因果规则。当前候选池 packed 输入仍沿用原压缩对齐限制，历史独立修复不等于当前实现已经放开。

融合 LI V2 不提供候选块生成/重选接口，因此当前 `use_fused_ops=true` 要求关闭候选池，且 TP=1。测试通过 YAML 明确选择支持的路径；不会在低精开启时悄悄替换选点算法。

---

# 7. 主注意力与 Main/SWA KV 详细设计

## 7.1 Main KV 与 SWA KV 时序图

本图放大总体图的①本层 SWA、② Full 共享 Main 和④主注意力；③ Indexer 的选点过程见 §6.1。这里画的是前向读写，④向①②的反向见 §7.7，Main Q、sink 与输出投影见 §7.8。

```mermaid
sequenceDiagram
    autonumber
    participant Full as Full
    participant Reindex as Reindex
    participant Reuse as Reuse
    participant Main as MainKVQATStrategy
    participant SWA as SWAKVQATStrategy
    participant CP as CP 通信组
    participant State as 共享状态
    participant Attention as 主注意力

    Full->>Main: ② 压缩后 Main KV 经 RoPE [B,C,512]
    Main->>CP: 本卡 packed Main [B,C_owner,288/320]
    CP-->>State: 等待原前缀分发/聚集完成，发布 packed Main
    Full->>SWA: ① 本层 RoPE 后 SWA KV
    SWA->>CP: 本层 packed E4M3 数据及 scale
    CP-->>Attention: 等待邻窗字节交换完成
    State-->>Attention: 当前 Top-K 与 packed Main KV 库
    Attention->>Attention: ④ Main/SWA packed 库恢复 BF16
    Attention->>Attention: ④ true 用原 SMLA；false 用原参考 attention
    Reindex->>State: 复用 Full 的 packed Main KV/Indexer K
    Reindex->>Reindex: 本层 Q 与共享 Indexer K 重新计算 Top-K
    Reindex->>SWA: 本层 SWA KV 单独打包/读取
    Reuse->>State: 复用 packed Main KV 和最近 Top-K
    Reuse->>SWA: 本层 SWA KV 单独打包/读取
    SWA->>CP: 后续层各自的 packed SWA
    CP-->>Attention: 当前层窗口字节
    State-->>Attention: packed Main KV 库与本层选用的 Top-K
```

三个缓存都在产生侧打包，沿原 CP 路由传字节；跨层复用同一次量化结果。反向先将浮点梯度按来源卡汇回，再经过写入 STE，见第 8 章。

## 7.2 Main KV / SWA KV 类图

```mermaid
classDiagram
    class QuantizeCompressedSparseAttention2Module {
        +_apply_swa_kv_qat(kv)  覆盖 base identity 钩子
        +_apply_main_kv_qat(compressed)  覆盖 base identity 钩子
    }
    class MainKVQATStrategy {
        +quantize(compressed_kv)
    }
    class SWAKVQATStrategy {
        +quantize(kv)
    }
    class CSA2CacheQuantizer {
        +quantize(value)
        +dequantize(cache) static
        +dequantize_selected(cache, indices) static
    }
    QuantizeCompressedSparseAttention2Module *-- MainKVQATStrategy : 构造器注册
    QuantizeCompressedSparseAttention2Module *-- SWAKVQATStrategy : 构造器注册
    MainKVQATStrategy ..> CSA2CacheQuantizer : 绑定 main_kv 格式
    SWAKVQATStrategy ..> CSA2CacheQuantizer : 绑定 swa_kv 格式
```

Main/SWA 的生产策略只保留 `quantize()`（走 `_WriteCSA2Cache` 打包边界）；实际编解码由 `quantizers/csa2/main_kv.py` 与 `quantizers/csa2/swa_kv.py` 中的 `quantize_*`/`dequantize_*` 函数完成（`quantize_main_kv`/`dequantize_main_kv`、`quantize_swa_kv`/`dequantize_swa_kv`），代码里没有独立的 `MainKVQuantizer` 或 `SWAKVQuantizer` 类。Main 在跨层共享缓存消费时读取，SWA 在本层窗口注意力消费时读取。旧的纯 QDQ 接口已清理。

## 7.3 模块与文件职责

| 文件 | 职责 |
| --- | --- |
| [`quantize_compressed_sparse_attention2.py`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/quantize_compressed_sparse_attention2.py) | 独立使能及打包入口（`MainKVQATStrategy` / `SWAKVQATStrategy`）；未配置则 identity。 |
| [`quantizers/csa2/main_kv.py`](../../hyper_parallel/components/quantization/quantizers/csa2/main_kv.py) | group16 E4M3/E8M7 scale 估计、原生 E2M1 cast 与 288/320 字节行编解码。 |
| [`quantizers/csa2/swa_kv.py`](../../hyper_parallel/components/quantization/quantizers/csa2/swa_kv.py) | group32 E8M0 原生 MXFP8 或 E8M7 BF16-scale 组合量化，528/544 字节行编解码。 |
| [`quantizers/csa2/npu_utils.py`](../../hyper_parallel/components/quantization/quantizers/csa2/npu_utils.py) | 按需加载原生依赖、解码 dtype 协议码和 `allow_fully_written_cache_allocation`；分别保存与恢复 Torch/NPU Fill 状态。 |
| [`tensor/csa2_cache_tensor.py`](../../hyper_parallel/components/quantization/tensor/csa2_cache_tensor.py) + [`quantizers/csa2/csa2_cache.py`](../../hyper_parallel/components/quantization/quantizers/csa2/csa2_cache.py) | 前者定义物理 `uint8` 缓存 `CSA2CacheTensor`；后者提供写入、全量/选中行读取的 STE 边界，保留逻辑浮点梯度。 |
| [`compressed_sparse_attention2.py`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) | Full 打包发布、各层在 attention 入口恢复 BF16；编排 Main Q、sink、输出投影及原 SMLA/参考 attention 的前反向。 |

策略与 quantizer 分别处理**是否启用**和**格式转换**，attention 处理**何时生产/消费**，职责无重复。

## 7.4 算子选择、精度和限制

**Main KV：**已安装的 `torch_npu` 没有同时输出 group16 E2M1 数据及 E4M3/E8M7 scale 的融合接口。训练端先按组用 FP32 计算 `amax/6`，将 scale 转成所选格式，再用 `torch_npu.npu_dtype_cast(...float4_e2m1fn_x2)` 打包数据；主注意力入口恢复本地 BF16 库，反向使用 identity STE。参考 KL 的 teacher 读取策略见 §6.7，不改变主 attention。[FlashMLA 参考](https://github.com/deepseek-ai/FlashMLA/blob/main/tests/quant.py) 也用组合运算构造窄 scale 配方。

**SWA KV：**选 E8M0 时，`npu_dynamic_mx_quant(scale_alg=1)` 一次生成 E4M3 数据和 E8M0 scale，`npu_anti_mx_quant` 解码。选 E8M7 时，该 MX 算子不能输出 BF16 scale，因此训练端按组用 FP32 计算 `amax/448`，转成 BF16 scale 后将归一化数据 cast 为 E4M3；解码把 E4M3 数据转为 BF16，再与 BF16 scale 相乘。两个路径均只依赖已安装的 `torch_npu`/CANN；`npu_quantize` 的量化输出类型不适用于这里的 FP4/FP8 缓存。

**训练侧选择依据：**推理端 `kv_compress_epilog_v2` 是 cache 写入算子，其输出布局可作部署参考，但它不在当前 `torch_npu` 安装接口内，不能作为训练依赖。训练前向必须按所选 scale 量化、保留 packed 缓存，并由解码后的 BF16 注意力给逻辑 KV 回传 STE 梯度。[Ascend 950 的 1024×512 行微基准](../../../hyper-parallel-dev/output/training_demo/deepseek_v41_csa2_current_npu_20261105/probe_csa2_train_operators_20261110.log)中，Main E4M3/E8M7 打包分别约 0.210/0.242 ms，SWA E8M0/E8M7 分别约 0.074/0.152 ms；E8M7 的额外开销来自分组 scale 计算，不能宣称它比原生 MX 路径更快。SWA E8M7 中 PyTorch `.to(torch.float8_e4m3fn)` 与 `npu_dtype_cast` 产生相同字节，分别约 0.014/0.016 ms，故保留较简单的 `.to()`。这些数字是算子微基准，不代表 E2E 训练吞吐。

| 候选算子 | 训练侧结论 |
| --- | --- |
| `npu_dynamic_mx_quant` / `npu_anti_mx_quant` | 保留用于 Indexer OCP 和 SWA E8M0；其 scale 为 E8M0，不能直接产出 Main 的 group16 E4M3/E8M7 或 SWA E8M7。 |
| [`npu_dynamic_dual_level_mx_quant`](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_dynamic_dual_level_mx_quant.md) / [`npu_dynamic_block_quant`](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_dynamic_block_quant.md) | 前者输出两级 scale 且第二级为 E8M0；后者的公开分块粒度与当前 16/32 通道缓存不匹配，均不替换当前量化配方。 |
| [`npu_quantize`](https://www.hiascend.com/document/detail/en/Pytorch/2610/apiref/customapi/docs/en/custom_APIs/torch_npu/torch_npu-npu_quantize.md) / 推理 `kv_compress_epilog_v2` | 前者公开输出为 INT8/INT4，后者不在当前安装的 `torch_npu` 接口中；均不作为训练实现依赖。 |

**确定性与缓存读写作用域：**`allow_fully_written_cache_allocation()` 只为会完整覆写输出的缓存打包/读取临时关闭预填充，不修改 `torch.use_deterministic_algorithms`。TorchNPU 的 Torch Fill setter 会同步改写独立的 NPU Fill flag，而 getter 仅读取 Torch 状态，因此必须分别保存两者。作用域持有 `RLock`，退出时先恢复 Torch，再在独立 `finally` 中恢复原 NPU flag，覆盖正常、异常和嵌套退出；不能把原始 `Torch=True/NPU=False` 恢复成两者都为 True。这里没有全局关闭确定性或把 NPU flag 固定为 False 的操作。锁串行化这些 codec 作用域，不声称能隔离其他线程直接修改同一进程级状态。Main KV 解包仍在自有 BF16 输出上原地乘 scale，不修改 packed 存储。

**非有限值保留：**量化不能把 Inf/NaN 静默变成有限训练值。Main 对 `abs()` 后的组值用 `nan_to_num(nan=inf, posinf=inf)` 保留异常，再由 `isinf(amax)` 把该组 scale 标为 NaN，避免 E4M3 上限截断掩盖溢出。SWA E8M0 原生量化已把异常组的 scale 写为 `255`，但当前 E4M3 anti-MX 会把该标记解成零；解码因此只检查实际 `D/32` 个 scale，在 BF16 输出对应组原地填 NaN，忽略成对补齐的未用 scale 槽。其余组、行和有限输入的 packed 字节、解码值保持原语义；E8M7 路径也保留非有限信号，不在热路径增加 `.item()` 或 CPU 检测。

**主注意力：**有无 packed KV 均沿用 `use_fused_ops` 原分发；两路都先恢复 BF16，再分别交给现有 SMLA 或 `reference_sparse_attention`。低精不引入 FA v2 的掩码、哑元或反向实现；梯度如何回到两份 KV 见 §7.7，空值契约见 §7.6。

**未选方案：**CANN `kv_compress_epilog_v2`、推理页式缓存算子和 `cann-recipes` 的依赖/格式/可微边界不同；没有合适的一体化训练量化算子时，不增加无意义的 backend 配置。本方案不启用旧低精消费者 FA v2 或选中行分块 attention；后者的显存、吞吐和梯度数据只用于解释旧方案，不用于本方案验收。

## 7.5 Main KV / SWA KV 的 NPU 算子边界

| 阶段 | 实际接口 | 输出/下一步 |
| --- | --- | --- |
| Main KV scale | NPU 上的 PyTorch FP32 `reshape/abs/amax/div/clamp` + E4M3 或 BF16 cast | 每 16 通道一个 1/2 字节 scale。 |
| Main KV 数据 | `torch_npu.npu_dtype_cast(...float4_e2m1fn_x2)` | E2M1 两个值/字节；与 scale 拼成 288/320 字节行。 |
| Main KV 读取 | 融合路径在本层解码一次，供 teacher 与 attention 共用；参考 attention 在入口整库解码，参考 KL 按 §6.7 有界读取 | 主注意力交给原 SMLA 或 PyTorch 参考实现；Top-K 控制参与行，KL 不给 Main teacher 梯度。 |
| SWA KV 写入/读取 | E8M0：`npu_dynamic_mx_quant` / `npu_anti_mx_quant`；E8M7：NPU 上的分组 FP32 归一化、FP8 cast、BF16 scale 读取 | E4M3 数据 + E8M0/E8M7 scale，528/544 字节行；attention 入口恢复完整 BF16 库，原窗口规则控制参与行。 |

量化分组只沿最后通道轴，允许 token 数和 CP 分片不对齐；不跨 token 借值凑组。显式 NPU 算子与 CANN 底层版本由已安装 `torch_npu` 选择。

## 7.6 Main KV 与 SWA KV 前向实现

| 数据 | 生产和写入 | 读取与消费 |
| --- | --- | --- |
| Main KV | 仅 Full 的 [`compress_key_value` / `prepare_attention_inputs`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 调用 compressor，得到浮点 `compressed`；启用 `main_kv` 后由 `MainKVQATStrategy.quantize` 一次写成 E2M1 数据与配置的 scale，按 Full 来源层发布。 | Full/Reindex/Reuse 读取同一 packed 缓存。融合路径在本层解码一次，将停止梯度的视图交给 KL teacher，再将同一解码值交给 attention。参考 KL 按 §6.7 有界读取，参考 attention 仍在入口整库解码。两种 attention 都按整数 Top-K 限制可见行。 |
| SWA KV | 每一层的 [`_project_raw_kv`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 经 `kv_proj → kv_norm → RoPE` 得到本层浮点 KV；启用 `swa_kv` 后由 `SWAKVQATStrategy.quantize` 写成 E4M3 数据与配置的 scale。 | 仅本层主 attention 在同一个公共入口整库解码；原滑窗规则决定本 token 能读到的近邻行。 |

写入由策略决定**是否打包**，物理格式由 `quantize_main_kv` / `quantize_swa_kv` 决定；共享状态只传递缓存，不在层间重新量化。只开启其中一项时，另一项保持浮点输入。两条最终 attention 均消费解码后的浮点 KV，选行读取只服务参考 KL teacher，不能当成当前主 attention 的消费方式。

写入由策略决定是否打包，接收端先完成 CP 通信，再在现有 attention 入口解包。原因是原参考 attention 和 SMLA 都接收浮点 KV；若让低精开关另外选择一种 attention，就无法区分量化误差与算法变化。

```mermaid
flowchart LR
    P["生产端打包"] --> CP["原 CP 路由传字节并等待"]
    CP --> C["共享 Main / 本层 SWA"] --> D["当前层恢复 BF16"]
    D --> R["false：原窗口/Top-K 拼接<br/>参考 attention"]
    D --> F["true：原索引、元数据和 sink<br/>SMLA"]
    R --> G["原浮点 backward → 读取 STE"]
    F --> G
```

两条 attention 都消费当前收到的 KV 的完整解码值，不引入 FA v2、低精专用掩码或另一套 sink 处理。融合 Main 的解包结果在同一层供 teacher 与 attention 共用，共享状态继续保存 packed。空 Main 保留原空值语义；融合的空压缩前缀保留零梯度连接，让 CP 反向集合仍能完成。

参考 KL 的选行读取处于 teacher 停止梯度范围内，不代表主 attention 已实现选行低精计算。SMLA 原有的纯 SWA 掩码与反向元数据适配独立于低精开关，也不计为低精专属收益。

## 7.7 Main KV 与 SWA KV 反向实现

主 loss 先经输出投影回到原 attention。`use_fused_ops=true` 时，`_SparseFlashMla.backward` 返回 `grad_raw`、`grad_main`；`false` 时，PyTorch 对参考 attention 求导，再通过 `_build_sparse_indices` 的拼接节点拆回本层 SWA 与来源 Main。Main 是共享 K=V，作为 K 和 V 的两种梯度在同一浮点张量上相加；Top-K 掩掉的 Main 行本次不产生 attention 内容梯度。

下图是 §4.1 图中④向①②的放大，沿用同一颜色和区域号。`_run_sparse_attention` 是两条路径共同的**解包入口**；它把原 attention 返回的浮点梯度接到缓存 STE，而不改原 attention 的反向公式。

```mermaid
graph LR
    subgraph K4 ["④ 主注意力：_run_sparse_attention"]
        A["_SparseFlashMla.backward<br/>或参考 autograd"]
    end
    subgraph K1 ["① 本层 SWA KV"]
        SR["读取 STE<br/>_ReadCSA2Cache.backward"] --> SCP["CP 邻窗梯度逆向汇回"]
        SCP --> SW["写入 STE<br/>_WriteCSA2Cache.backward"]
        SW --> SP["RoPE → kv_norm → kv_proj<br/>_project_raw_kv"]
    end
    subgraph K2 ["② Full 共享 Main KV"]
        MR["读取 STE<br/>_ReadCSA2Cache.backward"] --> MCP["CP Main 梯度逆向求和"]
        MCP --> MW["写入 STE<br/>_WriteCSA2Cache.backward"]
        MW --> MP["RoPE → compressor<br/>compress_key_value"]
    end
    A -->|grad_raw| SR
    A -->|grad_main| MR
    classDef normal fill:#eaf2ff,stroke:#4276c2,color:#172b4d
    classDef packed fill:#ffe0bd,stroke:#bd5c00,stroke-width:2px,color:#3d2100
    class A,SP,MP normal
    class SR,SW,MR,MW packed
```

未启用对应低精项时，箭头中的两处 STE 不存在，浮点梯度直接回生产者。参考/融合 KL 都把 Main KV 当停止梯度的 teacher，因此 Main 的**KL 梯度为零**，并不影响上图主 loss 的梯度。参考 KL 的 `dequantize_selected()` 位于 teacher 停止梯度范围内，不参与上图反向。

激活重计算重跑前向时，Full 不再次发布 Main KV；共享状态中原前向的 packed 缓存仍供消费者读取，避免覆盖同一来源。SWA 是本层临时值，随本层重计算重新生成。多个消费层对 Main 的梯度在同一 Full 来源累加；CP 字节传输的反向仍在逻辑浮点空间回到这一 STE，TP/CP 的接线见第 8 章。

## 7.8 Main Q、sink、输出投影与输入梯度

§4.1 图中的④还会把梯度送回①的 Main Q、④的 `sink` 和输出投影。它们**没有新增低精格式或 STE**，但仍是完整训练反向的一部分：

| 总体图节点 | 前向代码与作用 | 反向由谁完成、回到哪里 |
| --- | --- | --- |
| ④ 输出 `OUT` | [`_project_output`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 撤销 RoPE，经 `o_a_proj → o_b_proj` 得到本层输出。 | PyTorch 自动求导更新两级输出投影，并把梯度送回主 attention。 |
| ④ 主 attention | [`_run_sparse_attention`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 选原 SMLA 或参考实现，将 Main Q、SWA/Main KV 与 `self.sinks` 一起计算。 | 参考路径由 PyTorch 求导；融合路径由 `_SparseFlashMla.backward` / `_SparseFlashMlaTND.backward` 返回 Q、两份 KV、sink 梯度。Top-K 只确定位置，不返回索引梯度。 |
| ① `Main Q` | [`_project_query`](../../hyper_parallel/components/modules/attention/compressed_sparse_attention2/compressed_sparse_attention2.py) 中 `q_a_proj → q_a_norm → q_b_proj → RoPE`。 | 主 attention 的 `grad_query` 经 RoPE 与两级投影回传到本层参数和 `hidden_states`。`aux_loss_auto_scale` 另将 KL 标量接入反向，但 KL teacher 的 Main Q 已 `detach()`。 |
| ④ `sink` | `self.sinks` 作为注意力的额外 logit。 | 主 attention 的 sink 梯度直接更新该参数；它作为 KL teacher 时停止梯度。 |
| ①/② 输入 `H` | 本层还由 `_project_raw_kv` 生成 SWA、Full 的 compressor 生成 Main。 | Main Q、SWA 和 Full Main 的可导分支在 `hidden_states` 汇合；Indexer 学生的 `query_residual.detach()`、`hidden_states.detach()` 和 `latent.detach()` 阻止 KL 沿这三处回到主干。共享状态只保存张量及其计算图，不自定义反向。 |

RoPE、归一化和线性投影继续使用 PyTorch 的可导实现；没有因为低精缓存给它们增加专用 backward。§4.1 图中的灰色 Top-K、候选池、因果/文档掩码只控制本次可见集合，不对整数位置求导。索引器自身的学生梯度与停止位置见 §6.6.2。

## 7.9 缓存、通信和训练峰值要分别看

Main/Indexer K 跨层保留低精字节，SWA 在本层保存并交换低精字节；这是实际的缓存和前向载荷变化。但消费端仍解出 BF16，融合 attention 还要保存反向所需的浮点输入，因此峰值时可能同时存在 packed 和解包副本。

| 指标 | 能说明什么 | 不能直接推出什么 |
| --- | --- | --- |
| 每行 288/320、528/544、68 字节 | 各格式的实际 KV 物理行宽。 | allocator 对齐、所有通信总量或整步峰值。 |
| 按 CP 路由发送的字节数 | 同一路由下 KV 前向传输量的变化。 | 梯度传输也被压缩；反向仍为浮点。 |
| 整训步时、峰值显存及 profile | 当前负载的实际成本与瓶颈。 | 发布模型的长期吞吐或推理缓存收益。 |

完整写入的缓存分配可局部省去无用预填充，但必须分别保存并恢复 Torch/NPU 的 Fill 状态，不能改变后续训练的全局行为。最终收益以第 10 章同条件 A/B 为准，不沿用旧版本关闭全局 Fill 造成的表观加速。

---

# 8. 低精通信并行：跨卡拿到内容，把梯度送回来源

## 8.1 放回 CSA2 流程看，为什么需要通信

一个 token 仍按“准备 Query → Indexer 选位置 → 读取 SWA/Main → 输出”完成 attention。CP 切开序列后，这个 token 所需的邻居或远处内容可能在另一张卡；TP 切开头后，本卡的评分还不完整。**CP 解决内容在哪里，TP 解决评分是否完整。**低精要在这两个环节中保持与原 CSA2 相同的含义。

```mermaid
flowchart TD
    subgraph OWN ["内容所在的 CP 卡：对应①②"]
        P["本层 SWA / Full Main / Full Indexer K"] --> PACK["先量化打包"]
    end
    subgraph USE ["查询所在的 CP 卡：对应③④"]
        RECV["收到字节并等待完成"] --> READ["按原行号解包"]
        READ -->|Indexer K| SCORE["Indexer 评分"]
        Q["本层 Q 经 QDQ"] --> SCORE
        SCORE --> SUM["TP 汇齐各头评分"] --> TOP["Top-K"]
        READ -->|Main/SWA| ATTN["主 attention 读 SWA/Main"]
        TOP --> ATTN --> OUT["原 TP 输出汇总"]
    end
    PACK -->|CP 传低精字节| RECV
```

例如后半段序列的一条 Query，需要前一张卡上的近邻 SWA 行，以及 Full 早先产生的 Main 行。发送卡先打包这些行，接收卡拿到同一份量化结果后再算 attention；不会让每张接收卡重新量化出另一份缓存。

## 8.2 三种缓存分别怎么送

| CSA2 中的位置 | 本卡缺少什么 | 前向传什么、怎么传 | 接收后做什么 |
| --- | --- | --- | --- |
| ①→④ SWA 近邻 | 跨越 CP 分片边界的窗口行 | 本层 FP8 数据与 scale 字节，按原窗口路由变长交换。 | 等待后拼回正确窗口，attention 入口解包；不发布成跨层缓存。 |
| ②→④ Main KV | 本卡 Query 可见的压缩内容 | Full 的 FP4 数据与 scale 字节；按文档前缀分发，或按卡顺序聚集。 | 保留全局来源与行偏移，发布 packed Main，供后续 Reindex/Reuse 读取。 |
| ②→③ Indexer K | 用来评分的共享压缩 Key | Full 的 MXFP4 数据与 scale 字节，按卡顺序聚集。 | 解包评分，并把同一份 packed K 发布给 Reindex。 |

只替换载荷，不修改原窗口、文档边界或路由。跨 CP 边界补齐压缩组发生在量化之前，仍走原浮点流程；Indexer Q、整数 Top-K 和 TP 归约也不能算作“低精 KV 通信”。

提交顺序仍是 **SWA → Indexer K → Main**；读哪份数据就先等哪份通信完成。共享状态保留字节，消费端的 BF16 解包值只服务当前计算。实际字节量由发送行数和行宽决定，不能把缓存压缩比例直接当作整步通信或显存收益。

SWA/Main 的 packed 变长交换只把发送给其他卡的行整理为连续缓冲区，本地完整缓存保留为视图。没有接收行时，等待完成后直接复用本地字节，省去整库拼接与布局往返；这个 rank 仍参与原浮点反向通信，接收并累加其他消费者的梯度。

### 8.2.1 CP 切分不对齐时，哪些边界需要处理

**量化组沿 D 维，压缩组沿 token 维，两者不能混淆。** 对 TND 输入 `[T,N,D]`，CP 沿 T 切完整 token；量化分别处理每个 token、每个头的 D 个通道。例如每卡 65 个 token、Indexer D=128，每行仍独立分成 4 个 block32，既不要求 65 是 32 的倍数，也不把相邻 token 拼进同一个量化组。Main 的 group16 同理；D 不满足格式的分组要求时直接报错。

| 边界 | 现有处理 | 为什么不改变低精含义 |
| --- | --- | --- |
| 压缩组跨卡 | 先交换缺少的浮点投影行，由持有组内最后一个 token 的卡完成压缩、归一化和 RoPE，再量化。 | 接收端复用完整压缩结果，不拼接分别量化的半组。 |
| TND 文档尾部不足压缩倍率 | 只压缩本篇文档的完整组；尾部仍可通过 SWA 参与注意力，不借下一篇文档补组。 | 文档边界、因果位置与压缩 KV 编号保持一致。 |
| 各卡压缩行数不同或某卡为零 | all-gather 临时补行，接收后按真实行数去掉；前缀分发使用真实行偏移。 | 补行不进入有效 KV；反向按原来源汇回浮点梯度。 |
| 物理字节对齐 | 数据与 scale 按完整行传输，保留格式要求的 scale 槽和字节填充。 | 字节对齐不等于 token 数必须对齐到 32。 |

以从 0 编号的 token 为例：CP0 持有 `0～64`，CP1 持有 `65～129`；若一篇文档从 token 64 开始、压缩倍率为 2，流程为 `CP0 的投影行 64 → CP1 补齐 [64,65] → 压缩/RoPE → 一行 FP4 Main KV`。先切分再量化与先量化再按整行切分应得到相同字节；跨卡压缩则要先完成上述补齐。当前原始 token 分片要求各卡等长，允许文档长度和压缩 KV 行数不等长。

## 8.3 TP 在哪两处必须汇总

假设 Indexer 的头分在两张 TP 卡上，每卡只有部分头贡献。如果各自先选 Top-K，同一 Query 就会选出不同位置；如果 KL 先在各卡归一化，训练目标也会改变。

```mermaid
flowchart LR
    A["TP 分片 A：部分头评分"] --> S["SUM：完整学生评分"]
    B["TP 分片 B：部分头评分"] --> S
    S --> K["同一 Top-K"]
    S --> KL["完整 KL 学生分布"]
    T["各 TP 分片的 teacher 概率贡献"] --> TS["SUM 后做全头归一化"] --> KL
```

因此，低精 Q/K 解包后继续接入原浮点 SUM：**选点前汇总评分，KL 归一化前汇总学生评分和 teacher 贡献**。主 attention 仍计算各自的头，输出投影沿原 TP 规则合并。本次没有量化 TP 的评分、归约或梯度，也不新增通信组。

当前融合算子路径要求 TP=1；TP>1 使用参考路径且关闭 Indexer 负载均衡。CP 与这项限制分开判断，融合低精可以在 TP1×CP2 下验证。

## 8.4 为什么还要把梯度传回来

若来源卡的一行 Main KV 被两张卡读到，反向会产生两份“对该行内容的梯度”。它们都应更新同一个 Full compressor，所以来源卡收到的是 **g₁ + g₂**；不能只保留本卡梯度，也不能对收到的 FP4 字节做求导。

```mermaid
flowchart LR
    C1["消费卡 A 的 attention/KL"] --> G1["读取 STE：浮点行梯度 g₁"]
    C2["消费卡 B 的 attention/KL"] --> G2["读取 STE：浮点行梯度 g₂"]
    G1 --> R["CP 按前向行路由逆向汇回"]
    G2 --> R
    R --> SUM["来源行：g₁ + g₂"] --> W["写入 STE"] --> P["原投影或压缩器"]
```

这里的 attention 梯度对应 Main/SWA，KL 学生梯度对应 Indexer K；KL teacher 不向 Main 回传。前向若用聚集，反向用求和分发回各来源；前向若按邻窗/前缀分发，反向沿相反路由汇回并累加。两者都传逻辑浮点梯度，不压缩梯度。

重计算可重新产生本层数据和必要通信，但不能再等待已消费的句柄，也不能覆盖首遍发布的 Full 缓存。空来源仍按原路由参加集合，保证其他卡能完成反向。第 4 章说明整体梯度目标，§6.6 和 §7.7 则分别给出 Indexer 与 Main/SWA 的具体路径。

---

# 9. 配置组合与适用边界

## 9.1 按层职责启用低精

| 配置 | Full | Reindex | Reuse / 纯 SWA |
| --- | --- | --- | --- |
| `indexer_qk` | Q 做 QDQ；K 打包、CP 聚集后共享。 | 只量化新 Q，读来源 Full 的 K。 | 不运行 Indexer。 |
| `main_kv` | 生产、打包并按 CP 路由发送 Main。 | 消费来源 Main，不重复打包。 | Reuse 读来源 Main；纯 SWA 无此分支。 |
| `swa_kv` | 本层打包，交换所需邻窗后解包。 | 同左。 | 同左。 |

三项可以单独开启或全部开启；缺项保持原浮点路径。纯 CSA2 格式目录允许 TP、CP 及二者组合。与专家/Dense W/A 格式混用时仍受原混合目录限制，不能从配置可共存推断任意并行组合都已支持。

## 9.2 计算路径与输入边界

| 条件 | 当前行为 |
| --- | --- |
| 参考 Indexer/KL/attention | 支持 CSA2 低精与 TP/CP；TP>1 时 Indexer 负载均衡为 `none`。 |
| 融合 LI V2/KL/SMLA | 要求 TP=1、关闭候选池，并满足原生输入契约；不满足时明确报错，不回退成参考路径。 |
| 普通批输入 | 每行一个文档，保留 `[B,S]`；本次 B=8、S=1024，CP2 后每卡 `[8,512]`。 |
| 一行含多个文档的 packed 输入 | B=1，按 `cu_seq_lens` 隔离文档；非对齐文档/CP 边界按 §8.2.1 处理，不扩展为多条独立 packed 行。 |
| CP 分片与倍率 | 原始 token 分片各卡等长，token 数不要求是 32 的倍数；Main 前缀分发支持倍率 1、2，融合 SMLA 支持纯 SWA 及倍率 1、2。 |
| EP/PP、跨解码步推理缓存、原生 FP4 评分 | 不在本次交付与验收范围。 |

本设计面向完整多卡训练。进程组由框架提供，节点数不改变“字节前传、浮点梯度回传”的语义；跨节点 HCCL、长上下文和更大并行规模仍需各自实测，不能由本次拓扑结果外推。

---

# 10. 最终质量验收与测试

## 10.1 验收目标与固定条件

验收重点是 **算对、确实传低精字节、反向不断链、测量可复查**。真实训练沿用 DS V4.1 Flash 配置，Dolly，8 层覆盖 Full/Reindex/Reuse/SWA，microbatch=8、序列长度 1024；历史功能验证 30 步、优化筛选 25 步、最终复验 200 步；只保留第 19、20 步 profile。模型为保留头宽和 CSA2 角色的裁剪版本，不代表发布全量模型的长期质量或吞吐。

低精对照使用相同初始权重、输入顺序、学习率和并行/融合配置，仅切换三项低精。融合场景关闭候选池；参考场景的候选池结果不能替代融合验收。

## 10.2 已完成结果

| 验收层次 | 当前结果 |
| --- | --- |
| 原参考路径整训 | 12 组各 30 步完成，包含两组 Main/SWA scale、BF16 对照及 TP2、CP2、TP2×CP2；17 项低精/并行曲线对比通过。 |
| 正常 UT 与原生边界 | 低精回归 159 项测试、172 个子场景通过；44 组正常输入的编解码与 STE 前后逐位一致；非有限值不会被伪装成正常值。 |
| 本次策略类归位 | 17 项相关 UT、3 种独立进程导入顺序通过，pylint 零告警；迁移涉及的 2 个生产文件、3 个 UT 已同步。本地后续仅清理注释，可执行逻辑不变。 |
| CANN 9.2 融合 TP1×CP2 整训 | 全低精与 BF16 对照各完成 30 步，两 rank 均退出 0；输入和学习率一致。loss 平均相对差 0.0049%，全局梯度范数平均相对差 0.390%，通过既定曲线标准。 |
| CANN 9.3.0 / SMLA 修改回归 | A5 真机 8 组 BSND/TND 输出与梯度对照通过；全低精 TP1×CP2、B=8、8 层 Dolly 再完成 30 步。与修改前的同版本运行相比，30 步 loss 和梯度范数逐步完全一致。相关 UT 59 项、68 个子场景通过，pylint 零告警。 |
| CANN 9.3.0 / CP 非对齐边界 | 46 组双卡场景通过：每卡 33/65 token、TND、空压缩来源、不等长压缩库、跨卡压缩组、两套 Main/SWA scale、all-gather/变长分发；打包字节完全一致，融合注意力输出与梯度对照通过。 |

另有 8 组大倍率组件/限制检查通过：倍率 8、128 的压缩与 packed all-gather，以及前缀路由对这两个不支持倍率的明确拒绝。它们不代表完整 CSA2 支持倍率 8、128，不计入上面的 46 组支持场景。

本次融合全低精使用 Indexer MXFP4、Main FP4/E4M3 scale、SWA FP8/E8M0 scale。另一组 BF16 scale 的融合整训不在本次补测范围。

第 19/20 步 profile 中，两组均实际执行 **16 次 SMLA 前向、16 次反向、6 次 LI V2、6 次融合 KL 梯度算子**。低精组另记录 20 次 packed 邻窗/Main 分发及反向、4 次 packed Indexer K 聚集及反向；每 rank 每步的 SWA/Main/Indexer K/Q 调用数分别为 8/2/2/3，覆盖所有预期层。

| CANN 9.2 融合 TP1×CP2 的同条件观测 | BF16 对照 | 全低精 |
| --- | --- | --- |
| 稳态步时 p50 / p90 | 0.5523 / 0.5947 秒 | 0.5159 / 0.5200 秒 |
| 峰值 allocated / reserved | 14.487 / 16.543 GiB | 14.495 / 16.529 GiB |

本次低精组 p50 低约 6.58%，峰值显存基本持平；这是共享设备上的一轮短程观测，不作为稳定加速承诺。profile 的主要耗时仍是 SMLA 反向和原有散射操作，不能归因于低精编解码。

CANN 9.3.0 的历史 SMLA 30 步回归最后一步 loss 为 **10.842543**，稳态步时 p50 **0.9234 秒**，峰值 allocated/reserved 为 **14.484/16.539 GiB**，保留第 19、20 步 profile。这是 SMLA 修改前后的正确性回归，没有新增同版本 BF16 对照，不能与上表跨版本计算低精加速比。

## 10.3 判定重点与保留证据

| 检查项 | 通过依据 |
| --- | --- |
| 真实路径与参数更新 | 每个 rank 完成对应配置指定的更新次数；profile 中实际出现融合 Indexer、KL 和 Attention 前后向，不能只看 YAML。 |
| 数值 | 每步 loss/全局裁剪前梯度范数有限；输入哈希、学习率一致；30 步曲线沿用绝对均差 ≤0.02 或相对均差 ≤2% 的口径。短程通过不等于长期收敛。 |
| 低精与并行 | 每步核对 Q、Indexer K、Main、SWA 的调用和物理字节；共享状态来源、消费顺序及所有 rank 的完成记录一致。 |
| 性能与显存 | 保留每 rank 步时、allocated/reserved 峰值和 19/20 步 profile；步时取各 rank 的最慢值，不能仅报最快卡。 |

稳态统计排除前 5 步和 profile 影响的第 19～22 步，30/25/200 步运行分别使用剩余 21/16/191 步；显存峰值保留全部步骤。共享设备上的短程 A/B 只说明这组负载的观测结果；缓存行宽缩小不自动等于训练峰值下降。

本地证据保存在 `output/a5_csa2_validation/`，融合补测原始日志与 profile 保留在远端同名目录的 `fused_all_lowp/`。历史 FA v2 回退版本、旧候选池修复版本的数据不计入本轮验收；更大规模、跨节点及长期收敛另行验收。

CANN 9.3.0 本次证据位于远端 `output/a5_csa2_validation/smla_cann930_review/`，本地核验报告与精简证据位于 `output/a5_csa2_validation/smla_cann930/`。CP 边界对照使用同一份低精值的未切分结果作为基准，因此证明的是并行未额外引入误差，不是证明 FP4/FP8 与原 BF16 完全相同。

## 10.4 已保留优化的 200 步记录

**融合低精优化复测（CANN 9.3.0）：**本轮采用 Dolly、DS V4.1 Flash、8 层、S1024、micro batch 8、TP1CP2、融合开启，优化前后分别运行 BF16 与低精全开，各 200 步。仅合并同层 Main 解码并减少 packed CP 整库拷贝；两种精度各自优化前后的全部 loss、梯度范数逐步完全相同。

| 200 步稳态 p50 | 优化前 | 优化后 |
| --- | ---: | ---: |
| BF16 基线 | 885.634 ms | 897.839 ms |
| CSA2 低精全开 | 902.179 ms | 892.495 ms |

低精自身 p50 缩短约 1.07%，相对同期 BF16 从慢 1.87% 变为快 0.60%；BF16 自身波动约 1.38%，不据此承诺稳定加速。低精 allocated 峰值基本不变，reserved 减少 32 MiB。profile 确认每卡每步完整解码从 20 次降至 17 次，两个 rank 的 clone 分别从 199→173、180→164 次。46 个 UT、45 个子场景及四个修改代码/UT 文件的 pylint 均通过。

计时取两卡最慢值，排除 1–5、19–22 步；前后 38/40 次训练中资源采样均未发现同卡竞争。两卡第 19、20 步完整 profile 已保留。详细数据见本地 `output/a5_csa2_validation/step200/optimization/`。后续候选的筛选及回退结果见 §10.5；原生低精 attention 尚未接入。

## 10.5 25 步筛选与 200 步最终复验

三项新增候选各做两次 25 步整训，均未证明稳定收益，已回退；正数表示步耗时增加。保留的生产代码仍只有同层 Main 解码复用和发送端拷贝减少两项优化。

| 候选改动 | 第一次步耗时变化 | 第二次步耗时变化 | 处理 |
| --- | ---: | ---: | --- |
| Main KV 编码临时内存 | +0.154% | +0.776%（不采信） | 回退 |
| Main KV 量化与通信重叠 | -0.189% | +0.784% | 回退 |
| 去掉接收后的布局拷贝 | +1.851% | -0.117% | 回退 |

编码第二次对照的基线受 ATK 干扰，候选运行缺少训练期资源样本；该次耗时不作为性能证据。

11 组短跑的初始状态、输入、学习率相同，loss 和梯度范数逐步完全一致。编码微基准虽快约 17.6%，仍因整训无收益而回退。CANN 9.3.0 自带混合量化 MLA/压缩算子的 KV、RoPE 和 scale 格式与当前训练缓存不匹配，本轮未改变精度契约接入。

回退后，A5/CANN 9.3.0、TP1CP2、micro batch 8、8 层 DS V4.1 Flash/Dolly 的四组各完成 200 步：

| 融合 | 精度 | 物理卡号 | 最终 loss | 峰值 allocated / reserved（GiB） | 步耗时 p50（ms） |
| --- | --- | --- | ---: | ---: | ---: |
| 关 | BF16 | 4,5 | 7.454166 | 16.122 / 16.453 | 564.188 † |
| 关 | CSA2 低精全开 | 4,5 | 7.453744 | 16.104 / 19.426 | 554.696 † |
| 开 | BF16 | 6,7 | 7.454023 | 14.464 / 16.533 | 891.127 |
| 开 | CSA2 低精全开 | 4,5 | 7.453588 | 14.483 / 16.510 | 897.640 |

† 该对照期间出现同卡外部任务；耗时仅作记录，不用于判断性能收益。

融合关平均 / 最大误差为 **0.009419% / 0.020895%**；融合开平均 / 最大误差为 **0.007854% / 0.025392%**。

误差为 `abs(loss_lowp - loss_bf16) / abs(loss_bf16) × 100%`。同一融合设置内初始权重、输入和学习率匹配，loss/梯度范数均有限。步耗时各取 191 个稳态样本，显存包含全部步骤；两卡第 19/20 步完整 profile 已保留。详细曲线、原始数值、回退核验和远端 profile 路径见本地 `output/a5_csa2_validation/optimization25/`。

空闲卡补充复核：4、5 卡与 6、7 卡使用独立 conda/代码副本，并行完成另外 10 组 25 步，两组候选顺序相反，前后各有原版对照。下表相对同卡前后原版 p50 的均值：

| 候选改动 | 4、5 卡步耗时变化 | 6、7 卡步耗时变化 | 处理 |
| --- | ---: | ---: | --- |
| Main codec | +1.739% | +0.259%（不采信） | 回退 |
| Main QAT / CP overlap | -0.707% | +0.898% | 回退 |
| Receive layout | +2.773%（不采信） | +1.014% | 回退 |

10 组初始状态、输入、loss、梯度范数一致，三项仍未证明可重复收益，均未合入。融合开启的 200 步两种精度使用不同卡对，融合关闭记录到同卡 ATK 外部任务；补充复核中受 ATK 干扰的运行也已标注不采信，本轮耗时不能作为严格隔离的加速结论。

版本范围：200 步结果对应其归档源码。后续本地 pylint/Lizard 重构另通过 126 项定向回归、TP2 真机对照及 TP1CP2 融合低精 25 步，loss 和梯度与修改前一致；没有重跑 200 步。当前本地和远端相关源码已对齐，明细见 `output/a5_csa2_validation/optimization25/gate2719/`。
