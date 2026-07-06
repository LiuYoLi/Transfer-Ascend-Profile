# Ascend Profiler 批量转换工具

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.6+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/Platform-NPU-green.svg" alt="Platform">
  <img src="https://img.shields.io/badge/License-Apach2.0-yellow.svg" alt="License">
</p>

批量处理华为NPU Profiler数据，自动转换 `*_ascend_pt` 文件夹生成性能分析报告。

## 📑 目录

- [项目简介](#-项目简介)
- [快速开始](#-快速开始)
- [环境要求](#-环境要求)
- [工具概览](#-工具概览)
- [使用方法](#-使用方法)
- [输出说明](#-输出说明)
- [FAQ与故障排除](#-faq与故障排除)
- [高级用法](#-高级用法)
- [命令速查](#-命令速查)
- [贡献指南](#-贡献指南)
- [许可证](#-许可证)

---

## 🎯 项目简介

本项目提供了一套简单易用的工具，用于批量转换华为NPU Profiler生成的 `*_ascend_pt` 数据文件夹。

### 背景

在使用华为NPU进行深度学习模型训练时，`torch_npu.profiler` 会生成以 `_ascend_pt` 结尾的profiler数据文件夹。这些原始数据需要通过 `torch_npu.profiler.profiler.analyse()` 函数转换，才能生成可供 Ascend Insight 工具分析的可视化报告。

手动逐个转换效率低下，本项目提供了三个工具脚本：

- **自动化批量处理**：一键转换多个profiler数据文件夹
- **智能跳过**：自动识别已转换的文件夹，避免重复工作
- **灵活配置**：支持单文件、批量、指定目录等多种模式

---

## 🚀 快速开始

```bash
# 1. 最简单方式（当前目录）
python simple_convert.py

# 2. 指定目录路径
python simple_convert.py /path/to/profile

# 3. 查看帮助
python simple_convert.py --help
```

---

## 📋 环境要求

### 系统要求

- **操作系统**：Linux (推荐) / Windows
- **Python版本**：≥ 3.6
- **硬件要求**：NPU环境（华为昇腾处理器）

### 软件依赖

| 依赖项 | 版本要求 | 说明 |
|--------|---------|------|
| Python | ≥ 3.6 | 运行环境 |
| torch_npu | 最新版 | 华为NPU PyTorch扩展 |

### 环境验证

```bash
# 检查Python版本
python --version

# 验证NPU环境
python -c "import torch_npu; print('torch_npu版本:', torch_npu.__version__)"

# 检查NPU设备
python -c "import torch; import torch_npu; print('NPU可用:', torch.npu.is_available())"
```

### 安装torch_npu

如果尚未安装torch_npu，请参考：

```bash
# 方法1：使用pip安装（推荐）
pip install torch-npu

# 方法2：从源码安装
# 参考：https://gitee.com/ascend/pytorch
```

---

## 📦 工具概览

| 脚本 | 特点 | 推荐场景 |
|------|------|---------|
| **simple_convert.py** | 无需参数，一键运行 | 快速处理、首次使用 |
| **batch_convert_ascend_profiler.py** | 日志记录、可配置参数 | 大量数据、生产环境 |
| **batch_convert.sh** | Shell实现，轻量级 | Linux服务器、脚本集成 |

### 脚本对比

| 特性 | simple_convert | batch_convert | batch_convert.sh |
|------|----------------|---------------|------------------|
| 路径参数 | ✅ 位置参数 | ✅ 位置参数 + --base-dir | ✅ 位置参数 |
| 参数配置 | ❌ | ✅ --no-skip | ❌ |
| 日志文件 | ❌ | ✅ profiler_conversion.log | ❌ |
| 进度显示 | ✅ | ✅ | ✅ |
| 错误统计 | ✅ | ✅ 详细统计 | ✅ |
| 跨平台 | ✅ | ✅ | ❌ 仅Linux |

**注意：** 由于 torch_npu.profiler 内部有并发机制，所有脚本使用顺序处理模式。

---

## 📖 使用方法

### 环境检查

```bash
# 必须在NPU环境运行
python -c "import torch_npu; print('OK')"  # 验证torch_npu
python --version  # 需要 ≥ 3.6

# 检查数据
ls *_ascend_pt | wc -l  # 确认有_ascend_pt文件夹
```

### 常用命令

```bash
# 转换当前目录（批量）
python simple_convert.py

# 转换指定目录（批量）
python simple_convert.py /path/to/profile

# 转换单个_ascend_pt文件夹
python simple_convert.py /path/to/xxx_ascend_pt

# 强制重新转换
python batch_convert_ascend_profiler.py /path/to/profile --no-skip

# Shell脚本（Linux）
./batch_convert.sh /path/to/xxx_ascend_pt
```

### 参数说明

**位置参数（推荐）：**
- 直接传递路径作为第一个参数
- 更简洁，无需使用选项名称
- **自动识别模式：**
  - 路径以 `_ascend_pt` 结尾 → 单个文件夹转换
  - 路径是普通目录 → 批量转换该目录下所有 `_ascend_pt` 文件夹

**选项参数：**
- `--base-dir`：指定处理目录（与位置参数等效）
- `--no-skip`：强制重转，不跳过已有输出

**示例对比：**
```bash
# 位置参数（更简洁）
python simple_convert.py /data/profile

# 选项参数（更明确）
python batch_convert_ascend_profiler.py --base-dir /data/profile
```

**⚠️ 重要说明：**
`torch_npu.profiler.profiler.analyse()` 内部使用线程池进行并发处理，
如果外部脚本并行调用会导致线程冲突错误：
```
cannot schedule new futures after shutdown
```
因此脚本使用**顺序处理**模式，让 torch_npu 自己管理并发。

---

## 📊 输出说明

转换后生成 `ASCEND_PROFILER_OUTPUT/` 目录：

```
xxx_ascend_pt/
└── ASCEND_PROFILER_OUTPUT/
    ├── timeline_trace_*.json      # 时间线（算子执行时间）
    ├── step_trace_*.json          # 步骤耗时
    ├── communication_*.json       # NPU通信开销
    ├── memory_*.json              # 内存使用
    └── op_stat_*.csv              # 算子统计
```

### 输出文件详解

| 文件 | 说明 | 用途 |
|------|------|------|
| `timeline_trace_*.json` | 时间线数据 | 查看算子执行时间线，定位性能瓶颈 |
| `step_trace_*.json` | 步骤耗时 | 分析训练步骤的耗时分布 |
| `communication_*.json` | NPU通信开销 | 分析分布式训练通信瓶颈 |
| `memory_*.json` | 内存使用 | 监控内存占用，优化内存使用 |
| `op_stat_*.csv` | 算子统计 | 统计各算子调用次数和耗时 |

**用途：** 用Ascend Insight工具可视化分析，或Python脚本解析JSON/CSV数据。

---

## ❓ FAQ与故障排除

### 常见问题

#### Q1: ImportError: No module named 'torch_npu'
**原因：** 未在NPU环境或未安装torch_npu。

**解决：**
```bash
conda activate npu_env  # 激活环境
python -c "import torch_npu"  # 验证安装
pip install torch-npu  # 安装（如未安装）
```

#### Q2: 转换失败（未生成输出）
**原因：** 数据不完整。

**检查：**
```bash
ls xxx_ascend_pt/  # 应有：FRAMEWORK/、PROF_xxx/、profiler_info_0.json、profiler_metadata.json
```

**数据完整性检查：**
```bash
# 检查必需文件
for dir in *_ascend_pt; do
    echo "检查 $dir:"
    ls "$dir/" | grep -E "FRAMEWORK|PROF_|profiler_info|profiler_metadata"
done
```

#### Q3: 可以本地运行吗？
**回答：** ❌ 必须在NPU服务器运行，本地无NPU硬件和torch_npu。

#### Q4: 可以中断吗？
**回答：** ✅ 可中断，已转换的保留。重新运行会跳过已有的。

#### Q5: 如何验证结果？
```bash
for dir in *_ascend_pt; do
    [ -d "$dir/ASCEND_PROFILER_OUTPUT" ] && echo "✓ $dir" || echo "✗ $dir"
done
```

#### Q6: 如何查看转换进度？
```bash
# 使用完整版脚本查看详细日志
python batch_convert_ascend_profiler.py /path/to/profile

# 实时查看日志
tail -f profiler_conversion.log
```

### 常见错误

| 错误 | 原因 | 解决 |
|------|------|------|
| Permission denied | 权限不足 | `chmod -R 755 *_ascend_pt` |
| No space left on device | 空间不足 | `df -h`检查，清理空间 |
| 部分失败 | 数据不完整 | 检查失败文件夹内容 |
| ModuleNotFoundError | 环境未激活 | `conda activate npu_env` |
| RuntimeError: NPU not available | NPU不可用 | 检查NPU驱动和设备状态 |

### 故障诊断

```bash
# 完整诊断流程
echo "=== 环境检查 ==="
python --version  # Python版本
python -c "import torch_npu; print('torch_npu:', torch_npu.__version__)"  # torch_npu
python -c "import torch; print('NPU可用:', torch.npu.is_available())"  # NPU状态

echo "=== 数据检查 ==="
ls *_ascend_pt | wc -l  # 文件夹数量
df -h  # 磁盘空间
free -h  # 内存

echo "=== 测试转换 ==="
python batch_convert_ascend_profiler.py --base-dir ./test_ascend_pt --no-skip

echo "=== 结果检查 ==="
ls test_ascend_pt/ASCEND_PROFILER_OUTPUT/
```

### 日志分析

```bash
# 查看完整日志
tail -f profiler_conversion.log

# 搜索错误
grep "ERROR\|失败" profiler_conversion.log

# 统计成功/失败数量
grep -c "成功" profiler_conversion.log
grep -c "失败" profiler_conversion.log
```

---

## ⚠️ 重要提示

### 必须条件
- ✅ NPU环境 + torch_npu已安装
- ✅ 数据完整（包含FRAMEWORK/和PROF_xxx/）
- ✅ 磁盘空间充足（输出约占原始数据10%-30%）
- ✅ 读写权限正确

### 最佳实践
- **首次使用：** 先测试少量文件夹，验证环境
- **定时任务：** 配置日志输出，定期清理
- **数据管理：** 保留原始数据，备份重要分析结果

---

## 🎯 使用场景

### 基本场景

```bash
# 转换当前目录（自动跳过已处理的）
python simple_convert.py

# 转换指定目录
python simple_convert.py /path/to/profile

# 强制重转（重新生成所有）
python batch_convert_ascend_profiler.py /path/to/profile --no-skip
```

### 高级场景

```bash
# 定时任务（cron）
0 2 * * * python /path/to/simple_convert.py /data/profile >> /var/log/profiler.log 2>&1

# 批量处理多个目录
for dir in /data/profile_*; do
    python simple_convert.py "$dir"
done

# 并发处理多个独立目录（谨慎使用）
for dir in /data/project_*; do
    python simple_convert.py "$dir" &
done
wait
```

---

## 📚 高级用法

### 集成到训练脚本

```python
import glob
import os
import torch_npu

def train_and_profile():
    # 训练代码...
    
    # 自动转换profiler数据
    for dir_path in glob.glob("*_ascend_pt"):
        output_path = os.path.join(dir_path, "ASCEND_PROFILER_OUTPUT")
        if not os.path.exists(output_path):
            print(f"转换: {dir_path}")
            try:
                torch_npu.profiler.profiler.analyse(os.path.abspath(dir_path))
                print(f"✓ 成功: {dir_path}")
            except Exception as e:
                print(f"✗ 失败: {dir_path}, 错误: {e}")

if __name__ == "__main__":
    train_and_profile()
```

### 自定义搜索模式

修改脚本中的搜索模式：

```python
# 修改这一行：
pattern = os.path.join(base_dir, "*_ascend_pt")

# 改为：
pattern = os.path.join(base_dir, "*profiler*")  # 匹配包含profiler的文件夹
pattern = os.path.join(base_dir, "run*_ascend_pt")  # 匹配run开头的
pattern = os.path.join(base_dir, "**/*_ascend_pt")  # 递归搜索（需要recursive=True）
```

### Python API使用

```python
import os
import torch_npu

def convert_single(path: str) -> bool:
    """转换单个profiler数据"""
    try:
        abs_path = os.path.abspath(path)
        torch_npu.profiler.profiler.analyse(abs_path)
        return os.path.exists(os.path.join(path, "ASCEND_PROFILER_OUTPUT"))
    except Exception as e:
        print(f"转换失败: {e}")
        return False

# 使用
result = convert_single("./my_profile_ascend_pt")
print(f"转换{'成功' if result else '失败'}")
```

### 批量处理结果分析

```python
import os
import json
import pandas as pd
from pathlib import Path

def analyze_results(base_dir: str):
    """分析转换结果"""
    results = []
    
    for profiler_dir in Path(base_dir).glob("*_ascend_pt"):
        output_dir = profiler_dir / "ASCEND_PROFILER_OUTPUT"
        if output_dir.exists():
            # 读取算子统计
            csv_files = list(output_dir.glob("op_stat_*.csv"))
            if csv_files:
                df = pd.read_csv(csv_files[0])
                results.append({
                    "name": profiler_dir.name,
                    "ops_count": len(df),
                    "total_time": df.get("Total Time", pd.Series([0])).sum()
                })
    
    return pd.DataFrame(results)

# 使用
df = analyze_results("./profiles")
print(df.sort_values("total_time", ascending=False))
```

---

## 🔍 快速诊断

```bash
# 完整诊断脚本
#!/bin/bash
echo "========== 环境检查 =========="
echo "Python版本: $(python --version)"
echo "torch_npu: $(python -c 'import torch_npu; print(torch_npu.__version__)' 2>/dev/null || echo '未安装')"
echo "NPU可用: $(python -c 'import torch; print(torch.npu.is_available())' 2>/dev/null || echo '不可用')"

echo ""
echo "========== 数据检查 =========="
echo "profiler文件夹数量: $(ls -d *_ascend_pt 2>/dev/null | wc -l)"
echo "已转换数量: $(ls -d *_ascend_pt/ASCEND_PROFILER_OUTPUT 2>/dev/null | wc -l)"
echo "磁盘空间: $(df -h . | tail -1 | awk '{print $4}')"
echo "内存: $(free -h | grep Mem | awk '{print $7}')"

echo ""
echo "========== 测试转换 =========="
if [ -d "test_ascend_pt" ]; then
    python batch_convert_ascend_profiler.py --base-dir ./test_ascend_pt --no-skip
else
    echo "未找到测试文件夹 test_ascend_pt"
fi
```

---

## 📞 获取帮助

遇到问题时请提供：

1. **环境信息：** Python版本、torch_npu版本、操作系统
2. **错误信息：** 完整错误提示、日志文件
3. **数据信息：** 文件夹数量、单个文件夹大小
4. **执行命令：** 使用的具体命令和参数

### 诊断信息收集

```bash
# 收集诊断信息
echo "=== 系统信息 ===" > diagnostic.txt
python --version >> diagnostic.txt
python -c "import torch_npu; print('torch_npu:', torch_npu.__version__)" >> diagnostic.txt
echo "" >> diagnostic.txt

echo "=== 错误日志 ===" >> diagnostic.txt
tail -20 profiler_conversion.log >> diagnostic.txt
echo "" >> diagnostic.txt

echo "=== 数据信息 ===" >> diagnostic.txt
ls -lh *_ascend_pt | head -10 >> diagnostic.txt
du -sh *_ascend_pt | head -10 >> diagnostic.txt
```

---

## 🔗 参考资料

- [PyTorch Profiler](https://pytorch.org/docs/stable/profiler.html)
- [Ascend Profiler指南](https://gitee.com/ascend/pytorch)
- [torch_npu仓库](https://gitee.com/ascend/pytorch)
- [Ascend Insight工具](https://www.hiascend.com/)

---

## 📋 命令速查

```bash
# ========== 核心7命令（记住这些就够了）==========
python simple_convert.py                      # 批量转换当前目录
python simple_convert.py /path/to/profile     # 批量转换指定目录（推荐）
python simple_convert.py /path/to/xxx_ascend_pt  # 转换单个文件夹
python batch_convert_ascend_profiler.py /path/to/profile --no-skip  # 强制重转
./batch_convert.sh /path/to/profile           # Shell脚本转换
ls *_ascend_pt/ASCEND_PROFILER_OUTPUT | wc -l  # 验证结果
python -c "import torch_npu; print('OK')"      # 环境检查

# ========== 诊断命令 ==========
python --version                              # Python版本
python -c "import torch_npu; print(torch_npu.__version__)"  # torch_npu版本
ls *_ascend_pt | wc -l                        # profiler文件夹数量
df -h                                         # 磁盘空间
tail -f profiler_conversion.log              # 实时查看日志

# ========== 批量操作 ==========
for dir in *_ascend_pt; do [ -d "$dir/ASCEND_PROFILER_OUTPUT" ] && echo "✓ $dir" || echo "✗ $dir"; done  # 验证所有
```

---

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

### 如何贡献

1. Fork 本仓库
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 创建 Pull Request

### 代码规范

- 遵循 PEP 8 Python 编码规范
- 添加必要的注释和文档字符串
- 更新相关文档

### 报告问题

如果发现问题，请提供：
- 详细的问题描述
- 复现步骤
- 环境信息
- 相关日志

---

## 📄 许可证

本项目采用 Apach2.0 许可证。详见 [LICENSE](LICENSE) 文件。

---

## 📝 更新日志

### v1.0.0 (2026-07-06)
- 初始版本发布
- 支持批量转换 profiler 数据
- 提供三个工具脚本（Python/Shell）
- 支持单文件和批量处理模式
- 自动跳过已转换文件夹
- 完善的日志和错误处理

---

## 🙏 致谢

感谢以下项目和资源：

- [PyTorch](https://pytorch.org/) - 深度学习框架
- [torch_npu](https://gitee.com/ascend/pytorch) - 华为NPU扩展
- [Ascend Profiler](https://www.hiascend.com/) - 性能分析工具

---

**版本：** v1.0.0 | **更新：** 2026-07-06 | **适用：** 所有包含 `*_ascend_pt` 文件夹的profiler数据目录