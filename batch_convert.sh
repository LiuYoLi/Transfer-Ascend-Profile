#!/bin/bash
# 批量转换Ascend Profiler数据 - Shell脚本版本

set -e  # 遇到错误立即退出

echo "========================================"
echo "Ascend Profiler 批量转换工具"
echo "========================================"

# 解析参数
TARGET_PATH="."

# 显示帮助信息
if [ "$1" == "-h" ] || [ "$1" == "--help" ] || [ "$1" == "help" ]; then
    echo "使用方法:"
    echo "  $0 [目录路径|_ascend_pt文件夹路径]"
    echo ""
    echo "示例:"
    echo "  $0                      # 批量转换当前目录"
    echo "  $0 /path/to/profile     # 批量转换指定目录"
    echo "  $0 /path/to/xxx_ascend_pt  # 转换单个文件夹"
    echo "  $0 --help               # 显示帮助"
    exit 0
fi

# 设置目标路径
if [ $# -gt 0 ]; then
    TARGET_PATH="$1"
fi

# 检查python和torch_npu
if ! python3 -c "import torch_npu" 2>/dev/null; then
    echo "错误：未检测到torch_npu，请在NPU环境中运行此脚本"
    exit 1
fi

# 判断是否是单个_ascend_pt文件夹
IS_SINGLE=0

# 检查路径是否以_ascend_pt结尾
# 去除可能的斜杠，规范化路径
CLEAN_PATH="${TARGET_PATH%/}"  # 去除结尾的斜杠

if [[ "$CLEAN_PATH" == *"_ascend_pt" ]] && [ -d "$TARGET_PATH" ]; then
    IS_SINGLE=1
    echo "检测到单个_ascend_pt文件夹"
    echo "目标: $TARGET_PATH"
    ASCEND_DIRS=("$TARGET_PATH")
else
    # 批量转换模式
    echo "批量转换模式"

    if [ "$TARGET_PATH" != "." ]; then
        if [ ! -d "$TARGET_PATH" ]; then
            echo "错误：目录不存在 '$TARGET_PATH'"
            exit 1
        fi
        echo "切换到目录: $TARGET_PATH"
        cd "$TARGET_PATH"
    fi

    # 查找所有_ascend_pt文件夹
    shopt -s nullglob  # 没有匹配时返回空数组而不是错误
    ASCEND_DIRS=(*_ascend_pt)

    if [ ${#ASCEND_DIRS[@]} -eq 0 ]; then
        echo "未找到任何_ascend_pt文件夹"
        exit 0
    fi
fi

total=${#ASCEND_DIRS[@]}

echo "找到 $total 个_ascend_pt文件夹"
echo "----------------------------------------"

# 计数器
success=0
failed=0
skipped=0

# 逐个处理
for i in "${!ASCEND_DIRS[@]}"; do
    dir="${ASCEND_DIRS[$i]}"
    num=$((i + 1))

    echo "[$num/$total] 处理: $dir"

    # 检查是否已存在
    if [ -d "$dir/ASCEND_PROFILER_OUTPUT" ]; then
        echo "  ✓ 已存在ASCEND_PROFILER_OUTPUT，跳过"
        ((skipped++))
        ((success++))
        continue
    fi

    # 执行转换
    if python3 -c "import torch_npu; import os; torch_npu.profiler.profiler.analyse(os.path.abspath('$dir'))" 2>/dev/null; then
        # 验证是否生成
        if [ -d "$dir/ASCEND_PROFILER_OUTPUT" ]; then
            echo "  ✓ 转换成功"
            ((success++))
        else
            echo "  ✗ 转换失败（未生成输出）"
            ((failed++))
        fi
    else
        echo "  ✗ 转换失败"
        ((failed++))
    fi
done

# 输出统计
echo "========================================"
echo "转换完成统计:"
echo "  总数: $total"
echo "  成功: $success"
echo "  跳过: $skipped"
echo "  失败: $failed"
echo "========================================"

# 返回退出码
if [ $failed -gt 0 ]; then
    exit 1
else
    exit 0
fi