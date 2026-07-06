#!/usr/bin/env python3
"""
简化版批量转换脚本
快速转换所有_ascend_pt文件夹或单个_ascend_pt文件夹
"""

import os
import glob
import sys


def is_single_ascend_pt_dir(path: str) -> bool:
    """
    检查路径是否是单个_ascend_pt文件夹

    Args:
        path: 路径

    Returns:
        是否是_ascend_pt文件夹
    """
    normalized_path = os.path.normpath(path)
    return normalized_path.endswith("_ascend_pt") and os.path.isdir(normalized_path)


def convert_profile(target_path: str = "."):
    """
    转换指定目录下的所有_ascend_pt文件夹或单个_ascend_pt文件夹

    Args:
        target_path: 目标路径（可以是目录或单个_ascend_pt文件夹）
    """
    # 判断是否是单个_ascend_pt文件夹
    is_single = is_single_ascend_pt_dir(target_path)

    if is_single:
        # 单个文件夹模式
        ascend_dirs = [target_path]
        print(f"单个文件夹转换模式")
        print(f"目标: {target_path}")
    else:
        # 批量转换模式 - 切换到目标目录
        if target_path != ".":
            if not os.path.isdir(target_path):
                print(f"错误：目录不存在 '{target_path}'")
                return
            print(f"批量转换模式")
            print(f"切换到目录: {target_path}")
            os.chdir(target_path)

        # 查找所有_ascend_pt文件夹
        ascend_dirs = glob.glob("*_ascend_pt")

        if not ascend_dirs:
            print("未找到任何_ascend_pt文件夹")
            return

    print(f"找到 {len(ascend_dirs)} 个_ascend_pt文件夹")
    print("-" * 60)

    # 导入torch_npu
    try:
        import torch_npu
    except ImportError:
        print("错误：未安装torch_npu，请在NPU环境中运行")
        return

    # 逐个转换
    success_count = 0
    failed_count = 0

    for i, dir_path in enumerate(ascend_dirs, 1):
        print(f"[{i}/{len(ascend_dirs)}] 正在处理: {dir_path}")

        # 检查是否已存在
        output_path = os.path.join(dir_path, "ASCEND_PROFILER_OUTPUT")
        if os.path.exists(output_path):
            print(f"  ✓ 已存在ASCEND_PROFILER_OUTPUT，跳过")
            success_count += 1
            continue

        try:
            # 执行转换
            abs_path = os.path.abspath(dir_path)
            torch_npu.profiler.profiler.analyse(abs_path)

            # 验证
            if os.path.exists(output_path):
                print(f"  ✓ 转换成功")
                success_count += 1
            else:
                print(f"  ✗ 转换失败")
                failed_count += 1
        except Exception as e:
            print(f"  ✗ 错误: {e}")
            failed_count += 1

    # 输出统计
    print("-" * 60)
    print(f"完成！成功: {success_count}, 失败: {failed_count}")


def main():
    """主函数"""
    # 解析参数
    if len(sys.argv) > 1:
        target_path = sys.argv[1]
    else:
        target_path = "."

    # 显示帮助信息
    if target_path in ["-h", "--help", "help"]:
        print("使用方法:")
        print("  python simple_convert.py [目录路径|_ascend_pt文件夹路径]")
        print("")
        print("示例:")
        print("  python simple_convert.py                    # 批量转换当前目录")
        print("  python simple_convert.py /path/to/profile   # 批量转换指定目录")
        print("  python simple_convert.py /path/to/xxx_ascend_pt  # 转换单个文件夹")
        print("  python simple_convert.py --help             # 显示帮助")
        return

    convert_profile(target_path)


if __name__ == "__main__":
    main()