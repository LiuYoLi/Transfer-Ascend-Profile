#!/usr/bin/env python3
"""
批量转换Ascend Profiler数据
遍历所有以_ascend_pt结尾的文件夹，并生成ASCEND_PROFILER_OUTPUT内容
"""

import os
import glob
import logging
from pathlib import Path
from typing import List, Optional
import argparse

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('profiler_conversion.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def find_ascend_pt_dirs(base_dir: str = ".") -> List[str]:
    """
    查找所有以_ascend_pt结尾的文件夹

    Args:
        base_dir: 基础搜索目录

    Returns:
        以_ascend_pt结尾的文件夹路径列表
    """
    pattern = os.path.join(base_dir, "*_ascend_pt")
    dirs = glob.glob(pattern)
    logger.info(f"找到 {len(dirs)} 个_ascend_pt文件夹")
    return sorted(dirs)


def is_single_ascend_pt_dir(path: str) -> bool:
    """
    检查路径是否是单个_ascend_pt文件夹

    Args:
        path: 路径

    Returns:
        是否是_ascend_pt文件夹
    """
    # 规范化路径，去除可能的斜杠
    normalized_path = os.path.normpath(path)
    # 检查是否以_ascend_pt结尾且是目录
    return normalized_path.endswith("_ascend_pt") and os.path.isdir(normalized_path)


def check_ascend_profiler_output(dir_path: str) -> bool:
    """
    检查文件夹中是否已存在ASCEND_PROFILER_OUTPUT

    Args:
        dir_path: 文件夹路径

    Returns:
        是否存在ASCEND_PROFILER_OUTPUT
    """
    output_path = os.path.join(dir_path, "ASCEND_PROFILER_OUTPUT")
    return os.path.exists(output_path)


def convert_single_dir(dir_path: str, skip_existing: bool = True) -> bool:
    """
    转换单个_ascend_pt文件夹

    Args:
        dir_path: 文件夹路径
        skip_existing: 是否跳过已存在ASCEND_PROFILER_OUTPUT的文件夹

    Returns:
        转换是否成功
    """
    try:
        # 检查是否已存在输出
        if skip_existing and check_ascend_profiler_output(dir_path):
            logger.info(f"[跳过] {dir_path} - ASCEND_PROFILER_OUTPUT已存在")
            return True

        logger.info(f"[开始处理] {dir_path}")

        # 导入torch_npu
        import torch_npu

        # 获取绝对路径
        abs_path = os.path.abspath(dir_path)

        # 执行转换
        torch_npu.profiler.profiler.analyse(abs_path)

        # 验证输出是否生成
        if check_ascend_profiler_output(dir_path):
            logger.info(f"[成功] {dir_path} - ASCEND_PROFILER_OUTPUT生成完成")
            return True
        else:
            logger.warning(f"[警告] {dir_path} - 转换执行但未检测到ASCEND_PROFILER_OUTPUT")
            return False

    except ImportError as e:
        logger.error(f"[错误] 无法导入torch_npu，请确保在NPU环境中运行: {e}")
        raise
    except Exception as e:
        logger.error(f"[失败] {dir_path} - 转换失败: {e}")
        return False


def convert_batch(
    base_dir: str = ".",
    skip_existing: bool = True,
    is_single_dir: bool = False
) -> dict:
    """
    批量转换所有_ascend_pt文件夹或转换单个_ascend_pt文件夹

    Args:
        base_dir: 基础搜索目录或单个_ascend_pt文件夹路径
        skip_existing: 是否跳过已存在ASCEND_PROFILER_OUTPUT的文件夹
        is_single_dir: 是否是单个_ascend_pt文件夹转换模式

    Returns:
        转换结果统计

    Note:
        torch_npu.profiler.profiler.analyse()内部使用线程池，
        因此使用顺序处理模式以避免线程冲突

        数据量大时，单个文件夹解析可能需要30+分钟，这是正常现象
    """
    results = {
        "total": 0,
        "success": 0,
        "failed": 0,
        "skipped": 0,
        "details": []
    }

    # 确定要处理的文件夹列表
    if is_single_dir:
        # 单个_ascend_pt文件夹模式
        if not os.path.isdir(base_dir):
            logger.error(f"错误：目录不存在 '{base_dir}'")
            return results

        dirs = [base_dir]
        logger.info(f"单个文件夹转换模式：{base_dir}")
    else:
        # 批量转换模式
        dirs = find_ascend_pt_dirs(base_dir)

        if not dirs:
            logger.warning(f"未找到任何_ascend_pt文件夹在 '{base_dir}'")
            return results

    results["total"] = len(dirs)

    # 顺序处理
    for i, dir_path in enumerate(dirs, 1):
        logger.info(f"进度: {i}/{len(dirs)}")
        try:
            success = convert_single_dir(dir_path, skip_existing)
            if success:
                results["success"] += 1
            else:
                results["failed"] += 1
            results["details"].append({
                "dir": dir_path,
                "success": success
            })
        except Exception as e:
            logger.error(f"处理{dir_path}时发生异常: {e}")
            results["failed"] += 1
            results["details"].append({
                "dir": dir_path,
                "success": False,
                "error": str(e)
            })

    # 输出统计信息
    logger.info("=" * 60)
    logger.info("转换完成统计:")
    logger.info(f"  总数: {results['total']}")
    logger.info(f"  成功: {results['success']}")
    logger.info(f"  失败: {results['failed']}")
    logger.info("=" * 60)

    return results


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="批量转换Ascend Profiler数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 转换当前目录下所有_ascend_pt文件夹
  python batch_convert_ascend_profiler.py

  # 转换指定目录下的所有_ascend_pt文件夹
  python batch_convert_ascend_profiler.py /path/to/profiler/data

  # 转换单个_ascend_pt文件夹
  python batch_convert_ascend_profiler.py /path/to/xxx_ascend_pt

  # 强制重新转换
  python batch_convert_ascend_profiler.py --no-skip

注意:
  - 如果路径以_ascend_pt结尾，将只转换该单个文件夹
  - 如果路径是普通目录，将批量转换该目录下所有_ascend_pt文件夹
  - torch_npu.profiler内部使用线程池，脚本采用顺序处理模式
        """
    )

    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="要转换的目录路径或单个_ascend_pt文件夹路径（可选，默认当前目录）"
    )
    parser.add_argument(
        "--base-dir",
        default=None,
        help="基础搜索目录（默认：当前目录）"
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="不跳过已存在ASCEND_PROFILER_OUTPUT的文件夹"
    )

    args = parser.parse_args()

    # 确定目标路径（位置参数优先，然后是--base-dir，最后是当前目录）
    target_path = args.path if args.path else (args.base_dir if args.base_dir else ".")

    # 检查是否在NPU环境中
    try:
        import torch_npu
        logger.info("检测到torch_npu环境")
    except ImportError:
        logger.error("错误：未检测到torch_npu，请在NPU环境中运行此脚本")
        logger.error("提示：确保已安装torch_npu并正确配置环境")
        return 1

    # 判断是否是单个_ascend_pt文件夹
    is_single = is_single_ascend_pt_dir(target_path)

    if is_single:
        logger.info(f"检测到单个_ascend_pt文件夹：{target_path}")
        logger.info("将只转换该文件夹")
    else:
        logger.info(f"检测到目录：{target_path}")
        logger.info("将批量转换该目录下的所有_ascend_pt文件夹")

    # 执行转换
    results = convert_batch(
        base_dir=target_path,
        skip_existing=not args.no_skip,
        is_single_dir=is_single
    )

    # 返回退出码
    return 0 if results["failed"] == 0 else 1


if __name__ == "__main__":
    exit(main())