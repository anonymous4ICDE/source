#!/usr/bin/env python3
"""
模型文件检查和修复工具

用于检查PyTorch模型文件的完整性，识别损坏的文件，并提供修复建议。
"""

import os
import sys
import argparse
import torch
import logging
from pathlib import Path
from typing import List, Dict, Tuple


def setup_logging(level=logging.INFO):
    """设置日志"""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def check_model_file(model_path: str, logger=None) -> Tuple[bool, str, Dict]:
    """
    检查单个模型文件的完整性
    
    Args:
        model_path: 模型文件路径
        logger: 日志记录器
        
    Returns:
        (is_valid, error_message, file_info)
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    file_info = {
        'path': model_path,
        'exists': False,
        'size_gb': 0,
        'readable': False,
        'has_model_state': False,
        'num_parameters': 0,
        'error': None
    }
    
    try:
        # 检查文件是否存在
        if not os.path.exists(model_path):
            return False, f"文件不存在: {model_path}", file_info
        
        file_info['exists'] = True
        
        # 检查文件大小
        file_size = os.path.getsize(model_path)
        file_info['size_gb'] = file_size / (1024**3)
        
        if file_size == 0:
            return False, f"文件为空: {model_path}", file_info
        
        # 尝试加载文件
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            file_info['readable'] = True
        except Exception as e:
            error_msg = f"无法读取文件 {model_path}: {str(e)}"
            file_info['error'] = str(e)
            return False, error_msg, file_info
        
        # 检查必要字段
        if not isinstance(checkpoint, dict):
            return False, f"文件格式错误，不是字典: {model_path}", file_info
        
        if 'model_state_dict' not in checkpoint:
            return False, f"缺少model_state_dict字段: {model_path}", file_info
        
        file_info['has_model_state'] = True
        
        # 检查模型状态字典
        model_state = checkpoint['model_state_dict']
        if not isinstance(model_state, dict):
            return False, f"model_state_dict不是字典: {model_path}", file_info
        
        if len(model_state) == 0:
            return False, f"model_state_dict为空: {model_path}", file_info
        
        # 计算参数数量
        total_params = 0
        for param_name, param_tensor in model_state.items():
            if isinstance(param_tensor, torch.Tensor):
                total_params += param_tensor.numel()
        
        file_info['num_parameters'] = total_params
        
        logger.info(f"✅ 文件完整: {model_path} ({file_info['size_gb']:.2f} GB, {total_params:,} 参数)")
        return True, "文件完整", file_info
        
    except Exception as e:
        error_msg = f"检查文件时出错 {model_path}: {str(e)}"
        file_info['error'] = str(e)
        return False, error_msg, file_info


def check_models_in_directory(directory: str, pattern: str = "*.pt", logger=None) -> Tuple[List[Dict], List[Dict]]:
    """
    检查目录中所有模型文件
    
    Args:
        directory: 目录路径
        pattern: 文件匹配模式
        logger: 日志记录器
        
    Returns:
        (valid_files, invalid_files)
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    directory_path = Path(directory)
    if not directory_path.exists():
        logger.error(f"目录不存在: {directory}")
        return [], []
    
    model_files = list(directory_path.glob(pattern))
    if not model_files:
        logger.warning(f"目录中没有找到匹配 {pattern} 的文件: {directory}")
        return [], []
    
    logger.info(f"在 {directory} 中找到 {len(model_files)} 个模型文件")
    
    valid_files = []
    invalid_files = []
    
    for model_file in model_files:
        is_valid, error_msg, file_info = check_model_file(str(model_file), logger)
        
        if is_valid:
            valid_files.append(file_info)
        else:
            file_info['error_message'] = error_msg
            invalid_files.append(file_info)
            logger.error(f"❌ {error_msg}")
    
    return valid_files, invalid_files


def clean_invalid_files(invalid_files: List[Dict], confirm: bool = True, logger=None) -> int:
    """
    清理无效的模型文件
    
    Args:
        invalid_files: 无效文件列表
        confirm: 是否需要确认
        logger: 日志记录器
        
    Returns:
        删除的文件数量
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    if not invalid_files:
        logger.info("没有需要清理的无效文件")
        return 0
    
    logger.info(f"发现 {len(invalid_files)} 个无效文件:")
    for file_info in invalid_files:
        logger.info(f"  - {file_info['path']} ({file_info.get('size_gb', 0):.2f} GB): {file_info.get('error_message', 'Unknown error')}")
    
    if confirm:
        response = input(f"\n是否删除这 {len(invalid_files)} 个无效文件? (y/N): ")
        if response.lower() not in ['y', 'yes']:
            logger.info("取消删除操作")
            return 0
    
    deleted_count = 0
    for file_info in invalid_files:
        try:
            if file_info['exists']:
                os.remove(file_info['path'])
                logger.info(f"✅ 已删除: {file_info['path']}")
                deleted_count += 1
        except Exception as e:
            logger.error(f"❌ 删除失败 {file_info['path']}: {e}")
    
    logger.info(f"成功删除 {deleted_count} 个无效文件")
    return deleted_count


def print_summary(valid_files: List[Dict], invalid_files: List[Dict], logger=None):
    """打印检查结果摘要"""
    if logger is None:
        logger = logging.getLogger(__name__)
    
    total_files = len(valid_files) + len(invalid_files)
    valid_count = len(valid_files)
    invalid_count = len(invalid_files)
    
    logger.info(f"\n{'='*50}")
    logger.info(f"检查结果摘要:")
    logger.info(f"  总文件数: {total_files}")
    logger.info(f"  有效文件: {valid_count}")
    logger.info(f"  无效文件: {invalid_count}")
    
    if valid_files:
        total_size = sum(f['size_gb'] for f in valid_files)
        total_params = sum(f['num_parameters'] for f in valid_files)
        logger.info(f"  有效文件总大小: {total_size:.2f} GB")
        logger.info(f"  有效文件总参数: {total_params:,}")
    
    if invalid_files:
        logger.info(f"\n无效文件详情:")
        for file_info in invalid_files:
            logger.info(f"  - {file_info['path']}: {file_info.get('error_message', 'Unknown error')}")
    
    logger.info(f"{'='*50}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="检查PyTorch模型文件完整性")
    parser.add_argument("directory", help="包含模型文件的目录")
    parser.add_argument("--pattern", default="*.pt", help="文件匹配模式 (默认: *.pt)")
    parser.add_argument("--clean", action="store_true", help="自动删除无效文件")
    parser.add_argument("--no-confirm", action="store_true", help="删除时不需要确认")
    parser.add_argument("--verbose", action="store_true", help="详细输出")
    
    args = parser.parse_args()
    
    # 设置日志级别
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logger = setup_logging(log_level)
    
    logger.info(f"开始检查目录: {args.directory}")
    logger.info(f"文件模式: {args.pattern}")
    
    # 检查模型文件
    valid_files, invalid_files = check_models_in_directory(
        args.directory, 
        args.pattern, 
        logger
    )
    
    # 打印摘要
    print_summary(valid_files, invalid_files, logger)
    
    # 清理无效文件
    if args.clean and invalid_files:
        clean_invalid_files(
            invalid_files, 
            confirm=not args.no_confirm, 
            logger=logger
        )
    elif invalid_files:
        logger.info(f"\n提示: 使用 --clean 参数可以自动删除无效文件")
    
    # 返回适当的退出码
    return 0 if not invalid_files else 1


if __name__ == "__main__":
    sys.exit(main()) 