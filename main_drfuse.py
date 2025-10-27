import os
import time
import argparse
import logging
import yaml
import copy
import pandas as pd
from openpyxl import load_workbook

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from datetime import datetime
from pathlib import Path
import openpyxl

from dataset import *
from model import *
from model.drfuse_trainer import DrFuseLoss
from utils.training_utils import set_seed, init_logging, log, format_float_list, to_cuda
from utils.evaluate import evaluate_model, evaluate_mimic4_tasks, find_optimal_threshold
from utils.DotDict import DotDict

logger = logging.getLogger()

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="DrFuse模型的MIMIC-IV训练与评估")
    
    # 基本参数
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--config_name", type=str, default="DrFuse", help="配置名称")
    parser.add_argument("--mode", type=str, default="train_test", choices=["train_test", "test"], help="运行模式")
    
    # 可覆盖的配置参数
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--architecture", type=str, help="模型类名")
    parser.add_argument("--hidden_dim", type=int, help="隐藏层维度")
    parser.add_argument("--learning_rate", type=float, help="学习率")
    parser.add_argument("--num_epochs", type=int, help="训练周期数")
    parser.add_argument("--seed", type=int, help="随机种子")
    parser.add_argument("--device", type=str, help="训练设备")
    parser.add_argument("--save_dir", type=str, help="保存目录")
    parser.add_argument("--experiment_name", type=str, help="实验名称")
    
    # 数据模拟参数
    parser.add_argument("--data_amount_percentage", type=float, help="数据量使用比例 (0, 1]")
    parser.add_argument("--data_feature_missing_percentage", type=float, help="特征缺失比例 [0, 1)")
    parser.add_argument("--data_modality_missing_percentage", type=float, help="模态缺失比例 [0, 1)")
    parser.add_argument("--simulation_seed", type=int, help="模拟实验随机种子")
    
    return parser.parse_args()

def get_config():
    """加载并处理配置"""
    args = parse_args()
    
    # 加载配置文件
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)[args.config_name]
    
    # 将命令行参数覆盖配置文件
    arg_dict = vars(args)
    
    # 定义映射关系
    arg_mapping = {
        "batch_size": ["data", "batch_size"],
        "architecture": ["model", "architecture"],
        "hidden_dim": ["model", "hidden_dim"],
        "learning_rate": ["run", "learning_rate"],
        "num_epochs": ["run", "num_epochs"],
        "seed": ["run", "seed"],
        "device": ["run", "device"],
        "save_dir": ["run", "save_dir"],
        "experiment_name": ["run", "experiment_name"],
        "mode": ["run", "mode"],
        # 数据模拟参数
        "data_amount_percentage": ["data", "data_amount_percentage"],
        "data_feature_missing_percentage": ["data", "data_feature_missing_percentage"],
        "data_modality_missing_percentage": ["data", "data_modality_missing_percentage"],
        "simulation_seed": ["data", "simulation_seed"]
    }
    
    # 根据映射关系更新配置
    for arg_name, path in arg_mapping.items():
        if arg_dict[arg_name] is not None:
            # 逐层访问字典
            target = config
            for i, key in enumerate(path[:-1]):
                target = target[key]
            # 设置最终值
            target[path[-1]] = arg_dict[arg_name]
    
    # 转换为DotDict
    config = DotDict(config)
    
    # 将config_name添加到配置对象中
    config.config_name = args.config_name
    
    # 从配置获取运行模式
    mode = args.mode if args.mode is not None else config.run.mode
    
    return config, mode

def get_optimizer(model, args):
    """根据配置创建优化器"""
    optim_name = args.run.optimizer.lower()
    lr = float(args.run.learning_rate)
    weight_decay = float(args.run.weight_decay)
    
    if optim_name == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optim_name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optim_name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"不支持的优化器: {optim_name}")

def get_scheduler(optimizer, args, train_loader=None):
    """根据配置创建学习率调度器"""
    scheduler_name = args.run.scheduler.lower() if hasattr(args.run, 'scheduler') else "none"
    
    if scheduler_name == "reduce_on_plateau" or scheduler_name == "reducelronplateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.7,
            patience=30,
            min_lr=1e-5,
            verbose=True
        )
    elif scheduler_name == "cosine_annealing_warm_restarts" or scheduler_name == "cosineannealingwarmrestarts":
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=20,
            T_mult=2,
            eta_min=1e-5
        )
    elif scheduler_name == "one_cycle_lr" or scheduler_name == "onecyclelr":
        steps_per_epoch = len(train_loader) 
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=args.run.learning_rate,
            epochs=args.run.num_epochs,
            steps_per_epoch=steps_per_epoch
        )
    elif scheduler_name == "none" or not scheduler_name:
        return None
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_name}")

def create_experiment_dir(args):
    """创建实验目录"""
    base_dir = args.run.save_dir
    dataset_name = args.data.dataset
    architecture = args.model.architecture
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 获取数据模拟参数并格式化为model_id后缀
    data_amount_percentage = getattr(args.data, 'data_amount_percentage', 1.0)
    data_feature_missing_percentage = getattr(args.data, 'data_feature_missing_percentage', 0.0)
    data_modality_missing_percentage = getattr(args.data, 'data_modality_missing_percentage', 0.0)
    
    # 将参数转换为两位数字格式 (0.0->00, 0.5->05, 1.0->10)
    dm_str = f"{int(data_amount_percentage * 10):02d}"
    fm_str = f"{int(data_feature_missing_percentage * 10):02d}"
    mm_str = f"{int(data_modality_missing_percentage * 10):02d}"
    
    # 创建实验目录
    # model_id = f"{dataset_name}_{args.config_name}_{architecture}_{timestamp}"
    model_id = f"{dataset_name}_{args.config_name}_{architecture}_{timestamp}_{args.remark}_dm{dm_str}_fm{fm_str}_mm{mm_str}"
    exp_dir = os.path.join(base_dir, model_id)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 创建子目录
    models_dir = os.path.join(exp_dir, "models")
    plots_dir = os.path.join(exp_dir, "plots")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    return exp_dir, models_dir, plots_dir, model_id

def train_drfuse(args, model, train_loader, val_loader, optimizer, scheduler, exp_dir, device):
    """训练DrFuse模型"""
    # 解析配置
    num_epochs = args.run.num_epochs
    patience = args.run.patience
    eval_every = args.run.eval_every
    clip_grad_norm = args.run.clip_grad_norm
    
    # 设置目录
    models_dir = os.path.join(exp_dir, "models")
    plots_dir = os.path.join(exp_dir, "plots")
    
    # 创建DrFuse特定的损失函数
    loss_fn = DrFuseLoss(args)
    
    # 定义要保存的指标和方向
    save_metrics = {
        "avg_auroc": {
            "best": -float('inf'),
            "direction": "max",
            "epochs_no_improve": 0
        },
        "avg_auprc": {
            "best": -float('inf'),
            "direction": "max",
            "epochs_no_improve": 0
        }
    }
    
    # 同时添加每个具体任务的指标
    tasks = args.run.tasks
    for task in tasks:
        for metric in ["auroc", "auprc"]:
            metric_key = f"{task}_{metric}"
            save_metrics[metric_key] = {
                "best": -float('inf') if metric != "loss" else float('inf'),
                "direction": "max" if metric != "loss" else "min",
                "epochs_no_improve": 0
            }
    
    # 主要监控指标（用于早停）
    primary_metric = args.run.metric_for_best
    
    # 训练循环
    for epoch in range(1, num_epochs + 1):
        # 训练一个epoch
        model.train()
        train_losses = []
        task_losses_epoch = {task: [] for task in args.run.tasks}
        
        start_time = time.time()
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()
            # 移动数据到设备
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
            
            # 前向传播
            outputs = model(batch)
            
            # 计算损失 - DrFuse特定部分
            # 收集所有任务的标签
            task_labels = {}
            for task in tasks:
                task_labels[task] = batch[f"label_{task}"]
            
            # 计算多任务损失
            loss_total, task_losses = loss_fn(outputs, task_labels)
            
            # 反向传播
            loss_total.backward()
            
            # 梯度裁剪
            if clip_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            
            # 更新权重
            optimizer.step()
            
            # 记录损失
            train_losses.append(loss_total.item())
            for task, task_loss in task_losses.items():
                if task.startswith("pred/"):
                    task_name = task.split("/")[1]
                    if task_name in task_losses_epoch:
                        task_losses_epoch[task_name].append(task_loss)
            
            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch}/{num_epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss_total.item():.4f}")
        
        # 计算平均损失
        avg_train_loss = sum(train_losses) / len(train_losses)
        avg_task_losses = {task: sum(losses) / len(losses) if losses else 0 
                           for task, losses in task_losses_epoch.items()}
        
        # 计算训练用时
        epoch_time = time.time() - start_time
        
        # 记录训练信息
        logger.info(f"Epoch [{epoch}/{num_epochs}] 完成, 用时: {epoch_time:.2f}s")
        logger.info(f"训练损失: {avg_train_loss:.4f}")
        for task, avg_loss in avg_task_losses.items():
            logger.info(f"任务 '{task}' 损失: {avg_loss:.4f}")
        
        # 验证
        if epoch % eval_every == 0:
            logger.info("开始验证...")
            val_results = evaluate_mimic4_tasks(
                args,
                model, 
                val_loader, 
                device, 
                plot=False
            )
            
            # 收集所有需要保存的指标
            current_metrics = {}
            
            # 收集平均指标和任务特定指标
            for metric_key in save_metrics.keys():
                # 处理平均指标
                if metric_key.startswith("avg_") and metric_key in val_results["avg_metrics"]:
                    current_metrics[metric_key] = val_results["avg_metrics"][metric_key]
                # 处理任务特定指标
                elif "_" in metric_key:
                    task, metric = metric_key.split("_", 1)
                    if task in val_results["task_metrics"] and metric in val_results["task_metrics"][task]:
                        current_metrics[metric_key] = val_results["task_metrics"][task][metric]
            
            # 检查并保存每个指标的最佳模型
            any_metric_improved = False
            early_stop = True
            
            # 记录所有当前指标
            metrics_log = []
            for metric_key, metric_value in current_metrics.items():
                metrics_log.append(f"{metric_key}: {metric_value:.4f}")
            logger.info(f"验证指标: {', '.join(metrics_log)}")
            
            # 更新和保存最佳模型
            for metric_key, metric_value in current_metrics.items():
                if metric_key in save_metrics:
                    metric_info = save_metrics[metric_key]
                    is_better = False
                    
                    if metric_info["direction"] == "max" and metric_value > metric_info["best"]:
                        is_better = True
                    elif metric_info["direction"] == "min" and metric_value < metric_info["best"]:
                        is_better = True
                    
                    if is_better:
                        # 更新最佳值
                        old_best = metric_info["best"]
                        metric_info["best"] = metric_value
                        metric_info["epochs_no_improve"] = 0
                        
                        # 保存模型
                        model_path = os.path.join(models_dir, f"best_model_{metric_key}.pt")
                        torch.save({
                            'epoch': epoch,
                            'model_state_dict': model.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'val_results': val_results,
                            'config': args.to_dict()
                        }, model_path)
                        
                        logger.info(f"指标 '{metric_key}' 从 {old_best:.4f} 提升到 {metric_value:.4f}, 保存模型到 {model_path}")
                        
                        # 标记有改进
                        any_metric_improved = True
                        
                        # 如果是主要指标，重置早停
                        if metric_key == primary_metric:
                            early_stop = False
                    else:
                        # 增加未改进次数
                        metric_info["epochs_no_improve"] += 1
                        
                        # 如果是主要指标且未改进，可能触发早停
                        if metric_key == primary_metric:
                            logger.info(f"主要指标 '{primary_metric}' 未提升: {metric_info['epochs_no_improve']}/{patience}")
                            if metric_info["epochs_no_improve"] < patience:
                                early_stop = False
            
            # 检查是否应该早停
            if early_stop and primary_metric in save_metrics:
                primary_info = save_metrics[primary_metric]
                if primary_info["epochs_no_improve"] >= patience:
                    logger.info(f"早停触发! 最佳 {primary_metric}: {primary_info['best']:.4f}")
                    break
            
            # 更新学习率调度器
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    # 对于ReduceLROnPlateau，传入验证损失（主要监控指标取反）
                    if primary_metric in current_metrics:
                        primary_value = current_metrics[primary_metric]
                        val_loss = 1.0 - primary_value if save_metrics[primary_metric]["direction"] == "max" else primary_value
                        scheduler.step(val_loss)
                else:
                    scheduler.step()
        elif scheduler is not None and not isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
            # 对于不基于指标的调度器，每个epoch更新
            scheduler.step()
    
    # 训练完成，记录最佳结果
    logger.info("训练完成! 最佳指标:")
    for metric_key, metric_info in save_metrics.items():
        if "best" in metric_info:
            logger.info(f"  {metric_key}: {metric_info['best']:.4f}")
    
    # 返回所有保存的模型路径
    saved_models = {}
    for metric_key in save_metrics.keys():
        model_path = os.path.join(models_dir, f"best_model_{metric_key}.pt")
        if os.path.exists(model_path):
            saved_models[metric_key] = model_path
    
    return saved_models

def test_drfuse(args, model, test_loader, exp_dir, device, metric=None, load_model=True):
    """测试DrFuse模型"""
    # 设置目录
    models_dir = os.path.join(exp_dir, "models")
    plots_dir = os.path.join(exp_dir, "plots")
    
    # 如果需要加载模型
    if load_model:
        if metric is None:
            # 使用主要指标
            metric = args.run.metric_for_best
            
        model_path = os.path.join(models_dir, f"best_model_{metric}.pt")
        
        # 如果指定的指标模型不存在，尝试找其他可用的模型
        if not os.path.exists(model_path):
            model_files = sorted(Path(models_dir).glob("best_model_*.pt"))
            if model_files:
                model_path = str(model_files[0])
                metric = os.path.basename(model_path).replace("best_model_", "").replace(".pt", "")
                logger.info(f"指定的模型不存在，使用找到的模型: {model_path}, 指标: {metric}")
            else:
                raise FileNotFoundError(f"找不到模型文件: {model_path}")
        
        # 加载模型
        logger.info(f"加载模型: {model_path}")
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        
        # 检查是否使用了DataParallel
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint["model_state_dict"])
            
        logger.info(f"加载的模型来自 epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        logger.info("使用传入的模型进行测试，不重新加载权重")
        if metric is None:
            metric = args.run.metric_for_best
    
    # 运行测试评估
    logger.info(f"开始测试{'' if load_model else '传入'}模型...")
    test_results = evaluate_mimic4_tasks(
        args,
        model,
        test_loader,
        device,
        plot=args.run.plot,
        plot_dir=plots_dir,
        bootstrap=True,  # 启用bootstrap评估
        bootstrap_samples=1000,
        seed=args.run.seed
    )
    
    # 记录测试结果到日志
    logger.info(f"\n========== 指标 '{metric}' 的测试结果 ==========")
    
    # 记录任务特定指标
    for task, task_metrics in test_results["task_metrics"].items():
        logger.info(f"\n任务 '{task}' 的测试结果:")
        for metric_name, metric_value in task_metrics.items():
            # 检查metric_value的类型，如果是字典或元组，则特殊处理
            if metric_name == 'bootstrap':
                # 跳过bootstrap字典，因为它已经在evaluate_mimic4_tasks中打印
                continue
            elif isinstance(metric_value, (dict, tuple, list)):
                logger.info(f"  {metric_name}: {metric_value}")
            else:
                # 对于普通数值，使用浮点数格式化
                logger.info(f"  {metric_name}: {metric_value:.4f}")
    
    # 记录平均指标
    logger.info("\n平均指标:")
    for metric_name, metric_value in test_results["avg_metrics"].items():
        # 同样检查类型
        if isinstance(metric_value, (dict, tuple, list)):
            logger.info(f"  {metric_name}: {metric_value}")
        else:
            logger.info(f"  {metric_name}: {metric_value:.4f}")
    
    logger.info("=================================================\n")
    
    return test_results

def export_results_to_excel(args, all_test_results, model_id):
    """将测试结果导出到Excel表格
    
    Args:
        args: 配置参数
        all_test_results: 所有测试结果的字典
    """
    # 创建导出目录
    export_dir = "export"
    os.makedirs(export_dir, exist_ok=True)
    
    # 导出文件路径
    excel_path = os.path.join(export_dir, "test_results_summary_drfuse_d.xlsx")
    
    # 定义固定的内部列名和显示列名映射
    column_name_mapping = {
        "Dataset": "Dataset",
        "Config": "Config",
        "Architecture": "Architecture", 
        "Model ID": "Model ID",
        "Best Metric": "Best Metric",
        # 数据模拟参数列
        "Data Amount": "Data Amount",
        "Feature Missing": "Feature Missing", 
        "Modality Missing": "Modality Missing",
        "Simulation Seed": "Simulation Seed",
    }
    
    # 定义要分析的任务和指标
    tasks = args.run.tasks
    metric_types = ["auroc", "auprc", "minpse"]
    
    # 预定义所有可能的列名（固定表头）
    all_possible_columns = ["Dataset", "Config", "Architecture", "Model ID", "Best Metric", 
                           "Data Amount", "Feature Missing", "Modality Missing", "Simulation Seed"]
    
    # 为任务指标预先创建映射和可能的列
    for task in ["mortality", "longstay", "readmission"]:  # 固定所有可能的任务
        for metric_type in ["auroc", "auprc", "minpse"]:  # 固定所有可能的指标
            internal_col = f"{task}_{metric_type}"
            display_col = f"{task.capitalize()}-{metric_type.upper()}"
            column_name_mapping[internal_col] = display_col
            all_possible_columns.append(internal_col)
    
    # 为平均指标预先创建映射和可能的列
    for metric_type in ["auroc", "auprc", "minpse"]:
        avg_col = f"avg_{metric_type}"
        column_name_mapping[avg_col] = f"AVG-{metric_type.upper()}"
        all_possible_columns.append(avg_col)
    
    # 获取基本信息
    dataset_name = args.data.dataset
    config_name = args.config_name
    architecture = args.model.architecture
    
    # 收集新的测试结果
    all_rows = []
    
    # 获取数据模拟参数
    data_amount_percentage = getattr(args.data, 'data_amount_percentage', 1.0)
    data_feature_missing_percentage = getattr(args.data, 'data_feature_missing_percentage', 0.0)
    data_modality_missing_percentage = getattr(args.data, 'data_modality_missing_percentage', 0.0)
    simulation_seed = getattr(args.data, 'simulation_seed', 42)
    
    for metric_name, results in all_test_results.items():
        # 为每个最佳模型创建一行
        row = {
            "Dataset": dataset_name,
            "Config": config_name,
            "Architecture": architecture,
            "Model ID": model_id,
            "Best Metric": metric_name,
            # 添加数据模拟参数
            "Data Amount": f"{data_amount_percentage:.2f}",
            "Feature Missing": f"{data_feature_missing_percentage:.2f}",
            "Modality Missing": f"{data_modality_missing_percentage:.2f}",
            "Simulation Seed": str(simulation_seed),
        }
        
        # 添加各任务的指标
        for task in tasks:
            if task in results["task_metrics"]:
                task_metrics = results["task_metrics"][task]
                
                # 主要处理bootstrap结果
                if 'bootstrap' in task_metrics:
                    for bs_metric, (mean_val, std_val) in task_metrics['bootstrap'].items():
                        if bs_metric in metric_types:  # 只保留主要指标
                            # 合并mean和std到一个单元格
                            row[f"{task}_{bs_metric}"] = f"{mean_val:.4f}({std_val:.4f})"
        
        # 添加平均指标
        for avg_key, avg_value in results["avg_metrics"].items():
            if not isinstance(avg_value, (dict, tuple, list)):
                row[avg_key] = f"{avg_value:.4f}"
        
        all_rows.append(row)
    
    # 创建新数据的DataFrame
    new_df = pd.DataFrame(all_rows)
    
    # 如果Excel文件已存在，则追加数据
    if os.path.exists(excel_path):
        try:
            # 读取现有数据
            existing_df = pd.read_excel(excel_path)
            
            # 如果现有数据的列名与映射不一致，尝试规范化列名
            mapped_columns = []
            for col in existing_df.columns:
                # 检查是否是显示列名
                internal_col = None
                for k, v in column_name_mapping.items():
                    if v == col:
                        internal_col = k
                        break
                
                if internal_col:
                    mapped_columns.append(internal_col)
                else:
                    # 保留无法映射的列
                    mapped_columns.append(col)
            
            # 应用规范化的列名
            existing_df.columns = mapped_columns
            
            # 合并现有数据和新数据
            combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        except Exception as e:
            logger.warning(f"读取或合并Excel文件时出错: {e}")
            # 如果出错，直接使用新数据
            combined_df = new_df
    else:
        # 如果文件不存在，直接使用新数据
        combined_df = new_df
    
    # 确保所有可能的列都存在于DataFrame中
    for col in all_possible_columns:
        if col not in combined_df.columns:
            combined_df[col] = None
    
    # 重新组织列顺序，把不在预定义列中的列放到最后
    existing_cols = list(combined_df.columns)
    extra_cols = [col for col in existing_cols if col not in all_possible_columns]
    ordered_cols = [col for col in all_possible_columns if col in existing_cols] + extra_cols
    
    # 按照预定义的顺序排列列
    combined_df = combined_df[ordered_cols]
    
    try:
        # 保存到Excel，将内部列名转换为显示列名
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # 准备用于显示的DataFrame
            df_display = combined_df.copy()
            # 将内部列名转换为显示列名
            display_columns = []
            for col in df_display.columns:
                display_columns.append(column_name_mapping.get(col, col))
            df_display.columns = display_columns
            
            # 写入Excel
            df_display.to_excel(writer, index=False, sheet_name="Results")
            
            # 获取工作簿和工作表引用
            workbook = writer.book
            worksheet = writer.sheets["Results"]
            
            # 定义样式
            header_font = openpyxl.styles.Font(bold=True, color="FFFFFF")
            header_fill = openpyxl.styles.PatternFill(start_color="4F81BD", end_color="4F81BD", fill_type="solid")
            header_alignment = openpyxl.styles.Alignment(horizontal="center", vertical="center", wrap_text=True)
            
            # 添加表头样式
            for cell in worksheet[1]:
                cell.font = header_font
                cell.fill = header_fill
                cell.alignment = header_alignment
            
            # 设置列宽
            for idx, column in enumerate(worksheet.columns, 1):
                max_length = 0
                column_letter = openpyxl.utils.get_column_letter(idx)
                for cell in column:
                    try:
                        if len(str(cell.value)) > max_length:
                            max_length = len(str(cell.value))
                    except:
                        pass
                adjusted_width = (max_length + 2) * 1.2
                worksheet.column_dimensions[column_letter].width = min(max(adjusted_width, 10), 30)
            
            # 添加交替行背景色
            for idx, row in enumerate(worksheet.iter_rows(min_row=2), 2):
                if idx % 2 == 0:  # 偶数行
                    for cell in row:
                        cell.fill = openpyxl.styles.PatternFill(start_color="E9EDF1", end_color="E9EDF1", fill_type="solid")
            
            # 冻结表头行
            worksheet.freeze_panes = "A2"
            
            # 对数值列居中对齐
            for idx, col in enumerate(df_display.columns, 1):
                if any(metric in col for metric in ["AUROC", "AUPRC", "MINPSE", "AVG"]):
                    column_letter = openpyxl.utils.get_column_letter(idx)
                    for cell in worksheet[column_letter][1:]:
                        cell.alignment = openpyxl.styles.Alignment(horizontal="center")
        
        logger.info(f"测试结果已导出到: {excel_path}")
    except Exception as e:
        logger.warning(f"保存Excel文件时出错: {e}，使用简单保存方式")
        # 如果openpyxl出错，使用简单的保存方式
        df_display = combined_df.copy()
        display_columns = []
        for col in df_display.columns:
            display_columns.append(column_name_mapping.get(col, col))
        df_display.columns = display_columns
        df_display.to_excel(excel_path, index=False)
        logger.info(f"测试结果已使用简单格式导出到: {excel_path}")
    
    return excel_path

def main():
    """主函数"""
    # 加载配置
    args, mode = get_config()
    
    # 创建实验目录
    exp_dir, models_dir, plots_dir, model_id = create_experiment_dir(args)
    
    # 初始化日志
    init_logging(logger, models_root=exp_dir)
    
    # 记录配置信息
    logger.info("DrFuse模型配置信息:")
    logger.info(yaml.dump(args.to_dict(), default_flow_style=False))
    
    # 设置随机种子
    set_seed(args.run.seed)
    
    # 设置设备
    # 检查CUDA是否可用以及可用的GPU数量
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        logger.info(f"检测到 {num_gpus} 个可用GPU")
        
        if num_gpus > 1:
            use_multi_gpus = True
            logger.info(f"使用多GPU训练: {num_gpus}张GPU")
        else:
            use_multi_gpus = False
            logger.info(f"使用单GPU训练: GPU 0")
        
        device = torch.device("cuda")
    else:
        use_multi_gpus = False
        logger.info("未检测到可用GPU，使用CPU")
        device = torch.device("cpu")
    
    logger.info(f"使用设备: {device}")
    
    # 加载数据集
    logger.info("加载数据集...")
    data_dir = args.data.data_dir
    batch_size = args.data.batch_size
    num_workers = args.data.num_workers
    
    # 动态获取数据集类
    dataset_class_name = args.data.dataset
    logger.info(f"使用数据集类: {dataset_class_name}")
    
    if dataset_class_name in globals():
        DatasetClass = globals()[dataset_class_name]
        
        # 获取模拟实验参数（如果存在）
        data_amount_percentage = getattr(args.data, 'data_amount_percentage')
        data_feature_missing_percentage = getattr(args.data, 'data_feature_missing_percentage')
        data_modality_missing_percentage = getattr(args.data, 'data_modality_missing_percentage')
        simulation_seed = getattr(args.data, 'simulation_seed', 42)
        
        # 记录模拟实验参数
        if (data_amount_percentage < 1.0 or data_feature_missing_percentage > 0.0 or data_modality_missing_percentage > 0.0):
            logger.info("启用数据模拟实验:")
            logger.info(f"  - 数据量比例: {data_amount_percentage}")
            logger.info(f"  - 特征缺失比例: {data_feature_missing_percentage}")
            logger.info(f"  - 模态缺失比例: {data_modality_missing_percentage}")
            logger.info(f"  - 模拟随机种子: {simulation_seed}")
        
        # 创建训练集
        train_dataset = DatasetClass(
            data_dir=data_dir,
            split="train",
            normalize=True,
            use_mask=args.model.use_mask,
            data_amount_percentage=data_amount_percentage,
            data_feature_missing_percentage=data_feature_missing_percentage,
            data_modality_missing_percentage=data_modality_missing_percentage,
            simulation_seed=simulation_seed
        )
        
        # 创建验证集
        val_dataset = DatasetClass(
            data_dir=data_dir,
            split="val",
            normalize=True,
            use_mask=args.model.use_mask,
            data_amount_percentage=data_amount_percentage,
            data_feature_missing_percentage=data_feature_missing_percentage,
            data_modality_missing_percentage=data_modality_missing_percentage,
            simulation_seed=simulation_seed
        )
        
        # 创建测试集
        test_dataset = DatasetClass(
            data_dir=data_dir,
            split="test",
            normalize=True,
            use_mask=args.model.use_mask,
            data_amount_percentage=data_amount_percentage,
            data_feature_missing_percentage=data_feature_missing_percentage,
            data_modality_missing_percentage=data_modality_missing_percentage,
            simulation_seed=simulation_seed
        )
    else:
        raise ValueError(f"数据集类 '{dataset_class_name}' 未定义")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=train_dataset.collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=val_dataset.collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=test_dataset.collate_fn
    )
    
    logger.info(f"训练集大小: {len(train_dataset)}")
    logger.info(f"验证集大小: {len(val_dataset)}")
    logger.info(f"测试集大小: {len(test_dataset)}")
    
    # 获取特征维度
    feature_dims = train_dataset.get_feature_dims()
    logger.info("特征维度:")
    for key, dim in feature_dims.items():
        logger.info(f"  - {key}: {dim}")
    
    # 创建DrFuse模型
    logger.info("创建DrFuse模型...")
    
    # 从配置中获取模型架构
    architecture = args.model.architecture
    logger.info(f"使用模型架构: {architecture}")
    
    # 检查模型类是否存在
    if architecture in globals():
        # 任务标签维度
        label_dims = {task: 1 for task in args.run.tasks}  # 假设所有任务都是二分类
        
        # 实例化模型
        model = globals()[architecture](
            args,
            input_dims=feature_dims,
            hidden_dim=args.model.hidden_dim,
            output_dims=label_dims
        )
    else:
        raise ValueError(f"模型架构 '{architecture}' 未定义")
    
    # 多GPU并行处理
    if use_multi_gpus:
        logger.info("启用数据并行(DataParallel)进行多GPU训练")
        model = nn.DataParallel(model)
    
    # 移动模型到设备
    model = model.to(device)
    logger.info(f"模型参数总量: {sum(p.numel() for p in model.parameters()):,}")
    logger.info(f"模型可训练参数数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 用于保存可用的模型路径
    available_models = {}
    
    # 训练模式
    if mode in ["train", "train_test"]:
        # 创建优化器
        optimizer = get_optimizer(model, args)
        
        # 创建学习率调度器，传入train_loader
        scheduler = get_scheduler(optimizer, args, train_loader)
        
        # DrFuse特定的训练
        logger.info("开始训练DrFuse模型...")
        available_models = train_drfuse(
            args=args,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            exp_dir=exp_dir,
            device=device
        )
        
        # 显示所有已保存的模型
        logger.info("训练结束! 已保存的最佳模型:")
        for metric, model_path in available_models.items():
            logger.info(f"  指标 '{metric}': {model_path}")
    
    # 测试模式
    if mode in ["test", "train_test"]:
        # 在测试模式下查找可用的模型
        if mode == "test" or not available_models:
            model_files = sorted(Path(models_dir).glob("best_model_*.pt"))
            if model_files:
                for model_path in model_files:
                    model_name = os.path.basename(model_path)
                    metric = model_name.replace("best_model_", "").replace(".pt", "")
                    available_models[metric] = str(model_path)
        
        # 没有找到任何模型
        if not available_models:
            logger.info("没有找到任何可用的模型进行测试")
            return

        # 筛选只保留avg开头的平均指标模型
        avg_models = {}
        for metric, model_path in available_models.items():
            if metric.startswith("avg_"):
                avg_models[metric] = model_path
        
        # 如果没有找到平均指标模型，但有配置的主要指标模型，使用它
        if not avg_models and args.run.metric_for_best in available_models:
            metric = args.run.metric_for_best
            avg_models[metric] = available_models[metric]
            logger.info(f"未找到平均指标模型，使用配置的主要指标 '{metric}' 模型")
        
        # 如果仍然没有找到合适的模型，但是在单任务训练模式下，使用任何可用模型
        if not avg_models and len(args.run.tasks) == 1:
            # 单任务模式，使用任何可用模型
            metric, model_path = next(iter(available_models.items()))
            avg_models[metric] = model_path
            logger.info(f"单任务训练模式，使用可用模型 '{metric}'")
            
        # 最终检查
        if not avg_models:
            logger.info("未找到平均指标模型，测试所有可用模型")
            avg_models = available_models
        
        # 测试选定的模型
        logger.info(f"找到 {len(avg_models)} 个模型进行测试")
        
        all_test_results = {}
        for metric, model_path in avg_models.items():
            logger.info(f"\n测试指标 '{metric}' 的最佳模型")
            
            # 加载模型
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
            
            # 处理DataParallel和非DataParallel模型加载
            if use_multi_gpus and not any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
                # 单GPU保存的模型加载到多GPU
                model = nn.DataParallel(model)
                model.load_state_dict({f"module.{k}": v for k, v in checkpoint["model_state_dict"].items()})
            elif not use_multi_gpus and any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
                # 多GPU保存的模型加载到单GPU
                model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint["model_state_dict"].items()})
            else:
                # 正常加载
                model.load_state_dict(checkpoint["model_state_dict"])
                
            logger.info(f"加载模型: {model_path}, 来自 epoch {checkpoint.get('epoch', 'unknown')}")
            
            # 测试模型 - 使用DrFuse特定的测试函数
            test_results = test_drfuse(
                args=args,
                model=model,
                test_loader=test_loader,
                exp_dir=exp_dir,
                device=device,
                metric=metric,
                load_model=False  # 已经加载了模型，不需要再次加载
            )
            
            all_test_results[metric] = test_results
        
        # 总结所有测试结果
        logger.info("\n\n================ 所有测试结果总结 ================")
        
        # 收集所有任务的各个指标
        task_metrics_summary = {task: {} for task in args.run.tasks}
        avg_metrics_summary = {}
        
        for metric, results in all_test_results.items():
            # 收集任务特定指标
            for task, task_metrics in results["task_metrics"].items():
                if task in task_metrics_summary:
                    for metric_name, value in task_metrics.items():
                        if metric_name not in task_metrics_summary[task]:
                            task_metrics_summary[task][metric_name] = []
                        task_metrics_summary[task][metric_name].append((metric, value))
            
            # 收集平均指标
            for avg_metric, value in results["avg_metrics"].items():
                if avg_metric not in avg_metrics_summary:
                    avg_metrics_summary[avg_metric] = []
                avg_metrics_summary[avg_metric].append((metric, value))
        
        # 打印各任务在不同模型下的最佳表现
        logger.info("\n各任务在不同模型下的最佳表现:")
        for task, metrics in task_metrics_summary.items():
            logger.info(f"\n任务 '{task}':")
            for metric_name, values in metrics.items():
                # 找出最佳值
                if values:
                    if metric_name in ["auroc", "auprc", "minpse"]:  # 假定这些指标是越大越好
                        best_value = max(values, key=lambda x: x[1])
                        logger.info(f"  最佳 {metric_name}: {best_value[1]:.4f} (模型: {best_value[0]})")
        
        # 打印平均指标在不同模型下的最佳表现
        logger.info("\n平均指标在不同模型下的最佳表现:")
        for avg_metric, values in avg_metrics_summary.items():
            if values:
                best_value = max(values, key=lambda x: x[1])
                logger.info(f"  最佳 {avg_metric}: {best_value[1]:.4f} (模型: {best_value[0]})")
        
        logger.info("\n==================================================")
        
        # 导出结果到Excel
        logger.info("将测试结果导出到Excel...")
        excel_path = export_results_to_excel(args, all_test_results, model_id)
        logger.info(f"测试结果已成功导出到: {excel_path}")
    
    logger.info(f"实验完成! 结果保存在: {exp_dir}")

if __name__ == "__main__":
    main() 