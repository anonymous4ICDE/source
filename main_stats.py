import os
import time
import argparse
import logging
import yaml
import copy
import pandas as pd
from openpyxl import load_workbook

# 设置多进程启动模式为 'spawn'，避免 DataLoader worker 进程复制整个内存
# 必须在导入 torch 之前设置
# import torch.multiprocessing as mp
# try:
#     mp.set_start_method('spawn', force=True)
# except RuntimeError:
#     pass  # 已经设置过了

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.amp import autocast, GradScaler
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import openpyxl


from dataset import *
from model import *
from utils.training_utils import set_seed, init_logging, log, format_float_list, to_cuda
from utils.evaluate import evaluate_model, evaluate_mimic4_tasks, find_optimal_threshold
from utils.DotDict import DotDict
from utils.computational_cost import (
    ComputationalCostAnalyzer, 
    count_parameters, 
    count_encoder_parameters,
    print_computational_cost_summary
)
from utils.computational_cost import (
    GPUMemoryMonitor, 
    TrainingTimeTracker, 
    InferenceLatencyTracker,
    count_parameters,
    count_encoder_parameters,
    analyze_modality_scaling,
    analyze_feature_scaling,
    generate_computational_cost_report,
    print_computational_cost_summary
)


os.environ["TOKENIZERS_PARALLELISM"] = "true"

logger = logging.getLogger()

# torch.autograd.set_detect_anomaly(True)

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="多模态MIMIC-IV训练与评估")
    
    # 基本参数
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--config_name", type=str, default="default", help="配置名称")
    parser.add_argument("--mode", type=str, default="train_test", choices=["train_test", "test" ], help="运行模式")
    
    # DDP相关参数
    parser.add_argument("--use_ddp", action="store_true", help="使用DistributedDataParallel而不是DataParallel")
    parser.add_argument("--local_rank", type=int, default=-1, help="DDP本地rank")
    
    # 调试参数
    parser.add_argument("--debug", action="store_true", help="启用调试模式：只训练几个batch")
    parser.add_argument("--debug_batches", type=int, default=2, help="调试模式下每个epoch训练的batch数")
    parser.add_argument("--debug_epochs", type=int, default=1, help="调试模式下的epoch数")
    
    # 可覆盖的配置参数
    
    parser.add_argument("--batch_size", type=int, help="批次大小")
    parser.add_argument("--architecture", type=str, help="模型类名")
    
    # 数据模拟参数
    parser.add_argument("--data_amount_percentage", type=float, help="数据量使用比例 (0, 1]")
    parser.add_argument("--data_feature_missing_percentage", type=float, help="特征缺失比例 [0, 1)")
    parser.add_argument("--data_modality_missing_percentage", type=float, help="模态缺失比例 [0, 1)")
    parser.add_argument("--hidden_dim", type=int, help="隐藏层维度")
    parser.add_argument("--learning_rate", type=float, help="学习率")
    parser.add_argument("--num_epochs", type=int, help="训练周期数")
    parser.add_argument("--seed", type=int, help="随机种子")
    parser.add_argument("--device", type=str, help="训练设备")
    parser.add_argument("--save_dir", type=str, help="保存目录")
    parser.add_argument("--experiment_name", type=str, help="实验名称")
    
    # 性能优化参数
    parser.add_argument("--use_torch_compile", type=lambda x: x.lower() in ['true', '1', 'yes'], help="启用torch.compile优化")
    parser.add_argument("--compile_mode", type=str, choices=["default", "reduce-overhead", "max-autotune"], help="torch.compile模式")
    parser.add_argument("--compile_backend", type=str, choices=["inductor", "aot_eager", "cudagraphs"], help="torch.compile后端")
    
    return parser.parse_args()


def setup_ddp():
    """初始化分布式训练"""
    # 设置NCCL超时时间 - 大幅增加超时时间以应对复杂评估
    # os.environ['NCCL_TIMEOUT'] = '3600'  # 1小时超时
    # os.environ['NCCL_BLOCKING_WAIT'] = '1'
    # os.environ['NCCL_ASYNC_ERROR_HANDLING'] = '1'  # 异步错误处理
    # os.environ['NCCL_DEBUG'] = 'WARN'  # 减少日志输出，避免干扰
    
    # # 优化NCCL性能和稳定性
    # os.environ['NCCL_IB_DISABLE'] = '1'  # 禁用InfiniBand，使用以太网
    # os.environ['NCCL_SOCKET_IFNAME'] = 'lo'  # 使用本地回环接口
    # os.environ['NCCL_P2P_DISABLE'] = '1'  # 禁用P2P，强制使用主机内存
    # os.environ['NCCL_TREE_THRESHOLD'] = '0'  # 强制使用树算法而不是环算法
    # os.environ['NCCL_ALGO'] = 'Tree'  # 明确指定使用树算法
    
    # # 新增稳定性设置
    # os.environ['NCCL_BUFFSIZE'] = '16777216'  # 16MB缓冲区
    # os.environ['NCCL_NTHREADS'] = '16'  # 线程数
    # os.environ['NCCL_MAX_NCHANNELS'] = '16'  # 最大通道数
    # os.environ['NCCL_MIN_NCHANNELS'] = '4'   # 最小通道数
    # os.environ['NCCL_NSOCKS_PERTHREAD'] = '4'  # 每线程socket数
    # os.environ['NCCL_SOCKET_NTHREADS'] = '4'   # socket线程数
    # os.environ['NCCL_CHECKS_DISABLE'] = '1'    # 禁用检查以提高性能
    
    # 获取环境变量
    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    
    print(f"[Rank {rank}] 初始化DDP: world_size={world_size}, local_rank={local_rank}")
    
    # 初始化进程组 - 增加超时时间
    try:
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(seconds=3600)  # 设置PyTorch分布式超时为2小时
        )
        print(f"[Rank {rank}] DDP进程组初始化成功")
    except Exception as e:
        print(f"[Rank {rank}] DDP初始化失败: {e}")
        raise
    
    # 设置当前设备
    torch.cuda.set_device(local_rank)
    print(f"[Rank {rank}] 设置CUDA设备: {local_rank}")
    
    return rank, world_size, local_rank


def cleanup_ddp():
    """清理DDP环境"""
    if dist.is_initialized():
        dist.destroy_process_group()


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
        "use_torch_compile": ["run", "use_torch_compile"],
        "compile_mode": ["run", "compile_mode"],
        "compile_backend": ["run", "compile_backend"],
        # 数据模拟参数
        "data_amount_percentage": ["data", "data_amount_percentage"],
        "data_feature_missing_percentage": ["data", "data_feature_missing_percentage"],
        "data_modality_missing_percentage": ["data", "data_modality_missing_percentage"],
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
    lr = float(args.run.learning_rate)  # 确保学习率是浮点数
    weight_decay = float(args.run.weight_decay)  # 确保权重衰减是浮点数
    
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
            factor=0.7,  # 不要太激进，降低幅度小一些
            patience=30,  # 数据少，可以等久一点
            min_lr=1e-5,
            verbose=True
        )
    elif scheduler_name == "cosine_annealing_warm_restarts" or scheduler_name == "cosineannealingwarmrestarts":
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=10,  # 第一次重启的周期
            T_mult=2,  # 每次重启后周期翻倍
            eta_min=1e-5  # 最小学习率
        )
    elif scheduler_name == "one_cycle_lr" or scheduler_name == "onecyclelr":
        # 使用实际的训练批次数量
        steps_per_epoch = len(train_loader) 
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=float(args.run.learning_rate),
            epochs=int(args.run.num_epochs),
            steps_per_epoch=steps_per_epoch
        )
    elif scheduler_name == "none" or not scheduler_name:
        return None
    else:
        raise ValueError(f"不支持的学习率调度器: {scheduler_name}")

def create_experiment_dir(args):
    """创建实验目录"""
    base_dir = args.run.save_dir
    # experiment_name = args.run.experiment_name
    dataset_name = args.data.dataset
    architecture = args.model.architecture
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 获取数据模拟参数并格式化为model_id后缀
    data_amount_percentage = getattr(args.data, 'data_amount_percentage', 1.0)
    data_feature_missing_percentage = getattr(args.data, 'data_feature_missing_percentage', 0.0)
    data_modality_missing_percentage = getattr(args.data, 'data_modality_missing_percentage', 0.0)
    
    # 将参数转换为两位数字格式 (0.0->00, 0.5->05, 1.0->10)
    dm_str = f"{int(data_amount_percentage * 1000):04d}"
    fm_str = f"{int(data_feature_missing_percentage * 10):02d}"
    mm_str = f"{int(data_modality_missing_percentage * 10):02d}"
    
    # 生成模态标识符（取每个模态名的前4个字母）
    modality_names = sorted(args.model.modality_config.keys())  # 排序保证一致性
    modality_abbr = "_".join([name[:4] for name in modality_names])
    
    # 创建实验目录
    # model_id = f"{dataset_name}_{args.config_name}_{architecture}_{timestamp}_{args.remark}_dm{dm_str}_fm{fm_str}_mm{mm_str}"
    model_id = f"{dataset_name}_{args.config_name}_{architecture}_{timestamp}_{args.remark}_{args.run.seed}"
    exp_dir = os.path.join(base_dir, model_id)
    os.makedirs(exp_dir, exist_ok=True)
    
    # 创建子目录
    models_dir = os.path.join(exp_dir, "models")
    plots_dir = os.path.join(exp_dir, "plots")
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    return exp_dir, models_dir, plots_dir, model_id


def compute_loss(args, model_outputs, batch):
    """计算损失"""
    # 检查是否是MUSE模型，使用特殊的损失计算
    if args.model.architecture == "MuseModel":
        # MUSE模型返回的是包含损失信息的字典
        if isinstance(model_outputs, dict) and 'total_loss' in model_outputs:
            total_loss = model_outputs['total_loss']
            
            # 只提取分类损失（真正的任务损失）
            task_losses = {}
            if 'cls_losses' in model_outputs:
                for task_name, cls_loss in model_outputs['cls_losses'].items():
                    task_losses[task_name] = cls_loss.item()  # 直接使用任务名作为key
            
            return total_loss, task_losses
        else:
            # 如果格式不对，使用默认处理
            logger.warning("MUSE模型输出格式不正确，使用默认损失计算")
    
    
    
    # 检查是否是newmodel_ntp模型，使用专门的prompt-based损失函数
    if args.model.architecture == "Newmodel_ntp":
        # 导入专门的prompt-based损失函数
        from model.newmodel_ntp import compute_multi_task_prompt_loss
        
        # 构建标签字典
        labels = {}
        for task in args.run.tasks:
            if f"label_{task}" in batch:
                labels[task] = batch[f"label_{task}"]
        
        # 使用专门的多任务prompt损失函数
        total_loss, all_metrics = compute_multi_task_prompt_loss(
            outputs=model_outputs,
            labels=labels,
            tasks=args.run.tasks,
            task_weights=args.run.loss_weights,
            loss_weights=None  # 可以根据需要配置类别权重
        )
        
        # 提取任务损失（去掉metrics中的其他信息）
        task_losses = {}
        for task in args.run.tasks:
            if f'{task}_loss' in all_metrics:
                task_losses[task] = all_metrics[f'{task}_loss']
        
        return total_loss, task_losses
    
    # 默认的损失计算逻辑（其他模型）
    tasks = args.run.tasks
    loss_weights = args.run.loss_weights
    loss_fn = nn.BCEWithLogitsLoss()
    
    total_loss = 0
    task_losses = {}
    
    for task in tasks:
        if task in model_outputs and f"label_{task}" in batch:
            # 获取预测和标签
            pred = model_outputs[task]
            label = batch[f"label_{task}"]
            
            # 计算损失
            loss = loss_fn(pred, label)
            
            # 应用权重
            weight = loss_weights.get(task, 1.0)
            weighted_loss = loss * weight
            
            # 累计总损失
            total_loss += weighted_loss
            task_losses[task] = loss.item()
    
    # print(f"task loss: {total_loss}")
    
    # 检查是否有MoE负载均衡损失
    if 'router_logits' in model_outputs:
        # 获取MoE配置参数
        load_balance_alpha = getattr(args.model, 'moe_load_balance_alpha', 0.01)
        
        # 根据模型架构导入对应的负载均衡损失函数
        use_rankmixer = getattr(args.model, 'use_rankmixer', False)
        if use_rankmixer:
            # RankMixer使用专门的负载均衡损失函数
            from model.newmodel_sigmacare_unlabel_mixer import compute_rankmixer_load_balance_loss
            load_balance_loss = compute_rankmixer_load_balance_loss(
                model_outputs['router_logits'], 
                l1_coeff=getattr(args.model, 'rankmixer_l1_coeff', 0.01),
                balance_coeff=getattr(args.model, 'rankmixer_balance_coeff', 0.01)
            )
        elif args.model.architecture == "Newmodel_lami_contrastive_simple_semantic":
            from model.newmodel_lami_contrastive_simple_semantic import compute_load_balancing_loss
            load_balance_loss = compute_load_balancing_loss(
                model_outputs['router_logits'], 
                alpha=load_balance_alpha
            )
        else:
            # 其他模型使用原来的导入方式
            from model.newmodel_lami import compute_load_balancing_loss
            load_balance_loss = compute_load_balancing_loss(
                model_outputs['router_logits'], 
                alpha=load_balance_alpha
            )
        
        # 将负载均衡损失加入总损失
        if isinstance(load_balance_loss, torch.Tensor):
            total_loss += load_balance_loss
            task_losses['load_balance'] = load_balance_loss.item()
        else:
            total_loss += load_balance_loss
            task_losses['load_balance'] = load_balance_loss
            
    # print(f"load_balance_loss : {load_balance_loss}")
    
            
    if 'contrastive_loss' in model_outputs:
        total_loss += 0.1*model_outputs['contrastive_loss']
        task_losses['contrastive_loss'] = model_outputs['contrastive_loss'].item()
    
    # 联合训练时的对比学习损失
    if 'joint_contrastive_loss' in model_outputs:
        joint_cl_weight = getattr(args.model, 'joint_contrastive_weight', 0.1)
        joint_cl_loss = model_outputs['joint_contrastive_loss'] * joint_cl_weight
        total_loss += joint_cl_loss
        task_losses['joint_contrastive_loss'] = model_outputs['joint_contrastive_loss'].item()
    
    # 检查是否有M³Care的稳定性损失
    if 'stability_loss' in model_outputs:
        # 从配置中获取稳定性损失权重，默认为0.01
        stability_weight = getattr(args.model, 'stability_loss_weight')
        stability_loss = model_outputs['stability_loss'] * stability_weight
        total_loss += stability_loss
        task_losses['stability_loss'] = stability_loss.item() if isinstance(stability_loss, torch.Tensor) else stability_loss
    
    return total_loss, task_losses


def pretrain(args, model, pretrain_loader, optimizer, exp_dir, device, use_ddp=False, rank=0, world_size=1):
    """
    预训练阶段：使用无标签数据进行对比学习预训练
    
    Args:
        args: 配置参数
        model: 模型
        pretrain_loader: 预训练数据加载器（无标签数据）
        optimizer: 优化器
        exp_dir: 实验目录
        device: 设备
        use_ddp: 是否使用DDP
        rank: DDP rank
        world_size: DDP world size
    """
    # 获取预训练配置
    pretrain_epochs = getattr(args.model, 'pretrain_epochs', 10)
    pretrain_mask_ratio = getattr(args.model, 'pretrain_mask_ratio', 0.3)
    pretrain_temperature = getattr(args.model, 'pretrain_temperature', 0.07)
    clip_grad_norm = args.run.clip_grad_norm
    
    is_main_process = exp_dir is not None
    
    # 初始化混合精度
    use_amp = getattr(args.run, 'use_amp', True)
    scaler = GradScaler('cuda') if use_amp and device.type == 'cuda' else None
    
    if is_main_process:
        logger.info("=" * 50)
        logger.info("开始预训练阶段（对比学习）")
        logger.info(f"预训练轮数: {pretrain_epochs}")
        logger.info(f"Mask比例: {pretrain_mask_ratio}")
        logger.info(f"温度参数: {pretrain_temperature}")
        logger.info("=" * 50)
    
    # 获取梯度累积步数
    gradient_accumulation_steps = int(getattr(args.run, 'pretrain_gradient_accumulation_steps', 
                                          args.run.gradient_accumulation_steps))
    
    best_pretrain_loss = float('inf')
    
    for epoch in range(1, pretrain_epochs + 1):
        # DDP同步
        if hasattr(pretrain_loader.sampler, 'set_epoch'):
            pretrain_loader.sampler.set_epoch(epoch)
        
        if use_ddp:
            dist.barrier()
        
        model.train()
        pretrain_losses = []
        
        start_time = time.time()
        
        if is_main_process:
            logger.info(f"预训练 Epoch [{epoch}/{pretrain_epochs}] 开始...")
        
        optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(pretrain_loader):
            # 移动数据到设备
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
            
            # 获取实际模型（处理DDP和DataParallel包装）
            actual_model = model.module if hasattr(model, 'module') else model
            
            # 预训练前向传播
            with autocast('cuda', enabled=(scaler is not None)):
                pretrain_outputs = actual_model.pretrain_forward(
                    batch, 
                    mask_ratio=pretrain_mask_ratio,
                    temperature=pretrain_temperature
                )
                loss = pretrain_outputs['pretrain_loss']
                loss = loss / gradient_accumulation_steps
            
            # 反向传播
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            pretrain_losses.append(loss.item() * gradient_accumulation_steps)
            
            # 梯度累积
            if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == len(pretrain_loader):
                if clip_grad_norm > 0:
                    if scaler:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                    else:
                        nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                
                optimizer.zero_grad()
            
            # 定期同步
            if use_ddp and (batch_idx + 1) % 50 == 0:
                dist.barrier()
            
            # 打印进度
            if (batch_idx + 1) % 10 == 0 and is_main_process:
                logger.info(f"预训练 Epoch [{epoch}/{pretrain_epochs}], "
                           f"Batch [{batch_idx+1}/{len(pretrain_loader)}], "
                           f"Loss: {loss.item() * gradient_accumulation_steps:.4f}")
        
        # 计算平均损失
        avg_pretrain_loss = sum(pretrain_losses) / len(pretrain_losses) if pretrain_losses else 0
        epoch_time = time.time() - start_time
        
        if is_main_process:
            logger.info(f"预训练 Epoch [{epoch}/{pretrain_epochs}] 完成, "
                       f"用时: {epoch_time:.2f}s, "
                       f"平均损失: {avg_pretrain_loss:.4f}")
        
        # 保存最佳预训练模型
        if avg_pretrain_loss < best_pretrain_loss and is_main_process:
            best_pretrain_loss = avg_pretrain_loss
            models_dir = os.path.join(exp_dir, "models")
            pretrain_model_path = os.path.join(models_dir, "pretrain_best.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'pretrain_loss': avg_pretrain_loss,
            }, pretrain_model_path)
            logger.info(f"保存最佳预训练模型到 {pretrain_model_path}")
        
        # DDP同步
        if use_ddp:
            dist.barrier()
    
    if is_main_process:
        logger.info("=" * 50)
        logger.info(f"预训练完成! 最佳损失: {best_pretrain_loss:.4f}")
        logger.info("=" * 50)
    
    return best_pretrain_loss


def train(args, model, train_loader, val_loader, optimizer, scheduler, exp_dir, device, use_ddp=False, rank=0, world_size=1, pretrain_loader=None, pretrain_optimizer=None, cost_analyzer=None):
    """训练模型
    
    Args:
        pretrain_loader: 无标签数据加载器（用于交替训练模式）
        pretrain_optimizer: 预训练优化器（用于交替训练模式）
        cost_analyzer: 计算成本分析器
    """
    # 解析配置
    num_epochs = args.run.num_epochs
    patience = args.run.patience
    eval_every = args.run.eval_every
    clip_grad_norm = args.run.clip_grad_norm
    
    # 检查是否为主进程（exp_dir不为None）
    is_main_process = exp_dir is not None
    
    # 初始化混合精度训练
    use_amp = getattr(args.run, 'use_amp', True)  # 默认启用混合精度
    scaler = GradScaler('cuda') if use_amp and device.type == 'cuda' else None
    
    if is_main_process and use_amp and device.type == 'cuda':
        logger.info("启用混合精度训练 (AMP)")
    elif is_main_process:
        logger.info("使用全精度训练")
    
    # 设置目录（只在主进程中）
    if is_main_process:
        models_dir = os.path.join(exp_dir, "models")
        plots_dir = os.path.join(exp_dir, "plots")
    else:
        models_dir = None
        plots_dir = None
    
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
        },
        # "avg_f1_score": {
        #     "best": -float('inf'),
        #     "direction": "max",
        #     "epochs_no_improve": 0
        # }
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
    
    # 检查是否使用交替训练模式
    use_alternating_pretrain = getattr(args.model, 'use_alternating_pretrain', False) and \
                               pretrain_loader is not None and pretrain_optimizer is not None
    
    if use_alternating_pretrain and is_main_process:
        logger.info("=" * 50)
        logger.info("使用交替训练模式：每个epoch先对比学习，再分类训练")
        logger.info("=" * 50)
    
    # 训练循环
    for epoch in range(1, num_epochs + 1):
        # 为DDP设置epoch（确保每个epoch的数据分布不同）
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        if use_alternating_pretrain and hasattr(pretrain_loader.sampler, 'set_epoch'):
            pretrain_loader.sampler.set_epoch(epoch)
        
        # DDP同步：确保所有进程都开始同一个epoch
        if use_ddp:
            dist.barrier()
        
        start_time = time.time()
        
        # 开始epoch计时（计算成本分析）
        if cost_analyzer is not None and is_main_process:
            cost_analyzer.start_epoch()
            cost_analyzer.record_memory_snapshot(f"epoch_{epoch}_start")
        
        # ============ 阶段1：对比学习（无标签数据）============
        pretrain_loss_epoch = 0.0
        if use_alternating_pretrain:
            if is_main_process:
                logger.info(f"Epoch [{epoch}/{num_epochs}] 阶段1：对比学习...")
            
            model.train()
            pretrain_losses = []
            pretrain_grad_acc_steps = getattr(args.run, 'pretrain_gradient_accumulation_steps', 1)
            pretrain_mask_ratio = getattr(args.model, 'pretrain_mask_ratio', 0.3)
            pretrain_temperature = getattr(args.model, 'pretrain_temperature', 0.07)
            pretrain_optimizer.zero_grad()
            
            # 获取实际模型（处理DDP包装）
            actual_model = model.module if use_ddp else model
            
            for batch_idx, batch in enumerate(pretrain_loader):
                # 移动数据到设备
                for key in batch:
                    if isinstance(batch[key], torch.Tensor):
                        batch[key] = batch[key].to(device)
                
                # 前向传播（对比学习）
                with autocast('cuda', enabled=(scaler is not None)):
                    pretrain_outputs = actual_model.pretrain_forward(
                        batch,
                        mask_ratio=pretrain_mask_ratio,
                        temperature=pretrain_temperature
                    )
                    pretrain_loss = pretrain_outputs['pretrain_loss'] / pretrain_grad_acc_steps
                
                # 反向传播
                if scaler:
                    scaler.scale(pretrain_loss).backward()
                else:
                    pretrain_loss.backward()
                
                pretrain_losses.append(pretrain_loss.item() * pretrain_grad_acc_steps)
                
                # 梯度累积更新
                if (batch_idx + 1) % pretrain_grad_acc_steps == 0 or (batch_idx + 1) == len(pretrain_loader):
                    if clip_grad_norm > 0:
                        if scaler:
                            scaler.unscale_(pretrain_optimizer)
                            nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                        else:
                            nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                    
                    if scaler:
                        scaler.step(pretrain_optimizer)
                        scaler.update()
                    else:
                        pretrain_optimizer.step()
                    pretrain_optimizer.zero_grad()
                
                # 定期同步（DDP模式）
                if use_ddp and (batch_idx + 1) % 50 == 0:
                    dist.barrier()
                
                # 打印进度
                if (batch_idx + 1) % 10 == 0 and is_main_process:
                    logger.info(f"对比学习 Epoch [{epoch}/{num_epochs}], "
                               f"Batch [{batch_idx+1}/{len(pretrain_loader)}], "
                               f"Loss: {pretrain_loss.item() * pretrain_grad_acc_steps:.4f}")
            
            pretrain_loss_epoch = sum(pretrain_losses) / len(pretrain_losses) if pretrain_losses else 0.0
            if is_main_process:
                logger.info(f"对比学习阶段完成，平均损失: {pretrain_loss_epoch:.4f}")
        
        # ============ 阶段2：分类训练（有标签数据）============
        if is_main_process:
            if use_alternating_pretrain:
                logger.info(f"Epoch [{epoch}/{num_epochs}] 阶段2：分类训练...")
            else:
                logger.info(f"开始第 {epoch} 个epoch的训练...")
        
        model.train()
        train_losses = []
        task_losses_epoch = {task: [] for task in args.run.tasks}
        
        # 获取梯度累积步数
        gradient_accumulation_steps = args.run.gradient_accumulation_steps 
        
        # 初始化梯度为零，确保第一个梯度累积周期开始时梯度是干净的
        optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(train_loader):
            # 开始step计时
            if cost_analyzer is not None and is_main_process:
                cost_analyzer.start_step()
            
            if is_main_process and batch_idx == 0:
                logger.info("✅ 成功获取第一个batch")
                logger.info("开始前向传播...")
            
            # 移动数据到设备
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
            
            if is_main_process and batch_idx == 0:
                logger.info("数据已移动到GPU")
                logger.info("开始模型前向传播...")
            
            # 前向传播（使用混合精度）
            forward_start_time = time.time()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                
            with autocast('cuda', enabled=(scaler is not None)):
                # 检查是否需要在正式训练中也计算对比学习损失
                use_joint_contrastive = getattr(args.model, 'use_joint_contrastive', False) and \
                                        getattr(args.model, 'use_pretrain', False)
                if use_joint_contrastive:
                    outputs = model(batch, compute_contrastive=True)
                else:
                    outputs = model(batch)
                if is_main_process and batch_idx == 0:
                    logger.info("✅ 前向传播完成")
                    logger.info("开始计算损失...")
                # 计算损失
                loss, task_losses = compute_loss(args, outputs, batch)
                
                # 根据梯度累积步数缩放损失
                loss = loss / gradient_accumulation_steps
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            forward_time = time.time() - forward_start_time
            
            if is_main_process and batch_idx == 0:
                logger.info("✅ 损失计算完成")
                logger.info("开始反向传播...")
            
            # 反向传播
            backward_start_time = time.time()
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            backward_time = time.time() - backward_start_time
            
            # 记录前向和反向传播时间
            if cost_analyzer is not None and is_main_process:
                cost_analyzer.record_forward_time(forward_time)
                cost_analyzer.record_backward_time(backward_time)
            
            # 记录损失（注意：这里要乘以gradient_accumulation_steps来恢复原始损失值）
            train_losses.append(loss.item() * gradient_accumulation_steps)
            for task, task_loss in task_losses.items():
                if task in task_losses_epoch:
                    task_losses_epoch[task].append(task_loss)
            
            # 梯度累积：每accumulation_steps步更新一次参数
            if (batch_idx + 1) % gradient_accumulation_steps == 0 or (batch_idx + 1) == len(train_loader):
                # 梯度裁剪
                if clip_grad_norm > 0:
                    if scaler:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                    else:
                        nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
                
                # 更新权重
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                
                # 重置梯度 - 这一步很关键，确保计算图被正确清理
                optimizer.zero_grad()
            
            # 结束step计时
            if cost_analyzer is not None and is_main_process:
                cost_analyzer.end_step()
            
            # 定期同步（每50个batch同步一次，避免GPU速度差异累积）
            if use_ddp and (batch_idx + 1) % 50 == 0:
                dist.barrier()
            
            # 打印进度
            if (batch_idx + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch}/{num_epochs}], Batch [{batch_idx+1}/{len(train_loader)}], Loss: {loss.item() * gradient_accumulation_steps:.4f}")
            # break
            
            # if batch_idx > 200:
            #     break
        # 训练epoch结束后同步
        if use_ddp:
            dist.barrier()
        
        # 计算平均损失
        avg_train_loss = sum(train_losses) / len(train_losses)
        avg_task_losses = {task: sum(losses) / len(losses) if losses else 0 
                           for task, losses in task_losses_epoch.items()}
        
        # 计算训练用时
        epoch_time = time.time() - start_time
        
        # 结束epoch计时（计算成本分析）
        if cost_analyzer is not None and is_main_process:
            tracked_epoch_time = cost_analyzer.end_epoch()
            cost_analyzer.record_memory_snapshot(f"epoch_{epoch}_end")
            logger.info(f"Epoch [{epoch}] 计算成本追踪: 耗时 {tracked_epoch_time:.2f}s = {tracked_epoch_time/3600:.4f} GPU小时")
        
        # 记录训练信息
        logger.info(f"Epoch [{epoch}/{num_epochs}] 完成, 用时: {epoch_time:.2f}s")
        if use_alternating_pretrain:
            logger.info(f"对比学习损失: {pretrain_loss_epoch:.4f}, 分类损失: {avg_train_loss:.4f}")
        else:
            logger.info(f"训练损失: {avg_train_loss:.4f}")
        for task, avg_loss in avg_task_losses.items():
            logger.info(f"任务 '{task}' 损失: {avg_loss:.4f}")
        
        # 验证
        if epoch % eval_every == 0:
            logger.info("开始验证...")
            
            # DDP同步：确保所有进程都开始验证 - 添加超时保护
            if use_ddp:
                try:
                    logger.info(f"[Rank {rank}] 验证前同步...")
                    dist.barrier()
                    logger.info(f"[Rank {rank}] 验证前同步完成")
                except Exception as e:
                    logger.error(f"[Rank {rank}] 验证前同步失败: {e}")
                    if rank != 0:
                        # 非主进程跳过此次验证，避免阻塞
                        logger.warning(f"[Rank {rank}] 跳过此次验证以避免阻塞")
                        continue
            
            # 在DDP模式下，需要确保所有进程都参与验证，但只在主进程中汇总结果
            val_results = None
            if use_ddp:
                try:
                    # 根据模型架构决定sigmoid参数
                    use_sigmoid = get_sigmoid_for_model(args.model.architecture)
                    
                    # DDP模式：所有进程都参与验证
                    val_results = evaluate_mimic4_tasks(
                        args,
                        model, 
                        val_loader, 
                        device, 
                        plot=False,
                        ddp_mode=True,
                        rank=rank,
                        world_size=world_size,
                        sigmoid=use_sigmoid
                    )
                    
                    # 验证结果的完整性检查（只在主进程中）
                    if is_main_process:
                        # 检查是否有有效的验证结果
                        if not val_results.get("task_metrics") and not val_results.get("avg_metrics"):
                            logger.warning("验证结果为空，可能存在数据收集问题")
                        else:
                            logger.info("✅ 验证结果收集完成")
                            
                except Exception as e:
                    logger.error(f"[Rank {rank}] 验证过程出错: {e}")
                    if rank == 0:
                        # 主进程发生错误时，创建空的验证结果继续执行
                        val_results = {"task_metrics": {}, "avg_metrics": {}}
                        logger.warning("主进程将使用空的验证结果继续执行")
                    else:
                        # 非主进程发生错误时，跳过此次验证
                        logger.warning(f"[Rank {rank}] 跳过此次验证")
                        continue
                
            else:
                # 根据模型架构决定sigmoid参数
                use_sigmoid = get_sigmoid_for_model(args.model.architecture)
                
                # 非DDP模式：正常验证
                val_results = evaluate_mimic4_tasks(
                    args,
                    model, 
                    val_loader, 
                    device, 
                    plot=False,
                    sigmoid=use_sigmoid
                )
            
            # 收集所有需要保存的指标
            current_metrics = {}
            early_stop_decision = False
            
            # 只在主进程中处理验证结果和早停决策
            if is_main_process and val_results is not None:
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
                if current_metrics:  # 只有当有指标时才记录
                    metrics_log = []
                    for metric_key, metric_value in current_metrics.items():
                        metrics_log.append(f"{metric_key}: {metric_value:.4f}")
                    logger.info(f"验证指标: {', '.join(metrics_log)}")
                else:
                    logger.warning("没有收集到验证指标，可能验证过程出现问题")
                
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
                            
                            # 保存模型（只在主进程中）
                            if is_main_process:
                                model_path = os.path.join(models_dir, f"best_model_{metric_key}.pt")
                                
                                # model.to('cpu')
                                torch.save({
                                    'epoch': epoch,
                                    'model_state_dict': model.state_dict(),
                                    # 'optimizer_state_dict': optimizer.state_dict(),
                                    'val_results': val_results,
                                    'config': args.to_dict()
                                }, model_path, _use_new_zipfile_serialization=False)
                                
                                # model.to(device) 
                                
                                
                                logger.info(f"指标 '{metric_key}' 从 {old_best:.4f} 提升到 {metric_value:.4f}, 保存模型到 {model_path}")
                            else:
                                logger.info(f"指标 '{metric_key}' 从 {old_best:.4f} 提升到 {metric_value:.4f}")
                            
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
                        early_stop_decision = True
            
            # 在DDP模式下，将早停决策广播到所有进程 - 添加超时保护
            if use_ddp:
                try:
                    # 广播早停决策
                    early_stop_tensor = torch.tensor([1 if early_stop_decision else 0], device=device, dtype=torch.int32)
                    logger.info(f"[Rank {rank}] 准备广播早停决策: {early_stop_decision}")
                    dist.broadcast(early_stop_tensor, src=0)
                    early_stop_decision = bool(early_stop_tensor.item())
                    logger.info(f"[Rank {rank}] 早停决策广播完成: {early_stop_decision}")
                    
                    # 同步所有进程
                    logger.info(f"[Rank {rank}] 验证后同步...")
                    dist.barrier()
                    logger.info(f"[Rank {rank}] 验证后同步完成")
                except Exception as e:
                    logger.error(f"[Rank {rank}] 早停决策广播或同步失败: {e}")
                    # 如果广播失败，继续训练而不是停止
                    early_stop_decision = False
            
            # 所有进程都检查早停决策
            if early_stop_decision:
                logger.info(f"[Rank {rank}] 执行早停退出")
                break
            
            # 更新学习率调度器
            if scheduler is not None:
                if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    # 对于ReduceLROnPlateau，传入验证损失（主要监控指标取反）
                    if is_main_process and primary_metric in current_metrics:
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
    
    # 返回所有保存的模型路径（只在主进程中）
    saved_models = {}
    if is_main_process:
        for metric_key in save_metrics.keys():
            model_path = os.path.join(models_dir, f"best_model_{metric_key}.pt")
            if os.path.exists(model_path):
                saved_models[metric_key] = model_path
    
    return saved_models


def test(args, model, test_loader, exp_dir, device, metric=None, load_model=True, ddp_mode=False, rank=0, world_size=1):
    """测试模型
    
    Args:
        args: 配置参数
        model: 模型实例
        test_loader: 测试数据加载器
        exp_dir: 实验目录路径
        device: 设备
        metric: 要加载的特定指标类型，若为None则使用主要指标
        load_model: 是否需要加载模型权重，默认为True
        ddp_mode: 是否为DDP模式
        rank: DDP rank
        world_size: DDP world size
        
    Returns:
        测试结果字典
    """
    # 设置目录
    if exp_dir is not None:
        models_dir = os.path.join(exp_dir, "models")
        plots_dir = os.path.join(exp_dir, "plots")
    else:
        models_dir = None
        plots_dir = None
    
    # 如果需要加载模型
    if load_model:
        # 检查是否有有效的模型目录
        if models_dir is None:
            raise ValueError("无法加载模型：models_dir为None（可能是DDP非主进程）")
        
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
        checkpoint = torch.load(model_path, weights_only=False, map_location='cpu')
        
        # 处理不同模式下的模型加载
        # 根据当前模型状态和DDP模式推断加载方式
        use_ddp_for_loading = ddp_mode
        use_multi_gpus_for_loading = isinstance(model, nn.DataParallel)
        
        if use_ddp_for_loading:
            # DDP模式：模型期望有module.前缀
            if not any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
                # 保存的模型没有module.前缀，需要添加
                model.load_state_dict({f"module.{k}": v for k, v in checkpoint["model_state_dict"].items()})
            else:
                # 保存的模型已有module.前缀，直接加载
                model.load_state_dict(checkpoint["model_state_dict"])
        elif use_multi_gpus_for_loading and not any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
            # DataParallel模式：单GPU保存的模型加载到多GPU
            model.load_state_dict({f"module.{k}": v for k, v in checkpoint["model_state_dict"].items()})
        elif not use_multi_gpus_for_loading and any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
            # 单GPU模式：多GPU保存的模型加载到单GPU
            model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint["model_state_dict"].items()})
        else:
            # 正常加载
            model.load_state_dict(checkpoint["model_state_dict"])
        
        logger.info(f"加载模型: {model_path}, 来自 epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        logger.info("使用传入的模型进行测试，不重新加载权重")
        if metric is None:
            metric = args.run.metric_for_best
    
    # 运行测试评估
    logger.info(f"开始测试{'' if load_model else '传入'}模型...")
    
    # 根据模型架构决定sigmoid参数
    use_sigmoid = get_sigmoid_for_model(args.model.architecture)
    
    test_results = evaluate_mimic4_tasks(
        args,
        model,
        test_loader,
        device,
        plot=args.run.plot,
        plot_dir=plots_dir,
        bootstrap=True,  # 启用bootstrap评估
        bootstrap_samples=1000,
        seed=args.run.seed,
        ddp_mode=ddp_mode,
        rank=rank,
        world_size=world_size,
        sigmoid=use_sigmoid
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
    excel_path = os.path.join(export_dir, "test_results_summary_revision.xlsx")
    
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
        "Seed": "Seed",
    }
    
    # 定义要分析的任务和指标
    tasks = args.run.tasks
    metric_types = ["auroc", "auprc", "minpse"]
    
    # 预定义所有可能的列名（固定表头）
    all_possible_columns = ["Dataset", "Config", "Architecture", "Model ID", "Best Metric", 
                           "Data Amount", "Feature Missing", "Modality Missing", "Seed"]
    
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
    seed = getattr(args.run, 'seed', 42)
    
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
            "Seed": str(seed),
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
            # combined_df = new_df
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


# def set_fixed_weights(model, weight_value=0.01, bias_value=0.0):
#     """
#     设置模型中所有参数为固定值
    
#     Args:
#         model: PyTorch模型
#         weight_value: 权重的固定值
#         bias_value: 偏置的固定值
#     """
#     logger.info(f"设置模型所有参数为固定值: weight={weight_value}, bias={bias_value}")
    
#     total_params = 0
#     set_params = 0
    
#     for name, param in model.named_parameters():
#         total_params += 1
#         # 设置所有参数为固定值
#         with torch.no_grad():
#             if 'weight' in name:
#                 nn.init.constant_(param, weight_value)
#             elif 'bias' in name:
#                 nn.init.constant_(param, bias_value)
#             else:
#                 # 对于其他参数（如位置编码等），也设置为固定值
#                 nn.init.constant_(param, weight_value)
#         set_params += 1
#         logger.debug(f"已设置参数 {name}: shape={param.shape}, value={weight_value if 'bias' not in name else bias_value}")
    
#     logger.info(f"参数设置完成: 总参数数={total_params}, 已设置参数数={set_params}")

# def set_fixed_weights_detailed(model, weight_value=0.01, bias_value=0.0):
#     """
#     详细设置模型中所有层的参数为固定值
    
#     Args:
#         model: PyTorch模型
#         weight_value: 权重的固定值
#         bias_value: 偏置的固定值
#     """
#     logger.info(f"详细设置模型参数为固定值: weight={weight_value}, bias={bias_value}")
    
#     total_layers = 0
#     set_layers = 0
    
#     for name, module in model.named_modules():
#         if isinstance(module, nn.Linear):
#             total_layers += 1
#             # 设置Linear层权重
#             with torch.no_grad():
#                 nn.init.constant_(module.weight, weight_value)
#                 if module.bias is not None:
#                     nn.init.constant_(module.bias, bias_value)
#             set_layers += 1
#             logger.debug(f"已设置Linear层 {name}: weight={weight_value}, bias={bias_value}")
            
#         elif isinstance(module, nn.LayerNorm):
#             total_layers += 1
#             # 设置LayerNorm参数
#             with torch.no_grad():
#                 nn.init.constant_(module.weight, 1.0)  # LayerNorm的weight通常初始化为1
#                 if module.bias is not None:
#                     nn.init.constant_(module.bias, 0.0)  # LayerNorm的bias通常初始化为0
#             set_layers += 1
#             logger.debug(f"已设置LayerNorm层 {name}: weight=1.0, bias=0.0")
            
#         elif isinstance(module, nn.Embedding):
#             total_layers += 1
#             # 设置嵌入层权重
#             with torch.no_grad():
#                 nn.init.constant_(module.weight, weight_value)
#             set_layers += 1
#             logger.debug(f"已设置Embedding层 {name}: weight={weight_value}")
            
#         elif isinstance(module, nn.MultiheadAttention):
#             total_layers += 1
#             # 设置MultiheadAttention的所有参数
#             with torch.no_grad():
#                 if hasattr(module, 'in_proj_weight') and module.in_proj_weight is not None:
#                     nn.init.constant_(module.in_proj_weight, weight_value)
#                 if hasattr(module, 'in_proj_bias') and module.in_proj_bias is not None:
#                     nn.init.constant_(module.in_proj_bias, bias_value)
#                 if hasattr(module, 'out_proj') and module.out_proj.weight is not None:
#                     nn.init.constant_(module.out_proj.weight, weight_value)
#                 if hasattr(module, 'out_proj') and module.out_proj.bias is not None:
#                     nn.init.constant_(module.out_proj.bias, bias_value)
#             set_layers += 1
#             logger.debug(f"已设置MultiheadAttention层 {name}")
    
#     logger.info(f"详细权重设置完成: 总层数={total_layers}, 已设置层数={set_layers}")


# def check_feature_embedding_weights(model, model_name="模型"):
#     """
#     检查模型中feature_embedding层的权重
    
#     Args:
#         model: PyTorch模型
#         model_name: 模型名称，用于日志输出
#     """
#     logger.info(f"检查{model_name}的feature_embedding权重:")
    
#     for name, module in model.named_modules():
#         if 'feature_embedding' in name and isinstance(module, nn.Linear):
#             weight_mean = module.weight.data.mean().item()
#             weight_std = module.weight.data.std().item()
#             weight_min = module.weight.data.min().item()
#             weight_max = module.weight.data.max().item()
            
#             bias_info = "无偏置"
#             if module.bias is not None:
#                 bias_mean = module.bias.data.mean().item()
#                 bias_std = module.bias.data.std().item()
#                 bias_info = f"偏置均值={bias_mean:.6f}, 标准差={bias_std:.6f}"
            
#             logger.info(f"  层 {name}:")
#             logger.info(f"    权重形状: {module.weight.shape}")
#             logger.info(f"    权重统计: 均值={weight_mean:.6f}, 标准差={weight_std:.6f}, 最小值={weight_min:.6f}, 最大值={weight_max:.6f}")
#             logger.info(f"    {bias_info}")
            
#             # 打印权重的前几个值作为示例
#             logger.info(f"    权重前5个值: {module.weight.data.flatten()[:5].tolist()}")

# def check_all_layer_weights(model, model_name="模型"):
#     """
#     检查模型中所有关键层的权重
    
#     Args:
#         model: PyTorch模型
#         model_name: 模型名称，用于日志输出
#     """
#     logger.info(f"检查{model_name}的所有关键层权重:")
    
#     for name, module in model.named_modules():
#         if isinstance(module, nn.Linear):
#             weight_mean = module.weight.data.mean().item()
#             weight_std = module.weight.data.std().item()
#             logger.info(f"  Linear层 {name}: 权重均值={weight_mean:.6f}, 标准差={weight_std:.6f}")
            
#         elif isinstance(module, nn.LayerNorm):
#             weight_mean = module.weight.data.mean().item()
#             weight_std = module.weight.data.std().item()
#             bias_mean = module.bias.data.mean().item() if module.bias is not None else 0.0
#             logger.info(f"  LayerNorm层 {name}: 权重均值={weight_mean:.6f}, 标准差={weight_std:.6f}, 偏置均值={bias_mean:.6f}")
            
#         elif isinstance(module, nn.MultiheadAttention):
#             if hasattr(module, 'in_proj_weight') and module.in_proj_weight is not None:
#                 weight_mean = module.in_proj_weight.data.mean().item()
#                 weight_std = module.in_proj_weight.data.std().item()
#                 logger.info(f"  MultiheadAttention层 {name}: in_proj权重均值={weight_mean:.6f}, 标准差={weight_std:.6f}")
            
#         elif isinstance(module, nn.Embedding):
#             weight_mean = module.weight.data.mean().item()
#             weight_std = module.weight.data.std().item()
#             logger.info(f"  Embedding层 {name}: 权重均值={weight_mean:.6f}, 标准差={weight_std:.6f}")

# def compare_transformer_layers(model1, model2, model1_name="模型1", model2_name="模型2"):
#     """
#     比较两个模型的transformer层参数
    
#     Args:
#         model1: 第一个模型
#         model2: 第二个模型
#         model1_name: 第一个模型名称
#         model2_name: 第二个模型名称
#     """
#     logger.info(f"比较{model1_name}和{model2_name}的transformer层参数:")
    
#     # 获取两个模型的参数字典
#     params1 = dict(model1.named_parameters())
#     params2 = dict(model2.named_parameters())
    
#     # 比较共同的参数
#     common_params = set(params1.keys()) & set(params2.keys())
    
#     for param_name in sorted(common_params):
#         if 'encoder' in param_name.lower() or 'transformer' in param_name.lower():
#             param1 = params1[param_name]
#             param2 = params2[param_name]
            
#             # 计算差异
#             diff = torch.abs(param1 - param2).max().item()
#             same = torch.equal(param1, param2)
            
#             logger.info(f"  参数 {param_name}: 相同={same}, 最大差异={diff:.10f}")
            
#             if not same:
#                 logger.info(f"    {model1_name}均值={param1.mean().item():.6f}, {model2_name}均值={param2.mean().item():.6f}")


def get_sigmoid_for_model(architecture):
    """
    根据模型架构决定评估时是否使用sigmoid
    
    Args:
        architecture: 模型架构名称
        
    Returns:
        bool: 是否在评估时应用sigmoid
    """
    # Prompt-based模型（如LLM相关模型）输出logits，不需要在评估时应用sigmoid
    prompt_based_models = [
        'Newmodel_ntp',  # 基于Prompt的LLM预测模型
        # 可以在这里添加其他prompt-based模型
    ]
    

    
    if architecture in prompt_based_models:
        return False  # Prompt-based模型不需要sigmoid
    else:
        return True


def main():
    """主函数"""
    # 解析命令行参数
    args_parsed = parse_args()
    
    # 初始化DDP（如果使用）
    use_ddp = args_parsed.use_ddp
    if use_ddp:
        rank, world_size, local_rank = setup_ddp()
    else:
        rank, world_size, local_rank = 0, 1, 0
    
    # 只在主进程中进行日志输出和文件操作
    is_main_process = (not use_ddp) or (rank == 0)
    
    # 加载配置
    args, mode = get_config()
    
    # 创建实验目录（只在主进程中）
    if is_main_process:
        exp_dir, models_dir, plots_dir, model_id = create_experiment_dir(args)
        
        # 初始化日志
        init_logging(logger, models_root=exp_dir)
        
        # 记录配置信息
        logger.info("配置信息:")
        logger.info(yaml.dump(args.to_dict(), default_flow_style=False))
        
        if use_ddp:
            logger.info(f"使用DistributedDataParallel，world_size={world_size}")
    else:
        # 非主进程不需要创建目录，设置为None
        # 在后续代码中需要检查这些值是否为None
        exp_dir = None
        models_dir = None
        plots_dir = None
        model_id = None
        
        # 非主进程使用简单的控制台日志
        logging.basicConfig(level=logging.INFO, format='%(asctime)s [Rank {}] %(message)s'.format(rank))
    
    # 设置随机种子
    set_seed(args.run.seed)
    
    # 设置设备
    if use_ddp:
        # DDP模式：每个进程使用指定的GPU
        device = torch.device(f"cuda:{local_rank}")
        use_multi_gpus = False  # DDP本身就是多GPU，不需要额外的DataParallel
        if is_main_process:
            logger.info(f"DDP模式：进程{rank}使用GPU {local_rank}")
    else:
        # 传统模式：检查CUDA是否可用以及可用的GPU数量
        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            if is_main_process:
                logger.info(f"检测到 {num_gpus} 个可用GPU")
            
            if num_gpus > 1:
                use_multi_gpus = True
                if is_main_process:
                    logger.info(f"使用多GPU训练: {num_gpus}张GPU")
            else:
                use_multi_gpus = False
                if is_main_process:
                    logger.info(f"使用单GPU训练: GPU 0")
            
            device = torch.device("cuda")
        else:
            use_multi_gpus = False
            if is_main_process:
                logger.info("未检测到可用GPU，使用CPU")
            device = torch.device("cpu")
    
    if is_main_process:
        logger.info(f"使用设备: {device}")
    
    # 加载数据集
    if is_main_process:
        logger.info("加载数据集...")
    data_dir = args.data.data_dir
    batch_size = args.data.batch_size
    num_workers = args.data.num_workers
    
    # 动态获取数据集类
    dataset_class_name = args.data.dataset
    if is_main_process:
        logger.info(f"使用数据集类: {dataset_class_name}")
    
    if dataset_class_name in globals():
        DatasetClass = globals()[dataset_class_name]
        
        # 在DDP模式下，临时禁用非主进程的数据集日志输出
        if use_ddp and not is_main_process:
            # 临时禁用根logger
            root_logger = logging.getLogger()
            original_level = root_logger.level
            root_logger.setLevel(logging.CRITICAL)
        
        # 获取模拟实验参数（如果存在）
        data_amount_percentage = getattr(args.data, 'data_amount_percentage')
        data_feature_missing_percentage = getattr(args.data, 'data_feature_missing_percentage')
        data_modality_missing_percentage = getattr(args.data, 'data_modality_missing_percentage')
        seed = args.run.seed
        
        # 记录模拟实验参数
        if is_main_process and (data_amount_percentage < 1.0 or data_feature_missing_percentage > 0.0 or data_modality_missing_percentage > 0.0):
            logger.info("启用数据模拟实验:")
            logger.info(f"  - 数据量比例: {data_amount_percentage}")
            logger.info(f"  - 特征缺失比例: {data_feature_missing_percentage}")
            logger.info(f"  - 模态缺失比例: {data_modality_missing_percentage}")
            logger.info(f"  - 随机种子: {seed}")
        
        # 创建训练集
        train_dataset = DatasetClass(
            data_dir=data_dir,
            split="train",
            normalize=True,
            use_mask=args.model.use_mask,
            data_amount_percentage=data_amount_percentage,
            data_feature_missing_percentage=data_feature_missing_percentage,
            data_modality_missing_percentage=data_modality_missing_percentage,
            seed=seed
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
            seed=seed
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
            seed=seed
        )
        
        # 恢复数据集logger的级别
        if use_ddp and not is_main_process:
            root_logger.setLevel(original_level)
    else:
        raise ValueError(f"数据集类 '{dataset_class_name}' 未定义")
    
    # 创建数据加载器
    # 从配置获取数据加载器参数
    # pin_memory = getattr(args.data, 'pin_memory', True)
    # persistent_workers = getattr(args.data, 'persistent_workers', False) and num_workers > 0
    # prefetch_factor = getattr(args.data, 'prefetch_factor', None)
    
    pin_memory = False
    persistent_workers = False
    prefetch_factor = 1
    
    if use_ddp:
        # DDP模式：使用DistributedSampler
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        test_sampler = DistributedSampler(test_dataset, num_replicas=world_size, rank=rank, shuffle=False)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            collate_fn=train_dataset.collate_fn,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            sampler=val_sampler,
            num_workers=num_workers,
            collate_fn=val_dataset.collate_fn,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            sampler=test_sampler,
            num_workers=num_workers,
            collate_fn=test_dataset.collate_fn,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
    else:
        # 传统模式：正常的DataLoader
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=train_dataset.collate_fn,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=val_dataset.collate_fn,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=test_dataset.collate_fn,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor if num_workers > 0 else None
        )
    
    if is_main_process:
        logger.info(f"训练集大小: {len(train_dataset)}")
        logger.info(f"验证集大小: {len(val_dataset)}")
        logger.info(f"测试集大小: {len(test_dataset)}")
    
    # 获取特征维度
    feature_dims = train_dataset.get_feature_dims()
    if is_main_process:
        logger.info("特征维度:")
        for key, dim in feature_dims.items():
            logger.info(f"  - {key}: {dim}")
    
    # 创建模型
    if is_main_process:
        logger.info("创建模型...")
    
    # 从配置中获取模型架构
    architecture = args.model.architecture
    if is_main_process:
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
        
        # # 设置固定权重以确保两个模型初始化一致（可配置）
        # use_fixed_weights = getattr(args.model, 'use_fixed_weights', True)  # 默认启用
        # if use_fixed_weights:
        #     if is_main_process:
        #         logger.info("设置模型权重为固定值以确保初始化一致...")
        #     weight_value = getattr(args.model, 'fixed_weight_value', 0.01)
        #     bias_value = getattr(args.model, 'fixed_bias_value', 0.0)
            
        #     # 使用全面的权重设置方法
        #     set_fixed_weights(model, weight_value=weight_value, bias_value=bias_value)
            
        #     # 检查权重设置效果
        #     if is_main_process:
        #         logger.info("详细检查权重设置效果:")
        #         check_feature_embedding_weights(model, f"{architecture}模型")
        #         check_all_layer_weights(model, f"{architecture}模型")
        # else:
        #     if is_main_process:
        #         logger.info("使用随机权重初始化...")
        #         check_feature_embedding_weights(model, f"{architecture}模型")
        #         check_all_layer_weights(model, f"{architecture}模型")
        
    else:
        raise ValueError(f"模型架构 '{architecture}' 未定义")
    
    # 多GPU并行处理
    if use_ddp:
        # DDP模式
        model = model.to(device)
        
        # 在DDP包装之前应用torch.compile（如果启用）
        if hasattr(args.run, 'use_torch_compile') and args.run.use_torch_compile:
            if is_main_process:
                logger.info("启用torch.compile优化...")
                logger.info("⚠️  首次编译可能需要5-15分钟，请耐心等待...")
            
            # 配置编译选项
            compile_mode = getattr(args.run, 'compile_mode', 'default')  # default, reduce-overhead, max-autotune
            compile_backend = getattr(args.run, 'compile_backend', 'inductor')  # inductor, aot_eager, cudagraphs
            
            try:
                import time
                start_time = time.time()
                
                if is_main_process:
                    logger.info(f"开始编译模型 (mode={compile_mode}, backend={compile_backend})...")
                
                model = torch.compile(
                    model, 
                    mode=compile_mode,
                    backend=compile_backend,
                    dynamic=True  # 支持动态形状，对于变长序列很重要
                )
                
                compile_time = time.time() - start_time
                if is_main_process:
                    logger.info(f"✅ torch.compile编译完成，耗时: {compile_time:.2f}秒")
                    
            except Exception as e:
                if is_main_process:
                    logger.warning(f"torch.compile启用失败: {e}，继续使用未编译模型")
        
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
        if is_main_process:
            logger.info(f"启用DistributedDataParallel，设备ID: {local_rank}")
    elif use_multi_gpus:
        # DataParallel模式
        if is_main_process:
            logger.info("启用数据并行(DataParallel)进行多GPU训练")
        
        # 在DataParallel包装之前应用torch.compile（如果启用）
        if hasattr(args.run, 'use_torch_compile') and args.run.use_torch_compile:
            if is_main_process:
                logger.info("启用torch.compile优化...")
            
            compile_mode = getattr(args.run, 'compile_mode', 'default')
            compile_backend = getattr(args.run, 'compile_backend', 'inductor')
            
            try:
                model = torch.compile(
                    model, 
                    mode=compile_mode,
                    backend=compile_backend,
                    dynamic=True
                )
                if is_main_process:
                    logger.info(f"torch.compile启用成功 (mode={compile_mode}, backend={compile_backend})")
            except Exception as e:
                if is_main_process:
                    logger.warning(f"torch.compile启用失败: {e}，继续使用未编译模型")
        
        model = nn.DataParallel(model)
        model = model.to(device)
    else:
        # 单GPU模式
        model = model.to(device)
        
        # 应用torch.compile（如果启用）
        if hasattr(args.run, 'use_torch_compile') and args.run.use_torch_compile:
            if is_main_process:
                logger.info("启用torch.compile优化...")
            
            compile_mode = getattr(args.run, 'compile_mode', 'default')
            compile_backend = getattr(args.run, 'compile_backend', 'inductor')
            
            try:
                model = torch.compile(
                    model, 
                    mode=compile_mode,
                    backend=compile_backend,
                    dynamic=True
                )
                if is_main_process:
                    logger.info(f"torch.compile启用成功 (mode={compile_mode}, backend={compile_backend})")
            except Exception as e:
                if is_main_process:
                    logger.warning(f"torch.compile启用失败: {e}，继续使用未编译模型")
    
    # 初始化计算成本分析器
    cost_analyzer = None
    if is_main_process:
        cost_analyzer = ComputationalCostAnalyzer(device_id=local_rank if use_ddp else 0)
        cost_analyzer.reset()
        logger.info("计算成本分析器已初始化")
    
    # 打印参数统计（使用新的统计函数）
    # 处理DDP和DataParallel包装的模型
    actual_model = model.module if hasattr(model, 'module') else model

    if is_main_process:
        # 使用计算成本分析模块进行参数统计
        param_stats = count_parameters(model)
        logger.info(f"模型参数总量: {param_stats['total_params']:,} ({param_stats['total_params_millions']:.2f}M)")
        logger.info(f"模型可训练参数数量: {param_stats['trainable_params']:,} ({param_stats['trainable_params_millions']:.2f}M)")
        
        # 打印encoder参数统计
        encoder_stats = count_encoder_parameters(model)
        if encoder_stats:
            logger.info("各Encoder参数量:")
            for name, stats in encoder_stats.items():
                if not name.startswith('_'):
                    logger.info(f"  {name}: {stats['total_params']:,} (类型: {stats.get('encoder_type', 'N/A')})")
    
    # 用于保存可用的模型路径
    available_models = {}
    
    # 训练模式
    if mode in ["train", "train_test"]:
        # 检查是否需要预训练
        use_pretrain = getattr(args.model, 'use_pretrain', False)
        
        if use_pretrain:
            if is_main_process:
                logger.info("=" * 60)
                logger.info("检测到预训练配置，开始加载无标签数据进行预训练...")
                logger.info("=" * 60)
            
            # 创建无标签数据集
            pretrain_dataset = DatasetClass(
                data_dir=data_dir,
                split="no_label",  # 使用无标签数据
                normalize=True,
                use_mask=args.model.use_mask,
                data_amount_percentage=1.0,  # 预训练使用全部无标签数据
                data_feature_missing_percentage=0.0,
                data_modality_missing_percentage=0.0,
                seed=args.run.seed
            )
            
            if is_main_process:
                logger.info(f"无标签预训练数据集大小: {len(pretrain_dataset)}")
            
            # 创建预训练数据加载器
            pretrain_batch_size = getattr(args.data, 'pretrain_batch_size', batch_size)
            
            if use_ddp:
                pretrain_sampler = DistributedSampler(pretrain_dataset, num_replicas=world_size, rank=rank, shuffle=True)
                pretrain_loader = DataLoader(
                    pretrain_dataset,
                    batch_size=pretrain_batch_size,
                    sampler=pretrain_sampler,
                    num_workers=num_workers,
                    collate_fn=pretrain_dataset.collate_fn,
                    pin_memory=pin_memory,
                    persistent_workers=persistent_workers,
                    prefetch_factor=prefetch_factor if num_workers > 0 else None
                )
            else:
                pretrain_loader = DataLoader(
                    pretrain_dataset,
                    batch_size=pretrain_batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    collate_fn=pretrain_dataset.collate_fn,
                    pin_memory=pin_memory,
                    persistent_workers=persistent_workers,
                    prefetch_factor=prefetch_factor if num_workers > 0 else None
                )
            
            # 创建预训练优化器
            pretrain_lr = float(getattr(args.run, 'pretrain_learning_rate', args.run.learning_rate))
            pretrain_weight_decay = float(args.run.weight_decay)
            pretrain_optimizer = optim.Adam(model.parameters(), lr=pretrain_lr, weight_decay=pretrain_weight_decay)
            
            # 检查是否使用交替训练模式
            use_alternating_pretrain = getattr(args.model, 'use_alternating_pretrain', False)
            
            if use_alternating_pretrain:
                # 交替训练模式：不单独执行预训练，在train函数中每个epoch交替进行
                if is_main_process:
                    logger.info("=" * 60)
                    logger.info("使用交替训练模式：每个epoch内先对比学习再分类训练")
                    logger.info("=" * 60)
            else:
                # 传统模式：先执行单独的预训练阶段
                pretrain_loss = pretrain(
                    args=args,
                    model=model,
                    pretrain_loader=pretrain_loader,
                    optimizer=pretrain_optimizer,
                    exp_dir=exp_dir if is_main_process else None,
                    device=device,
                    use_ddp=use_ddp,
                    rank=rank,
                    world_size=world_size
                )
                
                if is_main_process:
                    logger.info(f"预训练完成，最终损失: {pretrain_loss:.4f}")
                    logger.info("=" * 60)
                    logger.info("开始有标签训练阶段...")
                    logger.info("=" * 60)
                
                # 传统模式下，正常训练不需要pretrain_loader
                pretrain_loader = None
                pretrain_optimizer = None
        
        # 创建优化器
        optimizer = get_optimizer(model, args)
        
        # 创建学习率调度器，传入train_loader
        scheduler = get_scheduler(optimizer, args, train_loader)
        
        # 训练模型
        if is_main_process:
            logger.info("开始训练...")
        
        # 在DDP模式下，所有进程都参与训练，但只有主进程保存模型
        if use_ddp:
            # DDP训练：所有进程都参与，但只有主进程保存模型
            available_models = train(
                args=args,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                exp_dir=exp_dir if is_main_process else None,
                device=device,
                use_ddp=use_ddp,
                rank=rank,
                world_size=world_size,
                pretrain_loader=pretrain_loader if use_pretrain else None,
                pretrain_optimizer=pretrain_optimizer if use_pretrain else None,
                cost_analyzer=cost_analyzer
            )
        else:
            # 单GPU或DataParallel训练
            available_models = train(
                args=args,
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                exp_dir=exp_dir,
                device=device,
                use_ddp=False,
                rank=0,
                world_size=1,
                pretrain_loader=pretrain_loader if use_pretrain else None,
                pretrain_optimizer=pretrain_optimizer if use_pretrain else None,
                cost_analyzer=cost_analyzer
            )
        
        # 显示所有已保存的模型（只在主进程中）
        if is_main_process:
            logger.info("训练结束! 已保存的最佳模型:")
            for metric, model_path in available_models.items():
                logger.info(f"  指标 '{metric}': {model_path}")
    
    # 测量推理延迟和生成计算成本报告（在测试之前）
    if is_main_process and cost_analyzer is not None:
        logger.info("\n" + "=" * 60)
        logger.info("开始测量推理延迟...")
        logger.info("=" * 60)
        
        # 使用测试数据加载器测量推理延迟
        latency_stats = cost_analyzer.measure_inference_latency(
            model=model,
            data_loader=test_loader,
            device=device,
            num_batches=20,  # 测量20个批次
            warmup_batches=3  # 预热3个批次
        )
        
        if latency_stats:
            logger.info(f"推理延迟测量完成:")
            logger.info(f"  测量批次数: {latency_stats.get('num_batches_measured', 0)}")
            logger.info(f"  测量样本数: {latency_stats.get('total_samples_measured', 0)}")
            logger.info(f"  平均每批次延迟: {latency_stats.get('avg_batch_latency_ms', 0):.2f} ms")
            logger.info(f"  平均每样本延迟: {latency_stats.get('avg_per_sample_latency_ms', 0):.4f} ms")
            logger.info(f"  吞吐量: {latency_stats.get('throughput_samples_per_sec', 0):.1f} samples/sec")
        
        # 记录最终显存快照
        cost_analyzer.record_memory_snapshot("before_test")
        
        # 生成完整的计算成本报告
        logger.info("\n生成计算成本分析报告...")
        cost_report = cost_analyzer.generate_report(
            model=model,
            args=args,
            exp_dir=exp_dir,
            additional_info={
                'batch_size': args.data.batch_size,
                'num_workers': args.data.num_workers,
                'train_dataset_size': len(train_dataset),
                'val_dataset_size': len(val_dataset),
                'test_dataset_size': len(test_dataset),
            }
        )
        
        # 打印计算成本摘要
        print_computational_cost_summary(cost_report)
    
    # 测试模式
    if mode in ["test", "train_test"]:
        # 查找可用的模型（只在主进程中）
        if is_main_process:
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
                if use_ddp:
                    cleanup_ddp()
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
        else:
            # 非主进程等待主进程的模型选择
            avg_models = {}
        
        # 在DDP模式下，需要同步模型列表到所有进程
        if use_ddp:
            # 简化的模型列表同步：只同步模型数量和路径
            if rank == 0:
                model_paths = list(avg_models.values())
                model_metrics = list(avg_models.keys())
                num_models = len(model_paths)
            else:
                num_models = 0
                model_paths = []
                model_metrics = []
            
            # 广播模型数量
            num_models_tensor = torch.tensor([num_models], device=device)
            dist.broadcast(num_models_tensor, src=0)
            num_models = num_models_tensor.item()
            
            # 为非主进程准备空列表
            if rank != 0:
                model_paths = [''] * num_models
                model_metrics = [''] * num_models
            
            # 逐个广播模型信息（简化版本）
            for i in range(num_models):
                if rank == 0:
                    # 主进程：准备要广播的字符串
                    metric_str = model_metrics[i]
                    path_str = model_paths[i]
                else:
                    # 非主进程：准备接收
                    metric_str = ''
                    path_str = ''
                
                # 使用对象列表进行广播（PyTorch支持）
                metric_list = [metric_str]
                path_list = [path_str]
                dist.broadcast_object_list(metric_list, src=0)
                dist.broadcast_object_list(path_list, src=0)
                
                if rank != 0:
                    model_metrics[i] = metric_list[0]
                    model_paths[i] = path_list[0]
            
            # 重建avg_models字典
            if rank != 0:
                avg_models = dict(zip(model_metrics, model_paths))
        
        # 现在所有进程都有相同的模型列表，开始测试
        all_test_results = {}
        for metric, model_path in avg_models.items():
        
            logger.info(f"\n[Rank {rank}] 测试指标 '{metric}' 的最佳模型")
            
            # 所有进程都加载模型（确保参数一致）
            checkpoint = torch.load(model_path, weights_only=False, map_location='cpu')
            
        
            logger.info(f"\n[Rank {rank}] 成功load checkpoint")
            
            # 处理不同模式下的模型加载
            use_ddp_for_loading = use_ddp
            use_multi_gpus_for_loading = use_multi_gpus
            
            if use_ddp_for_loading:
                logger.info(f"\n[Rank {rank}] use_ddp_for_loading")
                
                # DDP模式：模型期望有module.前缀
                if not any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
                    # 保存的模型没有module.前缀，需要添加
                    logger.info(f"\n[Rank {rank}] 0")
                    model.load_state_dict({f"module.{k}": v for k, v in checkpoint["model_state_dict"].items()})
                else:
                    # 保存的模型已有module.前缀，直接加载
                    logger.info(f"\n[Rank {rank}] 1")
                    model.load_state_dict(checkpoint["model_state_dict"])
            elif use_multi_gpus_for_loading and not any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
                # DataParallel模式：单GPU保存的模型加载到多GPU
                model.load_state_dict({f"module.{k}": v for k, v in checkpoint["model_state_dict"].items()})
            elif not use_multi_gpus_for_loading and any(k.startswith('module.') for k in checkpoint["model_state_dict"].keys()):
                # 单GPU模式：多GPU保存的模型加载到单GPU
                model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint["model_state_dict"].items()})
            else:
                # 正常加载
                model.load_state_dict(checkpoint["model_state_dict"])
            
            
            logger.info(f"[Rank {rank}] 加载模型: {model_path}, 来自 epoch {checkpoint.get('epoch', 'unknown')}")
            
            # 确保所有进程都加载完成
            if use_ddp:
                dist.barrier()
                logger.info(f"[Rank {rank}] 所有进程都加载完成")
            
            # 所有进程都参与测试
            test_results = test(
                args=args,
                model=model,
                test_loader=test_loader,
                exp_dir=exp_dir if is_main_process else None,
                device=device,
                metric=metric,
                load_model=False,  # 已经加载了模型，不需要再次加载
                ddp_mode=use_ddp,
                rank=rank,
                world_size=world_size
            )
            
            # 只在主进程中收集结果
            if is_main_process:
                all_test_results[metric] = test_results
        
        # 结果汇总（只在主进程中）
        if is_main_process:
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
    
    if is_main_process:
        logger.info(f"实验完成! 结果保存在: {exp_dir}")
    
    # 清理DDP环境
    if use_ddp:
        cleanup_ddp()


if __name__ == "__main__":
    main()
