from __future__ import absolute_import
from __future__ import print_function

import os
import numpy as np
import torch
from torch.utils.data import DataLoader
import logging
from sklearn import metrics
from typing import Dict, List, Optional, Union, Any, Tuple
import matplotlib.pyplot as plt
import torch.distributed as dist

# 获取logger实例
logger = logging.getLogger()

def print_metrics_binary(y_true, predictions, verbose=1):
    """
    计算并打印二分类任务的评估指标
    
    Args:
        y_true: 真实标签
        predictions: 模型预测结果，可以是概率或logits
        verbose: 是否打印详细信息
        
    Returns:
        包含各种评估指标的字典
    """
    predictions = np.array(predictions)
    if len(predictions.shape) == 1:
        predictions = np.stack([1 - predictions, predictions]).transpose((1, 0))

    cf = metrics.confusion_matrix(y_true, predictions.argmax(axis=1))
    if verbose:
        logger.info("confusion matrix:")
        logger.info(str(cf))
    cf = cf.astype(np.float32)

    acc = (cf[0][0] + cf[1][1]) / np.sum(cf)
    prec0 = cf[0][0] / (cf[0][0] + cf[1][0]) if (cf[0][0] + cf[1][0]) > 0 else 0
    prec1 = cf[1][1] / (cf[1][1] + cf[0][1]) if (cf[1][1] + cf[0][1]) > 0 else 0
    rec0 = cf[0][0] / (cf[0][0] + cf[0][1]) if (cf[0][0] + cf[0][1]) > 0 else 0
    rec1 = cf[1][1] / (cf[1][1] + cf[1][0]) if (cf[1][1] + cf[1][0]) > 0 else 0
    auroc = metrics.roc_auc_score(y_true, predictions[:, 1])

    (precisions, recalls, thresholds) = metrics.precision_recall_curve(y_true, predictions[:, 1])
    auprc = metrics.auc(recalls, precisions)
    minpse = np.max([min(x, y) for (x, y) in zip(precisions, recalls)])
    f1_score = 2*prec1*rec1/(prec1+rec1) if (prec1+rec1) > 0 else 0
    
    if verbose:
        logger.info("accuracy = {:.4f}".format(acc))
        logger.info("precision class 0 = {:.4f}".format(prec0))
        logger.info("precision class 1 = {:.4f}".format(prec1))
        logger.info("recall class 0 = {:.4f}".format(rec0))
        logger.info("recall class 1 = {:.4f}".format(rec1))
        logger.info("AUC of ROC = {:.4f}".format(auroc))
        logger.info("AUC of PRC = {:.4f}".format(auprc))
        logger.info("min(+P, Se) = {:.4f}".format(minpse))
        logger.info("f1_score = {:.4f}".format(f1_score))

    return {
        "acc": acc,
        "prec0": prec0,
        "prec1": prec1,
        "rec0": rec0,
        "rec1": rec1,
        "auroc": auroc,
        "auprc": auprc,
        "minpse": minpse,
        "f1_score": f1_score
    }


def print_metrics_multilabel(y_true, predictions, verbose=1):
    """
    计算并打印多标签分类任务的评估指标
    
    Args:
        y_true: 真实标签
        predictions: 模型预测结果
        verbose: 是否打印详细信息
        
    Returns:
        包含各种评估指标的字典
    """
    y_true = np.array(y_true)
    predictions = np.array(predictions)

    auc_scores = metrics.roc_auc_score(y_true, predictions, average=None)
    ave_auc_micro = metrics.roc_auc_score(y_true, predictions, average="micro")
    ave_auc_macro = metrics.roc_auc_score(y_true, predictions, average="macro")
    ave_auc_weighted = metrics.roc_auc_score(y_true, predictions, average="weighted")
    
    # 计算每个标签的精确率和召回率
    precision = dict()
    recall = dict()
    average_precision = dict()
    
    for i in range(y_true.shape[1]):
        precision[i], recall[i], _ = metrics.precision_recall_curve(y_true[:, i], predictions[:, i])
        average_precision[i] = metrics.average_precision_score(y_true[:, i], predictions[:, i])
    
    # 计算微平均精确率和召回率
    precision["micro"], recall["micro"], _ = metrics.precision_recall_curve(
        y_true.ravel(), predictions.ravel()
    )
    average_precision["micro"] = metrics.average_precision_score(y_true, predictions, average="micro")
    
    coverage_error = metrics.coverage_error(y_true, predictions)
    label_ranking_loss = metrics.label_ranking_loss(y_true, predictions)
    
    # 计算F1分数 (使用0.5作为阈值)
    pred_binary = predictions > 0.5
    f1_score_samples = metrics.f1_score(y_true, pred_binary, average="samples")
    f1_score_micro = metrics.f1_score(y_true, pred_binary, average="micro")
    f1_score_macro = metrics.f1_score(y_true, pred_binary, average="macro")
    
    if verbose:
        logger.info("ROC AUC scores for labels: {}".format(auc_scores))
        logger.info("ave_auc_micro = {:.4f}".format(ave_auc_micro))
        logger.info("ave_auc_macro = {:.4f}".format(ave_auc_macro))
        logger.info("ave_auc_weighted = {:.4f}".format(ave_auc_weighted))
        logger.info("Coverage error = {:.4f}".format(coverage_error))
        logger.info("Label ranking loss = {:.4f}".format(label_ranking_loss))
        logger.info("F1 score (samples) = {:.4f}".format(f1_score_samples))
        logger.info("F1 score (micro) = {:.4f}".format(f1_score_micro))
        logger.info("F1 score (macro) = {:.4f}".format(f1_score_macro))

    return {
        "auc_scores": auc_scores,
        "ave_auc_micro": ave_auc_micro,
        "ave_auc_macro": ave_auc_macro,
        "ave_auc_weighted": ave_auc_weighted,
        "average_precision": average_precision,
        "coverage_error": coverage_error,
        "label_ranking_loss": label_ranking_loss,
        "f1_score_samples": f1_score_samples,
        "f1_score_micro": f1_score_micro,
        "f1_score_macro": f1_score_macro
    }


def plot_roc_curve(y_true, y_pred, save_path=None):
    """
    绘制ROC曲线
    
    Args:
        y_true: 真实标签
        y_pred: 预测概率
        save_path: 保存图像的路径，如果为None则显示图像
    """
    fpr, tpr, _ = metrics.roc_curve(y_true, y_pred)
    roc_auc = metrics.auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return fpr, tpr, roc_auc


def plot_pr_curve(y_true, y_pred, save_path=None):
    """
    绘制精确率-召回率曲线
    
    Args:
        y_true: 真实标签
        y_pred: 预测概率
        save_path: 保存图像的路径，如果为None则显示图像
    """
    precision, recall, _ = metrics.precision_recall_curve(y_true, y_pred)
    pr_auc = metrics.auc(recall, precision)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
    plt.axhline(y=sum(y_true)/len(y_true), color='red', linestyle='--', label=f'Baseline (y_true mean = {sum(y_true)/len(y_true):.2f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
    return precision, recall, pr_auc


def evaluate_model(model, data_loader, device, tasks=None, sigmoid=True, threshold=0.5, plot=False, plot_dir=None, bootstrap=False, bootstrap_samples=1000, seed=42, ddp_mode=False, rank=0, world_size=1):
    """
    评估模型在给定数据加载器上的性能
    
    Args:
        model: 要评估的模型
        data_loader: 数据加载器
        device: 设备
        tasks: 任务列表，如果为None则评估模型的所有输出
        sigmoid: 是否对输出应用sigmoid
        threshold: 用于二值化预测的阈值
        plot: 是否绘制ROC和PR曲线
        plot_dir: 保存图表的目录
        bootstrap: 是否执行bootstrapping以获取指标的均值和标准差
        bootstrap_samples: bootstrapping采样次数
        seed: 随机种子
        ddp_mode: 是否为DDP模式
        rank: DDP rank
        world_size: DDP world size
        
    Returns:
        包含各种评估指标的字典
    """
    model.eval()
    
    # 如果未指定任务，获取模型的所有输出任务
    if tasks is None:
        # 获取一个批次数据进行推断
        batch = next(iter(data_loader))
        # 将数据移到指定设备
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)
        
        with torch.no_grad():
            outputs = model(batch)
            tasks = [key for key in outputs.keys() if key != 'representation']
    
    # 收集所有预测和真实标签
    all_predictions = {task: [] for task in tasks}
    all_labels = {task: [] for task in tasks}
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            # 将数据移到指定设备
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
            
            # 模型前向传播
            outputs = model(batch)
            
            # 收集预测和标签
            for task in tasks:
                # 如果需要则应用sigmoid
                if sigmoid:
                    pred = torch.sigmoid(outputs[task])
                else:
                    pred = outputs[task]
                
                # 对于prompt-based模型，如果输出是2维[no_logit, yes_logit]，只使用yes部分
                if len(pred.shape) == 2 and pred.shape[1] == 2:
                    # 只使用yes的logit/概率（第二维）
                    pred = pred[:, 1]
                
                all_predictions[task].append(pred.cpu())
                
                # 获取真实标签
                label_key = f'label_{task}'
                if label_key in batch:
                    label_data = batch[label_key].cpu()
                    
                    all_labels[task].append(label_data)
            
            # # 处理10个batch后break
            # if batch_idx >= 10:  # 0-9 是10个batch
            #     break
    
    # 连接所有批次的预测和标签
    for task in tasks:
        if all_predictions[task]:  # 确保有预测数据
            all_predictions[task] = torch.cat(all_predictions[task]).numpy()
        else:
            logger.warning(f"任务 {task} 没有收集到预测数据")
            all_predictions[task] = np.array([])
            
        if all_labels[task]:  # 确保有标签数据
            all_labels[task] = torch.cat(all_labels[task]).numpy()
        else:
            logger.warning(f"任务 {task} 没有收集到标签数据")
            all_labels[task] = np.array([])
    
    # DDP模式：收集所有进程的结果
    if ddp_mode and world_size > 1:
        # 添加超时保护的同步点
        try:
            logger.info(f"[Rank {rank}] 开始DDP结果收集同步...")
            dist.barrier()  # 第一个同步点
            logger.info(f"[Rank {rank}] 第一个同步点完成")
        except Exception as e:
            logger.error(f"[Rank {rank}] 第一个同步点失败: {e}")
            # 如果同步失败，返回空结果避免程序崩溃
            if rank != 0:
                return {"task_metrics": {}, "avg_metrics": {}}
            else:
                # 主进程继续处理本地数据
                logger.warning("主进程将使用本地数据继续评估")
        
        # 记录每个进程的数据量，用于验证完整性
        local_data_counts = {}
        
        # 使用all_gather收集所有进程的结果
        for task in tasks:
            if len(all_predictions[task]) > 0:
                try:
                    # 记录本地数据量
                    local_data_counts[task] = len(all_predictions[task])
                    
                    # 转换为tensor，使用更小的数据类型以减少通信开销
                    pred_tensor = torch.from_numpy(all_predictions[task]).to(device, dtype=torch.float16)
                    
                    # 确保标签是整数类型，避免浮点数导致的混合类型问题
                    labels_int = all_labels[task].astype(int)
                    label_tensor = torch.from_numpy(labels_int).to(device, dtype=torch.int32)
                    
                    logger.info(f"[Rank {rank}] 任务 {task}: 准备all_gather预测数据，形状={pred_tensor.shape}")
                    
                    # 收集所有进程的预测 - 添加超时保护
                    gathered_preds = [torch.zeros_like(pred_tensor) for _ in range(world_size)]
                    dist.all_gather(gathered_preds, pred_tensor)
                    logger.info(f"[Rank {rank}] 任务 {task}: 预测数据all_gather完成")
                    
                    # 收集所有进程的标签 - 添加超时保护
                    gathered_labels = [torch.zeros_like(label_tensor) for _ in range(world_size)]
                    dist.all_gather(gathered_labels, label_tensor)
                    logger.info(f"[Rank {rank}] 任务 {task}: 标签数据all_gather完成")
                    
                    # 只在主进程中合并结果
                    if rank == 0:
                        all_predictions[task] = torch.cat(gathered_preds).cpu().numpy()
                        all_labels[task] = torch.cat(gathered_labels).cpu().numpy().astype(int)  # 确保是整数
                        
                        # 验证数据完整性
                        total_samples = len(all_predictions[task])
                        logger.info(f"任务 {task}: 收集到 {total_samples} 个验证样本")
                        
                except Exception as e:
                    logger.error(f"[Rank {rank}] 任务 {task} 的all_gather操作失败: {e}")
                    # 如果all_gather失败，只使用本地数据
                    local_data_counts[task] = len(all_predictions[task])
                    if rank == 0:
                        logger.warning(f"任务 {task} 将仅使用主进程的本地数据进行评估")
            else:
                # 如果当前进程没有数据，记录为0
                local_data_counts[task] = 0
                if rank == 0:
                    logger.warning(f"任务 {task} 在进程 {rank} 中没有数据")
        
        # 收集所有进程的数据量统计 - 使用更稳定的方式
        try:
            if rank == 0:
                # 收集每个进程的数据量
                all_counts = [None for _ in range(world_size)]
                all_counts[0] = local_data_counts
                
                # 从其他进程收集数据量信息
                for i in range(1, world_size):
                    try:
                        count_tensor = torch.zeros(len(tasks), dtype=torch.int32, device=device)
                        dist.recv(count_tensor, src=i)
                        task_counts = {}
                        for j, task in enumerate(tasks):
                            task_counts[task] = count_tensor[j].item()
                        all_counts[i] = task_counts
                        logger.info(f"[Rank 0] 成功接收来自进程 {i} 的数据量统计")
                    except Exception as e:
                        logger.error(f"[Rank 0] 接收进程 {i} 数据量统计失败: {e}")
                        # 使用空统计作为fallback
                        all_counts[i] = {task: 0 for task in tasks}
                
                # 验证数据分布
                logger.info("=== 验证数据分布统计 ===")
                for task in tasks:
                    counts_per_process = [all_counts[i][task] for i in range(world_size)]
                    total_count = sum(counts_per_process)
                    logger.info(f"任务 {task}: 总样本数={total_count}, 各进程分布={counts_per_process}")
                    
                    # 检查数据分布是否合理
                    if total_count == 0:
                        logger.warning(f"任务 {task} 没有收集到任何验证数据！")
                    elif max(counts_per_process) - min(counts_per_process) > total_count * 0.2:
                        logger.warning(f"任务 {task} 的数据分布不均匀，可能影响验证结果准确性")
            else:
                # 非主进程发送数据量信息
                try:
                    count_tensor = torch.zeros(len(tasks), dtype=torch.int32, device=device)
                    for j, task in enumerate(tasks):
                        count_tensor[j] = local_data_counts[task]
                    dist.send(count_tensor, dst=0)
                    logger.info(f"[Rank {rank}] 成功发送数据量统计")
                except Exception as e:
                    logger.error(f"[Rank {rank}] 发送数据量统计失败: {e}")
        except Exception as e:
            logger.error(f"[Rank {rank}] 数据量统计收集失败: {e}")
        
        # 添加最终同步点 - 带有超时保护
        try:
            logger.info(f"[Rank {rank}] 开始最终同步...")
            dist.barrier()
            logger.info(f"[Rank {rank}] 最终同步完成")
        except Exception as e:
            logger.error(f"[Rank {rank}] 最终同步失败: {e}")
            # 即使同步失败，也要继续执行
        
        # 非主进程返回空结果
        if rank != 0:
            return {"task_metrics": {}, "avg_metrics": {}}
    
    # 评估结果（只在主进程或非DDP模式下执行）
    results = {}
    task_metrics = {}
    
    for task in tasks:
        if len(all_labels[task]) == 0:
            continue  # 跳过没有标签的任务
        
        # 检查任务类型（二分类或多标签）
        if len(all_labels[task].shape) == 1 or all_labels[task].shape[1] == 1:
            # 二分类任务
            if len(all_labels[task].shape) > 1:
                all_labels[task] = all_labels[task].reshape(-1)
                
            # 计算二分类指标
            task_metrics[task] = print_metrics_binary(
                all_labels[task], 
                all_predictions[task], 
                verbose=False
            )
            
            # 绘制ROC和PR曲线（只在主进程中）
            if plot and (not ddp_mode or rank == 0):
                if plot_dir is None:
                    plot_dir = '.'
                os.makedirs(plot_dir, exist_ok=True)
                
                # ROC曲线
                plot_roc_curve(
                    all_labels[task], 
                    all_predictions[task] if len(all_predictions[task].shape) == 1 else all_predictions[task][:, 1],
                    save_path=os.path.join(plot_dir, f'{task}_roc_curve.png')
                )
                
                # PR曲线
                plot_pr_curve(
                    all_labels[task], 
                    all_predictions[task] if len(all_predictions[task].shape) == 1 else all_predictions[task][:, 1],
                    save_path=os.path.join(plot_dir, f'{task}_pr_curve.png')
                )
                
            # 执行bootstrapping评估
            if bootstrap:
                logger.info(f"========================================开始 {task} 的 Bootstrap 测试!========================================")
                
                # 为bootstrapping准备数据
                y_true = all_labels[task]
                if len(all_predictions[task].shape) == 1:
                    # 如果预测是一维的，转换为二维（二分类）
                    y_pred = np.stack([1 - all_predictions[task], all_predictions[task]], axis=1)
                else:
                    y_pred = all_predictions[task]
                
                # 设置随机种子
                np.random.seed(seed)
                
                # 初始化bootstrap指标列表
                N = len(y_true)
                N_idx = np.arange(N)
                
                metrics_list = {
                    'auroc': [], 'auprc': [], 'minpse': [],
                    'acc': [], 'prec0': [], 'prec1': [],
                    'rec0': [], 'rec1': [], 'f1_score': []
                }
                
                # 执行bootstrap采样
                for i in range(bootstrap_samples):
                    boot_idx = np.random.choice(N_idx, N, replace=True)
                    boot_true = y_true[boot_idx]
                    boot_pred = y_pred[boot_idx]
                    
                    # 计算该样本的指标
                    test_ret = print_metrics_binary(boot_true, boot_pred, verbose=0)
                    
                    # 收集指标
                    for metric in metrics_list.keys():
                        if metric in test_ret:
                            metrics_list[metric].append(test_ret[metric])
                
                # 计算并记录bootstrap指标的均值和标准差
                bootstrap_results = {}
                for metric, values in metrics_list.items():
                    if values:  # 确保有值
                        mean_val = np.mean(values)
                        std_val = np.std(values)
                        bootstrap_results[metric] = (mean_val, std_val)
                        logger.info(f'{metric} {mean_val:.4f}({std_val:.4f})')
                
                # 添加bootstrap结果到任务指标
                task_metrics[task]['bootstrap'] = bootstrap_results
                
        else:
            # 多标签分类任务
            task_metrics[task] = print_metrics_multilabel(
                all_labels[task], 
                all_predictions[task], 
                verbose=0
            )
            
            # 对多标签任务也可以实现bootstrapping，如果需要的话
            # 但这需要额外的实现
    
    results['task_metrics'] = task_metrics
    
    # 计算平均性能
    if task_metrics:
        avg_metrics = {}
        for metric in ['auroc', 'auprc', 'minpse']:
            values = [tm[metric] for tm in task_metrics.values() if metric in tm]
            if values:
                avg_metrics[f'avg_{metric}'] = sum(values) / len(values)
        
        results['avg_metrics'] = avg_metrics
        
        # 打印平均性能（只在主进程中）
        if not ddp_mode or rank == 0:
            logger.info("\n平均性能指标:")
            for metric, value in avg_metrics.items():
                logger.info(f"{metric} = {value:.4f}")
    
    return results


def evaluate_mimic4_tasks(args, model, data_loader, device, plot=False, plot_dir=None, bootstrap=False, bootstrap_samples=1000, seed=42, ddp_mode=False, rank=0, world_size=1, sigmoid=True):
    """
    评估MIMIC-IV数据集上的模型性能（死亡率、长期住院、再入院）
    
    Args:
        args: 配置参数，包含任务列表
        model: 要评估的模型
        data_loader: 数据加载器
        device: 设备
        plot: 是否绘制ROC和PR曲线
        plot_dir: 保存图表的目录
        bootstrap: 是否执行bootstrapping以获取指标的均值和标准差
        bootstrap_samples: bootstrapping采样次数
        seed: 随机种子
        ddp_mode: 是否为DDP模式
        rank: DDP rank
        world_size: DDP world size
        sigmoid: 是否对输出应用sigmoid，由调用方根据模型类型决定
        
    Returns:
        包含各种评估指标的字典
    """
    # 确定要评估的任务列表
    if args is not None and hasattr(args, 'run') and hasattr(args.run, 'tasks'):
        # 从配置中获取任务列表
        mimic4_tasks = args.run.tasks
    else:
        logger.error("缺少相关task配置'")
        raise ValueError("缺少相关task配置")
    
    task_names = {
        "mortality": "死亡率", 
        "longstay": "长期住院", 
        "readmission": "再入院",
        "IOP": "眼内压升高"
    }
    
    logger.info("开始评估MIMIC-IV任务...")
    results = evaluate_model(
        model=model,
        data_loader=data_loader,
        device=device,
        tasks=mimic4_tasks,
        sigmoid=sigmoid,  # 使用传入的sigmoid参数
        plot=plot,
        plot_dir=plot_dir,
        bootstrap=bootstrap,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
        ddp_mode=ddp_mode,
        rank=rank,
        world_size=world_size
    )
    
    # 打印MIMIC-IV特定报告
    logger.info("\n===================== MIMIC-IV任务评估 =====================")
    for task in mimic4_tasks:
        if task in results['task_metrics']:
            tm = results['task_metrics'][task]
            logger.info(f"\n{task_names[task]} ({task}):")
            logger.info(f"  AUROC: {tm['auroc']:.4f}")
            logger.info(f"  AUPRC: {tm['auprc']:.4f}")
            logger.info(f"  F1分数: {tm['f1_score']:.4f}")
            logger.info(f"  准确率: {tm['acc']:.4f}")
            logger.info(f"  精确率 (类别1): {tm['prec1']:.4f}")
            logger.info(f"  召回率 (类别1): {tm['rec1']:.4f}")
            
            # 如果存在bootstrap结果，也打印这些信息
            if bootstrap and 'bootstrap' in tm:
                logger.info("\n  Bootstrap统计 (均值±标准差):")
                for metric, (mean, std) in tm['bootstrap'].items():
                    logger.info(f"  {metric}: {mean:.4f}±{std:.4f}")
    logger.info("=============================================================")
    
    return results


def get_threshold_metrics(y_true, y_pred, threshold=0.5):
    """
    计算给定阈值下的指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测概率
        threshold: 二值化阈值
        
    Returns:
        包含各种评估指标的字典
    """
    # 将预测概率二值化
    y_pred_binary = (y_pred > threshold).astype(int)
    
    # 计算指标
    acc = metrics.accuracy_score(y_true, y_pred_binary)
    precision = metrics.precision_score(y_true, y_pred_binary)
    recall = metrics.recall_score(y_true, y_pred_binary)
    f1 = metrics.f1_score(y_true, y_pred_binary)
    
    return {
        'threshold': threshold,
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def find_optimal_threshold(y_true, y_pred, metric='f1', thresholds=None):
    """
    寻找最优阈值
    
    Args:
        y_true: 真实标签
        y_pred: 预测概率
        metric: 优化的指标
        thresholds: 要测试的阈值列表
        
    Returns:
        最优阈值和对应的指标
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.05)
    
    best_metric = 0
    best_threshold = 0.5  # 默认阈值
    results = []
    
    for threshold in thresholds:
        metrics_dict = get_threshold_metrics(y_true, y_pred, threshold)
        results.append(metrics_dict)
        
        # 找到最优指标
        if metrics_dict[metric] > best_metric:
            best_metric = metrics_dict[metric]
            best_threshold = threshold
    
    return best_threshold, results 