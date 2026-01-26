"""
MoE路由分析 - 多任务版本

加载三个独立训练的单任务模型，分别分析后合并结果：
1. 不同模态对不同专家激活的热力图（三个任务并排）
2. 缺失特征vs原有数据对不同专家激活的热力图

x轴都是专家
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
from tqdm import tqdm
import argparse
import copy

# 设置字体
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150

sys.path.append('/data/zch/mimic_iv_exp/1project')
from dataset import *
from model import *
from utils.DotDict import DotDict
from torch.utils.data import DataLoader


def collect_routing_data_single_task(model, test_loader, device, config, task_name, num_batches=50):
    """收集单个任务模型的路由数据"""
    actual_model = model.module if hasattr(model, 'module') else model
    modality_config = config.model.modality_config
    
    # 专家数量
    num_shared = config.model.moe_num_shared_experts
    num_specific = config.model.moe_num_specific_experts
    num_experts = num_shared + num_specific
    top_k = config.model.moe_top_k
    
    # 模态名称（task作为第一个模态）
    modality_names = ['task'] + list(modality_config.keys())
    modality_name_to_id = {name: idx for idx, name in enumerate(modality_names)}
    
    print(f"\n  [{task_name}] 模态列表: {modality_names}")
    print(f"  [{task_name}] 专家数量: {num_experts}, Top-k: {top_k}")
    
    # 收集数据结构
    collected = {
        'router_logits': [],
        'modality_ids': [],
        'original_masks': [],
        'labels': [],
    }
    
    # num_batches <= 0 表示使用全部数据
    total_batches = len(test_loader) if num_batches <= 0 else min(num_batches, len(test_loader))
    print(f"  [{task_name}] 收集数据 ({total_batches} batches)...")
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, total=total_batches, desc=f"  {task_name}")):
            if num_batches > 0 and batch_idx >= num_batches:
                break
            
            # 移动数据到设备
            for key in batch:
                if isinstance(batch[key], torch.Tensor):
                    batch[key] = batch[key].to(device)
            
            # 获取batch_size
            for value in batch.values():
                if isinstance(value, torch.Tensor):
                    batch_size = value.size(0)
                    break
            
            # Forward
            outputs = model(batch)
            
            # 获取路由logits
            if 'router_logits' in outputs and outputs['router_logits']:
                router_logits = outputs['router_logits'][-1]
                collected['router_logits'].append(router_logits.detach().cpu())
            
            # 构建modality_ids
            seq_parts = []
            
            # Task tokens (单任务只有1个)
            task_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
            seq_parts.append(task_ids)
            
            # 各模态tokens
            for modality_name, mod_config in modality_config.items():
                modality_type = mod_config["type"]
                modality_id = modality_name_to_id[modality_name]
                
                if modality_type == "static":
                    input_dim = mod_config["input_dim"]
                    mod_ids = torch.full((batch_size, input_dim), modality_id, dtype=torch.long, device=device)
                    seq_parts.append(mod_ids)
                elif modality_type == "temporal":
                    input_dim = mod_config["input_dim"]
                    mod_ids = torch.full((batch_size, input_dim), modality_id, dtype=torch.long, device=device)
                    seq_parts.append(mod_ids)
                elif modality_type == "text":
                    mod_ids = torch.full((batch_size, 1), modality_id, dtype=torch.long, device=device)
                    seq_parts.append(mod_ids)
            
            modality_ids = torch.cat(seq_parts, dim=1)
            collected['modality_ids'].append(modality_ids.detach().cpu())
            
            # 收集原始mask
            original_masks = {}
            for modality_name, mod_config in modality_config.items():
                modality_type = mod_config["type"]
                if modality_type in ["static", "temporal"]:
                    if f'{modality_name}_mask' in batch:
                        original_masks[modality_name] = batch[f'{modality_name}_mask'].detach().cpu()
                elif modality_type == "text":
                    # 对于text模态，根据文本是否存在来创建mask
                    # 文本存在=True，文本缺失=False
                    if f'{modality_name}_texts' in batch:
                        text_sequences = batch[f'{modality_name}_texts']
                        text_mask = torch.zeros(batch_size, 1, dtype=torch.bool)
                        # print(text_sequences)
                        for b_idx, sample_texts in enumerate(text_sequences):
                            # 如果文本列表非空，则存在
                            # print(len(sample_texts[0]))
                            if len(sample_texts[0]) > 100 and sample_texts[0] != "Null":
                                
                                text_mask[b_idx, 0] = True
                            else:
                                print(sample_texts[0])
                        original_masks[modality_name] = text_mask
            collected['original_masks'].append(original_masks)
            
            # 收集标签
            label_key = f'label_{task_name}'
            if label_key in batch:
                collected['labels'].append(batch[label_key].detach().cpu())
    
    return collected, modality_names, num_experts, top_k


def load_model_and_collect(model_path, config, task_name, test_loader, device, num_batches):
    """加载单个模型并收集数据"""
    print(f"\n{'='*60}")
    print(f"加载模型: {task_name}")
    print(f"{'='*60}")
    
    # 修改config的tasks为当前任务
    config_copy = copy.deepcopy(config)
    config_copy.run.tasks = [task_name]
    
    # 创建模型
    architecture = config_copy.model.architecture
    feature_dims = test_loader.dataset.get_feature_dims()
    label_dims = {task_name: 1}
    
    model = globals()[architecture](
        config_copy, input_dims=feature_dims,
        hidden_dim=config_copy.model.hidden_dim,
        output_dims=label_dims
    )
    
    # 加载权重
    print(f"  加载权重: {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model_state_dict']
    if any(k.startswith('module.') for k in state_dict.keys()):
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f"  Missing keys: {len(missing_keys)}")
    if unexpected_keys:
        print(f"  Unexpected keys: {len(unexpected_keys)}")
    
    model = model.to(device)
    model.eval()
    print(f"  加载完成，epoch {checkpoint.get('epoch', '?')}")
    
    # 收集路由数据
    collected, modality_names, num_experts, top_k = collect_routing_data_single_task(
        model, test_loader, device, config_copy, task_name, num_batches
    )
    
    print(f"  [{task_name}] 收集完成: {len(collected['router_logits'])} batches")
    
    # 释放模型内存
    del model
    torch.cuda.empty_cache()
    
    return collected, modality_names, num_experts, top_k


def compute_task_activation_matrix(collected, modality_names, num_experts, top_k, task_name):
    """计算单个任务的模态-专家激活矩阵（使用所有样本，不区分正负）"""
    if not collected['router_logits']:
        print(f"  [{task_name}] 没有路由数据")
        return None, 0
    
    # 合并数据
    all_logits = torch.cat(collected['router_logits'], dim=0)
    all_modality_ids = torch.cat(collected['modality_ids'], dim=0)
    
    # 计算top-k选择
    router_probs = F.softmax(all_logits, dim=-1)
    top_k_probs, top_k_indices = torch.topk(router_probs, top_k, dim=-1)
    
    total_samples, seq_len, _ = all_logits.shape
    
    # 计算模态-专家激活矩阵（使用所有样本）
    matrix = np.zeros((len(modality_names), num_experts))
    token_counts = np.zeros(len(modality_names))
    
    for modality_id, modality_name in enumerate(modality_names):
        for sample_idx in range(total_samples):
            mod_mask = (all_modality_ids[sample_idx] == modality_id)
            if mod_mask.sum() > 0:
                sample_topk = top_k_indices[sample_idx][mod_mask]  # [num_tokens, top_k]
                for expert_idx in range(num_experts):
                    matrix[modality_id, expert_idx] += (sample_topk == expert_idx).sum().item()
                token_counts[modality_id] += mod_mask.sum().item()
    
    # 归一化为频率
    for i in range(len(modality_names)):
        if token_counts[i] > 0:
            matrix[i] = matrix[i] / (token_counts[i] * top_k) * 100
    
    print(f"  [{task_name}] 统计了 {int(token_counts.sum())} 个tokens，{total_samples} 个样本")
    
    return matrix, int(token_counts.sum())


def plot_combined_modality_expert_heatmap(task_matrices, modality_names, num_experts, top_k, save_dir):
    """绘制三个任务合并的模态-专家激活热力图"""
    print("\n绘制图1: 模态-专家激活热力图（三任务并排）...")
    
    tasks = list(task_matrices.keys())
    num_tasks = len(tasks)
    
    if num_tasks == 0:
        print("没有可用的任务数据")
        return
    
    # 找到全局最大值用于统一colorbar
    vmax = max(m.max() for m in task_matrices.values() if m is not None)
    vmin = 0
    
    task_display_names = {
        'mortality': 'Mortality',
        'longstay': 'Long Stay',
        'readmission': 'Readmission'
    }
    
    # 计算合适的figure大小，让图更扁
    # 每个子图宽度一致，使用gridspec确保大小相同
    num_modalities = len(modality_names)
    cell_width = 0.5  # 每个格子的宽度
    cell_height = 0.4  # 每个格子的高度
    
    subplot_width = num_experts * cell_width + 1  # 每个子图宽度
    subplot_height = num_modalities * cell_height + 0.5  # 子图高度
    cbar_width = 0.8  # colorbar宽度
    
    fig_width = subplot_width * num_tasks + cbar_width
    fig_height = subplot_height
    
    # 使用gridspec确保子图大小一致
    fig = plt.figure(figsize=(fig_width, fig_height))
    
    # 创建gridspec，给colorbar预留空间
    gs = fig.add_gridspec(1, num_tasks + 1, width_ratios=[1]*num_tasks + [0.05], wspace=0.15)
    
    axes = [fig.add_subplot(gs[0, i]) for i in range(num_tasks)]
    cbar_ax = fig.add_subplot(gs[0, num_tasks])
    
    for idx, task_name in enumerate(tasks):
        matrix = task_matrices[task_name]
        ax = axes[idx]
        
        # 绘制热力图，不单独显示colorbar
        im = sns.heatmap(matrix,
                   xticklabels=[f'E{i}' for i in range(num_experts)],
                   yticklabels=[m.capitalize() for m in modality_names] if idx == 0 else False,
                   annot=True, fmt='.1f', annot_kws={'size': 8},
                   cmap='YlOrRd',
                   vmin=vmin, vmax=vmax,
                   ax=ax,
                   cbar=False,
                   square=False)
        
        ax.set_xlabel('Expert', fontsize=10)
        if idx == 0:
            ax.set_ylabel('Modality', fontsize=10)
        else:
            ax.set_ylabel('')
        
        # 设置x轴标签字体大小
        ax.tick_params(axis='x', labelsize=8)
        ax.tick_params(axis='y', labelsize=9)
        
        # 添加任务名称作为子图标题
        ax.set_title(task_display_names[task_name], fontsize=11, fontweight='bold')
    
    # 添加统一的colorbar
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap='YlOrRd', norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label('Activation %', fontsize=10)
    cbar.ax.tick_params(labelsize=8)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'fig1_modality_expert_by_task.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"  保存到: {save_path}")


def compute_missing_vs_present_matrix(collected, modality_names, num_experts, top_k, modality_config):
    """计算缺失vs存在特征的专家激活矩阵"""
    if not collected['router_logits'] or not collected['original_masks']:
        return None, None, None
    
    # 合并数据
    all_logits = torch.cat(collected['router_logits'], dim=0)
    all_modality_ids = torch.cat(collected['modality_ids'], dim=0)
    
    router_probs = F.softmax(all_logits, dim=-1)
    top_k_probs, top_k_indices = torch.topk(router_probs, top_k, dim=-1)
    
    total_samples, seq_len, _ = all_logits.shape
    
    # 不含task的模态（包含text模态如radiology）
    feature_modalities = [m for m in modality_names 
                         if m != 'task' and m in modality_config]
    
    # 统计矩阵
    row_labels = []
    for mod in feature_modalities:
        row_labels.append(f'{mod.capitalize()} (Exist)')
        row_labels.append(f'{mod.capitalize()} (Missing)')
    
    matrix = np.zeros((len(row_labels), num_experts))
    token_counts = np.zeros(len(row_labels))
    
    # 遍历每个batch的原始mask
    sample_offset = 0
    
    for batch_idx, original_masks in enumerate(collected['original_masks']):
        if not original_masks:
            continue
        
        batch_size = None
        for mask in original_masks.values():
            batch_size = mask.shape[0]
            break
        
        if batch_size is None:
            continue
        
        for modality_name in feature_modalities:
            if modality_name not in original_masks:
                continue
            
            mask = original_masks[modality_name]
            modality_id = modality_names.index(modality_name)
            row_present = row_labels.index(f'{modality_name.capitalize()} (Exist)')
            row_missing = row_labels.index(f'{modality_name.capitalize()} (Missing)')
            
            for b in range(batch_size):
                sample_idx = sample_offset + b
                if sample_idx >= total_samples:
                    break
                
                mod_mask = (all_modality_ids[sample_idx] == modality_id)
                if mod_mask.sum() == 0:
                    continue
                
                # 判断特征是否缺失
                if len(mask.shape) == 2 and mask.shape[1] == 1:  # text模态 [batch, 1]
                    # Text模态：只有一个token，mask[b, 0]==True表示存在
                    token_positions = mod_mask.nonzero(as_tuple=True)[0]
                    if len(token_positions) > 0:
                        token_pos = token_positions[0]
                        token_topk = top_k_indices[sample_idx, token_pos]
                        
                        # text模态：mask==False表示缺失
                        is_missing = not mask[b, 0].item()
                        row_idx = row_missing if is_missing else row_present
                        
                        for expert_idx in range(num_experts):
                            if (token_topk == expert_idx).any():
                                matrix[row_idx, expert_idx] += 1
                        token_counts[row_idx] += 1
                
                elif len(mask.shape) == 2:  # 静态模态 [batch, features]
                    sample_mask = mask[b]
                    num_features = sample_mask.shape[0]
                    token_positions = mod_mask.nonzero(as_tuple=True)[0]
                    
                    for feat_idx in range(min(num_features, len(token_positions))):
                        token_pos = token_positions[feat_idx]
                        token_topk = top_k_indices[sample_idx, token_pos]
                        
                        # 静态特征：mask==0表示缺失
                        is_missing = (sample_mask[feat_idx] == 0)
                        row_idx = row_missing if is_missing else row_present
                        
                        for expert_idx in range(num_experts):
                            if (token_topk == expert_idx).any():
                                matrix[row_idx, expert_idx] += 1
                        token_counts[row_idx] += 1
                                
                elif len(mask.shape) == 3:  # 时序模态 [batch, seq, features]
                    sample_mask = mask[b]
                    # 时序特征：对每个特征，sum==0 表示完全缺失
                    feature_sum = sample_mask.float().sum(dim=0)
                    
                    num_features = feature_sum.shape[0]
                    token_positions = mod_mask.nonzero(as_tuple=True)[0]
                    
                    for feat_idx in range(min(num_features, len(token_positions))):
                        token_pos = token_positions[feat_idx]
                        token_topk = top_k_indices[sample_idx, token_pos]
                        
                        # 时序特征：sum==0表示该特征完全缺失
                        is_missing = (feature_sum[feat_idx] == 0)
                        row_idx = row_missing if is_missing else row_present
                        
                        for expert_idx in range(num_experts):
                            if (token_topk == expert_idx).any():
                                matrix[row_idx, expert_idx] += 1
                        token_counts[row_idx] += 1
        
        sample_offset += batch_size
    
    # 归一化为频率（每个token选择top_k个专家，所以总选择次数是token_counts * top_k）
    for i in range(len(row_labels)):
        if token_counts[i] > 0:
            matrix[i] = matrix[i] / (token_counts[i] * top_k) * 100
    
    return matrix, row_labels, token_counts


def plot_combined_missing_vs_present_heatmap(all_task_matrices, modality_names, num_experts, top_k, 
                                              modality_config, save_dir):
    """绘制缺失vs存在特征的合并热力图"""
    print("\n绘制图2: 缺失vs存在特征的专家激活热力图...")
    
    # 合并所有任务的矩阵（取平均）
    valid_matrices = []
    row_labels = None
    token_counts_total = None
    
    for task_name, (matrix, labels, counts) in all_task_matrices.items():
        if matrix is not None:
            valid_matrices.append(matrix)
            if row_labels is None:
                row_labels = labels
                token_counts_total = counts.copy()
            else:
                token_counts_total += counts
    
    if not valid_matrices:
        print("没有可用的缺失/存在数据")
        return
    
    # 平均矩阵
    avg_matrix = np.mean(valid_matrices, axis=0)
    
    # 打印统计
    print("  Token统计（合并所有任务）:")
    for i, label in enumerate(row_labels):
        print(f"    {label}: {int(token_counts_total[i])} tokens")
    
    # 绘制热力图 - 更扁的尺寸，无标题
    num_rows = len(row_labels)
    cell_width = 0.6
    cell_height = 0.35
    fig_width = num_experts * cell_width + 3  # 额外空间给y轴标签和colorbar
    fig_height = num_rows * cell_height + 0.8
    
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    
    sns.heatmap(avg_matrix,
               xticklabels=[f'E{i}' for i in range(num_experts)],
               yticklabels=row_labels,
               annot=True, fmt='.1f', annot_kws={'size': 8},
               cmap='YlOrRd',
               ax=ax,
               cbar_kws={'label': 'Activation Frequency (%)', 'shrink': 0.8})
    
    ax.set_xlabel('Expert', fontsize=10)
    ax.set_ylabel('Modality & Status', fontsize=10)
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', labelsize=8)
    
    # 添加分隔线区分不同模态
    for i in range(2, len(row_labels), 2):
        ax.axhline(y=i, color='white', linewidth=2)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'fig2_missing_vs_present_expert.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"  保存到: {save_path}")
    
    # 绘制汇总对比图
    plot_missing_vs_present_summary(avg_matrix, row_labels, num_experts, save_dir)


def plot_missing_vs_present_summary(matrix, row_labels, num_experts, save_dir):
    """绘制缺失vs存在的汇总对比图"""
    print("  绘制汇总对比图...")
    
    # 计算Present和Missing的平均激活
    present_avg = np.zeros(num_experts)
    missing_avg = np.zeros(num_experts)
    present_count = 0
    missing_count = 0
    
    for i, label in enumerate(row_labels):
        if '(Exist)' in label:
            present_avg += matrix[i]
            present_count += 1
        elif '(Missing)' in label:
            missing_avg += matrix[i]
            missing_count += 1
    
    if present_count > 0:
        present_avg /= present_count
    if missing_count > 0:
        missing_avg /= missing_count
    
    # 绘制对比条形图 - 更扁的尺寸，无标题
    fig, ax = plt.subplots(figsize=(10, 3.5))
    
    x = np.arange(num_experts)
    width = 0.35
    
    bars1 = ax.bar(x - width/2, present_avg, width, label='Present (Real Data)', 
                   color='steelblue', alpha=0.8)
    bars2 = ax.bar(x + width/2, missing_avg, width, label='Missing (Semantically Filled)', 
                   color='coral', alpha=0.8)
    
    ax.set_xlabel('Expert', fontsize=10)
    ax.set_ylabel('Avg Activation Freq (%)', fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f'E{i}' for i in range(num_experts)], fontsize=9)
    ax.tick_params(axis='y', labelsize=9)
    ax.legend(loc='upper right', fontsize=9)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 2), textcoords="offset points",
                   ha='center', va='bottom', fontsize=7)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                   xy=(bar.get_x() + bar.get_width()/2, height),
                   xytext=(0, 2), textcoords="offset points",
                   ha='center', va='bottom', fontsize=7)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, 'fig2b_missing_vs_present_summary.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.savefig(save_path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    
    print(f"  保存到: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='MoE路由分析 - 多任务版本')
    parser.add_argument('--config', type=str, default='config.yaml')
    parser.add_argument('--config_name', type=str, 
                       default='Newmodel_lami_contrastive_simple_semantic_fix_draw')
    
    # 三个模型路径
    parser.add_argument('--mortality_model', type=str, required=True,
                       help='Mortality任务模型路径')
    parser.add_argument('--longstay_model', type=str, required=True,
                       help='Long Stay任务模型路径')
    parser.add_argument('--readmission_model', type=str, required=True,
                       help='Readmission任务模型路径')
    
    parser.add_argument('--save_dir', type=str, required=True,
                       help='保存目录')
    parser.add_argument('--num_batches', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='cuda:7')
    
    args = parser.parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)[args.config_name]
    config = DotDict(config)
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    print("=" * 70)
    print("MoE路由分析 - 多任务版本")
    print("=" * 70)
    print(f"保存目录: {args.save_dir}")
    print(f"分析任务: mortality, longstay, readmission")
    print(f"设备: {args.device}")
    
    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # 加载数据（只需要加载一次）
    print("\n加载测试数据...")
    data_dir = config.data.data_dir
    dataset_class_name = config.data.dataset
    
    DatasetClass = globals()[dataset_class_name]
    test_dataset = DatasetClass(
        data_dir=data_dir, split="test",
        normalize=True, use_mask=config.model.use_mask
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size,
        shuffle=False, num_workers=0,
        collate_fn=test_dataset.collate_fn
    )
    print(f"测试集: {len(test_dataset)} 样本")
    
    # 任务模型映射
    task_models = {
        'mortality': args.mortality_model,
        'longstay': args.longstay_model,
        'readmission': args.readmission_model,
    }
    
    # 存储结果
    task_activation_matrices = {}  # 图1用
    task_missing_matrices = {}  # 图2用
    modality_names = None
    num_experts = None
    top_k = None
    
    # 逐个加载模型并收集数据
    for task_name, model_path in task_models.items():
        print(f"\n{'='*70}")
        print(f"处理任务: {task_name}")
        print(f"{'='*70}")
        
        if not os.path.exists(model_path):
            print(f"  警告: 模型文件不存在 {model_path}")
            continue
        
        # 加载模型并收集数据
        collected, mod_names, n_experts, tk = load_model_and_collect(
            model_path, config, task_name, test_loader, device, args.num_batches
        )
        
        if modality_names is None:
            modality_names = mod_names
            num_experts = n_experts
            top_k = tk
        
        # 计算图1的激活矩阵
        matrix, total_tokens = compute_task_activation_matrix(
            collected, modality_names, num_experts, top_k, task_name
        )
        if matrix is not None:
            task_activation_matrices[task_name] = matrix
        
        # 计算图2的缺失vs存在矩阵
        missing_matrix, row_labels, token_counts = compute_missing_vs_present_matrix(
            collected, modality_names, num_experts, top_k, config.model.modality_config
        )
        task_missing_matrices[task_name] = (missing_matrix, row_labels, token_counts)
        
        # 清理内存
        del collected
        torch.cuda.empty_cache()
    
    # 绘制图1: 三任务并排的模态-专家激活热力图
    if task_activation_matrices:
        plot_combined_modality_expert_heatmap(
            task_activation_matrices, modality_names, num_experts, top_k, args.save_dir
        )
    
    # 绘制图2: 缺失vs存在的专家激活热力图
    if task_missing_matrices:
        plot_combined_missing_vs_present_heatmap(
            task_missing_matrices, modality_names, num_experts, top_k,
            config.model.modality_config, args.save_dir
        )
    
    print("\n" + "=" * 70)
    print("分析完成！")
    print("=" * 70)
    print(f"生成的图表:")
    print(f"  1. {args.save_dir}/fig1_modality_expert_by_task.png")
    print(f"     - 三个任务的模态-专家激活热力图（并排）")
    print(f"  2. {args.save_dir}/fig2_missing_vs_present_expert.png")
    print(f"     - 缺失特征vs原有数据的专家激活热力图")
    print(f"  3. {args.save_dir}/fig2b_missing_vs_present_summary.png")
    print(f"     - 缺失vs存在的汇总对比条形图")


if __name__ == '__main__':
    main()
