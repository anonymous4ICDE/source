import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
import os
import logging
import pickle
from collections import defaultdict
from .llm_adapters import create_llm_adapter

logger = logging.getLogger(__name__)

def safe_masked_fill(tensor, mask, value):
    """
    安全的掩码填充，避免梯度问题
    """
    return tensor.masked_fill(mask, value)

# ================= 语义感知编码器组件 =================

class SemanticStaticEncoder(nn.Module):
    """
    语义感知的静态特征编码器
    将静态特征映射到隐藏维度并加入语义信息
    """
    def __init__(self, 
                 input_dim: int, 
                 hidden_dim: int, 
                 modality_name: str,
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.modality_name = modality_name
        
        # 每个特征的MLP映射
        self.feature_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_dim),
            nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(input_dim)
        ])
        
        # 语义表示将在主模型中注册
        self.feature_semantics = None  # 将由主模型设置
        self.missing_semantics = None
        self.modality_semantics = None
        self.modality_missing_semantics = None
        
    def set_semantic_embeddings(self, feature_semantics, missing_semantics, 
                               modality_semantics, modality_missing_semantics):
        """由主模型设置语义嵌入"""
        self.feature_semantics = feature_semantics
        self.missing_semantics = missing_semantics
        self.modality_semantics = modality_semantics
        self.modality_missing_semantics = modality_missing_semantics
        
    def forward(self, x, mask=None):
        """
        前向传播 - 批量处理版本
        
        Args:
            x: [batch_size, input_dim] 静态特征
            mask: [batch_size, input_dim] 特征掩码，1表示存在，0表示缺失
        
        Returns:
            feature_tokens: [batch_size, input_dim, hidden_dim] 特征token
            token_mask: [batch_size, input_dim] token掩码
            modality_ids: [batch_size, input_dim] 模态ID
        """
        batch_size, input_dim = x.shape
        device = x.device
        
        # 设置默认mask
        if mask is None:
            mask = torch.ones_like(x, dtype=torch.bool, device=device)
        else:
            # 确保mask是布尔类型
            mask = mask.bool()
        
        # 检查整个模态是否缺失 [batch_size]
        modality_valid = mask.sum(dim=-1) > 0
        
        # 批量处理所有特征
        feature_tokens = torch.zeros(batch_size, input_dim, self.hidden_dim, device=device)
        
        # 对每个特征进行批量MLP映射
        for feat_idx in range(input_dim):
            feat_values = x[:, feat_idx:feat_idx+1]  # [batch_size, 1]
            feat_embeddings = self.feature_mlps[feat_idx](feat_values)  # [batch_size, hidden_dim]
            
            # 根据mask选择语义嵌入 [batch_size, hidden_dim]
            feat_masks = mask[:, feat_idx]  # [batch_size]
            semantic_embeddings = torch.where(
                feat_masks.unsqueeze(-1),  # [batch_size, 1]
                self.feature_semantics[feat_idx].unsqueeze(0).expand(batch_size, -1),  # 特征存在语义
                self.missing_semantics[feat_idx].unsqueeze(0).expand(batch_size, -1)   # 特征缺失语义
            )
            
            # 叠加语义信息
            feat_tokens = feat_embeddings + semantic_embeddings  # [batch_size, hidden_dim]
            
            # 添加模态语义
            feat_tokens = feat_tokens + self.modality_semantics.unsqueeze(0).expand(batch_size, -1)
            
            feature_tokens[:, feat_idx, :] = feat_tokens.to(feature_tokens.dtype)
        
        # 处理整个模态缺失的情况
        missing_modality_mask = ~modality_valid  # [batch_size]
        if missing_modality_mask.any():
            # 对于模态缺失的样本，用单个模态缺失语义替换所有特征
            missing_token = self.modality_missing_semantics.unsqueeze(0).unsqueeze(0)  # [1, 1, hidden_dim]
            missing_tokens = missing_token.expand(missing_modality_mask.sum(), 1, -1)  # [num_missing, 1, hidden_dim]
            
            # 为模态缺失的样本创建特殊的token sequence
            missing_indices = missing_modality_mask.nonzero(as_tuple=True)[0]
            for i, missing_idx in enumerate(missing_indices):
                # 创建新的tensor而不是inplace修改
                new_tokens = torch.zeros_like(feature_tokens[missing_idx])
                new_tokens[0, :] = missing_tokens[i, 0, :].to(feature_tokens.dtype)
                feature_tokens[missing_idx] = new_tokens
        
        # 创建token mask和modality IDs
        token_mask = torch.ones(batch_size, input_dim, dtype=torch.bool, device=device)
        modality_ids = torch.ones(batch_size, input_dim, dtype=torch.long, device=device)
        
        # 对于模态缺失的样本，调整mask（只有第一个token有效）
        if missing_modality_mask.any():
            token_mask[missing_modality_mask, 1:] = False  # 除了第一个token，其他都mask掉
        
        return feature_tokens, token_mask, modality_ids


class SemanticTemporalEncoder(nn.Module):
    """
    语义感知的时间序列特征编码器
    将时间序列特征映射到隐藏维度并加入语义信息
    """
    def __init__(self, 
                 input_dim: int, 
                 hidden_dim: int, 
                 modality_name: str,
                 dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.modality_name = modality_name
        
        # 每个特征的MLP映射
        self.feature_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(1, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(input_dim)
        ])
        
        # 每个特征的GRU编码器
        self.feature_grus = nn.ModuleList([
            nn.GRU(hidden_dim, hidden_dim, batch_first=True, dropout=dropout if hidden_dim > 1 else 0)
            for _ in range(input_dim)
        ])
        
        # 语义表示将在主模型中注册
        self.feature_semantics = None
        self.missing_semantics = None
        self.modality_semantics = None
        self.modality_missing_semantics = None
        
    def set_semantic_embeddings(self, feature_semantics, missing_semantics, 
                               modality_semantics, modality_missing_semantics):
        """由主模型设置语义嵌入"""
        self.feature_semantics = feature_semantics
        self.missing_semantics = missing_semantics
        self.modality_semantics = modality_semantics
        self.modality_missing_semantics = modality_missing_semantics
        
    def forward(self, x, delta_time, mask=None, lengths=None):
        """
        前向传播 - 批量处理版本
        
        Args:
            x: [batch_size, seq_len, input_dim] 时间序列特征
            delta_time: [batch_size, seq_len] 时间间隔
            mask: [batch_size, seq_len, input_dim] 特征掩码，1表示存在，0表示缺失
            lengths: [batch_size] 序列有效长度
            
        Returns:
            feature_tokens: [batch_size, input_dim, hidden_dim] 特征token
            token_mask: [batch_size, input_dim] token掩码
            modality_ids: [batch_size, input_dim] 模态ID
        """
        batch_size, seq_len, input_dim = x.shape
        device = x.device
        
        # 设置默认值
        if mask is None:
            mask = torch.ones_like(x, dtype=torch.bool, device=device)
        else:
            # 确保mask是布尔类型
            mask = mask.bool()
        if lengths is None:
            lengths = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)
        
        # 检查整个模态是否缺失
        modality_valid = mask.sum(dim=(1, 2)) > 0  # [batch_size]
        
        # 批量处理所有特征
        feature_tokens = torch.zeros(batch_size, input_dim, self.hidden_dim, device=device)
        
        # 对每个特征进行批量处理
        for feat_idx in range(input_dim):
            # 提取该特征的序列 [batch_size, seq_len]
            feat_sequences = x[:, :, feat_idx]
            feat_masks = mask[:, :, feat_idx]  # [batch_size, seq_len]
            
            # 检查每个样本的该特征是否完全缺失 [batch_size]
            feat_valid = feat_masks.sum(dim=1) > 0
            
            # 为有效的特征序列进行GRU编码
            if feat_valid.any():
                valid_indices = feat_valid.nonzero(as_tuple=True)[0]
                valid_sequences = feat_sequences[valid_indices]  # [num_valid, seq_len]
                valid_lengths = lengths[valid_indices]  # [num_valid]
                
                # MLP映射 [num_valid, seq_len, hidden_dim]
                valid_embeddings = self.feature_mlps[feat_idx](valid_sequences.unsqueeze(-1))
                
                # 使用GRU编码（批量处理）
                # 为了避免padding问题，使用pack_padded_sequence
                valid_lengths_clamped = torch.clamp(valid_lengths, min=1, max=seq_len)
                packed_embeddings = nn.utils.rnn.pack_padded_sequence(
                    valid_embeddings, valid_lengths_clamped.cpu(), batch_first=True, enforce_sorted=False
                )
                packed_output, _ = self.feature_grus[feat_idx](packed_embeddings)
                unpacked_output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
                
                # 取每个序列最后一个有效时间步的表示
                batch_indices = torch.arange(len(valid_indices), device=device)
                last_indices = valid_lengths_clamped - 1
                feat_representations = unpacked_output[batch_indices, last_indices, :]  # [num_valid, hidden_dim]
                
                # 为有效特征填充结果（确保数据类型匹配）
                feature_tokens[valid_indices, feat_idx, :] = feat_representations.to(feature_tokens.dtype)
            
            # 批量添加语义信息
            # 根据特征是否有效选择语义嵌入
            semantic_embeddings = torch.where(
                feat_valid.unsqueeze(-1),  # [batch_size, 1]
                self.feature_semantics[feat_idx].unsqueeze(0).expand(batch_size, -1),  # 特征存在语义
                self.missing_semantics[feat_idx].unsqueeze(0).expand(batch_size, -1)   # 特征缺失语义
            )
            
            # 叠加语义信息和模态语义
            feat_with_semantics = feature_tokens[:, feat_idx, :] + semantic_embeddings + self.modality_semantics.unsqueeze(0).expand(batch_size, -1)
            feature_tokens[:, feat_idx, :] = feat_with_semantics
        
        # 处理整个模态缺失的情况
        missing_modality_mask = ~modality_valid  # [batch_size]
        if missing_modality_mask.any():
            # 对于模态缺失的样本，用单个模态缺失语义替换所有特征
            missing_token = self.modality_missing_semantics.unsqueeze(0).unsqueeze(0)  # [1, 1, hidden_dim]
            missing_tokens = missing_token.expand(missing_modality_mask.sum(), 1, -1)  # [num_missing, 1, hidden_dim]
            
            # 为模态缺失的样本创建特殊的token sequence
            missing_indices = missing_modality_mask.nonzero(as_tuple=True)[0]
            for i, missing_idx in enumerate(missing_indices):
                # 创建新的tensor而不是inplace修改
                new_tokens = torch.zeros_like(feature_tokens[missing_idx])
                new_tokens[0, :] = missing_tokens[i, 0, :].to(feature_tokens.dtype)
                feature_tokens[missing_idx] = new_tokens
        
        # 创建token mask和modality IDs
        token_mask = torch.ones(batch_size, input_dim, dtype=torch.bool, device=device)
        modality_ids = torch.ones(batch_size, input_dim, dtype=torch.long, device=device)
        
        # 对于模态缺失的样本，调整mask（只有第一个token有效）
        if missing_modality_mask.any():
            token_mask[missing_modality_mask, 1:] = False  # 除了第一个token，其他都mask掉
        
        return feature_tokens, token_mask, modality_ids


class SemanticTextEncoder(nn.Module):
    """
    语义感知的文本模态编码器
    使用大模型编码文本并加入语义信息
    """
    def __init__(self, 
                 hidden_dim: int, 
                 modality_name: str = 'radiology',
                 max_text_length: int = 256):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.modality_name = modality_name
        self.max_text_length = max_text_length
        
        # LLM相关组件将由主模型提供
        self.llm_adapter = None
        self.llm_embedding_to_hidden = None
        
        # 语义表示将在主模型中注册
        self.modality_semantics = None
        self.modality_missing_semantics = None
        
    def set_llm_components(self, llm_adapter, llm_embedding_to_hidden):
        """由主模型设置LLM组件"""
        self.llm_adapter = llm_adapter
        self.llm_embedding_to_hidden = llm_embedding_to_hidden
        
    def set_semantic_embeddings(self, modality_semantics, modality_missing_semantics):
        """由主模型设置语义嵌入"""
        self.modality_semantics = modality_semantics
        self.modality_missing_semantics = modality_missing_semantics
    
    def forward(self, text_sequences):
        """
        前向传播 - 适配llm_adapter的版本
        
        Args:
            text_sequences: List[List[str]] 文本序列列表，每个样本包含一个或多个文本
            
        Returns:
            feature_tokens: [batch_size, 1, hidden_dim] 文本token
            token_mask: [batch_size, 1] token掩码
            modality_ids: [batch_size, 1] 模态ID
        """
        batch_size = len(text_sequences)
        device = next(self.parameters()).device
        
        # 准备文本数据，适配llm_adapter.encode_text的格式
        # encode_text期望List[str]格式
        texts_for_encoding = []
        has_text_mask = []
        
        for sample_texts in text_sequences:
            if len(sample_texts) > 0:
                texts_for_encoding.append(sample_texts[0])  # 取第一个文本
                has_text_mask.append(True)
            else:
                texts_for_encoding.append("Null")  # 使用"Null"作为占位符，与llm_adapter中的处理一致
                has_text_mask.append(False)
        
        # 使用LLM适配器批量编码所有文本（包括"Null"占位符）
        text_embeddings, text_attention_mask = self.llm_adapter.encode_text(texts_for_encoding)
        text_embeddings = text_embeddings.to(device)
        text_attention_mask = text_attention_mask.to(device)
        
        # 批量计算masked average（排除padding token）
        valid_mask = text_attention_mask.bool()  # [batch_size, seq_len]
        valid_counts = valid_mask.sum(dim=1, keepdim=True).clamp(min=1)  # [batch_size, 1]
        masked_embeddings = text_embeddings * valid_mask.unsqueeze(-1).float()
        mean_embeddings = masked_embeddings.sum(dim=1) / valid_counts.float()  # [batch_size, llm_hidden_dim]
        
        # 批量投影到模型隐藏维度
        text_representations = self.llm_embedding_to_hidden(mean_embeddings)  # [batch_size, hidden_dim]
        
        # 初始化结果tensors
        feature_tokens = torch.zeros(batch_size, 1, self.hidden_dim, device=device)
        token_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
        modality_ids = torch.ones(batch_size, 1, dtype=torch.long, device=device) * 5  # radiology模态ID为5
        
        # 处理所有样本
        has_text_tensor = torch.tensor(has_text_mask, device=device)
        
        # 对有文本的样本：添加模态语义
        if has_text_tensor.any():
            valid_indices = has_text_tensor.nonzero(as_tuple=True)[0]
            valid_representations = text_representations[valid_indices]
            valid_tokens = valid_representations + self.modality_semantics.unsqueeze(0).expand(len(valid_indices), -1)
            feature_tokens[valid_indices, 0, :] = valid_tokens
        
        # 对缺失文本的样本：使用模态缺失语义
        missing_indices = (~has_text_tensor).nonzero(as_tuple=True)[0]
        if len(missing_indices) > 0:
            missing_token = self.modality_missing_semantics.unsqueeze(0).expand(len(missing_indices), -1)
            feature_tokens[missing_indices, 0, :] = missing_token
        
        return feature_tokens, token_mask, modality_ids

# ================= MoE组件 =================

def compute_load_balancing_loss(router_logits, alpha=0.01):
    """
    计算MoE负载均衡损失
    
    Args:
        router_logits: List of router logits from different layers
                      Each element: [batch_size, seq_len, num_experts]
        alpha: 负载均衡损失权重
        
    Returns:
        load_balance_loss: 负载均衡损失
    """
    if not router_logits or len(router_logits) == 0:
        return 0.0
    
    total_loss = 0.0
    num_layers = len(router_logits)
    
    for layer_router_logits in router_logits:
        if layer_router_logits is None:
            continue
            
        # layer_router_logits: [batch_size, seq_len, num_experts]
        batch_size, seq_len, num_experts = layer_router_logits.shape
        
        # 计算每个专家的选择概率 [batch_size, seq_len, num_experts]
        router_probs = F.softmax(layer_router_logits, dim=-1)
        
        # 计算每个专家的平均选择概率 [num_experts]
        # 在batch和sequence维度上取平均
        expert_probs = router_probs.mean(dim=[0, 1])  # [num_experts]
        
        # 计算每个专家被选择的频率（基于top-k选择）
        # 这里我们使用softmax概率作为近似
        expert_frequencies = expert_probs
        
        # 负载均衡损失：鼓励专家使用均匀分布
        # 使用方差作为不均衡的度量
        uniform_prob = 1.0 / num_experts
        balance_loss = torch.var(expert_frequencies) / (uniform_prob ** 2)
        
        total_loss += balance_loss
    
    # 对层数取平均
    if num_layers > 0:
        total_loss = total_loss / num_layers
    
    return alpha * total_loss


class ModalityAwareRouter(nn.Module):
    """模态感知路由器 - 支持任务指导和模态类型语义"""
    def __init__(self, d_model, num_experts, num_modalities, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.num_modalities = num_modalities
        
        # 主路由器 - Content部分 (xW_r)
        self.router = nn.Linear(d_model, num_experts)
        
        # 模态类型指导权重 - Modality Type Directive部分 (m_type W_m)
        self.modality_directive = nn.Linear(d_model, num_experts)
        
        # 任务指导权重 - Task Directive部分 (t_task W_t)
        self.task_directive = nn.Linear(d_model, num_experts)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, modality_ids=None, source_types=None, task_embeddings=None, modality_type_embeddings=None, top_k=2):
        """
        Args:
            x: [batch_size, seq_len, d_model]
            modality_ids: [batch_size, seq_len] (保留用于兼容性，但不再使用bias)
            source_types: [batch_size, seq_len]
            task_embeddings: [batch_size, num_tasks, d_model] 任务嵌入
            modality_type_embeddings: [batch_size, seq_len, d_model] 模态类型语义嵌入
        """
        batch_size, seq_len, d_model = x.shape
        
        # Content部分: xW_r
        router_logits = self.router(x)  # [batch_size, seq_len, num_experts]
        
        # Modality Type Directive部分: m_type W_m
        if modality_type_embeddings is not None:
            # 使用模态类型语义embedding计算指导
            modality_directive = self.modality_directive(modality_type_embeddings)  # [batch_size, seq_len, num_experts]
            router_logits = router_logits + modality_directive
        
        # Task Directive部分: t_task W_t
        if task_embeddings is not None:
            # 对每个任务计算任务指导
            # task_embeddings: [batch_size, num_tasks, d_model]
            # 我们使用所有任务的平均表示作为当前的任务指导
            avg_task_embedding = task_embeddings.mean(dim=1)  # [batch_size, d_model]
            task_directive = self.task_directive(avg_task_embedding)  # [batch_size, num_experts]
            # 扩展到序列维度
            task_directive = task_directive.unsqueeze(1).expand(-1, seq_len, -1)  # [batch_size, seq_len, num_experts]
            router_logits = router_logits + task_directive
        
        # Top-k路由
        router_weights = F.softmax(router_logits, dim=-1)
        
        # 选择top-k专家
        top_k_weights, top_k_indices = torch.topk(router_weights, top_k, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        
        return top_k_weights, top_k_indices, router_logits
        

class Expert(nn.Module):
    """专家网络"""
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU()
        
    def forward(self, x):
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


class MoELayer(nn.Module):
    """混合专家层"""
    def __init__(self, d_model, d_ff, num_shared_experts=2, num_specific_experts=6, 
                 num_modalities=7, top_k=2, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.num_shared_experts = num_shared_experts
        self.num_specific_experts = num_specific_experts
        self.num_modalities = num_modalities
        self.top_k = top_k
        
        total_experts = num_shared_experts + num_specific_experts
        
        # 专家网络
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff, dropout) for _ in range(total_experts)
        ])
        
        # 路由器
        self.router = ModalityAwareRouter(d_model, total_experts, num_modalities, dropout)
        
    def forward(self, x, modality_ids=None, source_types=None, task_embeddings=None, modality_type_embeddings=None):
        """
        Args:
            x: [batch_size, seq_len, d_model]
            modality_ids: [batch_size, seq_len]
            source_types: [batch_size, seq_len]
            task_embeddings: [batch_size, num_tasks, d_model] 任务嵌入
            modality_type_embeddings: [batch_size, seq_len, d_model] 模态类型语义嵌入
        """
        batch_size, seq_len, d_model = x.shape
        
        # 获取路由权重
        top_k_weights, top_k_indices, router_logits = self.router(
            x, modality_ids, source_types, task_embeddings, modality_type_embeddings, self.top_k
        )
        
        # 重塑输入以便并行处理
        x_flat = x.view(-1, d_model)  # [batch_size * seq_len, d_model]
        top_k_weights_flat = top_k_weights.view(-1, self.top_k)  # [batch_size * seq_len, top_k]
        top_k_indices_flat = top_k_indices.view(-1, self.top_k)  # [batch_size * seq_len, top_k]
        
        # 计算专家输出
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(x_flat))
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [batch_size * seq_len, num_experts, d_model]
        
        # 选择top-k专家的输出
        batch_indices = torch.arange(x_flat.size(0), device=x.device).unsqueeze(1).expand(-1, self.top_k)
        selected_expert_outputs = expert_outputs[batch_indices, top_k_indices_flat]  # [batch_size * seq_len, top_k, d_model]
        
        # 加权组合
        output_flat = (selected_expert_outputs * top_k_weights_flat.unsqueeze(-1)).sum(dim=1)
        
        # 重塑回原始形状
        output = output_flat.view(batch_size, seq_len, d_model)
        
        return output, router_logits

class MoETransformerEncoderLayer(nn.Module):
    """MoE Transformer编码器层"""
    def __init__(self, d_model, nhead, d_ff, num_shared_experts=2, num_specific_experts=6,
                 num_modalities=7, top_k=2, dropout=0.1, moe_components=['ffn']):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.moe_components = moe_components
        
        # 多头注意力
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        # MoE FFN或普通FFN
        if 'ffn' in moe_components:
            self.moe_ffn = MoELayer(
                d_model, d_ff, num_shared_experts, num_specific_experts,
                num_modalities, top_k, dropout
            )
        else:
            self.linear1 = nn.Linear(d_model, d_ff)
            self.linear2 = nn.Linear(d_ff, d_model)
            self.activation = nn.ReLU()
        
        # Layer Norm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src, src_mask=None, src_key_padding_mask=None, 
                modality_ids=None, source_types=None, task_embeddings=None, modality_type_embeddings=None):
        """
        Args:
            src: [batch_size, seq_len, d_model]
            src_mask: [seq_len, seq_len]
            src_key_padding_mask: [batch_size, seq_len]
            modality_ids: [batch_size, seq_len]
            source_types: [batch_size, seq_len]
            task_embeddings: [batch_size, num_tasks, d_model] 任务嵌入
            modality_type_embeddings: [batch_size, seq_len, d_model] 模态类型语义嵌入
        """
        # 多头注意力
        src2, _ = self.self_attn(src, src, src, attn_mask=src_mask,
                                key_padding_mask=src_key_padding_mask)
        src = src + self.dropout(src2)
        src = self.norm1(src)
        
        # FFN (MoE或普通)
        if 'ffn' in self.moe_components:
            src2, router_logits = self.moe_ffn(src, modality_ids, source_types, task_embeddings, modality_type_embeddings)
        else:
            src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
            router_logits = None
        
        src = src + self.dropout(src2)
        src = self.norm2(src)
        
        return src, router_logits


class MoETransformerEncoder(nn.Module):
    """MoE Transformer编码器"""
    def __init__(self, encoder_layer, num_layers, moe_start_layer=1):
        super().__init__()
        self.layers = nn.ModuleList()
        self.num_layers = num_layers
        self.moe_start_layer = moe_start_layer
        
    def forward(self, src, mask=None, src_key_padding_mask=None,
                modality_ids=None, source_types=None, task_embeddings=None, modality_type_embeddings=None):
        """
        Args:
            src: [batch_size, seq_len, d_model]
            mask: [seq_len, seq_len]
            src_key_padding_mask: [batch_size, seq_len]
            modality_ids: [batch_size, seq_len]
            source_types: [batch_size, seq_len]
            task_embeddings: [batch_size, num_tasks, d_model] 任务嵌入
            modality_type_embeddings: [batch_size, seq_len, d_model] 模态类型语义嵌入
        """
        output = src
        router_logits_list = []
        
        for i, layer in enumerate(self.layers):
            if hasattr(layer, 'moe_ffn'):
                # MoE层
                output, router_logits = layer(output, mask, src_key_padding_mask,
                                            modality_ids, source_types, task_embeddings, modality_type_embeddings)
                if router_logits is not None:
                    router_logits_list.append(router_logits)
            else:
                # 普通层
                output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask)
        
        return output, router_logits_list


# ================= 主模型 =================

class Newmodel_lami_contrastive_simple_semantic_fix_general(nn.Module):
    """语义感知的多模态序列融合模型"""
    
    # 通用模态描述字典，支持MIMIC-IV和eICU数据集的所有模态
    MODALITY_DESCRIPTIONS = {
        # MIMIC-IV 模态
        'demographic': "Patient demographic information including age, gender, and other basic characteristics",
        'chart': "Chart events data including vital signs and nursing observations",
        'lab': "Laboratory test results and measurements",
        'procedure': "Medical procedures performed during hospitalization",
        'radiology': "Radiology reports and imaging findings",
        # eICU 模态
        'apacheapsvar': "APACHE APS variables including acute physiology scores",
        'labvectors': "Laboratory test vectors with numerical measurements",
        'diagnosis': "Diagnosis codes and clinical diagnoses",
        'treatment': "Treatment interventions and medical procedures",
        'medication': "Medication administration records",
    }
    
    def __init__(self, 
                 args,
                 input_dims=None,
                 hidden_dim=256,
                 output_dims=None, 
                 dropout=0.1,
                 use_mask=True):
        """
        参数:
            args: 参数对象，包含模型需要的所有配置
            input_dims: 各模态的输入维度字典
            hidden_dim: 隐藏层维度
            output_dims: 输出维度字典，键为任务名，值为输出维度
            dropout: Dropout率
            use_mask: 是否使用掩码信息
        """
        super(Newmodel_lami_contrastive_simple_semantic_fix_general, self).__init__()
        
        # 从args获取参数
        self.hidden_dim = args.model.hidden_dim
        self.dropout = args.model.dropout
        self.use_mask = args.model.use_mask
        self.tasks = args.run.tasks
        
        # 设置融合transformer参数
        self.max_text_length = args.model.max_text_length
        
        # MoE相关配置
        self.use_moe = args.model.use_moe
        self.moe_start_layer = args.model.moe_start_layer
        self.num_fusion_layers = args.model.num_fusion_layers
        self.moe_num_shared_experts = args.model.moe_num_shared_experts
        self.moe_num_specific_experts = args.model.moe_num_specific_experts
        self.moe_top_k = args.model.moe_top_k
        
        # MoE组件配置
        self.moe_components = args.model.moe_components
        
        # 设置模态配置（需要在计算num_modalities之前）
        self.modality_config = {}
        if hasattr(args, 'model') and hasattr(args.model, 'modality_config'):
            for modality_name, modality_cfg in args.model.modality_config.items():
                modality_type = modality_cfg.get('type')
                input_dim = modality_cfg.get('input_dim') 
                modality_params = modality_cfg.get('params')
                self.modality_config[modality_name] = {
                    "type": modality_type,
                    "input_dim": input_dim,
                    "params": modality_params
                }
        
        # 模态数量（动态计算：任务token位置 + 实际模态数量 + 保留位置）
        # 0=task_tokens, 1~n=各个模态, n+1=reserved
        self.num_modalities = len(self.modality_config) + 2
        
        # 语义编码配置
        self.llm_type = args.model.llm_type
        self.llm_model_path = args.model.llm_model_path
        self.llm_hidden_dim = args.model.llm_hidden_dim
        self.data_dir = args.data.data_dir

        # 初始化LLM适配器（动态获取模态名称）
        print("Initializing LLM adapter...")
        modality_names_for_llm = list(self.modality_config.keys())
        self.llm_adapter = create_llm_adapter(
            model_type=self.llm_type,
            model_path=self.llm_model_path,
            hidden_dim=self.llm_hidden_dim,
            num_experts=args.model.num_experts,
            lora_rank=args.model.lora_rank,
            lora_alpha=args.model.lora_alpha,
            num_layers_to_adapt=args.model.num_layers_to_adapt,
            modality_names=modality_names_for_llm
        )
        
        # 将LLM适配器的模型注册为子模块，这样model.parameters()会包含LLM参数
        self.llm_model = self.llm_adapter.model
        
        
        # 初始化LLM embedding到隐藏维度的映射
        self.llm_embedding_to_hidden = nn.Sequential(
                nn.Linear(self.llm_hidden_dim, self.hidden_dim * 2),
                nn.LayerNorm(self.hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim * 2, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.ReLU(),
                nn.Dropout(self.dropout),
        )
        
        # 预加载特征名信息（用于forward时的语义编码）
        print("Loading feature names for semantic encoding...")
        self._load_feature_names()
        
        # 预加载任务语义嵌入（需要在LLM适配器和映射层初始化后进行）
        print("Loading task semantic embeddings...")
        self._load_task_semantics()
        
        # 预加载模态类型语义嵌入
        print("Loading modality type semantic embeddings...")
        self._load_modality_type_semantics()
       
        # 初始化语义感知的模态编码器（modality_config已在前面设置）
        self.encoders = nn.ModuleDict()
        
        for modality_name, config in self.modality_config.items():
            modality_type = config["type"]
            input_dim = config["input_dim"]
            
            if modality_type == "static":
                self.encoders[modality_name] = SemanticStaticEncoder(
                    input_dim=input_dim,
                    hidden_dim=self.hidden_dim,
                    modality_name=modality_name,
                    dropout=self.dropout
                )
                
            elif modality_type == "temporal":
                self.encoders[modality_name] = SemanticTemporalEncoder(
                    input_dim=input_dim,
                    hidden_dim=self.hidden_dim,
                    modality_name=modality_name,
                    dropout=self.dropout
                )
            
            elif modality_type == "text":
                self.encoders[modality_name] = SemanticTextEncoder(
                    hidden_dim=self.hidden_dim,
                    modality_name=modality_name,
                    max_text_length=self.max_text_length
                )
        
        # 注意：原来的CLS token已被任务特定的语义token替代，不再需要单独的CLS token
        
        # 多模态融合Transformer - 根据use_moe选择不同的实现
        if self.use_moe:
            # 创建混合的encoder layers（前几层普通，后几层MoE）
            layers = []
            for i in range(self.num_fusion_layers):
                if i >= self.moe_start_layer:
                    # MoE层
                    layer = MoETransformerEncoderLayer(
                        d_model=self.hidden_dim,
                        nhead=8,
                        d_ff=self.hidden_dim * 4,
                        num_shared_experts=self.moe_num_shared_experts,
                        num_specific_experts=self.moe_num_specific_experts,
                        num_modalities=self.num_modalities,
                        top_k=self.moe_top_k,
                        dropout=self.dropout,
                        moe_components=self.moe_components
                    )
                else:
                    # 普通层
                    layer = nn.TransformerEncoderLayer(
                        d_model=self.hidden_dim,
                        nhead=8,
                        dim_feedforward=self.hidden_dim * 4,
                        dropout=self.dropout,
                        batch_first=True
                    )
                layers.append(layer)
            
            self.fusion_transformer = MoETransformerEncoder(
                encoder_layer=None,  # 不使用重复的layer
                num_layers=self.num_fusion_layers,
                moe_start_layer=self.moe_start_layer
            )
            # 手动设置layers
            self.fusion_transformer.layers = nn.ModuleList(layers)
        else:
            # 普通Transformer
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.hidden_dim, 
                nhead=8, 
                dim_feedforward=self.hidden_dim*4,
                dropout=self.dropout,
                batch_first=True
            )
            self.fusion_transformer = nn.TransformerEncoder(encoder_layer, self.num_fusion_layers)
        
        # 任务输出层
        self.task_outputs = nn.ModuleDict()
        for task in self.tasks:
            out_dim = output_dims.get(task, 1) if output_dims else 1
            self.task_outputs[task] = nn.Linear(self.hidden_dim, out_dim)  # 默认每个任务是二分类
            
    def _load_pickle(self, filename):
        """加载pickle文件"""
        file_path = os.path.join(self.data_dir, filename)
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    def _load_task_semantics(self):
        """预加载任务语义嵌入"""
        # 定义任务的语义描述
        task_descriptions = {
            'mortality': "Predict patient mortality risk based on clinical data and patient condition during hospital stay",
            'longstay': "Predict whether patient will have a long hospital stay exceeding 7 days based on clinical indicators", 
            'readmission': "Predict patient readmission risk within 30 days after discharge based on medical history and current condition"
        }
        
        # 为每个任务生成语义嵌入
        task_texts = []
        task_names = []
        
        for task in self.tasks:
            if task in task_descriptions:
                task_texts.append(task_descriptions[task])
                task_names.append(task)
            else:
                # 为未知任务生成默认描述
                task_texts.append(f"Predict {task} outcome based on multimodal clinical data")
                task_names.append(task)
        
        if task_texts:
            # 使用LLM适配器生成任务语义嵌入
            with torch.no_grad():  # 在初始化时不需要梯度
                task_embeddings, task_attention_masks = self.llm_adapter.encode_text(task_texts)  # [num_tasks, seq_len, llm_hidden_dim]
                
            # 计算每个任务文本的表示（使用最后一个有效token）
            device = task_embeddings.device
            batch_indices = torch.arange(len(task_texts), device=device)
            last_token_indices = task_attention_masks.sum(dim=1) - 1  # 最后一个有效token的索引
            task_text_representations = task_embeddings[batch_indices, last_token_indices, :]  # [num_tasks, llm_hidden_dim]
            
            task_semantic_representations = self.llm_embedding_to_hidden(task_text_representations)  # [num_tasks, hidden_dim]
            
            
            
            
            # 存储每个任务的语义嵌入为可学习参数
            self.task_semantics = nn.ParameterDict()
            for i, task_name in enumerate(task_names):
                # 将语义嵌入转换为可学习参数，这样可以在训练过程中进一步优化
                self.task_semantics[task_name] = nn.Parameter(task_semantic_representations[i].clone().detach())  # [hidden_dim]

    def _load_modality_type_semantics(self):
        """预加载模态类型语义嵌入"""
        # 从modality_config动态获取模态名称
        modality_names_list = list(self.modality_config.keys())
        
        # 为每个模态生成语义嵌入
        modality_texts = []
        modality_names = []
        
        for modality_name in modality_names_list:
            if modality_name in self.MODALITY_DESCRIPTIONS:
                modality_texts.append(self.MODALITY_DESCRIPTIONS[modality_name])
                modality_names.append(modality_name)
            else:
                # 为未知模态生成默认描述
                modality_texts.append(f"{modality_name} modality data for clinical analysis")
                modality_names.append(modality_name)
        
        if modality_texts:
            # 使用LLM适配器生成模态类型语义嵌入
            with torch.no_grad():  # 在初始化时不需要梯度
                modality_embeddings, modality_attention_masks = self.llm_adapter.encode_text(modality_texts)  # [num_modalities, seq_len, llm_hidden_dim]
                
            # 计算每个模态文本的表示（使用最后一个有效token）
            device = modality_embeddings.device
            batch_indices = torch.arange(len(modality_texts), device=device)
            last_token_indices = modality_attention_masks.sum(dim=1) - 1  # 最后一个有效token的索引
            modality_text_representations = modality_embeddings[batch_indices, last_token_indices, :]  # [num_modalities, llm_hidden_dim]
            
            modality_semantic_representations = self.llm_embedding_to_hidden(modality_text_representations)  # [num_modalities, hidden_dim]
            
            # 存储每个模态类型的语义嵌入为可学习参数
            self.modality_type_semantics = nn.ParameterDict()
            for i, modality_name in enumerate(modality_names):
                # 将语义嵌入转换为可学习参数，这样可以在训练过程中进一步优化
                self.modality_type_semantics[modality_name] = nn.Parameter(modality_semantic_representations[i].clone().detach())  # [hidden_dim]

    def _load_feature_names(self):
        """预加载特征名信息 - 通用版本，支持MIMIC-IV和eICU数据集"""
        self.modality_feature_names = {}
        
        # 检测数据集类型：MIMIC-IV使用单独的pickle文件，eICU使用icu_stay_dict.pkl
        mimic_files_exist = os.path.exists(os.path.join(self.data_dir, 'demographic_dict.pkl'))
        eicu_file_exist = os.path.exists(os.path.join(self.data_dir, 'icu_stay_dict.pkl'))
        
        if mimic_files_exist:
            # MIMIC-IV 数据集
            print("Detected MIMIC-IV dataset format...")
            self._load_mimic_feature_names()
        elif eicu_file_exist:
            # eICU 数据集
            print("Detected eICU dataset format...")
            self._load_eicu_feature_names()
   
        
        print(f"Feature names loaded for {len(self.modality_feature_names)} modalities: {list(self.modality_feature_names.keys())}")
        
        # 预计算语义嵌入并存储为模型参数
        print("Precomputing semantic embeddings...")
        self._precompute_semantic_embeddings()
        print("Semantic embeddings precomputed and cached.")
    
    def _load_mimic_feature_names(self):
        """加载MIMIC-IV数据集的特征名"""
        # MIMIC-IV模态到pickle文件的映射
        mimic_modality_files = {
            'demographic': 'demographic_dict.pkl',
            'chart': 'chartevents_dict.pkl',
            'lab': 'labevents_dict.pkl',
            'procedure': 'procedureevents_dict.pkl',
        }
        
        for modality_name in self.modality_config.keys():
            modality_type = self.modality_config[modality_name].get("type")
            
            if modality_name in mimic_modality_files:
                pkl_file = mimic_modality_files[modality_name]
                pkl_path = os.path.join(self.data_dir, pkl_file)
                
                if os.path.exists(pkl_path):
                    data_dict = self._load_pickle(pkl_file)
                    # 尝试从第一个样本获取特征名
                    for sample_id in data_dict.keys():
                        if 'feature_names' in data_dict[sample_id] and data_dict[sample_id]['feature_names'] is not None:
                            self.modality_feature_names[modality_name] = data_dict[sample_id]['feature_names']
                            break
                

                    
            elif modality_type == "text":
                # 文本模态
                self.modality_feature_names[modality_name] = [f'{modality_name}_text']
            
           
    
    def _load_eicu_feature_names(self):
        """加载eICU数据集的特征名"""
        # eICU使用单个icu_stay_dict.pkl文件
        icu_stay_dict = self._load_pickle('icu_stay_dict.pkl')
        
        # eICU模态到属性名的映射
        eicu_modality_attrs = {
            'demographic': 'demographic_feature_names',
            'apacheapsvar': 'apacheapsvar_feature_names',
            'labvectors': 'labvectors_feature_names',
            'diagnosis': 'diagnosis_feature_names',
            'treatment': 'treatment_feature_names',
            'medication': 'medication_feature_names',
        }
        
        for modality_name in self.modality_config.keys():
            modality_type = self.modality_config[modality_name].get("type")
            
            if modality_name == 'demographic':
                self.modality_feature_names[modality_name] = ['age', 'gender', 'ethnicity']
                continue
            
            if modality_name in eicu_modality_attrs:
                attr_name = eicu_modality_attrs[modality_name]
                feature_names = None
                
                # 遍历所有样本，找到第一个有效的特征名
                for icu_stay in icu_stay_dict.values():
                    feature_names = getattr(icu_stay, attr_name, None)
                    if feature_names is not None and len(feature_names) > 0:
                        self.modality_feature_names[modality_name] = feature_names
                        break
                
               
            elif modality_type == "text":
                # 文本模态
                self.modality_feature_names[modality_name] = [f'{modality_name}_text']
                
        # 调试：打印特征名数量与input_dim的对比
        print("\n=== Feature Names vs Input Dim Comparison ===")
        for modality_name in self.modality_config.keys():
            config = self.modality_config[modality_name]
            input_dim = config.get("input_dim", 1)
            modality_type = config.get("type")
            
            if modality_name in self.modality_feature_names:
                feature_names = self.modality_feature_names[modality_name]
                actual_len = len(feature_names)
                status = "✓ OK" if actual_len == input_dim else f"✗ MISMATCH (expected {input_dim})"
                print(f"{modality_name}: feature_names={actual_len}, input_dim={input_dim}, type={modality_type} {status}")
            else:
                print(f"{modality_name}: MISSING feature_names! input_dim={input_dim}, type={modality_type}")
        print("=" * 50 + "\n")
        
       
     
    def _generate_default_feature_names(self):
        """基于modality_config生成默认特征名"""
        for modality_name, config in self.modality_config.items():
            modality_type = config.get("type")
            input_dim = config.get("input_dim", 1)
            
            if modality_type == "text":
                self.modality_feature_names[modality_name] = [f'{modality_name}_text']
            else:
                self.modality_feature_names[modality_name] = [f"{modality_name}_feature_{i}" for i in range(input_dim)]

    def _precompute_semantic_embeddings(self):
        """预计算语义嵌入并存储为模型参数"""
        # 批量编码所有特征名和缺失语义
        all_texts = []  # 收集所有需要编码的文本
        # 使用列表而非字典，避免相同特征名在不同模态间冲突
        text_info_list = []  # 每个元素: (modality_name, feat_idx, text_type)
        
        for modality_name, feature_names in self.modality_feature_names.items():
            for feat_idx, feature_name in enumerate(feature_names):
                # 处理特征名（将下划线替换为空格，保持完整语义）
                clean_feature_name = feature_name.replace('_', ' ')
                
                # 收集特征名文本
                all_texts.append(clean_feature_name)
                text_info_list.append((modality_name, feat_idx, 'feature'))
                
                # 收集缺失语义文本
                missing_text = f"missing {clean_feature_name} data"
                all_texts.append(missing_text)
                text_info_list.append((modality_name, feat_idx, 'missing'))
        
        # 收集模态名和模态缺失语义文本（从modality_feature_names动态获取）
        for modality_name in self.modality_feature_names.keys():
            # 模态名
            all_texts.append(modality_name)
            text_info_list.append((modality_name, -1, 'modality'))
            
            # 模态缺失语义
            modality_missing_text = f"missing {modality_name} data"
            all_texts.append(modality_missing_text)
            text_info_list.append((modality_name, -1, 'modality_missing'))
        
        # 批量编码所有文本
        all_embeddings, all_attention_masks = self.llm_adapter.encode_text(all_texts)
        device = next(self.parameters()).device
        all_embeddings = all_embeddings.to(device)
        all_attention_masks = all_attention_masks.to(device)
        
        # 计算每个文本的表示（使用最后一个有效token）
        batch_indices = torch.arange(len(all_texts), device=all_embeddings.device)
        last_token_indices = all_attention_masks.sum(dim=1) - 1  # 最后一个有效token的索引
        text_representations = all_embeddings[batch_indices, last_token_indices, :]  # [num_texts, llm_hidden_dim]
        
        # 批量投影到模型隐藏维度
        semantic_representations = self.llm_embedding_to_hidden(text_representations)  # [num_texts, hidden_dim]
        
        # 初始化存储结构
        feature_semantics = {}
        missing_semantics = {}
        modality_semantics = {}
        modality_missing_semantics = {}
        
        for modality_name in self.modality_feature_names.keys():
            feature_semantics[modality_name] = []
            missing_semantics[modality_name] = []
        
        # 分配表示到对应的位置（使用索引而非文本键，避免相同特征名冲突）
        for i, (modality_name, feat_idx, text_type) in enumerate(text_info_list):
            representation = semantic_representations[i]  # 保持梯度计算
            
            if text_type == 'feature':
                feature_semantics[modality_name].append(representation)
            elif text_type == 'missing':
                missing_semantics[modality_name].append(representation)
            elif text_type == 'modality':
                modality_semantics[modality_name] = representation
            elif text_type == 'modality_missing':
                modality_missing_semantics[modality_name] = representation
        
        # 转换特征列表为tensor并存储为模型参数
        self.cached_feature_semantics = nn.ParameterDict()
        self.cached_missing_semantics = nn.ParameterDict()
        self.cached_modality_semantics = nn.ParameterDict()
        self.cached_modality_missing_semantics = nn.ParameterDict()
        
        for modality_name in self.modality_feature_names.keys():
            feature_stack = torch.stack(feature_semantics[modality_name])
            missing_stack = torch.stack(missing_semantics[modality_name])
            
            self.cached_feature_semantics[modality_name] = nn.Parameter(feature_stack)
            self.cached_missing_semantics[modality_name] = nn.Parameter(missing_stack)
            self.cached_modality_semantics[modality_name] = nn.Parameter(modality_semantics[modality_name])
            self.cached_modality_missing_semantics[modality_name] = nn.Parameter(modality_missing_semantics[modality_name])

    def _get_cached_semantic_embeddings(self):
        """获取缓存的语义嵌入"""
        # 直接返回缓存的语义嵌入，避免重复计算
        feature_semantics = {}
        missing_semantics = {}
        modality_semantics = {}
        modality_missing_semantics = {}
        
        for modality_name in self.modality_feature_names.keys():
            feature_semantics[modality_name] = self.cached_feature_semantics[modality_name]
            missing_semantics[modality_name] = self.cached_missing_semantics[modality_name]
            modality_semantics[modality_name] = self.cached_modality_semantics[modality_name]
            modality_missing_semantics[modality_name] = self.cached_modality_missing_semantics[modality_name]
        
        return feature_semantics, missing_semantics, modality_semantics, modality_missing_semantics

    def _compute_semantic_embeddings(self, device):
        """
        [已弃用] 在每次forward时计算语义嵌入
        现在使用 _get_cached_semantic_embeddings() 来获取预计算的语义嵌入
        """
        # 批量编码所有特征名和缺失语义
        all_texts = []  # 收集所有需要编码的文本
        # 使用列表而非字典，避免相同特征名在不同模态间冲突
        text_info_list = []  # 每个元素: (modality_name, feat_idx, text_type)
        
        for modality_name, feature_names in self.modality_feature_names.items():
            for feat_idx, feature_name in enumerate(feature_names):
                # 处理特征名（将下划线替换为空格，保持完整语义）
                clean_feature_name = feature_name.replace('_', ' ')
                
                # 收集特征名文本
                all_texts.append(clean_feature_name)
                text_info_list.append((modality_name, feat_idx, 'feature'))
                
                # 收集缺失语义文本
                missing_text = f"missing {clean_feature_name} data"
                all_texts.append(missing_text)
                text_info_list.append((modality_name, feat_idx, 'missing'))
        
        # 收集模态名和模态缺失语义文本（从modality_feature_names动态获取）
        for modality_name in self.modality_feature_names.keys():
            # 模态名
            all_texts.append(modality_name)
            text_info_list.append((modality_name, -1, 'modality'))
            
            # 模态缺失语义
            modality_missing_text = f"missing {modality_name} data"
            all_texts.append(modality_missing_text)
            text_info_list.append((modality_name, -1, 'modality_missing'))
        
        # 批量编码所有文本
        all_embeddings, all_attention_masks = self.llm_adapter.encode_text(all_texts)
        all_embeddings = all_embeddings.to(device)
        all_attention_masks = all_attention_masks.to(device)
        
        # 计算每个文本的表示（使用最后一个有效token）
        batch_indices = torch.arange(len(all_texts), device=all_embeddings.device)
        last_token_indices = all_attention_masks.sum(dim=1) - 1  # 最后一个有效token的索引
        text_representations = all_embeddings[batch_indices, last_token_indices, :]  # [num_texts, llm_hidden_dim]
        
        # 批量投影到模型隐藏维度
        semantic_representations = self.llm_embedding_to_hidden(text_representations)  # [num_texts, hidden_dim]
        
        # 初始化存储结构
        feature_semantics = {}
        missing_semantics = {}
        modality_semantics = {}
        modality_missing_semantics = {}
        
        for modality_name in self.modality_feature_names.keys():
            feature_semantics[modality_name] = []
            missing_semantics[modality_name] = []
        
        # 分配表示到对应的位置（使用索引而非文本键，避免相同特征名冲突）
        for i, (modality_name, feat_idx, text_type) in enumerate(text_info_list):
            representation = semantic_representations[i]  # 保持梯度计算
            
            if text_type == 'feature':
                feature_semantics[modality_name].append(representation)
            elif text_type == 'missing':
                missing_semantics[modality_name].append(representation)
            elif text_type == 'modality':
                modality_semantics[modality_name] = representation
            elif text_type == 'modality_missing':
                modality_missing_semantics[modality_name] = representation
        
        # 转换特征列表为tensor
        for modality_name in self.modality_feature_names.keys():
            feature_semantics[modality_name] = torch.stack(feature_semantics[modality_name])
            missing_semantics[modality_name] = torch.stack(missing_semantics[modality_name])
        
        return feature_semantics, missing_semantics, modality_semantics, modality_missing_semantics

    def _setup_encoder_components(self, feature_semantics, missing_semantics, modality_semantics, modality_missing_semantics):
        """为编码器设置LLM组件和语义嵌入"""
        for modality_name, encoder in self.encoders.items():
            config = self.modality_config[modality_name]
            modality_type = config["type"]
            
            if modality_type in ["static", "temporal"]:
                # 为静态和时间序列编码器设置语义嵌入
                encoder.set_semantic_embeddings(
                    feature_semantics=feature_semantics[modality_name],
                    missing_semantics=missing_semantics[modality_name],
                    modality_semantics=modality_semantics[modality_name],
                    modality_missing_semantics=modality_missing_semantics[modality_name]
                )
            elif modality_type == "text":
                # 为文本编码器设置LLM组件和语义嵌入
                encoder.set_llm_components(self.llm_adapter, self.llm_embedding_to_hidden)
                encoder.set_semantic_embeddings(
                    modality_semantics=modality_semantics[modality_name],
                    modality_missing_semantics=modality_missing_semantics[modality_name]
                )
    
    def forward(self, batch):
        """
        语义感知的前向传播
        
        Args:
            batch: 数据批次，包含所有模态数据
            
        Returns:
            包含所有任务输出的字典
        """
        
        for value in batch.values():
            if isinstance(value, torch.Tensor):
                batch_size = value.size(0)
                break
        device = next(self.parameters()).device
        

                            
        # 获取缓存的语义嵌入（避免重复计算）
        feature_semantics, missing_semantics, modality_semantics, modality_missing_semantics = self._get_cached_semantic_embeddings()
        
        # 为编码器设置语义嵌入
        self._setup_encoder_components(feature_semantics, missing_semantics, modality_semantics, modality_missing_semantics)
        
        # 存储所有模态的token序列
        all_tokens = []
        all_token_masks = []
        all_modality_ids = []
        all_modality_type_embeddings = []  # 收集模态类型embedding序列
        
        # 动态生成模态名称到ID的映射（从modality_config中获取）
        modality_name_to_id = {name: idx + 1 for idx, name in enumerate(self.modality_config.keys())}
        
        # 对每个模态进行语义感知编码
        for modality_name, encoder in self.encoders.items():
            config = self.modality_config[modality_name]
            modality_type = config["type"]
            modality_id = modality_name_to_id[modality_name]
            
            if modality_type == "static":
                # 处理静态模态
                if f'{modality_name}_data' in batch:
                    mask = batch.get(f'{modality_name}_mask') if self.use_mask else None
                    feature_tokens, token_mask, mod_ids = encoder(batch[f'{modality_name}_data'], mask)
                    # feature_tokens: [batch_size, num_features, hidden_dim]
                    # token_mask: [batch_size, num_features]
                    # mod_ids: [batch_size, num_features]
                    
                    # 添加模态类型语义embedding到feature_tokens
                    if modality_name in self.modality_type_semantics:
                        modality_type_emb = self.modality_type_semantics[modality_name]  # [hidden_dim]
                        # 扩展到所有特征token
                        modality_type_emb_expanded = modality_type_emb.unsqueeze(0).unsqueeze(0).expand(batch_size, feature_tokens.size(1), -1)  # [batch_size, num_features, hidden_dim]
                        feature_tokens = feature_tokens + modality_type_emb_expanded
                        
                        # 收集模态类型embedding序列用于MoE路由器
                        all_modality_type_embeddings.append(modality_type_emb_expanded)
                    else:
                        # 如果没有对应的模态类型embedding，添加零向量
                        zero_emb = torch.zeros_like(feature_tokens)
                        all_modality_type_embeddings.append(zero_emb)
                    
                    # 更新模态ID
                    mod_ids = torch.full_like(mod_ids, modality_id)
                    
                    all_tokens.append(feature_tokens)
                    all_token_masks.append(token_mask)
                    all_modality_ids.append(mod_ids)
         
            elif modality_type == "temporal":
                # 处理时间序列模态
                if f'{modality_name}_data' in batch:
                    data = batch[f'{modality_name}_data']
                    delta_time = batch.get(f'{modality_name}_delta_time')
                    mask = batch.get(f'{modality_name}_mask') if self.use_mask else None
                    lengths = batch.get(f'{modality_name}_lengths')
                    
                    feature_tokens, token_mask, mod_ids = encoder(data, delta_time, mask, lengths)
                    # feature_tokens: [batch_size, num_features, hidden_dim]
                    # token_mask: [batch_size, num_features]
                    # mod_ids: [batch_size, num_features]
                    
                    # 添加模态类型语义embedding到feature_tokens
                    if modality_name in self.modality_type_semantics:
                        modality_type_emb = self.modality_type_semantics[modality_name]  # [hidden_dim]
                        # 扩展到所有特征token
                        modality_type_emb_expanded = modality_type_emb.unsqueeze(0).unsqueeze(0).expand(batch_size, feature_tokens.size(1), -1)  # [batch_size, num_features, hidden_dim]
                        feature_tokens = feature_tokens + modality_type_emb_expanded
                        
                        # 收集模态类型embedding序列用于MoE路由器
                        all_modality_type_embeddings.append(modality_type_emb_expanded)
                    else:
                        # 如果没有对应的模态类型embedding，添加零向量
                        zero_emb = torch.zeros_like(feature_tokens)
                        all_modality_type_embeddings.append(zero_emb)
                    
                    # 更新模态ID
                    mod_ids = torch.full_like(mod_ids, modality_id)
                    
                    all_tokens.append(feature_tokens)
                    all_token_masks.append(token_mask)
                    all_modality_ids.append(mod_ids)
                    
            elif modality_type == "text":
                # 处理文本模态
                if f'{modality_name}_texts' in batch:
                    text_sequences = batch[f'{modality_name}_texts']
                    
                    feature_tokens, token_mask, mod_ids = encoder(text_sequences)
                    # feature_tokens: [batch_size, 1, hidden_dim]
                    # token_mask: [batch_size, 1]
                    # mod_ids: [batch_size, 1]
                    
                    # 添加模态类型语义embedding到feature_tokens
                    if modality_name in self.modality_type_semantics:
                        modality_type_emb = self.modality_type_semantics[modality_name]  # [hidden_dim]
                        # 扩展到所有特征token (文本模态只有1个token)
                        modality_type_emb_expanded = modality_type_emb.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)  # [batch_size, 1, hidden_dim]
                        feature_tokens = feature_tokens + modality_type_emb_expanded
                        
                        # 收集模态类型embedding序列用于MoE路由器
                        all_modality_type_embeddings.append(modality_type_emb_expanded)
                    else:
                        # 如果没有对应的模态类型embedding，添加零向量
                        zero_emb = torch.zeros_like(feature_tokens)
                        all_modality_type_embeddings.append(zero_emb)
                    
                    all_tokens.append(feature_tokens)
                    all_token_masks.append(token_mask)
                    all_modality_ids.append(mod_ids)
        
        # 直接拼接所有模态的token（现在都是固定形状）
        all_feature_tokens = torch.cat(all_tokens, dim=1)  # [batch_size, total_tokens, hidden_dim]
        all_feature_masks = torch.cat(all_token_masks, dim=1)  # [batch_size, total_tokens]
        all_feature_modality_ids = torch.cat(all_modality_ids, dim=1)  # [batch_size, total_tokens]
        
        # 拼接所有模态类型embedding序列
        all_feature_modality_type_embeddings = torch.cat(all_modality_type_embeddings, dim=1)  # [batch_size, total_tokens, hidden_dim]
        
        
        # 添加任务特定的语义token（替代原来的CLS token）
        num_tasks = len(self.tasks)
        task_tokens = []
        task_masks = []
        task_modality_ids = []
        
        for i, task in enumerate(self.tasks):
            # 获取任务的语义嵌入
            task_semantic = self.task_semantics[task]  # [hidden_dim]
            # 扩展到batch维度
            task_token = task_semantic.unsqueeze(0).expand(batch_size, -1).unsqueeze(1)  # [batch_size, 1, hidden_dim]
            task_tokens.append(task_token)
            
        # 拼接所有任务token
        all_task_tokens = torch.cat(task_tokens, dim=1)  # [batch_size, num_tasks, hidden_dim]
        all_task_masks = torch.ones(batch_size, num_tasks, dtype=torch.bool, device=device)  # 任务token总是有效
        all_task_modality_ids = torch.zeros(batch_size, num_tasks, dtype=torch.long, device=device)  # 任务token的模态ID为0
        
        # 为任务token创建零向量的模态类型embedding
        task_modality_type_embeddings = torch.zeros(batch_size, num_tasks, self.hidden_dim, device=device)  # [batch_size, num_tasks, hidden_dim]
        
        # 拼接任务token和所有特征token
        final_tokens = torch.cat([all_task_tokens, all_feature_tokens], dim=1)  # [batch_size, num_tasks+total_tokens, hidden_dim]
        final_masks = torch.cat([all_task_masks, all_feature_masks], dim=1)  # [batch_size, num_tasks+total_tokens]
        final_modality_ids = torch.cat([all_task_modality_ids, all_feature_modality_ids], dim=1)  # [batch_size, num_tasks+total_tokens]
        
        # 拼接任务和特征的模态类型embedding序列
        final_modality_type_embeddings = torch.cat([task_modality_type_embeddings, all_feature_modality_type_embeddings], dim=1)  # [batch_size, num_tasks+total_tokens, hidden_dim]
        
        # 创建注意力掩码（True表示被掩码，False表示有效）
        # 注意：我们的token mask中True表示有效，False表示被掩码，所以需要取反
        attention_mask = ~final_masks  # [batch_size, total_seq_len]
        
        # 注意：模态类型embedding已经在编码阶段直接添加到feature_tokens中了，不需要再次添加
        
        # 通过多模态融合Transformer处理token序列
        if self.use_moe:
            # 使用MoE Transformer，传递任务嵌入和模态类型embedding用于路由器指导
            fused_sequence, router_logits_list = self.fusion_transformer(
                src=final_tokens,
                mask=None,  # src_mask: 序列级掩码（如因果注意力），我们不需要
                src_key_padding_mask=attention_mask,  # padding掩码，标识有效token
                modality_ids=final_modality_ids,
                source_types=None,  # 暂时不使用source_types
                task_embeddings=all_task_tokens,  # 传递任务嵌入用于路由器指导
                modality_type_embeddings=final_modality_type_embeddings  # 传递模态类型embedding用于路由器指导
            )
        else:
            # 使用普通Transformer
            fused_sequence = self.fusion_transformer(
                src=final_tokens,
                src_key_padding_mask=attention_mask
            )
            router_logits_list = []
        
        # 取对应任务token的表示用于任务预测
        task_outputs = {}
        for i, task in enumerate(self.tasks):
            # 使用第i个任务token的表示进行预测
            task_representation = fused_sequence[:, i, :]  # [batch_size, hidden_dim]
            task_outputs[task] = self.task_outputs[task](task_representation).squeeze(-1)
        
        # 返回结果
        outputs = task_outputs.copy()
        
        # 如果使用MoE，添加router_logits用于负载均衡损失计算
        if self.use_moe and router_logits_list:
            outputs['router_logits'] = router_logits_list
        
        return outputs