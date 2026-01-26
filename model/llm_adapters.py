import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from transformers import AutoTokenizer, AutoModel
from transformers.modeling_outputs import BaseModelOutput
from abc import ABC, abstractmethod
import logging
import sys
logger = logging.getLogger(__name__)

class LoRALayer(nn.Module):
    """LoRA (Low-Rank Adaptation) 层"""
    def __init__(self, in_features, out_features, rank=16, alpha=32, dropout=0.1):
        super(LoRALayer, self).__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        
        # LoRA的低秩分解矩阵
        self.lora_A = nn.Linear(in_features, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_features, bias=False)
        self.dropout = nn.Dropout(dropout)
        
        # 初始化
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
    
    def forward(self, x):
        # LoRA前向传播: x @ (A @ B) * scaling
        return self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

class MoERouter(nn.Module):
    """改进的混合专家路由器 - 支持两种路由策略"""
    def __init__(self, input_dim, num_experts, num_selected=2, temperature=1.0, 
                 routing_strategy='independent', num_modality_types=6):
        super(MoERouter, self).__init__()
        self.num_experts = num_experts
        self.num_selected = num_selected
        self.temperature = temperature
        self.routing_strategy = routing_strategy  # 'modality_based' 或 'independent'
        self.num_modality_types = num_modality_types  # demo, chart, lab, procedure, radiology, prompt
        
        if routing_strategy == 'modality_based':
            # 策略1: 基于模态类型的路由 - 每个模态类型有固定的专家偏好
            self.modality_to_expert_router = nn.Embedding(num_modality_types, num_experts)
            # 可学习的温度参数
            self.modality_temperatures = nn.Parameter(torch.ones(num_modality_types))
        elif routing_strategy == 'independent':
            # 策略2: 独立路由 - 每个hidden state独立选择专家
            self.router = nn.Linear(input_dim, num_experts)
        elif routing_strategy == 'sequence_average':
            # 原始策略: 对序列取平均
            self.router = nn.Linear(input_dim, num_experts)
        else:
            raise ValueError(f"不支持的路由策略: {routing_strategy}")
        
        # 模态类型映射 (用于modality_based策略)
        self.modality_type_map = {
            'demographic': 0,
            'chart': 1, 
            'lab': 2,
            'procedure': 3,
            'radiology': 4,
            'prompt': 5
        }
        
    def forward(self, x, modality_types=None):
        """
        Args:
            x: [batch_size, seq_len, hidden_dim] 或 [batch_size, hidden_dim]
            modality_types: 模态类型信息
                - 对于modality_based: List[str] 或 [batch_size, seq_len] tensor (模态类型)
                - 对于independent: 不需要
        Returns:
            expert_weights: 专家权重
            expert_indices: 选中的专家索引
        """
        
        if self.routing_strategy == 'modality_based':
            return self._modality_based_routing(x, modality_types)
        elif self.routing_strategy == 'independent':
            return self._independent_routing(x)
        elif self.routing_strategy == 'sequence_average':
            return self._sequence_average_routing(x)
    
    def _modality_based_routing(self, x, modality_types):
        """策略1: 基于位置的模态类型路由"""
        batch_size, seq_len, hidden_dim = x.shape
        
        # 处理模态类型信息
        if isinstance(modality_types, list):
            # 转换为tensor
            modality_ids = []
            for m_type in modality_types:
                modality_ids.append(self.modality_type_map.get(m_type, 0))
            modality_ids = torch.tensor(modality_ids, device=x.device)
            modality_ids = modality_ids.unsqueeze(0).expand(batch_size, -1)  # [batch_size, seq_len]
        elif isinstance(modality_types, torch.Tensor):
            modality_ids = modality_types  # [batch_size, seq_len]
        else:
            # fallback: 全部设为第一种模态
            logging.warning("modality_types is not a list or tensor")
        
        # 获取每个位置的专家偏好 [batch_size, seq_len, num_experts]
        expert_logits = self.modality_to_expert_router(modality_ids)
        
        # 应用温度参数
        temperatures = self.modality_temperatures[modality_ids]  # [batch_size, seq_len]
        expert_logits = expert_logits / temperatures.unsqueeze(-1)
        
        # 计算专家概率
        expert_probs = torch.softmax(expert_logits, dim=-1)  # [batch_size, seq_len, num_experts]
        
        # 为每个位置选择top-k专家
        expert_weights, expert_indices = torch.topk(expert_probs, self.num_selected, dim=-1)
        # [batch_size, seq_len, num_selected]
        
        # 重新归一化权重
        expert_weights = expert_weights / (expert_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        return expert_weights, expert_indices
    
    def _independent_routing(self, x):
        """策略2: 每个hidden state独立路由"""
        # x: [batch_size, seq_len, hidden_dim]
        batch_size, seq_len, hidden_dim = x.shape
        
        # 为每个位置独立计算路由
        x_flat = x.view(-1, hidden_dim)  # [batch_size * seq_len, hidden_dim]
        router_logits = self.router(x_flat)  # [batch_size * seq_len, num_experts]
        router_probs = torch.softmax(router_logits / self.temperature, dim=-1)
        
        # 选择top-k专家
        expert_weights, expert_indices = torch.topk(router_probs, self.num_selected, dim=-1)
        # [batch_size * seq_len, num_selected]
        
        # 重新归一化权重
        expert_weights = expert_weights / (expert_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 重塑回原来的形状
        expert_weights = expert_weights.view(batch_size, seq_len, self.num_selected)
        expert_indices = expert_indices.view(batch_size, seq_len, self.num_selected)
        
        return expert_weights, expert_indices
    
    def _sequence_average_routing(self, x):
        """原始策略: 对序列取平均作为路由依据"""
        if x.dim() == 3:
            # 对序列取平均作为路由依据
            router_input = x.mean(dim=1)  # [batch_size, hidden_dim]
        else:
            router_input = x
            
        router_logits = self.router(router_input)  # [batch_size, num_experts]
        router_probs = torch.softmax(router_logits / self.temperature, dim=-1)
        
        # 选择top-k专家
        expert_weights, expert_indices = torch.topk(router_probs, self.num_selected, dim=-1)
        # [batch_size, num_selected]
        
        # 重新归一化权重
        expert_weights = expert_weights / (expert_weights.sum(dim=-1, keepdim=True) + 1e-8)
        
        return expert_weights, expert_indices

class MoELoRALayer(nn.Module):
    """MoE-LoRA层：支持多种路由策略的LoRA专家选择"""
    def __init__(self, in_features, out_features, num_experts=8, num_selected=2, 
                 rank=16, alpha=32, dropout=0.1, modality_names=None, 
                 routing_strategy='independent'):
        super(MoELoRALayer, self).__init__()
        self.num_experts = num_experts
        self.num_selected = num_selected
        self.modality_names = modality_names or []
        self.routing_strategy = routing_strategy
        
        # print("out_features: ", out_features)
        # 创建多个LoRA专家
        self.experts = nn.ModuleList([
            LoRALayer(in_features, out_features, rank, alpha, dropout)
            for _ in range(num_experts)
        ])
        
        # 根据路由策略创建路由器
        if routing_strategy == 'modality_based':
            # 策略1: 基于模态类型的路由 - 每个模态类型都使用相同的路由逻辑
            self.router = MoERouter(
                in_features, num_experts, num_selected, 
                routing_strategy='modality_based'
            )
        elif routing_strategy == 'independent':
            # 策略2: 独立路由 - 每个位置独立选择专家
            self.router = MoERouter(
                in_features, num_experts, num_selected,
                routing_strategy='independent'
            )
        else:
            # 原始策略: 为每个模态创建独立路由器
            self.routers = nn.ModuleDict()
            for modality in self.modality_names:
                self.routers[modality] = MoERouter(
                    in_features, num_experts, num_selected,
                    routing_strategy='sequence_average'
                )
    
    def forward(self, x, modality=None, modality_types=None):
        """
        前向传播
        Args:
            x: 输入张量 [batch_size, seq_len, in_features] 或 [batch_size, in_features]
            modality: 模态类型（用于原始策略）
            modality_types: 位置级模态类型信息（用于新策略）
                - List[str]: 每个位置的模态类型
                - Tensor: [batch_size, seq_len] 模态类型ID
        """
        batch_size = x.size(0)
        
        # 确保输入是3D的
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch_size, 1, in_features]
            was_2d = True
        else:
            was_2d = False
        
        seq_len = x.size(1)
        
        # 用第一个专家确定输出维度
        dummy_output = self.experts[0](x[0:1])  # [1, seq_len, out_features]
        out_features = dummy_output.size(-1)
        output = torch.zeros(batch_size, seq_len, out_features, 
                           dtype=x.dtype, device=x.device)
        
        if self.routing_strategy in ['modality_based', 'independent']:
            # 使用新的路由策略
            expert_weights, expert_indices = self.router(x, modality_types)
            # expert_weights: [batch_size, seq_len, num_selected]
            # expert_indices: [batch_size, seq_len, num_selected]
            
            # 批量处理每个专家
            for expert_idx in range(self.num_experts):
                # 找到使用当前专家的所有位置
                expert_mask = (expert_indices == expert_idx)  # [batch_size, seq_len, num_selected]
                
                if expert_mask.any():
                    # 获取权重和位置信息
                    batch_indices, seq_indices, select_indices = torch.where(expert_mask)
                    weights = expert_weights[batch_indices, seq_indices, select_indices]
                    
                    if len(batch_indices) > 0:
                        # 提取对应位置的输入
                        expert_inputs = x[batch_indices, seq_indices, :]  # [num_calls, in_features]
                        
                        # 应用专家
                        expert_outputs = self.experts[expert_idx](expert_inputs.unsqueeze(1)).squeeze(1)
                        # [num_calls, out_features]
                        
                        # 应用权重
                        weighted_outputs = expert_outputs * weights.unsqueeze(-1)
                        
                        # 使用scatter_add进行高效的向量化累加
                        # 创建索引张量用于scatter操作
                        batch_seq_indices = batch_indices * seq_len + seq_indices  # 展平的索引
                        
                        # 确保数据类型和设备一致
                        weighted_outputs = weighted_outputs.to(dtype=output.dtype, device=output.device)
                        
                        # 将weighted_outputs累加到正确位置
                        output_flat = output.view(-1, out_features)  # [batch_size * seq_len, out_features]
                        output_flat.scatter_add_(0, batch_seq_indices.unsqueeze(-1).expand(-1, out_features), weighted_outputs)
        
        else:
            # 使用原始的模态特定路由策略
            # 路由决策
            if modality is not None and modality in self.routers:
                # 使用指定模态的路由器
                router = self.routers[modality]
                expert_weights, expert_indices = router(x)  # [batch_size, num_selected]
                
                # 处理批量专家调用（原有逻辑）
                expert_calls = []
                for expert_idx in range(self.num_experts):
                    expert_mask = (expert_indices == expert_idx)
                    if expert_mask.any():
                        batch_indices, selected_indices = torch.where(expert_mask)
                        weights = expert_weights[batch_indices, selected_indices]
                        expert_calls.append((expert_idx, batch_indices, weights))
                
                for expert_idx, batch_indices, weights in expert_calls:
                    if len(batch_indices) == 0:
                        continue
                    
                    expert_inputs = x[batch_indices]
                    expert_outputs = self.experts[expert_idx](expert_inputs)
                    weights = weights.to(dtype=expert_outputs.dtype, device=expert_outputs.device)
                    weighted_outputs = expert_outputs * weights.view(-1, 1, 1)
                    weighted_outputs = weighted_outputs.to(dtype=output.dtype, device=output.device)
                    output.index_add_(0, batch_indices, weighted_outputs)
            else:
                # fallback逻辑
                if self.modality_names:
                    default_modality = self.modality_names[0]
                    if default_modality in self.routers:
                        return self.forward(x, default_modality)
                
                expert_outputs = self.experts[0](x)
                output = expert_outputs.to(dtype=output.dtype, device=output.device)
        
        # 如果输入是2D，输出也返回2D
        if was_2d:
            output = output.squeeze(1)
        
        return output

class BaseLLMAdapter(ABC):
    """大语言模型适配器基类"""
    
    def __init__(self, model_path, hidden_dim, num_experts=8, lora_rank=16, 
                 lora_alpha=32, num_layers_to_adapt=4, modality_names=None):
        self.model_path = model_path
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.num_layers_to_adapt = num_layers_to_adapt
        self.modality_names = modality_names or ['demographic', 'chart', 'lab', 'procedure', 'radiology']
        
        self.tokenizer = None
        self.model = None
        self._current_modality_info = None
        
    @abstractmethod
    def load_model(self):
        """加载模型和tokenizer"""
        pass
    
    @abstractmethod
    def integrate_moe_lora(self):
        """集成MoE-LoRA到模型中"""
        pass
    
    @abstractmethod
    def encode_text(self, texts):
        """编码文本，返回序列embedding和attention mask
        
        Args:
            texts: 文本列表
            
        Returns:
            tuple: (text_embeddings, attention_mask)
                - text_embeddings: [batch_size, seq_len, hidden_dim]
                - attention_mask: [batch_size, seq_len]
        """
        pass
    
    @abstractmethod
    def forward(self, inputs_embeds, attention_mask, modality_info=None, **kwargs):
        """前向传播"""
        pass
    
    @abstractmethod
    def forward_hidden_states(self, hidden_states, attention_mask, modality_info=None, **kwargs):
        """直接处理hidden states，跳过embedding层"""
        pass
    
    def freeze_parameters(self):
        """冻结模型参数"""
        for param in self.model.parameters():
            param.requires_grad = False
    
    def set_modality_info(self, modality_info):
        """设置当前模态信息"""
        self._current_modality_info = modality_info


class QwenAdapter(BaseLLMAdapter):
    """Qwen模型适配器"""
    
    def __init__(self, model_path, hidden_dim=1536, routing_strategy='independent', full_finetuning=False, **kwargs):
        self.routing_strategy = routing_strategy  # 添加路由策略参数
        self.full_finetuning = full_finetuning  # 添加全量微调标志
        super().__init__(model_path, hidden_dim, **kwargs)
        self.load_model()
        
        if not self.full_finetuning:
            # 原有的LoRA模式
            self.freeze_parameters()  # 先冻结所有参数
            # self.integrate_moe_lora()  # 然后集成MoE-LoRA
            # self.setup_trainable_parameters()  # 最后设置可训练参数
        else:
            # 全量微调模式：不添加LoRA，不注册hook，保持模型原始结构
            logger.info("启用全量微调模式，保持模型原始结构")
            # 确保所有参数都可训练
            for param in self.model.parameters():
                param.requires_grad = True
            
            # 打印参数统计
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info(f"Qwen模型全量微调参数统计:")
            logger.info(f"  总参数量: {total_params:,}")
            logger.info(f"  可训练参数量: {trainable_params:,}")
            logger.info(f"  可训练参数比例: {100 * trainable_params / total_params:.2f}%")
    
    def setup_trainable_parameters(self):
        """设置可训练参数：冻结原始模型，只训练LoRA参数和embedding层"""
        # 获取模型层（与integrate_moe_lora使用相同的逻辑）
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            # Qwen等模型：model.model.layers
            model_layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            # GPT类模型：model.transformer.h
            model_layers = self.model.transformer.h
        elif hasattr(self.model, 'layers'):
            # 直接的layers
            model_layers = self.model.layers
        else:
            logger.error("无法找到模型的transformer层")
            return
        
        # 解冻LoRA参数
        total_layers = len(model_layers)
        start_layer = max(0, total_layers - self.num_layers_to_adapt)
        
        for layer_idx in range(start_layer, total_layers):
            layer = model_layers[layer_idx]
            
            # 解冻self-attention的LoRA参数
            for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                lora_attr = f'{proj_name}_lora'
                proj_layer = getattr(layer.self_attn, proj_name, None)
                if proj_layer and hasattr(proj_layer, lora_attr):
                    lora_layer = getattr(proj_layer, lora_attr)
                    for param in lora_layer.parameters():
                        param.requires_grad = True
                    logger.info(f"已解冻{proj_name}层的LoRA参数")
            
            # 解冻MLP的LoRA参数
            if hasattr(layer, 'mlp'):
                for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
                    lora_attr = f'{proj_name}_lora'
                    proj_layer = getattr(layer.mlp, proj_name, None)
                    if proj_layer and hasattr(proj_layer, lora_attr):
                        lora_layer = getattr(proj_layer, lora_attr)
                        for param in lora_layer.parameters():
                            param.requires_grad = True
                        logger.info(f"已解冻{proj_name}层的LoRA参数")
        
        # 打印参数统计
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Qwen模型参数统计:")
        logger.info(f"  总参数量: {total_params:,}")
        logger.info(f"  可训练参数量: {trainable_params:,}")
        logger.info(f"  可训练参数比例: {100 * trainable_params / total_params:.2f}%")
    
    def load_model(self):
        """加载Qwen模型和tokenizer"""
        try:
            logger.info(f"加载Qwen模型: {self.model_path}")
            from transformers import AutoModelForCausalLM
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            # 使用AutoModelForCausalLM而不是AutoModel，这样会包含lm_head
            # 使用bfloat16半精度加载，大幅减少显存占用
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                low_cpu_mem_usage=True,  # 减少CPU内存峰值
            )
            logger.info("Qwen模型加载成功")
            logger.info(f"模型包含lm_head: {hasattr(self.model, 'lm_head')}")
            logger.info(f"模型数据类型: {next(self.model.parameters()).dtype}")
        except Exception as e:
            logger.error(f"加载Qwen模型失败: {e}")
            raise
    
    def integrate_moe_lora(self):
        """集成MoE-LoRA到Qwen模型的指定层"""
        logger.info("开始集成MoE-LoRA到Qwen模型...")
        
        # 对于AutoModelForCausalLM，需要访问模型的基础部分
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            # Qwen等模型：model.model.layers
            model_layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            # GPT类模型：model.transformer.h
            model_layers = self.model.transformer.h
        elif hasattr(self.model, 'layers'):
            # 直接的layers
            model_layers = self.model.layers
        else:
            logger.error("无法找到模型的transformer层")
            sys.exit(0)
            return
        
        total_layers = len(model_layers)
        start_layer = max(0, total_layers - self.num_layers_to_adapt)
        
        logger.info(f"总层数: {total_layers}, 适配层数: {self.num_layers_to_adapt}, 起始层: {start_layer}")
        
        # 为指定层的投影添加LoRA
        for layer_idx in range(start_layer, total_layers):
            layer = model_layers[layer_idx]
            logger.info(f"为第 {layer_idx} 层添加MoE-LoRA...")
            
            # 为attention层的投影添加LoRA
            if hasattr(layer, 'self_attn'):
                self._add_lora_to_projection(layer.self_attn, 'q_proj')
                self._add_lora_to_projection(layer.self_attn, 'k_proj')
                self._add_lora_to_projection(layer.self_attn, 'v_proj')
                self._add_lora_to_projection(layer.self_attn, 'o_proj')
            
            # 为MLP层的投影添加LoRA
            if hasattr(layer, 'mlp'):
                if hasattr(layer.mlp, 'gate_proj'):
                    self._add_lora_to_projection(layer.mlp, 'gate_proj')
                if hasattr(layer.mlp, 'up_proj'):
                    self._add_lora_to_projection(layer.mlp, 'up_proj')
                if hasattr(layer.mlp, 'down_proj'):
                    self._add_lora_to_projection(layer.mlp, 'down_proj')
        
        logger.info("MoE-LoRA集成完成")
        

    
    def _add_lora_to_projection(self, module, proj_name):
        """为投影层添加MoE-LoRA"""
        if hasattr(module, proj_name):
            proj_layer = getattr(module, proj_name)
            
            # 创建MoE-LoRA层
            lora_layer = MoELoRALayer(
                in_features=proj_layer.in_features,
                out_features=proj_layer.out_features,
                num_experts=self.num_experts,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                modality_names=self.modality_names,
                routing_strategy=self.routing_strategy
            )
            
            # 将LoRA层正确注册为子模块（而不是简单的属性）
            lora_attr_name = f"{proj_name}_lora"
            proj_layer.add_module(lora_attr_name, lora_layer)
            
            # 注册forward hook
            def create_hook(original_proj, lora_layer):
                def forward_hook(module, input, output):
                    # 获取输入
                    x = input[0]
                    
                    # 获取当前位置的模态信息
                    seq_len = x.size(1) if x.dim() == 3 else 1
                    modality_types = self._get_position_modalities(seq_len)
                    
                    # 应用LoRA（批量处理）
                    lora_output = self._apply_lora_batch(lora_layer, x, modality_types)
                    
                    # 返回原始输出 + LoRA输出
                    return output + lora_output
                
                return forward_hook
            
            # 注册hook
            hook = create_hook(proj_layer, lora_layer)
            proj_layer.register_forward_hook(hook)
            
            logger.debug(f"为 {module.__class__.__name__}.{proj_name} 添加了MoE-LoRA")
    
    def _apply_lora_batch(self, lora_layer, x, modality_types):
        """批量应用LoRA - 支持新的路由策略"""
        batch_size, seq_len, hidden_dim = x.shape if x.dim() == 3 else (x.size(0), 1, x.size(1))
        
        if lora_layer.routing_strategy == 'modality_based':
            # 策略1: 基于模态类型的路由
            return lora_layer(x, modality_types=modality_types)
        elif lora_layer.routing_strategy == 'independent':
            # 策略2: 独立路由
            return lora_layer(x, modality_types=None)
        else:
            # 原始策略: 使用第一个模态类型
            first_modality = modality_types[0] if modality_types else 'default'
            return lora_layer(x, modality=first_modality)
    
    def _patch_forward(self):
        """重写模型的forward方法以支持LoRA"""
        # 现在使用hook方式，不需要重写forward方法
        pass
    
    def _get_position_modalities(self, seq_len):
        """获取每个位置对应的模态类型"""
        if self._current_modality_info is None:
            return ['default'] * seq_len
        
        # 优先使用详细的位置模态类型信息
        if 'position_modality_types' in self._current_modality_info:
            position_types = self._current_modality_info['position_modality_types']
            # 确保长度匹配
            if len(position_types) >= seq_len:
                return position_types[:seq_len]
            else:
                # 如果长度不够，用默认值补齐
                return position_types + ['default'] * (seq_len - len(position_types))
        
        # 回退到旧的区间推断方式
        # modality_position_map = self._current_modality_info.get('modality_position_map', {})
        # modality_types = ['default'] * seq_len
        
        # # 根据位置映射分配模态类型
        # for modality, position_info in modality_position_map.items():
        #     start = position_info['start']
        #     end = position_info['end']
        #     # 确保不超出序列长度
        #     end = min(end, seq_len)
        #     for i in range(start, end):
        #         if i < seq_len:
        #             modality_types[i] = modality
        
        # return modality_types
    
    def encode_text(self, texts):
        """使用Qwen模型编码文本，返回最后一层的hidden states作为语义表示"""
        # 处理文本数据
        processed_texts = []
        for item in texts:
            if isinstance(item, list) and len(item) > 0:
                processed_texts.append(item[0])
            elif isinstance(item, str):
                processed_texts.append(item)
            else:
                processed_texts.append("Null")
        
        try:
            model_device = next(self.model.parameters()).device
            encoded_inputs = self.tokenizer(
                processed_texts, 
                return_tensors='pt', 
                padding=True, 
                truncation=True, 
                max_length=512
            ).to(model_device)
            # print("encoded_inputs:", encoded_inputs.get('input_ids').shape)
            # 使用完整的模型前向传播获取最后一层的hidden states
            # 这样可以获得更丰富的语义表示
            with torch.no_grad():  # 编码时不需要梯度
                outputs = self.model(**encoded_inputs, output_hidden_states=True)
                
                # 获取最后一层的hidden states作为文本的语义表示
                if hasattr(outputs, 'last_hidden_state'):
                    # print("outputs.last_hidden_state:", outputs.last_hidden_state.shape)
                    text_embeddings = outputs.last_hidden_state
                elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                    # print("outputs.hidden_states:", outputs.hidden_states[-1].shape)
                    text_embeddings = outputs.hidden_states[-1]  # 最后一层
                else:
                    # fallback: 如果没有hidden_states，使用第一个输出
                    # print("outputs:", outputs.shape)
                    text_embeddings = outputs[0] if isinstance(outputs, tuple) else outputs
            # sys.exit(0)
            return text_embeddings, encoded_inputs.get('attention_mask')
            
        except Exception as e:
            logger.error(f"文本编码失败: {e}")
            raise
    
    def forward(self, inputs_embeds, attention_mask, modality_info=None, **kwargs):
        """前向传播"""
        # 设置当前的模态信息，供hook使用
        self._current_modality_info = modality_info
        
        # 直接调用原始模型的forward方法
        # LoRA已经通过hook集成到各个投影层中
        # 确保输出hidden_states
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,  # 强制输出hidden_states
            **kwargs
        )
        
        return outputs

    def forward_hidden_states(self, hidden_states, attention_mask, modality_info=None, **kwargs):
        """直接处理hidden states，跳过embedding层"""
       
        # 使用model的forward方法，传入inputs_embeds参数
        outputs = self.model(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs
        )
        
        # 返回最后一层的hidden states
        if hasattr(outputs, 'last_hidden_state'):
            return outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
            return outputs.hidden_states[-1]
        else:
            return outputs[0] if isinstance(outputs, tuple) else outputs
            



class DeepSeekAdapter(BaseLLMAdapter):
    """DeepSeek模型适配器（示例）"""
    
    def __init__(self, model_path, hidden_dim=2048, **kwargs):
        super().__init__(model_path, hidden_dim, **kwargs)
        self.load_model()
        self.freeze_parameters()
        self.integrate_moe_lora()
    
    def load_model(self):
        """加载DeepSeek模型和tokenizer"""
        try:
            logger.info(f"加载DeepSeek模型: {self.model_path}")
            from transformers import AutoModelForCausalLM
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            # 使用AutoModelForCausalLM而不是AutoModel，这样会包含lm_head
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path)
            logger.info("DeepSeek模型加载成功")
            logger.info(f"模型包含lm_head: {hasattr(self.model, 'lm_head')}")
        except Exception as e:
            logger.error(f"加载DeepSeek模型失败: {e}")
            raise
    
    def integrate_moe_lora(self):
        """集成MoE-LoRA到DeepSeek模型"""
        # TODO: 根据DeepSeek模型的具体结构实现
        logger.info("DeepSeek MoE-LoRA集成待实现")
        pass
    
    def encode_text(self, texts):
        """使用DeepSeek模型编码文本，返回序列embedding"""
        # TODO: 实现DeepSeek的文本编码
        # 应该返回 (text_embeddings, attention_mask) 的元组
        # text_embeddings shape: [batch_size, seq_len, hidden_dim]
        batch_size = len(texts)
        dummy_embeddings = torch.zeros(batch_size, 256, self.hidden_dim)
        dummy_mask = torch.ones(batch_size, 256)
        return dummy_embeddings, dummy_mask
    
    def forward(self, inputs_embeds, attention_mask, modality_info=None, **kwargs):
        """前向传播"""
        # TODO: 实现DeepSeek的前向传播
        pass
    
    def forward_hidden_states(self, hidden_states, attention_mask, modality_info=None, **kwargs):
        """直接处理hidden states，跳过embedding层"""
        try:
            # 使用model的forward方法，传入inputs_embeds参数
            outputs = self.model(
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                output_hidden_states=True,
                **kwargs
            )
            
            # 返回最后一层的hidden states
            if hasattr(outputs, 'last_hidden_state'):
                return outputs.last_hidden_state
            elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                return outputs.hidden_states[-1]
            else:
                return outputs[0] if isinstance(outputs, tuple) else outputs
                
        except Exception as e:
            print(f"DeepSeek使用inputs_embeds失败: {e}")
            print("返回原始输入作为回退")
            return hidden_states


class LlamaAdapter(BaseLLMAdapter):
    """Llama模型适配器（示例）"""
    
    def __init__(self, model_path, hidden_dim=4096, **kwargs):
        super().__init__(model_path, hidden_dim, **kwargs)
        self.load_model()
        self.freeze_parameters()
        self.integrate_moe_lora()
    
    def load_model(self):
        """加载Llama模型和tokenizer"""
        try:
            logger.info(f"加载Llama模型: {self.model_path}")
            from transformers import AutoModelForCausalLM
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            # 使用AutoModelForCausalLM而不是AutoModel，这样会包含lm_head
            self.model = AutoModelForCausalLM.from_pretrained(self.model_path)
            logger.info("Llama模型加载成功")
            logger.info(f"模型包含lm_head: {hasattr(self.model, 'lm_head')}")
        except Exception as e:
            logger.error(f"加载Llama模型失败: {e}")
            raise
    
    def integrate_moe_lora(self):
        """集成MoE-LoRA到Llama模型"""
        # TODO: 根据Llama模型的具体结构实现
        logger.info("Llama MoE-LoRA集成待实现")
        pass
    
    def encode_text(self, texts):
        """使用Llama模型编码文本，返回序列embedding"""
        # TODO: 实现Llama的文本编码
        # 应该返回 (text_embeddings, attention_mask) 的元组
        # text_embeddings shape: [batch_size, seq_len, hidden_dim]
        # batch_size = len(texts)
        # dummy_embeddings = torch.zeros(batch_size, 256, self.hidden_dim)
        # dummy_mask = torch.ones(batch_size, 256)
        return dummy_embeddings, dummy_mask
    
    def forward(self, inputs_embeds, attention_mask, modality_info=None, **kwargs):
        """前向传播"""
        # TODO: 实现Llama的前向传播
        pass

    def forward_hidden_states(self, hidden_states, attention_mask, modality_info=None, **kwargs):
        """直接处理hidden states，跳过embedding层"""
        try:
            # 使用model的forward方法，传入inputs_embeds参数
            outputs = self.model(
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                output_hidden_states=True,
                **kwargs
            )
            
            # 返回最后一层的hidden states
            if hasattr(outputs, 'last_hidden_state'):
                return outputs.last_hidden_state
            elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                return outputs.hidden_states[-1]
            else:
                return outputs[0] if isinstance(outputs, tuple) else outputs
                
        except Exception as e:
            print(f"Llama使用inputs_embeds失败: {e}")
            print("返回原始输入作为回退")
            return hidden_states


class MedGemmaAdapter(BaseLLMAdapter):
    """MedGemma模型适配器"""
    
    def __init__(self, model_path, hidden_dim=2560, routing_strategy='independent', full_finetuning=False, **kwargs):
        self.routing_strategy = routing_strategy  # 添加路由策略参数
        self.full_finetuning = full_finetuning  # 添加全量微调标志
        super().__init__(model_path, hidden_dim, **kwargs)
        self.load_model()
        
        if not self.full_finetuning:
            # 原有的LoRA模式
            self.freeze_parameters()  # 先冻结所有参数
            # self.integrate_moe_lora()  # 然后集成MoE-LoRA
            # self.setup_trainable_parameters()  # 最后设置可训练参数
        else:
            # 全量微调模式：不添加LoRA，不注册hook，保持模型原始结构
            logger.info("启用全量微调模式，保持模型原始结构")
            # 确保所有参数都可训练
            for param in self.model.parameters():
                param.requires_grad = True
            
            # 打印参数统计
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info(f"MedGemma模型全量微调参数统计:")
            logger.info(f"  总参数量: {total_params:,}")
            logger.info(f"  可训练参数量: {trainable_params:,}")
            logger.info(f"  可训练参数比例: {100 * trainable_params / total_params:.2f}%")
    
    def setup_trainable_parameters(self):
        """设置可训练参数：冻结原始模型，只训练LoRA参数和embedding层"""
        # 获取模型层（参考QwenAdapter的逻辑）
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            # Gemma类模型：model.model.layers
            model_layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            # GPT类模型：model.transformer.h
            model_layers = self.model.transformer.h
        elif hasattr(self.model, 'layers'):
            # 直接的layers
            model_layers = self.model.layers
        else:
            logger.error("无法找到模型的transformer层")
            return
        
        # 解冻LoRA参数
        total_layers = len(model_layers)
        start_layer = max(0, total_layers - self.num_layers_to_adapt)
        
        for layer_idx in range(start_layer, total_layers):
            layer = model_layers[layer_idx]
            
            # 解冻self-attention的LoRA参数
            for proj_name in ['q_proj', 'k_proj', 'v_proj', 'o_proj']:
                lora_attr = f'{proj_name}_lora'
                proj_layer = getattr(layer.self_attn, proj_name, None)
                if proj_layer and hasattr(proj_layer, lora_attr):
                    lora_layer = getattr(proj_layer, lora_attr)
                    for param in lora_layer.parameters():
                        param.requires_grad = True
                    logger.info(f"已解冻{proj_name}层的LoRA参数")
            
            # 解冻MLP的LoRA参数
            if hasattr(layer, 'mlp'):
                for proj_name in ['gate_proj', 'up_proj', 'down_proj']:
                    lora_attr = f'{proj_name}_lora'
                    proj_layer = getattr(layer.mlp, proj_name, None)
                    if proj_layer and hasattr(proj_layer, lora_attr):
                        lora_layer = getattr(proj_layer, lora_attr)
                        for param in lora_layer.parameters():
                            param.requires_grad = True
                        logger.info(f"已解冻{proj_name}层的LoRA参数")
        
        # 打印参数统计
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"MedGemma模型参数统计:")
        logger.info(f"  总参数量: {total_params:,}")
        logger.info(f"  可训练参数量: {trainable_params:,}")
        logger.info(f"  可训练参数比例: {100 * trainable_params / total_params:.2f}%")
    
    def load_model(self):
        """加载MedGemma模型和tokenizer"""
        try:
            logger.info(f"加载MedGemma模型: {self.model_path}")
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            # 使用AutoModelForCausalLM而不是AutoModel，这样会包含lm_head
            # 使用bfloat16半精度加载，大幅减少显存占用（4B模型从~16GB降到~8GB）
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                low_cpu_mem_usage=True,  # 减少CPU内存峰值
            )
            logger.info("MedGemma模型加载成功")
            logger.info(f"模型包含lm_head: {hasattr(self.model, 'lm_head')}")
            logger.info(f"模型数据类型: {next(self.model.parameters()).dtype}")
            
            # 检查tokenizer是否有pad_token，如果没有则设置
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                logger.info("设置pad_token为eos_token")
                
        except Exception as e:
            logger.error(f"加载MedGemma模型失败: {e}")
            raise
    
    def integrate_moe_lora(self):
        """集成MoE-LoRA到MedGemma模型的指定层"""
        logger.info("开始集成MoE-LoRA到MedGemma模型...")
        
        # 对于AutoModelForCausalLM，需要访问模型的基础部分
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'layers'):
            # Gemma等模型：model.model.layers
            model_layers = self.model.model.layers
        elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'h'):
            # GPT类模型：model.transformer.h
            model_layers = self.model.transformer.h
        elif hasattr(self.model, 'layers'):
            # 直接的layers
            model_layers = self.model.layers
        else:
            logger.error("无法找到模型的transformer层")
            sys.exit(0)
            return
        
        total_layers = len(model_layers)
        start_layer = max(0, total_layers - self.num_layers_to_adapt)
        
        logger.info(f"总层数: {total_layers}, 适配层数: {self.num_layers_to_adapt}, 起始层: {start_layer}")
        
        # 为指定层的投影添加LoRA
        for layer_idx in range(start_layer, total_layers):
            layer = model_layers[layer_idx]
            logger.info(f"为第 {layer_idx} 层添加MoE-LoRA...")
            
            # 为attention层的投影添加LoRA
            if hasattr(layer, 'self_attn'):
                self._add_lora_to_projection(layer.self_attn, 'q_proj')
                self._add_lora_to_projection(layer.self_attn, 'k_proj')
                self._add_lora_to_projection(layer.self_attn, 'v_proj')
                self._add_lora_to_projection(layer.self_attn, 'o_proj')
            
            # 为MLP层的投影添加LoRA
            if hasattr(layer, 'mlp'):
                if hasattr(layer.mlp, 'gate_proj'):
                    self._add_lora_to_projection(layer.mlp, 'gate_proj')
                if hasattr(layer.mlp, 'up_proj'):
                    self._add_lora_to_projection(layer.mlp, 'up_proj')
                if hasattr(layer.mlp, 'down_proj'):
                    self._add_lora_to_projection(layer.mlp, 'down_proj')
        
        logger.info("MoE-LoRA集成完成")
    
    def _add_lora_to_projection(self, module, proj_name):
        """为投影层添加MoE-LoRA"""
        if hasattr(module, proj_name):
            proj_layer = getattr(module, proj_name)
            
            # 创建MoE-LoRA层
            lora_layer = MoELoRALayer(
                in_features=proj_layer.in_features,
                out_features=proj_layer.out_features,
                num_experts=self.num_experts,
                rank=self.lora_rank,
                alpha=self.lora_alpha,
                modality_names=self.modality_names,
                routing_strategy=self.routing_strategy
            )
            
            # 将LoRA层正确注册为子模块（而不是简单的属性）
            lora_attr_name = f"{proj_name}_lora"
            proj_layer.add_module(lora_attr_name, lora_layer)
            
            # 注册forward hook
            def create_hook(original_proj, lora_layer):
                def forward_hook(module, input, output):
                    # 获取输入
                    x = input[0]
                    
                    # 获取当前位置的模态信息
                    seq_len = x.size(1) if x.dim() == 3 else 1
                    modality_types = self._get_position_modalities(seq_len)
                    
                    # 应用LoRA（批量处理）
                    lora_output = self._apply_lora_batch(lora_layer, x, modality_types)
                    
                    # 返回原始输出 + LoRA输出
                    return output + lora_output
                
                return forward_hook
            
            # 注册hook
            hook = create_hook(proj_layer, lora_layer)
            proj_layer.register_forward_hook(hook)
            
            logger.debug(f"为 {module.__class__.__name__}.{proj_name} 添加了MoE-LoRA")
    
    def _apply_lora_batch(self, lora_layer, x, modality_types):
        """批量应用LoRA - 支持新的路由策略"""
        batch_size, seq_len, hidden_dim = x.shape if x.dim() == 3 else (x.size(0), 1, x.size(1))
        
        if lora_layer.routing_strategy == 'modality_based':
            # 策略1: 基于模态类型的路由
            return lora_layer(x, modality_types=modality_types)
        elif lora_layer.routing_strategy == 'independent':
            # 策略2: 独立路由
            return lora_layer(x, modality_types=None)
        else:
            # 原始策略: 使用第一个模态类型
            first_modality = modality_types[0] if modality_types else 'default'
            return lora_layer(x, modality=first_modality)
    
    def _patch_forward(self):
        """重写模型的forward方法以支持LoRA"""
        # 现在使用hook方式，不需要重写forward方法
        pass
    
    def _get_position_modalities(self, seq_len):
        """获取每个位置对应的模态类型"""
        if self._current_modality_info is None:
            return ['default'] * seq_len
        
        # 优先使用详细的位置模态类型信息
        if 'position_modality_types' in self._current_modality_info:
            position_types = self._current_modality_info['position_modality_types']
            # 确保长度匹配
            if len(position_types) >= seq_len:
                return position_types[:seq_len]
            else:
                # 如果长度不够，用默认值补齐
                return position_types + ['default'] * (seq_len - len(position_types))
        
        return ['default'] * seq_len
    
    def encode_text(self, texts):
        """使用MedGemma模型编码文本，返回最后一层的hidden states作为语义表示"""
        # 处理文本数据
        processed_texts = []
        for item in texts:
            if isinstance(item, list) and len(item) > 0:
                processed_texts.append(item[0])
            elif isinstance(item, str):
                processed_texts.append(item)
            else:
                processed_texts.append("missing radiology data")
        
        try:
            model_device = next(self.model.parameters()).device
            encoded_inputs = self.tokenizer(
                processed_texts, 
                return_tensors='pt', 
                padding=True, 
                truncation=True, 
                max_length=256
            ).to(model_device)
            
            # 使用完整的模型前向传播获取最后一层的hidden states
            # 这样可以获得更丰富的语义表示
            with torch.no_grad():  # 编码时不需要梯度
                outputs = self.model(**encoded_inputs, output_hidden_states=True)
                
                # 获取最后一层的hidden states作为文本的语义表示
                if hasattr(outputs, 'last_hidden_state'):
                    text_embeddings = outputs.last_hidden_state
                elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                    text_embeddings = outputs.hidden_states[-1]  # 最后一层
                else:
                    # fallback: 如果没有hidden_states，使用第一个输出
                    text_embeddings = outputs[0] if isinstance(outputs, tuple) else outputs
            
            return text_embeddings, encoded_inputs.get('attention_mask')
            
        except Exception as e:
            logger.error(f"文本编码失败: {e}")
            raise
    
    def forward(self, inputs_embeds, attention_mask, modality_info=None, **kwargs):
        """前向传播"""
        # 设置当前的模态信息，供hook使用
        self._current_modality_info = modality_info
        
        # 直接调用原始模型的forward方法
        # LoRA已经通过hook集成到各个投影层中
        # 确保输出hidden_states
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,  # 强制输出hidden_states
            **kwargs
        )
        
        return outputs

    def forward_hidden_states(self, hidden_states, attention_mask, modality_info=None, **kwargs):
        """直接处理hidden states，跳过embedding层"""
        
        # 使用model的forward方法，传入inputs_embeds参数
        outputs = self.model(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs
        )
        
        # 返回最后一层的hidden states
        if hasattr(outputs, 'last_hidden_state'):
            return outputs.last_hidden_state
        elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
            return outputs.hidden_states[-1]
        else:
            return outputs[0] if isinstance(outputs, tuple) else outputs


class ClinicalBERTAdapter(BaseLLMAdapter):
    """ClinicalBERT (DistilBERT) 模型适配器
    
    注意：BERT是encoder-only模型，与causal LM不同：
    1. 使用mean pooling或[CLS] token获取句子表示
    2. 不需要MoE-LoRA（可选添加普通LoRA）
    3. hidden_dim默认768
    """
    
    def __init__(self, model_path, hidden_dim=768, routing_strategy='independent', 
                 full_finetuning=False, **kwargs):
        self.routing_strategy = routing_strategy
        self.full_finetuning = full_finetuning
        super().__init__(model_path, hidden_dim, **kwargs)
        self.load_model()
        
        if not self.full_finetuning:
            self.freeze_parameters()
        else:
            logger.info("启用全量微调模式，保持模型原始结构")
            for param in self.model.parameters():
                param.requires_grad = True
            
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info(f"ClinicalBERT模型全量微调参数统计:")
            logger.info(f"  总参数量: {total_params:,}")
            logger.info(f"  可训练参数量: {trainable_params:,}")
            logger.info(f"  可训练参数比例: {100 * trainable_params / total_params:.2f}%")
    
    def load_model(self):
        """加载ClinicalBERT (DistilBERT) 模型和tokenizer"""
        try:
            logger.info(f"加载ClinicalBERT模型: {self.model_path}")
            from transformers import AutoModel, AutoTokenizer
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            # BERT使用AutoModel而不是AutoModelForCausalLM
            self.model = AutoModel.from_pretrained(
                self.model_path,
                low_cpu_mem_usage=True,
            )
            
            logger.info("ClinicalBERT模型加载成功")
            logger.info(f"模型类型: {type(self.model).__name__}")
            logger.info(f"模型数据类型: {next(self.model.parameters()).dtype}")
            
            # 检查tokenizer是否有pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                logger.info("设置pad_token为eos_token")
                
        except Exception as e:
            logger.error(f"加载ClinicalBERT模型失败: {e}")
            raise
    
    def integrate_moe_lora(self):
        """ClinicalBERT暂不集成MoE-LoRA，因为是encoder模型"""
        logger.info("ClinicalBERT是encoder模型，跳过MoE-LoRA集成")
        pass
    
    def encode_text(self, texts):
        """使用ClinicalBERT编码文本，返回hidden states
        
        注意：BERT与causal LM不同，我们使用：
        1. 所有token的hidden states用于保持与其他adapter的接口一致
        2. 对于需要句子表示的场景，外部可以对返回的embedding取mean或使用[CLS]
        
        Args:
            texts: 文本列表
            
        Returns:
            tuple: (text_embeddings, attention_mask)
                - text_embeddings: [batch_size, seq_len, hidden_dim]
                - attention_mask: [batch_size, seq_len]
        """
        # 处理文本数据
        processed_texts = []
        for item in texts:
            if isinstance(item, list) and len(item) > 0:
                processed_texts.append(item[0])
            elif isinstance(item, str):
                processed_texts.append(item)
            else:
                processed_texts.append("missing radiology data")
        
        try:
            model_device = next(self.model.parameters()).device
            encoded_inputs = self.tokenizer(
                processed_texts, 
                return_tensors='pt', 
                padding=True, 
                truncation=True, 
                max_length=512  # BERT最大支持512
            ).to(model_device)
            
            with torch.no_grad():
                outputs = self.model(**encoded_inputs, output_hidden_states=True)
                
                # BERT/DistilBERT 返回 last_hidden_state
                if hasattr(outputs, 'last_hidden_state'):
                    text_embeddings = outputs.last_hidden_state
                elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                    text_embeddings = outputs.hidden_states[-1]
                else:
                    text_embeddings = outputs[0] if isinstance(outputs, tuple) else outputs
            
            return text_embeddings, encoded_inputs.get('attention_mask')
            
        except Exception as e:
            logger.error(f"ClinicalBERT文本编码失败: {e}")
            raise
    
    def forward(self, inputs_embeds, attention_mask, modality_info=None, **kwargs):
        """前向传播"""
        self._current_modality_info = modality_info
        
        outputs = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **kwargs
        )
        
        return outputs

    def forward_hidden_states(self, hidden_states, attention_mask, modality_info=None, **kwargs):
        """直接处理hidden states"""
        try:
            outputs = self.model(
                inputs_embeds=hidden_states,
                attention_mask=attention_mask,
                output_hidden_states=True,
                **kwargs
            )
            
            if hasattr(outputs, 'last_hidden_state'):
                return outputs.last_hidden_state
            elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                return outputs.hidden_states[-1]
            else:
                return outputs[0] if isinstance(outputs, tuple) else outputs
                
        except Exception as e:
            logger.error(f"ClinicalBERT forward_hidden_states失败: {e}")
            return hidden_states


def create_llm_adapter(model_type, model_path, routing_strategy='independent', **kwargs):
    """工厂函数：根据模型类型创建对应的适配器
    
    Args:
        model_type: 模型类型 ('deepseek', 'qwen', 'qwen3', 'llama', 'medgemma', 'clinicalbert')
        model_path: 模型路径
        routing_strategy: MoE路由策略
            - 'modality_based': 基于位置的模态类型路由
            - 'independent': 每个hidden state独立路由
            - 'sequence_average': 原始的序列平均路由
        **kwargs: 其他参数
        
    注意: 
        - qwen3 是 qwen 的别名，因为 Qwen2/Qwen3 架构兼容
        - hidden_dim 应从配置文件传入（如 Qwen3 使用 2048）
    """
    adapters = {
        'deepseek': DeepSeekAdapter,
        'qwen': QwenAdapter,
        'qwen3': QwenAdapter,  # Qwen3 与 Qwen2 架构兼容，使用同一个适配器
        'llama': LlamaAdapter,
        'medgemma': MedGemmaAdapter,
        'clinicalbert': ClinicalBERTAdapter,
    }
    
    if model_type.lower() not in adapters:
        raise ValueError(f"不支持的模型类型: {model_type}. 支持的类型: {list(adapters.keys())}")
    
    adapter_class = adapters[model_type.lower()]
    return adapter_class(model_path, routing_strategy=routing_strategy, **kwargs) 