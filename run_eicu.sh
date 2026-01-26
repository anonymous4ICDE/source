#!/bin/bash

# 设置NCCL环境变量以解决超时问题
export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_4:1,mlx5_5:1
export NCCL_IB_DISABLE=0 
# export NCCL_SOCKET_IFNAME=bond0
export NCCL_DEBUG=INFO 
export NCCL_IB_RETRY_CNT=7
export NCCL_IB_TIMEOUT=23


# 设置可见GPU
# 单卡训练: CUDA_VISIBLE_DEVICES=0
# 多卡训练: CUDA_VISIBLE_DEVICES=0,1 (使用0和1两张卡)
# echo "启动多模态模型训练..."
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name Valinna_multimodal 
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name Valinna_multimodal   > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name Sequence_multimodal   
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name M3Care  
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name Lee23Learning 
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name MUSE  > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config_eicu_5.yaml --config_name MUSE  > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main_drfuse.py --mode train_test --config config_eicu.yaml --config_name DrFuse 
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse 
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare > running.log 2>&1 &

# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config_eicu.yaml --config_name Valinna_multimodal   > running1.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config_eicu.yaml --config_name Sequence_multimodal  > running1.log 2>&1 &
# CUDA_VISIBLE_DEVICES=0 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare_0semantic
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare_unlearnable
CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare

# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config_eicu.yaml --config_name Lee23Learning  
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config_eicu.yaml --config_name M3Care  
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config_eicu.yaml --config_name DrFuse   
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare 
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare_mask 
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCare_taskCLS 
# CUDA_VISIBLE_DEVICES=0 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCareV2 
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config_eicu.yaml --config_name SigmaCareV3 

