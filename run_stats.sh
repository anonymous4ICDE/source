#!/bin/bash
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
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Valinna_multimodal > running.log 2>&1 &

# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 0.9 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 0.7 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 0.5 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 0.3 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 0.1 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=2 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.1 > running0.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.9 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.1 --data_modality_missing_percentage 0.1 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running.log 2>&1 &



# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.1 --data_modality_missing_percentage 0.1 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running.log 2>&1 &


# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config.yaml --config_name Valinna_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.1 --data_modality_missing_percentage 0.1 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config.yaml --config_name Valinna_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config.yaml --config_name Valinna_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config.yaml --config_name Valinna_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config.yaml --config_name Valinna_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running.log 2>&1 &


# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.1 --data_modality_missing_percentage 0.1 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running.log 2>&1 &


# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.0
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name M3Care  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running.log 2>&1 &


# # # # echo "启动人口统计学模型训练..."
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Valinna_demographic > running.log 2>&1 &

# # # # echo "启动图表模型训练..."
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Valinna_chart > running.log 2>&1 &


# # # # # # echo "启动实验室检测模型训练..."
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Valinna_lab > running.log 2>&1 &

# # # # # # # echo "启动处置事件模型训练..."
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Valinna_procedure > running.log 2>&1 &

# # # # # # # echo "启动放射学报告模型训练..."
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Valinna_radiology > running.log 2>&1 &

# # # # # # # echo "启动多模态序列融合模型训练..."
# CUDA_VISIBLE_DEVICES=1 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2   main.py --use_ddp --config config.yaml --config_name Sequence_multimodal 

# # # # # echo "启动DeepSeek放射学报告模型训练..."
# CUDA_VISIBLE_DEVICES=0 python main.py --mode train_test --config config.yaml --config_name DeepSeek_radiology > running.log 2>&1 &

# # # # # echo "启动Lee2023Learning模型训练..."
# CUDA_VISIBLE_DEVICES=5 python main.py --mode train_test --config config.yaml --config_name Lee23Learning 

# # # # # # # echo "启动DrFuse模型训练..."
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 0.9 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 0.7 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 0.5 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 0.3 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 0.1 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.1 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=6 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.9 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=2 python main_drfuse.py --mode train_test --config config.yaml --config_name DrFuse  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running0.log 2>&1 &
# CUDA_VISIBLE_DEVICES=2 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.1 --data_modality_missing_percentage 0.1 > running0.log 2>&1 &
# CUDA_VISIBLE_DEVICES=2 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running0.log 2>&1 &
# CUDA_VISIBLE_DEVICES=3 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running0.log 2>&1 &
# CUDA_VISIBLE_DEVICES=3 python main.py --mode train_test --config config.yaml --config_name MUSE  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running0.log 2>&1 &


# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name Sequence_multimodal  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.0

# CUDA_VISIBLE_DEVICES=6 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 0.9 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=2 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 1.0 --data_feature_missing_percentage 0.1 --data_modality_missing_percentage 0.1 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=3 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 1.0 --data_feature_missing_percentage 0.3 --data_modality_missing_percentage 0.3 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 1.0 --data_feature_missing_percentage 0.5 --data_modality_missing_percentage 0.5 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=3 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 1.0 --data_feature_missing_percentage 0.7 --data_modality_missing_percentage 0.7 > running.log 2>&1 &
# CUDA_VISIBLE_DEVICES=3 python main.py --mode train_test --config config.yaml --config_name Lee23Learning --data_amount_percentage 1.0 --data_feature_missing_percentage 0.9 --data_modality_missing_percentage 0.9 > running.log 2>&1 &


# CUDA_VISIBLE_DEVICES=4 python main.py --mode train_test --config config.yaml --config_name M3Care


# # # # # # # echo "启动Muse模型训练..."
# CUDA_VISIBLE_DEVICES=7 python main.py --mode train_test --config config.yaml --config_name MUSE

# # # # # # # echo "启动Mymodel训练..."
# CUDA_VISIBLE_DEVICES=0,1 python main.py --mode train_test --config config.yaml --config_name Mymodel
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29500 main.py --use_ddp --config config.yaml --config_name Mymodel 

# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29502 main.py --use_ddp --config config.yaml --config_name Newmodel2
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29508 main.py --use_ddp --config config.yaml --config_name Newmodel_double
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29508 main.py --use_ddp --config config.yaml --config_name Newmodel_ntp
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29508 main.py --use_ddp --config config.yaml --config_name Newmodel_lami
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_bert


# CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port 29504 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.1
# CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port 29504 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix 
# CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port 29502 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix    
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix  --data_amount_percentage 1.0 --data_feature_missing_percentage 0.0 --data_modality_missing_percentage 0.0
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29500 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix    
# CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port 29504 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix    
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix    


# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29500 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix_qwen17 
# CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node=2 --master_port 29502 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix  
# CUDA_VISIBLE_DEVICES=4,5 torchrun --nproc_per_node=2 --master_port 29504 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix  
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix  
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix_qwen17  
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic_fix_qwen17  

# CUDA_VISIBLE_DEVICES=2 python main_stats.py --mode train_test --config config_stats.yaml --config_name M3Care 
CUDA_VISIBLE_DEVICES=2 python main_stats.py --mode train_test --config config_stats.yaml --config_name Lee23Learning 


# CUDA_VISIBLE_DEVICES=4,5  torchrun --nproc_per_node=2 --master_port 29504 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic
# CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port 29500 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic
# CUDA_VISIBLE_DEVICES=6,7 torchrun --nproc_per_node=2 --master_port 29506 main.py --use_ddp --config config.yaml --config_name Newmodel_lami_contrastive_simple_semantic



