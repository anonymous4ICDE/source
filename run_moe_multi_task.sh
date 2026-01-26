#!/bin/bash
# MoE路由分析 - 多任务版本运行脚本

# 三个任务模型路径
MORTALITY_MODEL="/data/zch/mimic_iv_exp/1project/export/MultimodalMIMIC4Dataset_new_Newmodel_lami_contrastive_simple_semantic_fix_Newmodel_lami_contrastive_simple_semantic_fix_general_20260112_105852_d128dim_y文本last0_moe822QKVFFN04_taskCLS_taskMOE1_learn_0modal_42/models/best_model_avg_auroc.pt"

LONGSTAY_MODEL="/data/zch/mimic_iv_exp/1project/export/MultimodalMIMIC4Dataset_new_Newmodel_lami_contrastive_simple_semantic_fix_Newmodel_lami_contrastive_simple_semantic_fix_general_20260120_003202_d128dim_y文本last0_moe822QKVFFN04_taskCLS_taskMOE1_learn_0modal_42/models/best_model_avg_auroc.pt"

READMISSION_MODEL="/data/zch/mimic_iv_exp/1project/export/MultimodalMIMIC4Dataset_new_Newmodel_lami_contrastive_simple_semantic_fix_Newmodel_lami_contrastive_simple_semantic_fix_general_20260120_003253_d128dim_y文本last0_moe822QKVFFN04_taskCLS_taskMOE1_learn_0modal_42/models/best_model_avg_auroc.pt"

# 配置文件
CONFIG_PATH="/data/zch/mimic_iv_exp/1project/config.yaml"
CONFIG_NAME="Newmodel_lami_contrastive_simple_semantic_fix_draw"

# 保存目录
SAVE_DIR="/data/zch/mimic_iv_exp/1project/plot"

# 分析参数
# NUM_BATCHES: 设置为 -1 或 0 表示使用全部测试集，设置正数表示只使用前N个batch
NUM_BATCHES=-1  # 使用全部测试集
BATCH_SIZE=32
DEVICE="cuda:7"

echo "=============================================="
echo "MoE路由分析 - 多任务版本"
echo "=============================================="
echo "Mortality模型: $MORTALITY_MODEL"
echo "Longstay模型: $LONGSTAY_MODEL"
echo "Readmission模型: $READMISSION_MODEL"
echo "保存目录: $SAVE_DIR"
echo "=============================================="

# 创建保存目录
mkdir -p "$SAVE_DIR"

# 切换到项目目录
cd /data/zch/mimic_iv_exp/1project

# 运行分析
python analyze_moe_multi_task.py \
    --config "$CONFIG_PATH" \
    --config_name "$CONFIG_NAME" \
    --mortality_model "$MORTALITY_MODEL" \
    --longstay_model "$LONGSTAY_MODEL" \
    --readmission_model "$READMISSION_MODEL" \
    --save_dir "$SAVE_DIR" \
    --num_batches $NUM_BATCHES \
    --batch_size $BATCH_SIZE \
    --device "$DEVICE"

echo ""
echo "=============================================="
echo "分析完成！"
echo "=============================================="
echo "结果保存在: $SAVE_DIR"
echo ""
ls -la "$SAVE_DIR/"
