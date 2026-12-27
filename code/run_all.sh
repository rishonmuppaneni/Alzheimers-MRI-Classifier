#!/usr/bin/env bash
# Full experiment queue for Rishon's project (CPU-only, 4 cores). Logs go to results/logs/.
set -u
cd "$(dirname "$0")"
DATA=${DATA:-/home/claude/dl/EarlyStageAlzhiemersClassifier/Alzhiehmer_MRI_Data}
R=../results
mkdir -p $R/logs

# A. frozen-backbone features (skipped if cached)
[ -f $R/features_mobilenetv2_224.npz ] || python3 extract_features.py --data_dir "$DATA" --out $R/features_mobilenetv2_224.npz > $R/logs/extract_features.log 2>&1

# B. imbalance heads: 5 subject-level splits, 3 leaky image-level splits
python3 frozen_experiments.py --features $R/features_mobilenetv2_224.npz --out_dir $R/frozen_subject --protocols subject --seeds 0 1 2 3 4 > $R/logs/frozen_subject.log 2>&1
python3 frozen_experiments.py --features $R/features_mobilenetv2_224.npz --out_dir $R/frozen_image --protocols image --seeds 0 1 2 > $R/logs/frozen_image.log 2>&1

# C. end-to-end two-stage fine-tuning (outline 4.5), budgeted for CPU
COMMON="--data_dir $DATA --img_size 224 --batch 32 --train_cap 1500 --val_cap 300 --epochs1 5 --epochs2 8 --finetune_layers 30 --n_boot 500 --seed 0"
python3 oasis_pipeline.py $COMMON --split subject --configs mobilenet_ce,mobilenet_focal_cw --out_dir $R/finetune > $R/logs/finetune_subject.log 2>&1
python3 oasis_pipeline.py $COMMON --split image --configs mobilenet_focal_cw --out_dir $R/finetune > $R/logs/finetune_image.log 2>&1

# D. student's original simple CNN baseline under both protocols
python3 oasis_pipeline.py $COMMON --split subject --configs simple_cnn_ce --out_dir $R/simple_cnn > $R/logs/simple_cnn_subject.log 2>&1
python3 oasis_pipeline.py $COMMON --split image --configs simple_cnn_ce --out_dir $R/simple_cnn > $R/logs/simple_cnn_image.log 2>&1
echo ALL_DONE > $R/logs/ALL_DONE
