#!/usr/bin/env bash
# Reduced-data queue (requested to speed up): one MPR scan per subject, every 4th axial slice
# (~5.3k images, all 347 subjects), subject-level split preserved.
set -u
cd "$(dirname "$0")"
DATA=${DATA:-/home/claude/dl/EarlyStageAlzhiemersClassifier/Alzhiehmer_MRI_Data}
R=../results
python3 frozen_experiments.py --features $R/features_mobilenetv2_224.npz --out_dir $R/frozen_image --protocols image --seeds 0 1 > $R/logs/frozen_image.log 2>&1 &
COMMON="--data_dir $DATA --img_size 224 --batch 32 --first_scan_only --slice_stride 4 --epochs1 4 --epochs2 5 --finetune_layers 30 --patience 3 --n_boot 500 --seed 0"
python3 oasis_pipeline.py $COMMON --split subject --configs mobilenet_ce,mobilenet_focal_cw --out_dir $R/finetune > $R/logs/finetune_subject.log 2>&1
python3 oasis_pipeline.py $COMMON --split image --configs mobilenet_focal_cw --out_dir $R/finetune > $R/logs/finetune_image.log 2>&1
python3 oasis_pipeline.py $COMMON --split subject --configs simple_cnn_ce --out_dir $R/simple_cnn > $R/logs/simple_cnn_subject.log 2>&1
python3 oasis_pipeline.py $COMMON --split image --configs simple_cnn_ce --out_dir $R/simple_cnn > $R/logs/simple_cnn_image.log 2>&1
wait
echo ALL_DONE > $R/logs/ALL_DONE
