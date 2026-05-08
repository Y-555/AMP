set -ex

export CUDA_VISIBLE_DEVICES=0

# 【非常重要】这里必须指向你那个 "纯净版/原版 Baseline" 训练出来的权重路径
OUT_DIR="/workspace/MVP/outputs/MVPsameSeed/aste/laptop14/top5_post_data1.0"
TASK="aste"
DATA="laptop14"
SEED=3
CTRL_TOKEN=post

echo "Evaluating BASELINE Trained Model using Single-View (Rank-1) Inference..."

cd src

# 注意这里用的是 main.py (针对基线代码)，而不是 main_new.py
python main.py \
    --data_path "../data/" \
    --dataset $DATA \
    --task $TASK \
    --model_name_or_path "t5-base" \
    --output_dir $OUT_DIR \
    --ctrl_token $CTRL_TOKEN \
    --seed $SEED \
    --eval_batch_size 64 \
    --constrained_decode \
    --top_k 1 \
    --num_path 1 \
    --do_inference True \

# 注意：这里我们故意去掉了 --multi_path，强迫基线也退化为单视图 (top_k=1, num_path=1)