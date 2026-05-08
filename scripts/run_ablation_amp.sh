set -ex

export CUDA_VISIBLE_DEVICES=0

# 指向你已经使用完整 AMP 训练好的模型路径
OUT_DIR="/workspace/MVP/outputs/aste/laptop14/top6_post_data1.0newnewnew1.10"
TASK="aste"
DATA="laptop14"
SEED=3
CTRL_TOKEN=post

echo "Evaluating AMP Trained Model using Single-View (Rank-1) Inference..."

cd src

python main_new.py \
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
    --use_consistency True \
    --kl_alpha 0.3 \
    --proto_alpha 0.3

# 注意：这里我们故意去掉了 --do_train 和 --multi_path
# 这会让模型直接加载 $OUT_DIR/final 中的参数，并且只生成排序第一的视图 (top_k=1, num_path=1)