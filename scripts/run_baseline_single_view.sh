set -ex

export CUDA_VISIBLE_DEVICES=0

# 【关键点 1】修改为你训练好的 原始 MVP Baseline 模型的路径
OUT_DIR="/workspace/MVP/outputs/TrainedMVP_sameseed/aste/rest16/top5_post_data1.0" 
TASK="aste"
DATA="rest16"
SEED=38
CTRL_TOKEN=post

echo "Evaluating BASELINE Model using Single-View (Rank-1) Inference..."

cd /workspace/MVP/src

# 【关键点 2】使用基线的 main.py 脚本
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
    --do_inference True

# 【关键点 3】
# - 删掉了 --do_train 确保不训练。
# - 删掉了 --multi_path (如果有的话)。
# - 设置 --top_k 1 和 --num_path 1，强迫模型只生成一个视角（最自信的那个）。
# - 确保删除了所有你后加的 AMP 参数 (如 --use_consistency, --proto_alpha 等)，因为基线代码里没有这些参数，传了会报错。