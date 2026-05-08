set -ex

export CUDA_VISIBLE_DEVICES=0

declare -A TASK_DATA
TASK_DATA[asqp]="rest15 rest16"
TASK_DATA[acos]="laptop16 rest16"
TASK_DATA[aste]="rest16"
TASK_DATA[tasd]="rest15 rest16"

cd src

# for SVP_TYPE in heuristic rand rank 
for TASK in aste
do
for DATA in ${TASK_DATA[${TASK}]}
do
for DATA_RATIO in 1.0
do
for SEED in 17
do
for K in 6
# for K in 3 7 15
do
INFER_PATH=$K
CTRL_TOKEN=post

# 消融实验参数
USE_CONSISTENCY=True   # 注意：main_new.py 中是 str2bool，所以这里传 True/False

KL_ALPHA=0.3            # 一致性loss权重(（Token+Sentence MSE 的系数 λ）)
# VIEW_SAMPLING=anchor_rand # 新策略
# VIEW_SAMPLING=all # 原始mvp        原始mvp的结果等于rank-1的结果
# VIEW_SAMPLING=anchor_only #只用rank-1
VIEW_SAMPLING=legacy_anchor_rand # 旧版随机策略(我的文章使用)

PROTO_ALPHA=0.3    # Prototype Clustering Loss 权重 (0.0 表示不使用)0.3
# PROTO_ALPHA=0.0    # Prototype Clustering Loss 权重 (0.0 表示不使用)0.3

OUT_DIR="../outputs/$TASK/${DATA}/top${K}_${CTRL_TOKEN}_data${DATA_RATIO}newnewnew1.10psm"

mkdir -p $OUT_DIR


python main_new.py \
    --data_path "../data/" \
    --dataset $DATA \
    --model_name_or_path "/workspace/MVP/t5-base" \
    --output_dir $OUT_DIR \
    --num_train_epochs 20 \
    --save_top_k 0 \
    --task $TASK \
    --top_k $K \
    --ctrl_token $CTRL_TOKEN \
    --multi_path \
    --num_path $INFER_PATH \
    --seed $SEED \
    --train_batch_size 16 \
    --gradient_accumulation_steps 1 \
    --learning_rate 1e-4 \
    --lowercase \
    --sort_label \
    --data_ratio $DATA_RATIO \
    --check_val_every_n_epoch 10  \
    --agg_strategy vote \
    --eval_batch_size 64 \
    --constrained_decode \
    --use_consistency $USE_CONSISTENCY \
    --kl_alpha $KL_ALPHA \
    --view_sampling $VIEW_SAMPLING \
    --proto_alpha $PROTO_ALPHA \
    --do_train \
    | tee ${OUT_DIR}/train.log \
    2> ${OUT_DIR}/train.err
    # --model_name_or_path "PATH TO THE CHECKPOINT" \ # configure the checkpoint path to eval

    # --load_path_cache \
    # --single_view_type $SVP_TYPE \
    # --load_ckpt_name "ckpt path" \
    # > $OUT_DIR/train.log 2>&1&
done
done
done
done
done
# done