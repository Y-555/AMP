import argparse
import os
import sys
import logging
import pickle
from functools import partial
import time
from tqdm import tqdm
from collections import Counter
import random
import numpy as np

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
import pytorch_lightning as pl
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.callbacks.progress import TQDMProgressBar
from pytorch_lightning.callbacks import LearningRateMonitor

from transformers import AdamW, T5Tokenizer
from t5 import MyT5ForConditionalGeneration
from transformers import get_linear_schedule_with_warmup

from data_utils_new import ABSADataset, task_data_list, cal_entropy
from const_new import *
from data_utils_new import read_line_examples_from_file
from eval_utils_new import compute_scores, extract_spans_para

import torch.nn.functional as F  # 新增：用于计算KL散度
import torch.nn as nn  # 添加这一行

# configure logging at the root level of Lightning
logging.getLogger("pytorch_lightning").setLevel(logging.INFO)

# configure logging on module level, redirect to file
logger = logging.getLogger("pytorch_lightning.core")


def str2bool(v):
    if isinstance(v, bool):
        return v
    return v.lower() in ('true', '1', 'yes')


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    random.seed(seed)
    # torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    # When running on the CuDNN backend, two further options must be set
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Set a fixed value for the hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"Random seed set as {seed}")

def init_args():
    parser = argparse.ArgumentParser()
    # basic settings
    parser.add_argument("--data_path", default="../data/", type=str)
    parser.add_argument(
        "--task",
        default='asqp',
        choices=["asqp", "acos", "aste", "tasd", "unified", "unified3"],
        type=str,
        help="The name of the task, selected from: [asqp, tasd, aste]")
    parser.add_argument(
        "--dataset",
        default='rest15',
        type=str,
        help="The name of the dataset, selected from: [rest15, rest16]")
    parser.add_argument(
        "--eval_data_split",
        default='test',
        choices=["test", "dev"],
        type=str,
    )
    parser.add_argument("--model_name_or_path",
                        default='t5-base',
                        type=str,
                        help="Path to pre-trained model or shortcut name")
    parser.add_argument("--output_dir",
                        default='outputs/temp',
                        type=str,
                        help="Output directory")
    parser.add_argument("--load_ckpt_name",
                        default=None,
                        type=str,
                        help="load ckpt path")
    parser.add_argument("--do_train",
                        action='store_true',
                        help="Whether to run training.")
    parser.add_argument(
        "--do_inference",
        default=True,
        help="Whether to run inference with trained checkpoints")

    # other parameters
    parser.add_argument("--max_seq_length", default=200, type=int)
    parser.add_argument("--n_gpu", default=0)
    parser.add_argument("--train_batch_size",
                        default=16,
                        type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--eval_batch_size",
                        default=64,
                        type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument(
        '--gradient_accumulation_steps',
        type=int,
        default=1,
        help=
        "Number of updates steps to accumulate before performing a backward/update pass."
    )
    parser.add_argument("--learning_rate", default=1e-4, type=float)
    parser.add_argument("--num_train_epochs",
                        default=20,
                        type=int,
                        help="Total number of training epochs to perform.")
    parser.add_argument('--seed',
                        type=int,
                        default=25,
                        help="random seed for initialization")

    # training details
    parser.add_argument("--weight_decay", default=0.0, type=float)
    parser.add_argument("--adam_epsilon", default=1e-8, type=float)
    parser.add_argument("--warmup_steps", default=0.0, type=float)
    parser.add_argument("--top_k", default=1, type=int)
    parser.add_argument("--multi_path", action='store_true')
    parser.add_argument("--num_path", default=1, type=int)
    parser.add_argument("--beam_size", default=1, type=int)
    parser.add_argument("--save_top_k", default=1, type=int)
    parser.add_argument("--check_val_every_n_epoch", default=1, type=int)
    parser.add_argument("--single_view_type",
                    default="rank",
                    choices=["rank", "rand", "heuristic"],
                    type=str)
    parser.add_argument("--ctrl_token",
                        default="post",
                        choices=["post", "pre", "none"],
                        type=str)
    parser.add_argument("--sort_label",
                        action='store_true',
                        help="sort tuple by order of appearance")
    parser.add_argument("--load_path_cache",
                        action='store_true',
                        help="load decoded path from cache")
    parser.add_argument("--lowercase", action='store_true')
    parser.add_argument("--multi_task", action='store_true')
    parser.add_argument("--constrained_decode",
                        action="store_true",
                        help='constrained decoding when evaluating')
# === 新增：一致性蒸馏框架参数 (For Ablation Study) ===
    parser.add_argument("--use_consistency", type=str2bool, default=False, 
                        help="是否启用 Encoder 双粒度一致性正则")
    # parser.add_argument("--distill_epoch", default=5, type=int, 
    #                     help="从第几个Epoch开始引入Rank-K视图进行蒸馏 (课程学习)")
    parser.add_argument("--kl_alpha", default=0.3, type=float, 
                        help="一致性loss权重(（Token+Sentence MSE 的系数 λ）)")
    # [新增] 用来控制 Prototype 损失权重的开关
    parser.add_argument("--proto_alpha", default=0.0, type=float,
                        help="Prototype Clustering Loss 权重 (0.0 表示不使用)")
    
    # parser.add_argument("--rank_k_prob", default=1.0, type=float,
    #                     help="Rank-K视图参与训练的概率")
    # =====================================================
    parser.add_argument("--view_sampling", default="anchor_rand", choices=["all", "anchor_only", "anchor_rand", "legacy_anchor_rand"],
        help=(
            "Multi-view sampling strategy for TRAIN set:\n"
            "'all'               : use all top_k views (MVP)\n"
            "'anchor_only'       : only use rank-1 view\n"
            "'anchor_rand'       : rank-1 + 1 random view (seed-controlled)\n"
            "'legacy_anchor_rand': old implementation of anchor+rand"
        ),
    )

    parser.add_argument("--wv_tau", default=1.2, type=float,
                        help="threshold for confidence-weighted voting (sum sigmoid(seq_score))")
    # end 
    parser.add_argument('--agg_strategy', type=str, default='vote', choices=['vote', 'rand', 'heuristic', 'pre_rank', 'post_rank','weighted_vote'])
    parser.add_argument("--data_ratio",
                        default=1.0,
                        type=float,
                        help="low resource data ratio")

    args = parser.parse_args()

    # set up output dir which looks like './outputs/rest15/'
    if not os.path.exists('./outputs'):
        os.mkdir('./outputs')

    if not os.path.exists(args.output_dir):
        os.mkdir(args.output_dir)

    return args


class T5FineTuner(pl.LightningModule):
    """
    Fine tune a pre-trained T5 model
    T5 模型微调类，继承自 PyTorch Lightning 的 LightningModule
    主要功能：
    - 定义前向传播流程
    - 配置优化器和学习率调度器
    - 管理训练和验证数据加载
    """

    def __init__(self, config, tfm_model, tokenizer):
        super().__init__()
        self.save_hyperparameters(ignore=['tfm_model'])
        self.config = config
        self.model = tfm_model
        self.tokenizer = tokenizer

        # 这个地方的消融实验用注释解决
        # === 创新点：初始化情感原型 (Prototypes) ===
        # # 假设有 3 种情感: Positive, Neutral, Negative
        # # 维度与 T5 hidden size 一致 (768 for t5-base)
        # self.num_prototypes = 3
        # self.hidden_size = 768 
        # # 使用 nn.Parameter 让原型参与训练更新
        # self.prototypes = nn.Parameter(torch.randn(self.num_prototypes, self.hidden_size))
        # # 情感标签映射 (需要根据具体任务调整，这里以 ASTE 为例)
        # # 假设标签 ID: POS=0, NEU=1, NEG=2 (需要从数据中解析)

        #new
        # === 创新点：情感流形原型 (Self-Supervised Prototypes) ===
        # 3个原型对应潜在的 Positive, Neutral, Negative 聚类中心
        self.num_prototypes = 3
        self.hidden_size = 768 
        
        # [修改] 使用正交初始化 (Orthogonal Initialization) 替代 randn
        # 这样能保证初始时这3个向量互不相关，更容易学出独立簇
        self.prototypes = nn.Parameter(torch.empty(self.num_prototypes, self.hidden_size))
        torch.nn.init.orthogonal_(self.prototypes)
        
        # [新增] 温度系数，控制聚类的“尖锐”程度
        self.temperature = 0.1
        # new

    def forward(self,  # 前向传播
                input_ids,
                attention_mask=None,
                decoder_input_ids=None,
                decoder_attention_mask=None,
                labels=None):
        return self.model(
            input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
        )

    def _step(self, batch):
        """ 单步训练/验证逻辑
        Args：
            batch: 当前批次数据（包含以下键的字典）：
                - source_ids: 输入序列的 token ids
                - source_mask: 输入序列的 attention mask
                - target_ids: 目标序列的 token ids
                - target_mask: 目标序列的 attention mask
        Returns:
            loss: 计算得到的损失值
        """
        # 获取目标序列标签并处理填充token
        lm_labels = batch["target_ids"]
        # 将pad_token_id替换为-100，忽略填充部分的损失计算
        lm_labels[lm_labels[:, :] == self.tokenizer.pad_token_id] = -100  # 忽略填充部分的损失计算

        # 前向传播计算模型输出
        outputs = self(input_ids=batch["source_ids"],
                       attention_mask=batch["source_mask"],
                       labels=lm_labels,
                       decoder_attention_mask=batch['target_mask'])

        loss = outputs[0]   # 从输出元组中提取loss值
        return loss

    # def training_step(self, batch, batch_idx):
    #     """
    #     训练步骤
    #     Args：
    #         batch: 当前批次数据
    #         batch_idx: 当前批次索引
    #     Returns:
    #         包含"train_loss"的字典
    #     """
    #     # 调用_sped方法（单步训练）计算当前批次的损失
    #     loss = self._step(batch)

    #     # 使用PyTorch Lightning的log方法记录训练损失

    #     self.log("train_loss", loss) # 记录训练损失loss
    #     return loss  # 返回包含损失的字典，用于自动优化
    

    def training_step(self, batch, batch_idx):
        """
        双粒度 Encoder 一致性正则：
        - 两次前向：同一输入，不同 dropout
        - Loss = 0.5*(CE1+CE2) + kl_alpha * (token_mse + sent_mse)
        - 这里不使用课程学习：所有 epoch 都加一致性
        """
        lm_labels = batch["target_ids"]
        lm_labels[lm_labels[:, :] == self.tokenizer.pad_token_id] = -100

        # 第一次前向
        outputs1 = self.model(
            input_ids=batch["source_ids"],
            attention_mask=batch["source_mask"],
            labels=lm_labels,
            decoder_attention_mask=batch["target_mask"],
            output_hidden_states=True,
            return_dict=True,
        )
        loss1 = outputs1.loss

        # 如果没开一致性，就退化为原始 CE
        if not getattr(self.config, "use_consistency", False):
            self.log("train_loss", loss1, prog_bar=True)
            return loss1

        # 第二次前向（R-Drop 风格）
        outputs2 = self.model(
            input_ids=batch["source_ids"],
            attention_mask=batch["source_mask"],
            labels=lm_labels,
            decoder_attention_mask=batch["target_mask"],
            output_hidden_states=True,
            return_dict=True,
        )
        loss2 = outputs2.loss

        encoder_hidden1 = outputs1.encoder_last_hidden_state  # [B, L, H]
        encoder_hidden2 = outputs2.encoder_last_hidden_state  # [B, L, H]

        # A. Token-level MSE
        token_mse = F.mse_loss(encoder_hidden1, encoder_hidden2)

        # B. Sentence-level MSE（mask mean pooling）
        mask = batch["source_mask"].unsqueeze(-1).float()       # [B, L, 1]
        sum_mask = torch.clamp(mask.sum(1), min=1e-9)           # [B, 1]

        sent_emb1 = (encoder_hidden1 * mask).sum(1) / sum_mask  # [B, H]
        sent_emb2 = (encoder_hidden2 * mask).sum(1) / sum_mask  # [B, H]

        sent_mse = F.mse_loss(sent_emb1, sent_emb2)

        ce_loss = 0.5 * (loss1 + loss2)
        consist_loss = token_mse + sent_mse

        #new
        # === 5. [新增] 自监督原型聚类 Loss (Cluster Consistency) ===
        # 由 proto_alpha 控制是否启用，方便消融
        proto_alpha = getattr(self.config, "proto_alpha", 0.0)
        loss_proto = 0.0 # 默认值为 0

        # 只有当系数 > 0 时才进行计算 (Ours Full)
        if proto_alpha > 0.0:
            # 5.1 归一化特征和原型 (Cosine Similarity 前置步骤)
            z1 = F.normalize(sent_emb1, dim=1)  # [B, H]
            z2 = F.normalize(sent_emb2, dim=1)  # [B, H]
            c = F.normalize(self.prototypes, dim=1) # [K, H]

            # 5.2 计算样本属于每个原型的概率分布 (Softmax over Prototypes)
            # logits: [B, K] = [B, H] @ [H, K]
            # temperature 控制分布的尖锐程度 (0.1 是个经验值)
            scores1 = torch.matmul(z1, c.t()) / self.temperature
            scores2 = torch.matmul(z2, c.t()) / self.temperature
            
            q1 = F.softmax(scores1, dim=1) # View 1 分布
            q2 = F.softmax(scores2, dim=1) # View 2 分布 

            # 5.3 聚类一致性 (Symmetric KL Divergence)
            # 强迫同一个样本的两个视图被分配到同一个 Prototype
            log_q1 = F.log_softmax(scores1, dim=1)
            log_q2 = F.log_softmax(scores2, dim=1)
            
            kl1 = F.kl_div(log_q1, q2, reduction='batchmean')
            kl2 = F.kl_div(log_q2, q1, reduction='batchmean')
            proto_dist_loss = 0.5 * (kl1 + kl2)

            # 5.4 最大熵正则化 (Maximize Entropy / Avoid Collapse)
            # 防止所有样本都坍塌到同一个原型上 (Trivial Solution)
            # 目标：让 Batch 内的平均分配概率尽可能均匀
            avg_prob = 0.5 * (q1.mean(dim=0) + q2.mean(dim=0)) # [K]
            # 最小化 (-Entropy)，即最大化 Entropy
            me_loss = torch.sum(avg_prob * torch.log(avg_prob + 1e-9))
            
            # 组合 Prototype Loss
            # 0.5 * me_loss 是为了平衡聚类紧凑度和分布均匀度
            loss_proto = proto_dist_loss + 0.5 * me_loss
            
            # 记录日志，方便观察是否坍塌 (me_loss 应该趋于 -log(K))
            self.log("proto_dist", proto_dist_loss)
            self.log("proto_me", me_loss)
        # new

        alpha = getattr(self.config, "kl_alpha", 1.0)  # 实际值来自sh命令行
        # total_loss = ce_loss + alpha * consist_loss

        # 总 Loss = CE + alpha * MSE + proto_alpha * ProtoLoss
        total_loss = ce_loss + alpha * consist_loss + proto_alpha * loss_proto

        self.log("train_loss", total_loss, prog_bar=True)
        self.log("ce_loss", ce_loss)
        self.log("token_mse", token_mse)
        self.log("sent_mse", sent_mse)
        
        #new
        if proto_alpha > 0.0:
            self.log("proto_loss", loss_proto)
        # new

        return total_loss

#     def training_step(self, batch, batch_idx):
#         """
#         训练步骤 - 动态视图一致性 (R-Drop with Encoder MSE) + Warmup
#         """
#         lm_labels = batch["target_ids"]
#         lm_labels[lm_labels[:, :] == self.tokenizer.pad_token_id] = -100

#         # 1. 第一次前向传播
#         outputs1 = self.model(
#             input_ids=batch["source_ids"],
#             attention_mask=batch["source_mask"],
#             labels=lm_labels,
#             decoder_attention_mask=batch['target_mask'],
#             output_hidden_states=True,
#             return_dict=True
#         )
#         loss1 = outputs1.loss

#         # === 核心修复：Warmup 机制 ===
#         # 如果未开启一致性，或者当前 Epoch 处于 Warmup 阶段 (小于 distill_epoch)
#         # 则只进行普通的 CE 训练，不加约束
#         if not self.config.use_consistency or self.current_epoch < self.config.distill_epoch:
#             self.log("train_loss", loss1)
#             return loss1

#         # 2. 第二次前向传播 (R-Drop)
#         outputs2 = self.model(
#             input_ids=batch["source_ids"],
#             attention_mask=batch["source_mask"],
#             labels=lm_labels,
#             decoder_attention_mask=batch['target_mask'],
#             output_hidden_states=True,
#             return_dict=True
#         )
#         loss2 = outputs2.loss

#         # 3. 计算 Encoder 一致性 Loss (MSE)
#         encoder_hidden1 = outputs1.encoder_last_hidden_state
#         encoder_hidden2 = outputs2.encoder_last_hidden_state
        
#         loss_consist = F.mse_loss(encoder_hidden1, encoder_hidden2)
# #new
#         # === 创新点：对比学习 Loss (SimCSE) ===
#         # 获取句向量 (Mean Pooling)
#         mask = batch["source_mask"].unsqueeze(-1).expand(encoder_hidden1.size()).float()
#         sum_mask = torch.clamp(mask.sum(1), min=1e-9)
        
#         sent_emb1 = torch.sum(encoder_hidden1 * mask, 1) / sum_mask
#         sent_emb2 = torch.sum(encoder_hidden2 * mask, 1) / sum_mask
        
#         # 归一化
#         z1 = F.normalize(sent_emb1, dim=1)
#         z2 = F.normalize(sent_emb2, dim=1)
        
#         # 计算余弦相似度矩阵 [batch, batch]
#         # 温度系数 0.05
#         cos_sim = torch.matmul(z1, z2.T) / 0.05  
        
#         # 标签：对角线是正例 (z1[i] 和 z2[i] 是同一句子的不同视图)
#         labels = torch.arange(cos_sim.size(0)).long().to(self.device)
        
#         loss_contrastive = F.cross_entropy(cos_sim, labels)
# # new

#         # 4. 总 Loss
#         ce_loss = 0.5 * (loss1 + loss2)
#         total_loss = ce_loss + self.config.kl_alpha * loss_consist
#          # 结合 MSE (细粒度) 和 Contrastive (粗粒度+分布优化)
# #new      # 建议权重：MSE=1.0, Contrastive=0.1 (避免主导 Loss)
#         # total_loss = ce_loss + self.config.kl_alpha * (loss_consist + 0.1 * loss_contrastive)


#         self.log("train_loss", total_loss)
#         self.log("ce_loss", ce_loss)
#         self.log("consist_loss", loss_consist)
#         self.log("contrast_loss", loss_contrastive) # new
        
#         return total_loss
    
    def evaluate(self, batch, stage=None):
        """ 评估步骤,验证集和测试集的性能评估
        Args：
            batch: 当前批次数据
            stage: 评估阶段（'val'或’test‘），用于区分验证和测试阶段
        """
        # get f1、
        # 生成预测结果
        outs = self.model.generate(input_ids=batch['source_ids'],
                                   attention_mask=batch['source_mask'],
                                   max_length=self.config.max_seq_length,
                                   return_dict_in_generate=True,
                                   output_scores=True,
                                   num_beams=1)  # num_beams=1表示贪心搜索
        # 解码预测结果（dec:预测的序列）和真实标签（target：真实的目标序列）
        dec = [  
            self.tokenizer.decode(ids, skip_special_tokens=True) # 跳过特殊token解码
            for ids in outs.sequences  # 遍历生成的序列
        ]
        target = [
            self.tokenizer.decode(ids, skip_special_tokens=True)
            for ids in batch["target_ids"]   # 遍历目标序列
        ]
        # 计算评估指标(F1,precision,recall等)
        scores, _, _ = compute_scores(dec, target, verbose=False)
        f1 = torch.tensor(scores['f1'], dtype=torch.float64)

        # get loss
        loss = self._step(batch)

        # 记录评估指标
        if stage:
            self.log(f"{stage}_loss",  # 指标名称格式 ： val_loss 或 test_loss
                     loss,  # 要记录的损失值
                     prog_bar=True, # 在进度条中显示
                     on_step=False, # 不记录每个训练step的值
                     on_epoch=True) # 记录整个epoch的平均值
            self.log(f"{stage}_f1",
                     f1,
                     prog_bar=True,
                     on_step=False,
                     on_epoch=True)

    def validation_step(self, batch, batch_idx):
        """
        验证步骤 - PyTorch Lightning 框架要求的验证逻辑
        Args：
            batch: 当前批次数据
            batch_idx: 当前批次索引
        """
        self.evaluate(batch, "val") # 调用evaluate方法进行评估，标记阶段为"val"

    def test_step(self, batch, batch_idx):
        self.evaluate(batch, "test")

    def configure_optimizers(self):
        """ Prepare optimizer and schedule (linear warmup and decay) """
        """配置优化器和学习率调度器
        功能：
         - 创建AdamW优化器，对参数分组处理
         - 设置线性warmup和衰减的学习率调度器
         - 返回优化器和调度器的配置供PyTorch Lightning使用
        """
        model = self.model
        # 定义不需要权重衰减的参数名模式
        no_decay = ["bias", "LayerNorm.weight"]

        #new
        # [新增] 专门为原型参数创建一个参数组
        # 通常原型的学习率可以设得比模型大一点，或者是保持一致。这里保持一致。
        proto_params = [self.prototypes]

        #new

        # 参数分组：分为需要权重衰减和不需要权重衰减的两组
        optimizer_grouped_parameters = [
            # 第一组：需要权重衰减的参数
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if not any(nd in n for nd in no_decay) # 过滤掉不需要衰减的参数
                ],
                "weight_decay": 
                self.config.weight_decay,  # 使用配置的权重衰减率
            },
            # 第二组：不需要权重衰减的参数
            {
                "params": [
                    p for n, p in model.named_parameters()
                    if any(nd in n for nd in no_decay) # 过滤掉需要衰减的参数
                ],
                "weight_decay":
                0.0,  # 权重衰减设置为0
            },
            #new 
            # [修改] 加入原型参数组，不使用 weight_decay
            {
                "params": proto_params,
                "weight_decay": 0.0,
            }
            # new
        ]
        # 创建AdamW优化器
        optimizer = AdamW(optimizer_grouped_parameters,
                          lr=self.config.learning_rate, # 使用配置的学习率
                          eps=self.config.adam_epsilon) # 使用配置的epsilon值
        # 配置学习率调度器(线性warmup和衰减)
        scheduler = {
            "scheduler":
            get_linear_schedule_with_warmup(optimizer,
                                            **self.config.lr_scheduler_init),  # 从配置中获取warmup和训练步数
            "interval":
            "step",  # 按照step更新学习率
        }
        return [optimizer], [scheduler]

    def train_dataloader(self):
        """
        训练数据加载器 - 创建并返回训练数据集的DataLoader
        功能：
        - 初始化ABSADataset数据集，加载训练数据
        - 创建DataLoader，设置批次大小、是否打乱数据等
        - 返回DataLoader供训练使用
        """
        print("load training data.")
        # 初始化训练数据集
        train_dataset = ABSADataset(tokenizer=self.tokenizer, # 使用的tokenizer
                                    task_name=args.task,
                                    data_name=args.dataset,
                                    data_type="train",
                                    top_k=self.config.top_k,  # top-k 参数控制生成的视图数量
                                    args=self.config,
                                    max_len=self.config.max_seq_length)

        dataloader = DataLoader(
            train_dataset,
            batch_size=self.config.train_batch_size,
            drop_last=True
            if args.data_ratio > 0.3 else False, # don't drop on few-shot  # 数据量少时不丢弃最后不完整的批次
            shuffle=True,  # 打乱数据的顺序
            num_workers=2)  # 数据加载的线程数

        return dataloader

    def val_dataloader(self):
        """
        验证数据加载器 - 创建并返回验证数据集的DataLoader
        功能：
        - 初始化ABSADataset数据集，加载验证数据
        - 创建DataLoader，设置批次大小、是否打乱数据等
        - 返回DataLoader供验证使用
        """
        val_dataset = ABSADataset(tokenizer=self.tokenizer,
                                  task_name=args.task,
                                  data_name=args.dataset,
                                  data_type="dev", # 数据类型（验证集）
                                  top_k=self.config.num_path,
                                  args=self.config,
                                  max_len=self.config.max_seq_length)
        return DataLoader(val_dataset,
                          batch_size=self.config.eval_batch_size,
                          num_workers=2)

    @staticmethod
    def rindex(_list, _value): # _list 是函数的第一个参数，表示要搜索的列表。
                                #_value 是函数的第二个参数，表示要查找的值
        """
        反向查找元素在列表中的索引位置
        功能：
        - 从列表末尾开始查找指定元素的索引
        - 返回与标准list.index()相同的正向索引值
        
        Args:
            _list (list): 要搜索的列表
            _value: 要查找的元素值
            
        Returns:
            int: 元素在列表中的正向索引位置(从0开始)            
            如果元素不存在会抛出ValueError异常
        """
        return len(_list) - _list[::-1].index(_value) - 1
    # python 的切片操作，[::-1] 表示将列表反转
    # .index(_value) 是列表的内置方法，用于返回 _value 在列表中第一次出现的索引。
    # _list[::-1].index(_value) 是目标值从末尾开始的偏移量。

    def prefix_allowed_tokens_fn(self, task, data_name, source_ids, batch_id,
                                 input_ids):
        """
        约束解码函数 - 控制生成过程中允许的token。主要是确保 生成的输出符合预定义的格式
        功能：
        - 根据当前解码状态和输入序列，动态限制下一步允许生成的token
        - 实现语法约束，确保生成的输出符合预定义的格式
        
        Args:
            task: 当前任务名称(asqp/acos/aste等)
            data_name: 数据集名称(rest15/rest16等) 
            source_ids: 输入序列的token ids
            batch_id: 当前批次索引
            input_ids: 当前已生成的token ids序列
            
        Returns:
            list: 允许生成的token id列表
        """
        # 如果force_tokens.json不存在，则创建并初始化
        if not os.path.exists('./force_tokens.json'):
            dic = {"cate_tokens":{}, "all_tokens":{}, "sentiment_tokens":[], 'special_tokens':[]}
            # 初始化所有任务的force words（不同任务和数据集下必须包含的强制词汇）
            for task in force_words.keys(): #遍历force_words字典的所有键（任务名称）
                dic["all_tokens"][task] = {}
                for dataset in force_words[task].keys():
                    cur_list = force_words[task][dataset]
                    tokenize_res = []
                    for w in cur_list:
                        tokenize_res.extend(self.tokenizer(w, return_tensors='pt')['input_ids'].tolist()[0])
                    dic["all_tokens"][task][dataset] = tokenize_res
            # 初始化类别token,遍历类别列表（cate_list）中的每个类别
            for k,v in cate_list.items():
                tokenize_res = []  # 初始化一个空列表，用于存储当前类别的所有token id
                for w in v:  # 遍历当前类别下的每个词汇
                    tokenize_res.extend(self.tokenizer(w, return_tensors='pt')['input_ids'].tolist()[0]) 
                dic["cate_tokens"][k] = tokenize_res
            # 初始化情感token
            sp_tokenize_res = []
            for sp in ['great', 'ok', 'bad']:
                sp_tokenize_res.extend(self.tokenizer(sp, return_tensors='pt')['input_ids'].tolist()[0])
            for task in force_words.keys():  # 遍历所有任务
                dic['sentiment_tokens'][task] = sp_tokenize_res # 为每个任务分配相同的情感标记列表
            dic['sentiment_tokens'] = sp_tokenize_res  # 设置全局的情感标记列表
            # 初始化特殊token
            special_tokens_tokenize_res = []
            for w in ['[O','[A','[S','[C','[SS']:
                special_tokens_tokenize_res.extend(self.tokenizer(w, return_tensors='pt')['input_ids'].tolist()[0]) 
            special_tokens_tokenize_res = [r for r in special_tokens_tokenize_res if r != 784]
            dic['special_tokens'] = special_tokens_tokenize_res
            # 保存到文件
            import json
            with open("force_tokens.json", 'w') as f:
                json.dump(dic, f, indent=4)

        # 预定义的token id映射
        to_id = {
            'OT': [667],  # Opinion Term
            'AT': [188],  # Aspect Term
            'SP': [134],  # Sentiment Polarity
            'AC': [254],  # Aspect Category
            'SS': [4256], # Start Separator
            'EP': [8569], # End Separator
            '[': [784],   # Left Bracket
            ']': [908],   # Right Bracket
            'it': [34],   # 'it' token
            'null': [206,195] # 'null' token
        }


        left_brace_index = (input_ids == to_id['['][0]).nonzero()
        right_brace_index = (input_ids == to_id[']'][0]).nonzero()
        num_left_brace = len(left_brace_index)
        num_right_brace = len(right_brace_index)
        last_right_brace_pos = right_brace_index[-1][
            0] if right_brace_index.nelement() > 0 else -1
        last_left_brace_pos = left_brace_index[-1][
            0] if left_brace_index.nelement() > 0 else -1
        cur_id = input_ids[-1]

        # 根据当前token决定允许的下一个token
        if cur_id in to_id['[']:
            return force_tokens['special_tokens']
        elif cur_id in to_id['AT'] + to_id['OT'] + to_id['EP'] + to_id['SP'] + to_id['AC']:  
            return to_id[']']  
        elif cur_id in to_id['SS']:  
            return to_id['EP'] 

        # 获取当前术语类型
        if last_left_brace_pos == -1:
            return to_id['['] + [1]   # 如果last_left_brace_pos=-1，说明没有找到任何左括号，是句子开始位置: [
        elif (last_left_brace_pos != -1 and last_right_brace_pos == -1) \
            or last_left_brace_pos > last_right_brace_pos: #第一个是找到了左括号。且找到了右括号。 or 最近的左括号位置在最近的右括号之后，说明有未闭合的左括号
            return to_id[']']  # 需要闭合括号，就要插入一个
        else:
            cur_term = input_ids[last_left_brace_pos + 1]  # 前两个条件都不满足，说明括号是匹配的。获取当前术语类型

        # 根据当前术语类型返回允许的token
        ret = [] # 变量初始化，初始化一个空列表，作为最终返回值的默认值
        if cur_term in to_id['SP']:  # 如果当前术语类型是情感极性
            ret = force_tokens['sentiment_tokens'][task]  # 则从 force_tokens['sentiment_tokens'] 中获取与当前任务 task 对应的情感词列表。
        elif cur_term in to_id['AT']:  # 方面术语
            force_list = source_ids[batch_id].tolist()
            if task != 'aste':  
                force_list.extend(to_id['it'] + [1])  
            ret = force_list  
        elif cur_term in to_id['SS']:  # 分隔符
            ret = [3] + to_id[']'] + [1]
        elif cur_term in to_id['AC']:  # 方面类别
            ret = force_tokens['cate_tokens'][data_name]
        elif cur_term in to_id['OT']:  # 观点术语
            force_list = source_ids[batch_id].tolist()
            if task == "acos":
                force_list.extend(to_id['null'])  # null
            ret = force_list
        else:
            raise ValueError(cur_term)

        # 根据括号平衡状态调整返回的token列表
        if num_left_brace == num_right_brace:   # 如果左括号数量等于右括号数量
            ret = set(ret)     # 将ret转换为集合，去除重复元素
            ret.discard(to_id[']'][0]) # 移除右括号
            for w in force_tokens['special_tokens']:  # 遍历特殊token列表并移除
                ret.discard(w)
            ret = list(ret)    # 将集合转换回列表
        elif num_left_brace > num_right_brace:  # 如果左括号数量大于右括号数量
            ret += to_id[']']   # 添加右括号
        else:
            raise ValueError
        ret.extend(to_id['['] + [1]) # 添加左括号
        return ret


def evaluate(model, task, data, data_type):
    """
    Compute scores given the predictions and gold labels
    模型性能评估
    功能：
    - 在指定数据集上运行模型推理
    - 计算模型在指定数据集上的性能指标（如F1、Precision、Recall等）
    - 输出预测样例对比
    """
    # 读取原始数据文件获取句子和标签
    tasks, datas, sents, _ = read_line_examples_from_file(
        f'../data/{task}/{data}/{data_type}.txt', task, data, lowercase=False)

    outputs, targets, probs = [], [], []
    all_scores = [] # 新增：用于存储生成序列的置信度分数
    num_path = args.num_path   # 使用多路径时的路径数量
    # 多路径是为了并行生成多条候选路径，避免带来局部最优
    # 对于某些任务，限制路径数量上限为5
    if task in ['aste', 'tasd']:
        num_path = min(5, num_path)

    cache_file = os.path.join(
        args.output_dir, "result_{}{}{}_{}_path{}_beam{}.pickle".format(
            "best_" if args.load_ckpt_name else "",
            "cd_" if args.constrained_decode else "", task, data, num_path,
            args.beam_size))
    # 如果启用缓存且缓存文件存在，直接加载
    if args.load_path_cache:
        with open(cache_file, 'rb') as handle:
            # (outputs, targets, probs) = pickle.load(handle)
            # 新增 修改：加载时包含 scores
            (outputs, targets, probs, all_scores) = pickle.load(handle)
    else:
        # 准备数据集和数据加载器
        dataset = ABSADataset(model.tokenizer,
                              task_name=task,
                              data_name=data,
                              data_type=data_type,
                              top_k=num_path,
                              args=args,
                              max_len=args.max_seq_length)
        data_loader = DataLoader(dataset,
                                 batch_size=args.eval_batch_size,
                                 num_workers=2)
        device = torch.device('cuda:0')
        model.model.to(device)
        model.model.eval()

        # [新增 1] 初始化存储列表
        vis_embeddings = []
        vis_labels = []

        # 批量生成预测结果
        for batch in tqdm(data_loader):
            # [新增 2] 提取 Encoder 特征用于可视化 (仅在做推理且是测试集时)
            if args.do_inference and data_type == 'test':
                with torch.no_grad():
                    # 1. 手动跑一遍 Encoder
                    encoder = model.model.get_encoder()
                    input_ids = batch['source_ids'].to(device)
                    attention_mask = batch['source_mask'].to(device)
                    
                    enc_outputs = encoder(input_ids=input_ids, attention_mask=attention_mask)
                    hidden_states = enc_outputs.last_hidden_state # [B, L, H]
                    
                    # 2. Mean Pooling 得到句向量
                    mask = attention_mask.unsqueeze(-1).float()
                    sum_mask = torch.clamp(mask.sum(1), min=1e-9)
                    sent_emb = (hidden_states * mask).sum(1) / sum_mask # [B, H]
                    
                    vis_embeddings.append(sent_emb.cpu().numpy())
                    
                    # 3. 解析 Gold Label (简易版：根据target字符串包含的情感词)
                    # 假设 target 格式类似: "[A] food [O] good [S] positive"
                    # 需要根据你的任务标签格式调整。这里适配 ASTE/ASQP/TASD 等生成式任务
                    batch_targets = [
                        model.tokenizer.decode(ids, skip_special_tokens=True) 
                        for ids in batch["target_ids"]
                    ]
                    
                    batch_labels = []
                    for t_str in batch_targets:
                        t_str = t_str.lower()
                        if 'positive' in t_str:
                            batch_labels.append(0)
                        elif 'neutral' in t_str:
                            batch_labels.append(1)
                        elif 'negative' in t_str:
                            batch_labels.append(2)
                        else:
                            batch_labels.append(-1) # 未知
                    vis_labels.extend(batch_labels)

            # beam search来生成序列
            outs = model.model.generate(
                input_ids=batch['source_ids'].to(device),
                attention_mask=batch['source_mask'].to(device),
                max_length=args.max_seq_length,
                num_beams=args.beam_size, # beam宽度
                early_stopping=True,   # 遇到EOS（结束符）就提前停止
                return_dict_in_generate=True,
                output_scores=True,   # 返回生成分数
                # 条件解码时使用的token约束函数
                prefix_allowed_tokens_fn=partial(
                    model.prefix_allowed_tokens_fn, task, data,
                    batch['source_ids']) if args.constrained_decode else None,
            )
            # 解码生成的序列和真实标签
            dec = [
                model.tokenizer.decode(ids, skip_special_tokens=True)
                for ids in outs.sequences
            ]
            target = [
                model.tokenizer.decode(ids, skip_special_tokens=True)
                for ids in batch["target_ids"]
            ]

            # 新增：收集序列分数 (Log Probabilities)
            # 如果是Beam Search，sequences_scores包含每个生成序列的总对数概率
            if hasattr(outs, 'sequences_scores'):
                seq_scores = outs.sequences_scores.tolist()
            else:
                # Fallback if not available (e.g. greedy search sometimes)
                seq_scores = [0.0] * len(dec)

            outputs.extend(dec)
            targets.extend(target)

            all_scores.extend(seq_scores) # 存储分数 新增

        # save outputs and targets  
        with open(cache_file, 'wb') as handle:
            pickle.dump((outputs, targets, probs, all_scores), handle)  # 保存分数 新增

        # [新增 3] 保存可视化数据 .npz
        if args.do_inference and data_type == 'test' and len(vis_embeddings) > 0:
            save_vis_path = os.path.join(args.output_dir, "vis_data.npz")
            
            all_embs = np.concatenate(vis_embeddings, axis=0) # [N, 768]
            all_lbs = np.array(vis_labels)                    # [N]
            
            # 获取原型 (如果在 GPU 上要转 cpu)
            if hasattr(model, 'prototypes'):
                protos = model.prototypes.cpu().detach().numpy() # [3, 768]
            else:
                protos = np.array([]) 

            print(f"Saving visualization data to {save_vis_path} ...")
            print(f"Embeddings shape: {all_embs.shape}, Prototypes shape: {protos.shape}")
            
            np.savez(save_vis_path, 
                     embeddings=all_embs, 
                     labels=all_lbs, 
                     prototypes=protos)
    #  多路径结果处理
    if args.multi_path:
        # 调整targets数量（因为多路径生成 会 有重复的target）
        targets = targets[::num_path]

        # get outputs 备份原始的outputs并初始化新结果列表
        _outputs = outputs # backup
        outputs = [] # new outputs

        # 后排序策略：基于生成序列的熵值排序（熵值反映了预测结果的不确定性，较低则越准确）
        if args.agg_strategy == 'post_rank':
            inputs = [ele for ele in sents for _ in range(num_path)]
            assert len(_outputs) == len(inputs), (len(_outputs), len(inputs))
            preds = [[o] for o in _outputs] 
            model_path = os.path.join(args.output_dir, "final")
            scores = cal_entropy(inputs, preds, model_path, model.tokenizer)

        # 遍历每个样本，按策略选择最终输出
        for i in range(0, len(targets)):
            o_idx = i * num_path
            multi_outputs = _outputs[o_idx:o_idx + num_path]

            # 根据不同的聚合策略选择最终输出
            # 5种策略：后排序、前排序、随机、启发式、投票

            # 新增：获取当前样本多路径对应的分数
            multi_scores = all_scores[o_idx:o_idx + num_path] if all_scores else [0]*len(multi_outputs)


            # 后排序：选择熵值最低的输出
            if args.agg_strategy == 'post_rank':
                multi_probs = scores[o_idx:o_idx + args.num_path]
                assert len(multi_outputs) == len(multi_probs)

                sorted_outputs = [i for _,i in sorted(zip(multi_probs,multi_outputs))]
                outputs.append(sorted_outputs[0])
                continue
            # 前排序：选择第一个输出（假设已经按某种标准排序）
            elif args.agg_strategy == "pre_rank":
                outputs.append(multi_outputs[0])
                continue
            # 随机选择一个输出
            elif args.agg_strategy == 'rand':
                outputs.append(random.choice(multi_outputs))
                continue
            # 启发式选择：根据预定义的优先级选择输出
            elif args.agg_strategy == 'heuristic':
                # aspect term > opinion term = aspect category > sentiment polarity
                optim_orders_all = get_orders_all()
                heuristic_orders =  get_orders_heuristic()
                index = optim_orders_all[task][data].index(heuristic_orders[task][0])
                outputs.append(multi_outputs[index])
                # at, ot/ac, sp
                continue
            # 投票策略：统计多路径结果的高频元素
            elif args.agg_strategy == 'vote':
                all_quads = []
                for s in multi_outputs:
                    all_quads.extend(
                        extract_spans_para(seq=s, seq_type='pred'))

                output_quads = []
                counter = dict(Counter(all_quads))
                for quad, count in counter.items():
                    # keep freq >= num_path / 2
                    if count >= len(multi_outputs) / 2:
                        output_quads.append(quad)

                # recover output
                output = []
                for q in output_quads:
                    ac, at, sp, ot = q
                    if tasks[i] == "aste":
                        if 'null' not in [at, ot, sp]:  # aste has no 'null', for zero-shot only
                            output.append(f'[A] {at} [O] {ot} [S] {sp}')

                    elif tasks[i] == "tasd":
                        output.append(f"[A] {at} [S] {sp} [C] {ac}")

                    elif tasks[i] in ["asqp", "acos"]:
                        output.append(f"[A] {at} [O] {ot} [S] {sp} [C] {ac}")

                    else:
                        raise NotImplementedError

                target_quads = extract_spans_para(seq=targets[i],
                                                seq_type='gold')

                if sorted(target_quads) != sorted(output_quads):
                    print("task, data:", tasks[i], datas[i])
                    print("target:", sorted(target_quads))
                    print('output:', sorted(output))
                    print("sent:", sents[i])
                    print("counter:", counter)
                    print("output quads:", output)
                    print("multi_path:", multi_outputs)
                    print()

                # if no output, use the first path
                output_str = " [SSEP] ".join(
                    output) if output else multi_outputs[0]

                outputs.append(output_str)

            elif args.agg_strategy == 'weighted_vote':

                # --- 真正的创新：基于四元组粒度的置信度加权投票 ---
                
                # 1. 收集所有出现的四元组及其对应的置信度
                quad_candidates = {} # Key: quad_tuple, Value: {'votes': 0, 'max_score': -inf}
                
                for pred_str, score in zip(multi_outputs, multi_scores):
                    # 提取当前句子中的所有四元组
                    quads = extract_spans_para(seq=pred_str, seq_type='pred')
                    
                    for quad in quads:
                        if quad not in quad_candidates:
                            quad_candidates[quad] = {'votes': 0, 'max_score': -float('inf')}
                        
                        quad_candidates[quad]['votes'] += 1
                        # 我们假设包含该四元组的句子的置信度，可以代表该四元组的置信度
                        quad_candidates[quad]['max_score'] = max(quad_candidates[quad]['max_score'], score)
                
                # 2. 筛选最终的四元组
                final_quads = []
                threshold = len(multi_outputs) / 2  # 多数票门槛
                
                for quad, info in quad_candidates.items():
                    # 策略 A: 纯票数过半（保底逻辑）
                    if info['votes'] >= threshold:
                        final_quads.append(quad)
                    # 策略 B (创新点): 如果票数没过半，但置信度极高，也捞回来？(可选，暂不加，求稳)
                    # 或者在平票边缘时利用分数？
                    
                    # 目前为了对齐原始vote，我们只看票数。
                    # 但如果想利用分数，可以降低阈值，然后按分数排序取 Top-N
                
                # 3. 重组输出字符串
                output = []
                for q in final_quads:
                    ac, at, sp, ot = q
                    if tasks[i] == "aste":
                        if 'null' not in [at, ot, sp]:
                            output.append(f'[A] {at} [O] {ot} [S] {sp}')
                    elif tasks[i] == "tasd":
                        output.append(f"[A] {at} [S] {sp} [C] {ac}")
                    elif tasks[i] in ["asqp", "acos"]:
                        output.append(f"[A] {at} [O] {ot} [S] {sp} [C] {ac}")
                
                # 如果没有提取出任何四元组，回退到 Rank-1 结果
                output_str = " [SSEP] ".join(output) if output else multi_outputs[0]
                outputs.append(output_str)
           

    # stats
    labels_counts = Counter([len(l.split('[SSEP]')) for l in outputs])
    print("pred labels count", labels_counts)

    scores, all_labels, all_preds = compute_scores(outputs,
                                                   targets,
                                                   verbose=True)
    return scores


def train_function(args):
    """主训练和推理函数
    功能：
    - 根据命令行参数执行训练和/或推理
    - 管理整个训练流程（初始化、数据加载、训练、保存）
    - 执行模型评估并记录结果
    Args:
        args: 命令行参数，包含训练和推理的配置选项
    returns:
     float：评估阶段的F1分数    

    1.初始化：加载分词器(tokenizer)用于文本处理
    2.数据集检查：加载少量训练数据进行示例展示,验证数据格式是否正确
    3.模型初始化：
        加载预训练的T5模型
        构建T5FineTuner训练器封装模型
    4.训练配置：
        准备数据加载器
        计算总训练步数
        配置学习率预热和调度参数
    5.设置回调函数：（自动化管理、训练优化、调试分析）
        模型检查点保存:按验证集F1分数保存最佳模型
        早停策略:验证集F1分数不再提升时停止训练
        学习率监控:记录学习率变化
    6.执行训练：
        创建PyTorch Lightning训练器
        执行模型训练
    7.保存模型：保存训练完成的最终模型和tokenizer
    """
    # training process
    if args.do_train:
        # 打印实验信息的标题
        print("\n", "=" * 30, f"NEW EXP: {args.task} on {args.dataset}",
              "=" * 30, "\n")
        
        # 初始化tokenizer
        tokenizer = T5Tokenizer.from_pretrained(args.model_name_or_path, local_files_only=True if args.model_name_or_path != "t5-base" else False)

        # 2.数据集检查
        print(f"Here is an example (from the dev set):")
        # 从训练集加载示例数据并进行展示
        dataset = ABSADataset(tokenizer=tokenizer,
                              task_name=args.task,
                              data_name=args.dataset,
                              data_type='train',
                              top_k=args.top_k,
                              args=args,
                              max_len=args.max_seq_length)
        for i in range(0, min(10, len(dataset))):
            data_sample = dataset[i]
            print(
                'Input :',
                tokenizer.decode(data_sample['source_ids'],
                                 skip_special_tokens=True))
            print('Input :',
                  tokenizer.convert_ids_to_tokens(data_sample['source_ids']))
            print(
                'Output:',
                tokenizer.decode(data_sample['target_ids'],
                                 skip_special_tokens=True))
            print()

        print("\n****** Conduct Training ******")

        # 3. 模型初始化
        # 加载预训练T5模型
        tfm_model = MyT5ForConditionalGeneration.from_pretrained(
            args.model_name_or_path, local_files_only=True if args.model_name_or_path != "t5-base" else False)
        
        # 构建训练器
        model = T5FineTuner(args, tfm_model, tokenizer)
        # 4.训练准备
        # 准备数据加载器
        train_loader = model.train_dataloader()

        # 计算总训练步数
        t_total = ((len(train_loader.dataset) //
                    (args.train_batch_size * max(1, args.n_gpu))) //
                   args.gradient_accumulation_steps *
                   float(args.num_train_epochs))
        # 配置学习率预热和调度参数
        args.lr_scheduler_init = {
            "num_warmup_steps": args.warmup_steps,
            "num_training_steps": t_total
        }

        # 5.设置回调函数
        # 设置模型检查点回调（按F1值保存最佳模型）
        checkpoint_callback = pl.callbacks.ModelCheckpoint(
            dirpath=args.output_dir,
            filename='{epoch}-{val_f1:.2f}-{val_loss:.2f}',
            monitor='val_f1',
            mode='max',
            save_top_k=args.save_top_k,
            save_last=False)

        # 早停策略（验证集F1连续20次不提升就停止）
        early_stop_callback = EarlyStopping(monitor="val_f1",
                                            min_delta=0.00,
                                            patience=20,
                                            verbose=True,
                                            mode="max")
        # 学习率监控
        lr_monitor = LearningRateMonitor(logging_interval='step')

        # prepare for trainer
        # 6.训练
        # 创建训练器
        train_params = dict(
            accelerator="gpu",
            devices=1,
            default_root_dir=args.output_dir,
            accumulate_grad_batches=args.gradient_accumulation_steps,
            gradient_clip_val=1.0,  # 梯度裁剪，防止梯度爆炸
            max_epochs=args.num_train_epochs,
            check_val_every_n_epoch=args.check_val_every_n_epoch,
            callbacks=[
                checkpoint_callback, early_stop_callback,
                TQDMProgressBar(refresh_rate=10), lr_monitor
            ],
        )

        trainer = pl.Trainer(**train_params)

        # 开始训练
        trainer.fit(model)

        # 7.保存最终模型
        model.model.save_pretrained(os.path.join(args.output_dir, "final"))
        tokenizer.save_pretrained(os.path.join(args.output_dir, "final"))
        print("Finish training and saving the model!")

    if args.do_inference:
        print("\n****** Conduct inference on trained checkpoint ******")

        # initialize the T5 model from previous checkpoint
        print(f"Load trained model from {args.output_dir}")
        print(
            'Note that a pretrained model is required and `do_true` should be False'
        )
        model_path = os.path.join(args.output_dir, "final")
        # model_path = args.model_name_or_path  # for loading ckpt

        tokenizer = T5Tokenizer.from_pretrained(model_path)
        tfm_model = MyT5ForConditionalGeneration.from_pretrained(model_path)
        model = T5FineTuner(args, tfm_model, tokenizer)

        if args.load_ckpt_name:
            ckpt_path = os.path.join(args.output_dir, args.load_ckpt_name)
            print("Loading ckpt:", ckpt_path)
            checkpoint = torch.load(ckpt_path)
            model.load_state_dict(checkpoint["state_dict"])

        log_file_path = os.path.join(args.output_dir, "result.txt")

        # compute the performance scores
        with open(log_file_path, "a+") as f:
            # config_str = f"seed: {args.seed}, beam: {args.beam_size}, constrained: {args.constrained_decode}\n"
            config_str = f"seed: {args.seed}, beam: {args.beam_size}, constrained: {args.constrained_decode}, proto_alpha: {args.proto_alpha}, kl_alpha: {args.kl_alpha}\n"
            print(config_str)
            f.write(config_str)

            if args.multi_task:
                f1s = []
                for task in task_data_list:
                    for data in task_data_list[task]:
                        scores = evaluate(model, task, data, data_type=args.eval_data_split)
                        print(task, data, scores)
                        exp_results = "{} {} precision: {:.2f} recall: {:.2f} F1 = {:.2f}".format(
                            args.eval_data_split, args.agg_strategy, scores['precision'], scores['recall'],
                            scores['f1'])
                        f.write(f"{task}: \t{data}: \t{exp_results}\n")
                        f.flush()
                        f1s.append(scores['f1'])
                f.write(f"Average F1: \t{sum(f1s) / len(f1s)}\n")
                f.flush()
            else:
                scores = evaluate(model,
                                  args.task,
                                  args.dataset,
                                data_type=args.eval_data_split)

                exp_results = "{} {} precision: {:.2f} recall: {:.2f} F1 = {:.2f}".format(
                    args.eval_data_split, args.agg_strategy, scores['precision'], scores['recall'], scores['f1'])
                print(exp_results)
                f.write(exp_results + "\n")
                f.flush()
    return scores['f1']


if __name__ == '__main__':
    args = init_args()  # 初始化命令行参数
    print("DEBUG:", args)
    set_seed(args.seed)   # 设置随机种子以确保实验可以复现
    train_function(args)  # 执行主要的训练、推理函数

    ## auto run
    # args = init_args()
    # epoch_dict = {
    #     0.01: 100,
    #     0.02: 100,
    #     0.05: 100,
    #     0.1: 50,
    #     0.2: 50,
    #     1.0: 20,
    # }
    # epoch = epoch_dict[args.data_ratio]
    # args.num_train_epochs = epoch
    # print("Training epoch: ", epoch)

    # f1_res = []
    # seed_list = [5, 10, 15, 20, 25]
    # for each_seed in seed_list:
    #     args.seed = each_seed
    #     set_seed(args.seed)
    #     res = train_function(args)
    #     f1_res.append(res)

    # f1_str = "F1 all seeds: {}, avg: {:.2f}\n".format(f1_res, sum(f1_res) / len(f1_res))
    # log_file_path = os.path.join(args.output_dir, "result.txt")
    # with open(log_file_path, "a+") as f:
    #     f.write(f1_str)
